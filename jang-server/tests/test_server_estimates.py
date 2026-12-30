"""Exercise the estimate and job routes with local config and Hub metadata."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub as hub
import pytest
from fastapi.testclient import TestClient

MODEL = "org/tiny"
DIMS = dict(hidden_size=64, num_hidden_layers=1, vocab_size=64, intermediate_size=128)


@pytest.fixture
def api(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "jang-tools"))
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("JANG_API_KEYS", "")
    spec = importlib.util.spec_from_file_location("estimate_server", root / "jang-server/server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server._init_db()
    monkeypatch.setattr(server.shutil, "disk_usage", lambda path: SimpleNamespace(free=64 * 1024**2))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(DIMS))
    monkeypatch.setattr(hub, "hf_hub_download", lambda repo, filename: str(config))

    def lookup(self, repo_id, *, files_metadata=False):
        files = [{"rfilename": "model.safetensors"}, {"rfilename": "config.json"}]
        if files_metadata:
            files[0]["size"], files[1]["size"] = 16 * 1024**2, 256
        return hub.ModelInfo(id=repo_id, siblings=files,
                             safetensors={"parameters": {"F16": 49344}, "total": 49344})

    monkeypatch.setattr(hub.HfApi, "model_info", lookup)
    return TestClient(server.app, raise_server_exceptions=False), server, config


def test_job_checks_space_before_queueing(api, monkeypatch):
    client, server, _ = api
    disk = SimpleNamespace(free=1024)
    monkeypatch.setattr(server.shutil, "disk_usage", lambda path: disk)
    assert client.post("/jobs", json={"model_id": MODEL}).status_code == 507
    assert client.get("/queue").json()["queue_length"] == 0
    disk.free = 64 * 1024**2
    job = client.post("/jobs", json={"model_id": MODEL}).json()
    assert job["download"]["bytes_total"] == 16 * 1024**2 + 256
    assert job["download"]["files_total"] == 1


def test_source_size(api):
    client, _, _ = api
    assert client.post("/estimate", json={"model_id": MODEL}).json()["source_size_gb"] == 0.02


def test_tensor_total_beats_rough_dimensions(api):
    client, _, _ = api
    estimate = client.post("/estimate", json={"model_id": MODEL}).json()
    recommendation = client.get(f"/recommend/{MODEL}").json()
    assert (estimate["num_params"], recommendation["params"]) == (49344, "49344")


@pytest.mark.parametrize("extra, count", [
    ({"num_experts": 8, "num_experts_per_tok": 2}, 8),
    ({"num_local_experts": None}, 0),
    ({"num_local_experts": None, "num_experts": 8, "num_experts_per_tok": 2}, 8),
    ({"text_config": {"n_routed_experts": 8, "num_experts_per_tok": 2}}, 8),
    ({"num_local_experts": 8, "num_experts_per_tok": 2}, 8),
    ({"moe_num_experts": [4, 4], "top_k_experts": 2}, 8),
])
def test_architecture_without_tensor_metadata(api, monkeypatch, extra, count):
    client, _, config = api
    config.write_text(json.dumps({**DIMS, "moe_intermediate_size": 32, **extra}))
    monkeypatch.setattr(hub.HfApi, "model_info", lambda *a, **kw: hub.ModelInfo(id=MODEL))
    estimate = client.post("/estimate", json={"model_id": MODEL})
    recommendation = client.get(f"/recommend/{MODEL}")
    assert (estimate.status_code, recommendation.status_code) == (200, 200)
    for data in (estimate.json(), recommendation.json()):
        arch = data["architecture"]
        assert arch["num_experts"] == count
        assert arch["has_moe"] == bool(count)
        assert arch["experts_per_tok"] == (2 if count else 0)
        assert data["recommendations"][0]["profile"] == ("JANG_2S" if count else "JANG_4K")
    # Two embeddings, four attention matrices and three projections per MLP.
    params = 6 * 64**2 + 3 * 64 * (count * 32 if count else 128)
    assert estimate.json()["num_params"] == params
    assert recommendation.json()["params"] == str(params)


@pytest.mark.parametrize("profile, bits", [("JANG_1L", 2), ("JANG_4K", 4)])
def test_profile_target_in_estimate_and_conversion(api, monkeypatch, profile, bits):
    client, server, _ = api
    request = {"model_id": MODEL, "profile": profile}
    estimate = client.post("/estimate", json=request).json()
    client.post("/jobs", json=request).raise_for_status()
    job = server._dequeue_next()
    targets = []

    def convert(**kwargs):
        targets.append(kwargs["target_bits"])
        return {}

    monkeypatch.setattr("jang_tools.convert.convert_model", convert)
    server._phase_quantize(job)
    assert client.get("/profiles").json()["profiles"][profile]["bits"] == bits
    assert [estimate["estimated_output"]["nominal_bits"], job.quantization.target_bits, *targets] == [bits] * 3
