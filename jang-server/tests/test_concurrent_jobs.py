"""Two requests can finish model lookup at the same time."""

import importlib.util
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from huggingface_hub import HfApi


@pytest.mark.parametrize("same_model", [True, False])
def test_simultaneous_submissions(tmp_path, monkeypatch, same_model):
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("JANG_API_KEYS", "")
    monkeypatch.delenv("JANG_MAX_JOBS_PER_USER", raising=False)
    spec = importlib.util.spec_from_file_location("jobs_server", Path(__file__).parents[1] / "server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server._init_db()
    client = TestClient(server.app)

    def submit(name):
        return client.post("/jobs", json={"model_id": f"org/{name}", "user": "team"})

    info = SimpleNamespace(siblings=[])
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **kw: info)
    for name in ("first", "second"):
        assert submit(name).status_code == 200

    # Both requests see one free slot before the lookup.
    barrier = threading.Barrier(2, timeout=120)

    def lookup(*args, **kwargs):
        barrier.wait()
        return info

    monkeypatch.setattr(HfApi, "model_info", lookup)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(submit, ["third", "third" if same_model else "fourth"]))

    if same_model:
        assert [r.status_code for r in responses] == [200, 200]
        jobs = [r.json() for r in responses]
        assert sum(bool(j.get("duplicate")) for j in jobs) == 1
        assert len({j.get("existing_job", j)["job_id"] for j in jobs}) == 1
    else:
        assert sorted(r.status_code for r in responses) == [200, 429]

    assert client.get("/queue").json()["queue_length"] == 3
    assert len(client.get("/jobs").json()) == 3

    # Known duplicates and full queues should still skip the lookup.
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **kw: pytest.fail("extra lookup"))
    assert submit("first").json()["duplicate"]
    assert submit("fifth").status_code == 429
