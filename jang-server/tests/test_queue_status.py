"""The queue and job status should reflect what the worker actually does."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub as hub
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "jang-tools"))
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("JANG_API_KEYS", "")
    spec = importlib.util.spec_from_file_location("queue_status_server", root / "jang-server/server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server._init_db()
    monkeypatch.setattr(hub.HfApi, "model_info", lambda *a, **kw: SimpleNamespace(siblings=[]))
    return TestClient(server.app), server


def test_queue_matches_worker_order(api):
    client, server = api

    def submit(name, priority=0):
        return client.post("/jobs", json={"model_id": f"org/{name}", "priority": priority}).json()

    normal = submit("normal")
    first = submit("first", 8)
    middle = submit("middle", 4)
    second = submit("second", 8)

    def check_queue(*jobs):
        queued = client.get("/queue").json()["queued"]
        assert [j["job_id"] for j in queued] == [j["job_id"] for j in jobs]
        for position, job in enumerate(queued, 1):
            assert job["queue_position"] == position
            assert job["phase_detail"] == f"Queue position {position}"
            assert client.get(f"/jobs/{job['job_id']}").json()["queue_position"] == position

    check_queue(first, second, middle, normal)
    assert second["queue_position"] == 2
    assert client.delete(f"/jobs/{middle['job_id']}").status_code == 200
    check_queue(first, second, normal)
    assert server._dequeue_next().id == first["job_id"]
    check_queue(second, normal)
    assert server._dequeue_next().id == second["job_id"]
    assert server._dequeue_next().id == normal["job_id"]
    check_queue()


@pytest.mark.parametrize("phase", ["downloading", "detecting"])
def test_failure_keeps_phase_in_status_and_history(api, monkeypatch, phase):
    client, server = api

    def fail(*args, **kwargs):
        raise OSError("interrupted")

    monkeypatch.setattr(hub, "snapshot_download", fail if phase == "downloading" else lambda *a, **kw: None)
    monkeypatch.setattr("jang_tools.architectures.detect_architecture", fail)
    job = client.post("/jobs", json={"model_id": "org/tiny"}).json()
    server._run_job(server._dequeue_next())
    status = client.get(f"/jobs/{job['job_id']}").json()
    assert status["phase"] == "failed"
    assert status["phase_detail"] == f"Failed during {phase}: interrupted"
    server._jobs.clear()
    server._load_jobs_from_db()
    history = client.get("/queue").json()["recent_completed"]
    assert history[0]["phase_detail"] == status["phase_detail"]
