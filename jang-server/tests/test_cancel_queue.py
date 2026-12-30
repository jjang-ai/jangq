"""A job removed from the queue has no worker left to finish cancellation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient


def test_cancel_waiting_job_and_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("JANG_API_KEYS", "")
    spec = importlib.util.spec_from_file_location("queue_server", Path(__file__).parents[1] / "server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server._init_db()
    monkeypatch.setattr("huggingface_hub.HfApi.model_info",
                        lambda self, model_id, **kwargs: SimpleNamespace(siblings=[]))
    # Drive the worker's dequeue step ourselves so the second job stays queued.
    client = TestClient(server.app)
    first = client.post("/jobs", json={"model_id": "org/first"}).json()
    running = server._dequeue_next()
    running.phase = server.JobPhase.QUANTIZING
    waiting = client.post("/jobs", json={"model_id": "org/second"}).json()
    last = client.post("/jobs", json={"model_id": "org/third"}).json()
    url = f"/jobs/{waiting['job_id']}"
    updates = []
    monkeypatch.setattr(server, "_notify_sse", lambda job: updates.append((job.id, job.phase.value)))

    assert client.delete(url).status_code == 200
    status = client.get(url).json()
    assert status["phase"] == "cancelled"
    assert status["queue_position"] == 0
    assert updates == [(waiting["job_id"], "cancelled")]
    assert client.get(f"/jobs/{last['job_id']}").json()["queue_position"] == 1
    retry = client.post(url + "/retry").json()["new_job"]
    assert retry["model_id"] == waiting["model_id"]
    assert retry["queue_position"] == 2

    # An already claimed job still belongs to the worker until its next check.
    assert client.delete(f"/jobs/{first['job_id']}").status_code == 200
    assert running._cancel_event.is_set()
    assert running.phase == server.JobPhase.QUANTIZING
    server._jobs.clear()
    server._load_jobs_from_db()
    assert client.get(url).json()["phase"] == "cancelled"
