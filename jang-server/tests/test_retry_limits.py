"""Retry must share the same slots and duplicate check as a new submission."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from huggingface_hub import HfApi


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("JANG_API_KEYS", "")
    monkeypatch.delenv("JANG_MAX_JOBS_PER_USER", raising=False)
    spec = importlib.util.spec_from_file_location("retry_server", Path(__file__).parents[1] / "server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server._init_db()
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **kw: SimpleNamespace(siblings=[]))
    client = TestClient(server.app)

    def submit(name, **options):
        response = client.post("/jobs", json={"model_id": f"org/{name}", "user": "team", **options})
        response.raise_for_status()
        return response.json()["job_id"]

    original = submit("tiny", priority=7)

    def fail(job):
        raise OSError("download interrupted")

    monkeypatch.setattr(server, "_phase_download", fail)
    server._run_job(server._dequeue_next())
    assert client.get(f"/jobs/{original}").json()["phase"] == "failed"
    return client, submit, f"/jobs/{original}/retry"


def test_repeat_retry_reuses_last_slot(jobs):
    client, submit, retry = jobs
    submit("first")
    submit("second")
    new = client.post(retry).json()["new_job"]
    assert (new["priority"], new["user"], new["model_id"]) == (7, "team", "org/tiny")
    repeat = client.post(retry).json()
    assert repeat["new_job"]["job_id"] == new["job_id"]
    assert repeat["duplicate"] and repeat["existing_job"] == repeat["new_job"]
    assert client.get("/queue").json()["queue_length"] == 3
    assert len(client.get("/jobs").json()) == 4


def test_retry_obeys_user_limit(jobs):
    client, submit, retry = jobs
    submit("tiny", profile="JANG_2S")
    submit("second")
    submit("third")
    response = client.post(retry)
    assert response.status_code == 429
    assert "3 active jobs" in response.json()["detail"]
    assert client.get("/queue").json()["queue_length"] == 3
    assert len(client.get("/jobs").json()) == 4


def test_retry_finds_another_users_submission(jobs):
    client, submit, retry = jobs
    existing = submit("tiny", user="other")
    assert client.post(retry).json()["new_job"]["job_id"] == existing
    assert client.get("/queue").json()["queue_length"] == 1
