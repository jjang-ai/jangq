"""Check the upload figures returned by the job endpoint without a network transfer."""
import importlib.util
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("elapsed, existing_card", [(2.0, False), (2.0, True), (0.0, False)])
def test_upload_rate(tmp_path, monkeypatch, elapsed, existing_card):
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    path = Path(__file__).resolve().parents[1] / "server.py"
    spec = importlib.util.spec_from_file_location("upload_server", path)
    assert spec and spec.loader
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)

    job = server.Job(id="tiny", model_id="local/tiny", profile="JANG_4K", user="")
    server._jobs[job.id] = job
    folder = tmp_path / job.id / "output" / "tiny"
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(bytes(512 * 1024))
    (folder / "config.json").write_text("{}")
    if existing_card:
        (folder / "README.md").write_text("old card")

    now = 10.0
    size = 0

    class Uploader:
        def __init__(self, **kwargs):
            pass

        def create_repo(self, repo_id, **kwargs):
            nonlocal now
            now += 3  # Time spent setting up the repository is separate.

        def upload_folder(self, folder_path, **kwargs):
            nonlocal now, size
            size = sum(f.stat().st_size for f in Path(folder_path).rglob("*") if f.is_file())
            now += elapsed

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Uploader))
    clock = SimpleNamespace(time=lambda: now, strftime=time.strftime, monotonic=lambda: now)
    monkeypatch.setattr(server, "time", clock)
    server._phase_upload(job)
    upload = server.get_job(job.id)["upload"]
    expected = round(size / (1024 * 1024) / elapsed, 1) if elapsed else 0.0
    assert upload["speed_mbps"] == expected
    assert upload["bytes_done"] == upload["bytes_total"] == size
