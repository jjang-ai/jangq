"""A converter exit must fail one job and let the worker take the next."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file


@pytest.mark.parametrize("flushed", [False, True])
def test_worker_continues_after_conversion_exit(tmp_path, monkeypatch, flushed):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "jang-tools"))
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("worker_server", root / "jang-server/server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server._init_db()

    def download(job):
        src = tmp_path / job.id / "source"
        src.mkdir(parents=True)
        # An unknown family fails the converter's final capabilities check.
        cfg = dict(model_type=job.id, hidden_size=64, num_hidden_layers=1,
                   intermediate_size=128, num_attention_heads=4, vocab_size=64)
        (src / "config.json").write_text(json.dumps(cfg))
        weight = np.random.default_rng(0).normal(size=(128, 64)).astype(np.float16)
        save_file({"model.layers.0.mlp.up_proj.weight": weight}, src / "model.safetensors")

    if flushed:
        # Stand in for a shard flushed before verification, without a large model.
        from jang_tools import capabilities
        from jang_tools.convert import convert_model
        verify = capabilities.verify_directory

        def verify_after_flush(path):
            ok, message = verify(path)
            if not ok:
                monkeypatch.setitem(vars(convert_model), "_shard_idx", 1)
                monkeypatch.setitem(vars(convert_model), "_shard_map", {
                    "old.weight": "model-00001-of-NNNNN.safetensors",
                })
            return ok, message

        monkeypatch.setattr(capabilities, "verify_directory", verify_after_flush)

    uploads = []
    monkeypatch.setattr(server, "_phase_download", download)
    monkeypatch.setattr(server, "_phase_upload", lambda job: uploads.append(job.id))
    for family in ("toy_dense", "llama"):
        job = server.Job(family, f"org/{family}", "JANG_4K", "")
        server._jobs[job.id] = job
        server._enqueue_job(job)

    # Run one drain of the real queue without leaving a background worker.
    monkeypatch.setattr(server._queue_event, "wait", iter([True]).__next__)
    with pytest.raises(StopIteration):
        server._queue_worker()

    assert server._active_job_id is None
    assert uploads == ["llama"]
    if flushed:
        assert not hasattr(convert_model, "_shard_idx")
        assert not hasattr(convert_model, "_shard_map")
    server._jobs.clear()
    server._load_jobs_from_db()
    assert server.get_job("toy_dense")["phase"] == "failed"
    assert "capabilities verify failed" in server.get_job("toy_dense")["error"]
    assert server.get_job("llama")["phase"] == "completed"
