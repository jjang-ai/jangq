"""A burst of conversion progress must not leave a stream waiting forever."""
import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("final", ["completed", "failed"])
def test_stream_finishes_after_progress_burst(tmp_path, monkeypatch, final):
    monkeypatch.setenv("JANG_WORK_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("stream_server", Path(__file__).parents[1] / "server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server._init_db()
    job = server.Job("test", "org/tiny", "JANG_4K", "")
    server._jobs[job.id] = job

    def convert(job):
        capture = server._LogCapture(job)
        capture.write("[4/5] Quantizing...\n")
        for i in range(1, 81):
            capture.write(f"Quantizing: {i}%| progress\n")
        if final == "failed":
            raise ValueError("conversion failed")

    for phase in ("_phase_download", "_phase_detect", "_phase_upload"):
        monkeypatch.setattr(server, phase, lambda job: None)
    monkeypatch.setattr(server, "_phase_quantize", convert)

    async def watch():
        response = await server.stream_job(job.id, SimpleNamespace(client=None))
        stream = response.body_iterator
        assert json.loads((await anext(stream)).removeprefix("data: "))["phase"] == "queued"
        # The worker finishes while the client is still reading the first event.
        await asyncio.to_thread(server._run_job, job)

        async def drain():
            return [json.loads(event.removeprefix("data: ")) async for event in stream]

        events = await asyncio.wait_for(drain(), timeout=2)
        assert events[-2]["progress_pct"] == 80
        assert events[-1]["phase"] == final
        assert len(events) <= 50
        assert not server._sse_subscribers
        assert not server._sse_open_counts

    asyncio.run(watch())
