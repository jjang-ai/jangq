"""Shared pieces of the Spark-side Ornith-1.5-122B (qwen3_5_moe) capture (INTERNAL, 2026-10-15).

Exactness rules: TF32 off, bf16 weights/activations as the model computes them, fp32 for statistics, no
per-sequence host syncs inside the expert loop beyond the one transfer that the statistics need.
"""
from __future__ import annotations

import json
import os
import signal
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MEMAVAIL_FLOOR_GIB = float(os.environ.get("ORNT_MEMAVAIL_FLOOR_GIB", "24"))


def set_exact():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")


def mem_avail_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


class StopRequested(Exception):
    pass


class Guard:
    """Cooperative stop: SIGTERM/SIGINT or MemAvailable below the floor -> StopRequested at the next check point."""

    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGTERM, self._h)
        signal.signal(signal.SIGINT, self._h)

    def _h(self, *_):
        self.stop = True

    def check(self, where: str = ""):
        if self.stop:
            raise StopRequested(f"signal ({where})")
        a = mem_avail_gib()
        if a < MEMAVAIL_FLOOR_GIB:
            raise StopRequested(f"MemAvailable {a:.1f} GiB < {MEMAVAIL_FLOOR_GIB} GiB ({where})")


def rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def cuda_gib() -> tuple[float, float]:
    return torch.cuda.memory_allocated() / 2**30, torch.cuda.max_memory_allocated() / 2**30


class Source:
    """Tensor access to the bf16 checkpoint through its index (headers only until a tensor is asked for)."""

    def __init__(self, model_dir: str | Path):
        self.d = Path(model_dir)
        self.wm = json.loads((self.d / "model.safetensors.index.json").read_text())["weight_map"]
        self.cfg = json.loads((self.d / "config.json").read_text())
        self._open: dict[str, object] = {}

    def keys(self, prefix: str) -> list[str]:
        return [k for k in self.wm if k.startswith(prefix)]

    def get(self, k: str) -> torch.Tensor:
        f = self.wm[k]
        h = self._open.get(f)
        if h is None:
            h = self._open[f] = safe_open(str(self.d / f), "pt", device="cpu")
        return h.get_tensor(k)

    def header(self, k: str) -> dict:
        f = self.d / self.wm[k]
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            return json.loads(fh.read(n))[k]

    def close(self):
        self._open.clear()


class HiddenStore:
    """All sequences' hyper-residual states (T, hc*D) as bf16 bits in one plain file (20 KB per token).
    No mmap: pread/pwrite + POSIX_FADV_DONTNEED, so no file page is ever mapped into the process (2026-10-15: 87 GB of
    mapped memmap pages got the process's anonymous memory swapped and a CUDA sync hung on GB10 unified memory)."""

    def __init__(self, path: str | Path, offsets: list[tuple[int, int]], width: int, create: bool):
        self.path = Path(path)
        self.off = offsets
        n = offsets[-1][0] + offsets[-1][1] if offsets else 0
        self.n, self.width = n, width
        self.rowbytes = width * 2
        size = n * self.rowbytes
        if create or not self.path.exists():
            with open(self.path, "wb") as f:
                f.truncate(size)
        assert self.path.stat().st_size == size, (self.path, self.path.stat().st_size, size)
        self.fd = os.open(self.path, os.O_RDWR)

    def get(self, j: int, device) -> torch.Tensor:
        a, t = self.off[j]
        buf = os.pread(self.fd, t * self.rowbytes, a * self.rowbytes)
        assert len(buf) == t * self.rowbytes
        x = torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).reshape(t, self.width)
        os.posix_fadvise(self.fd, a * self.rowbytes, t * self.rowbytes, os.POSIX_FADV_DONTNEED)
        return x.to(device, non_blocking=False)

    def put(self, j: int, h: torch.Tensor):
        a, t = self.off[j]
        assert h.shape == (t, self.width) and h.dtype == torch.bfloat16, (h.shape, h.dtype)
        data = h.detach().to("cpu").contiguous().view(torch.int16).numpy().tobytes()
        n = os.pwrite(self.fd, data, a * self.rowbytes)
        assert n == len(data)

    def flush(self):
        os.fsync(self.fd)

    def drop_cache(self):
        os.fsync(self.fd)
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)


def drop_file_cache(path: str | Path):
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def tri_index(n: int) -> np.ndarray:
    r, c = np.triu_indices(n)
    return (r.astype(np.int64) * n + c)


def fsync_path(p: str | Path):
    fd = os.open(str(p), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def jdump(obj, p: str | Path):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def min(self) -> float:
        return (time.time() - self.t0) / 60
