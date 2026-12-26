"""Find the shards an interrupted conversion can resume from."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from .run_settings import begin_run


def shard_is_complete(path: Path) -> bool:
    """True if the file is as long as its safetensors header says (a kill mid-write leaves it shorter)."""
    size = path.stat().st_size
    try:
        with open(path, "rb") as f:
            (header_size,) = struct.unpack("<Q", f.read(8))
            if 8 + header_size > size:
                return False
            header = json.loads(f.read(header_size))
    except (struct.error, ValueError):
        return False
    data_size = max((t["data_offsets"][1] for k, t in header.items() if k != "__metadata__"), default=0)
    return size == 8 + header_size + data_size


def resumable_shards(out_dir: Path, settings: dict | None = None) -> list[Path]:
    """Unfinished-run shards in order; ones cut off by a kill are deleted so their tensors are written again."""
    parts = sorted(out_dir.glob("model-*-of-XXXXX.safetensors"))
    # Prestacking reads every shard in the directory, including an older finished pack.
    old = set(out_dir.glob("model*.safetensors")) - set(parts)
    if old:
        raise FileExistsError(f"{min(old).name} is not a resume shard. Choose a new directory.")
    if settings is not None:
        begin_run(out_dir, settings, has_parts=bool(parts))

    complete = []
    for path in parts:
        if shard_is_complete(path):
            complete.append(path)
        else:
            print(f"  Resume: {path.name} was cut off, converting its tensors again", flush=True)
            path.unlink()
    return complete
