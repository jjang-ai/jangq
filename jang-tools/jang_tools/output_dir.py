"""Checks on the folder a conversion writes to."""

from __future__ import annotations

from pathlib import Path


def refuse_old_shards(out_dir: Path) -> None:
    """Fail before any work if shards of an earlier bundle would end up in the new one."""
    old = sorted(p.name for p in out_dir.glob("model-*.safetensors"))
    if old:
        raise FileExistsError(
            f"{out_dir} already holds {len(old)} model shard(s) (first: {old[0]}). "
            "Choose a new directory or remove the old bundle first."
        )
