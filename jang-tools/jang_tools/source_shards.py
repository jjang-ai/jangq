"""Find the weight files of a source checkpoint."""

import json
from pathlib import Path


def source_shards(folder: Path) -> list[Path]:
    """The files its index lists, or without an index the numbered files or the single one."""
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        files = [folder / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"{folder} lacks {len(missing)} file(s) of its index (first: {missing[0]})")
    else:
        # Qwen also uses model.safetensors-00001-of-00002.safetensors.
        files = (sorted(folder.glob("model-*.safetensors"))
                 or sorted(folder.glob("model.safetensors-*.safetensors"))
                 or list(folder.glob("model.safetensors")))
    if not files:
        raise FileNotFoundError(f"No source weights found in {folder}")
    return files
