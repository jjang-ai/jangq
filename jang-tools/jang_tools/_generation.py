"""Stop IDs and incremental text for local generation loops."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, UnicodeError):
        return {}
    return data if isinstance(data, dict) else {}


def collect_eos_ids(tokenizer, model_path=None) -> set[int]:
    """Combine tokenizer stops with any listed in a local bundle."""
    eos = set()

    def add(source):
        for key in ("eos_token_id", "eos_token_ids", "_jang_eos_token_ids"):
            value = source.get(key) if isinstance(source, dict) else getattr(source, key, None)
            if isinstance(value, int):
                eos.add(value)
            elif isinstance(value, (list, tuple, set, frozenset)):
                eos.update(x for x in value if isinstance(x, int))

    add(tokenizer)
    if model_path is not None:
        root = Path(model_path)
        for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
            cfg = _load_json(root / name)
            add(cfg)
            add(cfg.get("text_config"))
    return eos


def decode_delta(tokenizer, ids, sent, *, final=False):
    """Hold incomplete UTF-8 bytes until the next token completes them, or the reply ends."""
    text = tokenizer.decode(ids)
    return (text if final else text.rstrip("\ufffd"))[sent:]
