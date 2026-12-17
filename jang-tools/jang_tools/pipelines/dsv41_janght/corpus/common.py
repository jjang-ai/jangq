"""Shared helpers for the DSV4.1-Flash-1017 JANGHT calibration corpus (INTERNAL, 2026-10-24).

CPU only: release encoding/encoding.py + tokenizers. No model, no MLX.
Paths are local-mac paths (the build runs there)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

HOME = Path.home()
SRC_MODEL = HOME / "dsv41/src/DeepSeek-V4.1-Flash-1017"
CORPUS = HOME / "dsv41/corpus"
SRC = CORPUS / "src"          # local copies of every source (rsync'd from max2 / Studio mount)
MEDIA = CORPUS / "media"      # q38v5 images (rsync'd from max2)


def load_encoder():
    spec = importlib.util.spec_from_file_location("dsv41_encoding", SRC_MODEL / "encoding/encoding.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(SRC_MODEL / "tokenizer.json"))


def h64(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], 16)


def is_ref(key: str) -> bool:
    """held-out by SOURCE ITEM: ~10% of source keys (stable hash, salt fixed)."""
    return h64("dsv41-ref|" + key) % 10 == 0


def effort_for(key: str) -> str:
    return "high" if h64("dsv41-effort|" + key) % 2 == 0 else "max"


def frac(key: str, salt: str) -> float:
    return (h64(salt + "|" + key) % 1_000_000) / 1_000_000


# strings the V4.1 template owns; source text containing any of them is rejected (cannot round-trip / would inject)
SPECIAL_STRINGS = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜System｜>",
                   "<think>", "</think>", "｜DSML｜", "<｜deepseek_image｜>", "<｜latest_reminder｜>", "<｜▁pad▁｜>",
                   "<｜fim", "<｜tool", "<｜action｜>", "<｜query｜>", "<｜authority｜>", "<｜domain｜>", "<｜title｜>",
                   "<｜read_url｜>"]
_SPECIAL_RX = re.compile("|".join(re.escape(s) for s in SPECIAL_STRINGS))


def has_special(obj) -> bool:
    if isinstance(obj, str):
        return bool(_SPECIAL_RX.search(obj))
    if isinstance(obj, dict):
        return any(has_special(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_special(v) for v in obj)
    return False


def norm_prompt(s: str) -> str:
    """near-duplicate key: lowercase, digits folded, whitespace/punct collapsed, first 300 chars."""
    s = s.lower()
    s = re.sub(r"\d+", "0", s)
    s = re.sub(r"[\W_]+", " ", s)
    return s.strip()[:300]


def args_json(a) -> str:
    """OpenAI tool-call arguments as a JSON string of an object."""
    if isinstance(a, str):
        try:
            v = json.loads(a)
        except Exception:
            return json.dumps({"input": a}, ensure_ascii=False)
        a = v
    if not isinstance(a, dict):
        a = {"input": a}
    return json.dumps(a, ensure_ascii=False)


def content_str(c) -> str:
    if c is None:
        return ""
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


def first_user_text(messages) -> str:
    for m in messages:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                return " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            return c or ""
    return ""
