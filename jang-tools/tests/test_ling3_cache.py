"""Cached decode must equal full recompute — on the real quantized bundle.

Uses a REAL chat-templated prompt: random token ids produce out-of-distribution
activations that amplify bf16 noise ~3x and mask/mimic real seam bugs. The MoE
shape bug this suite caught (SwitchGLU small-batch path, idx.size < 64) only
manifests on decode-sized chunks — hence the small split sizes here.
"""
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from transformers import AutoTokenizer

from jang_tools.ling3.cache import make_cache
from jang_tools.ling3.kl_eval import load_quantized

BUNDLE = Path("/path/to/Ling-3.0-tiny-JANG_6M")
_state: dict = {}


def setup_module(_):
    if not BUNDLE.exists():
        pytest.skip(f"Local Ling-3 bundle not present: {BUNDLE}")
    _state["tok"] = AutoTokenizer.from_pretrained(BUNDLE, trust_remote_code=True)
    _state["m"] = load_quantized(BUNDLE)
    txt = _state["tok"].apply_chat_template(
        [{"role": "user", "content": "Summarize the plot of Hamlet in two sentences, then list three themes."}],
        add_generation_prompt=True, tokenize=False)
    _state["ids"] = _state["tok"](txt, add_special_tokens=False)["input_ids"]
    _state["full"] = np.array(_state["m"](mx.array([_state["ids"]]))[0, -1].astype(mx.float32))


@pytest.mark.parametrize("split", [17, 29])   # neither divides 4 (conv) nor 256 (cache step)
def test_chunked_prefill_matches(split):
    m, ids, full = _state["m"], _state["ids"], _state["full"]
    c = make_cache(m)
    m(mx.array([ids[:split]]), cache=c)
    out = m(mx.array([ids[split:]]), cache=c)
    got = np.array(out[0, -1].astype(mx.float32))
    rel = np.abs(got - full).max() / np.abs(full).max()
    assert rel < 2e-2, f"rel {rel:.3e}"
    assert int(got.argmax()) == int(full.argmax())


def test_single_token_decode_matches():
    m, ids, full = _state["m"], _state["ids"], _state["full"]
    c = make_cache(m)
    m(mx.array([ids[:17]]), cache=c)
    out = None
    for t in ids[17:]:
        out = m(mx.array([[t]]), cache=c)
    got = np.array(out[0, -1].astype(mx.float32))
    rel = np.abs(got - full).max() / np.abs(full).max()
    assert rel < 2e-2, f"rel {rel:.3e}"
    assert int(got.argmax()) == int(full.argmax())
