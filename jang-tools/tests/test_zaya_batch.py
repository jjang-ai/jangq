"""Compare each ongoing chat to an independent, unpadded read."""
import importlib
import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")


@pytest.mark.parametrize("module", ["jang_tools.zaya.model", "examples.runtimes.models.zaya"])
@pytest.mark.parametrize("prefill", ["merge", "right", "left"])
def test_zaya_unequal_chats(module, prefill, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    zaya = importlib.import_module(module)
    mx.random.seed(12)
    model = zaya.Model(zaya.ModelArgs(
        vocab_size=96, hidden_size=64, num_hidden_layers=4, ffn_hidden_size=96,
        num_attention_heads=4, cca_num_q_heads=2, kv_channels=16,
        num_experts=4, zaya_mlp_expansion=16,
    ))
    prompts = [list(range(1, 20)), list(range(30, 37))]
    rows = [model.make_cache(), model.make_cache()]
    if prefill == "merge":
        for prompt, cache in zip(prompts, rows):
            mx.eval(model(mx.array([prompt]), cache=cache))
    batch = [a.merge([a, b]) for a, b in zip(*rows)]

    def append_padded(turns):
        lengths = [len(turn) for turn in turns]
        padding = [max(lengths) - n for n in lengths]
        for c in batch:
            c.prepare(lengths=lengths, right_padding=padding)
        ids = mx.array([turn + [0] * pad for turn, pad in zip(turns, padding)])
        for start in range(0, max(lengths), 4):
            mx.eval(model(ids[:, start:start + 4], cache=batch))
        for c in batch:
            c.finalize()

    if prefill == "right":
        append_padded(prompts)
    elif prefill == "left":
        # Exercise the convolution as well as the previous-token value path.
        for layer in model.layers[::2]:
            layer.self_attn.qkv.temp = mx.ones_like(layer.self_attn.qkv.temp)
        padding = [0, len(prompts[0]) - len(prompts[1])]
        for c in batch[::2]:
            c[0].prepare(left_padding=padding)
        ids = mx.array([prompts[0], [0] * padding[1] + prompts[1]])
        for start in range(0, ids.shape[1], 5):
            mx.eval(model(ids[:, start:start + 5], cache=batch))
    for turn in range(2):
        if turn:
            # Reverse which row finishes first. Some pieces are all padding for it.
            follow_up = [[51], list(range(60, 71))]
            append_padded(follow_up)
            for prompt, extra in zip(prompts, follow_up):
                prompt.extend(extra)
        for step in range(3):
            tokens = [[20 + step], [40 + step]]
            actual = model(mx.array(tokens), cache=batch)
            for i, prompt in enumerate(prompts):
                prompt.extend(tokens[i])
                expected = model(mx.array([prompt]))
                assert mx.allclose(actual[i, -1], expected[0, -1], atol=1e-5, rtol=1e-5)
