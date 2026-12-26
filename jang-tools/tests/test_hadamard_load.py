"""Run the converted layers on CPU, including the expert indices at dispatch."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
from mlx.utils import tree_flatten
from mlx_lm.models import llama, qwen3_moe
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models

from jang_tools.allocate import JANG_PROFILES
from jang_tools.convert import convert_model
from jang_tools.loader import load_jang_model


def _roundtrip(tmp_path, profile, *, experts=False, fused=False, split=False):
    cfg = dict(model_type="qwen3_moe" if experts else "llama", hidden_size=128,
               intermediate_size=128 if experts else 2048, num_hidden_layers=1,
               vocab_size=128, num_attention_heads=4, num_key_value_heads=4,
               rms_norm_eps=1e-5, tie_word_embeddings=False)
    if experts:
        cfg.update(num_experts=2, num_experts_per_tok=1, moe_intermediate_size=512,
                   decoder_sparse_step=1, mlp_only_layers=[], head_dim=32,
                   rope_theta=10000, max_position_embeddings=256, norm_topk_prob=True)
    family = qwen3_moe if experts else llama
    mx.random.seed(13)
    original = family.Model(family.ModelArgs(**cfg))
    weights = {k: np.array(w).astype(np.float16)
               for k, w in tree_flatten(original.parameters())}
    if experts:
        prefix = "model.layers.0.mlp."
        parts = {p: weights.pop(prefix + f"switch_mlp.{p}_proj.weight")
                 for p in ("gate", "up", "down")}
        if fused:
            weights[prefix + "experts.gate_up_proj"] = np.concatenate(
                [parts["gate"], parts["up"]], axis=1)
            weights[prefix + "experts.down_proj"] = parts["down"]
        else:
            for p, w in parts.items():
                for i, row in enumerate(w):
                    weights[prefix + f"experts.{i}.{p}_proj.weight"] = row

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(cfg))
    Tokenizer(models.WordLevel({"[UNK]": 0, "ok": 1}, unk_token="[UNK]")).save(
        str(src / "tokenizer.json"))
    (src / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    save_file(weights, str(src / "model.safetensors"))
    convert_model(src, out, profile=profile, hadamard=True, quantization_method="rtn",
                  split_gate_up_quant=split, split_gate_bits=4, split_up_bits=3)
    loaded, _ = load_jang_model(out)
    return original, loaded


def _relative_error(got, expected):
    a, b = np.array(got), np.array(expected)
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("bits", [3, 4, 5, 6, 8])
def test_rotated_mixed_width_forward(tmp_path, monkeypatch, bits):
    profile = f"JANG_{bits}M"
    if profile not in JANG_PROFILES:  # Exercise 5 and 8 using the same real writer.
        monkeypatch.setitem(JANG_PROFILES, profile, (8, bits, bits))
    ref, loaded = _roundtrip(tmp_path, profile)
    down = loaded.model.layers[0].mlp.down_proj
    assert down.bits == bits
    x = mx.random.normal(shape=(16, 2048))
    error = _relative_error(down(x), ref.model.layers[0].mlp.down_proj(x))
    assert error < {3: .30, 4: .15, 5: .08, 6: .04, 8: .012}[bits]
    tokens = mx.array([[1, 2, 3, 4]])
    assert _relative_error(loaded(tokens), ref(tokens)) < .45


@pytest.mark.parametrize("fused, split", [(False, False), (True, False), (True, True)])
def test_rotated_switch_forward(tmp_path, fused, split):
    ref, loaded = _roundtrip(tmp_path, "JANG_4M", experts=True, fused=fused, split=split)
    indices = mx.array([0, 1] * 4)
    for p in ("down_proj", "gate_proj", "up_proj"):
        a, b = [getattr(m.model.layers[0].mlp.switch_mlp, p) for m in (loaded, ref)]
        x = mx.random.normal(shape=(8, 1, b.weight.shape[-1]))
        assert a.bits == (3 if split and p == "up_proj" else 4)
        assert _relative_error(a(x, indices), b(x, indices)) < .30


@pytest.mark.parametrize("bits", [3, 4, 5, 6, 8])
def test_affine_placeholder_width(bits):
    import mlx.nn as nn
    from jang_tools.load_jangtq import _infer_tq_input_features

    q = nn.QuantizedLinear(2048, 4, bits=bits, group_size=64)
    assert _infer_tq_input_features(q) == 2048


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
