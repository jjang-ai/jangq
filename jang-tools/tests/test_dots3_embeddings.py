"""Prepared prompt embeddings should give the same reply as the prompt IDs."""
import json

import pytest

mx = pytest.importorskip("mlx.core")
from jang_tools.dots3.model import BundleModel


@pytest.fixture
def model(tmp_path):
    geom = dict(num_attention_heads=2, q_lora_rank=16, kv_lora_rank=16,
                qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16, rope_theta=10000)
    config = dict(hidden_size=32, num_hidden_layers=2, vocab_size=96, rms_norm_eps=1e-6,
                  intermediate_size=64, first_k_dense_replace=2, n_routed_experts=4,
                  num_experts_per_tok=2, moe_intermediate_size=32,
                  layer_types=["sliding_attention", "full_attention"], **geom)
    config.update({"swa_" + key: value for key, value in geom.items()})
    mx.random.seed(34)

    def weight(rows, cols):
        return mx.random.normal((rows, cols)) / cols**0.5

    raw = {"model.embed_tokens.weight": weight(96, 32), "lm_head.weight": weight(96, 32),
           "model.norm.weight": mx.ones(32)}
    for i in range(2):
        p = f"model.layers.{i}."
        raw[p + "input_layernorm.weight"] = mx.ones(32)
        raw[p + "post_attention_layernorm.weight"] = mx.ones(32)
        for name, shape in dict(q_a_proj=(16, 32), q_b_proj=(32, 16),
                                kv_a_proj_with_mqa=(24, 32), kv_b_proj=(48, 16),
                                o_proj=(32, 32), g_proj=(2, 32)).items():
            raw[p + f"self_attn.{name}.weight"] = weight(*shape)
        for name, width in dict(q_a=16, kv_a=16, k_rope_only=8).items():
            raw[p + f"self_attn.{name}_layernorm.weight"] = mx.ones(width)
        for name in ("gate", "up", "down"):
            raw[p + f"mlp.{name}_proj.weight"] = weight(32, 64) if name == "down" else weight(64, 32)
    shard = "model.safetensors"
    mx.save_safetensors(str(tmp_path / shard), raw)
    (tmp_path / (shard + ".index.json")).write_text(json.dumps({"weight_map": dict.fromkeys(raw, shard)}))
    (tmp_path / "config.json").write_text(json.dumps(config))
    return BundleModel(tmp_path, verbose=False)


@pytest.mark.parametrize("stop", [None, 0, 3])
def test_prefill_once(model, stop):
    ids = [75, 24, 10, 27, 37, 73, 41, 9, 30, 54, 73, 65, 89]
    x = model.embed[mx.array([ids])]
    expected = model.generate(ids, max_new=5, eos=(), verbose=False)
    eos = () if stop is None else (99, expected[stop])
    if stop is not None:
        expected = expected[:expected.index(expected[stop]) + 1]
    assert model.generate_from_embeds(x, max_new=5, eos=eos, verbose=False) == expected


def test_multiple_replies_from_embeddings(model):
    for ids in ([7, 5, 2], list(range(1, 19)), [9, 4, 2, 1, 4, 4]):
        x = model.embed[mx.array([ids])]
        expected = model.generate(ids, max_new=8, eos=(), verbose=False)
        assert model.generate_from_embeds(x, max_new=8, eos=(), verbose=False) == expected
