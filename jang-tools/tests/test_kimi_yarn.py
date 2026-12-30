"""K2.6 applies YaRN even to short prompts used for pruning."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from jang_tools.kimi_prune.layer_forward import KimiCfg, mla_attention, precompute_rope_cos_sin


YARN = dict(type="yarn", factor=64.0, original_max_position_embeddings=4096,
            beta_fast=32.0, beta_slow=1.0, mscale=1.0, mscale_all_dim=1.0)


def test_kimi_yarn_frequencies():
    cos, sin = precompute_rope_cos_sin(64, 513, 50000.0, torch.device("cpu"), torch.float32, YARN)
    # With theta 50000 the transition runs from pair 8 through pair 20.
    # Equal mscale values leave the rotary amplitude at one.
    inv = 1.0 / (50000.0 ** (torch.arange(32).float() / 32))
    inv[8:21] *= torch.linspace(1.0, 1 / 64, 13)
    inv[21:] /= 64
    angles = torch.outer(torch.arange(513).float(), inv)
    torch.testing.assert_close(cos, angles.cos(), atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(sin, angles.sin(), atol=5e-6, rtol=1e-5)


def test_kimi_yarn_scales_the_whole_attention_score():
    cfg = KimiCfg(hidden_size=32, num_attention_heads=2, num_key_value_heads=2,
                  q_lora_rank=16, kv_lora_rank=16, rope_scaling=YARN)
    rng = torch.Generator().manual_seed(38)

    def weight(rows, cols):
        return torch.randn(rows, cols, generator=rng) / cols**0.5

    x = torch.randn(1, 64, 32, generator=rng)
    cos, sin = precompute_rope_cos_sin(64, 64, cfg.rope_theta, x.device, x.dtype, YARN)
    weights = dict(q_a_proj=weight(16, 32), q_a_layernorm=torch.ones(16),
                   q_b_proj=weight(2 * 192, 16), kv_a_proj_with_mqa=weight(16 + 64, 32),
                   kv_a_layernorm=torch.ones(16), kv_b_proj=weight(2 * 256, 16),
                   o_proj=weight(32, 2 * 128))
    got = mla_attention(x, cfg=cfg, cos=cos, sin=sin, **weights)
    # Apply the Transformers K2.6 score multiplier to the queries instead.
    weights["q_b_proj"] *= 2.004739701682487
    expected = mla_attention(x, cfg=replace(cfg, rope_scaling=None), cos=cos, sin=sin, **weights)
    torch.testing.assert_close(got, expected, atol=5e-6, rtol=1e-5)
