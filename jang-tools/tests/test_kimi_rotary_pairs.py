"""Kimi stores each rotary pair in adjacent query and key channels."""

import pytest

torch = pytest.importorskip("torch")

from jang_tools.kimi_prune.layer_forward import apply_rope, precompute_rope_cos_sin


def test_kimi_rotary_scores_with_shared_keys():
    # K2.6 uses 64 rotary channels. MLA expands one key across all heads.
    rng = torch.Generator().manual_seed(43)
    q = torch.randn(1, 64, 2, 64, generator=rng)
    k = torch.randn(1, 64, 1, 64, generator=rng).expand_as(q)
    cos, sin = precompute_rope_cos_sin(
        64, 64, 50000.0, q.device, q.dtype,
        scaling=dict(type="yarn", factor=64.0, original_max_position_embeddings=4096,
                     beta_fast=32.0, beta_slow=1.0, mscale=1.0, mscale_all_dim=1.0),
    )

    # Compare all position pairs, independent of how the frequencies were made.
    phase = torch.complex(cos, sin)[None, :, None, :]
    q_ref = torch.view_as_complex(q.unflatten(-1, (32, 2))) * phase
    k_ref = torch.view_as_complex(k.unflatten(-1, (32, 2))) * phase
    expected = torch.einsum("bthd,bshd->bhts", q_ref, k_ref.conj()).real
    scores = torch.einsum("bthd,bshd->bhts", apply_rope(q, cos, sin), apply_rope(k, cos, sin))
    torch.testing.assert_close(scores, expected, atol=2e-5, rtol=1e-5)
