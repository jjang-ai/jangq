import mlx.core as mx
import pytest

from jang_tools.dots3.config import AttnGeom
from jang_tools.dots3.ops import mla_attention


@pytest.mark.parametrize("window", [8, 513, 1, None])
def test_decode_matches_full_attention_across_window(window):
    mx.random.seed(17)
    geom = AttnGeom(2, 16, 16, 8, 8, 16, 10000.0, "headwise", window)
    weights = {
        "q_a_layernorm": mx.ones(16),
        "kv_a_layernorm": mx.ones(16),
        "k_rope_only_layernorm": mx.ones(8),
    }
    for name, shape in {
        "q_a_proj": (16, 32), "q_b_proj": (32, 16),
        "kv_a_proj_with_mqa": (24, 32), "kv_b_proj": (48, 16),
        "g_proj": (2, 32), "o_proj": (32, 32),
    }.items():
        weights[name] = mx.random.normal(shape) / shape[1] ** 0.5

    length = window or 8
    x = mx.random.normal((1, length + 8, 32))
    expected = mla_attention(x, weights, geom, 1e-6, True, True)
    cache = {}
    start = 0
    # Fill the window, decode twice, then append a second turn and decode.
    for size in (length, 1, 1, 5, 1):
        end = start + size
        actual = mla_attention(x[:, start:end], weights, geom, 1e-6, True, True,
                               cache=cache)
        assert mx.allclose(actual, expected[:, start:end], atol=1e-5, rtol=1e-5)
        start = end
