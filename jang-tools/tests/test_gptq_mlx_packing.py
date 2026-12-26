"""GPTQ must pack codes in the layout MLX reads, at every bit width."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from jang_tools.gptq_mlx import _pack_uint32, gptq_quantize_fast_with_hinv  # noqa: E402


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64])
def test_packed_codes_read_back_through_mlx(bits, group_size):
    codes = np.random.default_rng(bits).integers(0, 2**bits, (5, 192)).astype(np.int32)
    ones = mx.ones((5, 192 // group_size))
    back = mx.dequantize(
        mx.array(_pack_uint32(codes, bits, 192)), ones, mx.zeros_like(ones), group_size=group_size, bits=bits
    )
    assert np.array_equal(np.array(back), codes)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_gptq_output_decodes_close_to_the_weight(bits):
    w = np.random.default_rng(0).standard_normal((16, 128)).astype(np.float32)
    # An identity Hessian feeds no error forward, so the result must be as good as plain rounding.
    packed, scales, biases = gptq_quantize_fast_with_hinv(w, np.eye(128), bits=bits, group_size=64)
    plain = mx.quantize(mx.array(w), group_size=64, bits=bits)
    assert packed.shape == plain[0].shape

    def error(q, s, b):
        back = mx.dequantize(mx.array(q), mx.array(s), mx.array(b), group_size=64, bits=bits)
        return float(np.linalg.norm(np.array(back.astype(mx.float32)) - w))

    assert error(packed, scales, biases) < 1.25 * error(*plain)
