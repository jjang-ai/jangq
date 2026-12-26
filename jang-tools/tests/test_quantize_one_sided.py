"""A bounded zero point needs a quantization range that includes zero."""

import numpy as np
import pytest

from jang_tools.quantize import (
    dequantize_tensor, quantize_block_mse, quantize_block_rtn, quantize_tensor,
)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("method", ["rtn", "mse"])
def test_one_sided_groups_survive_packing(bits, method):
    ramp = np.linspace(1.5, 2, 64, dtype=np.float32)
    const = np.full_like(ramp, 1.25)
    mixed = np.tile(np.array([-1, 0, 1, 2], dtype=np.float32), 16)
    weights = np.stack([ramp, -ramp, const, -const, const * 0, mixed])
    alloc = np.full(len(weights), bits, dtype=np.uint8)
    packed = quantize_tensor(weights, alloc, block_size=64, method=method)
    restored = dequantize_tensor(packed, block_size=64)
    np.testing.assert_allclose(restored[2:5], weights[2:5], atol=0.002)
    for actual, expected in zip(restored, weights):
        # A full-range grid including zero is always available to the MSE search.
        bound = np.ptp(np.append(expected, 0)) / (2 * ((1 << bits) - 1))
        assert np.sqrt(np.mean((actual - expected) ** 2)) <= bound + 0.002


@pytest.mark.parametrize("quantize", [quantize_block_rtn, quantize_block_mse])
def test_scalar_groups(quantize):
    for sign in (-1, 1):
        x = sign * np.linspace(1.5, 2, 64, dtype=np.float32)
        q, scale, zero = quantize(x, 4)
        restored = (q.astype(np.float32) - zero) * scale
        assert np.sqrt(np.mean((restored - x) ** 2)) <= 1 / 15
