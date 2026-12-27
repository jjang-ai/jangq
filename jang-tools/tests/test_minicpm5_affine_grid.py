"""The BF16 rounding baseline must retain MLX's original codes."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from jang_tools.minicpm5.grids import make_grid  # noqa: E402


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_affine_rtn_matches_mlx(bits, group_size):
    rng = np.random.default_rng(11)
    with mx.stream(mx.cpu):
        w = mx.array(rng.standard_normal((16, 512)).astype(np.float32)).astype(mx.bfloat16)
        x = mx.array(rng.standard_normal((4, 512)).astype(np.float32)).astype(mx.bfloat16)
        source = np.asarray(w.astype(mx.float32))
        grid = make_grid(source, "affine", group_size, bits)
        emitted = grid.emit("proj", grid.rtn_codes(source))
        actual = tuple(emitted[f"proj.{key}"] for key in ("weight", "scales", "biases"))
        expected = mx.quantize(w, group_size=group_size, bits=bits)

        # Adjacent codes can dequantize to the same BF16 weight but give
        # different products in the runtime's quantized matmul.
        def project(params):
            return mx.quantized_matmul(x, *params, transpose=True, group_size=group_size, bits=bits)

        assert mx.array_equal(project(actual), project(expected)).item()
        for got, ref in zip(actual, expected):
            assert got.dtype == ref.dtype
            assert mx.array_equal(got, ref).item()
