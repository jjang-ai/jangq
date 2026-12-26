import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from jang_tools.dsv41.calib_requant import GROUP_SIZE, PLAIN_ALPHAS, imatrix_affine  # noqa: E402


def _inputs():
    rng = np.random.default_rng(0)
    w = mx.array(rng.standard_t(3, (64, 128)).astype(np.float32)).astype(mx.bfloat16)
    return w, mx.array(rng.random(128).astype(np.float32))


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_plain_is_exactly_mlx_affine(bits):
    w, imp = _inputs()
    got = imatrix_affine(w, imp, bits, PLAIN_ALPHAS)[:3]
    for g, want in zip(got, mx.quantize(w, group_size=GROUP_SIZE, bits=bits)):
        assert mx.array_equal(g, want).item()


def test_default_still_searches_clip_strengths():
    w, imp = _inputs()
    packed = imatrix_affine(w, imp, 2)[0]
    assert not mx.array_equal(packed, mx.quantize(w, group_size=GROUP_SIZE, bits=2)[0]).item()
