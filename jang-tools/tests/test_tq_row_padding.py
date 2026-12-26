"""TurboQuant stores whole words per row, even at three bits."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from jang_tools.turboquant.linear import (
    TurboQuantLinear, TurboQuantSwitchLinear, tq_quantize_experts,
)


@pytest.mark.parametrize("bits,width", [(3, 1536), (3, 2048), (3, 4096), (3, 320), (4, 2048)])
def test_expert_rows_match_dense_forward(bits, width):
    rng = np.random.default_rng(17)
    w = rng.standard_normal((2, 8, width), dtype=np.float32)
    x = mx.array(rng.standard_normal((32, width), dtype=np.float32))
    data = tq_quantize_experts(w, bits=bits)
    switch = TurboQuantSwitchLinear(width, 8, 2, bits=bits)
    assert data["packed"].shape == switch.packed.shape
    switch.packed, switch.norms = mx.array(data["packed"]), mx.array(data["norms"])
    indices = mx.broadcast_to(mx.array([0, 1]), (1, 32, 2))
    outputs = switch(x[None], indices)
    for expert in range(2):
        dense = TurboQuantLinear(width, 8, bits=bits)
        dense.packed, dense.norms = switch.packed[expert], switch.norms[expert]
        y = np.array(dense(x))
        np.testing.assert_array_equal(np.array(outputs[0, :, expert]), y)
        ref = np.array(x @ mx.array(w[expert]).T)
        assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 0.28
