"""The scale refit next to outlier columns must use the true energy of what the codes have to reproduce."""

import pytest

torch = pytest.importorskip("torch")

from jang_tools.jangt.cuda_encode import encode_jangt_matrix_torch
from jang_tools.pipeline import mismatch_gptq


def test_refit_energies_obey_cauchy_schwarz(monkeypatch):
    torch.manual_seed(0)
    K = 256
    x = torch.randn(1000, K)
    x[:, :4] *= 15  # these become outlier columns
    x += 0.05 * x[:, :1]  # and are correlated with all the others
    H = x.T @ x / len(x)
    seen = []
    blend = mismatch_gptq.blend_variance_scale_torch

    def watched(ww, wc, qq, **kwargs):
        seen.append((ww, wc, qq))
        return blend(ww, wc, qq, **kwargs)

    monkeypatch.setattr(mismatch_gptq, "blend_variance_scale_torch", watched)
    enc = encode_jangt_matrix_torch(torch.randn(16, K), H, kbits=3.0, max_outliers=8, use_col_scale=True)
    assert len(enc["out_cols"]) and len(seen) > 1
    # <w, q>^2 <= <w, w> <q, q>, for any w and q; 1e-3 is room for float32
    for ww, wc, qq in seen:
        assert bool((wc**2 <= ww * qq * (1 + 1e-3)).all()), float((wc**2 / (ww * qq)).max())
