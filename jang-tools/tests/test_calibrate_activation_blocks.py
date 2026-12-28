"""Each flat weight block should use the inputs to exactly those weights."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import load_file

from jang_tools.calibrate import calibrate_with_activations


def _load_layer(monkeypatch, backend, x, w):
    rows, width = w.shape
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        nn = pytest.importorskip("mlx.nn")

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.up_proj = nn.Linear(width, rows, bias=False)
                self.up_proj.weight = mx.array(w)
                self.unused = nn.Linear(width, rows, bias=False)
                self.unused.weight = mx.ones((rows, width))

            def __call__(self, ids):
                return self.up_proj(mx.array(x)[ids])

        tok = SimpleNamespace(encode=lambda text: [0, 1])
        monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=lambda path: (Model(), tok)))
    else:
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.up_proj = torch.nn.Linear(width, rows, bias=False)
                self.up_proj.weight.data.copy_(torch.from_numpy(w))
                self.unused = torch.nn.Linear(width, rows, bias=False)
                self.unused.weight.data.fill_(1)

            def forward(self, input_ids):
                return self.up_proj(torch.from_numpy(x)[input_ids])

        def tokenize(text, **kwargs):
            return {"input_ids": torch.tensor([[0, 1]])}

        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda path: tokenize),
        ))


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("rows,width,size", [(8, 576, 128), (3, 96, 64), (4, 128, 64)])
def test_activation_scores_follow_flat_weights(tmp_path, monkeypatch, backend, rows, width, size):
    cfg = dict(model_type="llama", hidden_size=width, num_hidden_layers=1)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    x = np.arange(1, width + 1, dtype=np.float32)[None, :] * np.array([[1], [-2]], np.float32)
    w = np.random.default_rng(7).standard_normal((rows, width)).astype(np.float32)
    _load_layer(monkeypatch, backend, x, w)
    dest = tmp_path / "scores.safetensors"
    calibrate_with_activations(tmp_path, ["two tokens"], backend=backend, block_size=size, output_path=dest)

    norms = np.sqrt((x * x).mean(axis=0))
    inputs = np.tile(norms, rows)
    expected = np.array([
        inputs[i:i+size].mean() * np.abs(w.ravel()[i:i+size]).mean()
        for i in range(0, w.size, size)
    ])
    saved = load_file(dest)
    # An unused projection falls back to variance. Its constant tail has none.
    np.testing.assert_array_equal(saved["unused.importance"], np.zeros_like(expected))
    np.testing.assert_allclose(saved["up_proj.act_norms"], norms, rtol=1e-6)
    np.testing.assert_allclose(saved["up_proj.importance"], expected / expected.max(), rtol=1e-6)
