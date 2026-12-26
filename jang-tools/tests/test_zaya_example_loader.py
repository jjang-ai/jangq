"""Exercise the example loader through quantization inference on CPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file


def test_zaya_example_infers_affine_shape(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from examples.runtimes.loaders import load_zaya

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "zaya"}))
    save_file({
        "proj.weight": np.zeros((2, 10), np.uint32),
        "proj.scales": np.ones((2, 1), np.float16),
        "proj.biases": np.zeros((2, 1), np.float16),
    }, tmp_path / "model.safetensors")

    def load_model(path, *, model_config, lazy, strict):
        assert model_config["quantization"]["proj"] == {"bits": 5, "group_size": 64}
        return SimpleNamespace(), model_config

    monkeypatch.setattr(load_zaya, "register_mlx_lm_zaya", lambda: None)
    monkeypatch.setattr(load_zaya, "load_model", load_model)
    monkeypatch.setattr(load_zaya, "load_tokenizer", lambda *args, **kwargs: None)
    load_zaya.load_zaya_model(tmp_path, lazy=True)
