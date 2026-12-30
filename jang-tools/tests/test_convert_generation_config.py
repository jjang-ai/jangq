"""A second conversion must not inherit the first model's stop tokens."""

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

pytest.importorskip("mlx.core")
from jang_tools.convert import convert_model


def test_replace_model_without_generation_config(tmp_path):
    out = tmp_path / "pack"
    for name, stops in (("first", [2, 7]), ("second", None)):
        src = tmp_path / name
        src.mkdir()
        config = dict(model_type="llama", hidden_size=128, intermediate_size=256,
                      num_hidden_layers=1, num_attention_heads=4, vocab_size=128,
                      eos_token_id=2)
        (src / "config.json").write_text(json.dumps(config))
        if stops:
            (src / "generation_config.json").write_text(json.dumps({"eos_token_id": stops}))
        weights = np.random.default_rng(42).normal(size=(256, 128)).astype("float16")
        save_file({"model.layers.0.mlp.up_proj.weight": weights}, src / "model.safetensors")
        convert_model(src, out, profile="JANG_4M", quantization_method="rtn")
        live = out / "generation_config.json"
        if stops:
            assert json.loads(live.read_text())["eos_token_id"] == stops
            original = live.read_bytes()
        else:
            assert not live.exists()
            assert json.loads((out / "config.json").read_text())["eos_token_id"] == 2
            backup, = out.glob("generation_config.json.*.leftover")
            assert backup.read_bytes() == original
