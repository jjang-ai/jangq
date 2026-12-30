"""Retry a conversion in the same Python process after a shard has been saved."""

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools import convert
from jang_tools.loader import _get_v2_weight_files


def test_retry_after_flush(tmp_path, monkeypatch):
    src, out = tmp_path / "model", tmp_path / "pack"
    src.mkdir()
    config = dict(model_type="llama", hidden_size=128, intermediate_size=256,
                  num_hidden_layers=1, num_attention_heads=4, vocab_size=128)
    (src / "config.json").write_text(json.dumps(config))
    proj = "model.layers.0.mlp.up_proj"
    norm = np.arange(128, dtype=np.float16)
    weights = np.random.default_rng(7).normal(size=(256, 128)).astype(np.float16)
    save_file({proj + ".weight": weights, "model.norm.weight": norm}, src / "model.safetensors")
    # Flush the projection early and leave the norm for the final shard.
    monkeypatch.setattr(convert, "_SHARD_FLUSH_BYTES", 1024)

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(convert, "write_jang_v2_model", interrupt)
        with pytest.raises(KeyboardInterrupt):
            convert.convert_model(src, out, profile="JANG_4M", quantization_method="rtn")
    first, = out.glob("model-*-of-NNNNN.safetensors")
    expected = load_file(first)
    assert set(expected) == {proj + suffix for suffix in (".weight", ".scales", ".biases")}
    expected["model.norm.weight"] = norm

    convert.convert_model(src, out, profile="JANG_4M", quantization_method="rtn")
    files = _get_v2_weight_files(out)
    assert len(files) == 2
    actual = {k: v for path in files for k, v in load_file(path).items()}
    assert actual.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])
