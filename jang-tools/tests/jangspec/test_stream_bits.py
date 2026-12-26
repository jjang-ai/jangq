"""A v1 expert blob cannot describe projections of different bit widths."""

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.jangspec.builder import JangSpecBuilder
from jang_tools.jangspec.reader import JangSpecReader


def test_mixed_expert_widths_are_not_mislabeled(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"group_size": 64}}))
    tensors = {}
    for proj, bits in (("gate", 4), ("up", 4), ("down", 2)):
        base = f"layers.0.switch_mlp.{proj}_proj"
        tensors[base + ".weight"] = np.zeros((2, 64, 2 * bits), np.uint32)
        tensors[base + ".scales"] = np.ones((2, 64, 1), np.float16)
        tensors[base + ".biases"] = np.zeros((2, 64, 1), np.float16)
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(tensors, "model.safetensors"),
    }))
    out = tmp_path / "bundle"
    JangSpecBuilder(tmp_path, out).build()
    fat = load_file(out / "experts.safetensors")
    assert fat["layers.0.switch_mlp.down_proj.weight"].shape == (2, 64, 4)

    with pytest.raises(ValueError, match="mixed.*bits"):
        JangSpecBuilder(tmp_path, out, write_streaming=True).build()


@pytest.mark.parametrize("own", ["gate", "down"])
def test_own_group_size_is_not_another_bit_width(tmp_path, own):
    """All three have 4 bits, but one projection is grouped by 64 instead of 128."""
    quantization = {"group_size": 128, "bits": 4}
    tensors = {}
    for proj in ("gate", "up", "down"):
        base = f"layers.0.switch_mlp.{proj}_proj"
        groups = 2 if proj == own else 1
        if proj == own:
            quantization[base] = {"group_size": 64, "bits": 4}
        tensors[base + ".weight"] = np.zeros((2, 128, 16), np.uint32)
        tensors[base + ".scales"] = np.ones((2, 128, groups), np.float16)
        tensors[base + ".biases"] = np.zeros((2, 128, groups), np.float16)
    (tmp_path / "config.json").write_text(json.dumps({"quantization": quantization}))
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(tensors, "model.safetensors"),
    }))
    JangSpecBuilder(tmp_path, tmp_path / "bundle", write_streaming=True).build()
    reader = JangSpecReader(tmp_path / "bundle")
    try:
        assert reader.load_expert(0, 0).bits == 4
    finally:
        reader.close()
