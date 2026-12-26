"""Overwriting a --streaming bundle must not leave the old model's experts next to the new hot core."""

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.jangspec import format as fmt
from jang_tools.jangspec.builder import JangSpecBuilder
from jang_tools.jangspec.reader import JangSpecReader


def test_rebuild_drops_the_old_streaming_experts(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    out = tmp_path / "bundle"

    def build(value, streaming):
        tensors = {"embed_tokens.weight": np.full((2, 64), value, np.float16)}
        for proj in ("gate", "up", "down"):
            base = f"layers.0.switch_mlp.{proj}_proj"
            tensors[base + ".weight"] = np.full((2, 64, 8), value, np.uint32)
            tensors[base + ".scales"] = np.ones((2, 64, 1), np.float16)
            tensors[base + ".biases"] = np.zeros((2, 64, 1), np.float16)
        save_file(tensors, tmp_path / "weights.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": dict.fromkeys(tensors, "weights.safetensors"),
        }))
        JangSpecBuilder(tmp_path, out, write_streaming=streaming).build()

    def read():
        reader = JangSpecReader(out)
        try:
            return reader.load_expert(0, 0).tensors.gate[0][0, 0]
        finally:
            reader.close()

    build(1, True)
    assert read() == 1
    build(2, False)
    assert load_file(out / fmt.HOT_CORE_FILENAME)["embed_tokens.weight"][0, 0] == 2
    assert not list(out.rglob("experts-*.bin"))
    with pytest.raises(FileNotFoundError):
        read()
    build(3, True)
    assert read() == 3
