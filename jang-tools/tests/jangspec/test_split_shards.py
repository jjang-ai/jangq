"""Safetensors may shard an expert's scales separately from its weights."""

import json

import numpy as np
from safetensors.numpy import load_file, save_file

from jang_tools.jangspec.builder import JangSpecBuilder
from jang_tools.jangspec.reader import JangSpecReader


def test_expert_triples_follow_weight_map(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    weight_map = {}
    expected = {}
    for suffix, width, dtype in (("weight", 8, np.uint32), ("scales", 1, np.float16),
                                 ("biases", 1, np.float16)):
        shard = f"{suffix}.safetensors"
        values = {
            f"layers.0.switch_mlp.{proj}_proj.{suffix}": np.full((2, 64, width), i, dtype)
            for i, proj in enumerate(("gate", "up", "down"), 1)
        }
        save_file(values, tmp_path / shard)
        weight_map.update(dict.fromkeys(values, shard))
        expected.update(values)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    out = tmp_path / "bundle"
    JangSpecBuilder(tmp_path, out, write_streaming=True).build()
    actual = load_file(out / "experts.safetensors")
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value)
    reader = JangSpecReader(out)
    try:
        expert = reader.load_expert(layer_idx=0, expert_id=1)
        np.testing.assert_array_equal(expert.tensors.down[1], expected["layers.0.switch_mlp.down_proj.scales"][1])
    finally:
        reader.close()
