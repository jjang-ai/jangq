"""Exercise the default build and inspect commands together."""

import argparse
import json

import numpy as np
from safetensors.numpy import save_file

from jang_tools.jangspec.cli import register_subparsers


def test_inspect_default_build(tmp_path, capsys):
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}")
    tensors = {"embed_tokens.weight": np.ones((2, 64), dtype=np.float16)}
    for proj in ("gate", "up", "down"):
        name = f"layers.0.switch_mlp.{proj}_proj"
        tensors[name + ".weight"] = np.zeros((2, 64, 8), dtype=np.uint32)
        tensors[name + ".scales"] = np.ones((2, 64, 1), dtype=np.float16)
        tensors[name + ".biases"] = np.zeros((2, 64, 1), dtype=np.float16)
    save_file(tensors, source / "model.safetensors")
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {k: "model.safetensors" for k in tensors},
    }))

    parser = argparse.ArgumentParser()
    register_subparsers(parser)
    out = str(tmp_path / "model.jangspec")
    build = parser.parse_args(["build", str(source), "--out", out])
    assert build.func(build) == 0
    capsys.readouterr()
    inspect = parser.parse_args(["inspect", out])
    assert inspect.func(inspect) == 0
    assert "experts/layer: 2" in capsys.readouterr().out
