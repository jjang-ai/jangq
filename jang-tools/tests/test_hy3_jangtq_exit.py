"""A finished Hy3 JANGTQ conversion passes its own check and exits with 0."""

import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file


def test_conversion_ends_cleanly(tmp_path):
    pytest.importorskip("mlx.core")
    from jang_tools.capabilities import verify_directory

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    names = ["lm_head.weight"] + [f"model.layers.0.self_attn.{p}_proj.weight" for p in "qkvo"]
    names += [f"model.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(2) for p in ("gate", "up", "down")]
    shard = "model-00001-of-00001.safetensors"
    save_file({n: np.random.default_rng(0).standard_normal((64, 64)).astype(np.float32) for n in names}, str(src / shard))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(names, shard)}))
    config = {"model_type": "hy_v3", "num_hidden_layers": 1, "hidden_size": 64, "intermediate_size": 64,
              "moe_intermediate_size": 64, "num_experts": 2}
    (src / "config.json").write_text(json.dumps(config))

    cmd = [sys.executable, "-m", "jang_tools.convert_hy3_jangtq", str(src), str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-3000:]
    assert verify_directory(out)[0]
