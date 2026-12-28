"""MXTQ conversion must produce a usable sidecar or report a failed command."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

pytest.importorskip("mlx.core")
from jang_tools.turboquant.codebook import compute_codebook
from jang_tools.turboquant.rotation import generate_random_signs


def _convert(src, out):
    return subprocess.run([sys.executable, "-m", "jang_tools.convert_mxtq"],
                          env=dict(os.environ, JANG_SRC=str(src), JANG_OUT=str(out)),
                          text=True, capture_output=True, timeout=60)


@pytest.mark.parametrize("case", ["fresh", "old_seed", "blocked", "attention_only"])
def test_mxtq_sidecar(tmp_path, case):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    config = dict(model_type="glm_moe_dsa", num_hidden_layers=1, hidden_size=128,
                  moe_intermediate_size=64, n_routed_experts=2)
    (src / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(4)
    weights = {"model.layers.0.self_attn.indexer.wk.weight": rng.normal(size=(128, 128)).astype("f2")}
    for i in range(0 if case == "attention_only" else 2):
        for proj in ("gate", "up", "down"):
            shape = (128, 64) if proj == "down" else (64, 128)
            key = f"model.layers.0.mlp.experts.{i}.{proj}_proj.weight"
            weights[key] = rng.normal(size=shape).astype("f2")
    save_file(weights, src / "model-00001-of-00001.safetensors")

    sidecar = out / "jangtq_runtime.safetensors"
    if case == "blocked":
        sidecar.mkdir(parents=True)
    elif case == "old_seed":
        previous = _convert(src, out)
        assert previous.returncode == 0, previous.stderr
        old = json.loads((out / "config.json").read_text())["jang"]
        (out / "jang_config.json").write_text(json.dumps(dict(old, mxtq_seed=17)))

    result = _convert(src, out)
    if case == "blocked":
        assert result.returncode != 0, result.stdout
        assert "sidecar" in result.stderr and "DONE" not in result.stdout
        return
    if case == "attention_only":
        assert result.returncode == 0 and "FAILED" not in result.stdout, result.stdout + result.stderr
        assert not sidecar.exists()
        return
    assert result.returncode == 0 and sidecar.is_file(), result.stdout + result.stderr
    saved = load_file(sidecar)
    settings = json.loads((out / "config.json").read_text())["jang"]
    assert json.loads((out / "jang_config.json").read_text()) == settings
    seed = settings["mxtq_seed"]
    for width in (64, 128):
        signs = np.asarray(generate_random_signs(width, seed=seed))
        np.testing.assert_array_equal(saved[f"signs.{width}.{seed}"], signs)
        codebook = np.asarray(compute_codebook(width, 2), dtype=np.float32)
        np.testing.assert_array_equal(saved[f"codebook.{width}.2"], codebook)
