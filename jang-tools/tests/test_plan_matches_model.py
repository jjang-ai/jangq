"""A plan made for another checkpoint must not silently produce an unquantized bundle."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


def _model(root: Path, prefix: str) -> Path:
    src = root / prefix.replace(".", "_")
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    save_file(
        {
            f"{prefix}.layers.0.input_layernorm.weight": np.ones(128, dtype=np.float16),
            f"{prefix}.layers.0.mlp.gate_proj.weight": rng.standard_normal((128, 128)).astype(np.float16),
            f"{prefix}.layers.0.mlp.down_proj.weight": rng.standard_normal((128, 128)).astype(np.float16),
        },
        str(src / "model-00001-of-00001.safetensors"),
    )
    return src


def test_plan_for_another_model_is_refused(tmp_path):
    a, b = _model(tmp_path, "model"), _model(tmp_path, "language_model.model")
    with pytest.raises(ValueError, match="no entry for 2 weight"):
        convert_model_janght(b, tmp_path / "out", plan_model_janght(a, mode="affine", target_bpw=4.5), device="cpu")


def test_explicit_keep_and_plan_for_a_larger_model(tmp_path):
    src = _model(tmp_path, "model")
    plan = plan_model_janght(src, mode="affine", target_bpw=4.5)
    plan["tensor_specs"]["model.layers.0.mlp.gate_proj.weight"] = {"mode": "keep"}
    plan["tensor_specs"]["model.layers.1.mlp.gate_proj.weight"] = {"mode": "affine", "bits": 4, "group_size": 64}
    assert convert_model_janght(src, tmp_path / "out", plan, device="cpu")["num_quantized_modules"] == 1


def test_cli_warns_when_target_is_too_small(tmp_path):
    src = _model(tmp_path, "model")
    r = subprocess.run(
        [sys.executable, "-m", "jang_tools", "affine", str(src), "-o", str(tmp_path / "o"), "--target-bpw", "0.5", "--device", "cpu", "--json"],
        capture_output=True, text=True, check=True,
    )
    assert "below the smallest allowed mix" in r.stderr
    assert json.loads(r.stdout)["whole_model_bpw"] > 0.5
