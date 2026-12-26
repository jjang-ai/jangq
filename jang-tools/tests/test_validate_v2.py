"""``jang validate`` / ``jang inspect`` on the v2 bundles the pipeline writes."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.format.v2_check import check_v2_bundle
from jang_tools.pipeline.janght_builder import convert_model_janght

INDEX = "model.safetensors.index.json"


def _run(cmd: str, bundle: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "jang_tools", cmd, str(bundle)], capture_output=True, text=True, check=False)


@pytest.fixture()
def bundle(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    pre = "model.layers.0."
    save_file(
        {
            pre + "mlp.gate_proj.weight": rng.standard_normal((64, 128)).astype(np.float16),
            pre + "mlp.up_proj.weight": rng.standard_normal((64, 128)).astype(np.float16),
            pre + "mlp.down_proj.weight": rng.standard_normal((128, 64)).astype(np.float16),
            pre + "input_layernorm.weight": np.ones(128, np.float16),
        },
        str(src / "model.safetensors"),
    )
    specs = {
        pre + "mlp.gate_proj.weight": {"mode": "jangt", "kbits": 3.0},
        pre + "mlp.up_proj.weight": {"mode": "jangt", "kbits": 3.0},
        pre + "mlp.down_proj.weight": {"mode": "jangtq2", "bits": 3},
        pre + "input_layernorm.weight": {"mode": "keep"},
    }
    out = tmp_path / "out"
    convert_model_janght(src, out, {"tensor_specs": specs}, device="cpu", shard_gib=1e-6)
    return out


def test_good_bundle_is_valid(bundle):
    summary, problems = check_v2_bundle(bundle)
    assert problems == []
    assert summary["quantized_modules"] == {"JANGH": 1, "JANGT": 2}
    for cmd in ("validate", "inspect"):
        r = _run(cmd, bundle)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "JANGT modules: 2" in r.stdout
    assert "VALID" in _run("validate", bundle).stdout


def _truncate(b: Path) -> None:
    p = sorted(b.glob("model-*.safetensors"))[-1]
    p.write_bytes(p.read_bytes()[:-1])


def _cut_header(b: Path) -> None:
    p = sorted(b.glob("model-*.safetensors"))[-1]
    p.write_bytes(p.read_bytes()[:20])


def _delete_shard(b: Path) -> None:
    sorted(b.glob("model-*.safetensors"))[0].unlink()


def _leftover_shard(b: Path) -> None:
    save_file({"old.weight": np.zeros(4, np.float32)}, str(b / "model-00009-of-00009.safetensors"))


def _drop(b: Path, suffix: str, *, from_index: bool) -> None:
    index = json.loads((b / INDEX).read_text())
    key = next(k for k in index["weight_map"] if k.endswith(suffix))
    shard = b / index["weight_map"][key]
    tensors = load_file(str(shard))
    del tensors[key]
    save_file(tensors, str(shard))
    if from_index:
        del index["weight_map"][key]
        (b / INDEX).write_text(json.dumps(index))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_truncate, "wrong size"),
        (_cut_header, "truncated"),
        (_delete_shard, "missing from disk"),
        (_leftover_shard, "left by an earlier run"),
        (lambda b: _drop(b, ".weight", from_index=False), "not in the shard the index gives"),
        (lambda b: _drop(b, ".jt_su", from_index=True), "without their companion tensors"),
        (lambda b: _drop(b, ".tq2_scales", from_index=True), "without their companion tensors"),
    ],
)
def test_damaged_bundle_is_refused(bundle, damage, message):
    damage(bundle)
    r = _run("validate", bundle)
    assert r.returncode == 1
    assert "ERROR" in r.stdout and message in r.stdout


def test_damage_reports_only_the_damage(bundle):
    _delete_shard(bundle)
    _, problems = check_v2_bundle(bundle)
    assert len(problems) == 1


@pytest.mark.parametrize("damage", ["scales", "biases", "shape", "group_size", "bits"])
def test_validate_affine_group_layout(tmp_path, damage):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    base = "model.layers.0.mlp.up_proj"
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128}))
    w = np.random.default_rng(0).standard_normal((64, 128)).astype(np.float16)
    save_file({base + ".weight": w}, str(src / "model.safetensors"))
    spec = {"mode": "affine", "bits": 4, "group_size": 64}
    convert_model_janght(src, out, {"tensor_specs": {base + ".weight": spec}},
                         device="cpu", shard_gib=1e-6)
    assert check_v2_bundle(out)[1] == []

    if damage in ("scales", "biases"):
        _drop(out, "." + damage, from_index=True)
    elif damage == "shape":
        key = base + ".scales"
        shard = out / json.loads((out / INDEX).read_text())["weight_map"][key]
        tensors = load_file(str(shard))
        tensors[key] = tensors[key][:, :1].copy()
        save_file(tensors, str(shard))
    else:
        config = json.loads((out / "config.json").read_text())
        config["quantization"][base][damage] //= 2
        (out / "config.json").write_text(json.dumps(config))
    result = _run("validate", out)
    assert result.returncode == 1 and base in result.stdout, result.stdout
