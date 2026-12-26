"""A shard cut off by a kill must be written again on resume, not counted as finished."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.shard_resume import resumable_shards, shard_is_complete


def _shard(path, n=1000):
    save_file({"a.weight": np.arange(n, dtype=np.float32), "b.weight": np.ones(3, np.float32)}, str(path))
    return path


@pytest.mark.parametrize("keep", [0, 5, 40, 200, -1])
def test_cut_off_shard_is_dropped_and_finished_ones_are_kept(tmp_path, keep):
    first = _shard(tmp_path / "model-00001-of-XXXXX.safetensors")
    last = _shard(tmp_path / "model-00002-of-XXXXX.safetensors")
    assert resumable_shards(tmp_path) == [first, last]
    os.truncate(last, keep if keep >= 0 else last.stat().st_size + keep)
    assert not shard_is_complete(last)
    assert resumable_shards(tmp_path) == [first]
    assert not last.exists()


def test_shard_without_tensors_is_complete(tmp_path):
    path = tmp_path / "model-00001-of-XXXXX.safetensors"
    save_file({}, str(path), metadata={"format": "mlx"})
    assert shard_is_complete(path)


HIDDEN, EXPERTS = 64, 2
COMMON = {"num_hidden_layers": 1, "hidden_size": HIDDEN, "intermediate_size": HIDDEN, "moe_intermediate_size": HIDDEN}
ATTENTION = [f"model.layers.0.self_attn.{p}_proj.weight" for p in "qkvo"]
SOURCES = {
    "convert_ling_mxfp4": (
        {"model_type": "bailing_hybrid", "num_experts": EXPERTS},
        ["lm_head.weight", "model.layers.0.attention.dense.weight"]
        + [f"model.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(EXPERTS) for p in ("gate", "up", "down")],
    ),
    "convert_ling_jangtq": (
        {"model_type": "bailing_hybrid", "num_experts": EXPERTS},
        ["lm_head.weight", "model.layers.0.attention.dense.weight"]
        + [f"model.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(EXPERTS) for p in ("gate", "up", "down")],
    ),
    "convert_nemotron_mxfp4": (
        {"model_type": "nemotron_h", "n_routed_experts": EXPERTS, "hybrid_override_pattern": "E"},
        ["lm_head.weight"]
        + [f"backbone.layers.0.mixer.experts.{e}.{p}_proj.weight" for e in range(EXPERTS) for p in ("up", "down")],
    ),
    "convert_nemotron_jangtq": (
        {"llm_config": {**COMMON, "n_routed_experts": EXPERTS, "hybrid_override_pattern": "E"}},
        ["language_model.lm_head.weight"]
        + [
            f"language_model.backbone.layers.0.mixer.experts.{e}.{p}_proj.weight"
            for e in range(EXPERTS)
            for p in ("up", "down")
        ],
    ),
    "convert_hy3_jangtq": (
        {"model_type": "hy_v3", "num_experts": EXPERTS},
        ["lm_head.weight", *ATTENTION]
        + [f"model.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(EXPERTS) for p in ("gate", "up", "down")],
    ),
    "convert_minimax_jangtq": (
        {"model_type": "minimax_m2", "num_local_experts": 32},
        ["lm_head.weight", *ATTENTION]
        + [f"model.layers.0.block_sparse_moe.experts.{e}.{p}.weight" for e in range(32) for p in ("w1", "w2", "w3")],
    ),
    "convert_qwen35_jangtq": (
        {"model_type": "qwen3_5_moe", "num_experts": EXPERTS},
        ["lm_head.weight", *ATTENTION]
        + [f"model.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(EXPERTS) for p in ("gate", "up", "down")],
    ),
}


def _tensors(out):
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert {p.name for p in out.glob("model-*.safetensors")} == set(index.values())
    tensors = {}
    for name in set(index.values()):
        tensors.update(load_file(str(out / name)))
    assert set(tensors) == set(index)
    return tensors


def test_resume_mid_projection(tmp_path):
    pytest.importorskip("mlx.core")
    src, clean, out = tmp_path / "src", tmp_path / "clean", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    config = dict(COMMON, model_type="qwen3_5_moe", num_experts=EXPERTS)
    (src / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(7)
    mlp = "model.language_model.layers.0.mlp.experts."
    weights = {mlp + "gate_up_proj": rng.standard_normal((2, 128, 64), dtype=np.float32),
               mlp + "down_proj": rng.standard_normal((2, 64, 64), dtype=np.float32),
               "lm_head.weight": rng.standard_normal((64, 64), dtype=np.float32)}
    save_file(weights, src / "model-00001-of-00001.safetensors")
    cmd = [sys.executable, "-m", "jang_tools.convert_qwen35_jangtq", str(src)]
    subprocess.run([*cmd, str(clean)], check=True)
    expected = _tensors(clean)

    # The first shard ended after up_proj's codes but before its norms and bit width.
    partial = {k: v for k, v in expected.items() if not k.endswith(("up_proj.tq_norms", "up_proj.tq_bits"))}
    assert len(partial) == len(expected) - 2
    save_file(partial, out / "model-00001-of-XXXXX.safetensors")
    subprocess.run([*cmd, str(out)], check=True)
    actual = _tensors(out)
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value)


def test_finished_shards_are_not_resume_parts(tmp_path):
    pytest.importorskip("mlx.core")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    config, names = SOURCES["convert_ling_jangtq"]
    (src / "config.json").write_text(json.dumps({**COMMON, **config}))
    rng = np.random.default_rng(4)
    save_file({k: rng.standard_normal((64, 64), dtype=np.float32) for k in names},
              src / "model-00001-of-00001.safetensors")
    cmd = [sys.executable, "-m", "jang_tools.convert_ling_jangtq", str(src), str(out)]
    subprocess.run([*cmd, "JANGTQ2"], check=True)
    before = {f.name: f.read_bytes() for f in out.iterdir() if f.is_file()}
    # Lower the flush threshold so this run writes several shards beside the old one.
    small_shards = """
import runpy, sys
def set_limit(frame, event, arg):
    if event == "call" and frame.f_code.co_name == "add_tensor":
        frame.f_globals["MAX_SHARD"] = 4100
        sys.setprofile(None)
sys.setprofile(set_limit)
runpy.run_module("jang_tools.convert_ling_jangtq", run_name="__main__")
"""
    again = subprocess.run([sys.executable, "-c", small_shards, str(src), str(out), "JANGTQ4"],
                           capture_output=True, text=True)
    assert again.returncode and "new directory" in again.stdout + again.stderr
    assert {f.name: f.read_bytes() for f in out.iterdir() if f.is_file()} == before


@pytest.mark.parametrize("converter", SOURCES)
def test_converter_repairs_a_cut_off_shard(tmp_path, converter):
    pytest.importorskip("mlx.core")
    config, names = SOURCES[converter]
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    rng = np.random.default_rng(0)
    shard = "model-00001-of-00001.safetensors"
    save_file({n: rng.standard_normal((HIDDEN, HIDDEN)).astype(np.float32) for n in names}, str(src / shard))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(names, shard)}))
    (src / "config.json").write_text(json.dumps({**COMMON, **config}))

    index = out / "model.safetensors.index.json"

    def run():
        index.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", f"jang_tools.{converter}", str(src), str(out)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert index.exists(), done.stdout[-1500:] + done.stderr[-3000:]

    run()
    want = _tensors(out)
    # Put the folder back to how a kill leaves it: the shard under its working name, half written.
    done = out / shard
    os.truncate(done, done.stat().st_size // 2)
    done.rename(out / "model-00001-of-XXXXX.safetensors")
    run()
    got = _tensors(out)
    assert got.keys() == want.keys()
    for name, value in want.items():
        assert np.array_equal(got[name], value), name
