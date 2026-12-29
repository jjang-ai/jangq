"""A resumed conversion must not mix parts made with different settings."""

import importlib
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from jang_tools import run_settings

H = 64
COMMON = {"num_hidden_layers": 1, "hidden_size": H, "intermediate_size": H, "moe_intermediate_size": H}
ATTENTION = [f"model.layers.0.self_attn.{p}_proj.weight" for p in "qkvo"]
EXPERTS = [f"model.layers.0.mlp.experts.{e}.{p}_proj.weight" for e in range(2) for p in ("gate", "up", "down")]
LING = ({"model_type": "bailing_hybrid", "num_experts": 2}, ["lm_head.weight", "model.layers.0.attention.dense.weight", *EXPERTS])
NEMOTRON = {**COMMON, "n_routed_experts": 2, "hybrid_override_pattern": "E"}
MIXER = [f"backbone.layers.0.mixer.experts.{e}.{p}_proj.weight" for e in range(2) for p in ("up", "down")]
# converter: (config, tensor names, settings of the first run, other settings)
CONVERTERS = {
    "convert_ling_mxfp4": (*LING, "4", "8"),
    "convert_ling_jangtq": (*LING, "JANGTQ2", "JANGTQ4"),
    "convert_nemotron_mxfp4": ({**NEMOTRON, "model_type": "nemotron_h"}, ["lm_head.weight", *MIXER], "4", "8"),
    "convert_nemotron_jangtq": (
        {"llm_config": NEMOTRON},
        ["language_model.lm_head.weight", *(f"language_model.{n}" for n in MIXER)], "JANGTQ2", "JANGTQ4",
    ),
    "convert_hy3_jangtq": (
        {"model_type": "hy_v3", "num_experts": 2}, ["lm_head.weight", *ATTENTION, *EXPERTS], "JANGTQ2", "JANGTQ4",
    ),
    "convert_minimax_jangtq": (
        {"model_type": "minimax_m2", "num_local_experts": 32},
        ["lm_head.weight", *ATTENTION]
        + [f"model.layers.0.block_sparse_moe.experts.{e}.{p}.weight" for e in range(32) for p in ("w1", "w2", "w3")],
        "JANGTQ2", "JANGTQ4",
    ),
    "convert_qwen35_jangtq": (
        {"model_type": "qwen3_5_moe", "num_experts": 2}, ["lm_head.weight", *ATTENTION, *EXPERTS], "JANGTQ2", "JANGTQ4",
    ),
}
# Runs a converter that dies when it starts to rename its finished shards
STOPPED = """
import pathlib, runpy, sys
def stop(*args): raise KeyboardInterrupt
pathlib.Path.rename = stop
module = sys.argv.pop(1)
runpy.run_module(module, run_name="__main__", alter_sys=True)
"""


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converter_refuses_parts_of_another_profile(tmp_path, converter):
    pytest.importorskip("mlx.core")
    config, names, first, other = CONVERTERS[converter]
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    rng = np.random.default_rng(0)
    shard = "model-00001-of-00001.safetensors"
    save_file({n: rng.standard_normal((H, H)).astype(np.float32) for n in names}, str(src / shard))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(names, shard)}))
    (src / "config.json").write_text(json.dumps({**COMMON, **config}))
    index, module = out / "model.safetensors.index.json", f"jang_tools.{converter}"

    def run(setting, *how):
        return subprocess.run([sys.executable, *how, module, str(src), str(out), setting], capture_output=True, text=True)

    run(first, "-c", STOPPED)
    parts = {p.name: p.read_bytes() for p in out.glob("model-*-of-XXXXX.safetensors")}
    assert parts and not index.exists()

    refused = run(other, "-m")
    assert refused.returncode != 0 and "other settings" in refused.stdout + refused.stderr
    assert {p.name: p.read_bytes() for p in out.glob("model-*")} == parts

    done = run(first, "-m")
    assert index.exists(), done.stdout[-1500:] + done.stderr[-3000:]
    assert not list(out.glob(".jang_run*"))


# Stop the second converter halfway through writing its segment map.
CUT_MAP = """
import os, runpy, sys
from pathlib import Path
write = Path.write_text
def cut(path, text, *args, **kwargs):
    if path.parent.name == "seg_00002" and '"weight_map"' in text:
        write(path, text[:len(text) // 2], *args, **kwargs)
        os._exit(37)
    return write(path, text, *args, **kwargs)
Path.write_text = cut
runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
"""


@pytest.mark.parametrize("family", ["qwen4_exp", "glm5_next"])
def test_segment_driver_refuses_segments_of_another_bit_map(tmp_path, monkeypatch, family):
    pytest.importorskip("mlx.core")
    pytest.importorskip("torch")
    if family == "qwen4_exp":
        pytest.importorskip("mlx_lm")
    driver = importlib.import_module(f"jang_tools.{family}.convert_driver")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": family, "hidden_size": H, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    names = [f"model.language_model.layers.0.self_attn.{p}_proj.weight" for p in "qkvo"]
    save_file({n: rng.standard_normal((H, H)).astype(np.float32) for n in names}, str(src / "model-00001.safetensors"))
    maps = {}
    prefix = "model.layers." if family == "glm5_next" else "default"
    for bits in (4, 8):
        maps[bits] = tmp_path / f"{bits}.json"
        maps[bits].write_text(json.dumps({prefix: {"bits": bits, "group_size": 64}}))
    real_run, calls = subprocess.run, []

    def run(bits, seg_size="2", stop_after=None):
        def segment(cmd, **kwargs):
            calls.append(cmd)
            if stop_after is not None and len(calls) > stop_after:
                cmd = [sys.executable, "-c", CUT_MAP, *cmd[cmd.index("-m") + 1:]]
            return real_run(cmd, **kwargs)

        calls.clear()
        monkeypatch.setattr(driver.subprocess, "run", segment)
        monkeypatch.setattr(sys, "argv", ["driver", "--model", str(src), "--out", str(out), "--bit-map", str(maps[bits]),
                                          "--seg-size", seg_size])
        driver.main()

    with pytest.raises(SystemExit) as exc:
        run(4, stop_after=1)
    assert exc.value.code == 37
    assert not (out / "seg_00002" / "map.json").exists()
    assert (out / "seg_00000" / "map.json").exists()
    with pytest.raises(ValueError, match="bit_map"):
        run(8)
    with pytest.raises(ValueError, match="seg_size"):
        run(4, seg_size="3")
    run(4)
    assert len(calls) == 1  # only the missing segment
    assert not list(out.glob(".jang_run*"))
    owners = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert len(set(owners.values())) == 2
    assert {k.split(".")[-2] for k in owners if k.endswith(".weight")} == {"q_proj", "k_proj", "v_proj", "o_proj"}


def test_reordered_bit_map_is_another_setting(tmp_path):
    """Between two patterns of equal length the first one wins, so their order decides the bits."""
    bit_map = {"layers.*.q_proj": 4, "layers.0.*_proj": 8}
    run_settings.begin_run(tmp_path, {"bit_map": bit_map}, has_parts=False)
    run_settings.begin_run(tmp_path, {"bit_map": dict(bit_map)}, has_parts=True)
    with pytest.raises(ValueError, match="bit_map"):
        run_settings.begin_run(tmp_path, {"bit_map": dict(reversed(bit_map.items()))}, has_parts=True)
