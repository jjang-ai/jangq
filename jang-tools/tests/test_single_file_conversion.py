"""Single and numbered inputs must produce the same tensors."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


def _run(module, *args):
    cmd = [sys.executable, "-m", "jang_tools." + module, *map(str, args)]
    subprocess.run(cmd, check=True, timeout=60)


@pytest.mark.parametrize("converter", [
    "convert_ling_mxfp4", "convert_nemotron_mxfp4", "convert_qwen35_mxfp4",
    "convert_zaya_mxfp4", "glm5_next.convert_driver", "qwen4_exp.convert_driver",
])
def test_single_file_matches_numbered(tmp_path, converter):
    pytest.importorskip("mlx.core")
    cfg = dict(num_hidden_layers=1, hidden_size=64, intermediate_size=64, moe_intermediate_size=64, num_experts=2)
    model = converter.split("_")[1] if converter.startswith("convert_") else converter.split(".")[0]
    cfg["model_type"] = {"qwen35": "qwen3_5_moe", "ling": "bailing_hybrid",
                         "nemotron": "nemotron_h"}.get(model, model)
    if model == "nemotron":
        cfg.update(n_routed_experts=2, hybrid_override_pattern="E")
    rng = np.random.default_rng(7)
    weights = {"lm_head.weight": rng.standard_normal((128, 64), dtype=np.float32),
               "model.norm.weight": np.ones(64, dtype=np.float32)}

    def run(filename):
        src = tmp_path / filename
        src.mkdir()
        (src / "config.json").write_text(json.dumps(cfg))
        save_file(weights, src / filename)
        out = src / "out"
        if converter.endswith("driver"):
            spec = src / "bits.json"
            spec.write_text("{}")
            _run(converter, "--model", src, "--out", out, "--bit-map", spec)
        else:
            _run(converter, src, out)
        index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        tensors = {}
        for name in set(index.values()):
            tensors.update(load_file(out / name))
        assert set(tensors) == set(index)
        return tensors

    expected = run("model-00001-of-00001.safetensors")
    assert expected
    actual = run("model.safetensors")
    assert actual.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


@pytest.mark.parametrize("leftover", [False, True])
def test_qwen4_segments_read_the_files_that_were_counted(tmp_path, leftover):
    pytest.importorskip("mlx.core")
    rng = np.random.default_rng(7)
    shards = [{"lm_head.weight": rng.standard_normal((128, 64), dtype=np.float32)},
              {"model.norm.weight": np.ones(64, dtype=np.float32)}]
    names = [f"model.safetensors-0000{i}-of-00002.safetensors" for i in (1, 2)]
    if leftover:
        names = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
        old = {"model.layers.0.self_attn.q_proj.weight": np.ones((64, 64), dtype=np.float32)}
        save_file(old, tmp_path / "model-00003-of-00003.safetensors")
    for name, shard in zip(names, shards):
        save_file(shard, tmp_path / name)
    index = {key: name for name, shard in zip(names, shards) for key in shard}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="qwen4_exp", num_hidden_layers=1, hidden_size=64)))
    (tmp_path / "bits.json").write_text("{}")
    out = tmp_path / "out"
    _run("qwen4_exp.convert_driver", "--model", tmp_path, "--out", out, "--bit-map", tmp_path / "bits.json")
    saved = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert {key for key in saved if key.endswith(".weight")} == set(index)


def test_kimi_prune_keeps_the_selected_expert(tmp_path):
    pytest.importorskip("torch")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text('{"n_routed_experts":2,"num_hidden_layers":1,"hidden_size":64}')
    gate = "language_model.model.layers.0.mlp.gate.weight"
    w = np.arange(128, dtype=np.float32).reshape(2, 64)
    save_file({gate: w}, src / "model.safetensors")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(n_keep_per_layer=1, n_drop_per_layer=1, n_experts_per_layer=2,
                                    base_ratio=0.5, per_layer=[dict(layer=0, keep=[1], drop=[0])])))
    _run("kimi_prune.prune", "--src", src, "--dst", out, "--plan", plan)
    from jang_tools.kimi_prune.verify import level1_structural
    assert level1_structural(out)["router_layers_checked"] == 1
    np.testing.assert_array_equal(load_file(out / "model.safetensors")[gate], w[1:])


def test_allocation_and_expert_scans(tmp_path):
    pytest.importorskip("mlx.core")
    pytest.importorskip("torch")
    from jang_tools.kimi_prune.weight_loader import build_index
    from jang_tools.minimax_m3 import weight_stream
    from jang_tools.qwen36_allocate import read_norms

    key = "model.layers.0.self_attn.q_proj.weight"
    file = tmp_path / "model.safetensors"
    save_file({key: np.ones((128, 128), dtype=np.float32)}, file)
    assert build_index(tmp_path).key_to_shard == {key: file}
    assert weight_stream.build_index(tmp_path).key_to_shard == {key: file}
    assert read_norms(tmp_path, {key}) == {key: (16384.0, 16384)}


def test_hy3_inspector_counts_a_single_source(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples/hy3/00_inspect_source.py"
    (tmp_path / "config.json").write_text("{}")
    save_file({"lm_head.weight": np.ones((64, 64), dtype=np.float32)}, tmp_path / "model.safetensors")
    result = subprocess.check_output([sys.executable, str(script), str(tmp_path)])
    assert json.loads(result)["headers"]["sample_shapes"]["lm_head.weight"] == [64, 64]


def test_runtime_export_reads_single_file(tmp_path):
    pytest.importorskip("mlx.core")
    script = Path(__file__).resolve().parents[1] / "scripts/export_jangtq_runtime.py"
    (tmp_path / "jang_config.json").write_text('{"weight_format":"mxtq"}')
    key = "model.layers.0.mlp.experts.0.gate_proj.tq_packed"
    save_file({key: np.ones((64, 4), dtype=np.uint32)}, tmp_path / "model.safetensors")
    env = {**os.environ, "PYTHONPATH": str(script.parents[1])}
    subprocess.run([sys.executable, script, tmp_path], check=True, env=env)
    assert set(load_file(tmp_path / "jangtq_runtime.safetensors")) == {"codebook.64.2", "signs.64.42"}
