"""Expert slots must follow router rows across shards and projection layouts."""
import json
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.__main__ import main
from jang_tools.build_n2_prune_map_from_router_trace import build_prune_map
from jang_tools.convert import convert_model


def _source(src, family="qwen3_5_moe", *, repeat=1):
    src.mkdir()
    nemotron = family == "nemotron_h"
    cfg = dict(model_type=family, num_hidden_layers=2, hidden_size=128, intermediate_size=256,
               num_attention_heads=4, num_key_value_heads=4, vocab_size=256,
               moe_intermediate_size=128, num_experts_per_tok=2)
    if nemotron:
        cfg.update(n_routed_experts=4, mlp_hidden_act="relu2", hybrid_override_pattern="EE")
    else:
        cfg["num_experts"] = 4 * repeat
    (src / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(15)

    def rand(*shape):
        return rng.standard_normal(shape).astype(np.float16)

    weights = {}
    for layer in range(2):
        p = f"backbone.layers.{layer}.mixer." if nemotron else f"model.layers.{layer}.mlp."
        strengths = [1, 4, 1, 5] if layer == 0 else [3, 1, 6, 1]
        router = rand(4, 128) * np.array(strengths, dtype=np.float16)[:, None]
        weights[p + "gate.weight"] = np.tile(router, (repeat, 1))
        if nemotron:
            weights[p + "gate.e_score_correction_bias"] = np.linspace(-0.01, 0.01, 4, dtype="f")
        if family == "qwen3_moe":
            weights[p + "gate.bias"] = rand(4)
        if family in ("qwen3_moe", "nemotron_h"):
            for expert in [f"experts.{i}" for i in range(4)] + ["shared_experts"]:
                for proj in (["up", "down"] if nemotron else ["gate", "up", "down"]):
                    weights[f"{p}{expert}.{proj}_proj.weight"] = rand(128, 128)
        else:
            weights[p + "shared_expert_gate.weight"] = rand(1, 128)
            # One projection above and one below the 100,000-element cutoff.
            weights[p + "experts.gate_up_proj"] = np.tile(rand(4, 256, 128), (repeat, 1, 1))
            weights[p + "experts.down_proj"] = np.tile(rand(4, 128, 128), (repeat, 1, 1))
    if family == "qwen3_5_moe":
        # Like Qwen3.5: the MTP layer is numbered 0 again and names its experts one by one.
        p = "mtp.layers.0.mlp."
        router = rand(4, 128) * np.array([6, 1, 1, 5], dtype=np.float16)[:, None]
        weights[p + "gate.weight"] = np.tile(router, (repeat, 1))
        for proj in ("gate", "up", "down"):
            stack = np.tile(rand(4, 128, 128), (repeat, 1, 1))
            for i, w in enumerate(stack):
                weights[f"{p}experts.{i}.{proj}_proj.weight"] = w.copy()
    for i in range(2):
        save_file(dict(list(weights.items())[i::2]), src / f"model-0000{i+1}-of-00002.safetensors")


def _to_fp8(src):
    """Store the experts as FP8 with scales, one per expert in a stack."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file as save_torch

    for file in src.glob("*.safetensors"):
        out = {}
        for name, array in load_file(file).items():
            tensor = torch.from_numpy(array)
            if ".experts." in name:
                # The four source experts get different scales, also when repeated.
                n = tensor.shape[0] if tensor.ndim == 3 else 1
                scale = torch.tensor([0.5, 0.25, 2.0, 1.0]).repeat(n)[:n]
                out[name + "_scale_inv"] = scale.reshape(-1, 1, 1) if tensor.ndim == 3 else scale
                tensor = tensor.to(torch.float8_e4m3fn)
            out[name] = tensor
        save_torch(out, file)


def _convert(monkeypatch, src, dst, *options):
    monkeypatch.setattr(sys, "argv", ["jang", "convert", str(src), "-o", str(dst), *options])
    main()
    owners = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    # The FP8 scales are applied to the weights. The converter also copies them as they are.
    return {k: v for file in set(owners.values()) for k, v in load_file(dst / file).items()
            if "_scale_inv" not in k}


@pytest.mark.parametrize("family", ["qwen3_moe", "nemotron_h", "qwen3_5_moe"])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("fp8", [False, True])
def test_all_projections_follow_router_rows(tmp_path, monkeypatch, family, mapped, fp8):
    pytest.importorskip("mlx.core")
    pytest.importorskip("torch")
    src = tmp_path / "src"
    _source(src, family)
    reference = src
    if family == "qwen3_5_moe":
        # Repeat the same four experts so even the smaller projection takes
        # the regular packing path in the unpruned reference.
        reference = tmp_path / "reference"
        _source(reference, family, repeat=2)
    if fp8:
        for path in {src, reference}:
            _to_fp8(path)
    full = _convert(monkeypatch, reference, tmp_path / "full")
    options = ["--expert-prune-keep", "2"]
    keep = [[1, 3], [0, 2]]
    if mapped:
        keep = [[3, 0], [2, 1]]
        path = tmp_path / "map.json"
        path.write_text(json.dumps({"layers": {i: {"experts": ids} for i, ids in enumerate(keep)}}))
        options = ["--expert-prune-map", str(path)]
    pruned = _convert(monkeypatch, src, tmp_path / "pruned", *options)
    assert any(".switch_mlp." in k for k in full)
    assert any("mtp." in k and ".switch_mlp." in k for k in full) == (family == "qwen3_5_moe")
    assert pruned.keys() == full.keys()
    for name, expected in full.items():
        if ".gate." in name or ".switch_mlp." in name:
            layer = int(name.split("layers.")[1].split(".")[0])
            # A map doesn't cover the MTP layer, so its own router decides there.
            expected = expected[[0, 3] if "mtp." in name else keep[layer]]
        assert pruned[name].dtype == expected.dtype
        np.testing.assert_array_equal(pruned[name], expected, err_msg=name)


@pytest.mark.parametrize("problem", ["missing layer", "negative ID", "large ID", "zero", "negative count"])
def test_bad_selection_stops_before_calibration(tmp_path, problem):
    src, out = tmp_path / "src", tmp_path / "out"
    _source(src)
    count, path = 2, None
    if problem in ("zero", "negative count"):
        count = 0 if problem == "zero" else -1
    else:
        records = [dict(layer=i, indices=[3, 1], scores=[0.7, 0.3]) for i in range(2)]
        if problem == "missing layer":
            records.pop()
        plan = build_prune_map({"records": records}, keep_experts=2, num_experts=4)
        if problem in ("negative ID", "large ID"):
            ids = plan["layers"]["1"]["keep_by_probability_coverage"]["2"]["experts"]
            ids[0] = -1 if problem == "negative ID" else 4
        path = tmp_path / "map.json"
        path.write_text(json.dumps(plan))
    with pytest.raises((RuntimeError, ValueError), match="(?i)expert"):
        convert_model(src, out, expert_prune_keep=count, expert_prune_map=path)
    assert not out.exists()


@pytest.mark.parametrize("flag", ["--expert-prune-keep", "--expert-prune-map"])
def test_unified_conversion_refuses_pruning(tmp_path, monkeypatch, flag):
    src, out = tmp_path / "src", tmp_path / "out"
    _source(src, "qwen4_moe")
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"layers": {i: {"experts": [1, 3]} for i in range(2)}}))
    with pytest.raises((RuntimeError, ValueError), match="(?i)prun.*qwen4"):
        _convert(monkeypatch, src, out, flag, "2" if flag.endswith("keep") else str(path))
    assert not out.exists()


@pytest.mark.parametrize("problem", ["missing projection", "short bias", "wrong expert width"])
def test_incomplete_layout_leaves_previous_output_alone(tmp_path, problem):
    src, out = tmp_path / "src", tmp_path / "out"
    _source(src, "nemotron_h")
    out.mkdir()
    (out / "config.json").write_bytes(b"previous")
    for file in src.glob("*.safetensors"):
        data = load_file(file)
        prefix = "backbone.layers.1.mixer."
        if problem == "missing projection":
            data.pop(prefix + "experts.3.down_proj.weight", None)
        else:
            key = prefix + ("gate.e_score_correction_bias" if problem == "short bias"
                            else "experts.2.up_proj.weight")
            if key in data:
                data[key] = data[key][:-1]
        save_file(data, file)
    with pytest.raises(ValueError, match="(?i)expert"):
        convert_model(src, out, expert_prune_keep=2)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {"config.json": b"previous"}
