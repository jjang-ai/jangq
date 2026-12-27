import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from jang_tools import build_jangtq_sidecar as sidecar


def test_sidecar_scan_reads_tq_bits_by_shard_cache(tmp_path):
    model_dir = tmp_path / "bundle"
    model_dir.mkdir()
    shard = model_dir / "model-00001-of-00001.safetensors"
    tensors = {
        "model.layers.0.mlp.experts.0.gate_proj.tq_packed": np.zeros((4, 128), dtype=np.uint32),
        "model.layers.0.mlp.experts.0.gate_proj.tq_norms": np.ones((4,), dtype=np.float32),
        "model.layers.0.mlp.experts.0.gate_proj.tq_bits": np.array([1], dtype=np.int32),
        "model.layers.0.mlp.experts.0.down_proj.tq_packed": np.zeros((4, 96), dtype=np.uint32),
        "model.layers.0.mlp.experts.0.down_proj.tq_norms": np.ones((4,), dtype=np.float32),
        "model.layers.0.mlp.experts.0.down_proj.tq_bits": np.array([2], dtype=np.int32),
    }
    save_file(tensors, str(shard))
    weight_map = {key: shard.name for key in tensors}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    loaded = sidecar._load_weight_map(model_dir)
    packed = sidecar._scan_tq_tensors(model_dir, loaded)
    by_shard = {}
    for fname, keys in sidecar._group_weight_map_by_shard(loaded).items():
        by_shard[fname] = {
            key: int(tensors[key][0])
            for key in keys
            if key.endswith(".tq_bits")
        }

    assert len(packed) == 2
    assert sidecar._read_tq_bits(
        model_dir,
        "model.layers.0.mlp.experts.0.gate_proj.tq_packed",
        loaded,
        by_shard,
    ) == 1
    assert sidecar._read_tq_bits(
        model_dir,
        "model.layers.0.mlp.experts.0.down_proj.tq_packed",
        loaded,
        by_shard,
    ) == 2


@pytest.mark.parametrize("inline", [False, True])
def test_sidecar_uses_logical_row_widths(tmp_path, monkeypatch, inline):
    import sys
    from safetensors.numpy import load_file
    from jang_tools.turboquant.linear import tq_quantize_weight

    tensors = {}
    widths = {}
    expected = {}
    for layer, (bits, width) in enumerate([(3, 128), (3, 320), (2, 128), (3, 125), (3, 197)]):
        base = f"model.layers.{layer}.mlp.shared_experts.gate_proj"
        if width == 125:
            widths[base] = width
        data = tq_quantize_weight(np.ones((64, width), np.float32), bits=bits)
        tensors[base + ".tq_packed"] = data["packed"]
        tensors[base + ".tq_norms"] = data["norms"]
        tensors[base + ".tq_bits"] = np.array([bits], np.uint8)
        expected[f"signs.{width}.17"] = np.array(sidecar.generate_random_signs(width, seed=17))
        expected[f"codebook.{width}.{bits}"] = np.array(sidecar.compute_codebook(width, bits), np.float32)
    name = "model-00001-of-00001.safetensors"
    save_file(tensors, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, name)}))
    cfg = {"weight_format": "mxtq", "mxtq_seed": 17, "tq_in_features": widths}
    config = {"text_config": {"hidden_size": 197}}
    if inline:
        config["jang"] = cfg
    else:
        (tmp_path / "jang_config.json").write_text(json.dumps(cfg))
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["build_jangtq_sidecar", str(tmp_path)])
    sidecar.main()
    saved = load_file(tmp_path / "jangtq_runtime.safetensors")
    assert saved.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(saved[key], value)
