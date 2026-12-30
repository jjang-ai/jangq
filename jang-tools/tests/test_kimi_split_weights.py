"""A packed Kimi projection can span several source shards."""
import json
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file

from jang_tools.kimi_prune import convert_kimi_jangtq as converter
from jang_tools.kimi_prune.int4_codec import pack_int4


MLP = "language_model.model.layers.1.mlp."


def _source(src, split=False, missing=False):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    src.mkdir()
    config = dict(n_routed_experts=4, num_hidden_layers=2, first_k_dense_replace=1)
    (src / "config.json").write_text(json.dumps({"text_config": config}))
    rng = np.random.default_rng(9)
    first = {MLP + "gate.weight": torch.arange(256).reshape(4, 64).bfloat16(),
             MLP + "gate.e_score_correction_bias": torch.arange(4).float()}
    last = {}
    for expert in range(4):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            base = f"{MLP}experts.{expert}.{proj}.weight_"
            packed, scale, shape = pack_int4(rng.standard_normal((64, 64)))
            first[base + "packed"] = torch.from_numpy(packed)
            first[base + "scale"] = torch.from_numpy(scale).bfloat16()
            first[base + "shape"] = torch.from_numpy(shape)
    if split:
        # Either the packed data or its companions can come first.
        for part in ("down_proj.weight_scale", "down_proj.weight_shape", "up_proj.weight_packed"):
            key = MLP + "experts.3." + part
            last[key] = first.pop(key)
        if missing:
            del last[MLP + "experts.3.down_proj.weight_scale"]
        save_file(first, src / "model-00001-of-00002.safetensors")
        save_file(last, src / "model-00002-of-00002.safetensors")
    else:
        save_file(first, src / "model-00001-of-00001.safetensors")


def test_split_expert_matches_single_file_after_default_prestack(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")

    def run(src, split):
        _source(src, split)
        dst = src / "out"
        monkeypatch.setattr(sys, "argv", ["convert", "--src", str(src), "--dst", str(dst)])
        converter.main()
        index = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
        return {k: v for file in set(index.values()) for k, v in load_file(dst / file).items()}

    expected = run(tmp_path / "single", False)
    actual = run(tmp_path / "split", True)
    assert actual.keys() == expected.keys()
    for proj in ("gate_proj", "up_proj", "down_proj"):
        assert actual[MLP + f"switch_mlp.{proj}.tq_packed"].shape[0] == 4
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


def test_missing_scale_stops_before_output(tmp_path):
    pytest.importorskip("mlx.core")
    src, dst = tmp_path / "src", tmp_path / "out"
    _source(src, split=True, missing=True)
    with pytest.raises(ValueError, match="experts.3.down_proj.weight_scale"):
        converter.convert(src, dst, "1L")
    assert not dst.exists()
