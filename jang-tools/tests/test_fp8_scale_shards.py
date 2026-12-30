"""Moving an FP8 inverse scale to the next shard must not change a conversion."""
import json

import numpy as np
import pytest
from safetensors.numpy import load_file

from jang_tools.calibrate import calibrate_from_weights
from jang_tools.convert import convert_model

torch = pytest.importorskip("torch")
from safetensors.torch import save_file


def _convert(root, split, dtype, force, *, stale=False):
    src, out = root / "src", root / "out"
    src.mkdir(parents=True)
    config = dict(model_type="llama", hidden_size=128, intermediate_size=256,
                  num_hidden_layers=1, num_attention_heads=4, vocab_size=128,
                  quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
    (src / "config.json").write_text(json.dumps(config))
    key = "model.layers.0.mlp.up_proj.weight"
    w = torch.linspace(-1, 1, 256 * 128).reshape(256, 128).to(torch.float8_e4m3fn)
    scale = torch.tensor([[4.], [2.]], dtype=dtype)
    if split:
        a, b = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
        save_file({key: w}, src / a)
        save_file({key + "_scale_inv": scale}, src / b)
        (src / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {key: a, key + "_scale_inv": b}}))
        if stale:
            save_file({key + "_scale_inv": scale.flip(0)}, src / "model-00003-of-00003.safetensors")
    else:
        save_file({key: w, key + "_scale_inv": scale}, src / "model.safetensors")
    importance = calibrate_from_weights(src, output_path=root / "stats.safetensors")
    convert_model(src, out, target_bits=4, profile="JANG_4M", force_dtype=force)
    files = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    return {k: load_file(out / f)[k] for k, f in files.items()}, importance


@pytest.mark.parametrize("dtype,force", [(torch.float32, None), (torch.bfloat16, "fp8")])
def test_split_scale(tmp_path, dtype, force):
    pack, stats = _convert(tmp_path / "split", True, dtype, force)
    single, expected = _convert(tmp_path / "single", False, torch.float32, force)
    for result, reference in ((pack, single), (stats, expected)):
        assert result.keys() == reference.keys() and result
        for k in reference:
            np.testing.assert_array_equal(result[k], reference[k], err_msg=k)


@pytest.mark.parametrize("result", ["weights", "importance"])
def test_unindexed_shard_cannot_replace_fp8_scale(tmp_path, result):
    clean = _convert(tmp_path / "clean", True, torch.float32, None)
    stale = _convert(tmp_path / "stale", True, torch.float32, None, stale=True)
    i = 0 if result == "weights" else 1
    assert stale[i].keys() == clean[i].keys() and clean[i]
    for k in clean[i]:
        np.testing.assert_array_equal(stale[i][k], clean[i][k], err_msg=k)
