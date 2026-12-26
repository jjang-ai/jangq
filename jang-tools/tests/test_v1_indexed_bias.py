"""Legacy packs must not lose an indexed bias and silently substitute zero."""

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.format.reader import load_jang_model
from jang_tools.format.writer import write_jang_model
from jang_tools.quantize import quantize_tensor


@pytest.mark.parametrize("repack", [False, True])
def test_missing_indexed_bias(tmp_path, repack):
    name = "model.layers.0.self_attn.q_proj"
    x = np.random.default_rng(7).normal(size=(128, 128)).astype(np.float32)
    qt = quantize_tensor(x, np.full(x.size // 64, 4, dtype=np.uint8), block_size=64)
    write_jang_model(tmp_path, {name: qt}, {"model_type": "llama"},
                     {"quantization": {"block_size": 64}})
    key = name + ".biases"

    def biases():
        if repack:
            pytest.importorskip("mlx.core")
            from jang_tools.loader import _repack_jang_to_mlx
            tensors, _ = _repack_jang_to_mlx(tmp_path, 64, {})
            return np.asarray(tensors[key]).ravel()
        return load_jang_model(tmp_path).get_quantized_tensor(name).biases

    assert np.count_nonzero(qt.biases)
    np.testing.assert_array_equal(biases(), qt.biases)
    index = json.loads((tmp_path / "model.jang.index.json").read_text())
    shard = tmp_path / index["weight_map"][key]
    data = load_file(shard)
    del data[key]
    save_file(data, shard)
    with pytest.raises(ValueError, match="q_proj.biases"):
        biases()

    # Older packs can declare zero points in place of biases.
    zeros = name + ".zeros"
    index["weight_map"][zeros] = index["weight_map"].pop(key)
    (tmp_path / "model.jang.index.json").write_text(json.dumps(index))
    data[zeros] = np.full_like(qt.scales, 3)
    save_file(data, shard)
    dtype = np.float32 if repack else np.float16
    np.testing.assert_array_equal(biases(), -3 * qt.scales.astype(dtype))
