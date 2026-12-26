"""Source names follow the weight map, including the extra .safetensors infix."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


@pytest.mark.parametrize("parts", [1, 2])
def test_qwen_jangtq_index(tmp_path, parts):
    pytest.importorskip("mlx.core")
    rng = np.random.default_rng(5)
    prefix = "model.language_model.layers.0.mlp.experts."
    weights = {
        "lm_head.weight": rng.standard_normal((128, 64), dtype=np.float32),
        "model.language_model.norm.weight": np.ones(64, np.float32),
        prefix + "gate_up_proj": rng.standard_normal((2, 128, 64), dtype=np.float32),
        prefix + "down_proj": rng.standard_normal((2, 64, 64), dtype=np.float32),
    }
    text = dict(num_hidden_layers=1, hidden_size=64, num_experts=2, moe_intermediate_size=64)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "text_config": text}))
    index = "model.safetensors.index.json"

    def convert(dest):
        out = tmp_path / dest
        subprocess.run([sys.executable, "-m", "jang_tools.convert_qwen35_jangtq",
                        str(tmp_path), str(out)], check=True)
        owners = json.loads((out / index).read_text())["weight_map"]
        tensors = {}
        for shard in set(owners.values()):
            tensors.update(load_file(str(out / shard)))
        assert tensors.keys() == owners.keys()
        return tensors

    regular = tmp_path / "model-00001-of-00001.safetensors"
    save_file(weights, str(regular))
    want = convert("regular")
    assert any(k.endswith(".tq_packed") for k in want)
    regular.unlink()
    owners = {}
    for i in range(parts):
        name = f"model.safetensors-{i + 1:05d}-of-{parts:05d}.safetensors"
        group = {k: weights[k] for k in list(weights)[i::parts]}
        owners.update(dict.fromkeys(group, name))
        save_file(group, str(tmp_path / name))
    (tmp_path / index).write_text(json.dumps({"weight_map": owners}))
    if parts > 1:
        save_file({"lm_head.weight": -weights["lm_head.weight"]}, str(regular))
    got = convert("indexed")
    assert got.keys() == want.keys()
    for name in want:
        np.testing.assert_array_equal(got[name], want[name])
