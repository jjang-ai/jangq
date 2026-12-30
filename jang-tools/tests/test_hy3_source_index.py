"""Hy3 must only pack weights from the files named in its index."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


INDEX = "model.safetensors.index.json"
BIAS = "model.layers.1.mlp.expert_bias"


def _checkpoint(src, prefix="model"):
    src.mkdir()
    config = dict(model_type="hy_v3", num_hidden_layers=2, hidden_size=64, intermediate_size=64,
                  moe_intermediate_size=64, first_k_dense_replace=1, num_experts=2)
    (src / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(8)
    names = ["lm_head.weight", "model.layers.0.self_attn.q_proj.weight"]
    names += [f"model.layers.1.mlp.experts.{e}.{p}_proj.weight"
              for e in range(2) for p in ("gate", "up", "down")]
    owners = {}
    for i in (0, 1):
        shard = f"{prefix}-{i+1:05d}-of-00002.safetensors"
        group = {k: rng.standard_normal((64, 64)).astype(np.float16) for k in names[i::2]}
        if i == 0:
            group[BIAS] = np.array([0.25, -0.5], np.float16)
        save_file(group, src / shard)
        owners.update(dict.fromkeys(group, shard))
    (src / INDEX).write_text(json.dumps({"weight_map": owners}))
    return owners


def _run(src, out, *args):
    pytest.importorskip("mlx.core")
    return subprocess.run([sys.executable, "-m", "jang_tools.convert_hy3_jangtq", src, out, *args],
                          capture_output=True, text=True, timeout=60)


def _pack(src, out):
    result = _run(src, out)
    assert result.returncode == 0, result.stderr
    files = json.loads((out / INDEX).read_text())["weight_map"]
    pack = {k: v for file in set(files.values()) for k, v in load_file(out / file).items()}
    assert pack.keys() == files.keys()
    assert any(k.endswith(".tq_packed") for k in pack)
    np.testing.assert_array_equal(pack[BIAS], [0.25, -0.5])
    return pack


@pytest.mark.parametrize("case", ["stale", "infix", "duplicate"])
def test_indexed_conversion(tmp_path, case):
    src = tmp_path / "src"
    _checkpoint(src)
    expected = _pack(src, tmp_path / "ordinary")
    other = tmp_path / "other"
    owners = _checkpoint(other, "model.safetensors" if case == "infix" else "model")
    if case != "infix":
        file = other / "model-00003-of-00003.safetensors"
        extra = {}
        if case == "duplicate":
            file = other / owners["model.layers.0.self_attn.q_proj.weight"]
            extra = load_file(file)
        save_file({**extra, BIAS: np.array([100., 200.], np.float16)}, file)
    actual = _pack(other, tmp_path / "out")
    assert actual.keys() == expected.keys()
    for k in actual:
        assert actual[k].tobytes() == expected[k].tobytes(), k
    dry = _run(other, tmp_path / "dry", "--dry-run")
    assert dry.returncode == 0 and f"Found {len(owners)} tensors" in dry.stdout


@pytest.mark.parametrize("case", ["empty", "missing"])
def test_incomplete_index_fails_before_writing(tmp_path, case):
    src, out = tmp_path / "src", tmp_path / "out"
    owners = _checkpoint(src)
    if case == "empty":
        owners.clear()
    else:
        owners[BIAS] = owners["model.layers.0.self_attn.q_proj.weight"]
    (src / INDEX).write_text(json.dumps({"weight_map": owners}))
    result = _run(src, out)
    assert result.returncode != 0
    assert ("weight" if case == "empty" else BIAS) in result.stderr
    assert not (out / INDEX).exists()
    assert not list(out.glob("*.safetensors"))
