"""Every routed expert must fill exactly one row of each Ling projection stack."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


INDEX = "model.safetensors.index.json"


def _convert(src, out, fault):
    src.mkdir()
    cfg = dict(model_type="bailing_hybrid", num_hidden_layers=2, num_nextn_predict_layers=1,
               num_experts=3, hidden_size=128, moe_intermediate_size=32, first_k_dense_replace=1)
    (src / "config.json").write_text(json.dumps(cfg))
    files = {}
    # Put expert 1 in a different file from experts 0 and 2.
    groups = [{"lm_head.weight": np.ones((64, 128), np.float16)}, {}]
    expected = {}
    for layer in (1, 2):
        prefix = f"model.layers.{layer}.mlp."
        groups[0][prefix + "gate.weight"] = np.ones((3, 128), np.float16)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            shape = (128, 32) if proj == "down_proj" else (32, 128)
            for e in range(3):
                key = prefix + f"experts.{e}.{proj}.weight"
                value = (np.arange(np.prod(shape)).reshape(shape) % 16 + e + layer).astype(np.float16)
                if proj == "down_proj" and layer == 1 and e == 1 and fault == "hole":
                    continue
                if proj == "down_proj" and layer == 2 and fault == "duplicate" and e == 1:
                    key = prefix + "experts.0.down_proj.weight"
                groups[e % 2][key] = value
                expected.setdefault(prefix + "switch_mlp." + proj, []).append(value)

    for i, group in enumerate(groups, 1):
        filename = f"model-{i:05d}-of-00002.safetensors"
        save_file(group, src / filename)
        files.update(dict.fromkeys(group, filename))
    (src / INDEX).write_text(json.dumps({"weight_map": files}))
    done = subprocess.run([sys.executable, "-m", "jang_tools.convert_ling_mxfp4", src, out],
                          capture_output=True, text=True, timeout=60)
    return done, expected


@pytest.mark.parametrize("fault,layer", [("hole", 1), ("duplicate", 2)])
def test_incomplete_stack_is_rejected(tmp_path, fault, layer):
    pytest.importorskip("mlx.core")
    out = tmp_path / "out"
    done, _ = _convert(tmp_path / "source", out, fault)
    assert done.returncode != 0
    assert f"layer {layer} down_proj" in done.stderr and "Missing [1]" in done.stderr
    assert not (out / INDEX).exists()
    assert not list(out.glob("*.safetensors"))


def test_complete_stacks_keep_expert_order(tmp_path):
    mx = pytest.importorskip("mlx.core")
    out = tmp_path / "out"
    done, expected = _convert(tmp_path / "source", out, None)
    assert done.returncode == 0, done.stderr
    owners = json.loads((out / INDEX).read_text())["weight_map"]
    packed = {k: v for file in set(owners.values()) for k, v in load_file(out / file).items()}
    for base, rows in expected.items():
        parts = [mx.array(packed[base + "." + key]) for key in ("weight", "scales", "biases")]
        decoded = mx.dequantize(*parts, bits=4, group_size=32)
        np.testing.assert_array_equal(np.array(decoded), np.stack(rows))
