"""BF16 experts must keep their rows when Ling stacks them for SwitchLinear."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file


def test_bf16_experts_keep_rows_across_shards(tmp_path):
    mx = pytest.importorskip("mlx.core")
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    config = dict(model_type="bailing_hybrid", num_hidden_layers=2,
                  num_nextn_predict_layers=1, num_experts=2, hidden_size=128,
                  moe_intermediate_size=32, first_k_dense_replace=1)
    (src / "config.json").write_text(json.dumps(config))

    # One sparse decoder block and the next-token prediction block.
    index, expected = {}, {}
    for expert in range(2):
        tensors = {}
        for layer in (1, 2):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                rows, cols = (128, 32) if proj == "down_proj" else (32, 128)
                values = (torch.arange(rows * cols).reshape(rows, cols) % 16
                          + torch.arange(rows)[:, None] + expert * 2 + layer)
                prefix = f"model.layers.{layer}.mlp"
                key = f"{prefix}.experts.{expert}.{proj}.weight"
                tensors[key] = values.to(torch.bfloat16)
                base = f"{prefix}.switch_mlp.{proj}"
                expected.setdefault(base, []).append(values.numpy())
        name = f"model-{expert + 1:05d}-of-00002.safetensors"
        save_file(tensors, src / name)
        index.update(dict.fromkeys(tensors, name))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    subprocess.run([sys.executable, "-m", "jang_tools.convert_ling_mxfp4", src, out],
                   check=True, timeout=60)
    files = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    saved = {}
    for filename in set(files.values()):
        saved.update(load_file(out / filename))
    for base, matrices in expected.items():
        original = np.stack(matrices)
        rows, cols = original.shape[1:]
        w, s, b = (saved[f"{base}.{suffix}"] for suffix in ("weight", "scales", "biases"))
        assert w.shape == (2, rows, cols // 8)
        assert s.shape == b.shape == (2, rows, cols // 32)
        decoded = mx.dequantize(mx.array(w), mx.array(s), mx.array(b), bits=4, group_size=32)
        np.testing.assert_array_equal(np.array(decoded), original)
