"""GLM-5.1's 576-row KV projection ends halfway through a 128-row block."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file


@pytest.mark.parametrize("converter", ["convert_mxtq", "convert_glm51_jangtq_2l"])
@pytest.mark.parametrize("split", [False, True], ids=["same_file", "scales_in_next_file"])
def test_glm51_respects_fp8_blocks(tmp_path, converter, split):
    mx = pytest.importorskip("mlx.core")
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    cfg = dict(model_type="glm_moe_dsa", hidden_size=256, num_hidden_layers=1,
               kv_lora_rank=512, qk_rope_head_dim=64, n_routed_experts=2, moe_intermediate_size=128,
               quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
    (src / "config.json").write_text(json.dumps(cfg))
    attn = "model.layers.0.self_attn."
    weights = {attn + "kv_a_layernorm.weight": torch.ones(512, dtype=torch.bfloat16)}
    expected = {}
    for proj, rows in [("kv_a_proj_with_mqa", 576), ("indexer.wk", 128)]:
        key = attn + proj + ".weight"
        codes = (torch.arange(256) % 16 - 8).repeat(rows, 1).float()
        blocks = (rows + 127) // 128
        scales = torch.arange(1, 2 * blocks + 1, dtype=torch.float32).reshape(blocks, 2)
        weights[key] = codes.to(torch.float8_e4m3fn)
        weights[key + "_scale_inv"] = scales
        expanded = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        expected[attn + proj] = codes * expanded[:rows]

    experts = {f"model.layers.0.mlp.experts.{i}.gate_proj.weight":
               torch.ones(128, 256, dtype=torch.bfloat16) for i in range(2)}
    if split:
        experts.update({k: weights.pop(k) for k in list(weights) if k.endswith("_scale_inv")})
    files = {}
    for i, tensors in enumerate((weights, experts), 1):
        name = f"model-{i:05d}-of-00002.safetensors"
        save_file(tensors, src / name)
        files.update(dict.fromkeys(tensors, name))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))

    env = {**os.environ, "JANG_SRC": str(src), "JANG_OUT": str(out)}
    run = f"from jang_tools.{converter} import main; main({str(src)!r}, {str(out)!r})"
    if converter == "convert_mxtq":
        run = "import jang_tools.convert_mxtq"
    subprocess.run([sys.executable, "-c", run], env=env, check=True, timeout=60)
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    quant = json.loads((out / "config.json").read_text())["quantization"]
    assert "model.layers.0.mlp.experts.1.gate_proj.tq_packed" in index
    for base, original in expected.items():
        if converter == "convert_glm51_jangtq_2l":
            key = f"{base}.weight"  # attention stays FP16
            np.testing.assert_array_equal(load_file(out / index[key])[key], original.numpy(), err_msg=base)
            continue
        parts = []
        for suffix in ("weight", "scales", "biases"):
            key = f"{base}.{suffix}"
            parts.append(mx.array(load_file(out / index[key])[key]))
        decoded = mx.dequantize(*parts, **quant)
        np.testing.assert_allclose(np.array(decoded), original.numpy(), rtol=0.001, atol=0.05, err_msg=base)
