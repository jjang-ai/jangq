"""Splitting a weight and its inverse scale must leave the whole pack unchanged."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")
from safetensors.numpy import load_file
from safetensors.torch import save_file


def _minimax(weights, rng):
    prefix = "model.layers.0."
    moe = prefix + "block_sparse_moe."
    weights.update({"model.embed_tokens.weight": rng(128, 256), "lm_head.weight": rng(128, 256),
                    "model.norm.weight": rng(256), prefix + "input_layernorm.weight": rng(256),
                    prefix + "post_attention_layernorm.weight": rng(256), moe + "gate.weight": rng(32, 256),
                    moe + "e_score_correction_bias": rng(32)})
    for proj in "kvo":
        weights[prefix + f"self_attn.{proj}_proj.weight"] = rng(256, 256)
    for expert in range(32):
        for proj in (1, 2, 3):
            weights[moe + f"experts.{expert}.w{proj}.weight"] = rng(256, 128) if proj == 2 else rng(128, 256)


@pytest.mark.parametrize("module", ["minimax_jang", "minimax_jangtq", "mxtq"])
def test_scale_in_another_shard(tmp_path, module):
    glm = module == "mxtq"
    cfg = dict(model_type="glm_moe_dsa" if glm else "minimax_m2", hidden_size=256,
               num_hidden_layers=1, intermediate_size=128, num_local_experts=32, vocab_size=128,
               quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
    base = "model.layers.0.self_attn." + ("indexer.wk" if glm else "q_proj")
    key, scale = base + ".weight", base + ".weight_scale_inv"
    values = torch.tensor([1., -1.]).repeat(256, 128)
    blocks = torch.tensor([[4., 2.], [0.5, 8.]])
    weights = {key: values.to(torch.float8_e4m3fn)}
    if glm:
        weights["model.layers.0.self_attn.indexer.k_norm.bias"] = torch.zeros(256)
    else:
        gen = torch.Generator().manual_seed(2)
        _minimax(weights, lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float16))
    awq = tmp_path / "awq.safetensors"
    save_file({"model.layers.0.block_sparse_moe.input_scale": torch.ones(256)}, awq)

    def convert(folder, groups):
        src, out = tmp_path / folder, tmp_path / (folder + "_out")
        src.mkdir()
        (src / "config.json").write_text(json.dumps(cfg))
        owners = {}
        for i, tensors in enumerate(groups, 1):
            name = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
            # A stale scale in the weight file must not beat the indexed BF16 one.
            payload = {**tensors, scale: blocks * 10} if folder == "bf16" and key in tensors else tensors
            save_file(payload, src / name)
            owners.update(dict.fromkeys(tensors, name))
        index = "model.safetensors.index.json"
        (src / index).write_text(json.dumps({"weight_map": owners}))
        save_file({scale: blocks * 10}, src / "model-00003-of-00003.safetensors")
        args = [] if glm else [src, out]
        if module == "minimax_jang":
            args = ["--src", src, "--out", out, "--awq", awq]
        cmd = [sys.executable, "-m", "jang_tools.convert_" + module, *args]
        result = subprocess.run(cmd, text=True, capture_output=True, timeout=60,
                                env=dict(os.environ, JANG_SRC=str(src), JANG_OUT=str(out)))
        assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-2000:]
        files = json.loads((out / index).read_text())["weight_map"]
        pack = {k: v for shard in set(files.values()) for k, v in load_file(out / shard).items()}
        assert pack.keys() == files.keys()
        return pack

    reference = convert("together", [{**weights, scale: blocks}])
    expected = values * blocks.repeat_interleave(128, 0).repeat_interleave(128, 1)
    for name, dtype in (("split", torch.float32), ("bf16", torch.bfloat16)):
        pack = convert(name, [weights, {scale: blocks.to(dtype)}])
        decoded = mx.dequantize(*(mx.array(pack[base + "." + k]) for k in ("weight", "scales", "biases")),
                                bits=8, group_size=128 if module == "minimax_jang" else 64)
        np.testing.assert_allclose(np.array(decoded), expected.numpy(), rtol=0.002)
        assert pack.keys() == reference.keys()
        for k, item in pack.items():
            assert item.dtype == reference[k].dtype and item.shape == reference[k].shape
            assert item.tobytes() == reference[k].tobytes(), k
