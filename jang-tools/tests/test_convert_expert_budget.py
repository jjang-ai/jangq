"""A K profile must choose one packed width for each stack of experts."""

import json
import subprocess
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def test_k_profile_can_stack_separately_stored_experts(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    layers, experts = 7, 4
    config = dict(model_type="qwen3_moe", num_hidden_layers=layers, hidden_size=64,
                  num_attention_heads=4, num_key_value_heads=1, vocab_size=64,
                  num_experts=experts, num_experts_per_tok=2, moe_intermediate_size=128,
                  tie_word_embeddings=True)
    (src / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(0)

    def weight(rows, cols=64):
        return rng.standard_normal((rows, cols)).astype(np.float16)

    tensors = {"model.embed_tokens.weight": weight(64)}
    for layer in range(layers):
        prefix = f"model.layers.{layer}"
        for proj, rows in (("q", 64), ("k", 16), ("v", 16), ("o", 64)):
            tensors[f"{prefix}.self_attn.{proj}_proj.weight"] = weight(rows)
        tensors[f"{prefix}.mlp.gate.weight"] = weight(experts)
        for e in range(experts):
            base = f"{prefix}.mlp.experts.{e}"
            tensors[f"{base}.gate_proj.weight"] = weight(128)
            tensors[f"{base}.up_proj.weight"] = weight(128)
            tensors[f"{base}.down_proj.weight"] = weight(64, 128)
    save_file(tensors, src / "model.safetensors")

    # With this budget the cuts used to stop partway through one stack.
    subprocess.run([sys.executable, "-m", "jang_tools", "convert", str(src),
                    "-p", "4", "-o", str(out)], check=True, timeout=60)
    quant = json.loads((out / "config.json").read_text())["quantization"]
    files = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    widths = set()
    for layer in range(layers):
        for proj, rows, cols in (("gate", 128, 64), ("up", 128, 64), ("down", 64, 128)):
            module = f"model.layers.{layer}.mlp.switch_mlp.{proj}_proj"
            key = f"{module}.weight"
            with safe_open(out / files[key], framework="numpy") as f:
                shape = f.get_slice(key).get_shape()
            bits = quant[module]["bits"]
            assert shape == [experts, rows, cols * bits // 32]
            widths.add(bits)
    assert 3 in widths and max(widths) > 3
