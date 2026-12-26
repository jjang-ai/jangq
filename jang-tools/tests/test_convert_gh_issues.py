"""Regression tests for GitHub issues jangq-ai/jangq#2 and jangq-ai/jangq#4."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from jang_tools.convert import convert_model


def test_convert_mixed_f32_bf16_passthrough_no_unbound_local(tmp_path: Path):
    """Issue #2: F32 linear weights + BF16 norm/vision passthrough must not raise UnboundLocalError."""
    src = tmp_path / "src_f32_bf16"
    out = tmp_path / "out_jang4m"
    src.mkdir()

    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 256,
        "tie_word_embeddings": False,
    }
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))

    g = torch.Generator().manual_seed(42)
    tensors = {
        "model.embed_tokens.weight": torch.randn(256, 128, generator=g, dtype=torch.float32),
        "model.layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.float32),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.float32),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(256, 128, generator=g, dtype=torch.float32),
        "model.layers.0.mlp.up_proj.weight": torch.randn(256, 128, generator=g, dtype=torch.float32),
        "model.layers.0.mlp.down_proj.weight": torch.randn(128, 256, generator=g, dtype=torch.float32),
        "model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(256, 128, generator=g, dtype=torch.float32),
    }
    save_file(tensors, str(src / "model.safetensors"))

    res = convert_model(
        model_path=str(src),
        output_path=str(out),
        profile="JANG_4M",
        block_size=64,
        calibration_method="weights",
        quantization_method="rtn",
    )
    assert res["actual_bits"] > 0
    assert (out / "jang_config.json").exists()


def test_convert_restamps_capabilities_against_copied_chat_template_jinja(tmp_path: Path):
    """Issue #4: capabilities must be stamped after chat_template.jinja is copied so verify passes."""
    src = tmp_path / "src_lfm2_think"
    out = tmp_path / "out_lfm2"
    src.mkdir()

    cfg = {
        "model_type": "lfm2",
        "architectures": ["Lfm2ForCausalLM"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 256,
        "tie_word_embeddings": True,
    }
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    (src / "chat_template.jinja").write_text(
        '{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}{{ "<|im_start|>assistant\\n<think>\\n" }}{% endif %}'
    )

    g = torch.Generator().manual_seed(7)
    tensors = {
        "model.embed_tokens.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(128, 256, generator=g, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src / "model.safetensors"))

    convert_model(
        model_path=str(src),
        output_path=str(out),
        profile="JANG_4M",
        block_size=64,
        calibration_method="weights",
        quantization_method="rtn",
    )
    jc = json.loads((out / "jang_config.json").read_text())
    assert jc["capabilities"]["think_in_template"] is True
