"""Contract tests for MiniCPM-o 5.5 architecture detection, family classification, and capabilities."""
from __future__ import annotations

import json

from jang_tools.architectures import ArchType, detect_architecture
from jang_tools.capabilities import build_capabilities, validate_capabilities_block
from jang_tools.pipeline.families import classify_tensor_role, detect_family


def _minicpmo_55_config() -> dict:
    return {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "version": "5.5",
        "mrope_mode": "canvas",
        "downsample_mode": "16x",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "layer_types": [
            "linear_attention" if (i % 4) != 3 else "full_attention"
            for i in range(40)
        ],
        "vocab_size": 248168,
        "tie_word_embeddings": False,
        "vision_config": {
            "model_type": "minicpmv4_7_vision",
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "image_size": 980,
            "patch_size": 14,
            "insert_layer_id": 6,
        },
        "audio_config": {
            "model_type": "whisper",
            "d_model": 1024,
            "encoder_layers": 24,
            "encoder_attention_heads": 16,
            "encoder_ffn_dim": 4096,
            "num_mel_bins": 80,
        },
        "audio_pool_step": 5,
        "audio_pool_ceil_mode": False,
        "audio_projector_act": "relu",
        "init_vision": True,
        "init_audio": True,
        "init_tts": True,
    }


def test_minicpmo_55_family_and_architecture_detection(tmp_path):
    cfg = _minicpmo_55_config()
    fam = detect_family(cfg)
    assert fam.family == "minicpmo"
    assert fam.is_moe is True
    assert fam.is_hybrid_ssm_or_linear is True
    assert fam.has_vision is True
    assert fam.has_audio is True
    assert fam.is_zero_centered_norm is True
    assert fam.num_experts == 256
    assert fam.num_experts_per_tok == 8
    assert fam.role_min_bits["vision"] >= 6.0
    assert fam.role_min_bits["audio"] >= 6.0

    (tmp_path / "config.json").write_text(json.dumps(cfg))
    arch = detect_architecture(tmp_path)
    assert arch.arch_type == ArchType.HYBRID_MOE_SSM
    assert arch.has_vision_encoder is True
    assert arch.has_ssm_layers is True
    assert arch.has_moe_layers is True
    assert arch.num_experts == 256


def test_minicpmo_55_tensor_role_classification():
    fam = detect_family(_minicpmo_55_config())
    assert classify_tensor_role("vpm.encoder.layers.0.self_attn.q_proj.weight", fam) == ("vision", 0)
    assert classify_tensor_role("vpm.vit_merger.linear_1.weight", fam) == ("vision_aligner", None)
    assert classify_tensor_role("merger.mlp.0.linear_1.weight", fam) == ("vision_aligner", None)
    assert classify_tensor_role("apm.layers.0.self_attn.q_proj.weight", fam) == ("audio", 0)
    assert classify_tensor_role("audio_projection_layer.linear1.weight", fam) == ("vision_aligner", None)
    assert classify_tensor_role("tts.model.layers.0.self_attn.q_proj.weight", fam) == ("audio", 0)
    assert classify_tensor_role("llm.model.layers.0.linear_attn.in_proj_qkv.weight", fam) == ("linear_attn_in", 0)
    assert classify_tensor_role("llm.model.layers.0.mlp.switch_mlp.down_proj.weight", fam) == ("routed_dn", 0)
    assert classify_tensor_role("llm.model.layers.0.mlp.shared_expert.down_proj.weight", fam) == ("shared_expert", 0)
    assert classify_tensor_role("llm.lm_head.weight", fam) == ("lm_head", None)


def test_minicpmo_55_capabilities_resolution():
    cfg = _minicpmo_55_config()
    caps = build_capabilities({}, cfg)
    ok, msg = validate_capabilities_block(caps)
    assert ok, msg
    assert caps["family"] == "minicpm_o"
    assert caps["reasoning_parser"] == "qwen3"
    assert caps["tool_parser"] == "qwen"
    assert caps["cache_type"] == "hybrid"
    assert caps["modality"] == "multimodal"
    assert caps["has_vision"] is True
    assert caps["has_audio"] is True
