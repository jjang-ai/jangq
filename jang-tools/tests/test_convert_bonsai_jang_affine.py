from jang_tools.convert_bonsai_jang_affine import (
    PROFILE_BY_BITS,
    _drop_unbacked_mtp_metadata,
    _patch_eos_mapping,
    classify_tensor,
    sanitize_key,
)


def test_bonsai_profiles_are_affine_not_jangtq():
    assert PROFILE_BY_BITS == {
        1: "JANG_AFFINE_1BIT",
        2: "JANG_AFFINE_TERNARY_2BIT",
    }
    assert all("JANGTQ" not in profile for profile in PROFILE_BY_BITS.values())


def test_text_embeddings_attention_mlp_and_lm_head_share_requested_bits():
    names_and_shapes = {
        "model.language_model.embed_tokens.weight": (248320, 5120),
        "model.language_model.layers.3.self_attn.q_proj.weight": (12288, 5120),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (
            10240,
            5120,
        ),
        "model.language_model.layers.0.mlp.gate_proj.weight": (17408, 5120),
        "lm_head.weight": (248320, 5120),
    }
    for name, shape in names_and_shapes.items():
        policy = classify_tensor(name, shape, text_bits=1)
        assert policy.method == "discrete_affine"
        assert policy.bits == 1
        assert policy.group_size == 128


def test_dense_bonsai_state_tensors_stay_float16():
    names_and_shapes = {
        "model.language_model.layers.0.input_layernorm.weight": (5120,),
        "model.language_model.layers.0.linear_attn.A_log": (48,),
        "model.language_model.layers.0.linear_attn.dt_bias": (48,),
        "model.language_model.layers.0.linear_attn.conv1d.weight": (10240, 1, 4),
    }
    for name, shape in names_and_shapes.items():
        policy = classify_tensor(name, shape, text_bits=1)
        assert policy.method == "passthrough"
        assert policy.bits == 16


def test_vision_policy_quantizes_supported_linears_and_preserves_incompatible_fc2():
    qkv = classify_tensor(
        "model.visual.blocks.0.attn.qkv.weight", (3456, 1152), text_bits=1
    )
    fc2 = classify_tensor(
        "model.visual.blocks.0.mlp.linear_fc2.weight", (1152, 4304), text_bits=1
    )
    patch = classify_tensor(
        "model.visual.patch_embed.proj.weight", (1152, 3, 2, 16, 16), text_bits=1
    )

    assert (qkv.method, qkv.bits, qkv.group_size) == ("mlx_affine", 4, 64)
    assert fc2.method == "passthrough"
    assert "incompatible" in fc2.reason
    assert patch.method == "passthrough"


def test_vlm_key_sanitization_keeps_untied_head_under_language_model():
    assert sanitize_key("lm_head.weight") == "language_model.lm_head.weight"
    assert (
        sanitize_key("model.language_model.layers.0.mlp.down_proj.weight")
        == "language_model.model.layers.0.mlp.down_proj.weight"
    )
    assert (
        sanitize_key("model.visual.patch_embed.proj.weight")
        == "vision_tower.patch_embed.proj.weight"
    )


def test_qwen35_eos_fix_deduplicates_im_end():
    assert _patch_eos_mapping(248044) == 248046
    assert _patch_eos_mapping([248046, 248044]) == [248046]


def test_bonsai_config_drops_unbacked_mtp_claims():
    config = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
        },
    }

    assert _drop_unbacked_mtp_metadata(config) == {
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text"},
    }
