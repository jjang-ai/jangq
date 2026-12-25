"""Comprehensive tests for multi-family JANG/JANGH/JANGHT conversion, Qwen4 MoE,
per-projection up/down/gate/expert overrides, calibration targets + Hessian capture,
and DFly2 / DSpark / DFlash-2 / Native MTP / VL sidecar policies.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as sf_save_torch

from jang_tools.calibrate import _save_module_hessians, matches_calibration_target
from jang_tools.capabilities import FAMILY_MAP, build_capabilities
from jang_tools.pipeline.families import SUPPORTED_FAMILIES, detect_family
from jang_tools.pipeline.janght_builder import (
    convert_model_janght,
    parse_component_spec,
    plan_model_janght,
)


def _make_synthetic_qwen4_dir(root: Path, *, with_dflash2: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "vision_config": {"hidden_size": 64, "depth": 1},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 128,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "vocab_size": 256,
            "hc_count": 4,
            "ple_layer_ids": [1],
            "split_ngram_parts": 2,
            "indexer_n_heads": 2,
            "mtp_num_hidden_layers": 1,
            "layer_types": ["linear_attention", "full_attention"],
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    (root / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 1048576}))
    compat = root / "tokenizer-compat"
    compat.mkdir(exist_ok=True)
    (compat / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (compat / "chat_template.jinja").write_text("{{ messages }}")

    torch.manual_seed(42)
    tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(256, 128, dtype=torch.bfloat16) * 0.02,
        "lm_head.weight": torch.randn(256, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros(128, dtype=torch.bfloat16),
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": torch.randn(32, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.linear_attn.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.conv1d.weight": torch.randn(128, 1, 4, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(32, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(4, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": torch.randn(1, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(4, 128, 64, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.1.self_attn.q_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.1.self_attn.q_norm.weight": torch.zeros(64, dtype=torch.bfloat16),
        "model.language_model.layers.1.self_attn.o_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.1.ple.conv1d.weight": torch.randn(128, 1, 4, dtype=torch.bfloat16),
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": torch.ones(4, dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.1.mlp.experts.gate_up_proj": torch.randn(4, 128, 128, dtype=torch.bfloat16) * 0.02,
        "model.language_model.layers.1.mlp.experts.down_proj": torch.randn(4, 128, 64, dtype=torch.bfloat16) * 0.02,
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.visual.pos_embed.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "mtp.pre_fc_norm_embedding.weight": torch.full((128,), -0.5, dtype=torch.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": torch.full((128,), -0.25, dtype=torch.bfloat16),
        "mtp.hyper_connection_mixer.hc_norm.weight": torch.zeros(128, dtype=torch.bfloat16),
        "mtp.fc_embedding.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
        "mtp.layers.0.mlp.gate.weight": torch.randn(4, 128, dtype=torch.bfloat16) * 0.02,
        "mtp.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 128, 128, dtype=torch.bfloat16) * 0.02,
        "mtp.layers.0.mlp.experts.down_proj": torch.randn(4, 128, 64, dtype=torch.bfloat16) * 0.02,
    }
    sf_save_torch(tensors, str(root / "model-00001-of-00001.safetensors"))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}})
    )

    if with_dflash2:
        df_dir = root / "dflash2"
        df_dir.mkdir(exist_ok=True)
        (df_dir / "config.json").write_text(json.dumps({"model_type": "dflash2"}))
        sf_save_torch(
            {
                "layers.0.mlp.up_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16) * 0.02,
                "predecessor_codebook": torch.randn(16, 64, dtype=torch.bfloat16),
                "successor_codebook": torch.randn(16, 64, dtype=torch.bfloat16),
            },
            str(df_dir / "model.safetensors"),
        )
    return root


def test_all_modern_families_registered_in_capabilities_and_detector():
    expected_mt = [
        "qwen4_moe",
        "qwen4_exp",
        "muse_glimmer",
        "deepseek_v4",
        "deepseek_v41",
        "glm5_next",
        "hy_v4_flash",
        "hy_v3",
        "ernie5_5_moe",
        "step3p7",
        "inkling2",
        "bailing_moe_v3",
        "minimax_m3",
        "mimo_v2_6",
        "nemotron_bolt",
        "gemma4_unified",
        "zaya1_vl",
        "laguna",
        "mistral4",
        "bonsai2",
        "openpangu_v2",
        "spark2_5",
        "nanbeige",
        "kolibri1",
        "k2_horizon",
        "dots3",
        "ergo",
        "minicpm5",
    ]
    for mt in expected_mt:
        assert mt in FAMILY_MAP, f"Missing {mt} from capabilities.FAMILY_MAP"
        spec = detect_family({"model_type": mt, "num_hidden_layers": 8, "hidden_size": 1024})
        assert spec.family != "", f"Empty family for {mt}"
    assert len(SUPPORTED_FAMILIES) >= 28


def test_qwen4_end_to_end_affine_and_janght_contract_and_sidecar_options(tmp_path: Path):
    src = _make_synthetic_qwen4_dir(tmp_path / "src_qwen4", with_dflash2=True)
    # 1. Affine conversion with slim Q6 vision + slim Q4 DFlash-2 (preserving BF16 codebooks) + split gate/up
    out_aff = tmp_path / "out_qwen4_aff"
    plan_aff = plan_model_janght(
        src,
        target_bpw=4.5,
        mode="affine",
        component_overrides={
            "gate_spec": "affine:4",
            "up_spec": "affine:6",
            "down_spec": "affine:4",
            "vision_mode": "q6",
            "mtp_mode": "preserve",
            "ple_mode": "q4",
        },
    )
    res_aff = convert_model_janght(
        src,
        out_aff,
        plan_aff,
        device="cpu",
        page_align=16384,
        vision_mode="q6",
        mtp_mode="preserve",
        dflash_mode="q4",
    )
    assert res_aff["family"] == "qwen4_moe"
    assert (out_aff / "tokenizer.json").is_file()
    assert (out_aff / "chat_template.jinja").is_file()
    cfg = json.loads((out_aff / "config.json").read_text())
    jcfg = json.loads((out_aff / "jang_config.json").read_text())
    wm = json.loads((out_aff / "model.safetensors.index.json").read_text())["weight_map"]

    assert jcfg["norm_convention"] == "runtime_plus1_applied"
    assert jcfg["capabilities"]["tool_parser"] == "qwen"
    assert jcfg["capabilities"]["reasoning_parser"] == "qwen3"
    assert jcfg["reasoning"]["supported_reasoning_efforts"] == ["low", "high", "xhigh"]
    assert "language_model.layers.1.ple.ngram_embedding.shards.0.weight" in jcfg["bit_map"]
    # Split gate_proj (4-bit) vs up_proj (6-bit) on fused gate_up_proj
    assert cfg["quantization"]["language_model.layers.0.mlp.switch_mlp.gate_proj"]["bits"] == 4
    assert cfg["quantization"]["language_model.layers.0.mlp.switch_mlp.up_proj"]["bits"] == 6
    # MTP experts split & norm shift verified: hc_norm shifted to +1, pre_fc_norm untouched (-0.5)
    assert "mtp.layers.0.mlp.switch_mlp.gate_proj.weight" in wm
    assert "mtp.layers.0.mlp.gate.weight" in wm
    assert "mtp.layers.0.mlp.gate.scales" not in wm
    assert "language_model.layers.0.mlp.shared_expert_gate.scales" not in wm
    # Vision Q6 quantized linears, kept pos_embed lossless
    assert cfg["quantization"]["visual.blocks.0.attn.qkv"]["bits"] == 6
    assert "visual.pos_embed.scales" not in wm
    # DFlash-2 slim Q4 quantized linears, kept Markov codebooks BF16
    df_cfg = json.loads((out_aff / "dflash2" / "config.json").read_text())
    assert df_cfg["quantization"]["layers.0.mlp.up_proj"]["bits"] == 4
    from safetensors import safe_open
    with safe_open(str(out_aff / "dflash2" / "model.safetensors"), framework="pt") as sf:
        assert "predecessor_codebook" in sf.keys()
        assert sf.get_tensor("predecessor_codebook").dtype == torch.bfloat16
    # Verify exact norm shifts on saved bundle
    with safe_open(str(out_aff / wm["mtp.hyper_connection_mixer.hc_norm.weight"]), framework="pt") as sf:
        assert float(sf.get_tensor("mtp.hyper_connection_mixer.hc_norm.weight").float().mean()) == pytest.approx(1.0, abs=1e-2)
    with safe_open(str(out_aff / wm["mtp.pre_fc_norm_embedding.weight"]), framework="pt") as sf:
        assert float(sf.get_tensor("mtp.pre_fc_norm_embedding.weight").float().mean()) == pytest.approx(-0.5, abs=1e-2)
    with safe_open(str(out_aff / wm["language_model.layers.0.linear_attn.norm.weight"]), framework="pt") as sf:
        assert float(sf.get_tensor("language_model.layers.0.linear_attn.norm.weight").float().mean()) == pytest.approx(1.0, abs=1e-2)

    # 2. JANGHT conversion with explicit JANGT gu + JANGH dn + strip VL & strip MTP & strip DFlash-2
    out_ht = tmp_path / "out_qwen4_ht"
    plan_ht = plan_model_janght(
        src,
        target_bpw=2.5,
        mode="janght",
        component_overrides={
            "gate_up_spec": "jangt:2.0",
            "down_spec": "jangtq2:3",
            "vision_mode": "strip",
            "mtp_mode": "strip",
        },
    )
    res_ht = convert_model_janght(
        src,
        out_ht,
        plan_ht,
        device="cpu",
        page_align=16384,
        vision_mode="strip",
        mtp_mode="strip",
        dflash_mode="strip",
    )
    cfg_ht = json.loads((out_ht / "config.json").read_text())
    wm_ht = json.loads((out_ht / "model.safetensors.index.json").read_text())["weight_map"]
    # JANGT/JANGH routed experts MUST use model.layers.L.mlp.switch_mlp.* contract prefix
    assert "model.layers.0.mlp.switch_mlp.gate_proj" in cfg_ht["quantization"]
    assert cfg_ht["quantization"]["model.layers.0.mlp.switch_mlp.gate_proj"]["mode"] == "jangt"
    assert cfg_ht["quantization"]["model.layers.0.mlp.switch_mlp.down_proj"]["mode"] == "jangtq2"
    assert "model.layers.0.mlp.switch_mlp.gate_proj.jt_packed" in wm_ht
    assert "model.layers.0.mlp.switch_mlp.down_proj.tq2_packed" in wm_ht
    assert not any(k.startswith("visual.") for k in wm_ht)
    assert not any(k.startswith("mtp.") for k in wm_ht)
    assert not (out_ht / "dflash2").exists()
    assert res_ht["jangh_widths"] == [3]


def test_calibration_target_filters_and_hessian_save(tmp_path: Path):
    assert matches_calibration_target("model.layers.0.mlp.experts.0.down_proj", "experts")
    assert matches_calibration_target("model.layers.0.mlp.down_proj", "down_only")
    assert not matches_calibration_target("model.layers.0.mlp.up_proj", "down_only")
    assert matches_calibration_target("model.layers.0.mlp.up_proj", "up_down")
    assert matches_calibration_target("model.layers.0.mlp.down_proj", "up_down")
    assert not matches_calibration_target("model.layers.0.self_attn.q_proj", "up_down")
    assert matches_calibration_target("model.layers.0.self_attn.q_proj", "attn_mlp")

    h_dir, cnt = _save_module_hessians(
        tmp_path / "hessians",
        {"model.layers.0.mlp.down_proj": {"H_q": np.eye(16, dtype=np.float32), "count": 128}},
    )
    assert cnt == 1
    assert (h_dir / "model.layers.0.mlp.down_proj.safetensors").is_file()
    assert parse_component_spec("jangtq2:3") == {"mode": "jangtq2", "bits": 3, "rotation": "hadamard32"}
    assert parse_component_spec("jangt:2.5")["kbits"] == 2.5
    assert parse_component_spec("affine:4:32") == {"mode": "affine", "bits": 4, "group_size": 32}
