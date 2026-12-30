"""End-to-end tests for Hy4.1-flash native NVFP4 decoding, Engram SSD isolation, DFly2, and ViT."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from jang_tools.format.v2_check import check_v2_bundle
from jang_tools.pipeline.families import classify_tensor_role, detect_family
from jang_tools.pipeline.janght_builder import (
    _dequant_native_fp_tensor,
    convert_model_janght,
    plan_model_janght,
    read_checkpoint_headers,
)


def _encode_nvfp4_synthetic(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode float32 [N, K] into compressed-tensors NVFP4 (u8 packed, fp8_e4m3fn scale, f32 wgs, f32 igs)."""
    N, K = w.shape
    assert K % 16 == 0
    amax = float(w.abs().amax().item())
    # Match compressed-tensors convention: s2 = amax / (6.0 * 448.0), wgs = 1 / s2
    s2 = max(amax / (6.0 * 448.0), 1e-12)
    wgs = torch.tensor([1.0 / s2], dtype=torch.float32)
    igs = torch.tensor([128.0], dtype=torch.float32)

    wg = w.reshape(N, K // 16, 16)
    g_amax = wg.abs().amax(dim=-1).clamp_min(1e-12)
    sf_fp8 = (g_amax / (6.0 * s2)).clamp(max=448.0).to(torch.float8_e4m3fn)
    eff_scale = sf_fp8.float() * s2

    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    normed = wg / eff_scale.unsqueeze(-1).clamp_min(1e-12)
    idx = (normed.unsqueeze(-1) - e2m1).abs().argmin(dim=-1).to(torch.uint8)
    idx = idx.reshape(N, K // 2, 2)
    packed = (idx[..., 0] & 0x0F) | ((idx[..., 1] & 0x0F) << 4)
    return packed.contiguous(), sf_fp8.contiguous(), wgs, igs


def _build_tiny_hy41_nvfp4(root: Path, draft_nvfp4: bool = False) -> tuple[Path, dict[str, torch.Tensor]]:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "dtype": "bfloat16",
        "dfly_num_hidden_layers": 1,
        "text_config": {
            "model_type": "hy_v4_flash",
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "routed_expert_hidden_size": 64,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "vocab_size": 256,
            "kv_lora_rank": 64,
            "q_lora_rank": 64,
            "num_attention_heads": 4,
            "engram_layer_ids": [2],
            "engram_vocab_size": [64, 64],
            "swiglu_limit": 10.0,
        },
        "vision_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))

    g = torch.Generator().manual_seed(123)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.hc_head.hc_head_fn": torch.randn(4, 512, generator=g, dtype=torch.float32),
        "model.hc_head.hc_head_base": torch.zeros(4, dtype=torch.float32),
        "model.hc_head.hc_head_scale": torch.ones(1, dtype=torch.float32),
        # L0 dense
        "model.layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_a_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.self_attn.linear_gate.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.self_attn.compressed_indexer.key_value_projection.weight": torch.randn(64, 64, generator=g, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(128, 256, generator=g, dtype=torch.bfloat16),
        # L1 MoE + Engram
        "model.layers.1.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.layers.1.engram_layer.multi_head_embedding.embedding.weight": torch.randn(64, 96, generator=g, dtype=torch.bfloat16),
        "model.layers.1.engram_layer.lookup_table": torch.arange(256, dtype=torch.int32),
        "model.layers.1.engram_layer.value_proj.weight": torch.randn(128, 64, generator=g, dtype=torch.bfloat16),
        "model.layers.1.mlp.gate.weight": torch.randn(4, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.1.mlp.routed_expert_down_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.1.mlp.routed_expert_up_proj.weight": torch.randn(128, 64, generator=g, dtype=torch.bfloat16),
        "model.layers.1.mlp.shared_experts.gate_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.1.mlp.shared_experts.up_proj.weight": torch.randn(64, 128, generator=g, dtype=torch.bfloat16),
        "model.layers.1.mlp.shared_experts.down_proj.weight": torch.randn(128, 64, generator=g, dtype=torch.bfloat16),
        # DFly2 inline
        "model.dfly_layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.dfly_layers.mtp_fusion.eh_proj.weight": torch.randn(128, 256, generator=g, dtype=torch.bfloat16),
        "model.dfly_layers.0.self_attn.o_proj.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "model.dfly_layers.0.mlp.gate_proj.weight": torch.randn(256, 128, generator=g, dtype=torch.bfloat16),
        # ViT
        "vit.embeddings.patch_embedding.weight": torch.randn(64, 3, 4, 4, generator=g, dtype=torch.bfloat16),
        "vit.perceive.proj.0.weight": torch.randn(128, 128, generator=g, dtype=torch.bfloat16),
        "vit.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16),
        "vit.layers.0.mlp.dense_h_to_4h.weight": torch.randn(128, 64, generator=g, dtype=torch.bfloat16),
    }

    expert_refs: dict[str, torch.Tensor] = {}
    nvfp4 = [f"model.layers.1.mlp.experts.{e}.{p}_proj" for e in range(4) for p in ("gate", "up", "down")]
    if draft_nvfp4:
        nvfp4 += [name.replace("layers.1", "dfly_layers.1") for name in nvfp4] + ["model.dfly_layers.0.mlp.up_proj"]
    for base in nvfp4:
        w = torch.randn(64, 64, generator=g, dtype=torch.float32) * 0.1
        pk, sf, wgs, igs = _encode_nvfp4_synthetic(w)
        tensors[f"{base}.weight_packed"] = pk
        tensors[f"{base}.weight_scale"] = sf
        tensors[f"{base}.weight_global_scale"] = wgs
        tensors[f"{base}.input_global_scale"] = igs
        expert_refs[base] = _dequant_native_fp_tensor(pk, sf, "nvfp4", global_scale_t=wgs)

    save_file(tensors, str(root / "model-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00001.safetensors" for k in tensors}
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    return root, expert_refs


def test_hy41_nvfp4_detect_plan_and_convert_affine_and_jangh(tmp_path: Path):
    src, expert_refs = _build_tiny_hy41_nvfp4(tmp_path / "src_hy41")
    meta, _ = read_checkpoint_headers(src)
    fam = detect_family(src, tensor_names=list(meta.keys()))

    assert fam.family == "hy_v4_flash"
    assert fam.has_ple_or_engram is True
    assert fam.has_vision is True
    assert fam.has_dfly2 is True
    assert fam.supports_up_down_fold is False

    # Verify NVFP4 sibling detection
    e0_info = meta["model.layers.1.mlp.experts.0.gate_proj.weight_packed"]
    assert e0_info["native_format"] == "nvfp4"
    assert e0_info["logical_shape"] == [64, 64]
    assert meta["model.layers.1.mlp.experts.0.gate_proj.weight_scale"]["is_scale_sibling"] is True
    assert meta["model.layers.1.mlp.experts.0.gate_proj.weight_global_scale"]["is_scale_sibling"] is True
    assert meta["model.layers.1.mlp.experts.0.gate_proj.input_global_scale"]["is_scale_sibling"] is True

    # Verify role classification
    assert classify_tensor_role("vit.layers.0.self_attn.q_proj.weight", fam)[0] == "vision"
    assert classify_tensor_role("vit.perceive.proj.0.weight", fam)[0] == "vision_aligner"
    assert classify_tensor_role("model.dfly_layers.0.mlp.gate_proj.weight", fam)[0] == "drafter"
    assert classify_tensor_role("model.layers.1.engram_layer.multi_head_embedding.embedding.weight", fam)[0] == "ple_table"
    assert classify_tensor_role("model.layers.1.engram_layer.value_proj.weight", fam)[0] == "mla_latent"
    assert classify_tensor_role("model.layers.0.self_attn.linear_gate.weight", fam)[0] == "attn_qkv"

    # 1. Affine JANG4M-style conversion: 3D fused experts.gate_up_proj + experts.down_proj + isolated Engram
    plan_aff = plan_model_janght(
        src,
        target_bpw=4.5,
        mode="affine",
        component_overrides={"vision_mode": "q8", "dfly_mode": "q8"},
    )
    out_aff = tmp_path / "out_hy41_jang4m"
    rep_aff = convert_model_janght(src, out_aff, plan_aff, device="cpu")
    assert rep_aff["ple_isolated_shards"] is True
    cfg_aff = json.loads((out_aff / "config.json").read_text())
    assert "quantization_config" not in cfg_aff
    wm_aff = json.loads((out_aff / "model.safetensors.index.json").read_text())["weight_map"]
    # 3D stacked experts
    assert "model.layers.1.mlp.experts.gate_up_proj.weight" in wm_aff
    assert "model.layers.1.mlp.experts.down_proj.weight" in wm_aff
    # Protected BF16/FP32 tensors preserved verbatim
    assert "vit.perceive.proj.0.weight" in wm_aff
    assert "model.dfly_layers.mtp_fusion.eh_proj.weight" in wm_aff
    assert "model.layers.1.mlp.gate.weight" in wm_aff
    assert "model.layers.1.engram_layer.multi_head_embedding.embedding.weight" in wm_aff
    # Engram isolated into its own shard (not sharing shard with trunk/experts)
    engram_shard = wm_aff["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"]
    assert engram_shard != wm_aff["model.layers.1.mlp.experts.gate_up_proj.weight"]
    # DFly2 and ViT quantized to Q8
    assert cfg_aff["quantization"]["model.dfly_layers.0.mlp.gate_proj"]["bits"] == 8
    assert cfg_aff["quantization"]["vit.layers.0.self_attn.q_proj"]["bits"] == 8
    # v2 bundle validator passes cleanly
    v2_ok, v2_errs = check_v2_bundle(out_aff)
    assert v2_ok, v2_errs

    # 2. JANGH2 conversion: 3D fused tq2_packed + tq2_scales
    plan_jh = plan_model_janght(
        src,
        target_bpw=2.5,
        mode="jangh",
        component_overrides={"gate_up_spec": "jh2", "down_spec": "jh2", "vision_mode": "q6", "dfly_mode": "q6"},
    )
    out_jh = tmp_path / "out_hy41_jangh2"
    convert_model_janght(src, out_jh, plan_jh, device="cpu")
    wm_jh = json.loads((out_jh / "model.safetensors.index.json").read_text())["weight_map"]
    assert "model.layers.1.mlp.experts.gate_up_proj.tq2_packed" in wm_jh
    assert "model.layers.1.mlp.experts.down_proj.tq2_packed" in wm_jh
    v2_jh_ok, v2_jh_errs = check_v2_bundle(out_jh)
    assert v2_jh_ok, v2_jh_errs


@pytest.mark.parametrize("mode", ["strip", "q4", "q8", "preserve", None])
def test_affine_inline_dfly_mode(tmp_path, monkeypatch, mode):
    from jang_tools import __main__ as cli

    src, _ = _build_tiny_hy41_nvfp4(tmp_path / "src")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "jang", "affine", str(src), "-o", str(out), "--device", "cpu",
        "--gate-up-spec", "affine:4", "--down-spec", "affine:4",
        *(["--dfly-mode", mode] if mode else []),
    ])
    cli.main()
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    quant = json.loads((out / "config.json").read_text())["quantization"]
    assert "model.layers.1.mlp.experts.gate_up_proj.weight" in wm
    prefix = "model.dfly_layers."
    if mode == "strip":
        assert not any(k.startswith(prefix) for k in wm)
        assert not any(k.startswith(prefix) for k in quant)
        assert not detect_family(out, tensor_names=list(wm)).has_dfly2
        return

    assert prefix + "0.input_layernorm.weight" in wm
    assert prefix + "mtp_fusion.eh_proj.weight" in wm
    for name in ("0.mlp.gate_proj", "0.self_attn.o_proj"):
        base = prefix + name
        key = base + ".weight"
        with safe_open(out / wm[key], framework="pt") as f:
            weight = f.get_tensor(key)
        if mode == "preserve":
            assert base not in quant
            with safe_open(src / "model-00001-of-00001.safetensors", framework="pt") as f:
                assert torch.equal(weight, f.get_tensor(key))
        else:
            bits = int(mode[1:]) if mode else 8  # default for an embedded draft
            assert quant[base]["bits"] == bits
            assert weight.shape[1] * 32 == 128 * bits
            assert base + ".scales" in wm and base + ".biases" in wm


@pytest.mark.parametrize("mode", ["preserve", "strip"])
def test_dfly_mode_with_an_nvfp4_draft(tmp_path, monkeypatch, mode):
    from jang_tools import __main__ as cli

    src, refs = _build_tiny_hy41_nvfp4(tmp_path / "src", draft_nvfp4=True)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["jang", "affine", str(src), "-o", str(out), "--device", "cpu",
                                      "--dfly-mode", mode])
    cli.main()
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    quant = json.loads((out / "config.json").read_text())["quantization"]
    if mode == "strip":
        assert not any("dfly_layers." in k for k in [*wm, *quant])
        return
    experts = "model.dfly_layers.1.mlp.experts."
    stacks = {p: torch.stack([refs[f"{experts}{e}.{p}_proj"] for e in range(4)]) for p in ("gate", "up", "down")}
    expected = {
        experts + "gate_up_proj.weight": torch.cat([stacks["gate"], stacks["up"]], dim=1),
        experts + "down_proj.weight": stacks["down"],
        "model.dfly_layers.0.mlp.up_proj.weight": refs["model.dfly_layers.0.mlp.up_proj"],
    }
    assert {k for k in wm if k.startswith(experts)} == {k for k in expected if k.startswith(experts)}
    assert not any("weight_packed" in k or "global_scale" in k for k in wm if "dfly_layers." in k)
    assert not any("dfly_layers." in k for k in quant)
    for key, want in expected.items():
        with safe_open(out / wm[key], framework="pt") as f:
            assert torch.equal(f.get_tensor(key), want.to(torch.bfloat16)), key
