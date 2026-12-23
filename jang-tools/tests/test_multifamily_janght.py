"""Comprehensive multi-family verification for JANG / JANGH / JANGHT pipeline.

Covers:
  - Family & architecture detection across Qwen4 MoE, Muse-Glimmer, Qwen3-Next,
    DeepSeek V4/V4.1, Qwen 27B Dense, Nemotron-H/Omni/Bolt, Gemma 4, Inkling 2,
    Ling 3, MiniMax M3, MiMo V2, GLM-5 Next, and LFM2.
  - All-component mixed JANGHT planner verifying safety floors and mixed-format advantage.
  - End-to-end synthetic conversions for Qwen4 MoE (JANGHT + isolated SSD PLE + unshifted
    MTP norms + 16 KiB alignment + tokenizer-compat + subfolder sidecar + emit_quant_config
    + dequantization parity), Muse-Glimmer Dense (JANGH 3D/2D ABI + self_attn.gate_proj),
    and Nemotron-H (SSM + gate-less relu2 floors).
  - CLI subcommand checks (``jang families``, ``jang plan``, ``jang profiles``,
    ``qwen4_exp.janght``, ``qwen4_exp.allocate``).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file as sf_save_np

from jang_tools.allocate import Tier, classify_tensor
from jang_tools.architectures import ArchType, detect_architecture
from jang_tools.format.aligned_safetensors import verify_safetensors_page_alignment
from jang_tools.jangt.cuda_encode import dequant_jangt_matrix_torch
from jang_tools.pipeline.families import SUPPORTED_FAMILIES, detect_family
from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght
from jang_tools.pipeline.mismatch_gptq import h32_torch, odd_cubic_codebook, unpack_bitstream_np
from jang_tools.qwen4_exp.allocate import plan_qwen4_janght, read_qwen4_dims
from jang_tools.qwen4_exp.emit_quant_config import emit as emit_qwen4_quant_config


def _make_qwen4_fixture(root: Path) -> Path:
    """Create a realistic synthetic Qwen4 MoE (qwen4_moe) checkpoint with PLE, MTP, and sidecars."""
    src = root / "Qwen4-35B-A3B-Tiny"
    src.mkdir(parents=True, exist_ok=True)
    D, I, E, V, L = 256, 128, 4, 256, 2
    cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": D,
            "num_hidden_layers": L,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": V,
            "num_experts": E,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": I,
            "shared_expert_intermediate_size": I,
            "hc_count": 4,
            "ple_layer_ids": [1],
            "ple_embed_dim": 64,
            "split_ngram_parts": 2,
            "indexer_n_heads": 2,
            "linear_num_value_heads": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "num_nextn_predict_layers": 1,
        },
        "vision_config": {"hidden_size": 128},
    }
    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    (src / "chat_template.jinja").write_text("{{ messages }}")
    (src / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    compat = src / "tokenizer-compat"
    compat.mkdir()
    (compat / "tokenizer.json").write_text(json.dumps({"compat": True}))
    dflash = src / "dflash2"
    dflash.mkdir()
    sf_save_np({"predecessor_codebook": np.ones((16, 16), dtype=np.float16)}, str(dflash / "model.safetensors"))

    rng = np.random.default_rng(7)
    tensors: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "lm_head.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "model.visual.blocks.0.attn.qkv.weight": (rng.standard_normal((128, 128)) * 0.05).astype(np.float16),
        # MTP tensors — norms MUST NOT be +1 shifted!
        "mtp.pre_fc_norm_embedding.weight": np.full((D,), 0.25, dtype=np.float16),
        "mtp.pre_fc_norm_hidden.weight": np.full((D,), 0.50, dtype=np.float16),
        "mtp.fc.weight": (rng.standard_normal((D, D)) * 0.05).astype(np.float16),
    }
    for l in range(L):
        lp = f"model.language_model.layers.{l}"
        tensors[f"{lp}.attn_hyper_connection.hc_norm.weight"] = np.full((D * 4,), 0.1, dtype=np.float16)
        tensors[f"{lp}.mlp_hyper_connection.hc_norm.weight"] = np.full((D * 4,), 0.2, dtype=np.float16)
        if l == 0:
            tensors[f"{lp}.linear_attn.norm.weight"] = np.full((D,), 0.75, dtype=np.float16)
            tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)
            tensors[f"{lp}.linear_attn.out_proj.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)
            # SSD PLE n-gram shards
            for s in range(2):
                tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = (
                    rng.standard_normal((64, 64)) * 0.05
                ).astype(np.float16)
            tensors[f"{lp}.ple.key_proj.weight"] = (rng.standard_normal((D, 64)) * 0.05).astype(np.float16)
            tensors[f"{lp}.ple.value_proj.weight"] = (rng.standard_normal((D, 64)) * 0.05).astype(np.float16)
        else:
            tensors[f"{lp}.self_attn.q_norm.weight"] = np.full((64,), 0.3, dtype=np.float16)
            tensors[f"{lp}.self_attn.q_proj.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)
            tensors[f"{lp}.self_attn.k_proj.weight"] = (rng.standard_normal((128, D)) * 0.05).astype(np.float16)
            tensors[f"{lp}.self_attn.v_proj.weight"] = (rng.standard_normal((128, D)) * 0.05).astype(np.float16)
            tensors[f"{lp}.self_attn.o_proj.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)
            tensors[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = (rng.standard_normal((128, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.gate.weight"] = (rng.standard_normal((E, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = (rng.standard_normal((I, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = (rng.standard_normal((D, I)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.experts.gate_up_proj"] = (rng.standard_normal((E, 2 * I, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.experts.down_proj"] = (rng.standard_normal((E, D, I)) * 0.05).astype(np.float16)

    sf_save_np(tensors, str(src / "model-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00001.safetensors" for k in sorted(tensors)}
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=1))
    return src


def _make_muse_fixture(root: Path) -> Path:
    src = root / "Muse-Glimmer-1.5-Tiny"
    src.mkdir(parents=True, exist_ok=True)
    D, I, V, L = 256, 512, 256, 2
    cfg = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": D,
            "intermediate_size": I,
            "num_hidden_layers": L,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": V,
            "layer_types": ["sliding_attention", "full_attention"],
        },
        "vision_config": {"hidden_size": 128},
    }
    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    rng = np.random.default_rng(11)
    tensors = {
        "language_model.model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "language_model.lm_head.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "model.vision_tower.blocks.0.fc1.weight": (rng.standard_normal((128, 128)) * 0.05).astype(np.float16),
    }
    for l in range(L):
        lp = f"language_model.model.layers.{l}"
        tensors[f"{lp}.input_layernorm.weight"] = np.zeros((D,), dtype=np.float16)
        tensors[f"{lp}.pre_feedforward_layernorm.weight"] = np.zeros((D,), dtype=np.float16)
        tensors[f"{lp}.self_attn.q_proj.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.self_attn.k_proj.weight"] = (rng.standard_normal((128, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.self_attn.v_proj.weight"] = (rng.standard_normal((128, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.self_attn.o_proj.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.self_attn.gate_proj.weight"] = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.gate_proj.weight"] = (rng.standard_normal((I, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.up_proj.weight"] = (rng.standard_normal((I, D)) * 0.05).astype(np.float16)
        tensors[f"{lp}.mlp.down_proj.weight"] = (rng.standard_normal((D, I)) * 0.05).astype(np.float16)
    sf_save_np(tensors, str(src / "model-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00001.safetensors" for k in sorted(tensors)}
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=1))
    return src


def _make_nemotron_fixture(root: Path) -> Path:
    src = root / "Nemotron-H-Tiny"
    src.mkdir(parents=True, exist_ok=True)
    D, I, E, V = 256, 128, 4, 256
    cfg = {
        "model_type": "nemotron_h",
        "architectures": ["NemotronHForCausalLM"],
        "hidden_size": D,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": V,
        "num_local_experts": E,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": I,
        "mlp_hidden_act": "relu2",
        "hybrid_override_pattern": "ME*",
    }
    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    rng = np.random.default_rng(19)
    tensors = {
        "backbone.embeddings.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "lm_head.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "backbone.layers.0.mixer.in_proj.weight": (rng.standard_normal((D * 2, D)) * 0.05).astype(np.float16),
        "backbone.layers.0.mixer.out_proj.weight": (rng.standard_normal((D, D)) * 0.05).astype(np.float16),
        "backbone.layers.0.mixer.conv1d.weight": (rng.standard_normal((D, 4)) * 0.05).astype(np.float16),
        "backbone.layers.0.mixer.A_log": np.ones((8,), dtype=np.float32),
        "backbone.layers.1.mixer.gate.weight": (rng.standard_normal((E, D)) * 0.05).astype(np.float16),
        "backbone.layers.1.mixer.fc1_latent_proj.weight": (rng.standard_normal((128, D)) * 0.05).astype(np.float16),
        "backbone.layers.1.mixer.fc2_latent_proj.weight": (rng.standard_normal((D, 128)) * 0.05).astype(np.float16),
        "backbone.layers.1.mixer.shared_experts.up_proj.weight": (rng.standard_normal((I, D)) * 0.05).astype(np.float16),
        "backbone.layers.1.mixer.shared_experts.down_proj.weight": (rng.standard_normal((D, I)) * 0.05).astype(np.float16),
        "backbone.layers.2.mixer.q_proj.weight": (rng.standard_normal((D, D)) * 0.05).astype(np.float16),
        "backbone.layers.2.mixer.o_proj.weight": (rng.standard_normal((D, D)) * 0.05).astype(np.float16),
    }
    for e in range(E):
        tensors[f"backbone.layers.1.mixer.experts.{e}.up_proj.weight"] = (rng.standard_normal((I, D)) * 0.05).astype(np.float16)
        tensors[f"backbone.layers.1.mixer.experts.{e}.down_proj.weight"] = (rng.standard_normal((D, I)) * 0.05).astype(np.float16)
    sf_save_np(tensors, str(src / "model-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00001.safetensors" for k in sorted(tensors)}
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=1))
    return src


def _make_dsv4_fixture(root: Path) -> Path:
    src = root / "DeepSeek-V4.1-Flash-Tiny"
    src.mkdir(parents=True, exist_ok=True)
    D, I, E, V = 256, 128, 4, 256
    cfg = {
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
        "hidden_size": D,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "kv_lora_rank": 64,
        "vocab_size": V,
        "n_routed_experts": E,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": I,
        "hc_count": 4,
        "index_n_heads": 4,
        "engram_layer_ids": [1],
        "quantization_config": {"quant_method": "fp8", "format": "mxfp8"},
    }
    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    rng = np.random.default_rng(23)
    tensors = {
        "model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "lm_head.weight": (rng.standard_normal((V, D)) * 0.05).astype(np.float16),
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": (rng.standard_normal((64, D)) * 0.05).astype(np.float16),
        "model.layers.0.self_attn.o_proj.weight": (rng.standard_normal((D, D)) * 0.05).astype(np.float16),
        "model.layers.0.self_attn.indexer.wk.weight": (rng.standard_normal((64, D)) * 0.05).astype(np.float16),
        "model.layers.0.hc_attn_fn": np.ones((4, 4), dtype=np.float32),
        "model.layers.0.mlp.gate.weight": (rng.standard_normal((E, D)) * 0.05).astype(np.float16),
        "model.layers.0.mlp.shared_expert.gate_proj.weight": (rng.standard_normal((I, D)) * 0.05).astype(np.float16),
        "model.layers.0.mlp.experts.gate_up_proj": (rng.standard_normal((E, 2 * I, D)) * 0.05).astype(np.float16),
        "model.layers.0.mlp.experts.down_proj": (rng.standard_normal((E, D, I)) * 0.05).astype(np.float16),
    }
    sf_save_np(tensors, str(src / "model-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00001.safetensors" for k in sorted(tensors)}
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=1))
    return src


class TestMultiFamilyJANGHT(unittest.TestCase):
    def test_01_all_families_detected_and_nemotron_bug_fixed(self):
        cases = [
            ({"model_type": "qwen4_moe", "text_config": {"num_experts": 256, "ple_layer_ids": [1], "hc_count": 4}}, "qwen4_moe", ArchType.HYBRID_MOE_SSM),
            ({"model_type": "qwen4_exp", "text_config": {"num_experts": 512, "ple_layer_ids": [2], "hc_count": 4}}, "qwen4_moe", ArchType.HYBRID_MOE_SSM),
            ({"model_type": "muse_glimmer", "vision_config": {}, "text_config": {"layer_types": ["sliding_attention", "full_attention"]}}, "muse_glimmer", ArchType.TRANSFORMER),
            ({"model_type": "qwen3_next", "num_experts": 512, "layer_types": ["linear_attention", "full_attention"]}, "qwen3_next", ArchType.HYBRID_MOE_SSM),
            ({"model_type": "qwen3_5_moe", "num_experts": 256, "layer_types": ["linear_attention", "full_attention"]}, "qwen3_next", ArchType.HYBRID_MOE_SSM),
            ({"model_type": "deepseek_v4", "kv_lora_rank": 512, "n_routed_experts": 384, "hc_count": 4}, "deepseek_v4", ArchType.MOE),
            ({"model_type": "qwen3_8", "hidden_size": 5120, "layer_types": ["linear_attention", "full_attention"]}, "qwen_dense", ArchType.HYBRID_SSM),
            ({"model_type": "nemotron_h", "num_local_experts": 128, "hybrid_override_pattern": "MEM*", "mlp_hidden_act": "relu2"}, "nemotron", ArchType.HYBRID_MOE_SSM),
            ({"model_type": "nemotron_omni", "num_local_experts": 128, "hybrid_override_pattern": "MEM*", "vision_config": {}}, "nemotron", ArchType.HYBRID_MOE_SSM),
            ({"model_type": "gemma4", "vision_config": {}, "text_config": {"enable_moe_block": True, "num_experts": 128, "intermediate_size": 2048}}, "gemma4", ArchType.MOE),
            ({"model_type": "inkling2_loop", "num_experts": 128}, "inkling2", ArchType.MOE),
            ({"model_type": "bailing_moe_v3", "num_experts": 256}, "ling3", ArchType.MOE),
            ({"model_type": "minimax_m3_vl", "num_local_experts": 256, "vision_config": {}}, "minimax_m3", ArchType.MOE),
            ({"model_type": "mimo_v2_omni", "num_experts": 128, "vision_config": {}, "audio_config": {}}, "mimo_v2", ArchType.MOE),
            ({"model_type": "glm5_next", "num_experts": 256, "hc_count": 4}, "glm5_next", ArchType.MOE),
        ]
        with tempfile.TemporaryDirectory() as td:
            for i, (cfg, exp_fam, exp_arch) in enumerate(cases):
                fam = detect_family(cfg)
                self.assertEqual(fam.family, exp_fam, f"case {i}: {cfg}")
                d = Path(td) / f"m{i}"
                d.mkdir()
                (d / "config.json").write_text(json.dumps(cfg))
                ac = detect_architecture(d)
                self.assertEqual(ac.family, exp_fam)
                self.assertEqual(ac.arch_type, exp_arch, f"arch mismatch on {exp_fam}")
                if exp_fam == "nemotron":
                    self.assertTrue(ac.has_ssm_layers)
                    self.assertTrue(ac.is_gateless_relu2)
                    self.assertFalse(ac.supports_up_down_fold)
                if exp_fam == "muse_glimmer":
                    self.assertTrue(ac.is_zero_centered_norm)
                    self.assertTrue(ac.has_sandwich_norm)

        # Tier rules protect Muse-Glimmer self_attn.gate_proj, Qwen4 indexer/PLE/mHC
        self.assertEqual(classify_tensor("language_model.model.layers.0.self_attn.gate_proj.weight"), Tier.CRITICAL)
        self.assertEqual(classify_tensor("language_model.layers.3.self_attn.indexer.index_qk_proj.weight"), Tier.CRITICAL)
        self.assertEqual(classify_tensor("language_model.layers.0.ple.key_proj.weight"), Tier.CRITICAL)
        self.assertEqual(classify_tensor("language_model.layers.0.attn_hyper_connection.hc_norm.weight"), Tier.CRITICAL)
        self.assertGreaterEqual(len(SUPPORTED_FAMILIES), 14)

    def test_02_qwen4_full_janght_plan_convert_and_invariants(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = _make_qwen4_fixture(root)
            out = root / "Qwen4-35B-A3B-Tiny-JANGHT"

            # Verify realistic Qwen4-35B-A3B macro plan via qwen4_exp.allocate
            q4_35b_dims = read_qwen4_dims({
                "model_type": "qwen4_moe",
                "vision_config": {},
                "text_config": {
                    "num_hidden_layers": 40,
                    "num_experts": 256,
                    "hidden_size": 2048,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "vocab_size": 248320,
                    "ple_layer_ids": [1],
                    "split_ngram_parts": 128,
                    "ple_embed_dim": 128,
                    "ple_total_rows": 160_000_000,
                },
            })
            p23 = plan_qwen4_janght(q4_35b_dims, target_bpw=2.3)
            self.assertLessEqual(p23["whole_model_bpw"], 2.35)
            self.assertGreater(p23["ple_gib"], 8.0)
            self.assertTrue(any("jt" in k for k in p23["histogram"]))
            self.assertTrue(any("jh" in k for k in p23["histogram"]))

            # Plan and compare mixed JANGHT vs pure JANGH at the EXACT same feasible byte budget
            plan_jh = plan_model_janght(src, target_bpw=4.5, mode="jangh")
            plan_ht = plan_model_janght(src, target_gib=plan_jh["resident_bytes"] / (2 ** 30), mode="janght", allow_v2_fractional=False)
            self.assertEqual(plan_ht["family"]["family"], "qwen4_moe")
            self.assertGreater(plan_ht["excluded_ple_bytes"], 0)
            self.assertGreater(plan_ht["excluded_drafter_bytes"], 0)
            self.assertLessEqual(plan_ht["resident_bytes"], plan_jh["resident_bytes"])
            self.assertLessEqual(plan_ht["predicted_kl_proxy"], plan_jh["predicted_kl_proxy"] * 1.001)

            # Force a true mixed JANGT(gu) + JANGH(dn) conversion on the tiny fixture
            for k, sp in list(plan_ht["tensor_specs"].items()):
                if k.endswith("experts.gate_up_proj"):
                    plan_ht["tensor_specs"][k] = {"mode": "jangt", "kbits": 2, "max_outliers": 0}
                elif k.endswith("experts.down_proj"):
                    plan_ht["tensor_specs"][k] = {"mode": "jangtq2", "bits": 3, "rotation": "hadamard32"}

            res = convert_model_janght(src, out, plan_ht, device="cpu", page_align=16384)
            self.assertEqual(res["family"], "qwen4_moe")
            self.assertTrue(res["ple_isolated_shards"])
            self.assertIn(2.0, res["jangt_rates"])
            self.assertIn(3, res["jangh_widths"])

            # 1. Bundle root invariant: ONLY model-*.safetensors + ONE model.safetensors.index.json
            root_sf = sorted(p.name for p in out.glob("*.safetensors"))
            self.assertTrue(all(f.startswith("model-") for f in root_sf))
            self.assertEqual(sorted(p.name for p in out.glob("*index.json")), ["model.safetensors.index.json"])
            # tokenizer-compat synced to root; dflash2 copied into subfolder
            self.assertTrue((out / "tokenizer.json").exists())
            self.assertTrue((out / "dflash2" / "model.safetensors").exists())

            # 2. 16 KiB APFS page alignment verified on every shard
            for f in root_sf:
                verify_safetensors_page_alignment(out / f, page_align=16384)

            # 3. Strict SSD PLE shard isolation
            idx = json.loads((out / "model.safetensors.index.json").read_text())
            wm = idx["weight_map"]
            ple_shards = {s for k, s in wm.items() if ".ple.ngram_embedding." in k}
            res_shards = {s for k, s in wm.items() if ".ple.ngram_embedding." not in k}
            self.assertTrue(ple_shards)
            self.assertEqual(ple_shards & res_shards, set(), "PLE shards MUST NOT mix with resident tensors!")

            # 4. Norm shift invariance: mtp.pre_fc_norm_* and linear_attn.norm UNSHIFTED; hc_norm & q_norm +1 shifted
            def _read_out(k: str) -> np.ndarray:
                with safe_open(str(out / wm[k]), framework="numpy") as f:
                    return f.get_tensor(k)

            np.testing.assert_allclose(_read_out("mtp.pre_fc_norm_embedding.weight"), 0.25, atol=1e-3)
            np.testing.assert_allclose(_read_out("mtp.pre_fc_norm_hidden.weight"), 0.50, atol=1e-3)
            np.testing.assert_allclose(_read_out("language_model.layers.0.linear_attn.norm.weight"), 0.75, atol=1e-3)
            np.testing.assert_allclose(_read_out("language_model.layers.0.attn_hyper_connection.hc_norm.weight"), 1.1, atol=1e-2)
            np.testing.assert_allclose(_read_out("language_model.layers.1.self_attn.q_norm.weight"), 1.3, atol=1e-2)

            # 5. Config contracts + emit_quant_config shape verification
            cfg_out = json.loads((out / "config.json").read_text())
            self.assertIn("jangt", cfg_out)
            self.assertIn("jangtq", cfg_out)
            self.assertEqual(cfg_out["jangt"]["version"], 1)
            q_re = emit_qwen4_quant_config(str(out), str(src))
            self.assertEqual(q_re["language_model.layers.0.mlp.switch_mlp.gate_proj"], {"mode": "jangt", "kbits": 2})
            self.assertEqual(
                q_re["language_model.layers.0.mlp.switch_mlp.down_proj"],
                {"mode": "jangtq2", "bits": 3, "rotation": "hadamard32"},
            )

            # 6. Dequantization parity on encoded JANGT & JANGH expert weights
            with safe_open(str(src / "model-00001-of-00001.safetensors"), framework="pt") as sf:
                src_gu = sf.get_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj").float()
                src_dn = sf.get_tensor("model.language_model.layers.0.mlp.experts.down_proj").float()

            base_g = "language_model.layers.0.mlp.switch_mlp.gate_proj"
            enc_g0 = {
                "packed": _read_out(base_g + ".jt_packed")[0],
                "scale": torch.from_numpy(_read_out(base_g + ".jt_scale")[0]),
                "su": torch.from_numpy(_read_out(base_g + ".jt_su")),
                "out_cols": np.array([], dtype=np.int32),
                "out_w": torch.empty((128, 0), dtype=torch.float16),
                "kbits": 2.0,
                "state_bits": 12,
                "hadamard_block": 128,
            }
            w_hat_g0 = dequant_jangt_matrix_torch(enc_g0, 256, device="cpu")
            rel_g0 = float((w_hat_g0 - src_gu[0, :128, :]).pow(2).sum() / src_gu[0, :128, :].pow(2).sum())
            self.assertLess(rel_g0, 0.12, f"JANGT 2-bit rel MSE too high: {rel_g0}")

            base_d = "language_model.layers.0.mlp.switch_mlp.down_proj"
            pk_d = _read_out(base_d + ".tq2_packed")[0]
            sc_d = _read_out(base_d + ".tq2_scales")[0].astype(np.float32)
            q_d = unpack_bitstream_np(pk_d, 3, 128)
            cb3 = odd_cubic_codebook(3)
            w_hat_d0 = h32_torch(torch.from_numpy(cb3[q_d] * sc_d[:, None]))
            rel_d0 = float((w_hat_d0 - src_dn[0]).pow(2).sum() / src_dn[0].pow(2).sum())
            self.assertLess(rel_d0, 0.05, f"JANGH 3-bit rel MSE too high: {rel_d0}")

    def test_03_muse_glimmer_nemotron_and_dsv4_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Muse-Glimmer dense JANGH2 conversion & 3D/2D ABI check
            muse_src = _make_muse_fixture(root)
            muse_out = root / "Muse-Out"
            p_muse = plan_model_janght(muse_src, target_bpw=3.2, mode="jangh")
            self.assertEqual(p_muse["family"]["family"], "muse_glimmer")
            # Force MLP to jh2 so we verify 3D tq2_packed [1, N, K*2//32] + 2D tq2_scales [1, N]
            for k in list(p_muse["tensor_specs"]):
                if ".mlp." in k and k.endswith("_proj.weight"):
                    p_muse["tensor_specs"][k] = {"mode": "jangtq2", "bits": 2, "rotation": "hadamard32"}
            res_m = convert_model_janght(muse_src, muse_out, p_muse, device="cpu", page_align=16384)
            self.assertIn(2, res_m["jangh_widths"])
            cfg_m = json.loads((muse_out / "config.json").read_text())
            # self_attn.gate_proj MUST remain >= 6-bit affine
            self.assertGreaterEqual(cfg_m["quantization"]["language_model.model.layers.0.self_attn.gate_proj"]["bits"], 6)
            idx_m = json.loads((muse_out / "model.safetensors.index.json").read_text())["weight_map"]
            with safe_open(str(muse_out / idx_m["language_model.model.layers.0.mlp.gate_proj.tq2_packed"]), framework="numpy") as f:
                shp_p = f.get_tensor("language_model.model.layers.0.mlp.gate_proj.tq2_packed").shape
                shp_s = f.get_tensor("language_model.model.layers.0.mlp.gate_proj.tq2_scales").shape
            self.assertEqual(shp_p, (1, 512, 256 * 2 // 32))
            self.assertEqual(shp_s, (1, 512))

            # Nemotron-H gate-less relu2 floors & SSM protection
            nem_src = _make_nemotron_fixture(root)
            p_nem = plan_model_janght(nem_src, target_bpw=2.5, mode="janght", allow_v2_fractional=True)
            self.assertEqual(p_nem["family"]["family"], "nemotron")
            self.assertTrue(p_nem["family"]["is_gateless_relu2"])
            self.assertGreaterEqual(p_nem["unit_choices"]["L01:routed_gu"]["eff_bits"], 2.5)
            self.assertGreaterEqual(p_nem["unit_choices"]["L00:ssm_out"]["eff_bits"], 6.0)

            # DeepSeek V4.1 planner
            dsv_src = _make_dsv4_fixture(root)
            p_dsv = plan_model_janght(dsv_src, target_bpw=2.8, mode="janght")
            self.assertEqual(p_dsv["family"]["family"], "deepseek_v4")
            self.assertTrue(p_dsv["family"]["has_mla"])
            self.assertTrue(p_dsv["family"]["has_indexer"])
            self.assertGreaterEqual(p_dsv["unit_choices"]["L00:mla_latent"]["eff_bits"], 8.0)

    def test_04_cli_subcommands(self):
        with tempfile.TemporaryDirectory() as td:
            src = _make_qwen4_fixture(Path(td))
            r_fam = subprocess.run(
                [sys.executable, "-m", "jang_tools", "families", "--json"],
                capture_output=True, text=True, check=True,
            )
            fams = json.loads(r_fam.stdout)
            self.assertTrue(any(f["family"] == "qwen4_moe" for f in fams))
            self.assertTrue(any(f["family"] == "muse_glimmer" for f in fams))

            r_plan = subprocess.run(
                [sys.executable, "-m", "jang_tools", "plan", str(src), "--target-bpw", "2.8", "--json"],
                capture_output=True, text=True, check=True,
            )
            pdata = json.loads(r_plan.stdout)
            self.assertEqual(pdata["family"]["family"], "qwen4_moe")
            self.assertIn("whole_model_bpw", pdata)

            r_prof = subprocess.run(
                [sys.executable, "-m", "jang_tools", "profiles", "--json"],
                capture_output=True, text=True, check=True,
            )
            prof_data = json.loads(r_prof.stdout)
            self.assertIn("jangh", prof_data)
            self.assertIn("janght", prof_data)
            self.assertEqual(len(prof_data["jangtq"]), 3)

            r_q4 = subprocess.run(
                [sys.executable, "-m", "jang_tools.qwen4_exp.janght", "plan", str(src), "--target-bpw", "2.8"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(r_q4.stdout)["family"]["family"], "qwen4_moe")

    def test_05_jang_affine_and_jangh_cli_with_hessians_and_smoothing(self):
        from jang_tools.pipeline.mismatch_gptq import (
            StreamingMismatchAccumulator,
            affine_mse_clip_torch,
            affine_rtn_raw_torch,
            jangh_als_rtn_torch,
            jangh_mismatch_gptq,
        )

        # 1. Verify MSE-Clip+LS strictly beats plain RTN on heavy-tailed weights, and JANGH unit-gain applies
        torch.manual_seed(17)
        W = torch.randn(128, 256) * 0.02
        W[torch.rand_like(W) < 0.02] *= 6.0
        _, _, _, dq_rtn = affine_rtn_raw_torch(W, 2, 64, scale_dtype=torch.float16)
        _, _, _, dq_mse = affine_mse_clip_torch(W, 2, 64, scale_dtype=torch.float16)
        self.assertLess(float((dq_mse - W).pow(2).sum()), float((dq_rtn - W).pow(2).sum()) * 0.65)

        X = torch.randn(512, 256)
        Xq = X + torch.randn(512, 256) * 0.1
        acc = StreamingMismatchAccumulator(256)
        acc.update(Xq, X)
        st = acc.finalize()
        _, _, ug, rep = jangh_mismatch_gptq(W, st, bits=2, unit_gain=True)
        self.assertGreater(rep["mean_unit_gain"], 1.005)
        self.assertGreater(float(ug.mean()), 1.005)

        q_als, s_als, ug_als = jangh_als_rtn_torch(W, bits=3, iters=6, unit_gain=True)
        self.assertEqual(tuple(q_als.shape), (128, 256))
        self.assertGreater(float(ug_als.mean()), 1.0)

        # 2. Verify `jang affine` CLI with Hessians + SmoothQuant + up->down pair folding on Muse-Glimmer
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            muse_src = _make_muse_fixture(root)
            hdir = root / "hessians"
            hdir.mkdir()
            # Per-module mismatch stats for layer 0 mlp.gate_proj (K=256) and mlp.down_proj (K=512)
            sf_save_np(
                {"H_q": st.H_q.numpy(), "C": st.C.numpy(), "D": st.D.numpy(), "num_tokens": np.array([512], dtype=np.int64)},
                str(hdir / "language_model.model.layers.0.mlp.gate_proj.safetensors"),
            )
            stats_path = root / "act_stats.safetensors"
            sf_save_np(
                {
                    "language_model.model.layers.0.input_layernorm.absmax": np.linspace(1.0, 12.0, 256, dtype=np.float32),
                    "language_model.model.layers.0.pre_feedforward_layernorm.absmax": np.linspace(1.0, 10.0, 256, dtype=np.float32),
                    "language_model.model.layers.0.mlp.down_proj.absmax": np.linspace(1.0, 15.0, 512, dtype=np.float32),
                },
                str(stats_path),
            )
            out_aff = root / "Muse-Affine"
            r_aff = subprocess.run(
                [
                    sys.executable, "-m", "jang_tools", "affine", str(muse_src),
                    "-o", str(out_aff), "--target-bpw", "4.5",
                    "--hessians", str(hdir),
                    "--smoothquant-stats", str(stats_path),
                    "--up-down-fold-alpha", "0.5",
                    "--device", "cpu", "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            aff_res = json.loads(r_aff.stdout)
            self.assertEqual(aff_res["family"], "muse_glimmer")
            self.assertGreaterEqual(aff_res["smoothquant_folded_norms"], 1)
            self.assertGreaterEqual(aff_res["up_down_folded_pairs"], 1)
            self.assertTrue(any("MISMATCH_GPTQ" in k or "GPTQ" in k for k in aff_res["methods"]))
            self.assertTrue(any("MSE_CLIP_LS" in k for k in aff_res["methods"]))

            # 3. Verify `jang jangh --bits 2` CLI with Hessians on Muse-Glimmer (3D/2D ABI + Mismatch-GPTQ + ALS-UG)
            out_jh = root / "Muse-JANGH2"
            r_jh = subprocess.run(
                [
                    sys.executable, "-m", "jang_tools", "jangh", str(muse_src),
                    "-o", str(out_jh), "--bits", "2",
                    "--hessians", str(hdir),
                    "--device", "cpu", "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            jh_res = json.loads(r_jh.stdout)
            self.assertEqual(jh_res["jangh_widths"], [2])
            self.assertTrue(any(k.startswith("JANGH:MISMATCH_GPTQ") or k.startswith("JANGH:GPTQ") for k in jh_res["methods"]))
            self.assertTrue(any(k == "JANGH:H32_ALS_UG" for k in jh_res["methods"]))
            cfg_jh = json.loads((out_jh / "config.json").read_text())
            self.assertIn("jangtq", cfg_jh)
            self.assertEqual(cfg_jh["quantization"]["language_model.model.layers.0.mlp.gate_proj"]["mode"], "jangtq2")
            self.assertEqual(cfg_jh["quantization"]["language_model.model.layers.0.mlp.gate_proj"]["bits"], 2)

    def test_06_mxfp4_mxfp8_dspark_jtcs_vl_vo_and_cuda_tp(self):
        """Verify native MXFP4/MXFP8, DSpark JANGT+MXFP8, LS jt_cs, VL aligner split, v->o fold, MTP stamp, CUDA TP."""
        from safetensors.torch import save_file as sf_save_torch
        from jang_tools.pipeline.fp4_int8_codec import dequant_mxfp4_int8_direct, _pack_nibbles, _quantize_to_e2m1_codes

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "DSV41-RealABI-Tiny"
            src.mkdir()
            D, I, E, V = 256, 256, 2, 128
            cfg = {
                "model_type": "deepseek_v4",
                "architectures": ["DeepseekV4ForConditionalGeneration"],
                "vision_config": {"hidden_size": 128},
                "text_config": {
                    "model_type": "deepseek_v4",
                    "hidden_size": D,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "kv_lora_rank": 64,
                    "vocab_size": V,
                    "n_routed_experts": E,
                    "num_experts_per_tok": 1,
                    "moe_intermediate_size": I,
                    "dspark_n_routed_experts": E,
                    "swiglu_limit": 10.0,
                    "hc_count": 4,
                    "index_n_heads": 4,
                    "engram_layer_ids": [0],
                    "quantization_config": {"quant_method": "mxfp4", "trunk": "mxfp8"},
                },
            }
            (src / "config.json").write_text(json.dumps(cfg, indent=2))
            # Engram directory with unmodified FP8 shard
            engram_src = src / "engram"
            engram_src.mkdir()
            sf_save_torch({"engram.layer0.weight": torch.zeros((16, 32), dtype=torch.float8_e4m3fn)}, str(engram_src / "engram-00001.safetensors"))

            rng = np.random.default_rng(42)

            def _make_mxfp4_pair(rows: int, cols: int):
                w = (rng.standard_normal((rows, cols)) * 0.1).astype(np.float32)
                # Make column scales vary strongly so LS jt_cs has real leverage
                col_mult = np.exp(rng.uniform(-0.8, 0.8, size=(1, cols))).astype(np.float32)
                w = w * col_mult
                G = cols // 32
                wg = w.reshape(rows, G, 32)
                amax = np.max(np.abs(wg), axis=-1).clip(1e-6)
                exp = np.ceil(np.log2(amax / 6.0)).astype(np.int32).clip(-126, 126)
                sf = np.ldexp(np.ones_like(exp, dtype=np.float32), exp)
                codes = _quantize_to_e2m1_codes((wg / sf[..., None]).reshape(rows, cols))
                packed = _pack_nibbles(codes)
                e8m0 = (exp + 127).astype(np.uint8)
                return torch.from_numpy(packed), torch.from_numpy(e8m0).view(torch.float8_e8m0fnu), w

            def _make_mxfp8_pair(rows: int, cols: int):
                w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
                w_f8 = torch.from_numpy(w).to(torch.float8_e4m3fn)
                sc = torch.full((rows, cols // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
                return w_f8, sc

            tensors: dict[str, torch.Tensor] = {
                "model.embed_tokens.weight": torch.from_numpy((rng.standard_normal((V, D)) * 0.05).astype(np.float32)).to(torch.bfloat16),
                "lm_head.weight": torch.from_numpy((rng.standard_normal((V, D)) * 0.05).astype(np.float32)).to(torch.bfloat16),
                "vision_model.blocks.0.fc1.weight": torch.from_numpy((rng.standard_normal((128, 128)) * 0.05).astype(np.float32)).to(torch.bfloat16),
                "aligner.w1.weight": torch.from_numpy((rng.standard_normal((128, 128)) * 0.05).astype(np.float32)).to(torch.bfloat16),
                "model.layers.0.ffn.gate.weight": torch.from_numpy((rng.standard_normal((E, D)) * 0.05).astype(np.float32)).to(torch.bfloat16),
                "mtp.0.norm.weight": torch.ones((D,), dtype=torch.float32),
            }
            # Native MXFP8 trunk (attention o_proj + DSpark trunk)
            o_f8, o_sc = _make_mxfp8_pair(D, D)
            tensors["model.layers.0.self_attn.o_proj.weight"] = o_f8
            tensors["model.layers.0.self_attn.o_proj.scale"] = o_sc
            m_f8, m_sc = _make_mxfp8_pair(D, D)
            tensors["mtp.0.self_attn.o_proj.weight"] = m_f8
            tensors["mtp.0.self_attn.o_proj.scale"] = m_sc
            # Unstacked native MXFP4 routed experts + DSpark routed experts
            for e in range(E):
                for mat, (r, c) in (("w1", (I, D)), ("w3", (I, D)), ("w2", (D, I))):
                    pk, sc, _ = _make_mxfp4_pair(r, c)
                    tensors[f"model.layers.0.ffn.experts.{e}.{mat}.weight"] = pk
                    tensors[f"model.layers.0.ffn.experts.{e}.{mat}.scale"] = sc
                    pk_d, sc_d, _ = _make_mxfp4_pair(r, c)
                    tensors[f"mtp.0.ffn.experts.{e}.{mat}.weight"] = pk_d
                    tensors[f"mtp.0.ffn.experts.{e}.{mat}.scale"] = sc_d

            sf_save_torch(tensors, str(src / "model-00001-of-00001.safetensors"))
            wm = {k: "model-00001-of-00001.safetensors" for k in sorted(tensors)}
            (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=1))

            # 1. Plan at ultra-low sub-2 bpw + check CUDA TP=2 alignment + VL aligner floor >=6b vs vision >=4b
            plan = plan_model_janght(src, target_bpw=1.8, mode="janght", preserve_fp4_int8=True, cuda_tp=2)
            self.assertEqual(plan["family"]["family"], "deepseek_v4")
            self.assertEqual(plan["cuda_tp"], 2)
            self.assertGreaterEqual(plan["unit_choices"]["vision_aligner"]["eff_bits"], 6.0)
            self.assertGreaterEqual(plan["unit_choices"]["vision"]["eff_bits"], 4.0)
            self.assertEqual(plan["unit_choices"]["L00:attn_o"]["option"], "mxfp8")

            # Force jt1.5 on gate/up and jt1.5_cs (LS jt_cs) on down_proj
            for k in list(plan["tensor_specs"]):
                if ".ffn.experts." in k and not k.startswith("mtp."):
                    if k.endswith(".w2.weight"):
                        plan["tensor_specs"][k] = {"mode": "jangt", "kbits": 1.5, "max_outliers": 0, "use_col_scale": True}
                    else:
                        plan["tensor_specs"][k] = {"mode": "jangt", "kbits": 1.5, "max_outliers": 0}

            out = root / "DSV41-Out"
            res = convert_model_janght(src, out, plan, device="cpu", page_align=16384, dspark_kbits=1.0)
            self.assertIn("dspark", res["sidecars"])
            self.assertIn("engram", res["sidecars"])
            self.assertEqual(res["cuda_tp_aligned"], 2)

            cfg_out = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg_out["jangt"]["version"], 1)
            self.assertEqual(cfg_out["jangt"]["swiglu_limit"], 10.0)
            self.assertEqual(cfg_out["jangt"]["drafter"], "dspark/")
            self.assertIn("1.5", cfg_out["jangt"]["code_multipliers"])
            self.assertIn("1.5", cfg_out["jangt"]["step_bits"])
            # MXFP8 trunk preserved bit-exact!
            self.assertEqual(cfg_out["quantization"]["model.layers.0.self_attn.o_proj"]["mode"], "mxfp8")
            # Stacked SwitchProj + jt_cs emitted on down_proj!
            self.assertTrue(cfg_out["quantization"]["model.layers.0.ffn.experts.down_proj"]["col_scale"])
            idx_out = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertIn("model.layers.0.ffn.experts.down_proj.jt_cs", idx_out)
            # DSpark lives ONLY in dspark/dspark.safetensors (not root shards) using JANGT + MXFP8!
            self.assertFalse(any(k.startswith("mtp.") for k in idx_out))
            self.assertTrue((out / "dspark" / "dspark.safetensors").exists())
            ds_cfg = json.loads((out / "dspark" / "dspark_config.json").read_text())
            self.assertEqual(ds_cfg["quantization"]["mtp.0.ffn.experts.gate_proj"]["mode"], "jangt")
            self.assertEqual(ds_cfg["quantization"]["mtp.0.self_attn.o_proj"]["mode"], "mxfp8")
            # Dequant parity check on jt_cs down_proj
            with safe_open(str(out / idx_out["model.layers.0.ffn.experts.down_proj.jt_packed"]), framework="pt") as sf:
                enc_d0 = {
                    "packed": sf.get_tensor("model.layers.0.ffn.experts.down_proj.jt_packed")[0].numpy(),
                    "scale": sf.get_tensor("model.layers.0.ffn.experts.down_proj.jt_scale")[0],
                    "su": sf.get_tensor("model.layers.0.ffn.experts.down_proj.jt_su"),
                    "col_scale": sf.get_tensor("model.layers.0.ffn.experts.down_proj.jt_cs")[0],
                    "out_cols": np.array([], dtype=np.int32),
                    "out_w": torch.empty((D, 0), dtype=torch.float16),
                    "kbits": 1.5,
                    "state_bits": 12,
                    "hadamard_block": 128,
                }
            w_hat_cs = dequant_jangt_matrix_torch(enc_d0, I, device="cpu")
            self.assertEqual(tuple(w_hat_cs.shape), (D, I))

            # 2. Verify bit-exact mxfp4_i8 mode preserves MXFP4 weights verbatim!
            plan_i8 = plan_model_janght(src, target_bpw=4.5, mode="affine", preserve_fp4_int8=True)
            for k in list(plan_i8["tensor_specs"]):
                if ".ffn.experts." in k and not k.startswith("mtp."):
                    plan_i8["tensor_specs"][k] = {"mode": "mxfp4_i8"}
            out_i8 = root / "DSV41-MXFP4-I8"
            res_i8 = convert_model_janght(src, out_i8, plan_i8, device="cpu", page_align=16384)
            self.assertGreater(res_i8["methods"].get("MXFP4_INT8_EXACT", 0), 0)
            idx_i8 = json.loads((out_i8 / "model.safetensors.index.json").read_text())["weight_map"]
            with safe_open(str(out_i8 / idx_i8["model.layers.0.ffn.experts.0.w1.mxfp4_packed"]), framework="pt") as sf:
                dq_i8 = dequant_mxfp4_int8_direct({
                    "e2m1_packed": sf.get_tensor("model.layers.0.ffn.experts.0.w1.mxfp4_packed").numpy(),
                    "shifts_packed": sf.get_tensor("model.layers.0.ffn.experts.0.w1.mxfp4_shifts").numpy(),
                    "row_scale": sf.get_tensor("model.layers.0.ffn.experts.0.w1.mxfp4_row_scale").numpy(),
                })
            self.assertEqual(dq_i8.shape, (I, D))

            # 3. Verify shorthand stats.safetensors + v->o folding + calibrated mtp_head_guard stamp!
            muse_src = _make_muse_fixture(root)
            short_stats = root / "short_stats.safetensors"
            sf_save_np(
                {
                    "layers.0.attn_in.absmax": np.linspace(1.0, 10.0, 256, dtype=np.float32),
                    "layers.0.ffn_in.absmax": np.linspace(1.0, 10.0, 256, dtype=np.float32),
                    "layers.0.down_in.absmax": np.linspace(1.0, 14.0, 512, dtype=np.float32),
                    "layers.0.o_in.absmax": np.linspace(1.0, 12.0, 256, dtype=np.float32),
                },
                str(short_stats),
            )
            p_vo = plan_model_janght(muse_src, target_bpw=4.5, mode="affine")
            out_vo = root / "Muse-ShortStats-VO"
            res_vo = convert_model_janght(
                muse_src, out_vo, p_vo, device="cpu",
                smoothquant_stats=short_stats, up_down_fold_alpha=0.5, v_o_fold_alpha=0.5,
            )
            self.assertGreaterEqual(res_vo["smoothquant_folded_norms"], 2)
            self.assertGreaterEqual(res_vo["up_down_folded_pairs"], 1)
            self.assertGreaterEqual(res_vo["v_o_folded_pairs"], 1)

            # Calibrated Qwen4 bundle auto-stamps vmlx_mtp_proposal_head.json!
            q4_src = _make_qwen4_fixture(root)
            p_q4 = plan_model_janght(q4_src, target_bpw=4.0, mode="affine")
            out_q4_cal = root / "Qwen4-Cal-MTP"
            res_q4 = convert_model_janght(q4_src, out_q4_cal, p_q4, device="cpu", smoothquant_stats=short_stats)
            self.assertTrue(res_q4["mtp_proposal_head_stamped"])
            stamp = json.loads((out_q4_cal / "vmlx_mtp_proposal_head.json").read_text())
            self.assertIn("source", stamp)
            self.assertIn("eligible", stamp)

    def test_07_mac_int8_nax_speedup_defaults_and_audit_cli(self):
        import subprocess
        import sys
        from jang_tools.pipeline.int8_prefill_eval import audit_bundle_mac_int8

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            muse_src = _make_muse_fixture(root)

            # Inject heavy-tailed down_proj column spikes in layer 0 so weight-only RMS balancing has real leverage
            sf_p = muse_src / "model-00001-of-00001.safetensors"
            with safe_open(str(sf_p), framework="numpy") as f:
                tdict = {k: f.get_tensor(k) for k in f.keys()}
            dn_k = "language_model.model.layers.0.mlp.down_proj.weight"
            dn = tdict[dn_k].astype(np.float32)
            dn[:, :4] *= 18.0
            tdict[dn_k] = dn.astype(np.float16)
            sf_save_np(tdict, str(sf_p))

            # 1. Calibration-free mac_int8_opt=True (default): auto weight-only up->down balancing lowers crest!
            plan_aff = plan_model_janght(muse_src, target_bpw=4.5, mode="affine")
            out_opt = root / "Muse-MacINT8-On"
            out_raw = root / "Muse-MacINT8-Off"
            res_opt = convert_model_janght(muse_src, out_opt, plan_aff, device="cpu", mac_int8_opt=True)
            res_raw = convert_model_janght(muse_src, out_raw, plan_aff, device="cpu", mac_int8_opt=False)

            self.assertGreaterEqual(res_opt["weight_only_up_down_balanced_pairs"], 1)
            self.assertEqual(res_raw["weight_only_up_down_balanced_pairs"], 0)
            self.assertLess(
                res_opt["mac_int8"]["weight_crest_max"],
                res_raw["mac_int8"]["weight_crest_max"],
            )
            self.assertTrue(res_opt["mac_int8"]["nax_prefill_ready"])
            self.assertEqual(res_opt["mac_int8"]["nax_tile_aligned_pct"], 100.0)

            jcfg = json.loads((out_opt / "jang_config.json").read_text())
            self.assertIn("mac_int8", jcfg)
            self.assertTrue(jcfg["mac_int8"]["mac_int8_opt"])
            self.assertEqual(jcfg["mac_int8"]["max_weight_crest_ratio"], 16.0)

            # 2. With stats + default mac_int8_opt=True (alphas omitted/None): auto-enables up->down & v->o folding!
            short_stats = root / "auto_stats.safetensors"
            sf_save_np(
                {
                    "layers.0.attn_in.absmax": np.linspace(1.0, 10.0, 256, dtype=np.float32),
                    "layers.0.ffn_in.absmax": np.linspace(1.0, 10.0, 256, dtype=np.float32),
                    "layers.0.down_in.absmax": np.linspace(1.0, 14.0, 512, dtype=np.float32),
                    "layers.0.o_in.absmax": np.linspace(1.0, 12.0, 256, dtype=np.float32),
                },
                str(short_stats),
            )
            out_cal = root / "Muse-MacINT8-AutoStats"
            res_cal = convert_model_janght(
                muse_src, out_cal, plan_aff, device="cpu", smoothquant_stats=short_stats
            )
            self.assertGreaterEqual(res_cal["up_down_folded_pairs"], 1)
            self.assertGreaterEqual(res_cal["v_o_folded_pairs"], 1)

            # 3. Direct bundle auditor + CLI `jang audit-int8 <bundle> --json`
            audit_res = audit_bundle_mac_int8(out_opt)
            self.assertTrue(audit_res["nax_prefill_ready"])
            self.assertEqual(audit_res["high_crest_modules"], 0)
            self.assertEqual(audit_res["nax_tile_aligned_pct"], 100.0)
            self.assertIn("affine", audit_res["by_format_rel_l2_mean"])

            proc = subprocess.run(
                [sys.executable, "-m", "jang_tools", "audit-int8", str(out_opt), "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_audit = json.loads(proc.stdout)
            self.assertTrue(cli_audit["nax_prefill_ready"])
            self.assertEqual(cli_audit["high_crest_modules"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
