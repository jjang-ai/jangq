"""Universal metadata-driven model-family registry for JANG / JANGH / JANGHT pipelines.

Resolves architectural contracts from real ``config.json`` metadata (and optional
safetensors header inspection) rather than fragile repo-name heuristics.

Covers:
  - ``qwen4_moe``     (Qwen4 30B/35B-A3B, Qwen4-Exp / Qwen3.8-Flash-Next)
  - ``muse_glimmer``  (Muse-Glimmer 1.5 dense 3:1 sliding/NoPE + Vision + DFlash-2)
  - ``qwen3_next``    (Qwen3.5 / 3.6 / 3.8 MoE hybrid GDN + full attention)
  - ``deepseek_v4``   (DeepSeek V4 / V4.1-Flash-1214 / V3 / V3.2 MLA + DSA + mHC + Engram)
  - ``qwen_dense``    (Qwen 27B Dense hybrid GDN + full attention, Qwen2/3 dense)
  - ``nemotron``      (Nemotron-H / Nemotron-Omni / Nemotron-Bolt Mamba-2 + latent relu2 MoE)
  - ``gemma4``        (Gemma 4 parallel shared MLP + sandwich norms + VL/Audio)
  - ``inkling2``      (Inkling-2 / Inkling-2-Mini looped MoE + softcapped activation)
  - ``ling3``         (Ling-3 / BailingMoE-v3 KDA + clamped SwiGLU)
  - ``minimax_m3``    (MiniMax M3 / M2 SwiGLU-OAI + MSA indexer)
  - ``mimo_v2``       (MiMo V2 / V2.6 Omni hybrid SWA + MoE + native MXFP4/FP8)
  - ``glm5_next``     (GLM-5 Next / GLM-4 MoE DSA + mHC + dense prefix)
  - ``lfm2``          (LFM2 / LFM2.5 conv-attention hybrid dense/MoE)
  - ``generic_moe`` / ``generic_dense`` (Llama, Mistral, Mixtral, Phi, Bonsai, Nanbeige, etc.)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class FamilySpec:
    """Declarative structural and quantization contract for a model family."""

    family: str
    display_name: str
    is_moe: bool = False
    is_hybrid_ssm_or_linear: bool = False
    has_mla: bool = False
    has_indexer: bool = False
    has_mhc: bool = False
    has_ple_or_engram: bool = False
    has_vision: bool = False
    has_audio: bool = False
    has_mtp: bool = False
    has_dflash2: bool = False
    has_dfly2: bool = False
    has_dspark: bool = False
    dspark_separate_sidecar: bool = False
    swiglu_limit: Optional[float] = None
    is_zero_centered_norm: bool = False
    has_sandwich_norm: bool = False
    is_gateless_relu2: bool = False
    supports_up_down_fold: bool = True
    supports_v_o_fold: bool = True
    native_fp4_source: bool = False
    native_fp8_trunk: bool = False
    prefer_jangt_routed_gu: bool = True
    prefer_jangh_routed_dn: bool = True
    dense_jangh_native: bool = True
    ple_quant_bits: int = 4
    ple_quant_group_size: int = 32
    ple_isolated_shards: bool = False
    ple_excluded_from_bpw: bool = False
    vision_default_bits: int = 6
    router_min_bits: int = 8
    # Norm weight suffixes that MUST NOT receive +1 shift even on zero-centered families
    unshifted_norm_suffixes: tuple[str, ...] = (
        "linear_attn.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    )
    # Tensors always kept in FP32/FP16/BF16 passthrough
    force_keep_patterns: tuple[str, ...] = (
        "layernorm",
        "rmsnorm",
        ".norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".hc_norm.weight",
        "a_log",
        "dt_bias",
        "e_score_correction_bias",
        "attention_sinks",
        "attn_sink",
        "layer_multipliers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
    )
    # Regexes for tensors the runtime reads at source precision (never quantized)
    source_precision_regex: tuple[str, ...] = ()
    # Dtype for affine group scales/biases, and output suffix for native MXFP8 scales (None = keep source name)
    affine_scale_dtype: str = "float16"
    mxfp8_scale_suffix: Optional[str] = None
    # Per-role minimum effective bit floors (overrides ROLE_MIN_EFFECTIVE_BITS)
    role_min_bits: dict[str, float] = field(default_factory=dict)
    # Architecture dimensions extracted from config.json
    num_layers: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    moe_intermediate_size: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    vocab_size: int = 0
    first_k_dense_replace: int = 0
    num_ngram_shards: int = 0
    model_type: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "display_name": self.display_name,
            "model_type": self.model_type,
            "is_moe": self.is_moe,
            "is_hybrid_ssm_or_linear": self.is_hybrid_ssm_or_linear,
            "has_mla": self.has_mla,
            "has_indexer": self.has_indexer,
            "has_mhc": self.has_mhc,
            "has_ple_or_engram": self.has_ple_or_engram,
            "has_vision": self.has_vision,
            "has_audio": self.has_audio,
            "has_mtp": self.has_mtp,
            "has_dflash2": self.has_dflash2,
            "has_dfly2": self.has_dfly2,
            "has_dspark": self.has_dspark,
            "dspark_separate_sidecar": self.dspark_separate_sidecar,
            "swiglu_limit": self.swiglu_limit,
            "is_zero_centered_norm": self.is_zero_centered_norm,
            "has_sandwich_norm": self.has_sandwich_norm,
            "is_gateless_relu2": self.is_gateless_relu2,
            "supports_up_down_fold": self.supports_up_down_fold,
            "supports_v_o_fold": self.supports_v_o_fold,
            "native_fp4_source": self.native_fp4_source,
            "native_fp8_trunk": self.native_fp8_trunk,
            "prefer_jangt_routed_gu": self.prefer_jangt_routed_gu,
            "prefer_jangh_routed_dn": self.prefer_jangh_routed_dn,
            "dense_jangh_native": self.dense_jangh_native,
            "ple_isolated_shards": self.ple_isolated_shards,
            "ple_excluded_from_bpw": self.ple_excluded_from_bpw,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "moe_intermediate_size": self.moe_intermediate_size,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "vocab_size": self.vocab_size,
            "first_k_dense_replace": self.first_k_dense_replace,
            "num_ngram_shards": self.num_ngram_shards,
            "role_min_bits": dict(self.role_min_bits),
            "notes": self.notes,
        }


def _cfg_get(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    tc = config.get("text_config")
    tc = tc if isinstance(tc, Mapping) else {}
    for k in keys:
        if k in tc and tc[k] is not None:
            return tc[k]
        if k in config and config[k] is not None:
            return config[k]
    return default


def _detect_native_fp_quant(config: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return ``(native_fp4_source, native_fp8_trunk)`` from ``quantization_config``."""
    qc = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config")
    if not isinstance(qc, Mapping):
        return False, False
    qstr = json.dumps(qc).lower()
    has_fp4 = any(tok in qstr for tok in ("fp4", "mxfp4", "nvfp4", "e2m1"))
    has_fp8 = any(tok in qstr for tok in ("fp8", "mxfp8", "e4m3", "block_size"))
    return has_fp4, has_fp8


def detect_family(
    config_or_dir: Mapping[str, Any] | str | Path,
    *,
    tensor_names: Optional[list[str]] = None,
) -> FamilySpec:
    """Resolve the authoritative ``FamilySpec`` from ``config.json`` (and optional tensor names)."""
    model_dir: Optional[Path] = None
    if isinstance(config_or_dir, (str, Path)):
        model_dir = Path(config_or_dir).expanduser()
        cfg_path = model_dir / "config.json" if model_dir.is_dir() else model_dir
        config = json.loads(cfg_path.read_text())
        if not model_dir.is_dir():
            model_dir = model_dir.parent
    else:
        config = dict(config_or_dir)

    tc = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else {}
    top_mt = str(config.get("model_type", "")).lower()
    txt_mt = str(tc.get("model_type", "")).lower()
    mt = txt_mt or top_mt
    archs = " ".join(str(a) for a in (config.get("architectures") or [])).lower()

    num_layers = int(_cfg_get(config, "num_hidden_layers", "n_layer", "num_layers", default=0) or 0)
    hidden_size = int(_cfg_get(config, "hidden_size", "n_embd", "d_model", default=0) or 0)
    inter_size = int(_cfg_get(config, "intermediate_size", "n_inner", default=0) or 0)
    moe_inter = int(_cfg_get(config, "moe_intermediate_size", "expert_intermediate_size", default=0) or 0)
    num_experts = int(
        _cfg_get(config, "num_experts", "num_local_experts", "n_routed_experts", "num_routed_experts", default=0) or 0
    )
    top_k = int(_cfg_get(config, "num_experts_per_tok", "top_k_experts", "num_selected_experts", default=0) or 0)
    vocab_size = int(_cfg_get(config, "vocab_size", default=0) or 0)
    first_dense = int(_cfg_get(config, "first_k_dense_replace", "first_k_dense_layers", default=0) or 0)
    ngram_shards = int(_cfg_get(config, "split_ngram_parts", "num_ngram_shards", default=0) or 0)
    ple_ids = _cfg_get(config, "ple_layer_ids", default=None)

    has_vision = bool(
        config.get("vision_config")
        or "forconditionalgeneration" in archs
        or any(k in top_mt for k in ("vl", "omni", "vision"))
        or (tensor_names and any("visual." in n or "vision_" in n for n in tensor_names))
    )
    has_audio = bool(
        config.get("audio_config")
        or config.get("sound_config")
        or "omni" in top_mt
        or (tensor_names and any("audio_" in n or "sound_encoder" in n for n in tensor_names))
    )
    has_mtp = bool(
        int(_cfg_get(config, "num_nextn_predict_layers", "mtp_num_hidden_layers", default=0) or 0) > 0
        or (tensor_names and any(n.startswith("mtp.") for n in tensor_names))
    )
    has_dflash2 = bool(model_dir and (model_dir / "dflash2").is_dir())
    has_dfly2 = bool(model_dir and ((model_dir / "dfly2").is_dir() or (model_dir / "dfly").is_dir()))
    has_dspark = bool(model_dir and (model_dir / "dspark").is_dir())
    native_fp4, native_fp8 = _detect_native_fp_quant(config)

    # 1. Qwen4 MoE / Qwen4-Exp (Qwen4-35B/30B-A3B & Qwen3.8-Flash-Next)
    if (
        any(k in (top_mt, txt_mt) for k in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"))
        or "qwen4" in archs
        or (ple_ids is not None and _cfg_get(config, "hc_count", default=0))
    ):
        return FamilySpec(
            family="qwen4_moe",
            display_name="Qwen4 MoE / Flash-Next (GDN + QSA + mHC + SSD PLE)",
            model_type=top_mt or txt_mt or "qwen4_moe",
            is_moe=num_experts > 1,
            is_hybrid_ssm_or_linear=True,
            has_indexer=bool(_cfg_get(config, "indexer_n_heads", default=0)),
            has_mhc=bool(_cfg_get(config, "hc_count", default=0) or True),
            has_ple_or_engram=bool(ple_ids or ngram_shards),
            has_vision=has_vision,
            has_mtp=has_mtp,
            has_dflash2=has_dflash2,
            is_zero_centered_norm=True,
            supports_up_down_fold=True,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            ple_quant_bits=4,
            ple_quant_group_size=32,
            ple_isolated_shards=True,
            ple_excluded_from_bpw=True,
            force_keep_patterns=(
                "layernorm",
                "rmsnorm",
                ".norm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
                ".hc_norm.weight",
                ".norm_key.weight",
                ".norm_query.weight",
                ".norm_conv.weight",
                "a_log",
                "dt_bias",
                "e_score_correction_bias",
                "attention_sinks",
                "attn_sink",
                "layer_multipliers",
                "ngram_heads_offsets",
                "ngram_heads_vocab_sizes",
                ".mlp.gate.weight",
                ".mlp.shared_expert_gate.weight",
                ".linear_attn.in_proj_a.weight",
                ".linear_attn.in_proj_b.weight",
                ".block_inject_weight.weight",
                ".input_mix_weight_down.weight",
                ".input_mix_weight_up.weight",
                ".pos_embed.weight",
                "visual.",
            ),
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "attn_o": 6.0,
                "attn_qkv": 6.0,
                "linear_attn_out": 6.0,
                "linear_attn_in": 4.0,
                "indexer": 8.0,
                "shared_expert": 6.0,
                "hyper_connection": 8.0,
                "embed": 6.0,
                "vision": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            first_k_dense_replace=first_dense,
            num_ngram_shards=ngram_shards or (128 if ple_ids else 0),
            notes="SSD PLE n-gram table quantized q4/g32 into isolated shards (excluded from whole-model bpw); "
                  "native MTP stays in main shards with unshifted mtp.pre_fc_norm_*; routed gu=JANGT, dn=JANGH.",
        )

    # 2. Muse-Glimmer (1.5 30B dense 3:1 sliding/NoPE + zero-centered sandwich norms + Vision + DFlash-2)
    if "muse_glimmer" in top_mt or "muse_glimmer" in txt_mt or "museglimmer" in archs:
        return FamilySpec(
            family="muse_glimmer",
            display_name="Muse-Glimmer Dense (3:1 Sliding/NoPE + Sandwich Norms + VL)",
            model_type=top_mt or txt_mt or "muse_glimmer",
            is_moe=False,
            has_vision=has_vision,
            has_dflash2=has_dflash2,
            is_zero_centered_norm=True,
            has_sandwich_norm=True,
            supports_up_down_fold=True,
            supports_v_o_fold=True,
            prefer_jangt_routed_gu=False,
            prefer_jangh_routed_dn=True,
            dense_jangh_native=True,
            role_min_bits={
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 8.0,
                "attn_qkv": 6.0,
                "vision": 6.0,
                "dense_gu": 2.0,
                "dense_dn": 2.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            vocab_size=vocab_size,
            notes="Zero-centered norms stored raw (runtime adds +1); self_attn.gate_proj is CRITICAL; "
                  "pre_feedforward_layernorm feeds MLP; DFlash-2 Markov codebooks stay raw BF16.",
        )

    # 3. DeepSeek V4 / V4.1-Flash-1214 / V3 / V3.2 (MLA + DSA + mHC + Engram + DSpark)
    # Only match generic kv_lora_rank fallback when model_type does NOT explicitly belong to
    # another MLA family (GLM-5 Next, Ling-3/BailingMoE, Mistral 3/4, etc.).
    _non_deepseek_mla = any(
        k in (top_mt + " " + txt_mt + " " + archs)
        for k in ("glm", "bailing", "ling", "mistral", "kimi", "minimax", "qwen", "minicpm")
    )
    if (
        any(k in (top_mt, txt_mt) for k in ("deepseek_v4", "deepseek_v41", "deepseek_v3", "deepseek_v32", "deepseek_v2"))
        or "deepseek" in archs
        or (not _non_deepseek_mla and _cfg_get(config, "kv_lora_rank", default=0) and num_experts >= 64)
    ):
        has_engram = bool(
            _cfg_get(config, "engram_vocab_size", "engram_layer_ids", default=None)
            or (model_dir and (model_dir / "engram").is_dir())
            or (tensor_names and any("engram" in n.lower() for n in tensor_names))
        )
        has_mhc_dsv = bool(
            _cfg_get(config, "hc_count", "n_streams", default=0)
            or "v4" in top_mt
            or "v4" in txt_mt
            or (tensor_names and any("hc_attn" in n or "hc_ffn" in n for n in tensor_names))
        )
        has_dspark_cfg = bool(
            _cfg_get(config, "dspark_n_routed_experts", default=0)
            or has_dspark
            or (tensor_names and any(n.startswith("mtp.0.") for n in tensor_names) and _cfg_get(config, "kv_lora_rank", default=0))
        )
        sw_lim = _cfg_get(config, "swiglu_limit", default=None)
        return FamilySpec(
            family="deepseek_v4",
            display_name="DeepSeek V4 / V3 (MLA + DSA Indexer + mHC + MoE)",
            model_type=top_mt or txt_mt or "deepseek_v4",
            is_moe=num_experts > 1,
            has_mla=True,
            has_indexer=bool(_cfg_get(config, "index_n_heads", "indexer_n_heads", default=0) or "v4" in top_mt or "v32" in top_mt),
            has_mhc=has_mhc_dsv,
            has_ple_or_engram=has_engram,
            has_vision=has_vision,
            has_mtp=has_mtp,
            has_dspark=has_dspark_cfg,
            dspark_separate_sidecar=has_dspark_cfg,
            swiglu_limit=float(sw_lim) if sw_lim is not None else None,
            supports_up_down_fold=True,
            supports_v_o_fold=False,  # MLA uses compressed latent projections, not direct V->O
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            ple_excluded_from_bpw=has_engram,
            source_precision_regex=(
                r"\.hc_(attn|ffn)_(fn|scale|base)$",
                r"^layers\.\d+\.ffn\.gate\.weight$",
                r"\.attn\.compressor\.(wkv|wgate)\.weight$",
                r"\.attn\.indexer\.(wk|weights_proj)\.weight$",
                r"^layers\.\d+\.engram\.(q_weight|k_weight)$",
            ),
            affine_scale_dtype="bfloat16",
            mxfp8_scale_suffix=".scales",
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 8.0,
                "attn_qkv": 8.0,
                "mla_latent": 8.0,
                "indexer": 8.0,
                "shared_expert": 6.0,
                "hyper_connection": 8.0,
                "vision_aligner": 6.0,
                "vision": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            first_k_dense_replace=first_dense,
            notes="Keep FP8 trunk bit-exact MXFP8 when present; keep hc_*/attn_sink/gate.bias FP32; "
                  "SSD engram/ stays unmodified FP8; DSpark drafter uses JANGT + MXFP8.",
        )

    # 4. Nemotron-H / Nemotron-Omni / Nemotron-Bolt (Mamba-2 SSM + Attention + gate-less relu2 MoE)
    if (
        any(k in top_mt or k in txt_mt for k in ("nemotron_h", "nemotron_omni", "nemotron_bolt", "nemotron"))
        or "nemotron" in archs
        or bool(_cfg_get(config, "hybrid_override_pattern", default=None))
    ):
        hidden_act = str(_cfg_get(config, "mlp_hidden_act", "hidden_act", default="relu2")).lower()
        is_relu2 = "relu2" in hidden_act or "squared_relu" in hidden_act or bool(_cfg_get(config, "hybrid_override_pattern", default=None))
        return FamilySpec(
            family="nemotron",
            display_name="Nemotron-H / Omni / Bolt (Mamba-2 SSM + Attention + Relu2 MoE)",
            model_type=top_mt or txt_mt or "nemotron_h",
            is_moe=num_experts > 1,
            is_hybrid_ssm_or_linear=True,
            has_vision=has_vision,
            has_audio=has_audio,
            has_mtp=has_mtp,
            is_gateless_relu2=is_relu2,
            supports_up_down_fold=not is_relu2,
            supports_v_o_fold=True,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "attn_qkv": 6.0,
                "ssm_out": 6.0,
                "linear_attn_out": 6.0,
                "linear_attn_in": 6.0,
                "shared_expert": 6.0,
                "routed_gu": 2.5 if is_relu2 else 1.0,
                "routed_dn": 2.0 if is_relu2 else 1.0,
                "vision": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Mamba-2 mixer.in_proj/out_proj + conv1d + fc1/fc2_latent_proj protected; "
                  "gate-less relu2 up_proj is the squaring amplifier (never drop to naive 2-bit affine).",
        )

    # 4b. MiniCPM-o 5.5 / MiniCPM-V 4.7 / MiniCPM 5 (must precede Qwen3-Next because MiniCPM-V-4.7 / MiniCPM-o-5.5 wrap qwen3_5_moe_text)
    if (
        any(k in (top_mt, txt_mt) for k in ("minicpm5", "minicpmv4_7", "minicpm_v4_7", "minicpmv5", "minicpmo", "minicpm_o", "minicpm-o", "minicpmo5_5"))
        or any(k in archs for k in ("minicpm5", "minicpmv4_7", "minicpmv5", "minicpmo"))
    ):
        has_gdn_mc = bool(_cfg_get(config, "layer_types", "linear_num_value_heads", default=None))
        is_omni_mc = bool(has_audio or "minicpmo" in (top_mt + txt_mt + archs) or "minicpm_o" in (top_mt + txt_mt))
        mc_role_mins = {"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "shared_expert": 6.0, "vision": 6.0}
        if is_omni_mc:
            mc_role_mins["audio"] = 6.0
        return FamilySpec(
            family="minicpmo" if is_omni_mc else "minicpm5",
            display_name=(
                "MiniCPM-o 5.5 (Omnimodal Hybrid GDN + MoE + VL/Audio)"
                if is_omni_mc
                else "MiniCPM-V 4.7 / MiniCPM 5 (VL + Hybrid / Dense)"
            ),
            model_type=top_mt or txt_mt or ("minicpmo" if is_omni_mc else "minicpm5"),
            is_moe=num_experts > 1,
            is_hybrid_ssm_or_linear=has_gdn_mc,
            has_vision=has_vision,
            has_audio=has_audio,
            has_mtp=has_mtp,
            has_dspark=has_dspark,
            is_zero_centered_norm=has_gdn_mc,
            supports_up_down_fold=True,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits=mc_role_mins,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes=(
                "MiniCPM-o 5.5: hybrid GDN/GQA MoE + NaViT SigLIP (vpm/merger) + Whisper-Medium (apm/audio_projection_layer) "
                "+ BF16 TTS stack + optional DSpark drafter."
                if is_omni_mc
                else "MiniCPM-V 4.7 / MiniCPM 5: protected vision/router/attention + optional DSpark drafter."
            ),
        )

    # 5. Qwen3.5 / 3.6 / 3.8 MoE & Qwen3-Next (Hybrid GDN + Full Attention + MoE)
    if (
        any(k in top_mt or k in txt_mt for k in ("qwen3_next", "qwen3_5_moe", "qwen3_6_moe", "qwen3_8_moe", "qwen3_moe"))
        or ("qwen" in (top_mt + txt_mt + archs) and num_experts > 1)
    ):
        has_gdn = bool(
            _cfg_get(config, "layer_types", "attn_type_list", "linear_num_value_heads", default=None)
            or "next" in (top_mt + txt_mt)
            or "3_5" in (top_mt + txt_mt)
            or "3_6" in (top_mt + txt_mt)
            or "3_8" in (top_mt + txt_mt)
        )
        return FamilySpec(
            family="qwen3_next",
            display_name="Qwen3-Next / Qwen3.5-3.8 MoE (Hybrid GDN + Full Attn + MoE)",
            model_type=top_mt or txt_mt or "qwen3_next",
            is_moe=True,
            is_hybrid_ssm_or_linear=has_gdn,
            has_vision=has_vision,
            has_mtp=has_mtp,
            is_zero_centered_norm=has_gdn,
            supports_up_down_fold=True,
            supports_v_o_fold=True,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "attn_qkv": 6.0,
                "linear_attn_out": 6.0,
                "linear_attn_in": 4.0,
                "shared_expert": 6.0,
                "vision": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Hybrid GDN + full-attention MoE; supports JANGT gu + JANGH dn (including non-128 down_proj dims like 640 via H32).",
        )

    # 6. Qwen Dense (Qwen3.5 / 3.6 / 3.8 27B Dense hybrid GDN + Qwen2/3 dense)
    if "qwen" in top_mt or "qwen" in txt_mt or "qwen" in archs:
        has_gdn = bool(_cfg_get(config, "layer_types", "linear_num_value_heads", default=None))
        return FamilySpec(
            family="qwen_dense",
            display_name="Qwen Dense (27B Hybrid GDN / Standard Transformer)",
            model_type=top_mt or txt_mt or "qwen3_8",
            is_moe=False,
            is_hybrid_ssm_or_linear=has_gdn,
            has_vision=has_vision,
            has_mtp=has_mtp,
            is_zero_centered_norm=has_gdn,
            supports_up_down_fold=True,
            supports_v_o_fold=True,
            prefer_jangt_routed_gu=False,
            prefer_jangh_routed_dn=True,
            dense_jangh_native=True,
            role_min_bits={
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "attn_qkv": 6.0,
                "linear_attn_out": 6.0,
                "linear_attn_in": 4.0,
                "vision": 6.0,
                "dense_gu": 2.0,
                "dense_dn": 2.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            vocab_size=vocab_size,
            notes="Dense Qwen (including 27B hybrid GDN + Vision + MTP); supports JANG_6M/4M, JANGH2/3/4, and dense JANGHT.",
        )

    # 7. Gemma 4 (Parallel shared dense MLP + zero-centered sandwich norms + VL/Audio)
    if "gemma4" in top_mt or "gemma4" in txt_mt or "gemma4" in archs or "gemma" in top_mt:
        is_g4 = "gemma4" in (top_mt + txt_mt + archs)
        return FamilySpec(
            family="gemma4",
            display_name="Gemma 4 / Gemma (Sandwich Norms + Parallel Shared MLP)",
            model_type=top_mt or txt_mt or "gemma4",
            is_moe=num_experts > 1,
            has_vision=has_vision,
            has_audio=has_audio,
            is_zero_centered_norm=True,
            has_sandwich_norm=True,
            supports_up_down_fold=False,  # GeGLU / tanh approximation
            supports_v_o_fold=True,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "attn_qkv": 6.0,
                "shared_expert": 6.0,
                "vision": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Zero-centered sandwich norms; parallel dense mlp.* alongside experts.* is always-active CRITICAL." if is_g4 else "Gemma dense transformer.",
        )

    # 8. Inkling 2 / Inkling-2-Mini (Looped MoE + softcapped gate/up + native NVFP4)
    if "inkling2" in top_mt or "inkling2" in txt_mt or "inkling2" in archs:
        return FamilySpec(
            family="inkling2",
            display_name="Inkling-2 / Mini (Content-RelBias + Softcap MoE)",
            model_type=top_mt or txt_mt or "inkling2",
            is_moe=num_experts > 1,
            has_vision=has_vision,
            has_dspark=has_dspark,
            supports_up_down_fold=False,  # softcap(up, 25) breaks linear folding
            supports_v_o_fold=False,      # unweighted RMSNorm on V + sigmoid output gate
            native_fp4_source=native_fp4 or True,
            native_fp8_trunk=native_fp8,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 8.0,
                "attn_qkv": 6.0,
                "vision": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Softcap(up,25) disables up->down fold; native NVFP4 weights preserve well under NVFP4-INT8 or JANGHT.",
        )

    # 9. Ling 3 / BailingMoE-v3 (KDA + post-SiLU clamp)
    if (
        any(k in (top_mt, txt_mt) for k in ("bailing_moe_v3", "bailing_moe_v3_vl", "bailing_moe_v2", "bailing_moe", "bailing_hybrid", "ling3"))
        or "bailing" in archs
    ):
        return FamilySpec(
            family="ling3",
            display_name="Ling-3 / BailingMoE (KDA Linear Attn + MoE)",
            model_type=top_mt or txt_mt or "bailing_moe_v3",
            is_moe=num_experts > 1,
            is_hybrid_ssm_or_linear=True,
            has_vision=has_vision,
            supports_up_down_fold=False,  # post-SiLU clamp
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "linear_attn_out": 6.0,
                "shared_expert": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Keep router + KDA A_log/dt_bias in FP32; routed gu=JANGT, dn=JANGH.",
        )

    # 10. MiniMax M3 / M2 (SwiGLU-OAI + MSA indexer)
    if "minimax" in top_mt or "minimax" in txt_mt or "minimax" in archs:
        return FamilySpec(
            family="minimax_m3",
            display_name="MiniMax M3 / M2 (MoE + MSA Indexer)",
            model_type=top_mt or txt_mt or "minimax_m3",
            is_moe=num_experts > 1,
            has_indexer=True,
            has_vision=has_vision,
            supports_up_down_fold=False,  # SwiGLU-OAI clamp
            role_min_bits={
                "router": 8.0,
                "lm_head": 8.0,
                "embed": 6.0,
                "attn_o": 8.0,
                "attn_qkv": 8.0,
                "indexer": 8.0,
                "shared_expert": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            first_k_dense_replace=first_dense,
            notes="Router and MSA indexer MUST stay >=8-bit/FP16; first_k dense layers are CRITICAL.",
        )

    # 11. MiMo V2 / V2.6 Omni
    if "mimo" in top_mt or "mimo" in txt_mt or "mimo" in archs:
        return FamilySpec(
            family="mimo_v2",
            display_name="MiMo V2 / Omni (Hybrid SWA + MoE + VL/Audio)",
            model_type=top_mt or txt_mt or "mimo_v2",
            is_moe=num_experts > 1,
            has_vision=has_vision,
            has_audio=has_audio,
            has_mtp=has_mtp,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "shared_expert": 6.0,
                "vision": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            first_k_dense_replace=first_dense,
            notes="Supports native MXFP4/FP8 source + mixed JANGHT routed experts.",
        )

    # 12. GLM-5 Next / GLM-4 MoE
    if "glm" in top_mt or "glm" in txt_mt or "glm" in archs:
        has_mhc_glm = "glm5" in (top_mt + txt_mt + archs) or bool(_cfg_get(config, "hc_count", default=0))
        return FamilySpec(
            family="glm5_next",
            display_name="GLM-5 Next / GLM MoE (DSA + mHC + Dense Prefix)",
            model_type=top_mt or txt_mt or "glm5_next",
            is_moe=num_experts > 1,
            has_mla=bool(_cfg_get(config, "kv_lora_rank", default=0)),
            has_indexer=bool(_cfg_get(config, "index_n_heads", "indexer_n_heads", default=0) or "dsa" in top_mt),
            has_mhc=has_mhc_glm,
            has_vision=has_vision,
            has_mtp=has_mtp,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "indexer": 8.0,
                "shared_expert": 6.0,
                "hyper_connection": 8.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            first_k_dense_replace=first_dense,
            notes="Keep hc_base/hc_scale/e_score_correction_bias FP32; first_k dense layers are CRITICAL.",
        )

    # 13. LFM2 / LFM2.5 (Conv-attention hybrid)
    if "lfm2" in top_mt or "lfm2" in txt_mt or "lfm2" in archs:
        return FamilySpec(
            family="lfm2",
            display_name="LFM2 / LFM2.5 (Short-Conv + Attention Hybrid)",
            model_type=top_mt or txt_mt or "lfm2",
            is_moe=num_experts > 1,
            is_hybrid_ssm_or_linear=True,
            has_vision=has_vision,
            role_min_bits={
                "router": 8.0,
                "lm_head": 6.0,
                "embed": 6.0,
                "attn_o": 6.0,
                "linear_attn_out": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Short-conv kernels stay high-precision; MoE variants support JANGHT.",
        )

    # 13b. Hy4 / Hy4.1-Flash (NVFP4 + Engram SSD table + DFly2.1 + 27-layer ViT)
    if any(k in (top_mt, txt_mt) for k in ("hy_v4_flash", "lyber_hy4", "hy4")) or "hyv4" in archs:
        has_engram_hy = bool(
            _cfg_get(config, "engram_vocab_size", "engram_layer_ids", default=None)
            or (model_dir and (model_dir / "engram").is_dir())
            or (tensor_names and any("engram" in n.lower() for n in tensor_names))
        )
        has_vis_hy = bool(
            has_vision
            or (tensor_names and any(n.startswith("vit.") for n in tensor_names))
        )
        has_dfly_hy = bool(
            has_dfly2
            or _cfg_get(config, "dfly_config", "dfly_num_hidden_layers", default=None)
            or (tensor_names and any("dfly_layers" in n for n in tensor_names))
        )
        return FamilySpec(
            family="hy_v4_flash",
            display_name="Hy4 / Hy4.1-Flash (LatentMoE + DSA/MLA + iHC + SSD Engram + DFly2.1 + ViT)",
            model_type=top_mt or txt_mt or "hy_v4_flash",
            is_moe=num_experts > 1,
            has_mla=True,
            has_indexer=True,
            has_mhc=True,
            has_ple_or_engram=has_engram_hy,
            has_vision=has_vis_hy,
            has_dflash2=has_dflash2,
            has_dfly2=has_dfly_hy,
            swiglu_limit=float(_cfg_get(config, "swiglu_limit", default=10.0) or 10.0),
            supports_up_down_fold=False,  # Clamped SwiGLU (limit=10.0) forbids rescaling up_proj
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            ple_quant_bits=16,  # Keep SSD Engram tables lossless BF16 on SSD (0 GiB RAM)
            ple_isolated_shards=has_engram_hy,
            ple_excluded_from_bpw=has_engram_hy,
            affine_scale_dtype="bfloat16",
            force_keep_patterns=(
                "layernorm",
                "rmsnorm",
                ".norm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
                ".hc_norm.weight",
                "hc_head",
                "hc_attn_layer",
                "hc_mlp_layer",
                "e_score_correction_bias",
                "learnable_sink_param",
                "attention_sinks",
                "attn_sink",
                "compressed_indexer.key_value_projection",
                "compressed_indexer.key_gate_projection",
                "compressed_indexer.key_norm",
                "compressed_indexer.intra_group_ape",
                "compressed_indexer.token_key_norm",
                "engram_layer.lookup_table",
                "engram_layer.multi_head_embedding.",
                "engram_layer.lookup_per_head_norms",
                "engram_layer.norm_key",
                "engram_layer.norm_query",
                "engram_layer.unified_per_hc_scales",
                "engram_layer.unified_pre_gamma",
                "mlp.gate.weight",
                "post_fc2_norm",
                "combine_output_norm",
                "post_proj_norm",
                "vit.embeddings.",
                "vit.perceive.",
                "dfly_layers.mtp_fusion.",
                "dfly_layers.confidence_head",
                "dfly_layers.logit_correction.out_proj",
                "dfly_layers.logit_correction.slot_scale",
                "dfly_final_norm",
            ),
            role_min_bits={
                "router": 16.0,
                "lm_head": 8.0,
                "embed": 8.0,
                "attn_o": 8.0,
                "attn_qkv": 6.0,
                "mla_latent": 6.0,
                "indexer": 8.0,
                "shared_expert": 8.0,
                "vision": 6.0,
                "drafter": 6.0,
            },
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            first_k_dense_replace=first_dense,
            notes="SSD Engram tables stay unmodified BF16 in isolated shards (0 GiB RAM, excluded from bpw); 3D stacked LatentMoE experts; DFly2.1 & ViT quantized cleanly.",
        )

    # 13b2. Hy3 / Hunyuan 3 MoE & Dense
    if any(k in (top_mt, txt_mt) for k in ("hy_v3", "hy3", "hunyuan_v1_moe", "hunyuan_v1_dense")) or "hunyuan" in archs:
        return FamilySpec(
            family="hy3",
            display_name="Hunyuan 3 / Hy3 (MoE / Dense + Shared Expert)",
            model_type=top_mt or txt_mt or "hy_v3",
            is_moe=num_experts > 1,
            has_vision=has_vision,
            has_dfly2=has_dfly2,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "shared_expert": 6.0, "vision": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Hunyuan 3 contract: protected router/shared_expert/attention + JANG/JANGH/JANGHT routed experts.",
        )

    # 13c. ERNIE 5.5 / 4.5 MoE (+ DSpark)
    if any(k in (top_mt, txt_mt) for k in ("ernie5_5", "ernie5_5_moe", "ernie4_5_moe")) or "ernie" in archs:
        return FamilySpec(
            family="ernie5_5",
            display_name="ERNIE 5.5 / 4.5 MoE",
            model_type=top_mt or txt_mt or "ernie5_5_moe",
            is_moe=num_experts > 1,
            has_vision=has_vision,
            has_dspark=has_dspark,
            supports_up_down_fold=False,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "shared_expert": 6.0, "vision": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="ERNIE MoE contract: protected router/attention/shared expert + optional DSpark drafter.",
        )

    # 13c2. Step 3.5 / Step 3.7 Flash (MoE + NVFP4 + Vision)
    if any(k in (top_mt, txt_mt) for k in ("step3p5", "step3p7", "step37", "step3_7")) or "step3p" in archs:
        return FamilySpec(
            family="step37",
            display_name="Step 3.5 / Step 3.7 Flash (MoE + VL + NVFP4)",
            model_type=top_mt or txt_mt or "step3p7",
            is_moe=num_experts > 1,
            has_vision=has_vision,
            has_mtp=has_mtp,
            supports_up_down_fold=False,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "shared_expert": 6.0, "vision": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Step 3.5/3.7 Flash contract: protected router/attention/shared expert + optional VL + FP4-INT8/JANGHT.",
        )

    # 13d. ZAYA / ZAYA1-VL (CCA attention + MoE)
    if any(k in (top_mt, txt_mt) for k in ("zaya", "zaya1_vl")) or "zaya" in archs:
        return FamilySpec(
            family="zaya",
            display_name="ZAYA / ZAYA1-VL (CCA Attention + MoE)",
            model_type=top_mt or txt_mt or "zaya",
            is_moe=num_experts > 1,
            is_hybrid_ssm_or_linear=True,
            has_vision=has_vision,
            role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "vision": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="CCA attention + top-1 MoE; supports JANG, JANGH, JANGHT, and ZAYA JANGTQ.",
        )

    # 13e. Laguna / Poolside (Hybrid Full+SWA MoE)
    if "laguna" in (top_mt, txt_mt) or "laguna" in archs:
        return FamilySpec(
            family="laguna",
            display_name="Laguna / Poolside (Hybrid Full+SWA MoE)",
            model_type=top_mt or txt_mt or "laguna",
            is_moe=num_experts > 1,
            role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "shared_expert": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Hybrid full/SWA MoE with softplus attention gating and sigmoid router bias.",
        )

    # 13e2. Mistral 3 / Mistral 4 (MLA + Vision / Pixtral)
    if any(k in (top_mt, txt_mt) for k in ("mistral3", "mistral4")) or "mistral4" in archs:
        return FamilySpec(
            family="mistral4",
            display_name="Mistral 3 / Mistral 4 (MLA + Vision)",
            model_type=top_mt or txt_mt or "mistral4",
            is_moe=num_experts > 1,
            has_mla=bool(_cfg_get(config, "kv_lora_rank", default=0) or "mistral4" in (top_mt + txt_mt)),
            has_vision=has_vision,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 8.0, "mla_latent": 8.0, "vision": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="Mistral 3/4 MLA + Vision: protect MLA latent projections and vision projector.",
        )

    # 13e3. Bonsai / Bonsai-2.5 (Wide-K Dense) & OpenPangu v2
    if any(k in (top_mt, txt_mt) for k in ("bonsai", "bonsai2", "bonsai_2_5")) or "bonsai" in archs:
        return FamilySpec(
            family="bonsai",
            display_name="Bonsai / Bonsai-2.5 (Wide-K Dense Transformer)",
            model_type=top_mt or txt_mt or "bonsai",
            is_moe=False,
            has_vision=has_vision,
            prefer_jangt_routed_gu=False,
            prefer_jangh_routed_dn=True,
            dense_jangh_native=True,
            role_min_bits={"lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "attn_qkv": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            vocab_size=vocab_size,
            notes="Wide-K dense transformer; supports 2-pass zero-DRAM FWHT+INT8, JANG Affine, JANGH2/3/4.",
        )

    if any(k in (top_mt, txt_mt) for k in ("openpangu_v2", "openpangu")) or "openpangu" in archs:
        return FamilySpec(
            family="openpangu",
            display_name="OpenPangu v2",
            model_type=top_mt or txt_mt or "openpangu_v2",
            is_moe=num_experts > 1,
            has_vision=has_vision,
            role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0},
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            notes="OpenPangu v2: protected attention/head + JANG/JANGH/JANGHT.",
        )

    # 13f. Spark-X2.5 / Nanbeige / Kolibri-1 / K2-Horizon / Dots-3 / Ergo / MiniCPM5
    for _fam_key, _fam_types, _disp, _zc, _ud in (
        ("spark25", ("spark2_5", "spark25"), "Spark-X2.5 (3:1 SWA/Full + Gated Attn)", False, True),
        ("nanbeige", ("nanbeige",), "Nanbeige 4.x (Looped Transformer)", False, True),
        ("kolibri1", ("kolibri1",), "Kolibri 1 (Dense Transformer)", False, True),
        ("k2_horizon", ("k2_horizon",), "K2-Horizon (IFM Dense)", False, True),
        ("dots3", ("dots3", "dots3_note"), "Dots-3 / Dots3-Note", False, True),
        ("ergo", ("ergo",), "Amazon Ergo (MoE / Dense + DSpark)", False, True),
        ("ricursive", ("ricursive",), "Ripple / Ricursive (Recursive Dense Transformer)", False, True),
        ("gpt_oss", ("gpt_oss",), "GPT-OSS (MoE + MXFP4 / SwiGLU)", False, False),
    ):
        if any(k in (top_mt, txt_mt) for k in _fam_types) or _fam_key in archs:
            return FamilySpec(
                family=_fam_key,
                display_name=_disp,
                model_type=top_mt or txt_mt or _fam_types[0],
                is_moe=num_experts > 1,
                has_vision=has_vision,
                has_dspark=has_dspark,
                is_zero_centered_norm=_zc,
                supports_up_down_fold=_ud,
                prefer_jangt_routed_gu=num_experts > 1,
                prefer_jangh_routed_dn=True,
                dense_jangh_native=True,
                role_min_bits={"router": 8.0, "lm_head": 6.0, "embed": 6.0, "attn_o": 6.0, "attn_qkv": 6.0, "vision": 6.0},
                num_layers=num_layers,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
                moe_intermediate_size=moe_inter,
                num_experts=num_experts,
                num_experts_per_tok=top_k,
                vocab_size=vocab_size,
                notes=f"{_disp}: supports JANG Affine (Mac INT8 NAX), JANGH2/3/4, and JANGHT.",
            )

    # 14. Generic MoE / Dense Transformer (Llama, Mistral, Mixtral, Phi, Bonsai, Nanbeige, etc.)
    if num_experts > 1:
        return FamilySpec(
            family="generic_moe",
            display_name="Generic MoE Transformer",
            model_type=top_mt or txt_mt or "moe",
            is_moe=True,
            has_mla=bool(_cfg_get(config, "kv_lora_rank", default=0)),
            has_vision=has_vision,
            has_audio=has_audio,
            has_mtp=has_mtp,
            native_fp4_source=native_fp4,
            native_fp8_trunk=native_fp8,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            moe_intermediate_size=moe_inter,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            vocab_size=vocab_size,
            first_k_dense_replace=first_dense,
            notes="Generic MoE contract: routed gu=JANGT, dn=JANGH, attn/router/shared/lm_head protected.",
        )

    return FamilySpec(
        family="generic_dense",
        display_name="Generic Dense Transformer",
        model_type=top_mt or txt_mt or "transformer",
        is_moe=False,
        has_mla=bool(_cfg_get(config, "kv_lora_rank", default=0)),
        has_vision=has_vision,
        has_audio=has_audio,
        has_mtp=has_mtp,
        prefer_jangt_routed_gu=False,
        prefer_jangh_routed_dn=True,
        dense_jangh_native=True,
        native_fp4_source=native_fp4,
        native_fp8_trunk=native_fp8,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        vocab_size=vocab_size,
        notes="Generic dense transformer: supports affine JANG, JANGH2/3/4, and opt-in dense JANGHT.",
    )


SUPPORTED_FAMILIES: tuple[dict[str, str], ...] = (
    {"family": "qwen4_moe", "models": "Qwen4 30B/35B-A3B, Qwen4-Exp / Qwen3.8-Flash-Next", "modes": "JANG, JANGH, JANGHT"},
    {"family": "muse_glimmer", "models": "Muse-Glimmer 1.5 (30B Dense VL + DFlash-2)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "qwen3_next", "models": "Qwen3-Next, Qwen3.5/3.6/3.8 MoE", "modes": "JANG, JANGH, JANGHT"},
    {"family": "deepseek_v4", "models": "DeepSeek V4.1-Flash-1214, V4, V3/V3.2", "modes": "JANG, JANGH, JANGHT, FP4-INT8"},
    {"family": "qwen_dense", "models": "Qwen 27B Dense (3.5/3.6/3.8), Qwen2/3 Dense", "modes": "JANG, JANGH, JANGHT"},
    {"family": "nemotron", "models": "Nemotron-H, Nemotron-Omni, Nemotron-Bolt (Mamba-2 + Relu2 MoE)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "gemma4", "models": "Gemma 4 Dense & MoE (Parallel Shared MLP + VL/Audio)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "inkling2", "models": "Inkling-2 Small & Mini (Looped MoE + NVFP4)", "modes": "JANG, JANGH, JANGHT, FP4-INT8"},
    {"family": "ling3", "models": "Ling-3 / BailingMoE-v3 (KDA + MoE)", "modes": "JANG, JANGH, JANGHT, FP4-INT8"},
    {"family": "minimax_m3", "models": "MiniMax M3 / M2 (MoE + MSA Indexer)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "mimo_v2", "models": "MiMo V2 / V2.6 Omni (SWA + MoE + VL/Audio)", "modes": "JANG, JANGH, JANGHT, FP4-INT8"},
    {"family": "glm5_next", "models": "GLM-5 Next / GLM-4 MoE (DSA + mHC)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "lfm2", "models": "LFM2 / LFM2.5 (Short-Conv + Attention)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "hy_v4_flash", "models": "Hy4 / Hy4.1-Flash (NVFP4 + SSD Engram + DFly2.1)", "modes": "JANG, JANGH, JANGHT, FP4-INT8"},
    {"family": "hy3", "models": "Hunyuan 3 / Hy3 (MoE / Dense)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "ernie5_5", "models": "ERNIE 5.5 / 4.5 MoE (+ DSpark)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "step37", "models": "Step 3.5 / Step 3.7 Flash (MoE + VL + NVFP4)", "modes": "JANG, JANGH, JANGHT, FP4-INT8"},
    {"family": "zaya", "models": "ZAYA / ZAYA1-VL (CCA + MoE)", "modes": "JANG, JANGH, JANGHT, JANGTQ"},
    {"family": "laguna", "models": "Laguna / Poolside (Hybrid Full+SWA MoE)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "mistral4", "models": "Mistral 3 / Mistral 4 (MLA + Vision)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "bonsai", "models": "Bonsai / Bonsai-2.5 (Wide-K Dense)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "openpangu", "models": "OpenPangu v2", "modes": "JANG, JANGH, JANGHT"},
    {"family": "spark25", "models": "Spark-X2.5 (3:1 SWA/Full + Gated Attn)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "nanbeige", "models": "Nanbeige 4.x (Looped Transformer)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "kolibri1", "models": "Kolibri 1 (Dense Transformer)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "k2_horizon", "models": "K2-Horizon (IFM Dense)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "dots3", "models": "Dots-3 / Dots3-Note", "modes": "JANG, JANGH, JANGHT"},
    {"family": "ergo", "models": "Amazon Ergo (+ DSpark)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "minicpmo", "models": "MiniCPM-o 5.5 (Omnimodal Hybrid GDN+MoE + VL/Audio + DSpark)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "minicpm5", "models": "MiniCPM-V 4.7 / MiniCPM 5 (VL / Dense)", "modes": "JANG, JANGH, JANGHT"},
    {"family": "generic_moe", "models": "Mixtral, DBRX, Generic MoE", "modes": "JANG, JANGH, JANGHT"},
    {"family": "generic_dense", "models": "Llama, Mistral, Phi, Bonsai, Nanbeige, Generic Dense", "modes": "JANG, JANGH, JANGHT"},
)


_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def classify_tensor_role(
    tensor_name: str,
    family: FamilySpec,
) -> tuple[str, Optional[int]]:
    """Map a weight tensor name to ``(joint_allocator_role, layer_idx_or_None)``."""
    nl = tensor_name.lower()
    m = _LAYER_IDX_RE.search(nl)
    layer_idx = int(m.group(1)) if m else None

    if nl.startswith("mtp.") or ".mtp." in nl or nl.startswith("model.dfly_layers.") or nl.startswith("dfly_layers.") or ".dfly_layers." in nl:
        return "drafter", layer_idx
    if family.family == "deepseek_v4":
        # DeepSeek-V4.1 native names: the vocab tables are bare `embed.` / `head.`, and `layers.N.engram.wkv`
        # is a resident FP8 projection (only `engram.embed` is an on-disk table).
        if nl == "embed.weight":
            return "embed", None
        if nl == "head.weight":
            return "lm_head", None
        if re.search(r"^layers\.\d+\.engram\.(wkv|q_weight|k_weight)", nl):
            return "mla_latent", layer_idx
    if "engram_layer." in nl:
        if "multi_head_embedding" in nl or nl.endswith(".lookup_table"):
            return "ple_table", layer_idx
        return "mla_latent", layer_idx
    if ".ngram_embedding." in nl or ".ple_embedding." in nl or "engram." in nl:
        return "ple_table", layer_idx
    if nl.startswith("tts.") or ".tts." in nl:
        return "audio", layer_idx
    if nl.startswith("vpm.vit_merger.") or nl.startswith("merger.") or nl.startswith("audio_projection_layer."):
        return "vision_aligner", layer_idx
    if nl.startswith("vpm."):
        return "vision", layer_idx
    if nl.startswith("apm.") or ".apm." in nl:
        return "audio", layer_idx
    if nl.startswith("vit.perceive.") or ".vit.perceive." in nl:
        return "vision_aligner", layer_idx
    if nl.startswith("vit.") or ".vit." in nl:
        return "vision", layer_idx
    if any(p in nl for p in ("aligner.", "vision_aligner", "vision_projection", "multi_modal_projector", "mm_projector", "visual.merger", ".merger.")):
        return "vision_aligner", layer_idx
    if nl.startswith("vision.") or any(p in nl for p in (".vision.", "visual.", "vision_tower.", "vision_model.", "audio_tower.", "sound_encoder.")):
        return "vision", layer_idx
    if "lm_head" in nl:
        return "lm_head", None
    if any(p in nl for p in ("embed_tokens", "backbone.embeddings", "word_embeddings", ".wte.")):
        return "embed", None
    if any(p in nl for p in ("hyper_connection", ".hc_", "hc_head", "ple.key_proj", "ple.value_proj")):
        return "hyper_connection", layer_idx
    if "indexer." in nl or "indexers_proj" in nl or "index_qk_proj" in nl:
        return "indexer", layer_idx
    if any(p in nl for p in ("kv_a_proj", "kv_b_proj", "q_a_proj", "q_b_proj", "latent_proj", ".attn.wkv", ".attn.wq_a", ".attn.wq_b", ".attn.wo_a")):
        return "mla_latent", layer_idx
    if "shared_expert" in nl or "routed_expert_down_proj" in nl or "routed_expert_up_proj" in nl:
        return "shared_expert", layer_idx

    # Router (must distinguish from gate_proj / gate_up_proj / self_attn.gate_proj)
    if (
        "router" in nl
        or (".mlp.gate." in nl or nl.endswith(".mlp.gate.weight"))
        or (".ffn.gate." in nl or nl.endswith(".ffn.gate.weight"))
        or (".block_sparse_moe.gate." in nl or nl.endswith(".block_sparse_moe.gate.weight"))
        or (".mixer.gate." in nl or nl.endswith(".mixer.gate.weight"))
    ):
        return "router", layer_idx

    # Attention output / QKV / attention gate
    if any(p in nl for p in ("self_attn.o_proj", "self_attn.out_proj", ".attn.o_proj", ".attn.wo_b", ".attn.wo.", "mixer.o_proj")):
        return "attn_o", layer_idx
    if any(p in nl for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.g_proj", "self_attn.linear_gate", ".attn.q_proj", ".attn.k_proj", ".attn.v_proj", "mixer.q_proj", "mixer.k_proj", "mixer.v_proj")):
        return "attn_qkv", layer_idx

    # SSM / Linear Attention / GDN / KDA
    if any(p in nl for p in ("linear_attn.out_proj", "mixer.out_proj", "ssm_out", "conv.out_proj", "kda.o_proj")):
        return "linear_attn_out" if "linear_attn" in nl or "kda" in nl else "ssm_out", layer_idx
    if any(p in nl for p in ("linear_attn.in_proj", "mixer.in_proj", "conv.in_proj", "x_proj", "dt_proj", "kda.")):
        return "linear_attn_in", layer_idx

    # Routed MoE Experts vs Always-active Dense MLP
    is_routed = any(p in nl for p in (".experts.", ".switch_mlp."))
    if is_routed:
        if any(p in nl for p in ("down_proj", ".w2.", ".fc2.")):
            return "routed_dn", layer_idx
        return "routed_gu", layer_idx

    # Always-active dense MLP inside an MoE model (first_k_dense_replace or Gemma 4 parallel shared MLP)
    if family.is_moe and any(p in nl for p in (".mlp.", ".feed_forward.", ".ffn.")):
        if any(p in nl for p in ("gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2", ".w1.", ".w2.", ".w3.")):
            return "shared_expert", layer_idx

    # Dense model MLP
    if any(p in nl for p in ("down_proj", ".w2.", ".fc2.", ".wo.")):
        return "dense_dn", layer_idx
    if any(p in nl for p in ("gate_proj", "up_proj", "gate_up_proj", ".w1.", ".w3.", ".fc1.")):
        return "dense_gu", layer_idx

    return "attn_qkv", layer_idx
