"""Bit and format allocation for Qwen4 MoE & Qwen4-Exp (JANG affine, JANGH, and JANGHT).

Dynamically reads architecture dimensions from ``config.json`` (supporting both
Qwen4-30B/35B-A3B ``qwen4_moe`` and Qwen3.8-Flash-Next ``qwen4_exp``) and allocates
across every model component:
  - Affine profiles: ``6M``, ``4M``, ``2L``, ``1L`` (uniform routed experts on ``4M``
    for fused Metal MoE kernels, calibrated per-expert tiers when capture stats are provided)
  - Mixed JANGHT profiles: ``JANGHT3.0``, ``JANGHT2.5``, ``JANGHT2.3``, ``JANGHT2.0``,
    ``JANGHT1.5`` or custom ``--target-bpw`` / ``--target-gib`` using the all-component
    multiple-choice knapsack (``routed gate/up -> JANGT H128``, ``routed down -> JANGH H32``
    or ultra-low ``JANGT``), keeping SSD PLE n-gram shards at ``q4/g32`` (excluded from
    whole-model ``bpw``) and protecting QSA attention, indexer, shared experts, GDN
    output projections, mHC norms, embeddings, ``lm_head``, and native MTP.

Usage:
  python -m jang_tools.qwen4_exp.allocate --model /path/to/Qwen4-35B-A3B \
      --profile JANGHT2.3 --out maps/
  python -m jang_tools.qwen4_exp.allocate --model /path/to/Qwen3.8-Flash-Next \
      --capture capture/ --hist ngram_hist.npz --profile 4M --out maps/
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..jangt.fractional import (
    GAUSSIAN_MSE,
    V1_COMPAT_RATES,
    SUPPORTED_RATES,
    jangt_bytes_exact,
)
from ..pipeline.joint_allocator import (
    AllocatableUnit,
    FormatOption,
    GIB,
    solve_joint_knapsack,
)

# Legacy defaults retained ONLY when --model/--config is omitted (Qwen3.8-Flash-Next)
N_LAYERS = 48
N_EXPERTS = 512
N_SHARDS = 128
EXPERT_PARAMS = 2560 * 1280 + 2560 * 640

PROFILES: dict[str, dict[str, Any]] = {
    "6M": dict(
        mode="affine",
        expert_base=(6, 64),
        expert_hot=(8, 64),
        expert_cold=(6, 64),
        table_bits=4,
        trunk_bits=8,
        embed_bits=8,
        vision_bits=6,
        promote_frac=0.10,
        demote_frac=0.0,
        budget_gib=None,
    ),
    "4M": dict(
        mode="affine",
        expert_base=(4, 64),
        expert_hot=(6, 64),
        expert_cold=(4, 64),
        table_bits=4,
        trunk_bits=8,
        embed_bits=8,
        vision_bits=6,
        promote_frac=0.0,  # Uniform q4/g64 routed experts hit fused Metal MoE kernels
        demote_frac=0.0,
        budget_gib=None,
    ),
    "2L": dict(
        mode="affine",
        expert_base=(2, 64),
        expert_hot=(4, 64),
        expert_cold=(2, 64),
        table_bits=3,
        trunk_bits=6,
        embed_bits=8,
        vision_bits=6,
        promote_frac=0.30,
        demote_frac=0.0,
        budget_gib=None,
    ),
    "1L": dict(
        mode="affine",
        expert_base=(2, 64),
        expert_hot=(2, 64),
        expert_cold=(2, 64),
        table_bits=2,
        trunk_bits=4,
        embed_bits=8,
        vision_bits=4,
        promote_frac=0.0,
        demote_frac=0.0,
        budget_gib=None,
    ),
    "JANGHT3.0": dict(mode="janght", target_bpw=3.0, table_bits=4, vision_bits=6, head_bits=8, embed_bits=8),
    "JANGHT2.5": dict(mode="janght", target_bpw=2.5, table_bits=4, vision_bits=6, head_bits=8, embed_bits=6),
    "JANGHT2.3": dict(mode="janght", target_bpw=2.3, table_bits=4, vision_bits=6, head_bits=8, embed_bits=6),
    "JANGHT2.0": dict(mode="janght", target_bpw=2.0, table_bits=4, vision_bits=6, head_bits=6, embed_bits=6),
    "JANGHT1.5": dict(mode="janght", target_bpw=1.5, table_bits=3, vision_bits=6, head_bits=6, embed_bits=6),
    "JANGH2": dict(mode="jangh", expert_bits=2, table_bits=4, vision_bits=6, head_bits=8, embed_bits=6),
}


def bytes_per_param(bits: int, gs: int) -> float:
    return bits / 8.0 + 4.0 / gs  # packed + bf16/fp16 scale & bias per group


def jangh_bytes_exact(E: int, N: int, K: int, bits: int) -> int:
    return E * N * ((K * bits) // 8 + 2)


def read_qwen4_dims(config_or_dir: Optional[str | Path | dict]) -> dict[str, Any]:
    """Extract Qwen4 MoE / Qwen4-Exp dimensions from ``config.json`` with safe defaults."""
    if config_or_dir is None:
        return {
            "model_type": "qwen4_exp",
            "num_layers": N_LAYERS,
            "num_experts": N_EXPERTS,
            "hidden_size": 2560,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "vocab_size": 248320,
            "num_shards": N_SHARDS,
            "ple_embed_dim": 160,
            "ple_total_rows": 320_001_536,
            "has_vision": True,
            "has_mtp": True,
            "has_ple": True,
        }
    if isinstance(config_or_dir, (str, Path)):
        p = Path(config_or_dir).expanduser()
        cfg = json.loads((p / "config.json" if p.is_dir() else p).read_text())
    else:
        cfg = dict(config_or_dir)
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc.get("num_hidden_layers", N_LAYERS))
    n_experts = int(tc.get("num_experts", tc.get("num_local_experts", N_EXPERTS)))
    hidden = int(tc.get("hidden_size", 2560))
    moe_inter = int(tc.get("moe_intermediate_size", 640))
    shared_inter = int(tc.get("shared_expert_intermediate_size", moe_inter))
    vocab = int(tc.get("vocab_size", 248320))
    n_shards = int(tc.get("split_ngram_parts", N_SHARDS))
    ple_ids = tc.get("ple_layer_ids")
    has_ple = bool(ple_ids)
    ngram_base = int(tc.get("ngram_vocab_size_base", 20_000_000))
    ngram_size = int(tc.get("ngram_size", 3))
    heads_per_ngram = int(tc.get("heads_per_ngram", 8))
    ple_dim = int(tc.get("ple_embed_dim", 160 if hidden == 2560 else 128))
    if ple_dim > 512:
        # Some configs store projected ple_embed_dim == hidden_size while per-head table dim is smaller
        ple_dim = 160 if hidden >= 2560 else 128
    # Approximate n-gram row count if exact table metadata isn't provided
    n_grams = max(1, ngram_size - 1)
    ple_rows = int(tc.get("ple_total_rows", ngram_base * heads_per_ngram * n_grams)) if has_ple else 0
    return {
        "model_type": cfg.get("model_type", tc.get("model_type", "qwen4_moe")),
        "num_layers": n_layers,
        "num_experts": n_experts,
        "hidden_size": hidden,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "vocab_size": vocab,
        "num_shards": n_shards if has_ple else 0,
        "ple_embed_dim": ple_dim,
        "ple_total_rows": ple_rows,
        "has_vision": "vision_config" in cfg,
        "has_mtp": int(tc.get("num_nextn_predict_layers", tc.get("mtp_num_hidden_layers", 1)) or 0) > 0,
        "has_ple": has_ple,
    }


def load_scores(capture_dir: Path, hist_path: Optional[Path], dims: dict[str, Any]):
    """Load per-(layer, expert) calibration scores and optional n-gram shard heat."""
    import mlx.core as mx

    n_layers = dims["num_layers"]
    n_experts = dims["num_experts"]
    n_shards = dims["num_shards"]
    diag = mx.load(str(capture_dir / "diag.safetensors"))
    scores = np.zeros((n_layers, n_experts), dtype=np.float64)
    for l in range(n_layers):
        for prefix in (f"language_model.layers.{l}.mlp.switch_mlp", f"model.layers.{l}.mlp.switch_mlp"):
            gk = f"{prefix}.gate_proj.expert_diag"
            dk = f"{prefix}.down_proj.expert_diag"
            rk = f"{prefix}.gate_proj.expert_rows"
            if gk in diag and dk in diag:
                gate_d = np.asarray(diag[gk], dtype=np.float64)
                down_d = np.asarray(diag[dk], dtype=np.float64)
                rows = np.asarray(diag[rk], dtype=np.float64) if rk in diag else np.ones(n_experts)
                freq = rows / max(rows.sum(), 1.0)
                scores[l] = freq * (gate_d.sum(-1) + down_d.sum(-1))
                break

    if hist_path is not None and hist_path.exists() and n_shards > 0:
        hist = np.load(hist_path)["counts"]
        per = -(-hist.shape[0] // n_shards)
        shard_heat = np.array(
            [hist[i * per : (i + 1) * per].sum() for i in range(n_shards)],
            dtype=np.float64,
        )
    else:
        shard_heat = np.ones((max(n_shards, 1),), dtype=np.float64)
    return scores, shard_heat, diag


def _layer_sensitivity_prior(layer_idx: int, n_layers: int) -> float:
    """Empirical U-shaped depth sensitivity prior (boundary layers + final layers carry higher KL)."""
    if n_layers <= 1:
        return 1.0
    pos = layer_idx / float(n_layers - 1)
    # Early layers (0..3) and final layers (L-4..L-1) are ~2-3x more sensitive than middle layers
    edge = 1.6 * math.exp(-layer_idx / 2.5) + 1.3 * math.exp(-(n_layers - 1 - layer_idx) / 3.0)
    return 0.7 + edge + 0.15 * pos


def plan_qwen4_janght(
    dims: dict[str, Any],
    *,
    target_bpw: Optional[float] = None,
    target_resident_gib: Optional[float] = None,
    layer_scores: Optional[np.ndarray] = None,
    allow_v2_fractional: bool = False,
    table_bits: int = 4,
    vision_bits: int = 6,
    head_bits: int = 8,
    embed_bits: int = 6,
    force_jangh_only: bool = False,
) -> dict[str, Any]:
    """Solve an exact mixed JANGHT / JANGH allocation for any Qwen4 MoE / Qwen4-Exp model.

    Computes exact whole-model resident bytes (excluding SSD PLE & drafters per
    JANGHT naming rules) and assigns each layer's routed ``gate_up`` (JANGT H128) and
    routed ``down`` (JANGH H32 or ultra-low JANGT) + trunk + embed/head via
    ``solve_joint_knapsack``.
    """
    L = dims["num_layers"]
    E = dims["num_experts"]
    H = dims["hidden_size"]
    I = dims["moe_intermediate_size"]
    SI = dims["shared_expert_intermediate_size"]
    V = dims["vocab_size"]

    # Resident BF16 parameter count (excluding SSD PLE and drafter)
    routed_gu_params_per_layer = 2 * E * I * H
    routed_dn_params_per_layer = E * H * I
    routed_params_total = L * (routed_gu_params_per_layer + routed_dn_params_per_layer)
    shared_params_total = L * 3 * SI * H
    # GDN + QSA attention + indexer + mHC approx resident non-MLP trunk params
    trunk_params_per_layer = int(5.2 * H * H)
    trunk_params_total = L * trunk_params_per_layer
    embed_params = V * H
    head_params = V * H
    vision_params = 440_000_000 if dims["has_vision"] else 0
    resident_bf16_params = (
        routed_params_total + shared_params_total + trunk_params_total + embed_params + head_params + vision_params
    )

    if target_resident_gib is not None:
        budget_bytes = int(target_resident_gib * GIB)
    else:
        bpw = float(target_bpw if target_bpw is not None else 2.3)
        budget_bytes = int(resident_bf16_params * bpw / 8.0)

    rates = SUPPORTED_RATES if allow_v2_fractional else V1_COMPAT_RATES
    gu_can_jangt = (H % 128 == 0) and not force_jangh_only
    dn_can_jangt = (I % 128 == 0) and not force_jangh_only

    # Empirical NMSE multipliers grounded in MPS crossover measurements
    jangh_nmse = {2: 0.0326, 3: 0.0092, 4: 0.00256, 6: 0.00027}
    affine_nmse = {3: 0.0102, 4: 0.00219, 6: 0.000124, 8: 0.000008}

    units: list[AllocatableUnit] = []
    for l in range(L):
        if layer_scores is not None and l < len(layer_scores):
            s_base = float(layer_scores[l])
        else:
            s_base = _layer_sensitivity_prior(l, L)

        # 1. Routed gate + up (two matrices of shape [E, I, H])
        gu_opts: list[FormatOption] = []
        if gu_can_jangt:
            for r in rates:
                if r > 3.5:
                    continue
                nb = 2 * jangt_bytes_exact(E, I, H, r, n_out=0, ragged=False)
                # Overlapping lookahead JANGT achieves ~0.32x raw Gaussian MSE under correlated Hessian
                nmse = GAUSSIAN_MSE[r] * 0.32
                tag = f"jt{int(r)}" if float(r).is_integer() else f"jt{r:g}"
                gu_opts.append(FormatOption(tag, nb, s_base * nmse * 2.0, nb * 8.0 / routed_gu_params_per_layer, "jangt"))
        for b in (2, 3, 4):
            nb = 2 * jangh_bytes_exact(E, I, H, b)
            gu_opts.append(FormatOption(f"jh{b}", nb, s_base * jangh_nmse[b] * 2.0, nb * 8.0 / routed_gu_params_per_layer, "jangh"))
        gu_opts.append(FormatOption(
            "aff4_g64", int(routed_gu_params_per_layer * bytes_per_param(4, 64)),
            s_base * affine_nmse[4] * 2.0, 4.5, "affine",
        ))
        units.append(AllocatableUnit(f"L{l:02d}:routed_gu", "routed_gu", gu_opts))

        # 2. Routed down (shape [E, H, I]; H32 JANGH excels here, plus optional ultra-low JANGT)
        dn_opts: list[FormatOption] = []
        for b in (2, 3, 4):
            nb = jangh_bytes_exact(E, H, I, b)
            # Down projections have slightly lower H-NMSE ratio under H32 due to high-energy outliers
            dn_opts.append(FormatOption(f"jh{b}", nb, s_base * 1.15 * jangh_nmse[b] * 0.90, nb * 8.0 / routed_dn_params_per_layer, "jangh"))
        if dn_can_jangt:
            for r in rates:
                if r > 2.5:
                    continue
                nb = jangt_bytes_exact(E, H, I, r, n_out=0, ragged=False)
                # Without outlier columns, small-K down_proj has ~1.12x penalty vs gate_up
                nmse = GAUSSIAN_MSE[r] * 0.36
                tag = f"jt{int(r)}" if float(r).is_integer() else f"jt{r:g}"
                dn_opts.append(FormatOption(tag, nb, s_base * 1.15 * nmse, nb * 8.0 / routed_dn_params_per_layer, "jangt"))
        dn_opts.append(FormatOption(
            "aff4_g64", int(routed_dn_params_per_layer * bytes_per_param(4, 64)),
            s_base * 1.15 * affine_nmse[4], 4.5, "affine",
        ))
        units.append(AllocatableUnit(f"L{l:02d}:routed_dn", "routed_dn", dn_opts))

        # 3. Trunk (QSA + GDN + shared expert + mHC): choose between q6 and q8
        tr_params = trunk_params_per_layer + 3 * SI * H
        tr_opts = [
            FormatOption("aff6_g64", int(tr_params * bytes_per_param(6, 64)), s_base * 4.0 * affine_nmse[6], 6.5, "affine"),
            FormatOption("aff8_g64", int(tr_params * bytes_per_param(8, 64)), s_base * 4.0 * affine_nmse[8], 8.5, "affine"),
        ]
        units.append(AllocatableUnit(f"L{l:02d}:trunk", "attn_o", tr_opts, min_bits_override=6.0))

    # Global components: embed_tokens, lm_head, visual
    units.append(AllocatableUnit(
        "embed_tokens",
        "embed",
        [
            FormatOption("aff6_g64", int(embed_params * bytes_per_param(6, 64)), 6.0 * affine_nmse[6], 6.5, "affine"),
            FormatOption("aff8_g64", int(embed_params * bytes_per_param(8, 64)), 6.0 * affine_nmse[8], 8.5, "affine"),
        ],
        min_bits_override=float(embed_bits),
    ))
    units.append(AllocatableUnit(
        "lm_head",
        "lm_head",
        [
            FormatOption("aff6_g64", int(head_params * bytes_per_param(6, 64)), 14.0 * affine_nmse[6], 6.5, "affine"),
            FormatOption("aff8_g64", int(head_params * bytes_per_param(8, 64)), 14.0 * affine_nmse[8], 8.5, "affine"),
        ],
        min_bits_override=float(head_bits),
    ))
    if vision_params > 0:
        units.append(AllocatableUnit(
            "visual",
            "vision",
            [
                FormatOption(f"aff{vision_bits}_g64", int(vision_params * bytes_per_param(vision_bits, 64)), 2.0 * affine_nmse.get(vision_bits, 0.0002), vision_bits + 0.5, "affine"),
                FormatOption("aff8_g64", int(vision_params * bytes_per_param(8, 64)), 2.0 * affine_nmse[8], 8.5, "affine"),
            ],
            min_bits_override=float(vision_bits),
        ))

    # Ensure budget >= minimum feasible
    min_feasible = sum(min(o.nbytes for o in u.eligible_options()) for u in units)
    effective_budget = max(budget_bytes, min_feasible)
    alloc = solve_joint_knapsack(units, effective_budget, polish_swaps=True)

    # Emit converter-compatible bit_map (supports affine, JANGH, and JANGT specs!)
    bit_map: dict[str, Any] = {"default": {"bits": 8, "group_size": 64}}
    for l in range(L):
        gu_opt = alloc.choices[f"L{l:02d}:routed_gu"]
        dn_opt = alloc.choices[f"L{l:02d}:routed_dn"]
        tr_opt = alloc.choices[f"L{l:02d}:trunk"]
        tr_bits = 8 if "8" in tr_opt.name else 6

        bit_map[f"language_model.layers.{l}.mlp.switch_mlp.gate_proj"] = _opt_to_spec(gu_opt)
        bit_map[f"language_model.layers.{l}.mlp.switch_mlp.up_proj"] = _opt_to_spec(gu_opt)
        bit_map[f"language_model.layers.{l}.mlp.switch_mlp.down_proj"] = _opt_to_spec(dn_opt)
        bit_map[f"language_model.layers.{l}.self_attn"] = {"bits": 8, "group_size": 64}
        bit_map[f"language_model.layers.{l}.linear_attn"] = {"bits": tr_bits, "group_size": 64}
        bit_map[f"language_model.layers.{l}.linear_attn.out_proj"] = {"bits": max(6, tr_bits), "group_size": 64}
        bit_map[f"language_model.layers.{l}.mlp.shared_expert"] = {"bits": max(6, tr_bits), "group_size": 64}

    bit_map["language_model.layers.*.mlp.gate.weight"] = "fp16"
    bit_map["language_model.layers.*.ple.key_proj"] = {"bits": 8, "group_size": 64}
    bit_map["language_model.layers.*.ple.value_proj"] = {"bits": 8, "group_size": 64}
    bit_map["language_model.embed_tokens"] = _opt_to_spec(alloc.choices["embed_tokens"])
    bit_map["lm_head"] = _opt_to_spec(alloc.choices["lm_head"])
    if "visual" in alloc.choices:
        bit_map["visual"] = _opt_to_spec(alloc.choices["visual"])
    if dims["has_ple"]:
        bit_map["language_model.layers.*.ple.ngram_embedding.shards.*.weight"] = {
            "bits": int(table_bits),
            "group_size": 32,
        }
    if dims["has_mtp"]:
        bit_map["mtp."] = {"bits": 6, "group_size": 64}

    ple_bytes = int(dims["ple_total_rows"] * dims["ple_embed_dim"] * bytes_per_param(table_bits, 32)) if dims["has_ple"] else 0
    whole_bpw = alloc.total_bytes * 8.0 / max(resident_bf16_params, 1)
    tag_bpw = f"{whole_bpw:.1f}"
    tag_prefix = "JANGH" if force_jangh_only else "JANGHT"

    return {
        "mode": "jangh" if force_jangh_only else "janght",
        "canonical_tag": f"{tag_prefix}{tag_bpw}",
        "whole_model_bpw": round(whole_bpw, 4),
        "resident_bytes": alloc.total_bytes,
        "resident_gib": round(alloc.total_bytes / GIB, 3),
        "ple_bytes": ple_bytes,
        "ple_gib": round(ple_bytes / GIB, 3),
        "total_disk_gib": round((alloc.total_bytes + ple_bytes) / GIB, 3),
        "resident_bf16_params": resident_bf16_params,
        "predicted_kl_proxy": round(alloc.predicted_kl, 6),
        "histogram": alloc.histogram,
        "dims": dims,
        "bit_map": bit_map,
    }


def _opt_to_spec(opt: FormatOption) -> dict[str, Any]:
    if opt.family == "jangt":
        k = float(opt.name.replace("jt", "").split("_")[0])
        k_val: int | float = int(k) if k.is_integer() else k
        return {"mode": "jangt", "kbits": k_val, "max_outliers": 0}
    if opt.family == "jangh":
        b = int(opt.name.replace("jh", ""))
        return {"mode": "jangtq2", "bits": b, "rotation": "hadamard32"}
    # affine e.g. aff6_g64
    parts = opt.name.replace("aff", "").split("_g")
    return {"bits": int(parts[0]), "group_size": int(parts[1]) if len(parts) > 1 else 64}


def build_affine_plan(
    dims: dict[str, Any],
    profile: str,
    *,
    capture_dir: Optional[Path] = None,
    hist_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Build a classic JANG affine plan (6M/4M/2L/1L) dynamically sized to ``dims``."""
    prof = PROFILES[profile]
    L, E, n_shards = dims["num_layers"], dims["num_experts"], dims["num_shards"]
    H, I = dims["hidden_size"], dims["moe_intermediate_size"]

    if capture_dir is not None and capture_dir.exists():
        scores, shard_heat, _ = load_scores(capture_dir, hist_path, dims)
    else:
        scores = np.array(
            [[_layer_sensitivity_prior(l, L) for _ in range(E)] for l in range(L)],
            dtype=np.float64,
        )
        shard_heat = np.ones((max(n_shards, 1),), dtype=np.float64)

    flat = scores.ravel()
    order = np.argsort(-flat)
    n_units = flat.shape[0]
    n_hot = int(prof["promote_frac"] * n_units)
    n_cold = int(prof["demote_frac"] * n_units)

    spec_of = np.full(n_units, 1, dtype=np.int8)
    if n_hot:
        spec_of[order[:n_hot]] = 2
    if n_cold:
        spec_of[order[-n_cold:]] = 0

    bit_map: dict[str, Any] = {"default": {"bits": prof["trunk_bits"], "group_size": 64}}
    eb, eg = prof["expert_base"]
    for l in range(L):
        bit_map[f"language_model.layers.{l}.mlp.switch_mlp"] = {"bits": eb, "group_size": eg}
    tiers: dict[str, list[list[int]]] = {"hot": [], "cold": []}
    for u in range(n_units):
        l_idx, e_idx = divmod(u, E)
        if spec_of[u] == 2:
            tiers["hot"].append([int(l_idx), int(e_idx)])
        elif spec_of[u] == 0:
            tiers["cold"].append([int(l_idx), int(e_idx)])

    if dims["has_ple"] and n_shards > 0:
        hot_shards = set(np.argsort(-shard_heat)[: max(1, n_shards // 4)].tolist())
        for s in range(n_shards):
            bits = prof["table_bits"] + (1 if s in hot_shards and prof["table_bits"] < 4 else 0)
            bit_map[f"language_model.layers.*.ple.ngram_embedding.shards.{s}.weight"] = {
                "bits": int(bits),
                "group_size": 32,
            }

    bit_map["language_model.embed_tokens"] = {"bits": prof["embed_bits"], "group_size": 64}
    bit_map["lm_head"] = {"bits": 8, "group_size": 64}
    if dims["has_vision"]:
        bit_map["visual"] = {"bits": prof["vision_bits"], "group_size": 64}
    bit_map["language_model.layers.*.mlp.gate.weight"] = {"bits": 8, "group_size": 64}
    bit_map["language_model.layers.*.self_attn"] = {"bits": 8, "group_size": 64}
    bit_map["language_model.layers.*.mlp.shared_expert."] = {"bits": 8, "group_size": 64}
    bit_map["language_model.layers.*.linear_attn"] = {"bits": prof["trunk_bits"], "group_size": 64}
    bit_map["language_model.layers.*.ple.key_proj"] = {"bits": 8, "group_size": 64}
    bit_map["language_model.layers.*.ple.value_proj"] = {"bits": 8, "group_size": 64}
    if dims["has_mtp"]:
        bit_map["mtp."] = {"bits": max(4, eb), "group_size": 64}

    expert_params = 3 * H * I
    res_bytes = (
        L * E * expert_params * bytes_per_param(eb, eg)
        + 2 * dims["vocab_size"] * H * bytes_per_param(prof["embed_bits"], 64)
        + L * 5.2 * H * H * bytes_per_param(prof["trunk_bits"], 64)
        + (440_000_000 * bytes_per_param(prof["vision_bits"], 64) if dims["has_vision"] else 0)
    )
    ple_bytes = (
        dims["ple_total_rows"] * dims["ple_embed_dim"] * bytes_per_param(prof["table_bits"], 32)
        if dims["has_ple"]
        else 0
    )
    return {
        "mode": "affine",
        "profile": profile,
        "bit_map": bit_map,
        "tiers": tiers,
        "resident_gib": round(res_bytes / GIB, 2),
        "ple_gib": round(ple_bytes / GIB, 2),
        "total_disk_gib": round((res_bytes + ple_bytes) / GIB, 2),
        "dims": dims,
    }


def main():
    ap = argparse.ArgumentParser(description="Allocate JANG / JANGH / JANGHT bit-maps for Qwen4 MoE & Qwen4-Exp")
    ap.add_argument("--model", default=None, help="Path to source Qwen4 model directory (reads config.json)")
    ap.add_argument("--capture", default=None, help="Optional calibration capture directory (diag.safetensors)")
    ap.add_argument("--hist", default=None, help="Optional n-gram histogram .npz")
    ap.add_argument("--profile", default="JANGHT2.3", choices=list(PROFILES))
    ap.add_argument("--target-bpw", type=float, default=None, help="Override target whole-model resident bpw for JANGHT")
    ap.add_argument("--target-gib", type=float, default=None, help="Override target resident GiB for JANGHT (excludes PLE)")
    ap.add_argument("--v2-fractional", action="store_true", help="Enable 0.25-bpw fractional v2 JANGT rates")
    ap.add_argument("--out", required=True, help="Output directory for bit-map JSON")
    args = ap.parse_args()

    dims = read_qwen4_dims(args.model)
    prof = PROFILES[args.profile]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if prof["mode"] in ("janght", "jangh") or args.target_bpw is not None or args.target_gib is not None:
        layer_scores = None
        if args.capture:
            sc, _, _ = load_scores(Path(args.capture), Path(args.hist) if args.hist else None, dims)
            layer_scores = sc.sum(axis=-1)
            layer_scores = layer_scores / max(float(np.mean(layer_scores)), 1e-12)
        plan = plan_qwen4_janght(
            dims,
            target_bpw=args.target_bpw if args.target_bpw is not None else prof.get("target_bpw", 2.3),
            target_resident_gib=args.target_gib,
            layer_scores=layer_scores,
            allow_v2_fractional=args.v2_fractional,
            table_bits=prof.get("table_bits", 4),
            vision_bits=prof.get("vision_bits", 6),
            head_bits=prof.get("head_bits", 8),
            embed_bits=prof.get("embed_bits", 6),
            force_jangh_only=(prof["mode"] == "jangh"),
        )
        slug = args.profile.lower().replace(".", "p")
        (out / f"{slug}.json").write_text(json.dumps(plan["bit_map"], indent=1))
        (out / f"{slug}_plan.json").write_text(json.dumps({k: v for k, v in plan.items() if k != "bit_map"}, indent=1))
        print(
            f"profile {args.profile} -> {plan['canonical_tag']} "
            f"(whole_bpw={plan['whole_model_bpw']:.3f}, resident={plan['resident_gib']:.2f} GiB, "
            f"PLE={plan['ple_gib']:.2f} GiB, disk={plan['total_disk_gib']:.2f} GiB)"
        )
        print(f"  histogram: {plan['histogram']}")
        print(f"wrote maps -> {out}")
        return

    res = build_affine_plan(
        dims,
        args.profile,
        capture_dir=Path(args.capture) if args.capture else None,
        hist_path=Path(args.hist) if args.hist else None,
    )
    (out / f"jang_{args.profile.lower()}.json").write_text(json.dumps(res["bit_map"], indent=1))
    (out / f"jang_{args.profile.lower()}_tiers.json").write_text(
        json.dumps(
            {
                "expert_tiers": res["tiers"],
                "resident_gib": res["resident_gib"],
                "ple_gib": res["ple_gib"],
                "estimated_gib": res["total_disk_gib"],
                "hot_spec": prof["expert_hot"],
                "cold_spec": prof["expert_cold"],
            },
            indent=1,
        )
    )
    print(
        f"profile {args.profile}: resident={res['resident_gib']:.2f} GiB, "
        f"PLE={res['ple_gib']:.2f} GiB, total={res['total_disk_gib']:.2f} GiB"
    )
    print(f"wrote maps -> {out}")


if __name__ == "__main__":
    main()
