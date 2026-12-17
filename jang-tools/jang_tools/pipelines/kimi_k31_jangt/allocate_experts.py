#!/usr/bin/env python3
"""Global non-uniform per-expert JANGT bitrate allocator (ALL 896 experts intact, ZERO REAP).

Reads per-layer routing saliency stats from calibrate_kimi_maca.py (92 layers x 896 experts = 82,432 experts)
and solves the exact marginal-distortion-per-byte greedy knapsack across JANGT tiers K in {0.75, 1.00, 1.25, 1.50, 2.00}.

DSpark / DFlash2 MTP-aware protection (verified from real HF drafter configs):
  - Inferact/Kimi-K3.1-Pro-DSpark       taps layers [76, 80, 84, 88, 92]
  - LithosAI/Kimi-K3.1-Pro-DSpark       taps layers [7, 23, 67, 83, 91]
  - RadixArk/Kimi-K3.1-Dflash2-Preview  taps layers [7, 23, 51, 67, 83, 91]
  Union of tapped target layers = {7, 23, 51, 67, 76, 80, 83, 84, 88, 91, 92} receive --dspark-boost (1.35x)
  saliency weighting so their hidden states stay laser-aligned with pretrained DSpark / DFlash2 drafters!
  Protected backbone includes untouched BF16 lm_head + embed_tokens (64.1 GB) for zero-drift drafter aliasing,
  and 4x DGX Spark KV headroom reserves --drafter-reserve-gib (4.5 GiB/Spark) for drafter weights + draft KV + KDA RecoverSSM.

Stage-1 REAL B300 measured distortion curve on Kimi K3.1 Pro 3584x3072 experts:
  K=0.75 -> rel_H^2 = 0.3817 (4.18 dB)
  K=1.00 -> rel_H^2 = 0.2747 (5.61 dB)
  K=1.25 -> rel_H^2 = 0.1990 (7.01 dB)
  K=1.50 -> rel_H^2 = 0.1434 (8.43 dB)
  K=2.00 -> rel_H^2 = 0.0767 (11.15 dB)
"""
from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter
from pathlib import Path

import numpy as np

PARAMS_PER_EXPERT = 3 * 3584 * 3072
NUM_MOE_LAYERS = 92
NUM_EXPERTS = 896

# Union of target layer indices (0-indexed model.layers.L) tapped by Inferact DSpark, LithosAI DSpark, and RadixArk DFlash2
DSPARK_DFLASH2_TAPPED_LAYERS: tuple[int, ...] = (7, 23, 51, 67, 76, 80, 83, 84, 88, 91, 92)

TIERS = [
    (0.75, 0.7785, 0.6178**2),   # 4.18 dB (exact 3,214,336 B/expert incl. guard word + scale + inv_dpre)
    (1.00, 1.0285, 0.5241**2),   # 5.61 dB (exact 4,246,528 B/expert)
    (1.25, 1.2785, 0.4461**2),   # 7.01 dB (exact 5,278,720 B/expert)
    (1.50, 1.5285, 0.3787**2),   # 8.43 dB (exact 6,310,912 B/expert)
    (2.00, 2.0285, 0.2769**2),   # 11.15 dB (exact 8,375,296 B/expert)
]


def expert_bytes(eff_bpw: float) -> float:
    return PARAMS_PER_EXPERT * eff_bpw / 8.0


def allocate_global(
    saliency: np.ndarray,             # shape (92, 896) for MoE layers L=1..92
    target_total_gb: float = 405.0,
    backbone_gb: float = 60.5,        # Exact measured from real v14b shards: 11.36 BF16 + 39.49 Q8 + 9.55 Q6 + 0.10 hdrs
    min_tier_idx: int = 0,            # 0 => K=0.75 floor (NO pruning / zero REAP!)
    dspark_boost: float = 1.35,       # Protection weight for DSpark / DFlash2 tapped layers
    drafter_reserve_gib: float = 4.5, # Per-Spark reserve for DSpark/DFlash2 weights + sliding draft KV + KDA RecoverSSM
    layer_boost: np.ndarray | None = None,
    normalize_layers: bool = True,    # Exact KimiRoutedOutputTransform invariance: routed_expert_norm divides out per-layer ||y_lat||!
) -> tuple[np.ndarray, dict]:
    """Greedy marginal-gain-per-byte knapsack assigning every (L, e) to a JANGT K tier."""
    assert saliency.shape == (NUM_MOE_LAYERS, NUM_EXPERTS)
    S = np.maximum(saliency.astype(np.float64), 1e-12)
    if normalize_layers:
        # Kimi K3.1 Pro applies RMSNorm (`routed_expert_norm`) AFTER the routed expert sum, so raw ||out_e||_2
        # growth across depth (23x from L1 to L92) cancels out; true relative perturbation is S[L,e] / mean_e(S[L,e]).
        S = S / np.maximum(S.mean(axis=1, keepdims=True), 1e-12)
    if layer_boost is not None:
        lb = layer_boost.astype(np.float64)
    else:
        lb = np.ones(NUM_MOE_LAYERS, dtype=np.float64)
        # Early/late boundary protection (L1..L6 and L84..L92)
        lb[:6] = 1.25
        lb[-9:] = 1.25
        # Protect all DSpark + DFlash2 tapped target layers (MoE index li = L - 1)
        if dspark_boost > 1.0:
            for L in DSPARK_DFLASH2_TAPPED_LAYERS:
                li = L - 1
                if 0 <= li < NUM_MOE_LAYERS:
                    lb[li] = max(lb[li], dspark_boost)
    S = S * lb[:, None]

    budget_bytes = (target_total_gb - backbone_gb) * 1e9
    tier_idx = np.full((NUM_MOE_LAYERS, NUM_EXPERTS), min_tier_idx, dtype=np.int32)
    cur_bytes = float(NUM_MOE_LAYERS * NUM_EXPERTS) * expert_bytes(TIERS[min_tier_idx][1])
    if cur_bytes > budget_bytes:
        raise ValueError(
            f"Floor tier K={TIERS[min_tier_idx][0]} requires {cur_bytes/1e9:.1f} GB > expert budget {budget_bytes/1e9:.1f} GB"
        )

    heap: list[tuple[float, int, int, int]] = []
    for L in range(NUM_MOE_LAYERS):
        for e in range(NUM_EXPERTS):
            t = min_tier_idx
            if t + 1 < len(TIERS):
                d_mse = TIERS[t][2] - TIERS[t + 1][2]
                d_bytes = expert_bytes(TIERS[t + 1][1]) - expert_bytes(TIERS[t][1])
                gain = S[L, e] * d_mse / d_bytes
                heap.append((-gain, L, e, t))
    heapq.heapify(heap)

    while heap:
        neg_gain, L, e, t = heapq.heappop(heap)
        if tier_idx[L, e] != t:
            continue
        nxt = t + 1
        d_bytes = expert_bytes(TIERS[nxt][1]) - expert_bytes(TIERS[t][1])
        if cur_bytes + d_bytes > budget_bytes:
            continue
        tier_idx[L, e] = nxt
        cur_bytes += d_bytes
        if nxt + 1 < len(TIERS):
            d_mse2 = TIERS[nxt][2] - TIERS[nxt + 1][2]
            d_bytes2 = expert_bytes(TIERS[nxt + 1][1]) - expert_bytes(TIERS[nxt][1])
            gain2 = S[L, e] * d_mse2 / d_bytes2
            heapq.heappush(heap, (-gain2, L, e, nxt))

    k_map = np.array([t[0] for t in TIERS], dtype=np.float32)
    bpw_map = np.array([t[1] for t in TIERS], dtype=np.float64)
    mse_map = np.array([t[2] for t in TIERS], dtype=np.float64)
    k_grid = k_map[tier_idx]

    counts = Counter(float(k) for k in k_grid.reshape(-1))
    total_exp = NUM_MOE_LAYERS * NUM_EXPERTS
    avg_bpw = float(bpw_map[tier_idx].mean())
    tapped_idx = [L - 1 for L in DSPARK_DFLASH2_TAPPED_LAYERS if 0 <= L - 1 < NUM_MOE_LAYERS]
    tapped_bpw = float(bpw_map[tier_idx[tapped_idx]].mean())
    weighted_mse = float(np.sum(S * mse_map[tier_idx]) / np.sum(S))
    weighted_snr_db = float(-10.0 * np.log10(max(weighted_mse, 1e-12)))

    # 4x DGX Spark FP8 KV headroom (real usable RAM 121 GiB/Spark - 10 GiB OS/CUDA/NCCL - drafter_reserve_gib)
    # Verified FP8-e4m3 KV = 19.92 KiB / token / TP rank (ornn4-kimi-worker.md)
    total_gb = backbone_gb + cur_bytes / 1e9
    per_spark_gb = total_gb / 4.0
    per_spark_gib = (total_gb * 1e9 / (1024**3)) / 4.0
    free_kv_gib = 121.0 - 10.0 - drafter_reserve_gib - per_spark_gib
    max_fp8_ctx_k = max(0.0, free_kv_gib * (1024**3) / (19.92 * 1024) / 1024)

    summary = {
        "target_total_gb": target_total_gb,
        "backbone_gb": backbone_gb,
        "experts_gb": round(cur_bytes / 1e9, 2),
        "actual_total_gb": round(total_gb, 2),
        "per_spark_gb": round(per_spark_gb, 2),
        "per_spark_gib": round(per_spark_gib, 2),
        "drafter_reserve_gib_per_spark": drafter_reserve_gib,
        "free_kv_gib_per_spark": round(free_kv_gib, 2),
        "est_4x_spark_fp8_kv_ctx_k_with_dspark": round(max_fp8_ctx_k, 1),
        "avg_expert_bpw": round(avg_bpw, 4),
        "dspark_tapped_layers_avg_bpw": round(tapped_bpw, 4),
        "dspark_tapped_layers": list(DSPARK_DFLASH2_TAPPED_LAYERS),
        "saliency_weighted_snr_db": round(weighted_snr_db, 3),
        "tier_distribution_pct": {f"K={k:.2f}": round(100.0 * counts.get(k, 0) / total_exp, 2) for k, _, _ in TIERS},
        "tier_counts": {f"K={k:.2f}": int(counts.get(k, 0)) for k, _, _ in TIERS},
    }
    return k_grid, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saliency", type=Path, default=None, help="Path to saliency.npy shape (92, 896) from calibrate_kimi_maca.py")
    ap.add_argument("--simulate", action="store_true", help="Simulate realistic Pareto MoE routing skew to preview allocation")
    ap.add_argument("--target-gb", type=float, default=405.0, help="Total model GB (405 -> ~840K FP8 ctx w/ DSpark; 418 -> ~670K)")
    ap.add_argument("--backbone-gb", type=float, default=60.5, help="Exact measured BF16+Q8+Q6 backbone GB (incl. BF16 lm_head + embed_tokens)")
    ap.add_argument("--min-k", type=float, default=0.75, help="Floor K tier (default 0.75; zero REAP)")
    ap.add_argument("--dspark-boost", type=float, default=1.35, help="Saliency boost for DSpark/DFlash2 tapped layers")
    ap.add_argument("--drafter-reserve-gib", type=float, default=4.5, help="Per-Spark GiB reserved for DSpark/DFlash2 + RecoverSSM")
    ap.add_argument("--out", type=Path, default=Path("expert_allocation_plan.json"))
    args = ap.parse_args()

    k_vals = [t[0] for t in TIERS]
    assert args.min_k in k_vals, f"--min-k must be one of {k_vals}"
    min_idx = k_vals.index(args.min_k)

    if args.simulate:
        rng = np.random.default_rng(42)
        S = np.exp(rng.normal(0.0, 1.15, size=(NUM_MOE_LAYERS, NUM_EXPERTS)))
    else:
        assert args.saliency is not None and args.saliency.exists(), "Pass --saliency <file.npy> or --simulate"
        S = np.load(args.saliency)

    k_grid, summary = allocate_global(
        S,
        target_total_gb=args.target_gb,
        backbone_gb=args.backbone_gb,
        min_tier_idx=min_idx,
        dspark_boost=args.dspark_boost,
        drafter_reserve_gib=args.drafter_reserve_gib,
    )
    print(json.dumps(summary, indent=2))

    plan = {
        "summary": summary,
        "layers": {str(L + 1): [float(x) for x in k_grid[L]] for L in range(NUM_MOE_LAYERS)},
    }
    args.out.write_text(json.dumps(plan), encoding="utf-8")
    print(f"Wrote allocation plan for all {NUM_MOE_LAYERS*NUM_EXPERTS:,} experts -> {args.out}")


if __name__ == "__main__":
    main()
