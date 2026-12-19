"""Per-unit bit allocation for the 48 GB JANGHT build (INTERNAL, 2026-10-16).

Units: (layer, gu) = gate+up of the layer's 512 routed experts (shared Hessian, one width) and (layer, dn) = down.
Widths: K in {1.5, 2, 2.5} trellis bits/weight. Cost of a unit at width K = routing-mass- and output-energy-weighted
relative Hessian error of that projection group, i.e. the layer-relative NMSE of the MoE output caused by that unit:
    cost(L, g, K) = sum_e m_e * en_e * rel_e(K) / sum_e m_e * en_e      (m_e = wsum_e share, en_e = tr(W_e H_e W_e^T))
estimated on the sampled experts of lowbit_measure.py. Layers are weighted equally (c_L = 1: no sensitivity pass exists
for this model; the end-to-end frozen-routing score after the encode is the check). Greedy: start at the lowest width,
repeatedly upgrade the unit with the best (cost drop / byte) until the expert byte budget is spent.
Bytes (fixed 2026-10-16 after the v2 bundle came out 1.08 GiB over plan): the PACKED size, i.e. rows x words_per_row(kin,
L=12, K) x 4 (each row is padded to whole u32 words plus one tail word: +3.4 % at K=1.5 vs params*K/8), plus the measured
K-independent overhead: per-row fp32 scales 0.352 + down column scales 0.059 + outlier columns (fp16 jt_wout + ocol + su)
0.473 GiB. The outliers are chosen from the Hessians, not by K, so their bytes are a constant for this model; the old fixed
0.1 GiB guess was 4.7x low. Checked: the v2 plan re-priced with this model = 23.461 GiB = the assembled bundle's experts.
Output: plan json {"expert_k": {L: {"gu": K, "dn": K}}, "bytes", "gib", "avg_bits", "cost_total", ...}."""
from __future__ import annotations

import pathlib
import argparse
import json

E, D, I, NL = 512, 2560, 640, 48
P_GU = E * 2 * I * D          # gate + up params per layer
P_DN = E * D * I
OUTLIER_BYTES = 507_772_928    # measured on the v2 bundle: jt_wout + jt_ocol + jt_su over all 144 routed projections
OVERHEAD = (E * (2 * I + D) * 4 + E * I * 4) * NL + OUTLIER_BYTES   # row scales + down col scales + outliers


def _wpr(kin: int, K: float) -> int:
    """words_per_row of the JANGT v2 code at L=12 (same formula as jangt.v2l.words_per_row, sub-2-bit kpat included)."""
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jt_patch  # noqa: F401  (registers K=1/1.5, asserts HB=128 / L=12)
    from jang_tools.jangt import v2l as VL
    return VL.words_per_row(kin, 12, K)


def unit_bytes(g: str, K: float) -> float:
    if g == "gu":
        return E * 2 * I * _wpr(D, K) * 4      # gate + up rows (N = I each), kin = D
    return E * D * _wpr(I, K) * 4              # down rows (N = D), kin = I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", required=True); ap.add_argument("--budget-gib", type=float, required=True)
    ap.add_argument("--ks", default="1.5,2,2.5"); ap.add_argument("--out", required=True)
    ap.add_argument("--w-gu", type=float, default=1.0); ap.add_argument("--w-dn", type=float, default=1.0)
    a = ap.parse_args()
    M = json.loads(pathlib.Path(a.measure).read_text()); ks = [float(k) for k in a.ks.split(",")]
    layers = sorted(int(L) for L in M)
    assert len(layers) == NL, f"measurement covers {len(layers)} layers, need {NL}"
    cost = {}
    for L in layers:
        v = M[str(L)]; m = [w / v["wsum_total"] for w in v["wsum"]]
        for g, projs in (("gu", ("gate", "up")), ("dn", ("down",))):
            for K in ks:
                kk = str(K).rstrip("0").rstrip(".") if K != int(K) else str(int(K))
                num = den = 0.0
                for p in projs:
                    rel = v["k"][kk][p]["all"]; en = v["energy"][p]
                    num += sum(mi * ei * ri for mi, ei, ri in zip(m, en, rel)); den += sum(mi * ei for mi, ei in zip(m, en))
                cost[(L, g, K)] = (a.w_gu if g == "gu" else a.w_dn) * num / den
    budget = a.budget_gib * 2**30 - OVERHEAD
    width = {(L, g): ks[0] for L in layers for g in ("gu", "dn")}
    used = sum(unit_bytes(g, width[(L, g)]) for (L, g) in width)
    assert used <= budget, f"lowest width already exceeds budget: {used / 2**30:.2f} GiB codes > {budget / 2**30:.2f}"
    steps = 0
    while True:
        best = None
        for (L, g), K in width.items():
            i = ks.index(K)
            if i + 1 >= len(ks):
                continue
            K2 = ks[i + 1]; db = unit_bytes(g, K2) - unit_bytes(g, K)
            if used + db > budget:
                continue
            gain = (cost[(L, g, K)] - cost[(L, g, K2)]) / db
            if best is None or gain > best[0]:
                best = (gain, L, g, K2, db)
        if best is None:
            break
        _, L, g, K2, db = best; width[(L, g)] = K2; used += db; steps += 1
    total = used + OVERHEAD
    params = (P_GU + P_DN) * NL
    hist = {}
    for (L, g), K in width.items():
        hist[f"{g}@{K}"] = hist.get(f"{g}@{K}", 0) + 1
    plan = {"expert_k": {str(L): {"gu": width[(L, "gu")], "dn": width[(L, "dn")]} for L in layers},
            "bytes": int(total), "gib": total / 2**30, "avg_bits_codes": used * 8 / params, "avg_bits_with_overhead": total * 8 / params,
            "budget_gib": a.budget_gib, "upgrades": steps, "histogram": hist,
            "cost_total": sum(cost[(L, g, width[(L, g)])] for (L, g) in width),
            "cost_all_lowest": sum(cost[(L, g, ks[0])] for L in layers for g in ("gu", "dn")),
            "cost_all_2bit": sum(cost[(L, g, 2.0)] for L in layers for g in ("gu", "dn")) if 2.0 in ks else None,
            "w_gu": a.w_gu, "w_dn": a.w_dn,
            "method": "greedy cost-per-byte over (layer, gu|dn) units; cost = routing-mass x output-energy weighted rel-H error "
                      "on sampled experts; layers weighted equally (no sensitivity pass)"}
    pathlib.Path(a.out).write_text(json.dumps(plan, indent=1))
    print(json.dumps({k: v for k, v in plan.items() if k != "expert_k"}, indent=1))


if __name__ == "__main__":
    main()
