"""Per-unit width allocation for the MiniMax-M3.1 JANGHT routed experts (INTERNAL, 2026-10-27).

The DSV4.1 campaign's allocator (dsv41t/alloc.py) with M3.1 shapes (128 experts, D 6144, I 3072, MoE layers 3..59)
and mm31t.evalpass's json (branches[L].all / .asst summaries, fork_nmse[_gu|_dn]). Original notes follow.


Model (all terms measured):
  KL ~= sum_L s_L * NMSE_L,   NMSE_L ~= a * e_gu(L, K_gu) + b * e_dn(L, K_dn)
  e_*(L, K): median rel-H error of the sampled experts (curves, encode.py --measure)
  s_L:       held-out KL of the branch with ONLY layer L quantized at the base widths / that branch's measured
             routed-output NMSE at its fork (evalpass --mode sens); minus the bf16 re-rounding floor at depth L when the
             sens pass has floor branches (evalpass --floor-branch; run it --frozen: free routing adds a chaotic floor)
  a_L, b_L:  MEASURED per layer when the sens pass has the group split (evalpass fork_nmse_gu / fork_nmse_dn: each group
             alone at its base width, same input and routing): a_L = nmse_gu / e_gu(L, base), b_L = nmse_dn / e_dn(L, base),
             s_L = KL / (nmse_gu + nmse_dn). Used when the split adds up (median |gu + dn - full| / full < 0.25).
             Otherwise one (a, b) for all layers: least squares of fork NMSE vs (e_gu, e_dn), clipped positive, or the
             Allosaurus A/B prior (1.248, 0.705) when ill-conditioned. (Synthetic check: 8 layers, 10 % noise put the
             fitted a/b at 4.4 vs a true 1.8 -- the fit alone does not pin the gate/up vs down trade.)
Bytes per unit per K from the exact packed layout (words_per_row) plus the measured per-layer overhead (scales,
outlier columns, column scales) of the base stage files. Greedy on dKL / dbytes from the NARROWEST width (the base widths
get no head start, so an insensitive unit can end below base and fund a lift elsewhere) until the expert budget is met;
with convex measured curves this greedy is the separable-knapsack optimum up to the last step's granularity.
Writes plan json {"L": {"gu": K, "dn": K}} + a report.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("JANGT_HB", "128"); os.environ.setdefault("JANGT_L", "12")
import sys
sys.path.insert(0, os.path.expanduser("~/dsv41/code"))
sys.path.insert(0, os.path.expanduser("~/dsv41/scripts"))
import jt_patch  # noqa: E402,F401
from jang_tools.jangt import v2l as VL  # noqa: E402

KS = (1, 1.5, 2, 2.5)
E, D, I = 128, 6144, 3072


def code_bytes(group, K):
    if group == "gu":
        return 2 * E * I * VL.words_per_row(D, 12, K) * 4
    return E * D * VL.words_per_row(I, 12, K) * 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", required=True, help="dir with L##.measure.json")
    ap.add_argument("--sens", required=True, help="evalpass sens json (base widths)")
    ap.add_argument("--base-stage", required=True, help="dir with base L##.json (bytes, kbits)")
    ap.add_argument("--budget-gib", type=float, required=True, help="routed-expert bytes budget (MoE layers 3..59)")
    ap.add_argument("--out", required=True); ap.add_argument("--kmax", type=float, default=2.5)
    ap.add_argument("--layers", default="3-59")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.layers.split("-")); Ls = list(range(lo, hi + 1))
    e = {}
    for L in Ls:
        m = json.loads((Path(a.curves) / f"L{L:02d}.measure.json").read_text())["rel_H"]
        e[L] = {"gu": {float(k): float(np.median([0.5 * (v["gate"] + v["up"]) for v in d.values()])) for k, d in m.items()},
                "dn": {float(k): float(np.median([v["down"] for v in d.values()])) for k, d in m.items()}}
    sens = json.loads(Path(a.sens).read_text())["branches"]
    base, over = {}, {}
    for L in Ls:
        rep = json.loads((Path(a.base_stage) / f"L{L:02d}.json").read_text())
        base[L] = {"gu": float(rep["kbits"]["gu"]), "dn": float(rep["kbits"]["dn"])}
        over[L] = rep["bytes"] - code_bytes("gu", base[L]["gu"]) - code_bytes("dn", base[L]["dn"])
    # fit NMSE = a e_gu + b e_dn over layers
    X = np.array([[e[L]["gu"][base[L]["gu"]], e[L]["dn"][base[L]["dn"]]] for L in Ls])
    y = np.array([sens[f"L{L}"]["fork_nmse"] for L in Ls])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    cond = np.linalg.cond(X)
    if cond > 50 or (coef <= 0).any():
        ab, how = np.array([1.248, 0.705]) * (y.sum() / (X @ np.array([1.248, 0.705])).sum()), "prior (rescaled)"
    else:
        ab, how = coef, "least squares"
    fit_err = float(np.median(np.abs(X @ ab - y) / y))
    # sensitivity from ASSISTANT-position KL (generation quality); prompt-side positions (tool schemas / tool outputs)
    # dominate the all-position KL without being generated (L0 test: agentic prompt KL 0.17 vs assistant 0.003)
    use_asst = all(sens[f"L{L}"]["asst"].get("n", 0) > 500 for L in Ls)
    metric = "asst kl_mean" if use_asst else "all kl_mean"
    klv = {L: sens[f"L{L}"]["asst" if use_asst else "all"]["kl_mean"] for L in Ls}
    # bf16 re-rounding floor (evalpass --floor-branch L, a 1-ulp kick at L with source weights): any change at layer L
    # costs this much through re-rounding alone, so a one-layer KL minus the floor at its depth is the layer's own error.
    # Interpolated over L between the measured floors (flat beyond them); a layer at or under the floor keeps 10 % of
    # its raw KL (listed under "clamped").
    fl = {int(n.split("@L")[1]): sens[n]["asst" if use_asst else "all"]["kl_mean"] for n in sens if n.startswith("floor@L")}
    floor_info = None
    if fl:
        xs = sorted(fl)
        f_at = {L: float(np.interp(L, xs, [fl[x] for x in xs])) for L in Ls}
        raw = dict(klv)
        klv = {L: max(raw[L] - f_at[L], 0.1 * raw[L]) for L in Ls}
        floor_info = {"measured": {str(x): fl[x] for x in xs}, "clamped": [L for L in Ls if raw[L] - f_at[L] < 0.1 * raw[L]],
                      "floor_sum": sum(f_at.values()), "raw_sum": sum(raw.values())}
    split = all("fork_nmse_gu" in sens[f"L{L}"] and "fork_nmse_dn" in sens[f"L{L}"] for L in Ls)
    add_err = None
    if split:
        add_err = [abs(sens[f"L{L}"]["fork_nmse_gu"] + sens[f"L{L}"]["fork_nmse_dn"] - sens[f"L{L}"]["fork_nmse"])
                   / max(sens[f"L{L}"]["fork_nmse"], 1e-12) for L in Ls]
        split = float(np.median(add_err)) < 0.25
    clip_info = None
    if split:
        how = "measured per-layer group split"
        w = {L: {g: sens[f"L{L}"][f"fork_nmse_{g}"] / max(e[L][g][base[L][g]], 1e-12) for g in ("gu", "dn")} for L in Ls}
        # Only the per-layer ratio a/b = w_gu / w_dn reaches the cost (the KL scale cancels). A few tokens with massive
        # routed outputs can dominate a layer's fork sums (sens 10-25: L20-31 fork NMSE ~1e-4, 2-3 orders below the
        # rel-H prediction; L30 a/b 14.7 vs median 0.94), so each layer's ratio is clipped to the [p10, p90] of the
        # layers whose fork NMSE is consistent with their rel-H (>= 0.1 x median of fork / predicted).
        pred = {L: ab[0] * e[L]["gu"][base[L]["gu"]] + ab[1] * e[L]["dn"][base[L]["dn"]] for L in Ls}
        rr = {L: sens[f"L{L}"]["fork_nmse"] / max(pred[L], 1e-12) for L in Ls}
        med_rr = float(np.median(list(rr.values())))
        good = [L for L in Ls if rr[L] >= 0.1 * med_rr]
        ratios = {L: w[L]["gu"] / max(w[L]["dn"], 1e-12) for L in Ls}
        lo_r, hi_r = (np.percentile([ratios[L] for L in good], [10, 90]) if len(good) >= 5 else (0.0, np.inf))
        clipped = {}
        for L in Ls:
            r_ = float(np.clip(ratios[L], lo_r, hi_r))
            if r_ != ratios[L]:
                tot = w[L]["gu"] * e[L]["gu"][base[L]["gu"]] + w[L]["dn"] * e[L]["dn"][base[L]["dn"]]
                wd = tot / (r_ * e[L]["gu"][base[L]["gu"]] + e[L]["dn"][base[L]["dn"]])     # keep the layer's base total
                w[L] = {"gu": r_ * wd, "dn": wd}; clipped[str(L)] = [round(ratios[L], 3), round(r_, 3)]
        clip_info = {"ratio_range": [float(lo_r), float(hi_r)], "reliable_layers": len(good), "clipped": clipped}
        s = {L: klv[L] / max(sens[f"L{L}"]["fork_nmse_gu"] + sens[f"L{L}"]["fork_nmse_dn"], 1e-12) for L in Ls}
    else:
        w = {L: {"gu": ab[0], "dn": ab[1]} for L in Ls}
        s = {L: klv[L] / max(sens[f"L{L}"]["fork_nmse"], 1e-12) for L in Ls}

    def cost(L, g, K):
        return s[L] * w[L][g] * e[L][g][K]

    budget = a.budget_gib * 2**30
    ks = [k for k in KS if k <= a.kmax]
    nonmono = [(L, g) for L in Ls for g in ("gu", "dn") if any(e[L][g][k2] > e[L][g][k1] for k1, k2 in zip(ks, ks[1:]))]
    if nonmono:
        print(f"warning: non-monotone measured curve (rel-H rises with K) at {nonmono}", flush=True)
    plan = {L: {g: ks[0] for g in ("gu", "dn")} for L in Ls}
    total = lambda: sum(code_bytes(g, plan[L][g]) for L in Ls for g in ("gu", "dn")) + sum(over.values())
    # greedy: best KL reduction per byte among single-step lifts; if over budget, cheapest drops first
    while True:
        cur = total()
        best = None
        for L in Ls:
            for g in ("gu", "dn"):
                k = plan[L][g]; i = ks.index(k)
                if i + 1 < len(ks):
                    k2 = ks[i + 1]; db = code_bytes(g, k2) - code_bytes(g, k); dkl = cost(L, g, k) - cost(L, g, k2)
                    if dkl > 0 and cur + db <= budget and (best is None or dkl / db > best[0]):
                        best = (dkl / db, L, g, k2)
        if best is None:
            break
        plan[best[1]][best[2]] = best[3]
    while total() > budget:                                      # narrowest widths over budget: cannot go lower
        worst = None
        for L in Ls:
            for g in ("gu", "dn"):
                k = plan[L][g]; i = ks.index(k)
                if i > 0:
                    k2 = ks[i - 1]; db = code_bytes(g, k) - code_bytes(g, k2); dkl = cost(L, g, k2) - cost(L, g, k)
                    if worst is None or dkl / db < worst[0]:
                        worst = (dkl / db, L, g, k2)
        assert worst is not None, f"expert budget {a.budget_gib:.3f} GiB below the narrowest widths ({total() / 2**30:.3f} GiB)"
        plan[worst[1]][worst[2]] = worst[3]
    pred = sum(cost(L, g, plan[L][g]) for L in Ls for g in ("gu", "dn"))
    pred0 = sum(cost(L, g, base[L][g]) for L in Ls for g in ("gu", "dn"))
    out = {str(L): {"gu": plan[L]["gu"], "dn": plan[L]["dn"]} for L in Ls}
    Path(a.out).write_text(json.dumps(out, indent=1))
    rep = {"sens_metric": metric, "floor": floor_info, "budget_gib": a.budget_gib, "bytes_gib": total() / 2**30, "nmse_fit": how, "ab": ab.tolist(), "cond": float(cond),
           "split_additivity_err": add_err, "group_weight_ratio_gu_dn": {str(L): w[L]["gu"] / max(w[L]["dn"], 1e-12) for L in Ls},
           "ratio_clip": clip_info,
           "fit_median_rel_err": fit_err, "pred_kl_sum_base": pred0, "pred_kl_sum_plan": pred,
           "base_bytes_gib": (sum(code_bytes(g, base[L][g]) for L in Ls for g in ("gu", "dn")) + sum(over.values())) / 2**30,
           "n_units_changed": sum(plan[L][g] != base[L][g] for L in Ls for g in ("gu", "dn")),
           "widths": {g: {str(k): sum(plan[L][g] == k for L in Ls) for k in ks} for g in ("gu", "dn")},
           "sensitivity": {str(L): s[L] for L in Ls}, "changed": {str(L): {g: [base[L][g], plan[L][g]] for g in ("gu", "dn") if plan[L][g] != base[L][g]}
                                                                  for L in Ls if plan[L] != base[L]}}
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("sensitivity",)}, indent=1))


if __name__ == "__main__":
    main()
