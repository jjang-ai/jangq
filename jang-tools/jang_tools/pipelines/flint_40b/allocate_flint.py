"""Flint port of ornt.allocate (2026-10-21; flat config, MoE layers 2..48 only). Ornith-1.5-122B JANGH2 allocator (INTERNAL, 2026-10-17). Port of boltt.allocate, JANGH only.

Units per MoE layer: gate_up (gate + up, one format: the fused kernel) and down; options jh2 / jh3 / jh4 with EXACT bytes
(tq2_packed ceil(k*bits/32) words + one fp16 row scale per output row). Objective = sum over units of c[L][unit] x
held-out NMSE of the format as shipped (ornt.curves "w" = weight-space unit gain). c = 1 for every unit unless --sens
gives measured sensitivities (documented in the plan: "c": "uniform" | file).
Plans written:
  "recipe": gate_up jh2 + down jh3 everywhere (MiniCPM-V-4.7-35B JANGH2 recipe, 2.33 bpw experts) — the control;
  "alloc":  the greedy convex-hull solution (jang_tools.jangt.allocate.solve) at EXACTLY the recipe's expert bytes
            (or --budget-gib), i.e. the same size, minimum predicted error.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jangt_solve import solve  # vendored: jang_tools.jangt is not installed on local-mac

GIB = 2 ** 30


def jh_bytes(E, n, kin, bits) -> int:
    return E * n * (math.ceil(kin * bits / 32) * 4 + 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--curves", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sens", default=None); ap.add_argument("--budget-gib", type=float, default=0.0)
    ap.add_argument("--gain", choices=("w", "h", "best"), default="w",
                    help="w: weight-space unit gain on every unit; h: encoder scales; best: per unit + bits, the lower held-out NMSE")
    a = ap.parse_args()
    tc = json.loads((Path(a.src) / "config.json").read_text())
    L_, E, D, I = tc["num_hidden_layers"], tc["num_experts"], tc["hidden_size"], tc["moe_intermediate_size"]
    C = json.loads(Path(a.curves).read_text())
    layers = sorted(int(x) for x in C)
    MOE = [L for L in range(L_) if L not in set(tc["mlp_only_layers"])]
    assert layers == MOE, f"curves cover {len(layers)} of {len(MOE)} MoE layers"

    def err(L, g, b):                                                       # (held-out NMSE, gain) of a unit format as shipped
        e0, ew = C[str(L)][f"jh_{g}{b}"], C[str(L)][f"jh_{g}{b}w"]
        if a.gain == "w":
            return ew, "w"
        if a.gain == "h":
            return e0, "none"
        return (ew, "w") if ew < e0 else (e0, "none")
    cw = {(L, g): 1.0 for L in layers for g in ("gate_up", "down")}
    if a.sens:
        S = json.loads(Path(a.sens).read_text())["layers"]
        cw = {(L, g): S[str(L)][{"gate_up": "gu", "down": "dn"}[g]]["c"] for L in layers for g in ("gate_up", "down")}
    by = {"gate_up": {b: 2 * jh_bytes(E, I, D, b) for b in (2, 3, 4)}, "down": {b: jh_bytes(E, D, I, b) for b in (2, 3, 4)}}
    U = {(L, g): [(f"jh{b}", by[g][b], cw[(L, g)] * err(L, g, b)[0]) for b in (2, 3, 4)] for L in layers for g in ("gate_up", "down")}
    recipe = {(L, "gate_up"): 2 for L in layers} | {(L, "down"): 3 for L in layers}
    rec_bytes = sum(by[g][b] for (L, g), b in recipe.items())
    rec_obj = sum(cw[u] * err(u[0], u[1], b)[0] for u, b in recipe.items())
    budget = int(a.budget_gib * GIB) if a.budget_gib else rec_bytes
    ch, spent, obj = solve(U, budget)
    n_exp = len(MOE) * E * 3 * D * I
    res = {"c": a.sens or "uniform", "gain": a.gain, "expert_params": n_exp,
           "recipe": {"objective": rec_obj, "experts_gib": rec_bytes / GIB, "bpw_experts": rec_bytes * 8 / n_exp,
                      "formats": {f"{L}:{g}": f"jh{b}" for (L, g), b in recipe.items()},
                      "gains": {f"{L}:{g}": err(L, g, b)[1] for (L, g), b in recipe.items()}},
           "alloc": {"objective": obj, "experts_gib": spent / GIB, "bpw_experts": spent * 8 / n_exp, "budget_gib": budget / GIB,
                     "formats": {f"{L}:{g}": c_[0] for (L, g), c_ in ch.items()},
                     "gains": {f"{L}:{g}": err(L, g, int(c_[0][2:]))[1] for (L, g), c_ in ch.items()}}}
    hist = {}
    for (L, g), c_ in ch.items():
        hist[f"{g}:{c_[0]}"] = hist.get(f"{g}:{c_[0]}", 0) + 1
    res["alloc"]["hist"] = hist
    res["alloc"]["gain_hist"] = {v: list(res["alloc"]["gains"].values()).count(v) for v in ("w", "none")}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"recipe gu2/dn3: objective {rec_obj:.5f}, experts {rec_bytes/GIB:.2f} GiB ({rec_bytes*8/n_exp:.3f} bpw)")
    print(f"alloc  ({res['c']}): objective {obj:.5f} ({obj/rec_obj-1:+.1%}), experts {spent/GIB:.2f} GiB ({spent*8/n_exp:.3f} bpw)  {dict(sorted(hist.items()))}  gains {res['alloc']['gain_hist']}")


if __name__ == "__main__":
    main()
