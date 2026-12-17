"""Inkling-2-Mini JANGH allocator (INTERNAL, 2026-11-20). Port of ornt.allocate (Ornith-1.5).

Units per layer: gate_up (gate + up, one format) and down; options jh2 / jh3 / jh4 with EXACT bytes (packed
ceil(k*bits/32) uint32 words + one fp16 row scale per output row). Objective = sum over units of c[unit] x held-out NMSE
(curves_mini, format as shipped: encoder scales or the weight-space unit gain, see --gain).
c: --sens FILE (measured) or, without it, 1 for plain layers and loop_weight for loop layers. Default loop weight =
the number of passes (3): the same quantized expert is applied once per pass, i.e. its output error enters the residual
stream 3 times per token. That default is an UNMEASURED ASSUMPTION, recorded in the plan as such ("c": ...).
Plans: "recipe" = gate_up jh2 + down jh3 everywhere (the MiniCPM / Ornith JANGH2 recipe), "all2" = jh2 everywhere,
"alloc" = convex-hull greedy (jang_tools.jangt.allocate.solve) at the recipe's expert bytes or --budget-gib.

  python allocate_mini.py --srcview SRCVIEW --curves curves.json --out plans.json [--budget-gib X] [--gain w|h|best]
"""
import argparse
import json
import math
from pathlib import Path

from jang_tools.jangt.allocate import solve

GIB = 2 ** 30


def jh_bytes(E, n, kin, bits) -> int:
    return E * n * (math.ceil(kin * bits / 32) * 4 + 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--curves", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sens", default=None); ap.add_argument("--budget-gib", type=float, default=0.0)
    ap.add_argument("--loop-weight", default="passes", help="'passes' or a number; ignored with --sens")
    ap.add_argument("--gain", choices=("w", "h", "best"), default="best")
    a = ap.parse_args()
    tc = json.loads((Path(a.srcview) / "SRCVIEW.json").read_text())["config"]["text_config"]
    L_, E, D, I = tc["num_hidden_layers"], tc["n_routed_experts"], tc["hidden_size"], tc["intermediate_size"]
    lc = tc.get("loop_config") or {}
    loop = set(range(lc.get("core_start", 0), lc.get("core_end", 0)))
    npass = lc.get("num_passes", 1)
    C = json.loads(Path(a.curves).read_text())
    layers = sorted(int(x) for x in C)
    assert layers == list(range(L_)), f"curves cover {len(layers)} of {L_} layers"

    def err(L, g, b):
        e0, ew = C[str(L)][f"jh_{g}{b}"], C[str(L)][f"jh_{g}{b}w"]
        if a.gain == "w":
            return ew, "w"
        if a.gain == "h":
            return e0, "none"
        return (ew, "w") if ew < e0 else (e0, "none")
    if a.sens:
        S = json.loads(Path(a.sens).read_text())["layers"]
        cw = {(L, g): S[str(L)][{"gate_up": "gu", "down": "dn"}[g]]["c"] for L in layers for g in ("gate_up", "down")}
        cdesc = a.sens
    else:
        lw = float(npass) if a.loop_weight == "passes" else float(a.loop_weight)
        cw = {(L, g): (lw if L in loop else 1.0) for L in layers for g in ("gate_up", "down")}
        cdesc = f"assumed: 1 plain, {lw} loop layers (passes per token) — NOT measured"
    by = {"gate_up": {b: 2 * jh_bytes(E, I, D, b) for b in (2, 3, 4)}, "down": {b: jh_bytes(E, D, I, b) for b in (2, 3, 4)}}
    U = {(L, g): [(f"jh{b}", by[g][b], cw[(L, g)] * err(L, g, b)[0]) for b in (2, 3, 4)] for L in layers for g in ("gate_up", "down")}
    n_exp = L_ * E * 3 * D * I

    def plan_of(fmt):
        byt = sum(by[g][b] for (L, g), b in fmt.items())
        return {"objective": sum(cw[u] * err(u[0], u[1], b)[0] for u, b in fmt.items()), "experts_gib": byt / GIB,
                "bpw_experts": byt * 8 / n_exp, "formats": {f"{L}:{g}": f"jh{b}" for (L, g), b in fmt.items()},
                "gains": {f"{L}:{g}": err(L, g, b)[1] for (L, g), b in fmt.items()}}, byt
    recipe, rec_bytes = plan_of({(L, "gate_up"): 2 for L in layers} | {(L, "down"): 3 for L in layers})
    all2, _ = plan_of({(L, g): 2 for L in layers for g in ("gate_up", "down")})
    budget = int(a.budget_gib * GIB) if a.budget_gib else rec_bytes
    ch, spent, obj = solve(U, budget)
    alloc, _ = plan_of({u: int(c_[0][2:]) for u, c_ in ch.items()})
    alloc["budget_gib"] = budget / GIB
    hist = {}
    for (L, g), c_ in ch.items():
        key = f"{'loop' if L in loop else 'plain'}:{g}:{c_[0]}"
        hist[key] = hist.get(key, 0) + 1
    alloc["hist"] = dict(sorted(hist.items()))
    res = {"c": cdesc, "gain": a.gain, "expert_params": n_exp, "loop_layers": sorted(loop), "passes": npass,
           "recipe": recipe, "all2": all2, "alloc": alloc}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k in ("all2", "recipe", "alloc"):
        r = res[k]
        print(f"{k:7s} objective {r['objective']:.5f}  experts {r['experts_gib']:.3f} GiB ({r['bpw_experts']:.3f} bpw)"
              + (f"  {r['hist']}" if k == "alloc" else ""))


if __name__ == "__main__":
    main()
