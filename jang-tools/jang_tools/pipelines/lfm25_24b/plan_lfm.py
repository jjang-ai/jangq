"""JANGH bit allocation for the LFM2.5-24B-A2B experts (adapted from plan_moe.py) from measured curves (build_lfm.py --measure-jangh) (INTERNAL, 2026-10-12).
Units per layer: gate_up (gate and up share bits: runtime contract) and down. Cost = packed bytes (E*N*K*b/8 + fp16
scales). Objective = sum over units of the measured H-weighted relative error (gate_up = mean of gate and up), i.e.
every unit's output error counted relative to its own output energy. Greedy: start at --base bits, upgrade the unit
with the largest error reduction per extra byte until the expert budget (avg bits) is reached.
Usage: plan_lfm.py CURVES.json CONFIG.json OUT.json --avg-bits 2.3 [--base 2] [--max 3]"""
import pathlib
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument("curves"); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--avg-bits", type=float, required=True); ap.add_argument("--base", type=int, default=2); ap.add_argument("--max", type=int, default=3)
a = ap.parse_args()
C = json.loads(pathlib.Path(a.curves).read_text()); tc = json.loads(pathlib.Path(a.config).read_text())
NL, E, D, I = tc["num_hidden_layers"], tc["num_experts"], tc["hidden_size"], tc["moe_intermediate_size"]
ND = tc["num_dense_layers"]; LAYERS = list(range(ND, NL))
def err(L, unit, b):
    c = C[f"{L}:{b}"]
    return (c["gate"]["rel"] + c["up"]["rel"]) / 2 if unit == "gate_up" else c["down"]["rel"]
def nbytes(unit, b):
    n_w = (2 * E * I * D) if unit == "gate_up" else (E * D * I)
    n_rows = (2 * E * I) if unit == "gate_up" else (E * D)
    return n_w * b / 8 + n_rows * 2
plan = {str(L): {"gate_up": a.base, "down": a.base} for L in LAYERS}
total_w = len(LAYERS) * 3 * E * I * D
budget = total_w * a.avg_bits / 8 + sum(nbytes(u, 0) for L in LAYERS for u in ("gate_up", "down"))
cur = sum(nbytes(u, plan[str(L)][u]) for L in LAYERS for u in ("gate_up", "down"))
while True:
    best = None
    for L in LAYERS:
        for u in ("gate_up", "down"):
            b = plan[str(L)][u]
            if b >= a.max or f"{L}:{b+1}" not in C:
                continue
            gain = (err(L, u, b) - err(L, u, b + 1)) / (nbytes(u, b + 1) - nbytes(u, b))
            if cur + nbytes(u, b + 1) - nbytes(u, b) <= budget and (best is None or gain > best[0]):
                best = (gain, L, u)
    if best is None:
        break
    _, L, u = best; cur += nbytes(u, plan[str(L)][u] + 1) - nbytes(u, plan[str(L)][u]); plan[str(L)][u] += 1
avg = sum((2 if u == "gate_up" else 1) * plan[str(L)][u] for L in LAYERS for u in ("gate_up", "down")) / (3 * len(LAYERS))
from collections import Counter
hist = Counter((u, plan[str(L)][u]) for L in LAYERS for u in ("gate_up", "down"))
plan["_meta"] = {"avg_bits": avg, "expert_gib": cur / 2**30, "hist": {f"{u}:{b}": n for (u, b), n in sorted(hist.items())},
                 "objective": "sum of measured H-weighted rel err; greedy per byte"}
pathlib.Path(a.out).write_text(json.dumps(plan, indent=1))
print(json.dumps(plan["_meta"]))
