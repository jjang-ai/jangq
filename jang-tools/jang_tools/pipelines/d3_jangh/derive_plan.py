"""Sensitivity-guided JANGH2 plan from the one-layer substitution scan (INTERNAL, 2026-10-22; rule fixed before the scan
result was read). Per layer L the scan gives KL(BF16 || model with only L's MLP quantized) on 150 held-out questions.
  1. outliers: KL_L > 10 x the median layer KL -> the whole MLP of L affine 8 (super-weight rule);
  2. then layers in descending KL get their MLP as JANGH 4-bit, while the added bytes stay <= --budget-gb;
  3. everything else as the base plan (MLP JANGH 2-bit, attention / GDN affine 8, in_proj_a/b bf16).
MLP of one layer: gate + up + down = 3 x 5120 x 17408 = 267.4M weights; JANGH b-bit costs b/8 bytes/weight (+ a fp16
row scale), affine 8 costs 8.5/8. Writes the plan JSON and prints the chosen layers with their KL.
  python derive_plan.py SCAN.json BASE_PLAN.json OUT_PLAN.json [--budget-gb 0.6]"""
import pathlib
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument("scan"); ap.add_argument("base"); ap.add_argument("out")
ap.add_argument("--budget-gb", type=float, default=0.6); ap.add_argument("--outlier-x", type=float, default=10.0)
ap.add_argument("--config", default=None, help="source config.json (layer count and MLP size; default the 27B's)")
a = ap.parse_args()
scan = {int(k[1:]): v["kl_mean"] for k, v in json.loads(pathlib.Path(a.scan).read_text()).items()}
tc = json.loads(pathlib.Path(a.config).read_text())["text_config"] if a.config else {"num_hidden_layers": 64, "hidden_size": 5120, "intermediate_size": 17408}
NL = tc["num_hidden_layers"]
assert len(scan) == NL, f"scan incomplete: {len(scan)} of {NL} layers"
plan = json.loads(pathlib.Path(a.base).read_text())
W = 3 * tc["hidden_size"] * tc["intermediate_size"]
med = sorted(scan.values())[NL // 2]
cost8, cost4 = W * (8.5 - 2) / 8, W * (4 - 2) / 8
used, picked = 0.0, []
for L in sorted(scan, key=lambda L: -scan[L]):
    if scan[L] > a.outlier_x * med:
        spec, c = {"format": "affine", "bits": 8}, cost8
    else:
        spec, c = {"format": "jangh", "bits": 4}, cost4
    if used + c > a.budget_gb * 1e9:
        if spec["bits"] == 8:          # an outlier is always fixed, whatever the budget says
            pass
        else:
            break
    for p in ("gate_proj", "up_proj", "down_proj"):
        plan[f"layers.{L}.mlp.{p}"] = spec
    used += c; picked.append((L, round(scan[L], 6), f"{spec['format']}-{spec['bits']}"))
pathlib.Path(a.out).write_text(json.dumps(plan, indent=1))
print(f"median layer KL {med:.6f}; picked {len(picked)} layers, +{used / 1e9:.2f} GB:", picked)
print("RELAYERS", " ".join(str(L) for L, _, _ in picked))
