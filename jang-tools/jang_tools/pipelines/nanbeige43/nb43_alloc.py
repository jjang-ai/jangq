import os
"""Measured bit allocation (JANG_<n>D) for Nanbeige4.3-33B (INTERNAL, 2026-10-25). CPU only.

Model of the damage: dev KL ~ KL_0 + sum_m lam_c(m) * e_m(b_m), where e_m(b) = E||dW x||^2 is the module's RTN error
under its captured input Hessian (errtab.json) and lam_c converts a class's raw error into dev KL. lam_c is MEASURED,
not assumed: from uniform 4-bit RTN, raise one class c to 8 bits and read the dev-KL drop,
    lam_c = (KL(u4) - KL(u4 with c at 8)) / sum_{m in c} (e_m(4) - e_m(8)).
The model is checked against a plan it was not fitted on (m4: q/k/v/o all at 8) before it is trusted.
Allocation: every module starts at the lowest allowed width; promotions are taken greedily by predicted KL saved per
byte along each module's lower convex hull of (bytes, lam * e) until the byte budget is spent.
  python nb43_alloc.py fit                      -> eval/lambda.json (+ the m4 prediction check)
  python nb43_alloc.py plan --budget-gib G --widths 3,4,5,6,8 --out plans/X.json [--floor class=bits ...]
"""
import argparse, heapq, json
from pathlib import Path

EV = Path(os.environ.get("JANG_WORK", "./work")) / "eval"
PL = Path(os.environ.get("JANG_WORK", "./work")) / "plans"
CLASSES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head", "embed_tokens")
NORM_BYTES = (52 * 2 * 7168 + 7168) * 2                      # bf16 norms ride along unquantized


def load_tab():
    return json.loads((EV / "errtab.json").read_text())


def kl(stem, split="dev"):
    r = json.loads((EV / f"plan_{stem}.json").read_text())
    return r[split]["all"]["kl"], r


def fit():
    tab = load_tab()
    k0, r0 = kl("u4")
    lam, rows = {}, {}
    for c in CLASSES:
        kc, rc = kl(f"u4_{c}8")
        de = sum(m["e"]["4"] - m["e"]["8"] for m in tab.values() if m["class"] == c)
        lam[c] = max(k0 - kc, 0.0) / de if de > 0 else 0.0
        rows[c] = {"dev_kl_drop": k0 - kc, "heldout_kl_drop": r0["heldout"]["assistant"]["kl"] - rc["heldout"]["assistant"]["kl"],
                   "bytes_added": rc["param_bytes"] - r0["param_bytes"], "sum_e4_minus_e8": de, "lambda": lam[c],
                   "dev_kl_drop_per_gib": (k0 - kc) / max((rc["param_bytes"] - r0["param_bytes"]) / 2 ** 30, 1e-9)}
    km4, _ = kl("m4")
    pred = k0 - sum(lam[c] * sum(m["e"]["4"] - m["e"]["8"] for m in tab.values() if m["class"] == c)
                    for c in ("q_proj", "k_proj", "v_proj", "o_proj"))
    out = {"u4_dev_kl": k0, "classes": rows, "lambda": lam,
           "check_m4": {"measured_dev_kl": km4, "predicted_dev_kl": pred, "rel_err": abs(pred - km4) / km4}}
    (EV / "lambda.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


UP = {2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 8: 8}


def fit_local(base_stem, prefix, out):
    """Local coefficients at an operating point: from plan `base_stem`, each class raised one width step (plans
    `<prefix><class>`); lam_c = dev-KL drop / sum over the class of e_m(b_m) - e_m(b_m + step)."""
    tab = load_tab(); base = json.loads((PL / f"{base_stem}.json").read_text())
    k0, r0 = kl(base_stem)
    lam, rows = {}, {}
    for c in CLASSES:
        kc, rc = kl(f"{prefix}{c}")
        de = sum(tab[k]["e"][str(b)] - tab[k]["e"][str(UP[b])] for k, b in base.items() if tab[k]["class"] == c)
        lam[c] = max(k0 - kc, 0.0) / de if de > 0 else 0.0
        rows[c] = {"dev_kl_drop": k0 - kc, "heldout_kl_drop": r0["heldout"]["assistant"]["kl"] - rc["heldout"]["assistant"]["kl"],
                   "bytes_added": rc["param_bytes"] - r0["param_bytes"], "lambda": lam[c],
                   "dev_kl_drop_per_gib": (k0 - kc) / max((rc["param_bytes"] - r0["param_bytes"]) / 2 ** 30, 1e-9)}
    res = {"base": base_stem, "base_dev_kl": k0, "classes": rows, "lambda": lam}
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def hull(points):
    """lower convex hull of (bytes, cost) sorted by bytes, keeping only points that reduce cost."""
    mono = []
    for p in sorted(points):
        if not mono or p[1] < mono[-1][1]:
            mono.append(p)
    h = []
    for p in mono:
        while len(h) >= 2:
            (x1, y1, _), (x2, y2, _) = h[-2], h[-1]
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):
                h.pop()
            else:
                break
        h.append(p)
    return h


def plan(budget_gib, widths, floors, out, lam_file="lambda.json"):
    tab = load_tab(); lam = json.loads((EV / lam_file).read_text())["lambda"]
    budget = budget_gib * 2 ** 30 - NORM_BYTES
    state, used, heap = {}, 0.0, []
    for key, m in tab.items():
        ws = [w for w in widths if w >= floors.get(m["class"], 0)]
        pts = [(m["bytes"][str(w)], lam[m["class"]] * m["e"][str(w)], w) for w in ws]
        h = hull(pts)
        state[key] = [h, 0]
        used += h[0][0]
        if len(h) > 1:
            (b0, c0, _), (b1, c1, _) = h[0], h[1]
            heapq.heappush(heap, (-(c0 - c1) / (b1 - b0), key))
    assert used <= budget, f"floor plan alone needs {used / 2 ** 30:.2f} GiB > budget"
    while heap:
        neg, key = heapq.heappop(heap)
        h, i = state[key]
        step = h[i + 1][0] - h[i][0]
        if used + step > budget:
            continue
        used += step; state[key][1] = i + 1; i += 1
        if i + 1 < len(h):
            (b0, c0, _), (b1, c1, _) = h[i], h[i + 1]
            heapq.heappush(heap, (-(c0 - c1) / (b1 - b0), key))
    bits = {k: v[0][v[1]][2] for k, v in state.items()}
    pred = sum(lam[tab[k]["class"]] * tab[k]["e"][str(b)] for k, b in bits.items())
    hist = {}
    for k, b in bits.items():
        c = tab[k]["class"]; hist.setdefault(c, {}); hist[c][str(b)] = hist[c].get(str(b), 0) + 1
    Path(out).write_text(json.dumps(bits, indent=0))
    summ = {"plan": out, "bytes": used + NORM_BYTES, "gib": (used + NORM_BYTES) / 2 ** 30, "predicted_dev_kl_excess": pred,
            "per_class_bits": hist, "widths": widths, "floors": floors}
    Path(out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def plan_bytes(p):
    tab = load_tab(); bits = json.loads(Path(p).read_text())
    return sum(tab[k]["bytes"][str(b)] for k, b in bits.items()) + NORM_BYTES


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "fit-local", "plan", "bytes"))
    ap.add_argument("--lambda-file", default="lambda.json"); ap.add_argument("--base", default=""); ap.add_argument("--prefix", default="")
    ap.add_argument("--budget-gib", type=float); ap.add_argument("--widths", default="3,4,5,6,8")
    ap.add_argument("--floor", nargs="*", default=[]); ap.add_argument("--out", default=""); ap.add_argument("--plans", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "fit":
        fit()
    elif a.cmd == "fit-local":
        fit_local(a.base, a.prefix, EV / a.lambda_file)
    elif a.cmd == "bytes":
        for p in a.plans:
            print(p, round(plan_bytes(p) / 2 ** 30, 3), "GiB")
    else:
        plan(a.budget_gib, [int(x) for x in a.widths.split(",")], {f.split("=")[0]: int(f.split("=")[1]) for f in a.floor}, a.out,
             a.lambda_file)
