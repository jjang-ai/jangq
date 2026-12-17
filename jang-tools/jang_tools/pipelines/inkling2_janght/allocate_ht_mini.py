"""Inkling-2-Mini JANGHT allocator: per unit (layer x {gate_up, down}) pick one of
  nat    the source's own encoding, kept as is: NVFP4 (layers 0-19, 4.5 bpw + per-expert global scale) or MXFP8
         (layers 20-23, 8.25 bpw); error 0 (the source IS the reference);
  jh2/3/4  JANGH codebook (curves_mini, best of encoder scales / unit gain per unit);
  jt2/2.5/3 JANGT trellis (curves_jt_mini).
Objective = sum c[unit] x held-out NMSE(unit, format); c from --sens (measured KL per unit of NMSE, sens_mini.py) or
the pass-count assumption (loop units x3) when absent. Exact bytes per format. Convex-hull greedy
(jang_tools.jangt.allocate.solve) at each budget in --budgets-bpw (WHOLE-model bpw targets; the non-expert bytes and
source params are measured from the srcview, drafter excluded) or --budgets-gib (expert GiB).
Also writes fixed reference plans: all-jh2, native (every unit nat), jh-only and jt-only allocations at each budget.

  python allocate_ht_mini.py --srcview SV --jh-curves curves_jh.json --jt-curves curves_jt.json --out plans_ht.json \
      [--sens sens.json] --budgets-bpw 3.0,3.25,3.5,3.75,4.0 [--formats nat,jh2,jh3,jh4,jt2,jt2.5,jt3]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pylib"))
from jang_tools.jangt.allocate import solve  # noqa: E402

GIB = 2 ** 30


def words_per_row(kin, K, L=12):
    # vMLX v2l.words_per_row (copied: no MLX import needed here)
    if float(K).is_integer():
        K = int(K); return (K * kin + (L - 2 * K) + 31) // 32 + 1
    assert K == 2.5
    T = kin // 2
    bits = sum(6 if (t % 2 == 0) else 4 for t in range(1, T))          # kpat(2.5) = (6, 4): t even 6, t odd 4
    return (bits + L + 31) // 32 + 1


def unit_bytes(fmt, E, N, kin, native_kind, n_out=2, cs=False):
    if fmt == "nat":
        if native_kind == "nvfp4":
            return E * N * (kin // 2 + kin // 16) + E * 4
        return E * N * (kin + kin // 32)                                   # mxfp8
    if fmt.startswith("jh"):
        b = int(fmt[2:]); return E * N * (math.ceil(kin * b / 32) * 4 + 2)
    K = float(fmt[2:]); K = int(K) if K.is_integer() else K
    return E * N * (words_per_row(kin, K) * 4 + 4 + n_out * 2) + E * n_out * 4 + kin * 4 + (E * kin * 4 if cs else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--jh-curves", required=True)
    ap.add_argument("--jt-curves"); ap.add_argument("--out", required=True); ap.add_argument("--sens")
    ap.add_argument("--budgets-bpw", default=""); ap.add_argument("--budgets-gib", default="")
    ap.add_argument("--formats", default="nat,jh2,jh3,jh4,jt2,jt2.5,jt3")
    ap.add_argument("--nonexpert-bytes", type=float, default=0, help="override: counted non-expert bundle bytes")
    a = ap.parse_args()
    SV = json.loads((Path(a.srcview) / "SRCVIEW.json").read_text())
    tc = SV["config"]["text_config"]
    nL, E, D, I = tc["num_hidden_layers"], tc["n_routed_experts"], tc["hidden_size"], tc["intermediate_size"]
    lc = tc.get("loop_config") or {}; loop = set(range(lc.get("core_start", 0), lc.get("core_end", 0)))
    npass = lc.get("num_passes", 1)
    CH = json.loads(Path(a.jh_curves).read_text()); CT = json.loads(Path(a.jt_curves).read_text()) if a.jt_curves else {}
    fmts = a.formats.split(",")
    # keep only formats every layer has a curve for (e.g. trellis curves measured at K 2.5 / 3 only)
    fmts = [f for f in fmts if not f.startswith("jt") or (CT and all(f"jt_gate_up{f[2:]}" in CT[str(L)] for L in CT))]
    native_kind = {L: ("mxfp8" if L >= 20 else "nvfp4") for L in range(nL)}
    # non-expert counted bytes + source params (drafter excluded): 8-bit attention/embed/head + passthrough rest
    import mlx.core as mx
    import re
    ne = mx.load(str(Path(a.srcview) / "nonexperts.safetensors"))
    NE8 = re.compile(r"^(model\.layers\.\d+\.self_attn\.(q|k|v|o|gate|r)_proj|model\.embed_tokens|lm_head)\.weight$")
    ne_bytes, ne_params = 0, 0
    for k, v in ne.items():
        if k.startswith("mtp_drafter."):
            continue
        ne_params += v.size
        ne_bytes += (v.size + 2 * 2 * v.size // 64) if NE8.match(k) else v.nbytes      # 8-bit + bf16 scale/bias per 64
    if a.nonexpert_bytes:
        ne_bytes = a.nonexpert_bytes
    exp_params = nL * E * 3 * D * I; src_params = ne_params + exp_params

    def err(L, g, f):
        if f == "nat":
            return 0.0
        if f.startswith("jh"):
            c = CH[str(L)]; return min(c[f"jh_{g}{f[2:]}"], c[f"jh_{g}{f[2:]}w"])
        return CT[str(L)][f"jt_{g}{f[2:]}"]
    if a.sens:
        S = json.loads(Path(a.sens).read_text())["units"]
        cw = {(L, g): S[f"{L}:{g}"]["c"] for L in range(nL) for g in ("gate_up", "down")}
        cdesc = f"measured: {a.sens}"
    else:
        cw = {(L, g): (float(npass) if L in loop else 1.0) for L in range(nL) for g in ("gate_up", "down")}
        cdesc = f"ASSUMED: 1 plain, {npass} loop (passes per token)"

    def by(L, g, f):
        if g == "gate_up":
            return 2 * unit_bytes(f, E, I, D, native_kind[L])
        return unit_bytes(f, E, D, I, native_kind[L], n_out=4, cs=True)
    U = {(L, g): [(f, by(L, g, f), cw[(L, g)] * err(L, g, f)) for f in fmts] for L in range(nL) for g in ("gate_up", "down")}

    def plan_of(ch):
        byt = sum(by(L, g, f) for (L, g), f in ch.items())
        hist = {}
        for (L, g), f in ch.items():
            k = f"{'loop' if L in loop else 'plain'}:{g}:{f}"; hist[k] = hist.get(k, 0) + 1
        return {"objective": sum(cw[u] * err(u[0], u[1], f) for u, f in ch.items()), "experts_gib": byt / GIB,
                "bpw_experts": byt * 8 / exp_params, "bpw_whole_est": (byt + ne_bytes) * 8 / src_params,
                "formats": {f"{L}:{g}": f for (L, g), f in sorted(ch.items())}, "hist": dict(sorted(hist.items()))}
    res = {"c": cdesc, "formats_menu": fmts, "expert_params": exp_params, "source_params": src_params,
           "nonexpert_counted_bytes": ne_bytes, "loop_layers": sorted(loop), "plans": {}}
    res["plans"]["all2"] = plan_of({u: "jh2" for u in U})
    res["plans"]["native"] = plan_of({u: "nat" for u in U})
    budgets = []
    for b in [x for x in a.budgets_bpw.split(",") if x]:
        budgets.append((f"bpw{b}", int(float(b) * src_params / 8 - ne_bytes)))
    for b in [x for x in a.budgets_gib.split(",") if x]:
        budgets.append((f"gib{b}", int(float(b) * GIB)))
    for name, budget in budgets:
        for tag, menu in (("ht", fmts), ("jh", [f for f in fmts if f.startswith("jh")]),
                          ("nh", [f for f in fmts if f == "nat" or f.startswith("jh")])):
            Us = {u: [o for o in opts if o[0] in menu] for u, opts in U.items()}
            ch, spent, obj = solve(Us, budget)
            p = plan_of({u: c_[0] for u, c_ in ch.items()}); p["budget_bytes"] = budget
            res["plans"][f"{tag}_{name}"] = p
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"source params {src_params/1e9:.3f} B, non-expert counted {ne_bytes/GIB:.3f} GiB, weights {cdesc}")
    for k, p in res["plans"].items():
        print(f"{k:16s} obj {p['objective']:.5f}  experts {p['experts_gib']:.3f} GiB ({p['bpw_experts']:.3f} bpw)  "
              f"whole ~{p['bpw_whole_est']:.3f}  {p['hist']}")


if __name__ == "__main__":
    main()
