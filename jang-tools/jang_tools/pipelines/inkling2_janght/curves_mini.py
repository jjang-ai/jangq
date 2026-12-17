"""Inkling-2-Mini JANGH error curves for the allocator (INTERNAL, 2026-11-20). MLX_ENABLE_TF32=0.

Port of ornt.curves (Ornith-1.5) with Inkling's expert: act(g, u) = softcap(g, 4) * sigmoid(g) * softcap(u, 25).
Units per layer: "gate_up" (gate AND up: one Hessian, the MoE input x; the fused kernel needs one format) and "down"
(input = act(...)). Per layer: m_min of the n05 recipe chosen on JANGH-2 held-out NMSE, then held-out NMSE of JANGH
2/3/4 per unit with the encoder's own scales (jh_<unit><b>) and with the weight-space unit gain per row (...w).
NMSE = router-w^2-weighted expert-output error on HELD-OUT rows (capture_mini `ref` reservoirs R##_p#, never in the
Hessians), one unit quantized, the other exact. Loop layers (6-17): ONE weight serves 3 passes, so rows of all passes
are pooled for the decision, and the per-pass NMSE is reported next to it (key suffix _p0/_p1/_p2).
16 experts per layer: the 4 with the most w^2 traffic + 12 random with >= 32 held-out rows (pooled over passes).

  python curves_mini.py --srcview SRCVIEW --hess-dir V3/hess --res-dir CAP_DIRS (comma) --out curves.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
CAND = {"gu": (0.5, 1.0), "dn": (0.0, 0.5, 1.0)}
GCAP, UCAP = 4.0, 25.0


def softcap(x, c):
    return mx.tanh(x / c) * c


def act(g, u):
    return softcap(g, GCAP) * mx.sigmoid(g) * softcap(u, UCAP)


def wgain(W, Q):
    ww = np.sum(W * W, 1); wq = np.sum(W * Q, 1)
    f = np.clip(np.where(wq > 0, ww / np.maximum(wq, 1e-30), 1.0), 0.5, 2.0)
    return f, float(np.mean(wq / np.maximum(ww, 1e-30)))


def load_res(res_dirs, L):
    """{pass: {expert: (X f32 [n, D], w2 [n, 1])}} from R##_p#.safetensors across capture shard dirs."""
    out = {}
    for d in res_dirs:
        for f in glob.glob(str(Path(d) / f"R{L:02d}_p*.safetensors")):
            p = int(re.search(r"_p(\d+)\.", f).group(1))
            r = mx.load(f)
            out[p] = {int(k[2:]): (r[k].astype(mx.float32), (r[f"w.{k[2:]}"] ** 2)[:, None])
                      for k in r if k.startswith("x.")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--res-dirs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all"); ap.add_argument("--experts", type=int, default=16)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian, TAU
    from n05.gptq_stable import quantize_group
    from jangtq2.format import h32
    mx.set_cache_limit(2 * 2 ** 30)
    cfg = json.loads((Path(a.srcview) / "SRCVIEW.json").read_text())["config"]["text_config"]
    nL = cfg["num_hidden_layers"]
    res_dirs = a.res_dirs.split(",")
    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else {}
    layers = list(range(nL)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    for L in layers:
        hf = Path(a.hess_dir) / f"L{L:02d}.safetensors"
        if str(L) in res or not hf.exists():
            continue
        tl = time.time()
        HS = HessStore(str(hf), "gu"); pool = HS.pooled()
        HD = HessStore(str(hf), "dn"); poold = HD.pooled()
        R = load_res(res_dirs, L)
        assert R, f"no held-out reservoir for layer {L}"
        passes = sorted(R)
        cnt = np.zeros(HS.E, int)
        for p in passes:
            for e, (X, _) in R[p].items():
                cnt[e] += X.shape[0]
        okx = [int(e) for e in np.argsort(-HS.wsum) if cnt[e] >= 32]
        rng_e = np.random.default_rng(700 + L)
        ex = sorted(set(okx[:4]) | set(int(e) for e in rng_e.choice(okx[4:], min(a.experts - 4, len(okx) - 4), replace=False)))
        sv = mx.load(str(Path(a.srcview) / "experts" / f"L{L:02d}.safetensors"))
        idx = mx.array(np.asarray(ex, np.int32))
        Wg_s, Wu_s, Wd_s = sv["gate"][idx], sv["up"][idx], sv["down"][idx]
        mx.eval(Wg_s, Wu_s, Wd_s); del sv
        W = {"gate": [np.array(Wg_s[i]) for i in range(len(ex))], "up": [np.array(Wu_s[i]) for i in range(len(ex))],
             "down": [np.array(Wd_s[i]) for i in range(len(ex))]}
        te = {p: [] for p in passes}
        for p in passes:
            for i, e in enumerate(ex):
                if e not in R[p]:
                    te[p].append(None); continue
                X, w2 = R[p][e]
                a0 = act(X @ Wg_s[i].T, X @ Wu_s[i].T); y = a0 @ Wd_s[i].T; mx.eval(a0, y)
                te[p].append(dict(X=X, w2=w2, y=y, a0=a0, Wd=Wd_s[i]))
        den = {p: sum(float((t["w2"] * t["y"] ** 2).sum()) for t in te[p] if t) for p in passes}
        den_all = sum(den.values())

        def err_gu(Wgs, Wus, p):
            return sum(float((t["w2"] * (act(t["X"] @ Wgs[i].T, t["X"] @ Wus[i].T) @ t["Wd"].T - t["y"]) ** 2).sum())
                       for i, t in enumerate(te[p]) if t)

        def err_dn(Wds, p):
            return sum(float((t["w2"] * (t["a0"] @ Wds[i].T - t["y"]) ** 2).sum()) for i, t in enumerate(te[p]) if t)

        def nm(fn, *ws):
            per = {p: fn(*ws, p) for p in passes}
            return sum(per.values()) / den_all, {p: per[p] / max(den[p], 1e-30) for p in passes}

        def unrot(Wh):
            return [np.array(h32(Wh[i][None])[0]).astype(np.float64) for i in range(Wh.shape[0])]
        f32 = lambda xs: [mx.array(np.asarray(x).astype(np.float32)) for x in xs]
        r_out = {"experts": ex, "passes": passes, "heldout_rows": {str(p): int(sum(t["X"].shape[0] for t in te[p] if t)) for p in passes},
                 "m_min_trial": {}}
        best = {}
        for g, cands in CAND.items():
            trial = {}
            for mm in cands:
                if g == "gu":
                    Hs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, mm, TAU["gu"]) for e in ex]
                    q = quantize_group([Wg_s, Wu_s], Hs, HS.mean[ex], (2,), True)
                    trial[mm] = nm(err_gu, f32(unrot(q[2][0][3])), f32(unrot(q[2][1][3])))[0]
                else:
                    Hs = [hessian(HD.cov(e), HD.mean[e], HD.rows[e], poold, mm, TAU["dn"]) for e in ex]
                    q = quantize_group([Wd_s], Hs, HD.mean[ex], (2,), True)
                    trial[mm] = nm(err_dn, f32(unrot(q[2][0][3])))[0]
                del q
            best[g] = min(trial, key=trial.get); r_out["m_min_trial"][g] = {str(k): v for k, v in trial.items()}
        r_out["m_min"] = best
        Hgs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, best["gu"], TAU["gu"]) for e in ex]
        Hds = [hessian(HD.cov(e), HD.mean[e], HD.rows[e], poold, best["dn"], TAU["dn"]) for e in ex]
        n = len(ex)
        q = quantize_group([Wg_s, Wu_s], Hgs, HS.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            G, U = unrot(q[bits][0][3]), unrot(q[bits][1][3])
            v, per = nm(err_gu, f32(G), f32(U)); r_out[f"jh_gate_up{bits}"] = v
            fg = [wgain(W["gate"][i], G[i]) for i in range(n)]; fu = [wgain(W["up"][i], U[i]) for i in range(n)]
            v, perw = nm(err_gu, f32([G[i] * fg[i][0][:, None] for i in range(n)]), f32([U[i] * fu[i][0][:, None] for i in range(n)]))
            r_out[f"jh_gate_up{bits}w"] = v
            for p in passes:
                r_out[f"jh_gate_up{bits}_p{p}"] = per[p]; r_out[f"jh_gate_up{bits}w_p{p}"] = perw[p]
            r_out[f"shrink_jh_gate_up{bits}"] = float(np.mean([x[1] for x in fg + fu]))
        del q
        qd = quantize_group([Wd_s], Hds, HD.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            D_ = unrot(qd[bits][0][3])
            v, per = nm(err_dn, f32(D_)); r_out[f"jh_down{bits}"] = v
            fd = [wgain(W["down"][i], D_[i]) for i in range(n)]
            v, perw = nm(err_dn, f32([D_[i] * fd[i][0][:, None] for i in range(n)])); r_out[f"jh_down{bits}w"] = v
            for p in passes:
                r_out[f"jh_down{bits}_p{p}"] = per[p]; r_out[f"jh_down{bits}w_p{p}"] = perw[p]
            r_out[f"shrink_jh_down{bits}"] = float(np.mean([x[1] for x in fd]))
        del qd
        res[str(L)] = r_out
        tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(out)
        fmt = lambda k: f"{r_out[k]:.5f}"
        print(f"L{L:2d} passes {passes} m_min {best}  gate_up jh " + " ".join(fmt(f"jh_gate_up{b_}") + "/" + fmt(f"jh_gate_up{b_}w") for b_ in (2, 3, 4))
              + " || down jh " + " ".join(fmt(f"jh_down{b_}") + "/" + fmt(f"jh_down{b_}w") for b_ in (2, 3, 4))
              + f"  ({time.time()-tl:.0f}s, total {(time.time()-t0)/60:.1f} min)", flush=True)
        del HS, HD, pool, poold, te, W; mx.clear_cache()
    print("CURVES DONE", flush=True)


if __name__ == "__main__":
    main()
