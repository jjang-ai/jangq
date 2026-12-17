"""Ornith-1.5-122B JANGH error curves for the JANGH2 allocator (INTERNAL, 2026-10-17). MLX_ENABLE_TF32=0.

Port of boltt.curves (Bolt) to qwen3_5_moe SwiGLU experts, JANGH only (Eric asked for JANGH2, not JANGHT):
  unit "L:gate_up" = gate AND up (one Hessian: both read the MoE input x; the fused gate+up kernel needs one format);
  unit "L:down"    = down (input a = silu(x Wg^T) * (x Wu^T)).
Per MoE layer: m_min of the JANGH Hessian recipe (n05.recipe) picked on JANGH-2 held-out NMSE, then held-out NMSE of
JANGH 2/3/4 for each unit with the encoder's own scales ("jh_<unit><b>") and with the weight-space unit gain per row
("...w", the GLM r2 rule ornt.encode_jh ships) + the mean shrink. NMSE = router-w^2 weighted expert output on the
capture's HELD-OUT reservoir rows (cal_te sequences, never in the Hessians), one unit quantized, the other BF16.
16 experts per layer: 4 hottest by w^2 traffic + 12 random with >= 32 held-out rows. Resumable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ornt.encode_affine import BF16Source

CAND = {"gu": (0.5, 1.0), "dn": (0.0, 0.5, 1.0)}


def silu(x):
    return x * mx.sigmoid(x)


def wgain(W: np.ndarray, Q: np.ndarray):
    ww = np.sum(W * W, 1); wq = np.sum(W * Q, 1)
    f = np.clip(np.where(wq > 0, ww / np.maximum(wq, 1e-30), 1.0), 0.5, 2.0)
    return f, float(np.mean(wq / np.maximum(ww, 1e-30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all"); ap.add_argument("--experts", type=int, default=16)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian, TAU
    from n05.gptq_stable import quantize_group
    from jangtq2.format import h32
    mx.set_cache_limit(2 * 2 ** 30)
    src = BF16Source(a.src); tc = src.cfg["text_config"]; L_, E, I = tc["num_hidden_layers"], tc["num_experts"], tc["moe_intermediate_size"]
    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else {}
    st = mx.load(a.stats)
    layers = list(range(L_)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    for L in layers:
        hf = Path(a.hess_dir) / f"L{L:02d}.safetensors"
        if str(L) in res or not hf.exists():
            continue
        tl = time.time(); b = f"language_model.model.layers.{L}.mlp"
        HS = HessStore(str(hf), "gu"); pool = HS.pooled()
        HD = HessStore(str(hf), "dn"); poold = HD.pooled()
        ti = np.asarray(st[b + ".te_rows_topk_idx"]); tw = np.asarray(st[b + ".te_rows_topk_w"])
        tcount = np.bincount(ti.ravel(), minlength=E)
        okx = [int(e) for e in np.argsort(-HS.wsum) if tcount[e] >= 32]
        rng_e = np.random.default_rng(700 + L)
        ex = sorted(set(okx[:4]) | set(int(e) for e in rng_e.choice(okx[4:], min(a.experts - 4, len(okx) - 4), replace=False)))
        hp = f"model.language_model.layers.{L}.mlp.experts."
        Wgu = src.get(hp + "gate_up_proj"); Wdn = src.get(hp + "down_proj")
        idx = mx.array(np.asarray(ex, np.int32))
        Wg_s = Wgu[idx, :I].astype(mx.float32); Wu_s = Wgu[idx, I:].astype(mx.float32); Wd_s = Wdn[idx].astype(mx.float32)
        mx.eval(Wg_s, Wu_s, Wd_s); del Wgu, Wdn; src.release()
        W = {"gate": [np.array(Wg_s[i]) for i in range(len(ex))], "up": [np.array(Wu_s[i]) for i in range(len(ex))],
             "down": [np.array(Wd_s[i]) for i in range(len(ex))]}
        Xte = st[b + ".te_rows"].astype(mx.float32)
        te = []
        for i, e in enumerate(ex):
            r, s = np.nonzero(ti == e)
            X = Xte[mx.array(r.astype(np.int32))]; w2 = mx.array((tw[r, s] ** 2).astype(np.float32))[:, None]
            a0 = silu(X @ Wg_s[i].T) * (X @ Wu_s[i].T); y = a0 @ Wd_s[i].T; mx.eval(a0, y)
            te.append(dict(X=X, w2=w2, y=y, a0=a0, Wd=Wd_s[i]))
        den = sum(float((t["w2"] * t["y"] ** 2).sum()) for t in te)

        def nmse_gu(Wgs, Wus):
            return sum(float((t["w2"] * ((silu(t["X"] @ Wgs[i].T) * (t["X"] @ Wus[i].T)) @ t["Wd"].T - t["y"]) ** 2).sum())
                       for i, t in enumerate(te)) / den

        def nmse_dn(Wds):
            return sum(float((t["w2"] * (t["a0"] @ Wds[i].T - t["y"]) ** 2).sum()) for i, t in enumerate(te)) / den

        def unrot(Wh):
            return [np.array(h32(Wh[i][None])[0]).astype(np.float64) for i in range(Wh.shape[0])]
        f32 = lambda xs: [mx.array(np.asarray(x).astype(np.float32)) for x in xs]
        r_out = {"experts": ex, "m_min_trial": {}}
        best = {}
        for g, cands in CAND.items():
            trial = {}
            for mm in cands:
                if g == "gu":
                    Hs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, mm, TAU["gu"]) for e in ex]
                    q = quantize_group([Wg_s, Wu_s], Hs, HS.mean[ex], (2,), True)
                    trial[mm] = nmse_gu(f32(unrot(q[2][0][3])), f32(unrot(q[2][1][3])))
                else:
                    Hs = [hessian(HD.cov(e), HD.mean[e], HD.rows[e], poold, mm, TAU["dn"]) for e in ex]
                    q = quantize_group([Wd_s], Hs, HD.mean[ex], (2,), True)
                    trial[mm] = nmse_dn(f32(unrot(q[2][0][3])))
                del q
            best[g] = min(trial, key=trial.get); r_out["m_min_trial"][g] = {str(k): v for k, v in trial.items()}
        r_out["m_min"] = best
        Hgs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, best["gu"], TAU["gu"]) for e in ex]
        Hds = [hessian(HD.cov(e), HD.mean[e], HD.rows[e], poold, best["dn"], TAU["dn"]) for e in ex]
        n = len(ex)
        q = quantize_group([Wg_s, Wu_s], Hgs, HS.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            G, U = unrot(q[bits][0][3]), unrot(q[bits][1][3])
            r_out[f"jh_gate_up{bits}"] = nmse_gu(f32(G), f32(U))
            fg = [wgain(W["gate"][i], G[i]) for i in range(n)]; fu = [wgain(W["up"][i], U[i]) for i in range(n)]
            r_out[f"jh_gate_up{bits}w"] = nmse_gu(f32([G[i] * fg[i][0][:, None] for i in range(n)]), f32([U[i] * fu[i][0][:, None] for i in range(n)]))
            r_out[f"shrink_jh_gate_up{bits}"] = float(np.mean([x[1] for x in fg + fu]))
        del q
        qd = quantize_group([Wd_s], Hds, HD.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            D_ = unrot(qd[bits][0][3])
            r_out[f"jh_down{bits}"] = nmse_dn(f32(D_))
            fd = [wgain(W["down"][i], D_[i]) for i in range(n)]
            r_out[f"jh_down{bits}w"] = nmse_dn(f32([D_[i] * fd[i][0][:, None] for i in range(n)]))
            r_out[f"shrink_jh_down{bits}"] = float(np.mean([x[1] for x in fd]))
        del qd
        res[str(L)] = r_out
        tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(out)
        fmt = lambda k: f"{r_out[k]:.5f}"
        print(f"L{L:2d} m_min {best}  gate_up jh " + " ".join(fmt(f"jh_gate_up{b_}") + "/" + fmt(f"jh_gate_up{b_}w") for b_ in (2, 3, 4))
              + " || down jh " + " ".join(fmt(f"jh_down{b_}") + "/" + fmt(f"jh_down{b_}w") for b_ in (2, 3, 4))
              + f"  ({time.time()-tl:.0f}s, total {(time.time()-t0)/60:.1f} min)", flush=True)
        del HS, HD, pool, poold, te, W, Xte; mx.clear_cache()
    print("ORNITH CURVES DONE", flush=True)


if __name__ == "__main__":
    main()
