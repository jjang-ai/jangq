"""MiMo-V2.6-Flash-MOPD error curves for the JANGHT allocator (INTERNAL, 2026-10-14). MLX_ENABLE_TF32=0, JANGT_HB=128, JANGT_L=12.

Port of glmt.curves (GLM-5.3, itself a port of jang_tools.jangt.curves_jt2 for N0.5). MiMo: plain SwiGLU (no clamp), 256
experts, source experts = the official MXFP4 weights decoded exactly from the verified stage (mimot.stage). Kept from GLM:
  * m_min chosen HERE per layer (N0.5 took it from the JANGH curves.json): JANGH-2 held-out NMSE over the recipe
    candidates (gu 0.5 / 1.0, dn 0.0 / 0.5 / 1.0), the winner is used for every format of that layer;
  * two row-gain rules per format, because the GLM-5.3 reasoning-loop study (2026-09-29) found that ONLY the weight-space
    unit gain <w,w>/<w,q> (r2) restores the long-reasoning </think> close (the activation-measured gain had better
    short-text fidelity and never closed):
        "<fmt><b>"   : the encoder's own scales (JANGT: H-weighted unit gain; JANGH: MSE-optimal codebook scale)
        "<fmt><b>w"  : the same codes with the weight-space unit gain applied per row (clipped [0.5, 2]), r2's rule
    plus the mean weight-space shrink <w,q>/<w,w> before the correction ("shrink_<fmt><b>").
NMSE: router-w^2 weighted expert output on HELD-OUT rows (te_rows), one group quantized, the other BF16.
16 experts per layer: 4 hottest by w^2 traffic + 12 random among experts with >= 32 held-out rows. Resumable.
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

from jang_tools.jangt import minitest as MT
from jang_tools.jangt import moe_encode as ME

CAND = {"gu": (0.5, 1.0), "dn": (0.0, 0.5, 1.0)}


def act(g, u):
    return g * mx.sigmoid(g) * u


def wgain(W: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-row weight-space unit gain <w,w>/<w,q> (clipped [0.5, 2]) and the mean shrink <w,q>/<w,w>."""
    ww = np.sum(W * W, 1); wq = np.sum(W * Q, 1)
    f = np.clip(np.where(wq > 0, ww / np.maximum(wq, 1e-30), 1.0), 0.5, 2.0)
    return f, float(np.mean(wq / np.maximum(ww, 1e-30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all"); ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--kbits", default="2,2.5,3"); ap.add_argument("--block", type=int, default=32)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh")); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian, TAU
    from n05.gptq_stable import quantize_group
    from jangtq2.format import h32
    mx.set_cache_limit(2 * 2 ** 30)
    from mimot.stage import Stage
    STG = Stage(a.stage, a.src); A = STG.args
    E = A.n_routed_experts; NL = A.num_hidden_layers
    moe_layers = [i for i in range(NL) if A.moe_layer_freq[i]]
    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else {}
    st = mx.load(a.stats)
    kbs = [int(float(k)) if float(k).is_integer() else float(k) for k in a.kbits.split(",")]
    layers = moe_layers if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    for L in layers:
        hf = Path(a.hess_dir) / f"L{L:02d}.safetensors"
        if str(L) in res or not hf.exists():
            continue
        tl = time.time(); b = f"model.layers.{L}.mlp.experts"
        HS = HessStore(str(hf), "gu"); pool = HS.pooled()
        HD = HessStore(str(hf), "dn"); poold = HD.pooled()
        ti = np.asarray(st[b + ".te_rows_topk_idx"]); tw = np.asarray(st[b + ".te_rows_topk_w"])
        tcount = np.bincount(ti.ravel(), minlength=E)
        okx = [int(e) for e in np.argsort(-HS.wsum) if tcount[e] >= 32]
        rng_e = np.random.default_rng(700 + L)
        ex = sorted(set(okx[:4]) | set(int(e) for e in rng_e.choice(okx[4:], a.experts - 4, replace=False)))
        rng = np.random.default_rng(10_000 + L)
        su = rng.choice([-1.0, 1.0], HS.n).astype(np.float32); sud = rng.choice([-1.0, 1.0], HD.n).astype(np.float32)   # = moe_encode
        cols = ME.layer_outlier_cols(HS.mean, HS.wsum, pool)
        W = {}
        for p in ("gate", "up", "down"):
            d_ = STG.expert_dense(L, f"{p}_proj", ex); mx.eval(d_)
            W[p] = [np.array(d_[i_]) for i_ in range(len(ex))]; del d_
        mx.clear_cache()
        Xte = st[b + ".te_rows"].astype(mx.float32)
        te = []
        for i, e in enumerate(ex):
            r, s = np.nonzero(ti == e)
            X = Xte[mx.array(r.astype(np.int32))]; w2 = mx.array((tw[r, s] ** 2).astype(np.float32))[:, None]
            Wg, Wu, Wd = (mx.array(W[p][i]) for p in ("gate", "up", "down"))
            a0 = act(X @ Wg.T, X @ Wu.T); y = a0 @ Wd.T; mx.eval(a0, y)
            te.append(dict(X=X, w2=w2, y=y, a0=a0, Wd=Wd))
        den = sum(float((t["w2"] * t["y"] ** 2).sum()) for t in te)

        def nmse_gu(Wgs, Wus):          # original-basis gate/up (f32 mx) per expert, down BF16
            return sum(float((t["w2"] * (act(t["X"] @ Wgs[i].T, t["X"] @ Wus[i].T) @ t["Wd"].T - t["y"]) ** 2).sum()) for i, t in enumerate(te)) / den

        def nmse_dn(Wds):
            return sum(float((t["w2"] * (t["a0"] @ Wds[i].T - t["y"]) ** 2).sum()) for i, t in enumerate(te)) / den

        def unrot(Wh):                   # JANGH dequant (rotated basis, (B,N,K)) -> original basis numpy per expert
            return [np.array(h32(Wh[i][None])[0]).astype(np.float64) for i in range(Wh.shape[0])]
        r_out = {"experts": ex, "outlier_cols": cols.tolist(), "m_min_trial": {}}
        # ---- m_min per group on JANGH-2 (held-out)
        Wg_s = mx.stack([mx.array(w) for w in W["gate"]]); Wu_s = mx.stack([mx.array(w) for w in W["up"]]); Wd_s = mx.stack([mx.array(w) for w in W["down"]])
        best = {}
        for g, cands in CAND.items():
            trial = {}
            for mm in cands:
                if g == "gu":
                    Hs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, mm, TAU["gu"]) for e in ex]
                    q = quantize_group([Wg_s, Wu_s], Hs, HS.mean[ex], (2,), True)
                    trial[mm] = nmse_gu([mx.array(x.astype(np.float32)) for x in unrot(q[2][0][3])], [mx.array(x.astype(np.float32)) for x in unrot(q[2][1][3])])
                else:
                    Hs = [hessian(HD.cov(e), HD.mean[e], HD.rows[e], poold, mm, TAU["dn"]) for e in ex]
                    q = quantize_group([Wd_s], Hs, HD.mean[ex], (2,), True)
                    trial[mm] = nmse_dn([mx.array(x.astype(np.float32)) for x in unrot(q[2][0][3])])
                del q
            best[g] = min(trial, key=trial.get); r_out["m_min_trial"][g] = {str(k): v for k, v in trial.items()}
        r_out["m_min"] = best
        Hgs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, best["gu"], TAU["gu"]) for e in ex]
        Hds = [hessian(HD.cov(e), HD.mean[e], HD.rows[e], poold, best["dn"], TAU["dn"]) for e in ex]
        # ---- JANGH gate_up / down, 2-4 bits, both gain rules
        q = quantize_group([Wg_s, Wu_s], Hgs, HS.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            G, U = unrot(q[bits][0][3]), unrot(q[bits][1][3])
            r_out[f"jh_gate_up{bits}"] = nmse_gu([mx.array(x.astype(np.float32)) for x in G], [mx.array(x.astype(np.float32)) for x in U])
            fg = [wgain(W["gate"][i], G[i]) for i in range(len(ex))]; fu = [wgain(W["up"][i], U[i]) for i in range(len(ex))]
            r_out[f"jh_gate_up{bits}w"] = nmse_gu([mx.array((G[i] * fg[i][0][:, None]).astype(np.float32)) for i in range(len(ex))],
                                                 [mx.array((U[i] * fu[i][0][:, None]).astype(np.float32)) for i in range(len(ex))])
            r_out[f"shrink_jh_gate_up{bits}"] = float(np.mean([x[1] for x in fg + fu]))
        del q
        qd = quantize_group([Wd_s], Hds, HD.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            D_ = unrot(qd[bits][0][3])
            r_out[f"jh_down{bits}"] = nmse_dn([mx.array(x.astype(np.float32)) for x in D_])
            fd = [wgain(W["down"][i], D_[i]) for i in range(len(ex))]
            r_out[f"jh_down{bits}w"] = nmse_dn([mx.array((D_[i] * fd[i][0][:, None]).astype(np.float32)) for i in range(len(ex))])
            r_out[f"shrink_jh_down{bits}"] = float(np.mean([x[1] for x in fd]))
        del qd
        # ---- JANGT gate_up
        preps = [MT.prep_hessian(Hg, su, cols) for Hg in Hgs]; Ts = [ME.ldl_feedback(pr[1], a.block) for pr in preps]
        n = len(ex)
        for kb in kbs:
            encs = ME.encode_batch(W["gate"] + W["up"], [su] * 2 * n, [cols] * 2 * n, preps * 2, Ts * 2, block=a.block, kbits=kb)
            G = [ME.dequant(encs[i], W["gate"][i].shape[1]) for i in range(n)]; U = [ME.dequant(encs[n + i], W["up"][i].shape[1]) for i in range(n)]
            r_out[f"jt_gate_up{kb}"] = nmse_gu([mx.array(x.astype(np.float32)) for x in G], [mx.array(x.astype(np.float32)) for x in U])
            fg = [wgain(W["gate"][i], G[i]) for i in range(n)]; fu = [wgain(W["up"][i], U[i]) for i in range(n)]
            r_out[f"jt_gate_up{kb}w"] = nmse_gu([mx.array((G[i] * fg[i][0][:, None]).astype(np.float32)) for i in range(n)],
                                               [mx.array((U[i] * fu[i][0][:, None]).astype(np.float32)) for i in range(n)])
            r_out[f"shrink_jt_gate_up{kb}"] = float(np.mean([x[1] for x in fg + fu]))
            r_out[f"jt_relH{kb}"] = float(np.median([x["rel_err_H"] for x in encs]))
        del preps, Ts
        # ---- JANGT down (column-RMS scaling + LS column refit + H unit gain, as moe_encode)
        cds = [MT.outlier_channels(Hd) for Hd in Hds]
        cns = [ME.col_rms_scales(W["down"][i], cds[i]) for i in range(n)]
        predd = [MT.prep_hessian(Hds[i] * np.outer(cns[i], cns[i]), sud, cds[i]) for i in range(n)]
        Tds = [ME.ldl_feedback(pr[1], 16) for pr in predd]
        for kb in kbs:
            encs = ME.encode_batch([W["down"][i] / cns[i][None, :] for i in range(n)], [sud] * n, cds, predd, Tds, block=16, kbits=kb)
            A1s = []
            for i in range(n):
                W0 = W["down"][i].astype(np.float64); A0 = ME.dequant(encs[i], W0.shape[1]) * cns[i][None, :]
                s_ = ME.col_refit(W0, A0, Hds[i], cds[i]); A1 = A0 * s_[None, :]; A1 = A1 * ME.unit_gain_rows(W0, A1, Hds[i])[:, None]
                A1s.append(A1)
            r_out[f"jt_down{kb}"] = nmse_dn([mx.array(x.astype(np.float32)) for x in A1s])
            fd = [wgain(W["down"][i], A1s[i]) for i in range(n)]
            r_out[f"jt_down{kb}w"] = nmse_dn([mx.array((A1s[i] * fd[i][0][:, None]).astype(np.float32)) for i in range(n)])
            r_out[f"shrink_jt_down{kb}"] = float(np.mean([x[1] for x in fd]))
        res[str(L)] = r_out
        tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(out)
        fmt = lambda k: f"{r_out[k]:.5f}"
        print(f"L{L:2d} m_min {best}  gu jt " + " ".join(fmt(f"jt_gate_up{kb}") + "/" + fmt(f"jt_gate_up{kb}w") for kb in kbs)
              + " | jh " + " ".join(fmt(f"jh_gate_up{b_}") + "/" + fmt(f"jh_gate_up{b_}w") for b_ in (2, 3, 4))
              + " || dn jt " + " ".join(fmt(f"jt_down{kb}") + "/" + fmt(f"jt_down{kb}w") for kb in kbs)
              + " | jh " + " ".join(fmt(f"jh_down{b_}") + "/" + fmt(f"jh_down{b_}w") for b_ in (2, 3, 4))
              + f" | shrink jt2 gu {r_out['shrink_jt_gate_up2']:.3f} dn {r_out['shrink_jt_down2']:.3f} jh2 gu {r_out['shrink_jh_gate_up2']:.3f}"
              + f"  ({time.time()-tl:.0f}s, total {(time.time()-t0)/60:.1f} min)", flush=True)
        del HS, HD, pool, poold, te, W, Xte; mx.clear_cache()
    print("MIMO CURVES DONE", flush=True)


if __name__ == "__main__":
    main()
