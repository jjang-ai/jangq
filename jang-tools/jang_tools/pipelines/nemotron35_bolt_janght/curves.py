"""Bolt error curves for the JANGHT allocator (INTERNAL, 2026-10-15). MLX_ENABLE_TF32=0, JANGT_HB=128, JANGT_L=12.

Port of mimot.curves (MiMo; itself glmt.curves / jang_tools.jangt.curves_jt2). Bolt experts are GATE-LESS relu2 in the
1024 latent: y = fc2(relu2(fc1(z))). The two encoder groups keep the MiMo names so the allocator / encoders / checker
read Bolt unchanged:
  "gu" / unit "L:gate_up" = fc1 (HF up_proj, (I, 1024)) — ONE matrix (no gate);
  "dn" / unit "L:down"    = fc2 (HF down_proj, (1024, I)).
Per layer: m_min of the JANGH Hessian recipe picked on JANGH-2 held-out NMSE, then held-out NMSE of JANGH 2/3/4 and
JANGT 2/2.5/3 for each group with the encoder's own scales ("<fmt><b>") and with the weight-space unit gain per row
("<fmt><b>w", GLM r2 rule) + the mean shrink. NMSE: router-w^2 weighted expert output (latent) on held-out rows, one
group quantized, the other BF16. 16 experts per layer: 4 hottest by w^2 traffic + 12 random with >= 32 held-out rows.
Resumable.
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

from boltt.model import SourceIndex, load_llm_config, PREFIX

CAND = {"gu": (0.5, 1.0), "dn": (0.0, 0.5, 1.0)}


def relu2(u):
    return mx.square(mx.maximum(u, 0))


def expert_dense(si: SourceIndex, L: int, proj: str, ex) -> list[np.ndarray]:
    """BF16 source expert matrices (float32 numpy) — proj 'up' (fc1, (I, latent)) or 'down' (fc2, (latent, I))."""
    return [np.array(si.get(f"{PREFIX}backbone.layers.{L}.mixer.experts.{e}.{proj}_proj.weight").astype(mx.float32)) for e in ex]


def wgain(W: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, float]:
    ww = np.sum(W * W, 1); wq = np.sum(W * Q, 1)
    f = np.clip(np.where(wq > 0, ww / np.maximum(wq, 1e-30), 1.0), 0.5, 2.0)
    return f, float(np.mean(wq / np.maximum(ww, 1e-30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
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
    cfg = load_llm_config(a.src); bc = cfg["block_configs"]
    si = SourceIndex(a.src)
    moe_layers = [i for i, b in enumerate(bc) if b["block_type"] == "moe"]
    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else {}
    st = mx.load(a.stats)
    kbs = [int(float(k)) if float(k).is_integer() else float(k) for k in a.kbits.split(",")]
    layers = moe_layers if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    for L in layers:
        hf = Path(a.hess_dir) / f"L{L:02d}.safetensors"
        if str(L) in res or not hf.exists():
            continue
        tl = time.time(); b = f"backbone.layers.{L}.mixer.experts"; E = bc[L]["n_routed_experts"]
        HS = HessStore(str(hf), "gu"); pool = HS.pooled()
        HD = HessStore(str(hf), "dn"); poold = HD.pooled()
        ti = np.asarray(st[b + ".te_rows_topk_idx"]); tw = np.asarray(st[b + ".te_rows_topk_w"])
        tcount = np.bincount(ti.ravel(), minlength=E)
        okx = [int(e) for e in np.argsort(-HS.wsum) if tcount[e] >= 32]
        rng_e = np.random.default_rng(700 + L)
        ex = sorted(set(okx[:4]) | set(int(e) for e in rng_e.choice(okx[4:], a.experts - 4, replace=False)))
        rng = np.random.default_rng(10_000 + L)
        su = rng.choice([-1.0, 1.0], HS.n).astype(np.float32); sud = rng.choice([-1.0, 1.0], HD.n).astype(np.float32)   # = encode
        cols = ME.layer_outlier_cols(HS.mean, HS.wsum, pool)
        W = {"up": expert_dense(si, L, "up", ex), "down": expert_dense(si, L, "down", ex)}; si.release()
        Xte = st[b + ".te_rows"].astype(mx.float32)
        te = []
        for i, e in enumerate(ex):
            r, s = np.nonzero(ti == e)
            X = Xte[mx.array(r.astype(np.int32))]; w2 = mx.array((tw[r, s] ** 2).astype(np.float32))[:, None]
            Wu, Wd = mx.array(W["up"][i]), mx.array(W["down"][i])
            a0 = relu2(X @ Wu.T); y = a0 @ Wd.T; mx.eval(a0, y)
            te.append(dict(X=X, w2=w2, y=y, a0=a0, Wd=Wd))
        den = sum(float((t["w2"] * t["y"] ** 2).sum()) for t in te)

        def nmse_gu(Wus):
            return sum(float((t["w2"] * (relu2(t["X"] @ Wus[i].T) @ t["Wd"].T - t["y"]) ** 2).sum()) for i, t in enumerate(te)) / den

        def nmse_dn(Wds):
            return sum(float((t["w2"] * (t["a0"] @ Wds[i].T - t["y"]) ** 2).sum()) for i, t in enumerate(te)) / den

        def unrot(Wh):
            return [np.array(h32(Wh[i][None])[0]).astype(np.float64) for i in range(Wh.shape[0])]
        f32 = lambda xs: [mx.array(np.asarray(x).astype(np.float32)) for x in xs]
        r_out = {"experts": ex, "outlier_cols": cols.tolist(), "m_min_trial": {}}
        Wu_s = mx.stack([mx.array(w) for w in W["up"]]); Wd_s = mx.stack([mx.array(w) for w in W["down"]])
        best = {}
        for g, cands in CAND.items():
            trial = {}
            for mm in cands:
                if g == "gu":
                    Hs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, mm, TAU["gu"]) for e in ex]
                    q = quantize_group([Wu_s], Hs, HS.mean[ex], (2,), True)
                    trial[mm] = nmse_gu(f32(unrot(q[2][0][3])))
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
        # ---- JANGH fc1 / fc2, 2-4 bits, both gain rules
        q = quantize_group([Wu_s], Hgs, HS.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            U = unrot(q[bits][0][3])
            r_out[f"jh_gate_up{bits}"] = nmse_gu(f32(U))
            fu = [wgain(W["up"][i], U[i]) for i in range(n)]
            r_out[f"jh_gate_up{bits}w"] = nmse_gu(f32([U[i] * fu[i][0][:, None] for i in range(n)]))
            r_out[f"shrink_jh_gate_up{bits}"] = float(np.mean([x[1] for x in fu]))
        del q
        qd = quantize_group([Wd_s], Hds, HD.mean[ex], (2, 3, 4), True)
        for bits in (2, 3, 4):
            D_ = unrot(qd[bits][0][3])
            r_out[f"jh_down{bits}"] = nmse_dn(f32(D_))
            fd = [wgain(W["down"][i], D_[i]) for i in range(n)]
            r_out[f"jh_down{bits}w"] = nmse_dn(f32([D_[i] * fd[i][0][:, None] for i in range(n)]))
            r_out[f"shrink_jh_down{bits}"] = float(np.mean([x[1] for x in fd]))
        del qd
        # ---- JANGT fc1
        preps = [MT.prep_hessian(Hg, su, cols) for Hg in Hgs]; Ts = [ME.ldl_feedback(pr[1], a.block) for pr in preps]
        for kb in kbs:
            encs = ME.encode_batch(W["up"], [su] * n, [cols] * n, preps, Ts, block=a.block, kbits=kb)
            U = [ME.dequant(encs[i], W["up"][i].shape[1]) for i in range(n)]
            r_out[f"jt_gate_up{kb}"] = nmse_gu(f32(U))
            fu = [wgain(W["up"][i], U[i]) for i in range(n)]
            r_out[f"jt_gate_up{kb}w"] = nmse_gu(f32([U[i] * fu[i][0][:, None] for i in range(n)]))
            r_out[f"shrink_jt_gate_up{kb}"] = float(np.mean([x[1] for x in fu]))
            r_out[f"jt_relH{kb}"] = float(np.median([x["rel_err_H"] for x in encs]))
        del preps, Ts
        # ---- JANGT fc2 (column-RMS scaling + LS column refit + H unit gain, as moe_encode)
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
            r_out[f"jt_down{kb}"] = nmse_dn(f32(A1s))
            fd = [wgain(W["down"][i], A1s[i]) for i in range(n)]
            r_out[f"jt_down{kb}w"] = nmse_dn(f32([A1s[i] * fd[i][0][:, None] for i in range(n)]))
            r_out[f"shrink_jt_down{kb}"] = float(np.mean([x[1] for x in fd]))
        res[str(L)] = r_out
        tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(out)
        fmt = lambda k: f"{r_out[k]:.5f}"
        print(f"L{L:2d} E={E} I={bc[L]['moe_intermediate_size']} m_min {best}  fc1 jt " + " ".join(fmt(f"jt_gate_up{kb}") + "/" + fmt(f"jt_gate_up{kb}w") for kb in kbs)
              + " | jh " + " ".join(fmt(f"jh_gate_up{b_}") + "/" + fmt(f"jh_gate_up{b_}w") for b_ in (2, 3, 4))
              + " || fc2 jt " + " ".join(fmt(f"jt_down{kb}") + "/" + fmt(f"jt_down{kb}w") for kb in kbs)
              + " | jh " + " ".join(fmt(f"jh_down{b_}") + "/" + fmt(f"jh_down{b_}w") for b_ in (2, 3, 4))
              + f"  ({time.time()-tl:.0f}s, total {(time.time()-t0)/60:.1f} min)", flush=True)
        del HS, HD, pool, poold, te, W, Xte; mx.clear_cache()
    print("BOLT CURVES DONE", flush=True)


if __name__ == "__main__":
    main()
