"""JANGHT expert encode for MiniMax-M3.1-Flash (INTERNAL, 2026-10-27, local-mac).

The DSV4.1 campaign's encoder (dsv41t/encode.py, same algorithm) with the MiniMax-M3.1 source: routed experts are
NVFP4 per expert (`language_model.model.layers.L.block_sparse_moe.experts.E.w{1,3,2}`), dequantized exactly to f32
(MLX nvfp4 dequant without the global scale, then / weight_global_scale: bit-equal to a spec dequant, 01-LOG stage 1a).
Stage files name the experts `layers.L.experts.{gate,up,down}_proj.jt_*`; the assembler maps them to bundle names.
Layers are the MoE layers 3..59; Hessians come from mm31t.capture (hess/L##.safetensors).

Original DSV4.1 notes follow.

Same algorithm as jang_tools.jangt.moe_encode / Allosaurus encode_q38t:
  - H128 + per-layer column signs;
  - per-row RMS normalization with a gain search;
  - block-LDL feedback from the per-expert Hessian (n05 recipe: pooled shrinkage + mu mu^T, w^2-weighted);
  - L=12 trellis, unit-gain row refit;
  - gate/up: layer-level outlier columns;
  - down: per-expert outlier columns, column-RMS scaling + LS column refit (jt_cs).
The source differs: routed experts are MXFP4 per expert (`layers.L.ffn.experts.E.w{1,3,2}`; DSpark
`mtp.S.ffn.experts.E.*`), dequantized exactly to f32. Widths come per (layer, gu|dn) unit from a plan
{"L": {"gu": K, "dn": K}}, K in {1, 1.5, 2, 2.5}.
Output per layer: <out>/L##.safetensors with layers.L.ffn.experts.{gate,up,down}_proj.jt_{packed,off,kbits,scale,su,
ocol,wout}(+jt_cs on down), plus <out>/L##.json (per-expert rel-H errors, gains, outliers, bytes, minutes).
DSpark stages encode as L = 40 + stage (source prefix mtp.stage, E = 128).
--measure: encode only a sample of experts at every K in --ks (curves; no stage file).

  MLX_ENABLE_TF32=0 JANGT_HB=128 JANGT_L=12 python -m dsv41t.encode --src SRC --hess DIR --plan plan.json --out DIR --layers 0-39
"""
from __future__ import annotations

import pathlib
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("JANGT_HB", "128"); os.environ.setdefault("JANGT_L", "12")
import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.expanduser("~/dsv41/code"))                       # jang_tools (jangt) + dsv41t.gpufactor
sys.path.insert(0, os.path.expanduser("~/dsv41/scripts"))                    # jt_patch (K = 1 / 1.5 units)
sys.path.insert(0, os.path.expanduser("~/dsv41/rt/jangq_main/jang_tools/jangh"))  # n05 (hess_cpu, recipe)
import jt_patch  # noqa: E402,F401  (K = 1 / 1.5 units; asserts HB=128, L=12)
from jang_tools.jangt import minitest as MT  # noqa: E402
from jang_tools.jangt import v2l as VL  # noqa: E402
from jang_tools.jangt import moe_encode as ME  # noqa: E402
from n05.hess_cpu import HessStore  # noqa: E402
from n05.recipe import hessian, TAU  # noqa: E402

GAINS = {1: (0.55, 0.65, 0.75, 0.85, 0.95, 1.05), 1.5: (0.7, 0.8, 0.9, 1.0, 1.1, 1.2), 2: ME.GAINS, 2.5: ME.GAINS}
SRC_MAT = {"gate": "w1", "up": "w3", "down": "w2"}


def kn(k):
    k = float(k)
    return int(k) if k.is_integer() else k


def src_prefix(L):
    return f"language_model.model.layers.{L}.block_sparse_moe.experts"


class NVFP4Experts:
    """One layer's routed experts from the source shards (lazy), dequantized per (expert, matrix) on request."""

    def __init__(self, root, L):
        root = Path(os.path.expanduser(root))
        idx = json.loads(pathlib.Path(root / "model.safetensors.index.json").read_text())["weight_map"]
        pre = src_prefix(L) + "."
        self.w = {}
        for f in sorted({f for k, f in idx.items() if k.startswith(pre)}):
            t = mx.load(str(root / f))
            self.w.update({k: v for k, v in t.items() if k.startswith(pre)})
        self.pre = pre

    def __call__(self, e, mat):
        b = f"{self.pre}{e}.{mat}."
        g = float(self.w[b + "weight_global_scale"].item())
        d = mx.dequantize(mx.view(self.w[b + "weight_packed"], mx.uint32), self.w[b + "weight_scale"], mode="nvfp4",
                          dtype=mx.float32)
        return np.array(d).astype(np.float64) / g


def prep_hessian_fast(Hx, su, cols, damp: float = 0.01):
    """minitest.prep_hessian with the same (Hr, U) result but U from n05.hess_cpu.upper_factor (one Cholesky of the
    order-reversed matrix + a triangular inverse, self-checked) instead of cholesky(inv(Hr)): ~3.5x fewer flops
    (inv 0.96 s + cholesky 0.39 s per 5120^2 expert measured on m5-max)."""
    from n05.hess_cpu import upper_factor
    K = Hx.shape[0]
    if len(cols):
        Hx = Hx.copy(); Hx[cols, :] = 0.0; Hx[:, cols] = 0.0
    Hr = MT.rot_hessian_np(Hx.astype(np.float64), su)
    Hr += damp * np.mean(np.diag(Hr)) * np.eye(K)
    return Hr, upper_factor(Hr)


def pooled_parallel(hs, pool, workers):
    """HessStore.pooled() split over threads (numpy releases the GIL in the big array ops)."""
    if hs._pool is not None:
        return hs._pool
    idx = [e for e in range(hs.E) if hs.wsum[e] > 0]
    parts = np.array_split(np.array(idx), workers)

    def part(ix):
        acc = np.zeros((hs.n, hs.n)); tot = 0.0
        for e in ix:
            acc += hs.wsum[e] * hs.cov(int(e)); tot += hs.wsum[e]
        return acc, tot
    res = list(pool.map(part, parts))
    acc = sum(r[0] for r in res); tot = sum(r[1] for r in res)
    hs._pool = acc / max(tot, 1e-300)
    return hs._pool


def rot_damp(Hx, su, cols, damp: float = 0.01):
    """minitest.prep_hessian without the factor: carve outlier columns, H128-rotate, damp. float64 numpy (workers)."""
    K = Hx.shape[0]
    if len(cols):
        Hx = Hx.copy(); Hx[cols, :] = 0.0; Hx[:, cols] = 0.0
    Hr = MT.rot_hessian_np(Hx.astype(np.float64), su)
    Hr += damp * np.mean(np.diag(Hr)) * np.eye(K)
    return Hr


def encode_batch_gpu(Ws, sus, colss, Hm, Tm, block, gains, kbits):
    """moe_encode.encode_batch with the rotated Hessians Hm [B,K,K] and feedback Tm [B,K,K] already on the GPU
    (float32, from gpufactor). Same gain search, trellis loop, unit-gain row refit and rel-H as the original."""
    B = len(Ws); N, K = Ws[0].shape; L = MT.LBITS
    Wn, rss, outs = [], [], []
    for W, sgn, cols in zip(Ws, sus, colss):
        W_out = W[:, cols].copy()
        if len(cols):
            W = W.copy(); W[:, cols] = 0.0
        Wr = MT.rot_rows_np(W.astype(np.float64), sgn)
        rs = np.sqrt((Wr ** 2).mean(1)) + 1e-12
        Wn.append((Wr / rs[:, None]).astype(np.float32)); rss.append(rs); outs.append((W_out, Wr))
    Wm = mx.array(np.stack(Wn))
    rng = np.random.default_rng(0); ridx = mx.array(rng.choice(N, min(64, N), replace=False).astype(np.int32))
    samp = Wm[:, ridx, :min(K, 512)].reshape(-1, min(K, 512)); errs = []
    for g in gains:
        start = mx.full((samp.shape[0],), 0xFFFFFFFF, dtype=mx.uint32); e = mx.zeros((samp.shape[0],))
        for b0 in range(0, samp.shape[1], block):
            tt = samp[:, b0:b0 + block] / g
            st, _ = VL.viterbi_rows(tt, start, 1.0, L, kbits); q = VL.values_of(st, g, L, kbits)
            e = e + mx.sum((samp[:, b0:b0 + block] - q) ** 2, axis=1); start = st[:, -1].astype(mx.uint32)
        errs.append(e.reshape(B, -1).sum(1))
    gsel = np.array(gains, np.float32)[np.argmin(np.array(mx.stack(errs)), axis=0)]
    grow = mx.array(np.repeat(gsel, N))[:, None]
    start = mx.full((B * N,), 0xFFFFFFFF, dtype=mx.uint32); all_states = []
    for b0 in range(0, K, block):
        b1 = b0 + block
        tgt = Wm[:, :, b0:b1].reshape(B * N, block)
        st, _ = VL.viterbi_rows(tgt / grow, start, 1.0, L, kbits)
        q = VL.values_of(st, 1.0, L, kbits) * grow
        if b1 < K:
            Eb = (tgt - q).reshape(B, N, block)
            Wm[:, :, b1:] = Wm[:, :, b1:] - Eb @ Tm[:, b0:b1, b1:]
        mx.eval(st, Wm)
        all_states.append(st); start = st[:, -1].astype(mx.uint32)
    states = np.array(mx.concatenate(all_states, axis=1)).astype(np.uint16).reshape(B, N, K // 2)
    res = []
    for b in range(B):
        packed = VL.pack_states(states[b], K, L, kbits)
        What = np.array(VL.values_of(mx.array(states[b]), float(gsel[b]), L, kbits)).astype(np.float64) * rss[b][:, None]
        Wr = outs[b][1]; Hb = Hm[b]
        Wf = mx.array(Wr.astype(np.float32)); Qf = mx.array(What.astype(np.float32))
        WH = Wf @ Hb; ww = mx.sum(WH * Wf, axis=1); wq = mx.sum(WH * Qf, axis=1)
        f = np.array(mx.where(wq > 0, ww / mx.maximum(wq, 1e-30), 1.0)).astype(np.float64)
        What = What * f[:, None]
        dW = mx.array((What - Wr).astype(np.float32)); num = mx.sum((dW @ Hb) * dW); den = mx.sum(WH * Wf)
        res.append({"packed": packed, "scale": (rss[b] * gsel[b] * f).astype(np.float32), "su": sus[b], "rel_err_H": float(num / den),
                    "gain": float(gsel[b]), "out_cols": colss[b], "out_w": outs[b][0].astype(np.float16), "kbits": kbits})
    return res


def dequant_np(enc, K):
    """moe_encode.dequant without MLX (safe in worker threads): packed trellis -> dense W, original basis, outliers set."""
    kb = enc.get("kbits", 2); L = MT.LBITS
    st = VL.unpack_states(enc["packed"], K, L, kb).astype(np.uint64)
    mu, isd = VL.code_stats(L, kb)
    p = ((st * np.uint64(VL.MULTS[kb])) & np.uint64(0xFFFFFFFF) & np.uint64(VL.MASK | (VL.MASK << 16))) | np.uint64(VL.ORB | (VL.ORB << 16))
    lo = (p & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = (p >> np.uint64(16)).astype(np.uint16).view(np.float16).astype(np.float64)
    v = np.stack([(lo - mu[0]) * isd[0], (hi - mu[1]) * isd[1]], axis=-1).reshape(st.shape[0], -1)
    Wr = v * enc["scale"].astype(np.float64)[:, None]
    N = Wr.shape[0]; h = MT.h32_matrix(MT.HB)
    W = (Wr.reshape(N, K // MT.HB, MT.HB) @ h).reshape(N, K) * enc["su"][None]
    if len(enc["out_cols"]):
        W[:, enc["out_cols"]] = enc["out_w"].astype(np.float64)
    return W


def post_dn(enc, Wd, cs0, Hd, cd):
    """Down: LS column refit + unit-gain rows + final rel-H, all in the original basis (CPU float64, no MLX).
    Outlier columns are exact fp16 values added outside the row scale (runtime epilogue): kept unscaled."""
    W0 = Wd.astype(np.float64); kin = W0.shape[1]
    A0 = dequant_np(enc, kin) * cs0[None, :]
    s_ = ME.col_refit(W0, A0, Hd, cd); cs = cs0 * s_
    f_ = ME.unit_gain_rows(W0, A0 * s_[None, :], Hd)
    enc["scale"] = (enc["scale"] * f_).astype(np.float32); enc["cs"] = cs.astype(np.float32)
    Wq = A0 * s_[None, :] * f_[:, None]
    if len(cd):
        Wq[:, cd] = A0[:, cd]
    dW = Wq - W0
    enc["rel_err_H_final"] = float(np.sum((dW @ Hd) * dW) / max(np.sum((W0 @ Hd) * W0), 1e-30))
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--hess", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--plan", help='json {"L": {"gu": K, "dn": K}}'); ap.add_argument("--layers", default="3-59")
    ap.add_argument("--m-min-gu", type=float, default=0.5); ap.add_argument("--m-min-dn", type=float, default=0.5)
    ap.add_argument("--measure", type=int, default=0, help="curves: encode this many sampled experts at every --ks")
    ap.add_argument("--ks", default="1,1.5,2,2.5"); ap.add_argument("--be", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="debug: encode only the first N experts (no stage file)")
    ap.add_argument("--cpu-factor", action="store_true", help="float64 CPU upper_factor instead of the GPU batch factor")
    ap.add_argument("--reuse", default=None, help="stage dir: copy a group (gu or dn) whose width already matches the plan")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "run with MLX_ENABLE_TF32=0"
    assert MT.HB == 128 and MT.LBITS == 12
    mx.set_cache_limit(2 * 2**30)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.plan).read_text()) if a.plan else {}
    layers = []
    for part in a.layers.split(","):
        lo, _, hi = part.partition("-"); layers += list(range(int(lo), int(hi or lo) + 1))

    src_layer = {}

    def W(L, e, p):
        if L not in src_layer:
            src_layer.clear(); src_layer[L] = NVFP4Experts(a.src, L)
        return src_layer[L](e, SRC_MAT[p]).astype(np.float32)

    for L in layers:
        tag = f"L{L:02d}"
        dst = out / (f"{tag}.measure.json" if a.measure else f"{tag}.safetensors")
        if dst.exists():
            print(f"{tag}: exists, skip", flush=True); continue
        t0 = time.time()
        hf = str(Path(a.hess).expanduser() / f"{tag}.safetensors")
        HS = {w: HessStore(hf, w) for w in ("gu", "dn")}
        with ThreadPoolExecutor(max_workers=a.workers) as pp:
            pooled = {w: pooled_parallel(HS[w], pp, a.workers) for w in HS}
        E = HS["gu"].E
        rng = np.random.default_rng(10_000 + L)
        su = {"gu": rng.choice([-1.0, 1.0], HS["gu"].n).astype(np.float32), "dn": rng.choice([-1.0, 1.0], HS["dn"].n).astype(np.float32)}
        cols_gu = ME.layer_outlier_cols(HS["gu"].mean, HS["gu"].wsum, pooled["gu"])
        if a.measure:
            ex = sorted(np.random.default_rng(7 + L).choice(E, a.measure, replace=False).tolist())
            ks = [kn(k) for k in a.ks.split(",")]
        else:
            ex = list(range(a.limit or E)); ks = None
            kgu, kdn = kn(plan[str(L)]["gu"]), kn(plan[str(L)]["dn"])
        reuse = {}
        if a.reuse and not a.measure and (Path(a.reuse).expanduser() / f"{tag}.json").exists():
            rj = json.loads((Path(a.reuse).expanduser() / f"{tag}.json").read_text())
            for g, k in (("gu", kgu), ("dn", kdn)):
                if float(rj["kbits"][g]) == float(k):
                    reuse[g] = rj
            if reuse:
                rsf = mx.load(str(Path(a.reuse).expanduser() / f"{tag}.safetensors"))
            if len(reuse) == 2:
                import shutil
                shutil.copy2(Path(a.reuse).expanduser() / f"{tag}.safetensors", dst); (out / f"{tag}.json").write_text(json.dumps(rj, indent=1))
                print(f"{tag}: both groups reused", flush=True); continue
        print(f"{tag}: E={E} gate/up outlier cols {cols_gu.tolist()} rows median {np.median(HS['gu'].rows):.0f} "
              f"min {HS['gu'].rows.min():.0f}  {'measure ' + str(ks) if ks else f'K gu {kgu} dn {kdn}'}  {time.time()-t0:.0f}s", flush=True)

        def hess_job(e):
            Hg = hessian(HS["gu"].cov(e), HS["gu"].mean[e], HS["gu"].rows[e], pooled["gu"], a.m_min_gu, TAU["gu"])
            if a.cpu_factor:
                pg = prep_hessian_fast(Hg, su["gu"], cols_gu); Tg = ME.ldl_feedback(pg[1], 32)
            else:
                pg = (rot_damp(Hg, su["gu"], cols_gu).astype(np.float32), None); Tg = None
            Hd = hessian(HS["dn"].cov(e), HS["dn"].mean[e], HS["dn"].rows[e], pooled["dn"], a.m_min_dn, TAU["dn"])
            cd = MT.outlier_channels(Hd)
            return e, pg, Tg, cd, Hd

        def dn_prep(Wd, cd, Hd):
            cdn = ME.col_rms_scales(Wd, cd)
            if a.cpu_factor:
                pd = prep_hessian_fast(Hd * np.outer(cdn, cdn), su["dn"], cd)
                return cdn, pd, ME.ldl_feedback(pd[1], 16)
            return cdn, (rot_damp(Hd * np.outer(cdn, cdn), su["dn"], cd).astype(np.float32), None), None

        def enc_layer(chunk, Wl, kgu, kdn):
            n = len(chunk)
            if "gu" in reuse:
                gu = [None] * (2 * n)
            elif a.cpu_factor:
                gu = ME.encode_batch(Wl["gate"] + Wl["up"], [su["gu"]] * 2 * n, [cols_gu] * 2 * n,
                                     [c[1] for c in chunk] * 2, [c[2] for c in chunk] * 2, block=32, kbits=kgu, gains=GAINS[kgu])
            else:
                Hm, Tm = Wl["_gpu_gu"]; ti = mx.array(list(range(n)) * 2)
                gu = encode_batch_gpu(Wl["gate"] + Wl["up"], [su["gu"]] * 2 * n, [cols_gu] * 2 * n, mx.take(Hm, ti, axis=0),
                                      mx.take(Tm, ti, axis=0), 32, GAINS[kgu], kgu)
            if "dn" in reuse:
                return {"gate": gu[:n], "up": gu[n:], "down": [None] * n}
            if a.cpu_factor:
                dn = ME.encode_batch([Wd / dp[0][None, :] for Wd, dp in zip(Wl["down"], Wl["_dnp"])], [su["dn"]] * n,
                                     [c[3] for c in chunk], [dp[1] for dp in Wl["_dnp"]], [dp[2] for dp in Wl["_dnp"]],
                                     block=16, kbits=kdn, gains=GAINS[kdn])
            else:
                Hm, Tm = Wl["_gpu_dn"]
                dn = encode_batch_gpu([Wd / dp[0][None, :] for Wd, dp in zip(Wl["down"], Wl["_dnp"])], [su["dn"]] * n,
                                      [c[3] for c in chunk], Hm, Tm, 16, GAINS[kdn], kdn)
            return {"gate": gu[:n], "up": gu[n:], "down": dn}

        res = {p: {"packed": [], "scale": [], "ocol": [], "wout": [], "k": [], "cs": []} for p in ("gate", "up", "down")}
        rep = {"layer": L, "m_min": {"gu": a.m_min_gu, "dn": a.m_min_dn}, "outlier_cols_gu": cols_gu.tolist(),
               "row_refit": "unit-gain", "colnorm_dn": True, "experts": {}}
        if not a.measure:
            rep["kbits"] = {"gu": kgu, "dn": kdn}
        meas = {}
        BE = a.be
        def collect(pend):
            """Finish a batch: wait for its down post jobs, then record every expert in order."""
            chunk, encs_by_k = pend
            for kk, encs in encs_by_k:
                encs["down"] = [f.result() if f is not None else None for f in encs["down"]]
                if a.measure:
                    for k_, c in enumerate(chunk):
                        d = meas.setdefault(str(kk), {})
                        d[str(c[0])] = {"gate": encs["gate"][k_]["rel_err_H"], "up": encs["up"][k_]["rel_err_H"],
                                        "down": encs["down"][k_]["rel_err_H_final"], "rows": float(HS["gu"].rows[c[0]]),
                                        "wsum": float(HS["gu"].wsum[c[0]])}
                    continue
                for k_, c in enumerate(chunk):
                    e = c[0]; r = {}
                    for p in ("gate", "up", "down"):
                        enc = encs[p][k_]
                        if enc is None:                                     # reused group: filled from the stage file
                            r[p] = reuse["gu" if p != "down" else "dn"]["experts"][str(e)][p]; continue
                        res[p]["packed"].append(enc["packed"]); res[p]["scale"].append(enc["scale"]); res[p]["k"].append(enc["kbits"])
                        res[p]["cs"].append(enc.get("cs", np.ones(enc["packed"].shape[0], np.float32)))
                        res[p]["ocol"].append(np.asarray(enc["out_cols"], np.int32)); res[p]["wout"].append(enc["out_w"])
                        r[p] = {"rel_err_H": enc.get("rel_err_H_final", enc["rel_err_H"]), "gain": enc["gain"], "n_out": int(len(enc["out_cols"]))}
                    r["dn_outlier_cols"] = c[3].tolist(); rep["experts"][str(e)] = r

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = [None] * len(ex); nxt = 0; pend = None
            for c0 in range(0, len(ex), BE):
                while nxt < min(len(ex), c0 + 2 * BE):
                    futs[nxt] = pool.submit(hess_job, ex[nxt]); nxt += 1
                te = time.time(); chunk = [futs[k].result() for k in range(c0, min(len(ex), c0 + BE))]
                Wl = {p: [W(L, c[0], p) for c in chunk] for p in ("gate", "up", "down")}
                Wl["_dnp"] = list(pool.map(lambda z: dn_prep(*z), [(Wd, c[3], c[4]) for Wd, c in zip(Wl["down"], chunk)]))
                if not a.cpu_factor:                                  # batched float32 GPU factorization (gpufactor)
                    from dsv41t.gpufactor import upper_factor_batch, ldl_feedback_batch
                    if "gu" not in reuse:
                        Hg = mx.array(np.stack([c[1][0] for c in chunk])); Ug = upper_factor_batch(Hg)
                        Wl["_gpu_gu"] = (Hg, ldl_feedback_batch(Ug, 32)); del Ug
                    if "dn" not in reuse:
                        Hd_ = mx.array(np.stack([dp[1][0] for dp in Wl["_dnp"]])); Ud = upper_factor_batch(Hd_)
                        Wl["_gpu_dn"] = (Hd_, ldl_feedback_batch(Ud, 16)); del Ud
                encs_by_k = []
                for kk in (ks or [None]):
                    encs = enc_layer(chunk, Wl, kgu if kk is None else kk, kdn if kk is None else kk)
                    encs["down"] = [None if enc is None else pool.submit(post_dn, enc, Wl["down"][i_], Wl["_dnp"][i_][0].copy(), chunk[i_][4], chunk[i_][3])
                                    for i_, enc in enumerate(encs["down"])]
                    encs_by_k.append((kk, encs))
                if pend is not None:
                    collect(pend)                                   # previous batch's CPU post overlapped this batch's GPU work
                pend = (chunk, encs_by_k)
                for k_ in range(c0, min(len(ex), c0 + BE)):
                    futs[k_] = None
                if c0 % 64 == 0:
                    print(f"{tag} experts {chunk[0][0]}-{chunk[-1][0]}: {(time.time()-te)/len(chunk):.2f}s/expert  {(time.time()-t0)/60:.1f} min", flush=True)
                del Wl; mx.clear_cache()
            if pend is not None:
                collect(pend)
        if a.measure:
            dst.write_text(json.dumps({"layer": L, "ks": [str(k) for k in ks], "experts": ex, "rel_H": meas,
                                       "outlier_cols_gu": cols_gu.tolist(), "minutes": (time.time() - t0) / 60}, indent=1))
            med = {k: {p: float(np.median([v[p] for v in d.values()])) for p in ("gate", "up", "down")} for k, d in meas.items()}
            print(f"{tag} MEASURE {json.dumps(med)}  {(time.time()-t0)/60:.1f} min", flush=True)
            continue
        if a.limit:
            (out / f"{tag}.limit{a.limit}.json").write_text(json.dumps(rep, indent=1))
            print(f"{tag} LIMIT {a.limit} done {(time.time()-t0)/60:.1f} min", flush=True); continue
        tens = {}
        for p in ("gate", "up", "down"):
            m = f"layers.{L}.experts.{p}_proj"
            if ("gu" if p != "down" else "dn") in reuse:
                for k in [k for k in rsf if k.startswith(m + ".")]:
                    tens[k] = rsf[k]
                continue
            words = [x.size for x in res[p]["packed"]]
            tens[m + ".jt_packed"] = mx.array(np.concatenate([x.ravel() for x in res[p]["packed"]]))
            tens[m + ".jt_off"] = mx.array(np.concatenate([[0], np.cumsum(words)]).astype(np.int64))
            tens[m + ".jt_kbits"] = mx.array(np.array(res[p]["k"], np.float32))
            if p == "down":
                tens[m + ".jt_cs"] = mx.array(np.stack(res[p]["cs"]).astype(np.float32))
            tens[m + ".jt_scale"] = mx.array(np.stack(res[p]["scale"]))
            tens[m + ".jt_su"] = mx.array(su["dn" if p == "down" else "gu"])
            nmax = max(1, max(len(c) for c in res[p]["ocol"]))
            oc = np.full((len(res[p]["ocol"]), nmax), -1, np.int32)
            wo = np.zeros((len(res[p]["ocol"]), res[p]["scale"][0].shape[0], nmax), np.float16)
            for i, (c, w) in enumerate(zip(res[p]["ocol"], res[p]["wout"])):
                oc[i, :len(c)] = c; wo[i, :, :len(c)] = w
            tens[m + ".jt_ocol"] = mx.array(oc); tens[m + ".jt_wout"] = mx.array(wo)
        mx.eval(list(tens.values()))
        tmp = out / f".{tag}.tmp.safetensors"; mx.save_safetensors(str(tmp), tens); tmp.replace(dst)
        errs = {p: float(np.median([v[p]["rel_err_H"] for v in rep["experts"].values()])) for p in ("gate", "up", "down")}
        rep["median_rel_err_H"] = errs; rep["minutes"] = (time.time() - t0) / 60
        rep["bytes"] = int(sum(v.nbytes for v in tens.values()))
        (out / f"{tag}.json").write_text(json.dumps(rep, indent=1))
        print(f"{tag} DONE {rep['minutes']:.1f} min  {rep['bytes']/2**30:.3f} GiB  median rel-H {errs}", flush=True)
        del res, tens, HS, pooled; mx.clear_cache()


if __name__ == "__main__":
    main()
