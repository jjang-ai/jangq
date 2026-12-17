"""Ornith-1.5-122B routed-expert encoder: MLX affine (g64) GPTQ + AWQ, batched over the experts of a layer (INTERNAL, 2026-10-17).

Port of boltt.encode_affine (Super-VL JANG_4M: bit-identical to the reference GPTQ, measured) to qwen3_5_moe experts.
Runs on erics-dgx-spark with MLX's CUDA backend (or on a Mac). Per MoE layer L (and the MTP layer):
  W_gate, W_up = experts.gate_up_proj[:, :I], [:, I:]  (E, I, D);  W_down = experts.down_proj (E, D, I)
  H_gu / H_dn = raw w^2-weighted second moments of each expert's input rebuilt from the capture-v3 Hessian file
AWQ (exact folds, alpha grid-searched with 0 = identity always scored; chosen on the routing-mass-weighted,
Hessian-weighted RTN error of a high-mass expert sample):
  * gate/up input = post_attention_layernorm output, shared by router, shared expert and all experts -> ONE scale s (D,)
    folded into the norm: n' = bf16((1+n)/s - 1); the REALIZED scale s_r = (1+n)/(1+n') (bf16 rounding compensated
    exactly) multiplies the columns of every consumer (experts here; router / shared expert / shared-expert gate in
    ornt.quant_ne, which reads awq/L##.safetensors);
  * down input a = silu(g) * u is linear in u -> per-expert scale s2 (E, I) folded into that expert's up rows (u / s2)
    and down columns (down * s2): exact.
GPTQ on the transformed W / H (H' = H / s s^T), errors guarded and reported in the ORIGINAL weight space; guards per
expert: rows < --min-ratio x d_in -> RTN; GPTQ H-weighted error >= RTN's -> RTN; non-finite -> RTN. --rtn = control.
Any bit width (MLX packs every width as a little-endian bit stream in uint32 words; verified for 2/3/4/5/6/8).
Output <out>/L##.safetensors | MTP.safetensors in MLX runtime naming:
  language_model.model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}   (MTP: mtp.layers.0.mlp.experts.e.*)
plus <out>/awq/<name>.safetensors {s_in_realized, norm_new, s2} and report.json. Resumable per file. MLX_ENABLE_TF32=0.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

GS = 64
MLX_LM = "language_model.model."


class BF16Source:
    """Tensors of the HF checkpoint as MLX arrays, read straight from the safetensors files (header parse + raw bytes;
    bf16 kept bit-exact via a uint16 view; no torch / float32 detour)."""
    DT = {"BF16": (np.uint16, "bf16"), "F32": (np.float32, None), "F16": (np.float16, None), "I64": (np.int64, None),
          "I32": (np.int32, None), "U8": (np.uint8, None)}

    def __init__(self, d):
        self.d = Path(d)
        self.wm = json.loads((self.d / "model.safetensors.index.json").read_text())["weight_map"]
        self.cfg = json.loads((self.d / "config.json").read_text())
        self.hdr = {}

    def _header(self, f):
        if f not in self.hdr:
            with open(self.d / f, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                self.hdr[f] = (json.loads(fh.read(n)), 8 + n)
        return self.hdr[f]

    def dtype(self, k) -> str:
        h, _ = self._header(self.wm[k]); return h[k]["dtype"]

    def get(self, k) -> mx.array:
        f = self.wm[k]; h, base = self._header(f); m = h[k]
        npdt, tag = self.DT[m["dtype"]]
        a0, a1 = m["data_offsets"]
        raw = np.fromfile(self.d / f, dtype=np.uint8, count=a1 - a0, offset=base + a0).view(npdt).reshape(m["shape"])
        x = mx.array(raw)
        return x.view(mx.bfloat16) if tag == "bf16" else x

    def release(self):
        pass


def rebuild_H(hf: dict, pre: str, e: int, iu) -> np.ndarray:
    """Raw second moment (k, k) float64 of expert e from the capture-v3 file ('gu' or 'dn')."""
    d = np.asarray(hf[f"{pre}_diag"][e], np.float64)
    k = d.shape[0]
    corr = np.zeros((k, k), np.float64)
    corr[iu[0], iu[1]] = np.asarray(hf[f"{pre}_tri"][e], np.float64) / 32767.0
    corr = corr + corr.T - np.diag(np.diag(corr))
    s = np.sqrt(d)
    C = corr * s[:, None] * s[None, :]
    top = np.asarray(hf[f"{pre}_top_idx"][e]); rows = np.asarray(hf[f"{pre}_top_rows"][e], np.float64)
    C[top, :] = rows; C[:, top] = rows.T
    mu = np.asarray(hf[f"{pre}_mean"][e], np.float64)
    return C + mu[:, None] * mu[None, :]


def hinv_chol(H: np.ndarray, damp: float = 0.01):
    """Upper Cholesky U of the damped inverse Hessian, U = J inv(chol(J H J)) J (boltt.encode_affine, measured equal to
    the textbook route to 6e-15). Dead channels get a tiny diagonal; damping ladder x10 on failure."""
    from scipy.linalg import lapack
    k = H.shape[0]
    H = H.copy()
    dead = np.diag(H) <= 0
    md = float(np.mean(np.diag(H)[~dead])) if (~dead).any() else 1.0
    H[dead, dead] = 1e-3 * md
    for dmp in (damp, damp * 10, damp * 100, damp * 1000):
        Hd = H.copy(); Hd[np.diag_indices(k)] += dmp * md
        Lp, info = lapack.dpotrf(np.ascontiguousarray(Hd[::-1, ::-1]), lower=1, clean=1)
        if info != 0:
            continue
        Li, info = lapack.dtrtri(Lp, lower=1)
        if info != 0 or not np.all(np.isfinite(Li)):
            continue
        return np.triu(np.tril(Li)[::-1, ::-1]), Hd, dmp, int(dead.sum())
    return None, None, None, int(dead.sum())


def pack(q: mx.array, bits: int) -> mx.array:
    """(..., K) integer codes -> MLX packing: little-endian contiguous bit stream in uint32 words (any width 2..8)."""
    K = q.shape[-1]
    assert (K * bits) % 32 == 0 and K % 32 == 0
    q = q.astype(mx.uint32).reshape(*q.shape[:-1], K // 32, 32)
    words = [mx.zeros(q.shape[:-1], dtype=mx.uint32) for _ in range(bits)]
    for i in range(32):
        o = i * bits; w, sh = o // 32, o % 32
        v = q[..., i]
        words[w] = words[w] | ((v << sh) & 0xFFFFFFFF)
        if sh + bits > 32:
            words[w + 1] = words[w + 1] | (v >> (32 - sh))
    return mx.stack(words, axis=-1).reshape(*q.shape[:-2], K * bits // 32)


def gptq_batch(W: mx.array, U: mx.array, bits: int, block: int = 128):
    """W (B, N, K) float32, U (B, K, K) float32 upper Cholesky of H^-1 -> codes (B, N, K) uint8, scales / biases
    (B, N, K/GS) float32. Column-sequential GPTQ, batched over B experts (== boltt.encode_affine.gptq_batch)."""
    B_, N, K = W.shape
    maxq = 2 ** bits - 1
    Q, S, Bb = [], [], []
    for b0 in range(0, K, block):
        b1 = min(b0 + block, K)
        W1 = W[:, :, b0:b1]
        Ub = U[:, b0:b1, b0:b1]
        Err, qs = [], []
        for i in range(b1 - b0):
            c = b0 + i
            if c % GS == 0:
                g = W1[:, :, i:i + GS].astype(mx.bfloat16).reshape(B_ * N, GS)
                _, s_, z_ = mx.quantize(g, group_size=GS, bits=bits)
                sg = s_.astype(mx.float32).reshape(B_, N); bg = z_.astype(mx.float32).reshape(B_, N)
                S.append(sg); Bb.append(bg)
            w = W1[:, :, i]
            q = mx.clip(mx.round((w - bg) / sg), 0, maxq)
            e = (w - (q * sg + bg)) / Ub[:, i, i][:, None]
            if i + 1 < b1 - b0:
                W1 = mx.concatenate([W1[:, :, : i + 1], W1[:, :, i + 1:] - e[:, :, None] * Ub[:, i, i + 1:][:, None, :]], axis=2)
            qs.append(q.astype(mx.uint8)); Err.append(e)
            if i % 16 == 15:
                mx.eval(W1, qs[-1])
        Q.append(mx.stack(qs, axis=2))
        if b1 < K:
            Eb = mx.stack(Err, axis=2)
            W = mx.concatenate([W[:, :, :b1], W[:, :, b1:] - Eb @ U[:, b0:b1, b1:]], axis=2)
        mx.eval(W, Q[-1])
    return mx.concatenate(Q, axis=2), mx.stack(S, axis=2), mx.stack(Bb, axis=2)


def rel_err(W0: np.ndarray, Wq: np.ndarray, H: np.ndarray, row_w: np.ndarray | None = None) -> float:
    D = Wq - W0
    rn = np.sum((D @ H) * D, axis=1); rd = np.sum((W0 @ H) * W0, axis=1)
    if row_w is not None:
        rn, rd = rn * row_w, rd * row_w
    return float(np.sqrt(max(rn.sum(), 0.0) / max(rd.sum(), 1e-30)))


def encode_proj(Ws: mx.array, hf, pre: str, rows: np.ndarray, bits: int, rtn_only: bool, min_ratio: float, chunk: int,
                label: str, col_scale: np.ndarray | None = None, row_w: np.ndarray | None = None, hfun=None):
    """Ws (E, N, K) bf16 (already AWQ-transformed) -> packed, scales, biases, per-expert methods, summary.
    hfun(e) -> raw second moment (K, K) overrides the expert's own capture Hessian (--hessian shrink: n05 recipe, pooled
    shrinkage) and then EVERY expert is GPTQ'd (no low-row RTN fallback; the never-worse guard still applies)."""
    E, N, K = Ws.shape
    q_r, s_r, b_r = mx.quantize(Ws.astype(mx.bfloat16).reshape(E * N, K), group_size=GS, bits=bits)
    W_rtn = mx.dequantize(q_r, s_r, b_r, group_size=GS, bits=bits).reshape(E, N, K)
    q_r, s_r, b_r = q_r.reshape(E, N, -1), s_r.reshape(E, N, -1), b_r.reshape(E, N, -1)
    mx.eval(q_r, s_r, b_r, W_rtn)
    if rtn_only:
        return q_r, s_r, b_r, ["rtn"] * E, {"method": "rtn"}
    iu = np.triu_indices(K)
    methods = ["rtn"] * E
    out_q, out_s, out_b = [q_r[e] for e in range(E)], [s_r[e] for e in range(E)], [b_r[e] for e in range(E)]
    errs_g, errs_r, damps = [], [], []
    from concurrent.futures import ThreadPoolExecutor
    for e0 in range(0, E, chunk):
        es = list(range(e0, min(E, e0 + chunk)))
        cand = es if hfun is not None else [e for e in es if rows[e] >= min_ratio * K]
        for e in es:
            if e not in cand:
                methods[e] = f"rtn (rows {int(rows[e])} < {min_ratio:g} x {K})"
        raw = {} if hfun is not None else {e: {s_: np.asarray(hf[f"{pre}_{s_}"][e]) for s_ in ("diag", "tri", "top_idx", "top_rows", "mean")} for e in cand}

        def prep(e):
            H = hfun(e) if hfun is not None else rebuild_H({f"{pre}_{s_}": v[None] for s_, v in raw[e].items()}, pre, 0, iu)
            if col_scale is not None:
                cs = col_scale[e].astype(np.float64); H = H / np.outer(cs, cs)
            return e, H, hinv_chol(H)
        with ThreadPoolExecutor(max_workers=int(os.environ.get("ORNT_CHOL_THREADS", "12"))) as ex:
            res = list(ex.map(prep, cand))
        del raw
        Us, Hs, ok = [], {}, []
        for e, H, (U, Hd, dmp, _) in res:
            if U is None:
                methods[e] = "rtn (H indefinite)"; continue
            Us.append(U.astype(np.float32)); Hs[e] = H; ok.append(e); damps.append(dmp)
        del res
        if not ok:
            continue
        Wc = mx.stack([Ws[e] for e in ok]).astype(mx.float32)
        Q, S, B = gptq_batch(Wc, mx.array(np.stack(Us)), bits)
        P = pack(Q, bits); Sb, Bb = S.astype(mx.bfloat16), B.astype(mx.bfloat16)
        Wq = mx.dequantize(P.reshape(len(ok) * N, -1), Sb.reshape(len(ok) * N, -1), Bb.reshape(len(ok) * N, -1),
                           group_size=GS, bits=bits).reshape(len(ok), N, K)
        ref = (Q.astype(mx.float32).reshape(len(ok), N, K // GS, GS) * Sb.astype(mx.float32)[..., None]
               + Bb.astype(mx.float32)[..., None]).reshape(len(ok), N, K)
        perr = float(mx.max(mx.abs(Wq.astype(mx.float32) - ref)).item())
        assert perr <= 1e-2 * float(mx.max(mx.abs(ref)).item()) + 1e-6, f"{label}: MLX packing mismatch {perr}"
        mx.eval(P, Sb, Bb, Wq)
        Wq_np = np.asarray(Wq.astype(mx.float32), np.float64)
        for n_, e in enumerate(ok):
            W0 = np.asarray(Ws[e].astype(mx.float32), np.float64)
            rw = row_w[e] if row_w is not None else None
            eg = rel_err(W0, Wq_np[n_], Hs[e], rw); er = rel_err(W0, np.asarray(W_rtn[e].astype(mx.float32), np.float64), Hs[e], rw)
            if not np.isfinite(eg) or eg >= er:
                methods[e] = f"rtn (gptq {eg:.4f} >= rtn {er:.4f})"; continue
            methods[e] = "gptq"; errs_g.append(eg); errs_r.append(er)
            out_q[e], out_s[e], out_b[e] = P[n_], Sb[n_], Bb[n_]
        del Wc, Q, S, B, P, Wq, Us, Hs; mx.clear_cache()
    summ = {"gptq": sum(m == "gptq" for m in methods), "rtn": sum(m != "gptq" for m in methods),
            "rtn_reasons": sorted({m for m in methods if m != "gptq"})[:8],
            "median_rel_err_H_gptq": float(np.median(errs_g)) if errs_g else None,
            "median_rel_err_H_rtn": float(np.median(errs_r)) if errs_r else None,
            "damps": {str(d): damps.count(d) for d in sorted(set(damps))}}
    return mx.stack(out_q), mx.stack(out_s), mx.stack(out_b), methods, summ


def fold_1p(n0: np.ndarray, s: np.ndarray):
    """(1+w) RMSNorm fold: n' = bf16((1+n)/s - 1), realized s_eff = (1+n)/(1+n'). A channel whose realized scale is not
    finite and positive (1+n == 0: Ornith zeroes hidden channel 0 in 31 post_attention_layernorms; or (1+n)/s rounding n'
    to exactly -1) keeps n' = n and s_eff = 1: its output is unchanged, and 0/0 or x/0 would put NaN / inf into every
    column the fold scales (2026-10-18)."""
    n_new = np.asarray(mx.array(((1.0 + n0) / s - 1.0).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32), np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_eff = (1.0 + n0) / (1.0 + n_new)
    bad = ~(np.isfinite(s_eff) & (s_eff > 0))
    n_new = np.where(bad, n0, n_new); s_eff = np.where(bad, 1.0, s_eff)
    return s_eff, n_new


def assert_refold(n0: np.ndarray, s: np.ndarray, n_stored: np.ndarray, what: str):
    """A stored fold (s_in_realized fp32, norm_new bf16) must reproduce under fold_1p. Compared as the runtime uses it,
    1 + n, to 1e-6: s is stored fp32, so near-zero n (|n| ~ 3e-6, Ornith L03) can land one bf16 step of n (6e-8) away,
    which no bf16 1 + n can represent (2026-10-18). Any real mismatch is >= one bf16 step of 1 + n (>= 2^-8)."""
    _, n2 = fold_1p(n0, s)
    d = np.abs((1.0 + n_stored) - (1.0 + n2)); tol = 1e-6 * np.abs(1.0 + n2)
    assert np.all(d <= tol), f"{what}: norm_new != refold at {np.flatnonzero(d > tol)[:8].tolist()} (max |d(1+n)| {d.max():.3g})"


def awq_norm(sx: np.ndarray, alpha: float) -> np.ndarray:
    sx = np.maximum(sx, 1e-3 * sx.max(axis=-1, keepdims=True))
    s_ = sx ** alpha
    return s_ / np.sqrt(s_.max(axis=-1, keepdims=True) * s_.min(axis=-1, keepdims=True))


def awq_search(Wlist, Hs: dict, wsum: np.ndarray, scale_fn, grid, bits: int):
    """alpha minimizing sum_e wsum_e * sum_W err(W diag(s)) under H / s s^T over the sample experts; Wlist = list of
    (E, N, K) arrays sharing the input (gate and up). alpha 0 = identity always scored (normalizer)."""
    es = sorted(Hs)
    errs = {}
    for al in sorted(set(grid) | {0.0}):
        tot = 0.0
        for e in es:
            s_ = scale_fn(e, al)
            Ht = mx.array((Hs[e] / np.outer(s_, s_)).astype(np.float32)); sm = mx.array(s_.astype(np.float32))[None, :]
            for Ws in Wlist:
                Wt = Ws[e].astype(mx.float32) * sm
                q, sc, bi = mx.quantize(Wt.astype(mx.bfloat16), group_size=GS, bits=bits)
                Dq = mx.dequantize(q, sc, bi, group_size=GS, bits=bits).astype(mx.float32) - Wt
                tot += float(wsum[e]) * float(mx.sum((Dq @ Ht) * Dq).item())
        errs[al] = tot
    best = min(grid, key=errs.get)
    return best, {str(k): v / max(errs[0.0], 1e-30) for k, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--hess-dir", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=4); ap.add_argument("--rtn", action="store_true")
    ap.add_argument("--min-ratio", type=float, default=4.0); ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--only", default="", help="comma list of targets (L00,L05,MTP) for a smoke run")
    ap.add_argument("--awq-grid", default="", help="e.g. 0,0.1,0.2,0.3,0.4,0.5 (needs --hess-dir; must contain 0)")
    ap.add_argument("--awq-sample", type=int, default=64)
    ap.add_argument("--hessian", choices=("own", "shrink"), default="own",
                    help="own: each expert's capture Hessian, RTN below --min-ratio rows; shrink: n05 recipe (pooled shrinkage, "
                         "m = tau/(rows+tau)), every expert GPTQ")
    ap.add_argument("--awq-from", default="", help="reuse another encode_affine run's awq/<name>.safetensors (identical folds)")
    a = ap.parse_args()
    grid = [float(x) for x in a.awq_grid.split(",")] if a.awq_grid else []
    assert not grid or (a.hess_dir and 0.0 in grid), "--awq-grid needs --hess-dir and must contain 0"
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    assert a.rtn or a.hess_dir, "GPTQ needs --hess-dir"
    mx.set_cache_limit(2 * 2 ** 30)
    src = BF16Source(a.src)
    tc = src.cfg["text_config"]
    L, E, I = tc["num_hidden_layers"], tc["num_experts"], tc["moe_intermediate_size"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "awq").mkdir(exist_ok=True)
    repf = out / "report.json"; rep = json.loads(repf.read_text()) if repf.exists() else {}
    targets = [(f"L{i:02d}", i) for i in range(L)] + [("MTP", None)]
    if a.only:
        want = set(a.only.split(","))
        targets = [t for t in targets if t[0] in want]
    t0 = time.time()
    for name, i in targets:
        f = out / f"{name}.safetensors"
        if f.exists():
            continue
        tl = time.time()
        hfile = Path(a.hess_dir) / (f"{name}.safetensors" if i is not None else "mtp_hess.safetensors") if a.hess_dir else None
        hf = mx.load(str(hfile)) if (hfile is not None and not (a.rtn and not grid)) else None
        rows = np.asarray(hf["rows"]) if hf is not None else None
        if i is not None:
            hp = f"model.language_model.layers.{i}."
            Wgu = src.get(hp + "mlp.experts.gate_up_proj")                       # (E, 2I, D)
            Wg, Wu = Wgu[:, :I], Wgu[:, I:]
            Wd = src.get(hp + "mlp.experts.down_proj")                           # (E, D, I)
            norm_key = hp + "post_attention_layernorm.weight"
            outp = f"{MLX_LM}layers.{i}.mlp.switch_mlp"
        else:
            hp = "mtp.layers.0."
            Wg = mx.stack([src.get(f"{hp}mlp.experts.{e}.gate_proj.weight") for e in range(E)])
            Wu = mx.stack([src.get(f"{hp}mlp.experts.{e}.up_proj.weight") for e in range(E)])
            Wd = mx.stack([src.get(f"{hp}mlp.experts.{e}.down_proj.weight") for e in range(E)])
            norm_key = hp + "post_attention_layernorm.weight"
            outp = None
        mx.eval(Wg, Wu, Wd); src.release()
        D = Wg.shape[2]
        tr_gu = tr_up = tr_dn = None; awq_meta = {}; grid_on = False
        if a.awq_from:                                                          # identical folds to another run
            zf = Path(a.awq_from) / "awq" / f"{name}.safetensors"
            z, zmeta = mx.load(str(zf), return_metadata=True)
            s_in = np.asarray(z["s_in_realized"], np.float64); s2 = np.asarray(z["s2"], np.float64)
            n0 = np.asarray(src.get(norm_key).astype(mx.float32), np.float64); src.release()
            n_st = np.asarray(z["norm_new"].astype(mx.float32), np.float64)
            assert_refold(n0, s_in, n_st, str(zf))
            sm = mx.array(s_in.astype(np.float32))[None, None, :]
            Wg = (Wg.astype(mx.float32) * sm).astype(mx.bfloat16)
            Wu = (Wu.astype(mx.float32) * sm / mx.array(s2.astype(np.float32))[:, :, None]).astype(mx.bfloat16)
            Wd = (Wd.astype(mx.float32) * mx.array(s2.astype(np.float32))[:, None, :]).astype(mx.bfloat16)
            mx.eval(Wg, Wu, Wd)
            cs_in = np.broadcast_to(s_in, (E, D))
            tr_gu = (cs_in, None); tr_up = (cs_in, s2 ** 2); tr_dn = (s2, None)
            mx.save_safetensors(str(out / "awq" / f"{name}.safetensors"), dict(z), metadata=zmeta)
            awq_meta = {"alpha_gu": float(zmeta["alpha_gu"]), "alpha_dn": float(zmeta["alpha_dn"]), "from": str(zf)}
            print(f"  AWQ {name}: reused from {zf} (alpha gu {zmeta['alpha_gu']}, dn {zmeta['alpha_dn']})", flush=True)
            grid_on = True
        elif grid:
            grid_on = True
            wsum = np.asarray(hf["wsum"], np.float64)
            m1 = np.asarray(hf["gu_diag"], np.float64) + np.asarray(hf["gu_mean"], np.float64) ** 2           # (E, D)
            m2 = np.asarray(hf["dn_diag"], np.float64) + np.asarray(hf["dn_mean"], np.float64) ** 2           # (E, I)
            sx1 = np.sqrt(np.maximum((wsum[:, None] * m1).sum(0) / max(wsum.sum(), 1e-30), 0))                 # (D,) shared
            sx2 = np.sqrt(np.maximum(m2, 0))
            samp = [int(e) for e in np.argsort(-wsum) if rows[e] >= a.min_ratio * D][: a.awq_sample]
            iu1, iu2 = np.triu_indices(D), np.triu_indices(I)
            H1s = {e: rebuild_H(hf, "gu", e, iu1) for e in samp}
            n0 = np.asarray(src.get(norm_key).astype(mx.float32), np.float64); src.release()

            def s_in_realized(al):
                if al == 0:
                    return np.ones(D), n0
                return fold_1p(n0, awq_norm(sx1, al))
            al1, e1 = awq_search([Wg, Wu], H1s, wsum, lambda e, al: s_in_realized(al)[0], grid, a.bits); del H1s
            H2s = {e: rebuild_H(hf, "dn", e, iu2) for e in samp}
            al2, e2 = awq_search([Wd], H2s, wsum, lambda e, al: awq_norm(sx2[e], al) if al > 0 else np.ones(I), grid, a.bits)
            del H2s
            if os.environ.get("ORNT_AWQ_FORCE"):                                # TEST ONLY: exercise the folds with a fixed alpha
                al1 = al2 = float(os.environ["ORNT_AWQ_FORCE"])
            s_in, n_new = s_in_realized(al1)
            s2 = awq_norm(sx2, al2) if al2 > 0 else np.ones_like(sx2)                                          # (E, I)
            sm = mx.array(s_in.astype(np.float32))[None, None, :]
            Wg = (Wg.astype(mx.float32) * sm).astype(mx.bfloat16)
            Wu = (Wu.astype(mx.float32) * sm / mx.array(s2.astype(np.float32))[:, :, None]).astype(mx.bfloat16)
            Wd = (Wd.astype(mx.float32) * mx.array(s2.astype(np.float32))[:, None, :]).astype(mx.bfloat16)
            mx.eval(Wg, Wu, Wd)
            cs_in = np.broadcast_to(s_in, (E, D))
            tr_gu = (cs_in, None); tr_up = (cs_in, s2 ** 2); tr_dn = (s2, None)      # up rows were / s2 -> row_w = s2^2
            mx.save_safetensors(str(out / "awq" / f"{name}.safetensors"),
                                {"s_in_realized": mx.array(s_in.astype(np.float32)), "norm_new": mx.array(n_new.astype(np.float32)).astype(mx.bfloat16),
                                 "s2": mx.array(s2.astype(np.float32))},
                                metadata={"alpha_gu": str(al1), "alpha_dn": str(al2), "norm_key": norm_key})
            awq_meta = {"alpha_gu": al1, "alpha_dn": al2, "search_rel_err_gu": e1, "search_rel_err_dn": e2, "sample_experts": len(samp)}
            print(f"  AWQ {name}: alpha gu {al1} (rel RTN err {e1[str(al1)]:.4f}), dn {al2} ({e2[str(al2)]:.4f})", flush=True)
        tens = {}
        # gate and up share the input Hessian: GPTQ treats rows independently under one H, so encoding [gate; up] stacked is
        # identical to encoding them apart and builds / factors each 3072^2 Hessian once instead of twice.
        Wgu = mx.concatenate([Wg, Wu], axis=1); del Wg, Wu
        rw_gu = None
        if grid_on:
            rw_gu = np.concatenate([np.ones((E, I)), s2 ** 2], axis=1)                 # up rows were / s2 -> row_w = s2^2
        hfuns = {"gu": None, "dn": None}
        if a.hessian == "shrink" and not a.rtn:
            from n05.hess_cpu import HessStore
            from n05.recipe import hessian as n05_hessian, TAU
            for pre_ in ("gu", "dn"):
                HSx = HessStore(str(hfile), pre_); poolx = HSx.pooled()
                hfuns[pre_] = (lambda HS_, P_, t_: (lambda e: n05_hessian(HS_.cov(e), HS_.mean[e], HS_.rows[e], P_, 0.0, t_)))(HSx, poolx, TAU[pre_])
        res_gu = encode_proj(Wgu, hf, "gu", rows, a.bits, a.rtn, a.min_ratio, a.chunk, f"{name}.gate_up",
                             col_scale=(tr_gu[0] if tr_gu is not None else None), row_w=rw_gu, hfun=hfuns["gu"])
        del Wgu
        Pgu, Sgu, Bgu, m_gu, summ_gu = res_gu
        split = {"gate_proj": (Pgu[:, :I], Sgu[:, :I], Bgu[:, :I]), "up_proj": (Pgu[:, I:], Sgu[:, I:], Bgu[:, I:])}
        for Ws, proj, pre, tr in ((None, "gate_proj", "gu", None), (None, "up_proj", "gu", None), (Wd, "down_proj", "dn", tr_dn)):
            if proj in split:
                P, S, B = split[proj]; methods, summ = m_gu, summ_gu
            else:
                cs, rw = tr if tr is not None else (None, None)
                P, S, B, methods, summ = encode_proj(Ws, hf, pre, rows, a.bits, a.rtn, a.min_ratio, a.chunk, f"{name}.{proj}",
                                                     col_scale=cs, row_w=rw, hfun=hfuns[pre])
            if outp is not None:
                tens.update({f"{outp}.{proj}.weight": P, f"{outp}.{proj}.scales": S, f"{outp}.{proj}.biases": B})
                key = f"{outp}.{proj}"
            else:
                for e in range(E):
                    m = f"mtp.layers.0.mlp.experts.{e}.{proj}"
                    tens.update({m + ".weight": P[e], m + ".scales": S[e], m + ".biases": B[e]})
                key = f"mtp.layers.0.mlp.experts.*.{proj}"
            rep[key] = {"bits": a.bits, "group_size": GS, **summ, **({"awq": awq_meta} if awq_meta else {})}
            print(f"  {key} {tuple(P.shape)} {a.bits}-bit: {json.dumps(summ)}", flush=True)
            mx.clear_cache()
        del Wd
        tmp = out / f".{name}.tmp.safetensors"
        meta = {"bits": str(a.bits), "group_size": str(GS), "method": ("rtn" if a.rtn else "gptq") + ("-shrink" if a.hessian == "shrink" else "")
                + ("+awq" if grid_on else "")}
        mx.save_safetensors(str(tmp), tens, metadata=meta)
        tmp.replace(f); repf.write_text(json.dumps(rep, indent=1))
        del tens, hf; mx.clear_cache()
        print(f"{name} done {time.time()-tl:.0f}s  total {(time.time()-t0)/60:.1f} min", flush=True)
    print("ENCODE-AFFINE DONE", flush=True)


if __name__ == "__main__":
    main()
