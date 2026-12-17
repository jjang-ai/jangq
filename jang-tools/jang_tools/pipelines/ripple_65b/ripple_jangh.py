"""Ripple-65B JANGH2 encoder (INTERNAL, 2026-11-06): FFN gate/up/down in JANGH (Hadamard-32 over the input axis, odd-cubic codebook, one fp16 scale
per output row), everything else taken from an encoded affine arm. MLX_ENABLE_TF32=0. Runs with the vMLX root on sys.path (--vmlx) so the codebook,
rotation and bit packing are the runtime's own (vmlx_engine.jangh.format), and every encoded module is run once through the runtime TQLinear.

Per decoder layer L not in --affine-layers:
  attention, its norms, value_res_lambda, post norms ... the base arm's tensors as encoded (GPTQ/imatrix affine, no attention fold)
  pre_feedforward_layernorm ............................ SOURCE bf16: the base arm folded AWQ into it for its affine gate/up; JANGH rotates instead
  gate/up (mlp_in, K 5120) ............................. rotated H from the local capture, act order by the rotated diagonal (most active first),
                                                         Cholesky factor of the permuted H here
  down (mlp_down_in, K 40960) .......................... the pod's U_h32act factor and perm (same rotation, same act order, damp 0.01 of the mean
                                                         diagonal); H for the scale refit is rebuilt from U as (U^T U)^-1, checked by trace against the
                                                         local diagonal: trace(R H R) = trace(H) and damping adds damp * trace
Method per module, OUT OF SAMPLE on heldout_rows_bal (E||(W_hat - W) x||^2 in the natural basis): RTN (least-squares row scale) or GPTQ (column
error feedback through U, then the exact H-weighted scale refit). GPTQ overfits at 2 bits on other models, so it is kept only where it wins there.
Unit gain per row, <w,w>/<w,q> in the rotated basis clipped to [0.5, 2] (the scale-shrinkage correction), is stored beside the raw scale; whether to
fold it is decided end to end (eval --jh-gain). Its held-out error is recorded too.
Layers in --affine-layers take the base arm's whole file (affine FFN, its fold): the super-weight escape hatch, chosen from jangh2_scan.json.

Output <out>/L##.safetensors: the base tensors + <path>.tq2_packed (1, N, K*bits/32) uint32, <path>.tq2_scales_raw (1, N) f32, <path>.tq2_gain (1, N) f32;
metadata {"bits": affine modules, "jangh": {path: {bits, rotation, method}}, "awq"}; head.safetensors copied from the base; report.json. Resumable per file.
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ornt.encode_affine import BF16Source  # noqa: E402
from ripple_encode import unpack_triu, rerr  # noqa: E402

ROOT = Path(os.environ.get("RIPPLE_ROOT", "/path/to/ripple65b"))
SRC = ROOT / "source/Ripple-65B-Preview"
CAL = ROOT / "capture/calib"
FFN = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def upper_from_triu(path: Path, K: int) -> np.ndarray:
    """numpy.triu_indices-order float32 file -> dense upper-triangular (K, K), row by row (no index arrays)."""
    a = np.fromfile(path, dtype=np.float32)
    assert a.size == K * (K + 1) // 2, (a.size, K)
    U = np.zeros((K, K), dtype=np.float32); o = 0
    for i in range(K):
        n = K - i; U[i, i:] = a[o:o + n]; o += n
    return U


def hinv_upper(H: mx.array, damp: float) -> mx.array:
    """Upper U with (H + damp * mean(diag) I)^-1 = U^T U. H (K, K) float32."""
    K = H.shape[-1]
    d = mx.mean(mx.diagonal(H))
    Hd = H + damp * d * mx.eye(K)
    L = mx.linalg.cholesky(Hd, stream=mx.cpu)
    Li = mx.linalg.tri_inv(L, upper=False, stream=mx.cpu)
    return mx.transpose(mx.linalg.cholesky(Li.T @ Li, stream=mx.cpu))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="encoded affine arm (L##.safetensors + head.safetensors)")
    ap.add_argument("--out", required=True); ap.add_argument("--vmlx", required=True)
    ap.add_argument("--factors", default=str(CAL / "factors_h32act")); ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--affine-layers", default=""); ap.add_argument("--only", default=""); ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--methods", default="rtn,gptq"); ap.add_argument("--wait-factors", action="store_true", help="wait for each layer's L##.ok")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    sys.path.insert(0, a.vmlx)
    from vmlx_engine.jangh.format import codebook, nearest_level, pack_bitstream, h32, h32_both
    from vmlx_engine.jangh.dense import TQLinear
    mx.set_cache_limit(4 * 2 ** 30)
    bits = a.bits; cb = mx.array(codebook(bits))
    methods = a.methods.split(","); assert set(methods) <= {"rtn", "gptq"} and methods
    affine = {int(x) for x in a.affine_layers.split(",") if x}
    only = {int(x) for x in a.only.split(",") if x} if a.only else None
    src = BF16Source(SRC); NL = src.cfg["num_hidden_layers"]
    base, out, fac = Path(a.base), Path(a.out), Path(a.factors); out.mkdir(parents=True, exist_ok=True)
    repf = out / "report.json"; rep = json.loads(repf.read_text()) if repf.exists() else {}
    rep["_run"] = {"base": str(base), "bits": bits, "rotation": "hadamard32", "codebook": [float(x) for x in codebook(bits)], "damp": a.damp, "methods": methods,
                   "affine_layers": sorted(affine), "selection": "out of sample on heldout_rows_bal", "factors": str(fac), "vmlx": a.vmlx}

    def rtn_rows(Wr):
        """Least-squares row scale alternating with nearest level (JANGH encode)."""
        s = mx.maximum(mx.sqrt(mx.mean(Wr * Wr, axis=-1, keepdims=True)), 1e-12)
        for _ in range(6):
            c = cb[nearest_level(Wr / s, cb)]
            s = mx.maximum(mx.sum(Wr * c, axis=-1, keepdims=True) / mx.maximum(mx.sum(c * c, axis=-1, keepdims=True), 1e-20), 1e-12)
        return nearest_level(Wr / s, cb), s[..., 0]

    def gptq_rows(Wp, Hp, U, block=128):
        """Wp (N, K) rotated + permuted, Hp the same basis, U upper with Hp_damped^-1 = U^T U. Codes in that column order, refit scale."""
        N, K = Wp.shape
        _, s = rtn_rows(Wp); s = s[:, None]
        Q = mx.zeros((N, K), dtype=mx.uint8); Wc = Wp
        for b0 in range(0, K, block):
            b1 = min(b0 + block, K); Wb = Wc[:, b0:b1]; Ub = U[b0:b1, b0:b1]; errs, qs = [], []
            ar = mx.arange(b1 - b0)
            for j in range(b1 - b0):
                w = Wb[:, j]; q = nearest_level(w / s[:, 0], cb)
                e = (w - cb[q] * s[:, 0]) / Ub[j, j]
                Wb = Wb - e[:, None] * (Ub[j, :] * (ar > j))[None, :]
                errs.append(e); qs.append(q)
            E_ = mx.stack(errs, axis=-1); Q[:, b0:b1] = mx.stack(qs, axis=-1)
            if b1 < K:
                Wc = mx.concatenate([Wc[:, :b1], Wc[:, b1:] - E_ @ U[b0:b1, b1:]], axis=-1)
            mx.eval(Q, Wc)
        C = cb[Q]
        num = mx.sum((Wp @ Hp) * C, axis=-1); den = mx.maximum(mx.sum((C @ Hp) * C, axis=-1), 1e-20)
        return Q, mx.maximum(num / den, 1e-12)

    def deq_nat(Q, s):
        """Codes (natural column order, rotated basis) + raw scale -> natural-basis weight the runtime computes (fp16 scale)."""
        return h32(cb[Q] * s.astype(mx.float16).astype(mx.float32)[:, None])

    def encode_module(key, W, Hp, U, perm, X):
        """W (N, K) float32 natural basis; Hp the rotated H in act order (perm), U its damped inverse factor; X held-out rows (natural basis)."""
        t = time.time(); Wr = h32(W); inv = mx.argsort(perm)
        base_e = max(rerr(W, X), 1e-30); cand = {}
        if "rtn" in methods:
            Q, s = rtn_rows(Wr); mx.eval(Q, s); cand["rtn"] = (Q, s)
        if "gptq" in methods:
            Qp, s = gptq_rows(Wr[:, perm], Hp, U); Q = mx.array(np.asarray(Qp[:, inv]).astype(np.uint8)); mx.eval(Q, s); cand["gptq"] = (Q, s); del Qp
        r = {"bits": bits, "rows": int(W.shape[0]), "K": int(W.shape[1])}
        for m, (Q, s) in cand.items():
            r[f"rel_{m}"] = (rerr(deq_nat(Q, s) - W, X) / base_e) ** 0.5
        choice = min(cand, key=lambda m: r[f"rel_{m}"]); Q, s = cand[choice]
        Wh = cb[Q] * s.astype(mx.float16).astype(mx.float32)[:, None]               # rotated basis
        ww, wq = mx.sum(Wr * Wr, axis=-1), mx.sum(Wr * Wh, axis=-1)
        gain = mx.clip(mx.where(wq > 0, ww / mx.maximum(wq, 1e-30), 1.0), 0.5, 2.0)
        r["rel_gain"] = (rerr(deq_nat(Q, s * gain) - W, X) / base_e) ** 0.5
        sf = np.asarray(s.astype(mx.float16).astype(mx.float32)); med = float(np.median(sf))
        r.update({"method": choice, "mean_gain": float(mx.mean(gain).item()), "min_scale_ratio_to_median": float(sf.min() / med), "seconds": round(time.time() - t, 1)})
        assert np.isfinite(sf).all() and sf.min() > 0, f"{key}: bad scale"
        packed = pack_bitstream(Q.astype(mx.uint32), bits)[None]; mx.eval(packed)
        # runtime round trip: the vMLX TQLinear on held-out rows against x W_hat^T
        lin = TQLinear(W.shape[1], W.shape[0], bits, "hadamard32")
        lin.tq2_packed = packed; lin.tq2_scales = s.astype(mx.float16)[None]
        xs = X[:64].astype(mx.bfloat16)
        y = lin(xs).astype(mx.float32); y0 = xs.astype(mx.float32) @ deq_nat(Q, s).T
        r["runtime_rel"] = float(mx.linalg.norm(y - y0).item() / max(mx.linalg.norm(y0).item(), 1e-30))
        assert r["runtime_rel"] < 1e-2, f"{key}: runtime TQLinear differs from the encode ({r['runtime_rel']:.3g})"
        print(f"  {key} jh{bits} {choice} rel-oos " + " ".join(f"{m} {r[f'rel_{m}']:.4f}" for m in cand) + f" gain {r['rel_gain']:.4f}"
              f" minscale/med {r['min_scale_ratio_to_median']:.3f} runtime {r['runtime_rel']:.1e} {r['seconds']}s", flush=True)
        return {key + ".tq2_packed": packed, key + ".tq2_scales_raw": s.astype(mx.float32)[None], key + ".tq2_gain": gain.astype(mx.float32)[None]}, r

    def save(fname, tens, meta):
        tmp = out / f".{fname}.tmp.safetensors"
        mx.save_safetensors(str(tmp), tens, metadata={k: json.dumps(v) for k, v in meta.items()})
        tmp.replace(out / fname); repf.write_text(json.dumps(rep, indent=1))

    t0 = time.time()
    for L in range(NL):
        fname = f"L{L:02d}.safetensors"
        if (out / fname).exists() or (only is not None and L not in only):
            continue
        if L in affine:
            shutil.copy2(base / fname, out / fname); rep[f"L{L:02d}"] = {"ffn": "affine from base"}; repf.write_text(json.dumps(rep, indent=1))
            print(f"L{L:02d} affine FFN kept from the base", flush=True); continue
        ok = fac / f"L{L:02d}.ok"
        while a.wait_factors and not ok.exists():
            time.sleep(60)
        assert ok.exists(), f"factor for L{L} not pulled"
        tl = time.time(); hp = f"model.layers.{L}."
        d, meta = mx.load(str(base / fname), return_metadata=True)
        bmap = json.loads(meta["bits"]); awq = json.loads(meta.get("awq", "{}")); awq.pop("mlp_in", None)
        tens = {k: v for k, v in d.items() if not any(k.startswith(hp + m + ".") for m in FFN)}
        tens[hp + "pre_feedforward_layernorm.weight"] = src.get(hp + "pre_feedforward_layernorm.weight")
        bmap = {k: v for k, v in bmap.items() if not any(k == hp + m for m in FFN)}
        Dn = mx.load(str(CAL / f"dense_nodown/{fname}")); Rows = mx.load(str(CAL / f"heldout_rows_bal/{fname}"))
        jh, lrep = {}, {}

        # gate / up: rotated H here
        H = mx.array(unpack_triu(Dn["mlp_in.H_triu"], 5120).astype(np.float32))
        Hr = h32_both(H); perm = mx.argsort(-mx.diagonal(Hr)); Hp = Hr[perm][:, perm]; U = hinv_upper(Hp, a.damp); mx.eval(Hp, perm, U); del H, Hr
        X = Rows["mlp_in.rows_bf16"].astype(mx.float32)
        for m in ("mlp.gate_proj", "mlp.up_proj"):
            t, r = encode_module(hp + m, src.get(hp + m + ".weight").astype(mx.float32), Hp, U, perm, X)
            tens.update(t); lrep[m] = r; jh[hp + m] = {"bits": bits, "rotation": "hadamard32", "method": r["method"]}
        del Hp, U, X; mx.clear_cache()

        # down: the pod's factor in the rotated, act-ordered basis
        K = 40960
        fmeta = json.loads((fac / f"L{L:02d}.json").read_text())
        perm = mx.array(np.fromfile(fac / f"L{L:02d}.perm.i32", dtype=np.int32))
        assert sorted(np.asarray(perm).tolist()) == list(range(K)), f"L{L}: perm is not a permutation"
        U = mx.array(upper_from_triu(fac / f"L{L:02d}.U.f32", K))
        Ui = mx.linalg.tri_inv(U, upper=True, stream=mx.cpu); mx.eval(Ui)
        Hp = Ui @ Ui.T; mx.eval(Hp); del Ui; mx.clear_cache()                       # damped H, permuted rotated basis
        tr_local = float(np.sum(np.asarray(Dn["mlp_down_in.diag"], np.float64)))
        tr_pod = float(mx.sum(mx.diagonal(Hp)).item()) / (1 + fmeta["damp"])
        lrep["down_factor"] = {"trace_rel_dev": abs(tr_pod - tr_local) / tr_local, "damp": fmeta["damp"], "dead": fmeta["dead"]}
        assert lrep["down_factor"]["trace_rel_dev"] < 1e-3, f"L{L}: pod factor does not match this layer's H (trace {tr_pod} vs {tr_local})"
        X = Rows["mlp_down_in.rows_bf16"].astype(mx.float32)
        t, r = encode_module(hp + "mlp.down_proj", src.get(hp + "mlp.down_proj.weight").astype(mx.float32), Hp, U, perm, X)
        tens.update(t); lrep["mlp.down_proj"] = r; jh[hp + "mlp.down_proj"] = {"bits": bits, "rotation": "hadamard32", "method": r["method"]}
        del U, Hp, X, Dn, Rows; mx.clear_cache()

        rep[f"L{L:02d}"] = lrep
        mx.eval(list(tens.values()))
        save(fname, tens, {"bits": bmap, "jangh": jh, "awq": awq})
        del tens, d; mx.clear_cache()
        print(f"L{L:02d} done {time.time() - tl:.0f}s total {(time.time() - t0) / 60:.1f} min", flush=True)

    if not (out / "head.safetensors").exists():
        shutil.copy2(base / "head.safetensors", out / "head.safetensors")
    print(f"ENCODE_JH DONE {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
