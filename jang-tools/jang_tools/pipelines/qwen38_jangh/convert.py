"""Qwen3.8-Flash-Next routed experts -> JANGH stage files (INTERNAL). Run with MLX_ENABLE_TF32=0.

Per MoE layer L (all 48), per projection group (gate/up share the input; down has its own):
  H_e from n05.recipe.hessian (uncentered: centered covariance + pooled floor m_min per layer + mu mu^T)
  float64 CPU factorization in worker processes (n05.gptq_stable.prepare) -> U, H in the rotated + act-ordered basis
  GPU: hadamard32 rotation of W, act-order GPTQ with the JANGH codebook, exact H-weighted row scale, codes un-permuted to
       storage order, LSB bitstream packing, fp16 row scales.
  --rtn : codebook RTN in the rotated basis (control build)
Every layer is VERIFIED from the packed tensors on held-out rows (unseen documents) before it is written.
Output: <out>/L{L:02d}.safetensors with language_model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.{tq2_packed,tq2_scales}
plus jangh_build_report.json. assemble.py merges the stage files with the affine (non-expert) build.
Resumable: finished layers are skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

HOME = Path.home()
sys.path.insert(0, str(HOME / "q38fn-jangh")); sys.path.insert(0, str(HOME / "q38fn-jangh" / "ref" / "jangh-n05"))
sys.path.insert(0, str(HOME / "q38fn-jangh" / "ref" / "jangtq-v2" / "src")); sys.path.insert(0, str(HOME / "jang" / "jang-tools")); sys.path.insert(0, str(HOME / "q38fn-jangh" / "jang-tools-snapshot"))

E, D, I = 512, 2560, 640
CHUNK = 16
TAU = {"gu": 4096.0, "dn": 2048.0}
_W = {}


def _worker(job):
    (hess_file, which, e, slot, m_min, tau, pool_path, shm_u, shm_h, K, nslots, damp) = job
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
    from n05.hess_cpu import HessStore, prepare
    from n05.recipe import hessian
    key = (hess_file, which)
    if key not in _W:
        _W.clear(); _W[key] = HessStore(hess_file, which)
    HS = _W[key]
    pool = np.load(pool_path, mmap_mode="r")
    Hm = hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, m_min, tau)
    U, Hp, perm, extra = prepare(Hm, True, damp=damp)
    su, sh = shared_memory.SharedMemory(name=shm_u), shared_memory.SharedMemory(name=shm_h)
    np.ndarray((nslots, K, K), np.float32, buffer=su.buf)[slot] = U
    np.ndarray((nslots, K, K), np.float32, buffer=sh.buf)[slot] = Hp
    su.close(); sh.close()
    return slot, perm, extra


def row_gain(Wr, Q, Sc, bits):
    """<w,w>/<w,q> per output row in the rotated basis (q = codebook level x fp16 scale), and the clipped unit-gain factor."""
    import mlx.core as mx
    from jangtq2.encode import dequant
    Wq = dequant(Q, Sc, bits)
    ww = mx.sum(Wr * Wr, axis=-1); wq = mx.sum(Wr * Wq, axis=-1)
    g = ww / mx.maximum(wq, 1e-20)
    return g, mx.clip(g, 0.5, 2.0)


def _pool_part(job):
    hess_file, which, e0, e1 = job
    from n05.hess_cpu import HessStore
    HS = HessStore(hess_file, which)
    acc = np.zeros((HS.n, HS.n)); tot = 0.0
    for e in range(e0, e1):
        if HS.wsum[e] > 0:
            acc += HS.wsum[e] * HS.cov(e); tot += HS.wsum[e]
    return acc, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--stats", required=True)
    ap.add_argument("--rtn", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--damp", type=float, default=0.01); ap.add_argument("--layers", default="all")
    ap.add_argument("--gain", default="none", choices=["none", "unit"],
                    help="unit: row scale x <w,w>/<w,q> (clipped [0.5,2]) so every quantized row keeps the source row's gain "
                         "(GLM-5.3 reasoning-loop fix); none: MSE/H-optimal scale. The measured gain is recorded either way.")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "run with MLX_ENABLE_TF32=0"
    import mlx.core as mx
    from jangtq2.encode import encode, dequant
    from jangtq2.format import pack_bitstream, unpack_bitstream, h32
    from jangtq2.gptq import gptq_encode
    from q38.stream_fwd import read_headers, Source

    t0 = time.time()
    src, out = Path(a.model), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = Source(src, read_headers(src))
    plan = json.loads(Path(a.plan).read_text())
    ebits, mmin = plan["expert_bits"], plan["recipe_m_min"]
    rep_path = out / "jangh_build_report.json"
    report = json.loads(rep_path.read_text()) if rep_path.exists() else {"layers": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                                        "method": "rtn" if a.rtn else "gptq", "rotation": "hadamard32", "damp": a.damp, "gain": a.gain}
    stats = mx.load(a.stats)
    layers = list(range(48)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    ctx = mp.get_context("spawn")
    pool_exec = None if a.rtn else ctx.Pool(a.workers)
    for L in layers:
        final = out / f"L{L:02d}.safetensors"
        if final.exists():
            continue
        tl = time.time()
        hess_file = str(Path(a.hess_dir) / f"L{L:02d}.safetensors")
        bits = {p: int(ebits[f"{L}:{p}"]) for p in ("gate", "up", "down")}
        rec = {"bits": bits, "m_min": mmin[str(L)], "damp": a.damp, "extra_damp": {}}
        gu_src = S.get(f"model.language_model.layers.{L}.mlp.experts.gate_up_proj")
        dn_src = S.get(f"model.language_model.layers.{L}.mlp.experts.down_proj")
        outs = {p: {"packed": [], "scales": []} for p in ("gate", "up", "down")}
        gains = {p: [] for p in ("gate", "up", "down")}
        for grp, names, K, which in (("gu", ("gate", "up"), D, "gu"), ("dn", ("down",), I, "dn")):
            if not a.rtn:
                parts = pool_exec.map(_pool_part, [(hess_file, which, e0, min(E, e0 + 32)) for e0 in range(0, E, 32)])
                pooled = sum(p[0] for p in parts) / max(sum(p[1] for p in parts), 1e-300)
                pool_path = str(out / f".pool_{which}.npy"); np.save(pool_path, pooled); del parts, pooled
                extras = []
            for e0 in range(0, E, CHUNK):
                ex = list(range(e0, min(E, e0 + CHUNK)))
                if grp == "gu":
                    blk = gu_src[e0:e0 + len(ex)].astype(mx.float32)
                    Ws = {"gate": h32(blk[:, :I, :]), "up": h32(blk[:, I:, :])}
                else:
                    Ws = {"down": h32(dn_src[e0:e0 + len(ex)].astype(mx.float32))}
                mx.eval(list(Ws.values()))
                if a.rtn:
                    for n in names:
                        q, s = encode(Ws[n], bits[n])
                        g, gc = row_gain(Ws[n], q, s, bits[n]); gains[n].append(np.asarray(g).ravel())
                        if a.gain == "unit":
                            s = s * gc
                        outs[n]["packed"].append(pack_bitstream(q, bits[n])); outs[n]["scales"].append(s.astype(mx.float16))
                        mx.eval(outs[n]["packed"][-1], outs[n]["scales"][-1])
                    continue
                su = shared_memory.SharedMemory(create=True, size=len(ex) * K * K * 4)
                sh = shared_memory.SharedMemory(create=True, size=len(ex) * K * K * 4)
                try:
                    jobs = [(hess_file, which, e, i, float(mmin[str(L)][grp]), TAU[grp], pool_path, su.name, sh.name, K, len(ex), a.damp)
                            for i, e in enumerate(ex)]
                    res = sorted(pool_exec.map(_worker, jobs))
                    perm = mx.array(np.stack([r[1] for r in res])); extras += [r[2] for r in res]
                    U = mx.array(np.ndarray((len(ex), K, K), np.float32, buffer=su.buf))
                    Hp = mx.array(np.ndarray((len(ex), K, K), np.float32, buffer=sh.buf))
                    mx.eval(U, Hp)
                finally:
                    su.close(); su.unlink(); sh.close(); sh.unlink()
                inv = mx.argsort(perm, axis=-1)
                for n in names:
                    Wp = mx.take_along_axis(Ws[n], mx.broadcast_to(perm[:, None, :], Ws[n].shape), axis=2)
                    Q, Sc = gptq_encode(Wp, Hp, bits[n], U=U)
                    Q = mx.take_along_axis(Q, mx.broadcast_to(inv[:, None, :], Q.shape), axis=2)
                    g, gc = row_gain(Ws[n], Q, Sc, bits[n]); gains[n].append(np.asarray(g).ravel())
                    if a.gain == "unit":
                        Sc = Sc * gc
                    outs[n]["packed"].append(pack_bitstream(Q, bits[n])); outs[n]["scales"].append(Sc.astype(mx.float16))
                    mx.eval(outs[n]["packed"][-1], outs[n]["scales"][-1])
                del U, Hp, Ws; mx.clear_cache()
            if not a.rtn:
                ex_arr = np.array(extras)
                rec["extra_damp"][grp] = {"experts_escalated": int((ex_arr > 0).sum()), "max": float(ex_arr.max())}
                os.unlink(pool_path)
        rec["row_gain_ww_over_wq"] = {n: {"mean": float(np.concatenate(gains[n]).mean()), "p01": float(np.percentile(np.concatenate(gains[n]), 1)),
                                         "p99": float(np.percentile(np.concatenate(gains[n]), 99))} for n in gains}
        rec["gain_applied"] = a.gain
        tens = {}
        for n in ("gate", "up", "down"):
            m = f"language_model.layers.{L}.mlp.switch_mlp.{n}_proj"
            tens[m + ".tq2_packed"] = mx.concatenate(outs[n]["packed"], axis=0)
            tens[m + ".tq2_scales"] = mx.concatenate(outs[n]["scales"], axis=0)
            assert tens[m + ".tq2_packed"].shape == (E, I if n != "down" else D, (D if n != "down" else I) * bits[n] // 32), tens[m + ".tq2_packed"].shape
            assert bool(mx.all(mx.isfinite(tens[m + ".tq2_scales"].astype(mx.float32))).item()), f"non-finite scale in {m}"
        # ---- VERIFY from the packed tensors on held-out rows
        b_ = f"language_model.layers.{L}.mlp"
        Xte = stats[b_ + ".te_rows"].astype(mx.float32); ti = np.asarray(stats[b_ + ".te_rows_topk_idx"]); tw = np.asarray(stats[b_ + ".te_rows_topk_w"])
        tc = np.bincount(ti.ravel(), minlength=E)
        elig = np.nonzero(tc >= 16)[0]
        assert len(elig) > 0, f"L{L}: no expert has 16 held-out rows — verification would be vacuous"
        sample = sorted({int(e) for e in np.argsort(-tc)[:4]} | {int(e) for e in np.random.default_rng(L).choice(elig, min(4, len(elig)), replace=False)})
        num = den = 0.0
        for e in sample:
            r_, s_ = np.nonzero(ti == e)
            X = Xte[mx.array(r_.astype(np.int32))]; w2 = mx.array((tw[r_, s_] ** 2).astype(np.float32))[:, None]
            Wb = {"gate": gu_src[e, :I, :].astype(mx.float32), "up": gu_src[e, I:, :].astype(mx.float32), "down": dn_src[e].astype(mx.float32)}
            g, u = X @ Wb["gate"].T, X @ Wb["up"].T
            y = (g * mx.sigmoid(g) * u) @ Wb["down"].T
            Wq = {}
            for n in ("gate", "up", "down"):
                m_ = f"language_model.layers.{L}.mlp.switch_mlp.{n}_proj"
                K_ = I if n == "down" else D
                Wq[n] = dequant(unpack_bitstream(tens[m_ + ".tq2_packed"][e], bits[n], K_), tens[m_ + ".tq2_scales"][e], bits[n])
            xr = h32(X); gq, uq = xr @ Wq["gate"].T, xr @ Wq["up"].T
            yq = h32(gq * mx.sigmoid(gq) * uq) @ Wq["down"].T
            num += float((w2 * (yq - y) ** 2).sum()); den += float((w2 * y ** 2).sum())
        rec["heldout_nmse_packed"] = num / max(den, 1e-30); rec["verified_experts"] = sample
        if not np.isfinite(rec["heldout_nmse_packed"]) or rec["heldout_nmse_packed"] > 0.5:
            raise SystemExit(f"L{L}: held-out verification failed (NMSE {rec['heldout_nmse_packed']})")
        tmp = out / f".L{L:02d}.tmp.safetensors"
        mx.save_safetensors(str(tmp), tens); tmp.replace(final)
        rec["seconds"] = round(time.time() - tl, 1)
        report["layers"][str(L)] = rec
        rep_path.write_text(json.dumps(report, indent=1))
        print(f"L{L:2d} gate tq{bits['gate']} up tq{bits['up']} down tq{bits['down']} m_min {rec['m_min']} held-out NMSE {rec['heldout_nmse_packed']:.5f} gain gu {rec['row_gain_ww_over_wq']['gate']['mean']:.4f}/{rec['row_gain_ww_over_wq']['up']['mean']:.4f} dn {rec['row_gain_ww_over_wq']['down']['mean']:.4f} "
              f"escalated {rec['extra_damp']} {rec['seconds']}s  total {(time.time()-t0)/60:.1f} min", flush=True)
        del outs, tens, gu_src, dn_src; S.cache.clear(); mx.clear_cache()
    if pool_exec is not None:
        pool_exec.close(); pool_exec.join()
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rep_path.write_text(json.dumps(report, indent=1))
    print(f"EXPERTS DONE {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
