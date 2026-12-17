"""JANGHT expert encode for Qwen3.8-Flash-Next with per-unit widths incl. sub-2-bit trellis units (INTERNAL, 2026-10-16).

Same algorithm and output schema as jang_tools.jangt.moe_encode.main (H128 + per-layer signs, per-row RMS, block-LDL
feedback, gain search, layer gate/up outlier columns, per-expert down outlier columns, down column-RMS scaling + LS
column refit + unit-gain rows, n05 recipe Hessians with pooled shrinkage), adapted to the FUSED qwen4_exp source
tensors (`model.language_model.layers.L.mlp.experts.gate_up_proj` (E, 2I, D) gate rows first, `down_proj` (E, D, I))
and to the plan's per-unit widths K in {1, 1.5, 2, 2.5} (sub-2-bit trellis patterns registered below).
Output per layer: <out>/L##.safetensors with model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.jt_{packed,off,kbits,
scale,su,ocol,wout}(+jt_cs for down) and <out>/L##.json (per-expert rel-H error, gains, outliers, minutes).
Usage: MLX_ENABLE_TF32=0 python encode_q38t.py --src DIR --hess DIR --plan plan.json --out DIR [--layers 0-47]"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("JANGT_HB", "128"); os.environ.setdefault("JANGT_L", "12")
sys.path.insert(0, "/path/to/jang-tools")
sys.path.insert(0, "/path/to/jangh-n05")
import mlx.core as mx  # noqa: E402
from jang_tools.jangt import minitest as MT  # noqa: E402
from jang_tools.jangt import v2l as VL  # noqa: E402
from jang_tools.jangt import moe_encode as ME  # noqa: E402
from n05.hess_cpu import HessStore  # noqa: E402
from n05.recipe import hessian, TAU  # noqa: E402

_orig_kpat = VL.kpat


def kpat(K):
    if K == 1.5:
        return (4, 2)
    if K == 1:
        return (2, 2)
    return _orig_kpat(K)


VL.kpat = kpat
VL.MULTS[1.5] = 2124823417          # lowbit_search.py code search (Gaussian MSE 0.141 at L=12)
VL.MULTS[1] = 590428815             # (Gaussian MSE 0.267)
GAINS = {1: (0.55, 0.65, 0.75, 0.85, 0.95, 1.05), 1.5: (0.7, 0.8, 0.9, 1.0, 1.1, 1.2), 2: ME.GAINS, 2.5: ME.GAINS}


def kn(k):
    k = float(k)
    return int(k) if k.is_integer() else k


class Src:
    def __init__(self, d: Path):
        self.d = d
        self.wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self.hdr = {}

    def get(self, name):
        f = self.wm[name]; p = self.d / f
        if f not in self.hdr:
            with open(p, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]; self.hdr[f] = (n, json.loads(fh.read(n)))
        n, h = self.hdr[f]; v = h[name]; assert v["dtype"] == "BF16"
        a0, a1 = v["data_offsets"]
        u = np.fromfile(p, dtype=np.uint16, count=(a1 - a0) // 2, offset=8 + n + a0).reshape(v["shape"])
        return (u.astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--hess", required=True); ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--layers", default="0-47")
    ap.add_argument("--m-min-gu", type=float, default=0.5); ap.add_argument("--m-min-dn", type=float, default=0.5)
    ap.add_argument("--experts", default="all")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "run with MLX_ENABLE_TF32=0"
    assert MT.HB == 128 and MT.LBITS == 12
    mx.set_cache_limit(2 * 2 ** 30)
    plan = json.loads(Path(a.plan).read_text())["expert_k"]
    src = Src(Path(a.src)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.layers.split("-")) if "-" in a.layers else (int(a.layers), int(a.layers))
    for L in range(lo, hi + 1):
        dst = out / f"L{L:02d}.safetensors"
        if dst.exists():
            print(f"L{L}: exists, skip", flush=True); continue
        t0 = time.time()
        kgu, kdn = kn(plan[str(L)]["gu"]), kn(plan[str(L)]["dn"])
        hf = str(Path(a.hess) / f"L{L:02d}.safetensors")
        HS = {w: HessStore(hf, w) for w in ("gu", "dn")}
        pooled = {w: HS[w].pooled() for w in HS}
        E = HS["gu"].E
        ex = list(range(E)) if a.experts == "all" else list(range(int(a.experts.split("-")[0]), int(a.experts.split("-")[1]) + 1))
        rng = np.random.default_rng(10_000 + L)
        su = {"gu": rng.choice([-1.0, 1.0], HS["gu"].n).astype(np.float32), "dn": rng.choice([-1.0, 1.0], HS["dn"].n).astype(np.float32)}
        cols_gu = ME.layer_outlier_cols(HS["gu"].mean, HS["gu"].wsum, pooled["gu"])
        GU = src.get(f"model.language_model.layers.{L}.mlp.experts.gate_up_proj")
        DN = src.get(f"model.language_model.layers.{L}.mlp.experts.down_proj")
        I = GU.shape[1] // 2
        print(f"L{L}: K gu {kgu} dn {kdn}; E={E}; gate/up outlier cols {cols_gu.tolist()}; inputs {time.time()-t0:.0f}s", flush=True)
        res = {p: {"packed": [], "scale": [], "ocol": [], "wout": [], "k": [], "cs": []} for p in ("gate", "up", "down")}
        rep = {"layer": L, "kbits": {"gu": kgu, "dn": kdn}, "m_min": {"gu": a.m_min_gu, "dn": a.m_min_dn}, "outlier_cols_gu": cols_gu.tolist(),
               "row_refit": "unit-gain", "colnorm_dn": True, "experts": {}}

        def hess_job(e):
            Hg = hessian(HS["gu"].cov(e), HS["gu"].mean[e], HS["gu"].rows[e], pooled["gu"], a.m_min_gu, TAU["gu"])
            pg = MT.prep_hessian(Hg, su["gu"], cols_gu); Tg = ME.ldl_feedback(pg[1], 32)
            Hd = hessian(HS["dn"].cov(e), HS["dn"].mean[e], HS["dn"].rows[e], pooled["dn"], a.m_min_dn, TAU["dn"])
            cd = MT.outlier_channels(Hd)
            cdn = ME.col_rms_scales(DN[e], cd)
            pd = MT.prep_hessian(Hd * np.outer(cdn, cdn), su["dn"], cd); Td = ME.ldl_feedback(pd[1], 16)
            return e, pg, Tg, cd, pd, Td, Hd, cdn

        BE = 8
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [None] * len(ex); nxt = 0
            for c0 in range(0, len(ex), BE):
                while nxt < min(len(ex), c0 + 2 * BE):
                    futs[nxt] = pool.submit(hess_job, ex[nxt]); nxt += 1
                te = time.time(); chunk = [futs[k].result() for k in range(c0, min(len(ex), c0 + BE))]
                n = len(chunk)
                gu = ME.encode_batch([GU[c[0], :I, :] for c in chunk] + [GU[c[0], I:, :] for c in chunk], [su["gu"]] * 2 * n, [cols_gu] * 2 * n,
                                     [c[1] for c in chunk] * 2, [c[2] for c in chunk] * 2, block=32, kbits=kgu, gains=GAINS[kgu])
                dn = ME.encode_batch([DN[c[0]] / c[7][None, :] for c in chunk], [su["dn"]] * n, [c[3] for c in chunk],
                                     [c[4] for c in chunk], [c[5] for c in chunk], block=16, kbits=kdn, gains=GAINS[kdn])
                for i_, c in enumerate(chunk):
                    enc = dn[i_]; cs = c[7].copy()
                    W0 = DN[c[0]].astype(np.float64); A0 = ME.dequant(enc, W0.shape[1]) * cs[None, :]
                    s_ = ME.col_refit(W0, A0, c[6], c[3]); cs = cs * s_
                    f_ = ME.unit_gain_rows(W0, A0 * s_[None, :], c[6]); enc["scale"] = (enc["scale"] * f_).astype(np.float32)
                    enc["cs"] = cs.astype(np.float32)
                encs = {"gate": gu[:n], "up": gu[n:], "down": dn}
                for k_, c in enumerate(chunk):
                    e = c[0]; r = {}
                    for p in ("gate", "up", "down"):
                        enc = encs[p][k_]
                        res[p]["packed"].append(enc["packed"]); res[p]["scale"].append(enc["scale"]); res[p]["k"].append(enc["kbits"])
                        res[p]["cs"].append(enc.get("cs", np.ones(enc["packed"].shape[0], np.float32)))
                        res[p]["ocol"].append(np.asarray(enc["out_cols"], np.int32)); res[p]["wout"].append(enc["out_w"])
                        r[p] = {"rel_err_H": enc["rel_err_H"], "gain": enc["gain"], "n_out": int(len(enc["out_cols"])), "kbits": enc["kbits"]}
                    r["dn_outlier_cols"] = c[3].tolist(); rep["experts"][str(e)] = r
                    futs[c0 + k_] = None
                if c0 % 64 == 0:
                    print(f"L{L} experts {chunk[0][0]}-{chunk[-1][0]}: " + " ".join(f"{p} {np.median([encs[p][k]['rel_err_H'] for k in range(n)]):.4f}" for p in encs)
                          + f"  {(time.time()-te)/n:.2f}s/expert  {(time.time()-t0)/60:.1f} min", flush=True)
                mx.clear_cache()
        tens = {}
        for p in ("gate", "up", "down"):
            m = f"model.layers.{L}.mlp.switch_mlp.{p}_proj"
            words = [x.size for x in res[p]["packed"]]
            tens[m + ".jt_packed"] = mx.array(np.concatenate([x.ravel() for x in res[p]["packed"]]))
            tens[m + ".jt_off"] = mx.array(np.concatenate([[0], np.cumsum(words)]).astype(np.int64))
            tens[m + ".jt_kbits"] = mx.array(np.array(res[p]["k"], np.float32))
            if p == "down":
                tens[m + ".jt_cs"] = mx.array(np.stack(res[p]["cs"]).astype(np.float32))
            tens[m + ".jt_scale"] = mx.array(np.stack(res[p]["scale"]))
            tens[m + ".jt_su"] = mx.array(su["dn" if p == "down" else "gu"])
            nmax = max(1, max(len(c) for c in res[p]["ocol"]))
            oc = np.full((len(res[p]["ocol"]), nmax), -1, np.int32); wo = np.zeros((len(res[p]["ocol"]), res[p]["scale"][0].shape[0], nmax), np.float16)
            for i, (c, w) in enumerate(zip(res[p]["ocol"], res[p]["wout"])):
                oc[i, :len(c)] = c; wo[i, :, :len(c)] = w
            tens[m + ".jt_ocol"] = mx.array(oc); tens[m + ".jt_wout"] = mx.array(wo)
        mx.eval(list(tens.values()))
        tmp = out / f".L{L:02d}.tmp.safetensors"; mx.save_safetensors(str(tmp), tens); tmp.replace(dst)
        errs = {p: float(np.median([v[p]["rel_err_H"] for v in rep["experts"].values()])) for p in ("gate", "up", "down")}
        rep["median_rel_err_H"] = errs; rep["minutes"] = (time.time() - t0) / 60
        rep["bytes"] = int(sum(v.nbytes for v in tens.values()))
        (out / f"L{L:02d}.json").write_text(json.dumps(rep, indent=1))
        print(f"L{L} DONE {rep['minutes']:.1f} min  {rep['bytes']/2**30:.3f} GiB  median rel-H {errs}", flush=True)
        del res, tens, GU, DN, HS, pooled; mx.clear_cache()


if __name__ == "__main__":
    main()
