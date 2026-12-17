"""Real-expert error of sub-2-bit trellis units vs today's units (INTERNAL, 2026-10-16).

For sampled layers/experts of Qwen3.8-Flash-Next: Hessian-weighted relative error tr(dW H dW^T)/tr(W H W^T) of the
routed experts' gate, up and down projections, encoded with the production JANGT encoder (moe_encode.encode_batch:
H128 + signs, per-row RMS, LDL feedback, gain search) at K = 1.5 / 2 / 2.5, using the MERGED per-expert Hessians
(pass 1 + native pass 2) and the n05 recipe (pooled shrinkage). Output: per layer/projection/K median and p90 error,
and the error ratio vs K=2 — the input the allocator needs to price 1.5-bit units.
Usage: MLX_ENABLE_TF32=0 JANGT_HB=128 JANGT_L=12 python lowbit_measure.py --src DIR --hess DIR --layers 0,23,47
       [--experts-per-layer 24] [--ks 1.5,2,2.5] --out result.json"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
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

# sub-2-bit units (same patch as lowbit_search.py; multipliers from its code search)
_orig_kpat = VL.kpat


def kpat(K):
    if K == 1.5:
        return (4, 2)
    if K == 1:
        return (2, 2)
    return _orig_kpat(K)


VL.kpat = kpat
VL.MULTS[1.5] = 2124823417
VL.MULTS[1] = 590428815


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

    def ready(self, name):
        p = self.d / self.wm[name]
        return p.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--hess", required=True); ap.add_argument("--layers", required=True)
    ap.add_argument("--experts-per-layer", type=int, default=24); ap.add_argument("--ks", default="1.5,2,2.5")
    ap.add_argument("--out", required=True); ap.add_argument("--m-min", type=float, default=0.5)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    mx.set_cache_limit(2 * 2 ** 30)
    src = Src(Path(a.src)); ks = [float(k) if "." in k else int(k) for k in a.ks.split(",")]
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for L in [int(x) for x in a.layers.split(",") if x.strip()]:
        if str(L) in res:
            continue
        t0 = time.time()
        gu_name = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        dn_name = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        hf = Path(a.hess) / f"L{L:02d}.safetensors"
        if not (src.ready(gu_name) and src.ready(dn_name) and hf.exists()):
            print(f"L{L}: inputs not on disk yet, skipped", flush=True); continue
        HS = {w: HessStore(str(hf), w) for w in ("gu", "dn")}
        pooled = {w: HS[w].pooled() for w in HS}
        rows = np.asarray(HS["gu"].rows)
        order = np.argsort(-rows)
        pick = sorted(set(order[np.linspace(0, len(order) - 1, a.experts_per_layer).astype(int)].tolist()))  # busy -> rare
        GU = src.get(gu_name); DN = src.get(dn_name)               # (E, 2I, D), (E, D, I)
        I = GU.shape[1] // 2
        rng = np.random.default_rng(10_000 + L)
        su = {"gu": rng.choice([-1.0, 1.0], HS["gu"].n).astype(np.float32), "dn": rng.choice([-1.0, 1.0], HS["dn"].n).astype(np.float32)}
        cols_gu = ME.layer_outlier_cols(HS["gu"].mean, HS["gu"].wsum, pooled["gu"])
        preps = {}
        for e in pick:
            Hg = hessian(HS["gu"].cov(e), HS["gu"].mean[e], HS["gu"].rows[e], pooled["gu"], a.m_min, TAU["gu"])
            pg = MT.prep_hessian(Hg, su["gu"], cols_gu); Tg = ME.ldl_feedback(pg[1], 32)
            Hd = hessian(HS["dn"].cov(e), HS["dn"].mean[e], HS["dn"].rows[e], pooled["dn"], a.m_min, TAU["dn"])
            cd = MT.outlier_channels(Hd)
            pd = MT.prep_hessian(Hd, su["dn"], cd); Td = ME.ldl_feedback(pd[1], 16)
            preps[e] = (pg, Tg, cd, pd, Td)
        wsum = np.asarray(HS["gu"].wsum, dtype=np.float64)
        # output-energy weights per expert/projection: tr(W H W^T) with the recipe Hessian (H already w^2-weighted per row)
        energy = {"gate": [], "up": [], "down": []}
        for e in pick:
            Hg = hessian(HS["gu"].cov(e), HS["gu"].mean[e], HS["gu"].rows[e], pooled["gu"], a.m_min, TAU["gu"])
            Hd = hessian(HS["dn"].cov(e), HS["dn"].mean[e], HS["dn"].rows[e], pooled["dn"], a.m_min, TAU["dn"])
            for p_, Wm, Hm in (("gate", GU[e, :I, :], Hg), ("up", GU[e, I:, :], Hg), ("down", DN[e], Hd)):
                W64 = Wm.astype(np.float64); energy[p_].append(float(np.sum((W64 @ Hm) * W64)))
        out = {"experts": [int(e) for e in pick], "rows": [float(rows[e]) for e in pick], "wsum": [float(wsum[e]) for e in pick],
               "wsum_total": float(wsum.sum()), "energy": energy, "k": {}}
        for K in ks:
            errs = {"gate": [], "up": [], "down": []}
            for c0 in range(0, len(pick), 8):
                chunk = pick[c0:c0 + 8]
                Ws = [GU[e, :I, :] for e in chunk] + [GU[e, I:, :] for e in chunk]
                gu = ME.encode_batch(Ws, [su["gu"]] * len(Ws), [cols_gu] * len(Ws), [preps[e][0] for e in chunk] * 2,
                                     [preps[e][1] for e in chunk] * 2, block=32, kbits=K)
                dn = ME.encode_batch([DN[e] for e in chunk], [su["dn"]] * len(chunk), [preps[e][2] for e in chunk],
                                     [preps[e][3] for e in chunk], [preps[e][4] for e in chunk], block=16, kbits=K)
                errs["gate"] += [r["rel_err_H"] for r in gu[:len(chunk)]]; errs["up"] += [r["rel_err_H"] for r in gu[len(chunk):]]
                errs["down"] += [r["rel_err_H"] for r in dn]
                mx.clear_cache()
            out["k"][str(K)] = {p: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "all": [float(x) for x in v]} for p, v in errs.items()}
            print(f"L{L} K={K}: " + "  ".join(f"{p} med {np.median(v):.4f} p90 {np.percentile(v, 90):.4f}" for p, v in errs.items())
                  + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if "2" in out["k"]:
            out["ratio_vs_k2"] = {k: {p: out["k"][k][p]["median"] / out["k"]["2"][p]["median"] for p in ("gate", "up", "down")} for k in out["k"]}
            print(f"L{L} ratio vs K=2: " + json.dumps({k: {p: round(v, 2) for p, v in d.items()} for k, d in out["ratio_vs_k2"].items()}), flush=True)
        res[str(L)] = out
        Path(a.out).write_text(json.dumps(res, indent=1))
        del GU, DN, HS, pooled, preps; mx.clear_cache()


if __name__ == "__main__":
    main()
