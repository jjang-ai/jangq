"""Inkling-2-Mini JANGT (trellis) error curves, on the SAME scale as curves_mini's JANGH curves (INTERNAL, 2026-11-23).

Per layer: the same 16 experts as curves_mini (4 with the most w^2 traffic + 12 random with >= 32 held-out rows, seed
700 + L), the same metric (router-w^2-weighted expert-output error on HELD-OUT reservoir rows, one unit quantized, the
other exact, softcapped activation), the same m_min (read from the JANGH curves file). Units: gate_up (gate + up, one
width) and down. Widths K in --ks (default 2, 2.5, 3; the runtime kernels support 1 / 1.5 / 2 / 2.5 / 3).
Writes jt_gate_up{K}, jt_down{K} (+ _p{pass} for loop layers), the encoder's rel-H medians and the expert list
(asserted equal to the JANGH curves' list, so both formats are scored on identical rows).

  MLX_ENABLE_TF32=0 python curves_jt_mini.py --srcview SV --hess-dir V3/hess --res-dirs CAPA,CAPB \
      --jh-curves curves_jh.json --out curves_jt.json [--layers 0,6] [--ks 2,2.5,3]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from jt import jtenc as JT  # noqa: E402

GCAP, UCAP = 4.0, 25.0


def softcap(x, c):
    return mx.tanh(x / c) * c


def act(g, u):
    return softcap(g, GCAP) * mx.sigmoid(g) * softcap(u, UCAP)


def load_res(res_dirs, L):
    out = {}
    for d in res_dirs:
        for f in glob.glob(str(Path(d) / f"R{L:02d}_p*.safetensors")):
            p = int(re.search(r"_p(\d+)\.", f).group(1))
            r = mx.load(f)
            out[p] = {int(k[2:]): (r[k].astype(mx.float32), (r[f"w.{k[2:]}"] ** 2)[:, None]) for k in r if k.startswith("x.")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--res-dirs", required=True); ap.add_argument("--jh-curves", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all"); ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--ks", default="2,2.5,3"); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    JT.check_env()
    mx.set_cache_limit(4 * 2 ** 30)
    ks = [JT.kn(k) for k in a.ks.split(",")]
    CJ = json.loads(Path(a.jh_curves).read_text())
    cfg = json.loads((Path(a.srcview) / "SRCVIEW.json").read_text())["config"]["text_config"]
    nL = cfg["num_hidden_layers"]
    res_dirs = a.res_dirs.split(",")
    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else {}
    layers = list(range(nL)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=a.workers)
    for L in layers:
        hf = Path(a.hess_dir) / f"L{L:02d}.safetensors"
        if str(L) in res or not hf.exists():
            continue
        tl = time.time()
        LJ = JT.LayerJT(str(hf), L, CJ[str(L)]["m_min"])
        R = load_res(res_dirs, L)
        assert R, f"no held-out reservoir for layer {L}"
        passes = sorted(R)
        cnt = np.zeros(LJ.E, int)
        for p in passes:
            for e, (X, _) in R[p].items():
                cnt[e] += X.shape[0]
        okx = [int(e) for e in np.argsort(-LJ.HS["gu"].wsum) if cnt[e] >= 32]
        rng_e = np.random.default_rng(700 + L)
        ex = sorted(set(okx[:4]) | set(int(e) for e in rng_e.choice(okx[4:], min(a.experts - 4, len(okx) - 4), replace=False)))
        assert ex == CJ[str(L)]["experts"], f"L{L}: expert selection {ex} != JANGH curves {CJ[str(L)]['experts']}"
        sv = mx.load(str(Path(a.srcview) / "experts" / f"L{L:02d}.safetensors"))
        idx = mx.array(np.asarray(ex, np.int32))
        Wg_s, Wu_s, Wd_s = sv["gate"][idx], sv["up"][idx], sv["down"][idx]
        mx.eval(Wg_s, Wu_s, Wd_s); del sv
        Wg = [np.array(Wg_s[i]) for i in range(len(ex))]; Wu = [np.array(Wu_s[i]) for i in range(len(ex))]
        Wd = [np.array(Wd_s[i]) for i in range(len(ex))]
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

        hs = list(pool.map(LJ.hess, ex))
        Hgs, Hds = [h[0] for h in hs], [h[1] for h in hs]
        r_out = {"experts": ex, "passes": passes, "m_min": CJ[str(L)]["m_min"], "outlier_cols_gu": LJ.cols_gu.tolist(),
                 "rel_H": {}, "minutes_per_k": {}}
        f32 = lambda xs: [mx.array(np.asarray(x, np.float32)) for x in xs]
        for K in ks:
            tk = time.time()
            enc = LJ.encode(Wg, Wu, Wd, Hgs, Hds, K, K, pool)
            G = [JT.dense(e_, LJ.D) for e_ in enc["gate"]]; U = [JT.dense(e_, LJ.D) for e_ in enc["up"]]
            Dn = [JT.dense(e_, LJ.I) for e_ in enc["down"]]
            v, per = nm(err_gu, f32(G), f32(U)); r_out[f"jt_gate_up{K}"] = v
            for p in passes:
                r_out[f"jt_gate_up{K}_p{p}"] = per[p]
            v, per = nm(err_dn, f32(Dn)); r_out[f"jt_down{K}"] = v
            for p in passes:
                r_out[f"jt_down{K}_p{p}"] = per[p]
            r_out["rel_H"][str(K)] = {"gate": float(np.median([e_["rel_err_H"] for e_ in enc["gate"]])),
                                      "up": float(np.median([e_["rel_err_H"] for e_ in enc["up"]])),
                                      "down": float(np.median([e_["rel_err_H_final"] for e_ in enc["down"]]))}
            r_out["minutes_per_k"][str(K)] = (time.time() - tk) / 60
            del enc, G, U, Dn; mx.clear_cache()
        res[str(L)] = r_out
        tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(out)
        jh = CJ[str(L)]
        line = " ".join(f"K{K} gu {r_out[f'jt_gate_up{K}']:.5f} dn {r_out[f'jt_down{K}']:.5f}" for K in ks)
        ref = " ".join(f"jh{b} gu {min(jh[f'jh_gate_up{b}'], jh[f'jh_gate_up{b}w']):.5f} dn {min(jh[f'jh_down{b}'], jh[f'jh_down{b}w']):.5f}"
                       for b in (2, 3, 4))
        print(f"L{L:2d} {line} || {ref}  ({time.time()-tl:.0f}s, total {(time.time()-t0)/60:.1f} min)", flush=True)
        del LJ, te, Wg, Wu, Wd, hs; mx.clear_cache()
    print("CURVES-JT DONE", flush=True)


if __name__ == "__main__":
    main()
