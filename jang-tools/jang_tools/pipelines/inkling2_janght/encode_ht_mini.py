"""Encode the routed-expert UNITS of an Inkling-2-Mini JANGHT plan into a shared unit cache (INTERNAL, 2026-11-23).
MLX_ENABLE_TF32=0, JANGT_HB=128, JANGT_L=12 (set by lib/jt/jtenc).

A unit is (layer, group): "gate_up" (gate + up, one format: the fused kernel needs it) or "down". Formats:
  jh2 / jh3 / jh4      JANGH codebook (encode_jh_mini recipe: n05 pooled-shrinkage Hessian at the layer's m_min, act-order
                       GPTQ in the Hadamard-32 basis); cache stores the encoder scales AND the weight-space unit gain
                       f = <w,w>/<w,q> (clipped [0.5, 2]) so the bundle can apply f^alpha later (build_layers_mini).
  jt2 / jt2.5 / jt3    JANGT trellis (lib/jt/jtenc: H128 + signs, block-LDL feedback, unit-gain rows in the H metric;
                       down with column scales + LS column refit). Cache stores the runtime tensors (jt_*).
Cache: <units>/L##_{gate_up|down}_{fmt}.safetensors (+ .json for jt: per-expert rel-H). Resumable, atomic writes.

  python encode_ht_mini.py --srcview SV --hess-dir V3/hess --curves curves_jh.json --units DIR \
      (--plan plans.json --plan-key K | --all-formats jh2,jt2.5 ...) [--layers 0-23]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from jt import jtenc as JT  # noqa: E402

CHUNK = 8


def jh_unit(sv, hf, mm, grp, bits, uf):
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian, TAU
    from n05.gptq_stable import quantize_group
    from jangtq2.format import pack_bitstream, h32
    names, which = (("gate", "up"), "gu") if grp == "gate_up" else (("down",), "dn")
    HS = HessStore(hf, which); pool = HS.pooled(); E = HS.E
    outs = {n: {"packed": [], "scales": [], "gain": []} for n in names}
    for e0 in range(0, E, CHUNK):
        ex = list(range(e0, min(E, e0 + CHUNK)))
        Hs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, float(mm[which]), TAU[which]) for e in ex]
        Ws = [sv[n][e0:e0 + len(ex)].astype(mx.float32) for n in names]
        q = quantize_group(Ws, Hs, HS.mean[ex], (bits,), True)
        for n, W, (Q, S, _bias, Wh) in zip(names, Ws, q[bits]):
            Wr = h32(W)
            ww = mx.sum(Wr * Wr, axis=-1); wq = mx.sum(Wr * Wh, axis=-1)
            f = mx.clip(mx.where(wq > 0, ww / mx.maximum(wq, 1e-30), 1.0), 0.5, 2.0)
            outs[n]["packed"].append(pack_bitstream(Q, bits)); outs[n]["scales"].append(S.astype(mx.float32)); outs[n]["gain"].append(f)
            mx.eval(outs[n]["packed"][-1], outs[n]["scales"][-1], outs[n]["gain"][-1])
        del q, Ws; mx.clear_cache()
    ut = {f"{n}.{k}": mx.concatenate(v, axis=0) for n in names for k, v in outs[n].items()}
    mx.eval(list(ut.values())); tmpu = uf.with_name("." + uf.name); mx.save_safetensors(str(tmpu), ut); tmpu.replace(uf)


def jt_unit(sv, hf, mm, L, grp, K, uf, pool, be):
    LJ = JT.LayerJT(hf, L, mm)
    E = LJ.E; names = ("gate", "up") if grp == "gate_up" else ("down",)
    encs = {n: [] for n in names}; t0 = time.time()
    futs = {}
    for e0 in range(0, E, be):
        ex = list(range(e0, min(E, e0 + be)))
        for e in range(e0, min(E, e0 + 2 * be)):          # Hessians one batch ahead (CPU threads)
            if e not in futs:
                futs[e] = pool.submit(LJ.hess, e)
        hs = [futs.pop(e).result() for e in ex]
        idx = mx.array(np.asarray(ex, np.int32))
        if grp == "gate_up":
            Wg = np.array(sv["gate"][idx]); Wu = np.array(sv["up"][idx])
            r = LJ.encode(Wg, Wu, None, [h[0] for h in hs], None, K, None, pool)
        else:
            Wd = np.array(sv["down"][idx])
            r = LJ.encode(None, None, Wd, None, [h[1] for h in hs], None, K, pool)
        for n in names:
            encs[n] += r[n]
        if e0 % 32 == 0:
            print(f"  L{L} {grp} jt{K} experts {e0}-{ex[-1]}: {(time.time()-t0)/(ex[-1]+1):.2f}s/expert", flush=True)
    kin = LJ.D if grp == "gate_up" else LJ.I
    ut = {}
    for n in names:
        for k, v in JT.stack_proj(encs[n], kin).items():
            ut[f"{n}.{k}"] = mx.array(v)
    mx.eval(list(ut.values())); tmpu = uf.with_name("." + uf.name); mx.save_safetensors(str(tmpu), ut); tmpu.replace(uf)
    rel = {n: [float(e.get("rel_err_H_final", e["rel_err_H"])) for e in encs[n]] for n in names}
    uf.with_suffix(".json").write_text(json.dumps({"layer": L, "group": grp, "K": K, "m_min": mm,
                                                   "outlier_cols_gu": LJ.cols_gu.tolist(),
                                                   "median_rel_err_H": {n: float(np.median(v)) for n, v in rel.items()},
                                                   "rel_err_H": rel, "minutes": (time.time() - t0) / 60}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--curves", required=True, help="JANGH curves (per-layer m_min)"); ap.add_argument("--units", required=True)
    ap.add_argument("--plan"); ap.add_argument("--plan-key"); ap.add_argument("--all-formats", default=None)
    ap.add_argument("--layers", default="all"); ap.add_argument("--groups", default="gate_up,down")
    ap.add_argument("--be", type=int, default=8); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    JT.check_env()
    mx.set_cache_limit(4 * 2 ** 30)
    tc = json.loads((Path(a.srcview) / "SRCVIEW.json").read_text())["config"]["text_config"]
    nL = tc["num_hidden_layers"]
    C = json.loads(Path(a.curves).read_text())
    units = Path(a.units); units.mkdir(parents=True, exist_ok=True)
    todo = []                                   # (L, grp, fmt)
    if a.plan:
        P_ = json.loads(Path(a.plan).read_text())
        for k, f in (P_["plans"] if "plans" in P_ else P_)[a.plan_key]["formats"].items():
            L, grp = k.split(":")
            if f != "nat":
                todo.append((int(L), grp, f))
    else:
        for L in range(nL):
            for grp in a.groups.split(","):
                for f in a.all_formats.split(","):
                    todo.append((L, grp, f))
    if a.layers != "all":
        lo, _, hi = a.layers.partition("-"); keep = set(range(int(lo), int(hi or lo) + 1))
        todo = [t for t in todo if t[0] in keep]
    todo.sort()
    print(f"units: {len(todo)}", flush=True)
    pool = ThreadPoolExecutor(max_workers=a.workers)
    sv_L, sv = None, None
    for L, grp, f in todo:
        uf = units / f"L{L:02d}_{grp}_{f}.safetensors"
        if uf.exists():
            continue
        if sv_L != L:
            sv = mx.load(str(Path(a.srcview) / "experts" / f"L{L:02d}.safetensors")); sv_L = L
        hf = str(Path(a.hess_dir) / f"L{L:02d}.safetensors"); mm = C[str(L)]["m_min"]; t0 = time.time()
        if f.startswith("jh"):
            jh_unit(sv, hf, mm, grp, int(f[2:]), uf)
        elif f.startswith("jt"):
            jt_unit(sv, hf, mm, L, grp, JT.kn(f[2:]), uf, pool, a.be)
        else:
            raise SystemExit(f"unknown format {f}")
        print(f"L{L} {grp} {f}: encoded {(time.time()-t0)/60:.1f} min", flush=True)
        mx.clear_cache()
    print("ENCODE-HT DONE", flush=True)


if __name__ == "__main__":
    main()
