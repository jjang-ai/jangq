"""JANGH (jangtq2: Hadamard-32 + odd-cubic codebook, fp16 row scales) units for MiMo-V2.6-Flash-MOPD (INTERNAL,
2026-10-14; port of glmt.encode_jh, GLM-5.3 2026-10-09). Encodes EVERY JANGH unit of a mimot.allocate plan (there is
no earlier MOPD bundle to reuse). Source rows = the official MXFP4 experts decoded exactly (mimot.stage). Recipe = N0.5 JANGH
(n05.gptq_stable.quantize_group: per-expert Hessian with pooled shrinkage at the layer's m_min from glmt.curves,
act-order GPTQ in the rotated basis), then r2's WEIGHT-SPACE unit gain per row (<w,w>/<w,q>, clipped [0.5, 2]) folded
into the fp16 row scale (the GLM long-reasoning </think> lesson; r2 = the same rule).
Output: <out>/L##.safetensors with model.layers.L.mlp.switch_mlp.{proj}_proj.tq2_packed / tq2_scales for the encoded
group(s) + L##.json (bits, mean gain, per-group timing). MLX_ENABLE_TF32=0.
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

CHUNK = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--hess-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--curves", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--plan-key", default=None)
    ap.add_argument("--layers", default="all")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh")); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian, TAU
    from n05.gptq_stable import quantize_group
    from jangtq2.format import pack_bitstream, h32
    mx.set_cache_limit(2 * 2 ** 30)
    from mimot.stage import Stage, LayerExperts
    STG = Stage(a.stage, a.src)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C = json.loads(Path(a.curves).read_text())
    P = json.loads(Path(a.plan).read_text()); fm = P[a.plan_key]["formats"] if a.plan_key else P
    todo = {}
    for k, f in fm.items():
        if not f.startswith("jh"):
            continue
        L, grp = k.split(":"); b = int(f[2:])
        todo.setdefault(int(L), {})[grp] = b
    layers = sorted(todo) if a.layers == "all" else [int(x) for x in a.layers.split(",") if int(x) in todo]
    print(f"JANGH units to encode: {sum(len(v) for v in todo.values())} in {len(todo)} layers {todo}", flush=True)
    for L in layers:
        dst = out / f"L{L:02d}.safetensors"
        if dst.exists():
            print(f"L{L}: exists, skip", flush=True); continue
        t0 = time.time(); hf = str(Path(a.hess_dir) / f"L{L:02d}.safetensors"); mm = C[str(L)]["m_min"]
        LX = LayerExperts(STG, L)
        tens, wg_side, rep = {}, {}, {"layer": L, "units": todo[L], "m_min": mm, "gain": "weight-space unit gain (GLM r2 rule)", "groups": {}}
        for grp, names, which in (("gate_up", ("gate", "up"), "gu"), ("down", ("down",), "dn")):
            if grp not in todo[L]:
                continue
            bits = todo[L][grp]; tg = time.time()
            HS = HessStore(hf, which); pool = HS.pooled(); E = HS.E
            outs = {n: {"packed": [], "scales": []} for n in names}; gains = []
            for e0 in range(0, E, CHUNK):
                ex = list(range(e0, min(E, e0 + CHUNK)))
                Hs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, float(mm[which]), TAU[which]) for e in ex]
                Ws = [mx.array(np.stack(LX.dense(f"{n}_proj", ex))) for n in names]
                q = quantize_group(Ws, Hs, HS.mean[ex], (bits,), True)
                for n, W, (Q, S, _bias, Wh) in zip(names, Ws, q[bits]):
                    Wr = h32(W)                                                  # rotated source rows (orthogonal: same <.,.>)
                    ww = mx.sum(Wr * Wr, axis=-1); wq = mx.sum(Wr * Wh, axis=-1)
                    f = mx.clip(mx.where(wq > 0, ww / mx.maximum(wq, 1e-30), 1.0), 0.5, 2.0)
                    S2 = (S * f).astype(mx.float16)
                    outs[n].setdefault("wg", []).append(f.astype(mx.float32))
                    outs[n]["packed"].append(pack_bitstream(Q, bits)); outs[n]["scales"].append(S2)
                    mx.eval(outs[n]["packed"][-1], outs[n]["scales"][-1]); gains.append(float(mx.mean(f).item()))
                del q, Ws; mx.clear_cache()
            for n in names:
                m = f"model.layers.{L}.mlp.switch_mlp.{n}_proj"
                wg_side[m + ".tq2_scales"] = outs[n]["wg"]
                tens[m + ".tq2_packed"] = mx.concatenate(outs[n]["packed"], axis=0)
                tens[m + ".tq2_scales"] = mx.concatenate(outs[n]["scales"], axis=0)
                K = 4096 if n != "down" else 2048; N = 2048 if n != "down" else 4096
                assert tens[m + ".tq2_packed"].shape == (E, N, K * bits // 32), tens[m + ".tq2_packed"].shape
                assert bool(mx.all(mx.isfinite(tens[m + ".tq2_scales"].astype(mx.float32))).item()), f"non-finite scale in {m}"
            rep["groups"][grp] = {"bits": bits, "mean_gain": float(np.mean(gains)), "minutes": (time.time() - tg) / 60}
            print(f"L{L} {grp} jh{bits}: mean gain {np.mean(gains):.3f}  {(time.time()-tg)/60:.1f} min", flush=True)
            del HS, pool
        mx.eval(list(tens.values()))
        side = {k.replace(".tq2_scales", ".wgain"): mx.concatenate(v, axis=0) for k, v in wg_side.items()}
        if side:
            mx.save_safetensors(str(out / f"L{L:02d}.wgain.safetensors"), side)   # never shipped: gain-rule A/B
        tmp = out / f".L{L:02d}.tmp.safetensors"; mx.save_safetensors(str(tmp), tens); tmp.replace(dst)
        rep["minutes"] = (time.time() - t0) / 60; (out / f"L{L:02d}.json").write_text(json.dumps(rep, indent=1))
        print(f"L{L} DONE {rep['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
