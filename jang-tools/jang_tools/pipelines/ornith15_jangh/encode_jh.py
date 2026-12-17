"""JANGH (jangtq2: Hadamard-32 + odd-cubic codebook, fp16 row scales) routed-expert units for Ornith-1.5-122B
(INTERNAL, 2026-10-17). Port of boltt.encode_jh to qwen3_5_moe SwiGLU experts.

Encodes every JANGH unit of an ornt.allocate plan ("L:gate_up" -> gate_proj + up_proj sharing the gu Hessian;
"L:down" -> down_proj). Recipe = N0.5 JANGH (n05.gptq_stable.quantize_group: per-expert Hessian with pooled shrinkage at
the layer's m_min from ornt.curves, act-order GPTQ in the rotated basis), then the WEIGHT-SPACE unit gain per row
(<w,w>/<w,q>, clipped [0.5, 2]) folded into the fp16 row scale (the GLM long-reasoning </think> lesson; r2 rule) — or the encoder's own scales, per unit as the plan's "gains" says
(ornt.allocate --gain best picks by held-out NMSE). Encoded units are cached (--unit-cache) so plans share them.
Output <out>/L##.safetensors: language_model.model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.{tq2_packed,tq2_scales}
for the encoded units + L##.json. The MTP experts are not JANGH (the runtime's MTP path reads per-expert affine
tensors): the assembler takes them from the affine stage. Resumable. MLX_ENABLE_TF32=0.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ornt.encode_affine import BF16Source

CHUNK = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--hess-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--curves", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--plan-key", required=True)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--unit-cache", default="", help="shared cache of encoded units (codes + raw scales + gain), reused across plans")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian, TAU
    from n05.gptq_stable import quantize_group
    from jangtq2.format import pack_bitstream, h32
    mx.set_cache_limit(2 * 2 ** 30)
    src = BF16Source(a.src); I = src.cfg["text_config"]["moe_intermediate_size"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C = json.loads(Path(a.curves).read_text())
    plan = json.loads(Path(a.plan).read_text())[a.plan_key]; fm = plan["formats"]
    gains = plan.get("gains", {})                                           # unit -> "w" | "none" (absent: "w", the r2 rule)
    ucache = Path(a.unit_cache) if a.unit_cache else out / "units"; ucache.mkdir(parents=True, exist_ok=True)
    todo = {}
    for k, f in fm.items():
        if not f.startswith("jh"):
            continue
        L, grp = k.split(":"); todo.setdefault(int(L), {})[grp] = int(f[2:])
    layers = sorted(todo) if a.layers == "all" else [int(x) for x in a.layers.split(",") if int(x) in todo]
    print(f"JANGH units: {sum(len(v) for v in todo.values())} in {len(todo)} layers", flush=True)
    for L in layers:
        dst = out / f"L{L:02d}.safetensors"
        if dst.exists():
            continue
        t0 = time.time(); hf = str(Path(a.hess_dir) / f"L{L:02d}.safetensors"); mm = C[str(L)]["m_min"]
        hp = f"model.language_model.layers.{L}.mlp.experts."
        tens, rep = {}, {"layer": L, "units": todo[L], "m_min": mm, "gains": {}, "groups": {}}
        for grp, names, which in (("gate_up", ("gate", "up"), "gu"), ("down", ("down",), "dn")):
            if grp not in todo[L]:
                continue
            bits = todo[L][grp]; tg = time.time(); gain = gains.get(f"{L}:{grp}", "w"); assert gain in ("w", "none"), gain
            uf = ucache / f"L{L:02d}_{grp}_jh{bits}.safetensors"
            if not uf.exists():                                             # encode once: codes, raw fp32 scales, unit gain
                HS = HessStore(hf, which); pool = HS.pooled(); E = HS.E
                full = src.get(hp + ("gate_up_proj" if grp == "gate_up" else "down_proj")); src.release()
                mats = {"gate": full[:, :I], "up": full[:, I:]} if grp == "gate_up" else {"down": full}
                outs = {n: {"packed": [], "scales": [], "gain": []} for n in names}
                for e0 in range(0, E, CHUNK):
                    ex = list(range(e0, min(E, e0 + CHUNK)))
                    Hs = [hessian(HS.cov(e), HS.mean[e], HS.rows[e], pool, float(mm[which]), TAU[which]) for e in ex]
                    Ws = [mats[n][e0:e0 + len(ex)].astype(mx.float32) for n in names]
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
                del HS, pool, full, mats, outs, ut
                print(f"L{L} {grp} jh{bits}: encoded  {(time.time()-tg)/60:.1f} min", flush=True)
            ut = mx.load(str(uf))
            for n in names:
                m = f"language_model.model.layers.{L}.mlp.switch_mlp.{n}_proj"
                S, f = ut[f"{n}.scales"], ut[f"{n}.gain"]
                tens[m + ".tq2_packed"] = ut[f"{n}.packed"]
                tens[m + ".tq2_scales"] = ((S * f) if gain == "w" else S).astype(mx.float16)
                E_, N = int(S.shape[0]), int(S.shape[1]); kin = (I if grp == "down" else src.cfg["text_config"]["hidden_size"])
                assert tens[m + ".tq2_packed"].shape == (E_, N, kin * bits // 32), (m, tens[m + ".tq2_packed"].shape, E_, N, kin)
                assert bool(mx.all(mx.isfinite(tens[m + ".tq2_scales"].astype(mx.float32))).item()), f"non-finite scale in {m}"
            mg = float(mx.mean(mx.concatenate([ut[f"{n}.gain"].reshape(-1) for n in names])).item())
            rep["gains"][grp] = gain
            rep["groups"][grp] = {"bits": bits, "gain": gain, "mean_unit_gain": mg}
            print(f"L{L} {grp} jh{bits}: gain {gain} (mean unit gain {mg:.3f})", flush=True)
        mx.eval(list(tens.values()))
        tmp = out / f".L{L:02d}.tmp.safetensors"; mx.save_safetensors(str(tmp), tens); tmp.replace(dst)
        rep["minutes"] = (time.time() - t0) / 60; (out / f"L{L:02d}.json").write_text(json.dumps(rep, indent=1))
        print(f"L{L} DONE {rep['minutes']:.1f} min", flush=True)
    print("ENCODE-JH DONE", flush=True)


if __name__ == "__main__":
    main()
