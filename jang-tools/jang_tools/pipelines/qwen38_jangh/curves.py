"""Expert format curves on HELD-OUT rows for Qwen3.8-Flash-Next (INTERNAL). MLX_ENABLE_TF32=0.

For each MoE layer and a sample of experts: expert-output NMSE (router-w^2 weighted, rows of unseen documents) for
  JANGH (hadamard32 + GPTQ on the per-expert covariance, recipe m_min chosen per group on the same held-out rows):
      gate_up@b (down bf16), down@b (gate/up bf16), joint@b (all three), b in BITS
  affine RTN g64 (the shipped JANG tiers' format): gate_up@b, down@b, joint@b for b in AFF_BITS
Also records the bytes per expert of each option so plan.py can trade quality for SSD bytes per token.
Resumable: writes <out> after every layer; layers whose Hessian file does not exist yet are skipped.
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

sys.path.insert(0, str(Path(os.environ.get("JANG_WORK", "./work")))); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from n05.gptq_stable import HessStore, quantize_group  # noqa: E402
from n05.recipe import hessian, CAND  # noqa: E402
from n05 import gptq_stable  # noqa: E402
from jangtq2.format import h32  # noqa: E402
from q38.stream_fwd import read_headers, Source  # noqa: E402

BITS = (2, 3, 4, 6, 8)
AFF_BITS = (3, 4, 6, 8)
TAU = {"gu": 4096.0, "dn": 2048.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--stats", required=True); ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--experts", type=int, default=8); ap.add_argument("--layers", default="all")
    ap.add_argument("--bits", default=",".join(map(str, BITS)))
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    bits_list = tuple(int(x) for x in a.bits.split(","))
    src = Path(a.model); S = Source(src, read_headers(src))
    cfg = json.loads((src / "config.json").read_text())["text_config"]
    E, D, I = cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"]
    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else {}
    st = mx.load(a.stats)
    layers = range(cfg["num_hidden_layers"]) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    for L in layers:
        b = f"language_model.layers.{L}.mlp"
        hp = Path(a.hess_dir) / f"L{L:02d}.safetensors"
        if str(L) in res or not hp.exists() or b + ".te_rows" not in st:
            continue
        tl = time.time()
        gu_src = S.get(f"model.language_model.layers.{L}.mlp.experts.gate_up_proj")
        dn_src = S.get(f"model.language_model.layers.{L}.mlp.experts.down_proj")
        HG, HD = HessStore(str(hp), "gu"), HessStore(str(hp), "dn")
        Xte = st[b + ".te_rows"].astype(mx.float32); ti = np.asarray(st[b + ".te_rows_topk_idx"]); tw = np.asarray(st[b + ".te_rows_topk_w"])
        tc = np.bincount(ti.ravel(), minlength=E)
        ok = [int(e) for e in np.argsort(-tc) if tc[e] >= 32]
        assert len(ok) >= a.experts, f"L{L}: only {len(ok)} experts with >=32 held-out rows"
        rng = np.random.default_rng(500 + L)
        ex = sorted(set(ok[:3]) | set(int(e) for e in rng.choice(ok[3:], a.experts - 3, replace=False)))
        B = len(ex)
        exa = mx.array(np.array(ex, np.int32))
        W = {"gate": gu_src[exa, :I, :].astype(mx.float32), "up": gu_src[exa, I:, :].astype(mx.float32), "down": dn_src[exa].astype(mx.float32)}
        mx.eval(W["gate"], W["up"], W["down"])
        te = []
        for i, e in enumerate(ex):
            r, s = np.nonzero(ti == e)
            X = Xte[mx.array(r.astype(np.int32))]; w2 = mx.array((tw[r, s] ** 2).astype(np.float32))[:, None]
            g, u = X @ W["gate"][i].T, X @ W["up"][i].T
            act = g * mx.sigmoid(g) * u; y = act @ W["down"][i].T
            mx.eval(X, g, u, act, y); te.append(dict(X=X, w2=w2, g=g, u=u, a=act, y=y))
        den = sum(float((t["w2"] * t["y"] ** 2).sum()) for t in te)
        pg, pd = HG.pooled(), HD.pooled()
        Sx = [HG.cov(e) for e in ex]; Sa = [HD.cov(e) for e in ex]

        def nm(fg=None, fu=None, fd=None):
            num = 0.0
            for i, t in enumerate(te):
                xr = h32(t["X"])
                g = xr @ fg[i].T if fg is not None else t["g"]
                u = xr @ fu[i].T if fu is not None else t["u"]
                act = g * mx.sigmoid(g) * u if (fg is not None or fu is not None) else t["a"]
                y = h32(act) @ fd[i].T if fd is not None else act @ W["down"][i].T
                num += float((t["w2"] * (y - t["y"]) ** 2).sum())
            return num / den

        rec = {"experts": ex, "te_rows": [int(tc[e]) for e in ex], "hess_rows": [int(HG.rows[e]) for e in ex], "select": {}}
        best = {}
        for grp, names, S_, HS_, pl in (("gu", ("gate", "up"), Sx, HG, pg), ("dn", ("down",), Sa, HD, pd)):
            trials = {}
            for m_min in CAND[grp]:
                Hs = [hessian(S_[i], HS_.mean[e], HS_.rows[e], pl, m_min, TAU[grp]) for i, e in enumerate(ex)]
                q = quantize_group([W[n] for n in names], Hs, HS_.mean[ex], (3, 4), True)
                extra = max(gptq_stable.LAST_EXTRA_DAMP)
                sc = [nm(fg=q[b_][0][3], fu=q[b_][1][3]) if grp == "gu" else nm(fd=q[b_][0][3]) for b_ in (3, 4)]
                trials[m_min] = dict(q=q, score=sc, extra=extra, Hs=Hs)
                rec["select"][f"{grp}_m{m_min:g}"] = {"nmse3": sc[0], "nmse4": sc[1], "extra_damp_max": extra}
            win = min(trials, key=lambda m_: np.sqrt(trials[m_]["score"][0] * trials[m_]["score"][1]))
            rest = tuple(b_ for b_ in bits_list if b_ not in (3, 4))
            q_rest = quantize_group([W[n] for n in names], trials[win]["Hs"], HS_.mean[ex], rest, True) if rest else {}
            best[grp] = {**{b_: trials[win]["q"][b_] for b_ in (3, 4) if b_ in bits_list}, **q_rest}
            rec[f"{grp}_m_min"] = win
            del trials
        gu, dn = best["gu"], best["dn"]
        for bits in bits_list:
            Wg, Wu, Wd = gu[bits][0][3], gu[bits][1][3], dn[bits][0][3]
            rec[f"jangh_gate_up{bits}"] = nm(fg=Wg, fu=Wu); rec[f"jangh_down{bits}"] = nm(fd=Wd); rec[f"jangh_joint{bits}"] = nm(fg=Wg, fu=Wu, fd=Wd)
        for bits in AFF_BITS:
            gs = 64
            aq = lambda M: mx.stack([(lambda q, s, bi: mx.dequantize(q, s, bi, group_size=gs, bits=bits).astype(mx.float32))(
                *mx.quantize(M[i].astype(mx.bfloat16), group_size=gs, bits=bits)) for i in range(B)])
            Ag, Au, Ad = aq(W["gate"]), aq(W["up"]), aq(W["down"])
            num_gu = num_d = num_j = 0.0
            for i, t in enumerate(te):
                g, u = t["X"] @ Ag[i].T, t["X"] @ Au[i].T
                act = g * mx.sigmoid(g) * u
                num_gu += float((t["w2"] * (act @ W["down"][i].T - t["y"]) ** 2).sum())
                num_d += float((t["w2"] * (t["a"] @ Ad[i].T - t["y"]) ** 2).sum())
                num_j += float((t["w2"] * (act @ Ad[i].T - t["y"]) ** 2).sum())
            rec[f"affine_gate_up{bits}"] = num_gu / den; rec[f"affine_down{bits}"] = num_d / den; rec[f"affine_joint{bits}"] = num_j / den
        rec["bytes_per_expert"] = {f"jangh{b_}": int(2 * I * (D * b_ // 8 + 2) + D * (I * b_ // 8 + 2)) for b_ in bits_list}
        rec["bytes_per_expert"].update({f"affine{b_}": int((2 * I * D + D * I) * (b_ / 8 + 4 / 64)) for b_ in AFF_BITS})
        res[str(L)] = rec
        tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(out)
        js = " ".join(f"{b_}:{rec[f'jangh_joint{b_}']:.5f}" for b_ in bits_list)
        aj = " ".join(f"{b_}:{rec[f'affine_joint{b_}']:.5f}" for b_ in AFF_BITS)
        print(f"L{L:2d} [gu m{rec['gu_m_min']:g} dn m{rec['dn_m_min']:g}] JANGH joint {js} | affine joint {aj} "
              f"({(time.time()-tl)/60:.1f} min, total {(time.time()-t0)/60:.1f})", flush=True)
        del gu_src, dn_src, HG, HD, pg, pd, Sx, Sa, gu, dn, best, W, te; S.cache.clear(); mx.clear_cache()
    print("CURVES DONE", flush=True)


if __name__ == "__main__":
    main()
