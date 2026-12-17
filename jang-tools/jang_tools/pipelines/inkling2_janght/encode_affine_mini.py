"""Inkling-2-Mini routed experts -> MLX affine (JANG_4M tier): GPTQ + AWQ (INTERNAL, 2026-11-20). MLX_ENABLE_TF32=0.
Port of ornt.encode_affine (Ornith-1.5) to Inkling2:
  * Weights: make_srcview fp32 (exact NVFP4 / MXFP8 dequant), gate/up de-interleaved; cast to bf16 before quantizing
    (ornt's encode_proj contract; bf16 rounding of the dequantized values is ~2^-9 relative, far below 4-bit error).
  * Hessians: capture-v3, ALL passes pooled (loop layers: one weight serves 3 passes); --hessian shrink = n05 recipe
    pooled shrinkage on every expert (Flint's 4M-B winner), else each expert's own (RTN below --min-ratio rows).
  * AWQ on the gate/up input ONLY. That input is post_attention_layernorm(mlp_input(...)) = PLAIN RMSNorm w * x_hat
    (Inkling2RMSNorm, NO +1 shift), shared by the router and all experts -> ONE scale s folded into the norm:
    n' = bf16(n / s), realized s_eff = n / n' (channels with n == 0 or a non-finite ratio keep s_eff = 1); experts'
    gate/up columns and the ROUTER columns are multiplied by s_eff (router stays fp32 in the bundle: exact). In loop
    layers the same norm runs in every pass after the message gate -> the fold stays exact for all passes.
    NO down-input AWQ: Ornith folds s2 into up rows because silu(g)*u is linear in u; Inkling's act uses softcap(u, 25)
    = 25 tanh(u/25), NOT linear in u -> that fold would change the function.
  * alpha grid-searched on the routing-mass-weighted, Hessian-weighted RTN error of high-mass experts; 0 always scored.
Output <out>/L##.safetensors: model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases} and
<out>/awq/L##.safetensors {s_in_realized, norm_new (bf16), router_new (fp32)} + report.json. Resumable per layer.

  python encode_affine_mini.py --srcview SV --hess-dir V3/hess --out OUT [--bits 4] [--gs 64] [--hessian shrink] [--awq 0.25,0.5,0.75]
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

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))


def fold_plain(n0: np.ndarray, s: np.ndarray):
    """Plain RMSNorm (w * x_hat) fold: n' = bf16(n / s); realized s_eff = n / n'. Unchanged channels keep s_eff 1."""
    n_new = np.asarray(mx.array((n0 / s).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32), np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_eff = n0 / n_new
    bad = ~np.isfinite(s_eff) | (s_eff <= 0) | (n0 == 0)
    s_eff[bad] = 1.0; n_new[bad] = n0[bad]
    return s_eff, n_new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--hess-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=4); ap.add_argument("--gs", type=int, default=64)
    ap.add_argument("--hessian", choices=("own", "shrink"), default="shrink")
    ap.add_argument("--awq", default="0.25,0.5,0.75", help="alpha grid ('' = no AWQ)")
    ap.add_argument("--awq-sample", type=int, default=24); ap.add_argument("--min-ratio", type=float, default=4.0)
    ap.add_argument("--chunk", type=int, default=16); ap.add_argument("--rtn", action="store_true")
    ap.add_argument("--layers", default="all")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    import ornt.encode_affine as EA
    EA.GS = a.gs
    from ornt.encode_affine import encode_proj, awq_norm, awq_search, rebuild_H
    from n05.hess_cpu import HessStore
    from n05.recipe import hessian as n05_hessian, TAU
    from safetensors.numpy import load_file
    mx.set_cache_limit(4 * 2 ** 30)
    sv_dir = Path(a.srcview)
    tc = json.loads((sv_dir / "SRCVIEW.json").read_text())["config"]["text_config"]
    nL, I = tc["num_hidden_layers"], tc["intermediate_size"]
    ne = mx.load(str(sv_dir / "nonexperts.safetensors"))
    out = Path(a.out); (out / "awq").mkdir(parents=True, exist_ok=True)
    repf = out / "report.json"; rep = json.loads(repf.read_text()) if repf.exists() else {}
    grid = [float(x) for x in a.awq.split(",") if x.strip()]
    layers = list(range(nL)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    t0 = time.time()
    for L in layers:
        f = out / f"L{L:02d}.safetensors"
        if f.exists():
            continue
        tl = time.time()
        hfile = Path(a.hess_dir) / f"L{L:02d}.safetensors"
        hf = load_file(str(hfile)); rows = np.asarray(hf["rows"], np.float64); wsum = np.asarray(hf["wsum"], np.float64)
        sv = mx.load(str(sv_dir / "experts" / f"L{L:02d}.safetensors"))
        Wg, Wu, Wd = (sv[n].astype(mx.bfloat16) for n in ("gate", "up", "down")); mx.eval(Wg, Wu, Wd); del sv
        E, _, D = Wg.shape
        norm_key, router_key = f"model.layers.{L}.post_attention_layernorm.weight", f"model.layers.{L}.mlp.gate.weight"
        cs_in, awq_meta = None, {}
        if grid and not a.rtn:
            m1 = np.asarray(hf["gu_diag"], np.float64) + np.asarray(hf["gu_mean"], np.float64) ** 2
            sx1 = np.sqrt(np.maximum((wsum[:, None] * m1).sum(0) / max(wsum.sum(), 1e-30), 0))
            samp = [int(e) for e in np.argsort(-wsum) if rows[e] >= a.min_ratio * D][: a.awq_sample]
            H1s = {e: rebuild_H(hf, "gu", e, np.triu_indices(D)) for e in samp}
            n0 = np.asarray(ne[norm_key].astype(mx.float32), np.float64)

            def s_real(al):
                return (np.ones(D), n0) if al == 0 else fold_plain(n0, awq_norm(sx1, al))
            al1, e1 = awq_search([Wg, Wu], H1s, wsum, lambda e, al: s_real(al)[0], grid, a.bits); del H1s
            if os.environ.get("INK2_AWQ_FORCE"):                       # TEST ONLY
                al1 = float(os.environ["INK2_AWQ_FORCE"])
            s_in, n_new = s_real(al1)
            sm = mx.array(s_in.astype(np.float32))[None, None, :]
            Wg = (Wg.astype(mx.float32) * sm).astype(mx.bfloat16); Wu = (Wu.astype(mx.float32) * sm).astype(mx.bfloat16)
            mx.eval(Wg, Wu)
            Wr = np.asarray(ne[router_key].astype(mx.float32), np.float64) * s_in[None, :]
            mx.save_safetensors(str(out / "awq" / f"L{L:02d}.safetensors"),
                                {"s_in_realized": mx.array(s_in.astype(np.float32)),
                                 "norm_new": mx.array(n_new.astype(np.float32)).astype(mx.bfloat16),
                                 "router_new": mx.array(Wr.astype(np.float32))},
                                metadata={"alpha_gu": str(al1), "norm_key": norm_key, "router_key": router_key,
                                          "norm_convention": "plain (w * x_hat), no +1"})
            cs_in = np.broadcast_to(s_in, (E, D))
            awq_meta = {"alpha_gu": al1, "search_rel_err_gu": e1, "sample_experts": len(samp), "down_awq": "off (softcap(u) not linear)"}
            print(f"  L{L} AWQ alpha gu {al1} (rel RTN err {e1[str(al1)]:.4f})", flush=True)
        hfuns = {"gu": None, "dn": None}
        if a.hessian == "shrink" and not a.rtn:
            for pre_ in ("gu", "dn"):
                HSx = HessStore(str(hfile), pre_); poolx = HSx.pooled()
                hfuns[pre_] = (lambda HS_, P_, t_: (lambda e: n05_hessian(HS_.cov(e), HS_.mean[e], HS_.rows[e], P_, 0.0, t_)))(HSx, poolx, TAU[pre_])
        tens, lrep = {}, {}
        Wgu = mx.concatenate([Wg, Wu], axis=1); del Wg, Wu
        Pgu, Sgu, Bgu, _, summ_gu = encode_proj(Wgu, hf, "gu", rows, a.bits, a.rtn, a.min_ratio, a.chunk, f"L{L}.gate_up",
                                                col_scale=cs_in, row_w=None, hfun=hfuns["gu"])
        del Wgu
        Pd, Sd, Bd, _, summ_dn = encode_proj(Wd, hf, "dn", rows, a.bits, a.rtn, a.min_ratio, a.chunk, f"L{L}.down",
                                             col_scale=None, row_w=None, hfun=hfuns["dn"])
        outp = f"model.layers.{L}.mlp.switch_mlp"
        for proj, (P, S, B), summ in (("gate_proj", (Pgu[:, :I], Sgu[:, :I], Bgu[:, :I]), summ_gu),
                                      ("up_proj", (Pgu[:, I:], Sgu[:, I:], Bgu[:, I:]), summ_gu),
                                      ("down_proj", (Pd, Sd, Bd), summ_dn)):
            tens.update({f"{outp}.{proj}.weight": P, f"{outp}.{proj}.scales": S, f"{outp}.{proj}.biases": B})
            lrep[f"{outp}.{proj}"] = {"bits": a.bits, "group_size": a.gs, **summ, **({"awq": awq_meta} if awq_meta and proj != "down_proj" else {})}
        mx.eval(list(tens.values()))
        meta = {"bits": str(a.bits), "group_size": str(a.gs),
                "method": ("rtn" if a.rtn else "gptq") + ("-shrink" if a.hessian == "shrink" else "") + ("+awq-gu" if awq_meta else "")}
        tmp = out / f".L{L:02d}.tmp.safetensors"; mx.save_safetensors(str(tmp), tens, metadata=meta); tmp.replace(f)
        rep[str(L)] = lrep; repf.write_text(json.dumps(rep, indent=1))
        print(f"L{L} done {time.time()-tl:.0f}s  gu {summ_gu.get('gptq')}/{E} gptq, dn {summ_dn.get('gptq')}/{E} gptq  "
              f"(total {(time.time()-t0)/60:.1f} min)", flush=True)
        del tens, hf; mx.clear_cache()
    print("ENCODE-AFFINE DONE", flush=True)


if __name__ == "__main__":
    main()
