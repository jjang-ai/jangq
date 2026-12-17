"""Noise-floor controls for mm31t.bundle_check on the full bundle (INTERNAL, 2026-10-28, Apple Silicon workstation).

The final bundle's check failed on one row of four: the long-document row (KL(ref_jt || bundle) 1.04, decode vs
prefill top-1 0.9375), while the other three passed 25-50x under the scale control. M3.1's long-document prompt
positions are chaotic (evalpass floor: a 1-ulp kick on the layer-3 input alone gives all-position KL 2.05 on the long
domain). On the same rows and tokens as bundle_check:
  ref floor  ref_jt vs ref_jt with a 1-ulp bf16 kick (evalpass.ulp_kick) on the layer-3 input, all positions
  rt floor   the bundle's one-shot prefill vs its own prefill in --split-token chunks (same math, other reduction
             order) over the last --decode positions, the window of bundle_check's decode_vs_prefill
A row whose bundle_check deviation is within these floors differs by numerics; one above them is a defect.

  MLX_ENABLE_TF32=0 python -m mm31t.bundle_floor --bundle B --src SRC --vmlx R6 --stage STAGE --trunk-root T \
      --head H --embed E --corpus C --out floor.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx

from mm31t import layers as LY
from mm31t.bundle_check import compare, logp


def main():
    ap = argparse.ArgumentParser()
    for k in ("bundle", "src", "vmlx", "stage", "corpus", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--trunk-root", default=None); ap.add_argument("--head", default=None)
    ap.add_argument("--embed", default=None)
    ap.add_argument("--rows", type=int, default=4); ap.add_argument("--tok", type=int, default=3011)
    ap.add_argument("--decode", type=int, default=48); ap.add_argument("--kick-layer", type=int, default=3)
    ap.add_argument("--split", type=int, default=1999)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    t0 = time.time()
    M, SF = LY.vmlx(a.vmlx)
    from mm31t import evalpass as EP
    from vmlx_engine.utils import jang_loader

    bundle, stage = Path(a.bundle).expanduser(), Path(a.stage).expanduser()
    bcfg = json.loads((bundle / "config.json").read_text())
    NL = bcfg["text_config"]["num_hidden_layers"]
    jc = bcfg["jang_config"]
    src = LY.Source(a.src)
    cfg = dict(src.cfg, text_config=dict(src.cfg["text_config"], num_hidden_layers=NL))
    args = M.ModelArgs.from_dict({k: v for k, v in cfg.items() if k != "vision_config"})
    D, I, E = args.hidden_size, args.intermediate_size, args.num_local_experts

    rows = [json.loads(l) for l in open(a.corpus)]
    rows = sorted([r for r in rows if r["set"] == "ref" and r["n_tok"] >= a.tok + a.decode], key=lambda r: r["id"])
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r["domain"], r)
    rows = list(by_dom.values())[: a.rows]
    ids = [r["ids"][: a.tok] for r in rows]

    # ---- runtime floor: one-shot prefill vs chunked prefill, last --decode positions
    model, _ = jang_loader.load_jang_model(str(bundle))
    rt = []
    for x in ids:
        full = logp(model(mx.array(x)[None], cache=model.make_cache())[0])[-a.decode:]
        cache, parts = model.make_cache(), []
        for s in range(0, len(x), a.split):
            parts.append(model(mx.array(x[s:s + a.split])[None], cache=cache)[0])
            mx.eval(parts[-1])
        split = logp(mx.concatenate(parts, axis=0))[-a.decode:]
        rt.append(compare(full, split))
        mx.clear_cache()
    del model
    mx.clear_cache()
    print(f"runtime floor done {time.time() - t0:.0f}s", flush=True)

    # ---- reference floor: ref_jt vs ref_jt with a 1-ulp kick on the kick layer's input (as bundle_check's ref_jt)
    emb_sf = mx.load(str(Path(a.embed or Path(a.trunk_root) / f"a{jc['embed_bits']}" / "embed.safetensors").expanduser()))
    tab = mx.dequantize(emb_sf["embed_tokens.weight"], emb_sf["embed_tokens.scales"], emb_sf["embed_tokens.biases"],
                        group_size=64, bits=jc["embed_bits"]).astype(mx.bfloat16)
    hs = {"jt": [tab[mx.array(x)][None] for x in ids]}
    hs["kick"] = list(hs["jt"])
    del tab, emb_sf
    plan = jc["trunk"]
    for L in range(NL):
        layer = LY.load_layer(M, SF, src, args, L)
        moe = args.is_moe(L)
        tm = {}
        for c, f in plan.items():
            if f != "mxfp8":
                sf = EP.affine_modules(mx.load(str(Path(a.trunk_root).expanduser() / f / f"L{L:02d}.safetensors")))
                tm.update({p: m for p, m in sf.items() if EP.trunk_class(p) == c})
        old = EP.swap(layer, tm) if tm else None
        jt = EP.load_jt(stage, L, D, I, E)[0] if moe else None
        for key in ("jt", "kick"):
            for i, h in enumerate(hs[key]):
                if key == "kick" and L == a.kick_layer:
                    h = EP.ulp_kick(h, L * 1_000_003 + i)
                cache = M.MiniMaxM3SparseCache() if args.is_sparse(L) else None
                h2 = h + layer.self_attn(layer.input_layernorm(h), "causal", cache)
                xn = layer.post_attention_layernorm(h2)
                y = h2 + (EP.moe_jt(M, layer.mlp, xn, jt) if moe else layer.mlp(xn))
                mx.eval(y)
                hs[key][i] = y
        if old:
            EP.swap(layer, old)
        del layer, jt
        mx.clear_cache()
    head = LY.Head(M, src, args)
    hq = EP.affine_modules(mx.load(str(Path(a.head or Path(a.trunk_root) / f"a{jc['head_bits']}" / "head.safetensors")
                                       .expanduser())))["lm_head"]
    res = {"bundle": str(bundle), "rows": [r["id"] for r in rows], "tok": a.tok, "kick_layer": a.kick_layer,
           "split": a.split, "per_row": []}
    for i, r in enumerate(rows):
        lj, lk = (logp(hq(head.norm(hs[k][i][0]))) for k in ("jt", "kick"))
        out = {"id": r["id"], "domain": r["domain"], "ref_floor": compare(lj, lk),
               "ref_floor_last": compare(lj[-a.decode:], lk[-a.decode:]), "rt_floor": rt[i]}
        res["per_row"].append(out)
        print(json.dumps(out), flush=True)
    res["minutes"] = (time.time() - t0) / 60
    Path(a.out).expanduser().write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
