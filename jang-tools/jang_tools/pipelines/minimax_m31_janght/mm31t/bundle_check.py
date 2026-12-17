"""An assembled bundle through vMLX vs what it should compute (INTERNAL, 2026-10-27, local-mac).

Bundle: vmlx_engine.utils.jang_loader.load_jang_model (jang_config format jangtq2 -> JANG v2 loader; fused JANGT
kernels with the SwiGLU-OAI activation, mixed MXFP8 / affine trunk).
Reference ("ref_jt"): what the bundle encodes, built independently, layer-outer:
  - the source trunk (mm31t.layers: MXFP8 exact) or, for an affine trunk class, the same mm31t.trunk stage tensors;
  - the stage's JANGT routed experts through evalpass.moe_jt (unfused per-projection path, OAI applied in Python);
  - the embedding / head stage tensors the bundle was assembled from.
Scale control ("ref_src"): the same with the source NVFP4 experts. The check must show KL(ref_jt || bundle) far below
KL(ref_src || bundle) (otherwise it cannot tell a broken runtime from the quantization itself).
Decode parity: the bundle's prefill of P tokens then one-token steps vs its own full prefill at the same positions.
Rows: held-out rows of the corpus, first --tok tokens (default 3011: past the 16 x 128 = 2048 keys MSA selects, so the
sparse selection is exercised; not a multiple of the 128-token block or of any kernel tile).

  MLX_ENABLE_TF32=0 python -m mm31t.bundle_check --bundle B --src SRC --vmlx VMLX_R6 --stage STAGE --trunk-root T \
      --corpus C --out check.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mm31t import layers as LY


def logp(x):
    x = x.astype(mx.float32)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def compare(lp_ref, lp_q):
    """KL(ref || q) per position, top-1 agreement, max |d logit-prob|."""
    kl = mx.sum(mx.exp(lp_ref) * (lp_ref - lp_q), axis=-1)
    t1 = mx.argmax(lp_ref, axis=-1) == mx.argmax(lp_q, axis=-1)
    mx.eval(kl, t1)
    kl, t1 = np.array(kl), np.array(t1)
    return {"n": int(kl.size), "kl_mean": float(kl.mean()), "kl_p99": float(np.quantile(kl, 0.99)),
            "kl_max": float(kl.max()), "top1": float(t1.mean())}


def main():
    ap = argparse.ArgumentParser()
    for k in ("bundle", "src", "vmlx", "stage", "corpus", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--trunk-root", default=None)
    ap.add_argument("--head", default=None, help="head stage file the bundle was assembled from (default TRUNK/aN)")
    ap.add_argument("--embed", default=None, help="embedding stage file (default TRUNK/aN)")
    ap.add_argument("--rows", type=int, default=4); ap.add_argument("--tok", type=int, default=3011)
    ap.add_argument("--decode", type=int, default=48)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    t0 = time.time()
    M, SF = LY.vmlx(a.vmlx)
    from mm31t import evalpass as EP
    from mm31t.capture import moe_forward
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
    ids = [r["ids"][: a.tok + a.decode] for r in rows]
    assert rows, "no held-out rows long enough"

    # ---- bundle
    model, _ = jang_loader.load_jang_model(str(bundle))
    print(f"bundle loaded {time.time() - t0:.0f}s, layers {NL}, active {mx.get_active_memory() / 2**30:.1f} GiB",
          flush=True)
    lp_b, dec = [], []
    for x in ids:
        cache = model.make_cache()
        full = logp(model(mx.array(x[: a.tok])[None], cache=cache)[0])
        mx.eval(full)
        lp_b.append(full)
        cache = model.make_cache()
        P = a.tok - a.decode
        model(mx.array(x[:P])[None], cache=cache)
        steps = []
        for t in range(P, a.tok):
            steps.append(logp(model(mx.array(x[t:t + 1])[None], cache=cache)[0, -1]))
        st = mx.stack(steps)
        mx.eval(st)
        dec.append(compare(full[P:a.tok], st))
    del model
    mx.clear_cache()

    # ---- references (layer-outer)
    emb_sf = mx.load(str(Path(a.embed or Path(a.trunk_root) / f"a{jc['embed_bits']}" / "embed.safetensors").expanduser()))
    tab = mx.dequantize(emb_sf["embed_tokens.weight"], emb_sf["embed_tokens.scales"], emb_sf["embed_tokens.biases"],
                        group_size=64, bits=jc["embed_bits"]).astype(mx.bfloat16)
    hs = {"jt": [tab[mx.array(x[: a.tok])][None] for x in ids]}
    hs["src"] = list(hs["jt"])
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
        for key in ("jt", "src"):
            for i, h in enumerate(hs[key]):
                cache = M.MiniMaxM3SparseCache() if args.is_sparse(L) else None
                xa = layer.input_layernorm(h)
                h2 = h + layer.self_attn(xa, "causal", cache)
                xn = layer.post_attention_layernorm(h2)
                if not moe:
                    y = h2 + layer.mlp(xn)
                elif key == "jt":
                    y = h2 + EP.moe_jt(M, layer.mlp, xn, jt)
                else:
                    y = h2 + moe_forward(M, layer.mlp, xn, None)
                mx.eval(y)
                hs[key][i] = y
        if old:
            EP.swap(layer, old)
        del layer, jt
        mx.clear_cache()
        print(f"ref L{L:02d} {time.time() - t0:.0f}s", flush=True)
    head = LY.Head(M, src, args)
    hq = EP.affine_modules(mx.load(str(Path(a.head or Path(a.trunk_root) / f"a{jc['head_bits']}" / "head.safetensors")
                                       .expanduser())))["lm_head"]
    res = {"bundle": str(bundle), "layers": NL, "rows": [r["id"] for r in rows], "tok": a.tok, "per_row": []}
    for i in range(len(ids)):
        out = {}
        for key in ("jt", "src"):
            xn = head.norm(hs[key][i][0])
            out[f"ref_{key}_vs_bundle"] = compare(logp(hq(xn)), lp_b[i])
        out["decode_vs_prefill"] = dec[i]
        res["per_row"].append(out)
        print(json.dumps(out), flush=True)
    agg = {k: float(np.mean([r[k]["kl_mean"] for r in res["per_row"]])) for k in res["per_row"][0]}
    res["kl_mean"] = agg
    res["pass"] = bool(agg["ref_jt_vs_bundle"] < 0.1 * agg["ref_src_vs_bundle"]
                       and all(r["decode_vs_prefill"]["top1"] >= 0.95 for r in res["per_row"]))
    res["minutes"] = (time.time() - t0) / 60
    Path(a.out).expanduser().write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(agg), "PASS" if res["pass"] else "FAIL", flush=True)


if __name__ == "__main__":
    main()
