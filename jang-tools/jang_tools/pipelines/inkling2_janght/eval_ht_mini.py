"""Inkling-2-Mini fidelity eval (INTERNAL, 2026-11-20). One model loaded at a time; MLX_ENABLE_TF32=0.

  ref : python eval_mini.py ref  --model SRC_CFG_DIR --corpus capture_v2.jsonl --out evals/ref   (source, native32)
  cand: python eval_mini.py cand --model BUNDLE      --ref evals/ref --out evals/<name>.json [--fp32]

Held-out rows = `set == ref` of the capture corpus (native traces: prompt + Mini's own generation; v1 raw text).
Scored positions: native rows -> the GENERATED tokens only (memory rule: prompt-position KL is chaotic for chat models);
raw rows -> every position after the first. Lengths not multiples of 256 (corpus caps).
Reference: the SOURCE model in native32 mode (native NVFP4 / MXFP8 experts == dense fp32 at 1.9e-7, fp32 activations),
top-128 log-probs + the realized token's log-prob per scored position, chunked prefill (2048).
Metrics per candidate: KL(ref || cand) on the ref top-128 renormalized (median / mean / p90 / p99), top-1 agreement,
top-5 contains ref top-1, mean dNLL of the realized token; overall, per domain, per effort, per kind.
A BF16-harness control (`cand` on the source itself) must give KL 0 / top-1 100% (harness self-check).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "pylib")); sys.path.insert(0, str(Path(__file__).resolve().parent))
TOPK, CHUNK = 128, 2048
MM, THINK, TEXT, END_MSG, EOS = 200001, 200008, 200004, 200010, 200006


def decisive(ids, lo):
    """Scored positions (index into ids[lo:]) of rare decisive tokens: think_close = <|end_message|> closing a
    thinking segment; eos = <|content_model_end_sampling|>. (GLM-5.3 lesson: low-bit scale shrinkage suppresses the
    close-reasoning token while KL stays good.)"""
    out, seg = {"think_close": [], "eos": [], "open_think": [], "open_text": [], "open_call": []}, None
    for t in range(len(ids)):
        if t > 0 and ids[t - 1] == MM:
            seg = "think" if ids[t] == THINK else "other"
            if t >= lo:   # segment opening decision: think / answer text / tool call (tool name's first token)
                out["open_think" if ids[t] == THINK else "open_text" if ids[t] == TEXT else "open_call"].append(t - lo)
        if t >= lo:
            if ids[t] == END_MSG and seg == "think":
                out["think_close"].append(t - lo)
            elif ids[t] == EOS:
                out["eos"].append(t - lo)
    return out


def rows_ref(corpora):
    for line in (l for c in corpora for l in open(c)):
        r = json.loads(line)
        if r["set"] != "ref":
            continue
        n = r["n_tok"]
        lo = (r["prompt_n"] if r["kind"] == "native" else 1)
        if lo >= n:
            continue
        yield r, lo


def forward_logprobs(model, ids, images=None):
    """images: list of image paths (vision rows): features scattered over the image tokens (vision tower as loaded)."""
    cache = model.make_cache(); outs = []
    emb = None
    if images:
        from vis_set_mini import preprocess
        pv, grid = preprocess(images[0])
        emb = model.get_input_embeddings(mx.array([ids]), pv, [grid])     # tower casts to its own dtype; emb = text dtype
    for s in range(0, len(ids), CHUNK):
        if emb is not None:
            lg = model.logits(model.model(None, cache, inputs_embeds=emb[:, s:s + CHUNK]))[0].astype(mx.float32)
        else:
            lg = model(mx.array([ids[s:s + CHUNK]]), cache)[0].astype(mx.float32)
        outs.append(lg - mx.logsumexp(lg, axis=-1, keepdims=True)); mx.eval(outs[-1])
    return mx.concatenate(outs, axis=0)                       # (T, V) log-probs; position t predicts token t+1


def load(model_dir, native, fp32, vision=False):
    from jang_tools.inkling2.load import load_inkling2
    if native:
        m, _ = load_inkling2(model_dir, load_vision=vision, native_experts=True, dtype=None, verbose=False)
    else:
        m, _ = load_inkling2(model_dir, load_vision=vision, dtype=None if fp32 else mx.bfloat16,
                             expert_dtype=mx.float32 if fp32 else mx.bfloat16, verbose=False)
    if fp32:
        m.set_dtype(mx.float32)
    if vision and getattr(m, "vision_tower", None) is not None:
        m.vision_tower.set_dtype(mx.bfloat16)      # shipped BF16 tower in every arm (ref and candidates alike)
    mx.eval(m.parameters())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("ref", "cand")); ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", action="append", default=[]); ap.add_argument("--ref"); ap.add_argument("--out", required=True)
    ap.add_argument("--fp32", action="store_true", help="cand: fp32 activations (default bf16 = the shipping dtype)")
    ap.add_argument("--native", action="store_true", help="cand: load the model dir as a SOURCE in native32 mode")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--vision", action="store_true", help="load the vision tower (needed when the corpus/ref has image rows)")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    mx.set_cache_limit(8 << 30)
    t0 = time.time()
    if a.mode == "ref":
        model = load(a.model, native=True, fp32=True, vision=a.vision)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        meta = []
        for i, (r, lo) in enumerate(rows_ref(a.corpus)):
            if a.max_rows and i >= a.max_rows:
                break
            ids = r["ids"]; lp = forward_logprobs(model, ids, r.get("images"))
            sl = lp[lo - 1: len(ids) - 1]                     # predicts tokens lo .. n-1
            tok = mx.array(ids[lo:])
            top_i = mx.argsort(-sl, axis=-1)[:, :TOPK]
            top_v = mx.take_along_axis(sl, top_i, axis=-1)
            real = mx.take_along_axis(sl, tok[:, None], axis=-1)[:, 0]
            mx.save_safetensors(str(out / f"r{i:05d}.safetensors"),
                                {"ids": mx.array(ids, dtype=mx.int32), "top_i": top_i.astype(mx.int32), "top_v": top_v, "real": real})
            meta.append({"i": i, "id": r["id"], "domain": r["domain"], "kind": r["kind"], "effort": r.get("effort"),
                         "lo": lo, "n": len(ids), "images": r.get("images")})
            if i % 20 == 0:
                print(f"ref row {i} ({sum(m_['n'] - m_['lo'] for m_ in meta)} positions, {(time.time() - t0) / 60:.1f} min)", flush=True)
        (out / "REF.json").write_text(json.dumps({"model": a.model, "rows": meta, "topk": TOPK}, indent=1))
        print(f"REF DONE {len(meta)} rows {(time.time() - t0) / 60:.1f} min", flush=True)
        return
    ref = Path(a.ref); R = json.loads((ref / "REF.json").read_text())
    vis = any(m_.get("images") for m_ in R["rows"])
    model = load(a.model, native=a.native, fp32=a.fp32, vision=vis)
    acc = collections.defaultdict(lambda: {"kl": [], "top1": 0, "top5": 0, "dnll": 0.0, "n": 0})
    dec = collections.defaultdict(lambda: {"ref": [], "cand": [], "top1": [], "reftop1": []})
    for m_ in R["rows"]:
        d = mx.load(str(ref / f"r{m_['i']:05d}.safetensors"))
        ids = [int(x) for x in np.array(d["ids"])]
        lp = forward_logprobs(model, ids, m_.get("images"))[m_["lo"] - 1: len(ids) - 1]
        ti, tv = d["top_i"], d["top_v"]
        p = mx.softmax(tv, axis=-1)                           # ref top-128 renormalized
        cq = mx.take_along_axis(lp, ti, axis=-1)
        q = cq - mx.logsumexp(cq, axis=-1, keepdims=True)
        kl = mx.sum(p * (mx.log(mx.maximum(p, 1e-30)) - q), axis=-1)
        c_top = mx.argsort(-lp, axis=-1)[:, :5]
        top1 = (c_top[:, 0] == ti[:, 0]); top5 = mx.any(c_top == ti[:, :1], axis=-1)
        tok = mx.array(ids[m_["lo"]:])
        dnll = d["real"] - mx.take_along_axis(lp, tok[:, None], axis=-1)[:, 0]
        clp = mx.take_along_axis(lp, tok[:, None], axis=-1)[:, 0]
        mx.eval(kl, top1, top5, dnll, clp)
        if m_["kind"] == "native":
            rr, cc = np.array(d["real"], np.float64), np.array(clp, np.float64)
            ct0, rt0, tk = np.array(c_top[:, 0]), np.array(ti[:, 0]), np.array(tok)
            for name, pos in decisive(ids, m_["lo"]).items():
                dec[name]["ref"] += rr[pos].tolist(); dec[name]["cand"] += cc[pos].tolist()
                dec[name]["top1"] += (ct0[pos] == tk[pos]).tolist(); dec[name]["reftop1"] += (rt0[pos] == tk[pos]).tolist()
        kln = np.array(kl, np.float64)
        for key in ("all", f"domain/{m_['domain']}", f"kind/{m_['kind']}", f"effort/{m_['effort']}"):
            g = acc[key]; g["kl"].append(kln); g["top1"] += int(top1.sum().item()); g["top5"] += int(top5.sum().item())
            g["dnll"] += float(dnll.sum().item()); g["n"] += len(kln)
    res = {}
    for k, g in sorted(acc.items()):
        kl = np.concatenate(g["kl"])
        res[k] = {"positions": g["n"], "kl_median": float(np.median(kl)), "kl_mean": float(kl.mean()),
                  "kl_p90": float(np.percentile(kl, 90)), "kl_p99": float(np.percentile(kl, 99)),
                  "top1": g["top1"] / g["n"], "top5_has_ref_top1": g["top5"] / g["n"], "dnll_mean": g["dnll"] / g["n"]}
    dres = {}
    for name in ("think_close", "eos", "open_think", "open_text"):   # must exist in any native held-out set
        if not dec[name]["ref"]:
            raise SystemExit(f"INVALID: no {name} positions in the native held-out rows")
    for name, g in list(dec.items()):
        r_, c_ = np.array(g["ref"]), np.array(g["cand"])
        if not len(r_):
            continue   # open_call: only when the held-out rows contain tool calls
        dres[name] = {"n": len(r_), "log_geo_ratio_ref_over_cand": float((r_ - c_).mean()),
                      "p_ref_median": float(np.median(np.exp(r_))), "p_cand_median": float(np.median(np.exp(c_))),
                      "frac_cand_below_tenth_of_ref": float(((c_ - r_) < np.log(0.1)).mean()),
                      "cand_top1_is_realized": float(np.mean(g["top1"])), "ref_top1_is_realized": float(np.mean(g["reftop1"]))}
    Path(a.out).write_text(json.dumps({"model": a.model, "fp32": a.fp32, "native": a.native, "ref": str(ref),
                                       "minutes": (time.time() - t0) / 60, "metrics": res, "decisive": dres}, indent=1))
    al = res["all"]
    print(f"EVAL {a.model}: KL median {al['kl_median']:.5f} mean {al['kl_mean']:.5f} p99 {al['kl_p99']:.4f}  "
          f"top1 {al['top1']*100:.2f}%  dNLL {al['dnll_mean']:+.4f}  ({al['positions']} positions, {(time.time()-t0)/60:.1f} min)", flush=True)
    for name, v in dres.items():
        print(f"DECISIVE {name}: n {v['n']}  P_ref/P_cand geo x{np.exp(v['log_geo_ratio_ref_over_cand']):.3f}  "
              f"median P ref {v['p_ref_median']:.4f} cand {v['p_cand_median']:.4f}  "
              f"cand < ref/10: {v['frac_cand_below_tenth_of_ref']*100:.1f}%  top-1 = realized: cand {v['cand_top1_is_realized']*100:.1f}% "
              f"ref {v['ref_top1_is_realized']*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
