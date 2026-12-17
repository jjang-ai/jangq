"""End-to-end held-out eval of an ASSEMBLED bundle through the runtime (INTERNAL, 2026-10-25, local-mac).

evalpass measures the routed-expert quantization alone (source embed / head / vision on both sides). This runs the bundle
exactly as it ships -- JANGT experts, MXFP8 attention, affine-8 embed / head, affine-8 vision linears, Engram from
engram/ -- through dsv41t.runtime.DSV41JT on every held-out row, and scores it against the source-exact reference saved
by the capture (ref_logits.npz: per position the reference's top-128 ids + log-probs, argmax, NLL):
  - KL over the reference's top-128 support plus one tail bucket (exact KL of the coarsened distributions: a lower bound
    on the full-vocab KL, tight when the reference tail mass is small; the tail mass is reported);
  - top-1 agreement, rank of the reference's top token in the bundle distribution (top-5 / top-10);
  - NLL of the text, and its change vs the reference's NLL.
Same distribution statistics as evalpass (mean / median / p90 / p95 / p99 / p99.9 / max, per domain, all + assistant
positions, by reference top-1 probability). Image-span targets are not scored.

  MLX_ENABLE_TF32=0 python -m dsv41t.bundle_eval --bundle BUNDLE --corpus CORPUS --capture CAPTURE --out eval/bundle.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

from dsv41t.runtime import DSV41JT
from dsv41t.evalpass import dist_stats, assistant_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True); ap.add_argument("--corpus", required=True); ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--chunk", type=int, default=1024); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    t0 = time.time()
    m = DSV41JT(a.bundle)
    tok = m.tokenizer
    R = np.load(Path(a.capture).expanduser() / "ref_logits.npz")
    have = {k.split(".")[0] for k in R.files}
    from jang_tools.dsv41.vision import prepare_vl_inputs
    rows = []
    for i, line in enumerate(open(Path(a.corpus).expanduser())):
        r = json.loads(line)
        if r["set"] == "ref" and str(i) in have:
            rows.append((i, r))
    if a.limit:
        rows = rows[: a.limit]
    print(f"loaded {time.time()-t0:.0f}s; {len(rows)} held-out rows", flush=True)
    per = {}                                                    # row -> per-position arrays
    for n_done, (i, r) in enumerate(rows):
        ids, types, ims = list(r["ids"]), None, None
        if r.get("images"):
            paths = [im["path"] for im in sorted(r["images"], key=lambda z: z["index"])]
            ids, types, ims = prepare_vl_inputs(ids, paths, m.vision_args)
            types = np.asarray(types)
        n = len(ids)
        top, lp = R[f"{i}.top"], R[f"{i}.lp"].astype(np.float32)
        assert top.shape[0] == n, (i, top.shape, n)
        am = R[f"{i}.am"]
        # first chunk holds every image span (images must be in the position-0 prefill), then fixed chunks
        first = a.chunk if types is None else max(a.chunk, int(np.max(np.nonzero(types >= 0)[0])) + 1)
        bounds = [0] + list(range(first, n, a.chunk)) + [n]
        s = m.new_session(); kl_l, t1_l, rk_l, nll_l, pt_l = [], [], [], [], []
        for c0, c1 in zip(bounds[:-1], bounds[1:]):
            kw = {}
            if types is not None:
                kw["token_types"] = types[c0:c1]
                if c0 == 0:
                    kw["images"] = ims
            lg = m.forward(ids[c0:c1], s, all_logits=True, **kw).astype(mx.float32)
            lq = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            tp, lpr = mx.array(top[c0:c1]), mx.array(lp[c0:c1])
            lq_top = mx.take_along_axis(lq, tp, axis=-1)
            pr = mx.exp(lpr); p_tail = mx.maximum(1.0 - mx.sum(pr, -1), 0.0)
            q_tail = mx.maximum(1.0 - mx.sum(mx.exp(lq_top), -1), 1e-30)
            kl = mx.sum(pr * (lpr - lq_top), -1) + mx.where(p_tail > 0, p_tail * (mx.log(mx.maximum(p_tail, 1e-30)) - mx.log(q_tail)), 0.0)
            amc = mx.array(am[c0:c1].astype(np.int32))
            t1 = mx.argmax(lq, axis=-1) == amc
            rank = mx.sum(lq > mx.take_along_axis(lq, amc[:, None], axis=-1), axis=-1)
            nxt = mx.array(np.asarray(ids[c0 + 1:c1 + 1] + ([0] if c1 == n else []), np.int32))
            nll = -mx.take_along_axis(lq, nxt[:, None], axis=-1)[:, 0]
            mx.eval(kl, t1, rank, nll, p_tail)
            kl_l.append(np.maximum(np.array(kl), 0.0)); t1_l.append(np.array(t1).astype(np.uint8)); rk_l.append(np.array(rank))
            nll_l.append(np.array(nll)); pt_l.append(np.array(p_tail))
        valid = np.ones(n, bool) if types is None else types < 0
        tv = np.concatenate([valid[1:], [False]])
        per[i] = {"kl": np.concatenate(kl_l), "t1": np.concatenate(t1_l), "rank": np.concatenate(rk_l), "nll": np.concatenate(nll_l),
                  "p_tail": np.concatenate(pt_l), "ref_nll": np.concatenate([R[f"{i}.nll"], [0.0]]).astype(np.float32),
                  "ref_top1_prob": np.exp(lp.max(axis=-1)).astype(np.float32), "tv": tv, "asst": assistant_mask(np.asarray(ids), tok) & tv,
                  "domain": r.get("domain", "?")}
        if n_done % 10 == 0:
            print(f"row {n_done + 1}/{len(rows)} ({n} tok)  {(time.time()-t0)/60:.1f} min", flush=True)

    def dist(sel, key):
        if not sel:
            return {"n": 0}
        g = lambda f: np.concatenate([per[i][f][per[i][key]] for i in sel])
        d = dist_stats(g("kl"), g("t1"), g("rank").astype(np.int64), g("nll"), g("ref_top1_prob"))
        d["ref_nll_mean"] = float(g("ref_nll").mean()); d["delta_nll"] = d["nll_mean"] - d["ref_nll_mean"]
        d["ref_tail_mass_mean"] = float(g("p_tail").mean())
        return d
    doms = sorted({per[i]["domain"] for i in per})
    res = {"bundle": str(a.bundle), "rows": len(per), "tokens": int(sum(len(v["kl"]) for v in per.values())),
           "kl": "KL(ref || bundle) over the reference top-128 support + 1 tail bucket (lower bound of full-vocab KL)",
           "all": {"all": dist(list(per), "tv"), "asst": dist(list(per), "asst")},
           "domains": {d: {"all": dist([i for i in per if per[i]["domain"] == d], "tv"),
                           "asst": dist([i for i in per if per[i]["domain"] == d], "asst")} for d in doms},
           "minutes": (time.time() - t0) / 60}
    out = Path(a.out).expanduser(); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    np.savez(out.with_suffix(".pos.npz"), **{f"{i}.{k}": v for i, d in per.items() for k, v in d.items() if k != "domain"})
    for scope in ("all", "asst"):
        q = res["all"][scope]
        print(f"{scope:4s} n {q['n']}  KL mean {q['kl_mean']:.4f} median {q['kl_median']:.5f} p99 {q['kl_p99']:.3f}  top1 {q['top1']:.4f} "
              f"top5 {q['top5']:.4f}  dNLL {q['delta_nll']:+.4f}", flush=True)
    for d in doms:
        q = res["domains"][d]["asst"]
        if q.get("n"):
            print(f"  {d:10s} asst n {q['n']:6d}  KL {q['kl_mean']:.4f} (median {q['kl_median']:.5f})  top1 {q['top1']:.4f}  dNLL {q['delta_nll']:+.4f}", flush=True)
    print(f"BUNDLE_EVAL_DONE {(time.time()-t0)/60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
