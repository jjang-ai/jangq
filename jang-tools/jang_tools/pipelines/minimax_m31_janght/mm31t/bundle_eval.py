"""Held-out evaluation of an assembled MiniMax-M3.1 bundle through vMLX (INTERNAL, 2026-10-27, local-mac).

evalpass measures one quantized part at a time with source weights elsewhere. This runs the bundle as it ships (JANGT
experts, trunk as assembled, quantized embedding / head; vmlx_engine.utils.jang_loader.load_jang_model, fused kernels,
chunked prefill with the model's cache as served) on every held-out row and scores it against the source reference
saved by the capture (ref_logits.npz: per position the reference's top-128 ids + log-probs, logsumexp, argmax):
  - KL over the reference's top-128 support plus one tail bucket (exact KL of the coarsened distributions: a lower
    bound on the full-vocabulary KL, tight when the tail mass is small; the mean tail mass is reported);
  - top-1 agreement with the reference argmax; rank of the reference's top token (top-5 / top-10);
  - NLL of the text under the bundle vs the reference's (nll.json);
  - per domain, over all positions and assistant positions, and by the reference's top-1 probability;
  - adaptive decision gate: at every assistant turn start, the bundle's P(<mm:think>) vs the reference's
    (decisions.jsonl): think / skip agreement and mean |dP(think)|, per domain and effort.

  MLX_ENABLE_TF32=0 python -m mm31t.bundle_eval --bundle B --vmlx VMLX_R6 --corpus C --capture CAP --out eval.json
      [--max-tok N] (per-domain token cap, like evalpass)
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

from mm31t.capture import SKIP, THINK, decisions
from mm31t.evalpass import assistant_targets, select_rows

BINS = (0.0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.01)


def stats(kl, t1, rank, tail):
    if len(kl) == 0:
        return {"n": 0}
    q = np.quantile(kl, [0.5, 0.9, 0.99, 0.999])
    return {"n": int(len(kl)), "kl_mean": float(kl.mean()), "kl_median": float(q[0]), "kl_p90": float(q[1]),
            "kl_p99": float(q[2]), "kl_p999": float(q[3]), "kl_max": float(kl.max()), "top1": float(t1.mean()),
            "top5": float((rank < 5).mean()), "top10": float((rank < 10).mean()), "tail_mass": float(tail.mean())}


def main():
    ap = argparse.ArgumentParser()
    for k in ("bundle", "vmlx", "corpus", "capture", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--max-tok", type=int, default=0); ap.add_argument("--chunk", type=int, default=2048)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    t0 = time.time()
    sys.path.insert(0, str(Path(a.vmlx).expanduser()))
    from vmlx_engine.utils import jang_loader

    cap = Path(a.capture).expanduser()
    ref = np.load(cap / "ref_logits.npz")
    ref_nll = json.loads((cap / "nll.json").read_text())
    ref_dec = {(d["id"], d["pos"]): d for d in map(json.loads, open(cap / "decisions.jsonl")) if d["set"] == "ref"}
    rows = [json.loads(l) for l in open(a.corpus)]
    rows = select_rows(sorted([r for r in rows if r["set"] == "ref"], key=lambda r: r["id"]), a.max_tok)
    missing = [r["id"] for r in rows if f"{r['id']}|top_idx" not in ref.files]
    if missing:
        raise SystemExit(f"{len(missing)} held-out rows have no saved reference (wrong capture?): {missing[:3]}")
    model, _ = jang_loader.load_jang_model(str(Path(a.bundle).expanduser()))
    print(f"bundle loaded {time.time() - t0:.0f}s; active {mx.get_active_memory() / 2**30:.1f} GiB; rows {len(rows)} "
          f"tokens {sum(r['n_tok'] for r in rows)}", flush=True)
    acc, dec, nlls = {}, [], []
    for ri, r in enumerate(rows):
        ids = r["ids"]
        n = len(ids)
        ti, tlp = ref[f"{r['id']}|top_idx"], ref[f"{r['id']}|top_lp"]
        amax = ref[f"{r['id']}|argmax"]
        am = assistant_targets(ids)
        pos_dec = set(decisions(ids))
        cache = model.make_cache()
        tok_lp = []
        for s in range(0, n, a.chunk):
            e = min(s + a.chunk, n)
            lg = model(mx.array(ids[s:e])[None], cache=cache)[0].astype(mx.float32)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            q = mx.take_along_axis(lp, mx.array(ti[s:e]), axis=-1)
            p_top = mx.exp(mx.array(tlp[s:e]))
            tail_p = mx.maximum(1.0 - p_top.sum(-1), 1e-12); tail_q = mx.maximum(1.0 - mx.exp(q).sum(-1), 1e-12)
            kl = (p_top * (mx.array(tlp[s:e]) - q)).sum(-1) + tail_p * (mx.log(tail_p) - mx.log(tail_q))
            ra = mx.array(amax[s:e].astype(np.int32))
            rank = (lp > mx.take_along_axis(lp, ra[:, None], axis=-1)).sum(-1)
            nxt = ids[s + 1:e + 1]
            tl = mx.take_along_axis(lp[: len(nxt)], mx.array(nxt)[:, None], axis=-1)[:, 0]
            mx.eval(kl, rank, tl, tail_p)
            kl, rank, tl, tail_p = np.array(kl), np.array(rank), np.array(tl), np.array(tail_p)
            top_p = np.exp(tlp[s:e].max(axis=1))          # the reference's top-1 probability (top-128 is unsorted)
            acc.setdefault(r["domain"], []).append((kl, rank == 0, rank, tail_p, am[s:e], top_p))
            tok_lp.append(tl)
            for p in pos_dec:
                if s <= p - 1 < e and (r["id"], p) in ref_dec:
                    d = ref_dec[(r["id"], p)]
                    lt, ls = float(lp[p - 1 - s, THINK]), float(lp[p - 1 - s, SKIP])
                    dec.append({"domain": r["domain"], "effort": r["effort"], "ref": [d["lp_think"], d["lp_skip"]],
                                "q": [lt, ls]})
        nll_b = float(-np.concatenate(tok_lp).mean())
        nlls.append({"id": r["id"], "domain": r["domain"], "nll": nll_b, "ref_nll": ref_nll.get(r["id"])})
        del cache
        mx.clear_cache()
        if ri % 10 == 0:
            print(f"[{ri + 1}/{len(rows)}] {r['domain']} {n} tok, {(time.time() - t0) / 60:.1f} min", flush=True)

    res = {"bundle": a.bundle, "rows": len(rows), "domains": {}, "by_ref_top1": {}}
    allp = []
    for d, parts in sorted(acc.items()):
        cat = [np.concatenate([p[i] for p in parts]) for i in range(6)]
        m = cat[4]
        res["domains"][d] = {"all": stats(cat[0], cat[1], cat[2], cat[3]), "asst": stats(cat[0][m], cat[1][m], cat[2][m],
                                                                                         cat[3][m])}
        allp.append(cat)
    cat = [np.concatenate([p[i] for p in allp]) for i in range(6)]
    res["all"] = stats(cat[0], cat[1], cat[2], cat[3])
    res["asst"] = stats(cat[0][cat[4]], cat[1][cat[4]], cat[2][cat[4]], cat[3][cat[4]])
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (cat[5] >= lo) & (cat[5] < hi)
        res["by_ref_top1"][f"{lo:.2f}-{min(hi, 1.0):.2f}"] = stats(cat[0][m], cat[1][m], cat[2][m], cat[3][m])
    dn = [x for x in nlls if x["ref_nll"] is not None]
    res["nll"] = {"bundle": float(np.mean([x["nll"] for x in dn])), "ref": float(np.mean([x["ref_nll"] for x in dn])),
                  "per_domain": {d: {"bundle": float(np.mean([x["nll"] for x in dn if x["domain"] == d])),
                                     "ref": float(np.mean([x["ref_nll"] for x in dn if x["domain"] == d]))}
                                 for d in sorted({x["domain"] for x in dn})}}
    if dec:
        def gate(ds):
            rt = np.array([x["ref"][0] > x["ref"][1] for x in ds]); qt = np.array([x["q"][0] > x["q"][1] for x in ds])
            pr, pq = np.exp([x["ref"][0] for x in ds]), np.exp([x["q"][0] for x in ds])
            return {"n": len(ds), "agree": float((rt == qt).mean()), "ref_think": float(rt.mean()),
                    "q_think": float(qt.mean()), "mean_abs_dp_think": float(np.abs(pr - pq).mean())}
        res["decision"] = {"all": gate(dec),
                           "by_domain": {d: gate([x for x in dec if x["domain"] == d]) for d in sorted({x["domain"] for x in dec})},
                           "by_effort": {str(e): gate([x for x in dec if x["effort"] == e])
                                         for e in sorted({x["effort"] for x in dec}, key=str)}}
    res["minutes"] = (time.time() - t0) / 60
    Path(a.out).expanduser().write_text(json.dumps(res, indent=1))
    print(json.dumps({"all": res["all"], "asst": res["asst"], "decision": res.get("decision", {}).get("all"),
                      "nll": {k: v for k, v in res["nll"].items() if k != "per_domain"}}), flush=True)


if __name__ == "__main__":
    main()
