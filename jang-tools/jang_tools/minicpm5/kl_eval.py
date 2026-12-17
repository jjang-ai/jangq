"""KL / top-1 / flip-curve gate for MiniCPM5-2B bundles, against the bf16 control.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-07.

Ports ``jang_tools.ling3.kl_eval``'s metric set (mean KL in bits, top-1
agreement, and the margin-conditioned flip curve of
``feedback_margin_conditioned_flip_test``) to a model that loads with stock
``mlx_lm``, and adds the one thing this campaign needs: **N bundles scored
against ONE reference in a single run**.

That is not a convenience.  ``feedback_no_bandaid_fixes`` / the harness rules
require a named control and identical conditions when attributing a difference;
scoring arms in separate invocations lets prompt selection, tokenizer state and
machine load drift between them.  Here the reference logits are computed once
and every arm is scored against exactly those tensors on exactly those prompts.

The eval corpus **must** differ from the calibration corpus — asserted, not
assumed, because an in-sample KL number is the most reassuring wrong answer
this pipeline can produce.

Usage::

    python -m jang_tools.minicpm5.kl_eval <src> <bundle> [<bundle> ...] \
        [--n 64] [--max-tokens 512] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

MARGIN_BINS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 1e9]

CALIB_CORPUS = "/path/to/corpus_v3.jsonl"


def build_holdout(tokenizer, corpus: Path, n: int, max_tokens: int) -> list[list[int]]:
    """Round-robin across domains so the eval set carries the whole distribution."""
    by_domain: dict[str, list[str]] = {}
    with corpus.open() as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = (rec.get("text") or "").strip()
            if t:
                by_domain.setdefault(rec.get("domain", "general"), []).append(t)

    out: list[list[int]] = []
    queues = {d: iter(v) for d, v in sorted(by_domain.items())}
    while queues and len(out) < n:
        for d in list(queues):
            if len(out) >= n:
                break
            try:
                text = next(queues[d])
            except StopIteration:
                queues.pop(d)
                continue
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                tokenize=False,
            )
            ids = tokenizer.encode(rendered, add_special_tokens=False)[:max_tokens]
            if len(ids) >= 16:
                out.append(ids)
    return out


def score(ref: np.ndarray, got: np.ndarray) -> tuple[float, int, int, np.ndarray, np.ndarray]:
    """Return (kl_sum_bits, n_tokens, n_agree, per-bin totals, per-bin flips)."""
    p = ref - ref.max(-1, keepdims=True)
    p = np.exp(p)
    p /= p.sum(-1, keepdims=True)
    lq = got - got.max(-1, keepdims=True)
    lq = lq - np.log(np.exp(lq).sum(-1, keepdims=True))
    lp = np.log(np.maximum(p, 1e-12))
    kl = (p * (lp - lq)).sum(-1) / np.log(2.0)      # bits

    srt = np.sort(ref, axis=-1)
    margin = srt[:, -1] - srt[:, -2]
    flip = ref.argmax(-1) != got.argmax(-1)
    idx = np.clip(np.digitize(margin, MARGIN_BINS) - 1, 0, len(MARGIN_BINS) - 2)
    bin_tot = np.zeros(len(MARGIN_BINS) - 1)
    bin_flip = np.zeros(len(MARGIN_BINS) - 1)
    for b in range(len(bin_tot)):
        m = idx == b
        bin_tot[b] = int(m.sum())
        bin_flip[b] = int(flip[m].sum())
    return float(kl.sum()), int(kl.shape[0]), int((~flip).sum()), bin_tot, bin_flip


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="jang_tools.minicpm5.kl_eval")
    ap.add_argument("src", help="bf16 source — the control")
    ap.add_argument("bundles", nargs="+")
    ap.add_argument(
        "--corpus",
        default="/path/to/corpus_v2.jsonl",
        help="held-out corpus; MUST differ from the calibration corpus",
    )
    ap.add_argument("--calib-corpus", default=CALIB_CORPUS)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if Path(args.corpus).resolve() == Path(args.calib_corpus).resolve():
        raise SystemExit("refusing to run: eval corpus IS the calibration corpus")

    from mlx_lm import load

    ref_model, tok = load(args.src)
    prompts = build_holdout(tok, Path(args.corpus), args.n, args.max_tokens)
    if len(prompts) < args.n:
        print(f"[warn] only {len(prompts)} prompts available (asked {args.n})", file=sys.stderr)
    ntok = sum(len(p) for p in prompts)
    print(f"[holdout] {len(prompts)} prompts / {ntok} tokens from {args.corpus}", flush=True)

    t0 = time.time()
    ref_logits: list[np.ndarray] = []
    for ids in prompts:
        lg = ref_model(mx.array([ids]))[0].astype(mx.float32)
        mx.eval(lg)
        ref_logits.append(np.array(lg))
    print(f"[control] bf16 reference logits in {time.time()-t0:.0f}s", flush=True)
    del ref_model
    gc_hint = mx.clear_cache
    gc_hint()

    results: dict[str, dict] = {}
    for bundle in args.bundles:
        name = Path(bundle).name
        model, _ = load(bundle)
        tot_kl = 0.0
        tot_tok = 0
        agree = 0
        bt = np.zeros(len(MARGIN_BINS) - 1)
        bf = np.zeros(len(MARGIN_BINS) - 1)
        per_prompt: list[float] = []
        for ids, ref in zip(prompts, ref_logits):
            lg = model(mx.array([ids]))[0].astype(mx.float32)
            mx.eval(lg)
            k, n, a, t, f = score(ref, np.array(lg))
            tot_kl += k
            tot_tok += n
            agree += a
            bt += t
            bf += f
            per_prompt.append(k / max(n, 1))
        del model
        gc_hint()

        rates = [100.0 * bf[b] / bt[b] for b in range(len(bt)) if bt[b] > 0]
        mono = all(rates[i] >= rates[i + 1] - 1e-9 for i in range(len(rates) - 1))
        results[name] = {
            "mean_kl_bits": tot_kl / tot_tok,
            "median_kl_bits": float(np.median(per_prompt)),
            "top1_agree_pct": 100.0 * agree / tot_tok,
            "tokens": tot_tok,
            "flip_curve": [
                {"lo": MARGIN_BINS[b], "hi": MARGIN_BINS[b + 1], "n": int(bt[b]),
                 "flip_pct": 100.0 * bf[b] / bt[b]}
                for b in range(len(bt)) if bt[b] > 0
            ],
            "flip_curve_monotone": mono,
        }
        r = results[name]
        print(
            f"\n=== {name} ===\n"
            f"  mean KL     : {r['mean_kl_bits']:.6f} bits\n"
            f"  median KL   : {r['median_kl_bits']:.6f} bits\n"
            f"  top-1 agree : {r['top1_agree_pct']:.2f}%  ({tot_tok} tokens)",
            flush=True,
        )
        for row in r["flip_curve"]:
            print(f"    margin [{row['lo']:4.1f},{row['hi']:6.1f})  n={row['n']:7d}  "
                  f"flips={row['flip_pct']:6.2f}%")
        # A monotone-decreasing curve means the errors land where the model was
        # already undecided (healthy). Flat = noise. Rising = structural damage.
        print(f"  flip curve  : {'HEALTHY (monotone decreasing)' if mono else 'NOT MONOTONE — inspect'}")

    if len(results) > 1:
        print("\n=== ranked by median KL (lower is closer to the bf16 source) ===")
        print(f"{'bundle':<44} {'median KL':>11} {'mean KL':>11} {'top-1':>8}")
        for name, r in sorted(results.items(), key=lambda kv: kv[1]["median_kl_bits"]):
            print(f"{name:<44} {r['median_kl_bits']:11.6f} {r['mean_kl_bits']:11.6f} "
                  f"{r['top1_agree_pct']:7.2f}%")

    if args.out:
        Path(args.out).write_text(
            json.dumps({"control": args.src, "corpus": args.corpus,
                        "prompts": len(prompts), "results": results}, indent=2),
            encoding="utf-8",
        )
        print(f"\n[wrote] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
