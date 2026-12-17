"""Calibration capture for Nanbeige 4.x (looped transformer) — Raptor 0.6 preview.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-09.

Ported from ``jang_tools.spark25.calibrate`` (2026-09-08). The capture
machinery, corpus builder and greedy-continuation slice are unchanged; what
differs is the tap set and one architectural fact that changes what the numbers
mean:

🚨 **The stack is LOOPED.** ``num_loops = 2`` runs the same 22 decoder layers
twice over shared weights, so every tapped module's ``__call__`` fires **twice
per forward** and both passes accumulate into the same statistic. That is the
correct behaviour and the only correct behaviour: the weight being quantized is
used in both loops, so its calibration distribution is the UNION of the two
passes. Capturing one pass would calibrate for half the workload. The run
asserts the doubling (``_COUNT[layer tap] == 2 x tokens``) rather than assuming
it — a runtime that silently stopped looping would otherwise produce a
plausible-looking, half-wrong capture.

``lm_head`` is the exception: it runs ONCE per forward, after the final loop, so
its count is ``1 x tokens``. Nanbeige unties its embeddings
(``tie_word_embeddings: false``), so an ``lm_head`` Linear really does exist —
asserted, because the Spark path asserted the opposite and MiniCPM5 the
opposite of that.

ONE forward sweep produces every statistic the calibrated trio needs
(``feedback_calibrated_trio_mandatory``):

  * **imatrix**       — per-channel mean square of each linear's input, ``E[x_c^2]``
  * **Hessian trace** — ``tr(H) = sum_c E[x_c^2]``, the allocator's sensitivity
                        score. This is the Hessian DIAGONAL and needs no
                        ``X^T X``.
  * **AWQ**           — per-channel ``max|x|`` alongside the second moment, so
                        both the ``max|x|^alpha`` and ``E[x^2]^alpha`` scale
                        families can be tried without re-capturing.

Full ``X^T X`` Hessians are OFF by default here (``--hessian`` opts in). They are
needed only by GPTQ, which is not part of the mandatory trio and has a measured
history of making models worse out-of-sample
(``feedback_gptq_overfits_moe``); on this model they would also cost ~15 GB
(22 x 10752^2 float32 for ``down_in`` alone). If a GPTQ arm is ever wanted, this
capture must be re-run with ``--hessian``.

Four distinct activations per layer are tapped. Tapping the block input alone
would silently skip ``down_proj``, whose input is the SwiGLU product rather than
a norm output (the 397B lesson):

  ==================  ==========================  =====
  activation          consumers                   width
  ==================  ==========================  =====
  ``attn_in``         q_proj, k_proj, v_proj       3072
  ``o_in``            o_proj                       6144
  ``ffn_in``          gate_proj, up_proj           3072
  ``down_in``         down_proj                   10752
  ``lm_head_in``      lm_head (once per forward)   3072
  ==================  ==========================  =====

``attn_in`` and ``ffn_in`` each have a single producing RMSNorm
(``input_layernorm`` / ``post_attention_layernorm``), so they are the two AWQ
fold sites. ``o_in``, ``down_in`` and ``lm_head_in`` have no norm producer whose
scale can absorb the inverse, and are left to imatrix-driven allocation.

Usage::

    python -m jang_tools.nanbeige.calibrate <model_dir> <out_dir> \
        [--corpus PATH] [--target-tokens N] [--max-prompt-tokens N] \
        [--gen-tokens N] [--hessian] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# ---------------------------------------------------------------------------
# Capture state. Keyed by the module's dotted path in the mlx_lm model tree,
# which is also the SOURCE tensor name minus the ".weight" suffix, so the
# allocator and the AWQ fold resolve these directly.
# ---------------------------------------------------------------------------
_TARGETS: dict[int, str] = {}
_SUMSQ: dict[str, np.ndarray] = {}
_ABSMAX: dict[str, np.ndarray] = {}
_COUNT: dict[str, int] = {}
_HESS: dict[str, mx.array] = {}
_PATCHED: list[tuple[type, object]] = []

_WANT_HESSIAN = False
_ENABLED = True

# Which linear owns the canonical copy of each shared activation. q/k/v all see
# the same tensor; capturing it three times would triple the cost and inflate
# the token count. down_proj, o_proj and lm_head are their own groups.
_CANONICAL = ("q_proj", "o_proj", "gate_proj", "down_proj", "lm_head")
_ACT_GROUP = {
    "q_proj": "attn_in",
    "o_proj": "o_in",
    "gate_proj": "ffn_in",
    "down_proj": "down_in",
    "lm_head": "lm_head_in",
}


def _stat_key(path: str) -> str:
    """Map a tapped module path to its statistic key.

    ``model.layers.7.mlp.gate_proj`` -> ``layers.7.ffn_in``
    ``lm_head``                      -> ``lm_head_in``
    """
    group = _ACT_GROUP[path.rsplit(".", 1)[-1]]
    parts = path.split(".")
    if "layers" in parts:
        return f"layers.{parts[parts.index('layers') + 1]}.{group}"
    return group


def _accumulate(path: str, x: mx.array) -> None:
    """Fold one forward's activations into the running statistics.

    Called TWICE per layer per forward on this architecture (once per loop).
    Both calls land in the same bucket on purpose — see the module docstring.
    """
    xf = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    s = xf.square().sum(axis=0)
    m = mx.abs(xf).max(axis=0)
    mx.eval(s, m)

    v = np.asarray(s, dtype=np.float64)
    a = np.asarray(m, dtype=np.float32)
    if path in _SUMSQ:
        _SUMSQ[path] += v
        np.maximum(_ABSMAX[path], a, out=_ABSMAX[path])
    else:
        _SUMSQ[path] = v
        _ABSMAX[path] = a
    _COUNT[path] = _COUNT.get(path, 0) + int(xf.shape[0])

    if _WANT_HESSIAN:
        h = xf.T @ xf
        _HESS[path] = h if path not in _HESS else _HESS[path] + h
        mx.eval(_HESS[path])


def install_hooks(model) -> int:
    """Patch ``nn.Linear`` at class level; tap one linear per activation group.

    Returns the number of tapped modules. The caller asserts against the
    expected count — a silent partial capture is worse than a crash.
    """
    classes: list[type] = [nn.Linear]
    q = getattr(nn, "QuantizedLinear", None)
    if q is not None:
        classes.append(q)

    for cls in classes:
        orig = cls.__call__

        def make(orig=orig):
            def patched(self, x, *a, **k):
                if _ENABLED:
                    p = _TARGETS.get(id(self))
                    if p is not None:
                        _accumulate(p, x)
                return orig(self, x, *a, **k)

            return patched

        _PATCHED.append((cls, orig))
        cls.__call__ = make()

    n = 0
    for path, mod in model.named_modules():
        if not isinstance(mod, tuple(classes)):
            continue
        leaf = path.rsplit(".", 1)[-1]
        if leaf in _CANONICAL:
            _TARGETS[id(mod)] = path
            n += 1
    return n


def remove_hooks() -> None:
    for cls, orig in _PATCHED:
        cls.__call__ = orig
    _PATCHED.clear()
    _TARGETS.clear()


# The v4 mix (runtime notes), coding/agentic
# heaviest: Raptor is the Osaurus harness model — tool loops, code and
# instruction following are what it is actually served for.
CORPUS_MIX = {
    "coding": 0.35,
    "agentic": 0.20,
    "academic_mc": 0.15,
    "general": 0.12,
    "chinese": 0.10,
    "longctx": 0.04,
    "science": 0.02,
    "cybersec": 0.02,
}

# Nanbeige emits XML tool calls (<tool_call><function=NAME><parameter=k>v...)
# and injects the tool list into the system block, replacing the default system
# prompt entirely. The tool slice must render through the real template so the
# capture sees that frame and the enlarged system prefix.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a read-only SQL query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


def build_corpus(
    tokenizer,
    corpus_path: Path,
    target_tokens: int,
    mix: dict[str, float] | None = None,
    max_prompt_tokens: int = 2048,
) -> tuple[list[str], int, dict[str, int]]:
    """Draw ~``target_tokens`` of domain-weighted text through the REAL template.

    Rendering matters as much as volume. This template turns thinking ON by
    default (the generation prompt ends with an open ``<think>\\n``) and prefills
    a closed ``<think>\\n\\n</think>`` when ``enable_thinking=False``, so the
    served distribution is mostly thinking turns with a no-think slice and a tool
    frame on the agentic slice. A corpus of bare completions would calibrate for
    a distribution the model is never used in (the LFM2.5 lesson).

    Records are interleaved round-robin across domains, so a truncated run still
    carries the whole mix rather than only the first domain.
    """
    mix = mix or CORPUS_MIX
    by_domain: dict[str, list[str]] = {}
    with corpus_path.open() as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = (rec.get("text") or "").strip()
            if text:
                by_domain.setdefault(rec.get("domain", "general"), []).append(text)

    missing = [d for d in mix if d not in by_domain]
    if missing:
        print(f"[warn] corpus has no records for domains: {missing}", file=sys.stderr)

    budgets = {d: int(target_tokens * w) for d, w in mix.items() if d in by_domain}
    queues = {d: iter(by_domain[d]) for d in budgets}
    spent = {d: 0 for d in budgets}
    items: list[str] = []
    total = 0
    n = 0
    while queues:
        for d in list(queues):
            if spent[d] >= budgets[d]:
                queues.pop(d)
                continue
            try:
                text = next(queues[d])
            except StopIteration:
                queues.pop(d)
                continue
            ids = tokenizer.encode(text)
            if len(ids) > max_prompt_tokens:
                text = tokenizer.decode(ids[:max_prompt_tokens])
                ntok = max_prompt_tokens
            else:
                ntok = len(ids)

            # Rotate the rendering preset so every serving shape is represented.
            kw: dict = {"add_generation_prompt": True, "tokenize": False}
            if n % 10 == 0:
                kw["tools"] = TOOLS
            if n % 7 == 0:
                kw["enable_thinking"] = False
            elif n % 3 == 0:
                kw["enable_thinking"] = True
            items.append(
                tokenizer.apply_chat_template([{"role": "user", "content": text}], **kw)
            )
            spent[d] += ntok
            total += ntok
            n += 1
    return items, total, spent


def _greedy_continue(model, tok, ids: list[int], n_gen: int) -> list[int]:
    """Extend a prompt with the model's own greedy tokens, **hooks disabled**.

    Prompt-only capture misses the generation regime entirely — the model's own
    thinking trace is the dominant serving distribution and has a visibly
    different activation profile from the prompt. Capture is switched OFF during
    the decode loop and the prompt+continuation is re-fed as ONE teacher-forced
    prefill afterwards: statistically the same activations, mechanically one
    forward instead of ``n_gen`` M=1 forwards.
    """
    from mlx_lm.models.cache import make_prompt_cache

    global _ENABLED
    was, _ENABLED = _ENABLED, False
    try:
        cache = make_prompt_cache(model)
        logits = model(mx.array([ids]), cache=cache)
        y = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(y)
        out = [int(y.item())]
        eos = getattr(tok, "eos_token_ids", None) or {tok.eos_token_id}
        for _ in range(n_gen - 1):
            if out[-1] in eos:
                break
            logits = model(y[None], cache=cache)
            y = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(y)
            out.append(int(y.item()))
        return out
    finally:
        _ENABLED = was


def main(argv: list[str]) -> int:
    global _WANT_HESSIAN
    ap = argparse.ArgumentParser(prog="jang_tools.nanbeige.calibrate")
    ap.add_argument("model_dir")
    ap.add_argument("out_dir", help="directory for stats.safetensors (+ hessians.safetensors)")
    ap.add_argument("--corpus", default="/path/to/corpus_v3.jsonl")
    ap.add_argument(
        "--target-tokens",
        type=int,
        default=1_500_000,
        help=(
            "prompt tokens to draw. The LOOP doubles the activation rows every "
            "layer tap sees, so 1.5M prompt tokens is ~3.0M rows per layer "
            "statistic (~280x the 10752-wide down_in)."
        ),
    )
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument(
        "--gen-tokens",
        type=int,
        default=256,
        help="greedy continuation length per sampled prompt (0 disables)",
    )
    ap.add_argument(
        "--gen-every",
        type=int,
        default=8,
        help="continue every Nth prompt (keeps the generation slice affordable)",
    )
    ap.add_argument(
        "--hessian",
        action="store_true",
        help=(
            "also capture full X^T X per activation (~15 GB here). Only GPTQ "
            "needs it, and GPTQ is not in the mandatory trio."
        ),
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--cache-limit-gb",
        type=float,
        default=8.0,
        help="MLX allocator cache cap. 0 disables (unbounded, the default that thrashes).",
    )
    args = ap.parse_args(argv)

    _WANT_HESSIAN = args.hessian

    if args.cache_limit_gb > 0:
        mx.set_cache_limit(int(args.cache_limit_gb * 1024**3))
        print(f"[mem] mlx cache limit {args.cache_limit_gb} GB", flush=True)

    from jang_tools.nanbeige import mlx_register  # noqa: F401  registers looped class
    from mlx_lm import load

    model, tok = load(args.model_dir)
    n_layers = len(model.model.layers)
    num_loops = int(getattr(model.args, "num_loops", 1) or 1)
    if num_loops < 2:
        print(
            f"[warn] num_loops={num_loops}: this capture path was written for the "
            "looped stack; per-layer counts will not double",
            file=sys.stderr,
        )
    if getattr(model.args, "tie_word_embeddings", False):
        raise SystemExit(
            "this path assumes UNTIED embeddings (nanbeige has "
            "tie_word_embeddings: false) so lm_head is a real Linear to tap"
        )

    # 4 per-layer activation groups + 1 lm_head tap.
    expected = n_layers * 4 + 1
    n_tapped = install_hooks(model)
    print(f"[hooks] tapped={n_tapped} expected={expected} num_loops={num_loops}", flush=True)
    if n_tapped != expected:
        remove_hooks()
        raise SystemExit(
            f"refusing to run: tapped {n_tapped} modules, expected {expected} "
            f"(4 activation groups x {n_layers} layers + lm_head). A partial "
            "capture would silently under-calibrate whole tensor families."
        )

    items, total, spent = build_corpus(
        tok,
        Path(args.corpus),
        args.target_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    if args.limit:
        items = items[: args.limit]
    print(f"[corpus] {len(items)} prompts, ~{total} prompt tokens, per-domain={spent}", flush=True)

    t0 = time.time()
    seen = 0
    gen_seen = 0
    for i, text in enumerate(items):
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            continue
        if args.gen_tokens and (i % args.gen_every == 0):
            new = _greedy_continue(model, tok, ids, args.gen_tokens)
            ids = ids + new
            gen_seen += len(new)
        mx.eval(model(mx.array([ids])))
        seen += len(ids)
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(
                f"[{i+1}/{len(items)}] {seen} tok ({gen_seen} generated) "
                f"{el:.0f}s  {seen/max(el,1e-9):.0f} tok/s",
                flush=True,
            )

    remove_hooks()

    # ---- loop invariant -------------------------------------------------
    # Every layer tap must have seen num_loops x the tokens; lm_head exactly 1x.
    # This is the check that distinguishes a real looped capture from one that
    # silently sampled a single pass.
    head_rows = _COUNT.get("lm_head", 0)
    layer_rows = [c for p, c in _COUNT.items() if p != "lm_head"]
    if head_rows == 0 or not layer_rows:
        raise SystemExit("capture produced no rows — refusing to write statistics")
    ratios = {round(c / head_rows, 3) for c in layer_rows}
    print(f"[loop] lm_head rows={head_rows}  layer/head row ratios={sorted(ratios)}", flush=True)
    if ratios != {float(num_loops)}:
        raise SystemExit(
            f"loop invariant violated: expected every layer tap to see exactly "
            f"{num_loops}x the lm_head rows, got ratios {sorted(ratios)}. The "
            "capture does not describe the weights as they are actually used."
        )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    stats: dict[str, np.ndarray] = {}
    for path, sumsq in _SUMSQ.items():
        key = _stat_key(path)
        n = max(1, _COUNT[path])
        stats[f"{key}.mean_sq"] = (sumsq / n).astype(np.float32)
        stats[f"{key}.absmax"] = _ABSMAX[path].astype(np.float32)
        stats[f"{key}.rows"] = np.array([n], dtype=np.float32)

    from safetensors.numpy import save_file

    save_file(stats, str(out / "stats.safetensors"))

    if _WANT_HESSIAN:
        hess = {_stat_key(p): np.asarray(h.astype(mx.float32)) for p, h in _HESS.items()}
        save_file(hess, str(out / "hessians.safetensors"))

    meta = {
        "model_dir": str(args.model_dir),
        "corpus": str(args.corpus),
        "mix": CORPUS_MIX,
        "prompt_tokens": total,
        "generated_tokens": gen_seen,
        "forward_tokens": seen,
        "num_loops": num_loops,
        "n_layers": n_layers,
        "taps": n_tapped,
        "rows_per_layer_tap": layer_rows[0],
        "rows_lm_head": head_rows,
        "hessians": bool(_WANT_HESSIAN),
        "module_paths": {_stat_key(p): p for p in _SUMSQ},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[done] {len(stats)} arrays -> {out}/stats.safetensors  ({meta['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
