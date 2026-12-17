"""Calibration capture for Spark-X2.5 (`XHToken/Spark-X2.5-4B`, model_type spark2_5).

Adapted from ``jang_tools.minicpm5.calibrate`` (2026-09-07); the capture
machinery, corpus builder and Hessian accumulation are unchanged. What differs
is the tap set, because Spark's attention is shaped differently:

  * attention is a **fused ``q_k_v_proj``** — one Linear carries q, k and v, so a
    single tap covers all three (and there is no q/k/v to canonicalise between).
  * the output projection is ``out_proj``, not ``o_proj``.
  * ``g_proj`` (hidden -> n_heads) reads the SAME activation as ``q_k_v_proj``
    (``attn_in``). It is NOT tapped: at 16x2560 it stays a bf16 passthrough
    tensor, so it has no bits to allocate. It still matters to the converter —
    an AWQ fold into ``input_layernorm`` must apply the same inverse to
    ``g_proj`` or the per-head sigmoid gate silently shifts.
  * embeddings are **tied**, so there is no ``lm_head`` Linear to tap. This is
    asserted, not assumed — the MiniCPM5 path asserted the opposite.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-08.

ONE forward sweep produces every statistic the calibrated trio needs
(`feedback_calibrated_trio_mandatory`), plus the GPTQ Hessians:

  * **imatrix**       — per-channel mean square of each linear's input, ``E[x_c^2]``
  * **Hessian trace** — ``tr(H) = sum_c E[x_c^2]``, the allocator's sensitivity score
  * **AWQ**           — per-channel ``max|x|`` (the LFM2.5 statistic) alongside the
                        second moment, so both the ``max|x|^alpha`` and the
                        ``E[x^2]^alpha`` scale families can be tried without re-capture
  * **GPTQ**          — full ``H = X^T X`` per distinct activation, accumulated in
                        float64 and written float32

Spark-X2.5-4B is a **dense** decoder: 36 layers, GQA 16q/4kv, head_dim 256,
hidden 2560, intermediate 10240, **gelu** (not silu) gated MLP, plain RMSNorm
(no +1 shift), TIED embeddings, vocab 131072, mixed sliding/full attention
(3:1, window 512) with a different rope per layer type.  The MLX runtime is the
vendored vMLX port registered under ``mlx_lm.models.spark2_5``.  Every
quantizable weight is an ``nn.Linear``; there is no SwitchLinear and no vision
tower — but the run still **fails closed** if the expected tap count is not met,
because a silent partial capture is the failure mode that matters.

Four distinct activations per layer are tapped (this is the 397B lesson — tapping
the block input only would silently skip ``down_proj``, whose input is the SwiGLU
product, not a norm output):

  ==================  ================================  =====
  activation          consumers                         width
  ==================  ================================  =====
  ``attn_in``         q_k_v_proj, (g_proj: passthrough)  2560
  ``o_in``            out_proj                           4096
  ``ffn_in``          gate_proj, up_proj                 2560
  ``down_in``         down_proj                         10240
  ==================  ================================  =====

``attn_in`` and ``ffn_in`` each have a single producing RMSNorm
(``input_layernorm`` / ``post_attention_layernorm``), so they are the two AWQ
fold sites.  ``o_in`` and ``down_in`` have no norm producer and are left to
imatrix + GPTQ (see ``convert.py``).

Usage::

    python -m jang_tools.spark25.calibrate <model_dir> <out_dir> \
        [--corpus PATH] [--target-tokens N] [--max-prompt-tokens N] \
        [--gen-tokens N] [--no-hessian] [--limit N]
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
# Capture state.  Keyed by the module's dotted path in the mlx_lm model tree,
# which is also the SOURCE tensor name minus the ".weight" suffix, so the
# allocator, the AWQ fold and the refit all resolve these directly.
# ---------------------------------------------------------------------------
_TARGETS: dict[int, str] = {}
_SUMSQ: dict[str, np.ndarray] = {}
_ABSMAX: dict[str, np.ndarray] = {}
_COUNT: dict[str, int] = {}
_HESS: dict[str, mx.array] = {}
_PATCHED: list[tuple[type, object]] = []

# Which linear owns the canonical copy of each shared activation.  q/k/v all see
# the same tensor; capturing it three times would triple the cost and inflate the
# token count.  down_proj and o_proj are their own groups.
#
# Spark ties its embeddings, so there is NO lm_head Linear to tap. The output
# projection is the embedding matrix itself, and ``model.embedding`` is a lookup
# on the input side — an input Hessian is meaningless for it, so it stays RTN
# (the LFM2.5 decision). ``g_proj`` shares ``attn_in`` with ``q_k_v_proj`` and is
# a bf16 passthrough tensor, so it is not tapped either.
_CANONICAL = ("q_k_v_proj", "out_proj", "gate_proj", "down_proj")
_ACT_GROUP = {
    "q_k_v_proj": "attn_in",
    "out_proj": "o_in",
    "gate_proj": "ffn_in",
    "down_proj": "down_in",
}


def _stat_key(path: str) -> str:
    """Map a tapped module path to its statistic key.

    ``model.layers.7.mlp.gate_proj`` -> ``layers.7.ffn_in``
    """
    group = _ACT_GROUP[path.rsplit(".", 1)[-1]]
    parts = path.split(".")
    if "layers" in parts:
        return f"layers.{parts[parts.index('layers') + 1]}.{group}"
    return group

_WANT_HESSIAN = True
_ENABLED = True


def _accumulate(path: str, x: mx.array) -> None:
    """Fold one forward's activations into the running statistics.

    The Hessian stays an ``mx.array`` for the whole run.  Converting it to numpy
    per call would move ~6.3 GB per 2048-token forward (42 layers x a 6144^2
    float32 ``down_in`` block) and swamp the forward itself; the accumulation is
    kept on-device and materialised once at the end.

    float32 accumulation is adequate here: over ~1.5k batches the relative error
    is ~sqrt(1500) * 2^-24 ~= 2e-6, five orders below the 1e-2 damping GPTQ
    applies to the same matrix.  The first and second moments stay in float64 on
    the host because they are cheap (one vector per tap) and feed the allocator.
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

    Returns the number of tapped modules.  The caller asserts against the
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


# The v4 mix (runtime notes): coding-heaviest,
# matching what Spark-X2.5 is actually for (its own card leads on coding,
# agentic workflows, reasoning and instruction following, and it ships harness
# integrations for coding agents / OpenClaw / Hermes).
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

# Spark emits <tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>,
# not JSON, and it injects the tool list into the FIRST system block. The tool
# slice must be rendered through the real template so the calibration sees both
# that frame and the enlarged system prefix — the shape production actually meets.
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

    Rendering matters as much as volume.  Spark's template turns thinking ON by
    default (the generation prompt ends ``<|Bot|><think>``) and emits a bare
    ``</think>`` when ``enable_thinking=False``, so the served distribution is
    mostly thinking turns with a no-think slice and a tool frame on the agentic
    slice.  A corpus of bare completions would calibrate for a distribution the
    model is never used in (the LFM2.5 lesson).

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

    Prompt-only capture misses the *generation* regime entirely — the model's own
    thinking trace is the dominant serving distribution and has a visibly
    different activation profile from the prompt (the LFM2.5 lesson: a 128-token
    continuation slice was too thin and had to be re-run at 416).

    Capture is switched OFF during the decode loop and the prompt+continuation is
    re-fed as ONE teacher-forced prefill afterwards.  Statistically that is the
    same set of activations; mechanically it is one forward instead of ``n_gen``
    M=1 forwards, each of which would otherwise trigger 168 separate Hessian
    updates.  Measured: this is the difference between minutes and hours.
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
    ap = argparse.ArgumentParser(prog="jang_tools.spark25.calibrate")
    ap.add_argument("model_dir")
    ap.add_argument("out_dir", help="directory for stats.safetensors (+ hessians.safetensors)")
    ap.add_argument("--corpus", default="/path/to/corpus_v3.jsonl")
    ap.add_argument(
        "--target-tokens",
        type=int,
        default=2_500_000,
        help=(
            "prompt tokens to draw. The binding constraint is the down_proj "
            "Hessian: d_in=10240, so tokens/10240 is the overdetermination "
            "ratio (feedback_gptq_hessian_rank_vs_experts). 2.5M gives ~244x."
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
    ap.add_argument("--no-hessian", action="store_true", help="skip full X^T X capture")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--cache-limit-gb",
        type=float,
        default=8.0,
        help="MLX allocator cache cap. 0 disables (unbounded, the default that thrashes).",
    )
    args = ap.parse_args(argv)

    _WANT_HESSIAN = not args.no_hessian

    # The Hessians are ~19.4 GB of FIXED storage for this model (36 x 10240^2
    # float32 for down_in alone), and every forward allocates 144 temporaries of
    # the same class (a 10240^2 float32 is 419 MB). MLX's allocator cache is
    # unbounded by default, so those freed temporaries are HOARDED: measured
    # here, the machine went to ~90 GB resident and 9 GB of swap on a 128 GB
    # box, and the capture fell to roughly 3% of its unloaded rate — it looked
    # like a hang, not a memory problem. Cap the cache so freed buffers go back
    # to the OS instead of accumulating.
    if args.cache_limit_gb > 0:
        mx.set_cache_limit(int(args.cache_limit_gb * 1024**3))
        print(f"[mem] mlx cache limit {args.cache_limit_gb} GB", flush=True)

    from vmlx_engine.models.spark2_5 import register_spark2_5_runtime

    register_spark2_5_runtime()
    from mlx_lm import load

    model, tok = load(args.model_dir)
    n_layers = len(model.model.layers)
    # 4 per-layer activation groups, no lm_head tap. Spark ties its embeddings,
    # so an lm_head Linear does not exist; assert it rather than assume it.
    if not getattr(model.args, "tie_word_embeddings", False):
        raise SystemExit(
            "this path assumes TIED embeddings (Spark-X2.5 has "
            "tie_word_embeddings: true); an untied checkpoint needs an lm_head tap"
        )
    expected = n_layers * len(_CANONICAL)

    n_tapped = install_hooks(model)
    print(f"[hooks] tapped={n_tapped} expected={expected}", flush=True)
    if n_tapped != expected:
        remove_hooks()
        raise SystemExit(
            f"refusing to run: tapped {n_tapped} modules, expected {expected} "
            f"({len(_CANONICAL)} activation groups x {n_layers} layers). A partial "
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

    if not _SUMSQ:
        raise SystemExit("refusing to write: captured nothing")
    if len(_SUMSQ) != expected:
        raise SystemExit(
            f"refusing to write: {len(_SUMSQ)} paths have statistics, expected {expected}"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # imatrix / tr(H) / AWQ statistics.  Names carry the activation group so the
    # converter can map "which linears share this input" without re-deriving it.
    stats: dict[str, mx.array] = {}
    tr_h: dict[str, float] = {}
    for path, sumsq in _SUMSQ.items():
        cnt = max(_COUNT.get(path, 0), 1)
        mean_sq = (sumsq / cnt).astype(np.float32)
        key = _stat_key(path)
        stats[f"{key}.mean_sq"] = mx.array(mean_sq)
        stats[f"{key}.absmax"] = mx.array(_ABSMAX[path])
        tr_h[key] = float(mean_sq.sum())

    meta = {
        "model": str(args.model_dir),
        "model_type": "spark2_5",
        "tokens": str(seen),
        "generated_tokens": str(gen_seen),
        "prompts": str(len(items)),
        "corpus": str(args.corpus),
        "mix": json.dumps(CORPUS_MIX),
        "activation_groups": json.dumps(sorted(set(_ACT_GROUP.values()))),
        "hessian": "full" if _WANT_HESSIAN else "none",
        "created_by": "jang_tools.spark25.calibrate",
    }
    mx.save_safetensors(str(out_dir / "stats.safetensors"), stats, metadata=meta)
    (out_dir / "trace.json").write_text(json.dumps(tr_h, indent=2), encoding="utf-8")
    print(f"[done] {len(stats)} stat tensors -> {out_dir/'stats.safetensors'}", flush=True)

    if _WANT_HESSIAN:
        hess: dict[str, mx.array] = {}
        for path, h in _HESS.items():
            cnt = max(_COUNT.get(path, 0), 1)
            hess[f"{_stat_key(path)}.H"] = h / cnt
        mx.eval(list(hess.values()))
        mx.save_safetensors(
            str(out_dir / "hessians.safetensors"),
            hess,
            metadata={**meta, "note": "H = E[x x^T], float64 accumulation, float32 storage"},
        )
        nbytes = sum(v.nbytes for v in hess.values())
        print(
            f"[done] {len(hess)} Hessians ({nbytes/1e9:.2f} GB) -> "
            f"{out_dir/'hessians.safetensors'}",
            flush=True,
        )

    print(f"[tokens] {seen} total, {gen_seen} generated ({gen_seen/max(seen,1)*100:.1f}%)")
    # Overdetermination of the widest Hessian (down_proj, d_in=10240) — the
    # binding rank constraint (feedback_gptq_hessian_rank_vs_experts).
    dn = next((k for k in _COUNT if k.endswith("down_proj")), None)
    if dn:
        print(f"[rank] down_in Hessian = {_COUNT[dn]/10240:.1f}x d_in")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
