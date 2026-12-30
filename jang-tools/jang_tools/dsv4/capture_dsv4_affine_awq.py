#!/usr/bin/env python3
"""Capture exact DSV4 routed-FFN activation statistics in vMLX Python.

The hooks observe the actual post-mHC/post-attention RMSNorm output and the
actual routed down-projection input.  They do not approximate the block state.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from jang_tools.numpy_save import save_file


PROMPTS = [
    "Explain why 17 is prime, checking every possible divisor.",
    "Write a Python function named stable_deduplicate that preserves order and include two tests.",
    "A train travels 60 miles per hour for 2.5 hours. Compute the distance step by step.",
    "Compare optimistic and pessimistic concurrency control in a transactional database.",
    "Translate into Chinese and explain the nuance: The result is robust, but not yet proven at long context.",
    "Given a REST API returning HTTP 429, design exponential backoff with jitter and a retry cap.",
    "Summarize how transformer attention differs from a recurrent neural network.",
    "Find the bug in this code and return a corrected version: def mean(xs): return sum(xs) / len(x)",
    "Prove that the sum of the first n odd integers is n squared.",
    "Draft a concise incident report for a cache that returned stale records after failover.",
    "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id HAVING COUNT(*) > 5; Explain the query.",
    "Explain E4M3 and E2M1 floating-point formats and why quantization-aware training changes inference parity.",
]


def _merge(stats: dict, key: str, value: mx.array) -> None:
    flat = value.reshape(-1, value.shape[-1]).astype(mx.float32)
    max_abs = mx.max(mx.abs(flat), axis=0)
    sum_sq = mx.sum(mx.square(flat), axis=0)
    count = int(flat.shape[0])
    row = stats.get(key)
    if row is None:
        stats[key] = {"max_abs": max_abs, "sum_sq": sum_sq, "count": count}
    else:
        row["max_abs"] = mx.maximum(row["max_abs"], max_abs)
        row["sum_sq"] = row["sum_sq"] + sum_sq
        row["count"] += count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=384)
    args = ap.parse_args()

    os.environ.setdefault("DSV4_LONG_CTX", "1")
    os.environ.setdefault("DSV4_POOL_QUANT", "1")
    from vmlx_engine.loaders.load_jangtq_dsv4 import load_jangtq_dsv4_model
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    started = time.time()
    model, tokenizer = load_jangtq_dsv4_model(str(args.bundle))
    layers = model.model.layers
    norm_layers = {id(layer.post_attention_layernorm): i for i, layer in enumerate(layers)}
    down_layers = {
        id(layer.mlp.switch_mlp.down_proj): i for i, layer in enumerate(layers)
    }
    stats: dict = {}

    original_norm = nn.RMSNorm.__call__
    original_qswitch = QuantizedSwitchLinear.__call__

    def capture_norm(self, x, *a, **kw):
        out = original_norm(self, x, *a, **kw)
        layer = norm_layers.get(id(self))
        if layer is not None:
            _merge(stats, f"layers.{layer}.experts_input", out)
        return out

    def capture_switch(self, x, indices, *a, **kw):
        layer = down_layers.get(id(self))
        if layer is not None:
            _merge(stats, f"layers.{layer}.down_input", x)
        return original_qswitch(self, x, indices, *a, **kw)

    nn.RMSNorm.__call__ = capture_norm
    QuantizedSwitchLinear.__call__ = capture_switch
    prompt_rows = []
    try:
        for i in range(args.samples):
            effort = ("low", "high", "max")[i % 3]
            text = (
                "\n\n--- calibration domain ---\n\n".join(PROMPTS)
                if args.samples == 1
                else PROMPTS[i % len(PROMPTS)]
            )
            token_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                enable_thinking=True,
                reasoning_effort=effort,
                tokenize=True,
                add_default_bos_token=True,
            )
            if hasattr(token_ids, "tolist"):
                token_ids = token_ids.tolist()
            token_ids = [int(x) for x in token_ids[: args.seq_len]]
            cache = model.make_cache() if hasattr(model, "make_cache") else None
            t0 = time.time()
            logits = model(mx.array(token_ids, dtype=mx.int32)[None, :], cache=cache)
            mx.eval(logits, *[
                value
                for row in stats.values()
                for value in (row["max_abs"], row["sum_sq"])
            ])
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            elapsed = time.time() - t0
            prompt_rows.append({"sample": i, "effort": effort, "tokens": len(token_ids), "seconds": elapsed})
            print(f"sample {i + 1}/{args.samples}: {len(token_ids)} tokens {elapsed:.2f}s", flush=True)
    finally:
        nn.RMSNorm.__call__ = original_norm
        QuantizedSwitchLinear.__call__ = original_qswitch

    tensors = {}
    counts = {}
    for key, row in sorted(stats.items()):
        tensors[key] = np.asarray(row["max_abs"], dtype=np.float32)
        tensors[f"{key}_rms2"] = np.asarray(
            row["sum_sq"] / max(row["count"], 1), dtype=np.float32
        )
        counts[key] = int(row["count"])
    expected = len(layers) * 4
    if len(tensors) != expected:
        raise RuntimeError(f"incomplete capture: {len(tensors)} tensors, expected {expected}")
    if any(not np.isfinite(v).all() for v in tensors.values()):
        raise RuntimeError("non-finite calibration statistics")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    report = {
        "status": "captured",
        "bundle": str(args.bundle),
        "output": str(args.out),
        "layers": len(layers),
        "tensor_count": len(tensors),
        "counts": counts,
        "samples": prompt_rows,
        "runtime_seconds": time.time() - started,
        "capture_points": {
            "experts_input": "actual post_attention_layernorm output after hc_pre",
            "down_input": "actual routed QuantizedSwitchLinear down_proj input after DSV4 SwiGLU",
        },
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "captured", "tensors": len(tensors), "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
