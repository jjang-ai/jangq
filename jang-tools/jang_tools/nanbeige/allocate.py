"""Measured bit allocation for Nanbeige 4.x — which tensors earn MXFP8.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-09.

Ranks every quantizable tensor by the sensitivity score from
``project_hessian_trace_allocation`` — ``tr(H) * ||W||_F^2``, where
``tr(H) = sum_c E[x_c^2]`` comes from the calibration capture — instead of
name-matching a tier table. Name-matching has been wrong on every new
architecture we have met (Inkling, Nemotron 3.5, openPangu), and this one is
looped, so a layer's activation statistics are the union of two passes and are
not obviously monotone in depth.

Two numbers per tensor:

  * **score**      — ``tr(H) * ||W||_F^2``: total error energy at risk.
  * **score/byte** — the same divided by the bytes an MXFP8 upgrade costs
    (4 bits per parameter over MXFP4). This is what actually decides an
    allocation: the benefit of widening a tensor per byte spent. A big tensor
    scores high simply for being big; per-byte is what ranks fairly.

``tr(H)`` is shared by every consumer of an activation (q/k/v all read
``attn_in``, gate/up both read ``ffn_in``), which is a property of the
architecture, not an artefact — the differences between those consumers come
from ``||W||_F^2``.

Usage::

    python -m jang_tools.nanbeige.allocate <source_dir> <calib_dir> [--top N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

# tensor leaf -> the activation group whose tr(H) applies to it
LEAF_ACT = {
    "q_proj": "attn_in",
    "k_proj": "attn_in",
    "v_proj": "attn_in",
    "o_proj": "o_in",
    "gate_proj": "ffn_in",
    "up_proj": "ffn_in",
    "down_proj": "down_in",
    "lm_head": "lm_head_in",
}


def _act_key(name: str) -> str | None:
    if not name.endswith(".weight"):
        return None
    body = name[: -len(".weight")]
    leaf = body.rsplit(".", 1)[-1]
    group = LEAF_ACT.get(leaf)
    if group is None:
        return None
    parts = body.split(".")
    if "layers" in parts:
        return f"layers.{parts[parts.index('layers') + 1]}.{group}"
    return group


def _frob_sq(path: Path, name: str, shape: list[int]) -> float:
    """Streaming ||W||_F^2, widening bf16 by hand (numpy has no bfloat16)."""
    try:
        with safe_open(str(path), framework="numpy") as f:
            t = f.get_tensor(name)
        return float(np.square(np.asarray(t, dtype=np.float64)).sum())
    except TypeError:
        from jang_tools.calibrate import _load_bf16_tensor

        t = _load_bf16_tensor(path, name, tuple(shape))
        return float(np.square(t.astype(np.float64)).sum())


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="jang_tools.nanbeige.allocate")
    ap.add_argument("source_dir")
    ap.add_argument("calib_dir")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=None, help="write the full ranking as JSON")
    args = ap.parse_args(argv)

    src = Path(args.source_dir)
    stats = load_file(str(Path(args.calib_dir) / "stats.safetensors"))

    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shapes: dict[str, list[int]] = {}
    for shard in sorted(set(index.values())):
        with safe_open(str(src / shard), framework="numpy") as f:
            for k in f.keys():
                shapes[k] = list(f.get_slice(k).get_shape())

    rows = []
    for name, shape in sorted(shapes.items()):
        key = _act_key(name)
        if key is None or len(shape) < 2:
            continue
        ms = stats.get(f"{key}.mean_sq")
        if ms is None:
            print(f"[warn] no calibration statistic for {name} ({key})", file=sys.stderr)
            continue
        tr_h = float(np.asarray(ms, dtype=np.float64).sum())
        fro = _frob_sq(src / index[name], name, shape)
        params = int(np.prod(shape))
        # An MXFP8 upgrade costs 4 bits/param over MXFP4 (the e8m0 scale is one
        # byte per 32 elements in both formats, so it cancels).
        upgrade_bytes = params * 4 / 8
        rows.append(
            {
                "tensor": name,
                "activation": key,
                "params": params,
                "tr_h": tr_h,
                "frob_sq": fro,
                "score": tr_h * fro,
                "score_per_byte": tr_h * fro / upgrade_bytes,
                "upgrade_mb": upgrade_bytes / 1e6,
            }
        )

    total = sum(r["score"] for r in rows)
    for r in rows:
        r["score_share"] = r["score"] / total if total else 0.0

    by_family: dict[str, dict] = {}
    for r in rows:
        fam = r["tensor"].rsplit(".", 2)[-2]
        f = by_family.setdefault(
            fam, {"family": fam, "n": 0, "params": 0, "score": 0.0, "upgrade_mb": 0.0}
        )
        f["n"] += 1
        f["params"] += r["params"]
        f["score"] += r["score"]
        f["upgrade_mb"] += r["upgrade_mb"]
    for f in by_family.values():
        f["score_share"] = f["score"] / total if total else 0.0
        f["score_per_byte"] = f["score"] / max(f["upgrade_mb"] * 1e6, 1.0)

    print("\n=== by tensor family (what an MXFP8 upgrade buys, and what it costs) ===")
    print(f"{'family':<12} {'n':>3} {'params':>12} {'score share':>12} {'upgrade MB':>11} {'score/byte':>12}")
    for f in sorted(by_family.values(), key=lambda x: -x["score_per_byte"]):
        print(
            f"{f['family']:<12} {f['n']:>3} {f['params']:>12,} {f['score_share']*100:>11.2f}% "
            f"{f['upgrade_mb']:>11.1f} {f['score_per_byte']:>12.3e}"
        )

    print(f"\n=== top {args.top} individual tensors by score/byte ===")
    for r in sorted(rows, key=lambda x: -x["score_per_byte"])[: args.top]:
        print(
            f"  {r['score_per_byte']:.3e}  share={r['score_share']*100:5.2f}%  "
            f"tr(H)={r['tr_h']:.4g}  {r['tensor']}"
        )

    if args.out:
        Path(args.out).write_text(
            json.dumps({"tensors": rows, "families": list(by_family.values())}, indent=2),
            encoding="utf-8",
        )
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
