#!/usr/bin/env python3
"""Measure 0731 routed-expert affine reconstruction error by layer/projection.

This is a deterministic weight-domain calibration. It decodes the official
FP4 source weights, quantizes the same full expert matrices through MLX affine
layouts, dequantizes them, and records normalized error for every candidate.
The result does not claim activation-aware quality; the final report keeps that
boundary explicit and combines these measurements with architecture floors and
live vMLX Python validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from jang_tools.dsv4.weight_loader import ShardIndex


REVISION_0731 = "9e165c30e2704aec5d9d593cce3eebd58bbef1cb"
PROJECTIONS = ("w1", "w2", "w3")
PROJECTION_LABELS = {"w1": "gate", "w2": "down", "w3": "up"}
CANDIDATES = (
    (2, 128),
    (2, 64),
    (2, 32),
    (3, 128),
    (3, 64),
    (3, 32),
    (4, 128),
)


def _candidate_key(bits: int, group_size: int) -> str:
    return f"{bits}b_g{group_size}"


def _metrics(source: mx.array, reconstructed: mx.array) -> dict[str, float]:
    source32 = source.astype(mx.float32)
    reconstructed32 = reconstructed.astype(mx.float32)
    error = reconstructed32 - source32
    abs_error = mx.abs(error)
    source_abs = mx.abs(source32)
    error_sq = mx.square(error)
    source_sq = mx.square(source32)
    dot = mx.sum(source32 * reconstructed32)
    source_norm = mx.sqrt(mx.sum(source_sq))
    reconstructed_norm = mx.sqrt(mx.sum(mx.square(reconstructed32)))
    values = [
        mx.mean(error_sq),
        mx.mean(source_sq),
        mx.sum(abs_error),
        mx.sum(source_abs),
        mx.max(abs_error),
        dot,
        source_norm,
        reconstructed_norm,
        mx.any(mx.isnan(reconstructed32)),
        mx.any(mx.isinf(reconstructed32)),
    ]
    mx.eval(*values)
    mse = float(values[0].item())
    source_power = float(values[1].item())
    rel_l1 = float(values[2].item()) / max(float(values[3].item()), 1e-30)
    cosine = float(values[5].item()) / max(
        float(values[6].item()) * float(values[7].item()), 1e-30
    )
    return {
        "mse": mse,
        "nmse": mse / max(source_power, 1e-30),
        "rel_l1": rel_l1,
        "cosine": cosine,
        "max_abs_error": float(values[4].item()),
        "nonfinite": int(bool(values[8].item()) or bool(values[9].item())),
    }


def _quant_metrics(source: mx.array, bits: int, group_size: int) -> dict[str, float]:
    packed, scales, biases = mx.quantize(
        source,
        group_size=group_size,
        bits=bits,
    )
    # The converter stores affine sidecars as F16. Measure that exact artifact
    # contract rather than the transient float32 outputs from mx.quantize.
    scales = mx.array(np.array(scales).astype(np.float16))
    biases = mx.array(np.array(biases).astype(np.float16))
    reconstructed = mx.dequantize(
        packed,
        scales,
        biases,
        group_size=group_size,
        bits=bits,
    )
    result = _metrics(source, reconstructed)
    del packed, scales, biases, reconstructed
    mx.clear_cache()
    return result


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["layer"]), str(row["projection"]))].append(row)
    units: list[dict[str, Any]] = []
    for (layer, projection), samples in sorted(grouped.items()):
        candidates: dict[str, dict[str, float]] = {}
        for bits, group_size in CANDIDATES:
            key = _candidate_key(bits, group_size)
            candidates[key] = {
                metric: float(np.mean([sample["candidates"][key][metric] for sample in samples]))
                for metric in ("mse", "nmse", "rel_l1", "cosine", "max_abs_error")
            }
            candidates[key]["nonfinite"] = int(
                sum(sample["candidates"][key]["nonfinite"] for sample in samples)
            )
        baseline = candidates["2b_g128"]["nmse"]
        for candidate in candidates.values():
            candidate["nmse_reduction_vs_2b_g128"] = (
                baseline - candidate["nmse"]
            )
        units.append(
            {
                "layer": layer,
                "projection": projection,
                "projection_label": PROJECTION_LABELS[projection],
                "experts_sampled": [int(sample["expert"]) for sample in samples],
                "candidates": candidates,
            }
        )
    return units


def calibrate(
    *,
    source: Path,
    experts: list[int],
    output: Path,
    scores_csv: Path,
) -> dict[str, Any]:
    lock_path = source / ".dsv4-release-lock.json"
    if not lock_path.exists():
        raise FileNotFoundError(lock_path)
    lock = json.loads(lock_path.read_text())
    if lock.get("resolved_revision") != REVISION_0731:
        raise ValueError(
            f"expected 0731 revision {REVISION_0731}, got "
            f"{lock.get('resolved_revision')!r}"
        )
    if any(expert < 0 or expert >= 256 for expert in experts):
        raise ValueError("expert samples must be within [0, 255]")

    index = ShardIndex(source)
    rows: list[dict[str, Any]] = []
    started = time.time()
    total = 43 * len(PROJECTIONS) * len(experts)
    completed = 0
    for layer in range(43):
        for projection in PROJECTIONS:
            for expert in experts:
                name = (
                    f"layers.{layer}.ffn.experts.{expert}."
                    f"{projection}.weight"
                )
                tensor = index.read_tensor(name, out_dtype=__import__("torch").float32)
                source_mx = mx.array(tensor.numpy())
                source_nonfinite = int(
                    bool(mx.any(mx.isnan(source_mx)).item())
                    or bool(mx.any(mx.isinf(source_mx)).item())
                )
                candidate_metrics = {
                    _candidate_key(bits, group_size): _quant_metrics(
                        source_mx, bits, group_size
                    )
                    for bits, group_size in CANDIDATES
                }
                rows.append(
                    {
                        "name": name,
                        "layer": layer,
                        "projection": projection,
                        "expert": expert,
                        "logical_shape": list(tensor.shape),
                        "source_nonfinite": source_nonfinite,
                        "candidates": candidate_metrics,
                    }
                )
                del tensor, source_mx
                mx.clear_cache()
                completed += 1
                if completed % 12 == 0 or completed == total:
                    print(
                        f"calibrated {completed}/{total} expert matrices "
                        f"({time.time() - started:.1f}s)",
                        flush=True,
                    )

    units = _aggregate(rows)
    failures = []
    if any(row["source_nonfinite"] for row in rows):
        failures.append("decoded source contains non-finite values")
    if any(
        candidate["nonfinite"]
        for unit in units
        for candidate in unit["candidates"].values()
    ):
        failures.append("an affine candidate contains non-finite values")

    report = {
        "schema": "dsv4_0731_affine_routed_calibration_v2",
        "status": "PASS" if not failures else "FAIL",
        "proof_level": "WEIGHT_RECONSTRUCTION",
        "source": str(source.resolve()),
        "repository": lock.get("repository"),
        "resolved_revision": lock.get("resolved_revision"),
        "experts_sampled": experts,
        "candidate_layouts": [
            {"bits": bits, "group_size": group_size}
            for bits, group_size in CANDIDATES
        ],
        "stored_sidecar_dtype": "F16",
        "unit_count": len(units),
        "sample_count": len(rows),
        "elapsed_seconds": time.time() - started,
        "limitations": [
            "weight-domain reconstruction is not activation-aware calibration",
            "all 256 experts share one selected layout per layer/projection",
            "live vMLX Python generation remains the final quality gate",
        ],
        "units": units,
        "samples": rows,
        "failures": failures,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")

    scores_csv.parent.mkdir(parents=True, exist_ok=True)
    with scores_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "layer",
                "projection",
                "gain_2_to_3",
                "gain_3_to_4",
                "minimum_bits",
                "maximum_bits",
                "evidence",
                "notes",
            ]
        )
        for unit in units:
            c2 = unit["candidates"]["2b_g128"]["nmse"]
            c3 = unit["candidates"]["3b_g128"]["nmse"]
            c4 = unit["candidates"]["4b_g128"]["nmse"]
            layer = int(unit["layer"])
            writer.writerow(
                [
                    layer,
                    unit["projection_label"],
                    c2 - c3,
                    c3 - c4,
                    3 if layer < 3 else 2,
                    4,
                    str(output.resolve()),
                    f"experts={','.join(map(str, experts))}; normalized MSE reduction",
                ]
            )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--experts", default="0,127,255")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scores-csv", required=True, type=Path)
    args = parser.parse_args()
    experts = sorted({int(value) for value in args.experts.split(",") if value})
    report = calibrate(
        source=args.source,
        experts=experts,
        output=args.output,
        scores_csv=args.scores_csv,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "unit_count": report["unit_count"],
                "sample_count": report["sample_count"],
                "elapsed_seconds": report["elapsed_seconds"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
