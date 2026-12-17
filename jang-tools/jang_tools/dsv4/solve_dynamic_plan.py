#!/usr/bin/env python3
"""Solve a calibrated DSV4 affine layer/projection bit plan to a size target.

The current vmlx-swift affine ABI stores each routed projection as one stacked
tensor per transformer layer. The smallest runtime-selectable unit is therefore
all 256 experts for one (layer, w1|w2|w3) pair. This solver never pretends that
individual experts can carry different affine bit widths.

Scores must come from the pinned target revision. A preview inventory can be
used only with --allow-preview-reference, and the resulting plan is stamped
REFERENCE_ONLY.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimate_affine_plan import estimate  # noqa: E402


PREVIEW_SHA = "60d8d70770c6776ff598c94bb586a859a38244f1"
PROJECTION_ALIASES = {
    "w1": "w1",
    "gate": "w1",
    "gate_proj": "w1",
    "w2": "w2",
    "down": "w2",
    "down_proj": "w2",
    "w3": "w3",
    "up": "w3",
    "up_proj": "w3",
}
PROJECTION_LABELS = {"w1": "gate", "w2": "down", "w3": "up"}


@dataclass(frozen=True)
class Score:
    layer: int
    projection: str
    gain_2_to_3: float
    gain_3_to_4: float
    minimum_bits: int
    maximum_bits: int
    evidence: str
    notes: str


def _int_dict(raw: dict[str, Any] | None) -> dict[int, int]:
    return {int(key): int(value) for key, value in (raw or {}).items()}


def _projection_layer_dict(
    raw: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[int, int]]:
    return {
        PROJECTION_ALIASES.get(str(projection), str(projection)): _int_dict(values)
        for projection, values in (raw or {}).items()
    }


def _canonical_projection(value: str) -> str:
    projection = PROJECTION_ALIASES.get(value.strip().lower())
    if projection is None:
        raise ValueError(f"unknown projection {value!r}")
    return projection


def _parse_int(value: str | None, default: int) -> int:
    return int(value) if value not in (None, "") else default


def _parse_float(value: str | None, field: str, row_number: int) -> float:
    if value in (None, ""):
        raise ValueError(f"scores row {row_number}: missing {field}")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(
            f"scores row {row_number}: {field} must be finite and non-negative"
        )
    return result


def _load_scores(path: Path) -> dict[tuple[int, str], Score]:
    scores: dict[tuple[int, str], Score] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"layer", "projection", "gain_2_to_3", "gain_3_to_4"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing score columns {sorted(missing)}")
        for row_number, row in enumerate(reader, 2):
            layer = int(row["layer"])
            projection = _canonical_projection(row["projection"])
            key = (layer, projection)
            if key in scores:
                raise ValueError(f"{path}:{row_number}: duplicate {key}")
            minimum_bits = _parse_int(row.get("minimum_bits"), 2)
            maximum_bits = _parse_int(row.get("maximum_bits"), 3)
            if minimum_bits not in {2, 3, 4}:
                raise ValueError(
                    f"{path}:{row_number}: invalid minimum_bits={minimum_bits}"
                )
            if maximum_bits not in {2, 3, 4} or maximum_bits < minimum_bits:
                raise ValueError(
                    f"{path}:{row_number}: invalid maximum_bits={maximum_bits}"
                )
            scores[key] = Score(
                layer=layer,
                projection=projection,
                gain_2_to_3=_parse_float(
                    row.get("gain_2_to_3"), "gain_2_to_3", row_number
                ),
                gain_3_to_4=_parse_float(
                    row.get("gain_3_to_4"), "gain_3_to_4", row_number
                ),
                minimum_bits=minimum_bits,
                maximum_bits=maximum_bits,
                evidence=(row.get("evidence") or "").strip(),
                notes=(row.get("notes") or "").strip(),
            )
    return scores


def _main_units(inventory: dict[str, Any]) -> dict[tuple[int, str], int]:
    units: dict[tuple[int, str], int] = {}
    for item in inventory["entries"]:
        if not item["role"].startswith("routed_main_") or item["suffix"] != "weight":
            continue
        key = (int(item["layer"]), str(item["projection"]))
        units[key] = units.get(key, 0) + int(item["logical_elements"])
    return units


def _initial_bits(plan: dict[str, Any], key: tuple[int, str]) -> int:
    layer, projection = key
    projection_layer = _projection_layer_dict(
        plan.get("routed_projection_layer_bits")
    )
    if layer in projection_layer.get(projection, {}):
        return projection_layer[projection][layer]
    down_layers = _int_dict(plan.get("routed_down_layer_bits"))
    if projection == "w2" and layer in down_layers:
        return down_layers[layer]
    layer_bits = _int_dict(plan.get("routed_layer_bits"))
    if layer in layer_bits:
        return layer_bits[layer]
    projection_bits = {
        PROJECTION_ALIASES.get(str(name), str(name)): int(bits)
        for name, bits in (plan.get("routed_projection_bits") or {}).items()
    }
    return int(projection_bits.get(projection, plan["profile_bits"]))


def _set_bits(
    plan: dict[str, Any],
    final_bits: dict[tuple[int, str], int],
) -> None:
    projection_defaults = {
        PROJECTION_ALIASES.get(str(name), str(name)): int(bits)
        for name, bits in (plan.get("routed_projection_bits") or {}).items()
    }
    overrides: dict[str, dict[str, int]] = {}
    for (layer, projection), bits in sorted(final_bits.items()):
        base_bits = int(plan["profile_bits"])
        projection_default = int(projection_defaults.get(projection, base_bits))
        if bits != projection_default:
            overrides.setdefault(projection, {})[str(layer)] = bits
    # Collapse legacy whole-layer/down-only override forms into the one
    # projection-layer map consumed by this solver. This prevents a stale base
    # override from silently winning over the solved result.
    plan["routed_layer_bits"] = {}
    plan["routed_down_layer_bits"] = {}
    plan["routed_projection_layer_bits"] = overrides


def _step_gain(score: Score, from_bits: int) -> float:
    if from_bits == 2:
        return score.gain_2_to_3
    if from_bits == 3:
        return score.gain_3_to_4
    raise ValueError(f"no affine upgrade after {from_bits} bits")


def _step_cost(logical_elements: int) -> int:
    # One additional packed bit per logical weight. Scale and affine-bias
    # tensors do not change when the group size is unchanged.
    if logical_elements % 8 != 0:
        raise ValueError(
            f"one-bit increment is not byte-aligned for {logical_elements} weights"
        )
    return logical_elements // 8


def _score_template(
    units: dict[tuple[int, str], int],
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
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
        for layer, projection in sorted(units):
            writer.writerow(
                [
                    layer,
                    PROJECTION_LABELS[projection],
                    "",
                    "",
                    2,
                    3,
                    "",
                    "",
                ]
            )


def solve(
    *,
    inventory: dict[str, Any],
    base_plan: dict[str, Any],
    scores: dict[tuple[int, str], Score],
    target_total_bytes: int,
    min_total_bytes: int,
    max_total_bytes: int,
    reserve_bytes: int,
    score_provenance: str,
    allow_incomplete_scores: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    units = _main_units(inventory)
    expected = set(units)
    supplied = set(scores)
    missing = sorted(expected - supplied)
    extra = sorted(supplied - expected)
    if extra:
        raise ValueError(f"score file has unknown layer/projection rows: {extra[:8]}")
    if missing and not allow_incomplete_scores:
        raise ValueError(
            f"score file is incomplete: {len(missing)} of {len(expected)} units "
            f"missing; first={missing[:8]}"
        )

    plan = json.loads(json.dumps(base_plan))
    plan["target_min_bytes"] = max(0, min_total_bytes - reserve_bytes)
    plan["target_max_bytes"] = max(0, max_total_bytes - reserve_bytes)
    plan["header_and_index_reserve_bytes"] = reserve_bytes
    base_result = estimate(inventory, plan)
    payload = int(base_result["totals"]["target_tensor_payload_bytes"])
    total = payload + reserve_bytes
    bits = {key: _initial_bits(plan, key) for key in expected}
    for key, value in bits.items():
        if value not in {2, 3, 4}:
            raise ValueError(f"{key}: unsupported initial routed bits {value}")

    selections: list[dict[str, Any]] = []

    def apply_step(key: tuple[int, str], reason: str) -> None:
        nonlocal payload, total
        score = scores[key]
        before = bits[key]
        if before >= score.maximum_bits:
            raise ValueError(f"{key}: cannot upgrade beyond {score.maximum_bits}")
        cost = _step_cost(units[key])
        gain = _step_gain(score, before)
        after = before + 1
        bits[key] = after
        payload += cost
        total += cost
        selections.append(
            {
                "rank": len(selections) + 1,
                "layer": key[0],
                "projection": key[1],
                "projection_label": PROJECTION_LABELS[key[1]],
                "from_bits": before,
                "to_bits": after,
                "incremental_bytes": cost,
                "gain": gain,
                "gain_per_gb": gain / (cost / 1_000_000_000),
                "reason": reason,
                "evidence": score.evidence,
                "notes": score.notes,
                "cumulative_total_bytes": total,
            }
        )

    # Hard calibration constraints are applied before budget optimization.
    for key in sorted(expected):
        score = scores.get(key)
        if score is None:
            continue
        while bits[key] < score.minimum_bits:
            cost = _step_cost(units[key])
            if total + cost > max_total_bytes:
                raise ValueError(
                    f"mandatory minimum for {key} exceeds maximum bundle size"
                )
            apply_step(key, "calibration_minimum")

    # Greedy marginal-utility solver. A 3->4 step becomes eligible only after
    # the same unit's 2->3 step has been selected, preserving dependency order.
    while total < target_total_bytes:
        candidates: list[tuple[float, float, int, str, tuple[int, str]]] = []
        for key, logical_elements in units.items():
            score = scores.get(key)
            if score is None or bits[key] >= score.maximum_bits:
                continue
            cost = _step_cost(logical_elements)
            if total + cost > max_total_bytes:
                continue
            gain = _step_gain(score, bits[key])
            candidates.append(
                (
                    gain / cost,
                    gain,
                    -key[0],
                    key[1],
                    key,
                )
            )
        if not candidates:
            break
        candidates.sort(reverse=True)
        best = candidates[0][-1]
        cost = _step_cost(units[best])
        overshoot = total + cost - target_total_bytes
        undershoot = target_total_bytes - total
        if overshoot > 0 and overshoot > undershoot and total >= min_total_bytes:
            break
        apply_step(best, "score_per_byte")

    _set_bits(plan, bits)
    plan["name"] = f"{base_plan['name']}-solved"
    plan["description"] = (
        f"Dynamic affine plan solved from {score_provenance} calibration scores "
        f"to {target_total_bytes / 1_000_000_000:.3f} GB total target."
    )
    plan["solver"] = {
        "schema": "dsv4_affine_dynamic_solver_v1",
        "score_provenance": score_provenance,
        "target_total_bytes": target_total_bytes,
        "min_total_bytes": min_total_bytes,
        "max_total_bytes": max_total_bytes,
        "reserve_bytes": reserve_bytes,
        "allocation_unit": "main_layer_x_projection_x_all_256_experts",
        "individual_expert_bits_supported": False,
    }
    final_result = estimate(inventory, plan)
    exact_payload = int(final_result["totals"]["target_tensor_payload_bytes"])
    exact_total = exact_payload + reserve_bytes
    if exact_payload != payload:
        raise AssertionError(
            f"incremental accounting drifted: {payload} != estimator {exact_payload}"
        )

    status = (
        "INSIDE"
        if min_total_bytes <= exact_total <= max_total_bytes
        else ("BELOW" if exact_total < min_total_bytes else "ABOVE")
    )
    report = {
        "schema": "dsv4_affine_dynamic_solution_v1",
        "inventory_identity": inventory["identity"],
        "score_provenance": score_provenance,
        "status": status,
        "allocation_unit": "main_layer_x_projection_x_all_256_experts",
        "individual_expert_bits_supported": False,
        "scores_expected": len(expected),
        "scores_supplied": len(supplied),
        "scores_missing": [
            {"layer": layer, "projection": projection}
            for layer, projection in missing
        ],
        "base_payload_bytes": base_result["totals"]["target_tensor_payload_bytes"],
        "base_total_with_reserve_bytes": (
            base_result["totals"]["target_tensor_payload_bytes"] + reserve_bytes
        ),
        "target_total_bytes": target_total_bytes,
        "min_total_bytes": min_total_bytes,
        "max_total_bytes": max_total_bytes,
        "final_payload_bytes": exact_payload,
        "final_total_with_reserve_bytes": exact_total,
        "selected_steps": selections,
        "final_bits": [
            {
                "layer": layer,
                "projection": projection,
                "projection_label": PROJECTION_LABELS[projection],
                "bits": bits[(layer, projection)],
            }
            for layer, projection in sorted(expected)
        ],
        "final_plan": plan,
    }
    return plan, report


def _render_markdown(report: dict[str, Any]) -> str:
    output = [
        "# Dynamic affine solution",
        "",
        f"Status: **{report['status']}**",
        "",
        f"Score provenance: `{report['score_provenance']}`",
        "",
        f"Base total with reserve: "
        f"{report['base_total_with_reserve_bytes'] / 1_000_000_000:.3f} GB.",
        "",
        f"Final total with reserve: "
        f"**{report['final_total_with_reserve_bytes'] / 1_000_000_000:.3f} GB** "
        f"against target {report['target_total_bytes'] / 1_000_000_000:.3f} GB.",
        "",
        "Allocation unit: one main transformer layer × one routed projection "
        "× all 256 experts. Per-expert affine bits are not supported by the "
        "current runtime ABI.",
        "",
        "## Selected one-bit upgrades",
        "",
        "| Rank | Layer | Projection | Bits | Increment GB | Gain | Gain/GB | Reason | Evidence |",
        "|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for row in report["selected_steps"]:
        output.append(
            f"| {row['rank']} | {row['layer']} | {row['projection_label']} | "
            f"{row['from_bits']}→{row['to_bits']} | "
            f"{row['incremental_bytes'] / 1_000_000_000:.3f} | "
            f"{row['gain']:.6g} | {row['gain_per_gb']:.6g} | "
            f"{row['reason']} | {row['evidence']} |"
        )
    output.extend(
        [
            "",
            "A size-fitting plan is not a quality proof. Conversion remains blocked "
            "until these scores are regenerated from the pinned 0731 weights and the "
            "result passes the real vmlx-swift runtime matrix.",
            "",
        ]
    )
    return "\n".join(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--base-plan", required=True, type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--write-score-template", type=Path)
    parser.add_argument("--plan-out", type=Path)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--report-markdown", type=Path)
    parser.add_argument("--target-total-bytes", type=int)
    parser.add_argument("--min-total-bytes", type=int, default=90_000_000_000)
    parser.add_argument("--max-total-bytes", type=int, default=95_000_000_000)
    parser.add_argument("--reserve-bytes", type=int, default=100_000_000)
    parser.add_argument(
        "--score-provenance",
        choices=("0731-calibration", "historical-reference", "synthetic-test"),
        default="0731-calibration",
    )
    parser.add_argument("--allow-preview-reference", action="store_true")
    parser.add_argument("--allow-incomplete-scores", action="store_true")
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text())
    base_plan = json.loads(args.base_plan.read_text())
    units = _main_units(inventory)
    revision = inventory.get("identity", {}).get("resolved_revision")
    is_preview = bool(
        inventory.get("identity", {}).get("is_preview_reference")
        or revision == PREVIEW_SHA
    )
    if is_preview and not args.allow_preview_reference:
        raise SystemExit(
            "refusing preview inventory; pass --allow-preview-reference only "
            "for a clearly stamped reference plan"
        )

    if args.write_score_template:
        _score_template(units, args.write_score_template)
        print(
            json.dumps(
                {
                    "template": str(args.write_score_template),
                    "rows": len(units),
                    "inventory_revision": revision,
                },
                indent=2,
            )
        )
        if not args.scores:
            return 0

    if not args.scores:
        raise SystemExit("--scores is required unless only writing a template")
    if not all((args.plan_out, args.report_json, args.report_markdown)):
        raise SystemExit(
            "--plan-out, --report-json, and --report-markdown are required "
            "when solving"
        )
    if not (
        args.min_total_bytes
        <= (args.target_total_bytes or 92_500_000_000)
        <= args.max_total_bytes
    ):
        raise SystemExit("target total must be inside min/max total band")
    if is_preview and args.score_provenance == "0731-calibration":
        raise SystemExit("preview inventory cannot be stamped as 0731 calibration")

    scores = _load_scores(args.scores)
    target = args.target_total_bytes or 92_500_000_000
    plan, report = solve(
        inventory=inventory,
        base_plan=base_plan,
        scores=scores,
        target_total_bytes=target,
        min_total_bytes=args.min_total_bytes,
        max_total_bytes=args.max_total_bytes,
        reserve_bytes=args.reserve_bytes,
        score_provenance=args.score_provenance,
        allow_incomplete_scores=args.allow_incomplete_scores,
    )
    if is_preview:
        plan["status"] = "REFERENCE_ONLY_PREVIEW_SOURCE"
        report["status"] = f"REFERENCE_ONLY_{report['status']}"

    for path in (args.plan_out, args.report_json, args.report_markdown):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.plan_out.write_text(json.dumps(plan, indent=2) + "\n")
    args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    args.report_markdown.write_text(_render_markdown(report))
    print(
        json.dumps(
            {
                "status": report["status"],
                "final_total_bytes": report["final_total_with_reserve_bytes"],
                "decimal_gb": (
                    report["final_total_with_reserve_bytes"] / 1_000_000_000
                ),
                "selected_steps": len(report["selected_steps"]),
                "plan": str(args.plan_out),
            },
            indent=2,
        )
    )
    return 0 if report["status"].endswith("INSIDE") else 2


if __name__ == "__main__":
    raise SystemExit(main())
