#!/usr/bin/env python3
"""Estimate exact DSV4 affine tensor payload for a converter plan.

The calculation mirrors MLX affine storage:

    effective bits/weight = bits + 32 / group_size

The extra term is one FP16 scale plus one FP16 affine bias per group.
Safetensors JSON headers are reported separately because they are tiny relative
to the model payload and are known exactly only after conversion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[4]
JANG_TOOLS = REPO_ROOT / "jang-tools"
sys.path.insert(0, str(JANG_TOOLS))

from jang_tools.dsv4.convert_dsv4_jang import (  # noqa: E402
    CRITICAL_F32_RE,
    classify,
    compatible_group_size,
)


DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
}


def _product(values: list[int]) -> int:
    return math.prod(int(value) for value in values)


def _int_key_dict(raw: dict[str, Any] | None) -> dict[int, int]:
    return {int(key): int(value) for key, value in (raw or {}).items()}


def _projection_layer_dict(
    raw: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[int, int]]:
    return {
        str(projection): _int_key_dict(layer_bits)
        for projection, layer_bits in (raw or {}).items()
    }


def _load_plan(path: Path) -> dict[str, Any]:
    plan = json.loads(path.read_text())
    required = {
        "name",
        "profile_bits",
        "bookend_bits",
        "routed_group_size",
        "bookend_group_size",
    }
    missing = sorted(required - set(plan))
    if missing:
        raise ValueError(f"{path}: missing required plan fields {missing}")
    if int(plan["profile_bits"]) not in {2, 3, 4}:
        raise ValueError("profile_bits must be 2, 3, or 4")
    for field in ("routed_group_size", "bookend_group_size"):
        if int(plan[field]) not in {32, 64, 128}:
            raise ValueError(f"{field} must be 32, 64, or 128")
    return plan


def _output_passthrough_bytes(item: dict[str, Any]) -> tuple[int, str]:
    name = item["name"]
    dtype = item["dtype"]
    elements = _product(item["logical_shape"])
    if dtype == "F32" or CRITICAL_F32_RE.match(name):
        return elements * 4, "F32"
    if dtype.startswith(("I", "U")) or dtype == "BOOL":
        byte_width = DTYPE_BYTES.get(dtype)
        if byte_width is None:
            raise ValueError(f"{name}: unsupported integer dtype {dtype}")
        return elements * byte_width, dtype
    return elements * 2, "F16"


def _affine_bytes(shape: list[int], bits: int, group_size: int) -> dict[str, int]:
    if not shape:
        raise ValueError("affine matrix has an empty shape")
    cols = int(shape[-1])
    rows = _product(shape[:-1])
    if cols % group_size != 0:
        raise ValueError(f"matrix input dim {cols} is not divisible by group {group_size}")
    if (cols * bits) % 32 != 0:
        raise ValueError(
            f"matrix input dim {cols} at {bits} bits does not pack into uint32"
        )
    packed_weight = rows * cols * bits // 8
    groups = rows * (cols // group_size)
    scales = groups * 2
    biases = groups * 2
    return {
        "weight_bytes": packed_weight,
        "scale_bytes": scales,
        "bias_bytes": biases,
        "total_bytes": packed_weight + scales + biases,
    }


def _spec_for_item(item: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    routed_layer_bits = _int_key_dict(plan.get("routed_layer_bits"))
    routed_projection_bits = {
        str(key): int(value)
        for key, value in (plan.get("routed_projection_bits") or {}).items()
    }
    routed_down_layer_bits = _int_key_dict(plan.get("routed_down_layer_bits"))
    routed_projection_layer_bits = _projection_layer_dict(
        plan.get("routed_projection_layer_bits")
    )
    routed_projection_group_sizes = {
        str(key): int(value)
        for key, value in (
            plan.get("routed_projection_group_sizes") or {}
        ).items()
    }
    routed_projection_layer_group_sizes = _projection_layer_dict(
        plan.get("routed_projection_layer_group_sizes")
    )
    bits, method, requested_group = classify(
        item["name"],
        profile_bits=int(plan["profile_bits"]),
        bookend_bits=int(plan["bookend_bits"]),
        routed_group_size=int(plan["routed_group_size"]),
        bookend_group_size=int(plan["bookend_group_size"]),
        attention_bits=(
            int(plan["attention_bits"])
            if plan.get("attention_bits") is not None
            else None
        ),
        attention_group_size=(
            int(plan["attention_group_size"])
            if plan.get("attention_group_size") is not None
            else None
        ),
        token_bookend_bits=(
            int(plan["token_bookend_bits"])
            if plan.get("token_bookend_bits") is not None
            else None
        ),
        token_bookend_group_size=(
            int(plan["token_bookend_group_size"])
            if plan.get("token_bookend_group_size") is not None
            else None
        ),
        routed_layer_bits=routed_layer_bits,
        routed_projection_bits=routed_projection_bits,
        routed_down_layer_bits=routed_down_layer_bits,
        routed_projection_layer_bits=routed_projection_layer_bits,
        routed_projection_group_sizes=routed_projection_group_sizes,
        routed_projection_layer_group_sizes=(
            routed_projection_layer_group_sizes
        ),
    )
    if method == "passthrough":
        output_bytes, output_dtype = _output_passthrough_bytes(item)
        return {
            "method": method,
            "bits": None,
            "group_size": None,
            "output_dtype": output_dtype,
            "weight_bytes": output_bytes,
            "scale_bytes": 0,
            "bias_bytes": 0,
            "total_bytes": output_bytes,
            "effective_bpw": 8 * output_bytes / max(1, item["logical_elements"]),
        }

    group_size = compatible_group_size(
        int(item["logical_shape"][-1]), int(requested_group)
    )
    sizes = _affine_bytes(item["logical_shape"], int(bits), group_size)
    return {
        "method": "affine",
        "bits": int(bits),
        "group_size": group_size,
        "output_dtype": "U32+F16+F16",
        **sizes,
        "effective_bpw": int(bits) + 32 / group_size,
    }


def _aggregate_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        group_key = tuple(row.get(key) for key in keys)
        if group_key not in grouped:
            grouped[group_key] = {
                key: value for key, value in zip(keys, group_key)
            }
            grouped[group_key].update(
                {
                    "tensors": 0,
                    "logical_elements": 0,
                    "source_storage_bytes": 0,
                    "target_bytes": 0,
                }
            )
        aggregate = grouped[group_key]
        aggregate["tensors"] += 1
        aggregate["logical_elements"] += row["logical_elements"]
        aggregate["source_storage_bytes"] += row["source_storage_bytes"]
        aggregate["target_bytes"] += row["target_bytes"]
    return sorted(
        grouped.values(),
        key=lambda row: tuple(
            (value if value is not None else -1)
            for value in (row.get(key) for key in keys)
        ),
    )


def _theoretical_routed_options(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    shapes = sorted(
        {
            tuple(row["logical_shape"])
            for row in rows
            if row["role"].startswith("routed_main_")
        }
    )
    options: list[dict[str, Any]] = []
    for shape in shapes:
        for bits in (2, 3, 4):
            for group_size in (32, 64, 128):
                if shape[-1] % group_size != 0:
                    continue
                sizes = _affine_bytes(list(shape), bits, group_size)
                options.append(
                    {
                        "logical_shape": list(shape),
                        "bits": bits,
                        "group_size": group_size,
                        "effective_bpw": bits + 32 / group_size,
                        "bytes_per_expert_projection": sizes["total_bytes"],
                        "bytes_per_256_expert_layer_projection": (
                            sizes["total_bytes"] * 256
                        ),
                    }
                )
    return options


def estimate(inventory: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    if inventory.get("schema") != "dsv4_tensor_inventory_v1":
        raise ValueError("unsupported tensor inventory schema")
    rows: list[dict[str, Any]] = []
    drop_mtp = bool(plan.get("drop_mtp", False))
    for item in inventory["entries"]:
        name = item["name"]
        if name.endswith(".scale"):
            # Native FP4/FP8 source scale companions are absorbed by source
            # dequantization and are not emitted as standalone output tensors.
            continue
        if drop_mtp and name.startswith("mtp."):
            continue
        spec = _spec_for_item(item, plan)
        rows.append(
            {
                "name": name,
                "role": item["role"],
                "layer": item.get("layer"),
                "mtp_layer": item.get("mtp_layer"),
                "expert": item.get("expert"),
                "projection": item.get("projection"),
                "source_dtype": item["dtype"],
                "source_encoding": item["source_encoding"],
                "logical_shape": item["logical_shape"],
                "logical_elements": item["logical_elements"],
                "source_storage_bytes": item["source_storage_bytes"],
                "method": spec["method"],
                "bits": spec["bits"],
                "group_size": spec["group_size"],
                "effective_bpw": spec["effective_bpw"],
                "target_bytes": spec["total_bytes"],
                "target_weight_bytes": spec["weight_bytes"],
                "target_scale_bytes": spec["scale_bytes"],
                "target_bias_bytes": spec["bias_bytes"],
                "output_dtype": spec["output_dtype"],
            }
        )

    total = sum(row["target_bytes"] for row in rows)
    source_bytes = sum(row["source_storage_bytes"] for row in rows)
    target_min = int(plan.get("target_min_bytes", 90_000_000_000))
    target_max = int(plan.get("target_max_bytes", 95_000_000_000))
    if total < target_min:
        band_status = "below"
    elif total > target_max:
        band_status = "above"
    else:
        band_status = "inside"

    by_role = _aggregate_rows(
        rows,
        ("role", "method", "bits", "group_size"),
    )
    routed_projection = _aggregate_rows(
        [
            row
            for row in rows
            if row["role"].startswith(("routed_main_", "routed_mtp_"))
        ],
        ("role", "bits", "group_size"),
    )
    routed_layer_projection = _aggregate_rows(
        [
            row
            for row in rows
            if row["role"].startswith("routed_main_")
        ],
        ("layer", "projection", "bits", "group_size"),
    )
    return {
        "schema": "dsv4_affine_size_estimate_v1",
        "inventory_identity": inventory["identity"],
        "plan": plan,
        "totals": {
            "logical_tensors": len(rows),
            "source_storage_bytes_for_emitted_logical_tensors": source_bytes,
            "target_tensor_payload_bytes": total,
            "target_decimal_gb": total / 1_000_000_000,
            "target_gib": total / (1024**3),
            "target_min_bytes": target_min,
            "target_max_bytes": target_max,
            "band_status": band_status,
            "header_and_index_reserve_bytes": int(
                plan.get("header_and_index_reserve_bytes", 100_000_000)
            ),
            "target_with_reserve_bytes": total
            + int(plan.get("header_and_index_reserve_bytes", 100_000_000)),
        },
        "routed_projection_summary": routed_projection,
        "routed_layer_projection_summary": routed_layer_projection,
        "role_summary": by_role,
        "routed_per_expert_options": _theoretical_routed_options(rows),
        "tensor_rows": rows,
    }


def _gb(value: int) -> str:
    return f"{value / 1_000_000_000:.3f}"


def render_markdown(result: dict[str, Any]) -> str:
    totals = result["totals"]
    plan = result["plan"]
    output = [
        f"# {plan['name']} affine size estimate",
        "",
        f"Inventory revision: `{result['inventory_identity'].get('resolved_revision')}`",
        "",
        f"Tensor payload: **{totals['target_decimal_gb']:.3f} GB** "
        f"({totals['target_gib']:.3f} GiB).",
        "",
        f"With header/index reserve: "
        f"**{totals['target_with_reserve_bytes'] / 1_000_000_000:.3f} GB**.",
        "",
        f"Requested band: "
        f"{totals['target_min_bytes'] / 1_000_000_000:.1f}-"
        f"{totals['target_max_bytes'] / 1_000_000_000:.1f} GB; "
        f"status: **{totals['band_status']}**.",
        "",
        "## Routed gate/down/up",
        "",
        "| Role | Bits | Group | Effective bpw | Tensors | Parameters | Target GB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["routed_projection_summary"]:
        effective = (
            float(row["bits"]) + 32 / float(row["group_size"])
            if row["bits"] is not None
            else 0
        )
        output.append(
            f"| {row['role']} | {row['bits']} | {row['group_size']} | "
            f"{effective:.3f} | {row['tensors']} | "
            f"{row['logical_elements']:,} | {_gb(row['target_bytes'])} |"
        )

    output.extend(
        [
            "",
            "## Every emitted role",
            "",
            "| Role | Method | Bits | Group | Tensors | Parameters | Target GB |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["role_summary"]:
        output.append(
            f"| {row['role']} | {row['method']} | "
            f"{row['bits'] if row['bits'] is not None else '-'} | "
            f"{row['group_size'] if row['group_size'] is not None else '-'} | "
            f"{row['tensors']} | {row['logical_elements']:,} | "
            f"{_gb(row['target_bytes'])} |"
        )

    output.extend(
        [
            "",
            "## Per-expert projection storage options",
            "",
            "| Logical shape | Bits | Group | Effective bpw | One expert MB | 256-expert layer GB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["routed_per_expert_options"]:
        output.append(
            f"| `{'x'.join(str(value) for value in row['logical_shape'])}` | "
            f"{row['bits']} | {row['group_size']} | "
            f"{row['effective_bpw']:.3f} | "
            f"{row['bytes_per_expert_projection'] / 1_000_000:.3f} | "
            f"{row['bytes_per_256_expert_layer_projection'] / 1_000_000_000:.3f} |"
        )
    output.extend(
        [
            "",
            "The current affine runtime stores one stacked matrix per "
            "layer/projection. A gate/down/up bit decision therefore applies to "
            "all 256 experts in that layer/projection; arbitrary per-expert mixed "
            "bits need a different runtime/storage ABI.",
            "",
        ]
    )
    return "\n".join(output)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "name",
        "role",
        "layer",
        "mtp_layer",
        "expert",
        "projection",
        "source_dtype",
        "source_encoding",
        "logical_shape",
        "logical_elements",
        "method",
        "bits",
        "group_size",
        "effective_bpw",
        "target_bytes",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["logical_shape"] = "x".join(
                str(value) for value in row["logical_shape"]
            )
            writer.writerow(csv_row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--require-band", action="store_true")
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text())
    plan = _load_plan(args.plan)
    result = estimate(inventory, plan)

    for path in (args.json_out, args.markdown_out, args.csv_out):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    if args.markdown_out:
        args.markdown_out.write_text(render_markdown(result))
    if args.csv_out:
        _write_csv(args.csv_out, result["tensor_rows"])

    print(
        json.dumps(
            {
                "plan": plan["name"],
                "payload_bytes": result["totals"]["target_tensor_payload_bytes"],
                "decimal_gb": result["totals"]["target_decimal_gb"],
                "gib": result["totals"]["target_gib"],
                "band_status": result["totals"]["band_status"],
            },
            indent=2,
        )
    )
    if args.require_band and result["totals"]["band_status"] != "inside":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
