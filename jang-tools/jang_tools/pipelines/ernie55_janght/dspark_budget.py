"""Compute draft packing budgets from the released DSpark tensor inventory."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from jang_tools.jangt.plan import jangh_bytes, jangt_bytes
from source_audit import NATIVE_REVISION, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("headers", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = json.loads(args.headers.read_text())
    target = json.loads(args.target.read_text())
    if target["source_revision"] != NATIVE_REVISION:
        raise ValueError("Target stage belongs to another checkpoint")
    trunk = 0
    native_experts = 0
    banks = {}
    dtypes = Counter()
    for tensors in files.values():
        for name, tensor in tensors.items():
            if not name.startswith("model.mtp."):
                continue
            start, end = tensor["data_offsets"]
            size = end - start
            dtypes[tensor["dtype"]] += size
            if ".experts." not in name:
                trunk += size
                continue
            native_experts += size
            if tensor["dtype"] == "I8":
                _, _, layer, _, _, eid, role, _ = name.split(".")
                rows, packed = tensor["shape"]
                slot = banks.setdefault((int(layer), role), {})
                slot[int(eid)] = (rows, packed * 2)
    if len(banks) != 9 or any(set(unit) != set(range(512)) for unit in banks.values()):
        raise ValueError("Expected all three DSpark layers and all native expert IDs")
    dimensions = []
    for unit in banks.values():
        (shape,) = set(unit.values())
        dimensions.append((len(unit), *shape))
    native = trunk + native_experts
    choices = {"Native MXFP4": native}
    for bits in (2, 3, 4):
        choices[f"JANGH{bits}"] = trunk + sum(jangh_bytes(*dims, bits) for dims in dimensions)
    choices["JANGT2 (8 outlier slots)"] = trunk + sum(jangt_bytes(*dims, 2, n_out_max=8) for dims in dimensions)
    for bits in (4, 8):
        choices[f"Affine {bits}-bit, g64, FP16 scale+bias"] = trunk + sum(
            experts * rows * (math.ceil(columns * bits / 8) + math.ceil(columns / 64) * 4)
            for experts, rows, columns in dimensions
        )
    target_bytes = target["full_upload_bytes"]
    cap = 85_000_000_000
    table = {name: {"draft_payload_bytes": amount, "total_with_staged_target_bytes": target_bytes + amount,
                    "target_bytes_to_free": max(0, amount + target_bytes - cap)} for name, amount in choices.items()}
    report = {"revision": NATIVE_REVISION, "draft_trunk_bytes": trunk, "native_expert_bytes": native_experts,
              "native_draft_payload_bytes": native, "native_dtype_payload_bytes": dict(dtypes),
              "target_stage_bytes": target_bytes, "cap_bytes": cap, "remaining_bytes": cap - target_bytes,
              "expert_matrices": 9 * 512, "options": table}
    save(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
