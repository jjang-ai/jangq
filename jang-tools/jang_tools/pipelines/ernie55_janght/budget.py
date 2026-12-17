"""Compute payload bounds from the audited BF16 source tensor shapes."""

import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path

from source_audit import EXPERT, classify

GB = 10**9


def fixed_bytes(key, tensor, bulk_bits):
    """Keep small and control tensors at source precision; model affine g64 for large matrices."""
    shape = tensor["shape"]
    source_size = tensor["data_offsets"][1] - tensor["data_offsets"][0]
    if len(shape) < 2 or shape[-1] % 64 or not key.endswith(".weight"):
        return source_size
    if any(name in key for name in (".gate.weight", ".gate.weight_1", "mapping_proj", ".compressor.", ".indexer.")):
        return source_size
    bits = 8 if key in {"lm_head.weight", "model.embed_tokens.weight"} else bulk_bits
    # 4 bytes per group for fp16 scales and biases, plus packed codes.
    return prod(shape) * bits // 8 + prod(shape) // 64 * 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("headers", type=Path)
    args = parser.parse_args()
    headers = json.loads(args.headers.read_text())
    weights = {
        key: value
        for shard, tensors in headers.items()
        if shard.startswith("model-")
        for key, value in tensors.items()
    }
    for bulk_bits in (6, 8):
        totals = Counter()
        for key, value in weights.items():
            group = classify(key).split(".")[0]
            expert = EXPERT.fullmatch(key)
            if expert:
                n, k = value["shape"]
                totals[f"{group}_JANGH2"] += n * (4 * ((k * 2 + 31) // 32) + 2)
                totals[f"{group}_JANGT2_no_outliers"] += n * (4 * ((k * 2 + 8 + 31) // 32 + 1) + 4)
                totals[f"{group}_JANGT2_8_outliers"] += n * (4 * ((k * 2 + 8 + 31) // 32 + 1) + 4 + 16) + 32
            else:
                totals[f"{group}_fixed"] += fixed_bytes(key, value, bulk_bits)
        # The reused packing formula omits per-bank signs, bank manifests, tokenizer, and file headers.
        print(json.dumps({
            "bulk_affine_bits": bulk_bits,
            "payload_bytes": dict(totals),
            "full_JANGH2_floor_GB": sum(totals[f"{g}_{k}"] for g in ("target", "dspark") for k in ("JANGH2", "fixed")) / GB,
            "target_JANGH2_floor_GB": (totals["target_JANGH2"] + totals["target_fixed"]) / GB,
            "full_JANGT2_no_outlier_floor_GB": sum(totals[f"{g}_{k}"] for g in ("target", "dspark") for k in ("JANGT2_no_outliers", "fixed")) / GB,
            "full_JANGT2_8_outliers_GB_before_metadata": sum(totals[f"{g}_{k}"] for g in ("target", "dspark") for k in ("JANGT2_8_outliers", "fixed")) / GB,
        }))


if __name__ == "__main__":
    main()
