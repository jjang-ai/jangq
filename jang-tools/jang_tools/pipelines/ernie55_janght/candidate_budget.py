"""Budget ERNIE expert banks against materialized trunk bytes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from jang_tools.jangt.plan import jangh_bytes, jangt_bytes

from source_audit import EXPERT, NATIVE_REVISION


def inventory(headers, config):
    units = defaultdict(dict)
    for shard, entries in headers.items():
        if not shard.startswith("model-"):
            continue
        for name, descriptor in entries.items():
            match = EXPERT.fullmatch(name)
            if not match or match[1] != "layers":
                continue
            layer, expert = int(name.split(".")[2]), int(name.split(".experts.")[1].split(".")[0])
            rows, packed = descriptor["shape"]
            units[layer, match[2]][expert] = (rows, packed * 2)
    n_experts = config["n_routed_experts"]
    expected = {
        (layer, role)
        for layer in range(config["first_k_dense_replace"], config["num_hidden_layers"])
        for role in ("w1", "w2", "w3")
    }
    if units.keys() != expected:
        raise ValueError("Missing or unexpected source routed layers")
    for key, experts in units.items():
        dims = set(experts.values())
        if experts.keys() != set(range(n_experts)) or len(dims) != 1:
            raise ValueError(f"Unbalanced native expert bank {key}")
    return {key: (n_experts, *next(iter(experts.values()))) for key, experts in units.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("trunk", type=Path)
    parser.add_argument("--cap", type=int, default=85_000_000_000)
    args = parser.parse_args()
    layout = json.loads((args.receipts / "native-layout.json").read_text())
    config = json.loads((args.source / "config.json").read_text())
    headers = json.loads((args.receipts / "source-headers.json").read_text())
    units = inventory(headers, config)
    verified = json.loads((args.trunk / "trunk-verification.json").read_text())
    if verified["revision"] != NATIVE_REVISION:
        raise ValueError("Staged trunk revision differs from the expert source")
    for name, details in verified["shards"].items():
        if (args.trunk / name).stat().st_size <= details["payload_bytes"]:
            raise ValueError(f"Missing safetensors framing for staged file {name}")
    trunk_bytes = sum((args.trunk / name).stat().st_size for name in verified["shards"])
    inherited_metadata_bytes = sum((args.source / name).stat().st_size for name in (
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "encoding_ernie.py", "decoding_ernie.py", "tokenization_ernie.py", "LICENSE",
    ))
    fixed = trunk_bytes + inherited_metadata_bytes
    jh2 = sum(jangh_bytes(*dims, 2) for dims in units.values())
    jh3 = sum(jangh_bytes(*dims, 3) for dims in units.values())
    jt2 = sum(jangt_bytes(*dims, 2, n_out_max=8) for dims in units.values())
    gate_jt2 = sum(jangt_bytes(*dims, 2, n_out_max=8) if key[1] in ("w1", "w3") else jangh_bytes(*dims, 2)
                    for key, dims in units.items())
    variants = {}
    for format_name, weight_bytes in (
        ("JANGH2", jh2), ("JANGH3", jh3), ("JANGT2-eight-outliers", jt2), ("JANGT2-gate-up/JANGH2-down", gate_jt2),
    ):
        native_draft = layout["indexed_bytes"]["dspark"]
        variants[format_name] = {
            "target_expert_payload_bytes": weight_bytes,
            "without_draft": fixed + weight_bytes,
            "with_native_DSpark": fixed + weight_bytes + native_draft,
            "target_headroom": args.cap - fixed - weight_bytes,
        }
    report = {"revision": NATIVE_REVISION, "cap_bytes": args.cap, "layers": len(units) // 3,
              "physical_target_trunk_shard_bytes": trunk_bytes, "inherited_metadata_bytes": inherited_metadata_bytes,
              "variants": variants, "pending_bytes": ["expert shard headers", "final bundle index", "format declarations",
                                                       "DSpark headers if requested"]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
