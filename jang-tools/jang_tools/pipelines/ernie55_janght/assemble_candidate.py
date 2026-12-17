"""Assemble a complete calibrated target from verified trunk and expert stages."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from source_audit import EXPERT, NATIVE_REVISION, read_header, save

ASSETS = ("LICENSE", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
          "encoding_ernie.py", "decoding_ernie.py", "tokenization_ernie.py")
EXPERT_PROJECTIONS = {"gate_proj": "gate_up", "up_proj": "gate_up", "down_proj": "down"}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def declarations(config, expert_dir):
    expected = list(range(config["n_routed_experts"]))
    stages = []
    quantization = {}
    outliers = {}
    for layer in range(config["first_k_dense_replace"], config["num_hidden_layers"]):
        stem = f"L{layer:02d}"
        receipt = json.loads((expert_dir / f"{stem}-encoding.json").read_text())
        if receipt["revision"] != NATIVE_REVISION or receipt["layer"] != layer:
            raise ValueError(f"Calibration and source identity differ at {stem}")
        if not receipt["expert_fp8"] or not receipt["complete_expert_bank"] or receipt["experts"] != expected:
            raise ValueError(f"The assembly needs a complete native-calibrated expert bank at {stem}")
        path = expert_dir / (stem + ".safetensors")
        if receipt["file_bytes"] != path.stat().st_size or receipt["sha256"] != digest(path):
            raise ValueError(f"Packed expert bytes differ from the receipt at {stem}")
        _, header = read_header(expert_dir, {"rfilename": path.name, "size": path.stat().st_size})
        seen = set()
        for projection, group in EXPERT_PROJECTIONS.items():
            key = f"model.layers.{layer}.mlp.switch_mlp.{projection}"
            fmt = receipt[group]
            if fmt in ("JANGH2", "JANGH3"):
                fields = (".tq2_packed", ".tq2_scales")
                quantization[key] = {"mode": "jangtq2", "bits": int(fmt[-1]), "rotation": "hadamard32"}
            elif fmt == "JANGT2":
                fields = (".jt_packed", ".jt_scale", ".jt_su", ".jt_ocol", ".jt_wout")
                quantization[key] = {"mode": "jangt", "kbits": 2}
                outliers[key] = header[key + ".jt_ocol"]["shape"][-1]
            elif fmt == "MXFP4":
                fields = (".weight", ".scales")
                quantization[key] = {"mode": "mxfp4", "bits": 4, "group_size": 32}
                codes, scales = (header[key + field] for field in fields)
                if (codes["dtype"] != "U32" or scales["dtype"] != "U8"
                        or codes["shape"][:-1] != scales["shape"][:-1]
                        or codes["shape"][-1] != scales["shape"][-1] * 4):
                    raise ValueError(f"Invalid native MXFP4 packing at {key}")
            else:
                raise ValueError(f"Unsupported calibrated format {fmt} at {stem}")
            for field in fields:
                name = key + field
                if name not in header:
                    raise ValueError(f"Missing packed tensor {name}")
                if field != ".jt_su" and header[name]["shape"][0] != len(expected):
                    raise ValueError(f"Expert dimension mismatch for {name}")
                seen.add(name)
        if seen != set(header):
            raise ValueError(f"Unexpected expert tensors at {stem}")
        stages.append((path, header, receipt["payload_bytes"], receipt["sha256"]))
    return stages, quantization, outliers


def trunk_stages(directory):
    receipt = json.loads((directory / "trunk-verification.json").read_text())
    if receipt["revision"] != NATIVE_REVISION:
        raise ValueError("Trunk revision differs from the calibration source")
    for name, detail in sorted(receipt["shards"].items()):
        path = directory / name
        if digest(path) != detail["sha256"]:
            raise ValueError(f"Staged trunk digest mismatch at {name}")
        _, header = read_header(directory, {"rfilename": name, "size": path.stat().st_size})
        yield path, header, detail["payload_bytes"], detail["sha256"]


def target_parameter_count(receipts):
    headers = json.loads((receipts / "source-headers.json").read_text())
    count = 0
    for name, frame in headers.items():
        if not name.startswith("model-"):
            continue
        for key, value in frame.items():
            if key.startswith(("model.mtp.", "model.dspark.", "dspark.")) or key.endswith("_scale_inv"):
                continue
            elements = math.prod(value["shape"])
            count += 2 * elements if EXPERT.fullmatch(key) else elements
    return count


def write_bundle(args, shards, source_config, quantization, outliers):
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f".{args.destination.name}.incoming-", dir=args.destination.parent))
    try:
        entries, sha256s = {}, {}
        total_payload, shard_bytes = 0, 0
        for i, (original, header, source_payload, digest_value) in enumerate(shards, 1):
            duplicates = entries.keys() & header.keys()
            if duplicates:
                raise ValueError(f"Duplicate bundle tensor {min(duplicates)}")
            frame_payload = sum(end - start for start, end in (value["data_offsets"] for value in header.values()))
            if frame_payload != source_payload:
                raise ValueError(f"Payload receipt disagrees with {original.name}")
            name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            destination = directory / name
            if original.stat().st_dev == directory.stat().st_dev:
                os.link(original, destination)
            else:
                shutil.copyfile(original, destination)
                if digest(destination) != digest_value:
                    raise ValueError(f"Copy verification failed for {name}")
            entries.update({key: name for key in header})
            sha256s[name] = digest_value
            total_payload += frame_payload
            shard_bytes += destination.stat().st_size

        save(directory / "model.safetensors.index.json", {
            "metadata": {"total_size": total_payload},
            "weight_map": entries,
        })
        native_quantization = source_config.pop("quantization_config")
        native_draft = {key: source_config.pop(key) for key in tuple(source_config) if key.startswith("dspark_")}
        source_config["quantization"] = quantization
        if outliers:
            source_config["jangt"] = {"version": 1, "code": "v2_halfbits", "state_bits": 12,
                                      "rotation": "hadamard128-signs", "outlier_columns": outliers}
        save(directory / "config.json", source_config)
        for name in ASSETS:
            shutil.copyfile(args.source / name, directory / name)
        params = target_parameter_count(args.receipts)
        bpw = shard_bytes * 8 / params
        format_name = "JANGHT (mixed trellis + Hadamard experts)" if outliers else "JANGH (Hadamard codebook experts)"
        save(directory / "jang_config.json", {
            "format": "jangtq2", "format_name": format_name,
            "model_name": args.destination.name, "source": "baidu/ERNIE-5.5-Flash-Preview",
            "source_revision": NATIVE_REVISION, "expert_fp8": True,
            "trunk_source_quantization": native_quantization,
            "draft": {"included": False, "native_checkpoint_dspark": native_draft},
            "asset_sha256": {name: digest(directory / name) for name in ASSETS},
            "bpw": {"whole_model": round(bpw, 3), "source_parameters": params,
                    "rule": "Target model shard bytes times eight divided by source target parameter count. DSpark excluded."},
            "expert_units": quantization,
        })
        total = sum(file.stat().st_size for file in directory.iterdir())
        if total > args.cap_bytes:
            raise ValueError(f"The assembled target uses {total:,} bytes against {args.cap_bytes:,}")
        directory.rename(args.destination)
        save(args.destination.with_name(args.destination.name + "-assembly.json"), {
            "revision": NATIVE_REVISION, "full_bundle_bytes": total, "shard_bytes": shard_bytes,
            "source_target_parameters": params, "tensor_count": len(entries), "shard_sha256": sha256s,
        })
        print(f"Assembled {len(entries)} target tensors in {total:,} bytes", flush=True)
    finally:
        if directory.exists():
            shutil.rmtree(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("trunk", type=Path)
    parser.add_argument("experts", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cap-bytes", type=int, default=85_000_000_000)
    args = parser.parse_args()
    if args.destination.exists() or args.destination.with_name(args.destination.name + "-assembly.json").exists():
        raise FileExistsError("Candidate paths already exist")
    source_config = json.loads((args.source / "config.json").read_text())
    experts, quantization, outliers = declarations(source_config, args.experts)
    if not any(item["mode"] == "jangtq2" for item in quantization.values()):
        raise ValueError("Expected a JANGH or mixed JANGHT target")
    shards = list(trunk_stages(args.trunk)) + experts
    write_bundle(args, shards, source_config, quantization, outliers)


if __name__ == "__main__":
    main()
