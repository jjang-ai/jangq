"""Encode calibrated whole projection banks or an explicit debug expert subset."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
from jang_tools.jangt import minitest as trellis
from jang_tools.jangt.plan import jangh_bytes, jangt_bytes

from native_reference import Checkpoint
from pilot_compare import bank_trellis_seed, encode_hadamard
from score_profile import native_weights, pooled_prior, regularized_hessian
from source_audit import NATIVE_REVISION, read_header, save

FORMATS = ("JANGH2", "JANGH3", "JANGT2")
PROJECTIONS = ("gate_proj", "down_proj", "up_proj")
OUTLIER_CAPACITY = 8


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantize_projection(weight, hessian, format_name, shared_seed, prep=None):
    if format_name.startswith("JANGH"):
        bits = int(format_name[-1])
        code, scales = encode_hadamard(weight, hessian, bits)
        return {"tq2_packed": code[0], "tq2_scales": scales[0]}
    if trellis.HB != 128 or trellis.LBITS != 12:
        raise ValueError("The JANGT2 ABI requires JANGT_HB=128 and JANGT_L=12")
    encoded = trellis.encode_matrix(
        np.asarray(weight.astype(mx.float32)), np.asarray(hessian), shared_seed, block=32, prep=prep,
    )
    indices = encoded["out_cols"]
    count = len(indices)
    if count > OUTLIER_CAPACITY:
        raise ValueError(f"Encoder produced {count} outliers for capacity {OUTLIER_CAPACITY}")
    values = np.zeros((weight.shape[0], OUTLIER_CAPACITY), dtype=np.float16)
    values[:, :count] = encoded["out_w"]
    column_ids = np.full(OUTLIER_CAPACITY, -1, dtype=np.int32)
    column_ids[:count] = indices
    return {
        "jt_packed": mx.array(encoded["packed"]),
        "jt_scale": mx.array(encoded["scale"]),
        "jt_su": mx.array(encoded["su"]),
        "jt_ocol": mx.array(column_ids),
        "jt_wout": mx.array(values),
    }


def expected_bytes(formats, shapes, expert_count):
    size = 0
    for name, (rows, columns) in zip(formats, shapes):
        if name.startswith("JANGH"):
            size += jangh_bytes(expert_count, rows, columns, int(name[-1]))
        else:
            size += jangt_bytes(expert_count, rows, columns, 2, n_out_max=OUTLIER_CAPACITY)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--gate", required=True, choices=FORMATS)
    parser.add_argument("--down", required=True, choices=FORMATS)
    parser.add_argument("--debug-expert", type=int, action="append")
    parser.add_argument("--allow-pooled-prior", action="store_true")
    parser.add_argument("--reuse-bank", type=Path, help="Keep byte-identical projection groups from a verified packed bank")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        if "JANGT2" in (args.gate, args.down):
            parser.error("JANGT coding uses the Metal trellis")
        mx.set_default_device(mx.cpu)

    source_config = json.loads((args.source / "config.json").read_text())
    if not source_config["first_k_dense_replace"] <= args.layer < source_config["num_hidden_layers"]:
        raise ValueError("Requested layer is outside the source expert banks")
    cp = Checkpoint(args.source, args.receipts / "source-headers.json", keep_last_shard=True)
    base = f"L{args.layer:02d}"
    summary_file = args.profile / f"{base}-summary.json"
    summary = json.loads(summary_file.read_text())
    if summary["revision"] != NATIVE_REVISION or summary["layer"] != args.layer:
        raise ValueError("Calibration and source bank identities differ")
    selected = summary["selected_experts"]
    if args.debug_expert:
        names = sorted(set(map(str, args.debug_expert)), key=int)
    else:
        names = list(map(str, range(source_config["n_routed_experts"])))
        if not summary["expert_fp8"]:
            raise ValueError("Full expert encoding requires the native calibration activation mode")
    missing = [key for key in names if key not in selected or selected[key]["effective_rows"] <= 0]
    if missing and not args.allow_pooled_prior:
        raise ValueError(f"Missing valid expert Hessians for {len(missing)} of {len(names)} rows")
    if missing and any(summary["routed_weight_squared"][int(name)] > 0 for name in missing):
        raise ValueError("Routed experts are missing their observed Hessians")

    args.destination.mkdir(parents=True, exist_ok=True)
    target = args.destination / f"{base}.safetensors"
    pending = target.with_name(f".{target.stem}-pending.safetensors")
    receipt = args.destination / f"{base}-encoding.json"
    pending_receipt = args.destination / f".{base}-encoding.pending.json"
    identity = {"revision": NATIVE_REVISION, "layer": args.layer, "gate_up": args.gate, "down": args.down,
                "complete_expert_bank": not bool(args.debug_expert), "experts": list(map(int, names)),
                "profile_summary_sha256": digest(summary_file)}
    if pending_receipt.is_file() and not receipt.exists():
        saved = json.loads(pending_receipt.read_text())
        data = target if target.is_file() else pending
        if (not data.is_file() or any(saved.get(key) != value for key, value in identity.items())
                or saved["file_bytes"] != data.stat().st_size or saved["sha256"] != digest(data)):
            raise ValueError(f"Interrupted stage does not match its recorded inputs at {base}")
        if data == pending:
            pending.replace(target)
        pending_receipt.replace(receipt)
        print(f"{base}: verified and recovered the already encoded stage", flush=True)
        return
    if target.exists() or receipt.exists():
        raise FileExistsError(f"Encoded stage already exists: {target}")
    reused = {}
    change_gate, change_down = True, True
    if args.reuse_bank is not None:
        if args.debug_expert:
            raise ValueError("Projection reuse requires a full bank")
        origin = args.reuse_bank / f"{base}.safetensors"
        prior = json.loads((args.reuse_bank / f"{base}-encoding.json").read_text())
        source_matches = all(prior[k] == identity[k] for k in (
            "revision", "layer", "complete_expert_bank", "experts", "profile_summary_sha256",
        ))
        if not source_matches or digest(origin) != prior["sha256"]:
            raise ValueError(f"Reused bank differs from the frozen calibration at {base}")
        change_gate = prior["gate_up"] != args.gate
        change_down = prior["down"] != args.down
        prior_arrays = mx.load(str(origin))
        for key, array in prior_arrays.items():
            is_down = ".down_proj." in key
            if not (change_down if is_down else change_gate):
                reused[key] = array
        if not reused or (not change_gate and not change_down):
            raise ValueError(f"Expected one changed and one retained projection group at {base}")
    moments = mx.load(str(args.profile / f"{base}-moments.safetensors"))
    changed = [role for role, needed in (("input", change_gate), ("down", change_down)) if needed]
    priors = {role: pooled_prior(moments, selected, role) for role in changed}
    arrays = defaultdict(list)
    shared = {}
    shapes = []
    formats = (args.gate, args.down, args.gate)
    start = time.monotonic()
    for name in names:
        native = native_weights(cp, args.layer, name)
        current_shapes = [tuple(w.shape) for w in native]
        if not shapes:
            shapes = current_shapes
        elif current_shapes != shapes:
            raise ValueError("Native source shape changed across the expert bank")
        hessians = {role: regularized_hessian(moments, selected, name, role, prior)
                    for role, prior in priors.items()}
        mx.eval(hessians)
        trellis_prep = None
        paired = {}
        if change_gate and args.gate == "JANGT2":
            values = np.asarray(hessians["input"])
            seed = bank_trellis_seed(args.layer, False)
            signs = np.random.default_rng(seed).choice([-1.0, 1.0], values.shape[-1]).astype(np.float32)
            trellis_prep = trellis.prep_hessian(values, signs, trellis.outlier_channels(values))
        elif change_gate:
            rows = native[0].shape[0]
            gate_up = mx.concatenate((native[0], native[2]), axis=0)
            packed_pair = quantize_projection(gate_up, hessians["input"], args.gate, None)
            mx.eval(packed_pair)
            paired[0] = {key: value[:rows] for key, value in packed_pair.items()}
            paired[2] = {key: value[rows:] for key, value in packed_pair.items()}
        for index, (key, weight, format_name) in enumerate(zip(PROJECTIONS, native, formats)):
            stream = "down" if index == 1 else "input"
            if stream not in priors:
                continue
            seed = bank_trellis_seed(args.layer, index == 1)
            packed = paired.get(index)
            if packed is None:
                packed = quantize_projection(
                    weight, hessians[stream], format_name, seed, trellis_prep if stream == "input" else None,
                )
            mx.eval(packed)
            for field, tensor in packed.items():
                path = f"model.layers.{args.layer}.mlp.switch_mlp.{key}.{field}"
                if field == "jt_su":
                    if path in shared and not bool(mx.all(shared[path] == tensor)):
                        raise ValueError("JANGT signs changed within one expert bank")
                    shared[path] = tensor
                else:
                    arrays[path].append(tensor)
        if len(names) <= 8 or int(name) % 32 == 31:
            print(f"{base}: finished expert {name}", flush=True)
    tensors = reused | {key: mx.stack(values) for key, values in arrays.items()} | shared
    payload = sum(t.nbytes for t in tensors.values())
    if payload != expected_bytes(formats, shapes, len(names)):
        raise ValueError(f"Materialized byte model disagrees with encoded payload: {payload}")
    mx.save_safetensors(str(pending), tensors)
    _, header = read_header(args.destination, {"rfilename": pending.name, "size": pending.stat().st_size})
    if set(header) != set(tensors):
        raise ValueError("Unexpected tensor names after writing the expert stage")
    report = identity | {
              "pooled_prior_only_experts": list(map(int, missing)),
              "observed_moment_experts": len(selected),
              "expert_fp8": summary["expert_fp8"], "payload_bytes": payload, "file_bytes": pending.stat().st_size,
              "reused_tensor_count": len(reused),
              "sha256": digest(pending), "elapsed_seconds": time.monotonic() - start}
    save(pending_receipt, report)
    pending.replace(target)
    pending_receipt.replace(receipt)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
