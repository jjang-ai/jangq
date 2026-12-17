"""Pack and measure a separate full-size ERNIE DSpark JANGH3 research sidecar."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from jang_tools.jangh_gptq_chunked import hweighted
from jangtq2.encode import encode
from jangtq2.format import codebook, h32, h32_both, pack_bitstream

from dspark_feature_probe import HOLDOUT
from dspark_metal_control import NativeDraft, source_head, source_layer
from native_reference import Checkpoint, round_expert_activations
from profile_experts import expert_forward
from source_audit import NATIVE_REVISION, read_header, save

FEATURE_KEYS = ("feature_projection.weight", "feature_projection.weight_scale_inv")
ROLES = ("gate_proj", "up_proj", "down_proj")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calibration(draft, features, embed, cases):
    width = draft.config.moe_latent_size
    count = len(draft.layers)
    moments = [mx.zeros((2, width, width), mx.float32) for _ in range(count)]
    mass = [mx.array(0.0) for _ in range(count)]
    traffic = [np.zeros(draft.config.n_routed_experts, dtype=np.int64) for _ in range(count)]
    windows = 0
    used = []
    for case in cases:
        name = case["id"]
        if name in HOLDOUT:
            continue
        tokens = case["prompt_ids"] + case["target_ids"]
        context = draft.context(features[name][None])
        caches = [block.attn.context_kv(context, 0) for block in draft.layers]
        mx.eval(caches)
        used.append(name)
        for offset in range(len(case["prompt_ids"]), len(tokens), 3):
            ids = mx.array([[tokens[offset], *([draft.mask_id] * (draft.width - 1))]])
            state = embed[ids]
            state = mx.broadcast_to(state[:, :, None], (*state.shape[:2], draft.config.hc_mult, state.shape[-1]))
            begin = max(0, offset - draft.config.sliding_window + 1)
            for layer, (block, kv) in enumerate(zip(draft.layers, caches, strict=True)):
                state, routed, importance, latent, middle, _ = expert_forward(block, state, (kv[:, :, begin:offset], offset))
                samples = mx.stack([round_expert_activations(a).astype(mx.float32) for a in (latent, middle)])
                weighted = samples * importance[None, :, None]
                moments[layer] += weighted.swapaxes(-1, -2) @ weighted
                mass[layer] += mx.sum(importance ** 2)
                mx.eval(state, routed, moments[layer], mass[layer])
                traffic[layer] += np.bincount(np.asarray(routed), minlength=traffic[layer].size)
            windows += 1
        print(f"Captured draft activation windows through {name}: {windows}", flush=True)
    return [moment / weight for moment, weight in zip(moments, mass, strict=True)], {
        "fit_cases": used, "heldout_cases": sorted(HOLDOUT), "windows": windows,
        "routed_rows_per_expert": [counts.tolist() for counts in traffic],
        "weight_squared_sums": [weight.item() for weight in mass],
        "method": "Pooled uncentered input and SiTU moments per layer from dispatched A8 rows, weighted by squared routing weight.",
    }


def pack_bank(native, moment, bits):
    codes = []
    scales = []
    rotated_moment = h32_both(moment)
    diagonal = mx.diag(rotated_moment)
    levels = mx.array(codebook(bits))
    n = native.weight.shape[0]
    for start in range(0, n, 4):
        weights = mx.dequantize(
            native.weight[start:start+4], native.scales[start:start+4],
            group_size=32, bits=4, mode="mxfp4", dtype=mx.bfloat16,
        )
        rotated = h32(weights.astype(mx.float32))
        q, _ = encode(rotated, bits, col_weight=diagonal)
        levels_at_q = levels[q]
        numerator = hweighted(rotated, rotated_moment, levels_at_q)
        denominator = mx.maximum(hweighted(levels_at_q, rotated_moment), 1e-20)
        scale = mx.maximum(numerator / denominator, 1e-12).astype(mx.float16)
        packed = pack_bitstream(q, bits)
        mx.eval(packed, scale)
        codes.append(packed)
        scales.append(scale)
        if (start + 4) % 128 == 0:
            print(f"  packed {start + 4} of {n} matrices", flush=True)
    return mx.concatenate(codes), mx.concatenate(scales)


def write_shard(path, tensors):
    pending = path.with_name(f".{path.stem}.pending.safetensors")
    mx.save_safetensors(str(pending), tensors)
    _, header = read_header(pending.parent, {"rfilename": pending.name, "size": pending.stat().st_size})
    if {name: tuple(entry["shape"]) for name, entry in header.items()} != {
        name: tuple(tensor.shape) for name, tensor in tensors.items()
    }:
        raise ValueError(f"Packed sidecar header differs after save: {path}")
    result = {"bytes": pending.stat().st_size, "sha256": digest(pending), "tensor_count": len(tensors)}
    pending.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("headers", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("topic_manifest", type=Path)
    parser.add_argument("probe_directory", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("stage_manifest", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    args.destination.mkdir(parents=True, exist_ok=True)
    mx.set_memory_limit(68 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    cfg = json.loads((args.source / "config.json").read_text())
    target_cfg = args.target / "config.json"
    feature_path = args.probe_directory / "janght-target-features.safetensors"
    affine_path = args.probe_directory / "feature-projection-affine4-g64.safetensors"
    feature_proof = json.loads((args.probe_directory / "feature-probe.json").read_text())
    if feature_proof["candidate_config_sha256"] != digest(target_cfg):
        raise ValueError("Feature calibration belongs to another target")
    if feature_proof["projector_affine64"]["4"]["sha256"] != digest(affine_path):
        raise ValueError("The fitted Q4 projection differs from its receipt")
    stage = json.loads(args.stage_manifest.read_text())
    if stage["source_revision"] != NATIVE_REVISION:
        raise ValueError("Target stage is not from the pinned draft checkpoint")
    cp = Checkpoint(args.source, args.headers)
    draft = NativeDraft(cp, cfg, packed=True)
    draft.feature_affine = mx.load(str(affine_path))
    embed = cp.read(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
    target_index = json.loads((args.target / "model.safetensors.index.json").read_text())["weight_map"]
    actual_embed = mx.load(str(args.target / target_index["model.embed_tokens.weight"]))["model.embed_tokens.weight"]
    if not mx.array_equal(embed, actual_embed).item():
        raise ValueError("Calibration expects the unchanged source token embedding")
    moments, details = calibration(
        draft, mx.load(str(feature_path)), actual_embed,
        json.loads(args.topic_manifest.read_text())["cases"],
    )
    details["feature_sha256"] = digest(feature_path)
    details["manifest_sha256"] = digest(args.topic_manifest)
    moment_path = args.destination.parent / "draft-routed-moments.safetensors"
    mx.save_safetensors(str(moment_path), {f"layer.{i}": a for i, a in enumerate(moments)})
    details["moment_sha256"] = digest(moment_path)
    save(args.destination.parent / "draft-routed-moments.json", details)
    records = {}
    for i, (block, moment) in enumerate(zip(draft.layers, moments, strict=True)):
        arrays = source_layer(cp, i, experts=False)
        for name in ROLES:
            print(f"Layer {i}, {name}, JANGH3", flush=True)
            values, scales = pack_bank(getattr(block.ffn.switch_mlp, name), moment[int(name == "down_proj")], 3)
            prefix = f"model.layers.{i}.ffn.switch_mlp.{name}."
            arrays[prefix + "tq2_packed"], arrays[prefix + "tq2_scales"] = values, scales
            mx.eval(values, scales)
        name = f"draft-layer-{i}.safetensors"
        records[name] = write_shard(args.destination / name, arrays)
        mx.clear_cache()
    head = {key: value for key, value in source_head(cp).items() if key not in FEATURE_KEYS}
    head.update({"feature_affine4." + key: value for key, value in draft.feature_affine.items()})
    name = "draft-head.safetensors"
    records[name] = write_shard(args.destination / name, head)
    metadata = {
        "source_revision": NATIVE_REVISION, "target_config_sha256": digest(target_cfg),
        "target_index_sha256": digest(args.target / "model.safetensors.index.json"),
        "layers": len(draft.layers), "experts": draft.config.n_routed_experts,
        "features": list(draft.taps), "block_size": draft.width, "mask_token": draft.mask_id,
        "expert_quantization": {"mode": "jangtq2", "bits": 3, "rotation": "hadamard32"},
        "feature_quantization": {"mode": "affine", "bits": 4, "group_size": 64, "sha256": digest(affine_path)},
        "calibration": "Diagonal Hessian code assignment and full pooled Hessian refit of FP16 scales.",
        "calibration_sha256": digest(args.destination.parent / "draft-routed-moments.json"),
        "shards": records, "stage_target_bytes": stage["full_upload_bytes"],
        "target_runtime": "Studio private MLX experimental loader",
        "build_seconds": time.monotonic() - start,
    }
    manifest = args.destination / "draft-manifest.json"
    save(manifest, metadata)
    total = sum(file.stat().st_size for file in args.destination.iterdir() if file.is_file())
    combined = total + stage["full_upload_bytes"]
    if not 92_000_000_000 <= combined <= 93_000_000_000:
        raise ValueError(f"Packed sidecar falls outside requested physical budget: {combined}")
    save(args.destination.parent / "jangh3-sidecar-build.json", {
        "draft_bytes": total, "combined_bytes": combined, "draft_manifest_sha256": digest(manifest),
        "peak_metal_bytes": mx.get_peak_memory(), "build_seconds": time.monotonic() - start,
    })
    print(f"Built {total:,} draft bytes, {combined:,} combined bytes.", flush=True)


if __name__ == "__main__":
    main()
