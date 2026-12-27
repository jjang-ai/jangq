"""Build the `jangtq_runtime.safetensors` sidecar for a JANGTQ artifact.

The Python loader (`load_jangtq.py`) computes signs and codebooks on
the fly from `(in_features, seed, bits)` — no sidecar needed.

The Swift runtime (`vMLXLMCommon/JANGTQKernels.swift::JANGTQRuntimeCache`)
expects a sidecar file colocated with the model. This script reads the
JANGTQ artifact, identifies every unique `(in_features, seed)` and
`(in_features, bits)` triple referenced by its `.tq_packed` weights,
and writes the sidecar in the format Swift expects:

    signs.{in_features}.{seed}    : float32 [in_features]
    codebook.{in_features}.{bits} : float32 [2^bits]

Usage:
    python3 -m jang_tools.build_jangtq_sidecar \\
        /path/to/Qwen3.6-35B-A3B-JANGTQ_2L

After this runs, `vmlxctl` Swift will detect `jangtq_runtime.safetensors`
in the model dir and `JANGTQRuntimeCache.shared.loadSidecar` will
populate the cache before first forward — no fatalError.

Why a sidecar (not on-the-fly compute) on Swift: the Hadamard signs +
Lloyd-Max codebook are fp32 arrays that depend purely on
(in_features, seed, bits). Computing them in Python is trivial; porting
the Lloyd-Max iteration to Swift would duplicate ~200 LOC of numerically
fragile code. Writing them to disk once at convert time is the
simpler contract.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

# Reuse the Python-side generators directly so signs + codebooks are
# bit-identical to what `load_jangtq.py` computes at runtime.
from jang_tools.turboquant.rotation import generate_random_signs
from jang_tools.turboquant.codebook import compute_codebook
from jang_tools.turboquant.linear import infer_tq_width


def _load_weight_map(model_dir: Path) -> dict[str, str] | None:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        return None
    with open(index_path) as fh:
        index = json.load(fh)
    return dict(index["weight_map"])


def _group_weight_map_by_shard(weight_map: dict[str, str]) -> dict[str, list[str]]:
    by_shard: dict[str, list[str]] = {}
    for key, fname in weight_map.items():
        by_shard.setdefault(fname, []).append(key)
    return by_shard


def _scan_tq_tensors(
    model_dir: Path,
    weight_map: dict[str, str] | None = None,
) -> list[tuple[str, list[int]]]:
    """Return list of (tensor_key, shape) for every .tq_packed weight."""
    out = []
    if weight_map is not None:
        # Group by shard for I/O efficiency.
        by_shard = _group_weight_map_by_shard(weight_map)
        for fname, keys in by_shard.items():
            with safe_open(str(model_dir / fname), framework="numpy") as f:
                for k in keys:
                    if k.endswith(".tq_packed"):
                        out.append((k, list(f.get_slice(k).get_shape())))
    else:
        # Single safetensors file fallback
        for sf in sorted(model_dir.glob("model-*.safetensors")):
            with safe_open(str(sf), framework="numpy") as f:
                for k in f.keys():
                    if k.endswith(".tq_packed"):
                        out.append((k, list(f.get_slice(k).get_shape())))
    return out


def _read_tq_bits(
    model_dir: Path,
    packed_key: str,
    weight_map: dict[str, str] | None = None,
    shard_cache: dict[str, dict[str, int]] | None = None,
) -> int:
    """Read the companion `.tq_bits` tensor and return its scalar value."""
    bits_key = packed_key[: -len(".tq_packed")] + ".tq_bits"
    if weight_map is not None:
        fname = weight_map.get(bits_key)
        if fname is None:
            return 0
        if shard_cache is not None and fname in shard_cache:
            return shard_cache[fname].get(bits_key, 0)
        with safe_open(str(model_dir / fname), framework="numpy") as f:
            arr = f.get_tensor(bits_key)
            return int(arr.flat[0])
    for sf in sorted(model_dir.glob("model-*.safetensors")):
        with safe_open(str(sf), framework="numpy") as f:
            if bits_key in f.keys():
                return int(f.get_tensor(bits_key).flat[0])
    return 0


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    model_dir = Path(sys.argv[1])
    if not model_dir.is_dir():
        sys.exit(f"FATAL: {model_dir} is not a directory")

    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    text = config.get("text_config") or config
    dimensions = [text.get(k) for k in ("hidden_size", "intermediate_size",
                                        "moe_intermediate_size", "shared_expert_intermediate_size")]
    jang_config_path = model_dir / "jang_config.json"
    if jang_config_path.exists():
        with open(jang_config_path) as fh:
            jang_cfg = json.load(fh)
    else:
        # convert_mxtq stores the same settings inside config.json.
        jang_cfg = config.get("jang")
        if not jang_cfg or jang_cfg.get("weight_format") != "mxtq":
            sys.exit(f"FATAL: missing {jang_config_path} — not a JANGTQ artifact?")
    widths = jang_cfg.get("tq_in_features", {})
    seed = int(jang_cfg.get("mxtq_seed", 42))
    print(f"  seed: {seed}")

    print("  Scanning for .tq_packed weights...")
    weight_map = _load_weight_map(model_dir)
    packed = _scan_tq_tensors(model_dir, weight_map)
    if not packed:
        sys.exit("FATAL: no .tq_packed tensors found in artifact")
    print(f"  Found {len(packed)} TQ-packed tensors")

    # Collect the unique (in_features, bits) pairs and (in_features, seed)
    # pairs that the runtime cache will be queried for.
    unique_in_bits: set[tuple[int, int]] = set()
    unique_in_seed: set[tuple[int, int]] = set()
    bits_by_shard: dict[str, dict[str, int]] = {}
    if weight_map is not None:
        for fname, keys in _group_weight_map_by_shard(weight_map).items():
            bit_keys = [k for k in keys if k.endswith(".tq_bits")]
            if not bit_keys:
                continue
            with safe_open(str(model_dir / fname), framework="numpy") as f:
                bits_by_shard[fname] = {
                    key: int(f.get_tensor(key).flat[0])
                    for key in bit_keys
                }

    for key, shape in packed:
        bits = _read_tq_bits(model_dir, key, weight_map, bits_by_shard)
        if bits == 0:
            print(f"  WARN: missing .tq_bits for {key}, skipping")
            continue
        in_feat = widths.get(key.removesuffix(".tq_packed"))
        if in_feat is None:
            # Prefer a declared dimension if it uniquely fits the final word.
            per_word = 32 // bits
            matches = {d for d in dimensions if isinstance(d, int)
                       and (shape[-1] - 1) * per_word < d <= shape[-1] * per_word}
            in_feat = matches.pop() if len(matches) == 1 else infer_tq_width(shape[-1], bits)
        unique_in_bits.add((in_feat, bits))
        unique_in_seed.add((in_feat, seed))

    print(f"  Unique (in_features, bits) pairs: {len(unique_in_bits)}")
    print(f"  Unique (in_features, seed) pairs: {len(unique_in_seed)}")
    for ib in sorted(unique_in_bits):
        print(f"    in_features={ib[0]}  bits={ib[1]}")

    sidecar: dict[str, np.ndarray] = {}

    print("  Generating signs...")
    for in_feat, s in sorted(unique_in_seed):
        signs = np.asarray(generate_random_signs(in_feat, seed=s), dtype=np.float32)
        if signs.shape != (in_feat,):
            # generate_random_signs may return a mlx array; ensure shape.
            signs = signs.reshape(in_feat)
        key = f"signs.{in_feat}.{s}"
        sidecar[key] = signs
        print(f"    {key}  shape={list(signs.shape)}")

    print("  Computing codebooks...")
    for in_feat, bits in sorted(unique_in_bits):
        cb = np.asarray(compute_codebook(in_feat, bits), dtype=np.float32)
        # Lloyd-Max codebook should be 2^bits entries.
        if cb.shape != (1 << bits,):
            cb = cb.reshape(1 << bits)
        key = f"codebook.{in_feat}.{bits}"
        sidecar[key] = cb
        print(f"    {key}  shape={list(cb.shape)}  range=[{cb.min():.4f}, {cb.max():.4f}]")

    out_path = model_dir / "jangtq_runtime.safetensors"
    save_file(sidecar, str(out_path))
    total_bytes = sum(v.nbytes for v in sidecar.values())
    print(f"\n  Wrote {out_path} ({len(sidecar)} tensors, {total_bytes / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
