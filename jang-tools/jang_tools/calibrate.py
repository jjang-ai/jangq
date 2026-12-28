"""
JANG Calibration Engine — Compute importance scores from real model weights.
Created by Jinho Jang (eric@jangq.ai)

Runs calibration data through the full-precision model, collecting activation
statistics that determine which weights are most important. This is the
foundation that makes JANG's mixed-precision allocation work.

Supports multiple backends:
- safetensors: direct weight loading (no inference, activation-magnitude only)
- mlx: full forward pass with MLX (recommended for Apple Silicon)
- torch: full forward pass with PyTorch (fallback)
"""

import json
import math
import struct
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm
from safetensors.numpy import save_file

from .module_hooks import watch_module_calls


def _load_bf16_tensor(sf_path: Path, tensor_name: str, shape: tuple) -> np.ndarray:
    """
    Load a bfloat16 tensor from safetensors by reading raw bytes.

    bfloat16 is not supported by numpy. We read the raw uint16 values
    and convert to float32 by padding with 16 zero bits (bfloat16 is
    the upper 16 bits of a float32).
    """
    import safetensors

    # Read the raw file and parse header to find tensor offset
    with open(sf_path, "rb") as fh:
        header_size = struct.unpack("<Q", fh.read(8))[0]
        header_bytes = fh.read(header_size)
        header = json.loads(header_bytes)
        data_offset = 8 + header_size

        tensor_info = header[tensor_name]
        offsets = tensor_info["data_offsets"]
        start = data_offset + offsets[0]
        end = data_offset + offsets[1]

        fh.seek(start)
        raw_bytes = fh.read(end - start)

    # Convert bfloat16 -> float32
    raw_u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
    # bfloat16 = upper 16 bits of float32, pad with zeros
    raw_u32 = raw_u16.astype(np.uint32) << 16
    tensor = np.frombuffer(raw_u32.tobytes(), dtype=np.float32).reshape(shape)
    return tensor

from .format.spec import DEFAULT_BLOCK_SIZE, IMPORTANCE_SUFFIX, ACT_NORMS_SUFFIX
from .architectures import detect_architecture, get_layer_config, get_skip_tensors


def _weight_files(model_path: Path) -> list[Path]:
    # An old shard can contain a different inverse scale for the same weight.
    if (model_path / "model.safetensors.index.json").is_file():
        from .source_shards import source_shards
        return source_shards(model_path)
    return sorted(model_path.glob("*.safetensors"))


def _fp8_scale_files(weight_files):
    """A shard boundary can fall between a weight and its inverse scale."""
    from safetensors import safe_open

    owners = {}
    for path in weight_files:
        with safe_open(str(path), framework="numpy") as f:
            owners.update((k, path) for k in f.keys() if k.endswith("_scale_inv"))
    return owners


def _source_fp8_scales(folder):
    """Use the indexed scale owner, even if a second shard has a stale copy."""
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_text())["weight_map"]
        return {k: folder / file for k, file in weights.items() if k.endswith("_scale_inv")}
    return _fp8_scale_files(_weight_files(folder))


def _fp8_scale(owners, path, f, name):
    from safetensors import safe_open

    key = name + "_scale_inv"
    owner = owners.get(key)
    if owner is None:
        return None
    if owner != path:
        with safe_open(str(owner), framework="numpy") as shard:
            return _fp8_scale(owners, owner, shard, name)
    if f.get_slice(key).get_dtype() == "BF16":
        return _load_bf16_tensor(path, key, f.get_slice(key).get_shape())
    return f.get_tensor(key)


def matches_calibration_target(name: str, targets: str = "all") -> bool:
    """Filter module/tensor names by calibration scope (all/experts/up_down/down_only/up_only/attn_mlp/mlp)."""
    scope = (targets or "all").strip().lower()
    if scope in ("", "all"):
        return True
    nl = name.lower()
    is_expert = (".experts." in nl) or (".switch_mlp." in nl)
    is_down = any(tok in nl for tok in ("down_proj", ".w2", ".fc2"))
    is_up = any(tok in nl for tok in ("up_proj", "gate_proj", "gate_up_proj", ".w1", ".w3", ".fc1"))
    is_mlp = is_expert or is_down or is_up or (".mlp." in nl) or (".ffn." in nl) or (".feed_forward." in nl)
    is_attn = any(tok in nl for tok in ("self_attn", "linear_attn", ".attn.", "mixer.", "mla.", "indexer."))
    if scope == "experts":
        return is_expert
    if scope == "up_down":
        return is_up or is_down
    if scope == "down_only":
        return is_down
    if scope == "up_only":
        return is_up
    if scope == "mlp":
        return is_mlp
    if scope == "attn_mlp":
        return is_attn or is_mlp
    return True


def _save_module_hessians(
    hessians_dir: str | Path,
    hessians: dict[str, dict[str, Any]],
) -> tuple[Path, int]:
    """Write per-module ``<hessians_dir>/<mod>.safetensors`` with ``H_q`` + ``num_tokens`` for GPTQ."""
    out_dir = Path(hessians_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, entry in hessians.items():
        count = int(entry.get("count", 0))
        h_mat = entry.get("H_q")
        if count <= 0 or h_mat is None:
            continue
        safe_name = name.replace("/", "_")
        save_file(
            {
                "H_q": np.asarray(h_mat, dtype=np.float32),
                "num_tokens": np.array([count], dtype=np.int64),
            },
            str(out_dir / f"{safe_name}.safetensors"),
        )
        written += 1
    return out_dir, written


def calibrate_from_weights(
    model_path: str | Path,
    block_size: int = DEFAULT_BLOCK_SIZE,
    output_path: Optional[str | Path] = None,
    targets: str = "all",
) -> dict[str, np.ndarray]:
    """
    Weight-only calibration (no forward pass needed).

    Computes importance scores based on weight magnitude statistics per block.
    This is fast but less accurate than activation-aware calibration.
    Good enough for initial testing and models where forward pass is expensive.

    Importance heuristic:
        score(block) = weight_variance(block) * weight_range(block)

    Blocks with high variance AND high range contain the most information
    and need more bits to represent accurately.

    Args:
        model_path: path to HuggingFace model directory
        block_size: weights per quantization block
        output_path: where to save imatrix (default: model_path/jang_imatrix.safetensors)

    Returns:
        dict of tensor_name.importance -> scores array
    """
    model_path = Path(model_path)
    arch_config = detect_architecture(model_path)
    source_config = json.loads((model_path / "config.json").read_text())
    skip_patterns = get_skip_tensors(arch_config)

    # Load weight tensors from safetensors
    weight_files = _weight_files(model_path)
    if not weight_files:
        raise FileNotFoundError(f"No safetensors files in {model_path}")

    from safetensors import safe_open

    importance_data = {}
    total_blocks = 0
    total_weights = 0

    print(f"  Calibrating from weights: {model_path.name}")
    print(f"  Architecture: {arch_config.arch_type.value} ({arch_config.attention_type.value})")
    print(f"  Block size: {block_size}")
    print()

    scale_files = _fp8_scale_files(weight_files)
    for sf_path in tqdm(weight_files, desc="  Loading weights"):
        with safe_open(str(sf_path), framework="numpy") as f:
            for tensor_name in f.keys():
                # Skip non-weight tensors
                if any(skip in tensor_name for skip in skip_patterns):
                    continue
                if not matches_calibration_target(tensor_name, targets):
                    continue

                # Skip bias, norm weights (tiny tensors)
                if tensor_name.endswith(".bias"):
                    continue
                if "layernorm" in tensor_name.lower() or "rmsnorm" in tensor_name.lower():
                    continue
                # Skip FP8 scale companion tensors (MiniMax, DeepSeek FP8 models)
                if "weight_scale_inv" in tensor_name or "_scale_inv" in tensor_name:
                    continue

                # Get tensor shape without loading
                shape = f.get_slice(tensor_name).get_shape()

                # Skip 1D tensors (norms, biases caught above)
                if len(shape) < 2:
                    continue

                # Skip tiny non-2D tensors that aren't worth quantizing
                # (conv1d [C,1,4], patch_embed [out,3,2,16,16])
                if len(shape) > 2 and math.prod(shape) < 100_000:
                    continue

                # Load tensor — handle bfloat16 and FP8 by reading raw bytes
                try:
                    tensor = f.get_tensor(tensor_name)
                except (TypeError, AttributeError):
                    # Check if FP8 (float8_e4m3fn not supported by numpy)
                    from .fp8 import load_fp8_tensor
                    scale_inv = _fp8_scale(scale_files, sf_path, f, tensor_name)
                    try:
                        tensor = load_fp8_tensor(sf_path, tensor_name, shape, scale_inv, source_config)
                    except Exception:
                        # bfloat16 fallback
                        tensor = _load_bf16_tensor(sf_path, tensor_name, shape)

                # For 3D+ tensors (fused MoE experts), reshape to 2D first
                # so block boundaries align with rows, not across experts
                if tensor.ndim >= 3:
                    tensor = tensor.reshape(-1, tensor.shape[-1])

                # Compute per-block importance scores
                flat = tensor.reshape(-1).astype(np.float32)
                n_weights_tensor = len(flat)
                n_blocks = (n_weights_tensor + block_size - 1) // block_size

                # Pad to multiple of block_size
                pad = n_blocks * block_size - n_weights_tensor
                if pad > 0:
                    flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])

                blocks = flat.reshape(n_blocks, block_size)

                # Weight-based importance metrics
                block_variance = np.var(blocks, axis=1)   # information content
                block_range = np.ptp(blocks, axis=1)       # dynamic range
                block_magnitude = np.mean(np.abs(blocks), axis=1)  # overall scale

                # Combined score: variance * range * magnitude
                # This captures blocks that are both high-information and high-magnitude
                raw_score = block_variance * block_range * block_magnitude

                # Normalize raw scores to [0, 1] within this tensor,
                # then scale by architecture importance weight so cross-tensor
                # priority is preserved in the greedy allocator
                layer_config = get_layer_config(arch_config, tensor_name)
                max_raw = raw_score.max()
                if max_raw > 0:
                    importance = (raw_score / max_raw) * layer_config.importance_weight
                else:
                    importance = raw_score

                # Store base name (without .weight suffix if present)
                base_name = tensor_name
                if base_name.endswith(".weight"):
                    base_name = base_name[:-7]

                importance_data[f"{base_name}{IMPORTANCE_SUFFIX}"] = importance.astype(np.float32)

                total_blocks += n_blocks
                total_weights += n_weights_tensor

    print(f"\n  Calibrated {len(importance_data)} tensors")
    print(f"  Total blocks: {total_blocks:,}")
    print(f"  Total weights: {total_weights:,}")

    # Save
    if output_path is None:
        output_path = model_path / "jang_imatrix.safetensors"
    output_path = Path(output_path)
    save_file(importance_data, str(output_path))
    print(f"  Saved importance matrix: {output_path}")

    return importance_data


def load_calibration_corpus(
    corpus_path: Optional[str | Path] = None,
    *,
    max_samples: int = 32,
) -> list[str]:
    """Load calibration texts from a `.jsonl`, `.json`, or `.txt` file, or return the default multi-domain corpus."""
    if corpus_path is None:
        base = _default_calibration_texts()
        if max_samples <= len(base):
            return base[:max_samples]
        out = list(base)
        while len(out) < max_samples:
            out.append(base[len(out) % len(base)])
        return out[:max_samples]

    p = Path(corpus_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Calibration corpus file not found: {p}")
    raw = p.read_text(encoding="utf-8")
    texts: list[str] = []
    if p.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                texts.append(obj)
            elif isinstance(obj, dict):
                val = obj.get("text") or obj.get("prompt") or obj.get("content")
                if isinstance(val, str) and val.strip():
                    texts.append(val)
    elif p.suffix.lower() == ".json":
        obj = json.loads(raw)
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, str) and item.strip():
                    texts.append(item)
                elif isinstance(item, dict):
                    val = item.get("text") or item.get("prompt") or item.get("content")
                    if isinstance(val, str) and val.strip():
                        texts.append(val)
    else:
        chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
        texts = chunks if len(chunks) > 1 else [ln.strip() for ln in raw.splitlines() if ln.strip()]

    if not texts:
        raise ValueError(f"No calibration texts found in {p}")
    return texts[:max_samples]


def _save_smoothquant_stats(
    stats_out_path: str | Path,
    activation_stats: dict[str, dict[str, Any]],
) -> Path:
    """Save per-channel ``{module}.mean_sq`` and ``{module}.absmax`` for ``--smoothquant-stats``."""
    out_tensors: dict[str, np.ndarray] = {}
    for name, st in activation_stats.items():
        count = max(int(st.get("count", 0)), 1)
        sum_sq = np.asarray(st["sum_sq"], dtype=np.float64)
        mean_sq = (sum_sq / float(count)).astype(np.float32)
        out_tensors[f"{name}.mean_sq"] = mean_sq
        if "absmax" in st and st["absmax"] is not None:
            out_tensors[f"{name}.absmax"] = np.asarray(st["absmax"], dtype=np.float32)
        else:
            out_tensors[f"{name}.absmax"] = np.sqrt(np.maximum(mean_sq, 0.0)).astype(np.float32)
    dest = Path(stats_out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(dest))
    return dest


def calibrate_with_activations(
    model_path: str | Path,
    calibration_data: Optional[list[str]] = None,
    n_samples: int = 32,
    seq_len: int = 512,
    block_size: int = DEFAULT_BLOCK_SIZE,
    output_path: Optional[str | Path] = None,
    backend: str = "auto",
    stats_output_path: Optional[str | Path] = None,
    hessians_output_dir: Optional[str | Path] = None,
    targets: str = "all",
    corpus_path: Optional[str | Path] = None,
) -> dict[str, np.ndarray]:
    """
    Activation-aware calibration (runs forward passes to collect real activations).

    Collects per-channel activation RMS (`mean_sq`) and peak magnitude (`absmax`)
    across targeted linear/MoE projections, and optionally full ``X^T X`` Hessians
    for GPTQ (Affine + 2-Pass JANGH + Hessian-Weighted JANGT), producing:
      - ``imatrix.safetensors``: ``{name}.importance`` + ``{name}.act_norms`` (for JANG / AWQ)
      - optional ``stats.safetensors``: ``{name}.mean_sq`` + ``{name}.absmax`` (for SmoothQuant / Mac INT8 NAX)
      - optional ``<hessians_output_dir>/<mod>.safetensors``: ``H_q`` + ``num_tokens`` (for GPTQ)
    """
    if calibration_data is None:
        calibration_data = load_calibration_corpus(corpus_path, max_samples=n_samples)
    else:
        calibration_data = list(calibration_data)[:n_samples]

    chosen = (backend or "auto").strip().lower()
    if chosen == "auto":
        try:
            import mlx.core as _mx  # noqa: F401
            import mlx_lm as _mlx_lm  # noqa: F401
            chosen = "mlx"
        except ImportError:
            chosen = "torch"

    if chosen == "mlx":
        return _calibrate_mlx(
            model_path,
            calibration_data,
            n_samples,
            seq_len,
            block_size,
            output_path,
            stats_output_path=stats_output_path,
            hessians_output_dir=hessians_output_dir,
            targets=targets,
        )
    if chosen == "torch":
        return _calibrate_torch(
            model_path,
            calibration_data,
            n_samples,
            seq_len,
            block_size,
            output_path,
            stats_output_path=stats_output_path,
            hessians_output_dir=hessians_output_dir,
            targets=targets,
        )
    raise ValueError(f"Unknown backend: {backend!r}. Use 'auto', 'mlx', or 'torch'.")


def _calibrate_mlx(
    model_path: str | Path,
    calibration_data: list[str],
    n_samples: int,
    seq_len: int,
    block_size: int,
    output_path: Optional[str | Path],
    *,
    stats_output_path: Optional[str | Path] = None,
    hessians_output_dir: Optional[str | Path] = None,
    targets: str = "all",
) -> dict[str, np.ndarray]:
    """Apple Silicon MLX GPU forward-pass activation calibration (emits imatrix + SmoothQuant stats)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load as mlx_load

    _mx_eval = getattr(mx, "eval")
    model_path = Path(model_path)
    arch_config = detect_architecture(model_path)

    print(f"  MLX activation calibration: {model_path.name}")
    print(f"  Architecture: {arch_config.arch_type.value}")
    print(f"  Samples: {len(calibration_data)}, seq_len: {seq_len}")

    model, tokenizer = mlx_load(str(model_path))

    activation_stats: dict[str, dict[str, Any]] = {}
    hessian_accum: dict[str, dict[str, Any]] = {}
    capture_hessians = hessians_output_dir is not None

    def _capture_inputs(mod_name: str) -> Callable[..., None]:
        def capture(x, *args, **kwargs):
            try:
                xf = x.reshape(-1, x.shape[-1]).astype(mx.float32)
                n_tok = int(xf.shape[0])
                if n_tok > 0:
                    sum_sq = mx.sum(xf * xf, axis=0)
                    amax = mx.max(mx.abs(xf), axis=0)
                    prev = activation_stats.get(mod_name)
                    if prev is None:
                        activation_stats[mod_name] = {
                            "sum_sq_mx": sum_sq,
                            "absmax_mx": amax,
                            "sum_sq": None,
                            "absmax": None,
                            "count": n_tok,
                        }
                    else:
                        prev["sum_sq_mx"] = sum_sq if prev["sum_sq_mx"] is None else (prev["sum_sq_mx"] + sum_sq)
                        prev["absmax_mx"] = amax if prev["absmax_mx"] is None else mx.maximum(prev["absmax_mx"], amax)
                        prev["count"] += n_tok
                    if capture_hessians and int(xf.shape[-1]) <= 16384:
                        h_part = mx.matmul(xf.T, xf)
                        h_prev = hessian_accum.get(mod_name)
                        if h_prev is None:
                            hessian_accum[mod_name] = {"H_mx": h_part, "H_q": None, "count": n_tok}
                        else:
                            h_prev["H_mx"] = h_part if h_prev["H_mx"] is None else (h_prev["H_mx"] + h_part)
                            h_prev["count"] += n_tok
            except (RuntimeError, ValueError, TypeError) as exc:
                import sys
                print(f"  [calibrate] hook warning on {mod_name}: {exc}", file=sys.stderr)

        return capture

    hooked_modules: list[tuple[str, Any]] = []
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if (isinstance(mod, (nn.Linear, nn.QuantizedLinear)) or "SwitchLinear" in cls_name) and matches_calibration_target(name, targets):
            hooked_modules.append((name, mod))

    print(f"  Hooked {len(hooked_modules)} linear/MoE modules (targets={targets}, hessians={capture_hessians})")
    remove_hooks = watch_module_calls((mod, _capture_inputs(name)) for name, mod in hooked_modules)
    try:
        for text in tqdm(calibration_data[:n_samples], desc="  Calibrating (MLX)"):
            toks = tokenizer.encode(text)
            if not toks:
                continue
            toks = toks[:seq_len]
            out = model(mx.array([toks]))
            _mx_eval(out)
            to_eval = []
            for st in activation_stats.values():
                if st["sum_sq_mx"] is not None:
                    to_eval.append(st["sum_sq_mx"])
                if st["absmax_mx"] is not None:
                    to_eval.append(st["absmax_mx"])
            for hv in hessian_accum.values():
                if hv["H_mx"] is not None:
                    to_eval.append(hv["H_mx"])
            if to_eval:
                _mx_eval(*to_eval)
                for st in activation_stats.values():
                    if st["sum_sq_mx"] is not None:
                        sq_np = np.asarray(st["sum_sq_mx"], dtype=np.float64)
                        st["sum_sq"] = sq_np if st["sum_sq"] is None else (st["sum_sq"] + sq_np)
                        st["sum_sq_mx"] = None
                    if st["absmax_mx"] is not None:
                        am_np = np.asarray(st["absmax_mx"], dtype=np.float32)
                        st["absmax"] = am_np if st["absmax"] is None else np.maximum(st["absmax"], am_np)
                        st["absmax_mx"] = None
                for hv in hessian_accum.values():
                    if hv["H_mx"] is not None:
                        h_np = np.asarray(hv["H_mx"], dtype=np.float64)
                        hv["H_q"] = h_np if hv["H_q"] is None else (hv["H_q"] + h_np)
                        hv["H_mx"] = None
            mx.clear_cache()
    finally:
        remove_hooks()

    clean_stats = {
        k: {"sum_sq": v["sum_sq"], "absmax": v["absmax"], "count": v["count"]}
        for k, v in activation_stats.items()
        if v.get("sum_sq") is not None and v.get("count", 0) > 0
    }

    if stats_output_path is not None and clean_stats:
        saved_stats = _save_smoothquant_stats(stats_output_path, clean_stats)
        print(f"  Saved SmoothQuant stats ({len(clean_stats)} modules): {saved_stats}")
    if hessians_output_dir is not None and hessian_accum:
        h_dir, h_cnt = _save_module_hessians(hessians_output_dir, hessian_accum)
        print(f"  Saved GPTQ Hessians ({h_cnt} modules): {h_dir}")

    importance_data: dict[str, np.ndarray] = {}
    skip_patterns = get_skip_tensors(arch_config)
    for name, mod in hooked_modules:
        if any(skip in name for skip in skip_patterns):
            continue
        if isinstance(mod, nn.QuantizedLinear) or "Quantized" in type(mod).__name__:
            if name in clean_stats:
                st = clean_stats[name]
                act_norms = np.sqrt(st["sum_sq"] / max(st["count"], 1)).astype(np.float32)
                importance_data[f"{name}{ACT_NORMS_SUFFIX}"] = act_norms
            continue
        w = getattr(mod, "weight", None)
        if w is None or getattr(w, "ndim", 0) < 2:
            continue
        weight = np.asarray(w.astype(mx.float32))
        if weight.ndim >= 3:
            weight = weight.reshape(-1, weight.shape[-1])
        flat = weight.reshape(-1)
        n_weights = len(flat)
        n_blocks = (n_weights + block_size - 1) // block_size
        pad = n_blocks * block_size - n_weights
        if pad > 0:
            flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
        blocks = flat.reshape(n_blocks, block_size)
        block_magnitude = np.mean(np.abs(blocks), axis=1)

        if name in clean_stats:
            st = clean_stats[name]
            act_norms = np.sqrt(st["sum_sq"] / max(st["count"], 1)).astype(np.float32)
            in_features = weight.shape[1]
            n_blocks_per_row = (in_features + block_size - 1) // block_size
            padded_act = np.zeros(n_blocks_per_row * block_size, dtype=np.float32)
            padded_act[: min(in_features, len(act_norms))] = act_norms[:in_features]
            row_block_act = np.mean(padded_act.reshape(n_blocks_per_row, block_size), axis=1)
            block_act_importance = np.tile(row_block_act, (n_blocks + n_blocks_per_row - 1) // n_blocks_per_row)[:n_blocks]
            importance = block_act_importance * block_magnitude
            importance_data[f"{name}{ACT_NORMS_SUFFIX}"] = act_norms
        else:
            importance = np.var(blocks, axis=1) * block_magnitude

        layer_config = get_layer_config(arch_config, name)
        importance = importance * layer_config.importance_weight
        max_imp = float(importance.max()) if importance.size else 0.0
        if max_imp > 0:
            importance = importance / max_imp
        importance_data[f"{name}{IMPORTANCE_SUFFIX}"] = importance.astype(np.float32)

    if output_path is None:
        output_path = model_path / "jang_imatrix.safetensors"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(importance_data, str(output_path))
    print(f"\n  Saved importance matrix: {output_path}")
    print(f"  Tensors calibrated: {len([k for k in importance_data if k.endswith(IMPORTANCE_SUFFIX)])}")
    return importance_data


def _calibrate_torch(
    model_path: str | Path,
    calibration_data: Optional[list[str]],
    n_samples: int,
    seq_len: int,
    block_size: int,
    output_path: Optional[str | Path],
    *,
    stats_output_path: Optional[str | Path] = None,
    hessians_output_dir: Optional[str | Path] = None,
    targets: str = "all",
) -> dict[str, np.ndarray]:
    """PyTorch-based calibration with activation hooks (auto MPS/CUDA/CPU + SmoothQuant stats)."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError(
            "Torch calibration requires torch and transformers. "
            "Install with: pip install torch transformers"
        )

    model_path = Path(model_path)
    arch_config = detect_architecture(model_path)

    if torch.cuda.is_available():
        device = "cuda"
        load_dtype = torch.bfloat16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        load_dtype = torch.float16
    else:
        device = "cpu"
        load_dtype = torch.float16

    print(f"  Torch calibration ({device}): {model_path.name}")
    print(f"  Architecture: {arch_config.arch_type.value}")
    print(f"  Samples: {n_samples}, seq_len: {seq_len}")

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=load_dtype,
        device_map=device if device != "mps" else None,
    )
    if device == "mps":
        model = model.to("mps")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model.eval()

    if calibration_data is None:
        calibration_data = _default_calibration_texts()
    calibration_data = calibration_data[:n_samples]

    activation_stats: dict[str, dict[str, Any]] = {}
    hessian_accum: dict[str, dict[str, Any]] = {}
    capture_hessians = hessians_output_dir is not None

    def make_hook(name):
        def hook(module, input_tensors, output):
            x = input_tensors[0].detach().float()
            reduce_dims = tuple(range(x.ndim - 1))
            sq_np = (x * x).sum(dim=reduce_dims).cpu().numpy().astype(np.float64)
            amax_np = x.abs().amax(dim=reduce_dims).cpu().numpy().astype(np.float32)

            if name not in activation_stats:
                activation_stats[name] = {
                    "sum_sq": sq_np,
                    "absmax": amax_np,
                    "count": 0,
                }
            else:
                activation_stats[name]["sum_sq"] += sq_np
                activation_stats[name]["absmax"] = np.maximum(activation_stats[name]["absmax"], amax_np)
            n_tok = int(x.numel() // max(int(x.shape[-1]), 1))
            activation_stats[name]["count"] += n_tok
            if capture_hessians and int(x.shape[-1]) <= 16384 and n_tok > 0:
                x2 = x.reshape(-1, x.shape[-1])
                h_part = (x2.T @ x2).cpu().numpy().astype(np.float64)
                if name not in hessian_accum:
                    hessian_accum[name] = {"H_q": h_part, "count": n_tok}
                else:
                    hessian_accum[name]["H_q"] += h_part
                    hessian_accum[name]["count"] += n_tok
        return hook

    hook_handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and matches_calibration_target(name, targets):
            h = module.register_forward_hook(make_hook(name))
            hook_handles.append(h)

    print(f"  Running calibration forward passes ({len(hook_handles)} modules, targets={targets}, hessians={capture_hessians})...")
    for text in tqdm(calibration_data, desc="  Calibrating"):
        tokens = tokenizer(
            text,
            return_tensors="pt",
            max_length=seq_len,
            truncation=True,
        )
        if device != "cpu":
            tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.no_grad():
            model(**tokens)

    for h in hook_handles:
        h.remove()

    if stats_output_path is not None and activation_stats:
        saved_stats = _save_smoothquant_stats(stats_output_path, activation_stats)
        print(f"  Saved SmoothQuant stats ({len(activation_stats)} modules): {saved_stats}")
    if hessians_output_dir is not None and hessian_accum:
        h_dir, h_cnt = _save_module_hessians(hessians_output_dir, hessian_accum)
        print(f"  Saved GPTQ Hessians ({h_cnt} modules): {h_dir}")

    # Compute importance scores
    importance_data = {}
    skip_patterns = get_skip_tensors(arch_config)

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(skip in name for skip in skip_patterns):
            continue

        weight = module.weight.detach().float().cpu().numpy()
        if weight.ndim < 2:
            continue

        flat = weight.reshape(-1)
        n_weights = len(flat)
        n_blocks = (n_weights + block_size - 1) // block_size

        pad = n_blocks * block_size - n_weights
        if pad > 0:
            flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])

        blocks = flat.reshape(n_blocks, block_size)

        # Weight magnitude per block
        block_magnitude = np.mean(np.abs(blocks), axis=1)

        # Activation magnitude (if available)
        if name in activation_stats:
            stats = activation_stats[name]
            act_norms = np.sqrt(stats["sum_sq"] / max(stats["count"], 1))

            # AWQ-style importance: activation_norm * weight_magnitude per block
            in_features = weight.shape[1]
            n_blocks_per_row = (in_features + block_size - 1) // block_size

            # Map activation norms to blocks
            block_act_importance = np.zeros(n_blocks, dtype=np.float32)
            for b in range(n_blocks):
                col_start = (b % n_blocks_per_row) * block_size
                col_end = min(col_start + block_size, in_features)
                if col_start < len(act_norms):
                    block_act_importance[b] = float(np.mean(act_norms[col_start:col_end]))

            importance = block_act_importance * block_magnitude
        else:
            # Fall back to weight-only
            block_variance = np.var(blocks, axis=1)
            importance = block_variance * block_magnitude

        # Apply architecture weight
        layer_config = get_layer_config(arch_config, name)
        importance *= layer_config.importance_weight

        # Normalize
        max_imp = importance.max()
        if max_imp > 0:
            importance = importance / max_imp

        base_name = name
        importance_data[f"{base_name}{IMPORTANCE_SUFFIX}"] = importance.astype(np.float32)

        if name in activation_stats:
            stats = activation_stats[name]
            act_norms = np.sqrt(stats["sum_sq"] / max(stats["count"], 1))
            importance_data[f"{base_name}{ACT_NORMS_SUFFIX}"] = act_norms.astype(np.float32)

    # Save
    if output_path is None:
        output_path = model_path / "jang_imatrix.safetensors"
    output_path = Path(output_path)
    save_file(importance_data, str(output_path))
    print(f"\n  Saved importance matrix: {output_path}")
    print(f"  Tensors calibrated: {len([k for k in importance_data if k.endswith(IMPORTANCE_SUFFIX)])}")

    return importance_data


def _default_calibration_texts() -> list[str]:
    """Balanced 32-prompt multi-domain calibration corpus (prose, code, math, tools, multilingual)."""
    return [
        # General prose & systems
        "The transformer architecture revolutionized natural language processing by introducing self-attention mechanisms that can capture long-range dependencies in text.",
        "Machine learning models are trained on large datasets to learn patterns and make predictions. The quality of the training data directly affects model performance.",
        "Apple Silicon unified memory lets CPU and GPU read the same physical pages without PCIe transfers, making low-bit quantization bandwidth-bound during autoregressive decode.",
        "In distributed consensus protocols such as Raft and Paxos, safety guarantees that no two nodes commit different values at the same log index even under network partitions.",
        "The Industrial Revolution began in Britain in the late 18th century, transforming agrarian societies into industrial ones through mechanization and factory production.",
        "Photosynthesis converts carbon dioxide and water into glucose and oxygen using light energy. The overall equation is 6CO2 + 6H2O + light -> C6H12O6 + 6O2.",
        "The first law of thermodynamics states that energy cannot be created or destroyed, only transformed from one form to another.",
        "Kubernetes pods are the smallest deployable units in the container orchestration platform, sharing network namespace and mounted storage volumes.",
        # Code (Python, TypeScript, Rust, SQL, C/Metal)
        "def fibonacci(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nprint([fibonacci(i) for i in range(12)])",
        "import numpy as np\n\ndef softmax(x: np.ndarray) -> np.ndarray:\n    shifted = x - np.max(x, axis=-1, keepdims=True)\n    ex = np.exp(shifted)\n    return ex / np.sum(ex, axis=-1, keepdims=True)",
        "export async function retryWithBackoff<T>(fn: () => Promise<T>, retries = 3): Promise<T> {\n  for (let i = 0; i < retries; i++) {\n    try { return await fn(); } catch (err) { if (i === retries - 1) throw err; }\n  }\n  throw new Error('unreachable');\n}",
        "fn binary_search(nums: &[i32], target: i32) -> Option<usize> {\n    let (mut lo, mut hi) = (0usize, nums.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        match nums[mid].cmp(&target) {\n            std::cmp::Ordering::Equal => return Some(mid),\n            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n        }\n    }\n    None\n}",
        "SELECT u.org_id, COUNT(DISTINCT o.id) AS orders, SUM(o.amount_cents) / 100.0 AS revenue FROM users u JOIN orders o ON o.user_id = u.id WHERE o.created_at >= '2026-01-01' GROUP BY u.org_id HAVING COUNT(DISTINCT o.id) > 5 ORDER BY revenue DESC;",
        "kernel void rms_norm(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device bfloat* out [[buffer(2)]], constant uint& D [[buffer(3)]], uint tid [[thread_position_in_grid]]) { /* fused vector norm */ }",
        # Math & step-by-step reasoning
        "Let's solve this step by step. If a train travels at 60 mph for 2 hours, then at 80 mph for 1.5 hours, the total distance is 60*2 + 80*1.5 = 120 + 120 = 240 miles.",
        "To prove that sqrt(2) is irrational, assume sqrt(2) = p/q in lowest terms. Then 2q^2 = p^2 so p is even; writing p = 2k gives q^2 = 2k^2 so q is also even, contradicting gcd(p, q) = 1.",
        "The partial derivative of f(x, y) = x^2 + 3xy + y^2 with respect to x is 2x + 3y. Its Hessian matrix is [[2, 3], [3, 2]], which has eigenvalues 5 and -1.",
        "By Bayes' theorem, P(A|B) = P(B|A)P(A) / P(B). With base rate 0.01, sensitivity 0.99, and false-positive rate 0.05, the posterior probability is approximately 0.1667.",
        "Given an invertible matrix H and weight row w, the optimal quantized update minimizes (w - q)^T H (w - q) subject to q lying on the discrete codebook lattice.",
        "Let f(x) = exp(x^2). By the chain rule, f'(x) = 2x * exp(x^2) and f''(x) = (2 + 4x^2) * exp(x^2) > 0 everywhere, so f is strictly convex with unique global minimum at x = 0.",
        # Tool calling & structured JSON/XML
        "User: Read package.json and check the test script.\nAssistant: <tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"package.json\", \"offset\": 1, \"limit\": 80}}</tool_call>",
        "User: Search for fast_load_safetensors across the engine.\nAssistant: <tool_call><function=search_files><parameter=pattern>fast_load_safetensors</parameter><parameter=path>vmlx_engine</parameter></function></tool_call>",
        "{\"schema_version\": 2, \"status\": \"ok\", \"metrics\": {\"ttft_ms\": 412.5, \"decode_tps\": 98.4, \"rss_gib\": 22.6, \"cache_hit_ratio\": 0.94}}",
        "User: Explain quantum computing in simple terms.\nAssistant: Quantum computers manipulate qubits that can exist in superpositions and entangled states, letting interference amplify correct answers for specific structured problems.",
        # Multilingual (ZH, KO, JA, ES, FR, DE, RU)
        "在人工智能领域，混合精度量化能够显著降低大语言模型的显存占用，同时在注意力层与词嵌入层保持高精度以维持推理质量。",
        "한국어는 한글 문자를 사용하는 언어입니다. 세종대왕이 1443년에 창제했으며 과학적인 음소문자 체계를 갖추고 있습니다.",
        "量子化モデルをApple Silicon上で高速に推論するには、メモリ帯域の最適化とKVキャッシュの効率的なSSD退避が不可欠です。",
        "La cuantización de precisión mixta permite ejecutar modelos de gran escala en equipos locales manteniendo una alta fidelidad en código y razonamiento.",
        "Bonjour, je voudrais réserver une table pour deux personnes à 20 heures ce soir. Avez-vous des disponibilités pour le menu dégustation ?",
        "Die Speicherbandbreite bestimmt maßgeblich die Dekodiergeschwindigkeit großer Sprachmodelle auf modernen Unified-Memory-Systemen.",
        "Квантование со смешанной точностью сохраняет высокую точность критических слоёв внимания при сильном сжатии весов экспертов.",
        "When designing low-latency agentic loops, separating persistent KV checkpoints on NVMe via F_NOCACHE keeps resident GPU memory strictly flat across long multi-turn sessions.",
    ]
