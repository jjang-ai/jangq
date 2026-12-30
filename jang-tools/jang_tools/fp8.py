"""
JANG FP8 Support — Dequantize FP8 E4M3 and E5M2 weights to float32.
Created by Jinho Jang (eric@jangq.ai)

Handles FP8 prequantized models (MiniMax-M2.5, DeepSeek-V3) by reading
raw uint8 bytes and converting to float32 with block scales.
"""

import json
import struct
from pathlib import Path

import numpy as np


def fp8_e4m3_to_float32(x: np.ndarray) -> np.ndarray:
    """Convert FP8 E4M3 (uint8) to float32.

    E4M3 format: 1 sign, 4 exponent (bias=7), 3 mantissa.
    """
    x = x.astype(np.uint32)
    sign = (x >> 7) & 1
    exp = (x >> 3) & 0xF
    mant = x & 0x7

    result = np.zeros_like(x, dtype=np.float32)

    # Normal numbers: (-1)^sign * 2^(exp-7) * (1 + mant/8)
    normal = exp > 0
    result[normal] = (
        ((-1.0) ** sign[normal])
        * (2.0 ** (exp[normal].astype(np.float32) - 7))
        * (1.0 + mant[normal].astype(np.float32) / 8.0)
    )

    # Subnormal numbers: (-1)^sign * 2^(-6) * (mant/8)
    subnorm = (exp == 0) & (mant > 0)
    result[subnorm] = (
        ((-1.0) ** sign[subnorm])
        * (2.0 ** -6)
        * (mant[subnorm].astype(np.float32) / 8.0)
    )

    return result


def fp8_block_repeats(shape, grid, config):
    """A short edge block does not change the stride of the full blocks."""
    cfg = config or {}
    quant = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    block = quant.get("weight_block_size") if isinstance(quant, dict) else None
    if (isinstance(block, (list, tuple)) and len(block) == 2
            and all(isinstance(b, int) and b > 0 for b in block)
            and all((n + b - 1) // b == g for n, b, g in zip(shape, block, grid))):
        return tuple(min(n, b) for n, b in zip(shape, block))
    # Legacy checkpoints and other scale layouts may not declare a matching block.
    return tuple((n + g - 1) // g for n, g in zip(shape, grid))


def load_fp8_tensor(
    sf_path: Path | str,
    tensor_name: str,
    shape: list[int],
    scale_inv: np.ndarray | None = None,
    config: dict | None = None,
) -> np.ndarray:
    """Load an FP8 E4M3 or E5M2 tensor and dequantize to float32.

    Args:
        sf_path: path to safetensors file
        tensor_name: tensor name in safetensors
        shape: tensor shape
        scale_inv: block-wise inverse scale [ceil(rows/Bh), ceil(cols/Bw)].
                   If None, returns raw FP8→float32 without scaling.
        config: source model config, including the declared FP8 block size.

    Returns:
        float32 array of dequantized weights
    """
    with open(sf_path, "rb") as fh:
        header_size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_size))
        data_offset = 8 + header_size

        info = header[tensor_name]
        fh.seek(data_offset + info["data_offsets"][0])
        raw = np.frombuffer(
            fh.read(info["data_offsets"][1] - info["data_offsets"][0]),
            dtype=np.uint8,
        )

    fp8_vals = raw.reshape(shape)
    if info["dtype"] == "F8_E5M2":
        # E5M2 has the same sign and exponent as float16, with eight fewer fraction bits.
        result = (fp8_vals.astype(np.uint16) << 8).view(np.float16).astype(np.float32)
    else:
        result = fp8_e4m3_to_float32(fp8_vals)

    if scale_inv is not None:
        if scale_inv.ndim == 0 or (scale_inv.ndim == 1 and scale_inv.shape[0] == 1):
            # Per-tensor scalar scale (Mistral Small 4 format)
            result *= float(scale_inv.flat[0])
        elif scale_inv.ndim == 3:
            # Per-expert scale (128, 1, 1) for pre-stacked 3D expert tensors
            result *= scale_inv
        elif len(shape) == 2:
            # Block scaling: scale_inv is [ceil(rows/B), ceil(cols/B)], each covers BxB block
            bh, bw = fp8_block_repeats(shape, scale_inv.shape, config)
            scale_full = np.repeat(np.repeat(scale_inv, bh, axis=0), bw, axis=1)
            # Trim to actual shape (last block may be partial)
            scale_full = scale_full[:shape[0], :shape[1]]
            result *= scale_full

    return result


def is_fp8_model(sf_path: Path | str) -> bool:
    """Check if a safetensors file contains FP8 weights."""
    with open(sf_path, "rb") as fh:
        header_size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_size))

    for info in header.values():
        if isinstance(info, dict) and info.get("dtype") == "F8_E4M3":
            return True
    return False
