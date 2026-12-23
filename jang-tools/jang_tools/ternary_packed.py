"""Dense ternary storage for JANG affine 2-bit bundles ("ternary_packed_26b").

MLX's affine container spends a full 2-bit slot per ternary weight and stores a
scale AND a bias per group (2.25 bits/weight for Bonsai 2). The weights are
ternary {-s, 0, +s}: codes {0, 1, 2}, bias == -scale always. This storage keeps
the exact same codes and scales on disk at PTQ1_0 density and expands
losslessly to the native MLX 2-bit layout at load time:

    per 128-weight group: 26 bytes of trits (5 trits per byte, base 3,
    125 trits in 25 bytes + 3 trits in the 26th) + one float16 scale
    = 208 + 16 bits / 128 weights = 1.75 bits per weight

On disk:
    <module>.weight  uint8   [rows, groups * 26]
    <module>.scales  float16 [rows, groups]
    (no biases; the loader materializes biases = -scales)

At runtime (after expansion): exactly the uint32 2-bit packed codes, float16
scales and float16 biases the plain ternary bundle carries.
"""

from __future__ import annotations

import numpy as np

GROUP = 128
TRITS_PER_BYTE = 5
BYTES_PER_GROUP = 26  # 25 full bytes (125 trits) + 1 byte (3 trits)
STORAGE_NAME = "ternary_packed_26b"
STORAGE_BITS_PER_WEIGHT = BYTES_PER_GROUP * 8 / GROUP  # 1.625 (codes only)

_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)


def unpack_2bit_words_numpy(words: np.ndarray) -> np.ndarray:
    """uint32 [rows, width/16] 2-bit packed -> uint8 codes [rows, width]."""
    words = np.asarray(words, dtype=np.uint32)
    lanes = [((words >> np.uint32(2 * lane)) & np.uint32(3)).astype(np.uint8) for lane in range(16)]
    return np.stack(lanes, axis=-1).reshape(words.shape[0], -1)


def pack_2bit_words_numpy(codes: np.ndarray) -> np.ndarray:
    """uint8 codes [rows, width] -> uint32 [rows, width/16] 2-bit packed (MLX layout)."""
    codes = np.asarray(codes, dtype=np.uint32)
    rows, width = codes.shape
    if width % 16:
        raise ValueError(f"width {width} not divisible by 16")
    lanes = codes.reshape(rows, width // 16, 16)
    shifts = (np.uint32(2) * np.arange(16, dtype=np.uint32)).astype(np.uint32)
    return np.bitwise_or.reduce(lanes << shifts, axis=-1).astype(np.uint32)


def pack_trits_numpy(codes: np.ndarray) -> np.ndarray:
    """uint8 codes {0,1,2} [rows, width] -> uint8 [rows, groups*26]."""
    codes = np.asarray(codes, dtype=np.uint8)
    rows, width = codes.shape
    if width % GROUP:
        raise ValueError(f"width {width} not divisible by group {GROUP}")
    if codes.max(initial=0) > 2:
        raise ValueError("ternary codes must be in {0,1,2}")
    groups = width // GROUP
    g = codes.reshape(rows, groups, GROUP).astype(np.uint16)
    head = g[:, :, :125].reshape(rows, groups, 25, 5)
    head_bytes = (head * _POW3).sum(axis=-1).astype(np.uint8)  # <= 242
    tail = g[:, :, 125:]
    tail_byte = (tail * _POW3[:3]).sum(axis=-1).astype(np.uint8)  # <= 26
    out = np.concatenate([head_bytes, tail_byte[..., None]], axis=-1)
    return np.ascontiguousarray(out.reshape(rows, groups * BYTES_PER_GROUP))


def unpack_trits_numpy(packed: np.ndarray) -> np.ndarray:
    """uint8 [rows, groups*26] -> uint8 codes [rows, groups*128]."""
    packed = np.asarray(packed, dtype=np.uint8)
    rows, cols = packed.shape
    if cols % BYTES_PER_GROUP:
        raise ValueError(f"packed columns {cols} not divisible by {BYTES_PER_GROUP}")
    groups = cols // BYTES_PER_GROUP
    b = packed.reshape(rows, groups, BYTES_PER_GROUP).astype(np.uint16)
    head = b[:, :, :25, None] // _POW3 % 3  # [rows, groups, 25, 5]
    tail = b[:, :, 25, None] // _POW3[:3] % 3  # [rows, groups, 3]
    codes = np.concatenate([head.reshape(rows, groups, 125), tail], axis=-1)
    return codes.reshape(rows, groups * GROUP).astype(np.uint8)


def expand_ternary_packed_numpy(packed: np.ndarray, scales: np.ndarray):
    """Disk layout -> (uint32 2-bit words, float16 scales, float16 biases)."""
    codes = unpack_trits_numpy(packed)
    scales = np.asarray(scales, dtype=np.float16)
    return pack_2bit_words_numpy(codes), scales, (-scales).astype(np.float16)


def expand_ternary_packed_mlx(packed, scales):
    """MLX equivalent of :func:`expand_ternary_packed_numpy` (lazy, GPU)."""
    import mlx.core as mx

    rows, cols = packed.shape
    groups = cols // BYTES_PER_GROUP
    b = packed.astype(mx.uint32).reshape(rows, groups, BYTES_PER_GROUP)
    head = b[:, :, :25]
    tail = b[:, :, 25:26]
    head_trits = [mx.remainder(mx.floor_divide(head, 3**k), 3) for k in range(5)]
    head_codes = mx.stack(head_trits, axis=-1).reshape(rows, groups, 125)
    tail_trits = [mx.remainder(mx.floor_divide(tail, 3**k), 3) for k in range(3)]
    tail_codes = mx.stack(tail_trits, axis=-1).reshape(rows, groups, 3)
    codes = mx.concatenate([head_codes, tail_codes], axis=-1).reshape(rows, groups * GROUP // 16, 16)
    shifts = mx.array([2 * lane for lane in range(16)], dtype=mx.uint32)
    words = mx.sum(mx.left_shift(codes, shifts), axis=-1).astype(mx.uint32)
    scales = scales.astype(mx.float16)
    return words, scales, (-scales).astype(mx.float16)


def ternary_packed_modules(jang_config) -> frozenset[str]:
    """Module paths whose manifest entry declares this storage."""
    quantization = jang_config.get("quantization") if isinstance(jang_config, dict) else None
    manifest = (quantization or {}).get("tensor_quantization_manifest") if isinstance(quantization, dict) else None
    if not isinstance(manifest, dict):
        return frozenset()
    return frozenset(
        str(path)
        for path, spec in manifest.items()
        if isinstance(spec, dict) and spec.get("storage") == STORAGE_NAME
    )
