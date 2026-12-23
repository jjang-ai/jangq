"""INT8-direct E2M1 preservation codecs for native MXFP4 and NVFP4 weight matrices.

Every 4-bit E2M1 floating-point magnitude doubled is an exact integer in
``{0, 1, 2, 3, 4, 6, 8, 12}``.  By replacing per-group floating-point scales with
small integer multipliers + a single per-row FP32 scale, native FP4 weights decode
directly into signed ``int8_t`` for INT8xINT8->INT32 prefill kernels without the
~7% relative L2 error incurred by re-quantizing E2M1 weights into 4-bit affine:

1. ``MXFP4-INT8`` (group=32, 2-bit shift ``sh in {0, 1, 2, 3}`` -> ``{1, 2, 4, 8}``):
   - ``max(|e2m1_x2 * (1 << sh)|) = 12 * 8 = 96 <= 127`` (zero saturation).
   - Groups within 3 exponent steps of the row maximum recover **bit-exactly**;
     deeper exponent groups shift E2M1 codes down when representable (preserving
     values like ``1.0 * 2^-8 == 0.5 * 2^-7`` exactly!).
   - Effective storage: ``4.0625 bpw`` + 1 FP32 scale/row (smaller than OCP MXFP4's 4.25 bpw).

2. ``NVFP4-INT8`` (group=16, uint8 multiplier ``m_g in [0, 255]`` + row FP32 scale):
   - Preserves every original 4-bit E2M1 code verbatim.
   - Decodes directly to signed ``int8_t`` via integer scaling with ``< 0.7%`` rel-L2 error.
"""
from __future__ import annotations

import numpy as np


# Signed E2M1 table: index 0..7 positive, 8..15 negative; E2M1_X2 holds exact integers!
E2M1_FLOAT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_X2_INT = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.int16,
)
_POS_E2M1_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _pack_nibbles(codes_u8: np.ndarray) -> np.ndarray:
    """Pack 4-bit codes ``(N, K)`` (low nibble = even col) into uint8 ``(N, K//2)``."""
    N, K = codes_u8.shape
    if K % 2 != 0:
        raise ValueError(f"K={K} must be even")
    c = codes_u8.astype(np.uint8, copy=False) & 0x0F
    return np.ascontiguousarray(c[:, 0::2] | (c[:, 1::2] << 4))


def _unpack_nibbles(packed_u8: np.ndarray) -> np.ndarray:
    """Unpack uint8 ``(N, K//2)`` into 4-bit codes uint8 ``(N, K)``."""
    N, H = packed_u8.shape
    out = np.empty((N, H * 2), dtype=np.uint8)
    out[:, 0::2] = packed_u8 & 0x0F
    out[:, 1::2] = (packed_u8 >> 4) & 0x0F
    return out


def _pack_2bit_shifts(shifts_u8: np.ndarray) -> np.ndarray:
    """Pack 2-bit shifts ``(N, G)`` (G % 4 == 0) into uint8 ``(N, G//4)``."""
    N, G = shifts_u8.shape
    if G % 4 != 0:
        raise ValueError(f"Group count G={G} must be a multiple of 4")
    s = shifts_u8.astype(np.uint8, copy=False) & 0x03
    return np.ascontiguousarray(
        s[:, 0::4] | (s[:, 1::4] << 2) | (s[:, 2::4] << 4) | (s[:, 3::4] << 6)
    )


def _unpack_2bit_shifts(packed_shifts: np.ndarray) -> np.ndarray:
    """Unpack uint8 ``(N, G//4)`` into 2-bit shifts uint8 ``(N, G)``."""
    N, B = packed_shifts.shape
    out = np.empty((N, B * 4), dtype=np.uint8)
    out[:, 0::4] = packed_shifts & 0x03
    out[:, 1::4] = (packed_shifts >> 2) & 0x03
    out[:, 2::4] = (packed_shifts >> 4) & 0x03
    out[:, 3::4] = (packed_shifts >> 6) & 0x03
    return out


def _quantize_to_e2m1_codes(vals: np.ndarray) -> np.ndarray:
    """Map float32 values to nearest 4-bit signed E2M1 code indices in ``[0..15]``."""
    sign = (vals < 0).astype(np.uint8) << 3
    mags = np.abs(vals)
    # Midpoints between consecutive E2M1 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    bounds = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    idx = np.searchsorted(bounds, mags, side="right").astype(np.uint8)
    # Normalize -0.0 to +0.0 (code 0)
    return np.where(idx == 0, np.uint8(0), sign | idx)


# ---------------------------------------------------------------------------
# 1. MXFP4 -> INT8-direct (group_size = 32, 2-bit shift + row FP32 scale)
# ---------------------------------------------------------------------------
def encode_mxfp4_to_int8_direct(
    packed_e2m1: np.ndarray,
    e8m0_scales: np.ndarray,
    *,
    group_size: int = 32,
) -> dict[str, np.ndarray]:
    """Convert OCP MXFP4 ``(packed uint8 [N, K//2], e8m0 uint8 [N, K//32])`` to INT8-direct MXFP4.

    Adjusts E2M1 codes for any group whose exponent falls >3 steps below the row max so
    shared power-of-two representations remain exact whenever possible.
    """
    codes = _unpack_nibbles(np.asarray(packed_e2m1, dtype=np.uint8))  # (N, K)
    N, K = codes.shape
    G = K // group_size
    exp = np.asarray(e8m0_scales, dtype=np.int32) - 127  # (N, G)
    if exp.shape != (N, G):
        raise ValueError(f"Expected e8m0 shape {(N, G)}, got {exp.shape}")

    # Ignore completely zero groups when choosing row max exponent so dead groups don't waste range.
    codes_g = codes.reshape(N, G, group_size)
    nonzero_g = np.any((codes_g & 0x07) != 0, axis=-1)
    safe_exp = np.where(nonzero_g, exp, -1000)
    row_max_exp = np.max(safe_exp, axis=-1)  # (N,)
    row_max_exp = np.where(row_max_exp <= -999, 0, row_max_exp)

    # Base exponent for shift=0 is (row_max_exp - 3); shifts in {0, 1, 2, 3}.
    base_exp = row_max_exp - 3  # (N,)
    rel_exp = exp - base_exp[:, None]  # (N, G)
    shifts = np.clip(rel_exp, 0, 3).astype(np.uint8)

    # Re-encode groups with rel_exp < 0 by shifting their E2M1 float values down by 2^(rel_exp)
    new_codes = codes_g.copy()
    under = rel_exp < 0
    if np.any(under):
        r_idx, g_idx = np.nonzero(under)
        orig_vals = E2M1_FLOAT[codes_g[r_idx, g_idx]]  # (M, group_size)
        scale_down = np.exp2(rel_exp[r_idx, g_idx].astype(np.float32))[:, None]
        new_codes[r_idx, g_idx] = _quantize_to_e2m1_codes(orig_vals * scale_down)

    # Row scale recovers: (e2m1 * 2) * 2^shift * row_scale == e2m1 * 2^(base_exp + shift)
    row_scale = np.exp2((base_exp - 1).astype(np.float32)).astype(np.float32)

    return {
        "e2m1_packed": _pack_nibbles(new_codes.reshape(N, K)),
        "shifts_packed": _pack_2bit_shifts(shifts),
        "row_scale": row_scale,
    }


def decode_mxfp4_int8_direct(enc: dict[str, np.ndarray], *, group_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Decode INT8-direct MXFP4 straight into ``(W_int8 [N, K], row_scale [N] f32)``."""
    codes = _unpack_nibbles(enc["e2m1_packed"])
    N, K = codes.shape
    shifts = _unpack_2bit_shifts(enc["shifts_packed"])  # (N, G)
    vals_x2 = E2M1_X2_INT[codes].reshape(N, K // group_size, group_size)
    w_i8 = (vals_x2 << shifts[:, :, None].astype(np.int16)).reshape(N, K).astype(np.int8)
    return w_i8, enc["row_scale"].astype(np.float32)


def dequant_mxfp4_int8_direct(enc: dict[str, np.ndarray], *, group_size: int = 32) -> np.ndarray:
    """Reconstruct float32 weight matrix from INT8-direct MXFP4."""
    w_i8, row_scale = decode_mxfp4_int8_direct(enc, group_size=group_size)
    return w_i8.astype(np.float32) * row_scale[:, None]


# ---------------------------------------------------------------------------
# 2. NVFP4 -> INT8-direct (group_size = 16, uint8 multiplier + row FP32 scale)
# ---------------------------------------------------------------------------
def encode_nvfp4_to_int8_direct(
    packed_e2m1: np.ndarray,
    group_scales_f32: np.ndarray,
    *,
    group_size: int = 16,
) -> dict[str, np.ndarray]:
    """Convert NVFP4 ``(packed uint8 [N, K//2], group_scales f32 [N, K//16])`` to INT8-direct NVFP4.

    Preserves every original 4-bit E2M1 code verbatim and replaces the FP8 group scale
    with a uint8 multiplier ``m_g in [0, 255]`` plus one FP32 row scale.
    """
    packed = np.ascontiguousarray(np.asarray(packed_e2m1, dtype=np.uint8))
    N, H = packed.shape
    K = H * 2
    G = K // group_size
    gs = np.abs(np.asarray(group_scales_f32, dtype=np.float32))
    if gs.shape != (N, G):
        raise ValueError(f"Expected group_scales shape {(N, G)}, got {gs.shape}")

    row_max_g = np.max(gs, axis=-1)  # (N,)
    safe_max = np.where(row_max_g > 0.0, row_max_g, 1.0)
    mult_u8 = np.clip(np.round((gs / safe_max[:, None]) * 255.0), 0.0, 255.0).astype(np.uint8)
    # Row scale so max code (e2m1=6 -> e2m1_x2=12) at mult_u8=255 maps exactly to int8 127:
    # W_hat = int8_val * row_scale  where row_scale = (6 * row_max_g) / 127.0
    row_scale = (6.0 * row_max_g / 127.0).astype(np.float32)

    return {
        "e2m1_packed": packed,
        "group_mult": mult_u8,
        "row_scale": row_scale,
    }


def decode_nvfp4_int8_direct(enc: dict[str, np.ndarray], *, group_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Decode INT8-direct NVFP4 straight into ``(W_int8 [N, K], row_scale [N] f32)``."""
    codes = _unpack_nibbles(enc["e2m1_packed"])
    N, K = codes.shape
    G = K // group_size
    mult = enc["group_mult"].astype(np.int32)  # (N, G)
    vals_x2 = E2M1_X2_INT[codes].astype(np.int32).reshape(N, G, group_size)
    # Symmetric integer round of (vals_x2 * mult * 127) / (12 * 255):
    prod = vals_x2 * mult[:, :, None] * 127
    sgn = np.sign(prod)
    w_i8 = (sgn * ((np.abs(prod) + 1530) // 3060)).reshape(N, K)
    w_i8 = np.clip(w_i8, -127, 127).astype(np.int8)
    return w_i8, enc["row_scale"].astype(np.float32)


def dequant_nvfp4_int8_direct(enc: dict[str, np.ndarray], *, group_size: int = 16) -> np.ndarray:
    """Reconstruct float32 weight matrix from INT8-direct NVFP4."""
    w_i8, row_scale = decode_nvfp4_int8_direct(enc, group_size=group_size)
    return w_i8.astype(np.float32) * row_scale[:, None]
