"""Fractional-rate JANGT trellis format (0.25 bpw granularity, 1.00 .. 4.00 bpw).

Extends JANGT's 0-LUT ``v2_halfbits`` bitshift trellis (``L = 12``, ``V = 2`` weights/step)
from coarse 0.5 bpw steps to 0.25 bpw increments via a 4-step periodic shift schedule:

  K = 1.00 : (2, 2, 2, 2)  ->  8 bits / 8 weights  (16 bits / 16-weight lane)
  K = 1.25 : (4, 2, 2, 2)  -> 10 bits / 8 weights  (20 bits / lane)
  K = 1.50 : (4, 2, 4, 2)  -> 12 bits / 8 weights  (24 bits / lane)  [v1 exact]
  K = 1.75 : (4, 4, 4, 2)  -> 14 bits / 8 weights  (28 bits / lane)
  K = 2.00 : (4, 4, 4, 4)  -> 16 bits / 8 weights  (32 bits / lane)  [v1 exact]
  K = 2.25 : (6, 4, 4, 4)  -> 18 bits / 8 weights  (36 bits / lane)
  K = 2.50 : (6, 4, 6, 4)  -> 20 bits / 8 weights  (40 bits / lane)  [v1 exact]
  K = 2.75 : (6, 6, 6, 4)  -> 22 bits / 8 weights  (44 bits / lane)
  K = 3.00 : (6, 6, 6, 6)  -> 24 bits / 8 weights  (48 bits / lane)  [v1 exact]
  K = 3.50 : (8, 6, 8, 6)  -> 28 bits / 8 weights  (56 bits / lane)
  K = 4.00 : (8, 8, 8, 8)  -> 32 bits / 8 weights  (64 bits / lane)

Because every 16-weight lane holds 8 steps (= 2 full periods of 4 steps), every lane
starts on phase 0 identically across all 11 bitrates, preserving 100% bit-compatibility
with all existing v1 ``{1, 1.5, 2, 2.5, 3}`` streams.
"""
from __future__ import annotations

import functools
import numpy as np


L_DEFAULT = 12
MASK = 36863
ORB = 12288
MASK2 = MASK | (MASK << 16)
ORB2 = ORB | (ORB << 16)

# 4-step periodic transition bit counts: new bits entering at step t >= 1 is pat[t % 4].
# Note: for v1 widths {1, 1.5, 2, 2.5, 3}, pat[t % 4] matches v1 kpat[t & 1] identically!
# Remember v1 convention: t=1 uses pat[1], t=2 uses pat[0], t=3 uses pat[1], t=4 uses pat[0].
STEP_PATTERNS: dict[float, tuple[int, int, int, int]] = {
    1.00: (2, 2, 2, 2),
    1.25: (4, 2, 2, 2),
    1.50: (4, 2, 4, 2),
    1.75: (4, 4, 4, 2),
    2.00: (4, 4, 4, 4),
    2.25: (6, 4, 4, 4),
    2.50: (6, 4, 6, 4),
    2.75: (6, 6, 6, 4),
    3.00: (6, 6, 6, 6),
    3.50: (8, 6, 8, 6),
    4.00: (8, 8, 8, 8),
}

# Verified odd multipliers per bitrate (v1 rates {1, 1.5, 2, 2.5, 3} kept bit-exact;
# v2 fractional rates {1.25, 1.75, 2.25, 2.75, 3.5, 4.0} selected via 256-trial MPS search).
MULTS: dict[float, int] = {
    1.00: 590_428_815,
    1.25: 2_627_773_477,
    1.50: 2_124_823_417,
    1.75: 3_780_855_697,
    2.00: 636_231_159,
    2.25: 1_786_522_739,
    2.50: 636_231_159,
    2.75: 2_360_047_039,
    3.00: 668_265_263,
    3.50: 2_738_685_841,
    4.00: 2_356_284_575,
}

# Empirically measured optimal Viterbi pre-scaling gains and Gaussian MSE (L=12, V=2).
DEFAULT_GAINS: dict[float, float] = {
    1.00: 0.90,
    1.25: 0.95,
    1.50: 0.95,
    1.75: 1.05,
    2.00: 1.05,
    2.25: 1.10,
    2.50: 1.10,
    2.75: 1.15,
    3.00: 1.20,
    3.50: 1.20,
    4.00: 1.20,
}

GAUSSIAN_MSE: dict[float, float] = {
    1.00: 0.26177,
    1.25: 0.19012,
    1.50: 0.13883,
    1.75: 0.10062,
    2.00: 0.07445,
    2.25: 0.05405,
    2.50: 0.04125,
    2.75: 0.02950,
    3.00: 0.02245,
    3.50: 0.01312,
    4.00: 0.00796,
}

V1_COMPAT_RATES: tuple[float, ...] = (1.00, 1.50, 2.00, 2.50, 3.00)
SUPPORTED_RATES: tuple[float, ...] = tuple(sorted(STEP_PATTERNS.keys()))


def normalize_rate(k: float | int) -> float:
    kf = round(float(k) * 4.0) / 4.0
    if kf not in STEP_PATTERNS:
        raise ValueError(f"Unsupported JANGT rate {k!r}; supported: {SUPPORTED_RATES}")
    return kf


def kpat4(k: float | int) -> tuple[int, int, int, int]:
    """Return 4-step transition bit schedule ``(p0, p1, p2, p3)`` where step ``t >= 1`` shifts ``pat[t & 3]`` bits."""
    return STEP_PATTERNS[normalize_rate(k)]


def step_bits_for(k: float | int, t: int) -> int:
    """New bits shifted in at transition ``t >= 1``."""
    return kpat4(k)[t & 3]


def step_offsets(k: float | int, T: int) -> np.ndarray:
    """Bit offset of state ``t`` in the row bitstream (state 0 starts at bit 0)."""
    pat = kpat4(k)
    kb = np.array([0] + [pat[t & 3] for t in range(1, T)], dtype=np.int64)
    return np.cumsum(kb)


def lane_bits(k: float | int) -> int:
    """Bits consumed per 16-weight (8-step) lane: exact multiple of 4 bits (16..64)."""
    pat = kpat4(k)
    return 2 * sum(pat)


def words_per_row(kin: int, k: float | int, L: int = L_DEFAULT) -> int:
    """Total uint32 words per row (includes 1 guard word for safe 32-bit window reads)."""
    if kin % 2 != 0:
        raise ValueError(f"kin={kin} must be even")
    T = kin // 2
    bits = int(step_offsets(k, T)[-1]) + L
    return (bits + 31) // 32 + 1


def window_geometry(k: float | int, L: int = L_DEFAULT) -> tuple[int, int, int]:
    """Return ``(bits_per_lane, max_subword_shift, words_loaded)`` for Metal/CUDA decode."""
    pl = lane_bits(k)
    so = step_offsets(k, 9)
    span = int(so[7]) + L
    max_shift = max((j * pl) & 31 for j in range(32))
    words = (max_shift + span + 31) // 32
    return pl, max_shift, words


@functools.lru_cache(maxsize=None)
def code_table(L: int = L_DEFAULT, k: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(values (2^L, 2) f32, raw (2^L, 2) f32, mu (2,) f32, inv_sd (2,) f32)``."""
    kf = normalize_rate(k)
    mult = MULTS[kf]
    s = np.arange(1 << L, dtype=np.uint64)
    h = (s * np.uint64(mult)) & np.uint64(0xFFFFFFFF)
    p = (h & np.uint64(MASK2)) | np.uint64(ORB2)
    lo = (p & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (p >> np.uint64(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    raw = np.stack([lo, hi], axis=1)
    mu = raw.mean(axis=0).astype(np.float32)
    inv_sd = (1.0 / raw.std(axis=0)).astype(np.float32)
    values = ((raw - mu) * inv_sd).astype(np.float32)
    return values, raw, mu, inv_sd


def pack_states(states: np.ndarray, kin: int, k: float | int, L: int = L_DEFAULT) -> np.ndarray:
    """Pack uint16 trellis ``states (N, kin//2)`` into uint32 ``(N, words_per_row)`` LSB-first stream."""
    N, T = states.shape
    if T != kin // 2:
        raise ValueError(f"Expected T={kin // 2} states for kin={kin}, got {T}")
    W = words_per_row(kin, k, L)
    off = step_offsets(k, T)
    pat = kpat4(k)
    bits = np.zeros((N, W * 32), dtype=np.uint8)
    s0 = states[:, 0].astype(np.uint32)
    for b in range(L):
        bits[:, b] = (s0 >> b) & 1
    for t in range(1, T):
        kb = pat[t & 3]
        top = states[:, t].astype(np.uint32) >> (L - kb)
        base = int(off[t]) + L - kb
        for b in range(kb):
            bits[:, base + b] = (top >> b) & 1
    w = np.zeros((N, W), dtype=np.uint64)
    for b in range(32):
        w |= bits[:, b::32].astype(np.uint64) << np.uint64(b)
    return np.ascontiguousarray(w.astype(np.uint32))


def unpack_states(packed: np.ndarray, kin: int, k: float | int, L: int = L_DEFAULT) -> np.ndarray:
    """Exact oracle decoder: uint32 ``(N, W)`` -> uint16 ``(N, kin//2)``."""
    N, W = packed.shape
    T = kin // 2
    p64 = packed.astype(np.uint64)
    mask = np.uint64((1 << L) - 1)
    off = step_offsets(k, T)
    out = np.zeros((N, T), dtype=np.uint32)
    for t in range(T):
        bit = int(off[t])
        wi, sh = divmod(bit, 32)
        lo = p64[:, wi] >> np.uint64(sh)
        hi = (p64[:, wi + 1] << np.uint64(32 - sh)) if sh else np.zeros(N, dtype=np.uint64)
        out[:, t] = ((lo | hi) & mask).astype(np.uint32)
    return out.astype(np.uint16)


def jangt_bytes_exact(
    E: int,
    N: int,
    kin: int,
    k: float | int,
    *,
    L: int = L_DEFAULT,
    n_out: int = 0,
    has_col_scales: bool = False,
    ragged: bool = True,
) -> int:
    """Exact payload bytes for one JANGT projection (supports dense ``E=1`` or MoE ``E>1``)."""
    w_row = words_per_row(kin, k, L) * 4
    total = E * N * (w_row + 4 + n_out * 2) + E * n_out * 4 + kin * 4
    if ragged:
        total += (E + 1) * 8 + E * 4
    if has_col_scales:
        total += E * kin * 4
    return total


def jangt_v1_header(
    outlier_columns: dict[str, int] | None = None,
    *,
    L: int = L_DEFAULT,
    rates: tuple[float, ...] | list[float] | None = None,
    drafter: str | None = None,
    swiglu_limit: float | None = None,
) -> dict:
    """Build v1-compatible ``config.json['jangt']`` metadata header for shipped Metal/CUDA kernels."""
    use_rates = [normalize_rate(r) for r in (rates if rates is not None else V1_COMPAT_RATES)]
    hdr: dict = {
        "version": 1,
        "code": "v2_halfbits",
        "state_bits": L,
        "rotation": "hadamard128-signs",
        "outlier_columns": dict(outlier_columns or {}),
        "code_multipliers": {
            (str(int(r)) if float(r).is_integer() else f"{r:g}"): MULTS[r] for r in use_rates
        },
        "step_bits": {
            (str(int(r)) if float(r).is_integer() else f"{r:g}"): [STEP_PATTERNS[r][0], STEP_PATTERNS[r][1]]
            for r in use_rates
            if STEP_PATTERNS[r][0] == STEP_PATTERNS[r][2] and STEP_PATTERNS[r][1] == STEP_PATTERNS[r][3]
        },
    }
    if drafter:
        hdr["drafter"] = drafter
    if swiglu_limit is not None:
        hdr["swiglu_limit"] = float(swiglu_limit)
    return hdr


def jangt_v2_header(
    rates: tuple[float, ...] = SUPPORTED_RATES,
    L: int = L_DEFAULT,
    *,
    outlier_columns: dict[str, int] | None = None,
    drafter: str | None = None,
    swiglu_limit: float | None = None,
) -> dict:
    """Build ``config.json['jangt']`` metadata header declaring all used fractional bitrates."""
    norm_rates = [normalize_rate(r) for r in rates]
    hdr: dict = {
        "version": 2,
        "code": "v2_halfbits",
        "state_bits": L,
        "hadamard_block": 128,
        "rotation": "hadamard128-signs",
        "code_family": "v2_halfbits",
        "mask": MASK,
        "orb": ORB,
        "outlier_columns": dict(outlier_columns or {}),
        "code_multipliers": {
            (str(int(r)) if r.is_integer() else f"{r:g}"): MULTS[r] for r in norm_rates
        },
        "step_bits_4": {
            (str(int(r)) if r.is_integer() else f"{r:g}"): list(STEP_PATTERNS[r]) for r in norm_rates
        },
        # Retain v1 2-step key for backward compatibility on rates whose period divides 2.
        "step_bits": {
            (str(int(r)) if r.is_integer() else f"{r:g}"): [STEP_PATTERNS[r][0], STEP_PATTERNS[r][1]]
            for r in norm_rates
            if STEP_PATTERNS[r][0] == STEP_PATTERNS[r][2] and STEP_PATTERNS[r][1] == STEP_PATTERNS[r][3]
        },
    }
    if drafter:
        hdr["drafter"] = drafter
    if swiglu_limit is not None:
        hdr["swiglu_limit"] = float(swiglu_limit)
    return hdr
