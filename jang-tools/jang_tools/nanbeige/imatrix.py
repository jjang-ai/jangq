"""Activation-weighted (imatrix) affine grid fit for Nanbeige 4.x.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-09.

RTN picks each group's affine scale and bias from the group's min/max, which
minimises the UNWEIGHTED error. What the model actually pays for is
``E[||(W - Ŵ)x||²]``, so a channel the activations rarely excite deserves less
of the grid than one they hammer. The imatrix is that weighting:
``v_c = E[x_c²]``, straight from the calibration capture.

This is the standalone form of the imatrix. In the Spark/MiniCPM pipelines the
same statistic entered the build as ``diag(H)`` inside the GPTQ objective, so it
had a consumer without any separate code. We are not running GPTQ here
(``feedback_gptq_overfits_moe``, and Eric's call), so without this module the
imatrix leg of the mandatory trio would have no consumer at all and stamping
``"imatrix": applied`` would be a lie.

Method
------
For each group, search a small set of shrinkage factors on the min/max range
and keep the one with the lowest activation-weighted squared error. Shrinking
trades clipping error on the group's extremes for finer spacing everywhere
else — the right trade exactly when the extremes sit on channels the
activations do not excite. One free parameter per group, chosen by direct
measurement, so there is very little room for the calibration overfitting that
makes GPTQ dangerous.

``1.0`` is always in the candidate set, so the fit can never be worse than RTN
**on its own objective**. That is an in-sample guarantee and nothing more —
whether it helps the model is a held-out question, and is answered by the
held-out KL A/B, not by this file (``feedback_gptq_overfits_moe``: an in-sample
guard reported zero rejections while a model was actively getting worse).

🚨 Packing
----------
The shared ``gptq_mlx._pack_uint32`` is only correct for widths that divide 32
(2/4/8); at 3/5/6 bits it produces a non-MLX layout that silently corrupts a
bundle. JANG_6M uses **6-bit** tensors, so this module packs bit-contiguously
and then verifies every tensor by round-tripping through ``mx.dequantize`` and
comparing against the values it intended to write. A tensor that fails is
rejected and left to ``mx.quantize`` RTN rather than shipped.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

# Shrinkage factors applied to the group's half-range. 1.0 (plain RTN range) is
# first so ties resolve to the unmodified fit.
CANDIDATES = (1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85)


def _pack_bits(codes: np.ndarray, bits: int, group_size: int) -> np.ndarray:
    """Pack integer codes into uint32 words, bit-contiguous within a group.

    ``codes`` is (rows, in_features) of ints in ``[0, 2**bits)``. Groups are
    packed independently, which is what makes this loop 32-64 iterations
    instead of one per input channel. The caller verifies the resulting layout
    against ``mx.dequantize`` rather than trusting this description.
    """
    rows, in_f = codes.shape
    if (group_size * bits) % 32:
        raise ValueError(f"group of {group_size} at {bits} bits is not a whole number of words")
    words_per_group = group_size * bits // 32
    n_groups = in_f // group_size

    x = codes.reshape(-1, group_size).astype(np.uint64)
    out = np.zeros((x.shape[0], words_per_group), dtype=np.uint64)
    for j in range(group_size):
        off = j * bits
        w, b = divmod(off, 32)
        out[:, w] |= x[:, j] << np.uint64(b)
        if b + bits > 32:
            out[:, w + 1] |= x[:, j] >> np.uint64(32 - b)
    out &= np.uint64(0xFFFFFFFF)
    return out.astype(np.uint32).reshape(rows, n_groups * words_per_group)


def quantize_group_search(
    weight: np.ndarray,
    importance: np.ndarray,
    bits: int,
    group_size: int,
    candidates: tuple[float, ...] = CANDIDATES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Activation-weighted affine quantization of one 2-D weight.

    ``weight`` is (out, in) float32, ``importance`` is (in,) non-negative.
    Returns ``(packed_uint32, scales_fp16, biases_fp16, report)`` in the same
    layout ``mx.quantize`` produces for affine mode.
    """
    out_f, in_f = weight.shape
    if in_f % group_size:
        raise ValueError(f"in_features {in_f} not divisible by group size {group_size}")
    n_groups = in_f // group_size
    levels = (1 << bits) - 1

    w = mx.array(weight.astype(np.float32)).reshape(out_f, n_groups, group_size)
    v = mx.array(importance.astype(np.float32)).reshape(1, n_groups, group_size)
    v = v / mx.maximum(mx.mean(v), 1e-30)

    lo0 = mx.min(w, axis=-1)
    hi0 = mx.max(w, axis=-1)
    center = (hi0 + lo0) / 2
    half = (hi0 - lo0) / 2

    best_err = None
    best_scale = None
    best_bias = None
    for c in candidates:
        h = half * c
        lo = center - h
        scale = mx.maximum((2 * h) / levels, 1e-12)
        q = mx.clip(mx.round((w - lo[..., None]) / scale[..., None]), 0, levels)
        dq = q * scale[..., None] + lo[..., None]
        err = mx.sum(v * mx.square(w - dq), axis=-1)
        if best_err is None:
            best_err, best_scale, best_bias = err, scale, lo
        else:
            take = err < best_err
            best_err = mx.where(take, err, best_err)
            best_scale = mx.where(take, scale, best_scale)
            best_bias = mx.where(take, lo, best_bias)

    scale = best_scale.astype(mx.float16).astype(mx.float32)
    bias = best_bias.astype(mx.float16).astype(mx.float32)
    codes_mx = mx.clip(
        mx.round((w - bias[..., None]) / mx.maximum(scale[..., None], 1e-12)), 0, levels
    ).astype(mx.uint32).reshape(out_f, in_f)
    scales16 = best_scale.astype(mx.float16)
    biases16 = best_bias.astype(mx.float16)
    mx.eval(codes_mx, scales16, biases16)

    codes = np.array(codes_mx)
    packed_np = _pack_bits(codes, bits, group_size)
    packed = mx.array(packed_np)

    # 🚨 Packer self-check, isolated from float noise. Dequantizing with
    # scale=1, bias=0 returns the CODES themselves, so this compares integers
    # and tests exactly one thing: does MLX unpack the bit layout we wrote?
    # (Comparing dequantized VALUES instead folds in fp16 scale/bias rounding
    # and produces a constant ~2^-10 deviation that has nothing to do with
    # packing — which is what a value-based tolerance was tripping over.)
    ones = mx.ones((out_f, n_groups), dtype=mx.float16)
    zeros = mx.zeros((out_f, n_groups), dtype=mx.float16)
    rt_codes = mx.dequantize(
        packed, ones, zeros, group_size=group_size, bits=bits, mode="affine"
    )
    code_dev = float(mx.max(mx.abs(rt_codes - codes_mx.astype(mx.float32))))
    ok = code_dev == 0.0

    # Value-level agreement is reported too, as information rather than a gate.
    rt = mx.dequantize(packed, scales16, biases16, group_size=group_size, bits=bits, mode="affine")
    intended = (
        codes_mx.reshape(out_f, n_groups, group_size).astype(mx.float32) * scale[..., None]
        + bias[..., None]
    )
    max_dev = float(mx.max(mx.abs(rt - intended.reshape(out_f, in_f))))

    report = {
        "packed_code_max_dev": code_dev,
        "packed_ok": bool(ok),
        "value_max_dev_vs_intent": max_dev,
        "candidates": list(candidates),
    }
    return packed_np, np.array(scales16), np.array(biases16), report
