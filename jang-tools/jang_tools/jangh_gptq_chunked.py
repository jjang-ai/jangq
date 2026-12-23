"""Self-contained MLX JANGH (Hadamard-32 odd-cubic) chunked GPTQ encoder.

Every large H-weighted product runs in row chunks (one command buffer each) and the
Cholesky factorization runs entirely on the CPU stream so wide dense projections never
trip the Metal command-buffer watchdog.

Supports 2/3/4/6/8-bit odd-cubic codebooks, optional act-order column permutation,
and Hessian-weighted unit-gain scale folding.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from .pipeline.mismatch_gptq import CUBIC_PARAMS, odd_cubic_codebook

ROWS = 512


def codebook(bits: int) -> np.ndarray:
    """Return odd-cubic codebook levels for ``bits in {2, 3, 4, 6, 8}``."""
    return odd_cubic_codebook(bits)


def h32_mx(x: mx.array) -> mx.array:
    """Block-32 normalized Walsh-Hadamard transform along the last axis (self-inverse)."""
    shp = x.shape
    return mx.hadamard_transform(x.astype(mx.float32).reshape(*shp[:-1], shp[-1] // 32, 32)).reshape(shp)


def nearest_level(x_norm: mx.array, cb: mx.array) -> mx.array:
    """Map normalized values to nearest codebook indices (uint8)."""
    return mx.argmin(mx.abs(x_norm[..., None] - cb), axis=-1).astype(mx.uint8)


def encode(W: mx.array, bits: int, als_iters: int = 3) -> tuple[mx.array, mx.array]:
    """ALS odd-cubic encode on already-rotated ``W (..., N, K)`` -> ``(Q uint8, scale f32)``."""
    Wf = W.astype(mx.float32)
    cb = mx.array(codebook(bits))
    s = mx.maximum(mx.sqrt(mx.mean(Wf * Wf, axis=-1)), 1e-12)
    q = nearest_level(Wf / s[..., None], cb)
    for _ in range(max(1, als_iters)):
        q = nearest_level(Wf / s[..., None], cb)
        c = cb[q]
        num = mx.sum(Wf * c, axis=-1)
        den = mx.maximum(mx.sum(c * c, axis=-1), 1e-20)
        s = mx.maximum(num / den, 1e-12)
    return q, s


def pack_bitstream_mx(q: mx.array, bits: int) -> mx.array:
    """Pack ``q (..., N, K)`` uint8 codes into LSB-first uint32 ``(..., N, K*bits//32)``."""
    *lead, K = q.shape
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")
    qg = q.astype(mx.uint32).reshape(*lead, K // 32, 32)
    words = [mx.zeros(qg.shape[:-1], dtype=mx.uint32) for _ in range(bits)]
    for j in range(32):
        w, off = divmod(j * bits, 32)
        v = qg[..., j]
        words[w] = words[w] | (v << off)
        if off + bits > 32:
            words[w + 1] = words[w + 1] | (v >> (32 - off))
    return mx.stack(words, axis=-1).reshape(*lead, (K * bits) // 32)


def _hinv_upper(H: mx.array, damp: float) -> mx.array:
    """Upper Cholesky factor U of H^-1 with relative damping, computed on CPU stream."""
    with mx.stream(mx.cpu):
        B, K, _ = H.shape
        d = mx.mean(mx.diagonal(H, axis1=-2, axis2=-1), axis=-1, keepdims=True)
        Hd = H + (damp * d)[..., None] * mx.eye(K)[None]
        L = mx.linalg.cholesky(Hd)
        Linv = mx.linalg.inv(L)
        Hinv = mx.matmul(mx.swapaxes(Linv, -1, -2), Linv)
        U = mx.swapaxes(mx.linalg.cholesky(Hinv), -1, -2)
        mx.eval(U)
    return U


def hweighted(A: mx.array, H: mx.array, B: mx.array | None = None) -> mx.array:
    """Chunked ``sum_k (A @ H)_k * B_k`` over rows: ``(Bt, N, K) -> (Bt, N)``."""
    B = A if B is None else B
    out = []
    for r0 in range(0, A.shape[-2], ROWS):
        v = mx.sum(mx.matmul(A[..., r0 : r0 + ROWS, :], H) * B[..., r0 : r0 + ROWS, :], axis=-1)
        mx.eval(v)
        out.append(v)
    return mx.concatenate(out, axis=-1)


def gptq_encode(
    W: mx.array,
    H: mx.array,
    bits: int,
    damp: float = 0.01,
    block: int = 128,
    U: mx.array | None = None,
    *,
    act_order: bool = True,
    unit_gain: bool = True,
) -> tuple[mx.array, mx.array]:
    """Chunked JANGH GPTQ on already-H32-rotated ``(W, H)`` -> ``(Q uint8, scales f32)``."""
    Bt, N, K = W.shape
    Wf = W.astype(mx.float32)
    Hf = H.astype(mx.float32)
    cb = mx.array(codebook(bits))
    _, s = encode(Wf, bits, als_iters=3)
    s = s[..., None]

    # Optional act-order permutation (shared across batch when Bt==1)
    perm = None
    inv_perm = None
    if act_order and U is None and Bt == 1:
        diag = mx.diagonal(Hf[0], axis1=-2, axis2=-1)
        perm = mx.argsort(-diag)
        inv_perm = mx.argsort(perm)
        Wf_work = Wf[:, :, perm]
        Hf_work = Hf[:, perm, :][:, :, perm]
    else:
        Wf_work = Wf
        Hf_work = Hf

    if U is None:
        U = _hinv_upper(Hf_work, damp)

    Q = mx.zeros((Bt, N, K), dtype=mx.uint8)
    Wc = Wf_work
    for b0 in range(0, K, block):
        b1 = min(b0 + block, K)
        Wb = Wc[..., b0:b1]
        Ub = U[:, b0:b1, b0:b1]
        errs, qs = [], []
        for j in range(b1 - b0):
            w = Wb[..., j]
            q = nearest_level(w / s[..., 0], cb)
            e = (w - cb[q] * s[..., 0]) / Ub[:, j, j][:, None]
            Wb = Wb - e[..., None] * Ub[:, j, :][:, None, :] * (mx.arange(b1 - b0) > j)[None, None, :]
            errs.append(e)
            qs.append(q)
        Q[..., b0:b1] = mx.stack(qs, axis=-1)
        if b1 < K:
            E_ = mx.stack(errs, axis=-1)
            tail = []
            for r0 in range(0, N, ROWS):
                t = Wc[..., r0 : r0 + ROWS, b1:] - mx.matmul(E_[..., r0 : r0 + ROWS, :], U[:, b0:b1, b1:])
                mx.eval(t)
                tail.append(t)
            Wc = mx.concatenate([Wc[..., :b1], mx.concatenate(tail, axis=-2)], axis=-1)
        mx.eval(Q, Wc)

    if inv_perm is not None:
        Q = Q[:, :, inv_perm]

    C = cb[Q]
    num = hweighted(Wf, Hf, C)
    den = mx.maximum(hweighted(C, Hf), 1e-20)
    s_opt = mx.maximum(num / den, 1e-12)
    if unit_gain:
        ww = hweighted(Wf, Hf, Wf)
        wq = mx.maximum(hweighted(Wf, Hf, C * s_opt[..., None]), 1e-20)
        ug = mx.clip(ww / wq, 0.5, 2.0)
        s_opt = s_opt * ug
    return Q, s_opt
