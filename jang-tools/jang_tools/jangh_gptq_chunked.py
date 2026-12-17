"""JANGH (jangtq2) GPTQ identical to jangtq2.gptq.gptq_encode, but every large H-weighted product runs in row chunks
(one command buffer each) so a 12288-wide dense projection or a shared GPU never trips the Metal command-buffer
watchdog (seen 2026-10-05 on K2-Horizon down_proj: one 1.2 TFLOP W@H op). Math is unchanged.
Created by Jinho Jang (eric@jangq.ai) — 2026-10-05."""
from __future__ import annotations

import sys
import mlx.core as mx

from jang_tools.jangh.encode import encode  # noqa: E402
from jang_tools.jangh.format import codebook, nearest_level  # noqa: E402

ROWS = 512


def _hinv_upper(H, damp):
    """Upper Cholesky factor U of H^-1 with relative damping — same math as jangtq2.gptq._hinv_upper, computed ENTIRELY
    on the CPU stream (every op inside `with mx.stream(mx.cpu)`). Any GPU op that waits on the multi-second CPU
    factorisation (even a transpose) trips the Metal command-buffer watchdog: reproduced on the 17408-wide Qwen3.8-27B
    down_proj Hessian, 2026-10-05."""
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

def hweighted(A, H, B=None):
    """sum over last axis of (A @ H) * (B or A), chunked over rows: (Bt, N, K) -> (Bt, N)."""
    B = A if B is None else B
    out = []
    for r0 in range(0, A.shape[-2], ROWS):
        v = mx.sum(mx.matmul(A[..., r0:r0 + ROWS, :], H) * B[..., r0:r0 + ROWS, :], axis=-1)
        mx.eval(v); out.append(v)
    return mx.concatenate(out, axis=-1)


def gptq_encode(W, H, bits, damp=0.01, block=128, U=None):
    Bt, N, K = W.shape
    W = W.astype(mx.float32)
    cb = mx.array(codebook(bits))
    _, s = encode(W, bits)
    s = s[..., None]
    if U is None:
        U = _hinv_upper(H.astype(mx.float32), damp)
    Q = mx.zeros((Bt, N, K), dtype=mx.uint8)
    Wc = W
    for b0 in range(0, K, block):
        b1 = min(b0 + block, K)
        Wb = Wc[..., b0:b1]; Ub = U[:, b0:b1, b0:b1]; errs, qs = [], []
        for j in range(b1 - b0):
            w = Wb[..., j]
            q = nearest_level(w / s[..., 0], cb)
            e = (w - cb[q] * s[..., 0]) / Ub[:, j, j][:, None]
            Wb = Wb - e[..., None] * Ub[:, j, :][:, None, :] * (mx.arange(b1 - b0) > j)[None, None, :]
            errs.append(e); qs.append(q)
        Q[..., b0:b1] = mx.stack(qs, axis=-1)
        if b1 < K:
            E_ = mx.stack(errs, axis=-1); tail = []
            for r0 in range(0, N, ROWS):                       # chunked rank-block update
                t = Wc[..., r0:r0 + ROWS, b1:] - mx.matmul(E_[..., r0:r0 + ROWS, :], U[:, b0:b1, b1:])
                mx.eval(t); tail.append(t)
            Wc = mx.concatenate([Wc[..., :b1], mx.concatenate(tail, axis=-2)], axis=-1)
        mx.eval(Q, Wc)
    C = cb[Q]
    num = hweighted(W, H, C); den = mx.maximum(hweighted(C, H), 1e-20)
    return Q, mx.maximum(num / den, 1e-12)
