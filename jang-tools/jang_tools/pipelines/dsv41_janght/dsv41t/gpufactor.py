"""Batched GPU factorization for the JANGT encoder (INTERNAL, 2026-10-24).

The encoder needs, per expert, U = upper triangular with U^T U = H^-1, and the block-LDL feedback
T[b0:b1, b1:] = U[b0:b1, b0:b1]^-1 U[b0:b1, b1:] (block 32 gate/up, 16 down). n05.hess_cpu.upper_factor computes U as
one Cholesky of the order-reversed matrix plus a triangular inverse in float64 LAPACK. That takes ~1 s per 5120^2 expert
on the m5-max CPU, and it made the DSV4.1 encode CPU-bound at ~1.8 s/expert.
Here the same math runs as batched float32 MLX matmuls:
  A = P H P (P = reversal); blocked right-looking Cholesky A = L L^T (diagonal nb x nb blocks factored on the CPU in
  float64, TRSM + SYRK updates on the GPU); blocked lower-triangular inverse Li = L^-1; U = P Li P.
Run from the MAIN thread only (MLX is not used from the encoder's worker threads). Validated against upper_factor
(test in __main__).
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx

NB = 256


def _chol_inv_blocks(blocks: np.ndarray):
    """blocks [B, nb, nb] float64 SPD -> (L lower, L^-1) float64."""
    L = np.linalg.cholesky(blocks)
    I = np.broadcast_to(np.eye(blocks.shape[-1]), blocks.shape)
    Linv = np.linalg.solve(L, I)
    return L, Linv


def upper_factor_batch(H: mx.array, nb: int = NB) -> mx.array:
    """H [B, n, n] float32 SPD (damped) -> U [B, n, n] float32 upper with U^T U = H^-1 (n % nb == 0)."""
    B, n, _ = H.shape
    assert n % nb == 0, (n, nb)
    rev = mx.arange(n - 1, -1, -1)
    A = mx.take(mx.take(H, rev, axis=1), rev, axis=2)
    nbk = n // nb
    Lcols = []                                   # column blocks of L: Lcols[k] = L[:, k*nb:, k*nb:(k+1)*nb]
    for k in range(nbk):
        s, e = k * nb, (k + 1) * nb
        Akk = np.array(A[:, :nb, :nb]).astype(np.float64)     # A is the trailing matrix (starts at s)
        Lkk, Lkk_inv = _chol_inv_blocks(Akk)
        Lkk_m = mx.array(Lkk.astype(np.float32))
        if e < n:
            Lik = A[:, nb:, :nb] @ mx.array(Lkk_inv.transpose(0, 2, 1).astype(np.float32))   # [B, n-e, nb]
            A = A[:, nb:, nb:] - Lik @ Lik.transpose(0, 2, 1)
            Lcols.append(mx.concatenate([Lkk_m, Lik], axis=1))
            mx.eval(A, Lcols[-1])
        else:
            Lcols.append(Lkk_m)
    # Li = L^-1 (lower), block rows: Li_ii = L_ii^-1, Li_ij = -L_ii^-1 sum_{j<=m<i} L_im Li_mj
    Lrow = []                                     # Lrow[i] = L[:, i-block row, :i*nb]
    Linv_rows = []                                # Linv_rows[i] = Li[:, i-block row, :(i+1)*nb]
    for i in range(nbk):
        s, e = i * nb, (i + 1) * nb
        Lii = np.array(Lcols[i][:, :nb, :]).astype(np.float64)
        Lii_inv = mx.array(np.linalg.solve(Lii, np.broadcast_to(np.eye(nb), Lii.shape)).astype(np.float32))
        if i == 0:
            Linv_rows.append(Lii_inv)
        else:
            Li_row_L = mx.concatenate([Lcols[k][:, (i - k) * nb:(i - k + 1) * nb, :] for k in range(i)], axis=2)   # L[i, :s]
            Li_prev = mx.concatenate([mx.pad(Linv_rows[k], [(0, 0), (0, 0), (0, s - (k + 1) * nb)]) for k in range(i)], axis=1)  # Li[:s, :s]
            X = Li_row_L @ Li_prev                                                          # [B, nb, s]
            Linv_rows.append(mx.concatenate([-(Lii_inv @ X), Lii_inv], axis=2))
        mx.eval(Linv_rows[-1])
    Li = mx.concatenate([mx.pad(r, [(0, 0), (0, 0), (0, n - r.shape[2])]) for r in Linv_rows], axis=1)
    U = mx.take(mx.take(Li, rev, axis=1), rev, axis=2)
    mx.eval(U)
    return U


def ldl_feedback_batch(U: mx.array, block: int) -> mx.array:
    """T [B, n, n] with T[b0:b1, b1:] = U_bb^-1 U[b0:b1, b1:] (other entries 0), as moe_encode.ldl_feedback."""
    B, n, _ = U.shape
    nbk = n // block
    Ub = U.reshape(B, nbk, block, n)
    diag = np.stack([np.array(Ub[:, k, :, k * block:(k + 1) * block]).astype(np.float64) for k in range(nbk)], axis=1)   # [B,nbk,b,b]
    inv = mx.array(np.linalg.solve(diag, np.broadcast_to(np.eye(block), diag.shape)).astype(np.float32))
    T = (inv @ Ub).reshape(B, n, n)
    cols = mx.arange(n)[None, :]
    rows_blockend = ((mx.arange(n) // block + 1) * block)[:, None]
    T = mx.where(cols >= rows_blockend, T, 0.0)
    mx.eval(T)
    return T


if __name__ == "__main__":
    import os, sys, time
    sys.path.insert(0, os.path.expanduser("./work"))
    from n05.hess_cpu import HessStore, upper_factor
    from jang_tools.jangt import moe_encode as ME
    H = HessStore(os.path.expanduser("~/dsv41/capture/hess/L00.safetensors"), "gu")
    Hs = []
    for e in (3, 99):
        C = H.cov(e); C += 0.01 * np.mean(np.diag(C)) * np.eye(C.shape[0]); Hs.append(C)
    Hm = mx.array(np.stack(Hs).astype(np.float32))
    t = time.time(); U = upper_factor_batch(Hm); Tg = ldl_feedback_batch(U, 32); mx.eval(Tg); tg = time.time() - t
    for b, C in enumerate(Hs):
        U0 = upper_factor(C); T0 = ME.ldl_feedback(U0, 32)
        u = np.array(U[b]).astype(np.float64)
        v = np.random.default_rng(0).standard_normal(C.shape[0])
        chk = np.linalg.norm(C @ (u.T @ (u @ v)) - v) / np.linalg.norm(v)
        print(f"expert {b}: |U-U0|/|U0| {np.abs(u - U0).max() / np.abs(U0).max():.2e}  self-check {chk:.2e}  "
              f"|T-T0|/|T0| {np.abs(np.array(Tg[b]) - T0).max() / np.abs(T0).max():.2e}")
    print(f"GPU batch of {len(Hs)}: {tg:.2f}s")
