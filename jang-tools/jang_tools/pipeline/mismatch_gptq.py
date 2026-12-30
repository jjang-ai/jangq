"""Streaming mismatch-corrected sequential GPTQ for JANG Affine and JANGH.

Compensates for accumulated quantization error from preceding layers without
overfitting finite calibration sets by tracking both unmodified full-precision
activations ``X_fp`` and quantized-prefix activations ``X_q`` layer-by-layer:

    H_q = (1 / T) * X_q^T X_q
    C   = (1 / T) * X_q^T (X_fp - X_q)
    D   = (1 / T) * (X_fp - X_q)^T (X_fp - X_q)

The projection ``P = (H_q + damp * I)^-1 C`` decomposes ``X_fp - X_q`` into its
component explainable by ``X_q`` (energy ``tr(C^T P)``) and orthogonal residual.
A closed-form layer-adaptive coefficient

    alpha_L = clip((tr(C^T P) / tr(D)) * max(0, 1 - K_eff / T), 0, alpha_max)

shifts the quantization target ``W_target = W + alpha_L * W @ P^T`` before running
upper-Cholesky sequential rounding under ``H_q``.  Every quantized matrix passes a
strict 3-way dominance guard on the exact mismatched objective
``(1/T) ||X_q Q^T - X_fp W^T||_F^2`` against unshifted GPTQ (``alpha=0``) and RTN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


# Odd-cubic codebook parameters matching JANGH v2 runtime contracts.
CUBIC_PARAMS: dict[int, tuple[float, float]] = {
    2: (0.8929999999999999, 0.05065),
    3: (0.47124999999999995, 0.011599999999999997),
    4: (0.2405, 0.002100000000000002),
    6: (0.10413533834586466, 0.0),
    8: (0.030780075187969925, 0.0),
}


def odd_cubic_codebook(bits: int) -> np.ndarray:
    """Return sorted ascending float32 odd-cubic levels for ``bits in {2, 3, 4}``."""
    al, be = CUBIC_PARAMS[bits]
    n = 1 << bits
    u = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    return (u * (al + be * u * u)).astype(np.float32)


def _make_hadamard_matrix(n: int = 32) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H / math.sqrt(n)).astype(np.float32)


_H32_NP = _make_hadamard_matrix(32)
_H32_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_h32(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (device, dtype)
    if key not in _H32_CACHE:
        _H32_CACHE[key] = torch.from_numpy(_H32_NP).to(device=device, dtype=dtype)
    return _H32_CACHE[key]


def h32_torch(x: torch.Tensor) -> torch.Tensor:
    """Self-inverse normalized blockwise Walsh-Hadamard transform (block=32)."""
    shp = x.shape
    if shp[-1] % 32 != 0:
        raise ValueError(f"Last dim {shp[-1]} not divisible by 32")
    xf = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    hm = _get_h32(xf.device, torch.float32)
    return (xf @ hm).reshape(shp)


def h32_both_torch(H: torch.Tensor) -> torch.Tensor:
    """Symmetric blockwise H32 congruence ``R @ H @ R^T``."""
    return h32_torch(h32_torch(H).transpose(-1, -2)).transpose(-1, -2)


@torch.no_grad()
def pack_bitstream_torch(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes ``q (..., K)`` in ``[0, 2^bits - 1]`` to LSB-first uint32."""
    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"Unsupported bits={bits}")
    *lead, K = q.shape
    if K % 32 != 0:
        raise ValueError(f"K={K} must be a multiple of 32")
    g = q.to(dtype=torch.int64).reshape(*lead, K // 32, 32)
    words = []
    for w in range(bits):
        acc = torch.zeros(g.shape[:-1], dtype=torch.int64, device=q.device)
        for j in range(32):
            start = j * bits
            end = start + bits
            if end <= w * 32 or start >= (w + 1) * 32:
                continue
            off = start - w * 32
            v = g[..., j]
            if off >= 0:
                acc |= v << off
            else:
                acc |= v >> (-off)
        words.append(acc & 0xFFFFFFFF)
    out_i64 = torch.stack(words, dim=-1).reshape(*lead, K * bits // 32)
    return out_i64.to(dtype=torch.uint32).contiguous()


def unpack_bitstream_np(p: np.ndarray, bits: int, K: int) -> np.ndarray:
    """Unpack LSB-first uint32 bitstream ``(..., K*bits//32)`` to uint8 ``(..., K)``."""
    *lead, W = p.shape
    if W != K * bits // 32:
        raise ValueError(f"Expected packed width {K * bits // 32}, got {W}")
    g = p.astype(np.uint32, copy=False).reshape(*lead, K // 32, bits)
    mask = np.uint32((1 << bits) - 1)
    vals = []
    for j in range(32):
        start = j * bits
        w, off = divmod(start, 32)
        v = g[..., w] >> np.uint32(off)
        if off + bits > 32:
            v = v | (g[..., w + 1] << np.uint32(32 - off))
        vals.append((v & mask).astype(np.uint8))
    return np.ascontiguousarray(np.stack(vals, axis=-1).reshape(*lead, K))


@torch.no_grad()
def _fit_group_mse_scale_bias(
    wg: torch.Tensor,
    bits: int,
    scale_dtype: torch.dtype,
    *,
    n_grid: int = 16,
    ls_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit per-group ``(scale, bias)`` via symmetric MSE-clipping + closed-form LS refit.

    Input ``wg`` has shape ``(..., group_size)``; returns ``(s_q, b_q)`` of shape ``(...,)``
    in ``scale_dtype``, strictly dominating plain min/max RTN on every group.
    """
    n_bins = float((1 << bits) - 1)
    wf = wg.float()
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    mid = 0.5 * (w_min + w_max)
    half = 0.5 * (w_max - w_min)

    span0 = w_max - w_min
    s0 = torch.where(span0 > 0, span0 / n_bins, torch.ones_like(span0)).to(scale_dtype)
    b0 = w_min.to(scale_dtype)
    s0_f = s0.float().clamp_min(1e-12)
    b0_f = b0.float()
    q0 = torch.round((wf - b0_f) / s0_f).clamp(0.0, n_bins)
    best_err = (wf - (q0 * s0_f + b0_f)).pow(2).sum(dim=-1, keepdim=True)
    best_s = s0
    best_b = b0

    start = 0.72 if bits <= 3 else (0.80 if bits == 4 else 0.90)
    best_lo = w_min.clone()
    best_hi = w_max.clone()
    best_grid_err = best_err.clone()
    for shrink in torch.linspace(start, 1.0, n_grid, device=wf.device):
        lo = mid - shrink * half
        hi = mid + shrink * half
        sc = ((hi - lo) / n_bins).clamp_min(1e-12)
        q = torch.round((wf - lo) / sc).clamp(0.0, n_bins)
        err = (wf - (q * sc + lo)).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_grid_err
        best_grid_err = torch.where(better, err, best_grid_err)
        best_lo = torch.where(better, lo, best_lo)
        best_hi = torch.where(better, hi, best_hi)

    sc = ((best_hi - best_lo) / n_bins).clamp_min(1e-12)
    bi = best_lo
    for _ in range(ls_iters):
        q = torch.round((wf - bi) / sc).clamp(0.0, n_bins)
        qm = q.mean(dim=-1, keepdim=True)
        wm = wf.mean(dim=-1, keepdim=True)
        dq_c = q - qm
        dw_c = wf - wm
        var_q = (dq_c * dq_c).sum(dim=-1, keepdim=True)
        cov = (dq_c * dw_c).sum(dim=-1, keepdim=True)
        sc_new = torch.where(var_q > 1e-12, cov / var_q.clamp_min(1e-12), sc).clamp_min(1e-12)
        bi_new = wm - sc_new * qm
        sc, bi = sc_new, bi_new

    s_cand = sc.to(scale_dtype)
    b_cand = bi.to(scale_dtype)
    sf_c = s_cand.float().clamp_min(1e-12)
    bf_c = b_cand.float()
    q_c = torch.round((wf - bf_c) / sf_c).clamp(0.0, n_bins)
    err_c = (wf - (q_c * sf_c + bf_c)).pow(2).sum(dim=-1, keepdim=True)

    use_cand = torch.isfinite(err_c) & (err_c < best_err)
    final_s = torch.where(use_cand, s_cand, best_s).squeeze(-1)
    final_b = torch.where(use_cand, b_cand, best_b).squeeze(-1)
    return final_s, final_b


@torch.no_grad()
def affine_mse_clip_torch(
    W: torch.Tensor,
    bits: int,
    group_size: int = 64,
    scale_dtype: torch.dtype = torch.float16,
    *,
    n_grid: int = 16,
    ls_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MSE-clipped + least-squares refit affine quantization returning ``(q_u8, scales, biases, dq_f32)``."""
    N, K = W.shape
    if K % group_size != 0:
        raise ValueError(f"K={K} not divisible by group_size={group_size}")
    G = K // group_size
    n_bins = (1 << bits) - 1
    wg = W.float().reshape(N, G, group_size)
    s_q, b_q = _fit_group_mse_scale_bias(wg, bits, scale_dtype, n_grid=n_grid, ls_iters=ls_iters)
    s_f = s_q.float().clamp_min(1e-12)
    b_f = b_q.float()
    q_f = torch.round((wg - b_f.unsqueeze(-1)) / s_f.unsqueeze(-1)).clamp(0, n_bins)
    dq = (q_f * s_f.unsqueeze(-1) + b_f.unsqueeze(-1)).reshape(N, K)
    return q_f.to(torch.uint8).reshape(N, K), s_q, b_q, dq


@torch.no_grad()
def blend_variance_scale_torch(
    ww: torch.Tensor,
    wc: torch.Tensor,
    qq: torch.Tensor,
    gamma: float = 0.5,
) -> torch.Tensor:
    """Exact H-metric scale factor blending MSE-optimal (``wc/qq``) and exact variance-preserving (``sqrt(ww/qq)``).

    Fixes the ``1 / cos^2(theta)`` variance overshoot of ``ww / wq`` at 1-2 bits:
    ``s_var = sqrt(ww / qq)`` achieves exact ``||s_var * q||_H^2 == ||w||_H^2`` (1.000x output variance).
    """
    qq_s = qq.clamp_min(1e-20)
    s_mse = torch.where(qq > 1e-20, wc / qq_s, torch.ones_like(qq)).clamp(0.5, 2.0)
    s_var = torch.where((qq > 1e-20) & (ww > 0.0), torch.sqrt((ww / qq_s).clamp_min(1e-20)), s_mse).clamp(0.5, 2.0)
    g = float(max(0.0, min(1.0, gamma)))
    f = (1.0 - g) * s_mse + g * s_var
    return torch.where(torch.isfinite(f), f, torch.ones_like(f)).clamp(0.5, 2.0)


@torch.no_grad()
def jangh_als_rtn_torch(
    W: torch.Tensor,
    bits: int = 2,
    *,
    iters: int = 6,
    unit_gain: bool = True,
    scale_gamma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast bucketized H32 odd-cubic ALS quantization returning ``(q_u8, scales_f32, unit_gain_f32)``."""
    cb = torch.from_numpy(odd_cubic_codebook(bits)).to(device=W.device, dtype=torch.float32)
    bnd = 0.5 * (cb[1:] + cb[:-1])
    wr = h32_torch(W.float())
    s = torch.sqrt((wr * wr).mean(dim=-1, keepdim=True)).clamp_min(1e-12)
    for _ in range(max(1, iters)):
        q = torch.bucketize(wr / s, bnd)
        c = cb[q]
        num = (wr * c).sum(dim=-1, keepdim=True)
        den = (c * c).sum(dim=-1, keepdim=True).clamp_min(1e-20)
        s = (num / den).clamp_min(1e-12)
    q = torch.bucketize(wr / s, bnd).to(torch.uint8)
    s_1d = s.squeeze(-1)
    if unit_gain:
        dq = cb[q.long()] * s_1d.unsqueeze(-1)
        ww = (wr * wr).sum(dim=-1)
        wc = (wr * dq).sum(dim=-1)
        qq = (dq * dq).sum(dim=-1)
        ug = blend_variance_scale_torch(ww, wc, qq, gamma=scale_gamma)
    else:
        ug = torch.ones_like(s_1d)
    return q, s_1d * ug, ug


@torch.no_grad()
def affine_rtn_raw_torch(
    W: torch.Tensor,
    bits: int,
    group_size: int = 64,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MLX-identical affine RTN returning ``(q_u8, scales, biases, dq_f32)``."""
    N, K = W.shape
    if K % group_size != 0:
        raise ValueError(f"K={K} not divisible by group_size={group_size}")
    G = K // group_size
    n_bins = (1 << bits) - 1
    wg = W.float().reshape(N, G, group_size)
    w_min = wg.amin(dim=-1)
    w_max = wg.amax(dim=-1)
    span = w_max - w_min
    scale = torch.where(span > 0, span / n_bins, torch.ones_like(span))
    s_q = scale.to(scale_dtype)
    b_q = w_min.to(scale_dtype)
    s_f = s_q.float().clamp_min(1e-12)
    b_f = b_q.float()
    q_f = torch.round((wg - b_f.unsqueeze(-1)) / s_f.unsqueeze(-1)).clamp(0, n_bins)
    dq = (q_f * s_f.unsqueeze(-1) + b_f.unsqueeze(-1)).reshape(N, K)
    return q_f.to(torch.uint8).reshape(N, K), s_q, b_q, dq


@torch.no_grad()
def affine_dequant_torch(
    packed_u32: np.ndarray | torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int = 64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Dequantize packed affine tensors to float32 ``(N, K)``."""
    dev = device or scales.device
    p_np = packed_u32.detach().cpu().numpy() if isinstance(packed_u32, torch.Tensor) else packed_u32
    N, G = scales.shape
    K = G * group_size
    q = torch.from_numpy(unpack_bitstream_np(p_np, bits, K)).to(device=dev, dtype=torch.float32)
    s = scales.to(device=dev, dtype=torch.float32).unsqueeze(-1)
    b = biases.to(device=dev, dtype=torch.float32).unsqueeze(-1)
    return (q.reshape(N, G, group_size) * s + b).reshape(N, K)


@dataclass
class MismatchStats:
    """Finalized streaming statistics for one linear input group."""

    H_q: torch.Tensor  # (K, K) float32 symmetric covariance E[X_q^T X_q]
    C: torch.Tensor  # (K, K) float32 cross-covariance E[X_q^T (X_fp - X_q)]
    D: torch.Tensor  # (K, K) float32 mismatch covariance E[(X_fp - X_q)^T (X_fp - X_q)]
    absmax: Optional[torch.Tensor] = None  # (K,) float32 max(|X_q|)
    mean_sq: Optional[torch.Tensor] = None  # (K,) float32 diag(H_q)
    num_tokens: int = 0

    def __post_init__(self) -> None:
        diag = torch.diagonal(self.H_q.float()).clamp_min(0.0)
        if self.mean_sq is None:
            self.mean_sq = diag.clone()
        if self.absmax is None:
            self.absmax = torch.sqrt(diag).clone()
        if self.num_tokens <= 0:
            self.num_tokens = max(int(self.H_q.shape[-1]) * 4, 2048)


class StreamingMismatchAccumulator:
    """Bounded-memory FP64 accumulator for ``(X_q, X_fp)`` activation pairs.

    Accumulates ``H_q``, ``C``, and ``D`` incrementally across mini-batches so
    full calibration activations never need to sit in RAM simultaneously.
    """

    def __init__(self, width: int, device: torch.device | str = "cpu") -> None:
        self.width = int(width)
        self.device = torch.device(device)
        self._H_q = torch.zeros((self.width, self.width), device=self.device, dtype=torch.float64)
        self._C = torch.zeros((self.width, self.width), device=self.device, dtype=torch.float64)
        self._D = torch.zeros((self.width, self.width), device=self.device, dtype=torch.float64)
        self._amax = torch.zeros((self.width,), device=self.device, dtype=torch.float32)
        self.num_tokens = 0

    @torch.no_grad()
    def update(self, x_q: torch.Tensor, x_fp: Optional[torch.Tensor] = None) -> None:
        """Accumulate one batch of quantized-prefix inputs ``x_q`` and optional FP inputs ``x_fp``."""
        xq = x_q.reshape(-1, self.width).to(device=self.device, dtype=torch.float32)
        n = int(xq.shape[0])
        if n == 0:
            return
        self._H_q.add_((xq.T @ xq).to(dtype=torch.float64))
        torch.maximum(self._amax, xq.abs().amax(dim=0), out=self._amax)
        if x_fp is not None:
            xf = x_fp.reshape(-1, self.width).to(device=self.device, dtype=torch.float32)
            if xf.shape[0] != n:
                raise ValueError(f"Token count mismatch: x_q={n}, x_fp={xf.shape[0]}")
            diff = xf - xq
            self._C.add_((xq.T @ diff).to(dtype=torch.float64))
            self._D.add_((diff.T @ diff).to(dtype=torch.float64))
        self.num_tokens += n

    @torch.no_grad()
    def finalize(self) -> MismatchStats:
        n = float(max(self.num_tokens, 1))
        H_q = (0.5 * (self._H_q + self._H_q.T) / n).to(dtype=torch.float32)
        C = (self._C / n).to(dtype=torch.float32)
        D = (0.5 * (self._D + self._D.T) / n).to(dtype=torch.float32)
        return MismatchStats(
            H_q=H_q,
            C=C,
            D=D,
            absmax=self._amax.clone(),
            mean_sq=torch.diagonal(H_q).clone(),
            num_tokens=self.num_tokens,
        )


@torch.no_grad()
def transform_mismatch_stats(stats: MismatchStats, scales: np.ndarray | torch.Tensor) -> MismatchStats:
    """Transform ``(H_q, C, D, absmax, mean_sq)`` analytically under ``x' = x / s``.

    Preserves exact quadratic and cross-covariance equivalence when channel smoothing
    is combined with mismatch-corrected sequential quantization.
    """
    dev = stats.H_q.device
    s = (
        scales.to(device=dev, dtype=torch.float32)
        if isinstance(scales, torch.Tensor)
        else torch.as_tensor(scales, device=dev, dtype=torch.float32)
    )
    inv_s = 1.0 / s.clamp_min(1e-12)
    outer = inv_s.unsqueeze(1) * inv_s.unsqueeze(0)
    H_q_t = 0.5 * ((stats.H_q * outer) + (stats.H_q * outer).T)
    C_t = stats.C * outer
    D_t = 0.5 * ((stats.D * outer) + (stats.D * outer).T)
    return MismatchStats(
        H_q=H_q_t,
        C=C_t,
        D=D_t,
        absmax=stats.absmax * inv_s,
        mean_sq=torch.diagonal(H_q_t).clone(),
        num_tokens=stats.num_tokens,
    )


@torch.no_grad()
def factorize_damped_hessian(
    H: torch.Tensor,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(L, Hinv, U)`` for ``H_d = H + damp * mean(diag(H)) * I``.

    Uses IEEE FP32 first with automatic FP64 fallback if ill-conditioned.
    Returns float32 ``(L_lower, Hinv, U_upper)`` where ``H_d = L L^T`` and ``Hinv = U^T U``.
    """
    K = H.shape[-1]
    orig_device = H.device
    work_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
    H_work = H.to(device=work_device)
    diag_idx = torch.arange(K, device=work_device)

    # Exact O(K) fast-path for diagonal / identity Hessians (e.g. calibration-free encoding):
    # avoids O(K^3) Cholesky completely and yields identical (L, Hinv, U).
    diag_only = torch.diagonal(H_work).float()
    if float((H_work.float() - torch.diag(diag_only)).abs().amax().item()) <= 1e-10:
        mean_diag = diag_only.mean().clamp_min(1e-12)
        d = (diag_only + damp * mean_diag).clamp_min(1e-12)
        L_d = torch.diag(torch.sqrt(d)).to(device=orig_device, dtype=torch.float32)
        Hinv_d = torch.diag(1.0 / d).to(device=orig_device, dtype=torch.float32)
        U_d = torch.diag(torch.rsqrt(d)).to(device=orig_device, dtype=torch.float32)
        return L_d, Hinv_d, U_d

    for dtype in (torch.float32, torch.float64):
        Hd = H_work.to(dtype=dtype)
        Hd = 0.5 * (Hd + Hd.T)
        mean_diag = torch.diagonal(Hd).mean().clamp_min(1e-12)
        cur_damp = damp
        L = None
        for _ in range(8):
            mat = Hd.clone()
            mat[diag_idx, diag_idx] += cur_damp * mean_diag
            try:
                L = torch.linalg.cholesky(mat)
                break
            except RuntimeError:
                cur_damp *= 2.0
        if L is None:
            continue
        # Compute Hinv = L^-T L^-1 via triangular solve (avoids Accelerate spotri_ crashes on macOS)
        eye = torch.eye(K, device=work_device, dtype=dtype)
        Linv = torch.linalg.solve_triangular(L, eye, upper=False)
        Hinv = Linv.T @ Linv
        Hinv = 0.5 * (Hinv + Hinv.T)
        try:
            U = torch.linalg.cholesky(Hinv, upper=True)
        except RuntimeError:
            continue
        if torch.isfinite(U).all() and torch.isfinite(Hinv).all():
            return (
                L.float().to(device=orig_device),
                Hinv.float().to(device=orig_device),
                U.float().to(device=orig_device),
            )
    raise RuntimeError(f"Cholesky factorization failed in FP32 and FP64 (K={K})")


@torch.no_grad()
def compute_mismatch_context(
    stats: MismatchStats,
    *,
    damp: float = 0.01,
    alpha_max: float = 1.0,
    alpha_override: Optional[float] = None,
) -> dict:
    """Precompute shared damped inverse Hessian, geometric projection ``P``, and adaptive ``alpha``."""
    L, Hinv, U = factorize_damped_hessian(stats.H_q, damp=damp)
    C = stats.C.to(device=Hinv.device, dtype=torch.float32)
    D = stats.D.to(device=Hinv.device, dtype=torch.float32)
    H_q = stats.H_q.to(device=Hinv.device, dtype=torch.float32)

    P = Hinv @ C  # (K, K): least-squares projection of (X_fp - X_q) onto X_q
    e_par = float(torch.sum(C * P).clamp_min(0.0).item())
    e_tot = float(torch.diagonal(D).sum().clamp_min(0.0).item())
    k_eff = float(torch.sum(H_q * Hinv).clamp_min(0.0).item())
    sample_shrink = max(0.0, 1.0 - k_eff / float(max(stats.num_tokens, 1)))

    if alpha_override is not None:
        alpha = float(max(0.0, min(alpha_max, alpha_override)))
    elif e_tot <= 1e-20:
        alpha = 0.0
    else:
        ratio = min(1.0, max(0.0, e_par / (e_tot + 1e-20)))
        alpha = float(max(0.0, min(alpha_max, ratio * sample_shrink)))

    return {
        "H_q": H_q,
        "C": C,
        "D": D,
        "L": L,
        "Hinv": Hinv,
        "U": U,
        "P": P,
        "alpha": alpha,
        "e_parallel": e_par,
        "e_total": e_tot,
        "k_eff": k_eff,
        "sample_shrink": sample_shrink,
    }


@torch.no_grad()
def mismatch_objective_loss(
    Q: torch.Tensor,
    W: torch.Tensor,
    H_q: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    *,
    row_chunk: int = 1024,
) -> float:
    """Exact ``(1/T) ||X_q Q^T - X_fp W^T||_F^2`` from streaming covariances ``(H_q, C, D)``."""
    dW = (Q - W).float()
    Wf = W.float()
    N = Wf.shape[0]
    total = 0.0
    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        dw = dW[r0:r1]
        w = Wf[r0:r1]
        term_q = ((dw @ H_q) * dw).sum()
        term_c = ((dw @ C) * w).sum()
        term_d = ((w @ D) * w).sum()
        total += float((term_q - 2.0 * term_c + term_d).item())
    return max(total, 0.0)


@torch.no_grad()
def _run_affine_gptq_core(
    W_target: torch.Tensor,
    U: torch.Tensor,
    bits: int,
    group_size: int,
    block_size: int,
    scale_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run blocked upper-Cholesky affine GPTQ on ``W_target``, returning ``(Q_u8, S, B, DQ)``."""
    device = W_target.device
    N, K = W_target.shape
    G = K // group_size
    n_bins = (1 << bits) - 1

    Wc = W_target.clone()
    Q_codes = torch.empty((N, K), device=device, dtype=torch.uint8)
    DQ = torch.empty((N, K), device=device, dtype=torch.float32)
    S_out = torch.empty((N, G), device=device, dtype=scale_dtype)
    B_out = torch.empty((N, G), device=device, dtype=scale_dtype)

    for b0 in range(0, K, block_size):
        b1 = min(b0 + block_size, K)
        bw = b1 - b0
        Wb = Wc[:, b0:b1].clone()
        Ub = U[b0:b1, b0:b1]
        inv_u = (1.0 / Ub.diagonal().clamp_min(1e-12)).tolist()
        Eb = torch.empty((N, bw), device=device, dtype=torch.float32)

        for j in range(bw):
            col = b0 + j
            if col % group_size == 0:
                g_idx = col // group_size
                g_end = min(j + group_size, bw)
                wg = Wb[:, j:g_end]
                if bits <= 4:
                    s_q, b_q = _fit_group_mse_scale_bias(wg, bits, scale_dtype, n_grid=12, ls_iters=1)
                else:
                    w_min = wg.amin(dim=-1)
                    w_max = wg.amax(dim=-1)
                    span = w_max - w_min
                    scale = torch.where(span > 0, span / n_bins, torch.ones_like(span))
                    s_q = scale.to(scale_dtype)
                    b_q = w_min.to(scale_dtype)
                S_out[:, g_idx] = s_q
                B_out[:, g_idx] = b_q
                cur_s = s_q.float().clamp_min(1e-12)
                cur_inv_s = 1.0 / cur_s
                cur_b = b_q.float()

            w_col = Wb[:, j]
            q_col = torch.round((w_col - cur_b) * cur_inv_s).clamp_(0, n_bins)
            dq_col = q_col * cur_s + cur_b
            Q_codes[:, col] = q_col.to(torch.uint8)
            DQ[:, col] = dq_col
            err_col = (w_col - dq_col) * inv_u[j]
            Eb[:, j] = err_col
            if j + 1 < bw:
                Wb[:, j + 1 :].addr_(err_col, Ub[j, j + 1 :], alpha=-1.0)

        if b1 < K:
            Wc[:, b1:].addmm_(Eb, U[b0:b1, b1:], alpha=-1.0)

    return Q_codes, S_out, B_out, DQ


@torch.no_grad()
def affine_stage1_int8_crest(
    scales: torch.Tensor,
    biases: torch.Tensor,
    row_rms: torch.Tensor,
    bits: int,
) -> dict[str, float]:
    """Compute exact Apple Silicon INT8-NAX Stage-1 row-normalized crest factor from ``(scales, biases)``.

    Mirrors the runtime Stage-1 scan ``rmax = max_g max(|b_g|, |b_g + maxQ * s_g|)`` so
    quantization pipelines can detect and prevent single-group row-scale blowup directly.
    """
    sc = scales.float()
    bi = biases.float()
    max_q = float((1 << bits) - 1)
    grp_peak = torch.maximum(bi.abs(), (bi + max_q * sc).abs())
    rmax = grp_peak.amax(dim=-1)
    crest = rmax / row_rms.to(device=rmax.device, dtype=torch.float32).clamp_min(1e-12)
    flat = crest.reshape(-1)
    return {
        "p50": float(torch.median(flat).item()),
        "p95": float(torch.quantile(flat, 0.95).item()),
        "max": float(flat.max().item()),
    }


@torch.no_grad()
def _refine_affine_scales_hessian(
    Q_codes: torch.Tensor,
    W_ref: torch.Tensor,
    H_diag: torch.Tensor,
    s_cur: torch.Tensor,
    b_cur: torch.Tensor,
    group_size: int,
    scale_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form weighted least-squares (scale, bias) refit for fixed affine integer codes.

    Inspired by FOCUS coupled-relaxation / dual-granularity scale refinement: given discrete
    GPTQ codes ``Q``, solves the exact Hessian-diagonal-weighted 2x2 normal equation per group
    minimizing ``sum_{j in g} h_j (s * q_j + b - w_j)^2`` and quantizes ``(s, b)`` to ``scale_dtype``.
    """
    N, K = W_ref.shape
    G = K // group_size
    qf = Q_codes.float().reshape(N, G, group_size)
    wf = W_ref.float().reshape(N, G, group_size)
    hg = H_diag.float().clamp_min(1e-12).reshape(1, G, group_size)

    sw = hg.sum(dim=-1)  # (1, G)
    sq = (hg * qf).sum(dim=-1)  # (N, G)
    sq2 = (hg * qf * qf).sum(dim=-1)
    swq = (hg * wf * qf).sum(dim=-1)
    sww = (hg * wf).sum(dim=-1)

    det = sw * sq2 - sq * sq
    s_opt = (sw * swq - sq * sww) / det.clamp_min(1e-20)
    b_opt = (sww - s_opt * sq) / sw.clamp_min(1e-20)

    valid = (det > 1e-14) & torch.isfinite(s_opt) & torch.isfinite(b_opt) & (s_opt > 1e-12)
    s_new = torch.where(valid, s_opt.to(scale_dtype), s_cur)
    b_new = torch.where(valid, b_opt.to(scale_dtype), b_cur)

    dq_old = qf * s_cur.float().unsqueeze(-1) + b_cur.float().unsqueeze(-1)
    dq_new = qf * s_new.float().unsqueeze(-1) + b_new.float().unsqueeze(-1)
    err_old = (hg * (dq_old - wf).pow(2)).sum(dim=-1)
    err_new = (hg * (dq_new - wf).pow(2)).sum(dim=-1)
    take = torch.isfinite(err_new) & (err_new < err_old)
    s_out = torch.where(take, s_new, s_cur)
    b_out = torch.where(take, b_new, b_cur)
    dq_out = (qf * s_out.float().unsqueeze(-1) + b_out.float().unsqueeze(-1)).reshape(N, K)
    return s_out, b_out, dq_out


@torch.no_grad()
def affine_mismatch_gptq(
    W: torch.Tensor,
    stats: MismatchStats,
    *,
    bits: int,
    group_size: int = 64,
    damp: float = 0.01,
    block_size: int = 128,
    scale_dtype: torch.dtype = torch.bfloat16,
    ctx: Optional[dict] = None,
    alpha_max: float = 1.0,
    alpha_override: Optional[float] = None,
    max_int8_crest: Optional[float] = 16.0,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, dict]:
    """Mismatch-corrected full-Hessian affine GPTQ with 3-way dominance + Mac INT8 NAX crest guard.

    Compares RTN, MSE-Clip+LS, unshifted GPTQ (``alpha=0``), and mismatch-shifted GPTQ (``alpha_L``)
    on the exact mismatched output objective ``(1/T) ||X_q Q^T - X_fp W^T||_F^2`` while rejecting
    any GPTQ candidate whose Stage-1 INT8-NAX row crest spikes above ``max(max_int8_crest, 1.15 * base)``.
    """
    if ctx is None:
        ctx = compute_mismatch_context(
            stats, damp=damp, alpha_max=alpha_max, alpha_override=alpha_override
        )
    device = ctx["H_q"].device
    W32 = W.to(device=device, dtype=torch.float32)
    row_rms = torch.sqrt((W32 * W32).mean(dim=-1)).clamp_min(1e-12)
    H_q, C, D, U, P = ctx["H_q"], ctx["C"], ctx["D"], ctx["U"], ctx["P"]
    alpha = float(ctx["alpha"]) if alpha_override is None else float(alpha_override)

    # Energy baseline E[||X_fp W^T||^2] = tr(W (H_q + C + C^T + D) W^T)
    H_fp = H_q + C + C.T + D
    base_energy = max(float(((W32 @ H_fp) * W32).sum().item()), 1e-20)

    # Candidate 1: Best of plain RTN and MSE-Clip+LS RTN on original W
    rtn_q, rtn_s, rtn_b, rtn_dq = affine_rtn_raw_torch(W32, bits, group_size, scale_dtype=scale_dtype)
    loss_rtn_raw = mismatch_objective_loss(rtn_dq, W32, H_q, C, D)
    del rtn_dq
    mse_q, mse_s, mse_b, mse_dq = affine_mse_clip_torch(W32, bits, group_size, scale_dtype=scale_dtype)
    loss_mse_rtn = mismatch_objective_loss(mse_dq, W32, H_q, C, D)
    del mse_dq

    # Candidate 2: Unshifted GPTQ (alpha = 0)
    g0_q, g0_s, g0_b, g0_dq = _run_affine_gptq_core(W32, U, bits, group_size, block_size, scale_dtype)
    loss_g0 = mismatch_objective_loss(g0_dq, W32, H_q, C, D)
    del g0_dq

    if math.isfinite(loss_mse_rtn) and loss_mse_rtn < loss_rtn_raw:
        loss_rtn = loss_mse_rtn
        best_sel = "MSE_RTN"
        best_loss = loss_mse_rtn
        best_q, best_s, best_b = mse_q, mse_s, mse_b
    else:
        loss_rtn = loss_rtn_raw
        best_sel = "RTN"
        best_loss = loss_rtn_raw
        best_q, best_s, best_b = rtn_q, rtn_s, rtn_b

    base_crest = affine_stage1_int8_crest(best_s, best_b, row_rms, bits)
    crest_cap = (
        max(float(max_int8_crest), base_crest["p95"] * 1.15)
        if (max_int8_crest is not None and max_int8_crest > 0)
        else float("inf")
    )
    best_crest = base_crest

    if math.isfinite(loss_g0) and loss_g0 < best_loss:
        g0_crest = affine_stage1_int8_crest(g0_s, g0_b, row_rms, bits)
        if g0_crest["p95"] <= crest_cap:
            best_sel = "GPTQ"
            best_loss = loss_g0
            best_q, best_s, best_b = g0_q, g0_s, g0_b
            best_crest = g0_crest

    # Candidate 3: Mismatch-corrected GPTQ (W_target = W + alpha * W @ P^T)
    loss_mm = loss_g0
    if alpha > 1e-6:
        W_tgt = W32 + alpha * (W32 @ P.T)
        mm_q, mm_s, mm_b, mm_dq = _run_affine_gptq_core(W_tgt, U, bits, group_size, block_size, scale_dtype)
        loss_mm = mismatch_objective_loss(mm_dq, W32, H_q, C, D)
        del mm_dq, W_tgt
        if math.isfinite(loss_mm) and loss_mm < best_loss:
            mm_crest = affine_stage1_int8_crest(mm_s, mm_b, row_rms, bits)
            if mm_crest["p95"] <= crest_cap:
                best_sel = "MISMATCH_GPTQ"
                best_loss = loss_mm
                best_q, best_s, best_b = mm_q, mm_s, mm_b
                best_crest = mm_crest

    # Post-rounding Hessian-weighted closed-form scale/bias refinement (FOCUS-style)
    # Strictly accepted only if exact mismatch loss improves AND INT8 crest stays capped.
    if bits <= 4:
        W_ref_scale = (W32 + alpha * (W32 @ P.T)) if best_sel == "MISMATCH_GPTQ" else W32
        h_diag = torch.diagonal(H_q).clamp_min(1e-12)
        ref_s, ref_b, ref_dq = _refine_affine_scales_hessian(
            best_q, W_ref_scale, h_diag, best_s, best_b, group_size, scale_dtype
        )
        loss_ref = mismatch_objective_loss(ref_dq, W32, H_q, C, D)
        del ref_dq
        if math.isfinite(loss_ref) and loss_ref < best_loss:
            ref_crest = affine_stage1_int8_crest(ref_s, ref_b, row_rms, bits)
            if ref_crest["p95"] <= crest_cap:
                best_loss = loss_ref
                best_s, best_b = ref_s, ref_b
                best_crest = ref_crest
                best_sel = f"{best_sel}+SCALE_REFIT"

    packed = pack_bitstream_torch(best_q, bits).cpu().numpy()
    report = {
        "selected": best_sel,
        "bits": bits,
        "group_size": group_size,
        "alpha": alpha,
        "rel_mm_loss_rtn": loss_rtn / base_energy,
        "rel_mm_loss_gptq": loss_g0 / base_energy,
        "rel_mm_loss_mismatch_gptq": loss_mm / base_energy,
        "rel_mm_loss_chosen": best_loss / base_energy,
        "mismatch_gain_vs_gptq_pct": (1.0 - best_loss / max(loss_g0, 1e-30)) * 100.0,
        "gain_vs_rtn_pct": (1.0 - best_loss / max(loss_rtn, 1e-30)) * 100.0,
        "int8_crest_p50": round(best_crest["p50"], 3),
        "int8_crest_p95": round(best_crest["p95"], 3),
        "int8_crest_max": round(best_crest["max"], 3),
    }
    return packed, best_s.cpu(), best_b.cpu(), report


@torch.no_grad()
def _jangh_actorder_gptq_core(
    Wr_target: torch.Tensor,
    Wr_orig: torch.Tensor,
    Hp: torch.Tensor,
    U: torch.Tensor,
    perm: torch.Tensor,
    inv_perm: torch.Tensor,
    cb: torch.Tensor,
    block_size: int,
    two_pass: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-pass H-scale-reinitialized act-order JANGH GPTQ in H32-rotated basis, returning ``(Q_nat_u8, scales_f32)``."""
    device = Wr_target.device
    N, K = Wr_target.shape
    Wp = Wr_target[:, perm]
    bnd = 0.5 * (cb[1:] + cb[:-1])

    # Alternating least-squares initial row scale on target
    s_init = torch.sqrt((Wp * Wp).mean(dim=-1, keepdim=True)).clamp_min(1e-12)
    for _ in range(4):
        q0 = torch.bucketize(Wp / s_init, bnd)
        c0 = cb[q0]
        num = (Wp * c0).sum(dim=-1, keepdim=True)
        den = (c0 * c0).sum(dim=-1, keepdim=True).clamp_min(1e-20)
        s_init = (num / den).clamp_min(1e-12)
    s_init = s_init.squeeze(-1)

    def _run_pass(s_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_s = 1.0 / s_vec.clamp_min(1e-12)
        Wc = Wp.clone()
        Q_p = torch.empty((N, K), device=device, dtype=torch.uint8)
        for b0 in range(0, K, block_size):
            b1 = min(b0 + block_size, K)
            bw = b1 - b0
            Wb = Wc[:, b0:b1].clone()
            Ub = U[b0:b1, b0:b1]
            inv_u = (1.0 / Ub.diagonal().clamp_min(1e-12)).tolist()
            Eb = torch.empty((N, bw), device=device, dtype=torch.float32)
            for j in range(bw):
                w_col = Wb[:, j]
                q_col = torch.bucketize(w_col * inv_s, bnd)
                dq_col = cb[q_col] * s_vec
                Q_p[:, b0 + j] = q_col.to(torch.uint8)
                err_col = (w_col - dq_col) * inv_u[j]
                Eb[:, j] = err_col
                if j + 1 < bw:
                    Wb[:, j + 1 :].addr_(err_col, Ub[j, j + 1 :], alpha=-1.0)
            if b1 < K:
                Wc[:, b1:].addmm_(Eb, U[b0:b1, b1:], alpha=-1.0)
        C_p = cb[Q_p.long()]
        num_s = ((Wp @ Hp) * C_p).sum(dim=-1)
        den_s = ((C_p @ Hp) * C_p).sum(dim=-1).clamp_min(1e-20)
        s_opt = (num_s / den_s).clamp_min(1e-12)
        dW = C_p * s_opt.unsqueeze(-1) - Wp
        row_err = ((dW @ Hp) * dW).sum(dim=-1)
        return Q_p, s_opt, row_err

    Q1, s1, err1 = _run_pass(s_init)
    if two_pass:
        Q2, s2, err2 = _run_pass(s1)
        better = torch.isfinite(err2) & (err2 < err1)
        Q_best = torch.where(better.unsqueeze(-1), Q2, Q1)
        s_best = torch.where(better, s2, s1)
    else:
        Q_best, s_best = Q1, s1

    Q_nat = Q_best[:, inv_perm]
    return Q_nat, s_best


@torch.no_grad()
def jangh_mismatch_gptq(
    W: torch.Tensor,
    stats: MismatchStats,
    *,
    bits: int = 2,
    damp: float = 0.01,
    block_size: int = 128,
    unit_gain: bool = True,
    scale_gamma: float = 0.5,
    ctx: Optional[dict] = None,
    alpha_max: float = 1.0,
    alpha_override: Optional[float] = None,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, dict]:
    """Mismatch-corrected 2-pass act-order JANGH (H32 odd-cubic) GPTQ with 3-way dominance guard.

    Returns ``(packed_u32_3d [1,N,K*b//32], scales_f16_2d [1,N], unit_gain_2d [1,N], report)``.
    """
    if ctx is None:
        ctx = compute_mismatch_context(
            stats, damp=damp, alpha_max=alpha_max, alpha_override=alpha_override
        )
    device = ctx["H_q"].device
    W32 = W.to(device=device, dtype=torch.float32)
    N, K = W32.shape
    H_q, C, D, P = ctx["H_q"], ctx["C"], ctx["D"], ctx["P"]
    alpha = float(ctx["alpha"]) if alpha_override is None else float(alpha_override)
    cb = torch.from_numpy(odd_cubic_codebook(bits)).to(device=device, dtype=torch.float32)

    # Rotated factorization depends on the Hessian only, so callers that pass ``ctx`` pay for it once
    if ctx.get("h32_damp") != damp:
        Hr = h32_both_torch(H_q)
        Hr = 0.5 * (Hr + Hr.T)
        perm = torch.argsort(torch.diagonal(Hr), descending=True)
        inv_perm = torch.argsort(perm)
        Hp = Hr[perm][:, perm]
        _, _, U_p = factorize_damped_hessian(Hp, damp=damp)
        ctx["h32"] = (Hr, Hp, perm, inv_perm, U_p)
        ctx["h32_damp"] = damp
    Hr, Hp, perm, inv_perm, U_p = ctx["h32"]

    H_fp = H_q + C + C.T + D
    base_energy = max(float(((W32 @ H_fp) * W32).sum().item()), 1e-20)

    def _eval_nat(Q_nat: torch.Tensor, s_f32: torch.Tensor) -> tuple[float, torch.Tensor]:
        s16 = s_f32.to(torch.float16)
        wr_dq = cb[Q_nat.long()] * s16.float().unsqueeze(1)
        w_dq = h32_torch(wr_dq)
        return mismatch_objective_loss(w_dq, W32, H_q, C, D), s16

    Wr_orig = h32_torch(W32)

    # Candidate 1: RTN in H32 basis
    bnd = 0.5 * (cb[1:] + cb[:-1])
    s_rtn = torch.sqrt((Wr_orig * Wr_orig).mean(dim=-1, keepdim=True)).clamp_min(1e-12)
    for _ in range(6):
        q_rtn = torch.bucketize(Wr_orig / s_rtn, bnd)
        c_rtn = cb[q_rtn]
        s_rtn = ((Wr_orig * c_rtn).sum(dim=-1, keepdim=True) / (c_rtn * c_rtn).sum(dim=-1, keepdim=True).clamp_min(1e-20)).clamp_min(1e-12)
    q_rtn = torch.bucketize(Wr_orig / s_rtn, bnd).to(torch.uint8)
    s_rtn = s_rtn.squeeze(-1)
    loss_rtn, _ = _eval_nat(q_rtn, s_rtn)

    # Candidate 2: Unshifted JANGH GPTQ (2-pass)
    q_g0, s_g0 = _jangh_actorder_gptq_core(Wr_orig, Wr_orig, Hp, U_p, perm, inv_perm, cb, block_size)
    loss_g0, _ = _eval_nat(q_g0, s_g0)

    best_sel, best_loss, best_q, best_s = "RTN", loss_rtn, q_rtn, s_rtn
    if math.isfinite(loss_g0) and loss_g0 < best_loss:
        best_sel, best_loss, best_q, best_s = "GPTQ", loss_g0, q_g0, s_g0

    # Candidate 3: Mismatch-corrected JANGH GPTQ (2-pass)
    loss_mm = loss_g0
    if alpha > 1e-6:
        W_tgt = W32 + alpha * (W32 @ P.T)
        Wr_tgt = h32_torch(W_tgt)
        q_mm, s_mm = _jangh_actorder_gptq_core(Wr_tgt, Wr_orig, Hp, U_p, perm, inv_perm, cb, block_size)
        loss_mm, _ = _eval_nat(q_mm, s_mm)
        if math.isfinite(loss_mm) and loss_mm < best_loss:
            best_sel, best_loss, best_q, best_s = "MISMATCH_GPTQ", loss_mm, q_mm, s_mm

    # Exact variance-preserving H-metric blend: s_var = sqrt(ww / qq) blended with s_mse = wc / qq
    # (fixes 1/cos^2(theta) variance overshoot of ww/wq at low bit-widths while preventing variance collapse).
    dq_rot_raw = cb[best_q.long()] * best_s.unsqueeze(1)
    ref_rot = h32_torch(W32 + alpha * (W32 @ P.T)) if best_sel == "MISMATCH_GPTQ" else Wr_orig
    ref_H = ref_rot @ Hr
    ww = (ref_H * ref_rot).sum(dim=-1)
    wc = (ref_H * dq_rot_raw).sum(dim=-1)
    qq = ((dq_rot_raw @ Hr) * dq_rot_raw).sum(dim=-1)
    ug = blend_variance_scale_torch(ww, wc, qq, gamma=scale_gamma) if unit_gain else torch.ones_like(ww)

    final_s = (best_s * ug) if unit_gain else best_s
    packed_3d = pack_bitstream_torch(best_q, bits).cpu().numpy()[None, :, :]
    scales_2d = final_s.to(torch.float16).cpu().unsqueeze(0)
    ug_2d = ug.cpu().unsqueeze(0)

    report = {
        "selected": best_sel,
        "bits": bits,
        "rotation": "hadamard32",
        "alpha": alpha,
        "unit_gain_folded": unit_gain,
        "mean_unit_gain": float(ug.mean().item()) if unit_gain else 1.0,
        "rel_mm_loss_rtn": loss_rtn / base_energy,
        "rel_mm_loss_gptq": loss_g0 / base_energy,
        "rel_mm_loss_mismatch_gptq": loss_mm / base_energy,
        "rel_mm_loss_chosen": best_loss / base_energy,
        "mismatch_gain_vs_gptq_pct": (1.0 - best_loss / max(loss_g0, 1e-30)) * 100.0,
        "gain_vs_rtn_pct": (1.0 - best_loss / max(loss_rtn, 1e-30)) * 100.0,
    }
    return packed_3d, scales_2d, ug_2d, report
