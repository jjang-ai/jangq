"""PyTorch CUDA/CPU batched fractional-rate JANGT trellis encoder (Dense & MoE).

Supports all 11 JANGT rates in 0.25 bpw steps (``1.00 .. 4.00 bpw``), ``H128`` signs,
adaptive outlier column selection (``n_out in {0..8}``), mismatch-corrected sequential
target shifts, block-LDL error feedback, unit-gain row scale refit, and optional
per-column scaling (for ``down_proj``).

Runs on NVIDIA CUDA (H200 / B200 / B300 / RTX PRO 6000) or CPU with bounded memory
(row-chunked Viterbi DP over ``2^L`` states, default ``L = 12``).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

from .fractional import (
    DEFAULT_GAINS,
    L_DEFAULT,
    code_table,
    kpat4,
    normalize_rate,
    pack_states,
    unpack_states,
)


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(n)).to(device=device, dtype=dtype)


def rot_rows_h128(W: torch.Tensor, signs: torch.Tensor, hb: int = 128) -> torch.Tensor:
    """Apply ``W @ diag(signs) @ H_blk`` in float32."""
    N, K = W.shape
    if K % hb != 0:
        raise ValueError(f"K={K} must be divisible by hadamard_block={hb}")
    H = _hadamard_matrix(hb, W.device, torch.float32)
    wb = (W.float() * signs.float().unsqueeze(0)).reshape(N, K // hb, hb)
    return (wb @ H).reshape(N, K)


def rot_hessian_h128(H_mat: torch.Tensor, signs: torch.Tensor, hb: int = 128) -> torch.Tensor:
    """Apply ``H_blk @ diag(signs) @ H_mat @ diag(signs) @ H_blk`` cleanly in O(K^2 * hb)."""
    K = H_mat.shape[0]
    Hm = _hadamard_matrix(hb, H_mat.device, torch.float32)
    s = signs.float()
    D = H_mat.float() * s.unsqueeze(0) * s.unsqueeze(1)
    # Apply Hm to rows then columns
    D = torch.matmul(Hm, D.reshape(K // hb, hb, K)).reshape(K, K)
    D = torch.matmul(D.reshape(K, K // hb, hb), Hm).reshape(K, K)
    return 0.5 * (D + D.T)


def select_outlier_columns(
    H_mat: torch.Tensor,
    *,
    ratio_threshold: float = 50.0,
    max_outliers: int = 8,
) -> np.ndarray:
    """Select massive-activation input columns whose Hessian diagonal exceeds ``ratio * median``."""
    if max_outliers <= 0:
        return np.zeros((0,), dtype=np.int64)
    d = torch.diagonal(H_mat.float()).detach().cpu().numpy()
    med = float(np.median(d))
    if med <= 0.0:
        return np.zeros((0,), dtype=np.int64)
    idx = np.argsort(-d)[:max_outliers]
    picked = np.sort(idx[d[idx] > ratio_threshold * med]).astype(np.int64)
    return picked


@torch.no_grad()
def viterbi_block_torch(
    tgt: torch.Tensor,
    start_state: Optional[torch.Tensor],
    code_vals: torch.Tensor,
    k: float,
    *,
    col_weights: Optional[torch.Tensor] = None,
    step_offset: int = 0,
    L: int = L_DEFAULT,
    row_chunk: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched PyTorch (CUDA/MPS/CPU) exact Viterbi over ``tgt (R, 2*T_blk)`` for any 0.25 bpw rate.

    Transitions follow the right-shift convention:
        state_{t+1} = (state_t >> KB) | (new_bits << (L - KB))
    Predecessors of ``s'`` are ``((s' & (G - 1)) << KB) | h`` for ``h in [0, 2^KB)``,
    where ``G = 2^(L - KB)``.  Optional ``col_weights (2*T_blk,)`` applies per-column
    Schur-complement conditional variance weights inside the DP.
    """
    device = tgt.device
    R, n_cols = tgt.shape
    T = n_cols // 2
    NS = 1 << L
    pat = kpat4(k)
    cv = code_vals.to(device=device, dtype=torch.float32)  # (NS, 2)
    c0 = cv[:, 0]  # (NS,)
    c1 = cv[:, 1]  # (NS,)
    cw = col_weights.to(device=device, dtype=torch.float32) if col_weights is not None else None

    states_out = torch.empty((R, T), device=device, dtype=torch.int64)
    errs_out = torch.empty((R,), device=device, dtype=torch.float32)

    for r0 in range(0, R, row_chunk):
        r1 = min(r0 + row_chunk, R)
        rb = r1 - r0
        tb = tgt[r0:r1].float()  # (rb, 2*T)

        if start_state is None:
            cost = torch.zeros((rb, NS), device=device, dtype=torch.float32)
        else:
            st = start_state[r0:r1].long()
            free_mask = st < 0
            cost = torch.full((rb, NS), 1e30, device=device, dtype=torch.float32)
            if torch.any(free_mask):
                cost[free_mask] = 0.0
            fixed = ~free_mask
            if torch.any(fixed):
                rows_f = torch.nonzero(fixed, as_tuple=False).squeeze(-1)
                cost[rows_f, st[rows_f]] = 0.0

        back_h: list[torch.Tensor] = []
        step_kbs: list[int] = []

        for t_local in range(T):
            g_t = step_offset + t_local
            w0 = cw[2 * t_local] if cw is not None else 1.0
            w1 = cw[2 * t_local + 1] if cw is not None else 1.0
            if g_t == 0 and start_state is None:
                # Free initial state_0: no predecessor reduction before step 0
                d0 = tb[:, 0:1] - c0.unsqueeze(0)
                d1 = tb[:, 1:2] - c1.unsqueeze(0)
                cost = w0 * d0 * d0 + w1 * d1 * d1
                back_h.append(torch.empty((0,), device=device, dtype=torch.uint8))
                step_kbs.append(0)
            else:
                kb = pat[g_t & 3]
                G = NS >> kb
                # Reshape cost (rb, G, 2^kb) -> min over low kb bits h
                c_grp = cost.view(rb, G, 1 << kb)
                min_c, best_h = c_grp.min(dim=-1)  # (rb, G)
                back_h.append(best_h.to(torch.uint8))
                step_kbs.append(kb)
                # Next state s' has low (L - kb) bits = m = s' & (G - 1), tiled 2^kb times
                base_c = min_c.repeat(1, 1 << kb)  # (rb, NS)
                d0 = tb[:, 2 * t_local : 2 * t_local + 1] - c0.unsqueeze(0)
                d1 = tb[:, 2 * t_local + 1 : 2 * t_local + 2] - c1.unsqueeze(0)
                cost = base_c + w0 * d0 * d0 + w1 * d1 * d1

        best_err, s_cur = cost.min(dim=-1)  # (rb,)
        errs_out[r0:r1] = best_err
        st_blk = torch.empty((rb, T), device=device, dtype=torch.int64)
        row_arange = torch.arange(rb, device=device)
        for t_local in range(T - 1, -1, -1):
            st_blk[:, t_local] = s_cur
            if t_local > 0:
                kb = step_kbs[t_local]
                G = NS >> kb
                m = s_cur & (G - 1)
                h = back_h[t_local][row_arange, m].long()
                s_cur = (m << kb) | h
        states_out[r0:r1] = st_blk

    return states_out, errs_out


@torch.no_grad()
def _block_ldl_feedback(U: torch.Tensor, block: int) -> torch.Tensor:
    """Precompute ``T_fb[b0:b1, b1:] = U[b0:b1, b0:b1]^-1 U[b0:b1, b1:]``."""
    K = U.shape[0]
    orig_device = U.device
    work_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
    U_w = U.to(device=work_device, dtype=torch.float32)
    T_fb = torch.zeros((K, K), device=work_device, dtype=torch.float32)
    for b0 in range(0, K - block, block):
        b1 = min(b0 + block, K)
        Ubb = U_w[b0:b1, b0:b1]
        T_fb[b0:b1, b1:] = torch.linalg.solve_triangular(Ubb, U_w[b0:b1, b1:], upper=True)
    return T_fb.to(device=orig_device)


@torch.no_grad()
def _pick_min_crest_signs(
    W_work: torch.Tensor,
    hadamard_block: int,
    seed: int,
    trials: int = 12,
    diag_H: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pick the H128 sign vector minimizing H-weighted rotated peak crest factor."""
    N, K = W_work.shape
    rng = np.random.default_rng(seed)
    n_samp = min(N, 128)
    Ws = W_work[:n_samp].float()
    if diag_H is not None:
        w_sc = torch.sqrt(diag_H.float().clamp_min(0.0))
        w_sc = (w_sc / w_sc.mean().clamp_min(1e-12)).clamp(0.1, 10.0)
        Ws = Ws * w_sc.unsqueeze(0)
    best_su = None
    best_crest = float("inf")
    for _ in range(max(1, trials)):
        su_np = rng.choice([-1.0, 1.0], size=K).astype(np.float32)
        su_t = torch.from_numpy(su_np).to(device=W_work.device)
        if trials <= 1:
            return su_t
        Wr = rot_rows_h128(Ws, su_t, hb=hadamard_block)
        rms = torch.sqrt((Wr * Wr).mean(dim=-1)).clamp_min(1e-12)
        crest_rows = Wr.abs().amax(dim=-1) / rms
        crest = float(torch.quantile(crest_rows, 0.99).item() + 0.25 * crest_rows.mean().item())
        if crest < best_crest:
            best_crest = crest
            best_su = su_t
    return best_su  # type: ignore[return-value]


@torch.no_grad()
def _solve_ls_out_w(
    Q_no: torch.Tensor,
    W_ref: torch.Tensor,
    H_ref: torch.Tensor,
    cols: np.ndarray,
) -> torch.Tensor:
    """Closed-form LS refit of FP16 outlier columns ``cols`` given quantized non-outlier matrix ``Q_no``."""
    if len(cols) == 0:
        return torch.empty((W_ref.shape[0], 0), device=W_ref.device, dtype=torch.float32)
    orig_dev = Q_no.device
    work_dev = torch.device("cpu") if orig_dev.type == "mps" else orig_dev
    Q = Q_no.to(device=work_dev, dtype=torch.float32).clone()
    W = W_ref.to(device=work_dev, dtype=torch.float32)
    H = H_ref.to(device=work_dev, dtype=torch.float32)
    cols_t = torch.from_numpy(cols).to(device=work_dev, dtype=torch.long)
    Q[:, cols_t] = 0.0
    rhs = W @ H[:, cols_t] - Q @ H[:, cols_t]
    H_oo = H[cols_t][:, cols_t].clone()
    lam = float(torch.diagonal(H_oo).mean().clamp_min(1e-12).item()) * 1e-5
    H_oo = H_oo + torch.eye(len(cols), device=work_dev, dtype=torch.float32) * lam
    try:
        W_opt = torch.linalg.solve(H_oo, rhs.T).T
        if not torch.isfinite(W_opt).all():
            W_opt = W[:, cols_t]
    except RuntimeError:
        W_opt = W[:, cols_t]
    lim = torch.maximum(W[:, cols_t].abs() * 3.0, torch.full_like(W[:, cols_t], 0.25))
    return W_opt.clamp(-lim, lim).to(device=orig_dev, dtype=torch.float32)


@torch.no_grad()
def _solve_ls_col_scale(
    Q_in: torch.Tensor,
    W_ref: torch.Tensor,
    H_ref: torch.Tensor,
    cs_init: torch.Tensor,
    out_cols: np.ndarray,
) -> torch.Tensor:
    """Exact closed-form H-weighted least-squares per-column scale refit ``jt_cs``.

    Minimizes ``tr((Q_in diag(c) - W_ref) H_ref (Q_in diag(c) - W_ref)^T)`` by solving
    the KxK system ``((Q_in^T Q_in) * H_ref + lam I) c = diag(Q_in^T W_ref H_ref)``.
    Dominance-guarded against ``cs_init``; pins ``c[out_cols] = 1.0`` so outlier
    insertion commutes identically with column scaling.
    """
    orig_dev = Q_in.device
    work_dev = torch.device("cpu") if orig_dev.type == "mps" else orig_dev
    Q = Q_in.to(device=work_dev, dtype=torch.float32)
    W = W_ref.to(device=work_dev, dtype=torch.float32)
    H = H_ref.to(device=work_dev, dtype=torch.float32)
    ci = cs_init.to(device=work_dev, dtype=torch.float32).clone()

    A = (Q.T @ Q) * H
    rhs = (Q * (W @ H)).sum(dim=0)
    lam = float(torch.diagonal(A).mean().clamp_min(1e-12).item()) * 1e-4
    A = A + torch.eye(A.shape[0], device=work_dev, dtype=torch.float32) * lam
    try:
        c_ls = torch.linalg.solve(A, rhs)
        c_ls = torch.where(torch.isfinite(c_ls), c_ls.clamp(0.1, 10.0), ci)
    except RuntimeError:
        c_ls = ci

    if len(out_cols):
        cols_t = torch.from_numpy(out_cols).to(device=work_dev, dtype=torch.long)
        ci[cols_t] = 1.0
        c_ls[cols_t] = 1.0

    def _err(c: torch.Tensor) -> float:
        d = Q * c.unsqueeze(0) - W
        return float(((d @ H) * d).sum().item())

    best = c_ls if _err(c_ls) < _err(ci) else ci
    return best.to(device=orig_dev, dtype=torch.float32)


@torch.no_grad()
def encode_jangt_matrix_torch(
    W: torch.Tensor,
    H_q: torch.Tensor,
    *,
    kbits: float = 2.0,
    L: int = L_DEFAULT,
    hadamard_block: int = 128,
    block_size: int = 32,
    lookahead: int = 24,
    damp: float = 0.01,
    max_outliers: int = 8,
    outlier_ratio: float = 50.0,
    signs: Optional[torch.Tensor] = None,
    sign_trials: int = 12,
    out_cols: Optional[np.ndarray] = None,
    mismatch_shift: Optional[torch.Tensor] = None,
    unit_gain: bool = True,
    scale_gamma: float = 0.5,
    use_schur_weights: bool = True,
    use_col_scale: bool = False,
    gains: Optional[Sequence[float]] = None,
    seed: int = 0,
    row_chunk: int = 128,
) -> dict:
    """Encode one 2D matrix ``W (N, K)`` into fractional-rate JANGT on CUDA, MPS, or CPU.

    Uses overlapping lookahead Viterbi + block-LDL error feedback + Schur-complement
    column weighting + per-row gain selection + minimum-crest H128 signs + exact
    variance-preserving H-metric row scaling + alternating LS per-column & outlier refit.
    The emitted bitstream is 100% decoder-identical to shipped v1/v2 JANGT kernels.
    """
    from ..pipeline.mismatch_gptq import blend_variance_scale_torch, factorize_damped_hessian

    kf = normalize_rate(kbits)
    device = W.device
    W32 = W.float()
    W_tgt = (W32 + mismatch_shift.to(device=device, dtype=torch.float32)) if mismatch_shift is not None else W32
    N, K = W32.shape
    if K % hadamard_block != 0:
        raise ValueError(f"K={K} must be divisible by hadamard_block={hadamard_block}")
    if block_size % 2 != 0 or lookahead % 2 != 0:
        raise ValueError("block_size and lookahead must be even (V=2 weights/step)")

    H32 = H_q.to(device=device, dtype=torch.float32)
    full_energy = float(((W_tgt @ H32) * W_tgt).sum().clamp_min(1e-20).item())
    if out_cols is None:
        cols = select_outlier_columns(H32, ratio_threshold=outlier_ratio, max_outliers=max_outliers)
    else:
        cols = np.asarray(out_cols, dtype=np.int64)

    out_w = W_tgt[:, cols].clone() if len(cols) else torch.empty((N, 0), device=device, dtype=torch.float32)
    W_work = W_tgt.clone()
    H_work = H32.clone()
    if len(cols):
        cols_t = torch.from_numpy(cols).to(device=device, dtype=torch.long)
        W_work[:, cols_t] = 0.0
        H_work[cols_t, :] = 0.0
        H_work[:, cols_t] = 0.0

    # Optional pre-encoding column-RMS equalization for heavy-tailed down_proj inputs
    cs_init: Optional[torch.Tensor] = None
    if use_col_scale:
        col_rms = torch.sqrt((W_work * W_work).mean(dim=0)).clamp_min(1e-8)
        med_rms = col_rms.median().clamp_min(1e-8)
        cs_init = (col_rms / med_rms).clamp(0.25, 4.0)
        if len(cols):
            cs_init[torch.from_numpy(cols).to(device=device, dtype=torch.long)] = 1.0
        W_enc = W_work / cs_init.unsqueeze(0)
        H_enc = H_work * cs_init.unsqueeze(0) * cs_init.unsqueeze(1)
    else:
        W_enc = W_work
        H_enc = H_work

    if signs is None:
        su = _pick_min_crest_signs(
            W_enc, hadamard_block, seed=seed, trials=sign_trials, diag_H=torch.diagonal(H_enc)
        )
    else:
        su = signs.to(device=device, dtype=torch.float32)

    Wr = rot_rows_h128(W_enc, su, hb=hadamard_block)
    rs = torch.sqrt((Wr * Wr).mean(dim=-1)).clamp_min(1e-12)
    Wn = Wr / rs.unsqueeze(-1)

    # Fast-path when H_enc is scaled identity (e.g. calibration-free encoding with no outliers):
    # H_enc = c*I is strictly invariant under orthogonal H128 rotation, T_fb == 0, and
    # Viterbi runs in ONE exact pass across all K columns with zero lookahead recomputation.
    h_diag = torch.diagonal(H_enc).contiguous()
    is_scaled_eye = (
        len(cols) == 0
        and not use_col_scale
        and float((h_diag - h_diag.mean()).abs().amax().item()) <= 1e-6 * float(h_diag.abs().mean().clamp_min(1e-12).item())
        and float((H_enc - torch.diag(h_diag)).abs().amax().item()) <= 1e-7 * float(h_diag.abs().mean().clamp_min(1e-12).item())
    )
    if is_scaled_eye:
        Hr = H_enc
        T_fb = None
        col_w_all = None
    else:
        Hr = rot_hessian_h128(H_enc, su, hb=hadamard_block)
        _, _, U = factorize_damped_hessian(Hr, damp=damp)
        T_fb = _block_ldl_feedback(U, block_size)
        if use_schur_weights:
            d_u = torch.diagonal(U).contiguous().clamp_min(1e-8)
            col_w_all = 1.0 / (d_u * d_u)
        else:
            col_w_all = None

    cv_np, _, _, _ = code_table(L, kf)
    cv = torch.from_numpy(cv_np).to(device=device, dtype=torch.float32)

    if gains is None:
        g0 = DEFAULT_GAINS.get(kf, 1.05)
        gain_grid = tuple(round(g0 + d, 3) for d in (-0.20, -0.12, -0.06, 0.0, 0.06, 0.12, 0.20))
    else:
        gain_grid = tuple(float(g) for g in gains)

    # Per-row gain selection on first min(K, 256) columns (independent optimal gain per row!)
    samp_k = min(K, 256)
    samp = Wn[:, :samp_k]
    cw_s = col_w_all[:samp_k] if col_w_all is not None else None
    row_best_err = torch.full((N,), float("inf"), device=device, dtype=torch.float32)
    row_best_g = torch.full((N,), gain_grid[0], device=device, dtype=torch.float32)
    for g in gain_grid:
        if g <= 0.05:
            continue
        st_s, _ = viterbi_block_torch(
            samp / g, None, cv, kf, col_weights=cw_s, step_offset=0, L=L, row_chunk=row_chunk
        )
        q_s = cv[st_s].reshape(N, samp_k) * g
        diff = samp - q_s
        err_r = ((diff * diff) * cw_s.unsqueeze(0)).sum(dim=-1) if cw_s is not None else (diff * diff).sum(dim=-1)
        better = err_r < row_best_err
        row_best_err = torch.where(better, err_r, row_best_err)
        row_best_g = torch.where(better, torch.full_like(row_best_g, float(g)), row_best_g)

    grow_col = row_best_g.unsqueeze(-1)
    best_g = float(row_best_g.median().item())

    # Overlapping-lookahead block-LDL sequential trellis encoding (or exact single-pass when T_fb is None)
    if T_fb is None:
        states_t, _ = viterbi_block_torch(
            Wn / grow_col,
            None,
            cv,
            kf,
            col_weights=None,
            step_offset=0,
            L=L,
            row_chunk=row_chunk,
        )
    else:
        Wm = Wn.clone()
        all_states: list[torch.Tensor] = []
        cur_start: Optional[torch.Tensor] = None
        for b0 in range(0, K, block_size):
            b1 = min(b0 + block_size, K)
            b_end = min(b1 + lookahead, K)
            tgt_ext = Wm[:, b0:b_end]
            cw_sub = col_w_all[b0:b_end] if col_w_all is not None else None
            st_ext, _ = viterbi_block_torch(
                tgt_ext / grow_col,
                cur_start,
                cv,
                kf,
                col_weights=cw_sub,
                step_offset=b0 // 2,
                L=L,
                row_chunk=row_chunk,
            )
            n_commit_steps = (b1 - b0) // 2
            st_b = st_ext[:, :n_commit_steps]
            q_b = cv[st_b].reshape(N, b1 - b0) * grow_col
            if b1 < K:
                Eb = Wm[:, b0:b1] - q_b
                Wm[:, b1:] = Wm[:, b1:] - Eb @ T_fb[b0:b1, b1:]
            all_states.append(st_b)
            cur_start = st_b[:, -1]
        states_t = torch.cat(all_states, dim=1)  # (N, K//2)

    unit_vals = cv[states_t].reshape(N, K)  # (N, K) normalized trellis values
    base_scale = rs * row_best_g
    What_rot = unit_vals * base_scale.unsqueeze(-1)

    # Exact variance-preserving H-metric row scale blend (fixes 1/cos^2(theta) overshoot of ww/wq!)
    if is_scaled_eye:
        h_s = h_diag.mean()
        ww = (Wr * Wr).sum(dim=-1) * h_s
        wc = (Wr * What_rot).sum(dim=-1) * h_s
        qq = (What_rot * What_rot).sum(dim=-1) * h_s
    else:
        WH = Wr @ Hr
        ww = (WH * Wr).sum(dim=-1)
        wc = (WH * What_rot).sum(dim=-1)
        qq = ((What_rot @ Hr) * What_rot).sum(dim=-1)
    f_ug = blend_variance_scale_torch(ww, wc, qq, gamma=(scale_gamma if unit_gain else 0.0))

    final_scale = base_scale * f_ug
    What_final = unit_vals * final_scale.unsqueeze(-1)

    col_scale_out: Optional[torch.Tensor] = None
    if (use_col_scale and cs_init is not None) or len(cols) > 0:
        Hm = _hadamard_matrix(hadamard_block, device, torch.float32)
        Q_in = (What_final.reshape(N, K // hadamard_block, hadamard_block) @ Hm).reshape(N, K) * su.unsqueeze(0)
        if len(cols):
            Q_in[:, torch.from_numpy(cols).to(device=device, dtype=torch.long)] = 0.0
        cur_cs = cs_init.clone() if (use_col_scale and cs_init is not None) else torch.ones((K,), device=device, dtype=torch.float32)
        cur_out = out_w.clone()
        cur_scale_mult = torch.ones((N,), device=device, dtype=torch.float32)

        def _full_err(sm: torch.Tensor, cs_v: torch.Tensor, ow: torch.Tensor) -> float:
            W_rec = (Q_in * sm.unsqueeze(-1)) * cs_v.unsqueeze(0)
            if len(cols):
                W_rec[:, torch.from_numpy(cols).to(device=device, dtype=torch.long)] = ow
            d = W_rec - W_tgt
            return float(((d @ H32) * d).sum().item())

        best_e = _full_err(cur_scale_mult, cur_cs, cur_out)
        best_pack = (cur_scale_mult.clone(), cur_cs.clone(), cur_out.clone())

        n_alt = 2 if (use_col_scale and cs_init is not None) else 1
        for _ in range(n_alt):
            if use_col_scale and cs_init is not None:
                A_cs = Q_in * cur_scale_mult.unsqueeze(-1)
                if len(cols):
                    A_cs_full = A_cs.clone()
                    A_cs_full[:, torch.from_numpy(cols).to(device=device, dtype=torch.long)] = cur_out
                else:
                    A_cs_full = A_cs
                cur_cs = _solve_ls_col_scale(A_cs_full, W_tgt, H32, cur_cs, cols)
            A_no = (Q_in * cur_scale_mult.unsqueeze(-1)) * cur_cs.unsqueeze(0)
            if len(cols):
                cand_out = _solve_ls_out_w(A_no, W_tgt, H32, cols).to(torch.float16).float()
                if _full_err(cur_scale_mult, cur_cs, cand_out) < _full_err(cur_scale_mult, cur_cs, cur_out):
                    cur_out = cand_out
            if use_col_scale and cs_init is not None:
                A_step = Q_in * cur_cs.unsqueeze(0)
                if len(cols):
                    W_of = torch.zeros_like(W_tgt)
                    W_of[:, torch.from_numpy(cols).to(device=device, dtype=torch.long)] = cur_out
                    W_rest = W_tgt - W_of  # what the codes have to reproduce; its energy includes the cross term
                    WH_c = W_rest @ H32
                    ww_r = (WH_c * W_rest).sum(dim=-1).clamp_min(1e-20)
                else:
                    WH_c = W_tgt @ H32
                    ww_r = ((W_tgt @ H32) * W_tgt).sum(dim=-1).clamp_min(1e-20)
                wc_r = (WH_c * A_step).sum(dim=-1)
                qq_r = ((A_step @ H32) * A_step).sum(dim=-1)
                cur_scale_mult = blend_variance_scale_torch(ww_r, wc_r, qq_r, gamma=(scale_gamma if unit_gain else 0.0))
            cand_e = _full_err(cur_scale_mult, cur_cs, cur_out)
            if cand_e < best_e:
                best_e = cand_e
                best_pack = (cur_scale_mult.clone(), cur_cs.clone(), cur_out.clone())

        final_scale = final_scale * best_pack[0]
        out_w = best_pack[2]
        if use_col_scale and cs_init is not None:
            col_scale_out = best_pack[1].cpu().to(torch.float32)
        rel_err_H = float(best_e / full_energy)
    else:
        dW = What_final - Wr
        if is_scaled_eye:
            rel_err_H = float(((dW * dW).sum().item() * float(h_diag.mean().item())) / full_energy)
        else:
            rel_err_H = float((((dW @ Hr) * dW).sum().item()) / full_energy)

    states_np = states_t.cpu().numpy().astype(np.uint16)
    packed = pack_states(states_np, K, kf, L)

    return {
        "packed": packed,  # (N, words) uint32
        "scale": final_scale.cpu().to(torch.float32),  # (N,) float32
        "su": su.cpu().to(torch.float32),  # (K,) float32
        "col_scale": col_scale_out,  # Optional (K,) float32
        "out_cols": cols.astype(np.int32),  # (n_out,) int32
        "out_w": out_w.cpu().to(torch.float16),  # (N, n_out) float16
        "kbits": kf,
        "state_bits": L,
        "hadamard_block": hadamard_block,
        "gain": best_g,
        "rel_err_H": rel_err_H,
    }


@torch.no_grad()
def dequant_jangt_matrix_torch(enc: dict, K: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Exact dequantization of an ``encode_jangt_matrix_torch`` dict to float32 ``(N, K)``."""
    dev = torch.device(device)
    kf = normalize_rate(enc["kbits"])
    L = int(enc.get("state_bits", L_DEFAULT))
    hb = int(enc.get("hadamard_block", 128))
    states = unpack_states(enc["packed"], K, kf, L)
    cv_np, _, _, _ = code_table(L, kf)
    unit_vals = torch.from_numpy(cv_np[states]).to(device=dev, dtype=torch.float32).reshape(states.shape[0], K)
    scale = enc["scale"].to(device=dev, dtype=torch.float32)
    su = enc["su"].to(device=dev, dtype=torch.float32)
    H = _hadamard_matrix(hb, dev, torch.float32)
    wr = unit_vals * scale.unsqueeze(-1)
    w = (wr.reshape(wr.shape[0], K // hb, hb) @ H).reshape(wr.shape[0], K) * su.unsqueeze(0)
    cs = enc.get("col_scale")
    if cs is not None:
        w = w * torch.as_tensor(cs, device=dev, dtype=torch.float32).unsqueeze(0)
    cols = enc.get("out_cols")
    if cols is not None and len(cols) > 0:
        cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long)
        w[:, cols_t] = enc["out_w"].to(device=dev, dtype=torch.float32)
    return w
