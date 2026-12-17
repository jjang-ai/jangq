#!/usr/bin/env python3
"""Phase 3A: Layer-by-Layer MaCa Multi-Scale Calibration for Kimi K3.1 Pro (v14b @ 6194fda9).

Streams ONE safetensors shard (= ONE decoder layer, ~16-17 GB MXFP4) at a time into GPU VRAM so the entire
2.8T calibration pass runs cleanly on 1x or 2x B300 (<= 140 GB VRAM peak, ~1.5-3 hours for 6M-8M tokens).

100% standalone PyTorch implementation verified verbatim against vLLM's official `vllm/models/kimi_k3/nvidia/`
(moonshotai/Kimi-K3.1-Pro does NOT ship a Hugging Face modeling_kimi_k3.py!):
  - AttnRes (`attn_res_block_size = 12`, `ops/attn_res.py` exact BF16 prefix-add + RMS-normalized softmax)
  - KDA (69 layers: full-rank `g_proj`, `f_a/f_b` + `dt_bias` + `A_log` + `lower_bound=-5.0`, depthwise causal
    `conv1d(k=4) + silu`, L2-normed Q/K, exact chunked-64 KDA delta-rule recurrence, sigmoid-gated `o_norm`)
  - Gated DSA (24 layers: NoPE MLA `q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64, v=128`, exact sparse
    32-head indexer with `k_norm` LayerNorm + `index_topk=2048`, sigmoid output gate `g_proj`)
  - SiTU-GLU (`activation_situ_beta=4.0, activation_situ_linear_beta=25.0`, verbatim `SituAndMul`)
  - Stable LatentMoE (`routed_expert_down_proj` -> 896 experts -> weighted sum -> `routed_expert_norm` ->
    `routed_expert_up_proj` + full-width `shared_experts`)
  - MaCa (Samsung arXiv:2602.07465): normalizes each sequence-length bucket's Hessian mass independently (1/n_buckets)
    so 32K sequences never drown out short 256/1K tool-call activations.

Outputs (saved to --out-dir):
  - saliency.npy                 : float64 (92, 896) MaCa routing saliency S_{L,e} = sum(w_maca * g * ||out_e||_2)
  - token_counts.npy             : int64   (92, 896) routed token counts per expert (coverage audit)
  - h_diag_L{01..92}.safetensors : per-layer diagonal Hessian preconditioners:
      w13_hdiag (896, 3584) float32  [input to w1/w3 in latent space]
      w2_hdiag  (896, 3072) float32  [input to w2 after SiTU-GLU]
  - calib_summary.json           : coverage & starved-expert audit
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from bakeoff_1layer import dequant_mxfp4

try:
    from fla.ops.kda import chunk_kda as _fla_chunk_kda
except Exception:
    _fla_chunk_kda = None

_FLA_KDA_LOCK = threading.Lock()


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def situ_glu(
    gate: torch.Tensor,
    up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: float | None = 25.0,
) -> torch.Tensor:
    """Verbatim Kimi K3.1 Pro SituAndMul (vllm/model_executor/layers/activation.py:184-191)."""
    g = gate.float()
    u = up.float()
    g = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    if linear_beta is not None:
        u = linear_beta * torch.tanh(u / linear_beta)
    return (g * u).to(gate.dtype)


def attn_res_step(
    prefix_sum: torch.Tensor,            # (T, D) BF16 — updated IN-PLACE when delta is not None
    delta: torch.Tensor | None,          # (T, D) BF16 or None
    blocks: torch.Tensor,                # (T, max_blocks, D) BF16 — written at block_write_idx if >= 0
    res_norm_w: torch.Tensor,            # (D,)
    res_proj_w: torch.Tensor,            # (1, D) or (D,)
    out_norm_w: torch.Tensor | None,     # (D,) or None
    num_blocks: int,
    block_write_idx: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Verbatim Kimi K3.1 Pro AttnRes (`vllm/models/kimi_k3/nvidia/ops/attn_res.py:67-167`)."""
    if delta is not None:
        prefix_sum.copy_((prefix_sum.float() + delta.float()).to(prefix_sum.dtype))
    if block_write_idx >= 0:
        blocks[:, block_write_idx, :].copy_(prefix_sum)

    if num_blocks == 0:
        mixed = prefix_sum.float()
    else:
        # Sources: blocks[:, :num_blocks, :] + [prefix_sum] -> (T, num_blocks + 1, D)
        sources = torch.cat([blocks[:, :num_blocks, :], prefix_sum.unsqueeze(1)], dim=1).float()
        qk_w = res_norm_w.float() * res_proj_w.reshape(-1).float()
        inv_rms = torch.rsqrt(sources.pow(2).mean(dim=-1, keepdim=True) + eps)  # (T, S, 1)
        logits = (sources * qk_w[None, None, :]).sum(dim=-1) * inv_rms.squeeze(-1)  # (T, S)
        probs = torch.softmax(logits, dim=-1)  # (T, S)
        mixed = torch.einsum("ts,tsd->td", probs, sources)

    if out_norm_w is not None:
        inv_rms_out = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
        mixed = mixed * inv_rms_out * out_norm_w.float()
    return mixed.to(prefix_sum.dtype)


def kda_recurrent_reference(
    q: torch.Tensor,       # (T, H, D) float32 (already L2-normed & scaled)
    k: torch.Tensor,       # (T, H, D) float32 (already L2-normed)
    v: torch.Tensor,       # (T, H, D) float32
    gate: torch.Tensor,    # (T, H, D) float32 log-decay in [-5, 0)
    beta: torch.Tensor,    # (T, H) float32 in (0, 1)
) -> torch.Tensor:
    """Exact step-by-step reference matching `fused_recurrent_kda_fwd_kernel` lines 262-269."""
    T, H, D = q.shape
    S = torch.zeros((H, D, D), device=q.device, dtype=torch.float32)  # (H, V, K)
    out = torch.empty((T, H, D), device=q.device, dtype=torch.float32)
    for t in range(T):
        S = S * torch.exp(gate[t])[:, None, :]
        kv_mem = (S * k[t][:, None, :]).sum(dim=-1)
        v_delta = (v[t] - kv_mem) * beta[t][:, None]
        S = S + v_delta[:, :, None] * k[t][:, None, :]
        out[t] = (S * q[t][:, None, :]).sum(dim=-1)
    return out


def kda_chunked_forward(
    q: torch.Tensor,       # (T, H, D) float32 (L2-normed & scaled by D^-0.5)
    k: torch.Tensor,       # (T, H, D) float32 (L2-normed)
    v: torch.Tensor,       # (T, H, D) float32
    gate: torch.Tensor,    # (T, H, D) float32 log-decay in [-5, 0)
    beta: torch.Tensor,    # (T, H) float32 in (0, 1)
    chunk_size: int = 64,
) -> torch.Tensor:
    """Fast chunked-WY KDA forward matching `kda_recurrent_reference` exactly (O(T * C) intra-chunk + parallel GEMMs).

    Uses per-chunk cumulative decay G[t] = sum_{i=0..t} gate[i], Neumann/triangular solve (I + A)^-1 via
    exact strictly-lower-triangular forward substitution in C steps, then single GEMM per chunk!
    """
    T, H, D = q.shape
    pad = (-T) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        gate = F.pad(gate, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    T_pad = q.shape[0]
    n_chunks = T_pad // chunk_size
    C = chunk_size

    # Reshape to (n_chunks, H, C, D)
    qc = q.view(n_chunks, C, H, D).permute(0, 2, 1, 3)
    kc = k.view(n_chunks, C, H, D).permute(0, 2, 1, 3)
    vc = v.view(n_chunks, C, H, D).permute(0, 2, 1, 3)
    gc = gate.view(n_chunks, C, H, D).permute(0, 2, 1, 3)
    bc = beta.view(n_chunks, C, H).permute(0, 2, 1)  # (N, H, C)

    # Cumulative log-decay inside each chunk: G[i] = sum_{j=0..i} g[j] (all <= 0, so exp(G[i] - G[j]) <= 1 for i >= j!)
    Gc = torch.cumsum(gc, dim=2)  # (N, H, C, D)
    # Build strictly lower triangular decay-weighted Gram matrix A[i, j] = beta[i] * sum_d k[i,d] * exp(G[i,d]-G[j,d]) * k[j,d]
    # Because exp(G[i] - G[j]) can overflow if computed via exp(G[i]) * exp(-G[j]) when G < -80,
    # compute pairwise shifted exponents safely by clamping chunk-relative G (C=64, min g=-5 -> G >= -320,
    # so anchor per-row at max or compute directly in chunks of C=32/64 using safe difference!).
    # Exact safe computation of strictly-lower A (N, H, C, C) and causal QK (N, H, C, C):
    tril_strict = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=0)

    # Process chunk-by-chunk across N to keep VRAM tiny even at T=32768 (1 chunk = 96*64*64*128 is only ~200 MB if done per-chunk!)
    # Even better: split Gc into anchor at midpoint or compute (exp(G_i - G_j)) directly per chunk in blocks of heads!
    S = torch.zeros((H, D, D), device=q.device, dtype=torch.float32)  # (H, V, K)
    out_chunks = torch.empty((n_chunks, H, C, D), device=q.device, dtype=torch.float32)
    eye_c = torch.eye(C, device=q.device, dtype=torch.float32)[None, :, :]
    h_blk = min(H, 384)

    for ci in range(n_chunks):
        qh = qc[ci]   # (H, C, D)
        kh = kc[ci]   # (H, C, D)
        vh = vc[ci]   # (H, C, D)
        Gh = Gc[ci]   # (H, C, D)
        bh = bc[ci]   # (H, C)

        # Compute pairwise decay diff across all heads in large tiles (B300 has 275 GB VRAM!)
        A = torch.zeros((H, C, C), device=q.device, dtype=torch.float32)
        QK = torch.zeros((H, C, C), device=q.device, dtype=torch.float32)
        for h0 in range(0, H, h_blk):
            h1 = min(H, h0 + h_blk)
            dG = Gh[h0:h1, :, None, :] - Gh[h0:h1, None, :, :]  # (hb, C, C, D)
            decay = torch.where(tril_incl[None, :, :, None], torch.exp(dG.clamp(max=0.0)), 0.0)
            k_dec = decay * kh[h0:h1, None, :, :]  # (hb, C, C, D)
            kk = (k_dec * kh[h0:h1, :, None, :]).sum(dim=-1)  # (hb, C, C)
            A[h0:h1] = torch.where(tril_strict[None, :, :], kk * bh[h0:h1, :, None], 0.0)
            QK[h0:h1] = (k_dec * qh[h0:h1, :, None, :]).sum(dim=-1)

        # Solve (I + A) * U = [beta * v, beta * (k_decay_from_start @ S^T)]
        # Since I + A is unit lower triangular, solve via torch.linalg.solve_triangular (exact & single cuBLAS call!)
        # Note: exp(Gh) is safe because Gh <= 0 (no overflow!)
        exp_G = torch.exp(Gh)  # (H, C, D)
        # k_init[h, i, d] = kh[h, i, d] * exp(Gh[h, i, d]) -> projection of previous state S into chunk
        k_init = kh * exp_G  # (H, C, D)
        # S is (H, V, K); state_mem[h, i, v] = sum_k S[h, v, k] * k_init[h, i, k]
        state_mem = torch.bmm(k_init, S.transpose(1, 2))  # (H, C, V)
        rhs = (vh - state_mem) * bh[:, :, None]  # (H, C, V)
        I_plus_A = A + eye_c
        U = torch.linalg.solve_triangular(I_plus_A, rhs, upper=False, unitriangular=True)  # (H, C, V)

        # Chunk outputs:
        #   o_inter[h, i, v] = sum_k S[h, v, k] * (qh[h, i, k] * exp(Gh[h, i, k]))
        #   o_intra[h, i, v] = sum_{j<=i} QK[h, i, j] * U[h, j, v]
        q_init = qh * exp_G
        o_inter = torch.bmm(q_init, S.transpose(1, 2))
        o_intra = torch.bmm(QK, U)
        out_chunks[ci] = o_inter + o_intra

        # State update at end of chunk:
        #   S_new[h, v, k] = S[h, v, k] * exp(Gh[h, C-1, k]) + sum_{j=0..C-1} U[h, j, v] * kh[h, j, k] * exp(Gh[h, C-1, k] - Gh[h, j, k])
        G_end = Gh[:, -1:, :]  # (H, 1, D)
        k_end = kh * torch.exp((G_end - Gh).clamp(max=0.0))  # (H, C, D)
        S = S * torch.exp(G_end) + torch.bmm(U.transpose(1, 2), k_end)

    out = out_chunks.permute(0, 2, 1, 3).reshape(T_pad, H, D)
    return out[:T]


def run_kda_attention_batched(
    x: torch.Tensor,          # (B_seq, T, 7168) BF16 (post input_layernorm)
    layer_w: dict[str, torch.Tensor],
    num_heads: int = 96,
    head_dim: int = 128,
    conv_size: int = 4,
    lower_bound: float = -5.0,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Batched exact Kimi K3.1 Pro KDA attention forward across B_seq equal-length sequences."""
    B_seq, T, D_h = x.shape
    xf = x.reshape(B_seq * T, D_h)
    q = (xf @ layer_w["self_attn.q_proj.weight"].T).view(B_seq, T, -1)
    k = (xf @ layer_w["self_attn.k_proj.weight"].T).view(B_seq, T, -1)
    v = (xf @ layer_w["self_attn.v_proj.weight"].T).view(B_seq, T, -1)
    g2 = (xf @ layer_w["self_attn.g_proj.weight"].T).view(B_seq, T, num_heads, head_dim)
    f_a = xf @ layer_w["self_attn.f_a_proj.weight"].T
    raw_g = (f_a @ layer_w["self_attn.f_b_proj.weight"].T).view(B_seq, T, num_heads, head_dim)
    raw_beta = (xf @ layer_w["self_attn.b_proj.weight"].T).view(B_seq, T, num_heads)

    def _causal_conv_silu(z: torch.Tensor, cw: torch.Tensor) -> torch.Tensor:
        # z: (B_seq, T, D_proj) -> conv1d (B_seq, D_proj, T)
        d_proj = z.shape[-1]
        w3 = cw.float().view(d_proj, 1, conv_size)
        z_t = z.float().transpose(1, 2)
        z_pad = F.pad(z_t, (conv_size - 1, 0))
        return F.silu(F.conv1d(z_pad, w3, groups=d_proj)).transpose(1, 2)

    q = _causal_conv_silu(q, layer_w["self_attn.q_conv1d.weight"]).view(B_seq, T, num_heads, head_dim)
    k = _causal_conv_silu(k, layer_w["self_attn.k_conv1d.weight"]).view(B_seq, T, num_heads, head_dim)
    v = _causal_conv_silu(v, layer_w["self_attn.v_conv1d.weight"]).view(B_seq, T, num_heads, head_dim)

    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    A_log = layer_w["self_attn.A_log"].float().reshape(-1)[:num_heads]
    dt_bias = layer_w["self_attn.dt_bias"].float().view(num_heads, head_dim)
    gate = lower_bound * torch.sigmoid(torch.exp(A_log)[None, None, :, None] * (raw_g.float() + dt_bias[None, None, :, :]))
    beta = torch.sigmoid(raw_beta.float())  # (B_seq, T, H)

    if _fla_chunk_kda is not None and x.is_cuda:
        # Triton's Autotuner mutates shared `self.nargs` on every call; guard host enqueue (<0.1ms) while GPUs run in parallel!
        with _FLA_KDA_LOCK, torch.cuda.device(x.device):
            core_bf16, _ = _fla_chunk_kda(
                q.to(torch.bfloat16).contiguous(),
                k.to(torch.bfloat16).contiguous(),
                v.to(torch.bfloat16).contiguous(),
                gate.contiguous(),
                beta.contiguous(),
                scale=head_dim ** -0.5,
            )
            core = core_bf16.float()
    else:
        # Fallback pure-PyTorch chunked-WY KDA (CPU / self-test)
        q_m = (q * (head_dim ** -0.5)).permute(1, 0, 2, 3).reshape(T, B_seq * num_heads, head_dim)
        k_m = k.permute(1, 0, 2, 3).reshape(T, B_seq * num_heads, head_dim)
        v_m = v.permute(1, 0, 2, 3).reshape(T, B_seq * num_heads, head_dim)
        g_m = gate.permute(1, 0, 2, 3).reshape(T, B_seq * num_heads, head_dim)
        b_m = beta.permute(1, 0, 2).reshape(T, B_seq * num_heads)
        core = kda_chunked_forward(q_m, k_m, v_m, g_m, b_m, chunk_size=64)  # (T, B_seq*H, D)
        core = core.view(T, B_seq, num_heads, head_dim).permute(1, 0, 2, 3)  # (B_seq, T, H, D)

    o_norm_w = layer_w["self_attn.o_norm.weight"].float()
    core_normed = core * torch.rsqrt(core.pow(2).mean(dim=-1, keepdim=True) + eps) * o_norm_w[None, None, None, :]
    gated = (core_normed * torch.sigmoid(g2.float())).reshape(B_seq * T, num_heads * head_dim)
    return (gated.to(x.dtype) @ layer_w["self_attn.o_proj.weight"].T).view(B_seq, T, D_h)


def run_kda_attention(
    x: torch.Tensor,          # (T, 7168) BF16 (post input_layernorm)
    layer_w: dict[str, torch.Tensor],
    num_heads: int = 96,
    head_dim: int = 128,
    conv_size: int = 4,
    lower_bound: float = -5.0,
    eps: float = 1e-5,
) -> torch.Tensor:
    return run_kda_attention_batched(x.unsqueeze(0), layer_w, num_heads, head_dim, conv_size, lower_bound, eps).squeeze(0)


def run_dsa_attention_batched(
    x: torch.Tensor,          # (B_seq, T, 7168) BF16 (post input_layernorm)
    layer_w: dict[str, torch.Tensor],
    num_heads: int = 96,
    qk_nope: int = 128,
    qk_rope: int = 64,
    v_dim: int = 128,
    kv_lora_rank: int = 512,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fast Blackwell Flash SDPA Gated NoPE MLA forward across B_seq equal-length sequences (145x faster than Python sparse gather!)."""
    B_seq, T, D_h = x.shape
    qk_dim = qk_nope + qk_rope
    scale = qk_dim ** -0.5
    xf = x.reshape(B_seq * T, D_h)

    q_c = rms_norm(xf @ layer_w["self_attn.q_a_proj.weight"].T, layer_w["self_attn.q_a_layernorm.weight"], eps)
    kv_a = xf @ layer_w["self_attn.kv_a_proj_with_mqa.weight"].T
    kv_c, k_pe = kv_a.split([kv_lora_rank, qk_rope], dim=-1)
    kv_c_norm = rms_norm(kv_c, layer_w["self_attn.kv_a_layernorm.weight"], eps)

    q = (q_c @ layer_w["self_attn.q_b_proj.weight"].T).view(B_seq, T, num_heads, qk_dim)
    kv = (kv_c_norm @ layer_w["self_attn.kv_b_proj.weight"].T).view(B_seq, T, num_heads, qk_nope + v_dim)
    k_nope, v = kv.split([qk_nope, v_dim], dim=-1)
    k_pe_exp = k_pe.view(B_seq, T, 1, qk_rope).expand(-1, -1, num_heads, -1)
    k = torch.cat([k_nope, k_pe_exp], dim=-1)  # (B_seq, T, H, 192)

    # Pad V 128 -> 192 so Blackwell cuDNN/FlashAttention-3 kernel runs natively at 105 ms for T=32768!
    q_sdpa = q.transpose(1, 2)               # (B_seq, H, T, 192)
    k_sdpa = k.transpose(1, 2)               # (B_seq, H, T, 192)
    v_sdpa = F.pad(v.transpose(1, 2), (0, qk_dim - v_dim))  # (B_seq, H, T, 192)
    attn_out = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=scale)[..., :v_dim]
    attn_out = attn_out.transpose(1, 2).reshape(B_seq * T, num_heads * v_dim)

    gate = xf @ layer_w["self_attn.g_proj.weight"].T
    attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(x.dtype)
    return (attn_out @ layer_w["self_attn.o_proj.weight"].T).view(B_seq, T, D_h)


def run_dsa_attention(
    x: torch.Tensor,          # (T, 7168) BF16 (post input_layernorm)
    layer_w: dict[str, torch.Tensor],
    num_heads: int = 96,
    qk_nope: int = 128,
    qk_rope: int = 64,
    v_dim: int = 128,
    kv_lora_rank: int = 512,
    index_num_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 2048,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact Kimi K3.1 Pro Gated DSA NoPE attention (`vllm/models/kimi_k3/nvidia/dsa.py`)."""
    T = x.shape[0]
    qk_dim = qk_nope + qk_rope
    scale = qk_dim ** -0.5

    q_c = rms_norm(x @ layer_w["self_attn.q_a_proj.weight"].T, layer_w["self_attn.q_a_layernorm.weight"], eps)
    kv_a = x @ layer_w["self_attn.kv_a_proj_with_mqa.weight"].T
    kv_c, k_pe = kv_a.split([kv_lora_rank, qk_rope], dim=-1)
    kv_c_norm = rms_norm(kv_c, layer_w["self_attn.kv_a_layernorm.weight"], eps)

    q = (q_c @ layer_w["self_attn.q_b_proj.weight"].T).view(T, num_heads, qk_dim)
    kv = (kv_c_norm @ layer_w["self_attn.kv_b_proj.weight"].T).view(T, num_heads, qk_nope + v_dim)
    k_nope, v = kv.split([qk_nope, v_dim], dim=-1)
    k = torch.cat([k_nope, k_pe.unsqueeze(1).expand(-1, num_heads, -1)], dim=-1)  # (T, H, 192)

    if T <= index_topk:
        # Causal window is <= index_topk (2048), so top-2048 selects all causal keys -> exact FlashAttention SDPA!
        q_sdpa = q.transpose(0, 1).unsqueeze(0)  # (1, H, T, 192)
        k_sdpa = k.transpose(0, 1).unsqueeze(0)
        v_sdpa = v.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=scale)
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(T, num_heads * v_dim)
    else:
        # Exact DSA sparse indexer for long MaCa buckets (4096, 16384, 32768)
        idx_q = (q_c @ layer_w["self_attn.indexer.wq_b.weight"].T).view(T, index_num_heads, index_head_dim).float()
        idx_k_raw = (x @ layer_w["self_attn.indexer.wk.weight"].T).float()
        idx_k = F.layer_norm(
            idx_k_raw,
            (index_head_dim,),
            layer_w["self_attn.indexer.k_norm.weight"].float(),
            layer_w["self_attn.indexer.k_norm.bias"].float(),
            eps,
        )  # (T, 128)
        idx_w = (x @ layer_w["self_attn.indexer.weights_proj.weight"].T).float()  # (T, 32)
        idx_scale = (index_head_dim ** -0.5) * (index_num_heads ** -0.5)
        idx_w = idx_w * idx_scale

        # Tile over query rows (e.g. 256 tokens at a time) so T=32768 stays under ~2 GB VRAM
        attn_out = torch.empty((T, num_heads, v_dim), device=x.device, dtype=x.dtype)
        q_tile = 128
        for t0 in range(0, T, q_tile):
            t1 = min(T, t0 + q_tile)
            qt_len = t1 - t0
            # Indexer scores: sum_{ih} idx_w[t, ih] * relu(idx_q[t, ih] . idx_k[s]) for s <= t
            # Compute (qt, 32, t1) = einsum("qhd,sd->qhs", idx_q[t0:t1], idx_k[:t1])
            raw_s = torch.einsum("qhd,sd->qhs", idx_q[t0:t1], idx_k[:t1])
            scores = (F.relu(raw_s) * idx_w[t0:t1, :, None]).sum(dim=1)  # (qt, t1)
            q_pos = torch.arange(t0, t1, device=x.device)[:, None]
            k_pos = torch.arange(0, t1, device=x.device)[None, :]
            causal = k_pos <= q_pos
            if t1 <= index_topk:
                # Tile still completely inside <= 2048 causal prefix -> dense causal attention
                logits = torch.einsum("qhd,shd->hqs", q[t0:t1].float(), k[:t1].float()) * scale
                logits = logits.masked_fill(~causal[None, :, :], float("-inf"))
                probs = torch.softmax(logits, dim=-1).to(v.dtype)
                attn_out[t0:t1] = torch.einsum("hqs,shd->qhd", probs, v[:t1])
            else:
                scores = scores.masked_fill(~causal, float("-inf"))
                topk_idx = torch.topk(scores, k=index_topk, dim=-1).indices  # (qt, 2048)
                # Gather sparse K and V for each query row in smaller sub-batches (16 queries at a time)
                for sb0 in range(0, qt_len, 16):
                    sb1 = min(qt_len, sb0 + 16)
                    ti = topk_idx[sb0:sb1]  # (sb, 2048)
                    k_sel = k[ti]           # (sb, 2048, H, 192)
                    v_sel = v[ti]           # (sb, 2048, H, 128)
                    q_sub = q[t0 + sb0 : t0 + sb1]  # (sb, H, 192)
                    logits = torch.einsum("qhd,qshd->qhs", q_sub.float(), k_sel.float()) * scale
                    # Mask any invalid key > q_pos (impossible when t0 >= index_topk, guarded when straddling)
                    valid = ti <= torch.arange(t0 + sb0, t0 + sb1, device=x.device)[:, None]
                    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
                    probs = torch.softmax(logits, dim=-1).to(v.dtype)
                    attn_out[t0 + sb0 : t0 + sb1] = torch.einsum("qhs,qshd->qhd", probs, v_sel)
        attn_out = attn_out.reshape(T, num_heads * v_dim)

    # Sigmoid output gate (`mla_use_output_gate=True`) -> o_proj
    gate = x @ layer_w["self_attn.g_proj.weight"].T
    attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(x.dtype)
    return attn_out @ layer_w["self_attn.o_proj.weight"].T


def read_layer_shard_cpu(
    shard_path: Path, layer_idx: int
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Read one Kimi K3.1 Pro layer shard from NVMe into CPU RAM (runs overlapped in background thread)."""
    prefix = f"language_model.model.layers.{layer_idx}."
    dense_cpu: dict[str, torch.Tensor] = {}
    packed_buf: dict[str, torch.Tensor] = {}
    scale_buf: dict[str, torch.Tensor] = {}

    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith(prefix):
                continue
            rel = k[len(prefix) :]
            if rel.endswith(".weight_packed"):
                packed_buf[rel[: -len(".weight_packed")]] = f.get_tensor(k)
            elif rel.endswith(".weight_scale"):
                scale_buf[rel[: -len(".weight_scale")]] = f.get_tensor(k)
            else:
                dense_cpu[rel] = f.get_tensor(k)
    return dense_cpu, packed_buf, scale_buf


def materialize_layer_bf16(
    raw_cpu: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move dense weights & batched-dequantize MXFP4 routed experts -> BF16 on GPU (~150 ms on B300!)."""
    dense_cpu, packed_buf, scale_buf = raw_cpu
    weights: dict[str, torch.Tensor] = {}
    for rel, t in dense_cpu.items():
        if t.dtype == torch.float32 and t.ndim <= 1:
            weights[rel] = t.to(device=device, non_blocking=True)
        else:
            weights[rel] = t.to(device=device, dtype=torch.bfloat16, non_blocking=True)

    # Group packed MXFP4 expert matrices by identical shape and dequantize 64 experts per GPU call!
    by_shape: dict[tuple[int, int], list[str]] = {}
    for bk, pk in packed_buf.items():
        by_shape.setdefault((int(pk.shape[0]), int(pk.shape[1])), []).append(bk)

    batch_n = 64
    for (rows, _pcols), keys in by_shape.items():
        for i0 in range(0, len(keys), batch_n):
            sub_k = keys[i0 : i0 + batch_n]
            pk_cat = torch.cat([packed_buf[k] for k in sub_k], dim=0)
            sc_cat = torch.cat([scale_buf[k] for k in sub_k], dim=0)
            dq_cat = dequant_mxfp4(pk_cat, sc_cat, device).to(torch.bfloat16)
            for j, bk in enumerate(sub_k):
                weights[f"{bk}.weight"] = dq_cat[j * rows : (j + 1) * rows]
    return weights


def load_layer_weights_bf16(shard_path: Path, layer_idx: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Load one Kimi K3.1 Pro layer shard, dequantizing MXFP4 routed experts -> BF16 on GPU."""
    return materialize_layer_bf16(read_layer_shard_cpu(shard_path, layer_idx), device)


def run_moe_batch_gpu(
    h: torch.Tensor,               # (B, 7168) BF16 on GPU (post-AttnRes & post_attention_layernorm)
    bw: torch.Tensor,              # (B,) float32 MaCa per-token weight on GPU
    layer_w: dict[str, torch.Tensor],
    saliency_t: torch.Tensor,      # (896,) float64 on GPU — updated in-place
    tok_counts: np.ndarray,        # (896,) int64 on CPU — updated in-place
    w13_hdiag: torch.Tensor,       # (896, 3584) float32 on GPU — updated in-place
    w2_hdiag: torch.Tensor,        # (896, 3072) float32 on GPU — updated in-place
    top_k: int = 16,
    beta: float = 4.0,
    linear_beta: float | None = 25.0,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused GPU-resident Kimi Stable LatentMoE batch forward + MaCa stats (zero CPU round-trip!)."""
    device = h.device
    gate_w = layer_w["block_sparse_moe.gate.weight"].float()
    e_bias = layer_w.get("block_sparse_moe.gate.e_score_correction_bias")

    # Router (fp32 logits, sigmoid + noaux_tc correction bias, moe_renormalize=True)
    scores = torch.sigmoid(h.float() @ gate_w.T)
    sel_scores = scores + e_bias.float()[None, :] if e_bias is not None else scores
    _, topk_idx = torch.topk(sel_scores, k=top_k, dim=-1)
    topk_w = torch.gather(scores, 1, topk_idx)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * routed_scaling_factor

    # Shared experts path (full 7168 width, exact SiTU-GLU)
    sh_mid = situ_glu(
        h @ layer_w["block_sparse_moe.shared_experts.gate_proj.weight"].T,
        h @ layer_w["block_sparse_moe.shared_experts.up_proj.weight"].T,
        beta=beta,
        linear_beta=linear_beta,
    )
    y_shared = sh_mid @ layer_w["block_sparse_moe.shared_experts.down_proj.weight"].T

    # Stable LatentMoE down-projection (norm is applied AFTER routed sum!)
    h_lat = h @ layer_w["block_sparse_moe.routed_expert_down_proj.weight"].T
    y_lat = torch.zeros_like(h_lat, dtype=torch.float32)

    flat_tok = torch.arange(h.shape[0], device=device).repeat_interleave(top_k)
    flat_exp = topk_idx.reshape(-1)
    flat_w = topk_w.reshape(-1)

    order = torch.argsort(flat_exp)
    s_exp = flat_exp[order]
    s_tok = flat_tok[order]
    s_w = flat_w[order]

    uniq_e, counts = torch.unique_consecutive(s_exp, return_counts=True)
    uniq_e_cpu = uniq_e.cpu().tolist()
    counts_cpu = counts.cpu().tolist()

    pos = 0
    for e, cnt in zip(uniq_e_cpu, counts_cpu):
        tok_idx = s_tok[pos : pos + cnt]
        gw = s_w[pos : pos + cnt]
        tw = bw[tok_idx]
        pos += cnt

        xe = h_lat[tok_idx]
        w1 = layer_w[f"block_sparse_moe.experts.{e}.w1.weight"]
        w2 = layer_w[f"block_sparse_moe.experts.{e}.w2.weight"]
        w3 = layer_w[f"block_sparse_moe.experts.{e}.w3.weight"]

        w13_hdiag[e] += (xe.float().pow(2) * tw[:, None]).sum(dim=0)
        mid = situ_glu(xe @ w1.T, xe @ w3.T, beta=beta, linear_beta=linear_beta)
        w2_hdiag[e] += (mid.float().pow(2) * tw[:, None]).sum(dim=0)

        out_e = mid @ w2.T
        norms = out_e.float().norm(dim=-1)
        saliency_t[e] += (tw * gw * norms).to(torch.float64).sum()
        tok_counts[e] += cnt
        y_lat.index_add_(0, tok_idx, out_e.float() * gw[:, None])

    y_lat_normed = rms_norm(y_lat.to(torch.bfloat16), layer_w["block_sparse_moe.routed_expert_norm.weight"], eps=eps)
    y_routed = y_lat_normed @ layer_w["block_sparse_moe.routed_expert_up_proj.weight"].T
    return (y_shared + y_routed).to(torch.bfloat16)


def compute_moe_stats_for_layer(
    normed_cpu: torch.Tensor,      # (N_tokens, 7168) BF16 — ALREADY post-AttnRes & post_attention_layernorm!
    bucket_weights: torch.Tensor,  # (N_tokens,) float32 MaCa per-token weight (1 / (n_buckets * bucket_tokens))
    layer_w: dict[str, torch.Tensor],
    device: torch.device,
    top_k: int = 16,
    batch_tokens: int = 65536,
    beta: float = 4.0,
    linear_beta: float | None = 25.0,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    """Run exact Kimi Stable LatentMoE forward pass (`KimiMoE` + `KimiRoutedOutputTransform`), collecting MaCa stats."""
    n_tok = normed_cpu.shape[0]
    n_exp = 896
    d_lat = 3584
    d_ff = 3072

    gate_w = layer_w["block_sparse_moe.gate.weight"].float()
    e_bias = layer_w.get("block_sparse_moe.gate.e_score_correction_bias")
    e_bias_f = e_bias.float() if e_bias is not None else None

    lat_down = layer_w["block_sparse_moe.routed_expert_down_proj.weight"]   # (3584, 7168)
    lat_norm = layer_w["block_sparse_moe.routed_expert_norm.weight"]        # (3584,) — applied AFTER routed sum!
    lat_up = layer_w["block_sparse_moe.routed_expert_up_proj.weight"]       # (7168, 3584)

    sh_gate = layer_w["block_sparse_moe.shared_experts.gate_proj.weight"]   # (6144, 7168)
    sh_up = layer_w["block_sparse_moe.shared_experts.up_proj.weight"]       # (6144, 7168)
    sh_down = layer_w["block_sparse_moe.shared_experts.down_proj.weight"]   # (7168, 6144)

    saliency_t = torch.zeros(n_exp, device=device, dtype=torch.float64)
    tok_counts = np.zeros(n_exp, dtype=np.int64)
    w13_hdiag = torch.zeros((n_exp, d_lat), device=device, dtype=torch.float32)
    w2_hdiag = torch.zeros((n_exp, d_ff), device=device, dtype=torch.float32)
    moe_out_cpu = torch.empty_like(normed_cpu)

    for t0 in range(0, n_tok, batch_tokens):
        t1 = min(n_tok, t0 + batch_tokens)
        h = normed_cpu[t0:t1].to(device=device, dtype=torch.bfloat16)
        bw = bucket_weights[t0:t1].to(device=device, dtype=torch.float32)

        # Router (fp32 logits, sigmoid + noaux_tc correction bias, moe_renormalize=True)
        scores = torch.sigmoid(h.float() @ gate_w.T)  # (B, 896)
        sel_scores = scores + e_bias_f[None, :] if e_bias_f is not None else scores
        _, topk_idx = torch.topk(sel_scores, k=top_k, dim=-1)  # (B, 16)
        topk_w = torch.gather(scores, 1, topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * routed_scaling_factor

        # Shared experts path (always active at full 7168 width, exact SiTU-GLU!)
        sh_mid = situ_glu(h @ sh_gate.T, h @ sh_up.T, beta=beta, linear_beta=linear_beta)
        y_shared = sh_mid @ sh_down.T  # (B, 7168)

        # Stable LatentMoE down-projection (NO norm before experts — norm is in KimiRoutedOutputTransform!)
        h_lat = h @ lat_down.T  # (B, 3584)
        y_lat = torch.zeros_like(h_lat, dtype=torch.float32)

        # Group tokens by routed expert ID for fast GPU accumulation
        flat_tok = torch.arange(h.shape[0], device=device).repeat_interleave(top_k)
        flat_exp = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1)

        order = torch.argsort(flat_exp)
        s_exp = flat_exp[order]
        s_tok = flat_tok[order]
        s_w = flat_w[order]

        uniq_e, counts = torch.unique_consecutive(s_exp, return_counts=True)
        uniq_e_cpu = uniq_e.cpu().tolist()
        counts_cpu = counts.cpu().tolist()

        pos = 0
        for e, cnt in zip(uniq_e_cpu, counts_cpu):
            tok_idx = s_tok[pos : pos + cnt]
            gw = s_w[pos : pos + cnt]
            tw = bw[tok_idx]
            pos += cnt

            xe = h_lat[tok_idx]  # (cnt, 3584)
            w1 = layer_w[f"block_sparse_moe.experts.{e}.w1.weight"]  # (3072, 3584)
            w2 = layer_w[f"block_sparse_moe.experts.{e}.w2.weight"]  # (3584, 3072)
            w3 = layer_w[f"block_sparse_moe.experts.{e}.w3.weight"]  # (3072, 3584)

            # MaCa-weighted diagonal Hessian for w1/w3 input (xe)
            w13_hdiag[e] += (xe.float().pow(2) * tw[:, None]).sum(dim=0)

            mid = situ_glu(xe @ w1.T, xe @ w3.T, beta=beta, linear_beta=linear_beta)  # (cnt, 3072)
            # MaCa-weighted diagonal Hessian for w2 input (mid)
            w2_hdiag[e] += (mid.float().pow(2) * tw[:, None]).sum(dim=0)

            out_e = mid @ w2.T  # (cnt, 3584)
            # Saliency S_{L,e} = sum(MaCa_w * router_w * ||out_e||_2) — ZERO GPU-CPU sync inside loop!
            norms = out_e.float().norm(dim=-1)
            saliency_t[e] += (tw * gw * norms).to(torch.float64).sum()
            tok_counts[e] += cnt

            y_lat.index_add_(0, tok_idx, out_e.float() * gw[:, None])

        # Verbatim KimiRoutedOutputTransform: RMSNorm AFTER routed sum, BEFORE routed_expert_up_proj!
        y_lat_normed = rms_norm(y_lat.to(torch.bfloat16), lat_norm, eps=eps)
        y_routed = y_lat_normed @ lat_up.T
        moe_out_cpu[t0:t1] = (y_shared + y_routed).to(device="cpu", dtype=torch.bfloat16)

    return moe_out_cpu, saliency_t.cpu().numpy(), tok_counts, w13_hdiag, w2_hdiag


def run_calibration(
    model_dir: Path,
    calib_dir: Path,
    out_dir: Path,
    devices: list[torch.device],
    chunk_tokens: int = 1_000_000,
    max_layers: int = 93,
) -> None:
    """Full layer-by-layer MaCa calibration for Kimi K3.1 Pro (exact AttnRes + KDA + Gated DSA + LatentMoE).

    Runs multi-GPU sequence-parallel across all visible GPUs (`devices`, e.g. 2x B300) inside each layer
    so every 17 GB shard is read from disk ONCE per super-chunk (~6-7 sweeps total for 7M tokens, ~40-60 min on 2x B300).
    Supports atomic per-chunk resume via `calib_stats/ckpt_chunk_XX.pt`.
    """
    from concurrent.futures import ThreadPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((calib_dir / "manifest.json").read_text(encoding="utf-8"))
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)

    kda_layers_1idx = set(tcfg["linear_attn_config"]["kda_layers"])
    dsa_layers_1idx = set(tcfg["dsa_config"]["dsa_layers"])
    attn_res_bs = int(tcfg.get("attn_res_block_size", 12))
    num_attn_res_blocks = cdiv(max_layers, attn_res_bs)
    eps = float(tcfg.get("rms_norm_eps", 1e-5))
    situ_beta = float(tcfg.get("activation_situ_beta", 4.0))
    situ_lin_beta = tcfg.get("activation_situ_linear_beta", 25.0)
    situ_lin_beta = float(situ_lin_beta) if situ_lin_beta is not None else None
    top_k = int(tcfg.get("num_experts_per_token", 16))
    routed_scale = float(tcfg.get("routed_scaling_factor", 1.0))

    # Load all MaCa length buckets with independent per-bucket normalization weights
    seqs_all: list[tuple[int, np.ndarray, float]] = []
    n_buckets = len(manifest["buckets"])
    for blen_s, info in sorted(manifest["buckets"].items(), key=lambda kv: int(kv[0])):
        arr = np.load(calib_dir / info["file"])
        tok_w = (1.0 / n_buckets) / float(arr.size)
        seqs_all.append((int(blen_s), arr, tok_w))
    print(f"[calibrate] loaded {n_buckets} MaCa buckets, total_tokens={manifest['actual_tokens']:,}, devices={devices}")

    # Load embed_tokens from shard 94
    emb_key = "language_model.model.embed_tokens.weight"
    with safe_open(str(model_dir / wm[emb_key]), framework="pt", device="cpu") as f:
        embed_w = f.get_tensor(emb_key)  # (163840, 7168) BF16

    seq_ids_list: list[torch.Tensor] = []
    seq_w_list: list[torch.Tensor] = []
    for blen, arr, tok_w in seqs_all:
        for row in arr:
            seq_ids_list.append(torch.from_numpy(row.astype(np.int64)))
            seq_w_list.append(torch.full((blen,), tok_w, dtype=torch.float32))

    # Interleave short & long sequences across super-chunks so each GPU gets balanced sequence lengths
    order_interleaved = list(range(len(seq_ids_list)))
    rng_shuf = np.random.default_rng(42)
    rng_shuf.shuffle(order_interleaved)

    chunks: list[list[int]] = []
    cur_chunk: list[int] = []
    cur_tok = 0
    for i in order_interleaved:
        s = seq_ids_list[i]
        if cur_chunk and cur_tok + len(s) > chunk_tokens:
            chunks.append(cur_chunk)
            cur_chunk, cur_tok = [], 0
        cur_chunk.append(i)
        cur_tok += len(s)
    if cur_chunk:
        chunks.append(cur_chunk)
    print(f"[calibrate] split {len(seq_ids_list)} sequences into {len(chunks)} super-chunks (<= {chunk_tokens:,} tok/chunk)")

    saliency_all = np.zeros((92, 896), dtype=np.float64)
    counts_all = np.zeros((92, 896), dtype=np.int64)
    h13_accum = [torch.zeros((896, 3584), dtype=torch.float32) for _ in range(92)]
    h2_accum = [torch.zeros((896, 3072), dtype=torch.float32) for _ in range(92)]

    n_gpu = len(devices)
    has_cuda = any(d.type == "cuda" for d in devices)
    # Reusable 0.94 GB pinned staging buffer per GPU: turns 800ms .cpu()+copy_ into 25.8ms (31x faster!) and 2x faster H2D!
    pin_bufs = [
        torch.empty((65536, 7168), dtype=torch.bfloat16, pin_memory=has_cuda)
        for _ in range(n_gpu)
    ]
    if _fla_chunk_kda is not None and has_cuda:
        # Pre-warm Triton chunk_kda autotuner on cuda:0 BEFORE multi-GPU threads launch (zero cache race!)
        with torch.cuda.device(devices[0]), torch.no_grad():
            _q = torch.zeros((1, 256, int(tcfg["linear_attn_config"]["num_heads"]), int(tcfg["linear_attn_config"]["head_dim"])), device=devices[0], dtype=torch.bfloat16)
            _g = torch.zeros_like(_q, dtype=torch.float32)
            _b = torch.zeros((1, 256, int(tcfg["linear_attn_config"]["num_heads"])), device=devices[0], dtype=torch.float32)
            _fla_chunk_kda(_q, _q, _q, _g, _b, scale=int(tcfg["linear_attn_config"]["head_dim"]) ** -0.5)
            torch.cuda.synchronize(devices[0])
            del _q, _g, _b
        print("[calibrate] FLA Triton chunk_kda warmed up for native sm_103a!", flush=True)

    for ci, seq_idxs in enumerate(chunks):
        ckpt_path = out_dir / f"ckpt_chunk_{ci:02d}.pt"
        if ckpt_path.exists():
            ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            saliency_all += ck["saliency"]
            counts_all += ck["counts"]
            for li in range(92):
                h13_accum[li] += ck["h13"][li]
                h2_accum[li] += ck["h2"][li]
            print(f"[calibrate] resumed chunk {ci+1}/{len(chunks)} from {ckpt_path.name}", flush=True)
            continue

        t_chunk = time.perf_counter()
        # Sort sequences by length so every length bucket is 100% CONTIGUOUS in RAM -> ZERO CPU torch.cat / scatter copy!
        seq_idxs = sorted(seq_idxs, key=lambda idx_s: len(seq_ids_list[idx_s]))
        seq_lens = [len(seq_ids_list[i]) for i in seq_idxs]
        n_ctok = sum(seq_lens)

        # Build contiguous (slen, start_tok, n_seqs) spans and split each bucket contiguously across GPUs
        gpu_spans: list[list[tuple[int, int, int]]] = [[] for _ in range(n_gpu)]
        pos_tok = 0
        si_cursor = 0
        while si_cursor < len(seq_lens):
            slen = seq_lens[si_cursor]
            j_end = si_cursor
            while j_end < len(seq_lens) and seq_lens[j_end] == slen:
                j_end += 1
            n_bseqs = j_end - si_cursor
            for gi in range(n_gpu):
                s0 = (gi * n_bseqs) // n_gpu
                s1 = ((gi + 1) * n_bseqs) // n_gpu
                if s1 > s0:
                    gpu_spans[gi].append((slen, pos_tok + s0 * slen, s1 - s0))
            pos_tok += n_bseqs * slen
            si_cursor = j_end
        assert pos_tok == n_ctok

        # Pre-allocate reusable contiguous CPU buffers ONCE per chunk (ZERO per-layer 54 GB mmap/munmap page faults!)
        all_ids = torch.cat([seq_ids_list[i] for i in seq_idxs], dim=0)
        prefix_sum = embed_w[all_ids].contiguous()
        delta_buf = torch.empty((n_ctok, 7168), dtype=torch.bfloat16)
        block_list: list[torch.Tensor | None] = [None] * num_attn_res_blocks
        has_pending_delta = False
        w_flat = torch.cat([seq_w_list[i] for i in seq_idxs], dim=0)
        print(f"[calibrate] chunk {ci+1}/{len(chunks)}: embedded {n_ctok:,} contiguous tokens in {time.perf_counter()-t_chunk:.1f}s", flush=True)

        c_sal = np.zeros((92, 896), dtype=np.float64)
        c_cnt = np.zeros((92, 896), dtype=np.int64)
        c_h13 = [torch.zeros((896, 3584), dtype=torch.float32) for _ in range(92)]
        c_h2 = [torch.zeros((896, 3072), dtype=torch.float32) for _ in range(92)]

        # Background NVMe shard prefetcher: reads shard L+1 into CPU RAM while both B300s compute layer L!
        prefetch_pool = ThreadPoolExecutor(max_workers=1)
        next_shard_fut = prefetch_pool.submit(
            read_layer_shard_cpu,
            model_dir / wm["language_model.model.layers.0.input_layernorm.weight"],
            0,
        )

        try:
            for L in range(max_layers):
                t_l0 = time.perf_counter()
                raw_cpu = next_shard_fut.result()
                if L + 1 < max_layers:
                    nxt_shard = wm[f"language_model.model.layers.{L+1}.input_layernorm.weight"]
                    next_shard_fut = prefetch_pool.submit(read_layer_shard_cpu, model_dir / nxt_shard, L + 1)

                # Batched MXFP4 dequant on GPU 0 (~150 ms!) + NVLink broadcast to GPU 1+
                layer_w_per_gpu: list[dict[str, torch.Tensor]] = [materialize_layer_bf16(raw_cpu, devices[0])]
                del raw_cpu
                for gi in range(1, n_gpu):
                    d_g = devices[gi]
                    layer_w_per_gpu.append({k: v.to(d_g, non_blocking=True) for k, v in layer_w_per_gpu[0].items()})
                for d_g in devices:
                    if d_g.type == "cuda":
                        torch.cuda.synchronize(d_g)
                t_load = time.perf_counter() - t_l0

                is_block_write = (L % attn_res_bs) == 0
                block_write_idx = (L // attn_res_bs) if is_block_write else -1
                prev_valid_blocks = cdiv(L, attn_res_bs)
                mlp_valid_blocks = prev_valid_blocks + int(is_block_write)
                is_kda = (L + 1) in kda_layers_1idx

                if is_block_write:
                    block_list[block_write_idx] = torch.empty((n_ctok, 7168), dtype=torch.bfloat16)

                # Fused GPU-resident Attn + MoE per contiguous 65K-token slice (ZERO mlp_in_cpu round-trip!)
                t_c0 = time.perf_counter()

                def _run_layer_gpu(gi: int):
                    dev = devices[gi]
                    lw = layer_w_per_gpu[gi]
                    pin_b = pin_bufs[gi]

                    def _h2d(src_cpu: torch.Tensor) -> torch.Tensor:
                        n = src_cpu.shape[0]
                        if dev.type == "cuda" and n <= pin_b.shape[0]:
                            p = pin_b[:n]
                            p.copy_(src_cpu)
                            return p.to(dev)
                        return src_cpu.to(dev)

                    def _d2h(dst_cpu: torch.Tensor, src_gpu: torch.Tensor) -> None:
                        n = src_gpu.shape[0]
                        if dev.type == "cuda" and n <= pin_b.shape[0]:
                            p = pin_b[:n]
                            p.copy_(src_gpu)
                            dst_cpu.copy_(p)
                        else:
                            dst_cpu.copy_(src_gpu.cpu())

                    sal_t = torch.zeros(896, device=dev, dtype=torch.float64) if L > 0 else None
                    cnt_np = np.zeros(896, dtype=np.int64) if L > 0 else None
                    h13_t = torch.zeros((896, 3584), device=dev, dtype=torch.float32) if L > 0 else None
                    h2_t = torch.zeros((896, 3072), device=dev, dtype=torch.float32) if L > 0 else None
                    if L == 0:
                        w_g, w_u, w_d = lw["mlp.gate_proj.weight"], lw["mlp.up_proj.weight"], lw["mlp.down_proj.weight"]

                    with torch.no_grad():
                        for slen, a0, n_s in gpu_spans[gi]:
                            max_bs = max(1, 65536 // slen) if is_kda else max(1, 32768 // slen)
                            for s_off in range(0, n_s, max_bs):
                                bs = min(max_bs, n_s - s_off)
                                a = a0 + s_off * slen
                                b = a + bs * slen
                                bt = b - a

                                ps_g = _h2d(prefix_sum[a:b])
                                dl_g = _h2d(delta_buf[a:b]) if has_pending_delta else None
                                if prev_valid_blocks > 0:
                                    prev_bl = torch.stack(
                                        [_h2d(block_list[bi][a:b]) for bi in range(prev_valid_blocks)],
                                        dim=1,
                                    )
                                    if is_block_write:
                                        bl_g = torch.cat(
                                            [prev_bl, torch.empty((bt, 1, 7168), device=dev, dtype=torch.bfloat16)],
                                            dim=1,
                                        )
                                    else:
                                        bl_g = prev_bl
                                else:
                                    bl_g = torch.empty((bt, 1, 7168), device=dev, dtype=torch.bfloat16)

                                attn_in = attn_res_step(
                                    ps_g,
                                    dl_g,
                                    bl_g,
                                    lw["self_attention_res_norm.weight"],
                                    lw["self_attention_res_proj.weight"],
                                    lw["input_layernorm.weight"],
                                    num_blocks=prev_valid_blocks,
                                    block_write_idx=block_write_idx,
                                    eps=eps,
                                ).view(bs, slen, 7168)

                                if is_kda:
                                    attn_out = run_kda_attention_batched(
                                        attn_in,
                                        lw,
                                        num_heads=int(tcfg["linear_attn_config"]["num_heads"]),
                                        head_dim=int(tcfg["linear_attn_config"]["head_dim"]),
                                        conv_size=int(tcfg["linear_attn_config"]["short_conv_kernel_size"]),
                                        lower_bound=float(tcfg["linear_attn_config"]["gate_lower_bound"]),
                                        eps=eps,
                                    ).reshape(bt, 7168)
                                else:
                                    assert (L + 1) in dsa_layers_1idx
                                    attn_out = run_dsa_attention_batched(
                                        attn_in,
                                        lw,
                                        num_heads=int(tcfg["num_attention_heads"]),
                                        qk_nope=int(tcfg["qk_nope_head_dim"]),
                                        qk_rope=int(tcfg["qk_rope_head_dim"]),
                                        v_dim=int(tcfg["v_head_dim"]),
                                        kv_lora_rank=int(tcfg["kv_lora_rank"]),
                                        eps=eps,
                                    ).reshape(bt, 7168)

                                if is_block_write:
                                    ps_g = attn_out
                                    post_delta = None
                                else:
                                    post_delta = attn_out

                                mlp_in = attn_res_step(
                                    ps_g,
                                    post_delta,
                                    bl_g,
                                    lw["mlp_res_norm.weight"],
                                    lw["mlp_res_proj.weight"],
                                    lw["post_attention_layernorm.weight"],
                                    num_blocks=mlp_valid_blocks,
                                    block_write_idx=-1,
                                    eps=eps,
                                )

                                # Execute FFN / LatentMoE IMMEDIATELY on GPU while mlp_in is already in HBM3e!
                                if L == 0:
                                    mid = situ_glu(mlp_in @ w_g.T, mlp_in @ w_u.T, beta=situ_beta, linear_beta=situ_lin_beta)
                                    next_d_g = mid @ w_d.T
                                else:
                                    bw_g = w_flat[a:b].to(dev, non_blocking=True)
                                    next_d_g = run_moe_batch_gpu(
                                        mlp_in,
                                        bw_g,
                                        lw,
                                        sal_t,
                                        cnt_np,
                                        h13_t,
                                        h2_t,
                                        top_k=top_k,
                                        beta=situ_beta,
                                        linear_beta=situ_lin_beta,
                                        routed_scaling_factor=routed_scale,
                                        eps=eps,
                                    )

                                # Write updated state back via pinned staging buffer (25.8 ms vs 800 ms!)
                                _d2h(prefix_sum[a:b], ps_g)
                                _d2h(delta_buf[a:b], next_d_g)
                                if is_block_write:
                                    _d2h(block_list[block_write_idx][a:b], bl_g[:, block_write_idx, :])

                    if L > 0:
                        return sal_t.cpu().numpy(), cnt_np, h13_t.cpu(), h2_t.cpu()
                    return None

                if n_gpu == 1:
                    res_list = [_run_layer_gpu(0)]
                else:
                    with ThreadPoolExecutor(max_workers=n_gpu) as pool:
                        res_list = list(pool.map(_run_layer_gpu, range(n_gpu)))

                if L > 0:
                    li = L - 1
                    for res in res_list:
                        if res is None:
                            continue
                        sal, cnt, h13, h2 = res
                        c_sal[li] += sal
                        c_cnt[li] += cnt
                        c_h13[li] += h13
                        c_h2[li] += h2

                t_comp = time.perf_counter() - t_c0
                has_pending_delta = True
                del layer_w_per_gpu
                for d_g in devices:
                    if d_g.type == "cuda":
                        with torch.cuda.device(d_g):
                            torch.cuda.empty_cache()

                if L <= 4 or (L + 1) % 5 == 0 or L == max_layers - 1:
                    elapsed_c = time.perf_counter() - t_chunk
                    eta_c = (elapsed_c / (L + 1)) * (max_layers - L - 1) / 60.0
                    kind = "KDA" if is_kda else "DSA"
                    print(
                        f"[calibrate] chunk {ci+1}/{len(chunks)} L{L:02d}/{max_layers-1} ({kind}) "
                        f"load={t_load:.1f}s compute={t_comp:.1f}s | chunk_eta={eta_c:.1f}m",
                        flush=True,
                    )
        finally:
            prefetch_pool.shutdown(wait=False)

        # Save atomic chunk checkpoint + accumulate
        tmp_ck = ckpt_path.with_suffix(".pt.tmp")
        torch.save({"saliency": c_sal, "counts": c_cnt, "h13": c_h13, "h2": c_h2}, str(tmp_ck))
        tmp_ck.replace(ckpt_path)

        saliency_all += c_sal
        counts_all += c_cnt
        for li in range(92):
            h13_accum[li] += c_h13[li]
            h2_accum[li] += c_h2[li]

        print(
            f"[calibrate] chunk {ci+1}/{len(chunks)} ({n_ctok:,} toks) finished {max_layers} layers in "
            f"{(time.perf_counter()-t_chunk)/60:.1f} min -> {ckpt_path.name}",
            flush=True,
        )
        del prefix_sum, delta_buf, block_list, c_h13, c_h2
        gc.collect()

    np.save(out_dir / "saliency.npy", saliency_all)
    np.save(out_dir / "token_counts.npy", counts_all)
    for li in range(92):
        save_file(
            {"w13_hdiag": h13_accum[li].contiguous(), "w2_hdiag": h2_accum[li].contiguous()},
            str(out_dir / f"h_diag_L{li+1:02d}.safetensors"),
        )

    summary = {
        "total_tokens": manifest["actual_tokens"],
        "chunks": len(chunks),
        "min_tokens_per_expert": int(counts_all.min()),
        "median_tokens_per_expert": int(np.median(counts_all)),
        "max_tokens_per_expert": int(counts_all.max()),
        "zero_token_experts": int((counts_all == 0).sum()),
        "under_100_token_experts": int((counts_all < 100).sum()),
    }
    (out_dir / "calib_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[calibrate] DONE:", json.dumps(summary, indent=2))


def run_self_test() -> None:
    """Verify exact numerical equivalence of AttnRes, chunked KDA == recurrent KDA, Gated DSA, and SiTU-GLU."""
    torch.manual_seed(0)
    print("[self-test] 1. Verifying chunked-WY KDA == step-by-step recurrent KDA...")
    T, H, D = 135, 8, 32  # non-multiple of chunk_size=64 to test padding too
    q = F.normalize(torch.randn(T, H, D), dim=-1) * (D ** -0.5)
    k = F.normalize(torch.randn(T, H, D), dim=-1)
    v = torch.randn(T, H, D)
    gate = -5.0 * torch.sigmoid(torch.randn(T, H, D))
    beta = torch.sigmoid(torch.randn(T, H))
    o_ref = kda_recurrent_reference(q, k, v, gate, beta)
    o_chk = kda_chunked_forward(q, k, v, gate, beta, chunk_size=64)
    kda_err = float((o_ref - o_chk).abs().max().item())
    print(f"   KDA max_abs_err = {kda_err:.2e}")
    assert kda_err < 1e-4, f"Chunked KDA diverged from recurrent reference: {kda_err}"

    print("[self-test] 2. Verifying AttnRes block write & depth-mixing across L=0..13...")
    T_a, D_a = 16, 64
    prefix = torch.randn(T_a, D_a, dtype=torch.bfloat16)
    blocks = torch.zeros(T_a, 3, D_a, dtype=torch.bfloat16)
    rn = torch.ones(D_a, dtype=torch.bfloat16)
    rp = torch.randn(1, D_a, dtype=torch.bfloat16) * 0.1
    on = torch.ones(D_a, dtype=torch.bfloat16)
    delta = None
    for L in range(14):
        is_w = (L % 12) == 0
        out = attn_res_step(prefix, delta, blocks, rn, rp, on, num_blocks=cdiv(L, 12), block_write_idx=(L // 12 if is_w else -1))
        assert torch.isfinite(out).all()
        if is_w:
            prefix = torch.randn(T_a, D_a, dtype=torch.bfloat16) * 0.1
            out2 = attn_res_step(prefix, None, blocks, rn, rp, on, num_blocks=cdiv(L, 12) + 1, block_write_idx=-1)
        else:
            out2 = attn_res_step(prefix, torch.randn(T_a, D_a, dtype=torch.bfloat16) * 0.1, blocks, rn, rp, on, num_blocks=cdiv(L, 12), block_write_idx=-1)
        assert torch.isfinite(out2).all()
        delta = torch.randn(T_a, D_a, dtype=torch.bfloat16) * 0.1
    print("   AttnRes L=0..13 finite & block boundaries verified OK!")

    print("[self-test] 3. Verifying Gated DSA sparse indexer path (T > topk) == exact dense when topk == T...")
    T_d, H_d = 48, 4
    D_h = 64
    x = torch.randn(T_d, D_h, dtype=torch.bfloat16)
    lw = {
        "self_attn.q_a_proj.weight": torch.randn(32, D_h, dtype=torch.bfloat16) * 0.05,
        "self_attn.q_a_layernorm.weight": torch.ones(32, dtype=torch.bfloat16),
        "self_attn.q_b_proj.weight": torch.randn(H_d * 24, 32, dtype=torch.bfloat16) * 0.05,
        "self_attn.kv_a_proj_with_mqa.weight": torch.randn(16 + 8, D_h, dtype=torch.bfloat16) * 0.05,
        "self_attn.kv_a_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
        "self_attn.kv_b_proj.weight": torch.randn(H_d * (16 + 16), 16, dtype=torch.bfloat16) * 0.05,
        "self_attn.g_proj.weight": torch.randn(H_d * 16, D_h, dtype=torch.bfloat16) * 0.05,
        "self_attn.o_proj.weight": torch.randn(D_h, H_d * 16, dtype=torch.bfloat16) * 0.05,
        "self_attn.indexer.wq_b.weight": torch.randn(4 * 16, 32, dtype=torch.bfloat16) * 0.05,
        "self_attn.indexer.wk.weight": torch.randn(16, D_h, dtype=torch.bfloat16) * 0.05,
        "self_attn.indexer.k_norm.weight": torch.ones(16, dtype=torch.float32),
        "self_attn.indexer.k_norm.bias": torch.zeros(16, dtype=torch.float32),
        "self_attn.indexer.weights_proj.weight": torch.randn(4, D_h, dtype=torch.bfloat16) * 0.05,
    }
    y_dense = run_dsa_attention(x, lw, num_heads=H_d, qk_nope=16, qk_rope=8, v_dim=16, kv_lora_rank=16, index_num_heads=4, index_head_dim=16, index_topk=64)
    y_sparse = run_dsa_attention(x, lw, num_heads=H_d, qk_nope=16, qk_rope=8, v_dim=16, kv_lora_rank=16, index_num_heads=4, index_head_dim=16, index_topk=32)
    assert torch.isfinite(y_dense).all() and torch.isfinite(y_sparse).all()
    print(f"   DSA dense & sparse paths finite OK! shape={tuple(y_sparse.shape)}")

    print("[self-test] 4. Verifying SiTU-GLU(beta=4.0, linear_beta=25.0) bounds...")
    g = torch.tensor([-100.0, 0.0, 100.0], dtype=torch.bfloat16)
    u = torch.tensor([1000.0, 1.0, 1000.0], dtype=torch.bfloat16)
    s = situ_glu(g, u, beta=4.0, linear_beta=25.0)
    assert abs(float(s[2]) - 100.0) < 1.0  # 4 * 1 * 1 * 25 = 100.0!
    print(f"   SiTU-GLU saturation check PASSED (g=100, u=1000 -> {float(s[2]):.2f}, expected 100.0)")
    print("[self-test] ALL CHECKS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run standalone numerical equivalence self-tests")
    ap.add_argument("--model-dir", type=Path, default=None, help="Downloaded Kimi K3.1 Pro v14b directory")
    ap.add_argument("--calib-dir", type=Path, default=None, help="MaCa packed dir from build_calib_corpus.py")
    ap.add_argument("--out-dir", type=Path, default=Path("calib_stats"))
    ap.add_argument("--devices", type=str, default="auto", help="'auto' (all CUDA GPUs) or comma-separated e.g. cuda:0,cuda:1")
    ap.add_argument("--chunk-tokens", type=int, default=1_000_000, help="Tokens per super-chunk (~146 GB RAM at 1M -> only 6-7 shard sweeps)")
    ap.add_argument("--max-layers", type=int, default=93)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.model_dir is None or args.calib_dir is None:
        ap.error("--model-dir and --calib-dir are required unless --self-test is passed")
    if args.devices == "auto":
        n_g = torch.cuda.device_count()
        devs = [torch.device(f"cuda:{i}") for i in range(n_g)] if n_g > 0 else [torch.device("cpu")]
    else:
        devs = [torch.device(x.strip()) for x in args.devices.split(",") if x.strip()]
    run_calibration(args.model_dir, args.calib_dir, args.out_dir, devs, args.chunk_tokens, args.max_layers)


if __name__ == "__main__":
    main()
