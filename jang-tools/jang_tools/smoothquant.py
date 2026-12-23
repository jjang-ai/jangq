"""Activation-weight channel smoothing, norm/pair folding, and Hessian transforms for JANG.

Migrates per-channel activation outlier difficulty into weight scales with zero
runtime overhead across three exact algebraic fold families:

1. RMSNorm -> consumer linears (attention, MLA latent, MLP, MoE, lm_head, vision):
       W'    = W * diag(s)
       norm' = norm / s                    (standard RMSNorm)
       norm' = (norm + 1) / s - 1          (zero-centered unshifted RMSNorm)
       H'    = diag(1 / s) @ H @ diag(1 / s)

2. SwiGLU / GeGLU intermediate pair (up_proj -> down_proj) when up_proj is unclamped:
       W'_up   = diag(1 / s) @ W_up
       W'_down = W_down @ diag(s)
       H'_down = diag(1 / s) @ H_down @ diag(1 / s)

3. Attention value -> output projection pair (v_proj -> o_proj) for GQA / MHA:
       W'_v = diag(1 / s_kv) @ W_v         (s_kv shared across each GQA group)
       W'_o = W_o @ diag(s_q)              (s_q = repeat_interleave(s_kv, n_rep))
       H'_o = diag(1 / s_q) @ H_o @ diag(1 / s_q)

Includes an INT8-prefill weight-row crest-factor guard that caps per-channel
scaling so row-normalized INT8 GEMM kernels never suffer single-group ``rmax``
blowup.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - numpy-only environments
    torch = None  # type: ignore[assignment]


ZERO_CENTERED_NORM_FAMILIES = frozenset(
    {
        "muse_glimmer",
        "muse_glimmer_text",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "gemma4",
        "gemma4_text",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    }
)

# Canonical norm -> consumer suffix mapping within one transformer decoder layer.
# Covers Dense, MoE (SwitchLinear & unstacked experts), MLA, GDN, SSM, and Sandwich-Norm families.
DEFAULT_LAYER_NORM_GROUPS: dict[str, tuple[str, ...]] = {
    "input_layernorm": (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.qkv_proj",
        "self_attn.gate_proj",
        "self_attn.q_a_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.indexer.wq_b",
        "self_attn.indexer.wk",
        "self_attn.indexer.weights_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj",
        "mixer.in_proj",
        "ssm.in_proj",
    ),
    # MLA latent layernorms feed the up-projections directly.
    "self_attn.q_a_layernorm": (
        "self_attn.q_b_proj",
    ),
    "self_attn.kv_a_layernorm": (
        "self_attn.kv_b_proj",
    ),
    # Sandwich-norm families feed MLP from pre_feedforward_layernorm.
    "pre_feedforward_layernorm": (
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.gate_up_proj",
        "mlp.switch_mlp.gate_proj",
        "mlp.switch_mlp.up_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj",
        "mlp.gate",
        "mlp.router",
        "mlp.shared_expert_gate",
    ),
    # Standard pre-norm families feed MLP from post_attention_layernorm.
    "post_attention_layernorm": (
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.gate_up_proj",
        "mlp.switch_mlp.gate_proj",
        "mlp.switch_mlp.up_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj",
        "mlp.gate",
        "mlp.router",
        "mlp.shared_expert_gate",
    ),
}

# Vision block norms (e.g. ViT / SigLIP / Qwen-VL / Muse-Vision).
DEFAULT_VISION_NORM_GROUPS: dict[str, tuple[str, ...]] = {
    "norm1": (
        "attn.q_proj",
        "attn.k_proj",
        "attn.v_proj",
        "attn.qkv",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.qkv_proj",
    ),
    "norm2": (
        "mlp.fc1",
        "mlp.gate_proj",
        "mlp.up_proj",
    ),
}

# Projections that read attention output or GLU product rather than a layer norm.
NOT_NORM_FED_LEAVES = frozenset(
    {
        "down_proj",
        "w2",
        "fc2",
        "o_proj",
        "out_proj",
        "proj",
        "q_b_proj",
        "kv_b_proj",
        "conv1d",
        "a_log",
        "dt_bias",
    }
)

_UNSTACKED_EXPERT_IN_RE = re.compile(
    r"^mlp\.experts\.\d+\.(gate_proj|up_proj|gate_up_proj|w1|w3)$"
)


@dataclass(frozen=True)
class SmoothQuantConfig:
    """Configuration for per-channel activation-weight smoothing."""

    mode: str = "smoothquant"  # "smoothquant" (absmax), "awq" (rms), "hybrid" (rms/w_rms)
    alpha: float = 0.5
    min_scale: float = 1e-2
    max_scale: float = 1e2
    eps: float = 1e-6
    normalize_geomean: bool = True
    zero_centered_norm: bool = False
    # Optional cap on post-fold weight row crest factor (max(|W'_row|) / rms(W'_row))
    # so row-normalized INT8 prefill kernels keep full dynamic range.
    # None or <= 0 disables the crest-factor cap.
    max_weight_crest_ratio: float | None = 16.0

    def __post_init__(self) -> None:
        if self.mode not in ("smoothquant", "awq", "hybrid"):
            raise ValueError(f"Unsupported smoothing mode: {self.mode!r}")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"Smoothing alpha must be in [0, 1], got {self.alpha}")
        if self.min_scale <= 0.0 or self.max_scale < self.min_scale:
            raise ValueError(
                f"Invalid scale bounds [{self.min_scale}, {self.max_scale}]"
            )
        if self.max_weight_crest_ratio is not None and self.max_weight_crest_ratio <= 1.0:
            raise ValueError(
                f"max_weight_crest_ratio must be > 1.0 or None, got {self.max_weight_crest_ratio}"
            )


def is_zero_centered_norm_family(model_type: str | None) -> bool:
    """Return True if ``model_type`` stores raw ``(gamma - 1)`` zero-centered RMSNorm weights."""
    if not model_type:
        return False
    return model_type.strip().lower() in ZERO_CENTERED_NORM_FAMILIES


def supports_up_down_folding(config: Mapping[str, Any] | None) -> bool:
    """Return True if the model's SwiGLU/GeGLU ``up_proj`` output is unclamped/un-softcapped.

    Scaling ``up_proj`` by ``1/s`` and ``down_proj`` by ``s`` is algebraically exact
    iff the nonlinearity applies linearly to ``up_proj`` (i.e. ``act(gate) * up`` with
    no clamp, bias shift ``(up + 1)``, or softcap on ``up``).
    """
    if not config:
        return True
    tc = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else {}
    merged = {**dict(config), **dict(tc)}

    # Explicit clamp / softcap / OAI-shift config keys disable exact up->down folding.
    for key in (
        "swiglu_limit",
        "expert_swiglu_limit",
        "mlp_up_softcap",
        "up_softcap",
        "gate_up_limit",
        "post_silu_limit",
        "swiglu_alpha",
    ):
        val = merged.get(key)
        if val is not None and float(val) > 0.0:
            return False

    # Gate-less relu2 MLPs have no gate/up product.
    hidden_act = str(merged.get("hidden_act") or merged.get("mlp_activation") or "").lower()
    if "relu2" in hidden_act or "squared_relu" in hidden_act:
        return False

    # Check architecture families known to clamp/softcap up_proj internally.
    mt = str(merged.get("model_type") or "").lower()
    if any(tag in mt for tag in ("inkling", "ernie", "bailing", "minimax_m3")):
        return False

    return True


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _to_f32_numpy(x: Any) -> np.ndarray:
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(x, dtype=np.float32)


def measure_row_crest_factor(weight: Any, *, eps: float = 1e-12) -> dict[str, float]:
    """Compute per-output-row crest factor ``max(|W_row|) / rms(W_row)`` summary stats.

    Row-normalized INT8 prefill rescales each output row by ``127 / max(|W_row|)``.
    High crest factors indicate single-group weight spikes that compress the rest of the row.
    """
    arr = _to_f32_numpy(weight)
    if arr.ndim < 2:
        raise ValueError(f"Expected >=2D weight, got shape {arr.shape}")
    flat = arr.reshape(-1, arr.shape[-1])
    row_max = np.max(np.abs(flat), axis=-1)
    row_rms = np.sqrt(np.mean(flat * flat, axis=-1)) + eps
    crest = row_max / row_rms
    return {
        "mean": float(np.mean(crest)),
        "p50": float(np.percentile(crest, 50)),
        "p95": float(np.percentile(crest, 95)),
        "max": float(np.max(crest)),
    }


def _channel_weight_scale(
    weights: Sequence[Any],
    *,
    use_rms: bool = False,
) -> np.ndarray:
    """Compute per-input-channel weight magnitude across all consumer projections."""
    if not weights:
        raise ValueError("weights must be non-empty")
    per_w = []
    for w in weights:
        arr = _to_f32_numpy(w)
        if arr.ndim < 2:
            raise ValueError(f"Expected >=2D linear weight, got shape {arr.shape}")
        reduce_axes = tuple(range(arr.ndim - 1))
        if use_rms:
            per_w.append(np.sqrt(np.mean(arr * arr, axis=reduce_axes)))
        else:
            per_w.append(np.max(np.abs(arr), axis=reduce_axes))
    if use_rms:
        return np.sqrt(np.mean(np.stack([p * p for p in per_w], axis=0), axis=0))
    return np.max(np.stack(per_w, axis=0), axis=0)


def _apply_weight_crest_guard(
    s: np.ndarray,
    weights: Sequence[Any],
    max_crest_ratio: float,
    *,
    min_scale: float,
    max_scale: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Cap upward scaling ``s_j`` so ``max(|W'_row|) / rms(W'_row) <= max_crest_ratio``.

    Uses the exact leave-one-channel-out crest bound:
        |a_ij| * s_j <= (c / sqrt(K - c^2)) * sqrt(sum_{k != j} (a_ik * s_k)^2)
    so a single outlier channel cannot inflate its own denominator ``row_rms``.
    """
    s_cur = s.astype(np.float64).copy()
    arrs = [_to_f32_numpy(w).reshape(-1, _to_f32_numpy(w).shape[-1]).astype(np.float64) for w in weights]
    c = float(max_crest_ratio)
    for _ in range(4):
        upper = np.full_like(s_cur, float(max_scale))
        for a in arrs:
            K = a.shape[-1]
            if c * c >= float(K):
                continue
            factor = c / math.sqrt(float(K) - c * c)
            scaled = a * s_cur[None, :]
            sq = scaled * scaled
            row_sq_sum = np.sum(sq, axis=-1, keepdims=True)  # (R, 1)
            rest_sq = np.maximum(row_sq_sum - sq, 0.0)
            budget = factor * np.sqrt(rest_sq + eps)
            abs_a = np.abs(a)
            viol = (abs_a * s_cur[None, :]) > budget
            if np.any(viol):
                safe = np.where(viol, budget / np.maximum(abs_a, eps), float(max_scale))
                chan_cap = np.min(safe, axis=0)
                chan_cap = np.maximum(chan_cap, 1.0)
                upper = np.minimum(upper, chan_cap)
        s_next = np.clip(s_cur, min_scale, upper)
        if np.allclose(s_next, s_cur, rtol=1e-4, atol=1e-5):
            s_cur = s_next
            break
        s_cur = s_next
    return s_cur.astype(np.float32)


def compute_smooth_scales(
    *,
    weights: Sequence[Any],
    act_absmax: Any | None = None,
    act_mean_sq: Any | None = None,
    config: SmoothQuantConfig = SmoothQuantConfig(),
) -> np.ndarray:
    """Compute shared per-input-channel smoothing vector ``s`` (float32, shape ``(K,)``).

    - ``mode="smoothquant"``: ``s_j = (max(|x_j|)^alpha) / (max(|W_{:,j}|)^(1-alpha))``.
      Falls back to ``sqrt(mean_sq)`` if ``act_absmax`` is not provided.
    - ``mode="awq"``: ``s_j = (sqrt(mean_sq_j))^alpha``.
      Falls back to ``act_absmax`` if ``act_mean_sq`` is not provided.
    - ``mode="hybrid"``: ``s_j = (sqrt(mean_sq_j)^alpha) / (rms(W_{:,j})^(1-alpha))``.
    """
    if config.alpha == 0.0 and config.mode == "awq":
        k = _to_f32_numpy(weights[0]).shape[-1]
        return np.ones((k,), dtype=np.float32)

    eps = float(config.eps)
    alpha = float(config.alpha)

    if config.mode == "smoothquant":
        if act_absmax is not None:
            act = np.maximum(_to_f32_numpy(act_absmax), 0.0)
        elif act_mean_sq is not None:
            act = np.sqrt(np.maximum(_to_f32_numpy(act_mean_sq), 0.0))
        else:
            raise ValueError("smoothquant mode requires act_absmax or act_mean_sq")
        w_scale = _channel_weight_scale(weights, use_rms=False)
        raw = np.power(act + eps, alpha) / np.power(w_scale + eps, 1.0 - alpha)
    elif config.mode == "awq":
        if act_mean_sq is not None:
            act = np.sqrt(np.maximum(_to_f32_numpy(act_mean_sq), 0.0))
        elif act_absmax is not None:
            act = np.maximum(_to_f32_numpy(act_absmax), 0.0)
        else:
            raise ValueError("awq mode requires act_mean_sq or act_absmax")
        raw = np.power(act + eps, alpha)
    else:  # hybrid
        if act_mean_sq is not None:
            act = np.sqrt(np.maximum(_to_f32_numpy(act_mean_sq), 0.0))
        elif act_absmax is not None:
            act = np.maximum(_to_f32_numpy(act_absmax), 0.0)
        else:
            raise ValueError("hybrid mode requires act_mean_sq or act_absmax")
        w_scale = _channel_weight_scale(weights, use_rms=True)
        raw = np.power(act + eps, alpha) / np.power(w_scale + eps, 1.0 - alpha)

    valid = np.isfinite(raw) & (raw > 0.0)
    s = np.where(valid, raw, 1.0).astype(np.float64)
    if config.normalize_geomean and np.any(valid):
        geomean = float(np.exp(np.mean(np.log(s[valid]))))
        if np.isfinite(geomean) and geomean > 0.0:
            s = s / geomean
    s = np.clip(s, config.min_scale, config.max_scale).astype(np.float32)

    if config.max_weight_crest_ratio is not None and config.max_weight_crest_ratio > 1.0:
        s = _apply_weight_crest_guard(
            s,
            weights,
            config.max_weight_crest_ratio,
            min_scale=config.min_scale,
            max_scale=config.max_scale,
        )
    return s


def compute_up_down_smooth_scales(
    *,
    up_weight: Any,
    down_weight: Any,
    down_act_absmax: Any | None = None,
    down_act_mean_sq: Any | None = None,
    config: SmoothQuantConfig = SmoothQuantConfig(),
) -> np.ndarray:
    """Compute exact per-intermediate-channel scales ``s`` for ``(up_proj, down_proj)``.

    Folding absorbs ``1 / s`` into output rows of ``up_proj`` and ``s`` into input
    columns of ``down_proj``.  Accounts for both ``down_proj`` column crest and
    ``up_proj`` row dynamic range so neither matrix gets distorted.
    """
    s = compute_smooth_scales(
        weights=[down_weight],
        act_absmax=down_act_absmax,
        act_mean_sq=down_act_mean_sq,
        config=config,
    )
    # Also ensure dividing up_proj rows by s does not explode tiny-s rows.
    up_arr = _to_f32_numpy(up_weight)
    if up_arr.ndim >= 2:
        up_rows = up_arr.reshape(-1, up_arr.shape[-2], up_arr.shape[-1])
        row_max = np.max(np.abs(up_rows), axis=(0, 2))
        global_rms = float(np.sqrt(np.mean(up_rows * up_rows)) + 1e-12)
        if config.max_weight_crest_ratio is not None:
            # Require row_max[j] / s[j] <= max_crest * global_rms -> s[j] >= row_max[j] / (max_crest * global_rms)
            min_s_up = row_max / (config.max_weight_crest_ratio * global_rms)
            # Never raise floor above 1.0 (only prevent s < 1 from amplifying large up rows)
            s = np.maximum(s, np.minimum(min_s_up, 1.0)).astype(np.float32)
    return np.clip(s, config.min_scale, config.max_scale).astype(np.float32)


def compute_weight_only_up_down_balance(
    *,
    up_weight: Any,
    down_weight: Any,
    config: SmoothQuantConfig = SmoothQuantConfig(),
) -> np.ndarray:
    """Calibration-free exact ``up_proj -> down_proj`` RMS balancing for Mac INT8 NAX prefill.

    Computes ``s_j = sqrt(row_rms(W_up)[j] / col_rms(W_down)[j])`` (clamped and crest-guarded),
    shrinking heavy-tailed ``down_proj`` column spikes that otherwise inflate row-normalized
    INT8 ``rmax = max(|W_row|)`` across all groups in the row. Algebraically exact:
    ``act(gate) * (up / s) @ (down * s)^T == act(gate) * up @ down^T``.
    """
    up_arr = _to_f32_numpy(up_weight)
    dn_arr = _to_f32_numpy(down_weight)
    if up_arr.ndim != 2 or dn_arr.ndim != 2 or up_arr.shape[0] != dn_arr.shape[1]:
        raise ValueError(
            f"Expected 2D (I, D) and (D, I) weights, got {up_arr.shape} and {dn_arr.shape}"
        )
    up_rms = np.sqrt(np.mean(up_arr * up_arr, axis=-1))
    dn_rms = np.sqrt(np.mean(dn_arr * dn_arr, axis=0))
    safe_up = np.maximum(up_rms, config.eps)
    safe_dn = np.maximum(dn_rms, config.eps)
    s = np.sqrt(safe_up / safe_dn).astype(np.float32)
    s = np.clip(s, max(config.min_scale, 0.25), min(config.max_scale, 4.0)).astype(np.float32)

    if config.max_weight_crest_ratio is not None:
        s = _apply_weight_crest_guard(
            s,
            [dn_arr],
            config.max_weight_crest_ratio,
            min_scale=max(config.min_scale, 0.25),
            max_scale=min(config.max_scale, 4.0),
            eps=config.eps,
        )
        # Also prevent s < 1 from exploding up_proj row crest
        up_row_max = np.max(np.abs(up_arr), axis=-1)
        up_global_rms = float(np.sqrt(np.mean(up_arr * up_arr)) + config.eps)
        min_s_up = up_row_max / (config.max_weight_crest_ratio * up_global_rms)
        s = np.maximum(s, np.minimum(min_s_up, 1.0)).astype(np.float32)

    return np.clip(s, max(config.min_scale, 0.25), min(config.max_scale, 4.0)).astype(np.float32)


def fold_up_down_pair(
    up_weight: Any,
    down_weight: Any,
    scales: Any,
    *,
    up_bias: Any | None = None,
) -> tuple[Any, Any, Any | None]:
    """Apply exact SwiGLU/GeGLU fold: ``up' = diag(1/s) @ up``, ``down' = down @ diag(s)``.

    Supports 2D dense ``([I, D], [D, I])`` and 3D MoE ``([E, I, D], [E, D, I])`` weights
    with 1D ``(I,)`` or 2D per-expert ``(E, I)`` scales.
    """
    if _is_torch_tensor(up_weight):
        s_t = (
            scales.to(device=up_weight.device, dtype=torch.float32)
            if _is_torch_tensor(scales)
            else torch.as_tensor(scales, device=up_weight.device, dtype=torch.float32)
        )
        if up_weight.ndim == 2:
            if s_t.ndim != 1 or up_weight.shape[0] != s_t.shape[0] or down_weight.shape[-1] != s_t.shape[0]:
                raise ValueError("Shape mismatch in 2D fold_up_down_pair")
            up_out = (up_weight.float() / s_t.unsqueeze(-1)).to(dtype=up_weight.dtype)
            dn_out = (down_weight.float() * s_t.unsqueeze(0)).to(dtype=down_weight.dtype)
            b_out = (up_bias.float() / s_t).to(dtype=up_bias.dtype) if up_bias is not None else None
            return up_out, dn_out, b_out
        if up_weight.ndim == 3:
            if s_t.ndim == 1:
                s_up = s_t.view(1, -1, 1)
                s_dn = s_t.view(1, 1, -1)
                s_b = s_t.view(1, -1)
            elif s_t.ndim == 2:
                s_up = s_t.unsqueeze(-1)
                s_dn = s_t.unsqueeze(1)
                s_b = s_t
            else:
                raise ValueError(f"Unsupported 3D fold scale ndim={s_t.ndim}")
            up_out = (up_weight.float() / s_up).to(dtype=up_weight.dtype)
            dn_out = (down_weight.float() * s_dn).to(dtype=down_weight.dtype)
            b_out = (up_bias.float() / s_b).to(dtype=up_bias.dtype) if up_bias is not None else None
            return up_out, dn_out, b_out
        raise ValueError(f"Unsupported up_weight ndim={up_weight.ndim}")

    up_np = np.asarray(up_weight)
    dn_np = np.asarray(down_weight)
    s_np = _to_f32_numpy(scales)
    if up_np.ndim == 2:
        if s_np.ndim != 1 or up_np.shape[0] != s_np.shape[0] or dn_np.shape[-1] != s_np.shape[0]:
            raise ValueError("Shape mismatch in 2D fold_up_down_pair")
        up_out = (up_np.astype(np.float32) / s_np[:, None]).astype(up_np.dtype)
        dn_out = (dn_np.astype(np.float32) * s_np[None, :]).astype(dn_np.dtype)
        b_out = (np.asarray(up_bias, dtype=np.float32) / s_np).astype(np.asarray(up_bias).dtype) if up_bias is not None else None
        return up_out, dn_out, b_out
    if up_np.ndim == 3:
        if s_np.ndim == 1:
            s_up = s_np[None, :, None]
            s_dn = s_np[None, None, :]
            s_b = s_np[None, :]
        elif s_np.ndim == 2:
            s_up = s_np[:, :, None]
            s_dn = s_np[:, None, :]
            s_b = s_np
        else:
            raise ValueError(f"Unsupported 3D fold scale ndim={s_np.ndim}")
        up_out = (up_np.astype(np.float32) / s_up).astype(up_np.dtype)
        dn_out = (dn_np.astype(np.float32) * s_dn).astype(dn_np.dtype)
        b_out = (np.asarray(up_bias, dtype=np.float32) / s_b).astype(np.asarray(up_bias).dtype) if up_bias is not None else None
        return up_out, dn_out, b_out
    raise ValueError(f"Unsupported up_weight ndim={up_np.ndim}")


def compute_v_o_smooth_scales(
    *,
    v_weight: Any,
    o_weight: Any,
    o_act_absmax: Any | None = None,
    o_act_mean_sq: Any | None = None,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    config: SmoothQuantConfig = SmoothQuantConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GQA-consistent ``(s_kv, s_q)`` scales for exact ``v_proj -> o_proj`` folding.

    Because each KV head is shared by ``n_rep = num_q_heads // num_kv_heads`` query heads,
    each KV-head channel ``(h_kv, d)`` pools the maximum activation/weight scale across
    all ``n_rep`` query heads in its group so ``s_q = repeat_interleave(s_kv, n_rep)``
    preserves exact attention output: ``(attn @ (V / s_kv)) @ (O * s_q)^T == (attn @ V) @ O^T``.
    """
    if num_q_heads <= 0 or num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(f"Invalid GQA head counts: q={num_q_heads}, kv={num_kv_heads}")
    n_rep = num_q_heads // num_kv_heads
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    o_arr = _to_f32_numpy(o_weight)
    v_arr = _to_f32_numpy(v_weight)
    if o_arr.shape[-1] != q_dim or v_arr.shape[0] != kv_dim:
        raise ValueError(
            f"v/o shape mismatch: v={v_arr.shape} (expected {kv_dim}), o={o_arr.shape} (expected {q_dim})"
        )

    # Aggregate o_proj columns and activation stats per KV head group.
    o_grouped = o_arr.reshape(o_arr.shape[0], num_kv_heads, n_rep, head_dim)
    o_kv_proxy = np.transpose(o_grouped, (0, 2, 1, 3)).reshape(o_arr.shape[0] * n_rep, kv_dim)

    act_amax_kv = None
    if o_act_absmax is not None:
        a = _to_f32_numpy(o_act_absmax).reshape(num_kv_heads, n_rep, head_dim)
        act_amax_kv = np.max(a, axis=1).reshape(kv_dim)

    act_msq_kv = None
    if o_act_mean_sq is not None:
        m = _to_f32_numpy(o_act_mean_sq).reshape(num_kv_heads, n_rep, head_dim)
        act_msq_kv = np.mean(m, axis=1).reshape(kv_dim)

    s_kv = compute_smooth_scales(
        weights=[o_kv_proxy],
        act_absmax=act_amax_kv,
        act_mean_sq=act_msq_kv,
        config=config,
    )
    s_q = np.repeat(s_kv.reshape(num_kv_heads, head_dim), n_rep, axis=0).reshape(q_dim).astype(np.float32)
    return s_kv, s_q


def fold_v_o_pair(
    v_weight: Any,
    o_weight: Any,
    s_kv: Any,
    s_q: Any,
    *,
    v_bias: Any | None = None,
) -> tuple[Any, Any, Any | None]:
    """Apply exact GQA/MHA fold: ``v' = diag(1/s_kv) @ v``, ``o' = o @ diag(s_q)``."""
    if _is_torch_tensor(v_weight):
        skv = s_kv.to(device=v_weight.device, dtype=torch.float32) if _is_torch_tensor(s_kv) else torch.as_tensor(s_kv, device=v_weight.device, dtype=torch.float32)
        sq = s_q.to(device=o_weight.device, dtype=torch.float32) if _is_torch_tensor(s_q) else torch.as_tensor(s_q, device=o_weight.device, dtype=torch.float32)
        v_out = (v_weight.float() / skv.unsqueeze(-1)).to(dtype=v_weight.dtype)
        o_out = (o_weight.float() * sq.unsqueeze(0)).to(dtype=o_weight.dtype)
        vb_out = (v_bias.float() / skv).to(dtype=v_bias.dtype) if v_bias is not None else None
        return v_out, o_out, vb_out

    v_np = np.asarray(v_weight)
    o_np = np.asarray(o_weight)
    skv = _to_f32_numpy(s_kv)
    sq = _to_f32_numpy(s_q)
    v_out = (v_np.astype(np.float32) / skv[:, None]).astype(v_np.dtype)
    o_out = (o_np.astype(np.float32) * sq[None, :]).astype(o_np.dtype)
    vb_out = (np.asarray(v_bias, dtype=np.float32) / skv).astype(np.asarray(v_bias).dtype) if v_bias is not None else None
    return v_out, o_out, vb_out


def fold_norm_weight(
    norm_weight: Any,
    scales: Any,
    *,
    zero_centered: bool = False,
) -> Any:
    """Absorb ``1 / scales`` into an RMSNorm 1-D weight vector.

    When ``zero_centered=True``, the stored weight represents ``b`` where runtime
    evaluates ``(b + 1) * x``, so absorbing ``1 / s`` yields ``b' = (b + 1) / s - 1``.
    """
    if _is_torch_tensor(norm_weight):
        s_t = (
            scales.to(device=norm_weight.device, dtype=torch.float32)
            if _is_torch_tensor(scales)
            else torch.as_tensor(scales, device=norm_weight.device, dtype=torch.float32)
        )
        w_f = norm_weight.to(dtype=torch.float32)
        if w_f.ndim != 1 or w_f.shape[0] != s_t.shape[0]:
            raise ValueError(
                f"Norm shape {tuple(w_f.shape)} does not match scales {tuple(s_t.shape)}"
            )
        out = ((w_f + 1.0) / s_t - 1.0) if zero_centered else (w_f / s_t)
        return out.to(dtype=norm_weight.dtype)

    w_np = np.asarray(norm_weight)
    s_np = _to_f32_numpy(scales)
    if w_np.ndim != 1 or w_np.shape[0] != s_np.shape[0]:
        raise ValueError(f"Norm shape {w_np.shape} does not match scales {s_np.shape}")
    w_f = w_np.astype(np.float32)
    out = ((w_f + 1.0) / s_np - 1.0) if zero_centered else (w_f / s_np)
    return out.astype(w_np.dtype)


def fold_linear_weight(weight: Any, scales: Any) -> Any:
    """Scale input channels (last axis) of a 2D Linear or 3D SwitchLinear weight: ``W' = W * s``."""
    if _is_torch_tensor(weight):
        s_t = (
            scales.to(device=weight.device, dtype=torch.float32)
            if _is_torch_tensor(scales)
            else torch.as_tensor(scales, device=weight.device, dtype=torch.float32)
        )
        if weight.ndim < 2 or weight.shape[-1] != s_t.shape[0]:
            raise ValueError(
                f"Weight shape {tuple(weight.shape)} does not match scales {tuple(s_t.shape)}"
            )
        return (weight.to(dtype=torch.float32) * s_t).to(dtype=weight.dtype)

    w_np = np.asarray(weight)
    s_np = _to_f32_numpy(scales)
    if w_np.ndim < 2 or w_np.shape[-1] != s_np.shape[0]:
        raise ValueError(f"Weight shape {w_np.shape} does not match scales {s_np.shape}")
    return (w_np.astype(np.float32) * s_np).astype(w_np.dtype)


def transform_hessian_for_smooth_scales(H: Any, scales: Any) -> Any:
    """Transform ``H = E[x^T x]`` into ``H' = E[(x/s)^T (x/s)] = diag(1/s) H diag(1/s)``."""
    if _is_torch_tensor(H):
        inv_s = 1.0 / (
            scales.to(device=H.device, dtype=H.dtype)
            if _is_torch_tensor(scales)
            else torch.as_tensor(scales, device=H.device, dtype=H.dtype)
        )
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] != inv_s.shape[0]:
            raise ValueError(
                f"Hessian shape {tuple(H.shape)} does not match scales {tuple(inv_s.shape)}"
            )
        H_out = (H * inv_s.unsqueeze(1)) * inv_s.unsqueeze(0)
        return 0.5 * (H_out + H_out.T)

    h_np = np.asarray(H)
    inv_s = (1.0 / _to_f32_numpy(scales)).astype(h_np.dtype)
    if h_np.ndim != 2 or h_np.shape[0] != h_np.shape[1] or h_np.shape[0] != inv_s.shape[0]:
        raise ValueError(f"Hessian shape {h_np.shape} does not match scales {inv_s.shape}")
    h_out = (h_np * inv_s[:, None]) * inv_s[None, :]
    return 0.5 * (h_out + h_out.T)


def validate_fold_group_completeness(
    layer_prefix: str,
    norm_leaf: str,
    scaled_consumers: Sequence[str],
    all_layer_weight_keys: Sequence[str],
) -> None:
    """Raise RuntimeError if any norm-fed sibling weight in the same block is left unscaled."""
    scaled_set = set(scaled_consumers)
    if norm_leaf == "input_layernorm":
        block_prefixes = (
            layer_prefix + "self_attn.",
            layer_prefix + "linear_attn.",
            layer_prefix + "mixer.",
            layer_prefix + "ssm.",
        )
    elif norm_leaf in ("pre_feedforward_layernorm", "post_attention_layernorm"):
        block_prefixes = (layer_prefix + "mlp.",)
    elif norm_leaf == "norm1":
        block_prefixes = (layer_prefix + "attn.", layer_prefix + "self_attn.")
    elif norm_leaf == "norm2":
        block_prefixes = (layer_prefix + "mlp.",)
    else:
        return

    missing: list[str] = []
    for k in all_layer_weight_keys:
        if not k.endswith(".weight"):
            continue
        if not any(k.startswith(bp) for bp in block_prefixes):
            continue
        mod_path = k[: -len(".weight")]
        if mod_path in scaled_set:
            continue
        leaf = mod_path.rsplit(".", 1)[-1]
        if leaf in NOT_NORM_FED_LEAVES or "norm" in leaf:
            continue
        missing.append(mod_path[len(layer_prefix) :])

    if missing:
        raise RuntimeError(
            f"Channel smooth fold incomplete for {layer_prefix}{norm_leaf}: "
            f"unscaled sibling projections {sorted(missing)} would receive x/s unscaled."
        )


def resolve_layer_norm_groups(
    weight_keys: Sequence[str],
    *,
    norm_groups: Mapping[str, Sequence[str]] = DEFAULT_LAYER_NORM_GROUPS,
    include_lm_head: bool = False,
    include_vision: bool = False,
) -> list[tuple[str, str, list[str]]]:
    """Discover ``(norm_weight_key, group_kind, [consumer_weight_keys])`` across all layers.

    Automatically handles:
    - Sandwich-norm architectures (``pre_feedforward_layernorm`` feeds MLP; skips
      ``post_attention_layernorm`` which sits before the residual add).
    - Unstacked MoE experts (``mlp.experts.{e}.{gate_proj,up_proj,w1,w3}.weight``).
    - MLA latent norms (``self_attn.q_a_layernorm``, ``self_attn.kv_a_layernorm``).
    - Optional final norm -> ``lm_head`` (only when untied) and vision block norms.
    """
    key_set = set(weight_keys)
    layers: dict[str, list[str]] = {}
    for k in weight_keys:
        if ".layers." not in k:
            continue
        idx = k.find(".layers.")
        rest = k[idx + len(".layers.") :]
        dot = rest.find(".")
        if dot < 0:
            continue
        layer_prefix = k[: idx + len(".layers.") + dot + 1]
        layers.setdefault(layer_prefix, []).append(k)

    resolved: list[tuple[str, str, list[str]]] = []
    for layer_prefix in sorted(layers.keys()):
        layer_keys = layers[layer_prefix]
        is_vision_layer = "vision" in layer_prefix or "visual" in layer_prefix
        if is_vision_layer and not include_vision:
            continue

        active_groups = DEFAULT_VISION_NORM_GROUPS if is_vision_layer else norm_groups
        has_pre_ffn = (layer_prefix + "pre_feedforward_layernorm.weight") in key_set

        for norm_leaf, consumer_suffixes in active_groups.items():
            if norm_leaf == "post_attention_layernorm" and has_pre_ffn:
                continue
            norm_key = layer_prefix + norm_leaf + ".weight"
            if norm_key not in key_set:
                continue

            consumers: list[str] = []
            for suf in consumer_suffixes:
                ck = layer_prefix + suf + ".weight"
                if ck in key_set:
                    consumers.append(ck)

            # Include unstacked MoE expert input projections (mlp.experts.E.{gate,up,w1,w3})
            if norm_leaf in ("pre_feedforward_layernorm", "post_attention_layernorm"):
                for lk in sorted(layer_keys):
                    if not lk.endswith(".weight"):
                        continue
                    rel = lk[len(layer_prefix) : -len(".weight")]
                    if _UNSTACKED_EXPERT_IN_RE.match(rel) and lk not in consumers:
                        consumers.append(lk)

            if not consumers:
                continue

            validate_fold_group_completeness(
                layer_prefix,
                norm_leaf,
                [c[: -len(".weight")] for c in consumers],
                layer_keys,
            )
            if norm_leaf in ("input_layernorm", "norm1"):
                group_kind = "attn_in"
            elif norm_leaf == "self_attn.q_a_layernorm":
                group_kind = "q_b_in"
            elif norm_leaf == "self_attn.kv_a_layernorm":
                group_kind = "kv_b_in"
            else:
                group_kind = "ffn_in"
            resolved.append((norm_key, group_kind, consumers))

    if include_lm_head:
        for norm_k, head_k in (
            ("model.norm.weight", "lm_head.weight"),
            ("model.language_model.norm.weight", "lm_head.weight"),
            ("language_model.model.norm.weight", "language_model.lm_head.weight"),
        ):
            if norm_k in key_set and head_k in key_set:
                resolved.append((norm_k, "lm_head_in", [head_k]))
                break

    return resolved


def load_activation_stats(stats_path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Load per-group activation stats (``mean_sq``, ``absmax``) from ``stats.safetensors``.

    Supports both:
      - ``layers.{L}.{attn_in,ffn_in,o_in,down_in}.{mean_sq,absmax}``, ``lm_head_in.{mean_sq,absmax}``
      - Legacy ``<module_path>.second_moment`` layout
    """
    from safetensors.numpy import load_file

    raw = load_file(str(stats_path))
    out: dict[str, dict[str, np.ndarray]] = {}
    for k, v in raw.items():
        if k.endswith(".mean_sq"):
            out.setdefault(k[: -len(".mean_sq")], {})["mean_sq"] = np.asarray(
                v, dtype=np.float32
            )
        elif k.endswith(".absmax"):
            out.setdefault(k[: -len(".absmax")], {})["absmax"] = np.asarray(
                v, dtype=np.float32
            )
        elif k.endswith(".second_moment"):
            out.setdefault(k[: -len(".second_moment")], {})["mean_sq"] = np.asarray(
                v, dtype=np.float32
            )
    return out
