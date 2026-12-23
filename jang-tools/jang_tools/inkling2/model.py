"""Inkling2 (thinkingmachines/Inkling-2-Small, ``model_type: inkling2``) MLX runtime.

Reference (the ONLY reference): transformers main @42efcfde
``src/transformers/models/inkling2/modeling_inkling2.py`` (vendored under
``runtime notes``). Parity gates against it:
``tests/test_inkling2_runtime.py``.

From-scratch implementation; it is the reference forward for Hessian capture,
reference logits and later serving, so every rounding point below follows the
reference unless a comment says otherwise.

Why we keep our OWN cache (same reason as v1, ``jang_tools/inkling``): there is
no RoPE. Position reaches attention only through the content-conditioned
relative bias gathered at ``distance = q_pos - k_pos``. ``RotatingKVCache`` is a
ring buffer whose slot order is rotated against temporal order; that would
silently rotate the whole bias. Our cache keeps strict temporal order and
tracks absolute positions. The two eviction bugs v1's tests caught are kept
fixed here: a sliding layer must expose ``window-1+T`` keys to a T-token call,
and a prefill chunk larger than the window must not pin a chunk-sized buffer.

Architecture (48 layers, 594B total, 8-of-384 routed experts on EVERY layer):
  * 40 sliding layers (window 1024) + 8 full layers {5, 11, ..., 47}
  * attention scale head_dim**-0.5; q -> learned per-head scale -> L2 clip
    (22.63), k -> L2 clip, v -> unweighted RMSNorm; per-token sink logit with a
    zero value; output gated by sigmoid(gate_proj(h))
  * relative bias: rel_l2_clip(r_proj(h)) @ rel_logits_proj.proj, zero outside
    0 <= distance < rel_extent (sliding layers use the window as extent)
  * full layers: separate q/k/v inputs from a 3-query block attention residual,
    DYNAMIC k/v short convs, log scaling of q and the relative states
  * block attention residuals every 6 layers (see ``BlockAttentionResidual``
    and ``Inkling2DecoderLayer``) instead of a plain residual stream
  * 4 residual short convs per layer (k, v, post-attention, post-MLP), fp32
  * MoE activation softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)
  * embed -> RMSNorm; lm_head untied; final logit softcap 30; vocab slice

Inkling2 Mini (``model_type: inkling2_loop``, thinkingmachines/Inkling-2-Mini) uses
the same blocks; reference = transformers PR #51050 @6173a2f6 (open), vendored under
``runtime notes``, gates in
``tests/test_inkling2_loop_runtime.py``. 24 layers (hidden 2304, 128 experts top-8);
layers [loop_layer_index_start, loop_layer_index_end) = [6, 18) run 3 times. Passes
2..3 restart from the pre-loop hidden/block states and get messages from
``MessageAttentionResidual`` over the previous pass's block states (minus the
pre-loop output it appended) + its final hidden, mixed in by ``MessageGate`` at the
attention inputs and the MLP input. Every pass has its own KV/conv cache copy of the
loop layers (``ModelArgs.cache_index``). Post-loop layers continue from the last pass.

``SwitchGLU`` is imported because it is the quantized packed-expert
``gather_qmm`` wrapper shared by every JANG MoE family; Inkling2 plugs its own
activation into it.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.switch_layers import SwitchGLU

F32 = mx.float32


# ─────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class ModelArgs:
    model_type: str = "inkling2"

    hidden_size: int = 4608
    num_hidden_layers: int = 48
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: Optional[int] = None
    swa_num_key_value_heads: Optional[int] = None
    swa_head_dim: Optional[int] = None
    rms_norm_eps: float = 1e-6

    vocab_size: int = 201024
    unpadded_vocab_size: Optional[int] = 200058
    final_logit_softcapping: Optional[float] = 30.0

    # No RoPE: content-conditioned relative bias.
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window_size: int = 1024
    local_layer_ids: Optional[list] = None
    layer_types: Optional[list] = None

    # Log scaling (full-attention layers only). The reference config default is
    # 128000; the shipped config.json says 8192 — always read it from config.
    log_scaling_n_floor: float = 128000
    log_scaling_alpha: float = 0.1
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0

    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True

    # MoE (every layer)
    n_routed_experts: int = 384
    num_experts_per_tok: int = 8
    n_shared_experts: int = 0
    intermediate_size: int = 2304          # == moe_intermediate_size
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    use_gate_bias: bool = True
    scoring_func: str = "sigmoid"

    # Multimodal wrapper
    vision_config: Optional[dict] = None
    image_token_id: int = 200054

    # Looped variant (Inkling-2-Mini, model_type inkling2_loop). Layers
    # [loop_layer_index_start, loop_layer_index_end) run loop_num_passes times.
    loop_config: Optional[dict] = None
    loop_layer_index_start: Optional[int] = None
    loop_layer_index_end: Optional[int] = None
    loop_num_passes: int = 1
    loop_gate_rank: int = 64
    mtp_config: Optional[dict] = None       # native drafter: tensors kept, no runtime
    # Keep MXFP8 / NVFP4 source experts in their own encoding (NativeQuantSwitchLinear)
    # instead of dequantizing them in sanitize. Set by the loader, not by config.json.
    native_experts: bool = False

    def __post_init__(self):
        lc = self.loop_config or {}
        if lc:
            self.loop_layer_index_start = lc.get("core_start", self.loop_layer_index_start)
            self.loop_layer_index_end = lc.get("core_end", self.loop_layer_index_end)
            self.loop_num_passes = lc.get("num_passes", self.loop_num_passes)
            self.loop_gate_rank = lc.get("gate_rank", self.loop_gate_rank)
            if lc.get("is_varloop"):
                warnings.warn("inkling2: is_varloop=True; this runtime runs a fixed "
                              f"loop_num_passes={self.loop_num_passes} (the PR does the same)")
        if self.model_type.startswith("inkling2_loop") and self.loop_layer_index_start is None:
            # transformers PR #51050 Inkling2LoopTextConfig defaults
            self.loop_layer_index_start, self.loop_layer_index_end = 6, 18
            if not lc:
                self.loop_num_passes = 3
        if self.swa_num_attention_heads is None:
            self.swa_num_attention_heads = self.num_attention_heads
        if self.swa_num_key_value_heads is None:
            self.swa_num_key_value_heads = self.num_key_value_heads
        if self.swa_head_dim is None:
            self.swa_head_dim = self.head_dim
        if self.layer_types is None:
            if self.local_layer_ids is not None:
                local = set(self.local_layer_ids)
            else:
                # Reference default (Inkling2TextConfig.__post_init__).
                local = {i for i in range(self.num_hidden_layers) if (i + 1) % 6}
            self.layer_types = [
                "hybrid_sliding" if i in local else "hybrid"
                for i in range(self.num_hidden_layers)
            ]
        elif self.local_layer_ids is not None:
            from_ids = ["hybrid_sliding" if i in set(self.local_layer_ids) else "hybrid"
                        for i in range(self.num_hidden_layers)]
            if from_ids != list(self.layer_types):
                warnings.warn("inkling2: layer_types and local_layer_ids disagree; "
                              "using layer_types (what transformers uses)")
        if self.scoring_func != "sigmoid":
            warnings.warn(f"inkling2: scoring_func={self.scoring_func!r} has no reference "
                          "path here; routing uses sigmoid")
        if self.n_shared_experts:
            warnings.warn("inkling2: n_shared_experts>0 has no reference path; ignored")
        if not self.attn_res_normalize_values:
            warnings.warn("inkling2: attn_res_normalize_values=False has no transformers "
                          "reference path; values are normalized as in the reference")

    @property
    def moe_intermediate_size(self) -> int:
        return self.intermediate_size

    @property
    def is_loop(self) -> bool:
        return self.loop_layer_index_start is not None

    @property
    def num_loop_layers(self) -> int:
        return (self.loop_layer_index_end - self.loop_layer_index_start) if self.is_loop else 0

    def is_loop_layer(self, i: int) -> bool:
        return self.is_loop and self.loop_layer_index_start <= i < self.loop_layer_index_end

    @property
    def num_cache_layers(self) -> int:
        """Physical layers + one extra copy of every loop layer per extra pass."""
        return self.num_hidden_layers + (max(self.loop_num_passes, 1) - 1) * self.num_loop_layers

    def cache_index(self, layer_idx: int, loop_pass: int = 0) -> int:
        """Cache slot of `layer_idx` in loop pass `loop_pass` (0-based). Pass 0 and
        non-loop layers use the physical slot; pass p>=1 of a loop layer uses
        `num_hidden_layers + (p-1)*num_loop_layers + (layer_idx - loop_start)`,
        i.e. the reference's `layer_idx + cache_offset`."""
        if loop_pass == 0 or not self.is_loop_layer(layer_idx):
            return layer_idx
        return (self.num_hidden_layers + (loop_pass - 1) * self.num_loop_layers
                + layer_idx - self.loop_layer_index_start)

    def cache_source_layer(self, slot: int) -> int:
        if slot < self.num_hidden_layers:
            return slot
        return self.loop_layer_index_start + (slot - self.num_hidden_layers) % self.num_loop_layers

    def is_sliding(self, i: int) -> bool:
        return self.layer_types[i] == "hybrid_sliding"

    def is_block_boundary(self, i: int) -> bool:
        return i % self.n_layers_per_attn_res_block == 0

    def rel_extent_for(self, i: int) -> int:
        """Sliding layers band the bias to the window; full layers use rel_extent."""
        return self.sliding_window_size if self.is_sliding(i) else self.rel_extent

    def heads_for(self, i: int) -> tuple[int, int, int]:
        if self.is_sliding(i):
            return self.swa_num_attention_heads, self.swa_num_key_value_heads, self.swa_head_dim
        return self.num_attention_heads, self.num_key_value_heads, self.head_dim

    @classmethod
    def from_dict(cls, cfg: dict) -> "ModelArgs":
        """Accept a bare text_config or the wrapped multimodal config."""
        if isinstance(cfg.get("text_config"), dict):
            merged: dict[str, Any] = {
                **{k: v for k, v in cfg.items() if k not in ("text_config", "model_type")},
                **cfg["text_config"],
            }
            merged["model_type"] = cfg.get("model_type", "inkling2")
        else:
            merged = dict(cfg)
        # HF attribute_map aliases
        for src, dst in (
            ("sliding_window", "sliding_window_size"),
            ("num_local_experts", "n_routed_experts"),
            ("conv_kernel_size", "sconv_kernel_size"),
            ("moe_intermediate_size", "intermediate_size"),
            ("routed_scaling_factor", "route_scale"),
        ):
            if src in merged and dst not in merged:
                merged[dst] = merged[src]
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in merged.items() if k in known})


# ─────────────────────────────────────────────────────────────────────────
# Cache — temporal-ordered KV (windowed or full) + 4 short-conv states
# ─────────────────────────────────────────────────────────────────────────

class Inkling2LayerCache:
    """One layer: KV in strict temporal order + 4 short-conv states.

    Conv slots follow the reference ``conv_idx``: 0 = k_sconv, 1 = v_sconv,
    2 = post_attention_convolution, 3 = post_mlp_convolution. Each holds the
    last ``K-1`` PRE-conv inputs (fp32), never outputs.

    ``window=None`` → full attention. ``window=N`` → a query at position p sees
    keys p-N+1..p (transformers' sliding mask ``kv_idx > q_idx - window``; SGLang
    passes ``window_left = window - 1``). The buffer over-allocates by ``step``
    so the compaction copy is amortized.
    """

    def __init__(self, window: Optional[int] = None, step: int = 256):
        self.window = window
        self.step = step
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.count = 0     # valid entries held in the buffer
        self.start = 0     # absolute position of buffer slot 0
        self.seen = 0      # total tokens ever processed by this layer
        self.conv: list = [None] * 4

    @property
    def offset(self) -> int:
        return self.seen

    def _ensure_capacity(self, k: mx.array, v: mx.array, need: int) -> None:
        B, H, _, D = k.shape
        Dv = v.shape[-1]
        if self.keys is None:
            cap = ((need + self.step - 1) // self.step) * self.step
            self.keys = mx.zeros((B, H, cap, D), k.dtype)
            self.values = mx.zeros((B, H, cap, Dv), v.dtype)
        elif need > self.keys.shape[2]:
            extra = ((need - self.keys.shape[2] + self.step - 1) // self.step) * self.step
            self.keys = mx.concatenate(
                [self.keys, mx.zeros((B, H, extra, D), self.keys.dtype)], axis=2)
            self.values = mx.concatenate(
                [self.values, mx.zeros((B, H, extra, Dv), self.values.dtype)], axis=2)

    def _compact(self, incoming: int) -> None:
        """Drop entries a sliding layer can never reach again.

        The upcoming queries sit at ``[seen, seen+T)``; the oldest key any of
        them may attend is ``seen - window + 1``, so **window-1** prior entries
        must be retained (not ``window``). Trimming is deferred until the buffer
        would exceed ``window-1+step``. A buffer left oversized by a big prefill
        chunk is reallocated instead of being kept forever.
        """
        if self.window is None or self.keys is None:
            return
        keep_target = max(self.window - 1, 0)
        if self.count + incoming <= keep_target + self.step:
            return
        keep = min(keep_target, self.count)
        oversized = self.keys.shape[2] > keep_target + 2 * self.step
        if keep > 0:
            tail_k = self.keys[:, :, self.count - keep:self.count, :]
            tail_v = self.values[:, :, self.count - keep:self.count, :]
            if oversized:
                self.keys, self.values = None, None
                self._ensure_capacity(tail_k, tail_v, keep)
            self.keys[:, :, :keep, :] = tail_k
            self.values[:, :, :keep, :] = tail_v
        elif oversized:
            self.keys, self.values = None, None
        self.start += self.count - keep
        self.count = keep

    def update(self, k: mx.array, v: mx.array):
        """Append k/v; return ``(visible_keys, visible_values, first_abs_pos)``."""
        T = k.shape[2]
        self._compact(T)
        self._ensure_capacity(k, v, self.count + T)
        self.keys[:, :, self.count:self.count + T, :] = k
        self.values[:, :, self.count:self.count + T, :] = v
        self.count += T
        self.seen += T
        if self.window is None:
            visible = self.count
        else:
            visible = min(self.count, self.window - 1 + T)
        lo = self.count - visible
        return (
            self.keys[:, :, lo:self.count, :],
            self.values[:, :, lo:self.count, :],
            self.start + lo,
        )

    def conv_state(self, slot: int):
        return self.conv[slot]

    def set_conv_state(self, slot: int, state: mx.array) -> None:
        self.conv[slot] = state

    @property
    def nbytes(self) -> int:
        n = 0
        for a in (self.keys, self.values, *self.conv):
            if a is not None:
                n += a.nbytes
        return n


class Inkling2Cache:
    """Whole-model cache: one ``Inkling2LayerCache`` per layer."""

    def __init__(self, args: ModelArgs, step: int = 256):
        # Looped models get one extra copy of every loop layer per extra pass
        # (reference: deep-copied cache layers appended after the physical ones,
        # addressed through `cache_offset`). Each copy keeps its own KV and conv
        # state; sharing one across passes would mix the passes' keys.
        self.args = args
        self.layers = [
            Inkling2LayerCache(
                window=args.sliding_window_size if args.is_sliding(args.cache_source_layer(i)) else None,
                step=step,
            )
            for i in range(args.num_cache_layers)
        ]

    def __getitem__(self, i: int) -> Inkling2LayerCache:
        return self.layers[i]

    def __len__(self) -> int:
        return len(self.layers)

    def __iter__(self):
        return iter(self.layers)

    @property
    def offset(self) -> int:
        return self.layers[0].seen if self.layers else 0


# ─────────────────────────────────────────────────────────────────────────
# Primitives
# ─────────────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """Weighted RMSNorm (``Inkling2RMSNorm``): fp32 statistics, no +1 shift.

    The reference returns ``(weight * normed_fp32).to(input_dtype)``.
    """

    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(F32)
        normed = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (self.weight.astype(F32) * normed).astype(x.dtype)


def unweighted_rms_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    """``Inkling2UnweightedRMSNorm`` (PR #51050 form): fp32 ``x * rsqrt(mean(x^2) + eps)``,
    cast back to ``x.dtype``. @42efcfde multiplied in ``x.dtype``; every caller there
    passes fp32, so the two are identical for Inkling-2-Small."""
    xf = x.astype(F32)
    return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)


def l2_clip(x: mx.array, threshold: float) -> mx.array:
    """Scale each head vector down to ``threshold`` when longer; fp32, back to x.dtype."""
    xf = x.astype(F32)
    norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
    return (xf * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(x.dtype)


class L2Clip(nn.Module):
    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = threshold

    def __call__(self, x: mx.array) -> mx.array:
        return l2_clip(x, self.threshold)


class ScaledL2Clip(nn.Module):
    """``Inkling2ScaledL2Clip``: learned [heads, dim] scale (fp32), then L2 clip."""

    def __init__(self, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.scale = mx.ones((num_heads, head_dim))

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(F32) * self.scale.astype(F32)
        norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        return (xf * mx.minimum(self.threshold / (norm + 1e-6), 1.0)).astype(x.dtype)


def softcap(x: mx.array, cap: float) -> mx.array:
    return mx.tanh(x / cap) * cap


class ShortConv(nn.Module):
    """Static depthwise causal conv, RESIDUAL and SCALED: ``(conv(x) + x) / sqrt(K+1)``.

    fp32 throughout (reference ``Inkling2ShortConvolution``; the ``/ sqrt(K+1)``
    is new in Inkling2 — v1 had none). Weight layout is MLX conv ``(C, K, 1)``;
    tap ``K-1`` weights the CURRENT token (torch conv1d with left padding K-1).
    Sanitize transposes the checkpoint's ``(C, 1, K)``.
    """

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = mx.zeros((channels, kernel_size, 1))

    def __call__(self, x: mx.array, cache: Optional[Inkling2LayerCache] = None,
                 slot: int = 0) -> mx.array:
        K = self.kernel_size
        pad = K - 1
        T = x.shape[1]
        xf = x.astype(F32)                                  # [B, T, C]
        state = cache.conv_state(slot) if cache is not None else None
        if state is None:
            state = mx.zeros((x.shape[0], pad, x.shape[2]), F32)
        xp = mx.concatenate([state.astype(F32), xf], axis=1)
        if cache is not None:
            cache.set_conv_state(slot, xp[:, -pad:, :])
        w = self.weight.astype(F32)[:, :, 0]               # [C, K]
        y = xp[:, 0:T, :] * w[:, 0]
        for j in range(1, K):
            y = y + xp[:, j:j + T, :] * w[:, j]
        return ((y + xf) / math.sqrt(K + 1)).astype(x.dtype)


class DynamicShortConv(nn.Module):
    """Full-layer k/v conv (``Inkling2DynamicShortConvolution``).

    Taps = ``static_weight`` [K, C] (index = BACKWARD distance: tap 0 = current
    token, the opposite of ``ShortConv``'s layout) + per-token weights
    ``weight_proj(dynamic_input)`` [.., num_heads*K] shared by the channels of
    each kv head. Residual, divided by ``sqrt(2K+1)``, fp32.
    """

    def __init__(self, channels: int, input_size: int, num_heads: int, kernel_size: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.kernel_size = kernel_size
        self.static_weight = mx.zeros((kernel_size, channels))
        self.weight_proj = nn.Linear(input_size, num_heads * kernel_size, bias=False)

    def __call__(self, x: mx.array, dynamic_input: mx.array,
                 cache: Optional[Inkling2LayerCache] = None, slot: int = 0) -> mx.array:
        K = self.kernel_size
        pad = K - 1
        B, T, C = x.shape
        nh = self.num_heads
        dyn = self.weight_proj(dynamic_input).astype(F32).reshape(B, T, nh, 1, K)
        st = self.static_weight.astype(F32)                 # [K, C]
        xf = x.astype(F32)
        state = cache.conv_state(slot) if cache is not None else None
        if state is None:
            state = mx.zeros((B, pad, C), F32)
        xp = mx.concatenate([state.astype(F32), xf], axis=1)
        if cache is not None:
            cache.set_conv_state(slot, xp[:, -pad:, :])
        y = None
        for lag in range(K):
            xl = xp[:, pad - lag:pad - lag + T, :]          # token `lag` steps back
            w = st[lag].reshape(nh, C // nh) + dyn[..., lag]  # [B, T, nh, C/nh]
            term = (xl.reshape(B, T, nh, C // nh) * w).reshape(B, T, C)
            y = term if y is None else y + term
        return ((y + xf) / math.sqrt(2 * K + 1)).astype(x.dtype)


class RelLogits(nn.Module):
    """Content-conditioned relative position bias (``Inkling2RelativeLogits``).

    ``proj`` [d_rel, rel_extent]. bias[b,h,q,k] = (r @ proj)[b,q,h,q_pos-k_pos],
    exactly zero outside ``0 <= distance < rel_extent``. Distances come from
    ABSOLUTE positions, never cache slots.
    """

    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.rel_extent = rel_extent
        self.proj = mx.zeros((d_rel, rel_extent))

    def __call__(self, r: mx.array, q_pos: mx.array, k_pos: mx.array) -> mx.array:
        rel = (r @ self.proj.astype(r.dtype)).transpose(0, 2, 1, 3)   # [B, H, T, E]
        d = q_pos[:, None] - k_pos[None, :]                           # [T, S]
        idx = mx.clip(d, 0, self.rel_extent - 1)
        B, H = rel.shape[0], rel.shape[1]
        bias = mx.take_along_axis(rel, mx.broadcast_to(idx[None, None], (B, H) + d.shape), axis=-1)
        in_band = (d >= 0) & (d < self.rel_extent)
        return mx.where(in_band[None, None], bias, mx.zeros_like(bias))


def attend_with_sinks(q: mx.array, k: mx.array, v: mx.array, bias: mx.array,
                      valid: mx.array, sinks: mx.array, scale: float) -> mx.array:
    """Eager attention with a per-token per-head sink logit whose value is zero.

    q [B,Hq,T,D], k/v [B,Hkv,S,D], bias [B,Hq,T,S], valid [T,S] bool,
    sinks [B,T,Hq]. Scores, softmax and the PV product run in fp32 (the
    reference softmaxes in fp32; its bf16 QK^T rounding is not reproduced).
    ``mx.fast`` SDPA cannot be used: its ``sinks`` are per-head constants.
    """
    B, Hq, T, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    G = Hq // Hkv
    qf = q.astype(F32).reshape(B, Hkv, G, T, D)
    kf = k.astype(F32)[:, :, None]
    vf = v.astype(F32)[:, :, None]
    s = (qf @ kf.swapaxes(-1, -2)).reshape(B, Hq, T, S) * scale + bias.astype(F32)
    vmask = valid[None, None] if valid.ndim == 2 else valid[:, None]
    s = mx.where(vmask, s, mx.array(-mx.inf, F32))
    sink = sinks.astype(F32).transpose(0, 2, 1)[..., None]           # [B, Hq, T, 1]
    m = mx.maximum(mx.max(s, axis=-1, keepdims=True), sink)
    p = mx.exp(s - m)
    denom = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sink - m)
    p = p / denom
    out = (p.reshape(B, Hkv, G, T, S) @ vf).reshape(B, Hq, T, D)
    return out.astype(q.dtype)


# ─────────────────────────────────────────────────────────────────────────
# Attention
# ─────────────────────────────────────────────────────────────────────────

class Inkling2Attention(nn.Module):
    """Sliding (``Inkling2SlidingAttention``) or full (``Inkling2FullAttention``)."""

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = args.is_sliding(layer_idx)
        self.n_heads, self.n_kv, self.head_dim = args.heads_for(layer_idx)
        self.d_rel = args.d_rel
        self.window = args.sliding_window_size if self.is_sliding else None
        self.rel_extent = args.rel_extent_for(layer_idx)
        self.scale = self.head_dim ** -0.5            # Inkling2: 1/sqrt(d), v1 was 1/d
        self.log_n_floor = float(args.log_scaling_n_floor)
        self.log_alpha = float(args.log_scaling_alpha)

        d = args.hidden_size
        nq, nkv, hd = self.n_heads, self.n_kv, self.head_dim
        self.q_proj = nn.Linear(d, nq * hd, bias=False)
        self.k_proj = nn.Linear(d, nkv * hd, bias=False)
        self.v_proj = nn.Linear(d, nkv * hd, bias=False)
        self.r_proj = nn.Linear(d, nq * self.d_rel, bias=False)
        self.o_proj = nn.Linear(nq * hd, d, bias=False)
        self.gate_proj = nn.Linear(d, nq * hd, bias=False)
        self.sink_proj = nn.Linear(d, nq, bias=False)
        K = args.sconv_kernel_size
        if self.is_sliding:
            self.k_sconv = ShortConv(nkv * hd, K)
            self.v_sconv = ShortConv(nkv * hd, K)
        else:
            self.k_sconv = DynamicShortConv(nkv * hd, d, nkv, K)
            self.v_sconv = DynamicShortConv(nkv * hd, d, nkv, K)
        self.rel_logits_proj = RelLogits(self.d_rel, self.rel_extent)
        self.q_l2_clip = ScaledL2Clip(nq, hd, args.qk_l2_clip_threshold)
        self.k_l2_clip = L2Clip(args.qk_l2_clip_threshold)
        self.rel_l2_clip = ScaledL2Clip(nq, self.d_rel, args.rel_l2_clip_threshold)
        self.v_norm_eps = args.rms_norm_eps

    def __call__(self, x: mx.array, key_input: Optional[mx.array] = None,
                 value_input: Optional[mx.array] = None,
                 cache: Optional[Inkling2LayerCache] = None) -> mx.array:
        B, T, _ = x.shape
        nq, nkv, hd = self.n_heads, self.n_kv, self.head_dim

        q = self.q_proj(x)
        if self.is_sliding:
            # Inkling2 Mini's loop layers feed separate (message-gated) k/v inputs
            # to sliding attention too; without them k/v read x (Inkling2 Small).
            ki = x if key_input is None else key_input
            vi = x if value_input is None else value_input
            k = self.k_sconv(self.k_proj(ki), cache, slot=0)
            v = self.v_sconv(self.v_proj(vi), cache, slot=1)
        else:
            k = self.k_sconv(self.k_proj(key_input), key_input, cache, slot=0)
            v = self.v_sconv(self.v_proj(value_input), value_input, cache, slot=1)
        r = self.r_proj(x)
        gate = self.gate_proj(x)
        sinks = self.sink_proj(x)                                 # [B, T, nq]

        q = self.q_l2_clip(q.reshape(B, T, nq, hd))
        r = self.rel_l2_clip(r.reshape(B, T, nq, self.d_rel))
        k = self.k_l2_clip(k.reshape(B, T, nkv, hd)).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, nkv, hd)
        v = unweighted_rms_norm(v.astype(F32), self.v_norm_eps).astype(v.dtype).transpose(0, 2, 1, 3)

        rows = getattr(cache, "rows", None)
        if getattr(cache, "padded", False):
            out = self._positional_padded(q, r, k, v, sinks, cache)
        elif rows is None:
            out = self._positional(q, r, k, v, sinks, cache)
        else:
            # Ragged batch (generate.py): every row keeps its own temporal-order cache and
            # absolute positions; only the position-dependent part runs per row.
            out = mx.concatenate([self._positional(q[i:i + 1], r[i:i + 1], k[i:i + 1], v[i:i + 1],
                                                   sinks[i:i + 1], c) for i, c in enumerate(rows)], axis=0)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, nq * hd)
        out = (out.astype(F32) * mx.sigmoid(gate.astype(F32))).astype(out.dtype)
        return self.o_proj(out)

    def _positional(self, q, r, k, v, sinks, cache):
        """Log scaling, cache update, relative bias and attention for rows sharing positions."""
        T = q.shape[1]
        # Absolute positions; `seen` is read BEFORE the cache update.
        seen = cache.seen if cache is not None else 0
        q_pos = mx.arange(seen, seen + T)
        if not self.is_sliding:
            # Log scaling of q AND the relative states, fp32 (reference order:
            # after the clips, before the bias gather). Exactly 1 below n_floor.
            tau = 1.0 + self.log_alpha * mx.log(
                mx.maximum((q_pos + 1).astype(F32) / self.log_n_floor, 1.0))
            tau = tau[None, :, None, None]
            q = (q.astype(F32) * tau).astype(q.dtype)
            r = (r.astype(F32) * tau).astype(r.dtype)
        q = q.transpose(0, 2, 1, 3)
        if cache is not None:
            k, v, k_start = cache.update(k, v)
        else:
            k_start = 0
        k_pos = mx.arange(k_start, k_start + k.shape[2])
        bias = self.rel_logits_proj(r, q_pos, k_pos)
        dist = q_pos[:, None] - k_pos[None, :]
        valid = dist >= 0
        if self.window is not None:
            valid = valid & (dist < self.window)
        return attend_with_sinks(q, k, v, bias, valid, sinks, self.scale)

    def _positional_padded(self, q, r, k, v, sinks, cache):
        """Lockstep ragged batch (generate.PaddedBatchLayerCache): rows share slot time, so
        relative distances (and the bias gather) are common; each row has its own absolute
        position offset (log scaling) and left padding (masked)."""
        T = q.shape[1]
        q_slot = mx.arange(cache.seen, cache.seen + T)
        if not self.is_sliding:
            q_abs = q_slot[None, :] - cache.row_offset[:, None]                     # [B, T]
            tau = 1.0 + self.log_alpha * mx.log(
                mx.maximum((q_abs + 1).astype(F32) / self.log_n_floor, 1.0))
            tau = tau[:, :, None, None]
            q = (q.astype(F32) * tau).astype(q.dtype)
            r = (r.astype(F32) * tau).astype(r.dtype)
        q = q.transpose(0, 2, 1, 3)
        k, v, k_start = cache.update(k, v)
        k_slot = mx.arange(k_start, k_start + k.shape[2])
        bias = self.rel_logits_proj(r, q_slot, k_slot)
        dist = q_slot[:, None] - k_slot[None, :]
        valid = dist >= 0
        if self.window is not None:
            valid = valid & (dist < self.window)
        valid = valid[None] & (k_slot[None, None, :] >= cache.pad[:, None, None])  # [B, T, S]
        return attend_with_sinks(q, k, v, bias, valid, sinks, self.scale)


# ─────────────────────────────────────────────────────────────────────────
# MoE
# ─────────────────────────────────────────────────────────────────────────

class SoftcappedSwiGLU(nn.Module):
    """``softcap(gate, gc) * sigmoid(gate) * softcap(up, uc)`` in fp32.

    The sigmoid sees the RAW gate; the softcaps bound only the linear gate
    factor and ``up``. Signature matches mlx_lm ``SwitchGLU``'s
    ``activation(x_up, x_gate)`` call.
    """

    def __init__(self, gate_softcap: float, up_softcap: float):
        super().__init__()
        self.gate_softcap = gate_softcap
        self.up_softcap = up_softcap

    def __call__(self, up: mx.array, gate: mx.array) -> mx.array:
        g, u = gate.astype(F32), up.astype(F32)
        return (softcap(g, self.gate_softcap) * mx.sigmoid(g)
                * softcap(u, self.up_softcap)).astype(gate.dtype)


class Inkling2Router(nn.Module):
    """``Inkling2TopKRouter``, fp32.

    scores = sigmoid(x @ W^T); SELECTION by top-k of ``scores + bias``
    (``e_score_correction_bias``, checkpoint ``mlp.gate.bias``); weights =
    the selected RAW scores / (sum + 1e-20) * route_scale.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.route_scale = args.route_scale
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.n_routed_experts,))

    # Diagnostics only (None in normal use): `_forced` is a queue of index arrays, one per
    # router call in forward order, that replaces the selection ("frozen routing", to
    # separate routing near-tie flips from numerics); `_record` collects (logits, inds).
    _forced: Optional[list] = None
    _record: Optional[list] = None

    def __call__(self, flat: mx.array):
        logits = flat.astype(F32) @ self.weight.astype(F32).T
        scores = mx.sigmoid(logits)
        sel = scores + self.e_score_correction_bias.astype(F32)
        if Inkling2Router._forced is not None:
            inds = mx.array(Inkling2Router._forced.pop(0)).astype(mx.int32).reshape(-1, self.top_k)
        else:
            inds = mx.argpartition(-sel, self.top_k - 1, axis=-1)[..., : self.top_k]
        if Inkling2Router._record is not None:
            Inkling2Router._record.append((logits, inds))
        w = mx.take_along_axis(scores, inds, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
        return logits, inds, w * self.route_scale


class NativeQuantSwitchLinear(nn.Module):
    """Routed experts kept in the source checkpoint's own encoding, run by ``gather_qmm``:

      * NVFP4 (ModelOpt): MLX ``mode="nvfp4"`` (packed e2m1, low nibble = even element;
        e4m3 per-16 scales) with a per-expert ``global_scale = amax``. MLX computes
        ``e2m1 * (s * (global_scale / 2688))`` and the checkpoint's outer denominator is
        2688 = 6*448, so this is the source weight (<= 1 fp32 ulp from the PR's
        ``(e2m1*s)*(amax/2688)``). Needs MLX >= 0.32 on the GPU (per-expert global scale).
      * MXFP8: ``mode="mxfp8"`` (e4m3 codes, ue8m0 per-32 scales); ``global_scale`` unused.

    The encoding is read from the shapes: weight cols (uint32) == 2 x scales cols -> NVFP4,
    == 8 x scales cols -> MXFP8.
    """

    def __init__(self, input_dims: int, output_dims: int, num_experts: int):
        super().__init__()
        self.weight = mx.zeros((num_experts, output_dims, input_dims // 8), mx.uint32)
        self.scales = mx.zeros((num_experts, output_dims, input_dims // 16), mx.uint8)
        self.global_scale = mx.ones((num_experts,), F32)

    def __call__(self, x, indices, sorted_indices=False):
        ratio = self.weight.shape[-1] // self.scales.shape[-1]
        if ratio == 2:
            return mx.gather_qmm(x, self.weight, self.scales, rhs_indices=indices, transpose=True,
                                 group_size=16, bits=4, mode="nvfp4", global_scale=self.global_scale,
                                 sorted_indices=sorted_indices)
        return mx.gather_qmm(x, self.weight, self.scales, rhs_indices=indices, transpose=True,
                             group_size=32, bits=8, mode="mxfp8", sorted_indices=sorted_indices)


class Inkling2MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate = Inkling2Router(args)
        self.switch_mlp = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts,
            activation=SoftcappedSwiGLU(args.mlp_gate_softcap, args.mlp_up_softcap),
            bias=False,
        )
        if args.native_experts:
            H, I, E = args.hidden_size, args.moe_intermediate_size, args.n_routed_experts
            self.switch_mlp.gate_proj = NativeQuantSwitchLinear(H, I, E)
            self.switch_mlp.up_proj = NativeQuantSwitchLinear(H, I, E)
            self.switch_mlp.down_proj = NativeQuantSwitchLinear(I, H, E)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, H = x.shape
        flat = x.reshape(-1, H)
        _, inds, w = self.gate(flat)
        y = self.switch_mlp(flat, inds)                               # [N, k, H]
        # Reference: (expert_out * weight_fp32) index_add_ into an fp32 buffer.
        y = mx.sum(y.astype(F32) * w[..., None], axis=-2)
        return y.astype(x.dtype).reshape(B, T, H)


# ─────────────────────────────────────────────────────────────────────────
# Block attention residual / layers
# ─────────────────────────────────────────────────────────────────────────

class BlockAttentionResidual(nn.Module):
    """``Inkling2BlockAttentionResidual``: attention over the depth axis.

    Sources = completed block states + the current partial block, each
    unweighted-RMS-normalized (fp32); fixed learned queries (fp32, [H] or
    [nq, H]); scale H**-0.5; keys and values are the SAME normalized states.
    Purely per-token: nothing about it goes in the KV cache.
    """

    def __init__(self, hidden_size: int, num_queries: int = 1):
        super().__init__()
        self.num_queries = num_queries
        self.query = mx.zeros((hidden_size,) if num_queries == 1 else (num_queries, hidden_size))

    def __call__(self, block_states: list, partial: mx.array) -> list:
        stacked = mx.stack([*block_states, partial], axis=-2).astype(F32)   # [B,T,S,H]
        stacked = unweighted_rms_norm(stacked)
        H = stacked.shape[-1]
        q = self.query.astype(F32).reshape(-1, H)                          # [nq, H]
        scores = (stacked @ q.T) * (H ** -0.5)                             # [B,T,S,nq]
        p = mx.softmax(scores, axis=-2, precise=True)
        out = p.swapaxes(-1, -2) @ stacked                                 # [B,T,nq,H]
        return [out[..., i, :] for i in range(q.shape[0])]


class MessageGate(nn.Module):
    """``Inkling2LoopMessageGate``: ``(1 - tanh(forget)) * h + tanh(gain) * msg``.

    gate_in = [unweighted_rms(h), unweighted_rms(msg)] (fp32) -> down_proj (in the
    down_proj weight dtype) -> fp32 -> forget_gate_proj / message_gate_proj (fp32,
    `_keep_in_fp32_modules_strict`). Checkpoint ``controllers.<x>.{down,forget,gain}_weight``.
    """

    def __init__(self, hidden_size: int, rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden_size, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, hidden_size, bias=False)
        self.message_gate_proj = nn.Linear(rank, hidden_size, bias=False)

    def __call__(self, h: mx.array, msg: mx.array) -> mx.array:
        h, msg = h.astype(F32), msg.astype(F32)
        g = mx.concatenate([unweighted_rms_norm(h, self.eps), unweighted_rms_norm(msg, self.eps)], axis=-1)
        wdt = self.down_proj.weight.dtype
        if not mx.issubdtype(wdt, mx.floating):      # quantized: use its scales' dtype
            wdt = self.down_proj.scales.dtype
        g = self.down_proj(g.astype(wdt)).astype(F32)
        forget = mx.tanh(self.forget_gate_proj(g).astype(F32))
        gain = mx.tanh(self.message_gate_proj(g).astype(F32))
        return (1 - forget) * h + gain * msg


class MessageAttentionResidual(nn.Module):
    """``Inkling2LoopMessageAttentionResidual``: 4 learned queries (q, k, v, mlp) per
    loop layer attend over the PREVIOUS pass's block states [+ its final hidden].
    ``query`` [num_loop_layers, 4, H] fp32, merged from the checkpoint's
    ``middle_cycle_cross_pass_queries`` ([q, mlp] per layer) and
    ``middle_cycle_cross_pass_kv_queries`` ([k, v] per layer)."""

    def __init__(self, num_loop_layers: int, hidden_size: int):
        super().__init__()
        self.query = mx.zeros((num_loop_layers, 4, hidden_size))

    def __call__(self, block_states: list, partial: mx.array, loop_layer_idx: int) -> mx.array:
        stacked = unweighted_rms_norm(mx.stack([*block_states, partial], axis=-2).astype(F32))   # [B,T,S,H]
        H = stacked.shape[-1]
        q = self.query[loop_layer_idx].astype(F32)                                            # [4, H]
        p = mx.softmax((stacked @ q.T) * (H ** -0.5), axis=-2, precise=True)                   # [B,T,S,4]
        return p.swapaxes(-1, -2) @ stacked                                                   # [B,T,4,H]


class Inkling2DecoderLayer(nn.Module):
    """Both reference decoder layers (sliding / full) in one class.

    Residual structure (reference forward, verbatim):
        block_residual = h                       (running partial-block sum)
        attn_in = attention_input(block_states, h)   (layer 0: h itself)
        a = post_attention_convolution(self_attn(norm(attn_in)))
        if block boundary:  block_states += [block_residual];  residual = a
        else:               residual = block_residual + a
        m = post_mlp_convolution(mlp(post_attention_layernorm(
                mlp_input(block_states, residual))))
        return residual + m
    The caller appends the layer INPUT to its own block_states at boundaries.
    """

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = args.is_sliding(layer_idx)
        self.is_block_boundary = args.is_block_boundary(layer_idx)
        H = args.hidden_size
        if layer_idx > 0:
            self.attention_input = BlockAttentionResidual(H, 1 if self.is_sliding else 3)
        self.mlp_input = BlockAttentionResidual(H, 1)
        self.self_attn = Inkling2Attention(args, layer_idx)
        self.mlp = Inkling2MoE(args)
        if self.is_sliding:
            self.input_layernorm = RMSNorm(H, args.rms_norm_eps)
        else:
            self.q_input_layernorm = RMSNorm(H, args.rms_norm_eps)
            self.k_input_layernorm = RMSNorm(H, args.rms_norm_eps)
            self.v_input_layernorm = RMSNorm(H, args.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(H, args.rms_norm_eps)
        self.post_attention_convolution = ShortConv(H, args.sconv_kernel_size)
        self.post_mlp_convolution = ShortConv(H, args.sconv_kernel_size)
        self.is_loop_layer = args.is_loop_layer(layer_idx)
        if self.is_loop_layer:
            for g in ("q", "k", "v", "mlp"):
                setattr(self, f"{g}_message_gate", MessageGate(H, args.loop_gate_rank, args.rms_norm_eps))

    def __call__(self, h: mx.array, block_states: list,
                 cache: Optional[Inkling2LayerCache] = None,
                 messages: Optional[mx.array] = None) -> mx.array:
        """`messages` [B,T,4,H] (q, k, v, mlp) only in loop passes after the first.

        Sliding loop layer: gates act on the attention_input output, then
        input_layernorm is applied to each gated stream separately. Full loop
        layer: gates act on the 3 attention_input streams before q/k/v_input_layernorm.
        Both: mlp gate between mlp_input and post_attention_layernorm.
        """
        dtype = h.dtype
        block_residual = h
        has_input = self.layer_idx > 0
        if messages is not None:
            mq, mk, mv, mm = (messages[..., i, :] for i in range(4))
        if self.is_sliding:
            x = self.attention_input(block_states, h)[0] if has_input else h
            if messages is None:
                a = self.self_attn(self.input_layernorm(x).astype(dtype), cache=cache)
            else:
                a = self.self_attn(self.input_layernorm(self.q_message_gate(x, mq)).astype(dtype),
                                   self.input_layernorm(self.k_message_gate(x, mk)).astype(dtype),
                                   self.input_layernorm(self.v_message_gate(x, mv)).astype(dtype),
                                   cache=cache)
        else:
            if has_input:
                qh, kh, vh = self.attention_input(block_states, h)
            else:
                qh = kh = vh = h
            if messages is not None:
                qh = self.q_message_gate(qh, mq)
                kh = self.k_message_gate(kh, mk)
                vh = self.v_message_gate(vh, mv)
            a = self.self_attn(
                self.q_input_layernorm(qh).astype(dtype),
                self.k_input_layernorm(kh).astype(dtype),
                self.v_input_layernorm(vh).astype(dtype),
                cache=cache,
            )
        a = self.post_attention_convolution(a, cache, slot=2)

        residual = a.astype(F32)
        if self.is_block_boundary:
            block_states = [*block_states, block_residual]
        else:
            residual = block_residual.astype(F32) + residual

        m = self.mlp_input(block_states, residual)[0]
        if messages is not None:
            m = self.mlp_message_gate(m, mm)
        m = self.mlp(self.post_attention_layernorm(m).astype(dtype))
        m = self.post_mlp_convolution(m, cache, slot=3)
        return (residual + m.astype(F32)).astype(dtype)


class Inkling2TextModel(nn.Module):
    # Loop-wiring constants exposed only so the mutation tests can prove they matter.
    _prev_block_skip = 1          # reference: block_states[..., num_pre_loop_blocks + 1:, :]
    _restart_from_pre_loop = True

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.layers = [Inkling2DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.final_input = BlockAttentionResidual(args.hidden_size, 1)
        if args.is_loop:
            self.message_input = MessageAttentionResidual(args.num_loop_layers, args.hidden_size)

    def embed(self, inputs: mx.array) -> mx.array:
        """Token embeddings INCLUDING embed_norm (reference ``Inkling2NormedEmbedding``)."""
        return self.embed_norm(self.embed_tokens(inputs))

    def __call__(self, inputs: Optional[mx.array], cache: Optional[Inkling2Cache] = None,
                 inputs_embeds: Optional[mx.array] = None,
                 capture: Optional[dict] = None) -> mx.array:
        # `inputs_embeds` follows transformers: used as-is, no embed_norm. (SGLang
        # applies embed_norm to caller-supplied embeddings; the two disagree.)
        h = inputs_embeds if inputs_embeds is not None else self.embed(inputs)
        dtype = h.dtype
        a = self.args
        c = (lambda i, p=0: cache[a.cache_index(i, p)]) if cache is not None else (lambda i, p=0: None)

        def run(layer_ids, h, block_states, loop_pass=0, prev=None):
            for j, i in enumerate(layer_ids):
                layer = self.layers[i]
                msgs = None if prev is None else self.message_input(prev[0], prev[1], j)
                new_h = layer(h, block_states, c(i, loop_pass), messages=msgs)
                if layer.is_block_boundary:
                    block_states = [*block_states, h]
                h = new_h
                if capture is not None:
                    capture[(i, loop_pass)] = h
            return h, block_states

        if not a.is_loop:
            h, block_states = run(range(a.num_hidden_layers), h, [])
        else:
            s0, s1 = a.loop_layer_index_start, a.loop_layer_index_end
            h, block_states = run(range(0, s0), h, [])
            pre_h, pre_bs = h, block_states
            n_pre = len(pre_bs)
            h, block_states = run(range(s0, s1), h, block_states, 0)
            for p in range(1, a.loop_num_passes):
                # Reference: previous_block_states = block_states[..., num_pre_loop_blocks + 1:, :]
                # (+1 skips the pre-loop output the pass appended at its first boundary),
                # previous_hidden_states = the pass's last hidden; restart from the pre-loop states.
                prev = (block_states[n_pre + self._prev_block_skip:], h)
                if self._restart_from_pre_loop:
                    h, block_states = pre_h, pre_bs
                h, block_states = run(range(s0, s1), h, block_states, p, prev)
            h, block_states = run(range(s1, a.num_hidden_layers), h, block_states)
        h = self.final_input(block_states, h)[0]
        return self.norm(h).astype(dtype)


# ─────────────────────────────────────────────────────────────────────────
# Weight bridge (checkpoint names -> this module tree)
# ─────────────────────────────────────────────────────────────────────────

_ATTN_RENAMES = (
    # Inkling2 Mini loop-layer message gates (before the generic ".attn." rule)
    (".controllers.attn.", ".q_message_gate."),
    (".controllers.k.", ".k_message_gate."),
    (".controllers.v.", ".v_message_gate."),
    (".controllers.mlp.", ".mlp_message_gate."),
    ("_message_gate.down_weight.", "_message_gate.down_proj.weight."),
    ("_message_gate.gain_weight.", "_message_gate.message_gate_proj.weight."),
    ("_message_gate.forget_weight.", "_message_gate.forget_gate_proj.weight."),
    (".attn.wq_du.", ".self_attn.q_proj."),
    (".attn.wk_dv.", ".self_attn.k_proj."),
    (".attn.wv_dv.", ".self_attn.v_proj."),
    (".attn.wr_du.", ".self_attn.r_proj."),
    (".attn.wo_ud.", ".self_attn.o_proj."),
    (".attn.gate_attn.", ".self_attn.gate_proj."),
    (".attn.attn_sink_proj.", ".self_attn.sink_proj."),
    (".attn_norm.", ".input_layernorm."),
    (".mlp_norm.", ".post_attention_layernorm."),
    (".q_input_norm.", ".q_input_layernorm."),
    (".k_input_norm.", ".k_input_layernorm."),
    (".v_input_norm.", ".v_input_layernorm."),
    (".attn_sconv.", ".post_attention_convolution."),
    (".mlp_sconv.", ".post_mlp_convolution."),
    ("sconv.static_w.", "sconv.static_weight."),
    (".mlp.gate.bias.", ".mlp.gate.e_score_correction_bias."),
    (".attn.", ".self_attn."),
)

_VISION_RENAMES = (
    (".backbone.embeddings.position_embedding.", ".embeddings.position_embedding.weight."),
    (".backbone.embeddings.", ".embeddings."),
    (".backbone.ln_pre.", ".pre_layernorm."),
    (".backbone.layers.", ".layers."),
    (".ln_1.", ".layernorm_before."),
    (".ln_2.", ".layernorm_after."),
    (".mlp.c_fc.", ".mlp.fc1."),
    (".mlp.c_proj.", ".mlp.fc2."),
    (".ls_1.gamma.", ".lambda_1."),
    (".ls_2.gamma.", ".lambda_2."),
    (".proj_in.", ".merger.linear_1."),
    (".proj_out.", ".merger.linear_2."),
)

_VISION_PREFIXES = ("model.visual.", "model.vision_tower.", "vision_tower.", "visual.")
_QUANT_SUFFIXES = (".weight", ".scales", ".biases")


def is_vision_key(key: str) -> bool:
    return key.startswith(_VISION_PREFIXES)


def split_suffix(name: str) -> tuple[str, str]:
    """Split a tensor key into (module_base, suffix) for quantized triples."""
    for suf in _QUANT_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)], suf
    return name, ""


def map_key(key: str) -> str:
    """Checkpoint / bundle key (tensor OR bare module path) -> module-tree key.

    Idempotent on keys already in tree naming. Expert tensors (``w13_weight``,
    ``w2_weight``, ``gate_up_proj``) are handled by ``Model.sanitize``.
    """
    if is_vision_key(key):
        for p in _VISION_PREFIXES:
            if key.startswith(p):
                key = key[len(p):]
                break
        n = "." + key + "."
        for a, b in _VISION_RENAMES:
            n = n.replace(a, b)
        n = n.replace(".weight.weight.", ".weight.")
        return "vision_tower." + n[1:-1]

    n = key
    if n.startswith("model.llm."):
        n = "model." + n[len("model.llm."):]
    elif n.startswith("model.language_model."):
        n = "model." + n[len("model.language_model."):]
    m = re.match(r"model\.attn_res\.attn_queries\.(\d+)$", n)
    if m:
        return f"model.layers.{int(m.group(1)) + 1}.attention_input.query"
    m = re.match(r"model\.attn_res\.mlp_queries\.(\d+)$", n)
    if m:
        return f"model.layers.{m.group(1)}.mlp_input.query"
    if n == "model.attn_res.output_query":
        return "model.final_input.query"
    # Sentinel dots so every rewrite matches both full tensor keys and bare
    # module bases from a quantization map.
    n = n + "."
    for a, b in _ATTN_RENAMES:
        n = n.replace(a, b)
    # transformers naming (from an HF-converted source)
    n = n.replace(".embed_tokens.embed_norm.", ".embed_norm.")
    n = n.replace(".conv1d.weight.", ".weight.")
    n = n[:-1]
    if n in ("model.embed.weight", "model.embed"):
        n = n.replace("model.embed", "model.embed_tokens")
    elif n in ("model.unembed.weight", "model.unembed"):
        n = n.replace("model.unembed", "lm_head")
    elif n.startswith("model.lm_head"):
        n = n[len("model."):]
    return n


_NON_DRAFTER_PREFIXES = ("model.", "lm_head", "vision_tower", "visual.")


def is_drafter_key(key: str) -> bool:
    """Inkling2 Mini's native drafter tensors live OUTSIDE `model.` (mtp.safetensors:
    `layers.N.*`, `markov_head.*`, `mask_embed`, `fuse_weight`, `norm.weight`)."""
    return key.startswith("mtp_drafter.") or not key.startswith(_NON_DRAFTER_PREFIXES)


def merge_message_queries(queries: mx.array, kv_queries: mx.array) -> mx.array:
    """``Inkling2LoopMergeMessageQueries``: [2n, H] (q, mlp per layer) + [2n, H] (k, v per
    layer) -> [n, 4, H] ordered (q, k, v, mlp)."""
    q = queries.reshape(-1, 2, queries.shape[-1])
    kv = kv_queries.reshape(-1, 2, kv_queries.shape[-1])
    return mx.concatenate([q[:, :1], kv, q[:, 1:]], axis=1)


def native_expert_tensors(codes, scales, amax, denominator, rows_per_leg):
    """Source expert tensors -> [(uint32 weight, uint8 scales, f32 global_scale)] per leg,
    w13 split into (gate, up) on the row-interleaved axis (codes and scales alike)."""
    E = codes.shape[0]
    if amax is not None:
        den = float(mx.array(denominator).reshape(-1)[0].item())
        gs = amax.astype(F32)
        if den != 2688.0:
            warnings.warn(f"inkling2: NVFP4 outer denominator {den} != 2688 (MLX's fixed 6*448); "
                          "global_scale rescaled, not bit-faithful")
            gs = gs * (2688.0 / den)
    else:
        gs = mx.ones((E,), F32)
    if rows_per_leg is None:
        return [(mx.contiguous(codes).view(mx.uint32), scales, gs)]
    cg, cu = split_w13(codes, rows_per_leg)
    sg, su = split_w13(scales, rows_per_leg)
    return [(cg.view(mx.uint32), sg, gs), (cu.view(mx.uint32), su, gs)]


class Passthrough(nn.Module):
    """Holds tensors that have no runtime (the native drafter) under their native names."""


def split_w13(v: mx.array, rows_per_leg: int, interleaved: bool = True):
    """Split fused gate/up rows (second-to-last axis) into (gate, up).

    The checkpoint's ``w13_weight`` is ROW-INTERLEAVED (row 2i = gate_i, row
    2i+1 = up_i): transformers loads it through ``Interleave(dim=1)`` and then
    ``chunk(2)``. A transformers-side ``gate_up_proj`` is already chunked
    (``interleaved=False``). Only the row axis moves, so the same split applies
    to packed affine weights and their scales/biases (groups run along the
    input axis), and to MXFP8 codes and their block scales.
    """
    if getattr(v, "ndim", 0) < 2 or v.shape[-2] != 2 * rows_per_leg:
        raise ValueError(f"inkling2 w13: expected second-to-last dim {2 * rows_per_leg}, "
                         f"got {getattr(v, 'shape', None)}")
    if interleaved:
        paired = v.reshape(*v.shape[:-2], rows_per_leg, 2, v.shape[-1])
        return mx.contiguous(paired[..., 0, :]), mx.contiguous(paired[..., 1, :])
    return mx.contiguous(v[..., :rows_per_leg, :]), mx.contiguous(v[..., rows_per_leg:, :])


# ─────────────────────────────────────────────────────────────────────────
# Top-level model
# ─────────────────────────────────────────────────────────────────────────

class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Inkling2TextModel(args)
        # `embed` and `unembed` are separate tensors in the checkpoint, never tied.
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        if args.mtp_config:
            self.mtp_drafter = Passthrough()
        if args.vision_config:
            from .vision import Inkling2VisionModel, VisionArgs
            self.vision_tower = Inkling2VisionModel(
                VisionArgs.from_dict(args.vision_config, text_hidden_size=args.hidden_size))

    # --- forward ----------------------------------------------------------
    def get_input_embeddings(self, inputs: mx.array, pixel_values: Optional[mx.array] = None,
                             image_grid_thw: Optional[Any] = None) -> mx.array:
        """Normed token embeddings with image features scattered over image tokens.

        Image features replace the placeholder rows AFTER embed_norm, in order
        (reference ``masked_scatter``).
        """
        h = self.model.embed(inputs)
        if pixel_values is None:
            return h
        feats = self.vision_tower(pixel_values, image_grid_thw).astype(h.dtype)
        mask = (inputs == self.args.image_token_id)
        n_tok = int(mask.sum().item())
        if n_tok != feats.shape[0]:
            raise ValueError(f"image features ({feats.shape[0]}) != image tokens ({n_tok})")
        B, T, H = h.shape
        flat_mask = mask.reshape(-1)
        order = mx.cumsum(flat_mask.astype(mx.int32)) - 1              # feature row per position
        gathered = feats[mx.maximum(order, 0)]
        out = mx.where(flat_mask[:, None], gathered, h.reshape(-1, H))
        return out.reshape(B, T, H)

    def __call__(self, inputs: Optional[mx.array], cache: Optional[Inkling2Cache] = None,
                 inputs_embeds: Optional[mx.array] = None,
                 pixel_values: Optional[mx.array] = None,
                 image_grid_thw: Optional[Any] = None) -> mx.array:
        if inputs_embeds is None and pixel_values is not None:
            inputs_embeds = self.get_input_embeddings(inputs, pixel_values, image_grid_thw)
        h = self.model(inputs, cache, inputs_embeds=inputs_embeds)
        return self.logits(h)

    def logits(self, h: mx.array) -> mx.array:
        logits = self.lm_head(h).astype(F32)
        if self.args.final_logit_softcapping:
            logits = softcap(logits, float(self.args.final_logit_softcapping))
        u = self.args.unpadded_vocab_size
        if u is not None and u < logits.shape[-1]:
            logits = logits[..., :u]
        return logits

    def make_cache(self, step: int = 256) -> Inkling2Cache:
        return Inkling2Cache(self.args, step=step)

    @property
    def layers(self):
        return self.model.layers

    # --- weight bridge ----------------------------------------------------
    map_key = staticmethod(map_key)
    split_w13 = staticmethod(split_w13)

    def sanitize(self, weights: dict) -> dict:
        """Map native checkpoint/bundle keys onto this module tree.

        Accepts the native names (``model.llm.*`` / ``model.visual.*``), already
        mapped tree names, and transformers names. Expert handling:
          * ``mlp.experts.w13_weight`` (row-interleaved) -> switch_mlp.gate_proj
            + switch_mlp.up_proj; ``w2_weight`` -> switch_mlp.down_proj.
          * MXFP8 source (uint8 codes + ``*_weight_scale`` uint8 e8m0) is
            dequantized to bf16 FIRST (``dequantize_mxfp8``), then split.
          * pre-split ``mlp.experts.{gate,up,down}_proj`` (e.g. a converter that
            quantized each leg separately) -> switch_mlp.*.
          * transformers ``gate_up_proj`` (chunked halves) is split by halves.
        Vision tensors are kept (multimodal stays in the bundle); they are
        dropped only if this model was built without a vision tower.
        """
        from .load import dequantize_mxfp8, dequantize_nvfp4

        inter = self.args.moe_intermediate_size
        has_vision = hasattr(self, "vision_tower")
        edt = getattr(self, "expert_dtype", mx.bfloat16)
        out: dict = {}
        aux_suffixes = ("_weight_scale", "_weight_amax", "_weight_outer_scale_denominator")
        aux = {k: v for k, v in weights.items() if k.endswith(aux_suffixes)}
        q_key, kv_key = (f"model.llm.middle_cycle_cross_pass_{n}" for n in ("queries", "kv_queries"))
        if (q_key in weights) != (kv_key in weights):
            raise ValueError("inkling2_loop: middle_cycle_cross_pass_queries and _kv_queries must be "
                             "sanitized together (they merge into message_input.query)")
        if q_key in weights:
            out["model.message_input.query"] = merge_message_queries(weights[q_key], weights[kv_key])

        for key, v in weights.items():
            if key.endswith(aux_suffixes) or key in (q_key, kv_key):
                continue
            if key.startswith("model.mtp") or ".mtp." in key or key.startswith("model.audio"):
                continue
            if is_vision_key(key):
                if has_vision:
                    out[map_key(key)] = v
                continue
            if is_drafter_key(key):
                # Native drafter (mtp_config: 3 layers, markov head, fuse_weight,
                # mask_embed): no runtime yet, but the tensors stay in the bundle.
                out[key if key.startswith("mtp_drafter.") else "mtp_drafter." + key] = v
                continue

            base, suf = split_suffix(key)
            for leaf, tgt in (("w13_weight", None), ("w2_weight", "down_proj"),
                              ("gate_up_proj", None), ("gate_proj", "gate_proj"),
                              ("up_proj", "up_proj"), ("down_proj", "down_proj")):
                if not base.endswith("mlp.experts." + leaf):
                    continue
                prefix = map_key(base[: -len("experts." + leaf)]) + "switch_mlp."
                s = suf or ".weight"
                if leaf in ("w13_weight", "w2_weight") and self.args.native_experts and (key + "_scale") in aux:
                    native = native_expert_tensors(v, aux[key + "_scale"], aux.get(key + "_amax"),
                                                   aux.get(key + "_outer_scale_denominator"),
                                                   inter if leaf == "w13_weight" else None)
                    for leg, (w, sc, gs) in zip(("gate_proj", "up_proj") if tgt is None else (tgt,), native):
                        out[prefix + leg + ".weight"] = w
                        out[prefix + leg + ".scales"] = sc
                        out[prefix + leg + ".global_scale"] = gs
                    break
                if leaf in ("w13_weight", "w2_weight") and (key + "_amax") in aux:
                    # NVFP4 (ModelOpt): packed e2m1 + e4m3 per-16 scales + per-expert amax / denominator
                    v = dequantize_nvfp4(v, aux[key + "_scale"], aux[key + "_amax"],
                                         aux[key + "_outer_scale_denominator"], dtype=edt)
                elif leaf in ("w13_weight", "w2_weight") and (key + "_scale") in aux:
                    # Inkling2 Small: transformers' e8m0fnu view (byte 255 = NaN). Inkling2 Mini:
                    # Inkling2LoopDequantizeExperts' 2**(byte-127) (byte 255 = inf).
                    v = dequantize_mxfp8(v, aux[key + "_scale"], dtype=edt,
                                         scale255="inf" if self.args.is_loop else "nan")
                elif leaf in ("w13_weight", "w2_weight") and v.dtype == mx.uint8 and suf == "":
                    raise ValueError(f"{key}: uint8 (fp8/fp4 codes) without its {key}_scale tensor")
                if tgt is None:
                    gate, up = split_w13(v, inter, interleaved=(leaf == "w13_weight"))
                    out[prefix + "gate_proj" + s] = gate
                    out[prefix + "up_proj" + s] = up
                else:
                    out[prefix + tgt + s] = v
                break
            else:
                n = map_key(base) + suf
                if suf == "" and n.endswith("sconv.weight_proj"):
                    n += ".weight"      # the checkpoint stores this Linear's weight bare
                # Static sconv: MLX (C, K, 1). Tolerate torch (C, 1, K).
                if (n.endswith(("_sconv.weight", "_convolution.weight"))
                        and getattr(v, "ndim", 0) == 3 and v.shape[-1] != 1):
                    v = v.transpose(0, 2, 1)
                out[n] = v
        return out
