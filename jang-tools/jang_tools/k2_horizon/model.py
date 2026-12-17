"""MLX port of K2-Horizon dense (``model_type: k2_horizon``, IFM/K2-Horizon-{0.9B,3.7B,7B,32B}).

Created by Jinho Jang (eric@jangq.ai) — 2026-10-05.

Llama-shaped decoder with ONE structural difference that a llama loader gets silently wrong:

* **Grouped RMSNorm.** ``input_layernorm``, ``post_attention_layernorm`` and the final ``norm`` split the hidden
  vector into ``layernorm_num_groups`` contiguous groups (4 on the 7B), normalise each group by its own RMS, then
  apply one full-width weight. A plain RMSNorm over all 4096 channels gives a different (wrong) answer that still
  produces fluent-looking text for a while. Implemented as reshape -> ``mx.fast.rms_norm(weight=None)`` -> reshape
  -> ``* weight`` so it stays one fused kernel per call.

Everything else matches the vendor code (``modeling_k2_horizon.py``):
GQA 32q/8kv x head_dim 128, no q/k norm, no attention gate (``attention_gate_func: null``), full-width rotary
(``rope_head_dim == head_dim``) with ``rotate_half`` convention (= MLX ``traditional=False``), theta 1e7, SwiGLU MLP,
untied ``lm_head``. Dense configs only: the MoVA / MoE variants (``num_experts > 0``) are rejected loudly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.switch_layers import SwitchGLU


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "k2_horizon"
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 250624
    layernorm_num_groups: int = 1
    rope_parameters: Optional[dict] = None
    rope_theta: float = 10_000_000.0
    rope_head_dim: Optional[int] = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    query_key_norm: bool = False
    attention_gate_func: Optional[str] = None
    num_experts: int = 0
    mova_num_experts: int = 0
    max_position_embeddings: int = 524288
    # "dense_jangh_down": gate/up ordinary (affine) Linear, down_proj a dense JANGH projection (vmlx_engine.jangh.dense).
    # "dense": mlp.{gate,up,down}_proj (bf16 / affine bundles). "switch1": the MLP stored as a ONE-expert routed
    # stack mlp.switch_mlp.* — how JANGH (jangtq2) bundles ship, so the routed JANGH kernels/loader apply unchanged.
    mlp_layout: str = "dense"
    jangtq: Optional[dict] = None
    quantization: Optional[dict] = None

    def __post_init__(self):
        if self.rope_parameters:
            if self.rope_parameters.get("rope_type", "default") != "default":
                raise ValueError(f"k2_horizon: unsupported rope_type {self.rope_parameters.get('rope_type')!r}")
            self.rope_theta = float(self.rope_parameters.get("rope_theta", self.rope_theta))
        if self.num_experts or self.mova_num_experts:
            raise ValueError("k2_horizon MoE/MoVA variants are not implemented in this dense example runtime")
        if self.query_key_norm or self.attention_gate_func is not None:
            raise ValueError("k2_horizon: q/k norm and attention gate are not used by the dense checkpoints")
        if self.rope_head_dim not in (None, self.head_dim):
            raise ValueError("k2_horizon: partial rotary (rope_head_dim != head_dim) not implemented")
        if self.hidden_size % self.layernorm_num_groups:
            raise ValueError("hidden_size must divide by layernorm_num_groups")


class GroupedRMSNorm(nn.Module):
    """RMSNorm applied independently to ``n_groups`` contiguous slices of the last axis (fp32 statistics, like the
    vendor code; mx.fast.rms_norm accumulates in fp32 internally)."""

    def __init__(self, dims: int, n_groups: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.n_groups = n_groups
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        if self.n_groups == 1:
            return mx.fast.rms_norm(x, self.weight, self.eps)
        shp = x.shape
        y = mx.fast.rms_norm(x.reshape(*shp[:-1], self.n_groups, shp[-1] // self.n_groups), None, self.eps)
        return y.reshape(shp) * self.weight


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        d, h, kv, hd = args.hidden_size, args.num_attention_heads, args.num_key_value_heads, args.head_dim
        self.n_heads, self.n_kv, self.head_dim = h, kv, hd
        self.scale = hd**-0.5
        self.q_proj = nn.Linear(d, h * hd, bias=args.attention_bias)
        self.k_proj = nn.Linear(d, kv * hd, bias=args.attention_bias)
        self.v_proj = nn.Linear(d, kv * hd, bias=args.attention_bias)
        self.o_proj = nn.Linear(h * hd, d, bias=args.attention_bias)
        self.rope = nn.RoPE(hd, traditional=False, base=args.rope_theta)

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv, -1).transpose(0, 2, 1, 3)
        off = cache.offset if cache is not None else 0
        q, k = self.rope(q, offset=off), self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        o = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class SwitchDenseMLP(nn.Module):
    """Dense SwiGLU MLP held as a one-expert routed stack (``switch_mlp``). With bf16/affine weights it is the
    plain MLP; once vMLX's JANGH installer swaps ``switch_mlp`` for TQSwitchGLU, the call goes through the JANGH
    gather kernels with every token routed to expert 0 (decode: fused gate/up qmv + weighted down qmv; prefill:
    NAX gather qmm — the sort over one expert is a no-op)."""

    def __init__(self, d: int, inter: int):
        super().__init__()
        self.switch_mlp = SwitchGLU(d, inter, 1)

    def __call__(self, x):
        idx = mx.zeros((*x.shape[:-1], 1), dtype=mx.uint32)
        sw = self.switch_mlp
        if hasattr(sw, "routed"):
            return sw.routed(x, idx, mx.ones(idx.shape, dtype=x.dtype))
        return sw(x, idx).squeeze(-2)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        g, eps = args.layernorm_num_groups, args.rms_norm_eps
        self.self_attn = Attention(args)
        if args.mlp_layout == "switch1":
            self.mlp = SwitchDenseMLP(args.hidden_size, args.intermediate_size)
        else:
            self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = GroupedRMSNorm(args.hidden_size, g, eps)
        self.post_attention_layernorm = GroupedRMSNorm(args.hidden_size, g, eps)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class K2HorizonModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args) for _ in range(args.num_hidden_layers)]
        self.norm = GroupedRMSNorm(args.hidden_size, args.layernorm_num_groups, args.rms_norm_eps)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


def _install_jangh(model, args) -> int:
    """JANGH (jangtq v2) bundles: build the routed experts as TQSwitchGLU from the per-module entries BEFORE mlx-lm
    quantizes (the Naive-N0.5 pattern; the shared contract fails closed on any missing / inconsistent entry)."""
    jt = args.jangtq or {}
    if int(jt.get("version", 0)) != 2 or jt.get("codebook_family") != "odd-cubic":
        raise ValueError(f"JANGH: unsupported jangtq block {jt}")
    from vmlx_engine.jangh.install import install_jangh
    return install_jangh(model, {"jangtq": jt, "quantization": args.quantization})


def _install_dense_down(model, args) -> int:
    """Mixed bundles: every layer's mlp.down_proj is a dense JANGH projection (one-expert banks); gate/up stay ordinary
    Linear for the affine quantizer. Fails closed unless every layer has exactly a down_proj jangtq2 entry."""
    from vmlx_engine.jangh.dense import TQLinear, dense_entries
    ents = dense_entries({"quantization": args.quantization})
    want = {f"model.layers.{i}.mlp.down_proj" for i in range(args.num_hidden_layers)}
    if not ents or not set(ents) <= want:
        raise ValueError(f"k2_horizon dense_jangh_down: jangtq2 entries must be a non-empty subset of the down_proj paths")
    n = 0
    for i, layer in enumerate(model.model.layers):        # layers without an entry keep an ordinary (affine) down_proj
        e = ents.get(f"model.layers.{i}.mlp.down_proj")
        if e is not None:
            layer.mlp.down_proj = TQLinear(args.intermediate_size, args.hidden_size, int(e["bits"]), e.get("rotation", "hadamard32"))
            n += 1
    return n


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = K2HorizonModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        if args.jangtq:
            if args.mlp_layout == "switch1":
                self.jangh_modules = _install_jangh(self, args)
            elif args.mlp_layout == "dense_jangh_down":
                self.jangh_modules = _install_dense_down(self, args)
            else:
                raise ValueError(f"k2_horizon JANGH bundle with unsupported mlp_layout {args.mlp_layout!r}")

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None):
        h = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(h)
        return self.lm_head(h)

    def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]:
        weights = {k: v for k, v in weights.items() if "rotary_emb.inv_freq" not in k}
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        if self.args.mlp_layout == "switch1":          # bf16 source loaded into the switch1 layout (tests)
            for k in [k for k in weights if ".mlp." in k and ".switch_mlp." not in k and k.endswith("_proj.weight")]:
                weights[k.replace(".mlp.", ".mlp.switch_mlp.")] = weights.pop(k)[None]
        return weights

    @property
    def layers(self):
        return self.model.layers
