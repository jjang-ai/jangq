"""MLX port of Aleph Alpha Kolibri 1 (``model_type: kolibri1``, 78B total / 3.46B active MoE).

Created by Jinho Jang (eric@jangq.ai) — 2026-10-05.
Reference: github.com/Aleph-Alpha/aleph-alpha-inference ``aleph_alpha_inference/kolibri1.py`` (vLLM plugin).

Architecture contract (every line below is a place a generic MoE loader goes wrong):
* 50 decoder layers, ``layer_types`` 4 sliding : 1 full. Sliding window = 513 tokens INCLUDING the current one
  (vLLM per-layer window 513 -> flash-attn (512, 0)); MLX ``window_size=513`` has the same meaning.
* RoPE (base 10000, neox / rotate_half = MLX ``traditional=False``) ONLY on sliding layers. Full-attention layers have
  NO positional encoding (RNoPE) — which is why the context extends past training length without scaling.
* GQA 48 q / 4 kv heads, head_dim 128, per-head q/k RMSNorm applied BEFORE RoPE.
* Sandwich norms: x + post_attn_norm(attn(input_layernorm(x))); then + post_ffn_norm(moe(post_attention_layernorm(h))).
* MoE on EVERY layer: 384 routed SwiGLU experts (inter 512), top-6, plus one UNGATED shared expert (inter 512).
  Router in fp32: select ``topk(logits + expert_bias)``, weight by ``sigmoid(logits)`` of the selected experts (bias
  NOT in the weight), ``norm_topk_prob = false`` (no renormalisation). vLLM's stock sigmoid routing selects on
  ``sigmoid(logits) + bias`` instead — different experts near ties.
* ``head_dtype: float32``: logits computed in fp32.
* Caches: sliding layers RotatingKVCache(513) -> ~513 x 4 kv heads x 128 x 2 (k,v) x 2 B = 1 MiB per layer regardless
  of context; only the 10 full layers grow (16 KiB per token for all ten). A 128k-token context costs ~2 GiB of KV.

Checkpoint names: ``mlp.gate.weight`` (router), ``moe.router.expert_bias`` (fp32 bias), ``mlp.experts.{e}.{gate,up,
down}_proj.weight`` (stacked to ``mlp.switch_mlp.*`` by ``sanitize``), ``mlp.shared_experts.{gate,up,down}_proj``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.switch_layers import SwitchGLU


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "kolibri1"
    hidden_size: int = 2560
    num_hidden_layers: int = 50
    num_attention_heads: int = 48
    num_key_value_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 128000
    rope_theta: float = 10000.0
    num_experts: int = 384
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = False
    sliding_window: int = 513
    layer_types: list = field(default_factory=list)
    tie_word_embeddings: bool = False
    head_dtype: str = "float32"
    rope_parameters: Optional[dict] = None
    max_position_embeddings: int = 262144
    jangtq: Optional[dict] = None
    quantization: Optional[dict] = None

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = ["full_attention" if (i + 1) % 5 == 0 else "sliding_attention" for i in range(self.num_hidden_layers)]
        if self.rope_parameters and "rope_theta" in self.rope_parameters:
            self.rope_theta = float(self.rope_parameters["rope_theta"])
        assert len(self.layer_types) == self.num_hidden_layers


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, full: bool):
        super().__init__()
        d, h, kv, hd = args.hidden_size, args.num_attention_heads, args.num_key_value_heads, args.head_dim
        self.n_heads, self.n_kv, self.full = h, kv, full
        self.scale = hd**-0.5
        self.q_proj = nn.Linear(d, h * hd, bias=False)
        self.k_proj = nn.Linear(d, kv * hd, bias=False)
        self.v_proj = nn.Linear(d, kv * hd, bias=False)
        self.o_proj = nn.Linear(h * hd, d, bias=False)
        self.q_norm = nn.RMSNorm(hd, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(hd, eps=args.rms_norm_eps)
        self.rope = None if full else nn.RoPE(hd, traditional=False, base=args.rope_theta)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, -1)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv, -1).transpose(0, 2, 1, 3)
        if self.rope is not None:
            off = cache.offset if cache is not None else 0
            q, k = self.rope(q, offset=off), self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        o = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, d, inter):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Router(nn.Module):
    """fp32 router: holds the gate weight and the selection bias (checkpoint ``mlp.gate.weight`` and
    ``moe.router.expert_bias``, remapped under ``mlp.gate`` by sanitize)."""

    def __init__(self, d, n):
        super().__init__()
        self.weight = mx.zeros((n, d))
        self.expert_bias = mx.zeros((n,))

    def __call__(self, x):
        return x.astype(mx.float32) @ self.weight.astype(mx.float32).T


def route(logits: mx.array, bias: mx.array, k: int, norm: bool):
    sel = logits + bias.astype(mx.float32)
    inds = mx.stop_gradient(mx.argpartition(-sel, kth=k - 1, axis=-1)[..., :k])
    w = mx.sigmoid(mx.take_along_axis(logits, inds, axis=-1))
    if norm:
        w = w / (w.sum(-1, keepdims=True) + 1e-20)
    return inds, w


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.k, self.norm = args.num_experts_per_tok, args.norm_topk_prob
        self.gate = Router(args.hidden_size, args.num_experts)
        self.switch_mlp = SwitchGLU(args.hidden_size, args.moe_intermediate_size, args.num_experts)
        self.shared_experts = MLP(args.hidden_size, args.shared_expert_intermediate_size)

    def __call__(self, x):
        inds, w = route(self.gate(x), self.gate.expert_bias, self.k, self.norm)
        if hasattr(self.switch_mlp, "routed"):       # JANGH TQSwitchGLU: weighted sum fused into the down kernel at decode
            y = self.switch_mlp.routed(x, inds, w.astype(x.dtype))
        else:
            y = self.switch_mlp(x, inds)
            y = (y * w[..., None].astype(y.dtype)).sum(axis=-2)
        return y + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, i: int):
        super().__init__()
        self.full = args.layer_types[i] == "full_attention"
        eps, d = args.rms_norm_eps, args.hidden_size
        self.self_attn = Attention(args, self.full)
        self.mlp = MoE(args)
        self.input_layernorm = nn.RMSNorm(d, eps=eps)
        self.post_attn_norm = nn.RMSNorm(d, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(d, eps=eps)
        self.post_ffn_norm = nn.RMSNorm(d, eps=eps)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.post_attn_norm(self.self_attn(self.input_layernorm(x), mask, cache))
        return h + self.post_ffn_norm(self.mlp(self.post_attention_layernorm(h)))


class Kolibri1Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.full_idx = next(i for i, t in enumerate(args.layer_types) if t == "full_attention")
        self.swa_idx = next(i for i, t in enumerate(args.layer_types) if t == "sliding_attention")

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        full_mask = create_attention_mask(h, cache[self.full_idx])
        swa_mask = create_attention_mask(h, cache[self.swa_idx], window_size=self.args.sliding_window)
        for layer, c in zip(self.layers, cache):
            h = layer(h, full_mask if layer.full else swa_mask, c)
        return self.norm(h)


def _install_jangh(model, args) -> int:
    """JANGH (jangtq v2) bundles: build the routed experts as TQSwitchGLU from the per-module entries BEFORE mlx-lm
    quantizes (the Naive-N0.5 pattern; the shared contract fails closed on any missing / inconsistent entry)."""
    jt = args.jangtq or {}
    if int(jt.get("version", 0)) != 2 or jt.get("codebook_family") != "odd-cubic":
        raise ValueError(f"JANGH: unsupported jangtq block {jt}")
    from vmlx_engine.jangh.install import install_jangh
    return install_jangh(model, {"jangtq": jt, "quantization": args.quantization})


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Kolibri1Model(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        if args.jangtq:
            self.jangh_modules = _install_jangh(self, args)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.model(inputs, cache, input_embeddings)
        if self.args.head_dtype == "float32" and not isinstance(self.lm_head, nn.QuantizedLinear):
            return h.astype(mx.float32) @ self.lm_head.weight.astype(mx.float32).T
        return self.lm_head(h).astype(mx.float32)

    def make_cache(self):
        return [KVCache() if l.full else RotatingKVCache(max_size=self.args.sliding_window) for l in self.model.layers]

    def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in weights.items():
            if ".moe.router.expert_bias" in k:
                out[k.replace(".moe.router.expert_bias", ".mlp.gate.expert_bias")] = v
            else:
                out[k] = v
        n = self.args.num_experts
        for l in range(self.args.num_hidden_layers):
            p = f"model.layers.{l}.mlp"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                keys = [f"{p}.experts.{e}.{proj}.weight" for e in range(n)]
                if keys[0] in out:
                    out[f"{p}.switch_mlp.{proj}.weight"] = mx.stack([out.pop(kk) for kk in keys])
        return out

    @property
    def layers(self):
        return self.model.layers

    @property
    def quant_predicate(self):
        def pred(path, module):
            return not path.endswith("mlp.gate")      # router stays full precision (fp32 routing contract)
        return pred
