"""Inkling2 vision tower (``Inkling2VisionModel``) in MLX.

Input contract is the reference's, i.e. what ``Inkling2ImageProcessor`` emits:
  * ``pixel_values`` [num_image_tokens, merge*patch, merge*patch, 3] in [-1, 1],
    one crop per LANGUAGE-MODEL image token, raster order within each image;
  * ``image_grid_thw`` [num_images, 3] counted in LM tokens.

Structure: per-patch linear embed (no bias) + learned 32x32 position table
bilinearly resampled to each image's patch grid (half-pixel centres, border
clamp) -> one class token in front of each image -> pre-LN -> ViT layers
(LN -> MHA with axial 2D RoPE on interleaved channel pairs, block-diagonal per
image, bidirectional -> layer scale; LN -> GELU MLP -> layer scale) -> drop
class tokens -> concat each 2x2 merge block -> MLP projector (GELU) to the LM
hidden size. Image preprocessing (resize/pad/normalize) is NOT implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

F32 = mx.float32


@dataclass
class VisionArgs:
    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 20
    spatial_merge_size: int = 2
    posemb_grid_size: int = 32
    projection_hidden_dim: int = 4096
    projector_bias: bool = False
    text_hidden_size: int = 4608
    layer_norm_eps: float = 1e-5
    mlp_ratio: float = 4.0
    intermediate_size: Optional[int] = None
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.intermediate_size is None:
            self.intermediate_size = int(self.hidden_size * self.mlp_ratio)

    @classmethod
    def from_dict(cls, cfg: dict, text_hidden_size: Optional[int] = None) -> "VisionArgs":
        c = dict(cfg)
        for src, dst in (("native_patch_size", "patch_size"),
                         ("adapter_merge_size", "spatial_merge_size")):
            if src in c and dst not in c:
                c[dst] = c[src]
        rp = c.get("rope_parameters") or {}
        if "rope_theta" in rp:
            c["rope_theta"] = rp["rope_theta"]
        if text_hidden_size is not None and "text_hidden_size" not in c:
            c["text_hidden_size"] = text_hidden_size
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in c.items() if k in known})


# ── host-side index precompute (ports of transformers.vision_utils) ─────────

def _axis_taps(index: np.ndarray, size: np.ndarray, side: int):
    """Bilinear, align_corners=False, border padding (``_interpolation_axis_taps_weights``)."""
    index = index.astype(np.float32)
    src = (index + 0.5) * side / size.astype(np.float32) - 0.5
    floor = np.floor(src)
    offsets = np.arange(0, 2)
    raw = floor.astype(np.int64)[:, None] + offsets
    taps = np.clip(raw, 0, side - 1)
    dist = np.abs(src[:, None] - floor[:, None] - offsets)
    w = np.clip(1 - dist, 0, None)
    return taps, w.astype(np.float32)


def interpolation_indices_and_weights(grid_thw: np.ndarray, side: int, merge: int):
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = np.repeat(grid_thw[:, 1], counts)
    widths = np.repeat(grid_thw[:, 2], counts)
    starts = np.repeat(np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    within = (np.arange(counts.sum()) - starts) % (heights * widths)
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col
    ht, hw = _axis_taps(row, heights, side)
    wt, ww = _axis_taps(col, widths, side)
    n = ht.shape[1]
    idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, n * n)
    wts = (hw[:, :, None] * ww[:, None, :]).reshape(-1, n * n)
    return idx, wts


def vision_position_ids(grid_thw: np.ndarray, merge: int) -> np.ndarray:
    out = []
    for t, h, w in grid_thw.tolist():
        hp, wp = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        shp = (h // merge, merge, w // merge, merge)
        hp = hp.reshape(shp).transpose(0, 2, 1, 3).reshape(-1)
        wp = wp.reshape(shp).transpose(0, 2, 1, 3).reshape(-1)
        out.append(np.tile(np.stack([hp, wp], -1), (t, 1)))
    return np.concatenate(out, 0)


# ── modules ─────────────────────────────────────────────────────────────────

def _rotate_pairwise(x: mx.array) -> mx.array:
    x = x.reshape(*x.shape[:-1], -1, 2)
    return mx.stack([-x[..., 1], x[..., 0]], axis=-1).reshape(*x.shape[:-2], -1)


class VisionAttention(nn.Module):
    def __init__(self, a: VisionArgs):
        super().__init__()
        self.num_heads = a.num_attention_heads
        self.head_dim = a.hidden_size // a.num_attention_heads
        self.scale = self.head_dim ** -0.5
        d = a.hidden_size
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=True)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=True)

    def __call__(self, x: mx.array, cu_seqlens: list, cos: mx.array, sin: mx.array) -> mx.array:
        N = x.shape[0]
        nh, hd = self.num_heads, self.head_dim
        q = self.q_proj(x).reshape(N, nh, hd)
        k = self.k_proj(x).reshape(N, nh, hd)
        v = self.v_proj(x).reshape(N, nh, hd)
        c, s = cos[:, None, :], sin[:, None, :]
        qf, kf = q.astype(F32), k.astype(F32)
        q = (qf * c + _rotate_pairwise(qf) * s).astype(q.dtype)
        k = (kf * c + _rotate_pairwise(kf) * s).astype(k.dtype)
        outs = []
        for lo, hi in zip(cu_seqlens[:-1], cu_seqlens[1:]):
            qi = q[lo:hi].transpose(1, 0, 2)[None]
            ki = k[lo:hi].transpose(1, 0, 2)[None]
            vi = v[lo:hi].transpose(1, 0, 2)[None]
            o = mx.fast.scaled_dot_product_attention(qi, ki, vi, scale=self.scale)
            outs.append(o[0].transpose(1, 0, 2))
        o = mx.concatenate(outs, axis=0).reshape(N, nh * hd)
        return self.out_proj(o)


class VisionMLP(nn.Module):
    def __init__(self, a: VisionArgs):
        super().__init__()
        self.fc1 = nn.Linear(a.hidden_size, a.intermediate_size, bias=True)
        self.fc2 = nn.Linear(a.intermediate_size, a.hidden_size, bias=True)

    def __call__(self, x):
        return self.fc2(nn.gelu(self.fc1(x)))       # exact (erf) GELU, ACT2FN["gelu"]


class VisionEncoderLayer(nn.Module):
    def __init__(self, a: VisionArgs):
        super().__init__()
        self.self_attn = VisionAttention(a)
        self.mlp = VisionMLP(a)
        self.layernorm_before = nn.LayerNorm(a.hidden_size, eps=a.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(a.hidden_size, eps=a.layer_norm_eps)
        self.lambda_1 = mx.ones((a.hidden_size,)) * 0.1
        self.lambda_2 = mx.ones((a.hidden_size,)) * 0.1

    def __call__(self, x, cu_seqlens, cos, sin):
        x = x + self.lambda_1 * self.self_attn(self.layernorm_before(x), cu_seqlens, cos, sin)
        return x + self.lambda_2 * self.mlp(self.layernorm_after(x))


class VisionEmbeddings(nn.Module):
    def __init__(self, a: VisionArgs):
        super().__init__()
        self.patch_size = a.patch_size
        self.merge = a.spatial_merge_size
        self.patch_embedding = nn.Linear(a.num_channels * a.patch_size ** 2, a.hidden_size, bias=False)
        self.position_embedding = nn.Embedding(a.posemb_grid_size ** 2, a.hidden_size)
        self.class_embedding = mx.zeros((a.hidden_size,))
        self.cls_position_embedding = mx.zeros((a.hidden_size,))


class VisionMerger(nn.Module):
    def __init__(self, a: VisionArgs):
        super().__init__()
        self.linear_1 = nn.Linear(a.spatial_merge_size ** 2 * a.hidden_size,
                                  a.projection_hidden_dim, bias=a.projector_bias)
        self.linear_2 = nn.Linear(a.projection_hidden_dim, a.text_hidden_size, bias=a.projector_bias)

    def __call__(self, x):
        return self.linear_2(nn.gelu(self.linear_1(x)))


class Inkling2VisionModel(nn.Module):
    def __init__(self, a: VisionArgs):
        super().__init__()
        self.args = a
        self.embeddings = VisionEmbeddings(a)
        self.pre_layernorm = nn.LayerNorm(a.hidden_size, eps=a.layer_norm_eps)
        self.layers = [VisionEncoderLayer(a) for _ in range(a.num_hidden_layers)]
        self.merger = VisionMerger(a)
        hd = a.hidden_size // a.num_attention_heads
        spatial = hd // 2
        self._inv_freq = 1.0 / (a.rope_theta ** (np.arange(0, spatial, 2, dtype=np.float32) / spatial))

    def __call__(self, pixel_values: mx.array, image_grid_thw: Any,
                 return_hidden: bool = False):
        a = self.args
        m, p = a.spatial_merge_size, a.patch_size
        grid = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
        patch_grid = grid * np.array([1, m, m])
        per_image = patch_grid.prod(-1)
        n_img = grid.shape[0]

        dtype = self.embeddings.patch_embedding.weight.dtype
        x = pixel_values.astype(dtype)
        C = x.shape[-1]
        patches = x.reshape(-1, m, p, m, p, C).transpose(0, 1, 3, 2, 4, 5).reshape(-1, p * p * C)
        pe = self.embeddings.patch_embedding(patches)                     # [P, D]

        idx, wts = interpolation_indices_and_weights(patch_grid, a.posemb_grid_size, m)
        pos = (self.embeddings.position_embedding.weight[mx.array(idx)]
               * mx.array(wts)[:, :, None]).sum(1)
        pe = pe + pos.astype(pe.dtype)

        cls = (self.embeddings.class_embedding + self.embeddings.cls_position_embedding).astype(pe.dtype)
        pieces, lo = [], 0
        for n in per_image.tolist():
            pieces += [cls[None], pe[lo:lo + n]]
            lo += n
        h = mx.concatenate(pieces, axis=0)
        h = self.pre_layernorm(h)

        cu = np.concatenate([[0], np.cumsum(per_image + 1)]).tolist()
        patch_index = np.arange(int(per_image.sum())) + np.repeat(np.arange(1, n_img + 1), per_image)
        pos_ids = np.zeros((h.shape[0], 2), np.int64)
        pos_ids[patch_index] = vision_position_ids(patch_grid, m) + 1      # cls at (0, 0)
        freqs = pos_ids[..., None].astype(np.float32) * self._inv_freq       # [N, 2, hd/4]
        freqs = np.concatenate([freqs[:, 1], freqs[:, 0]], -1).repeat(2, axis=-1)   # w then h
        cos, sin = mx.array(np.cos(freqs)), mx.array(np.sin(freqs))

        for layer in self.layers:
            h = layer(h, cu, cos, sin)
        patch_states = h[mx.array(patch_index)]
        feats = self.merger(patch_states.reshape(-1, m * m * h.shape[-1]))
        return (feats, h) if return_hidden else feats
