"""Source-exact DSV4.1-Flash-1017 modules for calibration and evaluation (INTERNAL, 2026-10-24).

Reuses the MLX port `jang_tools.dsv41.model` (parity-checked against the release on the Studio) and changes only how
weights are stored:
  FP8 E4M3 + E8M0 per 32x32 block   -> MLX mxfp8 QuantizedLinear: the E4M3 bytes viewed as uint32 and the block scale
                                       repeated over the block's 32 rows (bit-exact, test_mxexact.py)
  routed experts I8 FP4 + E8M0 / 32 -> MLX mxfp4 gather_qmm (byte view, bit-exact)
  BF16 / F32 control tensors        -> as stored
A spec per module ("mxfp8" | "mxfp4" | "bf16" | int affine bits | dict jangt) replaces the port's affine bit map. Import
this module BEFORE constructing any jang_tools.dsv41.model class (it patches qlinear / SwitchProj / Attention.__call__).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import jang_tools.dsv41.model as M
from jang_tools.dsv41.st_io import Shards

PROJ_SRC = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


# ----------------------------------------------------------------------------------------------- module formats
def qlinear(in_dim, out_dim, spec):
    if spec == "mxfp8":
        return nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=32, bits=8, mode="mxfp8")
    if spec == "bf16":
        return M.DenseLinear(in_dim, out_dim)
    return nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=M.GROUP_SIZE, bits=int(spec))


class SwitchProj(nn.Module):
    """Stacked routed-expert projection: mxfp4 (source-exact) or affine; JANGT experts use dsv41t.jtswitch."""

    def __init__(self, n_experts, in_dim, out_dim, spec):
        super().__init__()
        self.spec = spec
        if spec == "mxfp4":
            self.mode, self.gs, self.bits = "mxfp4", 32, 4
            self.weight = mx.zeros((n_experts, out_dim, in_dim // 8), mx.uint32)
            self.scales = mx.zeros((n_experts, out_dim, in_dim // 32), mx.uint8)
        elif spec == "bf16":
            self.mode = "dense"
            self.weight = mx.zeros((n_experts, out_dim, in_dim), mx.bfloat16)
        else:
            self.mode, self.gs, self.bits = "affine", M.GROUP_SIZE, int(spec)
            self.weight = mx.zeros((n_experts, out_dim, in_dim * self.bits // 32), mx.uint32)
            self.scales = mx.zeros((n_experts, out_dim, in_dim // self.gs), mx.bfloat16)
            self.biases = mx.zeros((n_experts, out_dim, in_dim // self.gs), mx.bfloat16)

    def __call__(self, x, idx, sorted_indices):
        if self.mode == "dense":
            return mx.gather_mm(x, self.weight.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_indices)
        return mx.gather_qmm(x, self.weight, self.scales, getattr(self, "biases", None), rhs_indices=idx, transpose=True,
                             group_size=self.gs, bits=self.bits, mode=self.mode, sorted_indices=sorted_indices)


def _attention_call(self, x, segs):
    """jang_tools.dsv41.model.Attention.__call__ with a mode-aware grouped wo_a (mxfp8 has no biases)."""
    B, N, _ = x.shape
    pos = mx.concatenate([mx.arange(s.start, s.start + s.n) for s in segs]) if len(segs) > 1 \
        else mx.arange(segs[0].start, segs[0].start + segs[0].n)
    qr = self.q_norm(self.wq_a(x))
    q = self._rope(self.wq_b(qr).reshape(B, N, self.n_heads, self.head_dim), pos)
    kv = self._rope(self.kv_norm(self.wkv(x)), pos)
    outs = []
    for s in segs:
        sl = slice(s.lo, s.lo + s.n)
        outs.append(self._core(x[:, sl], qr[:, sl], q[:, sl], kv[:, sl], s.start, s.caches[self.layer_id], s.shared))
    o = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
    o = self._rope(o, pos, inverse=True).astype(mx.bfloat16)
    o = o.reshape(B * N, self.n_groups, 1, -1)
    wa = self.wo_a
    G, R = self.n_groups, self.o_lora_rank
    if isinstance(wa, nn.QuantizedLinear):
        bi = wa.biases.reshape(G, R, -1) if wa.mode == "affine" else None
        o = mx.quantized_matmul(o, wa.weight.reshape(G, R, -1), wa.scales.reshape(G, R, -1), bi, transpose=True,
                                group_size=wa.group_size, bits=wa.bits, mode=wa.mode)
    else:
        o = o @ wa.weight.reshape(G, R, -1).swapaxes(-1, -2)
    return self.wo_b(o.reshape(B, N, -1))


M.qlinear = qlinear
M.SwitchProj = SwitchProj
M.Attention.__call__ = _attention_call


def _select_candidate_blocks_compact(logits, compress_lens, topk_blocks, block_size):
    """select_candidate_blocks WITHOUT the final repeat: block-level keep [C, nb]. The per-row [S, T] bool matrix
    of the original cost ~8 GB over the calibration corpus (memguard kill 2026-10-24 19:09); expanded per chunk at use."""
    C, T = logits.shape
    pad = -T % block_size
    sc = mx.concatenate([logits, mx.full((C, pad), -mx.inf)], axis=-1) if pad else logits
    sc = mx.max(sc.reshape(C, -1, block_size), axis=-1)
    nb = sc.shape[-1]
    last = (compress_lens - 1) // block_size
    sc = mx.where(mx.arange(nb)[None] == last, mx.inf, sc)
    if topk_blocks >= nb:
        return sc > -mx.inf
    top = mx.argpartition(-sc, kth=topk_blocks - 1, axis=-1)[:, :topk_blocks]
    vals = mx.take_along_axis(sc, top, axis=-1)
    return mx.put_along_axis(mx.zeros((C, nb), dtype=mx.bool_), top, vals > -mx.inf, axis=-1)


def _indexer_call(self, x, qr, latent, g0, start_pos, rope, cache, shared):
    """jang_tools.dsv41.model.Indexer.__call__ with block-level candidates (same values)."""
    B, S, _ = x.shape
    r, end = self.ratio, start_pos + S
    if self.owns_k and latent is not None:
        k = self.k_norm(self.wk(latent))
        cache.index_k.append(rope(k, (g0 + mx.arange(latent.shape[1])) * r))
    if self.owns_k:
        shared.index_k = cache.index_k
    T = end // r
    q = self.wq_b(qr).reshape(B, S, self.n_heads, self.head_dim)
    q = rope(q, mx.arange(start_pos, end))[0].astype(mx.bfloat16)
    index_k = shared.index_k.view(T)[0].astype(mx.bfloat16)
    w = (self.weights_proj(x) * (self.head_dim ** -0.5 * self.n_heads ** -0.5))[0]
    k = min(self.topk, T)
    chunk = max(16, min(512, (1 << 26) // max(1, self.n_heads * T)))
    out_idx, out_cand = [], []
    for c in range(0, S, chunk):
        qi = q[c: c + chunk]
        sc = mx.maximum(qi @ index_k.T, 0)
        sc = mx.sum((sc * w[c: c + chunk, :, None]).astype(mx.float32), axis=1).astype(mx.bfloat16)
        sc = sc.astype(mx.float32)
        lens = ((start_pos + mx.arange(c, c + qi.shape[0]) + 1) // r)[:, None]
        sc = mx.where(mx.arange(T)[None] >= lens, -mx.inf, sc)
        if self.is_candidate_source:
            out_cand.append(_select_candidate_blocks_compact(sc, lens, self.cand_blocks, self.cand_size))
        elif self.uses_candidates:
            keep = mx.repeat(shared.candidates[c: c + chunk], self.cand_size, axis=-1)[:, :T]
            sc = mx.where(keep, sc, -mx.inf)
        idx = M.topk_indices(sc, k)
        out_idx.append(mx.where(idx < lens, idx, -1).astype(mx.int32))
    if self.is_candidate_source:
        shared.candidates = mx.concatenate(out_cand, axis=0)
    return mx.concatenate(out_idx, axis=0)[None]


M.Indexer.__call__ = _indexer_call


# ----------------------------------------------------------------------------------------------- source loading
class Source:
    """The release shards with exact repacks into the module formats above."""

    def __init__(self, root):
        self.sh = Shards(os.path.expanduser(str(root)))
        self.pool = ThreadPoolExecutor(16)

    def __contains__(self, n):
        return n in self.sh

    def plain(self, name):
        """BF16 / F32 tensor as stored."""
        m = self.sh.meta[name]
        assert m.dtype in ("BF16", "F32", "F16"), (name, m.dtype)
        return self.sh.to_mx(name)

    def mxfp8(self, base):
        """FP8 E4M3 [out,in] + E8M0 [out/32,in/32] -> (weight u32 [out,in/4], scales u8 [out,in/32])."""
        w, s = self.sh.raw(base + ".weight"), self.sh.raw(base + ".scale")
        assert self.sh.meta[base + ".weight"].dtype == "F8_E4M3" and self.sh.meta[base + ".scale"].dtype == "F8_E8M0", base
        bo, bi = -(-w.shape[0] // s.shape[0]), -(-w.shape[1] // s.shape[1])
        assert bi == 32 and w.shape[1] % 32 == 0, (base, w.shape, s.shape)
        s = np.repeat(s, bo, axis=0)[: w.shape[0]]
        return mx.array(np.ascontiguousarray(w).view(np.uint32)), mx.array(np.ascontiguousarray(s))

    def mxfp4_stack(self, prefix, mat, n_experts):
        """Experts e of `{prefix}.{e}.{mat}` stacked -> (weight u32 [E,out,in/8], scales u8 [E,out,in/32])."""
        names = [f"{prefix}.{e}.{mat}" for e in range(n_experts)]
        ws = list(self.pool.map(lambda n: self.sh.raw(n + ".weight"), names))
        ss = list(self.pool.map(lambda n: self.sh.raw(n + ".scale"), names))
        assert all(self.sh.meta[n + ".weight"].dtype == "I8" for n in names[:2])
        w = np.stack(ws); s = np.stack(ss); del ws, ss
        return mx.array(w.view(np.uint32)), mx.array(s)


def _assign(module, flat):
    module.load_weights(list(flat.items()), strict=True)
    mx.eval(module.parameters())


def block_specs(args, i, expert_spec="mxfp4", n_experts=None):
    from collections import defaultdict
    q = defaultdict(lambda: "mxfp8")
    for p in PROJ_SRC:
        q[f"layers.{i}.ffn.experts.{p}"] = expert_spec
    return q


def load_block(src: Source, args, layout, i, expert_spec="mxfp4", experts=None):
    """Block i with source-exact weights. `experts` may supply a prebuilt {proj: SwitchProj-compatible module}."""
    blk = M.Block(args, i, layout, block_specs(args, i, expert_spec))
    pfx = f"layers.{i}."
    from mlx.utils import tree_flatten
    want = dict(tree_flatten(blk.parameters()))
    flat = {}
    done_q = set()
    for k in want:
        if k.startswith("ffn.experts."):
            continue
        mod, _, leaf = k.rpartition(".")
        if leaf in ("weight", "scales") and (pfx + mod + ".weight") in src.sh.meta and \
                src.sh.meta[pfx + mod + ".weight"].dtype == "F8_E4M3":
            if mod not in done_q:
                w, s = src.mxfp8(pfx + mod)
                flat[mod + ".weight"], flat[mod + ".scales"] = w, s
                done_q.add(mod)
            continue
        flat[k] = src.plain(pfx + k)
    if expert_spec == "mxfp4":
        for p, mat in PROJ_SRC.items():
            w, s = src.mxfp4_stack(f"{pfx}ffn.experts", mat, args.n_routed_experts)
            flat[f"ffn.experts.{p}.weight"], flat[f"ffn.experts.{p}.scales"] = w, s
    elif experts is not None:
        blk.ffn.experts = experts
        want = dict(tree_flatten(blk.parameters()))
        flat.update({k: v for k, v in want.items() if k.startswith("ffn.experts.")})
    missing = set(want) - set(flat)
    extra = set(flat) - set(want)
    assert not missing and not extra, (i, sorted(missing)[:5], sorted(extra)[:5])
    for k, v in flat.items():
        # control tensors keep their stored dtype (BF16 norms like the release); packed tensors must match exactly
        assert tuple(v.shape) == tuple(want[k].shape), (k, v.shape, want[k].shape)
        assert v.dtype == want[k].dtype or want[k].dtype not in (mx.uint8, mx.uint32), (k, v.dtype, want[k].dtype)
    _assign(blk, flat)
    return blk


class Embed(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = w

    def __call__(self, ids):
        return self.weight[ids]


def load_embed(src: Source):
    return Embed(src.plain("embed.weight"))


def load_head(src: Source):
    """(final norm, head) at source BF16."""
    norm = M.RMSNorm(src.sh.meta["norm.weight"].shape[0], 1e-20)
    norm.weight = src.plain("norm.weight")
    head = M.DenseLinear(*src.sh.meta["head.weight"].shape[::-1])
    head.weight = src.plain("head.weight")
    mx.eval(norm.weight, head.weight)
    return norm, head


def load_vision(src: Source, cfg: dict):
    from jang_tools.dsv41.vision import ViT, Aligner, VisionArgs
    va = VisionArgs.from_config(cfg)
    vit, al = ViT(va), Aligner(va)
    vit.load_weights([(k[len("vision."):], src.plain(k)) for k in src.sh.keys() if k.startswith("vision.")], strict=True)
    al.load_weights([(k[len("aligner."):], src.plain(k)) for k in src.sh.keys() if k.startswith("aligner.")], strict=True)
    extras = {k: src.plain(k) for k in ("image_start", "image_end", "image_newline") if k in src}
    mx.eval(vit.parameters(), al.parameters(), list(extras.values()))
    return va, vit, al, extras


def check_exact(src: Source, blk, i):
    """Every quantized param of a loaded block dequantizes to exactly st_io's dequant of the source tensor."""
    from jang_tools.dsv41.st_io import dequant_fp8_block, dequant_fp4
    bad = []
    for mod in ("attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w1",
                "ffn.shared_experts.w2", "ffn.shared_experts.w3", "attn.indexer.wq_b", "engram.wkv"):
        n = f"layers.{i}.{mod}"
        if n + ".weight" not in src.sh.meta:
            continue
        m = blk
        for part in mod.split("."):
            m = getattr(m, part)
        a = mx.dequantize(m.weight, m.scales, group_size=32, bits=8, mode="mxfp8").astype(mx.float32)
        b = dequant_fp8_block(mx.array(src.sh.raw(n + ".weight")), mx.array(src.sh.raw(n + ".scale")), mx.float32)
        if float(mx.max(mx.abs(a - b))) != 0.0:
            bad.append(mod)
    for p, mat in PROJ_SRC.items():
        sp = getattr(blk.ffn.experts, p)
        if getattr(sp, "mode", None) != "mxfp4":
            continue
        for e in (0, 191, 383):
            n = f"layers.{i}.ffn.experts.{e}.{mat}"
            a = mx.dequantize(sp.weight[e], sp.scales[e], group_size=32, bits=4, mode="mxfp4").astype(mx.float32)
            b = dequant_fp4(mx.array(src.sh.raw(n + ".weight")), mx.array(src.sh.raw(n + ".scale")), mx.float32)
            if float(mx.max(mx.abs(a - b))) != 0.0:
                bad.append(f"{p}[{e}]")
    return bad
