#!/usr/bin/env python3
"""Learned-rounding (AdaRound-family) weight QAT for the DSV4-0731 W3Q3 plan.

Replaces min-max rounded affine codes with codes trained to minimize routed
per-expert output reconstruction error on captured activations. Output is
byte-compatible with ``mx.quantize`` storage (same packing, same f16
scales/biases): the runtime keeps stock MLX affine ``gather_qmm``.

MEMORY SAFETY (this script previously took the machine down by materializing
a full 256-expert unit of fp32 transients at once):
  - a hard MLX memory limit is set before any tensor work, so the worst case
    is a process OOM, never a system crash;
  - experts are optimized in independent chunks (the objective is exactly
    separable per expert), keeping peak resident work ~15 GB;
  - every init intermediate is evaluated and freed chunk-by-chunk.

Order of operations (matches the converter exactly): decode source FP4/FP8 ->
fp32 -> AWQ fold -> diagonal-imatrix fold -> min-max init -> learned rounding.
Activations are captured in the folded domain; w2 inputs are derived through
the learned-quantized folded w1/w3 and DSV4 limited SwiGLU (BRECQ sequencing).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/path/to/jang-tools")
sys.path.insert(0, "/path/to/tooling")

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import load_file as sf_load_np
from safetensors.numpy import save_file as sf_save_np

from convert_dsv4_jang import (  # capsule tooling copy (pool-quant patched)
    apply_awq_ffn_fold,
    apply_imatrix_down_fold,
    load_awq_ffn_scales,
    load_imatrix_down_scales,
)
from jang_tools.dsv4.weight_loader import ShardIndex

HIDDEN = 4096
INTER = 2048
N_EXPERTS = 256
TOP_K = 6
N_LAYERS = 43
HASH_LAYERS = 3
ROUTED_SCALING = 1.5
SWIGLU_LIMIT = 10.0

W1_LIFTS = {5, 14, 30, 34, 37, 42}
W3_LIFTS = set(range(24, 43))
PROJ_GS = {"w1": 64, "w2": 32, "w3": 64}
LO, HI = -0.1, 1.2


def unit_bits(layer: int, proj: str) -> int:
    if proj == "w1" and layer in W1_LIFTS:
        return 3
    if proj == "w3" and layer in W3_LIFTS:
        return 3
    return 2


def set_memory_guard(limit_gb: float, cache_gb: float) -> None:
    lim = int(limit_gb * (1 << 30))
    cache = int(cache_gb * (1 << 30))
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(lim)
    elif hasattr(getattr(mx, "metal", None), "set_memory_limit"):
        mx.metal.set_memory_limit(lim)
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(cache)
    elif hasattr(getattr(mx, "metal", None), "set_cache_limit"):
        mx.metal.set_cache_limit(cache)
    print(f"MLX memory guard: limit {limit_gb} GB, cache {cache_gb} GB", flush=True)


def active_gb() -> float:
    if hasattr(mx, "get_active_memory"):
        return mx.get_active_memory() / (1 << 30)
    if hasattr(getattr(mx, "metal", None), "get_active_memory"):
        return mx.metal.get_active_memory() / (1 << 30)
    return -1.0


def _clear_cache() -> None:
    fn = getattr(mx, "clear_cache", None)
    if fn is None:
        fn = getattr(getattr(mx, "metal", object()), "clear_cache", lambda: None)
    fn()


def rect(h: mx.array) -> mx.array:
    return mx.clip(mx.sigmoid(h) * (HI - LO) + LO, 0.0, 1.0)


# ---------------------------------------------------------------- packing


def pack_rows(q: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes (rows, cols) into MLX-affine uint32 words
    (continuous little-endian bitstream per row)."""
    rows, cols = q.shape
    total_bits = cols * bits
    assert total_bits % 32 == 0, (cols, bits)
    out_words = total_bits // 32
    packed = np.zeros((rows, out_words), dtype=np.uint32)
    chunk = 65536
    weights32 = (np.uint32(1) << np.arange(32, dtype=np.uint32))
    bit_idx = np.arange(bits, dtype=np.uint32)
    for r0 in range(0, rows, chunk):
        qq = q[r0 : r0 + chunk].astype(np.uint32)
        bits_arr = ((qq[:, :, None] >> bit_idx) & 1).astype(np.uint32)
        stream = bits_arr.reshape(qq.shape[0], total_bits)
        words = stream.reshape(qq.shape[0], out_words, 32) * weights32
        packed[r0 : r0 + chunk] = words.sum(axis=2, dtype=np.uint32)
    return packed


def extract_codes(qw: mx.array, s: mx.array, b: mx.array, gs: int, bits: int) -> np.ndarray:
    deq = mx.dequantize(qw, s, b, group_size=gs, bits=bits)
    s_exp = np.repeat(np.asarray(s, dtype=np.float32), gs, axis=-1)
    b_exp = np.repeat(np.asarray(b, dtype=np.float32), gs, axis=-1)
    d = np.asarray(deq, dtype=np.float32)
    s_safe = np.where(s_exp == 0.0, 1.0, s_exp)
    codes = np.rint((d - b_exp) / s_safe)
    return np.clip(codes, 0, (1 << bits) - 1).astype(np.uint32)


def extract_min_max_codes(w2d_f32: np.ndarray, gs: int, bits: int) -> np.ndarray:
    w = mx.array(w2d_f32)
    qw, s, b = mx.quantize(w, group_size=gs, bits=bits)
    return extract_codes(qw, s.astype(mx.float16).astype(mx.float32),
                         b.astype(mx.float16).astype(mx.float32), gs, bits)


def pack_self_test() -> None:
    rng = np.random.default_rng(7)
    for bits, gs in ((2, 64), (2, 32), (3, 64), (3, 32), (8, 64)):
        w = mx.array(rng.standard_normal((8, 512)).astype(np.float32))
        qw, s, b = mx.quantize(w, group_size=gs, bits=bits)
        codes = extract_codes(qw, s, b, gs, bits)
        mine = pack_rows(codes, bits)
        if not np.array_equal(mine.view(np.uint32), np.asarray(qw).view(np.uint32)):
            raise SystemExit(f"PACK SELF-TEST FAILED bits={bits} gs={gs}")
    print("PACK_SELF_TEST_OK", flush=True)


# ---------------------------------------------------------------- bundle IO


class BundleReader:
    def __init__(self, bundle: Path):
        self.bundle = bundle
        index = json.loads((bundle / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]
        self._handles: dict[str, object] = {}

    def read(self, key: str) -> np.ndarray:
        shard = self.weight_map[key]
        handle = self._handles.get(shard)
        if handle is None:
            if len(self._handles) > 4:
                self._handles.clear()
            handle = safe_open(str(self.bundle / shard), framework="np")
            self._handles[shard] = handle
        return handle.get_tensor(key)


# ---------------------------------------------------------------- routing


def compute_routing(layer: int, x1: np.ndarray, input_ids: np.ndarray,
                    reader: BundleReader):
    wg = reader.read(f"layers.{layer}.ffn.gate.weight").astype(np.float32)
    gates = x1.astype(np.float32) @ wg.T
    scores = np.sqrt(np.log1p(np.exp(gates)))
    if layer < HASH_LAYERS:
        tid2eid = reader.read(f"layers.{layer}.ffn.gate.tid2eid")
        inds = tid2eid[input_ids].astype(np.int32)[:, :TOP_K]
    else:
        bias = reader.read(f"layers.{layer}.ffn.gate.bias").astype(np.float32)
        sel = scores + bias[None, :]
        inds = np.argpartition(-sel, TOP_K - 1, axis=-1)[:, :TOP_K].astype(np.int32)
    weights = np.take_along_axis(scores, inds, axis=-1)
    weights = weights / np.maximum(weights.sum(axis=-1, keepdims=True), 1e-12)
    return inds, (weights * ROUTED_SCALING).astype(np.float32)


def gather_expert_samples(x1: np.ndarray, inds: np.ndarray, weights: np.ndarray,
                          k: int):
    n, dim = x1.shape
    xb = np.zeros((N_EXPERTS, k, dim), dtype=np.float16)
    wb = np.zeros((N_EXPERTS, k), dtype=np.float32)
    counts = np.zeros(N_EXPERTS, dtype=np.int64)
    flat_e = inds.reshape(-1)
    flat_w = weights.reshape(-1)
    flat_tok = np.repeat(np.arange(n), TOP_K)
    order = np.argsort(flat_e, kind="stable")
    flat_e, flat_w, flat_tok = flat_e[order], flat_w[order], flat_tok[order]
    starts = np.searchsorted(flat_e, np.arange(N_EXPERTS))
    ends = np.searchsorted(flat_e, np.arange(N_EXPERTS) + 1)
    for e in range(N_EXPERTS):
        we = flat_w[starts[e]:ends[e]]
        te = flat_tok[starts[e]:ends[e]]
        counts[e] = we.size
        if we.size == 0:
            continue
        top = np.argsort(-we)[:k]
        xb[e, : top.size] = x1[te[top]]
        wb[e, : top.size] = we[top]
    return xb, wb, counts


# ---------------------------------------------------------------- source IO


def load_experts_f32(idx: ShardIndex, layer: int, proj: str, e0: int, e1: int,
                     awq_scales, imatrix_scales) -> np.ndarray:
    mats = []
    for e in range(e0, e1):
        name = f"layers.{layer}.ffn.experts.{e}.{proj}.weight"
        t = idx.read_tensor(name, out_dtype=torch.float32)
        t, _ = apply_awq_ffn_fold(name, t, awq_scales)
        t, _ = apply_imatrix_down_fold(name, t, imatrix_scales)
        mats.append(t.numpy().astype(np.float32, copy=False))
    return np.stack(mats)


# ---------------------------------------------------------------- adaround


def adaround_chunk(w_f32: np.ndarray, xb: np.ndarray, wb: np.ndarray,
                   counts: np.ndarray, gs: int, bits: int, steps: int,
                   lr: float, lam: float, min_samples: int, label: str,
                   verbose: bool):
    """GPTQ-style error-compensated rounding for one expert chunk.

    Per expert: routing-weighted Hessian H = Σₖ wₖ x xᵀ (+ damping), then
    columns are quantized in order on the FIXED min-max f16 grid while each
    column's rounding error is propagated into the not-yet-quantized columns
    through the Cholesky factor of H⁻¹ (standard GPTQ; blocked updates).
    Scales/biases stay min-max f16 — codes-only QAT, byte-compatible storage.
    Runs in numpy/Accelerate (CPU): deterministic and memory-bounded.
    `steps`/`lr`/`lam` are unused. Returns
    (codes uint32 (ec*out, in), s16, b16, deq bf16, stats)."""
    ec, out_dim, in_dim = w_f32.shape
    qmax = (1 << bits) - 1
    rows = ec * out_dim
    t0 = time.time()

    # min-max grid, f16-cast exactly as stored (via mx.quantize for parity)
    _qw0, s0, b0 = mx.quantize(mx.array(w_f32.reshape(rows, in_dim)),
                               group_size=gs, bits=bits)
    s_np16 = np.asarray(s0.astype(mx.float16))
    b_np16 = np.asarray(b0.astype(mx.float16))
    del _qw0, s0, b0
    _clear_cache()

    s_exp = np.repeat(s_np16.astype(np.float32), gs, axis=-1).reshape(ec, out_dim, in_dim)
    b_exp = np.repeat(b_np16.astype(np.float32), gs, axis=-1).reshape(ec, out_dim, in_dim)
    s_safe = np.where(np.abs(s_exp) < 1e-12, 1.0, s_exp)
    w3d = w_f32  # (ec, out, in) f32

    base_codes = np.clip(np.rint((w3d - b_exp) / s_safe), 0, qmax).astype(np.float32)

    xf = xb.astype(np.float32)                      # (ec, K, in)
    wtok = wb / max(float(wb.sum()), 1e-9)          # (ec, K)
    xw = xf * wtok[:, :, None]

    def loss_pe(codes: np.ndarray) -> np.ndarray:
        e_mat = s_exp * codes + b_exp - w3d          # (ec, out, in)
        y = np.matmul(e_mat, np.transpose(xf, (0, 2, 1)))   # (ec, out, K)
        return np.sum(np.square(y) * wtok[:, None, :], axis=(1, 2)) / out_dim

    base_pe = loss_pe(base_codes)
    base_err = float(base_pe.sum())

    # routing-weighted Hessian + escalating damping, per expert (float64 for
    # the factorization: K < in makes H rank-deficient and f32 inv output is
    # often not numerically PD, which previously caused a SILENT RTN fallback)
    H = np.matmul(np.transpose(xf, (0, 2, 1)), xw).astype(np.float64)
    diag_idx = np.arange(in_dim)
    diag = H[:, diag_idx, diag_idx]
    H[:, diag_idx, diag_idx] = np.where(diag <= 0, 1.0, diag)
    mean_diag = np.maximum(diag.mean(axis=1), 1e-10)
    U = None
    for damp_frac in (0.01, 0.05, 0.2, 1.0):
        try:
            Hd = H.copy()
            Hd[:, diag_idx, diag_idx] += damp_frac * mean_diag[:, None]
            Hinv = np.linalg.inv(Hd)
            Hinv = 0.5 * (Hinv + np.transpose(Hinv, (0, 2, 1)))
            # Hinv = L Lᵀ -> U = Lᵀ satisfies Hinv = Uᵀ U (GPTQ factor)
            U = np.ascontiguousarray(np.transpose(
                np.linalg.cholesky(Hinv), (0, 2, 1)
            )).astype(np.float32)
            del Hinv, Hd
            if damp_frac != 0.01:
                print(f"    [{label}] WARN: damping escalated to {damp_frac}",
                      flush=True)
            break
        except np.linalg.LinAlgError:
            continue
    if U is None:
        print(f"    [{label}] WARN: Cholesky failed at all dampings — "
              "keeping RTN codes for this chunk", flush=True)
    del H, xw

    if U is not None:
        # GPTQ blocked sweep on the fixed grid
        wq_work = w3d.copy()
        codes = np.zeros_like(base_codes)
        blk = 128
        u_diag = U[:, diag_idx, diag_idx]
        u_diag = np.where(np.abs(u_diag) < 1e-10, 1.0, u_diag)
        for b0i in range(0, in_dim, blk):
            b1 = min(b0i + blk, in_dim)
            err_blk = np.zeros((ec, out_dim, b1 - b0i), dtype=np.float32)
            for i in range(b0i, b1):
                wcol = wq_work[:, :, i]
                q = np.clip(np.rint((wcol - b_exp[:, :, i]) / s_safe[:, :, i]),
                            0, qmax)
                codes[:, :, i] = q
                wq_col = s_exp[:, :, i] * q + b_exp[:, :, i]
                err = (wcol - wq_col) / u_diag[:, i][:, None]
                err_blk[:, :, i - b0i] = err
                if i + 1 < b1:
                    wq_work[:, :, i + 1 : b1] -= (
                        err[:, :, None] * U[:, i, i + 1 : b1][:, None, :]
                    )
            if b1 < in_dim:
                wq_work[:, :, b1:] -= np.matmul(err_blk, U[:, b0i:b1, b1:])
        del wq_work, err_blk, U
        gptq_pe = loss_pe(codes)
    else:
        codes = base_codes
        gptq_pe = base_pe

    # per-expert best-of guard: never ship worse than min-max; rare experts
    # (below min_samples routed rows) always keep min-max codes.
    skip = counts < min_samples
    use_base = (gptq_pe >= base_pe) | skip
    final_codes = np.where(use_base[:, None, None], base_codes, codes)
    final_pe = np.where(use_base, base_pe, gptq_pe)
    final_err = float(final_pe.sum())
    win_rate = float((~use_base).mean())
    flipped = float((final_codes != base_codes).mean())
    if verbose:
        print(
            f"    [{label}] gptq done: base {base_err:.5e} -> {final_err:.5e} "
            f"({0.0 if base_err == 0 else 1.0 - final_err / base_err:+.1%}) "
            f"win {win_rate:.0%} flipped {flipped:.2%}",
            flush=True,
        )

    deq_np = (s_exp * final_codes + b_exp).astype(np.float16)
    deq = mx.array(deq_np).astype(mx.bfloat16)
    mx.eval(deq)
    codes_np = final_codes.reshape(rows, in_dim).astype(np.uint32)
    s_np = s_np16
    b_np = b_np16
    del s_exp, b_exp, s_safe, base_codes, deq_np, xf
    _clear_cache()
    stats = {
        "base_recon": base_err,
        "qat_recon": final_err,
        "improvement": 0.0 if base_err == 0 else 1.0 - final_err / base_err,
        "win_rate": win_rate,
        "flipped_frac": flipped,
        "experts_skipped": int(skip.sum().item()),
        "seconds": round(time.time() - t0, 1),
    }
    return codes_np, s_np, b_np, deq, stats


def derive_x2_chunk(deq_w1: mx.array, deq_w3: mx.array, xb: np.ndarray) -> np.ndarray:
    x = mx.array(xb).astype(mx.bfloat16)
    g = mx.matmul(x, deq_w1.transpose(0, 2, 1))
    u = mx.matmul(x, deq_w3.transpose(0, 2, 1))
    g = mx.minimum(g, SWIGLU_LIMIT)
    u = mx.clip(u, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    out = (g * mx.sigmoid(g)) * u
    res = np.asarray(out.astype(mx.float16))
    del x, g, u, out
    _clear_cache()
    return res


def merge_stats(parts: list[dict]) -> dict:
    base = sum(p["base_recon"] for p in parts)
    qat = sum(p["qat_recon"] for p in parts)
    return {
        "base_recon": base,
        "qat_recon": qat,
        "improvement": 0.0 if base == 0 else 1.0 - qat / base,
        "win_rate": float(np.mean([p.get("win_rate", 0.0) for p in parts])),
        "flipped_frac": float(np.mean([p["flipped_frac"] for p in parts])),
        "experts_skipped": int(sum(p["experts_skipped"] for p in parts)),
        "seconds": round(sum(p["seconds"] for p in parts), 1),
    }


def emit_chunk(tensors: dict, layer: int, proj: str, e0: int,
               codes_flat: np.ndarray, s16: np.ndarray, b16: np.ndarray,
               out_dim: int, bits: int) -> None:
    ec = codes_flat.shape[0] // out_dim
    per = codes_flat.reshape(ec, out_dim, -1)
    s_r = s16.reshape(ec, out_dim, -1)
    b_r = b16.reshape(ec, out_dim, -1)
    for j in range(ec):
        base = f"layers.{layer}.ffn.experts.{e0 + j}.{proj}"
        tensors[f"{base}.weight"] = pack_rows(per[j], bits)
        tensors[f"{base}.scales"] = s_r[j].astype(np.float16)
        tensors[f"{base}.biases"] = b_r[j].astype(np.float16)


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--awq-stats", type=Path, required=True)
    ap.add_argument("--codes-out", type=Path, required=True)
    ap.add_argument("--layers", default="0-42")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--k", type=int, default=320)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--min-samples", type=int, default=24)
    ap.add_argument("--memory-limit-gb", type=float, default=45.0)
    ap.add_argument("--max-chunks", type=int, default=0,
                    help="smoke mode: stop after this many expert chunks")
    ap.add_argument("--no-w3-lifts", action="store_true",
                    help="keeper layout: w3 stays 2-bit in every layer")
    ap.add_argument("--assert-bundle-first", action="store_true")
    args = ap.parse_args()
    if args.no_w3_lifts:
        W3_LIFTS.clear()

    set_memory_guard(args.memory_limit_gb, 6.0)
    pack_self_test()

    parts = args.layers.split("-")
    layer_list = list(range(int(parts[0]), int(parts[-1]) + 1))

    idx = ShardIndex(args.source)
    reader = BundleReader(args.bundle)
    awq_scales = load_awq_ffn_scales(
        args.awq_stats, hidden_size=HIDDEN, num_layers=N_LAYERS,
        alpha=0.25, clip_min=0.5, clip_max=2.0,
    )
    imatrix_scales = load_imatrix_down_scales(
        args.awq_stats, intermediate_size=INTER, num_layers=N_LAYERS,
        alpha=0.25, clip_min=0.5, clip_max=2.0,
    )
    data = sf_load_np(str(args.samples))
    input_ids = data["input_ids"].astype(np.int64)
    args.codes_out.mkdir(parents=True, exist_ok=True)
    report_path = args.codes_out / "qat-report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    did_assert = False

    for layer in layer_list:
        out_file = args.codes_out / f"layers.{layer}.safetensors"
        if out_file.exists():
            print(f"layer {layer}: codes exist, skipping", flush=True)
            continue
        t_layer = time.time()
        x1 = data[f"layers.{layer}.x1"].astype(np.float32)
        inds, weights = compute_routing(layer, x1, input_ids, reader)
        xb, wb, counts = gather_expert_samples(x1, inds, weights, args.k)
        del x1, inds, weights
        print(
            f"layer {layer}: routed sample counts "
            f"min/med/max {counts.min()}/{int(np.median(counts))}/{counts.max()}"
            f"  active {active_gb():.1f} GB",
            flush=True,
        )
        tensors: dict[str, np.ndarray] = {}
        proj_parts: dict[str, list[dict]] = {"w1": [], "w2": [], "w3": []}
        for e0 in range(0, N_EXPERTS, args.chunk):
            e1 = min(e0 + args.chunk, N_EXPERTS)
            deqs: dict[str, mx.array] = {}
            for proj in ("w1", "w3"):
                gs, bits = PROJ_GS[proj], unit_bits(layer, proj)
                w_f32 = load_experts_f32(idx, layer, proj, e0, e1,
                                         awq_scales, imatrix_scales)
                if args.assert_bundle_first and not did_assert and proj == "w1":
                    key = f"layers.{layer}.ffn.experts.{e0}.{proj}.weight"
                    ref = reader.read(key)
                    mine = pack_rows(extract_min_max_codes(w_f32[0], gs, bits), bits)
                    if not np.array_equal(mine.view(np.uint32), ref.view(np.uint32)):
                        raise SystemExit(
                            f"BUNDLE PIPELINE ASSERT FAILED at {key}: min-max "
                            "codes do not reproduce the built bundle"
                        )
                    print("BUNDLE_PIPELINE_ASSERT_OK", flush=True)
                    did_assert = True
                codes, s_np, b_np, deq, stats = adaround_chunk(
                    w_f32, xb[e0:e1], wb[e0:e1], counts[e0:e1], gs, bits,
                    args.steps, args.lr, args.lam, args.min_samples,
                    f"L{layer}.{proj}[{e0}:{e1}] q{bits}g{gs}",
                    verbose=(e0 == 0),
                )
                emit_chunk(tensors, layer, proj, e0, codes, s_np, b_np,
                           w_f32.shape[1], bits)
                proj_parts[proj].append(stats)
                deqs[proj] = deq
                del w_f32, codes
            x2c = derive_x2_chunk(deqs["w1"], deqs["w3"], xb[e0:e1])
            del deqs
            _clear_cache()
            gs, bits = PROJ_GS["w2"], unit_bits(layer, "w2")
            w_f32 = load_experts_f32(idx, layer, "w2", e0, e1,
                                     awq_scales, imatrix_scales)
            codes, s_np, b_np, deq, stats = adaround_chunk(
                w_f32, x2c, wb[e0:e1], counts[e0:e1], gs, bits,
                args.steps, args.lr, args.lam, args.min_samples,
                f"L{layer}.w2[{e0}:{e1}] q{bits}g{gs}",
                verbose=(e0 == 0),
            )
            emit_chunk(tensors, layer, "w2", e0, codes, s_np, b_np,
                       w_f32.shape[1], bits)
            proj_parts["w2"].append(stats)
            del w_f32, codes, deq, x2c
            _clear_cache()
            chunk_line = "  ".join(
                f"{p} {proj_parts[p][-1]['improvement']:+.1%}/win{proj_parts[p][-1]['win_rate']:.0%}"
                for p in ("w1", "w2", "w3")
            )
            print(f"  layer {layer} experts {e0}-{e1} done  {chunk_line}  "
                  f"active {active_gb():.1f} GB", flush=True)
            if args.max_chunks and (e0 // args.chunk) + 1 >= args.max_chunks:
                print("MAX_CHUNKS_REACHED, exiting early (smoke mode)", flush=True)
                return 0
        layer_stats = {p: merge_stats(v) for p, v in proj_parts.items()}
        sf_save_np(tensors, str(out_file))
        del tensors
        report[str(layer)] = {
            "stats": layer_stats,
            "sample_counts": {
                "min": int(counts.min()),
                "median": int(np.median(counts)),
                "max": int(counts.max()),
            },
            "seconds": round(time.time() - t_layer, 1),
        }
        report_path.write_text(json.dumps(report, indent=1) + "\n")
        print(
            f"layer {layer} DONE in {report[str(layer)]['seconds']}s  "
            f"w1 {layer_stats['w1']['improvement']:.1%}  "
            f"w2 {layer_stats['w2']['improvement']:.1%}  "
            f"w3 {layer_stats['w3']['improvement']:.1%}",
            flush=True,
        )
    print("ALL_REQUESTED_LAYERS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
