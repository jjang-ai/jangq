"""Simulated INT8-NAX prefill oracle & dual ID/OOD fidelity evaluation harness.

Mirrors the exact runtime INT8xINT8->INT32 prefill arithmetic so quantization pipelines
can verify INT8 prefill fidelity *before* bundle assembly and runtime smoke tests:
  - Affine INT8-NAX: row-normalized int8 weight decode (``rmax = max_g max(|b|, |b+maxQ*s|)``)
    + per-row symmetric int8 activation quantization with 4-outlier gate
    (``qmax > 10 * mean_rest``) + exact outlier epilogue.
  - JANGH INT8-NAX: H32-rotated symmetric int8 activations + odd-symmetric int8 codebook.
  - JANGT INT8-NAX: H128(x * su) symmetric int8 activations + fixed-scale Q=55.0 int8 trellis
    decode + FP16 outlier epilogue.

Also computes dual In-Distribution + Out-of-Distribution (OOD canary) fidelity metrics:
Forward KL, Reverse KL, Dynamic KL, Top-1 agreement, Behavioral Flip Rate (1 - Top-1),
ΔNLL, and activation outlier-gate trigger statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .mismatch_gptq import affine_dequant_torch, h32_torch, odd_cubic_codebook
from .scale_recovery import dynamic_kl_loss


@torch.no_grad()
def quantize_rows_int8_kl_gated(
    x: torch.Tensor,
    *,
    outlier_guard: bool = True,
    max_outliers: int = 4,
    threshold_ratio: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], dict[str, float]]:
    """Bit-faithful simulator of the 256-thread 4-outlier KL-gated per-row INT8 quantizer."""
    x2 = x.reshape(-1, x.shape[-1]).float()
    M, K = x2.shape
    device = x2.device

    if not outlier_guard or max_outliers <= 0:
        rmax = x2.abs().amax(dim=-1).clamp_min(1e-8)
        inv_sc = 127.0 / rmax
        xq = torch.clamp(torch.round(x2 * inv_sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        return xq, rmax / 127.0, None, None, {"rows_with_outliers_pct": 0.0, "mean_outliers_per_row": 0.0}

    out_col = torch.full((M, max_outliers), -1, dtype=torch.long, device=device)
    out_val = torch.zeros((M, max_outliers), dtype=torch.float32, device=device)
    work = x2.clone()
    abs_work = work.abs()
    rem_sum = abs_work.sum(dim=-1)
    n_found = torch.zeros((M,), dtype=torch.int32, device=device)

    for slot in range(max_outliers):
        if K <= slot + 2:
            break
        qmax, idx = abs_work.max(dim=-1)
        mean_rest = (rem_sum - qmax).clamp_min(0.0) / float(K - (slot + 1))
        trig = (qmax > 0.0) & (qmax > threshold_ratio * mean_rest)
        if not torch.any(trig):
            break
        rows = torch.nonzero(trig, as_tuple=False).squeeze(-1)
        cols = idx[rows]
        out_col[rows, slot] = cols
        out_val[rows, slot] = x2[rows, cols]
        rem_sum[rows] = (rem_sum[rows] - qmax[rows]).clamp_min(0.0)
        work[rows, cols] = 0.0
        abs_work[rows, cols] = 0.0
        n_found[rows] += 1

    safe_max = abs_work.amax(dim=-1).clamp_min(1e-8)
    inv_sc = 127.0 / safe_max
    xq = torch.clamp(torch.round(work * inv_sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    xscale = safe_max / 127.0

    stats = {
        "rows_with_outliers_pct": float((n_found > 0).float().mean().item() * 100.0),
        "mean_outliers_per_row": float(n_found.float().mean().item()),
        "rows_hitting_cap_pct": float((n_found >= max_outliers).float().mean().item() * 100.0),
    }
    return xq, xscale, out_col, out_val, stats


@torch.no_grad()
def simulate_affine_int8_nax_linear(
    x: torch.Tensor,
    packed_u32: np.ndarray | torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    *,
    bits: int,
    group_size: int = 64,
    outlier_guard: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Simulate two-stage cooperative row-normalized INT8 NAX matmul for affine weights."""
    lead = x.shape[:-1]
    K = x.shape[-1]
    x2 = x.reshape(-1, K).float()
    dev = x2.device

    # Stage 1: Exact row_max scan from (scales, biases) & row-normalized int8 weight decode.
    sc = scales.to(device=dev, dtype=torch.float32)
    bi = biases.to(device=dev, dtype=torch.float32)
    max_q = float((1 << bits) - 1)
    grp_peak = torch.maximum(bi.abs(), (bi + max_q * sc).abs())
    row_max = grp_peak.amax(dim=-1).clamp_min(1e-8)  # [N]
    w_row_sc = row_max / 127.0
    inv_rmax = 127.0 / row_max

    w_dq = affine_dequant_torch(packed_u32, sc, bi, bits=bits, group_size=group_size, device=dev)
    w_i8 = torch.clamp(torch.round(w_dq * inv_rmax.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)

    # Stage 2: KL-gated int8 activation quant + exact INT32 GEMM + 4-outlier epilogue.
    xq, xscale, out_col, out_val, q_stats = quantize_rows_int8_kl_gated(
        x2, outlier_guard=outlier_guard
    )
    acc_i32 = xq.to(torch.float32) @ w_i8.to(torch.float32).T  # exact in fp32 for small/med K; uses int8 operands
    acc = acc_i32 * xscale.unsqueeze(-1)

    if outlier_guard and out_col is not None and out_val is not None:
        w_i8_f = w_i8.float()
        for slot in range(out_col.shape[1]):
            oc = out_col[:, slot]
            valid = oc >= 0
            if not torch.any(valid):
                continue
            rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            cols = oc[rows]
            # Matches two-stage coop epilogue: fma(out_val, float(wi8[gc, oc]), acc) * w_row_sc
            acc[rows] += out_val[rows, slot].unsqueeze(-1) * w_i8_f[:, cols].T

    y = acc * w_row_sc.unsqueeze(0)

    # Row crest factor diagnostic on dequantized weight
    w_rms = torch.sqrt((w_dq * w_dq).mean(dim=-1)).clamp_min(1e-12)
    crest = row_max / w_rms
    q_stats["weight_crest_p50"] = float(torch.median(crest).item())
    q_stats["weight_crest_p95"] = float(torch.quantile(crest, 0.95).item())
    q_stats["weight_crest_max"] = float(crest.max().item())
    return y.reshape(*lead, w_dq.shape[0]), q_stats


@torch.no_grad()
def simulate_jangh_int8_nax_linear(
    x: torch.Tensor,
    codes_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    *,
    bits: int = 2,
) -> torch.Tensor:
    """Simulate H32-rotated INT8 NAX prefill matmul for JANGH odd-cubic weights."""
    lead = x.shape[:-1]
    K = x.shape[-1]
    x_rot = h32_torch(x.reshape(-1, K).float())
    xq, xscale, _, _, _ = quantize_rows_int8_kl_gated(x_rot, outlier_guard=False)

    cb = torch.from_numpy(odd_cubic_codebook(bits)).to(device=x.device, dtype=torch.float32)
    cb_max = float(cb.abs().max().item())
    cb_i8 = torch.clamp(torch.round(cb * (127.0 / cb_max)), -127.0, 127.0).to(torch.int8)
    cb_sc = cb_max / 127.0

    w_i8 = cb_i8[codes_u8.long().to(x.device)]
    w_row_sc = scales_f16.to(device=x.device, dtype=torch.float16).float().reshape(-1) * cb_sc
    acc = xq.float() @ w_i8.float().T
    y = acc * (xscale.unsqueeze(-1) * w_row_sc.unsqueeze(0))
    return y.reshape(*lead, w_i8.shape[0])


@torch.no_grad()
def simulate_jangt_int8_nax_linear(
    x: torch.Tensor,
    unit_values_rot: torch.Tensor,
    row_scales: torch.Tensor,
    signs: torch.Tensor,
    *,
    hadamard_block: int = 128,
    weight_quant_scale: float = 55.0,
    out_cols: Optional[torch.Tensor] = None,
    out_w: Optional[torch.Tensor] = None,
    col_scales: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Simulate H128-rotated fixed-scale INT8 NAX prefill matmul for JANGT trellis weights."""
    lead = x.shape[:-1]
    K = x.shape[-1]
    x2 = x.reshape(-1, K).float()
    dev = x2.device

    s_eff = signs.to(device=dev, dtype=torch.float32).clone()
    if col_scales is not None:
        s_eff = s_eff * col_scales.to(device=dev, dtype=torch.float32)
    if out_cols is not None and out_cols.numel() > 0:
        s_eff[out_cols.long()] = 0.0

    H = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
    while H.shape[0] < hadamard_block:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / (hadamard_block ** 0.5)

    x_rot = ((x2 * s_eff.unsqueeze(0)).reshape(-1, K // hadamard_block, hadamard_block) @ H).reshape(-1, K)
    xq, xscale, _, _, _ = quantize_rows_int8_kl_gated(x_rot, outlier_guard=False)

    w_i8 = torch.clamp(torch.round(unit_values_rot.to(device=dev).float() * weight_quant_scale), -127.0, 127.0).to(torch.int8)
    w_sc = row_scales.to(device=dev).float() * (1.0 / weight_quant_scale)
    y = (xq.float() @ w_i8.float().T) * (xscale.unsqueeze(-1) * w_sc.unsqueeze(0))

    if out_cols is not None and out_cols.numel() > 0 and out_w is not None:
        oc = out_cols.to(device=dev, dtype=torch.long)
        x_o = x2[:, oc]
        if col_scales is not None:
            x_o = x_o * col_scales.to(device=dev, dtype=torch.float32)[oc].unsqueeze(0)
        y = y + x_o @ out_w.to(device=dev, dtype=torch.float16).float().T

    return y.reshape(*lead, unit_values_rot.shape[0])


@dataclass
class LogitEvalMetrics:
    positions: int
    kl_mean: float
    kl_median: float
    kl_p95: float
    rev_kl_mean: float
    dyn_kl_mean: float
    top1_pct: float
    flip_rate_pct: float
    dnll_mean: float


@torch.no_grad()
def evaluate_logits_vs_reference(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    target_tokens: Optional[torch.Tensor] = None,
    response_mask: Optional[torch.Tensor] = None,
    top_k: int = 128,
) -> LogitEvalMetrics:
    """Compute Forward/Reverse/Dynamic KL, Top-1 agreement, Behavioral Flip Rate, and ΔNLL."""
    s = student_logits.reshape(-1, student_logits.shape[-1]).float()
    t = teacher_logits.reshape(-1, teacher_logits.shape[-1]).float()
    tgt = target_tokens.reshape(-1).long() if target_tokens is not None else None

    if response_mask is not None:
        m = response_mask.reshape(-1).bool()
        s = s[m]
        t = t[m]
        if tgt is not None:
            tgt = tgt[m]

    M = int(s.shape[0])
    if M == 0:
        return LogitEvalMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0)

    t_lse = torch.logsumexp(t, dim=-1, keepdim=True)
    s_lse = torch.logsumexp(s, dim=-1, keepdim=True)
    log_p = t - t_lse
    log_q = s - s_lse
    p = torch.exp(log_p)
    q = torch.exp(log_q)

    fwd_kl_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0).cpu().numpy()
    rev_kl_tok = (q * (log_q - log_p)).sum(dim=-1).clamp_min(0.0).cpu().numpy()
    _, dyn_meta = dynamic_kl_loss(s, t, top_k=min(top_k, s.shape[-1]))

    top1_eq = (s.argmax(dim=-1) == t.argmax(dim=-1)).float().cpu().numpy()
    top1_pct = float(100.0 * np.mean(top1_eq))

    if tgt is not None:
        q_tgt = log_q.gather(1, tgt.unsqueeze(1)).squeeze(1)
        p_tgt = log_p.gather(1, tgt.unsqueeze(1)).squeeze(1)
        dnll = float(((-q_tgt) - (-p_tgt)).mean().item())
    else:
        dnll = 0.0

    return LogitEvalMetrics(
        positions=M,
        kl_mean=float(np.mean(fwd_kl_tok)),
        kl_median=float(np.median(fwd_kl_tok)),
        kl_p95=float(np.percentile(fwd_kl_tok, 95)),
        rev_kl_mean=float(np.mean(rev_kl_tok)),
        dyn_kl_mean=float(dyn_meta["dyn_kl"]),
        top1_pct=top1_pct,
        flip_rate_pct=100.0 - top1_pct,
        dnll_mean=dnll,
    )


@torch.no_grad()
def check_id_ood_and_int8_gates(
    id_bf16: LogitEvalMetrics,
    ood_bf16: LogitEvalMetrics,
    id_int8: Optional[LogitEvalMetrics] = None,
    *,
    max_int8_kl_delta: float = 0.015,
    max_ood_to_id_ratio: float = 3.0,
) -> dict:
    """Gate a candidate bundle on ID/OOD balance and BF16-vs-INT8-NAX prefill parity."""
    int8_delta = (id_int8.kl_mean - id_bf16.kl_mean) if id_int8 is not None else 0.0
    int8_pass = (id_int8 is None) or (int8_delta <= max_int8_kl_delta)
    ood_ratio = ood_bf16.kl_mean / max(id_bf16.kl_mean, 1e-6)
    ood_pass = ood_ratio <= max_ood_to_id_ratio or ood_bf16.kl_mean <= 0.05
    return {
        "passed": bool(int8_pass and ood_pass),
        "int8_prefill_pass": bool(int8_pass),
        "int8_kl_delta": round(float(int8_delta), 6),
        "ood_generalization_pass": bool(ood_pass),
        "ood_to_id_kl_ratio": round(float(ood_ratio), 3),
    }


@torch.no_grad()
def audit_bundle_mac_int8(
    bundle_dir: str | Path,
    *,
    max_crest: float = 16.0,
    max_sample_modules: int = 24,
    n_probe_tokens: int = 16,
) -> dict:
    """Audit a JANG / JANGH / JANGT / JANGHT / MXFP4-INT8 bundle for Apple Silicon Mac INT8 NAX speedup.

    Streams one module at a time (O(1) RAM) from shard bytes and checks:
      1. Exact Metal NAX Stage-1 row crest ``rmax / rms`` on affine modules (catching single-group
         weight spikes that destroy row-normalized INT8 dynamic range).
      2. NAX INT8 tile alignment (``K % 32 == 0``, ``N % 32 == 0``, ``group_size in {32, 64, 128}``;
         ``K % 128 == 0`` for JANGT).
      3. Simulated Mac INT8 NAX vs FP32 matmul relative L2 parity on sampled affine, JANGH, JANGT,
         and MXFP4-INT8 projections.
    """
    import json
    from pathlib import Path as _Path
    from safetensors import safe_open
    from .mismatch_gptq import affine_stage1_int8_crest, unpack_bitstream_np
    from .fp4_int8_codec import decode_mxfp4_int8_direct, dequant_mxfp4_int8_direct
    from ..jangt.fractional import L_DEFAULT, code_table, unpack_states

    bdir = _Path(bundle_dir).expanduser()
    cfg = json.loads((bdir / "config.json").read_text())
    qcfg = cfg.get("quantization") or {}
    idx_p = bdir / "model.safetensors.index.json"
    if idx_p.exists():
        wm = json.loads(idx_p.read_text())["weight_map"]
    else:
        sfs = sorted(bdir.glob("*.safetensors"))
        if not sfs:
            raise FileNotFoundError(f"No safetensors found in {bdir}")
        wm = {}
        for sf in sfs:
            with safe_open(str(sf), framework="pt") as f:
                for k in f.keys():
                    wm[k] = sf.name

    handles: dict[str, object] = {}

    def _get(k: str) -> torch.Tensor:
        sh = wm[k]
        if sh not in handles:
            if len(handles) >= 2:
                handles.pop(next(iter(handles)))
            handles[sh] = safe_open(str(bdir / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(k)

    # Discover all quantized modules from actual shard keys + config metadata
    affine_mods: list[tuple[str, int, int]] = []
    jangh_mods: list[tuple[str, int]] = []
    jangt_mods: list[tuple[str, float]] = []
    mxfp4_i8_mods: list[str] = []

    for k in sorted(wm.keys()):
        if k.endswith(".scales"):
            base = k[: -len(".scales")]
            if (base + ".weight") in wm and (base + ".biases") in wm:
                spec = qcfg.get(base) if isinstance(qcfg.get(base), dict) else {}
                gs = int(spec.get("group_size", qcfg.get("group_size", 64)))
                bits = int(spec.get("bits", qcfg.get("bits", 4)))
                affine_mods.append((base, bits, gs))
        elif k.endswith(".tq2_packed"):
            base = k[: -len(".tq2_packed")]
            spec = qcfg.get(base) if isinstance(qcfg.get(base), dict) else {}
            jangh_mods.append((base, int(spec.get("bits", 2))))
        elif k.endswith(".jt_packed"):
            base = k[: -len(".jt_packed")]
            spec = qcfg.get(base) if isinstance(qcfg.get(base), dict) else {}
            jangt_mods.append((base, float(spec.get("kbits", 2.0))))
        elif k.endswith(".mxfp4_packed"):
            mxfp4_i8_mods.append(k[: -len(".mxfp4_packed")])

    def _evenly_sample(items: list, cap: int) -> list:
        if len(items) <= cap:
            return items
        idx = np.linspace(0, len(items) - 1, cap, dtype=int)
        return [items[int(i)] for i in idx]

    crest_p50s: list[float] = []
    crest_p95s: list[float] = []
    crest_maxs: list[float] = []
    high_crest: list[dict] = []
    rel_l2_by_fmt: dict[str, list[float]] = {}
    n_checked = 0
    n_tile_aligned = 0
    warnings: list[str] = []
    gen = torch.Generator(device="cpu").manual_seed(0)

    for base, bits, gs in _evenly_sample(affine_mods, max_sample_modules):
        # Skip lookup embeddings from NAX matmul crest checks
        if "embed_tokens" in base or "ngram_embedding" in base or "word_embeddings" in base:
            continue
        pk = _get(base + ".weight")
        sc = _get(base + ".scales")
        bi = _get(base + ".biases")
        if pk.ndim == 3:
            pk, sc, bi = pk[0], sc[0], bi[0]
        if pk.ndim != 2:
            continue
        N = int(pk.shape[0])
        K = int(sc.shape[-1]) * gs
        # Cross-check actual bits from shard widths
        real_bits = int(round((int(pk.shape[-1]) * 32) / max(K, 1)))
        if real_bits in (2, 3, 4, 6, 8):
            bits = real_bits
        n_checked += 1
        if K % 32 == 0 and N % 32 == 0 and gs in (32, 64, 128):
            n_tile_aligned += 1
        w_dq = affine_dequant_torch(pk, sc, bi, bits=bits, group_size=gs, device=torch.device("cpu"))
        r_rms = torch.sqrt((w_dq * w_dq).mean(dim=-1)).clamp_min(1e-12)
        cr = affine_stage1_int8_crest(sc, bi, r_rms, bits)
        crest_p50s.append(cr["p50"])
        crest_p95s.append(cr["p95"])
        crest_maxs.append(cr["max"])
        if cr["p95"] > max_crest:
            high_crest.append({"module": base, "bits": bits, "crest_p95": round(cr["p95"], 2), "crest_max": round(cr["max"], 2)})
        # Simulate Mac INT8 NAX prefill parity against FP32 dequantized matmul
        x = torch.randn((n_probe_tokens, K), generator=gen, dtype=torch.float32)
        y_fp = F.linear(x, w_dq)
        y_i8, _ = simulate_affine_int8_nax_linear(x, pk, sc, bi, bits=bits, group_size=gs)
        err = float((y_i8 - y_fp).norm() / y_fp.norm().clamp_min(1e-12))
        rel_l2_by_fmt.setdefault("affine", []).append(err)

    for base, bits in _evenly_sample(jangh_mods, max(4, max_sample_modules // 2)):
        pk = _get(base + ".tq2_packed")
        sc = _get(base + ".tq2_scales")
        if pk.ndim == 3:
            pk, sc = pk[0], sc[0]
        N = int(pk.shape[0])
        K = int(pk.shape[-1]) * 32 // bits
        n_checked += 1
        if K % 32 == 0 and N % 32 == 0:
            n_tile_aligned += 1
        codes = torch.from_numpy(unpack_bitstream_np(pk.numpy(), bits, K))
        cb = torch.from_numpy(odd_cubic_codebook(bits))
        w_fp = h32_torch(cb[codes.long()] * sc.float().unsqueeze(-1))
        x = torch.randn((n_probe_tokens, K), generator=gen, dtype=torch.float32)
        y_fp = F.linear(x, w_fp)
        y_i8 = simulate_jangh_int8_nax_linear(x, codes, sc, bits=bits)
        err = float((y_i8 - y_fp).norm() / y_fp.norm().clamp_min(1e-12))
        rel_l2_by_fmt.setdefault("jangtq2", []).append(err)

    for base, kbits in _evenly_sample(jangt_mods, max(4, max_sample_modules // 2)):
        pk = _get(base + ".jt_packed")[0]
        sc = _get(base + ".jt_scale")[0]
        su = _get(base + ".jt_su")
        cs = _get(base + ".jt_cs")[0] if (base + ".jt_cs") in wm else None
        K = int(su.shape[0])
        N = int(pk.shape[0])
        n_checked += 1
        if K % 128 == 0 and N % 32 == 0:
            n_tile_aligned += 1
        st = unpack_states(pk.numpy(), K, kbits, L_DEFAULT)
        cv_np, _, _, _ = code_table(L_DEFAULT, kbits)
        u_rot = torch.from_numpy(cv_np[st]).float().reshape(N, K)
        # Dequant FP32 reference
        H128 = torch.tensor([[1.0]], dtype=torch.float32)
        while H128.shape[0] < 128:
            H128 = torch.cat([torch.cat([H128, H128], dim=1), torch.cat([H128, -H128], dim=1)], dim=0)
        H128 = H128 / (128.0 ** 0.5)
        w_fp = ((u_rot * sc.float().unsqueeze(-1)).reshape(N, K // 128, 128) @ H128).reshape(N, K) * su.float().unsqueeze(0)
        if cs is not None:
            w_fp = w_fp * cs.float().unsqueeze(0)
        x = torch.randn((n_probe_tokens, K), generator=gen, dtype=torch.float32)
        y_fp = F.linear(x, w_fp)
        y_i8 = simulate_jangt_int8_nax_linear(x, u_rot, sc, su, col_scales=cs)
        err = float((y_i8 - y_fp).norm() / y_fp.norm().clamp_min(1e-12))
        rel_l2_by_fmt.setdefault("jangt", []).append(err)

    for base in _evenly_sample(mxfp4_i8_mods, max(4, max_sample_modules // 2)):
        pk4 = _get(base + ".mxfp4_packed")
        sh4 = _get(base + ".mxfp4_shifts")
        rs4 = _get(base + ".mxfp4_row_scale")
        if pk4.ndim == 3:
            pk4, sh4, rs4 = pk4[0], sh4[0], rs4[0]
        enc = {
            "e2m1_packed": pk4.numpy(),
            "shifts_packed": sh4.numpy(),
            "row_scale": rs4.numpy(),
        }
        w_i8, rsc = decode_mxfp4_int8_direct(enc)
        N, K = w_i8.shape
        n_checked += 1
        if K % 32 == 0 and N % 32 == 0:
            n_tile_aligned += 1
        w_fp = torch.from_numpy(dequant_mxfp4_int8_direct(enc))
        x = torch.randn((n_probe_tokens, K), generator=gen, dtype=torch.float32)
        y_fp = F.linear(x, w_fp)
        xq, xsc, _, _, _ = quantize_rows_int8_kl_gated(x, outlier_guard=False)
        y_i8 = (xq.float() @ torch.from_numpy(w_i8).float().T) * (xsc.unsqueeze(-1) * torch.from_numpy(rsc).unsqueeze(0))
        err = float((y_i8 - y_fp).norm() / y_fp.norm().clamp_min(1e-12))
        rel_l2_by_fmt.setdefault("mxfp4_i8", []).append(err)

    handles.clear()
    tile_pct = 100.0 * n_tile_aligned / n_checked if n_checked else 0.0
    all_l2 = [v for vals in rel_l2_by_fmt.values() for v in vals]
    worst_mod = max(high_crest, key=lambda d: d["crest_p95"]) if high_crest else None
    if high_crest:
        warnings.append(
            f"{len(high_crest)} affine module(s) exceed Mac INT8 NAX crest cap {max_crest}: worst={worst_mod['module']} (p95={worst_mod['crest_p95']})"
        )
    if not n_checked:
        warnings.append("No supported quantized projections were sampled.")
    elif n_tile_aligned < n_checked:
        warnings.append(f"Some sampled projections are not 32x32 NAX tile aligned ({tile_pct:.1f}%)")

    return {
        "bundle": str(bdir),
        "nax_prefill_ready": (
            n_checked > 0 and n_tile_aligned == n_checked and not high_crest and all(err < 0.04 for err in all_l2)
        ),
        "modules_sampled": n_checked,
        "nax_tile_aligned_pct": round(tile_pct, 2),
        "max_crest_threshold": float(max_crest),
        "weight_crest_p50": round(float(np.median(crest_p50s)), 3) if crest_p50s else 0.0,
        "weight_crest_p95": round(float(np.percentile(crest_p95s, 95)), 3) if crest_p95s else 0.0,
        "weight_crest_max": round(float(max(crest_maxs)), 3) if crest_maxs else 0.0,
        "high_crest_modules": len(high_crest),
        "worst_high_crest": worst_mod,
        "int8_vs_fp_rel_l2_mean": round(float(np.mean(all_l2)), 6) if all_l2 else 0.0,
        "int8_vs_fp_rel_l2_max": round(float(max(all_l2)), 6) if all_l2 else 0.0,
        "by_format_rel_l2_mean": {k: round(float(np.mean(v)), 6) for k, v in sorted(rel_l2_by_fmt.items())},
        "warnings": warnings,
    }
