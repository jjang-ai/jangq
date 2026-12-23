"""Streaming layer-by-layer JANG / JANGHT pipeline orchestrator across all model families.

Unifies:
  1. INT8-NAX-safe channel smoothing (RMSNorm fold + exact up->down / v->o fold)
  2. Dual-activation mismatch-corrected sequential quantization (Affine, JANGH, JANGT)
  3. Interleaved per-layer frozen-code scale reconstruction
  4. Whole-model candidate-wise Dynamic-KL scale distillation with dual ID/OOD gate
  5. Simulated INT8-NAX prefill parity verification
  6. 16 KiB APFS page- and dtype-aligned safetensors bundle assembly

Memory stays O(1 layer + current batch) during sequential quantization and scale
reconstruction so large models never require whole-model dense copies in host RAM.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..format.aligned_safetensors import (
    DEFAULT_PAGE_ALIGN,
    rewrite_aligned_safetensors,
    verify_safetensors_alignment,
    verify_safetensors_page_alignment,
)
from ..jangt.cuda_encode import encode_jangt_matrix_torch
from ..jangt.fractional import L_DEFAULT, code_table, unpack_states
from ..smoothquant import (
    SmoothQuantConfig,
    compute_smooth_scales,
    compute_up_down_smooth_scales,
    fold_linear_weight,
    fold_norm_weight,
    fold_up_down_pair,
    measure_row_crest_factor,
)
from .int8_prefill_eval import (
    LogitEvalMetrics,
    check_id_ood_and_int8_gates,
    evaluate_logits_vs_reference,
    simulate_affine_int8_nax_linear,
    simulate_jangh_int8_nax_linear,
    simulate_jangt_int8_nax_linear,
)
from .mismatch_gptq import (
    MismatchStats,
    StreamingMismatchAccumulator,
    affine_mismatch_gptq,
    compute_mismatch_context,
    jangh_mismatch_gptq,
    transform_mismatch_stats,
)
from .scale_recovery import (
    DistillConfig,
    FrozenCodeAffineLinear,
    FrozenCodeJANGHLinear,
    FrozenCodeJANGTLinear,
    LayerReconConfig,
    distill_model_scales,
    reconstruct_layer_scales,
)


@dataclass(frozen=True)
class ProjectionSpec:
    """Target quantization spec for one linear projection inside a layer."""

    mode: str  # "affine" | "jangh" | "jangt"
    bits: float  # 2,3,4,6,8 for affine; 2,3,4 for jangh; 1.0..4.0 (0.25 steps) for jangt
    group_size: int = 64
    max_outliers: int = 8  # JANGT outlier columns
    unit_gain: bool = True  # JANGH / JANGT unit-gain scale fold
    use_col_scale: bool = False  # JANGT LS jt_cs per-column scale refit (down_proj)


@dataclass
class PipelineConfig:
    """End-to-end JANG / JANGHT pipeline configuration."""

    # Channel smoothing (INT8-NAX safe)
    smooth_mode: str = "smoothquant"
    smooth_alpha_affine: float = 0.5
    smooth_alpha_rotated: float = 0.0
    smooth_up_down_alpha: float = 0.5
    smooth_max_weight_crest: float = 16.0
    zero_centered_norm: bool = False

    # Mismatch-corrected sequential rounding
    use_mismatch_correction: bool = True
    mismatch_alpha_max: float = 1.0
    damp: float = 0.01

    # Interleaved per-layer frozen-code scale reconstruction
    layer_recon: LayerReconConfig = field(default_factory=LayerReconConfig)
    enable_layer_recon: bool = True

    # Whole-model Dynamic-KL scale distillation
    distill: DistillConfig = field(default_factory=DistillConfig)
    enable_distill: bool = True

    # Verification & assembly
    enable_int8_prefill_gate: bool = True
    max_int8_kl_delta: float = 0.015
    page_align: int = DEFAULT_PAGE_ALIGN


@torch.no_grad()
def quantize_linear_module(
    linear: nn.Linear,
    stats: MismatchStats,
    spec: ProjectionSpec,
    *,
    ctx: Optional[dict] = None,
    damp: float = 0.01,
    alpha_max: float = 1.0,
    use_mismatch_correction: bool = True,
    seed: int = 0,
) -> tuple[nn.Module, dict]:
    """Quantize one ``nn.Linear`` into a frozen-code trainable-scale wrapper + artifact report."""
    W = linear.weight.detach()
    bias = linear.bias.detach() if linear.bias is not None else None
    alpha_ov = None if use_mismatch_correction else 0.0

    if ctx is None:
        ctx = compute_mismatch_context(
            stats, damp=damp, alpha_max=alpha_max, alpha_override=alpha_ov
        )

    if spec.mode == "affine":
        bits_i = int(spec.bits)
        packed, s, b, rep = affine_mismatch_gptq(
            W,
            stats,
            bits=bits_i,
            group_size=spec.group_size,
            damp=damp,
            ctx=ctx,
            alpha_max=alpha_max,
            alpha_override=alpha_ov,
        )
        mod = FrozenCodeAffineLinear.from_packed(
            packed, s.to(W.device), b.to(W.device), bits=bits_i, group_size=spec.group_size, bias=bias
        )
        rep["weight_crest"] = measure_row_crest_factor(mod.materialize_weight())
        return mod, {"report": rep, "packed": packed}

    if spec.mode == "jangh":
        bits_i = int(spec.bits)
        packed_3d, s_2d, ug_2d, rep = jangh_mismatch_gptq(
            W,
            stats,
            bits=bits_i,
            damp=damp,
            unit_gain=spec.unit_gain,
            ctx=ctx,
            alpha_max=alpha_max,
            alpha_override=alpha_ov,
        )
        mod = FrozenCodeJANGHLinear.from_packed(
            packed_3d, s_2d.to(W.device), bits=bits_i, in_features=W.shape[-1], bias=bias
        )
        return mod, {"report": rep, "packed": packed_3d, "unit_gain": ug_2d}

    if spec.mode == "jangt":
        alpha = 0.0 if not use_mismatch_correction else float(ctx["alpha"])
        mm_shift = (alpha * (W.float() @ ctx["P"].to(W.device).T)) if alpha > 1e-6 else None
        enc = encode_jangt_matrix_torch(
            W,
            ctx["H_q"].to(W.device),
            kbits=float(spec.bits),
            max_outliers=spec.max_outliers,
            mismatch_shift=mm_shift,
            unit_gain=spec.unit_gain,
            use_col_scale=spec.use_col_scale,
            damp=damp,
            seed=seed,
        )
        K = W.shape[-1]
        L = int(enc["state_bits"])
        states = unpack_states(enc["packed"], K, enc["kbits"], L)
        cv_np, _, _, _ = code_table(L, enc["kbits"])
        unit_vals = torch.from_numpy(cv_np[states]).to(device=W.device, dtype=torch.float32).reshape(W.shape[0], K)
        out_cols_t = torch.from_numpy(enc["out_cols"]).to(device=W.device, dtype=torch.long)
        cs_t = enc["col_scale"].to(W.device) if enc.get("col_scale") is not None else None
        mod = FrozenCodeJANGTLinear(
            unit_vals,
            enc["scale"].to(W.device),
            enc["su"].to(W.device),
            hadamard_block=int(enc["hadamard_block"]),
            col_scales=cs_t,
            out_cols=out_cols_t if out_cols_t.numel() > 0 else None,
            out_w=enc["out_w"].to(W.device) if out_cols_t.numel() > 0 else None,
            bias=bias,
        )
        return mod, {"report": {"selected": "JANGT", "kbits": enc["kbits"], "rel_err_H": enc["rel_err_H"], "alpha": alpha}, "enc": enc}

    raise ValueError(f"Unsupported projection mode: {spec.mode!r}")


def run_sequential_layer_block(
    fp_layer: nn.Module,
    q_layer: nn.Module,
    linear_specs: dict[str, ProjectionSpec],
    train_x_q: Sequence[torch.Tensor],
    train_x_fp: Sequence[torch.Tensor],
    *,
    val_x_q: Optional[Sequence[torch.Tensor]] = None,
    val_x_fp: Optional[Sequence[torch.Tensor]] = None,
    norm_fold_groups: Sequence[tuple[str, Sequence[str]]] = (),
    up_down_pairs: Sequence[tuple[str, str]] = (),
    config: PipelineConfig = PipelineConfig(),
    layer_idx: int = 0,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], dict]:
    """Execute one full streaming layer stage on ``q_layer`` relative to ``fp_layer``.

    Steps:
      1. Stream ``(train_x_q, train_x_fp)`` through ``q_layer`` (pre-quant copy) and ``fp_layer``
         to capture exact per-linear ``(H_q, C, D)`` stats and FP target outputs ``y_fp``.
      2. Apply INT8-NAX-safe norm folding & optional exact ``up->down`` folding, transforming
         ``MismatchStats`` analytically without re-running activations.
      3. Quantize every specified projection with mismatch-corrected sequential rounding.
      4. Run interleaved per-layer frozen-code scale reconstruction against ``y_fp``.
      5. Stream reconstructed ``y_q`` forward as ``x_q`` for layer ``L + 1``.
    """
    q_mods = dict(q_layer.named_modules())
    fp_mods = dict(fp_layer.named_modules())

    # 1. Capture dual (X_q, X_fp) stats & FP layer outputs
    accs: dict[str, StreamingMismatchAccumulator] = {}
    fp_cache: dict[str, torch.Tensor] = {}
    handles = []

    for name in linear_specs:
        lin = q_mods[name]
        if not isinstance(lin, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {name}, got {type(lin)}")
        accs[name] = StreamingMismatchAccumulator(lin.in_features, device=lin.weight.device)

        def _fp_hook(mname: str):
            def fn(_m, inp):
                fp_cache[mname] = inp[0].detach()
            return fn

        def _q_hook(mname: str):
            def fn(_m, inp):
                accs[mname].update(inp[0].detach(), fp_cache.get(mname))
            return fn

        handles.append(fp_mods[name].register_forward_pre_hook(_fp_hook(name)))
        handles.append(lin.register_forward_pre_hook(_q_hook(name)))

    train_y_fp: list[torch.Tensor] = []
    val_y_fp: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for xq, xfp in zip(train_x_q, train_x_fp):
                fp_cache.clear()
                yfp = fp_layer(xfp)
                _ = q_layer(xq)
                train_y_fp.append(yfp.detach())
            if val_x_fp is not None:
                for xfp in val_x_fp:
                    val_y_fp.append(fp_layer(xfp).detach())
    finally:
        for h in handles:
            h.remove()

    stats_by_name = {name: acc.finalize() for name, acc in accs.items()}
    del accs, fp_cache

    # 2. Apply INT8-NAX-safe norm folding (only for groups whose consumers share the same rotation regime)
    folded_norms = 0
    for norm_name, consumer_names in norm_fold_groups:
        active = [c for c in consumer_names if c in linear_specs]
        if not active or norm_name not in q_mods:
            continue
        modes = {linear_specs[c].mode for c in active}
        alpha = config.smooth_alpha_affine if modes == {"affine"} else config.smooth_alpha_rotated
        if alpha <= 0.0:
            continue
        sq_cfg = SmoothQuantConfig(
            mode=config.smooth_mode,
            alpha=alpha,
            zero_centered_norm=config.zero_centered_norm,
            max_weight_crest_ratio=config.smooth_max_weight_crest,
        )
        ref_stat = stats_by_name[active[0]]
        s = compute_smooth_scales(
            weights=[q_mods[c].weight.detach() for c in active],
            act_absmax=ref_stat.absmax,
            act_mean_sq=ref_stat.mean_sq,
            config=sq_cfg,
        )
        norm_mod = q_mods[norm_name]
        with torch.no_grad():
            norm_mod.weight.copy_(
                fold_norm_weight(norm_mod.weight.detach(), s, zero_centered=config.zero_centered_norm)
            )
            for c in active:
                q_mods[c].weight.copy_(fold_linear_weight(q_mods[c].weight.detach(), s))
                stats_by_name[c] = transform_mismatch_stats(stats_by_name[c], s)
        folded_norms += 1

    # Optional exact up->down pair folding on affine pairs
    folded_ud = 0
    if config.smooth_up_down_alpha > 0.0:
        ud_cfg = SmoothQuantConfig(
            mode=config.smooth_mode,
            alpha=config.smooth_up_down_alpha,
            max_weight_crest_ratio=config.smooth_max_weight_crest,
        )
        for up_name, dn_name in up_down_pairs:
            if up_name not in linear_specs or dn_name not in linear_specs:
                continue
            if linear_specs[dn_name].mode != "affine":
                continue
            up_lin, dn_lin = q_mods[up_name], q_mods[dn_name]
            dn_stat = stats_by_name[dn_name]
            s_ud = compute_up_down_smooth_scales(
                up_weight=up_lin.weight.detach(),
                down_weight=dn_lin.weight.detach(),
                down_act_absmax=dn_stat.absmax,
                down_act_mean_sq=dn_stat.mean_sq,
                config=ud_cfg,
            )
            with torch.no_grad():
                u_new, d_new, ub_new = fold_up_down_pair(
                    up_lin.weight.detach(),
                    dn_lin.weight.detach(),
                    s_ud,
                    up_bias=up_lin.bias.detach() if up_lin.bias is not None else None,
                )
                up_lin.weight.copy_(u_new)
                dn_lin.weight.copy_(d_new)
                if ub_new is not None and up_lin.bias is not None:
                    up_lin.bias.copy_(ub_new)
                stats_by_name[dn_name] = transform_mismatch_stats(dn_stat, s_ud)
            folded_ud += 1

    # 3. Quantize every projection and replace nn.Linear with frozen-code wrapper
    proj_reports: dict[str, dict] = {}
    for name, spec in linear_specs.items():
        lin = q_mods[name]
        wrapped, info = quantize_linear_module(
            lin,
            stats_by_name[name],
            spec,
            damp=config.damp,
            alpha_max=config.mismatch_alpha_max,
            use_mismatch_correction=config.use_mismatch_correction,
            seed=10_000 + layer_idx,
        )
        _set_submodule(q_layer, name, wrapped)
        proj_reports[name] = info["report"]

    # 4. Interleaved per-layer frozen-code scale reconstruction
    recon_report: dict = {"status": "disabled"}
    if config.enable_layer_recon:
        tr_pairs = list(zip(train_x_q, train_y_fp))
        va_pairs = list(zip(val_x_q, val_y_fp)) if (val_x_q is not None and val_y_fp) else None
        recon_report = reconstruct_layer_scales(q_layer, tr_pairs, va_pairs, config=config.layer_recon)

    # 5. Propagate reconstructed quantized outputs to next layer
    with torch.no_grad():
        next_train_q = [q_layer(xq).detach() for xq in train_x_q]
        next_val_q = [q_layer(xq).detach() for xq in val_x_q] if val_x_q is not None else []

    layer_report = {
        "layer": layer_idx,
        "folded_norms": folded_norms,
        "folded_up_down": folded_ud,
        "projections": proj_reports,
        "layer_recon": recon_report,
    }
    return next_train_q, train_y_fp, next_val_q, val_y_fp, layer_report


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], module)


def align_bundle_shards_16k(bundle_dir: str | Path, *, page_align: int = DEFAULT_PAGE_ALIGN) -> dict:
    """Align every root safetensors shard in ``bundle_dir`` to 16 KiB APFS + dtype boundaries."""
    bdir = Path(bundle_dir)
    results = {}
    for sf in sorted(bdir.glob("*.safetensors")):
        rewrite_aligned_safetensors(sf, page_align=page_align)
        n_t, n_bad = verify_safetensors_alignment(sf)
        tot_b, pg_b, pct = verify_safetensors_page_alignment(sf, page_align=page_align)
        if n_bad != 0:
            raise RuntimeError(f"Dtype alignment failed on {sf.name}: {n_bad}/{n_t}")
        results[sf.name] = {
            "tensors": n_t,
            "dtype_unaligned": n_bad,
            "page_aligned_pct": round(pct, 3),
            "total_bytes": tot_b,
            "page_aligned_bytes": pg_b,
        }
    return results
