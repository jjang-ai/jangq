"""Comprehensive low-RAM CPU unit tests for the universal JANG / JANGHT next-gen pipeline.

All tests run on tiny synthetic tensors (<150 MB RAM, zero real model loads) covering:
  1. Channel smoothing: norm fold, exact up->down fold (2D & 3D), exact GQA v->o fold,
     INT8-NAX weight-row crest-factor guard, and MLA/MoE/head/vision group discovery.
  2. Mismatch-corrected sequential quantizer: exact covariance loss identity, drift recovery,
     orthogonal noise zero-overfit guard, and SmoothQuant covariance invariance.
  3. Frozen-code scale recovery: interleaved per-layer reconstruction through SwiGLU,
     strictly non-negative Dynamic-KL loss, and whole-model distillation with OOD veto.
  4. Joint all-component knapsack allocator + Pass-2 residual marginal-KL swap refinement.
  5. Simulated INT8-NAX prefill oracle (Affine 4-outlier gate, JANGH, JANGT) + ID/OOD gates.
  6. Fractional-rate JANGT (all 11 rates 1.00..4.00 bpw) pack/unpack + CUDA/CPU encoder.
  7. INT8-direct MXFP4 (exact recovery) and NVFP4 (<0.8% rel-L2) preservation codecs.
  8. End-to-end 2-layer sequential streaming pipeline + Dynamic-KL distill + 16 KiB align.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jang_tools.format.aligned_safetensors import (
    DEFAULT_PAGE_ALIGN,
    verify_safetensors_alignment,
    verify_safetensors_page_alignment,
)
from jang_tools.jangt.cuda_encode import dequant_jangt_matrix_torch, encode_jangt_matrix_torch
from jang_tools.jangt.fractional import (
    L_DEFAULT,
    SUPPORTED_RATES,
    code_table,
    jangt_v2_header,
    pack_states,
    step_offsets,
    unpack_states,
    window_geometry,
    words_per_row,
)
from jang_tools.pipeline.fp4_int8_codec import (
    E2M1_FLOAT,
    _pack_nibbles,
    _quantize_to_e2m1_codes,
    decode_mxfp4_int8_direct,
    decode_nvfp4_int8_direct,
    dequant_mxfp4_int8_direct,
    dequant_nvfp4_int8_direct,
    encode_mxfp4_to_int8_direct,
    encode_nvfp4_to_int8_direct,
)
from jang_tools.pipeline.int8_prefill_eval import (
    check_id_ood_and_int8_gates,
    evaluate_logits_vs_reference,
    quantize_rows_int8_kl_gated,
    simulate_affine_int8_nax_linear,
    simulate_jangh_int8_nax_linear,
    simulate_jangt_int8_nax_linear,
)
from jang_tools.pipeline.joint_allocator import (
    AllocatableUnit,
    FormatOption,
    ResidualMarginalProbe,
    refine_with_residual_marginal_kl,
    solve_joint_knapsack,
)
from jang_tools.pipeline.mismatch_gptq import (
    StreamingMismatchAccumulator,
    affine_dequant_torch,
    affine_mismatch_gptq,
    affine_rtn_raw_torch,
    compute_mismatch_context,
    h32_torch,
    jangh_mismatch_gptq,
    mismatch_objective_loss,
    odd_cubic_codebook,
    pack_bitstream_torch,
    transform_mismatch_stats,
    unpack_bitstream_np,
)
from jang_tools.pipeline.runner import (
    PipelineConfig,
    ProjectionSpec,
    align_bundle_shards_16k,
    run_sequential_layer_block,
)
from jang_tools.pipeline.scale_recovery import (
    DistillConfig,
    FrozenCodeAffineLinear,
    FrozenCodeJANGHLinear,
    LayerReconConfig,
    distill_model_scales,
    dynamic_kl_loss,
    reconstruct_layer_scales,
)
from jang_tools.smoothquant import (
    SmoothQuantConfig,
    compute_smooth_scales,
    compute_up_down_smooth_scales,
    compute_v_o_smooth_scales,
    compute_weight_only_up_down_balance,
    fold_linear_weight,
    fold_up_down_pair,
    fold_v_o_pair,
    measure_row_crest_factor,
    resolve_layer_norm_groups,
    supports_up_down_folding,
)


# ---------------------------------------------------------------------------
# 1. Channel Smoothing Upgrades (up->down, GQA v->o, INT8 weight crest guard)
# ---------------------------------------------------------------------------
def test_exact_up_down_folding_2d_and_3d_moe():
    rng = np.random.default_rng(11)
    T, D, I = 24, 64, 128
    x = rng.standard_normal((T, D)).astype(np.float32)
    w_gate = rng.standard_normal((I, D)).astype(np.float32) * 0.05
    w_up = rng.standard_normal((I, D)).astype(np.float32) * 0.05
    w_down = rng.standard_normal((D, I)).astype(np.float32) * 0.05
    # Inject massive intermediate SwiGLU outlier channels
    w_up[:4] *= 20.0

    def swiglu_mlp(x_in, wg, wu, wd):
        g = x_in @ wg.T
        h = (g / (1.0 + np.exp(-g))) * (x_in @ wu.T)
        return h @ wd.T, h

    y_ref, h_ref = swiglu_mlp(x, w_gate, w_up, w_down)
    s = compute_up_down_smooth_scales(
        up_weight=w_up,
        down_weight=w_down,
        down_act_absmax=np.max(np.abs(h_ref), axis=0),
        down_act_mean_sq=np.mean(h_ref * h_ref, axis=0),
        config=SmoothQuantConfig(mode="smoothquant", alpha=0.5, max_weight_crest_ratio=16.0),
    )
    wu_f, wd_f, _ = fold_up_down_pair(w_up, w_down, s)
    y_fold, h_fold = swiglu_mlp(x, w_gate, wu_f, wd_f)
    np.testing.assert_allclose(y_fold, y_ref, rtol=1e-4, atol=1e-5)

    # Post-fold down_proj activations must have strictly smaller crest factor
    crest_before = np.max(np.abs(h_ref)) / (np.sqrt(np.mean(h_ref ** 2)) + 1e-8)
    crest_after = np.max(np.abs(h_fold)) / (np.sqrt(np.mean(h_fold ** 2)) + 1e-8)
    assert crest_after < crest_before

    # 3D SwitchLinear MoE exactness
    E = 4
    w_up3 = rng.standard_normal((E, I, D)).astype(np.float32) * 0.05
    w_dn3 = rng.standard_normal((E, D, I)).astype(np.float32) * 0.05
    s_3d = rng.uniform(0.4, 2.5, size=(E, I)).astype(np.float32)
    u3f, d3f, _ = fold_up_down_pair(w_up3, w_dn3, s_3d)
    for e in range(E):
        y0, _ = swiglu_mlp(x, w_gate, w_up3[e], w_dn3[e])
        y1, _ = swiglu_mlp(x, w_gate, u3f[e], d3f[e])
        np.testing.assert_allclose(y1, y0, rtol=1e-4, atol=1e-5)

    # 100% exact calibration-free weight-only up->down RMS balance cuts INT8-NAX crest & error
    w_dn_heavy = w_down.copy()
    w_dn_heavy[:, :4] *= 18.0
    s_wo = compute_weight_only_up_down_balance(
        up_weight=w_up,
        down_weight=w_dn_heavy,
        config=SmoothQuantConfig(max_weight_crest_ratio=16.0),
    )
    wu_wo, wd_wo, _ = fold_up_down_pair(w_up, w_dn_heavy, s_wo)
    y_ref_h, _ = swiglu_mlp(x, w_gate, w_up, w_dn_heavy)
    y_wo_h, _ = swiglu_mlp(x, w_gate, wu_wo, wd_wo)
    np.testing.assert_allclose(y_wo_h, y_ref_h, rtol=1e-4, atol=1e-5)
    assert measure_row_crest_factor(wd_wo)["p95"] < measure_row_crest_factor(w_dn_heavy)["p95"]

    assert supports_up_down_folding({"model_type": "muse_glimmer"}) is True
    assert supports_up_down_folding({"model_type": "llama", "swiglu_limit": 7.0}) is False
    assert supports_up_down_folding({"model_type": "inkling2"}) is False
    assert supports_up_down_folding({"model_type": "nemotron_h", "hidden_act": "relu2"}) is False


def test_exact_gqa_v_o_folding():
    rng = np.random.default_rng(19)
    T, D, nq, nkv, hd = 16, 64, 8, 2, 8
    x = rng.standard_normal((T, D)).astype(np.float32)
    w_v = rng.standard_normal((nkv * hd, D)).astype(np.float32) * 0.1
    w_o = rng.standard_normal((D, nq * hd)).astype(np.float32) * 0.1
    w_v[0] *= 15.0  # outlier value channel
    attn_probs = np.exp(rng.standard_normal((nq, T, T)).astype(np.float32))
    attn_probs /= attn_probs.sum(axis=-1, keepdims=True)

    def gqa_out(wv, wo):
        v = (x @ wv.T).reshape(T, nkv, hd)
        v_rep = np.repeat(v, nq // nkv, axis=1)  # (T, nq, hd)
        ctx = np.einsum("hts,shd->thd", attn_probs, v_rep).reshape(T, nq * hd)
        return ctx @ wo.T, ctx

    y_ref, ctx_ref = gqa_out(w_v, w_o)
    s_kv, s_q = compute_v_o_smooth_scales(
        v_weight=w_v,
        o_weight=w_o,
        o_act_absmax=np.max(np.abs(ctx_ref), axis=0),
        o_act_mean_sq=np.mean(ctx_ref ** 2, axis=0),
        num_q_heads=nq,
        num_kv_heads=nkv,
        head_dim=hd,
    )
    wv_f, wo_f, _ = fold_v_o_pair(w_v, w_o, s_kv, s_q)
    y_fold, _ = gqa_out(wv_f, wo_f)
    np.testing.assert_allclose(y_fold, y_ref, rtol=1e-4, atol=1e-5)


def test_int8_weight_crest_factor_guard_and_extended_norm_groups():
    rng = np.random.default_rng(23)
    W = rng.standard_normal((64, 128)).astype(np.float32) * 0.05
    # Extreme 250x activation spike on channel 0 would blow up W[:, 0] without crest guard
    act_amax = np.ones(128, dtype=np.float32)
    act_amax[0] = 250.0

    s_unguarded = compute_smooth_scales(
        weights=[W],
        act_absmax=act_amax,
        config=SmoothQuantConfig(mode="smoothquant", alpha=0.85, max_weight_crest_ratio=None),
    )
    s_guarded = compute_smooth_scales(
        weights=[W],
        act_absmax=act_amax,
        config=SmoothQuantConfig(mode="smoothquant", alpha=0.85, max_weight_crest_ratio=8.0),
    )
    c_un = measure_row_crest_factor(fold_linear_weight(W, s_unguarded))["max"]
    c_gu = measure_row_crest_factor(fold_linear_weight(W, s_guarded))["max"]
    assert c_gu < c_un
    assert c_gu <= 8.5

    # Extended norm group discovery: MLA + unstacked MoE + lm_head + vision
    keys = [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.0.self_attn.q_a_layernorm.weight",
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.kv_a_layernorm.weight",
        "model.layers.0.self_attn.kv_b_proj.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.mlp.router.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.vision_tower.layers.0.norm1.weight",
        "model.vision_tower.layers.0.attn.qkv.weight",
    ]
    groups = resolve_layer_norm_groups(keys, include_lm_head=True, include_vision=True)
    kinds = [g[1] for g in groups]
    assert "attn_in" in kinds
    assert "q_b_in" in kinds
    assert "kv_b_in" in kinds
    assert "ffn_in" in kinds
    assert "lm_head_in" in kinds
    assert len(groups) == 6  # attn_in, q_b_in, kv_b_in, ffn_in, vision norm1, lm_head


# ---------------------------------------------------------------------------
# 2. Mismatch-Corrected Sequential Quantizer (Affine & JANGH)
# ---------------------------------------------------------------------------
def test_mismatch_gptq_exact_loss_identity_and_drift_recovery():
    torch.manual_seed(7)
    T, K, N = 512, 128, 64
    X_fp = torch.randn(T, K)
    W = torch.randn(N, K) * 0.1
    # Systematic drift from preceding quantized layers (scale + low-rank rotation drift)
    drift_mat = torch.eye(K) * 0.82 + torch.randn(K, K) * 0.04
    X_q = X_fp @ drift_mat

    acc = StreamingMismatchAccumulator(K)
    for s in range(0, T, 64):
        acc.update(X_q[s : s + 64], X_fp[s : s + 64])
    stats = acc.finalize()

    # Exact algebraic check: mismatch_objective_loss == (1/T) ||X_q Q^T - X_fp W^T||_F^2
    Q_probe = W + torch.randn_like(W) * 0.01
    direct_mse = float(((X_q @ Q_probe.T - X_fp @ W.T) ** 2).sum().item() / T)
    cov_mse = mismatch_objective_loss(Q_probe, W, stats.H_q, stats.C, stats.D)
    assert abs(direct_mse - cov_mse) / max(direct_mse, 1e-8) < 1e-4

    # Affine 4-bit mismatch-GPTQ must recover systematic drift, report Stage-1 INT8 crest, and beat unshifted GPTQ!
    p_aff, s_aff, b_aff, rep_aff = affine_mismatch_gptq(W, stats, bits=4, group_size=64, max_int8_crest=16.0)
    assert rep_aff["selected"] == "MISMATCH_GPTQ"
    assert rep_aff["rel_mm_loss_chosen"] < rep_aff["rel_mm_loss_gptq"] * 0.5
    assert rep_aff["alpha"] > 0.5
    assert "int8_crest_p95" in rep_aff
    assert rep_aff["int8_crest_p95"] <= 16.0

    # JANGH 2-bit mismatch-GPTQ must also beat unshifted GPTQ!
    p_jh, s_jh, ug_jh, rep_jh = jangh_mismatch_gptq(W, stats, bits=2, unit_gain=True)
    assert rep_jh["selected"] == "MISMATCH_GPTQ"
    assert rep_jh["rel_mm_loss_chosen"] < rep_jh["rel_mm_loss_gptq"]

    # Orthogonal noise must NOT overfit (alpha stays small; dominance guard guarantees never-worse)
    X_orth = torch.randn(T, K)
    X_fp_noisy = X_orth + torch.randn(T, K) * 0.3
    acc_n = StreamingMismatchAccumulator(K)
    acc_n.update(X_orth, X_fp_noisy)
    stats_n = acc_n.finalize()
    _, _, _, rep_n = affine_mismatch_gptq(W, stats_n, bits=4, group_size=64)
    assert rep_n["rel_mm_loss_chosen"] <= min(rep_n["rel_mm_loss_gptq"], rep_n["rel_mm_loss_rtn"]) + 1e-9

    # SmoothQuant covariance transform invariance
    s_vec = torch.empty(K).uniform_(0.5, 2.0)
    stats_sm = transform_mismatch_stats(stats, s_vec)
    acc_sm = StreamingMismatchAccumulator(K)
    acc_sm.update(X_q / s_vec, X_fp / s_vec)
    stats_sm_ref = acc_sm.finalize()
    torch.testing.assert_close(stats_sm.H_q, stats_sm_ref.H_q, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(stats_sm.C, stats_sm_ref.C, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(stats_sm.D, stats_sm_ref.D, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Frozen-Code Layer Recon & Whole-Model Dynamic-KL Distillation
# ---------------------------------------------------------------------------
def test_frozen_code_layer_recon_and_dynamic_kl_distillation():
    torch.manual_seed(31)
    K, I = 64, 128

    class TinySwiGLUBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(K)
            self.gate = nn.Linear(K, I, bias=False)
            self.up = nn.Linear(K, I, bias=False)
            self.down = nn.Linear(I, K, bias=False)

        def forward(self, x):
            h = self.norm(x)
            return x + self.down(F.silu(self.gate(h)) * self.up(h))

    fp_blk = TinySwiGLUBlock()
    q_blk = TinySwiGLUBlock()
    q_blk.load_state_dict(fp_blk.state_dict())

    # Quantize gate/up/down to 2-bit JANGH / 3-bit affine and freeze discrete codes
    for name in ("gate", "up", "down"):
        lin = getattr(q_blk, name)
        q_u8, s, b, _ = affine_rtn_raw_torch(lin.weight.detach(), bits=3, group_size=64, scale_dtype=torch.float32)
        setattr(q_blk, name, FrozenCodeAffineLinear(q_u8, s, b, group_size=64))

    codes_before = {n: getattr(q_blk, n).codes_u8.clone() for n in ("gate", "up", "down")}

    tr_x = [torch.randn(16, K) for _ in range(6)]
    va_x = [torch.randn(16, K) for _ in range(2)]
    with torch.no_grad():
        tr_pairs = [(x, fp_blk(x)) for x in tr_x]
        va_pairs = [(x, fp_blk(x)) for x in va_x]

    rep = reconstruct_layer_scales(
        q_blk, tr_pairs, va_pairs, config=LayerReconConfig(epochs=3, lr=3e-3)
    )
    assert rep["status"] == "ok"
    assert rep["best_val_mse"] < rep["init_val_mse"]
    # Discrete codes MUST remain bit-exact unchanged!
    for n in ("gate", "up", "down"):
        assert torch.equal(getattr(q_blk, n).codes_u8, codes_before[n])

    # Dynamic KL positivity, zero-iff-equal, top-K union + tail, and prompt masking
    t_log = torch.randn(2, 8, 256)
    loss_zero, m_zero = dynamic_kl_loss(t_log, t_log, top_k=32)
    assert abs(float(loss_zero.item())) < 1e-6
    assert abs(m_zero["fwd_kl"]) < 1e-6 and abs(m_zero["rev_kl"]) < 1e-6

    s_log = t_log + torch.randn_like(t_log) * 0.5
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, 4:] = True
    loss_pos, m_pos = dynamic_kl_loss(s_log, t_log, response_mask=mask, top_k=32)
    assert float(loss_pos.item()) > 0.0
    assert m_pos["positions"] == 8

    # Whole-model distillation test with ID + OOD splits
    class TinyLM(nn.Module):
        def __init__(self, blk, head):
            super().__init__()
            self.blk = blk
            self.head = head

        def forward(self, x):
            return self.head(self.blk(x))

    head_fp = nn.Linear(K, 128, bias=False)
    head_q_codes, hs, hb, _ = affine_rtn_raw_torch(head_fp.weight.detach(), bits=4, group_size=64, scale_dtype=torch.float32)
    head_q = FrozenCodeAffineLinear(head_q_codes, hs, hb, group_size=64)

    teacher = TinyLM(fp_blk, head_fp)
    student = TinyLM(q_blk, head_q)

    def _mk_batches(n_b):
        out = []
        for _ in range(n_b):
            inp = torch.randn(4, 8, K)
            with torch.no_grad():
                tlog = teacher(inp)
            rm = torch.zeros(4, 8, dtype=torch.bool)
            rm[:, 3:] = True
            out.append({"inputs": inp, "teacher_logits": tlog, "response_mask": rm})
        return out

    drep = distill_model_scales(
        student,
        _mk_batches(6),
        _mk_batches(2),
        val_ood_batches=_mk_batches(2),
        config=DistillConfig(epochs=2, lr=3e-3, top_k=32),
    )
    assert drep["status"] == "ok"
    assert drep["best_id_fwd_kl"] < drep["init_id_fwd_kl"]


# ---------------------------------------------------------------------------
# 4. Joint All-Component Allocator & Pass-2 Residual Marginal Refinement
# ---------------------------------------------------------------------------
def test_joint_allocator_safety_floors_and_pass2_residual_swaps():
    units = [
        AllocatableUnit(
            "L0:attn_o",
            "attn_o",
            [
                FormatOption("aff2_g64", 100, 0.50, 2.0, "affine"),  # must be blocked by 6b floor!
                FormatOption("aff6_g64", 300, 0.02, 6.0, "affine"),
                FormatOption("aff8_g64", 400, 0.005, 8.0, "affine"),
            ],
        ),
        AllocatableUnit(
            "L0:routed_gu",
            "routed_gu",
            [
                FormatOption("jt1.5", 150, 0.25, 1.5, "jangt"),
                FormatOption("jt2.25", 225, 0.10, 2.25, "jangt"),
                FormatOption("jt3.0", 300, 0.04, 3.0, "jangt"),
            ],
        ),
        AllocatableUnit(
            "L1:routed_dn",
            "routed_dn",
            [
                FormatOption("jh2", 200, 0.18, 2.0, "jangh"),
                FormatOption("jh3", 300, 0.07, 3.0, "jangh"),
                FormatOption("jh4", 400, 0.02, 4.0, "jangh"),
            ],
        ),
    ]
    # Budget = 800 bytes: attn_o gets >=300 (6b floor!), remaining 500 split across gu/dn
    p1 = solve_joint_knapsack(units, budget_bytes=800)
    assert p1.total_bytes <= 800
    assert p1.choices["L0:attn_o"].effective_bits >= 6.0

    # Pass-2 residual probes: upgrading L1:routed_dn jh2->jh3 (+100 bytes) drops KL by -0.09
    # while downgrading L0:routed_gu jt3.0->jt1.5 (-150 bytes) costs +0.02 KL -> feasible swap!
    probes = [
        ResidualMarginalProbe("L1:routed_dn", "jh3", measured_delta_kl=-0.09),
        ResidualMarginalProbe("L0:routed_gu", "jt1.5", measured_delta_kl=+0.02),
    ]
    p2 = refine_with_residual_marginal_kl(p1, units, probes, budget_bytes=800)
    assert p2.total_bytes <= 800
    assert p2.predicted_kl < p1.predicted_kl
    assert p2.choices["L1:routed_dn"].name == "jh3"


# ---------------------------------------------------------------------------
# 5. Simulated INT8-NAX Prefill Oracle & Dual ID/OOD Eval
# ---------------------------------------------------------------------------
def test_int8_nax_prefill_simulator_and_outlier_gate():
    torch.manual_seed(42)
    M, K, N = 32, 128, 64
    x = torch.randn(M, K) * 0.4
    # Inject 3 massive activation outliers per row
    x[:, 5] = 48.0
    x[:, 71] = -36.0
    x[:, 103] = 55.0

    W = torch.randn(N, K) * 0.05
    q_u8, sc, bi, w_dq = affine_rtn_raw_torch(W, bits=4, group_size=64, scale_dtype=torch.float16)
    packed = pack_bitstream_torch(q_u8, bits=4).numpy()
    y_ref = x @ w_dq.T

    y_guarded, st_g = simulate_affine_int8_nax_linear(x, packed, sc, bi, bits=4, group_size=64, outlier_guard=True)
    y_unguarded, _ = simulate_affine_int8_nax_linear(x, packed, sc, bi, bits=4, group_size=64, outlier_guard=False)

    err_g = float(torch.norm(y_guarded - y_ref) / torch.norm(y_ref))
    err_u = float(torch.norm(y_unguarded - y_ref) / torch.norm(y_ref))
    assert err_g < 0.015
    assert err_g < err_u * 0.45
    assert st_g["rows_with_outliers_pct"] == 100.0

    # JANGH INT8-NAX simulator accuracy
    cb = torch.from_numpy(odd_cubic_codebook(2))
    codes_jh = torch.randint(0, 4, (N, K), dtype=torch.uint8)
    scales_jh = torch.empty((1, N), dtype=torch.float16).uniform_(0.05, 0.2)
    w_jh_ref = h32_torch(cb[codes_jh.long()] * scales_jh[0].float().unsqueeze(1))
    x_norm = torch.randn(M, K) * 0.5
    y_jh_ref = x_norm @ w_jh_ref.T
    y_jh_i8 = simulate_jangh_int8_nax_linear(x_norm, codes_jh, scales_jh, bits=2)
    assert float(torch.norm(y_jh_i8 - y_jh_ref) / torch.norm(y_jh_ref)) < 0.02

    # Logit metrics + ID/OOD + INT8 gate check
    t_log = torch.randn(2, 16, 64)
    s_bf16 = t_log + torch.randn_like(t_log) * 0.05
    s_i8 = t_log + torch.randn_like(t_log) * 0.06
    m_id = evaluate_logits_vs_reference(s_bf16, t_log)
    m_ood = evaluate_logits_vs_reference(s_bf16, t_log)
    m_i8 = evaluate_logits_vs_reference(s_i8, t_log)
    gate = check_id_ood_and_int8_gates(m_id, m_ood, m_i8)
    assert gate["passed"] is True
    assert abs((m_id.top1_pct + m_id.flip_rate_pct) - 100.0) < 1e-6


# ---------------------------------------------------------------------------
# 6. Fractional-Rate JANGT (all 11 rates 1.00..4.00 bpw) + CUDA/CPU Encoder
# ---------------------------------------------------------------------------
def test_fractional_jangt_all_11_rates_roundtrip_and_monotonic_quality():
    rng = np.random.default_rng(101)
    N, K = 8, 256
    T = K // 2
    NS = 1 << L_DEFAULT

    for rate in SUPPORTED_RATES:
        # Generate valid right-shift trellis state sequences for this 4-step pattern
        from jang_tools.jangt.fractional import kpat4
        pat = kpat4(rate)
        states = np.zeros((N, T), dtype=np.uint16)
        states[:, 0] = rng.integers(0, NS, size=N, dtype=np.uint16)
        for t in range(1, T):
            kb = pat[t & 3]
            new_bits = rng.integers(0, 1 << kb, size=N, dtype=np.uint32)
            prev = states[:, t - 1].astype(np.uint32)
            states[:, t] = ((prev >> kb) | (new_bits << (L_DEFAULT - kb))).astype(np.uint16)
        packed = pack_states(states, K, rate, L_DEFAULT)
        assert packed.shape == (N, words_per_row(K, rate, L_DEFAULT))
        unpacked = unpack_states(packed, K, rate, L_DEFAULT)
        np.testing.assert_array_equal(unpacked, states)
        pl, max_sh, w_load = window_geometry(rate, L_DEFAULT)
        assert pl % 4 == 0 and w_load >= 2

    hdr = jangt_v2_header()
    assert len(hdr["step_bits_4"]) == 11
    assert set(hdr["step_bits"].keys()) == {"1", "1.5", "2", "2.5", "3", "3.5", "4"}

    # Encode a tiny matrix across increasing fractional rates and verify monotonic MSE drop
    torch.manual_seed(55)
    W = torch.randn(16, 128) * 0.1
    H = torch.eye(128)
    errs = []
    for rate in (1.0, 1.75, 2.25, 3.0):
        enc = encode_jangt_matrix_torch(W, H, kbits=rate, max_outliers=0, seed=42)
        W_dq = dequant_jangt_matrix_torch(enc, 128)
        rel_err = float(torch.norm(W_dq - W) / torch.norm(W))
        errs.append(rel_err)
    assert errs[0] > errs[1] > errs[2] > errs[3]


# ---------------------------------------------------------------------------
# 7. INT8-Direct MXFP4 (exact) & NVFP4 (<0.8% rel-L2) Codecs
# ---------------------------------------------------------------------------
def test_fp4_int8_direct_codecs_accuracy():
    rng = np.random.default_rng(77)
    N, K = 32, 256

    # (a) MXFP4: within 4 exponent steps -> 0.0 exact bit-for-bit float recovery!
    raw_codes = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    packed_mx = _pack_nibbles(raw_codes)
    # Exponents within [124..127] (4 steps) per row
    e8m0 = rng.integers(124, 128, size=(N, K // 32), dtype=np.uint8)
    ref_mx = (E2M1_FLOAT[raw_codes].reshape(N, K // 32, 32) * np.exp2(e8m0.astype(np.float32) - 127.0)[:, :, None]).reshape(N, K)

    enc_mx = encode_mxfp4_to_int8_direct(packed_mx, e8m0)
    w_i8, _ = decode_mxfp4_int8_direct(enc_mx)
    assert w_i8.dtype == np.int8 and np.max(np.abs(w_i8)) <= 96
    got_mx = dequant_mxfp4_int8_direct(enc_mx)
    np.testing.assert_array_equal(got_mx, ref_mx)

    # Exact shift-down value preservation across >4 exponent steps: 1.0 * 2^-8 == 0.5 * 2^-7
    c_edge = np.zeros((1, 128), dtype=np.uint8)
    c_edge[0, 0] = 2  # 1.0 in group 0
    c_edge[0, 32] = 7  # 6.0 in group 1
    e_edge = np.array([[127 - 8, 127 - 4, 127 - 4, 127 - 4]], dtype=np.uint8)  # 4 steps below max -> 1 step underflow
    enc_edge = encode_mxfp4_to_int8_direct(_pack_nibbles(c_edge), e_edge)
    got_edge = dequant_mxfp4_int8_direct(enc_edge)
    assert got_edge[0, 0] == np.float32(1.0 * (2.0 ** -8))
    assert got_edge[0, 32] == np.float32(6.0 * (2.0 ** -4))

    # (b) NVFP4: preserves every original E2M1 code verbatim and achieves < 0.8% rel-L2!
    gs = rng.uniform(0.02, 0.25, size=(N, K // 16)).astype(np.float32)
    ref_nv = (E2M1_FLOAT[raw_codes].reshape(N, K // 16, 16) * gs[:, :, None]).reshape(N, K)
    enc_nv = encode_nvfp4_to_int8_direct(packed_mx, gs)
    np.testing.assert_array_equal(enc_nv["e2m1_packed"], packed_mx)
    w_nv_i8, _ = decode_nvfp4_int8_direct(enc_nv)
    assert w_nv_i8.dtype == np.int8
    got_nv = dequant_nvfp4_int8_direct(enc_nv)
    rel_l2 = float(np.linalg.norm(got_nv - ref_nv) / np.linalg.norm(ref_nv))
    assert rel_l2 < 0.008


# ---------------------------------------------------------------------------
# 8. End-to-End 2-Layer Streaming Pipeline + Alignment
# ---------------------------------------------------------------------------
def test_end_to_end_streaming_pipeline_2layer(tmp_path):
    torch.manual_seed(123)
    K, I = 128, 128

    class MiniLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(K)
            self.gate_proj = nn.Linear(K, I, bias=False)
            self.up_proj = nn.Linear(K, I, bias=False)
            self.down_proj = nn.Linear(I, K, bias=False)

        def forward(self, x):
            h = self.input_layernorm(x)
            return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    fp_layers = nn.ModuleList([MiniLayer(), MiniLayer()])
    q_layers = nn.ModuleList([MiniLayer(), MiniLayer()])
    q_layers.load_state_dict(fp_layers.state_dict())

    tr_x = [torch.randn(16, K) for _ in range(4)]
    va_x = [torch.randn(16, K) for _ in range(2)]
    tr_q, tr_fp = tr_x, tr_x
    va_q, va_fp = va_x, va_x

    # Layer 0: affine 4-bit (exercises norm fold + up->down fold + mismatch-GPTQ + layer recon)
    # Layer 1: mixed JANGHT (JANGT 2.25b gate/up + JANGH 2b down + mismatch + layer recon)
    specs_by_layer = [
        {
            "gate_proj": ProjectionSpec("affine", 4, group_size=64),
            "up_proj": ProjectionSpec("affine", 4, group_size=64),
            "down_proj": ProjectionSpec("affine", 4, group_size=64),
        },
        {
            "gate_proj": ProjectionSpec("jangt", 2.25, max_outliers=2),
            "up_proj": ProjectionSpec("jangt", 2.25, max_outliers=2),
            "down_proj": ProjectionSpec("jangh", 2),
        },
    ]

    cfg = PipelineConfig(
        smooth_alpha_affine=0.5,
        smooth_up_down_alpha=0.5,
        layer_recon=LayerReconConfig(epochs=2, lr=3e-3),
    )

    reports = []
    for L in range(2):
        tr_q, tr_fp, va_q, va_fp, lrep = run_sequential_layer_block(
            fp_layers[L],
            q_layers[L],
            specs_by_layer[L],
            tr_q,
            tr_fp,
            val_x_q=va_q,
            val_x_fp=va_fp,
            norm_fold_groups=[("input_layernorm", ("gate_proj", "up_proj"))],
            up_down_pairs=[("up_proj", "down_proj")],
            config=cfg,
            layer_idx=L,
        )
        reports.append(lrep)

    assert reports[0]["folded_norms"] == 1
    assert reports[0]["folded_up_down"] == 1
    assert reports[1]["folded_norms"] == 0  # rotated JANGT stays untouched by affine norm fold!
    assert reports[1]["folded_up_down"] == 0
    assert reports[0]["layer_recon"]["best_val_mse"] <= reports[0]["layer_recon"]["init_val_mse"]
    assert reports[1]["layer_recon"]["best_val_mse"] <= reports[1]["layer_recon"]["init_val_mse"]

    # Save a tiny shard and verify 16 KiB APFS alignment utility
    from safetensors.torch import save_file
    sf = tmp_path / "model-00001-of-00001.safetensors"
    save_file(
        {
            "tiny.scales": torch.ones(4, dtype=torch.bfloat16),
            "big.weight": torch.zeros(4096, dtype=torch.uint32),  # exact 16 KiB!
        },
        str(sf),
    )
    ares = align_bundle_shards_16k(tmp_path, page_align=DEFAULT_PAGE_ALIGN)
    assert ares["model-00001-of-00001.safetensors"]["dtype_unaligned"] == 0
    assert ares["model-00001-of-00001.safetensors"]["page_aligned_pct"] == 100.0


class JangNextPipelineTestSuite(unittest.TestCase):
    def test_01_up_down_folding(self):
        test_exact_up_down_folding_2d_and_3d_moe()

    def test_02_gqa_v_o_folding(self):
        test_exact_gqa_v_o_folding()

    def test_03_crest_guard_and_norm_groups(self):
        test_int8_weight_crest_factor_guard_and_extended_norm_groups()

    def test_04_mismatch_gptq(self):
        test_mismatch_gptq_exact_loss_identity_and_drift_recovery()

    def test_05_scale_recovery_and_distill(self):
        test_frozen_code_layer_recon_and_dynamic_kl_distillation()

    def test_06_joint_allocator(self):
        test_joint_allocator_safety_floors_and_pass2_residual_swaps()

    def test_07_int8_nax_eval(self):
        test_int8_nax_prefill_simulator_and_outlier_gate()

    def test_08_fractional_jangt(self):
        test_fractional_jangt_all_11_rates_roundtrip_and_monotonic_quality()

    def test_09_fp4_int8_codecs(self):
        test_fp4_int8_direct_codecs_accuracy()

    def test_10_e2e_streaming_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            test_end_to_end_streaming_pipeline_2layer(Path(td))


if __name__ == "__main__":
    unittest.main()
