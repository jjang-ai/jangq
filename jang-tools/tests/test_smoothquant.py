"""Unit tests for SmoothQuant / AWQ RMSNorm-folding + Hessian transformation."""
from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import numpy as np

from jang_tools.smoothquant import (
    SmoothQuantConfig,
    compute_smooth_scales,
    fold_linear_weight,
    fold_norm_weight,
    is_zero_centered_norm_family,
    load_activation_stats,
    resolve_layer_norm_groups,
    transform_hessian_for_smooth_scales,
    validate_fold_group_completeness,
)


def _rmsnorm(x: np.ndarray, w: np.ndarray, *, zero_centered: bool = False, eps: float = 1e-5) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    gain = (w + 1.0) if zero_centered else w
    return (x / rms) * gain


class SmoothQuantNormFoldTests(unittest.TestCase):
    def test_standard_rmsnorm_fold_preserves_exact_linear_output(self) -> None:
        rng = np.random.default_rng(42)
        T, K, N = 32, 128, 64
        x = rng.standard_normal((T, K)).astype(np.float32)
        # Inject strong outlier channels to exercise nontrivial scales
        x[:, :4] *= 25.0
        norm_w = rng.uniform(0.5, 1.5, size=(K,)).astype(np.float32)
        w_q = rng.standard_normal((N, K)).astype(np.float32) * 0.05
        w_k = rng.standard_normal((N // 2, K)).astype(np.float32) * 0.05

        xn = _rmsnorm(x, norm_w, zero_centered=False)
        absmax = np.max(np.abs(xn), axis=0)
        mean_sq = np.mean(xn * xn, axis=0)

        for mode in ("smoothquant", "awq", "hybrid"):
            cfg = SmoothQuantConfig(mode=mode, alpha=0.5, zero_centered_norm=False)
            s = compute_smooth_scales(
                weights=[w_q, w_k],
                act_absmax=absmax,
                act_mean_sq=mean_sq,
                config=cfg,
            )
            norm_folded = fold_norm_weight(norm_w, s, zero_centered=False)
            wq_folded = fold_linear_weight(w_q, s)
            wk_folded = fold_linear_weight(w_k, s)

            xn_folded = _rmsnorm(x, norm_folded, zero_centered=False)
            np.testing.assert_allclose(xn @ w_q.T, xn_folded @ wq_folded.T, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(xn @ w_k.T, xn_folded @ wk_folded.T, rtol=1e-4, atol=1e-5)

            # Smoothed activations must have strictly smaller outlier crest factor
            crest_before = np.max(np.abs(xn)) / (np.sqrt(np.mean(xn * xn)) + 1e-8)
            crest_after = np.max(np.abs(xn_folded)) / (np.sqrt(np.mean(xn_folded * xn_folded)) + 1e-8)
            self.assertLess(crest_after, crest_before, f"Expected outlier reduction for {mode}")

    def test_zero_centered_norm_fold_uses_plus_one_minus_one_formula(self) -> None:
        rng = np.random.default_rng(123)
        T, K, N = 24, 64, 48
        x = rng.standard_normal((T, K)).astype(np.float32)
        x[:, 0] *= 40.0
        # Zero-centered unshifted weights live near 0.0 (runtime adds +1.0)
        norm_raw = rng.uniform(-0.2, 0.2, size=(K,)).astype(np.float32)
        w_gate = rng.standard_normal((N, K)).astype(np.float32) * 0.04
        w_up = rng.standard_normal((N, K)).astype(np.float32) * 0.04

        xn = _rmsnorm(x, norm_raw, zero_centered=True)
        s = compute_smooth_scales(
            weights=[w_gate, w_up],
            act_absmax=np.max(np.abs(xn), axis=0),
            act_mean_sq=np.mean(xn * xn, axis=0),
            config=SmoothQuantConfig(mode="smoothquant", alpha=0.5, zero_centered_norm=True),
        )
        norm_folded = fold_norm_weight(norm_raw, s, zero_centered=True)
        wg_folded = fold_linear_weight(w_gate, s)
        wu_folded = fold_linear_weight(w_up, s)

        # Verify algebraic identity: norm' = (norm + 1) / s - 1
        np.testing.assert_allclose(norm_folded, (norm_raw + 1.0) / s - 1.0, rtol=1e-6, atol=1e-6)
        xn_folded = _rmsnorm(x, norm_folded, zero_centered=True)
        np.testing.assert_allclose(xn @ w_gate.T, xn_folded @ wg_folded.T, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(xn @ w_up.T, xn_folded @ wu_folded.T, rtol=1e-4, atol=1e-5)

        self.assertTrue(is_zero_centered_norm_family("muse_glimmer"))
        self.assertTrue(is_zero_centered_norm_family("gemma4"))
        self.assertFalse(is_zero_centered_norm_family("llama"))

    def test_hessian_transform_matches_exact_smoothed_covariance(self) -> None:
        rng = np.random.default_rng(7)
        T, K, N = 64, 32, 16
        X = rng.standard_normal((T, K)).astype(np.float32)
        X[:, 3] *= 15.0
        W = rng.standard_normal((N, K)).astype(np.float32) * 0.1
        H = (X.T @ X) / float(T)

        s = compute_smooth_scales(
            weights=[W],
            act_absmax=np.max(np.abs(X), axis=0),
            config=SmoothQuantConfig(mode="smoothquant", alpha=0.5),
        )
        X_s = X / s[None, :]
        H_exact = (X_s.T @ X_s) / float(T)
        H_xform = transform_hessian_for_smooth_scales(H, s)
        np.testing.assert_allclose(H_xform, H_exact, rtol=1e-5, atol=1e-5)

        # Verify GPTQ quadratic loss invariance: tr((dW') H' (dW')^T) == tr((dW) H (dW)^T)
        W_s = fold_linear_weight(W, s)
        Q_s = W_s + rng.standard_normal(W_s.shape).astype(np.float32) * 0.01
        dW_s = Q_s - W_s
        dW_eff = Q_s / s[None, :] - W
        loss_smoothed = float(np.sum((dW_s @ H_xform) * dW_s))
        loss_original = float(np.sum((dW_eff @ H) * dW_eff))
        self.assertAlmostEqual(loss_smoothed, loss_original, places=5)

    def test_sandwich_norm_resolution_skips_post_attention_layernorm(self) -> None:
        muse_keys = [
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.k_proj.weight",
            "model.language_model.layers.0.self_attn.v_proj.weight",
            "model.language_model.layers.0.self_attn.gate_proj.weight",
            "model.language_model.layers.0.self_attn.o_proj.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.mlp.up_proj.weight",
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.language_model.layers.0.post_feedforward_layernorm.weight",
        ]
        groups = resolve_layer_norm_groups(muse_keys)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0][0], "model.language_model.layers.0.input_layernorm.weight")
        self.assertEqual(groups[0][1], "attn_in")
        self.assertEqual(len(groups[0][2]), 4)  # q, k, v, gate (o_proj excluded)
        self.assertEqual(groups[1][0], "model.language_model.layers.0.pre_feedforward_layernorm.weight")
        self.assertEqual(groups[1][1], "ffn_in")
        self.assertEqual(len(groups[1][2]), 2)  # gate, up (down_proj excluded)

    def test_completeness_check_rejects_unscaled_sibling(self) -> None:
        with self.assertRaises(RuntimeError):
            validate_fold_group_completeness(
                "model.layers.0.",
                "input_layernorm",
                ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"],
                [
                    "model.layers.0.self_attn.q_proj.weight",
                    "model.layers.0.self_attn.k_proj.weight",
                    "model.layers.0.self_attn.v_proj.weight",
                ],
            )

    def test_switch_linear_3d_fold_and_stats_safetensors_loader(self) -> None:
        from safetensors.numpy import save_file

        rng = np.random.default_rng(99)
        W_3d = rng.standard_normal((8, 16, 32)).astype(np.float32)
        s = rng.uniform(0.5, 2.0, size=(32,)).astype(np.float32)
        folded = fold_linear_weight(W_3d, s)
        self.assertEqual(folded.shape, W_3d.shape)
        np.testing.assert_allclose(folded[3], W_3d[3] * s[None, :], rtol=1e-6)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stats.safetensors"
            save_file(
                {
                    "layers.0.attn_in.mean_sq": np.ones((32,), dtype=np.float32),
                    "layers.0.attn_in.absmax": np.full((32,), 4.0, dtype=np.float32),
                    "layers.0.ffn_in.second_moment": np.full((32,), 2.0, dtype=np.float32),
                },
                str(p),
            )
            stats = load_activation_stats(p)
            self.assertIn("layers.0.attn_in", stats)
            self.assertIn("mean_sq", stats["layers.0.attn_in"])
            self.assertIn("absmax", stats["layers.0.attn_in"])
            self.assertIn("mean_sq", stats["layers.0.ffn_in"])


if __name__ == "__main__":
    unittest.main()
