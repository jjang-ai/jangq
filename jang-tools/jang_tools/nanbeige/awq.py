"""AWQ salient-channel scaling for Nanbeige 4.x, with RMSNorm absorption.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-09.

AWQ multiplies a Linear's salient INPUT channels by ``s`` so the quantizer
spends its grid where the activations actually are. That only preserves the
layer's function if the incoming activation is divided by the same ``s``, which
needs a fold partner. Here the partner is the producing RMSNorm:

    input_layernorm          -> {q_proj, k_proj, v_proj}
    post_attention_layernorm -> {gate_proj, up_proj}

Nanbeige norms are **plain Llama RMSNorm with NO +1 shift**, so the absorption
is a straight division of the stored weight — none of the ``(stored + 1)/s - 1``
convention the qwen3_5 fold needs. Getting that convention wrong is silent, so
it is asserted per component rather than assumed
(``feedback_check_norm_convention_per_component``).

Why AWQ matters MORE for an MX bundle than for an affine one
------------------------------------------------------------
An MX group has no bias and no free scale: its exponent is a power of two
derived from the group's largest magnitude, and every other element in that
group of 32 is encoded relative to it. One outlier channel therefore costs
precision for the whole group. Flattening the channel magnitudes before
quantization is exactly the lever MX responds to, and unlike affine there is no
per-group bias to recover the lost range afterwards.

NOT folded — and one of these is specific to a looped transformer
------------------------------------------------------------------
  * ``o_proj``   — input is the attention output, no norm produces it.
  * ``down_proj`` — input is the SwiGLU product, no norm produces it.
  * ``lm_head``  — 🚨 its producer is ``model.norm``, which on this
    architecture runs at the end of **every loop**. Loop 0's norm output is
    loop 1's INPUT (it feeds ``layers.0.input_layernorm``), while loop 1's norm
    output feeds ``lm_head``. The same tensor therefore serves two different
    consumers in two different roles, and dividing it by an lm_head-derived
    ``s`` would silently corrupt the second loop's input. On a non-looped model
    this fold would be legal; here it is not. ``model.norm`` is never a fold
    site.

These are left to the allocator, which gives them the wider MX format instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# suffix of the fold-site norm -> the consumers reading its output
FOLD_GROUPS: dict[str, tuple[str, ...]] = {
    "input_layernorm": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "post_attention_layernorm": ("mlp.gate_proj", "mlp.up_proj"),
}

# statistic key produced by calibrate.py for each fold site
SITE_STAT = {
    "input_layernorm": "attn_in",
    "post_attention_layernorm": "ffn_in",
}

# Leaves that read something OTHER than a norm output. Used by the completeness
# check: if one of these ever appears as a consumer the fold is wrong.
NOT_NORM_FED = ("down_proj", "o_proj", "lm_head")


def load_stats(stats_dir: str | Path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file

    return load_file(str(Path(stats_dir) / "stats.safetensors"))


def build_scales(
    stats_dir: str | Path,
    n_layers: int,
    alpha: float = 0.25,
    statistic: str = "rms",
) -> tuple[dict[tuple[int, str], np.ndarray], dict]:
    """Per-(layer, fold-site) channel scale vectors, geometric-mean normalised.

    ``statistic`` selects which captured moment drives salience:
      ``rms``    — ``sqrt(E[x_c^2])`` (default; the smoother estimator)
      ``absmax`` — ``max|x_c|`` (the LFM2.5 statistic, outlier-dominated)

    Normalising to geometric mean 1 keeps the overall weight magnitude
    unchanged, so the fold cannot drift the norm's scale across layers.
    """
    stats = load_stats(stats_dir)
    scales: dict[tuple[int, str], np.ndarray] = {}
    report: dict = {"alpha": alpha, "statistic": statistic, "sites": {}}

    for layer in range(n_layers):
        for site, stat_name in SITE_STAT.items():
            key = f"layers.{layer}.{stat_name}"
            if statistic == "absmax":
                v = stats.get(f"{key}.absmax")
            else:
                ms = stats.get(f"{key}.mean_sq")
                v = None if ms is None else np.sqrt(np.maximum(ms, 0.0))
            if v is None:
                raise SystemExit(f"calibration has no statistic for {key}")

            v = v.astype(np.float64)
            floor = max(float(np.mean(v)) * 1e-4, 1e-12)
            s = np.power(np.maximum(v, floor), alpha)
            s /= np.exp(np.mean(np.log(s)))  # geometric mean 1
            scales[(layer, site)] = s.astype(np.float32)

            report["sites"].setdefault(
                site,
                {"count": 0, "s_min": float("inf"), "s_max": 0.0},
            )
            r = report["sites"][site]
            r["count"] += 1
            r["s_min"] = min(r["s_min"], float(s.min()))
            r["s_max"] = max(r["s_max"], float(s.max()))
    return scales, report


def consumer_site(tensor_name: str) -> tuple[int, str] | None:
    """(layer, fold-site) whose scale applies to this weight, or None.

    ``model.layers.7.self_attn.k_proj.weight`` -> ``(7, "input_layernorm")``
    """
    if not tensor_name.endswith(".weight"):
        return None
    body = tensor_name[: -len(".weight")]
    parts = body.split(".")
    if "layers" not in parts:
        return None
    layer = int(parts[parts.index("layers") + 1])
    tail = ".".join(parts[parts.index("layers") + 2 :])
    for site, consumers in FOLD_GROUPS.items():
        if tail in consumers:
            return (layer, site)
    return None


def fold_site(tensor_name: str) -> tuple[int, str] | None:
    """(layer, fold-site) if this tensor IS a fold-site norm, else None."""
    if not tensor_name.endswith(".weight"):
        return None
    body = tensor_name[: -len(".weight")]
    parts = body.split(".")
    if "layers" not in parts:
        return None
    leaf = parts[-1]
    if leaf not in FOLD_GROUPS:
        return None
    return (int(parts[parts.index("layers") + 1]), leaf)


def prove_fold_invariant(
    weight_before: np.ndarray,
    weight_after: np.ndarray,
    norm_before: np.ndarray,
    norm_after: np.ndarray,
) -> dict:
    """Check the fold is function-preserving, and that it actually did something.

    The layer computes ``(x_hat * norm) @ W.T``, so the quantity that must not
    move is the per-input-channel product ``norm[c] * W[:, c]``. Two failure
    modes are checked, because only testing the first passes vacuously when the
    fold silently did nothing (``feedback_calibrated_trio_mandatory``):

      1. the product is unchanged;
      2. the norm actually moved.
    """
    before = weight_before.astype(np.float64) * norm_before.astype(np.float64)[None, :]
    after = weight_after.astype(np.float64) * norm_after.astype(np.float64)[None, :]
    denom = np.maximum(np.abs(before).mean(), 1e-30)
    rel = float(np.abs(after - before).mean() / denom)
    moved = float(
        np.abs(norm_after.astype(np.float64) - norm_before.astype(np.float64)).max()
    )
    return {"product_rel_err": rel, "norm_max_abs_change": moved}


def write_report(out_dir: str | Path, report: dict) -> None:
    Path(out_dir, "awq_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
