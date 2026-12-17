"""Spark-X2.5 -> JANG_8M / JANG_6M bundles (mixed-mode affine, AWQ + imatrix + GPTQ).

Created by Jinho Jang (eric@jangq.ai) — 2026-09-08.

Adapted from ``jang_tools.minicpm5.convert`` (2026-09-07), which supplies the
generic machinery this reuses unchanged: the grid emitters and GPTQ solver
(``jang_tools.minicpm5.grids``) and the AWQ scale formula
(``jang_tools.minicpm5.bakeoff.awq_scales``). What is Spark-specific is below.

Spark-X2.5-4B (``XHToken/Spark-X2.5-4B``, rev 5e10fcc0) is a **dense** decoder
with ``model_type=spark2_5``: 36 layers, hidden 2560, intermediate 10240, GQA
16q/4kv x head_dim 256, **gelu** gated MLP, plain RMSNorm (no +1 shift), TIED
embeddings, vocab 131072, mixed sliding/full attention 3:1 (window 512) with a
DIFFERENT rope per layer type. Nothing upstream can run it — mlx-lm has no
``spark2_5`` module — so the bundle is served by the MLX runtime vendored at
``vmlx_engine/models/spark2_5`` and registered under ``mlx_lm.models.spark2_5``.

What this converter does that a plain ``mx.quantize`` pass does not
-----------------------------------------------------------------

**1. It knows Spark's tensor names.** Attention is a FUSED ``q_k_v_proj``; the
output projection is ``out_proj``, not ``o_proj``; and the embedding tensor is
``model.embedding.weight``, not ``embed_tokens``. A converter keyed on the usual
llama names silently passes the embedding through at bf16 and mis-specs
attention. (The one community "MLX 8-bit" repack quantizes all of it flat,
``g_proj`` included.)

**2. The attention output gate is a passthrough tensor that still needs the
AWQ fold.** ``g_proj`` is (16, 2560) — 78 KB — and produces one sigmoid scalar
per head that multiplies the attention output before ``out_proj``. It has no
bits worth allocating, so it stays bf16. But it reads ``attn_in``, the SAME
activation the AWQ fold rescales, so folding ``s`` into ``input_layernorm``
without scaling ``g_proj`` by ``s`` leaves the gate reading a ``1/s``-scaled
input. That error is silent at load and shows only as a slightly wrong
attention output. The fold is applied and the count is asserted against
``n_layers``; a shortfall aborts.

**3. Tied embeddings make the embed tier the lm_head tier.** ``JANG_6M`` here
holds the embedding at 8 bits rather than the house 6, because a 6-bit embed on
a tied model is a 6-bit output projection over a 131072 vocab. ling3's JANG_6M
makes the same call; nanbeige keeps 6, but nanbeige is untied. Cost is ~84 MB.
``JANG_6M-embed6`` exists as the measurement arm so the choice can be tested.

**4. bfloat16 affine scales.** MLX computes affine ``quantized_matmul`` at
``promote(x.dtype, result_type(scales, biases))``. Spark is bf16, so float16
scales would promote the whole matmul to float32 and disqualify the fused
bf16-gated kernels downstream.

**5. The calibrated trio on one capture** (``feedback_calibrated_trio_mandatory``),
produced by ``jang_tools.spark25.calibrate``: Hessian ``E[x x^T]`` for GPTQ,
imatrix ``E[x_c^2]``, and AWQ ``max|x|``.

AWQ fold sites and non-sites
----------------------------
Only two activations have a *single* producing norm, which is what a
function-preserving fold requires:

  * ``attn_in`` <- ``input_layernorm``          -> folds into q_k_v_proj AND g_proj
  * ``ffn_in``  <- ``post_attention_layernorm`` -> folds into gate/up

``out_proj`` and ``down_proj`` are deliberately NOT folded: out_proj's input
channels are 4x tiles of v rows under 16q/4kv GQA, and down_proj's input is the
gated product whose gate side is nonlinear. Both are left to imatrix + GPTQ.
``model.embedding`` is a lookup and stays RTN.

The fold is ``W[:, j] *= s_j`` and ``norm.weight[j] /= s_j``. Spark uses the
plain RMSNorm convention with no stored +1 (verified against the source
modeling code, not assumed from the family), so there is no ``(stored+1)/s - 1``
correction here — that form belongs to the Gemma/Qwen families.
``--verify-fold`` proves the invariant numerically AND that the norm actually
moved, so the check cannot pass vacuously.

Bundle hygiene
--------------
``auto_map`` is dropped and the upstream ``.py`` files are not copied: the
bundle is served by the vendored runtime, and leaving them in makes every load
stop on transformers' interactive ``trust_remote_code`` prompt.

Usage::

    python -m jang_tools.spark25.convert <src> <out> --profile JANG_8M \
        --calib <calibrate.py output dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.capabilities import build_capabilities
from jang_tools.format.aligned_safetensors import (
    rewrite_aligned_safetensors,
    verify_safetensors_alignment,
)
from jang_tools.minicpm5.bakeoff import arm_bpw, awq_scales
from jang_tools.minicpm5.grids import (
    gptq_codes_h,
    hessian_factor,
    make_grid,
    pack_self_test,
    recon_err_h,
    scale_dtype_self_test,
)

MAX_SHARD = 4 * 1024**3

SIDECAR_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
    "chat_template.jinja",
)

# Spark's attention is a FUSED q_k_v_proj, so one entry covers q, k and v; the
# output projection is out_proj, not o_proj.
#
# ``self_attn.g_proj`` is deliberately ABSENT: at (n_heads, hidden) it is a
# bf16 passthrough tensor with no bits to allocate. It is NOT exempt from the
# AWQ fold though — it reads the SAME activation as q_k_v_proj, so a fold into
# input_layernorm must scale g_proj too or the per-head sigmoid gate silently
# shifts. That is handled explicitly in the convert loop, not here.
TENSOR_ACT = {
    "self_attn.q_k_v_proj": ("attn_in", "input_layernorm"),
    "self_attn.out_proj": ("o_in", None),
    "mlp.gate_proj": ("ffn_in", "post_attention_layernorm"),
    "mlp.up_proj": ("ffn_in", "post_attention_layernorm"),
    "mlp.down_proj": ("down_in", None),
}

# A spec is (mode, bits, group_size).
Spec = tuple[str, int, int]

MXFP8: Spec = ("mxfp8", 8, 32)
AFF8_128: Spec = ("affine", 8, 128)
AFF8_64: Spec = ("affine", 8, 64)
AFF8_32: Spec = ("affine", 8, 32)
AFF6_64: Spec = ("affine", 6, 64)
AFF5_64: Spec = ("affine", 5, 64)
AFF4_64: Spec = ("affine", 4, 64)

# ── The JANG_8 tier ───────────────────────────────────────────────────────
#
# The existing JANG profiles read (CRITICAL, IMPORTANT, COMPRESS) bit widths,
# where the profile NUMBER is the COMPRESS width and S/M/L is how much extra
# precision CRITICAL gets above it. At COMPRESS=8 that lever does not exist:
# **8 bits is MLX's maximum affine width**, so CRITICAL cannot be boosted above
# it and S/M/L has nothing to grade.
#
# The one precision axis still open at 8 bits is the GROUP SIZE — how many
# weights share a scale/bias pair — so that is what S/M/L grades here. Measured
# on this model's gate/up shape (6144, 2048), bf16 scales:
#
#     JANG_8S   gs128   8.25 bpw   nmse 6.29e-05
#     JANG_8M   gs64    8.50 bpw   nmse 5.47e-05
#     JANG_8L   gs32    9.00 bpw   nmse 4.32e-05
#
# JANG_8S is worth calling out: it is **exactly the same 8.25 bpw as MXFP8**
# (e8m0's 0.25 bpw uint8 scale equals a bf16 scale+bias shared over 128), and
# measures ~74x more accurate on the same tensor. That is the whole case for
# this tier over an e8m0 bundle, at identical size.
#
# JANG_8M is the recommended default.

# Built-in profiles.  ``JANG_8E`` is the *default* shape of the e8m0-max bundle
# and is expected to be replaced per-tensor by a measured map (``--map``); the
# built-in values are only the starting point, never the shipped claim.
#
#   MXFP8   — every quantizable tensor e8m0. The pure-speed control arm.
#   JANG_8M — every quantizable tensor affine-8/gs64 bf16. The quality control arm.
#   JANG_8E — mixed: e8m0 where it is affordable, affine floors where it is not.
# Tied embeddings: there is no lm_head tensor, and `model.embedding` doubles
# as the output projection.
_ALL = list(TENSOR_ACT) + ["embedding"]

PROFILES: dict[str, dict[str, Spec]] = {
    # JANG_8M — affine 8-bit / gs64 everywhere. 8 is MLX's maximum affine width,
    # so the letter grades the group size (S=gs128, M=gs64, L=gs32).
    "JANG_8M": {k: AFF8_64 for k in _ALL},
    "JANG_8S": {k: AFF8_128 for k in _ALL},
    "JANG_8L": {k: AFF8_32 for k in _ALL},
    # ── e8m0 arms ─────────────────────────────────────────────────────────
    # Requested 2026-09-08: "make jang8m use e8m0 wherever possible, as much as
    # possible".  MXFP8 is 8.25 bpw — e4m3fn bytes plus one uint8 e8m0 exponent
    # shared over 32 weights.  Every quantizable last-dim on this model
    # (2560/4096/6144/10240/131072) divides 32, so "wherever possible" is
    # literally every quantizable tensor; g_proj (16 out-channels, 78 KB total)
    # and the norms stay bf16 passthrough for the same reasons as in every other
    # profile — they are not quantized in ANY arm, so e8m0 cannot reach them.
    #
    # There is a measured prior AGAINST e8m0 at this width, and it is a reason to
    # measure rather than a reason to skip: the MiniCPM5-2B bake-off (2026-09-07,
    # same 8-bit class, same grid code) found e8m0 160-870x worse KL at +3% size,
    # and JANG_8S reaches the identical 8.25 bpw at ~74x lower nmse on this
    # model's gate/up shape.  So both arms get BUILT and KL-measured against the
    # bf16 source, and the numbers decide which one carries a shipping name.
    #
    # e8m0 is structurally immune to the fp16-scale->fp32 promotion trap (a uint8
    # exponent cannot promote), which is the one axis where it is unambiguously
    # ahead of an affine bundle with fp16 scales.  Ours are bf16, so that
    # advantage does not apply here — but it is why the mixed arm is worth having.
    "MXFP8": {k: MXFP8 for k in _ALL},
    # e8m0 everywhere it is affordable, with an affine floor on the one tensor
    # sitting directly on the output distribution: embeddings are TIED, so the
    # embedding tensor IS the 131072-wide lm_head.  Mixed-mode is safe because
    # every module carries an explicit per-module-path quantization entry.
    "JANG_8E": {**{k: MXFP8 for k in _ALL}, "embedding": AFF8_64},
    # JANG_6M — the house 6M shape is (attention 8, mlp 6, embed 6). Spark's
    # embeddings are TIED, so the embedding tensor is ALSO the output
    # projection: a 6-bit embed here is a 6-bit lm_head over a 131072 vocab,
    # which is the one tensor sitting directly on the output distribution.
    # ling3's JANG_6M already sets EMBED_BITS=8 for the same reason (nanbeige
    # keeps 6, but nanbeige is UNtied). Holding embed at 8 costs ~84 MB on this
    # model. The deviation is recorded in jang_config.quantization.tier_bits.
    "JANG_6M": {
        "self_attn.q_k_v_proj": AFF8_64,
        "self_attn.out_proj": AFF8_64,
        "mlp.gate_proj": AFF6_64,
        "mlp.up_proj": AFF6_64,
        "mlp.down_proj": AFF6_64,
        "embedding": AFF8_64,
    },
    # JANG_4M — the ~2.5 GB tier, allocated by measurement (Raptor 0.6 iteration 2,
    # 2026-09-30, held-out KL through the real runtime, 8 arms at 2.5-2.7 GB):
    #   gate/up 4 · down 5 · attention 5 · embed 6   2.45 GiB   KL 0.0861 / top-1 91.0%
    #   gate/up 4 · down 4 · attention 6 · embed 8   2.53 GiB   KL 0.1007 / 90.1%
    #   gate/up 4 · down 6 · attention 4 · embed 8   2.53 GiB   KL 0.1083 / 90.0%
    #   gate/up 4 · down 5 · attention 4 · embed 6   2.35 GiB   KL 0.1134 / 89.7%
    # Attention bits buy more than down_proj bits, and the balanced 4/5/5 plan
    # wins by 16% KL at identical size; the tied embed (= lm_head) at 6 costs ~2%
    # KL for 84 MB. 3-bit MLP is out (KL 0.34). The letter follows the house rule:
    # COMPRESS (gate/up) 4, CRITICAL (attention, down) +1, the output-facing
    # embed +2. The measured JANGH alternative (odd-cubic + H32 + GPTQ act-order)
    # sat 15% higher in KL at 2% fewer bytes; see runtime notes
    "JANG_4M": {
        "self_attn.q_k_v_proj": AFF5_64,
        "self_attn.out_proj": AFF5_64,
        "mlp.gate_proj": AFF4_64,
        "mlp.up_proj": AFF4_64,
        "mlp.down_proj": AFF5_64,
        "embedding": AFF6_64,
    },
    # Measurement arm only: the literal house 6M with a 6-bit tied embed. Kept
    # so the embed-bit choice can be measured rather than asserted.
    "JANG_6M-embed6": {
        "self_attn.q_k_v_proj": AFF8_64,
        "self_attn.out_proj": AFF8_64,
        "mlp.gate_proj": AFF6_64,
        "mlp.up_proj": AFF6_64,
        "mlp.down_proj": AFF6_64,
        "embedding": AFF6_64,
    },
}


def spec_for(name: str, profile: dict[str, Spec], overrides: dict[str, Spec]) -> Spec | None:
    """Resolve a source tensor name to its (mode, bits, group_size), or None to pass through."""
    if not name.endswith(".weight"):
        return None
    base = name[: -len(".weight")]
    if "norm" in base.lower():
        return None
    if base in overrides:                      # exact per-tensor measured override
        return overrides[base]
    for key, spec in profile.items():
        if base == key or base.endswith("." + key):
            return spec
    return None


def load_map(path: Path) -> dict[str, Spec]:
    """Read a measured per-tensor map.

    Format: ``{"model.layers.3.mlp.down_proj": {"mode": "affine", "bits": 8,
    "group_size": 64}, ...}`` — keys are source tensor names without ``.weight``.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Spec] = {}
    for k, v in raw.items():
        out[k] = (v["mode"], int(v["bits"]), int(v["group_size"]))
    return out


def verify_fold(W: np.ndarray, norm: np.ndarray, s: np.ndarray, label: str) -> None:
    """Prove the AWQ fold is function-preserving AND that it actually happened.

    ``feedback_calibrated_trio_mandatory``: a sign or direction error in the fold
    is silent.  Both halves are asserted — an unmoved norm would make the output
    check pass vacuously, which is the failure mode that ships.
    """
    rng = np.random.default_rng(0)
    xhat = rng.standard_normal((8, W.shape[1])).astype(np.float32)
    before = (xhat * norm[None, :]) @ W.T
    after = (xhat * (norm / s)[None, :]) @ (W * s[None, :]).T
    # FAIL CLOSED on non-finite values. `rel` below would be nan if either side
    # overflowed, and `nan > 1e-4` is False — the invariant check would PASS
    # silently on the exact input that breaks it. Measured on this model: all
    # 108 fold sites are finite (worst rel 5.2e-07), and the RuntimeWarnings
    # Accelerate raises here are spurious FPU status flags, not real overflow.
    # That is a reason to assert the distinction, not to assume it holds next time.
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        raise SystemExit(
            f"AWQ FOLD CHECK IS NON-FINITE for {label}: "
            f"before_finite={bool(np.isfinite(before).all())} "
            f"after_finite={bool(np.isfinite(after).all())} — the relative-error "
            "gate below cannot decide this, so it is not allowed to."
        )
    rel = float(np.abs(after - before).max() / max(np.abs(before).max(), 1e-30))
    if not np.isfinite(rel) or rel > 1e-4:
        raise SystemExit(f"AWQ FOLD INVARIANT FAILED for {label}: rel err {rel:.3e}")
    moved = float(np.abs(s - 1.0).max())
    if moved < 1e-3:
        raise SystemExit(
            f"AWQ FOLD IS A NO-OP for {label}: max|s-1| = {moved:.3e}. The "
            "invariant check above would pass vacuously; refusing to claim AWQ."
        )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="jang_tools.spark25.convert")
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--calib", type=Path, required=True, help="calibrate.py output directory")
    ap.add_argument("--map", type=Path, default=None, help="measured per-tensor spec map")
    ap.add_argument("--awq-alpha", type=float, default=0.25)
    ap.add_argument("--no-awq", action="store_true")
    ap.add_argument("--no-gptq", action="store_true")
    ap.add_argument("--verify-fold", action="store_true", default=True)
    ap.add_argument("--factor-cache", default=None,
                    help="directory for cached Cholesky factors, shared across arms")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    src, out = args.src.expanduser(), args.out.expanduser()
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "spark2_5":
        raise SystemExit(f"expected model_type=spark2_5, got {config.get('model_type')!r}")
    if not config.get("tie_word_embeddings"):
        raise SystemExit("expected TIED embeddings (Spark-X2.5 has tie_word_embeddings: true)")
    if config.get("hidden_act") != "gelu":
        raise SystemExit(f"expected hidden_act=gelu, got {config.get('hidden_act')!r}")

    profile = dict(PROFILES[args.profile])
    overrides_map = load_map(args.map) if args.map else {}
    n_layers = int(config["num_hidden_layers"])

    print("=" * 78)
    print(f"  {src.name} (spark2_5) -> {args.profile}")
    print("=" * 78)
    print(f"  Source:   {src}")
    print(f"  Output:   {out}")
    print(f"  Arch:     {n_layers}L  hidden {config['hidden_size']}  ffn {config['intermediate_size']}")
    print(f"            {config['num_attention_heads']}q/{config['num_key_value_heads']}kv "
          f"x head_dim {config['head_dim']}   vocab {config['vocab_size']}")
    rp = config.get("rope_parameters", {})
    print(f"  RoPE:     per layer_type — "
          f"full theta {rp.get('full_attention', {}).get('rope_theta')} "
          f"prf {rp.get('full_attention', {}).get('partial_rotary_factor')} | "
          f"sliding theta {rp.get('sliding_attention', {}).get('rope_theta')} "
          f"prf {rp.get('sliding_attention', {}).get('partial_rotary_factor')}")
    print(f"  Attn:     mixed SWA, window {config.get('sliding_window')}, "
          f"{sum(1 for x in config['layer_types'] if x == 'full_attention')} full / "
          f"{sum(1 for x in config['layer_types'] if x == 'sliding_attention')} sliding")
    print(f"  Norm:     plain RMSNorm, NO +1 shift   MLP act: gelu   embeddings TIED")
    print(f"  AWQ:      {'off' if args.no_awq else f'on (alpha={args.awq_alpha})'}   "
          f"GPTQ: {'off' if args.no_gptq else 'on'}   measured overrides: {len(overrides_map)}")

    # Grid emitters must be byte-identical to mx.quantize before anything is
    # written; a failed self-test aborts rather than silently shipping a
    # mismatched layout.
    pack_self_test()
    scale_dtype_self_test()

    # ── source + calibration ───────────────────────────────────────────────
    weights: dict[str, mx.array] = {}
    for f in sorted(src.glob("*.safetensors")):
        weights.update(mx.load(str(f)))
    if args.dry_run:
        # The dry run reports the allocation and the size it implies; it must not
        # need calibration, so it can be used to sanity-check a map before the
        # capture finishes.
        counts: dict[str, int] = {}
        bytes_total = 0
        for name, w in weights.items():
            spec = spec_for(name, profile, overrides_map)
            if spec is None:
                counts["passthrough"] = counts.get("passthrough", 0) + 1
                bytes_total += w.nbytes
                continue
            mode, bits, gs = spec
            k = f"{mode}-{bits}/gs{gs}"
            counts[k] = counts.get(k, 0) + 1
            bytes_total += int(w.size * arm_bpw(mode, bits, gs) / 8)
        print(json.dumps(counts, indent=2, sort_keys=True))
        print(f"  estimated bundle: {bytes_total/1024**3:.2f} GiB")
        return 0

    # With both AWQ and GPTQ off this is a plain RTN pass, which needs no
    # calibration at all — that is the runtime smoke path
    # (feedback_runtime_before_quant: prove the bundle loads and generates
    # before spending a capture on it). Any calibrated build requires the stats.
    need_calib = not (args.no_awq and args.no_gptq)
    stats: dict[str, mx.array] = {}
    hess: dict[str, mx.array] = {}
    if need_calib:
        stats = mx.load(str(args.calib / "stats.safetensors"))
        hess_path = args.calib / "hessians.safetensors"
        if not args.no_gptq:
            if not hess_path.exists():
                raise SystemExit(f"GPTQ requested but no Hessians at {hess_path}")
            hess = mx.load(str(hess_path))
    else:
        print("  [rtn-only] no calibration loaded — this is a smoke build, not shippable")

    out.mkdir(parents=True, exist_ok=True)
    for stale in list(out.glob("*.safetensors")) + list(out.glob("model.safetensors.index.json")):
        stale.unlink()

    # ── AWQ scales (computed up front so norms can be folded in place) ──────
    folds: dict[str, np.ndarray] = {}     # "layers.N.attn_in" -> s
    if not args.no_awq:
        for layer in range(n_layers):
            for group in ("attn_in", "ffn_in"):
                key = f"layers.{layer}.{group}.absmax"
                if key not in stats:
                    raise SystemExit(f"calibration is missing {key}")
                folds[f"layers.{layer}.{group}"] = awq_scales(
                    np.asarray(stats[key]), args.awq_alpha
                )

    NORM_OF = {"attn_in": "input_layernorm", "ffn_in": "post_attention_layernorm"}

    # ── convert ────────────────────────────────────────────────────────────
    shard_idx = 0
    shard: dict[str, mx.array] = {}
    shard_bytes = 0
    shard_map: dict[str, str] = {}
    quant_overrides: dict[str, dict] = {}
    qat_report: dict[str, dict] = {}
    factor_cache: dict = {}
    factor_dir: Path | None = None
    if args.factor_cache:
        factor_dir = Path(args.factor_cache).expanduser() / f"awq{args.awq_alpha}"
        if args.no_awq:
            factor_dir = Path(args.factor_cache).expanduser() / "noawq"
        factor_dir.mkdir(parents=True, exist_ok=True)
        print(f"  factor cache: {factor_dir}")
    n_quant = n_pass = 0
    folded_norms: set[str] = set()
    gated_folds: set[str] = set()

    def base_of(nm: str) -> str:
        return nm[: -len(".weight")] if nm.endswith(".weight") else nm
    t0 = time.time()

    def flush() -> None:
        nonlocal shard_idx, shard, shard_bytes
        if not shard:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}-of-XXXXX.safetensors"
        mx.save_safetensors(str(out / fname), shard)
        # safetensors does not promise an ordering that preserves each dtype's
        # natural alignment, and a U32 payload landing at offset % 4 != 0 costs
        # MLX/Metal a resident aligned COPY of the whole tensor at load. Every
        # shard is rewritten aligned as it is produced (container-only: bytes,
        # names, shapes, dtypes and metadata are unchanged).
        rewrite_aligned_safetensors(out / fname)
        for k in shard:
            shard_map[k] = fname
        print(f"    shard {shard_idx}: {len(shard)} tensors, {shard_bytes/1e9:.2f} GB", flush=True)
        shard, shard_bytes = {}, 0

    def add(name: str, arr: mx.array) -> None:
        nonlocal shard_bytes
        shard[name] = arr
        shard_bytes += arr.nbytes
        if shard_bytes >= MAX_SHARD:
            flush()

    # Norms first: fold the AWQ inverse in, then emit.  Doing this before the
    # weights keeps the two halves of each fold adjacent in the log.
    for name in sorted(weights):
        if "norm" not in name.lower():
            continue
        w = np.asarray(weights[name].astype(mx.float32))
        for group, norm_name in NORM_OF.items():
            if not name.endswith(f".{norm_name}.weight"):
                continue
            layer = name.split(".")[2]
            s = folds.get(f"layers.{layer}.{group}")
            if s is None:
                continue
            w = w / s
            folded_norms.add(name)
        add(name, mx.array(w).astype(mx.bfloat16))
        n_pass += 1

    order = sorted(k for k in weights if "norm" not in k.lower())
    for i, name in enumerate(order):
        spec = spec_for(name, profile, overrides_map)
        W_mx = weights[name]
        if spec is None or W_mx.ndim < 2:
            # g_proj stays bf16, but it reads attn_in — the SAME activation the
            # fold rescaled — so it must be scaled with the group or the
            # per-head sigmoid gate silently shifts. A passthrough tensor is
            # exempt from quantization, never from a function-preserving fold.
            if base_of(name).endswith("self_attn.g_proj") and folds:
                s = folds.get(f"layers.{name.split('.')[2]}.attn_in")
                if s is not None:
                    W_mx = mx.array(np.asarray(W_mx.astype(mx.float32)) * s[None, :])
                    gated_folds.add(name)
            add(name, W_mx.astype(mx.bfloat16))
            n_pass += 1
            continue

        mode, bits, gs = spec
        base = name[: -len(".weight")]
        leaf = base.split("model.")[-1]
        W = np.asarray(W_mx.astype(mx.float32))

        # Which captured activation feeds this tensor?
        act_key = None
        for suffix, (group, _norm) in TENSOR_ACT.items():
            if base.endswith(suffix):
                act_key = f"layers.{base.split('.')[2]}.{group}"
                break
        # AWQ fold (weight side).  embed_tokens is a lookup — never folded.
        s = folds.get(act_key) if act_key else None
        if s is not None and not base.endswith("embedding"):
            group = act_key.rsplit(".", 1)[-1]
            if args.verify_fold:
                norm_name = f"model.layers.{base.split('.')[2]}.{NORM_OF[group]}.weight"
                verify_fold(W, np.asarray(weights[norm_name].astype(mx.float32)), s, base)
            W = W * s[None, :]

        grid = make_grid(W, mode, gs, bits)
        H = None
        if not args.no_gptq and act_key and f"{act_key}.H" in hess:
            H = np.asarray(hess[f"{act_key}.H"], dtype=np.float32)
            if s is not None:
                inv = (1.0 / s).astype(np.float32)
                H = H * inv[:, None] * inv[None, :]

        if H is not None:
            # q/k/v share attn_in and gate/up share ffn_in, so the Cholesky
            # factor is identical across those tensors (the AWQ fold applies the
            # same s to the group's H). Cache it — the down_proj factor alone is
            # a 6144x6144 float64 inverse.
            # Evict when the layer changes: the cache only ever needs one
            # layer's four factors (~200 MB), never all 42 (~8.4 GB).
            lyr = act_key.split(".")[1] if act_key.startswith("layers.") else act_key
            if factor_cache.get("_layer") != lyr:
                factor_cache.clear()
                factor_cache["_layer"] = lyr
            if act_key not in factor_cache:
                # The factor depends only on (calibration, awq-alpha) — never on
                # the profile — so it is shared across every arm of the bake-off
                # via an on-disk cache. Rebuilding all 168 from scratch per
                # bundle would repeat 42 float64 inversions of a 6144x6144.
                U = None
                fp = factor_dir / f"{act_key}.npy" if factor_dir else None
                if fp is not None and fp.exists():
                    U = np.load(fp)
                if U is None:
                    U = hessian_factor(H, label=act_key, verbose=True)
                    if fp is not None and U is not None:
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        np.save(fp, U)
                factor_cache[act_key] = U
            U = factor_cache[act_key]
            codes, st = gptq_codes_h(W, grid, H, label=leaf, verbose=False, factor=U)
            qat_report[leaf] = st
        else:
            codes = grid.rtn_codes(W)
            qat_report[leaf] = {"used": "rtn", "reason": "no captured Hessian"}

        for k, v in grid.emit(base, codes).items():
            add(k, v if isinstance(v, mx.array) else mx.array(v))
        # KEY MUST BE THE LIVE MODULE PATH. mlx_lm's class_predicate looks up
        # `config["quantization"][p]` where p is the module path in the model
        # tree ("model.layers.0.mlp.gate_proj", "lm_head") — which is exactly the
        # source tensor name minus ".weight". Keying on anything else silently
        # matches nothing and every module falls back to the top-level default:
        # a mixed-mode bundle then loads entirely in one mode.
        quant_overrides[base] = {"group_size": gs, "bits": bits, "mode": mode}
        n_quant += 1
        del W, grid, codes, H
        if (i + 1) % 20 == 0:
            gc.collect()
            mx.clear_cache()
            print(
                f"  [{i+1}/{len(order)}] {leaf}  {mode}-{bits}/gs{gs}  "
                f"{time.time()-t0:.0f}s",
                flush=True,
            )

    flush()

    if not args.no_awq and len(folded_norms) != 2 * n_layers:
        raise SystemExit(
            f"AWQ claimed but only {len(folded_norms)} of {2*n_layers} norms moved"
        )
    # The gate-side half of the attn_in fold. Missing it is silent at load and
    # only shows as a slightly-wrong attention output, so it fails closed.
    if not args.no_awq and len(gated_folds) != n_layers:
        raise SystemExit(
            f"AWQ folded input_layernorm on {len(folded_norms)} sites but scaled "
            f"g_proj on only {len(gated_folds)} of {n_layers} layers; the "
            "per-head attention gate would be left mis-scaled"
        )

    # ── finalize shards ────────────────────────────────────────────────────
    for idx in range(1, shard_idx + 1):
        (out / f"model-{idx:05d}-of-XXXXX.safetensors").rename(
            out / f"model-{idx:05d}-of-{shard_idx:05d}.safetensors"
        )
    shard_map = {k: v.replace("XXXXX", f"{shard_idx:05d}") for k, v in shard_map.items()}
    total_size = sum((out / f).stat().st_size for f in set(shard_map.values()))
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"format": "jang_mixed", "total_size": total_size},
             "weight_map": shard_map},
            indent=2,
        ),
        encoding="utf-8",
    )

    # ── alignment gate: fail closed, never ship a misaligned bundle ────────
    misaligned_total = 0
    for f in sorted(out.glob("*.safetensors")):
        n, bad = verify_safetensors_alignment(f)
        misaligned_total += bad
        print(f"  [align] {f.name}: {n} tensors, {bad} misaligned")
    if misaligned_total:
        raise SystemExit(
            f"refusing to ship: {misaligned_total} misaligned tensor payloads remain"
        )

    for fname in SIDECAR_FILES:
        if (src / fname).exists():
            shutil.copy2(src / fname, out / fname)
    if not (out / "chat_template.jinja").exists():
        tok_cfg = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
        tmpl = tok_cfg.get("chat_template")
        if not (isinstance(tmpl, str) and tmpl.strip()):
            raise SystemExit("no chat_template in source")
        (out / "chat_template.jinja").write_text(tmpl, encoding="utf-8")

    # ── generation_config.json: the card's recommended sampling, verbatim ──
    # feedback_sampling_defaults_two_file_contract: generation_config.json and
    # jang_config.chat.sampling_defaults are TWO declarations of one fact and
    # must agree. They are derived from one dict here and then asserted equal,
    # so they cannot drift.
    gen_cfg = json.loads((src / "generation_config.json").read_text(encoding="utf-8"))
    eos_ids = gen_cfg.get("eos_token_id", config.get("eos_token_id"))
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    sampling_defaults = {
        # Spark-X2.5 card: "The recommended sampling parameters for Spark-X2.5
        # are temperature=1.0, top_p=0.95, and top_k=-1" (all benchmarks were
        # run in thinking mode). top_k=-1 means "no truncation" — the full-vocab
        # sort path, which is a measured ~30% of decode, so it is stamped
        # explicitly rather than left to a client default.
        "temperature": float(gen_cfg.get("temperature", 1.0)),
        "top_p": float(gen_cfg.get("top_p", 0.95)),
        "top_k": int(gen_cfg.get("top_k", -1)),
        "do_sample": bool(gen_cfg.get("do_sample", True)),
        "source": "XHToken/Spark-X2.5-4B model card + generation_config.json",
    }
    gen_cfg.update({
        "do_sample": sampling_defaults["do_sample"],
        "temperature": sampling_defaults["temperature"],
        "top_p": sampling_defaults["top_p"],
        "top_k": sampling_defaults["top_k"],
        "bos_token_id": config.get("bos_token_id", gen_cfg.get("bos_token_id")),
        "eos_token_id": eos_ids,
        "pad_token_id": config.get("pad_token_id", gen_cfg.get("pad_token_id")),
    })
    gen_cfg.pop("_from_model_config", None)
    (out / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")
    for k in ("temperature", "top_p", "top_k", "do_sample"):
        if gen_cfg[k] != sampling_defaults[k]:
            raise SystemExit(f"sampling contract broken: generation_config.{k} != jang_config {k}")

    # ── config.json: per-module quantization is the whole mixed-mode contract ──
    modes_used = sorted({v["mode"] for v in quant_overrides.values()})
    config.pop("quantization_config", None)
    config.pop("auto_map", None)
    config["weight_format"] = "jang_mixed" if len(modes_used) > 1 else modes_used[0]
    # The top-level default is the most common spec; every module also carries an
    # explicit entry, so the loader never has to infer a shape.
    common = max(
        {(v["mode"], v["bits"], v["group_size"]) for v in quant_overrides.values()},
        key=lambda sp: sum(1 for v in quant_overrides.values()
                           if (v["mode"], v["bits"], v["group_size"]) == sp),
    )
    quant_block: dict = {"group_size": common[2], "bits": common[1], "mode": common[0]}
    quant_block.update(quant_overrides)
    config["quantization"] = quant_block
    config["jang_runtime"] = {
        "architecture": "spark2_5_dense",
        "runtime_module": "mlx_lm.models.spark2_5 (vendored by vMLX)",
        "norm_convention": "llama_rmsnorm_no_plus_one",
        "scale_dtype": "bfloat16",
        "scale_dtype_reason": (
            "float16 affine scales promote quantized_matmul to float32 against "
            "bfloat16 activations and disqualify fused bf16 kernels downstream"
        ),
        "mixed_mode": len(modes_used) > 1,
        "modes": modes_used,
        "attention": {
            "type": "gqa_mixed_swa",
            "n_heads": config["num_attention_heads"],
            "n_kv_heads": config["num_key_value_heads"],
            "head_dim": config["head_dim"],
            "fused_qkv": True,
            "out_proj_name": "out_proj",
            "headwise_output_gate": {
                "proj": "g_proj",
                "act": config.get("gate_attn_act_mode", "sigmoid"),
                "quantized": False,
                "reason": "per-head scalar gate on every attention output; bf16 passthrough",
            },
            "sliding_window": config.get("sliding_window"),
            "layer_types": "3 sliding : 1 full, repeating",
        },
        # One rope per LAYER TYPE, with different theta AND different partial
        # rotary factors. A single-rope assumption is silently wrong here.
        "rope": {
            "type": "neox_partial_per_layer_type",
            "full_attention": config["rope_parameters"]["full_attention"],
            "sliding_attention": config["rope_parameters"]["sliding_attention"],
            "head_dim": config["head_dim"],
        },
        "mlp_act": config["hidden_act"],
        "tie_word_embeddings": True,
        "embedding_tensor": "model.embedding.weight",
    }
    caps = build_capabilities({}, config, out)
    if caps is not None:
        config["capabilities"] = caps
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    bpw = total_size * 8 / sum(int(np.prod(w.shape)) for w in weights.values())
    jang_config = {
        "version": 2,
        "weight_format": config["weight_format"],
        "profile": args.profile,
        "source_model": {
            "name": src.name,
            "architecture": "spark2_5",
            "repo": "XHToken/Spark-X2.5-4B",
            "revision": config.get("_source_revision", "5e10fcc0286756aebf7c41dc52c1e42d95c70281"),
            "note": (
                "exact source revision this bundle was quantized from. The "
                "upstream remote code targets transformers 4.57.1 and produces "
                "degenerate output under 5.7.0; this bundle carries no "
                "auto_map and is served by the vendored MLX runtime instead."
            ),
        },
        "has_vision": False,
        "has_audio": False,
        # Upstream's serving docs name the parser `spark25`. vMLX registers that
        # name onto Glm47ToolParser, whose regexes were verified against this
        # template's real output (single and back-to-back, no newlines).
        "tool_calling": {
            "dialect": "spark25",
            "parser": "spark25",
            "call_format": "xml_args",
            "tool_call_start": "<tool_call>",
            "tool_call_end": "</tool_call>",
            "arg_frame": "<arg_key>K</arg_key><arg_value>V</arg_value>",
            "newline_separated": False,
            "tools_in_system_block": True,
            "note": (
                "tools are rendered into the FIRST system block, so adding or "
                "removing a tool rewrites the prompt prefix and forces a full "
                "re-prefill; it is not a suffix-only change."
            ),
        },
        "chat": {
            "sampling_defaults": sampling_defaults,
            "eos_token_ids": eos_ids,
            "reasoning": {
                "supported": True,
                "parser": "qwen3",
                "default_enabled": True,
                "default_mode": "think",
                "modes": ["think", "no_think"],
                "template_flag": "enable_thinking",
                "note": (
                    "the generation prompt ENDS with `<|Bot|><think>` when "
                    "thinking is on and `<|Bot|></think>` when off, so the "
                    "think rail opens in the prompt — a parser that waits for a "
                    "literal <think> in the OUTPUT stream sees none."
                ),
            },
            "thinking": {
                "supported": True,
                "template_flag": "enable_thinking",
                "default": "on (template defaults enable_thinking to true)",
            },
            "template_kwargs_defaults": {"enable_thinking": True},
        },
        "quantization": {
            "method": config["weight_format"],
            "quantization_backend": "mx.quantize",
            "modes": modes_used,
            "scale_dtype": "bfloat16",
            "norm_convention": "llama_rmsnorm_no_plus_one",
            "awq": {
                "applied": not args.no_awq,
                "alpha": args.awq_alpha,
                "statistic": "max|x| per input channel, geomean-normalized, clipped [0.5, 2.0]",
                "fold_sites": [
                    "input_layernorm -> q_k_v_proj (fused) AND g_proj",
                    "post_attention_layernorm -> gate/up",
                ],
                "not_folded": ["out_proj (kv-head-tiled input)",
                               "down_proj (nonlinear gate side)",
                               "model.embedding (lookup)"],
                "norms_moved": len(folded_norms),
                "gate_projections_scaled": len(gated_folds),
            },
            "gptq": {
                "applied": not args.no_gptq,
                "objective": "||(deq(codes) - W) X^T||^2 on captured E[x x^T]",
                "guard": "best-of-RTN per tensor",
                "tensors_using_gptq": sum(1 for v in qat_report.values() if v.get("used") == "gptq"),
                "tensors_total": len(qat_report),
            },
            # The imatrix is E[x_c^2] per input channel. It is NOT applied here
            # as a standalone per-channel reweight: it enters the build as
            # diag(H) inside the GPTQ objective, whose H = E[x x^T] is a strict
            # superset of its own diagonal. So the claim is conditioned on GPTQ
            # actually running with a loaded Hessian. The unconditional
            # `"applied": True` this replaces stamped true on the RTN smoke
            # bundle, which loaded no calibration at all.
            "imatrix": {
                "applied": bool(not args.no_gptq and hess),
                "form": "diag(H) = E[x_c^2], same capture",
                "consumed_by": "GPTQ objective (full E[x x^T], not the diagonal alone)",
                "standalone_reweight": False,
                "captured": bool(stats),
            },
            "tier_bits": {
                k: {"mode": v[0], "bits": v[1], "group_size": v[2]}
                for k, v in sorted(profile.items())
            },
            "tied_embedding_note": (
                "embeddings are tied, so the embedding tier is also the output "
                "projection tier"
            ),
            "per_module_override_count": len(quant_overrides),
            "quantized_tensor_count": n_quant,
            "passthrough_tensor_count": n_pass,
        },
        "runtime": {
            "total_weight_bytes": total_size,
            "total_weight_gb": round(total_size / (1024**3), 2),
            "bits_per_weight": round(bpw, 3),
        },
    }
    caps = build_capabilities(jang_config, config, out)
    if caps is not None:
        jang_config["capabilities"] = caps
    (out / "jang_config.json").write_text(json.dumps(jang_config, indent=2), encoding="utf-8")
    (out / "qat_report.json").write_text(json.dumps(qat_report, indent=2), encoding="utf-8")

    n_gptq = sum(1 for v in qat_report.values() if v.get("used") == "gptq")
    print(f"\n  quantized {n_quant}, passed through {n_pass}")
    print(f"  modes: {modes_used}   per-module entries: {len(quant_overrides)}")
    print(f"  AWQ norms moved: {len(folded_norms)}/{2*n_layers}")
    print(f"  GPTQ shipped on {n_gptq}/{len(qat_report)} tensors (rest kept RTN by the guard)")
    print(f"  total: {total_size/1024**3:.2f} GiB   {bpw:.3f} bits/weight")
    print(f"  elapsed: {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
