"""MiniCPM5-2B -> JANG_8 / MXFP8 / JANG_8A bundles (mixed-mode, AWQ + GPTQ).

Created by Jinho Jang (eric@jangq.ai) — 2026-09-07.

MiniCPM5-2B (`openbmb/MiniCPM5-2B`, released 2026-09-06) is a **dense** Llama
decoder — 42 layers, GQA 16q/2kv x head_dim 128, hidden 2048, intermediate 6144,
SwiGLU, plain RMSNorm (**no +1 shift**), untied embeddings, vocab 130560,
rope_theta 5e6, 131072 max positions.  ``model_type`` is literally ``llama``, so
stock ``mlx_lm`` loads both the source and the output bundle with no custom code.

What this converter does that a plain ``mx.quantize`` pass does not
-----------------------------------------------------------------

**1. Mixed-mode bundles (the e8m0 lane).**  Every quantized module gets its own
``{"bits", "group_size", "mode"}`` entry in ``config.json``.  Stock mlx_lm
already honours this — ``load_model``'s ``class_predicate`` returns
``config["quantization"][path]`` verbatim and ``nn.quantize`` forwards it to
``to_quantized(**params)`` — so a bundle can carry ``mxfp8`` (e8m0 uint8 scales)
on the tensors that tolerate it and ``affine`` on the tensors that do not, with
no runtime changes and no sidecar.  This is proposal C of
``docs/research/2026-09-02-e8m0-matmul2d-stack-analysis.md``; the converter side
was the missing half.

**2. bfloat16 affine scales.**  MLX computes affine ``quantized_matmul`` at
``promote(x.dtype, result_type(scales, biases))``.  MiniCPM5-2B is bf16, so
float16 scales promote the whole matmul to float32 and disqualify the
fp16/bf16-gated fused kernels downstream — the measured ~3x decode class on
GLM-5.3.  ``AffineGridBF16`` stores bf16 and ``grids.scale_dtype_self_test``
asserts both byte-parity with ``mx.quantize`` and the absence of promotion.
The MX modes are structurally immune (uint8 scales cannot promote).

**3. The calibrated trio, on one capture** (``feedback_calibrated_trio_mandatory``):

  * **Hessian**  — ``H = E[x x^T]`` per activation group, used by GPTQ.
  * **imatrix**  — ``E[x_c^2]``; ``tr(H)`` scores where the bits go.
  * **AWQ**      — ``max|x|`` drives a function-preserving fold into the
                   producing RMSNorm.

AWQ fold sites and non-sites
----------------------------
Only two activations in this architecture have a *single* producing norm, which
is what a function-preserving fold requires:

  * ``attn_in``  <- ``input_layernorm``          -> folds into q/k/v
  * ``ffn_in``   <- ``post_attention_layernorm`` -> folds into gate/up

``o_proj`` and ``down_proj`` are **deliberately not folded**.  o_proj's input
channels are 4x tiles of v rows under 16q/2kv GQA, so a per-channel inverse
would need kv-head-tiled scale constraints; down_proj's input is the SwiGLU
product, and only the up (w3) side could carry an inverse because silu on the
gate side is nonlinear.  Both are left to imatrix + GPTQ.  This is the same
split LFM2.5 shipped.

The fold is ``W[:, j] *= s_j`` and ``norm.weight[j] /= s_j``.  MiniCPM5 uses
``nn.RMSNorm`` = ``mx.fast.rms_norm(x, weight, eps)`` — the **plain** convention
with no stored +1, verified in mlx_lm's llama module, so there is no
``(stored+1)/s - 1`` correction here (that form belongs to the Gemma/Qwen
families).  ``feedback_check_norm_convention_per_component`` says check it per
component rather than per family, so ``--verify-fold`` proves the invariant
numerically on real tensors and also proves the norm actually moved — a fold
that silently no-ops passes every output check vacuously.

Usage::

    python -m jang_tools.minicpm5.convert <src> <out> --profile JANG_8E \
        --calib <calib_dir> [--map bakeoff_map.json] [--awq-alpha 0.25] \
        [--no-gptq] [--verify-fold]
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
from jang_tools.minicpm5 import tool_parser
from jang_tools.minicpm5.bakeoff import TENSOR_ACT, arm_bpw, awq_scales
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
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
    "chat_template.jinja",
)

# A spec is (mode, bits, group_size).
Spec = tuple[str, int, int]

MXFP8: Spec = ("mxfp8", 8, 32)
AFF8_128: Spec = ("affine", 8, 128)
AFF8_64: Spec = ("affine", 8, 64)
AFF8_32: Spec = ("affine", 8, 32)
AFF6_64: Spec = ("affine", 6, 64)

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
#   JANG_8A — every quantizable tensor affine-8/gs64 bf16. The quality control arm.
#   JANG_8E — mixed: e8m0 where it is affordable, affine floors where it is not.
_ALL = list(TENSOR_ACT) + ["lm_head", "embed_tokens"]

PROFILES: dict[str, dict[str, Spec]] = {
    # JANG_8M = affine 8-bit, group_size 64 — the balanced rung and the shipped
    # standard, matching JANG_4M / JANG_6M. Same spec as the existing
    # OsaurusAI/Raptor-v0.5-8B-A1B-JANG_8 bundle.
    #
    # At 8 bits the letter cannot grade a CRITICAL-over-COMPRESS bit boost the
    # way it does at 2/3/4/6 bits — 8 is MLX's maximum affine width — so it
    # grades the one precision axis still open, the GROUP SIZE:
    #   S = gs128 (8.25 bpw)   M = gs64 (8.50 bpw)   L = gs32 (9.00 bpw)
    # The user-facing meaning is unchanged: S is tightest, L is best quality.
    "JANG_8M": {k: AFF8_64 for k in _ALL},
    # Size/quality rungs around it, kept for measurement, not for shipping.
    "JANG_8-gs128": {k: AFF8_128 for k in _ALL},
    "JANG_8-gs32": {k: AFF8_32 for k in _ALL},
    "MXFP8": {k: MXFP8 for k in _ALL},
    "JANG_8": {k: AFF8_64 for k in _ALL},    # alias for JANG_8M
    "JANG_8E": {
        # FFN is 75% of the non-embedding weight and the natural e8m0 lane.
        "mlp.gate_proj": MXFP8,
        "mlp.up_proj": MXFP8,
        "mlp.down_proj": MXFP8,
        # Attention is small (2 kv heads); an affine floor here costs almost
        # nothing in bytes and protects the most sensitive projections.
        "self_attn.q_proj": AFF8_64,
        "self_attn.k_proj": AFF8_64,
        "self_attn.v_proj": AFF8_64,
        "self_attn.o_proj": AFF8_64,
        # lm_head is 267M params sitting directly on the output distribution.
        "lm_head": AFF8_64,
        "embed_tokens": AFF8_64,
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
    rel = float(np.abs(after - before).max() / max(np.abs(before).max(), 1e-30))
    if rel > 1e-4:
        raise SystemExit(f"AWQ FOLD INVARIANT FAILED for {label}: rel err {rel:.3e}")
    moved = float(np.abs(s - 1.0).max())
    if moved < 1e-3:
        raise SystemExit(
            f"AWQ FOLD IS A NO-OP for {label}: max|s-1| = {moved:.3e}. The "
            "invariant check above would pass vacuously; refusing to claim AWQ."
        )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="jang_tools.minicpm5.convert")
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
    if config.get("model_type") != "llama":
        raise SystemExit(f"expected model_type=llama, got {config.get('model_type')!r}")
    if config.get("tie_word_embeddings"):
        raise SystemExit("expected untied embeddings (MiniCPM5-2B has tie_word_embeddings: false)")

    profile = dict(PROFILES[args.profile])
    overrides_map = load_map(args.map) if args.map else {}
    n_layers = int(config["num_hidden_layers"])

    print("=" * 78)
    print(f"  MiniCPM5-2B -> {args.profile}")
    print("=" * 78)
    print(f"  Source:   {src}")
    print(f"  Output:   {out}")
    print(f"  Arch:     {n_layers}L  hidden {config['hidden_size']}  ffn {config['intermediate_size']}")
    print(f"            {config['num_attention_heads']}q/{config['num_key_value_heads']}kv "
          f"x head_dim {config['head_dim']}   vocab {config['vocab_size']}")
    print(f"  RoPE:     theta {config['rope_theta']:.0f}   max_pos {config['max_position_embeddings']}")
    print(f"  Norm:     plain llama RMSNorm, NO +1 shift")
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
        if base.endswith("lm_head"):
            act_key = "lm_head_in"

        # AWQ fold (weight side).  embed_tokens is a lookup — never folded.
        s = folds.get(act_key) if act_key else None
        if s is not None and not base.endswith("embed_tokens"):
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
        # MiniCPM5-2B card: "Recommended sampling params: temperature=1.0, top_p=0.95"
        "temperature": float(gen_cfg.get("temperature", 1.0)),
        "top_p": float(gen_cfg.get("top_p", 0.95)),
        "do_sample": bool(gen_cfg.get("do_sample", True)),
        "source": "openbmb/MiniCPM5-2B model card + generation_config.json",
    }
    gen_cfg.update({
        "do_sample": sampling_defaults["do_sample"],
        "temperature": sampling_defaults["temperature"],
        "top_p": sampling_defaults["top_p"],
        "bos_token_id": config.get("bos_token_id", gen_cfg.get("bos_token_id")),
        "eos_token_id": eos_ids,
        "pad_token_id": config.get("pad_token_id", gen_cfg.get("pad_token_id")),
    })
    gen_cfg.pop("_from_model_config", None)
    (out / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")
    for k in ("temperature", "top_p", "do_sample"):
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
        "architecture": "llama_dense",
        "norm_convention": "llama_rmsnorm_no_plus_one",
        "scale_dtype": "bfloat16",
        "scale_dtype_reason": (
            "float16 affine scales promote quantized_matmul to float32 against "
            "bfloat16 activations and disqualify fused bf16 kernels downstream"
        ),
        "mixed_mode": len(modes_used) > 1,
        "modes": modes_used,
        "attention": {
            "type": "gqa",
            "n_heads": config["num_attention_heads"],
            "n_kv_heads": config["num_key_value_heads"],
            "head_dim": config["head_dim"],
        },
        "rope": {"type": "neox", "theta": config["rope_theta"], "dims": config["head_dim"]},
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
        "source_model": {"name": src.name, "architecture": "llama (minicpm5)"},
        "has_vision": False,
        "has_audio": False,
        # mlx_lm's _infer_tool_parser matches NONE of its built-in literals
        # against this template, so tool calls would be emitted as unparsed
        # assistant text with no error. Stamped so a runtime can wire the
        # parser from metadata instead of patching.
        "tool_calling": tool_parser.bundle_hint(),
        "chat": {
            "sampling_defaults": sampling_defaults,
            "eos_token_ids": eos_ids,
            "thinking": {
                "supported": True,
                "template_flag": "enable_thinking",
                "default": "model decides (template appends nothing unless the flag is set)",
            },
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
                "fold_sites": ["input_layernorm -> q/k/v", "post_attention_layernorm -> gate/up"],
                "not_folded": ["o_proj (kv-head-tiled input)", "down_proj (nonlinear gate side)",
                               "embed_tokens (lookup)"],
                "norms_moved": len(folded_norms),
            },
            "gptq": {
                "applied": not args.no_gptq,
                "objective": "||(deq(codes) - W) X^T||^2 on captured E[x x^T]",
                "guard": "best-of-RTN per tensor",
                "tensors_using_gptq": sum(1 for v in qat_report.values() if v.get("used") == "gptq"),
                "tensors_total": len(qat_report),
            },
            "imatrix": {"applied": True, "source": "E[x_c^2] from the same capture"},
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
