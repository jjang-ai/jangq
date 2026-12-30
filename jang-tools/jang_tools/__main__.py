"""
JANG Tools CLI — Mixed-Precision Importance Quantization for Apple Silicon
Created by Jinho Jang (eric@jangq.ai)
"""

import argparse
import json
import sys
import time

from . import __version__
from .progress import ProgressEmitter, make_noop

BANNER = f"""
  ╔══════════════════════════════════════════════════════╗
  ║  JANG Tools v{__version__:<43s}║
  ║  Mixed-Precision Importance Quantization             ║
  ║  for Apple Silicon                                   ║
  ║                                                      ║
  ║  Created by Jinho Jang (eric@jangq.ai)                ║
  ╚══════════════════════════════════════════════════════╝
"""


def _print_v2_summary(summary):
    print(f"  Format: {summary['format_name']}")
    if summary["whole_model_bpw"] is not None:
        print(f"  Whole-model bits per weight: {summary['whole_model_bpw']}")
    print(f"  Shards: {summary['shards']}, tensors: {summary['tensors']:,}")
    for kind, count in summary["quantized_modules"].items():
        print(f"  {kind} modules: {count:,}")
    print(f"  Size: {summary['tensor_gib']} GiB")


def cmd_inspect(args):
    """Inspect a JANG model — show bit allocation, quality metrics, size."""
    from .format.reader import is_jang_model, load_jang_model
    from .format.v2_check import check_v2_bundle, is_v2_bundle

    if is_jang_model(args.model) and is_v2_bundle(args.model):
        summary, problems = check_v2_bundle(args.model)
        print(f"\n  Model: {args.model}")
        _print_v2_summary(summary)
        for problem in problems:
            print(f"  WARNING: {problem}")
        print()
        return

    model = load_jang_model(args.model)
    summary = model.summary()

    print(f"\n  Model: {summary['source_model']}")
    print(f"  Target bits: {summary['target_bits']}")
    print(f"  Actual bits: {summary['actual_bits']}")
    print(f"  Block size: {summary['block_size']}")
    print(f"  Total blocks: {summary['total_blocks']:,}")
    print(f"  Weight tensors: {summary['total_weight_names']}")
    print(f"  Total size: {summary['total_qweight_gb']} GB")
    print()
    print("  Bit allocation:")
    for bw, info in summary["histogram"].items():
        bar = "█" * int(info["percent"] / 2)
        print(f"    {bw:>5s}: {info['count']:>8,} blocks ({info['percent']:>5.1f}%) {bar}")
    print()

    # Show quality metrics if available
    metrics = model.jang_config.get("quality_metrics", {})
    if metrics:
        print("  Quality metrics:")
        for key, val in metrics.items():
            print(f"    {key}: {val}")
        print()


def cmd_validate(args):
    """Validate a JANG model directory."""
    from .format.reader import is_jang_model, load_jang_model
    from .format.v2_check import check_v2_bundle, is_v2_bundle

    path = args.model
    if not is_jang_model(path):
        print(f"  ERROR: {path} is not a valid JANG model directory")
        sys.exit(1)

    try:
        if is_v2_bundle(path):
            summary, problems = check_v2_bundle(path)
            if problems:
                for problem in problems:
                    print(f"  ERROR: {problem}")
                sys.exit(1)
            print(f"  VALID: {path}")
            _print_v2_summary(summary)
            return
        model = load_jang_model(path)
        summary = model.summary()
        print(f"  VALID: {path}")
        print(f"  Source: {summary['source_model']}")
        print(f"  Bits: {summary['actual_bits']}")
        print(f"  Blocks: {summary['total_blocks']:,}")
        print(f"  Size: {summary['total_qweight_gb']} GB")
    except Exception as e:
        print(f"  ERROR: {e}")
        sys.exit(1)


def cmd_estimate(args):
    """Estimate JANG model size for a given parameter count and bit width."""
    from .format.spec import estimate_model_size

    # Parse parameter count (e.g., "70B", "14B", "7B")
    param_str = args.params.upper().replace(",", "")
    multipliers = {"B": 1e9, "M": 1e6, "K": 1e3}
    for suffix, mult in multipliers.items():
        if param_str.endswith(suffix):
            num_params = int(float(param_str[:-1]) * mult)
            break
    else:
        num_params = int(param_str)

    print(f"\n  Model: {args.params} parameters")
    print(f"  {'Profile':<12s} {'Nominal':>8s} {'Effective':>10s} {'Size (GB)':>10s}")
    print(f"  {'─' * 42}")

    for target in [2.0, 2.5, 3.0, 4.0, 6.0, 8.0]:
        info = estimate_model_size(num_params, target)
        print(
            f"  JANG-{target:<5.1f}  {info['nominal_bits']:>7.1f}b  "
            f"{info['effective_bits']:>9.2f}b  {info['weight_gb']:>9.1f}"
        )
    print()


def cmd_upgrade(args):
    """Upgrade a JANG v1 model to v2 format (MLX-native, instant load)."""
    try:
        from .loader import upgrade_v1_to_v2, is_jang_model, _is_v2_model
    except ImportError:
        print("  ERROR: 'jang upgrade' requires MLX (Apple Silicon only).")
        print("  Install with: pip install 'jang[mlx]'")
        sys.exit(1)
    from pathlib import Path

    path = Path(args.model)
    if not is_jang_model(path):
        print(f"  ERROR: {path} is not a JANG model directory")
        sys.exit(1)

    if _is_v2_model(path):
        print(f"  Already v2 format — loads instantly via mx.load() mmap")
        return

    upgrade_v1_to_v2(path)


def cmd_profile(args):
    """Collect expert routing profile for TurboSmelt SSD inference."""
    from .routing_profile import collect_routing_profile

    result = collect_routing_profile(
        model_path=args.model,
        output_path=args.output,
        n_samples=args.samples,
        seq_len=args.seq_len,
    )

    print(f"\n  Routing profile saved: {result['file']}")
    print(f"  Size: {result['size_mb']} MB")
    print(f"  Tokens profiled: {result['n_calibration_tokens']:,}")
    print(f"  MoE layers: {result['n_moe_layers']}")


def cmd_families(args):
    """List supported model families or inspect a checkpoint's resolved family contract."""
    from .pipeline.families import SUPPORTED_FAMILIES, detect_family

    if args.model:
        spec = detect_family(args.model)
        if args.json:
            print(json.dumps(spec.to_dict(), indent=2))
            return
        print(f"\n  Family:      {spec.family} ({spec.display_name})")
        print(f"  Model type:  {spec.model_type}")
        print(f"  Layers:      {spec.num_layers}, Hidden: {spec.hidden_size}, Experts: {spec.num_experts} (top-{spec.num_experts_per_tok})")
        print(f"  Features:    MoE={spec.is_moe}, HybridSSM/GDN={spec.is_hybrid_ssm_or_linear}, MLA={spec.has_mla}, "
              f"Indexer={spec.has_indexer}, mHC={spec.has_mhc}, PLE/Engram={spec.has_ple_or_engram}, "
              f"Vision={spec.has_vision}, Audio={spec.has_audio}, MTP={spec.has_mtp}")
        print(f"  Norms/Fold:  zero_centered={spec.is_zero_centered_norm}, sandwich={spec.has_sandwich_norm}, "
              f"gateless_relu2={spec.is_gateless_relu2}, up_down_fold={spec.supports_up_down_fold}")
        print(f"  Notes:       {spec.notes}\n")
        return

    if args.json:
        print(json.dumps(list(SUPPORTED_FAMILIES), indent=2))
        return
    print(f"\n  Supported model families ({len(SUPPORTED_FAMILIES)}):")
    for row in SUPPORTED_FAMILIES:
        print(f"    {row['family']:<15s}  {row['modes']:<28s}  {row['models']}")
    print()


def cmd_plan(args):
    """Plan optimal all-component JANGHT / JANGH / JANG allocation from checkpoint headers."""
    from pathlib import Path
    from .pipeline.janght_builder import plan_model_janght

    plan = plan_model_janght(
        args.model,
        target_bpw=args.target_bpw,
        target_gib=args.target_gib,
        mode=args.mode,
        allow_v2_fractional=args.v2_fractional,
        allow_dense_jangt=args.allow_dense_jangt,
        preserve_fp4_int8=bool(getattr(args, "preserve_fp4_int8", False)),
        cuda_tp=int(getattr(args, "cuda_tp", 1)),
    )
    if args.out:
        Path(args.out).write_text(json.dumps(plan, indent=2) + "\n")
    summary = {k: v for k, v in plan.items() if k not in ("tensor_specs", "unit_choices")}
    if args.json:
        print(json.dumps(summary, indent=2))
        return
    fam = plan["family"]
    print(f"\n  Family:           {fam['family']} ({fam['display_name']})")
    print(f"  Canonical tag:    {plan['canonical_tag']}  (mode={plan['mode']}, v2_fractional={plan['allow_v2_fractional']})")
    print(f"  Whole-model bpw:  {plan['whole_model_bpw']:.3f} bpw  (resident={plan['resident_gib']:.3f} GiB)")
    if plan["excluded_ple_bytes"] > 0:
        print(f"  SSD PLE/Engram:   {plan['excluded_ple_gib']:.3f} GiB  (isolated shards, excluded from whole-model bpw)")
    if plan["excluded_drafter_bytes"] > 0:
        print(f"  Drafter/MTP:      {plan['excluded_drafter_gib']:.3f} GiB  (excluded from whole-model bpw)")
    print(f"  Total disk size:  {plan['total_disk_gib']:.3f} GiB")
    print(f"  Predicted KL:     {plan['predicted_kl_proxy']:.6f}")
    print("  Unit histogram:")
    for k, cnt in plan["histogram"].items():
        print(f"    {k:<32s}  {cnt:>4d} units")
    if args.out:
        print(f"  Saved plan -> {args.out}")
    print()


def _run_universal_convert(args, *, fixed_mode: str | None = None):
    """Shared executor for ``jang janght``, ``jang jangh``, and ``jang affine``."""
    import os
    from pathlib import Path
    from .pipeline.janght_builder import convert_model_janght, plan_model_janght

    mode = fixed_mode or getattr(args, "mode", "janght")
    default_bpw = 4.0 if mode == "affine" else (2.5 if mode == "jangh" else None)
    target_bpw = args.target_bpw if args.target_bpw is not None else default_bpw

    _comp_overrides = {
        k: v
        for k, v in {
            "gate_up_spec": getattr(args, "gate_up_spec", None),
            "gate_spec": getattr(args, "gate_spec", None),
            "up_spec": getattr(args, "up_spec", None),
            "down_spec": getattr(args, "down_spec", None),
            "attn_bits": getattr(args, "attn_bits", None),
            "shared_expert_bits": getattr(args, "shared_expert_bits", None),
            "embed_bits": getattr(args, "embed_bits", None),
            "lm_head_bits": getattr(args, "lm_head_bits", None),
            "vision_mode": getattr(args, "vision_mode", "auto"),
            "mtp_mode": getattr(args, "mtp_mode", "preserve"),
            "ple_mode": getattr(args, "ple_mode", "auto"),
        }.items()
        if v is not None
    }
    plan = (
        json.loads(Path(args.plan).read_text())
        if getattr(args, "plan", None)
        else plan_model_janght(
            args.model,
            target_bpw=target_bpw,
            target_gib=args.target_gib,
            mode=mode,
            allow_v2_fractional=bool(getattr(args, "v2_fractional", False)),
            allow_dense_jangt=bool(getattr(args, "allow_dense_jangt", False)),
            preserve_fp4_int8=bool(getattr(args, "preserve_fp4_int8", False)),
            cuda_tp=int(getattr(args, "cuda_tp", 1)),
            component_overrides=_comp_overrides or None,
        )
    )

    if plan.get("clamped_to_min_feasible"):
        print(
            f"  WARNING: the requested size is below the smallest allowed mix; building {plan['whole_model_bpw']:.2f} bpw "
            f"({plan['resident_gib']:.2f} GiB) instead",
            file=sys.stderr,
        )

    # Optional explicit --bits override for `jang jangh` (forces all MLP/expert units to jh{bits})
    force_jh_bits = getattr(args, "bits", None)
    if mode == "jangh" and force_jh_bits is not None:
        from .pipeline.families import classify_tensor_role, detect_family
        fam = detect_family(args.model)
        for k in list(plan["tensor_specs"]):
            role, _ = classify_tensor_role(k, fam)
            if role in ("routed_gu", "routed_dn", "dense_gu", "dense_dn") and plan["tensor_specs"][k].get("mode") != "keep":
                plan["tensor_specs"][k] = {"mode": "jangtq2", "bits": int(force_jh_bits), "rotation": "hadamard32"}

    output = args.output
    if not output:
        name = os.path.basename(args.model.rstrip("/"))
        for suffix in ("-BF16", "-bf16", "-FP16", "-fp16"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        tag = f"JANGH{force_jh_bits}" if (mode == "jangh" and force_jh_bits is not None) else plan["canonical_tag"]
        output = f"{name}-{tag}"

    res = convert_model_janght(
        args.model,
        output,
        plan,
        device=args.device,
        page_align=args.page_align,
        shard_gib=args.shard_gib,
        hessian_dir=getattr(args, "hessians", None),
        smoothquant_stats=getattr(args, "smoothquant_stats", None),
        smoothquant_alpha=float(getattr(args, "smoothquant_alpha", 0.5)),
        smoothquant_mode=str(getattr(args, "smoothquant_mode", "smoothquant")),
        smoothquant_max_crest=float(getattr(args, "smoothquant_max_crest", 16.0)),
        up_down_fold_alpha=getattr(args, "up_down_fold_alpha", None),
        v_o_fold_alpha=getattr(args, "v_o_fold_alpha", None),
        mac_int8_opt=bool(getattr(args, "mac_int8", True)),
        use_mse_clip=not bool(getattr(args, "no_mse_clip", False)),
        unit_gain=not bool(getattr(args, "no_unit_gain", False)),
        dspark_kbits=float(getattr(args, "dspark_kbits", 1.0)),
        vision_mode=str(getattr(args, "vision_mode", "auto") or "auto"),
        mtp_mode=str(getattr(args, "mtp_mode", "preserve") or "preserve"),
        dflash_mode=str(getattr(args, "dflash_mode", "preserve") or "preserve"),
        dflash_path=getattr(args, "dflash_path", None),
        dfly_mode=str(getattr(args, "dfly_mode", "preserve") or "preserve"),
        dfly_path=getattr(args, "dfly_path", None),
        dspark_mode=str(getattr(args, "dspark_mode", "preserve") or "preserve"),
        dspark_path=getattr(args, "dspark_path", None),
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return
    print(f"\n  Output:           {res['output_dir']}")
    print(f"  Family:           {res['family']}")
    print(f"  Canonical tag:    {res['canonical_tag']} ({res['whole_model_bpw']:.3f} bpw)")
    print(f"  Resident size:    {res['resident_gib']:.3f} GiB  (disk total: {res['total_disk_gib']:.3f} GiB, {res['num_shards']} shards)")
    print(f"  JANGT rates:      {res['jangt_rates']}  |  JANGH widths: {res['jangh_widths']}")
    print(f"  Methods:          {res.get('methods', {})}")
    if getattr(args, "hessians", None):
        missed = res["uncalibrated_modules"]
        print(f"  Calibrated:       {res['calibrated_modules']} modules, {len(missed)} without calibration")
        for name in missed[:5]:
            print(f"    not calibrated: {name}")
    mi8 = res.get("mac_int8") or {}
    if mi8:
        print(
            f"  Mac INT8 NAX:     ready={mi8.get('nax_prefill_ready')} | "
            f"crest_p95={mi8.get('weight_crest_p95')} | "
            f"tile_aligned={mi8.get('nax_tile_aligned_pct')}% | "
            f"ud_folded={mi8.get('up_down_folded_pairs')} (wt_only={mi8.get('weight_only_up_down_balanced_pairs')}) | "
            f"vo_folded={mi8.get('v_o_folded_pairs')}"
        )
    print(f"  Elapsed:          {res['elapsed_s']:.2f} s\n")


def cmd_janght(args):
    """Stream-convert any supported model family into an aligned JANGHT / JANGH / JANG bundle."""
    _run_universal_convert(args, fixed_mode=None)


def cmd_jangh(args):
    """Stream-convert any supported model family into an aligned JANGH (H32 odd-cubic) bundle."""
    _run_universal_convert(args, fixed_mode="jangh")


def cmd_affine(args):
    """Stream-convert any supported model family into an aligned JANG affine bundle."""
    _run_universal_convert(args, fixed_mode="affine")


def cmd_align(args):
    """Rewrite a bundle's safetensors to 16 KiB APFS + dtype alignment."""
    from pathlib import Path
    from .pipeline.runner import align_bundle_shards_16k

    res = align_bundle_shards_16k(Path(args.bundle), page_align=args.page_align)
    print(json.dumps(res, indent=2))


def cmd_audit_int8(args):
    """Audit a bundle for Apple Silicon Mac INT8 NAX prefill speedup and weight-crest safety."""
    from .pipeline.int8_prefill_eval import audit_bundle_mac_int8

    res = audit_bundle_mac_int8(
        args.bundle,
        max_crest=float(args.max_crest),
        max_sample_modules=int(args.max_modules),
        n_probe_tokens=int(args.probe_tokens),
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return
    print(f"\n  Bundle:           {res['bundle']}")
    print(f"  NAX INT8 ready:   {res['nax_prefill_ready']}  (modules sampled: {res['modules_sampled']})")
    print(f"  NAX tile aligned: {res['nax_tile_aligned_pct']:.2f}%")
    print(f"  Affine crest:     p50={res['weight_crest_p50']}  p95={res['weight_crest_p95']}  max={res['weight_crest_max']}  (cap={res['max_crest_threshold']})")
    print(f"  High-crest mods:  {res['high_crest_modules']}")
    print(f"  INT8 vs FP L2:    mean={res['int8_vs_fp_rel_l2_mean']:.6f}  max={res['int8_vs_fp_rel_l2_max']:.6f}")
    if res.get("by_format_rel_l2_mean"):
        print(f"  By format L2:     {res['by_format_rel_l2_mean']}")
    for w in res.get("warnings", []):
        print(f"  WARNING:          {w}")
    print()


def _check_source_shards(model):
    """The text converter scans every shard, even ones outside the index."""
    from pathlib import Path
    from safetensors import safe_open

    root = Path(model)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return
    owners = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    missing = {k for k, name in owners.items() if Path(name).name == name}
    for shard in root.glob("*.safetensors"):
        with safe_open(str(shard), framework="numpy") as f:
            for key in f.keys():
                if key in owners:
                    if root / owners[key] != shard:
                        sys.exit(f"{key} is in {shard.name} but the source index assigns it to {owners[key]}")
                    missing.discard(key)
    if missing:
        sys.exit(f"Missing indexed source tensor: {min(missing)}")


def _check_expert_groups(model):
    """Experts are stacked into one tensor, so they all need the same shape."""
    from pathlib import Path
    from .inspect_source import _has_expert_groups

    config = Path(model) / "config.json"
    if config.is_file() and _has_expert_groups(json.loads(config.read_text(encoding="utf-8"))):
        sys.exit("This model has separate expert groups, which jang convert doesn't support.")


def cmd_convert(args):
    """Convert a HuggingFace model to JANG format."""
    from pathlib import Path
    from .convert import convert_model
    from .allocate import JANG_PROFILES, JANG_K_TARGETS, profile_for_bits, is_k_quant, k_quant_target

    # Resolve profile
    raw = args.profile
    if raw.isdigit():
        profile = profile_for_bits(int(raw))
        print(f"  Bit target {raw} → profile {profile}")
    else:
        profile = raw.upper()

    if profile not in JANG_PROFILES and not is_k_quant(profile):
        print(f"  ERROR: Unknown profile '{profile}'")
        all_profiles = sorted(JANG_PROFILES.keys()) + sorted(JANG_K_TARGETS.keys())
        print(f"  Available: {', '.join(all_profiles)}")
        print(f"  Or use a number 1-8 (e.g., jang convert model -p 2)")
        sys.exit(1)

    # Derive target_bits from profile
    if is_k_quant(profile):
        target_bits = k_quant_target(profile)
    else:
        # Extract from profile name: JANG_2S → 2.0, JANG_4M → 4.0
        for ch in profile.replace("JANG_", ""):
            if ch.isdigit():
                target_bits = float(ch)
                break
        else:
            target_bits = 4.0

    # Output path
    output = args.output
    if not output:
        import os
        name = os.path.basename(args.model.rstrip("/"))
        for suffix in ["-BF16", "-bf16", "-FP16", "-fp16"]:
            if name.endswith(suffix):
                name = name[:-len(suffix)]
        output = f"{name}-{profile}"

    if Path(output).resolve() == Path(args.model).resolve():
        sys.exit("The output directory is the source checkpoint. Choose a different --output.")

    from .convert import DEFAULT_BLOCK_SIZE
    if (Path(output) / "chat_template.jinja").is_file() and not (Path(args.model) / "chat_template.jinja").is_file():
        sys.exit("An old chat_template.jinja would override the new tokenizer. Choose a fresh --output.")

    block_size = args.block_size if args.block_size > 0 else DEFAULT_BLOCK_SIZE
    _check_source_shards(args.model)
    _check_expert_groups(args.model)
    result = convert_model(
        model_path=args.model,
        output_path=output,
        target_bits=target_bits,
        profile=profile,
        quantization_method=args.method,
        hadamard=args.hadamard,
        use_smoothquant=args.smoothquant,
        smoothquant_alpha=args.smoothquant_alpha,
        smoothquant_mode=args.smoothquant_mode,
        smoothquant_stats=args.smoothquant_stats,
        smoothquant_max_crest=args.smoothquant_max_crest,
        mac_int8_opt=args.mac_int8,
        page_align=args.page_align,
        block_size=block_size,
        force_dtype="bf16" if args.force_dtype == "bfloat16" else args.force_dtype,
        apply_mlp_asymmetry=not args.no_mlp_asymmetry_floor,
        expert_prune_keep=args.expert_prune_keep,
        expert_prune_map=args.expert_prune_map,
        split_gate_up_quant=args.split_gate_up_quant,
        split_gate_bits=args.split_gate_bits,
        split_up_bits=args.split_up_bits,
        n2_down_bits=args.n2_down_bits,
        n2_linear_attn_input_bits=args.n2_linear_attn_input_bits,
        n2_linear_attn_out_bits=args.n2_linear_attn_out_bits,
        n2_self_attn_bits=args.n2_self_attn_bits,
        n2_shared_expert_gate_up_bits=args.n2_shared_expert_gate_up_bits,
        n2_token_io_bits=args.n2_token_io_bits,
        n2_lm_head_bits=args.n2_lm_head_bits,
        progress_emitter=getattr(args, "progress_emitter", None),
    )

    print(f"\n  Profile: {profile}")
    print(f"  Actual bits: {result['actual_bits']}")
    print(f"  Weight size: {result['total_weight_gb']} GB")
    print(f"  Output: {output}")


def main():
    parser = argparse.ArgumentParser(
        prog="jang",
        description="JANG: Mixed-Precision Importance Quantization for Apple Silicon",
    )
    parser.add_argument("--version", action="version", version=f"jang-tools {__version__}")
    parser.add_argument(
        "--progress", choices=["json", "off"], default="off",
        help="Emit JSONL progress events on stderr (for GUIs).",
    )
    parser.add_argument(
        "--quiet-text", action="store_true",
        help="Suppress human-readable phase/progress prints on stdout.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # inspect
    p_inspect = subparsers.add_parser("inspect", help="Inspect a JANG model")
    p_inspect.add_argument("model", help="Path to JANG model directory")
    p_inspect.set_defaults(func=cmd_inspect)

    # validate
    p_validate = subparsers.add_parser("validate", help="Validate a JANG model directory")
    p_validate.add_argument("model", help="Path to JANG model directory")
    p_validate.set_defaults(func=cmd_validate)

    # estimate
    p_estimate = subparsers.add_parser("estimate", help="Estimate JANG model sizes")
    p_estimate.add_argument("params", help="Parameter count (e.g., 70B, 14B, 7B)")
    p_estimate.set_defaults(func=cmd_estimate)

    # convert
    p_convert = subparsers.add_parser("convert", help="Convert a HuggingFace model to JANG format")
    p_convert.add_argument("model", help="Path to HuggingFace model directory")
    p_convert.add_argument("-o", "--output", help="Output directory (default: auto)")
    p_convert.add_argument("-p", "--profile", default="2",
                          help="JANG profile (e.g., JANG_2L, JANG_3M) or number 1-8 (default: 2)")
    p_convert.add_argument("-m", "--method", default="mse", choices=["mse", "rtn", "mse-all"],
                          help="Quantization method (default: mse)")
    p_convert.add_argument("-b", "--block-size", type=int, default=0,
                          help="Quantization group size in weights per block. 0 = auto (default). "
                               "Typical values: 32, 64, 128. Large-expert MoE models (150+) auto-pick "
                               "128 unless this flag overrides.")
    p_convert.add_argument("--force-dtype", choices=["bf16", "bfloat16", "fp16", "fp8"], default=None,
                          help="Treat source tensors as this dtype during load. Overrides the per-tensor "
                               "safetensors-header sniff. Useful when the header is stripped or mislabeled. "
                               "Default: auto-detect per tensor.")
    p_convert.add_argument("--hadamard", action="store_true",
                          help="Apply Hadamard rotation before quantization (~0.5-1 bit quality gain)")
    p_convert.add_argument("--smoothquant", action="store_true",
                          help="Apply channel smoothing RMSNorm-folding (W'=W*s, norm'=(norm+1)/s-1 or norm/s)")
    p_convert.add_argument("--smoothquant-alpha", type=float, default=0.5,
                          help="Channel smoothing migration strength alpha in [0, 1] (default: 0.5)")
    p_convert.add_argument("--smoothquant-mode", choices=["smoothquant", "awq", "hybrid"], default="smoothquant",
                          help="Per-channel scale estimator (default: smoothquant)")
    p_convert.add_argument("--smoothquant-max-crest", type=float, default=16.0,
                          help="Max post-fold weight row crest factor for INT8 prefill safety (default: 16.0; 0 disables)")
    p_convert.add_argument("--smoothquant-stats", type=str, default=None,
                          help="Path to stats.safetensors containing per-channel mean_sq/absmax")
    p_convert.add_argument("--mac-int8", action=argparse.BooleanOptionalAction, default=True,
                          help="Enable Apple Silicon Mac INT8 NAX prefill optimizations (Stage-1 crest guard & metadata; default: enabled)")
    p_convert.add_argument("--page-align", type=int, default=16384,
                          help="Safetensors page alignment in bytes for F_NOCACHE direct IO (default: 16384; 0 = dtype only)")
    p_convert.add_argument("--no-mlp-asymmetry-floor", action="store_true",
                          help="Disable routed-expert gate/down precision floors for legacy compact 2-bit MoE builds")
    p_convert.add_argument("--expert-prune-keep", type=int, default=None,
                          help="Keep the top-K routed experts per layer by router row L2 while converting")
    p_convert.add_argument("--expert-prune-map", type=str, default=None,
                          help="Activation-guided expert keep map/profile JSON; use with --expert-prune-keep")
    p_convert.add_argument("--split-gate-up-quant", action="store_true",
                          help="For fused MoE gate_up_proj tensors, quantize gate and up halves separately")
    p_convert.add_argument("--split-gate-bits", type=int, default=4, choices=[2, 3, 4, 6, 8],
                          help="Bit width for the gate half when --split-gate-up-quant is enabled")
    p_convert.add_argument("--split-up-bits", type=int, default=2, choices=[2, 3, 4, 6, 8],
                          help="Bit width for the up half when --split-gate-up-quant is enabled")
    p_convert.add_argument("--n2-down-bits", type=int, default=None, choices=[2, 3, 4, 6, 8],
                          help="Force Nex/N2 fused expert down_proj tensors to this bit width")
    p_convert.add_argument("--n2-linear-attn-input-bits", type=int, default=None, choices=[2, 3, 4, 6, 8],
                          help="For Nex/N2 qwen3_5_moe, force linear_attn.in_proj_qkv and "
                               "linear_attn.in_proj_z to this bit width; out_proj is untouched")
    p_convert.add_argument("--n2-linear-attn-out-bits", type=int, default=None, choices=[2, 3, 4, 6, 8],
                          help="For Nex/N2 qwen3_5_moe, force linear_attn.out_proj to this bit width")
    p_convert.add_argument("--n2-self-attn-bits", type=int, default=None, choices=[2, 3, 4, 6, 8],
                          help="For Nex/N2 qwen3_5_moe, force self_attn projection tensors to this bit width")
    p_convert.add_argument("--n2-shared-expert-gate-up-bits", type=int, default=None, choices=[2, 3, 4, 6, 8],
                          help="For Nex/N2 qwen3_5_moe, force shared_expert gate/up tensors to this bit width")
    p_convert.add_argument("--n2-token-io-bits", type=int, default=None, choices=[2, 3, 4, 6, 8],
                          help="For Nex/N2 qwen3_5_moe, force embed_tokens and lm_head tensors to this bit width")
    p_convert.add_argument("--n2-lm-head-bits", type=int, default=None, choices=[2, 3, 4, 6, 8],
                          help="For Nex/N2 qwen3_5_moe, force lm_head tensors to this bit width; overrides "
                               "--n2-token-io-bits for lm_head only")
    p_convert.set_defaults(func=cmd_convert)

    # families
    p_fam = subparsers.add_parser("families", help="List supported model families or inspect a checkpoint")
    p_fam.add_argument("--model", default=None, help="Optional path to HuggingFace checkpoint directory")
    p_fam.add_argument("--json", action="store_true", help="Emit JSON")
    p_fam.set_defaults(func=cmd_families)

    # plan
    p_plan = subparsers.add_parser("plan", help="Plan optimal mixed JANGHT / JANGH / JANG allocation from headers")
    p_plan.add_argument("model", help="Path to HuggingFace checkpoint directory")
    p_plan.add_argument("--target-bpw", type=float, default=None, help="Target whole-model resident bits/weight")
    p_plan.add_argument("--target-gib", type=float, default=None, help="Target resident GiB (overrides --target-bpw)")
    p_plan.add_argument("--mode", choices=["janght", "jangh", "jangt", "affine"], default="janght",
                        help="Allocation family (default: janght)")
    p_plan.add_argument("--v2-fractional", action="store_true",
                        help="Enable 0.25-bpw fractional v2 JANGT rates (1.00..4.00 bpw)")
    p_plan.add_argument("--allow-dense-jangt", action="store_true",
                        help="Allow JANGT trellis on dense MLP layers (default uses native dense JANGH)")
    p_plan.add_argument("--preserve-fp4-int8", action="store_true",
                        help="Enable bit-exact MXFP4-INT8 preservation for native MXFP4 source tensors")
    p_plan.add_argument("--cuda-tp", type=int, default=1,
                        help="Tensor-parallel degree for NVIDIA CUDA H128/H32 alignment (default: 1)")
    p_plan.add_argument("--out", default=None, help="Save full plan JSON to path")
    p_plan.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_plan.set_defaults(func=cmd_plan)

    def _add_universal_pipeline_flags(p):
        p.add_argument("model", help="Path to HuggingFace checkpoint directory")
        p.add_argument("-o", "--output", default=None, help="Output bundle directory (default: auto)")
        p.add_argument("--target-bpw", type=float, default=None, help="Target whole-model resident bits/weight")
        p.add_argument("--target-gib", type=float, default=None, help="Target resident GiB (overrides --target-bpw)")
        p.add_argument("--plan", default=None, help="Use a precomputed plan JSON from 'jang plan'")
        p.add_argument("--hessians", default=None, help="Optional directory of per-module/layer Hessians or mismatch stats")
        p.add_argument("--smoothquant-stats", default=None, help="Optional activation stats.safetensors for crest-guarded folding")
        p.add_argument("--smoothquant-alpha", type=float, default=0.5, help="SmoothQuant migration strength (default: 0.5)")
        p.add_argument("--smoothquant-mode", choices=["smoothquant", "awq", "hybrid"], default="smoothquant")
        p.add_argument("--smoothquant-max-crest", type=float, default=16.0, help="Max post-fold weight crest ratio for Mac INT8 NAX prefill (0 disables)")
        p.add_argument("--up-down-fold-alpha", type=float, default=None, help="Exact up_proj->down_proj fold alpha (default: auto 0.5 with stats, weight-only RMS balance without; 0 disables)")
        p.add_argument("--v-o-fold-alpha", type=float, default=None, help="Exact GQA v_proj->o_proj fold alpha (default: auto 0.5 with stats; 0 disables)")
        p.add_argument("--mac-int8", action=argparse.BooleanOptionalAction, default=True, help="Enable Apple Silicon Mac INT8 NAX prefill optimizations (crest guard, up->down & v->o folding, Stage-1 telemetry; default: enabled)")
        p.add_argument("--preserve-fp4-int8", action="store_true", help="Enable bit-exact MXFP4-INT8 preservation")
        p.add_argument("--cuda-tp", type=int, default=1, help="Tensor-parallel degree for CUDA H128/H32 alignment")
        p.add_argument("--dspark-kbits", type=float, default=1.0, help="JANGT bitrate for DSpark drafter experts (default: 1.0)")
        p.add_argument("--gate-up-spec", default=None, help="Override gate_proj & up_proj spec (e.g. affine:4, jangtq2:3, jangt:2.0)")
        p.add_argument("--gate-spec", default=None, help="Override gate_proj spec independently (split gate/up)")
        p.add_argument("--up-spec", default=None, help="Override up_proj spec independently (split gate/up)")
        p.add_argument("--down-spec", default=None, help="Override down_proj spec (e.g. affine:4, jangtq2:3, jangt:2.5)")
        p.add_argument("--attn-bits", type=int, choices=[4, 6, 8], default=None, help="Override attention projection bit-width")
        p.add_argument("--shared-expert-bits", type=int, choices=[4, 6, 8], default=None, help="Override shared expert bit-width")
        p.add_argument("--embed-bits", type=int, choices=[4, 6, 8], default=None, help="Override embedding bit-width")
        p.add_argument("--lm-head-bits", type=int, choices=[4, 6, 8], default=None, help="Override lm_head bit-width")
        p.add_argument("--vision-mode", choices=["auto", "keep", "q8", "q6", "q4", "strip"], default="auto",
                       help="Vision/VL tower handling: auto, keep (BF16), q8/q6/q4 (slim VL), or strip (text-only)")
        p.add_argument("--mtp-mode", choices=["preserve", "q8", "q6", "q4", "strip"], default="preserve",
                       help="Native MTP head handling: preserve, q8/q6/q4, or strip")
        p.add_argument("--ple-mode", choices=["auto", "q4", "q8", "keep"], default="auto",
                       help="SSD PLE/Engram table handling: auto, q4, q8, or keep")
        p.add_argument("--dflash-mode", choices=["preserve", "q4", "q8", "strip"], default="preserve",
                       help="DFlash-2 drafter handling: preserve, q4/q8 (slim linears + BF16 codebooks), or strip")
        p.add_argument("--dflash-path", default=None, help="Optional external DFlash-2 drafter directory to bundle")
        p.add_argument("--dfly-mode", choices=["preserve", "q4", "q8", "strip"], default="preserve",
                       help="DFly2 drafter handling: preserve, q4/q8, or strip")
        p.add_argument("--dfly-path", default=None, help="Optional external DFly2 drafter directory to bundle")
        p.add_argument("--dspark-mode", choices=["preserve", "jangt", "strip"], default="preserve",
                       help="DSpark drafter handling: preserve/jangt or strip")
        p.add_argument("--dspark-path", default=None, help="Optional external DSpark drafter directory to bundle")
        p.add_argument("--no-mse-clip", action="store_true", help="Disable MSE-Clip+LS for calibration-free affine tensors")
        p.add_argument("--no-unit-gain", action="store_true", help="Disable variance-preserving unit-gain fold on JANGH")
        p.add_argument("--device", default="auto", help="Compute device (auto/mps/cuda/cpu)")
        p.add_argument("--page-align", type=int, default=16384, help="Safetensors page alignment in bytes (default: 16384)")
        p.add_argument("--shard-gib", type=float, default=4.5, help="Max shard size in GiB (default: 4.5)")
        p.add_argument("--json", action="store_true", help="Emit JSON report")

    # janght
    p_jt = subparsers.add_parser("janght", help="Convert any supported model family to aligned JANGHT / JANGH / JANG")
    _add_universal_pipeline_flags(p_jt)
    p_jt.add_argument("--mode", choices=["janght", "jangh", "jangt", "affine"], default="janght",
                      help="Allocation family (default: janght)")
    p_jt.add_argument("--v2-fractional", action="store_true",
                      help="Enable 0.25-bpw fractional v2 JANGT rates (1.00..4.00 bpw)")
    p_jt.add_argument("--allow-dense-jangt", action="store_true",
                      help="Allow JANGT trellis on dense MLP layers")
    p_jt.set_defaults(func=cmd_janght)

    # jangh
    p_jh = subparsers.add_parser("jangh", help="Convert any supported model family to aligned JANGH (H32 odd-cubic)")
    _add_universal_pipeline_flags(p_jh)
    p_jh.add_argument("--bits", type=int, choices=[2, 3, 4, 6], default=None,
                      help="Force fixed JANGH bit-width on all MLP/expert projections (otherwise knapsack-allocated)")
    p_jh.set_defaults(func=cmd_jangh)

    # affine
    p_aff = subparsers.add_parser("affine", help="Convert any supported model family to aligned JANG affine (MSE-Clip / Mismatch-GPTQ)")
    _add_universal_pipeline_flags(p_aff)
    p_aff.set_defaults(func=cmd_affine)

    # align
    p_align = subparsers.add_parser("align", help="Rewrite bundle safetensors to 16 KiB APFS + dtype alignment")
    p_align.add_argument("bundle", help="Path to bundle directory")
    p_align.add_argument("--page-align", type=int, default=16384, help="Page alignment in bytes (default: 16384)")
    p_align.set_defaults(func=cmd_align)

    # audit-int8
    p_audit8 = subparsers.add_parser("audit-int8", help="Audit a bundle for Apple Silicon Mac INT8 NAX prefill speedup & crest safety")
    p_audit8.add_argument("bundle", help="Path to bundle directory")
    p_audit8.add_argument("--max-crest", type=float, default=16.0, help="Max allowed Stage-1 affine row crest rmax/rms (default: 16.0)")
    p_audit8.add_argument("--max-modules", type=int, default=24, help="Max sampled affine modules (default: 24)")
    p_audit8.add_argument("--probe-tokens", type=int, default=16, help="Probe batch tokens for INT8 vs FP32 parity check (default: 16)")
    p_audit8.add_argument("--json", action="store_true", help="Emit JSON report")
    p_audit8.set_defaults(func=cmd_audit_int8)

    # profile
    p_profile = subparsers.add_parser("profile",
        help="Collect expert routing profile for TurboSmelt SSD inference")
    p_profile.add_argument("model", help="Path to JANG or MLX MoE model directory")
    p_profile.add_argument("-o", "--output", help="Output directory (default: model dir)")
    p_profile.add_argument("-n", "--samples", type=int, default=256,
                          help="Number of calibration samples (default: 256)")
    p_profile.add_argument("--seq-len", type=int, default=512,
                          help="Max sequence length per sample (default: 512)")
    p_profile.set_defaults(func=cmd_profile)

    # upgrade
    p_upgrade = subparsers.add_parser("upgrade",
        help="Upgrade JANG v1 model to v2 (MLX-native, instant load)")
    p_upgrade.add_argument("model", help="Path to JANG v1 model directory")
    p_upgrade.set_defaults(func=cmd_upgrade)

    # --- spec subcommand (jang-spec bundle tooling) ---
    from .jangspec.cli import register_subparsers as _register_spec
    p_spec = subparsers.add_parser("spec", help="jang-spec bundle tooling")
    _register_spec(p_spec)

    from .inspect_source import register as _register_inspect_source
    _register_inspect_source(subparsers)

    from .examples import register as _register_examples
    _register_examples(subparsers)

    from .modelcard import register as _register_modelcard
    _register_modelcard(subparsers)

    from .inference import register as _register_inference
    _register_inference(subparsers)

    from .profiles_cli import register as _register_profiles
    _register_profiles(subparsers)

    from .capabilities_cli import register as _register_capabilities
    _register_capabilities(subparsers)

    from .estimate_model import register as _register_estimate_model
    _register_estimate_model(subparsers)

    from .publish import register as _register_publish
    _register_publish(subparsers)

    from .recommend import register as _register_recommend
    _register_recommend(subparsers)

    from .calibrate_cli import register as _register_calibrate
    _register_calibrate(subparsers)

    args = parser.parse_args()

    if args.command is None:
        print(BANNER)
        parser.print_help()
        sys.exit(0)

    if not hasattr(args, "func"):
        parser.print_help()
        return

    suppress_banner = args.quiet_text or (
        args.command in ("inspect-source", "examples", "modelcard", "inference",
                         "profiles", "capabilities", "estimate-model", "publish", "recommend", "calibrate",
                         "families", "plan", "janght", "jangh", "affine", "align", "audit-int8")
        and getattr(args, "json", False)
    )
    if not suppress_banner:
        print(BANNER)
    progress = ProgressEmitter(
        json_to_stderr=(args.progress == "json"),
        quiet_text=args.quiet_text,
    )
    args.progress_emitter = progress
    t0 = time.time()
    try:
        args.func(args)
        progress.done(ok=True, elapsed_s=time.time() - t0)
    except SystemExit as e:
        progress.done(ok=False, error=f"exit-code-{e.code}", elapsed_s=time.time() - t0)
        raise
    except Exception as e:
        progress.done(ok=False, error=f"{type(e).__name__}: {e}", elapsed_s=time.time() - t0)
        raise


if __name__ == "__main__":
    main()
