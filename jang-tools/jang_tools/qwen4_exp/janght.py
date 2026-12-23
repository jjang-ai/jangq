"""End-to-end JANG / JANGH / JANGHT planner and converter for Qwen4 MoE & Qwen4-Exp.

Works cleanly on BOTH Apple Silicon (MPS/CPU) and NVIDIA CUDA (no MLX required),
handling Qwen4-30B/35B-A3B (``qwen4_moe``) and Qwen3.8-Flash-Next (``qwen4_exp``):
  - Mixed trellis (``JANGT`` H128 on ``gate/up``) + Hadamard codebook (``JANGH`` H32 on ``down``)
  - Isolated ``q4/g32`` SSD PLE n-gram shards (excluded from whole-model ``bpw``)
  - Native MTP preserved inside resident shards with unshifted ``mtp.pre_fc_norm_*``
  - 16 KiB APFS-aligned safetensors + ``tokenizer-compat/`` sync + subfolder sidecars

Usage:
  python -m jang_tools.qwen4_exp.janght plan /path/to/Qwen4-35B-A3B --target-bpw 2.3
  python -m jang_tools.qwen4_exp.janght convert /path/to/Qwen4-35B-A3B -o /out/Qwen4-35B-A3B-JANGHT2.3 --target-bpw 2.3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..format.aligned_safetensors import DEFAULT_PAGE_ALIGN
from ..pipeline.janght_builder import convert_model_janght, plan_model_janght


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jang_tools.qwen4_exp.janght", description="Qwen4 JANG / JANGH / JANGHT pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Plan optimal mixed JANGHT/JANGH/JANG allocation from checkpoint headers")
    p_plan.add_argument("model", help="Path to source Qwen4 checkpoint directory")
    p_plan.add_argument("--target-bpw", type=float, default=2.3, help="Target whole-model resident bpw (default: 2.3)")
    p_plan.add_argument("--target-gib", type=float, default=None, help="Target resident GiB (overrides --target-bpw)")
    p_plan.add_argument("--mode", choices=["janght", "jangh", "jangt", "affine"], default="janght")
    p_plan.add_argument("--v2-fractional", action="store_true", help="Enable 0.25-bpw v2 fractional JANGT rates")
    p_plan.add_argument("--out", default=None, help="Optional JSON path to save full plan")

    p_conv = sub.add_parser("convert", help="Stream-convert Qwen4 checkpoint into aligned JANGHT/JANGH/JANG bundle")
    p_conv.add_argument("model", help="Path to source Qwen4 checkpoint directory")
    p_conv.add_argument("-o", "--output", required=True, help="Output bundle directory")
    p_conv.add_argument("--target-bpw", type=float, default=2.3, help="Target whole-model resident bpw (default: 2.3)")
    p_conv.add_argument("--target-gib", type=float, default=None, help="Target resident GiB (overrides --target-bpw)")
    p_conv.add_argument("--mode", choices=["janght", "jangh", "jangt", "affine"], default="janght")
    p_conv.add_argument("--v2-fractional", action="store_true", help="Enable 0.25-bpw v2 fractional JANGT rates")
    p_conv.add_argument("--plan", default=None, help="Optional precomputed plan JSON")
    p_conv.add_argument("--hessians", default=None, help="Optional directory of per-module/layer Hessians or mismatch stats")
    p_conv.add_argument("--smoothquant-stats", default=None, help="Optional activation stats.safetensors")
    p_conv.add_argument("--cuda-tp", type=int, default=1, help="Tensor-parallel degree for CUDA alignment (default: 1)")
    p_conv.add_argument("--device", default="auto", help="Compute device (auto/mps/cuda/cpu)")
    p_conv.add_argument("--page-align", type=int, default=DEFAULT_PAGE_ALIGN, help="Safetensors page alignment (default: 16384)")
    p_conv.add_argument("--shard-gib", type=float, default=4.5, help="Max shard size in GiB (default: 4.5)")

    args = ap.parse_args(argv)

    if args.cmd == "plan":
        plan = plan_model_janght(
            args.model,
            target_bpw=args.target_bpw,
            target_gib=args.target_gib,
            mode=args.mode,
            allow_v2_fractional=args.v2_fractional,
        )
        if args.out:
            Path(args.out).write_text(json.dumps(plan, indent=2) + "\n")
        summary = {k: v for k, v in plan.items() if k not in ("tensor_specs", "unit_choices")}
        print(json.dumps(summary, indent=2))
        return 0

    plan = (
        json.loads(Path(args.plan).read_text())
        if args.plan
        else plan_model_janght(
            args.model,
            target_bpw=args.target_bpw,
            target_gib=args.target_gib,
            mode=args.mode,
            allow_v2_fractional=args.v2_fractional,
            cuda_tp=args.cuda_tp,
        )
    )
    res = convert_model_janght(
        args.model,
        args.output,
        plan,
        device=args.device,
        page_align=args.page_align,
        shard_gib=args.shard_gib,
        hessian_dir=args.hessians,
        smoothquant_stats=args.smoothquant_stats,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
