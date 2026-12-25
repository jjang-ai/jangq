"""CLI entry point for the universal JANG / JANGH / JANGHT pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..format.aligned_safetensors import DEFAULT_PAGE_ALIGN
from .families import SUPPORTED_FAMILIES, detect_family
from .janght_builder import convert_model_janght, plan_model_janght
from .runner import align_bundle_shards_16k


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jang_tools.pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fam = sub.add_parser("families", help="List supported model families or inspect a checkpoint")
    p_fam.add_argument("--model", default=None, help="Optional checkpoint dir to detect")
    p_fam.add_argument("--json", action="store_true")

    p_plan = sub.add_parser("plan", help="Plan optimal mixed JANGHT/JANGH/JANG allocation from headers")
    p_plan.add_argument("model", help="Source checkpoint directory")
    p_plan.add_argument("--target-bpw", type=float, default=None)
    p_plan.add_argument("--target-gib", type=float, default=None)
    p_plan.add_argument("--mode", choices=["janght", "jangh", "jangt", "affine"], default="janght")
    p_plan.add_argument("--v2-fractional", action="store_true")
    p_plan.add_argument("--allow-dense-jangt", action="store_true")
    p_plan.add_argument("--out", default=None, help="Optional JSON output path")

    for cmd_name, help_txt in (
        ("janght", "Stream-convert any supported model to aligned JANGHT/JANGH/JANG"),
        ("jangh", "Stream-convert any supported model to aligned JANGH (H32 odd-cubic)"),
        ("affine", "Stream-convert any supported model to aligned JANG affine"),
    ):
        p_c = sub.add_parser(cmd_name, help=help_txt)
        p_c.add_argument("model", help="Source checkpoint directory")
        p_c.add_argument("-o", "--output", required=True, help="Output bundle directory")
        p_c.add_argument("--target-bpw", type=float, default=None)
        p_c.add_argument("--target-gib", type=float, default=None)
        if cmd_name == "janght":
            p_c.add_argument("--mode", choices=["janght", "jangh", "jangt", "affine"], default="janght")
            p_c.add_argument("--v2-fractional", action="store_true")
            p_c.add_argument("--allow-dense-jangt", action="store_true")
        p_c.add_argument("--hessians", default=None)
        p_c.add_argument("--smoothquant-stats", default=None)
        p_c.add_argument("--up-down-fold-alpha", type=float, default=None, help="default: automatic; 0 disables")
        p_c.add_argument("--plan", default=None, help="Optional precomputed plan JSON")
        p_c.add_argument("--device", default="auto")
        p_c.add_argument("--page-align", type=int, default=DEFAULT_PAGE_ALIGN)
        p_c.add_argument("--shard-gib", type=float, default=4.5)

    p_align = sub.add_parser("align", help="Rewrite bundle safetensors to 16 KiB APFS + dtype alignment")
    p_align.add_argument("bundle_dir", type=Path)
    p_align.add_argument("--page-align", type=int, default=DEFAULT_PAGE_ALIGN)

    args = ap.parse_args(argv)
    if args.cmd == "families":
        if args.model:
            spec = detect_family(args.model)
            print(json.dumps(spec.to_dict(), indent=2))
        else:
            print(json.dumps(list(SUPPORTED_FAMILIES), indent=2))
        return 0
    if args.cmd == "plan":
        plan = plan_model_janght(
            args.model,
            target_bpw=args.target_bpw,
            target_gib=args.target_gib,
            mode=args.mode,
            allow_v2_fractional=args.v2_fractional,
            allow_dense_jangt=args.allow_dense_jangt,
        )
        if args.out:
            Path(args.out).write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps({k: v for k, v in plan.items() if k not in ("tensor_specs", "unit_choices")}, indent=2))
        return 0
    if args.cmd in ("janght", "jangh", "affine"):
        mode = getattr(args, "mode", args.cmd)
        plan = (
            json.loads(Path(args.plan).read_text())
            if args.plan
            else plan_model_janght(
                args.model,
                target_bpw=args.target_bpw,
                target_gib=args.target_gib,
                mode=mode,
                allow_v2_fractional=bool(getattr(args, "v2_fractional", False)),
                allow_dense_jangt=bool(getattr(args, "allow_dense_jangt", False)),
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
            up_down_fold_alpha=args.up_down_fold_alpha,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "align":
        res = align_bundle_shards_16k(args.bundle_dir, page_align=args.page_align)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
