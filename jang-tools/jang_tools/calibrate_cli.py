"""CLI subcommand ``jang calibrate`` for weight-only or activation-aware calibration.

Produces:
  - ``imatrix.safetensors`` (per-block importance scores + per-channel activation norms)
  - optional ``stats.safetensors`` (per-channel ``mean_sq`` + ``absmax`` for SmoothQuant / Mac INT8 NAX)
"""
from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

from .calibrate import calibrate_from_weights, calibrate_with_activations
from .format.spec import DEFAULT_BLOCK_SIZE


def cmd_calibrate(args) -> None:
    model_path = Path(args.model).expanduser()
    if not model_path.is_dir():
        print(f"  ERROR: Model directory not found: {model_path}", file=sys.stderr)
        sys.exit(2)

    output_path = Path(args.output).expanduser() if args.output else (model_path / "jang_imatrix.safetensors")
    stats_out = (
        Path(args.stats_out).expanduser()
        if args.stats_out
        else (output_path.parent / "stats.safetensors" if args.mode == "activations" else None)
    )
    hessians_out = (
        Path(args.hessians_out).expanduser()
        if getattr(args, "hessians_out", None)
        else (
            output_path.parent / "hessians"
            if (args.mode == "activations" and getattr(args, "capture_hessians", False))
            else None
        )
    )
    targets = getattr(args, "targets", "all") or "all"
    block_size = args.block_size if args.block_size > 0 else DEFAULT_BLOCK_SIZE

    t0 = time.time()
    out_ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with out_ctx:
        if args.mode == "weights":
            data = calibrate_from_weights(
                model_path=model_path,
                block_size=block_size,
                output_path=output_path,
                targets=targets,
            )
        else:
            data = calibrate_with_activations(
                model_path=model_path,
                n_samples=args.samples,
                seq_len=args.seq_len,
                block_size=block_size,
                output_path=output_path,
                backend=args.backend,
                stats_output_path=stats_out,
                hessians_output_dir=hessians_out,
                targets=targets,
                corpus_path=args.corpus,
            )

    elapsed = round(time.time() - t0, 2)
    summary = {
        "model": str(model_path),
        "mode": args.mode,
        "targets": targets,
        "backend": args.backend if args.mode == "activations" else "safetensors",
        "imatrix_path": str(output_path),
        "stats_path": str(stats_out) if (stats_out is not None and stats_out.exists()) else None,
        "hessians_dir": str(hessians_out) if (hessians_out is not None and hessians_out.is_dir()) else None,
        "tensors": len(data),
        "block_size": block_size,
        "elapsed_s": elapsed,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"\n  Calibration complete in {elapsed:.2f}s (targets={targets})")
        print(f"  Importance matrix: {summary['imatrix_path']}")
        if summary["stats_path"]:
            print(f"  SmoothQuant stats: {summary['stats_path']}")
        if summary["hessians_dir"]:
            print(f"  GPTQ Hessians dir: {summary['hessians_dir']}")
        print()


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "calibrate",
        help="Capture importance matrix (imatrix), SmoothQuant activation stats, and GPTQ Hessians",
    )
    p.add_argument("model", help="Path to HuggingFace or MLX model directory")
    p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output path for jang_imatrix.safetensors (default: <model>/jang_imatrix.safetensors)",
    )
    p.add_argument(
        "--stats-out",
        default=None,
        help="Output path for SmoothQuant stats.safetensors (default: sibling stats.safetensors in activations mode)",
    )
    p.add_argument(
        "--capture-hessians",
        action="store_true",
        default=False,
        help="Capture per-module X^T X Hessians for GPTQ (activations mode)",
    )
    p.add_argument(
        "--hessians-out",
        default=None,
        help="Output directory for per-module GPTQ Hessian safetensors (implies --capture-hessians)",
    )
    p.add_argument(
        "--targets",
        choices=["all", "experts", "up_down", "down_only", "up_only", "mlp", "attn_mlp"],
        default="all",
        help="Which projections to calibrate/capture Hessians for (default: all)",
    )
    p.add_argument(
        "--mode",
        choices=["weights", "activations"],
        default="weights",
        help="Calibration mode: 'weights' (instant, zero-inference) or 'activations' (forward pass, produces SmoothQuant stats). Default: weights",
    )
    p.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Forward-pass backend for --mode activations (default: auto -> MLX on Apple Silicon, else PyTorch)",
    )
    p.add_argument(
        "--corpus",
        default=None,
        help="Optional custom calibration corpus (.jsonl, .json, or .txt)",
    )
    p.add_argument(
        "-n",
        "--samples",
        type=int,
        default=32,
        help="Number of calibration samples for activation mode (default: 32)",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=512,
        help="Max tokens per sample for activation mode (default: 512)",
    )
    p.add_argument(
        "-b",
        "--block-size",
        type=int,
        default=0,
        help="Quantization block size (0 = default 64)",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON summary")
    p.set_defaults(func=cmd_calibrate)
