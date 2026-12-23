#!/usr/bin/env python3
"""Minimal reference CLI for inspecting or running any JANG / JANGTQ / JANGH / JANGT / JANGHT bundle.

Usage:
    # Inspect format metadata without loading weights into memory:
    python examples/runtimes/run_example.py /path/to/bundle --inspect-only

    # Generate text with an installed MLX runtime:
    python examples/runtimes/run_example.py /path/to/bundle --prompt "Hello!" --max-tokens 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def detect_bundle_format(bundle_dir: Path) -> dict[str, Any]:
    """Read jang_config.json and config.json without loading any weights."""
    jang_cfg_path = bundle_dir / "jang_config.json"
    cfg_path = bundle_dir / "config.json"
    jang_cfg = json.loads(jang_cfg_path.read_text()) if jang_cfg_path.is_file() else {}
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}

    has_jangt = bool(jang_cfg.get("jangt"))
    has_jangh = bool(jang_cfg.get("jangtq2") or jang_cfg.get("jangh"))
    fmt = jang_cfg.get("format", "")

    if has_jangt and has_jangh:
        runtime_kind = "janght"
    elif has_jangt:
        runtime_kind = "jangt"
    elif has_jangh:
        runtime_kind = "jangh"
    elif fmt == "jangtq" or "mxtq_bits" in cfg or "mxtq_bits" in jang_cfg:
        runtime_kind = "jangtq"
    elif jang_cfg.get("hadamard") or cfg.get("hadamard"):
        runtime_kind = "jang_hadamard"
    elif jang_cfg.get("storage") == "ternary_packed_2b":
        runtime_kind = "jang_ternary"
    else:
        runtime_kind = "jang_affine"

    return {
        "bundle": str(bundle_dir),
        "runtime_kind": runtime_kind,
        "model_type": cfg.get("model_type"),
        "format": fmt or jang_cfg.get("quantization", {}).get("format"),
        "format_version": jang_cfg.get("format_version"),
        "profile": jang_cfg.get("quantization", {}).get("profile") or jang_cfg.get("profile"),
        "actual_bits": jang_cfg.get("quantization", {}).get("actual_bits"),
        "has_vision": bool(jang_cfg.get("vision") or cfg.get("vision_config")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect or run a JANG family model bundle.")
    parser.add_argument("bundle", type=Path, help="Path to local JANG/JANGTQ/JANGH/JANGT/JANGHT bundle")
    parser.add_argument("--inspect-only", action="store_true", help="Print detected format contract without loading weights")
    parser.add_argument("--prompt", default="Explain mixed-precision quantization in three sentences.")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    info = detect_bundle_format(args.bundle)
    print(json.dumps(info, indent=2))
    if args.inspect_only:
        return 0

    kind = info["runtime_kind"]
    if kind == "jangtq":
        from jang_tools.load_jangtq import load_jangtq_model
        from mlx_lm import generate

        model, tokenizer = load_jangtq_model(str(args.bundle))
    else:
        from jang_tools.loader import load_jang_model
        from mlx_lm import generate

        model, tokenizer = load_jang_model(str(args.bundle))

    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = args.prompt

    print("\n--- Output ---")
    print(generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
