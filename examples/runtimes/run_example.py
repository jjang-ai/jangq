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
import sys
from pathlib import Path
from typing import Any


def detect_bundle_format(bundle_dir: Path) -> dict[str, Any]:
    """Read jang_config.json and config.json without loading any weights."""
    cfg_path = bundle_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    jang_cfg = cfg.get("jang_config") or {}
    for name in ("jang_config.json", "jjqf_config.json", "jang_cfg.json", "mxq_config.json"):
        if (bundle_dir / name).is_file():
            jang_cfg = json.loads((bundle_dir / name).read_text())
            break

    fmt = jang_cfg.get("format") or ""
    weights = jang_cfg.get("weight_format") or cfg.get("weight_format")
    quant = jang_cfg.get("quantization") or {}
    runtime = jang_cfg.get("runtime") or {}
    layout = cfg.get("quantization") or {}
    modes = {spec.get("mode") for spec in layout.values() if isinstance(spec, dict)}
    # The unified builder calls its JANGH codebook header "jangtq".
    has_jangt = jang_cfg.get("jangt") or cfg.get("jangt") or "jangt" in modes
    has_jangh = (fmt == "jangtq2" or "jangtq2" in modes or
                 any(d.get(k) for d in (jang_cfg, cfg) for k in ("jangtq", "jangtq2", "jangh")))
    if has_jangt and has_jangh:
        runtime_kind = "janght"
    elif has_jangt:
        runtime_kind = "jangt"
    elif has_jangh:
        runtime_kind = "jangh"
    elif fmt == "jangtq" or weights == "mxtq" or "mxtq_bits" in cfg or "mxtq_bits" in jang_cfg:
        runtime_kind = "jangtq"
    elif runtime.get("requires_jang_ternary_packed_expansion") or jang_cfg.get("storage") == "ternary_packed_2b":
        runtime_kind = "jang_ternary"
    elif runtime.get("requires_jang_affine1_expansion"):
        runtime_kind = "jang_affine1"
    elif (runtime.get("requires_hadamard_activation_transform") or quant.get("hadamard_rotation")
          or jang_cfg.get("hadamard") or cfg.get("hadamard")):
        runtime_kind = "jang_hadamard"
    elif weights and weights != "affine":
        runtime_kind = weights
    else:
        runtime_kind = "jang_affine"

    has_vision = jang_cfg.get("has_vision", bool(jang_cfg.get("vision") or cfg.get("vision_config")))
    loader = None
    if not has_vision and not jang_cfg.get("has_audio") and not runtime.get("requires_hadamard_activation_transform"):
        if runtime_kind == "jangtq":
            loader = "load_jangtq_model"
        elif runtime_kind in ("jang_affine", "jang_hadamard") and fmt in ("jang", "jjqf", "mxq"):
            loader = "load_jang_model"
        elif (runtime_kind == "jang_affine" and fmt == "jang_v2"
              and jang_cfg.get("family") == "generic_dense" and modes == {"affine"}):
            loader = "mlx_lm.load"

    return {
        "bundle": str(bundle_dir),
        "runtime_kind": runtime_kind,
        "model_type": cfg.get("model_type"),
        "format": fmt or weights or quant.get("format"),
        "format_version": jang_cfg.get("format_version", jang_cfg.get("version")),
        "profile": jang_cfg.get("format_name") or quant.get("profile") or jang_cfg.get("profile"),
        "actual_bits": jang_cfg.get("whole_model_bpw") or quant.get("actual_bits_per_weight") or quant.get("actual_bits"),
        "has_vision": has_vision,
        "text_loader": loader,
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

    loader = info["text_loader"]
    if loader is None:
        kind = info["runtime_kind"]
        hint = "Use vMLX or MLX Studio with support for this model and format."
        if kind == "jangtq" and info["has_vision"]:
            hint += " For supported vision models use load_jangtq_vlm_model with jang[vlm]."
        elif kind == "mixed_affine_mxfp4":
            hint += " For MiMo V2.6 see examples/runtimes/models/mimo_v26.py."
        print(f"This text example cannot load {kind} ({info['format']}). {hint}", file=sys.stderr)
        return 2

    try:
        from mlx_lm import generate
    except ModuleNotFoundError as exc:
        if exc.name not in ("mlx_lm", "mlx"):
            raise
        print('Install the MLX runtime with pip install "jang[mlx]".', file=sys.stderr)
        return 2

    if loader == "load_jangtq_model":
        from jang_tools.load_jangtq import load_jangtq_model as load
    elif loader == "mlx_lm.load":
        from mlx_lm import load
    else:
        from jang_tools.loader import load_jang_model as load

    model, tokenizer = load(str(args.bundle))
    if getattr(tokenizer, "has_chat_template", bool(getattr(tokenizer, "chat_template", None))):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = args.prompt

    print("\n--- Output ---")
    try:
        print(generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens))
    except RuntimeError as exc:
        if loader != "load_jangtq_model" or "No Metal back-end" not in str(exc):
            raise
        print("This JANGTQ model needs MLX with Metal on Apple Silicon.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
