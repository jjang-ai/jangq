"""List all available JANG, JANGTQ, JANGH, and JANGHT profiles with their metadata.

JSON output shape preserves backward compatibility (``jang``, ``jangtq``,
``default_profile``, ``bit_to_profile``) and adds ``jangh`` and ``janght`` profiles.
"""
from __future__ import annotations

import json
from typing import Any

from .allocate import BIT_TO_PROFILE, JANG_K_TARGETS, JANG_PROFILES


_PROFILE_DESCRIPTIONS = {
    "JANG_1L": "Maximum-protection 1-bit tier — 2-bit compress with 8-bit critical + important",
    "JANG_2S": "Tightest 2-bit — 6-bit critical, 4-bit important",
    "JANG_2M": "Balanced 2-bit — 8-bit critical, 4-bit important",
    "JANG_2L": "Best-quality 2-bit — 8-bit critical, 6-bit important",
    "JANG_2K": "K-style 2-bit routed expert lane — protects critical tensors while routed experts stay 2-bit",
    "JANG_3S": "Small boost on attention only — 6-bit critical, 3-bit rest",
    "JANG_3M": "Full attention at 8-bit, everything else 3-bit",
    "JANG_3L": "Attention 8-bit, embeddings 4-bit",
    "JANG_3K": "K-quant 3-bit (budget-neutral, same size as MLX, smarter allocation)",
    "JANG_4S": "Small boost — 6-bit critical, 4-bit rest",
    "JANG_4M": "Full attention at 8-bit, rest at 4-bit (~2% overhead on MoE)",
    "JANG_4L": "Attention 8-bit, embeddings 6-bit (for dense models)",
    "JANG_4K": "K-quant 4-bit (budget-neutral) — THE DEFAULT",
    "JANG_5K": "K-quant 5-bit (budget-neutral)",
    "JANG_6K": "K-quant 6-bit (budget-neutral)",
    "JANG_6M": "Near-lossless — 8-bit critical + everything else 6-bit",
}

# JANGTQ profile metadata (preserved at 3 entries for contract compatibility).
_JANGTQ_PROFILES = [
    {
        "name": "JANGTQ2",
        "bits": 2,
        "min_source_dtype": ["bfloat16", "float8_e4m3fn"],
        "description": "2-bit TurboQuant — aggressive codebook",
    },
    {
        "name": "JANGTQ3",
        "bits": 3,
        "min_source_dtype": ["bfloat16", "float8_e4m3fn"],
        "description": "3-bit TurboQuant — balanced size vs quality",
    },
    {
        "name": "JANGTQ4",
        "bits": 4,
        "min_source_dtype": ["bfloat16", "float8_e4m3fn"],
        "description": "4-bit TurboQuant — near-lossless TQ",
    },
]

# JANGH (Hadamard-32 odd-cubic codebook, Dense & MoE native Metal/CUDA kernels).
_JANGH_PROFILES = [
    {
        "name": "JANGH2",
        "bits": 2,
        "rotation": "hadamard32",
        "description": "2-bit Hadamard-32 odd-cubic GPTQ with unit-gain scale fold (Dense & MoE)",
    },
    {
        "name": "JANGH3",
        "bits": 3,
        "rotation": "hadamard32",
        "description": "3-bit Hadamard-32 odd-cubic GPTQ — outperforms 3-bit affine at lower memory",
    },
    {
        "name": "JANGH4",
        "bits": 4,
        "rotation": "hadamard32",
        "description": "4-bit Hadamard-32 odd-cubic GPTQ — compact near-lossless MLP/down_proj",
    },
]

# JANGHT (Mixed H128 trellis + H32 Hadamard codebook allocated via all-component knapsack).
_JANGHT_PROFILES = [
    {
        "name": "JANGHT1.5",
        "target_bpw": 1.5,
        "description": "Ultra-compact mixed trellis + Hadamard (~1.5 whole-model bpw, MoE)",
    },
    {
        "name": "JANGHT2.0",
        "target_bpw": 2.0,
        "description": "Compact 2.0 bpw mixed trellis (gate/up) + Hadamard (down) + protected trunk",
    },
    {
        "name": "JANGHT2.3",
        "target_bpw": 2.3,
        "description": "Balanced sub-10 GiB Qwen4-35B / MoE sweet spot (~2.3 whole-model bpw)",
    },
    {
        "name": "JANGHT2.5",
        "target_bpw": 2.5,
        "description": "High-fidelity MoE mixed trellis + Hadamard (~2.5 whole-model bpw)",
    },
    {
        "name": "JANGHT3.0",
        "target_bpw": 3.0,
        "description": "Near-lossless mixed trellis + Hadamard (~3.0 whole-model bpw, 8-bit head/attn)",
    },
]


def list_profiles() -> dict[str, Any]:
    jang = []
    for name, (crit, imp, comp) in JANG_PROFILES.items():
        avg = round((crit + imp + comp * 2) / 4, 2)
        jang.append({
            "name": name,
            "critical_bits": crit,
            "important_bits": imp,
            "compress_bits": comp,
            "avg_bits": avg,
            "description": _PROFILE_DESCRIPTIONS.get(name, ""),
            "is_default": False,
            "is_kquant": False,
        })
    for name, avg in JANG_K_TARGETS.items():
        jang.append({
            "name": name,
            "critical_bits": None,
            "important_bits": None,
            "compress_bits": None,
            "avg_bits": avg,
            "description": _PROFILE_DESCRIPTIONS.get(name, ""),
            "is_default": name == "JANG_4K",
            "is_kquant": True,
        })
    return {
        "jang": jang,
        "jangtq": _JANGTQ_PROFILES,
        "jangh": _JANGH_PROFILES,
        "janght": _JANGHT_PROFILES,
        "default_profile": "JANG_4K",
        "bit_to_profile": {str(k): v for k, v in BIT_TO_PROFILE.items()},
    }


def cmd_profiles(args) -> None:
    data = list_profiles()
    if args.json:
        print(json.dumps(data, indent=None))
    else:
        print(f"JANG profiles ({len(data['jang'])}):")
        for p in data["jang"]:
            default_tag = " [DEFAULT]" if p["is_default"] else ""
            if p["is_kquant"]:
                tier_str = "k-quant"
            else:
                tier_str = f"{p['critical_bits']}/{p['important_bits']}/{p['compress_bits']}"
            print(
                f"  {p['name']:<10} {tier_str:<12}"
                f"  avg={p['avg_bits']:.2f}{default_tag}  {p['description']}"
            )
        print(f"\nJANGTQ profiles ({len(data['jangtq'])}):")
        for p in data["jangtq"]:
            print(f"  {p['name']:<10} {p['bits']}-bit  {p['description']}")
        print(f"\nJANGH profiles ({len(data['jangh'])}):")
        for p in data["jangh"]:
            print(f"  {p['name']:<10} {p['bits']}-bit  {p['description']}")
        print(f"\nJANGHT profiles ({len(data['janght'])}):")
        for p in data["janght"]:
            print(f"  {p['name']:<10} {p['target_bpw']:.1f} bpw  {p['description']}")


def register(subparsers) -> None:
    p = subparsers.add_parser("profiles", help="List available JANG, JANGTQ, JANGH, and JANGHT profiles")
    p.add_argument("--json", action="store_true", help="Emit JSON")
    p.set_defaults(func=cmd_profiles)
