"""Nanbeige 4.x (Looped Transformer) → MXFP8 / JANG_6M / JANG_4M.

Nanbeige4.2-3B is a **dense** Llama-shaped decoder (GQA 48q/8kv, head_dim 128,
SwiGLU, RMSNorm, NeoX half-rotation RoPE θ=7e7) whose 22-layer stack is executed
`num_loops` (=2) times over shared weights.  The loop is a *runtime* property —
it changes nothing about which tensors exist or how they quantize — so
conversion is a straight dense affine/MXFP pass.  What conversion MUST do is
carry the loop contract forward into the bundle metadata so the Swift/Python
runtimes size the KV cache correctly (see `jang_runtime` block below).

Profiles
--------
  MXFP8    every 2-D weight at MXFP8 (mx.quantize mode="mxfp8"), norms fp16.
  JANG_6M  attention (q/k/v/o) 8-bit affine, MLP 6-bit, embed + lm_head 6-bit.
  JANG_4M  attention (q/k/v/o) 8-bit affine, MLP 4-bit, embed + lm_head 4-bit.

Dense caveats that DO apply here (see memory `project_dense_vs_moe`):
JANG's low-bit profiles (2S/2L/3x) must NOT be used on this model — a dense
model has one MLP per layer and no expert redundancy.  4M and 6M are the two
dense-safe tiers and are the only ones this converter accepts.

Norm convention: **plain Llama RMSNorm, NO +1 shift.**  `NanbeigeRMSNorm` is
`weight * x / rms(x)` — identical to `mlx.nn.RMSNorm`.  Adding the Gemma/Qwen-style
+1 here produces garbage.  Norm tensors are copied through unchanged.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from jang_tools.capabilities import build_capabilities
from jang_tools.format.aligned_safetensors import (
    rewrite_aligned_safetensors,
    verify_safetensors_alignment,
)
from jang_tools.progress import ProgressEmitter

MAX_SHARD = 4_500_000_000

# (attention, embed/lm_head, mlp) — mirrors allocate.TIER_RULES
# (CRITICAL, IMPORTANT, COMPRESS) for the two dense-safe JANG tiers.
PROFILES: dict[str, dict] = {
    "MXFP8":   {"mode": "mxfp8",  "attn": 8, "embed": 8, "mlp": 8, "top": 8},
    "JANG_6M": {"mode": "affine", "attn": 8, "embed": 6, "mlp": 6, "top": 8},
    "JANG_4M": {"mode": "affine", "attn": 8, "embed": 4, "mlp": 4, "top": 8},
    # Measured-allocation tier, same budget as JANG_6M with the bits moved to
    # where the capture says the error energy actually is. On this checkpoint
    # lm_head (55.4% of total tr(H)*||W||^2) and down_proj (37.3%) carry 92.7%
    # of it between them, while gate/up carry 2.7% for the same parameter count.
    # The tier table's name-matched split spends 8 bits on attention and leaves
    # both of those at 6 — backwards, and exactly the failure
    # project_hessian_trace_allocation exists to stop.
    "JANG_6A": {
        "mode": "affine", "attn": 8, "embed": 6, "mlp": 4, "top": 8,
        "leaf_bits": {"lm_head": 8, "down_proj": 8, "o_proj": 6},
    },
    # Mixed-MX tier: MXFP8 where the measured sensitivity is highest (attention
    # and the vocabulary matrices), MXFP4 on the MLP, which carries 52% of the
    # parameters. Both are MX formats, so the whole bundle stays on the native
    # MXFP4/e8m0 hardware path (macOS 27 / Metal 4.1) rather than mixing an
    # affine tier into it. MX groups are FIXED at 32 by MLX for both widths.
    "JANG_MXFP": {
        "mode": "mxfp8", "attn": 8, "embed": 8, "mlp": 4, "top": 8,
        "mixed_mx": True,
        "mode_for_bits": {8: "mxfp8", 4: "mxfp4"},
    },
}

# MX quantization in MLX accepts exactly one group size, for both widths.
MX_GROUP_SIZE = 32

# Files copied verbatim from source. `modeling_nanbeige.py` /
# `configuration_nanbeige.py` are deliberately NOT copied: the bundle is an MLX
# artifact, the tokenizer is a plain LlamaTokenizer with no auto_map, and
# shipping remote code would make every load prompt for trust_remote_code.
SIDECAR_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
)


def tier_mode(bits: int, profile: dict) -> str:
    """Quantization mode for a given width under this profile.

    A mixed-MX profile picks the mode from the width (mxfp8 at 8, mxfp4 at 4);
    every other profile has exactly one mode.
    """
    if profile.get("mixed_mx"):
        mode = profile["mode_for_bits"].get(bits)
        if mode is None:
            raise SystemExit(f"profile has no MX mode for {bits}-bit")
        return mode
    return profile["mode"]


def tier_bits(tensor_name: str, profile: dict) -> int | None:
    """Bit width for a tensor, or None for fp16 passthrough.

    A profile may carry ``leaf_bits`` to override individual projections by
    measured sensitivity rather than by the coarse attention/embed/mlp split.
    """
    if "norm" in tensor_name.lower() or tensor_name.endswith(".bias"):
        return None
    if len(tensor_name.split(".")) == 1:
        return None
    leaf_bits = profile.get("leaf_bits") or {}
    if tensor_name.endswith(".weight"):
        leaf = tensor_name[: -len(".weight")].rsplit(".", 1)[-1]
        if leaf in leaf_bits:
            return leaf_bits[leaf]
    if ".self_attn." in tensor_name and tensor_name.endswith(
        ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")
    ):
        return profile["attn"]
    if tensor_name.endswith(("embed_tokens.weight", "lm_head.weight")):
        return profile["embed"]
    return profile["mlp"]


def _scan_source(src: Path) -> list[tuple[str, list[int], Path]]:
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        files = {src / f for f in weight_map.values()}
    else:
        files = set(src.glob("*.safetensors"))
    out: list[tuple[str, list[int], Path]] = []
    for f in sorted(files):
        with safe_open(str(f), framework="numpy") as sf:
            for key in sf.keys():
                out.append((key, list(sf.get_slice(key).get_shape()), f))
    return sorted(out)


def _load_tensor(sf_path: Path, name: str, shape: list[int]) -> np.ndarray:
    try:
        with safe_open(str(sf_path), framework="numpy") as f:
            t = f.get_tensor(name)
        if not isinstance(t, np.ndarray):
            t = np.array(t)
    except TypeError:
        # numpy has no bfloat16 — read raw and widen to fp32.
        from jang_tools.calibrate import _load_bf16_tensor

        t = _load_bf16_tensor(sf_path, name, tuple(shape))
    return t.astype(np.float32) if t.dtype != np.float32 else t


def _quantize(tensor: np.ndarray, *, bits: int, group_size: int, mode: str):
    """Chunked mx.quantize. Returns (weight, scales, biases|None)."""
    qw, qs, qb = [], [], []
    chunk_rows = max(1, min(tensor.shape[0], 100_000_000 // max(1, tensor.shape[1])))
    for start in range(0, tensor.shape[0], chunk_rows):
        chunk = mx.array(tensor[start : start + chunk_rows].astype(np.float16))
        packed = mx.quantize(chunk, group_size=group_size, bits=bits, mode=mode)
        w, s = packed[0], packed[1]
        b = packed[2] if len(packed) > 2 else None
        mx.eval(w, s, *([] if b is None else [b]))
        qw.append(np.array(w))
        qs.append(np.array(s))
        if b is not None:
            qb.append(np.array(b))
        del chunk, packed, w, s, b
    return (
        np.concatenate(qw, axis=0),
        np.concatenate(qs, axis=0),
        np.concatenate(qb, axis=0) if qb else None,
    )


def _infer_mlx_lm_tool_parser(template: str) -> str | None:
    """Which parser stock mlx_lm will auto-select for this template, if any.

    mlx_lm picks the tool parser by STRING-SEARCHING the chat template
    (`mlx_lm.tokenizer_utils._infer_tool_parser`); a bundle whose template
    loses the literal it matches on gets NO tool parsing, silently. Recording
    the answer at convert time makes the claim checkable later.
    """
    try:
        from mlx_lm.tokenizer_utils import _infer_tool_parser

        return _infer_tool_parser(template)
    except Exception:
        return None


def _build_chat_block(src: Path, out: Path, config: dict) -> dict:
    """Reasoning / tool / sampling contract, read off the bundle's own files.

    Sampling defaults are copied VERBATIM from generation_config.json — the two
    files are one contract and a serving app that reads either must land on the
    same numbers.
    """
    gen_cfg: dict = {}
    gen_path = out / "generation_config.json"
    if gen_path.exists():
        gen_cfg = json.loads(gen_path.read_text(encoding="utf-8"))
    template = (out / "chat_template.jinja").read_text(encoding="utf-8")

    sampling = {k: gen_cfg[k] for k in ("temperature", "top_p", "top_k") if k in gen_cfg}
    sampling["source"] = "bundle generation_config.json (verbatim)"

    eos = gen_cfg.get("eos_token_id", config.get("eos_token_id"))
    stop_ids = [eos] if isinstance(eos, int) else list(eos or [])

    return {
        "reasoning": {
            "supported": True,
            "parser": "qwen3",
            "default_enabled": True,
            "default_mode": "think",
            "modes": ["think", "no_think"],
            "enable_kwarg": "enable_thinking",
            # add_generation_prompt ends with an OPEN `<think>\n`; the model
            # never emits the opening tag itself and the runtime must not add one.
            "think_in_template": "<think>" in template,
            "off_is_prefilled_closed_block": True,
            "off_prefill": "<think>\n\n</think>",
            "preserve_thinking_supported": "preserve_thinking" in template,
            "preserve_thinking_default": True,
            "history_reasoning": "keep",
        },
        "tool_calling": {
            "supported": "<tool_call>" in template,
            "parser": "xml_function",
            "call_format": "xml",
            "mlx_lm_tool_parser": _infer_mlx_lm_tool_parser(template),
            "template_kwarg": "tool_call_format",
            "call_format_options": ["xml", "json"],
            "call_format_default": "xml",
            "call_format_example": (
                "<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n"
                "</parameter>\n</function>\n</tool_call>"
            ),
            "note": (
                "Schemas go IN as JSON inside <tools>; calls come BACK as XML "
                "function/parameter tags unless the caller passes "
                "tool_call_format='json'. Tool results are wrapped in "
                "<tool_response> inside a user turn."
            ),
        },
        "sampling_defaults": sampling,
        "stop_token_ids": stop_ids,
        "context_length": {"native": config.get("max_position_embeddings")},
        "template_kwargs_defaults": {"enable_thinking": True},
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert Nanbeige 4.x source to MXFP8 / JANG_6M / JANG_4M.")
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", choices=sorted(PROFILES), required=True)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument(
        "--awq-stats",
        default=None,
        help=(
            "calibration directory from jang_tools.nanbeige.calibrate. Enables the "
            "AWQ salient-channel fold into the producing RMSNorm."
        ),
    )
    p.add_argument("--awq-alpha", type=float, default=0.25)
    p.add_argument(
        "--imatrix-stats",
        default=None,
        help=(
            "calibration directory; enables the activation-weighted affine grid "
            "fit. Affine profiles only — an MX group has no fittable scale or "
            "bias, so there is nothing for an imatrix to choose there."
        ),
    )
    p.add_argument("--awq-statistic", choices=("rms", "absmax"), default="rms")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quiet-text", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gs = args.group_size
    profile_name = args.profile
    profile = PROFILES[profile_name]
    mode = profile["mode"]
    if profile.get("mixed_mx"):
        weight_format = "mxfp_mixed"
    elif mode == "mxfp8":
        weight_format = "mxfp8"
    else:
        weight_format = "jang_affine"
    progress = ProgressEmitter(json_to_stderr=False, quiet_text=args.quiet_text)

    src, out = args.src.expanduser(), args.out.expanduser()
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))

    if config.get("model_type") != "nanbeige":
        raise SystemExit(f"expected model_type=nanbeige, got {config.get('model_type')!r}")

    n_layers = int(config["num_hidden_layers"])
    num_loops = int(config.get("num_loops", 1)) or 1
    if config.get("loop_loss_weights"):
        num_loops = len(config["loop_loss_weights"]) + 1
    cache_slots = n_layers * num_loops

    # Architecture features this converter/runtime pair does not implement.
    for key in ("enable_double_loop_split", "enable_hyper_connection", "enable_mhc",
                "enable_depth_attention", "loop_share_kv", "qk_layernorm"):
        if config.get(key):
            raise SystemExit(f"source enables {key}=True — unsupported; port the runtime first")
    if config.get("emb_neighbor_num") is not None:
        raise SystemExit("source enables n-gram embeddings — unsupported; port the runtime first")

    print("=" * 72)
    print(f"  Nanbeige (Looped Transformer) -> {profile_name}")
    print("=" * 72)
    print(f"  Source:      {src}")
    print(f"  Output:      {out}")
    print(f"  Layers:      {n_layers}   num_loops: {num_loops}   CACHE SLOTS: {cache_slots}")
    print(f"  Heads:       {config['num_attention_heads']}q / {config['num_key_value_heads']}kv "
          f"x head_dim {config['head_dim']}  (n_heads*head_dim != hidden_size)")
    print(f"  RoPE theta:  {config['rope_theta']:.0f}   max_pos: {config['max_position_embeddings']}")
    print(f"  Bits:        attn={profile['attn']} mlp={profile['mlp']} embed/lm_head={profile['embed']} "
          f"mode={mode} group_size={gs}")
    print(f"  Norm:        plain RMSNorm, NO +1 shift (fp16 passthrough)")

    if mode.startswith("mxfp") or profile.get("mixed_mx"):
        if gs != MX_GROUP_SIZE:
            raise SystemExit(
                f"MX quantization requires group size {MX_GROUP_SIZE}, got {gs}"
            )

    awq_scales = None
    awq_report: dict | None = None
    if args.awq_stats:
        from . import awq as awq_mod

        awq_scales, awq_report = awq_mod.build_scales(
            args.awq_stats,
            n_layers,
            alpha=args.awq_alpha,
            statistic=args.awq_statistic,
        )
        print(
            f"  AWQ:         {len(awq_scales)} fold sites, alpha={args.awq_alpha}, "
            f"statistic={args.awq_statistic}"
        )

    imatrix_stats = None
    if args.imatrix_stats:
        if profile.get("mixed_mx") or mode.startswith("mxfp"):
            raise SystemExit(
                "--imatrix-stats is meaningless for an MX profile: MX groups have "
                "a power-of-two scale derived from the group max and no bias, so "
                "there is no grid for an activation weighting to fit"
            )
        from . import imatrix as imatrix_mod
        from .awq import load_stats

        imatrix_stats = load_stats(args.imatrix_stats)
        print(f"  imatrix:     activation-weighted grid fit, {len(imatrix_mod.CANDIDATES)} candidates")

    progress.phase(1, 3, "scan")
    tensors = _scan_source(src)
    print(f"  Found {len(tensors)} tensors")

    if args.dry_run:
        counts: dict[str, int] = {}
        for name, _shape, _f in tensors:
            b = tier_bits(name, profile)
            k = "fp16" if b is None else f"{tier_mode(b, profile)}-{b}"
            counts[k] = counts.get(k, 0) + 1
        print(json.dumps(counts, indent=2, sort_keys=True))
        progress.done(ok=True, output="dry-run")
        return

    out.mkdir(parents=True, exist_ok=True)
    for stale in list(out.glob("*.safetensors")) + list(out.glob("model.safetensors.index.json")):
        stale.unlink()

    shard_idx = 0
    shard_tensors: dict[str, np.ndarray] = {}
    shard_bytes = 0
    shard_map: dict[str, str] = {}
    overrides: dict[str, dict] = {}
    n_quant = n_pass = 0

    def flush_shard() -> None:
        nonlocal shard_idx, shard_tensors, shard_bytes
        if not shard_tensors:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}-of-XXXXX.safetensors"
        save_file(shard_tensors, str(out / fname))
        for k in shard_tensors:
            shard_map[k] = fname
        print(f"    Shard {shard_idx}: {len(shard_tensors)} tensors, {shard_bytes / 1e9:.2f} GB")
        shard_tensors, shard_bytes = {}, 0

    def add_tensor(name: str, arr: np.ndarray) -> None:
        nonlocal shard_bytes
        shard_tensors[name] = arr
        shard_bytes += arr.nbytes
        if shard_bytes >= MAX_SHARD:
            flush_shard()

    progress.phase(2, 3, "convert")
    from tqdm import tqdm

    # Proof state for the AWQ fold invariant, taken on layer 0's attention site.
    # Checking only that the product is preserved passes vacuously when the fold
    # silently did nothing, so the norm's movement is recorded too.
    proof: dict = {}
    n_scaled = n_folded = 0
    imatrix_report: dict = {"tensors": 0, "packing_rejected": [], "no_statistic": []}

    for name, shape, sf_path in tqdm(tensors, desc="  Processing"):
        bits = tier_bits(name, profile)
        tensor = _load_tensor(sf_path, name, shape)

        # ---- AWQ: scale salient input channels, absorb 1/s into the norm ----
        # Applied to the SOURCE weight before any quantization decision, so the
        # quantizer sees the flattened channel magnitudes.
        if awq_scales is not None:
            from . import awq as awq_mod

            site = awq_mod.fold_site(name)
            if site is not None and site in awq_scales:
                sc = awq_scales[site]
                if tensor.shape[-1] != sc.shape[0]:
                    raise SystemExit(
                        f"AWQ scale width {sc.shape[0]} != {name} width {tensor.shape[-1]}"
                    )
                if site == (0, "input_layernorm"):
                    proof["norm_before"] = tensor.copy()
                tensor = tensor / sc
                if site == (0, "input_layernorm"):
                    proof["norm_after"] = tensor.copy()
                n_folded += 1
            else:
                csite = awq_mod.consumer_site(name)
                if csite is not None and csite in awq_scales:
                    sc = awq_scales[csite]
                    if tensor.shape[-1] != sc.shape[0]:
                        raise SystemExit(
                            f"AWQ scale width {sc.shape[0]} != {name} in-features "
                            f"{tensor.shape[-1]}"
                        )
                    if name.endswith("layers.0.self_attn.q_proj.weight"):
                        proof["w_before"] = tensor.copy()
                    tensor = tensor * sc[None, :]
                    if name.endswith("layers.0.self_attn.q_proj.weight"):
                        proof["w_after"] = tensor.copy()
                    n_scaled += 1

        if bits is None or tensor.ndim < 2:
            # Norms pass through untouched — NO +1 shift for nanbeige.
            add_tensor(name, tensor.astype(np.float16))
            n_pass += 1
        else:
            t_mode = tier_mode(bits, profile)
            imat_used = False
            if imatrix_stats is not None and t_mode == "affine":
                from . import imatrix as imatrix_mod
                from .allocate import _act_key

                key = _act_key(name)
                v = imatrix_stats.get(f"{key}.mean_sq") if key else None
                if v is not None and v.shape[0] == tensor.shape[-1]:
                    w, s, b, rep = imatrix_mod.quantize_group_search(
                        tensor, v, bits=bits, group_size=gs
                    )
                    # A packing failure is never shipped: fall back to mx.quantize
                    # RTN for that tensor and record it.
                    if rep["packed_ok"]:
                        imat_used = True
                        imatrix_report["tensors"] += 1
                    else:
                        imatrix_report["packing_rejected"].append(name)
                elif key is not None:
                    imatrix_report["no_statistic"].append(name)
            if not imat_used:
                w, s, b = _quantize(tensor, bits=bits, group_size=gs, mode=t_mode)
            base = name[: -len(".weight")]
            add_tensor(f"{base}.weight", w)
            add_tensor(f"{base}.scales", s)
            if b is not None:
                add_tensor(f"{base}.biases", b)
            # A per-module override is required whenever EITHER the width or the
            # mode differs from the bundle default: a mixed-MX bundle whose
            # mxfp4 tensors carry no override loads entirely as mxfp8 and emits
            # garbage (feedback_mlx_per_module_quant_key).
            if bits != profile["top"] or t_mode != profile["mode"]:
                overrides[base] = {"group_size": gs, "bits": bits, "mode": t_mode}
            n_quant += 1
            del w, s, b
        del tensor
        if (n_quant + n_pass) % 40 == 0:
            gc.collect()
            mx.clear_cache()

    flush_shard()

    # ---- AWQ fold invariant ------------------------------------------------
    # The layer computes (x_hat * norm) @ W.T, so norm[c] * W[:, c] must be
    # unchanged; and the norm must actually have moved, or the first check is
    # vacuous. A sign or direction error in an AWQ fold is otherwise SILENT.
    if awq_scales is not None:
        from . import awq as awq_mod

        missing = {"w_before", "w_after", "norm_before", "norm_after"} - set(proof)
        if missing:
            raise SystemExit(f"AWQ proof state incomplete: missing {sorted(missing)}")
        inv = awq_mod.prove_fold_invariant(
            proof["w_before"], proof["w_after"],
            proof["norm_before"], proof["norm_after"],
        )
        print(
            f"  AWQ invariant (layer 0 attn): product rel-err {inv['product_rel_err']:.3e}, "
            f"norm moved by {inv['norm_max_abs_change']:.4f}"
        )
        if inv["product_rel_err"] > 1e-5:
            raise SystemExit(
                f"AWQ fold is NOT function-preserving: norm*W changed by "
                f"{inv['product_rel_err']:.3e}"
            )
        if inv["norm_max_abs_change"] <= 0.0:
            raise SystemExit(
                "AWQ fold did not move the norm — the invariant check passed "
                "vacuously and no scaling was actually applied"
            )
        awq_report.update(
            {
                "scaled_consumers": n_scaled,
                "folded_norms": n_folded,
                "folded_into": "producing RMSNorm (no +1 shift)",
                "not_folded": list(awq_mod.NOT_NORM_FED),
                "invariant": inv,
            }
        )

    progress.phase(3, 3, "write")
    for idx in range(1, shard_idx + 1):
        old = out / f"model-{idx:05d}-of-XXXXX.safetensors"
        if old.exists():
            old.rename(out / f"model-{idx:05d}-of-{shard_idx:05d}.safetensors")
    shard_map = {k: v.replace("XXXXX", f"{shard_idx:05d}") for k, v in shard_map.items()}

    # safetensors' reference serializer does not order payloads by dtype, so a
    # mixed F16/U32 shard lands most U32 payloads at offsets 2 mod 4 and MLX has
    # to allocate resident aligned copies. Rewrite each shard container (bytes,
    # names, shapes and dtypes unchanged) and FAIL if any payload is still
    # misaligned — a misaligned bundle must never reach the Hub.
    for fname in sorted(set(shard_map.values())):
        shard_path = out / fname
        rewrite_aligned_safetensors(shard_path)
        count, unaligned = verify_safetensors_alignment(shard_path)
        if unaligned:
            raise SystemExit(f"{fname}: {unaligned}/{count} payloads still misaligned")
        print(f"    Aligned {fname}: {count} payloads, 0 misaligned")

    total_size = sum((out / f).stat().st_size for f in set(shard_map.values()))
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"format": weight_format, "total_size": total_size}, "weight_map": shard_map},
            indent=2,
        ),
        encoding="utf-8",
    )

    for fname in SIDECAR_FILES:
        srcf = src / fname
        if srcf.exists():
            shutil.copy2(srcf, out / fname)

    # Nanbeige ships the chat template only inside tokenizer_config.json; the
    # Swift/jinja runtimes expect a standalone chat_template.jinja alongside it.
    tmpl_src = src / "chat_template.jinja"
    if tmpl_src.exists():
        shutil.copy2(tmpl_src, out / "chat_template.jinja")
    else:
        tok_cfg = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
        template = tok_cfg.get("chat_template")
        if isinstance(template, str) and template.strip():
            (out / "chat_template.jinja").write_text(template, encoding="utf-8")
        else:
            raise SystemExit("no chat_template found in source tokenizer_config.json")

    config.pop("quantization_config", None)
    config.pop("auto_map", None)  # bundle ships no remote code
    config["weight_format"] = weight_format
    quant_block: dict = {"group_size": gs, "bits": profile["top"], "mode": mode}
    quant_block.update(overrides)
    config["quantization"] = quant_block
    if awq_report is not None:
        config["awq"] = awq_report

    # ── THE contract the runtimes must read ───────────────────────────────
    config["jang_runtime"] = {
        "architecture": "looped_transformer",
        "cache_layout": "looped_kv_v1",
        "num_loops": num_loops,
        "num_hidden_layers": n_layers,
        "cache_slots": cache_slots,
        "cache_slot_formula": "layer_idx + loop_idx * num_hidden_layers",
        "loop_final_norm": "skip" if config.get("skip_loop_final_norm") else "every_loop",
        "shared_layer_weights_across_loops": True,
        "position_ids_shared_across_loops": True,
        "norm_convention": "llama_rmsnorm_no_plus_one",
        "rope": {"type": "neox_half_rotation", "theta": config["rope_theta"],
                 "dims": config["head_dim"], "partial_rotary_factor": 1.0},
        "attention": {"type": "gqa", "n_heads": config["num_attention_heads"],
                      "n_kv_heads": config["num_key_value_heads"],
                      "head_dim": config["head_dim"],
                      "qkv_bias": bool(config.get("attention_bias")),
                      "qk_layernorm": bool(config.get("qk_layernorm")),
                      "n_heads_times_head_dim_equals_hidden": (
                          config["num_attention_heads"] * config["head_dim"] == config["hidden_size"]
                      )},
    }
    caps = build_capabilities({}, config, out)
    if caps is not None:
        config["capabilities"] = caps
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    jang_config = {
        "version": 2,
        "weight_format": weight_format,
        "profile": profile_name,
        "source_model": {"name": src.name, "architecture": "nanbeige"},
        "has_vision": False,
        "has_audio": False,
        "quantization": {
            "method": weight_format,
            "quantization_backend": "mx.quantize",
            "mode": mode,
            "group_size": gs,
            "tier_bits": {"attention": profile["attn"], "mlp": profile["mlp"],
                          "embed": profile["embed"]},
            "norm_convention": "llama_rmsnorm_no_plus_one",
            "per_module_override_count": len(overrides),
            "quantized_tensor_count": n_quant,
            "passthrough_tensor_count": n_pass,
            "mixed_mx": bool(profile.get("mixed_mx")),
            "tier_modes": (
                {str(b): tier_mode(b, profile) for b in sorted({profile["attn"], profile["embed"], profile["mlp"]})}
                if profile.get("mixed_mx")
                else {str(profile["top"]): mode}
            ),
            "awq": awq_report,
            "imatrix": (
                {
                    "applied": imatrix_report["tensors"] > 0,
                    "form": "v_c = E[x_c^2] from the same capture",
                    "consumed_by": "per-group affine range search (standalone reweight)",
                    "tensors_fitted": imatrix_report["tensors"],
                    "packing_rejected": imatrix_report["packing_rejected"],
                    "no_statistic": imatrix_report["no_statistic"],
                }
                if imatrix_stats is not None
                else {"applied": False}
            ),
        },
        "runtime": {
            "architecture": "looped_transformer",
            "num_loops": num_loops,
            "cache_slots": cache_slots,
            "total_weight_bytes": total_size,
            "total_weight_gb": round(total_size / (1024**3), 2),
        },
    }
    caps = build_capabilities(jang_config, config, out)
    if caps is not None:
        jang_config["capabilities"] = caps
    jang_config["chat"] = _build_chat_block(src, out, config)
    (out / "jang_config.json").write_text(json.dumps(jang_config, indent=2), encoding="utf-8")

    print(f"\n  Quantized {n_quant} tensors, passed through {n_pass}")
    print(f"  Per-module overrides: {len(overrides)}")
    print(f"  Total: {total_size / 1024**3:.2f} GB across {shard_idx} shard(s)")
    print(f"  cache_slots stamped: {cache_slots}")
    progress.done(ok=True, output=str(out))


if __name__ == "__main__":
    main()
