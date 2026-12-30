"""Universal multi-family JANG / JANGH / JANGHT planner, encoder, and bundle assembler.

Supports every architecture registered in ``jang_tools.pipeline.families``:
  - ``qwen4_moe``     (Qwen4 30B/35B-A3B, Qwen4-Exp / Qwen3.8-Flash-Next)
  - ``muse_glimmer``  (Muse-Glimmer 1.5 Dense VL + DFlash-2)
  - ``qwen3_next``    (Qwen3-Next / Qwen3.5-3.8 MoE)
  - ``deepseek_v4``   (DeepSeek V4.1-Flash-1214 / V4 / V3 MLA + DSA + mHC + Engram)
  - ``qwen_dense``    (Qwen 27B Dense / Qwen2/3 Dense)
  - ``nemotron``      (Nemotron-H / Omni / Bolt Mamba-2 + Relu2 MoE)
  - ``gemma4``, ``inkling2``, ``ling3``, ``minimax_m3``, ``mimo_v2``, ``glm5_next``,
    ``lfm2``, ``generic_moe``, ``generic_dense``.

Produces 16 KiB APFS-aligned, runtime-ready bundles with exact ``config.json``
per-module ``quantization``, ``jangt``, ``jangtq``, and ``jang_config`` contracts
and whole-model ``bpw`` accounting (excluding SSD PLE / Engram tables and drafters).
"""
from __future__ import annotations

import json
import math
import re
import shutil
import struct
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as sf_save_torch

from ..fp8 import fp8_block_repeats
from ..format.aligned_safetensors import (
    DEFAULT_PAGE_ALIGN,
    rewrite_aligned_safetensors,
    verify_safetensors_page_alignment,
)
from ..jangt.cuda_encode import encode_jangt_matrix_torch
from ..jangt.fractional import (
    GAUSSIAN_MSE,
    L_DEFAULT,
    SUPPORTED_RATES,
    V1_COMPAT_RATES,
    jangt_bytes_exact,
    jangt_v1_header,
    jangt_v2_header,
    normalize_rate,
)
from .families import FamilySpec, classify_tensor_role, detect_family
from .fp4_int8_codec import E2M1_FLOAT, encode_mxfp4_to_int8_direct
from .joint_allocator import (
    AllocatableUnit,
    FormatOption,
    GIB,
    ROLE_MIN_EFFECTIVE_BITS,
    solve_joint_knapsack,
)
from .mismatch_gptq import (
    CUBIC_PARAMS,
    MismatchStats,
    affine_mismatch_gptq,
    affine_mse_clip_torch,
    affine_rtn_raw_torch,
    affine_stage1_int8_crest,
    h32_torch,
    jangh_als_rtn_torch,
    jangh_mismatch_gptq,
    odd_cubic_codebook,
    pack_bitstream_torch,
    transform_mismatch_stats,
)


COPY_ROOT_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "configuration.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tiktoken.model",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)
# LICENSE.txt, NOTICE, LICENSE-MODEL.md, ...: redistributing a bundle usually requires them
_LICENSE_FILE_RE = re.compile(r"(licen[cs]e|notice)([._-].*)?", re.IGNORECASE)

SIDECAR_SUBDIRS = ("dflash2", "dfly2", "dfly", "dspark", "mtp_draft", "engram")

_DRAFTER_KEEP_PATTERNS = (
    "predecessor_codebook",
    "successor_codebook",
    "codebook",
    "embed_tokens",
    "lm_head",
    "norm",
    "bias",
    "rotary",
    "inv_freq",
)


def parse_component_spec(raw: Any) -> Optional[dict[str, Any]]:
    """Parse a per-component quantization spec string or dict.

    Accepts forms such as:
      - ``"affine:4"``, ``"affine:4:32"``, ``"aff4"``, ``"q4"``, ``"4"``
      - ``"jangh:3"``, ``"jangtq2:3"``, ``"jh3"``
      - ``"jangt:2.0"``, ``"jt2.5"``
      - ``"keep"``, ``"bf16"``, ``"fp16"``, ``"strip"``, ``"skip"``, ``"mxfp8"``, ``"mxfp4_i8"``
    """
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return dict(raw)
    s = str(raw).strip().lower()
    if not s or s == "auto":
        return None
    if s in ("strip", "skip", "none", "off"):
        return {"mode": "skip"}
    if s in ("keep", "bf16", "fp16", "lossless"):
        return {"mode": "keep"}
    if s == "mxfp8":
        return {"mode": "mxfp8"}
    if s in ("mxfp4_i8", "fp4_int8"):
        return {"mode": "mxfp4_i8"}
    if s.startswith(("jangt:", "jt")):
        val = s.split(":", 1)[1] if ":" in s else s[2:]
        return {"mode": "jangt", "kbits": normalize_rate(float(val)), "max_outliers": 0}
    if s.startswith(("jangtq2:", "jangh:", "jh")):
        val = s.split(":", 1)[1] if ":" in s else s[2:]
        bits = int(float(val))
        return {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
    if s.startswith(("affine:", "aff", "q")):
        body = s.split(":", 1)[1] if ":" in s else (s[3:] if s.startswith("aff") else s[1:])
        parts = body.split(":")
        bits = int(float(parts[0]))
        gs = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else (32 if bits <= 2 else 64)
        return {"mode": "affine", "bits": bits, "group_size": gs}
    if s.isdigit():
        bits = int(s)
        return {"mode": "affine", "bits": bits, "group_size": 32 if bits <= 2 else 64}
    raise ValueError(f"Unrecognized component quantization spec: {raw!r}")


def _quantize_sidecar_drafter_safetensors(
    src_path: Path,
    dst_path: Path,
    *,
    bits: int,
    group_size: int = 64,
    page_align: int = DEFAULT_PAGE_ALIGN,
    dev: torch.device = torch.device("cpu"),
) -> dict[str, dict[str, Any]]:
    """Pre-quantize DFlash-2 / DFly2 drafter 2D linears while keeping Markov codebooks raw BF16."""
    out_tensors: dict[str, torch.Tensor] = {}
    quant_entries: dict[str, dict[str, Any]] = {}
    with safe_open(str(src_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            t = sf.get_tensor(k)
            kl = k.lower()
            should_keep = (
                t.ndim != 2
                or int(t.shape[-1]) % group_size != 0
                or not k.endswith(".weight")
                or any(pat in kl for pat in _DRAFTER_KEEP_PATTERNS)
            )
            if should_keep:
                out_tensors[k] = t.contiguous()
            else:
                base = k[: -len(".weight")]
                pk, sc, bi, _ = encode_tensor_affine_torch(
                    t, bits=bits, group_size=group_size, use_mse_clip=True, device=dev
                )
                out_tensors[base + ".weight"] = torch.from_numpy(pk)
                out_tensors[base + ".scales"] = torch.from_numpy(sc)
                out_tensors[base + ".biases"] = torch.from_numpy(bi)
                quant_entries[base] = {"mode": "affine", "bits": bits, "group_size": group_size}

    tmp = dst_path.parent / f".{dst_path.name}.tmp"
    sf_save_torch(out_tensors, str(tmp))
    if page_align > 0:
        rewrite_aligned_safetensors(tmp, dst_path, page_align=page_align)
        verify_safetensors_page_alignment(dst_path, page_align=page_align)
        tmp.unlink()
    else:
        tmp.rename(dst_path)
    return quant_entries

_EXPERT_UNSTACKED_RE = re.compile(
    r"^(.*(?:\.experts))\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.(?:weight|weight_packed)$"
)
_PROJ_CANONICAL = {
    "w1": "gate_proj",
    "w3": "up_proj",
    "w2": "down_proj",
    "gate_proj": "gate_proj",
    "up_proj": "up_proj",
    "down_proj": "down_proj",
}

# Qwen4 zero-centered norm suffixes (+1 applied at bundle convert; excludes linear_attn.norm & mtp.pre_fc_norm_*)
QWEN4_PLUS_ONE_SUFFIXES = (
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".q_layernorm.weight",
    ".k_layernorm.weight",
)

_QWEN4_PLE_SHARD_RE = re.compile(r"^(.*\.ple)\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")

# Empirical H-NMSE priors grounded in M5 Max MPS crossover sweeps
_JANGH_NMSE = {2: 0.0326, 3: 0.0092, 4: 0.00256, 6: 0.00027}
_AFFINE_NMSE = {2: 0.0550, 3: 0.0102, 4: 0.00219, 6: 0.000124, 8: 0.000008}


def jangtq_v2_header(
    widths: Sequence[int] = (2, 3, 4),
    rotation: str = "hadamard32",
) -> dict[str, Any]:
    """Build ``config.json['jangtq']`` metadata block for JANGH (H32 odd-cubic) kernels."""
    books: dict[str, dict[str, Any]] = {}
    for b in sorted(set(int(w) for w in widths) | {2, 3, 4}):
        al, be = CUBIC_PARAMS[b]
        books[str(b)] = {
            "alpha": al,
            "beta": be,
            "levels": [float(x) for x in odd_cubic_codebook(b)],
        }
    return {
        "version": 2,
        "packing": "lsb-bitstream",
        "scale_dtype": "float16",
        "codebook_family": "odd-cubic",
        "rotation": rotation,
        "codebooks": books,
    }


def _find_sibling_scale_key(name: str, all_keys: Mapping[str, Any]) -> Optional[str]:
    """Locate the matching FP8 / MXFP4 / NVFP4 sibling scale tensor for ``name``, if any."""
    cands: list[str] = [name + "_scale", name + "_scale_inv"]
    if name.endswith(".weight_packed"):
        base = name[: -len(".weight_packed")]
        cands = [
            base + ".weight_scale",
            base + ".scale",
            base + ".weight_scale_inv",
        ] + cands
    elif name.endswith(".weight"):
        base = name[: -len(".weight")]
        cands = [
            base + ".scale",
            base + ".weight_scale",
            base + ".weight_scale_inv",
            base + "_scale",
            base + "_scale_inv",
        ] + cands
    for c in cands:
        if c in all_keys:
            return c
    return None


def _find_sibling_global_scale_key(name: str, all_keys: Mapping[str, Any]) -> Optional[str]:
    """Locate NVFP4 ``weight_global_scale`` sibling for ``name``, if any."""
    for suffix in (".weight_packed", ".weight"):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            for cand in (base + ".weight_global_scale", base + ".global_scale"):
                if cand in all_keys:
                    return cand
    return None


def _find_sibling_input_scale_key(name: str, all_keys: Mapping[str, Any]) -> Optional[str]:
    """Locate NVFP4 ``input_global_scale`` / ``input_scale`` sibling for ``name``, if any."""
    for suffix in (".weight_packed", ".weight"):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            for cand in (base + ".input_global_scale", base + ".input_scale"):
                if cand in all_keys:
                    return cand
    return None


def _check_zero_run(name: str, t: torch.Tensor, *, ling_draft: bool = False) -> None:
    """Check raw dense source weights, never quantized codes, scales or bias padding."""
    if not name.endswith(".weight") or t.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    norm = t.ndim == 1 and "norm" in name.lower()
    # A missing page can cross a short norm. Probe half a block apart so an
    # unaligned run cannot fall between probes. Only inspect suspect windows.
    block = 256 if norm else 4096
    if t.nbytes < block:
        return
    data = t.view(torch.uint8).numpy().reshape(-1)
    stride = block // 2
    probes = np.ndarray((len(data) // stride,), np.uint64, buffer=data, strides=(stride,))
    for i in np.flatnonzero(probes == 0):
        start = max(0, (int(i) - 1) * stride)
        at = data[start:start + 2 * block].tobytes().find(bytes(block))
        if at < 0:
            continue
        # Whole rows of zeros are normal, such as the words a tokenizer does not use. A hole begins or ends inside a row.
        if t.ndim > 1:
            row = t.shape[-1] * t.element_size()  # also in stacked experts [E, N, K]
            first, last = (start + at) // row, (start + at + block - 1) // row
            if not data[first * row:(last + 1) * row].any():
                continue
        # Entire zero tensors can be intentional (including zero-centered norms).
        # Ling DSpark's multiplicative layer norms are not zero-centered.
        if not (norm and ling_draft) and not data.any():
            return
        raise ValueError(f"Suspicious zero-filled block in source tensor {name}. Check the original shard.")


def read_checkpoint_headers(model_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Read tensor ``{name: {dtype, shape, logical_shape, native_format, scale_key}}`` from headers only."""
    idx_path = model_dir / "model.safetensors.index.json"
    expected: dict[str, list[str]] = {}
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        wm: dict[str, str] = dict(idx["weight_map"])
        for key, shard in wm.items():
            expected.setdefault(shard, []).append(key)
        shard_files = sorted(expected)
    else:
        sf_files = sorted(p.name for p in model_dir.glob("*.safetensors"))
        if not sf_files:
            raise FileNotFoundError(f"No safetensors files found in {model_dir}")
        shard_files = sf_files
        wm = {}

    meta: dict[str, dict[str, Any]] = {}
    for fname in shard_files:
        fpath = model_dir / fname
        with open(fpath, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        # Both planning and conversion iterate over headers, so an omitted
        # weight would otherwise disappear even when the index lists it.
        for key in expected.get(fname, ()):
            if key not in hdr:
                raise ValueError(f"Missing source tensor {key} in {fname}")
        for k, v in hdr.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            shp = [int(x) for x in v.get("shape", [])]
            meta[k] = {
                "dtype": str(v.get("dtype", "BF16")),
                "shape": shp,
                "logical_shape": list(shp),
                "native_format": None,
                "scale_key": None,
                "global_scale_key": None,
                "input_scale_key": None,
                "is_scale_sibling": False,
            }
            if k not in wm:
                wm[k] = fname

    # Link native NVFP4 (U8 nibbles + F8_E4M3 g16 scale + F32 weight_global_scale),
    # MXFP4 (U8 nibbles + E8M0/U8 g32 scale), and FP8 (F8_E4M3 + E8M0/F32 scale) siblings
    for k, info in meta.items():
        dt = info["dtype"].upper()
        shp = info["shape"]
        if len(shp) < 2:
            continue
        sk = _find_sibling_scale_key(k, meta)
        if sk is None:
            continue
        s_info = meta[sk]
        s_shp = s_info["shape"]
        gsk = _find_sibling_global_scale_key(k, meta)
        isk = _find_sibling_input_scale_key(k, meta)
        if dt in ("U8", "I8") and len(s_shp) == len(shp) and s_shp[:-1] == shp[:-1] and s_shp[-1] * 8 == shp[-1]:
            info["native_format"] = "nvfp4"
            info["scale_key"] = sk
            info["global_scale_key"] = gsk
            info["input_scale_key"] = isk
            info["logical_shape"] = shp[:-1] + [shp[-1] * 2]
            s_info["is_scale_sibling"] = True
            if gsk is not None:
                meta[gsk]["is_scale_sibling"] = True
            # ModelOpt stores a multiplier instead of the reciprocal weight_global_scale.
            scale2 = k.rsplit(".", 1)[0] + ".weight_scale_2"
            if gsk is None and scale2 in meta:
                info["scale2_key"] = scale2
                meta[scale2]["is_scale_sibling"] = True
            if isk is not None:
                meta[isk]["is_scale_sibling"] = True
        elif dt in ("U8", "I8") and len(s_shp) == len(shp) and s_shp[:-1] == shp[:-1] and s_shp[-1] * 16 == shp[-1]:
            info["native_format"] = "mxfp4"
            info["scale_key"] = sk
            info["logical_shape"] = shp[:-1] + [shp[-1] * 2]
            s_info["is_scale_sibling"] = True
        elif dt in ("F8_E4M3", "F8_E4M3FN", "F8_E5M2"):
            is_vec32 = (
                len(s_shp) == len(shp)
                and s_shp[:-1] == shp[:-1]
                and s_shp[-1] * 32 == shp[-1]
                and s_info["dtype"].upper() in ("F8_E8M0", "U8")
            )
            info["native_format"] = "mxfp8" if is_vec32 else "fp8_block"
            info["scale_key"] = sk
            s_info["is_scale_sibling"] = True

    return meta, wm


def _e8m0_to_f32_torch(scale_t: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 power-of-two decode of OCP E8M0 scales (``float8_e8m0fnu`` or ``uint8``)."""
    u8 = scale_t.view(torch.uint8).to(torch.int32)
    return torch.where(u8 == 0, torch.zeros_like(u8, dtype=torch.float32), (u8 << 23).view(torch.float32))


def _apply_nvfp4_scale_2(scale_t: torch.Tensor, scale2_t: torch.Tensor) -> torch.Tensor:
    """Multiply FP8 E4M3 block scales by ModelOpt's scalar or per-expert ``weight_scale_2``."""
    if scale_t.dtype == torch.uint8:
        scale_t = scale_t.view(torch.float8_e4m3fn)
    scale2 = scale2_t.float()
    while scale2.ndim < scale_t.ndim:
        scale2 = scale2.unsqueeze(-1)
    return scale_t.float() * scale2


@torch.no_grad()
def _dequant_native_fp_tensor(
    raw_t: torch.Tensor,
    scale_t: Optional[torch.Tensor],
    native_fmt: Optional[str],
    global_scale_t: Optional[torch.Tensor] = None,
    config: Optional[dict] = None,
) -> torch.Tensor:
    """Dequantize native NVFP4 / MXFP4 / MXFP8 / block-FP8 weight tensor to float32."""
    if native_fmt == "nvfp4":
        if scale_t is None:
            raise ValueError("NVFP4 weight requires sibling FP8 E4M3 scale tensor")
        u8 = raw_t.view(torch.uint8)
        lut = torch.from_numpy(E2M1_FLOAT).to(device=u8.device, dtype=torch.float32)
        lo = lut[(u8 & 0x0F).long()]
        hi = lut[((u8 >> 4) & 0x0F).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
        if scale_t.dtype == torch.uint8:
            sf = scale_t.view(torch.float8_e4m3fn).to(device=u8.device, dtype=torch.float32)
        else:
            sf = scale_t.to(device=u8.device, dtype=torch.float32)
        if global_scale_t is not None:
            wgs = global_scale_t.to(device=u8.device, dtype=torch.float32)
            # compressed-tensors NVFP4 stores reciprocal weight_global_scale (s2 = 1 / wgs)
            inv_wgs = torch.where(wgs.abs() > 1e-30, 1.0 / wgs, torch.ones_like(wgs))
            while inv_wgs.ndim < sf.ndim:
                inv_wgs = inv_wgs.unsqueeze(-1)
            sf = sf * inv_wgs
        G = sf.shape[-1]
        return (vals.reshape(*vals.shape[:-1], G, 16) * sf.unsqueeze(-1)).reshape(*vals.shape)

    if native_fmt == "mxfp4":
        if scale_t is None:
            raise ValueError("MXFP4 weight requires sibling E8M0 scale tensor")
        u8 = raw_t.view(torch.uint8)
        lut = torch.from_numpy(E2M1_FLOAT).to(device=u8.device, dtype=torch.float32)
        lo = lut[(u8 & 0x0F).long()]
        hi = lut[((u8 >> 4) & 0x0F).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
        sf = _e8m0_to_f32_torch(scale_t.to(device=u8.device))
        G = sf.shape[-1]
        return (vals.reshape(*vals.shape[:-1], G, 32) * sf.unsqueeze(-1)).reshape(*vals.shape)

    if native_fmt in ("mxfp8", "fp8_block"):
        wf = raw_t.to(torch.float32)
        if scale_t is None:
            return wf
        if scale_t.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8)):
            sf = _e8m0_to_f32_torch(scale_t.to(device=wf.device))
        else:
            sf = scale_t.to(device=wf.device, dtype=torch.float32)
        if sf.ndim == wf.ndim:
            block = None
            if native_fmt == "fp8_block" and wf.ndim == 2:
                block = fp8_block_repeats(wf.shape, sf.shape, config)
            for dim in range(wf.ndim):
                if sf.shape[dim] != wf.shape[dim]:
                    rep = block[dim] if block else math.ceil(wf.shape[dim] / sf.shape[dim])
                    sf = sf.repeat_interleave(rep, dim=dim).narrow(dim, 0, wf.shape[dim])
            return wf * sf
        return wf * sf

    return raw_t


def _per_row_mxfp8_scales(scale_t: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Losslessly expand 32x32-block E8M0 scales ``[N/32, K/32]`` to the per-row ``[N, K/32]`` the CUDA loader reads."""
    if scale_t.ndim == 2 and scale_t.shape[0] != n_rows and scale_t.shape[0] * 32 == n_rows:
        return scale_t.view(torch.uint8).repeat_interleave(32, dim=0).view(scale_t.dtype)
    return scale_t


def _affine_bytes(n_elems: int, bits: int, group_size: int) -> int:
    return int(round(n_elems * (bits / 8.0 + 4.0 / group_size)))


def _jangh_bytes(E: int, N: int, K: int, bits: int) -> int:
    return E * N * ((K * bits) // 8 + 2)


def _is_force_keep_tensor(
    name: str,
    shape: Sequence[int],
    dtype: str,
    family: FamilySpec,
    native_format: Optional[str] = None,
) -> bool:
    if len(shape) < 2:
        return True
    if native_format is None and dtype.upper() in ("I64", "I32", "U32", "I16", "I8", "U8", "BOOL"):
        return True
    if shape[-1] % 32 != 0:
        return True
    nl = name.lower()
    if native_format is None and any(re.search(p, nl) for p in family.source_precision_regex):
        return True
    if any(p in nl for p in family.force_keep_patterns):
        return True
    if nl.endswith((".bias", ".conv1d.weight", ".conv1d_weight", ".d", "_scale_inv", ".scale_inv", ".scales", ".scale", "_scale", ".weight_scale")):
        return True
    return False


def _layer_sensitivity_prior(layer_idx: Optional[int], num_layers: int) -> float:
    if layer_idx is None or num_layers <= 1:
        return 1.0
    pos = layer_idx / float(max(num_layers - 1, 1))
    edge = 1.6 * math.exp(-layer_idx / 2.5) + 1.3 * math.exp(-(num_layers - 1 - layer_idx) / 3.0)
    return 0.7 + edge + 0.15 * pos


def _role_sensitivity_multiplier(role: str) -> float:
    return {
        "lm_head": 14.0,
        "router": 12.0,
        "indexer": 10.0,
        "mla_latent": 8.0,
        "attn_o": 6.5,
        "ssm_out": 6.5,
        "linear_attn_out": 6.0,
        "hyper_connection": 6.0,
        "embed": 5.5,
        "shared_expert": 5.0,
        "attn_qkv": 4.0,
        "linear_attn_in": 3.5,
        "vision_aligner": 3.5,
        "vision": 1.8,
        "dense_dn": 1.35,
        "dense_gu": 1.0,
        "routed_dn": 1.15,
        "routed_gu": 1.0,
        "drafter": 1.0,
    }.get(role, 1.0)


def _option_from_name(opt_name: str) -> dict[str, Any]:
    if opt_name == "keep" or opt_name == "bf16":
        return {"mode": "keep"}
    if opt_name == "mxfp8":
        return {"mode": "mxfp8"}
    if opt_name == "mxfp4_i8":
        return {"mode": "mxfp4_i8"}
    if opt_name.startswith("jt"):
        body = opt_name[2:]
        use_cs = False
        n_out = 0
        if body.endswith("_cs"):
            use_cs = True
            body = body[:-3]
        if "_o" in body:
            k_str, o_str = body.split("_o", 1)
            n_out = int(o_str)
        else:
            k_str = body
        k = float(k_str)
        k_val: int | float = int(k) if k.is_integer() else k
        spec: dict[str, Any] = {"mode": "jangt", "kbits": k_val, "max_outliers": n_out}
        if use_cs:
            spec["use_col_scale"] = True
        return spec
    if opt_name.startswith("jh"):
        b = int(opt_name[2:])
        return {"mode": "jangtq2", "bits": b, "rotation": "hadamard32"}
    if opt_name.startswith("aff"):
        p = opt_name[3:].split("_g")
        return {"mode": "affine", "bits": int(p[0]), "group_size": int(p[1]) if len(p) > 1 else 64}
    raise ValueError(f"Unknown format option name: {opt_name!r}")


def _build_unit_options(
    *,
    role: str,
    E: int,
    N: int,
    K: int,
    sensitivity: float,
    family: FamilySpec,
    mode: str,
    allow_v2_fractional: bool,
    allow_dense_jangt: bool,
    is_fp8_tensor: bool = False,
    is_mxfp4_tensor: bool = False,
    preserve_fp4_int8: bool = False,
    cuda_tp: int = 1,
) -> list[FormatOption]:
    n_elems = E * N * K
    opts: list[FormatOption] = []
    rates = SUPPORTED_RATES if allow_v2_fractional else V1_COMPAT_RATES
    tp = max(1, int(cuda_tp))

    # Preserve bit-exact MXFP8 trunk when present on FP8-trunk families (e.g., DeepSeek V4.1)
    if is_fp8_tensor and family.native_fp8_trunk and role not in ("routed_gu", "routed_dn", "ple_table"):
        nb = n_elems + (n_elems // 32)
        opts.append(FormatOption("mxfp8", nb, sensitivity * 0.00001, 8.25, "fp8"))
        return opts

    # Router: keep FP16/BF16 passthrough or 8-bit affine
    if role == "router":
        opts.append(FormatOption("aff8_g64", _affine_bytes(n_elems, 8, 64), sensitivity * _AFFINE_NMSE[8], 8.5, "affine"))
        opts.append(FormatOption("keep", n_elems * 2, 0.0, 16.0, "bf16"))
        return opts

    # Bit-exact INT8-direct MXFP4 preservation option for native MXFP4 sources
    if preserve_fp4_int8 and is_mxfp4_tensor and K % 128 == 0:
        # 4 bits/weight + 2-bit shift/32 + FP32 row scale = 4.0625 bpw + 4*E*N bytes
        nb_fp4 = (n_elems // 2) + (n_elems // 128) + E * N * 4
        opts.append(FormatOption("mxfp4_i8", nb_fp4, sensitivity * 0.00002, nb_fp4 * 8.0 / n_elems, "fp4_i8"))

    # Affine options available for every role (include 2-bit for routed experts in affine/2K mode)
    affine_bits = (
        (2, 3, 4, 6, 8)
        if (role in ("routed_gu", "routed_dn") and mode == "affine")
        else ((3, 4, 6, 8) if role in ("routed_gu", "routed_dn", "dense_gu", "dense_dn") else (4, 6, 8))
    )
    for b in affine_bits:
        gs = 32 if (K < 128 or role == "ple_table") else 64
        if K % gs != 0:
            gs = 32
        nb = _affine_bytes(n_elems, b, gs)
        opts.append(FormatOption(f"aff{b}_g{gs}", nb, sensitivity * _AFFINE_NMSE[b], nb * 8.0 / n_elems, "affine"))

    # Add JANGH / JANGT options for compressible MLP/expert roles (enforcing CUDA TP Hadamard divisibility)
    is_mlp_role = role in ("routed_gu", "routed_dn", "dense_gu", "dense_dn")
    if is_mlp_role and mode in ("janght", "jangh", "jangt"):
        can_jangh = (K % (32 * tp) == 0) and mode in ("janght", "jangh")
        if role in ("dense_gu", "dense_dn"):
            can_jangt = allow_dense_jangt and (K % (128 * tp) == 0) and mode in ("janght", "jangt")
        else:
            can_jangt = (K % (128 * tp) == 0) and mode in ("janght", "jangt")

        if can_jangh:
            dn_factor = 0.90 if role.endswith("_dn") else 1.0
            for b in (2, 3, 4):
                nb = _jangh_bytes(E, N, K, b)
                opts.append(FormatOption(f"jh{b}", nb, sensitivity * _JANGH_NMSE[b] * dn_factor, nb * 8.0 / n_elems, "jangh"))

        if can_jangt:
            is_dn = role.endswith("_dn")
            # Empirically measured on real Qwen4-35B & DeepSeek-V4.1 weights with lookahead la=24:
            # o0 + LS jt_cs on down_proj beats o6 outlier columns by 5.5-6.0% at 6-12x less overhead.
            jt_factor = 0.34 if (is_dn and K <= 1024) else 0.28
            max_r = 2.5 if (is_dn and K <= 1024 and mode == "janght") else 3.5
            for r in rates:
                if r > max_r:
                    continue
                r_tag = f"{int(r)}" if float(r).is_integer() else f"{r:g}"
                nb_o0 = jangt_bytes_exact(E, N, K, r, n_out=0, ragged=False)
                opts.append(FormatOption(f"jt{r_tag}", nb_o0, sensitivity * GAUSSIAN_MSE[r] * jt_factor, nb_o0 * 8.0 / n_elems, "jangt"))
                if is_dn:
                    nb_cs = jangt_bytes_exact(E, N, K, r, n_out=0, has_col_scales=True, ragged=False)
                    opts.append(FormatOption(f"jt{r_tag}_cs", nb_cs, sensitivity * GAUSSIAN_MSE[r] * jt_factor * 0.90, nb_cs * 8.0 / n_elems, "jangt"))
                if K >= 1024 and r <= 2.5:
                    nb_o8 = jangt_bytes_exact(E, N, K, r, n_out=8, ragged=False)
                    opts.append(FormatOption(f"jt{r_tag}_o8", nb_o8, sensitivity * GAUSSIAN_MSE[r] * jt_factor * 0.93, nb_o8 * 8.0 / n_elems, "jangt"))

    return opts


def plan_model_janght(
    model_dir: str | Path,
    *,
    target_bpw: Optional[float] = None,
    target_gib: Optional[float] = None,
    mode: str = "janght",
    allow_v2_fractional: bool = False,
    allow_dense_jangt: bool = False,
    preserve_fp4_int8: bool = False,
    cuda_tp: int = 1,
    sensitivity_map: Optional[Mapping[str, float]] = None,
    component_overrides: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Plan optimal mixed-format allocation for ANY supported model family from its real headers.

    Args:
        model_dir: Path to HF checkpoint directory containing ``config.json`` and safetensors.
        target_bpw: Target whole-model resident bits/weight (excluding SSD PLE/Engram & drafters).
        target_gib: Alternative target resident GiB (overrides ``target_bpw`` if set).
        mode: ``"janght"`` (mixed JANGT + JANGH + affine, default), ``"jangh"``, ``"jangt"``, or ``"affine"``.
        allow_v2_fractional: Enable 0.25-bpw v2 trellis rates (``{1.25, 1.75, 2.25, 2.75, 3.5, 4.0}``).
        allow_dense_jangt: Allow JANGT trellis on dense MLP layers (default uses native dense JANGH).
        preserve_fp4_int8: Enable bit-exact ``mxfp4_i8`` preservation option for native MXFP4 weights.
        cuda_tp: Tensor-parallel degree to enforce H128/H32 divisibility for NVIDIA multi-GPU inference.
        sensitivity_map: Optional ``{tensor_name_or_unit_id: scalar_kl_sensitivity}`` overrides.
    """
    mdir = Path(model_dir).expanduser()
    meta, _ = read_checkpoint_headers(mdir)
    family = detect_family(mdir, tensor_names=list(meta.keys()))
    overrides = dict(component_overrides or {})
    vision_mode = str(overrides.get("vision_mode") or "auto").strip().lower()
    mtp_mode = str(overrides.get("mtp_mode") or "preserve").strip().lower()
    ple_mode = str(overrides.get("ple_mode") or "auto").strip().lower()
    gate_up_override = parse_component_spec(overrides.get("gate_up_spec"))
    gate_override = parse_component_spec(overrides.get("gate_spec"))
    up_override = parse_component_spec(overrides.get("up_spec"))
    down_override = parse_component_spec(overrides.get("down_spec"))
    attn_bits_override = overrides.get("attn_bits")
    shared_bits_override = overrides.get("shared_expert_bits")
    embed_bits_override = overrides.get("embed_bits")
    lm_head_bits_override = overrides.get("lm_head_bits")

    # Discover all tensors, separate resident vs excluded (PLE/Engram/drafter) vs passthrough keep
    units: list[AllocatableUnit] = []
    tensor_to_unit: dict[str, str] = {}
    unit_tensors: dict[str, list[str]] = {}
    fixed_keep_bytes = 0
    resident_bf16_params = 0
    excluded_ple_bytes = 0
    excluded_ple_params = 0
    excluded_drafter_bytes = 0
    excluded_drafter_params = 0
    ple_tensors: list[str] = []
    drafter_tensors: list[str] = []
    keep_tensors: list[str] = []

    # Group per-expert unstacked weights (e.g. experts.{e}.{proj}) into one unit per (layer, role)
    # so the knapsack scales cleanly from 30B to 1T MoE models.
    grouped_shapes: dict[str, dict[str, Any]] = {}

    for name in sorted(meta.keys()):
        info = meta[name]
        if info.get("is_scale_sibling"):
            continue
        shape = info["logical_shape"]
        dtype = info["dtype"]
        nfmt = info.get("native_format")
        n_elems = int(math.prod(shape)) if shape else 0
        role, layer_idx = classify_tensor_role(name, family)

        # SSD PLE / Engram tables are handled separately & excluded from resident whole-model bpw
        if role == "ple_table":
            excluded_ple_params += n_elems
            if _is_force_keep_tensor(name, shape, dtype, family, nfmt) or family.ple_quant_bits >= 16:
                bpe = 4 if dtype.upper() == "F32" else 2
                excluded_ple_bytes += n_elems * bpe
                if family.ple_isolated_shards:
                    ple_tensors.append(name)
                else:
                    keep_tensors.append(name)
            else:
                excluded_ple_bytes += _affine_bytes(n_elems, family.ple_quant_bits, family.ple_quant_group_size)
                ple_tensors.append(name)
            continue

        # Native MTP / DSpark drafter tensors are excluded from whole-model bpw
        if role == "drafter":
            excluded_drafter_params += n_elems
            if _is_force_keep_tensor(name, shape, dtype, family, nfmt):
                excluded_drafter_bytes += n_elems * 2
                keep_tensors.append(name)
            else:
                excluded_drafter_bytes += (
                    int(n_elems * 1.25 / 8.0) if family.dspark_separate_sidecar else _affine_bytes(n_elems, 6, 64)
                )
                drafter_tensors.append(name)
            continue

        resident_bf16_params += n_elems
        if _is_force_keep_tensor(name, shape, dtype, family, nfmt):
            bpe = 4 if dtype.upper() == "F32" else 2
            fixed_keep_bytes += n_elems * bpe
            keep_tensors.append(name)
            continue

        # Determine canonical unit_id
        if role in ("routed_gu", "routed_dn", "dense_gu", "dense_dn") and layer_idx is not None:
            uid = f"L{layer_idx:02d}:{role}"
        elif layer_idx is not None and role in ("attn_qkv", "attn_o", "linear_attn_in", "linear_attn_out", "ssm_out", "mla_latent", "indexer", "shared_expert", "hyper_connection", "router"):
            uid = f"L{layer_idx:02d}:{role}"
        elif role in ("embed", "lm_head", "vision", "vision_aligner"):
            uid = role
        else:
            uid = name

        # Extract (E, N, K) for exact format byte accounting
        if len(shape) == 3:
            E, N, K = int(shape[0]), int(shape[1]), int(shape[2])
        else:
            E, N, K = 1, int(shape[0]), int(shape[1])

        # Handle fused Qwen4/Gemma4 gate_up_proj [E, 2*I, H] as two [E, I, H] matrices
        is_fused_gu = name.endswith("gate_up_proj") or name.endswith("gate_up_proj.weight")
        if is_fused_gu:
            E_eff, N_eff, K_eff = E * 2, N // 2, K
        else:
            E_eff, N_eff, K_eff = E, N, K

        entry = grouped_shapes.get(uid)
        if entry is None:
            grouped_shapes[uid] = {
                "role": role,
                "layer_idx": layer_idx,
                "E": E_eff,
                "N": N_eff,
                "K": K_eff,
                "n_elems": n_elems,
                "tensors": [name],
                "is_fp8": (nfmt in ("mxfp8", "fp8_block")) or ("F8" in dtype.upper()),
                "is_mxfp4": nfmt == "mxfp4",
            }
        else:
            entry["E"] += E_eff if (entry["N"] == N_eff and entry["K"] == K_eff) else 0
            if entry["N"] != N_eff or entry["K"] != K_eff:
                entry["N"] = max(1, (entry["n_elems"] + n_elems) // max(entry["E"] * entry["K"], 1))
            entry["n_elems"] += n_elems
            entry["tensors"].append(name)
            entry["is_fp8"] = entry["is_fp8"] and ((nfmt in ("mxfp8", "fp8_block")) or ("F8" in dtype.upper()))
            entry["is_mxfp4"] = entry["is_mxfp4"] and (nfmt == "mxfp4")

    for uid, g in sorted(grouped_shapes.items()):
        role = g["role"]
        s_layer = _layer_sensitivity_prior(g["layer_idx"], max(family.num_layers, 1))
        s_mult = _role_sensitivity_multiplier(role)
        sens = float(sensitivity_map[uid]) if (sensitivity_map and uid in sensitivity_map) else (s_layer * s_mult)
        opts = _build_unit_options(
            role=role,
            E=max(1, g["E"]),
            N=max(1, g["N"]),
            K=max(32, g["K"]),
            sensitivity=sens,
            family=family,
            mode=mode,
            allow_v2_fractional=allow_v2_fractional,
            allow_dense_jangt=allow_dense_jangt,
            is_fp8_tensor=g["is_fp8"],
            is_mxfp4_tensor=g["is_mxfp4"],
            preserve_fp4_int8=preserve_fp4_int8,
            cuda_tp=cuda_tp,
        )
        floor = family.role_min_bits.get(role, ROLE_MIN_EFFECTIVE_BITS.get(role, 1.0))
        units.append(AllocatableUnit(uid, role, opts, min_bits_override=floor))
        unit_tensors[uid] = list(g["tensors"])
        for tname in g["tensors"]:
            tensor_to_unit[tname] = uid

    if target_gib is not None:
        raw_budget = int(target_gib * GIB)
    else:
        bpw_default = 2.5 if family.is_moe else 3.0
        bpw = float(target_bpw if target_bpw is not None else bpw_default)
        raw_budget = int(resident_bf16_params * bpw / 8.0)

    alloc_budget = max(0, raw_budget - fixed_keep_bytes)
    min_feasible = sum(min(o.nbytes for o in u.eligible_options()) for u in units) if units else 0
    clamped_budget = False
    if alloc_budget < min_feasible:
        alloc_budget = min_feasible
        clamped_budget = True

    alloc = solve_joint_knapsack(units, alloc_budget, polish_swaps=True)

    # Build per-tensor execution plan
    tensor_specs: dict[str, dict[str, Any]] = {}
    for tname in keep_tensors:
        tensor_specs[tname] = {"mode": "keep"}
    for tname in ple_tensors:
        if ple_mode == "keep" or family.ple_quant_bits >= 16 or _is_force_keep_tensor(
            tname, meta[tname]["logical_shape"], meta[tname]["dtype"], family, meta[tname].get("native_format")
        ):
            tensor_specs[tname] = {"mode": "keep", "isolated_ple": True}
        elif ple_mode == "q8":
            tensor_specs[tname] = {"mode": "affine", "bits": 8, "group_size": family.ple_quant_group_size, "isolated_ple": True}
        elif ple_mode == "q4":
            tensor_specs[tname] = {"mode": "affine", "bits": 4, "group_size": family.ple_quant_group_size, "isolated_ple": True}
        else:
            tensor_specs[tname] = {
                "mode": "affine",
                "bits": family.ple_quant_bits,
                "group_size": family.ple_quant_group_size,
                "isolated_ple": True,
            }
    dfly_mode_plan = str(overrides.get("dfly_mode") or "auto").strip().lower()
    for tname in drafter_tensors:
        if mtp_mode == "strip" and (tname.startswith("mtp.") or ".mtp." in tname):
            tensor_specs[tname] = {"mode": "skip", "drafter": True}
        elif dfly_mode_plan == "strip" and ("dfly_layers." in tname):
            tensor_specs[tname] = {"mode": "skip", "drafter": True}
        elif family.dspark_separate_sidecar:
            tensor_specs[tname] = {"mode": "dspark_sidecar", "drafter": True}
        elif "dfly_layers." in tname:
            if dfly_mode_plan == "keep":
                tensor_specs[tname] = {"mode": "keep", "drafter": True}
            elif dfly_mode_plan in ("q8", "q6", "q4"):
                dbits = int(dfly_mode_plan[1:])
                tensor_specs[tname] = {"mode": "affine", "bits": dbits, "group_size": 64, "drafter": True}
            else:
                eff_bpw = float(target_bpw if target_bpw is not None else 4.0)
                dbits = 8 if eff_bpw >= 3.5 else 6
                tensor_specs[tname] = {"mode": "affine", "bits": dbits, "group_size": 64, "drafter": True}
        elif mtp_mode in ("q8", "q6", "q4"):
            mbits = int(mtp_mode[1:])
            tensor_specs[tname] = {"mode": "affine", "bits": mbits, "group_size": 64, "drafter": True}
        elif family.family == "qwen4_moe":
            if ".experts." in tname or ".switch_mlp." in tname:
                eff_bpw = float(target_bpw if target_bpw is not None else 4.0)
                mtp_exp_bits = 6 if (mode == "affine" and eff_bpw >= 5.5) else 4
                tensor_specs[tname] = {"mode": "affine", "bits": mtp_exp_bits, "group_size": 64, "drafter": True}
            else:
                tensor_specs[tname] = {"mode": "affine", "bits": 8, "group_size": 64, "drafter": True}
        else:
            tensor_specs[tname] = {"mode": "affine", "bits": 6, "group_size": 64, "drafter": True}
    for uid, opt in alloc.choices.items():
        spec = _option_from_name(opt.name)
        for tname in unit_tensors[uid]:
            tensor_specs[tname] = dict(spec)

    # Apply explicit per-component / modality overrides (up/down/gate/experts/attn/head/vision/mtp)
    if overrides:
        for tname in list(tensor_specs.keys()):
            role, _ = classify_tensor_role(tname, family)
            tl = tname.lower()
            shape = meta[tname]["logical_shape"]
            is_quantizable_2d = len(shape) >= 2 and (shape[-1] % 32 == 0)

            # Vision / VL modality override
            if role in ("vision", "vision_aligner"):
                if vision_mode == "strip":
                    tensor_specs[tname] = {"mode": "skip"}
                elif vision_mode == "keep":
                    tensor_specs[tname] = {"mode": "keep"}
                elif vision_mode in ("q8", "q6", "q4"):
                    vbits = int(vision_mode[1:])
                    is_protected_vis = any(
                        p in tl for p in ("patch_embed", "pos_embed", "layernorm", "rmsnorm", ".norm", ".bias")
                    )
                    if is_quantizable_2d and not is_protected_vis and tname.endswith(".weight"):
                        gs = 64 if shape[-1] % 64 == 0 else 32
                        tensor_specs[tname] = {"mode": "affine", "bits": vbits, "group_size": gs}
                    else:
                        tensor_specs[tname] = {"mode": "keep"}
                continue

            # MTP strip also drops kept MTP norms/routers
            if mtp_mode == "strip" and (tname.startswith("mtp.") or ".mtp." in tname):
                tensor_specs[tname] = {"mode": "skip"}
                continue

            if tensor_specs[tname].get("mode") in ("keep", "skip", "dspark_sidecar") or not is_quantizable_2d:
                continue

            # Per-projection overrides: gate/up vs down
            if role in ("routed_gu", "dense_gu"):
                is_fused_gu = tl.endswith("gate_up_proj") or tl.endswith("gate_up_proj.weight")
                if is_fused_gu and (gate_override or up_override):
                    base_gu = gate_up_override or tensor_specs[tname]
                    g_spec = dict(gate_override or base_gu)
                    u_spec = dict(up_override or base_gu)
                    tensor_specs[tname] = {**g_spec, "split_specs": {"gate_proj": g_spec, "up_proj": u_spec}}
                elif gate_override and ("gate_proj" in tl or ".w1." in tl):
                    tensor_specs[tname] = dict(gate_override)
                elif up_override and ("up_proj" in tl or ".w3." in tl):
                    tensor_specs[tname] = dict(up_override)
                elif gate_up_override:
                    tensor_specs[tname] = dict(gate_up_override)
            elif role in ("routed_dn", "dense_dn") and down_override:
                tensor_specs[tname] = dict(down_override)
            elif role in ("attn_qkv", "attn_o", "linear_attn_in", "linear_attn_out", "mla_latent") and attn_bits_override:
                ab = int(attn_bits_override)
                tensor_specs[tname] = {"mode": "affine", "bits": ab, "group_size": 64 if shape[-1] % 64 == 0 else 32}
            elif role == "shared_expert" and shared_bits_override:
                sb = int(shared_bits_override)
                tensor_specs[tname] = {"mode": "affine", "bits": sb, "group_size": 64 if shape[-1] % 64 == 0 else 32}
            elif role == "embed" and embed_bits_override:
                eb = int(embed_bits_override)
                tensor_specs[tname] = {"mode": "affine", "bits": eb, "group_size": 64 if shape[-1] % 64 == 0 else 32}
            elif role == "lm_head" and lm_head_bits_override:
                lb = int(lm_head_bits_override)
                tensor_specs[tname] = {"mode": "affine", "bits": lb, "group_size": 64 if shape[-1] % 64 == 0 else 32}

    resident_total_bytes = fixed_keep_bytes + alloc.total_bytes
    whole_model_bpw = (resident_total_bytes * 8.0 / max(resident_bf16_params, 1)) if resident_bf16_params else 0.0

    # Derive canonical JANG / JANGH / JANGHT tag
    fams_used = {opt.family for opt in alloc.choices.values()}
    if "jangt" in fams_used and "jangh" in fams_used:
        prefix = "JANGHT"
    elif "jangt" in fams_used:
        prefix = "JANGT"
    elif "jangh" in fams_used:
        prefix = "JANGH"
    else:
        prefix = "JANG"
    canonical_tag = f"{prefix}{whole_model_bpw:.1f}"

    return {
        "family": family.to_dict(),
        "mode": mode,
        "canonical_tag": canonical_tag,
        "allow_v2_fractional": allow_v2_fractional,
        "preserve_fp4_int8": preserve_fp4_int8,
        "cuda_tp": int(cuda_tp),
        "clamped_to_min_feasible": clamped_budget,
        "whole_model_bpw": round(whole_model_bpw, 4),
        "resident_bf16_params": resident_bf16_params,
        "resident_bytes": resident_total_bytes,
        "resident_gib": round(resident_total_bytes / GIB, 4),
        "fixed_keep_bytes": fixed_keep_bytes,
        "excluded_ple_bytes": excluded_ple_bytes,
        "excluded_ple_gib": round(excluded_ple_bytes / GIB, 4),
        "excluded_drafter_bytes": excluded_drafter_bytes,
        "excluded_drafter_gib": round(excluded_drafter_bytes / GIB, 4),
        "total_disk_gib": round((resident_total_bytes + excluded_ple_bytes + excluded_drafter_bytes) / GIB, 4),
        "predicted_kl_proxy": round(alloc.predicted_kl, 6),
        "histogram": alloc.histogram,
        "unit_choices": {
            uid: {"option": opt.name, "family": opt.family, "nbytes": opt.nbytes, "eff_bits": round(opt.effective_bits, 3)}
            for uid, opt in sorted(alloc.choices.items())
        },
        "tensor_specs": tensor_specs,
    }


# ---------------------------------------------------------------------------
# Tensor-level Encoders (CUDA / MPS / CPU — exact runtime ABI)
# ---------------------------------------------------------------------------
def _select_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def encode_tensor_affine_torch(
    w_t: torch.Tensor,
    *,
    bits: int,
    group_size: int = 64,
    stats_list: Optional[Sequence[Optional[MismatchStats]]] = None,
    use_mse_clip: bool = True,
    max_int8_crest: Optional[float] = 16.0,
    scale_dtype: torch.dtype = torch.float16,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Encode 2D ``(N, K)`` or 3D ``(E, N, K)`` tensor into exact MLX-ABI affine uint32/fp16.

    Uses full-Hessian mismatch-corrected GPTQ (with MSE-Clip initialization, dominance guard,
    and Mac INT8 NAX Stage-1 row-crest guard) when ``stats_list`` is supplied, or batched
    MSE-Clip+LS (or plain RTN if disabled) otherwise.
    """
    is_3d = w_t.ndim == 3
    w3 = w_t.float() if is_3d else w_t.float().unsqueeze(0)
    E, N, K = w3.shape
    # NumPy has no bfloat16, so BF16 scales travel as float32 (exact); the caller stores them as BF16.
    np_dtype = np.float16 if scale_dtype == torch.float16 else np.float32

    # Fast Apple Silicon MLX path for uncalibrated RTN (e.g. 20.48B SSD PLE n-gram shards)
    if not use_mse_clip and (stats_list is None or all(s is None for s in stats_list)):
        try:
            import mlx.core as mx  # type: ignore

            w_mx = mx.array(w_t.detach().cpu().float().numpy())
            wq, sc, bi = mx.quantize(w_mx, group_size=group_size, bits=bits)
            mx.eval(wq, sc, bi)
            packed = np.asarray(wq, dtype=np.uint32)
            mx_dtype = mx.float16 if scale_dtype == torch.float16 else mx.bfloat16
            scales = np.asarray(sc.astype(mx_dtype).astype(mx.float32), dtype=np_dtype)
            biases = np.asarray(bi.astype(mx_dtype).astype(mx.float32), dtype=np_dtype)
            return packed, scales, biases, {
                "methods": {"MLX_RTN": E},
                "int8_crest_p50": 0.0,
                "int8_crest_p95": 0.0,
                "int8_crest_max": 0.0,
            }
        except (OSError, RuntimeError, ImportError) as exc:
            print(f"  [janght_builder] MLX RTN fast-path unavailable ({exc}); falling back to PyTorch", file=sys.stderr)

    # Batched GPU/CPU path for uncalibrated 3D expert banks (15-20x faster than E sequential launches)
    if is_3d and (stats_list is None or all(s is None for s in stats_list)):
        flat = w3.reshape(E * N, K)
        total_rows = E * N
        chunk_rows = 16384
        pk_chunks, sc_chunks, bi_chunks = [], [], []
        crest_p50s, crest_p95s, crest_maxs = [], [], []
        for r0 in range(0, total_rows, chunk_rows):
            sub = flat[r0 : r0 + chunk_rows].to(device=device)
            if use_mse_clip:
                q_raw, sc, bi, _ = affine_mse_clip_torch(sub, bits, group_size, scale_dtype=scale_dtype)
            else:
                q_raw, sc, bi, _ = affine_rtn_raw_torch(sub, bits, group_size, scale_dtype=scale_dtype)
            pk_chunks.append(pack_bitstream_torch(q_raw, bits).cpu().numpy())
            sc_chunks.append(sc.float().cpu().numpy())
            bi_chunks.append(bi.float().cpu().numpy())
            r_rms = torch.sqrt((sub * sub).mean(dim=-1)).clamp_min(1e-12)
            cr = affine_stage1_int8_crest(sc, bi, r_rms, bits)
            crest_p50s.append(cr["p50"])
            crest_p95s.append(cr["p95"])
            crest_maxs.append(cr["max"])
        packed = np.concatenate(pk_chunks, axis=0).reshape(E, N, -1)
        scales = np.concatenate(sc_chunks, axis=0).reshape(E, N, -1)
        biases = np.concatenate(bi_chunks, axis=0).reshape(E, N, -1)
        return packed.astype(np.uint32), scales.astype(np_dtype), biases.astype(np_dtype), {
            "methods": {"MSE_CLIP_LS" if use_mse_clip else "RTN": E},
            "int8_crest_p50": float(np.median(crest_p50s)) if crest_p50s else 0.0,
            "int8_crest_p95": float(np.percentile(crest_p95s, 95)) if crest_p95s else 0.0,
            "int8_crest_max": float(max(crest_maxs)) if crest_maxs else 0.0,
        }

    packed_list, scale_list, bias_list = [], [], []
    crest_p50s: list[float] = []
    crest_p95s: list[float] = []
    crest_maxs: list[float] = []
    methods: Counter[str] = Counter()
    for e in range(E):
        we = w3[e].to(device=device)
        st = stats_list[e] if (stats_list and e < len(stats_list)) else None
        if st is not None:
            pk, sc, bi, rep = affine_mismatch_gptq(
                we,
                st,
                bits=bits,
                group_size=group_size,
                scale_dtype=scale_dtype,
                max_int8_crest=max_int8_crest,
            )
            methods[rep["selected"]] += 1
            crest_p50s.append(float(rep["int8_crest_p50"]))
            crest_p95s.append(float(rep["int8_crest_p95"]))
            crest_maxs.append(float(rep["int8_crest_max"]))
        elif use_mse_clip:
            q_raw, sc, bi, _ = affine_mse_clip_torch(we, bits, group_size, scale_dtype=scale_dtype)
            pk = pack_bitstream_torch(q_raw, bits).cpu().numpy()
            methods["MSE_CLIP_LS"] += 1
            r_rms = torch.sqrt((we * we).mean(dim=-1)).clamp_min(1e-12)
            cr = affine_stage1_int8_crest(sc, bi, r_rms, bits)
            crest_p50s.append(cr["p50"])
            crest_p95s.append(cr["p95"])
            crest_maxs.append(cr["max"])
        else:
            q_raw, sc, bi, _ = affine_rtn_raw_torch(we, bits, group_size, scale_dtype=scale_dtype)
            pk = pack_bitstream_torch(q_raw, bits).cpu().numpy()
            methods["RTN"] += 1
            r_rms = torch.sqrt((we * we).mean(dim=-1)).clamp_min(1e-12)
            cr = affine_stage1_int8_crest(sc, bi, r_rms, bits)
            crest_p50s.append(cr["p50"])
            crest_p95s.append(cr["p95"])
            crest_maxs.append(cr["max"])
        packed_list.append(pk)
        scale_list.append(sc.float().cpu().numpy())
        bias_list.append(bi.float().cpu().numpy())

    packed = np.stack(packed_list, axis=0) if is_3d else packed_list[0]
    scales = np.stack(scale_list, axis=0) if is_3d else scale_list[0]
    biases = np.stack(bias_list, axis=0) if is_3d else bias_list[0]
    report = {
        "methods": dict(methods),
        "int8_crest_p50": float(np.median(crest_p50s)) if crest_p50s else 0.0,
        "int8_crest_p95": float(np.percentile(crest_p95s, 95)) if crest_p95s else 0.0,
        "int8_crest_max": float(max(crest_maxs)) if crest_maxs else 0.0,
    }
    return packed.astype(np.uint32), scales.astype(np_dtype), biases.astype(np_dtype), report


@torch.no_grad()
def encode_tensor_jangh_torch(
    w_t: torch.Tensor,
    *,
    bits: int = 2,
    stats_list: Optional[Sequence[Optional[MismatchStats]]] = None,
    unit_gain: bool = True,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Encode 2D ``(N, K)`` or 3D ``(E, N, K)`` into exact JANGH ``(tq2_packed [E,N,K*b//32], tq2_scales [E,N])``.

    Uses act-order mismatch-corrected GPTQ + H-weighted unit-gain when ``stats_list`` is
    provided, or 6-iteration bucketized ALS + variance-preserving unit-gain otherwise.
    """
    is_3d = w_t.ndim == 3
    w3 = w_t.float() if is_3d else w_t.float().unsqueeze(0)
    E, N, K = w3.shape

    # Batched GPU/CPU path for uncalibrated 3D expert banks (15-20x faster than E sequential launches)
    if is_3d and (stats_list is None or all(s is None for s in stats_list)):
        flat = w3.reshape(E * N, K)
        total_rows = E * N
        chunk_rows = 16384
        pk_chunks, sc_chunks = [], []
        for r0 in range(0, total_rows, chunk_rows):
            sub = flat[r0 : r0 + chunk_rows].to(device=device)
            q, s, _ = jangh_als_rtn_torch(sub, bits=bits, iters=6, unit_gain=unit_gain)
            pk_chunks.append(pack_bitstream_torch(q, bits).cpu().numpy())
            sc_chunks.append(s.cpu().to(torch.float16).numpy())
        tq2_packed = np.concatenate(pk_chunks, axis=0).reshape(E, N, -1).astype(np.uint32)
        tq2_scales = np.concatenate(sc_chunks, axis=0).reshape(E, N).astype(np.float16)
        return tq2_packed, tq2_scales, {
            "methods": {"H32_ALS_UG" if unit_gain else "H32_ALS": E},
            "bits": bits,
            "rotation": "hadamard32",
        }

    packed_list, scale_list = [], []
    methods: Counter[str] = Counter()
    for e in range(E):
        we = w3[e].to(device=device)
        st = stats_list[e] if (stats_list and e < len(stats_list)) else None
        if st is not None:
            pk3, sc2, _, rep = jangh_mismatch_gptq(we, st, bits=bits, unit_gain=unit_gain)
            packed_list.append(pk3[0])
            scale_list.append(sc2[0].cpu().numpy().astype(np.float16))
            methods[rep["selected"]] += 1
        else:
            q, s, _ = jangh_als_rtn_torch(we, bits=bits, iters=6, unit_gain=unit_gain)
            pk = pack_bitstream_torch(q, bits).cpu().numpy()
            packed_list.append(pk)
            scale_list.append(s.cpu().to(torch.float16).numpy())
            methods["H32_ALS_UG" if unit_gain else "H32_ALS"] += 1

    tq2_packed = np.stack(packed_list, axis=0).astype(np.uint32)  # (E, N, K*b//32) — E=1 for dense!
    tq2_scales = np.stack(scale_list, axis=0).astype(np.float16)  # (E, N)
    return tq2_packed, tq2_scales, {"methods": dict(methods), "bits": bits, "rotation": "hadamard32"}


def _gate_up_group(base: str) -> Optional[str]:
    """Key shared by the gate and up projection of one MLP, or None for any other module.

    Runtimes rotate the MLP input once, with the gate's ``jt_su``, for both projections, so the two
    must be encoded with the same signs.
    """
    prefix, _, leaf = base.rpartition(".")
    return prefix if leaf in ("gate_proj", "up_proj", "w1", "w3") else None


def _pick_shared_signs(
    w3: torch.Tensor,
    *,
    hessian_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """ONE minimum-crest H128 sign vector for all E experts of ``(E, N, K)``, so decode rotates x once per token."""
    from ..jangt.cuda_encode import _pick_min_crest_signs

    E, N, _ = w3.shape
    samp_experts = [w3[e, : min(64, N)] for e in range(0, E, max(1, E // 8))]
    W_sign_samp = torch.cat(samp_experts, dim=0).to(device=device)
    diag_h_samp = None
    if hessian_list:
        h_valid = [h for h in hessian_list if h is not None]
        if h_valid:
            diag_h_samp = torch.stack([torch.diagonal(h.float()) for h in h_valid[:8]], dim=0).mean(dim=0).to(device=device)
    return _pick_min_crest_signs(W_sign_samp, hadamard_block=128, seed=seed, trials=12, diag_H=diag_h_samp)


@torch.no_grad()
def encode_tensor_jangt_torch(
    w_t: torch.Tensor,
    *,
    kbits: float = 2.0,
    hessian_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
    max_outliers: int = 0,
    use_col_scale: bool = False,
    seed: int = 0,
    signs: Optional[np.ndarray] = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Encode 2D ``(N, K)`` or 3D ``(E, N, K)`` into exact JANGT ``jt_*`` tensors with shared ``jt_su``.

    ``signs`` is the ``jt_su`` to use; by default the minimum-crest signs for this tensor are picked.
    """
    kf = normalize_rate(kbits)
    w3 = w_t.float() if w_t.ndim == 3 else w_t.float().unsqueeze(0)
    E, N, K = w3.shape

    if signs is not None:
        su_shared = torch.from_numpy(signs).to(device=device, dtype=torch.float32)
    else:
        su_shared = _pick_shared_signs(w3, hessian_list=hessian_list, seed=seed, device=device)
    eye_h = torch.eye(K, device=device, dtype=torch.float32)

    packed_l, scale_l, ocol_l, wout_l, cs_l = [], [], [], [], []
    errs = []
    for e in range(E):
        we = w3[e].to(device=device)
        he = hessian_list[e].to(device=device, dtype=torch.float32) if (hessian_list and e < len(hessian_list) and hessian_list[e] is not None) else eye_h
        enc = encode_jangt_matrix_torch(
            we,
            he,
            kbits=kf,
            signs=su_shared,
            max_outliers=max_outliers,
            use_col_scale=use_col_scale,
            seed=seed,
            # Rows are independent: a full-height chunk is bit-identical and ~5x faster on CUDA
            row_chunk=max(128, min(N, 2048)) if device.type == "cuda" else 128,
        )
        packed_l.append(enc["packed"])
        scale_l.append(enc["scale"].numpy().astype(np.float32))
        ocol_l.append(enc["out_cols"])
        wout_l.append(enc["out_w"].numpy().astype(np.float16))
        if enc.get("col_scale") is not None:
            cs_l.append(enc["col_scale"].numpy().astype(np.float32))
        errs.append(float(enc["rel_err_H"]))
        if device.type == "mps" and (e + 1) % 16 == 0:
            torch.mps.empty_cache()

    nmax = max(1, max((len(c) for c in ocol_l), default=0))
    jt_ocol = np.full((E, nmax), -1, dtype=np.int32)
    jt_wout = np.zeros((E, N, nmax), dtype=np.float16)
    for i, (c, wo) in enumerate(zip(ocol_l, wout_l)):
        if len(c):
            jt_ocol[i, : len(c)] = c
            jt_wout[i, :, : len(c)] = wo

    actual_n_out = int(nmax) if int(np.max(jt_ocol)) >= 0 else 0
    return {
        "jt_packed": np.stack(packed_l, axis=0).astype(np.uint32),  # (E, N, W)
        "jt_scale": np.stack(scale_l, axis=0).astype(np.float32),   # (E, N)
        "jt_su": su_shared.cpu().numpy().astype(np.float32),        # (K,)
        "jt_cs": np.stack(cs_l, axis=0).astype(np.float32) if cs_l else None,  # Optional (E, K)
        "jt_ocol": jt_ocol,                                         # (E, nmax)
        "jt_wout": jt_wout,                                         # (E, N, nmax)
        "kbits": int(kf) if float(kf).is_integer() else kf,
        "n_out": actual_n_out,
        "mean_rel_err_H": float(np.mean(errs)) if errs else 0.0,
    }


# ---------------------------------------------------------------------------
# Streaming Multi-Family Bundle Writer (16 KiB APFS-aligned, atomic shards)
# ---------------------------------------------------------------------------
def _check_output_dir(model_dir: Path, output_dir: Path) -> None:
    """Fail before any work if writing to ``output_dir`` would damage or mix up existing weights."""
    if output_dir.resolve() == model_dir.resolve():
        raise ValueError(f"Output directory is the source checkpoint, which would be overwritten: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Output path exists and is not a directory: {output_dir}")
    # Loaders glob ``model-*.safetensors``, so shards left by an earlier run would be loaded with the new ones.
    old = sorted(p.name for p in output_dir.glob("*.safetensors"))
    if old:
        raise FileExistsError(
            f"Output directory already holds {len(old)} safetensors file(s) (first: {old[0]}): {output_dir}. "
            "Choose a new directory or remove the old bundle first."
        )


class AlignedShardWriter:
    """Streams PyTorch/NumPy tensors (incl. BF16, F8_E4M3, F8_E8M0, U32) into 16 KiB-aligned shards."""

    def __init__(self, out_dir: Path, shard_bytes: int = int(4.5 * GIB), page_align: int = DEFAULT_PAGE_ALIGN):
        self.out_dir = out_dir
        self.stage_dir = out_dir / ".staging_shards"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.shard_bytes = shard_bytes
        self.page_align = page_align
        self.buf: dict[str, torch.Tensor] = {}
        self.buf_bytes = 0
        self.staged: list[tuple[Path, list[str]]] = []
        self.total_tensor_bytes = 0

    def add(self, name: str, arr: torch.Tensor | np.ndarray) -> None:
        if isinstance(arr, torch.Tensor):
            t = arr.detach().cpu().contiguous()
        else:
            t = torch.from_numpy(np.ascontiguousarray(arr))
        self.buf[name] = t
        nb = int(t.numel() * t.element_size())
        self.buf_bytes += nb
        self.total_tensor_bytes += nb
        if self.buf_bytes >= self.shard_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        idx = len(self.staged) + 1
        tmp = self.stage_dir / f"part-{idx:05d}.safetensors"
        sf_save_torch(self.buf, str(tmp))
        self.staged.append((tmp, list(self.buf.keys())))
        self.buf = {}
        self.buf_bytes = 0

    def finish(self) -> tuple[dict[str, str], int]:
        self.flush()
        n = len(self.staged)
        weight_map: dict[str, str] = {}
        total_disk = 0
        for i, (src, keys) in enumerate(self.staged, 1):
            dst = self.out_dir / f"model-{i:05d}-of-{n:05d}.safetensors"
            rewrite_aligned_safetensors(src, dst, page_align=self.page_align)
            if self.page_align > 0:
                verify_safetensors_page_alignment(dst, page_align=self.page_align)
            src.unlink()
            total_disk += dst.stat().st_size
            for k in keys:
                weight_map[k] = dst.name
        if self.stage_dir.exists():
            shutil.rmtree(self.stage_dir, ignore_errors=True)
        (self.out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_disk}, "weight_map": weight_map}, indent=1)
        )
        return weight_map, total_disk


def _stack_as_f32(keys: Sequence[str], load: Callable[[str], torch.Tensor]) -> torch.Tensor:
    """``torch.stack([load(k).float() for k in keys])`` without a second full copy in memory."""
    out: Optional[torch.Tensor] = None
    for i, key in enumerate(keys):
        t = load(key)
        if out is None:
            out = torch.empty((len(keys), *t.shape), dtype=torch.float32)
        elif t.shape != out.shape[1:]:
            raise ValueError(f"{key}: shape {tuple(t.shape)} differs from the other experts' {tuple(out.shape[1:])}")
        out[i].copy_(t)
        del t
    if out is None:
        raise ValueError("no tensors to stack")
    return out


def _sanitize_key_and_tensor(
    src_key: str,
    tensor: torch.Tensor,
    family: FamilySpec,
) -> list[tuple[str, torch.Tensor]]:
    """Apply family-specific source -> runtime key/shape transforms.

    For Qwen4 MoE, applies the ``runtime_plus1_applied`` norm shift to all
    zero-centered norms (including ``mtp.*.hc_norm.weight`` and
    ``mtp.*.self_attn.{q,k}_norm.weight``) while keeping ``linear_attn.norm``
    and ``mtp.pre_fc_norm_{embedding,hidden}`` strictly unshifted, and splits
    fused ``mlp.experts.gate_up_proj`` / ``down_proj`` on both backbone and MTP.
    """
    if family.family != "qwen4_moe":
        return [(src_key, tensor)]

    k = src_key
    if k.startswith("model.visual."):
        return [(k.replace("model.visual.", "visual.", 1), tensor)]
    if k.startswith("model.language_model."):
        k = k.replace("model.language_model.", "language_model.", 1)
    m = _QWEN4_PLE_SHARD_RE.match(k)
    if m:
        return [(f"{m.group(1)}.ngram_embedding.shards.{int(m.group(2))}.weight", tensor)]
    if any(k.endswith(s) for s in (
        "ple.ple_embedding.layer_multipliers",
        "ple.ple_embedding.ngram_heads_offsets",
        "ple.ple_embedding.ngram_heads_vocab_sizes",
    )):
        return [(k.replace(".ple_embedding.", "."), tensor)]
    if k.endswith("ple.conv1d.weight") and tensor.ndim == 3 and tensor.shape[1] == 1:
        return [(k.replace("ple.conv1d.weight", "ple.conv1d_weight"), tensor.squeeze(1))]
    if k.endswith("linear_attn.conv1d.weight") and tensor.ndim == 3 and tensor.shape[-1] != 1:
        return [(k, tensor.movedim(2, 1).contiguous())]
    if k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.gate_up_proj.weight"):
        h = tensor.shape[1] // 2
        base = k.replace("mlp.experts.gate_up_proj.weight", "mlp.switch_mlp").replace("mlp.experts.gate_up_proj", "mlp.switch_mlp")
        return [
            (base + ".gate_proj.weight", tensor[:, :h, :].contiguous()),
            (base + ".up_proj.weight", tensor[:, h:, :].contiguous()),
        ]
    if k.endswith("mlp.experts.down_proj") or k.endswith("mlp.experts.down_proj.weight"):
        new_k = k.replace("mlp.experts.down_proj.weight", "mlp.switch_mlp.down_proj.weight").replace(
            "mlp.experts.down_proj", "mlp.switch_mlp.down_proj.weight"
        )
        return [(new_k, tensor)]
    if (
        not k.endswith("linear_attn.norm.weight")
        and not k.endswith("pre_fc_norm_embedding.weight")
        and not k.endswith("pre_fc_norm_hidden.weight")
        and any(k.endswith(s) for s in QWEN4_PLUS_ONE_SUFFIXES)
    ):
        return [(k, (tensor.float() + 1.0).to(tensor.dtype))]
    return [(k, tensor)]


def _check_plan_covers_model(
    meta: Mapping[str, dict[str, Any]],
    tensor_specs: Mapping[str, dict[str, Any]],
    family: FamilySpec,
) -> None:
    """Fail when the plan was made for another checkpoint; unplanned weights would be written unquantized."""
    missing = [
        k
        for k, info in sorted(meta.items())
        if k not in tensor_specs
        and not info.get("is_scale_sibling")
        and not _is_force_keep_tensor(k, info["logical_shape"], info["dtype"], family, info.get("native_format"))
    ]
    if missing:
        raise ValueError(
            f"The plan has no entry for {len(missing)} weight(s) of this model (first: {missing[0]}). "
            'Was it made for another checkpoint? Use {"mode": "keep"} to leave a weight unquantized on purpose.'
        )


def _lookup_act_stat(
    act_stats: Mapping[str, dict[str, np.ndarray]],
    full_key: str,
    layer_idx: Optional[int],
    short_suffix: Optional[str] = None,
) -> Optional[dict[str, np.ndarray]]:
    """Resolve activation stats by full module path OR canonical shorthand ``layers.{l}.{slot}``."""
    full_mod = full_key[: -len(".weight")] if full_key.endswith(".weight") else full_key
    cands = [full_mod, full_key]
    if short_suffix:
        if layer_idx is not None:
            cands.extend([
                f"layers.{layer_idx}.{short_suffix}",
                f"model.layers.{layer_idx}.{short_suffix}",
                f"language_model.model.layers.{layer_idx}.{short_suffix}",
                f"language_model.layers.{layer_idx}.{short_suffix}",
            ])
        else:
            cands.append(short_suffix)
    for c in cands:
        if c in act_stats:
            return act_stats[c]
    return None


def _maybe_export_engram_aux(bundle_dir: Path) -> bool:
    """Export ``engram/engram_aux.safetensors`` if Engram tables + tokenizer.json are present."""
    engram_dir = bundle_dir / "engram"
    tok_path = bundle_dir / "tokenizer.json"
    aux_path = engram_dir / "engram_aux.safetensors"
    if not engram_dir.is_dir() or not tok_path.exists() or aux_path.exists():
        return False
    cfg_path = bundle_dir / "config.json"
    if not cfg_path.exists():
        return False
    try:
        from ..dsv41.engram import EngramLayout, NgramHasher
    except Exception:
        return False
    raw_cfg = json.loads(cfg_path.read_text())
    tcfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    if not (tcfg.get("engram_vocab_size") or tcfg.get("engram_layer_ids")):
        return False
    layout = EngramLayout.from_config(tcfg)
    hasher = NgramHasher(tcfg, layout, tok_path)
    tensors = {
        "token_map": hasher.token_map.astype(np.int32),
        "multipliers": hasher.multipliers.astype(np.int64),
        "primes": layout.primes.astype(np.int64),
        "offsets": hasher.offsets.astype(np.int64),
        "pad_id": np.array([hasher.pad_id], np.int64),
    }
    meta = {
        "n_heads": str(layout.n_heads),
        "head_dim": str(layout.head_dim),
        "max_ngram_size": str(layout.max_ngram_size),
        "layer_ids": ",".join(str(x) for x in layout.layer_ids),
        "compressed_vocab_size": str(int(hasher.token_map.max()) + 1),
        "vocab_size": str(len(hasher.token_map)),
    }
    dt_map = {np.dtype(np.int32): "I32", np.dtype(np.int64): "I64"}
    header: dict[str, Any] = {}
    blob = bytearray()
    off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr)
        b = a.tobytes()
        header[name] = {"dtype": dt_map[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blob += b
        off += len(b)
    header["__metadata__"] = meta
    hj = json.dumps(header).encode()
    hj += b" " * ((-len(hj)) % 8)
    aux_path.write_bytes(struct.pack("<Q", len(hj)) + hj + bytes(blob))
    return True


def _build_dspark_jangt_sidecar(
    *,
    dspark_keys: list[str],
    meta: Mapping[str, dict[str, Any]],
    load_raw_fn,
    odir: Path,
    dspark_kbits: float,
    page_align: int,
    dev: torch.device,
    mxfp8_scale_suffix: Optional[str] = None,
    config: Optional[dict] = None,
) -> dict[str, Any]:
    """Build ``odir/dspark/dspark.safetensors`` using JANGT (never JANGH) for routed experts + MXFP8/BF16 trunk."""
    ddir = odir / "dspark"
    ddir.mkdir(parents=True, exist_ok=True)
    out_tensors: dict[str, torch.Tensor] = {}
    quant_entries: dict[str, dict[str, Any]] = {}
    outliers: dict[str, int] = {}
    rates_used: set[float] = set()

    # Group unstacked mtp.{s}.ffn.experts.{e}.{w1,w3,w2}.weight into SwitchProj tensors
    grouped_experts: dict[tuple[str, str], list[tuple[int, str]]] = {}
    other_keys: list[str] = []
    for k in dspark_keys:
        m = _EXPERT_UNSTACKED_RE.match(k)
        if m:
            prefix, e_idx, proj = m.group(1), int(m.group(2)), _PROJ_CANONICAL[m.group(3)]
            grouped_experts.setdefault((prefix, proj), []).append((e_idx, k))
        else:
            other_keys.append(k)

    # Encode routed DSpark experts strictly with JANGT (with LS jt_cs on down_proj)
    kf = normalize_rate(dspark_kbits)
    gate_up_signs: dict[str, np.ndarray] = {}
    for (prefix, proj), items in sorted(grouped_experts.items()):
        items.sort(key=lambda x: x[0])
        mats = []
        for _, ek in items:
            info = meta[ek]
            raw_t = load_raw_fn(ek)
            scale_t = load_raw_fn(info["scale_key"]) if info.get("scale_key") else None
            wt = _dequant_native_fp_tensor(raw_t, scale_t, info.get("native_format"), config=config).float()
            mats.append(wt)
        stacked = torch.stack(mats, dim=0)  # (E, N, K)
        K = int(stacked.shape[-1])
        base = f"{prefix}.{proj}"
        if K % 128 == 0:
            use_cs = proj == "down_proj"
            group = _gate_up_group(base)
            enc = encode_tensor_jangt_torch(
                stacked, kbits=kf, max_outliers=0, use_col_scale=use_cs, seed=0, signs=gate_up_signs.get(group), device=dev
            )
            if group:
                gate_up_signs[group] = enc["jt_su"]
            out_tensors[base + ".jt_packed"] = torch.from_numpy(enc["jt_packed"])
            out_tensors[base + ".jt_scale"] = torch.from_numpy(enc["jt_scale"])
            out_tensors[base + ".jt_su"] = torch.from_numpy(enc["jt_su"])
            out_tensors[base + ".jt_ocol"] = torch.from_numpy(enc["jt_ocol"])
            out_tensors[base + ".jt_wout"] = torch.from_numpy(enc["jt_wout"])
            if enc.get("jt_cs") is not None:
                out_tensors[base + ".jt_cs"] = torch.from_numpy(enc["jt_cs"])
            q_ent: dict[str, Any] = {"mode": "jangt", "kbits": enc["kbits"]}
            if use_cs:
                q_ent["col_scale"] = True
            quant_entries[base] = q_ent
            outliers[base] = int(enc["n_out"])
            rates_used.add(float(kf))
        else:
            pk, sc, bi, _ = encode_tensor_affine_torch(stacked, bits=4, group_size=64 if K % 64 == 0 else 32, device=dev)
            out_tensors[base + ".weight"] = torch.from_numpy(pk)
            out_tensors[base + ".scales"] = torch.from_numpy(sc)
            out_tensors[base + ".biases"] = torch.from_numpy(bi)
            quant_entries[base] = {"mode": "affine", "bits": 4, "group_size": 64 if K % 64 == 0 else 32}

    # Copy non-expert DSpark trunk tensors (bit-exact MXFP8 or BF16/F32 passthrough)
    for k in other_keys:
        info = meta[k]
        raw_t = load_raw_fn(k)
        out_tensors[k] = raw_t.detach().cpu().contiguous()
        sk = info.get("scale_key")
        if sk:
            out_sk, scale_t = sk, load_raw_fn(sk)
            if mxfp8_scale_suffix and info.get("native_format") in ("mxfp8", "fp8_block") and k.endswith(".weight"):
                out_sk = k[: -len(".weight")] + mxfp8_scale_suffix
                scale_t = _per_row_mxfp8_scales(scale_t, int(info["shape"][0]))
            out_tensors[out_sk] = scale_t.detach().cpu().contiguous()
            if "scale2_key" in info:
                out_tensors[info["scale2_key"]] = load_raw_fn(info["scale2_key"])
            if info.get("native_format") in ("mxfp8", "fp8_block"):
                base = k[: -len(".weight")] if k.endswith(".weight") else k
                quant_entries[base] = {"mode": "mxfp8"}

    tmp_sf = ddir / ".dspark_tmp.safetensors"
    dst_sf = ddir / "dspark.safetensors"
    sf_save_torch(out_tensors, str(tmp_sf))
    rewrite_aligned_safetensors(tmp_sf, dst_sf, page_align=page_align)
    if page_align > 0:
        verify_safetensors_page_alignment(dst_sf, page_align=page_align)
    tmp_sf.unlink()

    all_v1 = all(r in V1_COMPAT_RATES for r in rates_used) if rates_used else True
    dspark_cfg = {
        "format": "dspark_jangt",
        "quantization": dict(sorted(quant_entries.items())),
        "jangt": (
            jangt_v1_header(outliers, L=L_DEFAULT, rates=sorted(rates_used))
            if (rates_used and all_v1)
            else (jangt_v2_header(tuple(sorted(rates_used)), L=L_DEFAULT, outlier_columns=outliers) if rates_used else None)
        ),
        "bytes": int(dst_sf.stat().st_size),
    }
    (ddir / "dspark_config.json").write_text(json.dumps(dspark_cfg, indent=2) + "\n")
    return dspark_cfg


def _reads_mlp_input(role: str, key: str) -> bool:
    """True for projections fed by the MLP input, the only activation the per-layer Hessian files describe."""
    if role in ("routed_gu", "dense_gu"):
        return True
    leaf = key.removesuffix(".weight").rsplit(".", 1)[-1]
    return role == "shared_expert" and leaf in ("gate_proj", "up_proj", "gate_up_proj", "w1", "w3")


def _load_stats_for_tensor(
    hessian_dir: Optional[Path],
    out_key: str,
    src_key: str,
    layer_idx: Optional[int],
    E: int,
    K: int,
    sq_scale: Optional[np.ndarray] = None,
    *,
    role: str,
    expert_keys: Optional[Sequence[str]] = None,
) -> Optional[list[Optional[MismatchStats]]]:
    """Load optional per-module / per-layer Hessian or dual-activation mismatch stats from disk.

    Recognizes:
      1. ``<hessian_dir>/<mod>.safetensors`` with ``H_q`` (and optional ``C``, ``D``, ``num_tokens``)
         or ``H``. For stacked experts either one file for the whole projection, or one per expert
         (``expert_keys``, the source key of each expert). An expert without a file stays uncalibrated.
      2. ``<hessian_dir>/H_FP8_L<layer>.npy`` or ``<hessian_dir>/H_L<layer>.npy`` (shape ``(K, K)``),
         covariance of the MLP input, so used for gate/up projections only. Attention reads a different
         activation of the same width and ``down_proj`` reads the MLP's inner activation.
    Automatically transforms stats via ``transform_mismatch_stats`` if ``sq_scale`` was folded.
    """
    if hessian_dir is None or not hessian_dir.is_dir():
        return None

    def _build_from_sf(sf_path: Path, E: int = E, shared: bool = True) -> Optional[list[Optional[MismatchStats]]]:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if "H_q" in keys:
                hq = f.get_tensor("H_q").float()
                c = f.get_tensor("C").float() if "C" in keys else torch.zeros_like(hq)
                d = f.get_tensor("D").float() if "D" in keys else torch.zeros_like(hq)
                nt = int(f.get_tensor("num_tokens").item()) if "num_tokens" in keys else max(K * 4, 2048)
            elif "H" in keys:
                hq = f.get_tensor("H").float()
                c = torch.zeros_like(hq)
                d = torch.zeros_like(hq)
                nt = max(K * 4, 2048)
            else:
                return None
        if hq.ndim == 2 and hq.shape == (K, K) and shared:
            st = MismatchStats(H_q=hq, C=c, D=d, num_tokens=nt)
            if sq_scale is not None and sq_scale.shape[0] == K:
                st = transform_mismatch_stats(st, sq_scale)
            return [st for _ in range(E)]
        if hq.ndim == 3 and hq.shape == (E, K, K):
            out_l: list[Optional[MismatchStats]] = []
            for e in range(E):
                st = MismatchStats(H_q=hq[e], C=c[e], D=d[e], num_tokens=nt)
                if sq_scale is not None and sq_scale.shape[0] == K:
                    st = transform_mismatch_stats(st, sq_scale)
                out_l.append(st)
            return out_l
        return None

    # A file named after the first expert may hold the whole stack, but its own (K, K) must not stand in for the others
    own = _module_stats_files(hessian_dir, src_key, src_key) if expert_keys is not None else []
    for p in _module_stats_files(hessian_dir, out_key, src_key):
        res = _build_from_sf(p, shared=p not in own)
        if res is not None:
            return res
    if expert_keys is not None:
        per_expert: list[Optional[MismatchStats]] = []
        for key in expert_keys:
            found = (_build_from_sf(p, 1) for p in _module_stats_files(hessian_dir, key, key))
            per_expert.append(next((st[0] for st in found if st), None))
        if any(st is not None for st in per_expert):
            return per_expert

    if layer_idx is not None and _reads_mlp_input(role, src_key):
        for pat in (f"H_FP8_L{layer_idx}.npy", f"H_L{layer_idx}.npy", f"H_L{layer_idx:02d}.npy"):
            p = hessian_dir / pat
            if p.exists():
                arr = np.load(str(p)).astype(np.float32)
                if arr.shape == (K, K):
                    hq = torch.from_numpy(arr)
                    st = MismatchStats(H_q=hq, C=torch.zeros_like(hq), D=torch.zeros_like(hq), num_tokens=max(K * 4, 2048))
                    if sq_scale is not None and sq_scale.shape[0] == K:
                        st = transform_mismatch_stats(st, sq_scale)
                    return [st for _ in range(E)]
    return None


def _module_stats_files(hessian_dir: Path, out_key: str, src_key: str) -> list[Path]:
    """Per-module stats files that exist for one projection, in lookup order."""
    mod = out_key[: -len(".weight")] if out_key.endswith(".weight") else out_key
    src_mod = src_key[: -len(".weight")] if src_key.endswith(".weight") else src_key
    names = dict.fromkeys((f"{mod}.safetensors", f"{src_mod}.safetensors", f"{mod.replace('.', '_')}.safetensors"))
    return [hessian_dir / n for n in names if (hessian_dir / n).exists()]


def _check_calibration_dir(
    hessian_dir: Path,
    meta: Mapping[str, dict[str, Any]],
    tensor_specs: Mapping[str, dict[str, Any]],
    family: FamilySpec,
) -> None:
    """Fail before any encoding when the given calibration cannot be used.

    Without this a wrong path, wrong file names or wrong shapes silently produce an uncalibrated bundle.
    Reads file names and safetensors headers only.
    """
    if not hessian_dir.is_dir():
        raise FileNotFoundError(f"Calibration directory not found: {hessian_dir}")

    # (output key, source key, experts, input width) for every projection that can use calibration
    targets: dict[str, tuple[str, int, int]] = {}
    expert_keys: dict[str, list[str]] = {}  # source key of each stacked expert, by output key
    stack_affine_hy4 = family.family == "hy_v4_flash"
    for k, spec in tensor_specs.items():
        if k not in meta or spec.get("mode") not in ("affine", "jangt", "jangtq2") or spec.get("isolated_ple"):
            continue
        shape = meta[k]["logical_shape"]
        m = _EXPERT_UNSTACKED_RE.match(k)
        if m and (spec["mode"] in ("jangt", "jangtq2") or (stack_affine_hy4 and spec["mode"] == "affine")):
            proj = _PROJ_CANONICAL[m.group(3)]
            if stack_affine_hy4 and proj in ("gate_proj", "up_proj"):
                out_key = f"{m.group(1)}.gate_up_proj.weight"
            else:
                out_key = f"{m.group(1)}.{proj}.weight"
            first, n, width = targets.get(out_key, (k, 0, int(shape[-1])))
            if int(m.group(2)) < int(_EXPERT_UNSTACKED_RE.match(first).group(2)):
                first = k
            if stack_affine_hy4 and proj == "up_proj":
                # Count experts once for fused gate_up_proj
                targets[out_key] = (first, n, width)
            else:
                targets[out_key] = (first, n + 1, width)
                expert_keys.setdefault(out_key, []).append(k)
            continue
        for out_key, t in _sanitize_key_and_tensor(k, torch.empty(tuple(shape), device="meta"), family):
            targets[out_key] = (k, int(t.shape[0]) if t.ndim == 3 else 1, int(t.shape[-1]))

    used = 0
    layers: set[int] = set()
    for out_key, (src_key, E, K) in targets.items():
        role, layer_idx = classify_tensor_role(src_key, family)
        if layer_idx is not None and _reads_mlp_input(role, src_key):
            layers.add(layer_idx)
        files = {p: [(K, K), (E, K, K)] for p in _module_stats_files(hessian_dir, out_key, src_key)}
        for key in expert_keys.get(out_key, ()):
            for p in _module_stats_files(hessian_dir, key, key):
                files.setdefault(p, [(K, K)]).append((1, K, K))
        for p, expected in files.items():
            with safe_open(str(p), framework="pt", device="cpu") as f:
                name = next((n for n in ("H_q", "H") if n in f.keys()), None)
                if name is None:
                    raise ValueError(f"Calibration file has no 'H_q' or 'H' tensor: {p}")
                got = tuple(f.get_slice(name).get_shape())
            if got not in expected:
                raise ValueError(
                    f"Calibration shape {got} does not fit {src_key} (expected {' or '.join(map(str, expected))}): {p}"
                )
        used += bool(files)
    if used == 0 and not any(
        (hessian_dir / n).exists() for i in layers for n in (f"H_FP8_L{i}.npy", f"H_L{i}.npy", f"H_L{i:02d}.npy")
    ):
        example = next(iter(targets), "<module>.weight")
        raise ValueError(
            f"No file in {hessian_dir} matches a projection of this model, so nothing would be calibrated. "
            f"Expected names like {example.removesuffix('.weight')}.safetensors or H_L<layer>.npy"
        )


def convert_model_janght(
    model_dir: str | Path,
    output_dir: str | Path,
    plan: dict[str, Any],
    *,
    device: str = "auto",
    page_align: int = DEFAULT_PAGE_ALIGN,
    shard_gib: float = 4.5,
    copy_sidecars: bool = True,
    hessian_dir: Optional[str | Path] = None,
    smoothquant_stats: Optional[str | Path] = None,
    smoothquant_alpha: float = 0.5,
    smoothquant_mode: str = "smoothquant",
    smoothquant_max_crest: float = 16.0,
    up_down_fold_alpha: Optional[float] = None,
    v_o_fold_alpha: Optional[float] = None,
    mac_int8_opt: bool = True,
    use_mse_clip: bool = True,
    unit_gain: bool = True,
    dspark_kbits: float = 1.0,
    vision_mode: str = "auto",
    mtp_mode: str = "preserve",
    dflash_mode: str = "preserve",
    dflash_path: Optional[str | Path] = None,
    dfly_mode: str = "preserve",
    dfly_path: Optional[str | Path] = None,
    dspark_mode: str = "preserve",
    dspark_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Stream-convert a checkpoint into a verified, 16 KiB-aligned JANG / JANGH / JANGHT bundle.

    Handles native BF16/FP16, OCP MXFP4 (bit-exact ``mxfp4_i8`` or dequant->JANGHT/JANGH/Affine),
    and native MXFP8/FP8 trunks across all registered model families, plus isolated SSD PLE shards,
    Engram FP8 preservation + ``engram_aux.safetensors``, DSpark JANGT+MXFP8 sidecar, DFlash-2
    (keeping Markov codebooks raw BF16), native MTP + ``mtp_head_guard`` stamping, Apple Silicon
    Mac INT8 NAX prefill optimizations (Stage-1 row-crest cap, crest-guarded RMSNorm + ``up->down``
    + GQA ``v->o`` folding, calibration-free weight-only ``up->down`` RMS balancing, NAX tile
    alignment audit), and NVIDIA CUDA TP alignment.
    """
    t0 = time.time()
    mdir = Path(model_dir).expanduser()
    odir = Path(output_dir).expanduser()
    _check_output_dir(mdir, odir)
    odir.mkdir(parents=True, exist_ok=True)
    dev = _select_device(device)
    hdir = Path(hessian_dir).expanduser() if hessian_dir else None

    meta, wm = read_checkpoint_headers(mdir)
    family = detect_family(mdir, tensor_names=list(meta.keys()))
    tensor_specs: dict[str, dict[str, Any]] = plan["tensor_specs"]
    if hdir is not None:
        _check_calibration_dir(hdir, meta, tensor_specs, family)
    src_cfg = json.loads((mdir / "config.json").read_text())
    tcfg = src_cfg.get("text_config") if isinstance(src_cfg.get("text_config"), dict) else src_cfg
    _check_plan_covers_model(meta, tensor_specs, family)

    affine_dtype = getattr(torch, family.affine_scale_dtype)
    shard_handles: dict[str, Any] = {}

    def _load_raw(key: str) -> torch.Tensor:
        sf_name = wm[key]
        if sf_name not in shard_handles:
            if len(shard_handles) >= 2:
                old_k = next(iter(shard_handles))
                shard_handles.pop(old_k)
            shard_handles[sf_name] = safe_open(str(mdir / sf_name), framework="pt", device="cpu")
        t = shard_handles[sf_name].get_tensor(key)
        _check_zero_run(key, t, ling_draft=family.family == "ling3" and key.startswith("dspark."))
        return t

    def _load_logical(key: str) -> torch.Tensor:
        info = meta[key]
        raw_t = _load_raw(key)
        nfmt = info.get("native_format")
        if nfmt:
            sk = info.get("scale_key")
            gsk = info.get("global_scale_key")
            scale_t = _load_raw(sk) if sk else None
            if "scale2_key" in info:
                scale_t = _apply_nvfp4_scale_2(scale_t, _load_raw(info["scale2_key"]))
            gscale_t = _load_raw(gsk) if gsk else None
            return _dequant_native_fp_tensor(raw_t, scale_t, nfmt, global_scale_t=gscale_t, config=src_cfg)
        return raw_t

    # Load activation stats once if provided
    act_stats = None
    if smoothquant_stats:
        from ..smoothquant import load_activation_stats
        act_stats = load_activation_stats(smoothquant_stats)

    # Resolve Apple Silicon Mac INT8 NAX prefill optimization knobs
    sq_crest_cap: Optional[float] = (
        float(smoothquant_max_crest)
        if (smoothquant_max_crest is not None and smoothquant_max_crest > 0)
        else None
    )
    gptq_crest_cap: Optional[float] = sq_crest_cap if mac_int8_opt else None
    eff_ud_alpha = (
        (0.5 if (mac_int8_opt and act_stats is not None) else 0.0)
        if up_down_fold_alpha is None
        else float(up_down_fold_alpha)
    )
    eff_vo_alpha = (
        (0.5 if (mac_int8_opt and act_stats is not None) else 0.0)
        if v_o_fold_alpha is None
        else float(v_o_fold_alpha)
    )

    # Optional crest-guarded RMSNorm SmoothQuant (affine consumers only — never mutates H32/H128 norms!)
    sq_norm_scales: dict[str, np.ndarray] = {}
    sq_weight_scales: dict[str, np.ndarray] = {}
    if act_stats is not None:
        from ..smoothquant import (
            SmoothQuantConfig,
            compute_smooth_scales,
            resolve_layer_norm_groups,
        )
        sq_cfg = SmoothQuantConfig(
            mode=smoothquant_mode,
            alpha=float(smoothquant_alpha),
            max_weight_crest_ratio=sq_crest_cap,
        )
        groups = resolve_layer_norm_groups(list(meta.keys()))
        for norm_key, kind, consumers in groups:
            if any(tensor_specs.get(c, {}).get("mode") in ("jangtq2", "jangt", "mxfp8", "mxfp4_i8") for c in consumers):
                continue
            _, lidx = classify_tensor_role(norm_key, family)
            st = _lookup_act_stat(act_stats, norm_key, lidx, kind)
            if st is None:
                continue
            c_weights = [_load_logical(ck).float().numpy() for ck in consumers]
            s = compute_smooth_scales(
                weights=c_weights,
                act_absmax=st.get("absmax"),
                act_mean_sq=st.get("mean_sq"),
                config=sq_cfg,
            )
            sq_norm_scales[norm_key] = s
            for ck in consumers:
                sq_weight_scales[ck] = s

    # Exact up_proj -> down_proj pair folding (auto-guarded by family.supports_up_down_fold)
    up_down_scales: dict[str, tuple[str, np.ndarray]] = {}
    up_down_bias_scales: dict[str, np.ndarray] = {}
    weight_only_ud_balanced = 0
    if eff_ud_alpha > 0.0 and family.supports_up_down_fold and act_stats is not None:
        from ..smoothquant import SmoothQuantConfig, compute_up_down_smooth_scales
        ud_cfg = SmoothQuantConfig(
            mode=smoothquant_mode,
            alpha=float(eff_ud_alpha),
            max_weight_crest_ratio=sq_crest_cap,
        )
        for k in sorted(meta.keys()):
            if not k.endswith("up_proj.weight"):
                continue
            dn_k = k[: -len("up_proj.weight")] + "down_proj.weight"
            if dn_k not in meta:
                continue
            if tensor_specs.get(k, {}).get("mode") in ("jangtq2", "jangt", "mxfp8", "mxfp4_i8") or tensor_specs.get(dn_k, {}).get("mode") in ("jangtq2", "jangt", "mxfp8", "mxfp4_i8"):
                continue
            _, lidx = classify_tensor_role(dn_k, family)
            st = _lookup_act_stat(act_stats, dn_k, lidx, "down_in")
            if st is None:
                continue
            wu = _load_logical(k).float().numpy()
            if k in sq_weight_scales and wu.ndim == 2 and sq_weight_scales[k].shape[0] == wu.shape[1]:
                wu = wu * sq_weight_scales[k][None, :]
            wd = _load_logical(dn_k).float().numpy()
            s_ud = compute_up_down_smooth_scales(
                up_weight=wu,
                down_weight=wd,
                down_act_absmax=st.get("absmax"),
                down_act_mean_sq=st.get("mean_sq"),
                config=ud_cfg,
            )
            up_down_scales[k] = ("up", s_ud)
            up_down_scales[dn_k] = ("down", s_ud)
            up_bias_k = k[: -len(".weight")] + ".bias"
            if up_bias_k in meta:
                up_down_bias_scales[up_bias_k] = s_ud

    # Calibration-free Mac INT8 NAX weight-only up_proj -> down_proj RMS balancing
    # Shrinks heavy-tailed down_proj column spikes that otherwise inflate row rmax for INT8 prefill.
    if (
        mac_int8_opt
        and family.supports_up_down_fold
        and (up_down_fold_alpha is None or float(up_down_fold_alpha) > 0.0)
    ):
        from ..smoothquant import SmoothQuantConfig, compute_weight_only_up_down_balance
        ud_bal_cfg = SmoothQuantConfig(max_weight_crest_ratio=sq_crest_cap)
        for k in sorted(meta.keys()):
            if not k.endswith("up_proj.weight") or k in up_down_scales:
                continue
            dn_k = k[: -len("up_proj.weight")] + "down_proj.weight"
            if dn_k not in meta or dn_k in up_down_scales:
                continue
            if tensor_specs.get(k, {}).get("mode") in ("jangtq2", "jangt", "mxfp8", "mxfp4_i8") or tensor_specs.get(dn_k, {}).get("mode") in ("jangtq2", "jangt", "mxfp8", "mxfp4_i8"):
                continue
            if len(meta[k]["logical_shape"]) != 2 or len(meta[dn_k]["logical_shape"]) != 2:
                continue
            wu = _load_logical(k).float().numpy()
            wd = _load_logical(dn_k).float().numpy()
            if wu.ndim != 2 or wd.ndim != 2 or wu.shape[0] != wd.shape[1]:
                continue
            if k in sq_weight_scales and sq_weight_scales[k].shape[0] == wu.shape[1]:
                wu = wu * sq_weight_scales[k][None, :]
            s_bal = compute_weight_only_up_down_balance(
                up_weight=wu,
                down_weight=wd,
                config=ud_bal_cfg,
            )
            if float(np.max(np.abs(s_bal - 1.0))) > 1e-4:
                up_down_scales[k] = ("up", s_bal)
                up_down_scales[dn_k] = ("down", s_bal)
                up_bias_k = k[: -len(".weight")] + ".bias"
                if up_bias_k in meta:
                    up_down_bias_scales[up_bias_k] = s_bal
                weight_only_ud_balanced += 1

    # Exact GQA/MHA v_proj -> o_proj folding (auto-guarded by family.supports_v_o_fold)
    v_o_scales: dict[str, tuple[str, np.ndarray]] = {}
    v_o_bias_scales: dict[str, np.ndarray] = {}
    if eff_vo_alpha > 0.0 and family.supports_v_o_fold and act_stats is not None:
        from ..smoothquant import SmoothQuantConfig, compute_v_o_smooth_scales
        n_q_heads = int(tcfg.get("num_attention_heads") or 0)
        n_kv_heads = int(tcfg.get("num_key_value_heads") or n_q_heads)
        if n_q_heads > 0 and n_kv_heads > 0 and n_q_heads % n_kv_heads == 0:
            vo_cfg = SmoothQuantConfig(
                mode=smoothquant_mode,
                alpha=float(eff_vo_alpha),
                max_weight_crest_ratio=sq_crest_cap,
            )
            for k in sorted(meta.keys()):
                if not k.endswith("v_proj.weight"):
                    continue
                o_k = k[: -len("v_proj.weight")] + "o_proj.weight"
                if o_k not in meta:
                    continue
                if tensor_specs.get(k, {}).get("mode") in ("jangtq2", "jangt", "mxfp8", "mxfp4_i8") or tensor_specs.get(o_k, {}).get("mode") in ("jangtq2", "jangt", "mxfp8", "mxfp4_i8"):
                    continue
                _, lidx = classify_tensor_role(o_k, family)
                st = _lookup_act_stat(act_stats, o_k, lidx, "o_in")
                if st is None:
                    continue
                wv = _load_logical(k).float().numpy()
                if k in sq_weight_scales and wv.ndim == 2 and sq_weight_scales[k].shape[0] == wv.shape[1]:
                    wv = wv * sq_weight_scales[k][None, :]
                wo = _load_logical(o_k).float().numpy()
                if wo.shape[-1] % n_q_heads != 0:
                    continue
                head_dim = wo.shape[-1] // n_q_heads
                if wv.shape[0] != n_kv_heads * head_dim:
                    continue
                s_kv, s_q = compute_v_o_smooth_scales(
                    v_weight=wv,
                    o_weight=wo,
                    o_act_absmax=st.get("absmax"),
                    o_act_mean_sq=st.get("mean_sq"),
                    num_q_heads=n_q_heads,
                    num_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    config=vo_cfg,
                )
                v_o_scales[k] = ("v", s_kv)
                v_o_scales[o_k] = ("o", s_q)
                v_bias_k = k[: -len(".weight")] + ".bias"
                if v_bias_k in meta:
                    v_o_bias_scales[v_bias_k] = s_kv

    # Partition source keys: resident vs isolated PLE vs separate DSpark sidecar (skip consumed scale siblings)
    resident_keys: list[str] = []
    ple_keys: list[str] = []
    dspark_keys: list[str] = []
    for k in sorted(meta.keys()):
        if meta[k].get("is_scale_sibling"):
            continue
        role, _ = classify_tensor_role(k, family)
        if role == "drafter" and family.dspark_separate_sidecar:
            dspark_keys.append(k)
        elif role == "ple_table" and family.ple_isolated_shards:
            ple_keys.append(k)
        else:
            resident_keys.append(k)

    # External DSpark files are copied directly, bypassing _load_raw. Check
    # before any shards are written, and only if this draft will be used.
    _dspark_mode_norm = (dspark_mode or "preserve").strip().lower()
    if copy_sidecars and not dspark_keys and _dspark_mode_norm != "strip":
        draft = Path(dspark_path).expanduser() if dspark_path else mdir / "dspark"
        draft_keys: dict[str, set[str]] = {}
        for path in draft.glob("*.safetensors"):
            if path.name.startswith(".") or not path.is_file():
                continue
            with safe_open(str(path), framework="pt", device="cpu") as sf:
                draft_keys[path.name] = set(sf.keys())
                for key in sf.keys():
                    if key.endswith(".weight"):
                        _check_zero_run(key, sf.get_tensor(key), ling_draft=family.family == "ling3")
        index = draft / "model.safetensors.index.json"
        if index.is_file():
            for key, shard in json.loads(index.read_text())["weight_map"].items():
                if shard not in draft_keys or key not in draft_keys[shard]:
                    raise ValueError(f"Missing draft tensor {key} in {shard}")
        if dspark_path is not None and (not dspark_path or not any(draft_keys.values())):
            raise ValueError(f"--dspark-path must point to a directory with DSpark weights: {dspark_path}")

    writer = AlignedShardWriter(odir, shard_bytes=int(shard_gib * GIB), page_align=page_align)
    quant_block: dict[str, dict[str, Any]] = {}
    jangt_rates_used: set[float] = set()
    gate_up_signs: dict[str, np.ndarray] = {}
    jangt_outliers: dict[str, int] = {}
    jangh_widths_used: set[int] = set()
    method_counts: Counter[str] = Counter()
    mac_int8_crest_p50s: list[float] = []
    mac_int8_crest_p95s: list[float] = []
    mac_int8_crest_maxs: list[float] = []
    mac_int8_high_crest_mods: list[str] = []
    nax_proj_total = 0
    nax_proj_aligned = 0
    formats_int8_direct: set[str] = set()
    calibrated_modules: list[str] = []
    uncalibrated_modules: list[str] = []

    def _stats_for(
        out_key: str, src_key: str, role: str, layer_idx: Optional[int], wt: torch.Tensor, eff_sq: Optional[np.ndarray],
        expert_keys: Optional[Sequence[str]],
    ) -> Optional[list[Optional[MismatchStats]]]:
        E_t = wt.shape[0] if wt.ndim == 3 else 1
        st_l = _load_stats_for_tensor(hdir, out_key, src_key, layer_idx, E_t, int(wt.shape[-1]), eff_sq, role=role, expert_keys=expert_keys)
        (calibrated_modules if st_l else uncalibrated_modules).append(out_key.removesuffix(".weight"))
        return st_l

    resident_quant_bytes = 0
    ple_quant_bytes = 0
    drafter_quant_bytes = 0

    def _emit_encoded(
        *,
        out_key: str,
        src_key: str,
        wt: torch.Tensor,
        spec: dict[str, Any],
        role: str,
        layer_idx: Optional[int],
        is_ple_section: bool,
        eff_sq: Optional[np.ndarray] = None,
        native_meta: Optional[dict[str, Any]] = None,
        expert_keys: Optional[Sequence[str]] = None,
    ) -> None:
        nonlocal resident_quant_bytes, ple_quant_bytes, drafter_quant_bytes, nax_proj_total, nax_proj_aligned
        before = writer.total_tensor_bytes
        mode = spec.get("mode", "keep")
        base = out_key[: -len(".weight")] if out_key.endswith(".weight") else out_key
        # Qwen4 JANGT / JANGH routed experts use the runtime's `model.layers.L.mlp.switch_mlp.*`
        # contract prefix so `install_jangt` / `install_jangh` and `loader.py` match seamlessly.
        if (
            family.family == "qwen4_moe"
            and mode in ("jangt", "jangtq2")
            and base.startswith("language_model.layers.")
            and ".mlp.switch_mlp." in base
        ):
            base = "model." + base[len("language_model.") :]
        is_gemm_role = role not in ("embed", "ple_table")

        if mode == "mxfp8" and native_meta and native_meta.get("scale_key"):
            writer.add(out_key, _load_raw(src_key))
            sk = native_meta["scale_key"]
            out_sk = base + sk[len(src_key[: -len(".weight")]) :] if src_key.endswith(".weight") and sk.startswith(src_key[: -len(".weight")]) else sk
            scale_t = _load_raw(sk)
            if family.mxfp8_scale_suffix:
                out_sk = base + family.mxfp8_scale_suffix
                scale_t = _per_row_mxfp8_scales(scale_t, int(native_meta["shape"][0]))
            writer.add(out_sk, scale_t)
            quant_block[base] = {"mode": "mxfp8"}
            method_counts["MXFP8_EXACT"] += 1
        elif mode == "mxfp4_i8" and native_meta and native_meta.get("native_format") == "mxfp4" and native_meta.get("scale_key"):
            raw_u8 = _load_raw(src_key).view(torch.uint8).cpu().numpy()
            sc_u8 = _load_raw(native_meta["scale_key"]).view(torch.uint8).cpu().numpy()
            # The codec works per row, so stacked experts [E, N, *] go through as [E * N, *]
            lead = raw_u8.shape[:-1]
            enc4 = encode_mxfp4_to_int8_direct(
                raw_u8.reshape(-1, raw_u8.shape[-1]), sc_u8.reshape(-1, sc_u8.shape[-1]), group_size=32
            )
            enc4 = {
                "e2m1_packed": enc4["e2m1_packed"].reshape(*lead, -1),
                "shifts_packed": enc4["shifts_packed"].reshape(*lead, -1),
                "row_scale": enc4["row_scale"].reshape(lead),
            }
            writer.add(base + ".mxfp4_packed", enc4["e2m1_packed"])
            writer.add(base + ".mxfp4_shifts", enc4["shifts_packed"])
            writer.add(base + ".mxfp4_row_scale", enc4["row_scale"])
            quant_block[base] = {"mode": "mxfp4_i8", "group_size": 32}
            method_counts["MXFP4_INT8_EXACT"] += 1
            if is_gemm_role:
                nax_proj_total += 1
                if int(enc4["e2m1_packed"].shape[-2]) % 32 == 0 and (int(enc4["e2m1_packed"].shape[-1]) * 2) % 32 == 0:
                    nax_proj_aligned += 1
                formats_int8_direct.add("mxfp4_i8")
        elif mode in ("keep", "mxfp8") or wt.ndim < 2 or wt.shape[-1] % 32 != 0:
            writer.add(out_key, wt)
        elif mode == "jangt":
            kbits = normalize_rate(spec["kbits"])
            n_out = int(spec.get("max_outliers", 0))
            use_cs = bool(spec.get("use_col_scale", False))
            st_l = _stats_for(out_key, src_key, role, layer_idx, wt, eff_sq, expert_keys)
            h_l = [s.H_q if s is not None else None for s in st_l] if st_l else None
            group = _gate_up_group(base)
            enc = encode_tensor_jangt_torch(
                wt,
                kbits=kbits,
                hessian_list=h_l,
                max_outliers=n_out,
                use_col_scale=use_cs,
                seed=int(layer_idx or 0),
                signs=gate_up_signs.get(group),
                device=dev,
            )
            if group:
                gate_up_signs[group] = enc["jt_su"]
            writer.add(base + ".jt_packed", enc["jt_packed"])
            writer.add(base + ".jt_scale", enc["jt_scale"])
            writer.add(base + ".jt_su", enc["jt_su"])
            writer.add(base + ".jt_ocol", enc["jt_ocol"])
            writer.add(base + ".jt_wout", enc["jt_wout"])
            q_ent: dict[str, Any] = {"mode": "jangt", "kbits": enc["kbits"]}
            if enc.get("jt_cs") is not None:
                writer.add(base + ".jt_cs", enc["jt_cs"])
                q_ent["col_scale"] = True
            quant_block[base] = q_ent
            jangt_rates_used.add(float(kbits))
            jangt_outliers[base] = int(enc["n_out"])
            tag = "JANGT_CS" if use_cs else ("JANGT_HESS" if h_l else "JANGT")
            method_counts[tag] += 1
            if is_gemm_role:
                nax_proj_total += 1
                if int(wt.shape[-2]) % 32 == 0 and int(wt.shape[-1]) % 128 == 0:
                    nax_proj_aligned += 1
                formats_int8_direct.add("jangt")
        elif mode == "jangtq2":
            bits = int(spec["bits"])
            st_l = _stats_for(out_key, src_key, role, layer_idx, wt, eff_sq, expert_keys)
            pk, sc, rep = encode_tensor_jangh_torch(
                wt, bits=bits, stats_list=st_l, unit_gain=unit_gain, device=dev
            )
            writer.add(base + ".tq2_packed", pk)
            writer.add(base + ".tq2_scales", sc)
            quant_block[base] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
            jangh_widths_used.add(bits)
            for mk, mv in rep["methods"].items():
                method_counts[f"JANGH:{mk}"] += mv
            if is_gemm_role:
                nax_proj_total += 1
                if int(wt.shape[-2]) % 32 == 0 and int(wt.shape[-1]) % 32 == 0:
                    nax_proj_aligned += 1
                formats_int8_direct.add("jangtq2")
        else:
            bits = int(spec.get("bits", 4))
            gs = int(spec.get("group_size", 64))
            if wt.shape[-1] % gs != 0:
                gs = 32
            st_l = _stats_for(out_key, src_key, role, layer_idx, wt, eff_sq, expert_keys)
            # SSD PLE n-gram tables are 20B+ lookup rows (not GEMM layers): use fast RTN
            # matching qwen4_exp/convert.py when no Hessians are provided.
            eff_mse_clip = False if (role == "ple_table" and st_l is None) else use_mse_clip
            pk, sc, bi, rep = encode_tensor_affine_torch(
                wt,
                bits=bits,
                group_size=gs,
                stats_list=st_l,
                use_mse_clip=eff_mse_clip,
                max_int8_crest=gptq_crest_cap if role != "ple_table" else None,
                scale_dtype=affine_dtype,
                device=dev,
            )
            writer.add(base + ".weight", pk)
            writer.add(base + ".scales", torch.from_numpy(sc).to(affine_dtype))
            writer.add(base + ".biases", torch.from_numpy(bi).to(affine_dtype))
            quant_block[base] = {"mode": "affine", "group_size": gs, "bits": bits}
            for mk, mv in rep["methods"].items():
                method_counts[f"AFFINE:{mk}"] += mv
            if is_gemm_role:
                nax_proj_total += 1
                if int(wt.shape[-2]) % 32 == 0 and int(wt.shape[-1]) % 32 == 0 and gs in (32, 64, 128):
                    nax_proj_aligned += 1
                formats_int8_direct.add("affine")
                mac_int8_crest_p50s.append(float(rep["int8_crest_p50"]))
                mac_int8_crest_p95s.append(float(rep["int8_crest_p95"]))
                mac_int8_crest_maxs.append(float(rep["int8_crest_max"]))
                if sq_crest_cap is not None and float(rep["int8_crest_p95"]) > sq_crest_cap:
                    mac_int8_high_crest_mods.append(base)

        added = writer.total_tensor_bytes - before
        if is_ple_section or role == "ple_table":
            ple_quant_bytes += added
        elif role == "drafter":
            drafter_quant_bytes += added
        else:
            resident_quant_bytes += added

    total_keys_count = len(resident_keys) + len(ple_keys)
    processed_keys_count = 0

    def _process_keys(keys: list[str], is_ple_section: bool) -> None:
        nonlocal processed_keys_count
        # Stack unstacked per-expert routed projections (e.g. DeepSeek/Hy4 experts.{e}.{w1,w3,w2/gate,up,down})
        # into 3D SwitchProj / fused gate_up_proj + down_proj tensors.
        grouped_rot_experts: dict[tuple[str, str], list[tuple[int, str]]] = {}
        scalar_keys: list[str] = []
        stack_affine_hy4 = family.family == "hy_v4_flash"
        for k in keys:
            spec = tensor_specs.get(k, {"mode": "keep"})
            m = _EXPERT_UNSTACKED_RE.match(k)
            if m and (
                spec.get("mode") in ("jangt", "jangtq2")
                or (stack_affine_hy4 and spec.get("mode") == "affine")
            ):
                prefix, e_idx, proj = m.group(1), int(m.group(2)), _PROJ_CANONICAL[m.group(3)]
                grouped_rot_experts.setdefault((prefix, proj), []).append((e_idx, k))
            else:
                scalar_keys.append(k)

        # For hy_v4_flash, TREX Hy4Plan executes 3D fused `experts.gate_up_proj` [E, 2*inter, latent]
        # + `experts.down_proj` [E, latent, inter] natively at full Metal speed.
        emitted_prefixes: set[tuple[str, str]] = set()
        if stack_affine_hy4:
            prefixes = sorted({p for p, _ in grouped_rot_experts})
            for prefix in prefixes:
                g_items = grouped_rot_experts.get((prefix, "gate_proj"))
                u_items = grouped_rot_experts.get((prefix, "up_proj"))
                if g_items and u_items and len(g_items) == len(u_items):
                    g_items.sort(key=lambda x: x[0])
                    u_items.sort(key=lambda x: x[0])
                    g_spec = tensor_specs.get(g_items[0][1], {"mode": "keep"})
                    u_spec = tensor_specs.get(u_items[0][1], {"mode": "keep"})
                    if g_spec == u_spec:
                        rep_key = g_items[0][1]
                        role, layer_idx = classify_tensor_role(rep_key, family)
                        n_exp = len(g_items)
                        g0 = _load_logical(g_items[0][1])
                        u0 = _load_logical(u_items[0][1])
                        inter, latent = int(g0.shape[0]), int(g0.shape[1])
                        fused = torch.empty((n_exp, 2 * inter, latent), dtype=torch.float32)
                        fused[0, :inter, :].copy_(g0)
                        fused[0, inter:, :].copy_(u0)
                        del g0, u0
                        for idx_e in range(1, n_exp):
                            fused[idx_e, :inter, :].copy_(_load_logical(g_items[idx_e][1]))
                            fused[idx_e, inter:, :].copy_(_load_logical(u_items[idx_e][1]))
                        out_key = f"{prefix}.gate_up_proj.weight"
                        _emit_encoded(
                            out_key=out_key,
                            src_key=rep_key,
                            wt=fused,
                            spec=g_spec,
                            role=role,
                            layer_idx=layer_idx,
                            is_ple_section=is_ple_section,
                            expert_keys=[k for _, k in g_items],
                        )
                        del fused
                        emitted_prefixes.add((prefix, "gate_proj"))
                        emitted_prefixes.add((prefix, "up_proj"))
                        processed_keys_count += len(g_items) + len(u_items)

        for (prefix, proj), items in sorted(grouped_rot_experts.items()):
            if (prefix, proj) in emitted_prefixes:
                continue
            items.sort(key=lambda x: x[0])
            if family.family == "deepseek_v4" and re.fullmatch(r"(?:model\.)?layers\.\d+\.ffn\.experts", prefix):
                # The router uses the source expert number as the row in this stack.
                for slot, (expert, _) in enumerate(items):
                    if expert != slot:
                        raise ValueError(f"{prefix}.{proj}: expected expert {slot}, got {expert}")
                if len(items) < family.num_experts:
                    raise ValueError(f"{prefix}.{proj}: missing expert {len(items)} of {family.num_experts} experts")
            rep_key = items[0][1]
            spec = tensor_specs.get(rep_key, {"mode": "keep"})
            role, layer_idx = classify_tensor_role(rep_key, family)
            stacked = _stack_as_f32([ek for _, ek in items], _load_logical)
            out_key = f"{prefix}.{proj}.weight"
            _emit_encoded(
                out_key=out_key,
                src_key=rep_key,
                wt=stacked,
                spec=spec,
                role=role,
                layer_idx=layer_idx,
                is_ple_section=is_ple_section,
                expert_keys=[k for _, k in items],
            )
            del stacked
            processed_keys_count += len(items)

        for src_key in scalar_keys:
            spec = tensor_specs.get(src_key, {"mode": "keep"})
            nmeta = meta[src_key]
            mode = spec.get("mode", "keep")
            if mode == "skip":
                processed_keys_count += 1
                continue
            if mode in ("mxfp8", "mxfp4_i8"):
                raw_t = _load_raw(src_key)
            else:
                raw_t = _load_logical(src_key)

            # Apply SmoothQuant norm / linear fold, up->down fold, or v->o fold before quantization
            if src_key in sq_norm_scales:
                from ..smoothquant import fold_norm_weight
                raw_t = fold_norm_weight(
                    raw_t,
                    sq_norm_scales[src_key],
                    zero_centered=family.is_zero_centered_norm,
                )
            if src_key in sq_weight_scales:
                from ..smoothquant import fold_linear_weight
                raw_t = fold_linear_weight(raw_t, sq_weight_scales[src_key])
            if src_key in up_down_scales:
                which, s_ud = up_down_scales[src_key]
                w_np = raw_t.float().numpy()
                if which == "up":
                    raw_t = torch.from_numpy((w_np / s_ud[:, None]).astype(np.float32)).to(raw_t.dtype)
                else:
                    raw_t = torch.from_numpy((w_np * s_ud[None, :]).astype(np.float32)).to(raw_t.dtype)
            if src_key in up_down_bias_scales:
                s_ub = up_down_bias_scales[src_key]
                raw_t = torch.from_numpy((raw_t.float().numpy() / s_ub).astype(np.float32)).to(raw_t.dtype)
            if src_key in v_o_scales:
                which, s_vo = v_o_scales[src_key]
                w_np = raw_t.float().numpy()
                if which == "v":
                    raw_t = torch.from_numpy((w_np / s_vo[:, None]).astype(np.float32)).to(raw_t.dtype)
                else:
                    raw_t = torch.from_numpy((w_np * s_vo[None, :]).astype(np.float32)).to(raw_t.dtype)
            if src_key in v_o_bias_scales:
                s_vb = v_o_bias_scales[src_key]
                raw_t = torch.from_numpy((raw_t.float().numpy() / s_vb).astype(np.float32)).to(raw_t.dtype)

            role, layer_idx = classify_tensor_role(src_key, family)
            pairs = _sanitize_key_and_tensor(src_key, raw_t, family)
            split_specs = spec.get("split_specs") if isinstance(spec, dict) else None
            for out_key, wt in pairs:
                eff_spec = spec
                if isinstance(split_specs, dict):
                    if ".gate_proj." in out_key and "gate_proj" in split_specs:
                        eff_spec = split_specs["gate_proj"]
                    elif ".up_proj." in out_key and "up_proj" in split_specs:
                        eff_spec = split_specs["up_proj"]
                eff_sq = sq_weight_scales.get(src_key)
                if src_key in up_down_scales and up_down_scales[src_key][0] == "down":
                    eff_sq = up_down_scales[src_key][1]
                elif src_key in v_o_scales and v_o_scales[src_key][0] == "o":
                    eff_sq = v_o_scales[src_key][1]
                _emit_encoded(
                    out_key=out_key,
                    src_key=src_key,
                    wt=wt,
                    spec=eff_spec,
                    role=role,
                    layer_idx=layer_idx,
                    is_ple_section=is_ple_section,
                    eff_sq=eff_sq,
                    native_meta=nmeta,
                )
            processed_keys_count += 1
            if processed_keys_count % 50 == 0 or processed_keys_count == total_keys_count:
                pct = 100.0 * processed_keys_count / max(total_keys_count, 1)
                sec = "PLE" if is_ple_section else "trunk"
                print(
                    f"  Quantizing {sec} {processed_keys_count}/{total_keys_count} ({pct:.1f}%) "
                    f"— {writer.total_tensor_bytes / GIB:.2f} GiB written ({time.time() - t0:.0f}s)",
                    file=sys.stderr,
                    flush=True,
                )

    _process_keys(resident_keys, is_ple_section=False)
    if ple_keys:
        # Strict shard isolation: resident trunk/experts never share a shard with SSD PLE tables
        writer.flush()
        _process_keys(ple_keys, is_ple_section=True)
        writer.flush()

    # Build separate DSpark JANGT+MXFP8 sidecar if present on DeepSeek-V4.1 (unless stripped)
    dspark_report: Optional[dict[str, Any]] = None
    if dspark_keys and _dspark_mode_norm != "strip":
        dspark_report = _build_dspark_jangt_sidecar(
            dspark_keys=dspark_keys,
            meta=meta,
            load_raw_fn=_load_raw,
            odir=odir,
            dspark_kbits=dspark_kbits,
            page_align=page_align,
            dev=dev,
            mxfp8_scale_suffix=family.mxfp8_scale_suffix,
            config=src_cfg,
        )
        drafter_quant_bytes += int(dspark_report["bytes"])
        # An index left by an earlier split draft would make the packer load that draft instead.
        ddir = odir / "dspark"
        if not ddir.is_symlink() and not ddir.samefile(mdir):
            (ddir / "model.safetensors.index.json").unlink(missing_ok=True)

    shard_handles.clear()
    if dev.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

    weight_map, total_disk_bytes = writer.finish()

    # Copy tokenizer / template / metadata / native *.py files; sync tokenizer-compat/ to root
    for fname in COPY_ROOT_FILES:
        src = mdir / fname
        if src.exists():
            shutil.copy2(src, odir / fname)
    for src in sorted(mdir.iterdir()):
        if src.is_file() and _LICENSE_FILE_RE.fullmatch(src.name):
            shutil.copy2(src, odir / src.name)
    for pyf in sorted(mdir.glob("*.py")):
        if pyf.is_file() and not pyf.name.startswith("."):
            shutil.copy2(pyf, odir / pyf.name)
    compat_dir = mdir / "tokenizer-compat"
    if compat_dir.is_dir():
        for f in compat_dir.iterdir():
            if f.is_file() and not f.name.startswith("."):
                shutil.copy2(f, odir / f.name)

    # Copy / slim-quantize sidecars strictly into subfolders (DFlash-2, DFly2, DSpark, MTP, Engram)
    copied_sidecars: list[str] = ["dspark"] if dspark_report is not None else []
    _dflash_mode_norm = (dflash_mode or "preserve").strip().lower()
    _dfly_mode_norm = (dfly_mode or "preserve").strip().lower()
    _sidecar_sources: list[tuple[str, Path, str]] = []
    if copy_sidecars:
        for sub in SIDECAR_SUBDIRS:
            if sub == "dspark":
                if dspark_report is not None or _dspark_mode_norm == "strip":
                    continue
                sdir = Path(dspark_path).expanduser() if dspark_path else (mdir / sub)
                if sdir.is_dir():
                    _sidecar_sources.append((sub, sdir, _dspark_mode_norm))
            elif sub == "dflash2":
                if _dflash_mode_norm == "strip":
                    continue
                sdir = Path(dflash_path).expanduser() if dflash_path else (mdir / sub)
                if sdir.is_dir():
                    _sidecar_sources.append((sub, sdir, _dflash_mode_norm))
            elif sub in ("dfly2", "dfly"):
                if _dfly_mode_norm == "strip":
                    continue
                if sub == "dfly2" and dfly_path:
                    sdir = Path(dfly_path).expanduser()
                else:
                    sdir = mdir / sub
                if sdir.is_dir():
                    _sidecar_sources.append((sub, sdir, _dfly_mode_norm))
            elif sub == "mtp_draft":
                if (mtp_mode or "preserve").strip().lower() == "strip":
                    continue
                sdir = mdir / sub
                if sdir.is_dir():
                    _sidecar_sources.append((sub, sdir, "preserve"))
            else:
                sdir = mdir / sub
                if sdir.is_dir():
                    _sidecar_sources.append((sub, sdir, "preserve"))

    for sub, sdir, smode in _sidecar_sources:
        ddir = odir / sub
        ddir.mkdir(parents=True, exist_ok=True)
        sidecar_quant_entries: dict[str, dict[str, Any]] = {}
        for f in sorted(sdir.iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            if f.suffix == ".safetensors" and sub != "engram":
                if sub in ("dflash2", "dfly2", "dfly") and smode in ("q4", "q8"):
                    sbits = 4 if smode == "q4" else 8
                    q_ents = _quantize_sidecar_drafter_safetensors(
                        f, ddir / f.name, bits=sbits, group_size=64, page_align=page_align, dev=dev
                    )
                    sidecar_quant_entries.update(q_ents)
                elif page_align > 0:
                    rewrite_aligned_safetensors(f, ddir / f.name, page_align=page_align)
                else:
                    shutil.copy2(f, ddir / f.name)
            else:
                shutil.copy2(f, ddir / f.name)
        if sidecar_quant_entries:
            scfg_path = ddir / "config.json"
            if scfg_path.is_file():
                try:
                    scfg = json.loads(scfg_path.read_text())
                    sq = dict(scfg.get("quantization") or {})
                    sq.setdefault("group_size", 64)
                    sq.setdefault("bits", 4 if smode == "q4" else 8)
                    sq.update(sidecar_quant_entries)
                    scfg["quantization"] = sq
                    scfg_path.write_text(json.dumps(scfg, indent=2) + "\n")
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    print(f"  [janght_builder] warning: could not update sidecar config {scfg_path}: {exc}", file=sys.stderr)
        if sub not in copied_sidecars:
            copied_sidecars.append(sub)

    # Build authoritative config.json + jang_config.json
    cfg = json.loads((mdir / "config.json").read_text())
    # Strip stale source compressed-tensors / NVFP4 / MXFP4 quantization_config so runtimes
    # read the emitted JANG `quantization` contract rather than the original source scheme.
    cfg.pop("quantization_config", None)
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"].pop("quantization_config", None)
    affine_entries = [v for v in quant_block.values() if "group_size" in v and "bits" in v]
    modal_g = Counter(v["group_size"] for v in affine_entries).most_common(1)[0][0] if affine_entries else 64
    modal_b = Counter(v["bits"] for v in affine_entries).most_common(1)[0][0] if affine_entries else 4
    q_cfg: dict[str, Any] = {"group_size": modal_g, "bits": modal_b}
    q_cfg.update(dict(sorted(quant_block.items())))
    cfg["quantization"] = q_cfg

    if jangt_rates_used:
        drafter_ref = "dspark/" if "dspark" in copied_sidecars else None
        all_v1 = all(r in V1_COMPAT_RATES for r in jangt_rates_used)
        cfg["jangt"] = (
            jangt_v1_header(
                jangt_outliers,
                L=L_DEFAULT,
                rates=sorted(jangt_rates_used),
                drafter=drafter_ref,
                swiglu_limit=family.swiglu_limit,
            )
            if all_v1
            else jangt_v2_header(
                tuple(sorted(jangt_rates_used)),
                L=L_DEFAULT,
                outlier_columns=jangt_outliers,
                drafter=drafter_ref,
                swiglu_limit=family.swiglu_limit,
            )
        )
    if jangh_widths_used:
        cfg["jangtq"] = jangtq_v2_header(sorted(jangh_widths_used), rotation="hadamard32")

    resident_params = int(plan.get("resident_bf16_params", 0))
    actual_whole_bpw = resident_quant_bytes * 8.0 / max(resident_params, 1) if resident_params else 0.0
    if jangt_rates_used and jangh_widths_used:
        fmt_prefix = "JANGHT"
    elif jangt_rates_used:
        fmt_prefix = "JANGT"
    elif jangh_widths_used:
        fmt_prefix = "JANGH"
    else:
        fmt_prefix = "JANG"
    actual_tag = f"{fmt_prefix}{actual_whole_bpw:.1f}"

    mac_int8_meta = {
        "nax_prefill_ready": bool(len(mac_int8_high_crest_mods) == 0),
        "mac_int8_opt": bool(mac_int8_opt),
        "max_weight_crest_ratio": sq_crest_cap,
        "smoothquant_folded_norms": len(sq_norm_scales),
        "up_down_folded_pairs": len(up_down_scales) // 2,
        "weight_only_up_down_balanced_pairs": weight_only_ud_balanced,
        "v_o_folded_pairs": len(v_o_scales) // 2,
        "weight_crest_p50": round(float(np.median(mac_int8_crest_p50s)), 3) if mac_int8_crest_p50s else 0.0,
        "weight_crest_p95": round(float(np.percentile(mac_int8_crest_p95s, 95)), 3) if mac_int8_crest_p95s else 0.0,
        "weight_crest_max": round(float(max(mac_int8_crest_maxs)), 3) if mac_int8_crest_maxs else 0.0,
        "high_crest_modules": len(mac_int8_high_crest_mods),
        "nax_tile_aligned_pct": round(100.0 * nax_proj_aligned / max(nax_proj_total, 1), 2) if nax_proj_total else 100.0,
        "formats_int8_direct": sorted(formats_int8_direct),
    }

    jang_meta = {
        "format": "jang_v2",
        "format_name": actual_tag,
        "family": family.family,
        "architecture": family.model_type or family.family,
        "source_model": {
            "architecture": family.model_type or family.family,
        },
        "has_vision": bool(family.has_vision and (vision_mode or "auto").strip().lower() != "strip"),
        "has_audio": bool(family.has_audio),
        "norm_convention": "runtime_plus1_applied" if family.family == "qwen4_moe" else (
            "zero_centered_raw" if family.is_zero_centered_norm else "standard"
        ),
        "whole_model_bpw": round(actual_whole_bpw, 4),
        "resident_bytes": resident_quant_bytes,
        "ple_bytes": ple_quant_bytes,
        "drafter_bytes": drafter_quant_bytes,
        "total_disk_bytes": total_disk_bytes,
        "page_align": page_align,
        "cuda_compatible": True,
        "cuda_tp_aligned": int(plan.get("cuda_tp", 1)),
        "mac_int8": mac_int8_meta,
        "ple_isolated_shards": bool(ple_keys),
        "sidecars": copied_sidecars,
        "created": time.strftime("%Y-%m-%d"),
    }
    if family.family == "qwen4_moe":
        ple_bit_map: dict[str, Any] = {
            "default": {"bits": modal_b, "group_size": modal_g, "mode": "affine"},
        }
        for qk, qv in sorted(quant_block.items()):
            if ".ple.ngram_embedding." in qk and "bits" in qv and "group_size" in qv:
                ple_bit_map[qk + ".weight"] = {
                    "bits": int(qv["bits"]),
                    "group_size": int(qv["group_size"]),
                }
        jang_meta["bit_map"] = ple_bit_map
        if ple_keys:
            jang_meta["ple"] = {
                "storage": "ssd_pread_sharded",
                "layer_index": 1,
                "num_shards": int(family.num_ngram_shards or len(ple_keys)),
                "bits": int(family.ple_quant_bits),
                "group_size": int(family.ple_quant_group_size),
                "disk_gib": round(ple_quant_bytes / GIB, 3),
            }
        jang_meta["mtp"] = {
            "mtp_mode": "preserved_enabled" if any(k.startswith("mtp.") for k in weight_map) else "absent",
            "num_layers": int(tcfg.get("mtp_num_hidden_layers", 1) or 1) if any(k.startswith("mtp.") for k in weight_map) else 0,
        }
        jang_meta["reasoning"] = {
            "supported": True,
            "default": "on",
            "supported_reasoning_efforts": ["low", "high", "xhigh"],
            "reasoning_effort_levels": ["low", "high", "xhigh"],
            "default_reasoning_effort": "high",
            "supports_disabling": True,
            "off_effort": "off",
            "reasoning_effort_transport": "chat_template_kwarg",
            "reasoning_effort_template_key": "reasoning_effort",
            "preserve_thinking_supported": True,
            "preserve_thinking_default": True,
            "preserve_thinking_transport": "chat_template_kwarg",
        }
        jang_meta["chat"] = {
            "sampling_defaults": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0,
            },
            "sampling_modes": {
                "thinking": {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 0.0,
                    "repetition_penalty": 1.0,
                },
                "instruct": {
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 1.5,
                    "repetition_penalty": 1.0,
                },
            },
            "default_sampling_mode": "thinking",
        }
    if "jangt" in cfg:
        jang_meta["jangt"] = cfg["jangt"]
    if "jangtq" in cfg:
        jang_meta["jangtq"] = cfg["jangtq"]
    try:
        from ..capabilities import build_capabilities

        caps = build_capabilities(jang_meta, cfg, odir)
        if caps is not None:
            jang_meta["capabilities"] = caps
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"  [janght_builder] warning: could not stamp capabilities: {exc}", file=sys.stderr)
    cfg["jang_config"] = jang_meta

    (odir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (odir / "jang_config.json").write_text(json.dumps(jang_meta, indent=2) + "\n")

    # Auto-export Engram auxiliary hash tables if Engram dir + tokenizer.json exist
    engram_aux_exported = _maybe_export_engram_aux(odir)

    # Stamp measured MTP proposal-head eligibility ONLY on calibrated bundles with native MTP
    mtp_stamped = False
    is_calibrated = bool(calibrated_modules or smoothquant_stats is not None)
    if is_calibrated and family.has_mtp and not family.dspark_separate_sidecar:
        from ..mtp_head_guard import HeadLayoutMismatch, write_proposal_head_stamp
        try:
            write_proposal_head_stamp(odir)
            mtp_stamped = True
        except HeadLayoutMismatch:
            raise
        except ValueError:
            # Tiny synthetic fixtures without an lm_head tensor skip stamp cleanly
            pass

    # Verify text-only untied lm_head invariant (no language_model. prefix on text-only untied heads)
    tied = bool(cfg.get("tie_word_embeddings", tcfg.get("tie_word_embeddings", False)))
    if not family.has_vision and not tied:
        if "language_model.lm_head.weight" in weight_map and "lm_head.weight" not in weight_map:
            raise RuntimeError("Text-only untied model must emit bare 'lm_head.weight', not 'language_model.lm_head.weight'")

    # Enforce bundle-root invariant: ONLY model-*.safetensors and ONE model.safetensors.index.json
    root_sf = sorted(p.name for p in odir.glob("*.safetensors"))
    bad_sf = [f for f in root_sf if not f.startswith("model-")]
    root_idx = sorted(p.name for p in odir.glob("*index.json"))
    if bad_sf or root_idx != ["model.safetensors.index.json"]:
        raise RuntimeError(f"Bundle root invariant violated: safetensors={root_sf}, index={root_idx}")

    return {
        "output_dir": str(odir),
        "family": family.family,
        "canonical_tag": actual_tag,
        "whole_model_bpw": round(actual_whole_bpw, 4),
        "resident_gib": round(resident_quant_bytes / GIB, 4),
        "ple_gib": round(ple_quant_bytes / GIB, 4),
        "drafter_gib": round(drafter_quant_bytes / GIB, 4),
        "total_disk_gib": round(total_disk_bytes / GIB, 4),
        "num_shards": len(set(weight_map.values())),
        "num_quantized_modules": len(quant_block),
        "calibrated_modules": len(calibrated_modules),
        "uncalibrated_modules": sorted(uncalibrated_modules) if hdir is not None else [],
        "jangt_rates": sorted(jangt_rates_used),
        "jangh_widths": sorted(jangh_widths_used),
        "methods": dict(method_counts),
        "smoothquant_folded_norms": len(sq_norm_scales),
        "up_down_folded_pairs": len(up_down_scales) // 2,
        "weight_only_up_down_balanced_pairs": weight_only_ud_balanced,
        "v_o_folded_pairs": len(v_o_scales) // 2,
        "mac_int8": mac_int8_meta,
        "ple_isolated_shards": bool(ple_keys),
        "sidecars": copied_sidecars,
        "engram_aux_exported": engram_aux_exported,
        "mtp_proposal_head_stamped": mtp_stamped,
        "cuda_tp_aligned": int(plan.get("cuda_tp", 1)),
        "elapsed_s": round(time.time() - t0, 2),
    }
