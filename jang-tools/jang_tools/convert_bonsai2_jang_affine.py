"""Build the JANG-affine Bonsai 2 27B ternary bundle from Prism's MLX pack.

Bonsai 2 27B (prism-ml/Ternary-Bonsai-2-27B-mlx-2bit, 2026-09-17) differs from
the July Bonsai 27B sources in three ways that matter here:

1. The pack is already MLX affine 2-bit / group 128: uint32 codes in {0,1,2}
   (code 3 unused), float16 ``scales = s`` and ``biases = -s``. There is no
   BF16 "unpacked" mirror; the F16 GGUF is the same dequantized ternary. So
   the language model is a LOSSLESS REPACK — codes, scales and biases are
   copied byte for byte after being validated. Nothing is re-quantized and
   there is nothing for AWQ / imatrix / GPTQ to act on.
2. The language-model matrices are stored in a Hadamard-rotated basis
   (block 1024, explicit per-input-column signs). The runtime must apply
   ``x -> H(signs * x)`` before every rotated matmul and the inverse
   ``y -> signs * H(y)`` to the embedding output. The bundle carries one
   ``<module>.signs`` float32 vector per rotated module plus the Prism
   ``hadamard.json`` v1 sidecar, and config.json/jang_config.json declare
   the contract so a loader that cannot honour it fails closed.
3. The base is Qwen3.8-27B: the recurrent-state projections
   ``linear_attn.in_proj_a/in_proj_b`` and every norm are float32 and stay
   float32 (they are the 26.2M "higher precision" parameters Prism keeps).

The vision tower (stock Qwen3.8 ViT, F16 in the pack) is quantized to native
MLX affine 6-bit / group 128 with plain round-to-nearest; ``blocks.N.mlp.linear_fc2``
(input 4304, not divisible by any MLX group size) stays float16, exactly as in
the July build.

Norm convention: the pack stores final gammas (mean ~1). vMLX's VL load path
runs mlx_vlm's ``qwen3_5.Model.sanitize``, which adds +1.0 to the five text
RMSNorm suffixes unconditionally, so this bundle stores them zero-centered
(``gamma - 1``) like every JANG qwen3_5 VL bundle. ``linear_attn.norm`` and the
vision LayerNorms are never shifted.

    python -m jang_tools.convert_bonsai2_jang_affine <pack_dir> <out_dir> \
        [--video-preprocessor <video_preprocessor_config.json>] [--no-stamp]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jang_tools.output_guard import check_output_directory
import numpy as np
from safetensors import safe_open

from .affine import quantize_native_affine_numpy
from .convert_bonsai_jang_affine import (
    EOS_TO,
    _load_tokenizer_files,
    _patch_eos_mapping,
    _patch_model_config_tokens,
)
from .format.writer import write_jang_v2_model
from .ternary_packed import STORAGE_NAME as PACKED_STORAGE, pack_trits_numpy

PROFILE = "JANG_AFFINE_TERNARY_2BIT"
PROFILE_PACKED = "JANG_AFFINE_TERNARY_PACKED"
STORAGE_MODES = ("affine2", "ternary_packed")
TEXT_BITS = 2
TEXT_GROUP_SIZE = 128
VISION_BITS = 6
VISION_GROUP_SIZE = 128
HADAMARD_BLOCK = 1024
HADAMARD_TRANSFORM = "normalized-sylvester-walsh-hadamard"
LM_PREFIX = "language_model."
EMBED_MODULE = "language_model.model.embed_tokens"

# Text RMSNorms that mlx_vlm's qwen3_5 sanitize shifts by +1 unconditionally.
SHIFT_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)

VISION_LINEAR_MARKERS = (
    ".attn.qkv.weight",
    ".attn.proj.weight",
    ".mlp.linear_fc1.weight",
    ".mlp.linear_fc2.weight",
    ".merger.linear_fc1.weight",
    ".merger.linear_fc2.weight",
)


@dataclass(frozen=True)
class HadamardContract:
    block_size: int
    transform: str
    axis: str
    sign_mode: str
    forward_weights: tuple[str, ...]
    inverse_weights: tuple[str, ...]
    signs_by_width: dict[int, np.ndarray]
    gdn_v_grouped: bool


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_shift_norm(key: str) -> bool:
    """True for the text RMSNorms that must be stored zero-centered."""
    if not key.startswith(LM_PREFIX):
        return False
    if key.endswith(".linear_attn.norm.weight"):
        return False
    return key.endswith(SHIFT_NORM_SUFFIXES)


def vision_policy(name: str, shape: tuple[int, ...], bits: int = VISION_BITS) -> tuple[str, int, int]:
    """Return (method, bits, group_size) for a vision_tower tensor (bits 16 = float16 passthrough)."""
    if bits >= 16:
        return "passthrough", 16, 0
    if (
        name.startswith("vision_tower.")
        and name.endswith(".weight")
        and len(shape) == 2
        and any(name.endswith(marker) for marker in VISION_LINEAR_MARKERS)
    ):
        in_dim = int(shape[-1])
        for group_size in (VISION_GROUP_SIZE, 64, 32):
            if in_dim % group_size == 0 and (in_dim * bits) % 32 == 0:
                return "mlx_affine", bits, group_size
        return "passthrough", 16, 0
    return "passthrough", 16, 0


def load_hadamard_contract(pack: Path) -> HadamardContract:
    raw = json.loads((pack / "hadamard.json").read_text(encoding="utf-8"))
    if raw.get("prism.hadamard.version") != 1:
        raise ValueError("hadamard.json is not the Prism v1 contract")
    block = int(raw["prism.hadamard.block_size"])
    if block != HADAMARD_BLOCK:
        raise ValueError(f"unexpected Hadamard block size {block}")
    if raw.get("prism.hadamard.transform") != HADAMARD_TRANSFORM:
        raise ValueError(f"unexpected transform {raw.get('prism.hadamard.transform')!r}")
    if raw.get("prism.hadamard.axis") != "input-last-dimension":
        raise ValueError("unexpected Hadamard axis")
    if raw.get("prism.hadamard.sign_mode") != "explicit":
        raise ValueError("Bonsai 2 requires explicit sign vectors")
    widths = [int(w) for w in raw["prism.hadamard.sign_widths"]]
    values = np.asarray(raw["prism.hadamard.sign_values"], dtype=np.float32)
    if values.shape[0] != sum(widths):
        raise ValueError("sign_values length does not match sign_widths")
    if not np.all(np.isin(values, (-1.0, 1.0))):
        raise ValueError("sign_values must be +-1")
    signs_by_width: dict[int, np.ndarray] = {}
    offset = 0
    for width in widths:
        signs_by_width[width] = values[offset : offset + width].copy()
        offset += width
    forward = tuple(str(n) for n in raw["prism.hadamard.weight_names"])
    inverse = tuple(str(n) for n in raw.get("prism.hadamard.inverse_weight_names", []))
    if set(forward) & set(inverse):
        raise ValueError("forward and inverse Hadamard manifests overlap")
    if inverse != (f"{EMBED_MODULE}.weight",):
        raise ValueError(f"unexpected inverse manifest {inverse}")
    return HadamardContract(
        block_size=block,
        transform=HADAMARD_TRANSFORM,
        axis="input-last-dimension",
        sign_mode="explicit",
        forward_weights=forward,
        inverse_weights=inverse,
        signs_by_width=signs_by_width,
        gdn_v_grouped=bool(raw.get("prism.hadamard.gdn_v_grouped", False)),
    )


# Prism's v2 MTP sidecar (GGUF stems) -> the native Qwen3.8 MTP block our runtimes build
# (vMLX patches/mlx_vlm_mtp/qwen35_vl.py MTPModule; same map as Prism runtime/mtp_artifact.py HEAD_MODULES).
MTP_HEAD_MAP = {
    "nextn.eh_proj": "mtp.fc",
    "nextn.enorm": "mtp.pre_fc_norm_embedding",
    "nextn.hnorm": "mtp.pre_fc_norm_hidden",
    "nextn.shared_head_norm": "mtp.norm",
    "attn_norm": "mtp.layers.0.input_layernorm",
    "post_attention_norm": "mtp.layers.0.post_attention_layernorm",
    "attn_q": "mtp.layers.0.self_attn.q_proj",
    "attn_k": "mtp.layers.0.self_attn.k_proj",
    "attn_v": "mtp.layers.0.self_attn.v_proj",
    "attn_output": "mtp.layers.0.self_attn.o_proj",
    "attn_q_norm": "mtp.layers.0.self_attn.q_norm",
    "attn_k_norm": "mtp.layers.0.self_attn.k_norm",
    "ffn_gate": "mtp.layers.0.mlp.gate_proj",
    "ffn_up": "mtp.layers.0.mlp.up_proj",
    "ffn_down": "mtp.layers.0.mlp.down_proj",
}
MTP_BITS = 4
MTP_GROUP_SIZE = 32


def add_mtp_head(head_path: Path, pack: Path, text_cfg: dict[str, Any], tensors: dict[str, np.ndarray],
                 manifest: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Copy Prism's MTP v2 head losslessly as the native ``mtp.*`` block.

    Linears stay MLX affine 4-bit/g32 byte for byte. The 7 norms are final gammas in the sidecar and are stored
    zero-centered (gamma - 1) like every other text norm of this bundle, because the qwen3_5 VL sanitize shifts
    ``mtp.*`` norms together with the text norms. The head is not Hadamard-rotated; it shares the target's
    embedding and lm_head, whose transforms the runtime already applies inside those modules.
    """
    digest = _sha256(head_path)
    side_manifest = pack / "mtp" / "head-manifest.json"
    if side_manifest.is_file():
        want = json.loads(side_manifest.read_text(encoding="utf-8")).get("sha256")
        if want != digest:
            raise ValueError(f"MTP head sha256 {digest} != head-manifest {want}")
    hidden = int(text_cfg["hidden_size"])
    inter = int(text_cfg["intermediate_size"])
    heads = int(text_cfg["num_attention_heads"])
    kv = int(text_cfg["num_key_value_heads"])
    hd = int(text_cfg["head_dim"])
    q_rows = heads * hd * (2 if text_cfg.get("attn_output_gate") else 1)
    linear_shapes = {  # (rows, input)
        "nextn.eh_proj": (hidden, 2 * hidden), "attn_q": (q_rows, hidden), "attn_k": (kv * hd, hidden),
        "attn_v": (kv * hd, hidden), "attn_output": (hidden, heads * hd), "ffn_gate": (inter, hidden),
        "ffn_up": (inter, hidden), "ffn_down": (hidden, inter),
    }
    norm_shapes = {"nextn.enorm": hidden, "nextn.hnorm": hidden, "nextn.shared_head_norm": hidden,
                   "attn_norm": hidden, "post_attention_norm": hidden, "attn_q_norm": hd, "attn_k_norm": hd}
    stored = 0
    params = 0
    with safe_open(str(head_path), framework="numpy") as head:
        meta = head.metadata() or {}
        if (meta.get("bits"), meta.get("group_size"), meta.get("format")) != (str(MTP_BITS), str(MTP_GROUP_SIZE), "mlx"):
            raise ValueError(f"unexpected MTP head metadata {meta}")
        expected = {f"{s}.{x}" for s in linear_shapes for x in ("weight", "scales", "biases")}
        expected |= {f"{s}.weight" for s in norm_shapes}
        if set(head.keys()) != expected:
            raise ValueError(f"MTP head tensors differ: extra={sorted(set(head.keys()) - expected)[:5]} "
                             f"missing={sorted(expected - set(head.keys()))[:5]}")
        for src, (rows, width) in linear_shapes.items():
            dst = MTP_HEAD_MAP[src]
            w = head.get_tensor(f"{src}.weight")
            s = head.get_tensor(f"{src}.scales")
            b = head.get_tensor(f"{src}.biases")
            if w.dtype != np.uint32 or w.shape != (rows, width * MTP_BITS // 32):
                raise ValueError(f"{src}.weight {w.dtype} {w.shape} != uint32 {(rows, width * MTP_BITS // 32)}")
            for name, a in (("scales", s), ("biases", b)):
                if a.dtype != np.float16 or a.shape != (rows, width // MTP_GROUP_SIZE) or not np.isfinite(a).all():
                    raise ValueError(f"{src}.{name} invalid: {a.dtype} {a.shape}")
            tensors[f"{dst}.weight"] = w
            tensors[f"{dst}.scales"] = s
            tensors[f"{dst}.biases"] = b
            stored += w.nbytes + s.nbytes + b.nbytes
            params += rows * width
            manifest[dst] = {"bits": MTP_BITS, "storage_bits": MTP_BITS, "group_size": MTP_GROUP_SIZE, "mode": "affine",
                             "source_tensor": f"mtp/mtp-v2-head.safetensors:{src}.weight", "lossless_repack": True,
                             "component": "mtp_v2_head"}
        for src, width in norm_shapes.items():
            a = head.get_tensor(f"{src}.weight")
            if a.dtype != np.float32 or a.shape != (width,) or not np.isfinite(a).all():
                raise ValueError(f"{src}.weight invalid: {a.dtype} {a.shape}")
            tensors[f"{MTP_HEAD_MAP[src]}.weight"] = (a - np.float32(1.0)).astype(np.float32)
            stored += a.nbytes
            params += width
    return {"source": "mtp/mtp-v2-head.safetensors", "sha256": digest, "tensor_count": 31,
            "linear_modules": len(linear_shapes), "norms_zero_centered": len(norm_shapes), "bits": MTP_BITS,
            "group_size": MTP_GROUP_SIZE, "stored_bytes": stored, "parameters": params}


def validate_pack(pack: Path) -> tuple[dict[str, Any], HadamardContract]:
    config = json.loads((pack / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "prism_hadamard_qwen35":
        raise ValueError(f"expected prism_hadamard_qwen35, got {config.get('model_type')!r}")
    if config.get("schema_version") != 2:
        raise ValueError("expected Prism pack schema_version 2")
    if config.get("base_model_type") != "qwen3_5":
        raise ValueError("expected base_model_type qwen3_5")
    if config.get("tensor_namespace") != "mlx-vlm-qwen3_5":
        raise ValueError("expected the mlx-vlm-qwen3_5 tensor namespace")
    if config.get("gdn_activation_layout") != "grouped":
        raise ValueError("expected grouped GDN activation layout")
    components = config.get("components") or {}
    if not (components.get("text") and components.get("vision")):
        raise ValueError("pack must carry text and vision")
    if components.get("mtp"):
        raise ValueError("MTP packs are not handled by this converter")
    quant = config.get("quantization") or {}
    if (quant.get("bits"), quant.get("group_size"), quant.get("mode")) != (2, 128, "affine"):
        raise ValueError(f"unexpected pack quantization {quant}")
    text = config.get("text_config") or {}
    if text.get("model_type") != "qwen3_5_text" or int(text.get("num_hidden_layers", 0)) != 64:
        raise ValueError("expected the 64-layer qwen3_5_text backbone")
    if text.get("tie_word_embeddings") is not False:
        raise ValueError("Bonsai 2 must keep its untied lm_head")
    if not (pack / "model.safetensors").is_file():
        raise FileNotFoundError(pack / "model.safetensors")
    contract = load_hadamard_contract(pack)
    modules = config.get("modules") or []
    packed_paths = {LM_PREFIX + m["path"] for m in modules}
    manifest_paths = {n[: -len(".weight")] for n in contract.forward_weights + contract.inverse_weights}
    if packed_paths != manifest_paths:
        raise ValueError(
            "config.modules and hadamard.json disagree: "
            f"only_in_modules={sorted(packed_paths - manifest_paths)[:5]} "
            f"only_in_hadamard={sorted(manifest_paths - packed_paths)[:5]}"
        )
    for m in modules:
        if int(m.get("block", 0)) != contract.block_size:
            raise ValueError(f"module {m['path']} block {m.get('block')} != {contract.block_size}")
        if m.get("dtype") != "float16":
            raise ValueError(f"module {m['path']} dtype {m.get('dtype')} unsupported")
        if bool(m.get("embedding")) != (LM_PREFIX + m["path"] == EMBED_MODULE):
            raise ValueError(f"embedding flag mismatch on {m['path']}")
    return config, contract


def _unpack_2bit(words: np.ndarray) -> np.ndarray:
    lanes = [((words >> np.uint32(2 * lane)) & np.uint32(3)).astype(np.uint8) for lane in range(16)]
    return np.stack(lanes, axis=-1).reshape(words.shape[0], -1)


def validate_ternary_module(
    path: str,
    weight: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    signs: np.ndarray,
    contract: HadamardContract,
) -> dict[str, Any]:
    """Prove one packed module is exact ternary affine with a valid sign vector."""
    if weight.dtype != np.uint32 or weight.ndim != 2:
        raise ValueError(f"{path}: weight must be 2-D uint32, got {weight.dtype} {weight.shape}")
    rows, words = weight.shape
    width = words * 16
    if width % TEXT_GROUP_SIZE:
        raise ValueError(f"{path}: width {width} not divisible by {TEXT_GROUP_SIZE}")
    groups = width // TEXT_GROUP_SIZE
    if scales.shape != (rows, groups) or biases.shape != (rows, groups):
        raise ValueError(f"{path}: sidecar shapes {scales.shape}/{biases.shape} != {(rows, groups)}")
    if scales.dtype != np.float16 or biases.dtype != np.float16:
        raise ValueError(f"{path}: sidecars must be float16")
    if not np.isfinite(scales.astype(np.float32)).all():
        raise ValueError(f"{path}: non-finite scales")
    if not np.array_equal(biases.view(np.uint16), (-scales).view(np.uint16)):
        raise ValueError(f"{path}: biases are not exactly -scales")
    codes = _unpack_2bit(weight)
    hist = np.bincount(codes.reshape(-1), minlength=4)
    if hist[3] != 0:
        raise ValueError(f"{path}: {int(hist[3])} codes use the unused value 3")
    if signs.shape != (width,):
        raise ValueError(f"{path}: signs shape {signs.shape} != {(width,)}")
    expected = contract.signs_by_width.get(width)
    if expected is None or not np.array_equal(signs.astype(np.float32), expected):
        raise ValueError(f"{path}: signs do not match the hadamard.json vector for width {width}")
    return {
        "rows": int(rows),
        "input_dim": int(width),
        "code_histogram": [int(v) for v in hist[:3]],
        "scale_min": float(scales.astype(np.float32).min()),
        "scale_max": float(scales.astype(np.float32).max()),
    }


def convert_bonsai2_jang_affine(
    pack_dir: str | Path,
    output_dir: str | Path,
    *,
    video_preprocessor: str | Path | None = None,
    source_repo: str = "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
    mtp_head: str | Path | None = None,
    vision_bits: int = VISION_BITS,
    stamp: bool = True,
    storage: str = "affine2",
) -> dict[str, Any]:
    if storage not in STORAGE_MODES:
        raise ValueError(f"storage must be one of {STORAGE_MODES}, got {storage!r}")
    packed_mode = storage == "ternary_packed"
    profile = PROFILE_PACKED if packed_mode else PROFILE
    pack = Path(pack_dir)
    out = Path(output_dir)
    config, contract = validate_pack(pack)
    check_output_directory(pack, out)
    out.mkdir(parents=True, exist_ok=True)
    for pattern in (
        "model-*-of-*.safetensors",
        "model.safetensors.index.json",
        "jang_config.json",
        "jang_affine_report.json",
    ):
        for stale in out.glob(pattern):
            stale.unlink()

    forward_modules = sorted(n[: -len(".weight")] for n in contract.forward_weights)
    inverse_modules = [n[: -len(".weight")] for n in contract.inverse_weights]
    packed_modules = set(forward_modules) | set(inverse_modules)

    tensors: dict[str, np.ndarray] = {}
    manifest: dict[str, dict[str, Any]] = {}
    ternary_stats: dict[str, dict[str, Any]] = {}
    vision_rel_l1: dict[str, float] = {}
    shifted_norms: list[str] = []
    passthrough: dict[str, int] = {}
    counts = {"ternary_modules": 0, "vision_affine": 0, "passthrough": 0}
    bytes_by_class = {"text_packed": 0, "text_signs": 0, "text_float32": 0, "vision_packed": 0, "vision_float16": 0}

    with safe_open(str(pack / "model.safetensors"), framework="numpy") as handle:
        keys = sorted(handle.keys())
        key_set = set(keys)
        for module in sorted(packed_modules):
            for suffix in ("weight", "scales", "biases", "signs"):
                if f"{module}.{suffix}" not in key_set:
                    raise ValueError(f"pack is missing {module}.{suffix}")
        consumed: set[str] = set()
        for module in sorted(packed_modules):
            weight = handle.get_tensor(f"{module}.weight")
            scales = handle.get_tensor(f"{module}.scales")
            biases = handle.get_tensor(f"{module}.biases")
            signs = handle.get_tensor(f"{module}.signs").astype(np.float32)
            ternary_stats[module] = validate_ternary_module(module, weight, scales, biases, signs, contract)
            if packed_mode:
                trits = pack_trits_numpy(_unpack_2bit(weight))
                tensors[f"{module}.weight"] = trits
                tensors[f"{module}.scales"] = scales
                stored_bytes = trits.nbytes + scales.nbytes
            else:
                tensors[f"{module}.weight"] = weight
                tensors[f"{module}.scales"] = scales
                tensors[f"{module}.biases"] = biases
                stored_bytes = weight.nbytes + scales.nbytes + biases.nbytes
            tensors[f"{module}.signs"] = signs
            manifest[module] = {
                "bits": TEXT_BITS,
                **({"storage": PACKED_STORAGE, "runtime_bits": TEXT_BITS,
                    "storage_layout": "uint8 [rows, groups*26]: 5 base-3 trits per byte, 125+3 per 128-group; float16 scale; bias materialized as -scale at load"}
                   if packed_mode else {"storage_bits": TEXT_BITS}),
                "group_size": TEXT_GROUP_SIZE,
                "mode": "affine",
                "source_tensor": f"{module}.weight",
                "discrete_levels": "ternary",
                "discrete_levels_exact": True,
                "lossless_repack": True,
                "sidecar_dtype": "float16",
                "hadamard": {
                    "block_size": contract.block_size,
                    "direction": "inverse" if module in inverse_modules else "forward",
                    "signs_tensor": f"{module}.signs",
                },
            }
            counts["ternary_modules"] += 1
            bytes_by_class["text_packed"] += stored_bytes
            bytes_by_class["text_signs"] += signs.nbytes
            consumed.update(f"{module}.{s}" for s in ("weight", "scales", "biases", "signs"))
            if counts["ternary_modules"] % 50 == 0:
                print(f"  ternary modules validated: {counts['ternary_modules']}/{len(packed_modules)}", flush=True)
                gc.collect()

        for name in keys:
            if name in consumed:
                continue
            value = handle.get_tensor(name)
            if name.startswith(LM_PREFIX):
                if value.dtype != np.float32:
                    raise ValueError(f"{name}: expected float32 language passthrough, got {value.dtype}")
                if is_shift_norm(name):
                    value = (value.astype(np.float32) - np.float32(1.0)).astype(np.float32)
                    shifted_norms.append(name)
                tensors[name] = value
                passthrough[name] = int(value.size)
                counts["passthrough"] += 1
                bytes_by_class["text_float32"] += value.nbytes
                continue
            if not name.startswith("vision_tower."):
                raise ValueError(f"unexpected tensor namespace: {name}")
            method, bits, group_size = vision_policy(name, tuple(value.shape), vision_bits)
            if method == "mlx_affine":
                base = name[: -len(".weight")]
                packed, q_scales, q_biases, rel_l1 = quantize_native_affine_numpy(
                    value, bits=bits, group_size=group_size, chunk_rows=256
                )
                tensors[f"{base}.weight"] = packed
                tensors[f"{base}.scales"] = q_scales
                tensors[f"{base}.biases"] = q_biases
                manifest[base] = {
                    "bits": bits,
                    "storage_bits": bits,
                    "group_size": group_size,
                    "mode": "affine",
                    "source_tensor": name,
                    "method": "native-affine-rtn",
                    "lossless_source_reconstruction": False,
                    "source_rel_l1": rel_l1,
                }
                vision_rel_l1[base] = rel_l1
                counts["vision_affine"] += 1
                bytes_by_class["vision_packed"] += packed.nbytes + q_scales.nbytes + q_biases.nbytes
            else:
                if value.dtype != np.float16:
                    value = value.astype(np.float16)
                tensors[name] = value
                passthrough[name] = int(value.size)
                counts["passthrough"] += 1
                bytes_by_class["vision_float16"] += value.nbytes

    expected_shift = 64 * 2 + 16 * 2 + 1
    if len(shifted_norms) != expected_shift:
        raise RuntimeError(f"shifted {len(shifted_norms)} text norms, expected {expected_shift}")

    mtp_report: dict[str, Any] | None = None
    if mtp_head is not None:
        mtp_report = add_mtp_head(Path(mtp_head), pack, config.get("text_config") or {}, tensors, manifest)
        print(f"  MTP v2 head added: {mtp_report['tensor_count']} tensors, {mtp_report['stored_bytes'] / 1e6:.1f} MB", flush=True)

    model_config = _patch_model_config_tokens(config)
    for key in (
        "schema_version",
        "modules",
        "requires_runtime",
        "hadamard_config",
        "tensor_namespace",
        "gdn_activation_layout",
        "components",
        "base_model_type",
    ):
        model_config.pop(key, None)
    model_config["model_type"] = "qwen3_5"
    if mtp_report is not None:
        model_config.setdefault("text_config", {})["mtp_num_hidden_layers"] = 1
        model_config["text_config"]["mtp_use_dedicated_embeddings"] = False
    model_config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    model_config["hadamard"] = {
        "contract": "prism.hadamard.v1",
        "sidecar": "hadamard.json",
        "block_size": contract.block_size,
        "transform": contract.transform,
        "axis": contract.axis,
        "sign_mode": contract.sign_mode,
        "signs_dtype": "float32",
        "signs_tensor_suffix": "signs",
        "compute_dtype": "float32",
        "forward_modules": forward_modules,
        "inverse_modules": inverse_modules,
        "gdn_v_grouped": contract.gdn_v_grouped,
        "note": (
            "Language-model matrices are stored in a blockwise Hadamard-rotated "
            "basis. A loader MUST apply x -> H(signs*x) before every forward "
            "module matmul and y -> signs*H(y) after the embedding lookup, or "
            "refuse to load. Plain affine loaders return wrong output silently."
        ),
    }

    total_params = sum(int(t["rows"]) * int(t["input_dim"]) for t in ternary_stats.values())
    total_params += sum(passthrough.values())
    vision_q_params = sum(
        int(tensors[f"{b}.scales"].shape[0]) * int(tensors[f"{b}.scales"].shape[1]) * int(spec["group_size"])
        for b, spec in manifest.items()
        if b.startswith("vision_tower.")
    )
    total_params += vision_q_params
    total_bytes = sum(bytes_by_class.values())

    jang_config: dict[str, Any] = {
        "format": "jang",
        "format_version": "2.0",
        "weight_format": "affine",
        "profile": profile,
        "quantization": {
            "method": "jang-affine-discrete-ternary-lossless-repack" + ("+ternary-packed-26b-storage" if packed_mode else ""),
            "profile": profile,
            "bits": TEXT_BITS,
            "block_size": TEXT_GROUP_SIZE,
            "group_size": TEXT_GROUP_SIZE,
            "mode": "affine",
            "quantization_scheme": "asymmetric",
            "quantization_backend": "prism-ternary-qat+mlx-native-affine",
            "bit_widths_used": sorted({TEXT_BITS} | ({vision_bits} if vision_bits < 16 else set())
                                      | ({MTP_BITS} if mtp_report is not None else set())),
            "effective_bits_per_parameter": round(total_bytes * 8 / max(total_params, 1), 4),
            "tensor_quantization_manifest_schema": 2,
            "tensor_quantization_manifest_count": len(manifest),
            "tensor_quantization_manifest": manifest,
            "passthrough_tensor_count": counts["passthrough"],
            "passthrough_parameter_count": int(sum(passthrough.values())),
            "calibration": {
                "awq": "not applicable: language weights are exact QAT ternary from Prism; no full-precision source exists",
                "imatrix": "not applicable: same reason; F16 GGUF is the identical dequantized ternary",
                "gptq": "not applicable",
                "vision_tower": ("Prism's float16 tower kept byte for byte (no quantization)" if vision_bits >= 16
                                 else f"plain round-to-nearest native affine {vision_bits}-bit/g{VISION_GROUP_SIZE} (no calibration)"),
                "mtp_head": ("Prism MTP v2 head copied losslessly (MLX affine 4-bit/g32)" if mtp_report is not None else "none"),
            },
            "ternary_packed_runtime_expansion": (
                {
                    "storage": PACKED_STORAGE,
                    "runtime_bits": TEXT_BITS,
                    "group_size": TEXT_GROUP_SIZE,
                    "lossless": True,
                    "scales_unchanged": True,
                    "biases": "materialized as -scales at load",
                    "disk_bits_per_weight_incl_scale": 1.75,
                }
                if packed_mode
                else None
            ),
            "language_model": {
                "modules": counts["ternary_modules"],
                "storage": ("uint8 base-3 trits (26 B per 128) + float16 scale=s; float32 signs; bias=-s materialized at load"
                            if packed_mode else "uint32 2-bit codes {0,1,2}; float16 scale=s, bias=-s; float32 signs"),
                "lossless_repack_of": source_repo,
            },
            "vision_tower": (
                {"modules": 0, "bits": 16, "dtype": "float16",
                 "float16_passthrough": "entire tower, byte-identical to the Prism pack"}
                if vision_bits >= 16 else {
                    "modules": counts["vision_affine"],
                    "bits": vision_bits,
                    "group_size": VISION_GROUP_SIZE,
                    "float16_passthrough": "blocks.N.mlp.linear_fc2 (in=4304), pos_embed, patch_embed, norms, biases",
                }),
            "mtp_head": mtp_report,
        },
        "hadamard": dict(model_config["hadamard"]),
        "source_model": {
            "name": pack.name,
            "repo": source_repo,
            "model_type": config.get("model_type"),
            "base_model": "Qwen/Qwen3.8-27B",
            "config_sha256": _sha256(pack / "config.json"),
            "hadamard_sha256": _sha256(pack / "hadamard.json"),
            "model_safetensors_sha256": _sha256(pack / "model.safetensors"),
            "dtype": "mlx-affine-2bit-ternary+float16-vision",
        },
        "architecture": {
            "type": "qwen3_5",
            "text_model_type": "qwen3_5_text",
            "base_model": "Qwen3.8-27B",
            "has_vision": True,
            "has_ssm": True,
            "has_moe": False,
            "num_hidden_layers": 64,
            "attn_output_gate": bool((config.get("text_config") or {}).get("attn_output_gate")),
        },
        "layout": {
            "key_layout": "mlx-vlm-qwen3_5",
            "language_norms": "zero-centered-runtime-plus-one",
            "shifted_norm_count": len(shifted_norms),
            "linear_attn_conv1d": "mlx-layout-(channels,kernel,1)",
            "linear_attn_state_projections": "float32 in_proj_a/in_proj_b (Prism keeps them unquantized)",
            "gdn_activation_layout": "grouped",
            "vision_patch_embed": "mlx-channel-last",
        },
        "runtime": {
            "target": "vmlx-python",
            "requires_hadamard_activation_transform": True,
            "requires_jang_affine1_expansion": False,
            "requires_jang_ternary_packed_expansion": packed_mode,
            "bundle_has_mtp": mtp_report is not None,
        },
        "size_report": {
            "bytes_by_class": bytes_by_class,
            "total_weight_bytes": total_bytes,
            "total_weight_gib": round(total_bytes / 1024**3, 3),
        },
    }
    try:
        from .capabilities import build_capabilities

        capabilities = build_capabilities(jang_config, model_config, model_path=None)
        if capabilities is not None:
            jang_config["capabilities"] = capabilities
    except Exception as exc:  # capabilities are re-stamped below
        print(f"  build_capabilities skipped: {exc}")

    tokenizer_files = _load_tokenizer_files(pack)
    write_jang_v2_model(
        output_dir=out,
        tensors=tensors,
        model_config=model_config,
        jang_config=jang_config,
        tokenizer_files=tokenizer_files,
        max_shard_bytes=2 * 1024**3,
    )
    del tensors
    gc.collect()
    if mtp_report is not None:
        cfg_path = out / "config.json"
        cfg_out = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = cfg_out.setdefault("quantization", {})
        for module_path in manifest:
            if module_path.startswith("mtp."):
                qcfg["language_model." + module_path] = dict(qcfg[module_path])
        cfg_path.write_text(json.dumps(cfg_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    copied: list[str] = []
    for filename in (
        "hadamard.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "LICENSE",
        "NOTICE.txt",
    ):
        source = pack / filename
        if source.is_file():
            shutil.copy2(source, out / filename)
            copied.append(filename)
    gen = json.loads((pack / "generation_config.json").read_text(encoding="utf-8"))
    gen["eos_token_id"] = _patch_eos_mapping(gen.get("eos_token_id", EOS_TO))
    gen["bos_token_id"] = 248044
    gen["pad_token_id"] = 248044
    gen.pop("padding_token_id", None)
    (out / "generation_config.json").write_text(json.dumps(gen, indent=2) + "\n", encoding="utf-8")
    copied.append("generation_config.json")
    if video_preprocessor is not None:
        shutil.copy2(Path(video_preprocessor), out / "video_preprocessor_config.json")
        copied.append("video_preprocessor_config.json")

    stamp_result: Any = None
    if stamp:
        from .stamp_qwen38_27b import stamp as stamp_qwen38

        stamp_result = stamp_qwen38(out)

    verification = verify_bundle(out, manifest=manifest, forward=forward_modules, inverse=inverse_modules, packed_mode=packed_mode)
    final = json.loads((out / "jang_config.json").read_text(encoding="utf-8"))
    final.setdefault("runtime", {})["total_weight_bytes"] = verification["indexed_shard_bytes"]
    final["runtime"]["total_weight_gib"] = verification["indexed_shard_gib"]
    if mtp_report is None:
        # The Qwen3.8 stamper words mtp_status as if a head were present; this
        # bundle has no MTP tensors, so say so plainly.
        final["runtime"]["mtp_status"] = "no MTP tensors in bundle; native speculative decode unavailable"
        final["runtime"]["mtp_num_speculative_tokens"] = 0
    else:
        # Adaptive governs draft depth. Nothing unmeasured is stamped: drop the stamper's
        # best_depth sidecar and its recommended_num_drafts / upstream draft counts.
        (out / "vmlx_mtp_tuning.json").unlink(missing_ok=True)
        final["runtime"].pop("mtp_num_speculative_tokens", None)
        final["runtime"]["mtp_status"] = ("Prism MTP v2 head (4-bit/g32, shared embedding + lm_head) for native "
                                          "speculative decode; Adaptive governs draft depth.")
        mtp_block = final.get("mtp") or {}
        for k in ("recommended_num_drafts", "trained_multi_step", "upstream_num_speculative_tokens", "notation"):
            mtp_block.pop(k, None)
        mtp_block.update({"num_layers": 1, "artifact_available": True, "tensor_count": 31,
                          "upstream_method": "prism-ml MTP v2 head (llama.cpp nextn stems)",
                          "source_sha256": mtp_report["sha256"], "bits": MTP_BITS, "group_size": MTP_GROUP_SIZE,
                          "dedicated_embeddings": False,
                          "norms": "zero-centered on disk (runtime +1), like the text norms"})
        final["mtp"] = mtp_block
    (out / "jang_config.json").write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = {
        "status": "converted_not_runtime_verified",
        "profile": profile,
        "storage": storage,
        "source": str(pack),
        "output": str(out),
        "counts": counts,
        "bytes_by_class": bytes_by_class,
        "shifted_norms": len(shifted_norms),
        "text_ternary": {
            "modules": len(ternary_stats),
            "all_codes_in_0_1_2": True,
            "biases_equal_minus_scales": True,
            "signs_match_hadamard_json": True,
            "scale_min": min(t["scale_min"] for t in ternary_stats.values()),
            "scale_max": max(t["scale_max"] for t in ternary_stats.values()),
        },
        "vision_rel_l1": {
            "tensor_count": len(vision_rel_l1),
            "mean": round(float(np.mean(list(vision_rel_l1.values()))), 8) if vision_rel_l1 else None,
            "max": round(float(max(vision_rel_l1.values())), 8) if vision_rel_l1 else None,
        },
        "copied_auxiliary_files": copied,
        "stamp": stamp_result,
        "verification": verification,
    }
    (out / "jang_affine_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def verify_bundle(
    out: Path,
    *,
    manifest: dict[str, dict[str, Any]],
    forward: list[str],
    inverse: list[str],
    packed_mode: bool = False,
) -> dict[str, Any]:
    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    missing = []
    for module_path, spec in manifest.items():
        packed = spec.get("storage") == PACKED_STORAGE
        for suffix in ("weight", "scales", "biases"):
            key = f"{module_path}.{suffix}"
            if packed and suffix == "biases":
                if key in weight_map:
                    raise RuntimeError(f"packed module {module_path} must not store biases")
                continue
            if key not in weight_map:
                missing.append(key)
    for module_path in forward + inverse:
        if f"{module_path}.signs" not in weight_map:
            missing.append(f"{module_path}.signs")
    if missing:
        raise RuntimeError(f"output is missing tensors: {missing[:10]}")
    if any(".tq_" in name for name in weight_map):
        raise RuntimeError("JANG-affine output unexpectedly contains TurboQuant tensors")
    if (out / "jangtq_runtime.safetensors").exists():
        raise RuntimeError("JANG-affine output unexpectedly contains a JANGTQ sidecar")
    if "lm_head.weight" in weight_map or "language_model.lm_head.weight" not in weight_map:
        raise RuntimeError("lm_head must live under language_model.")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_5":
        raise RuntimeError("config.model_type must be qwen3_5")
    if config.get("eos_token_id") != EOS_TO or (config.get("text_config") or {}).get("eos_token_id") != EOS_TO:
        raise RuntimeError(f"eos_token_id is not {EOS_TO}")
    had = config.get("hadamard") or {}
    if len(had.get("forward_modules", [])) != len(forward) or had.get("inverse_modules") != inverse:
        raise RuntimeError("config.hadamard manifest mismatch")
    quant = config.get("quantization") or {}
    for module_path, spec in manifest.items():
        got = quant.get(module_path)
        if not isinstance(got, dict) or got.get("bits") != spec["bits"] or got.get("group_size") != spec["group_size"]:
            raise RuntimeError(f"config.quantization override missing/wrong for {module_path}: {got}")
    if not (out / "hadamard.json").is_file():
        raise RuntimeError("hadamard.json sidecar missing")
    shard_bytes = sum((out / f).stat().st_size for f in set(weight_map.values()))
    return {
        "status": "ok",
        "indexed_tensor_count": len(weight_map),
        "quantized_module_count": len(manifest),
        "hadamard_forward_modules": len(forward),
        "hadamard_inverse_modules": len(inverse),
        "indexed_shard_bytes": shard_bytes,
        "indexed_shard_gib": round(shard_bytes / 1024**3, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pack_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--video-preprocessor", default=None)
    parser.add_argument("--mtp-head", default=None,
                        help="Prism mtp/mtp-v2-head.safetensors to ship as the native mtp.* block")
    parser.add_argument("--vision-bits", type=int, default=VISION_BITS, choices=(6, 8, 16),
                        help="vision tower: affine bits, or 16 = keep Prism's float16 tower byte for byte")
    parser.add_argument("--source-repo", default="prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
                        help="Hub repo of the Prism MLX pack, recorded in jang_config")
    parser.add_argument("--no-stamp", action="store_true")
    parser.add_argument("--storage", choices=STORAGE_MODES, default="affine2",
                        help="affine2: MLX 2-bit slots + scale + bias (2.25 bpw); ternary_packed: 26 B trits + scale per 128 (1.75 bpw), expanded at load")
    args = parser.parse_args(argv)
    report = convert_bonsai2_jang_affine(
        args.pack_dir,
        args.output_dir,
        video_preprocessor=args.video_preprocessor,
        source_repo=args.source_repo,
        mtp_head=args.mtp_head,
        vision_bits=args.vision_bits,
        stamp=not args.no_stamp,
        storage=args.storage,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "stamp"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
