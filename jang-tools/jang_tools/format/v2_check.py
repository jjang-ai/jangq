"""Header-only checks for v2 bundles (``model.safetensors.index.json`` + ``model-*.safetensors``).

Reads the index and each shard's safetensors header, never tensor data, so a bundle of several
hundred GB takes well under a second and needs neither MLX nor a GPU.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .aligned_safetensors import _check_payload_ranges
from .spec import JANG_CONFIG_FILENAME, JANG_INDEX_FILENAME, JANG_V2_INDEX_FILENAME
from .._json_utils import read_json_object
from ..ternary_packed import ternary_packed_modules

# A module stored under the key's suffix can't be decoded without the listed ones
_COMPANIONS = {
    ".scales": (".weight",),
    ".tq2_packed": (".tq2_scales",),
    ".jt_packed": (".jt_scale", ".jt_su"),
    ".mxfp4_packed": (".mxfp4_shifts", ".mxfp4_row_scale"),
}
_KIND = {".scales": "affine", ".tq2_packed": "JANGH", ".jt_packed": "JANGT", ".mxfp4_packed": "MXFP4"}
_MAX_LISTED = 5


def is_v2_bundle(path: str | Path) -> bool:
    """True unless ``path`` holds v1 files (``model.jang.index.json`` / ``*.jang.safetensors``)."""
    path = Path(path)
    if (path / JANG_INDEX_FILENAME).exists() or any(path.glob("*.jang.safetensors")):
        return False
    return (path / JANG_V2_INDEX_FILENAME).exists() or any(path.glob("model*.safetensors"))


def _missing_shards(names: list[str]) -> str | None:
    """Without an index, only numbered shards tell us how many to expect."""
    groups: dict[int, set[int]] = {}
    for name in names:
        match = re.fullmatch(r"model(?:\.safetensors)?-(\d+)-of-(\d+)\.safetensors", name)
        if match:
            part, total = map(int, match.groups())
            groups.setdefault(total, set()).add(part)
    # A complete set can stand next to a leftover shard of another conversion.
    if any(len(parts) >= total for total, parts in groups.items()):
        return None
    for total, parts in groups.items():
        if len(parts) < total:
            return f"Incomplete model: found {len(parts)} of {total} shards"
    return None


def _read_header(shard: Path) -> dict[str, Any]:
    size = shard.stat().st_size
    with shard.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if size < 8 or n > size - 8:
            raise ValueError("truncated: the header is incomplete")
        try:
            header = json.loads(f.read(n))
        except ValueError as exc:
            raise ValueError(f"unreadable header: {exc}") from exc
    header.pop("__metadata__", None)
    _check_payload_ranges(header, size - 8 - n)
    return header


def _listed(names: list[str]) -> str:
    more = len(names) - _MAX_LISTED
    return ", ".join(sorted(names)[:_MAX_LISTED]) + (f" and {more} more" if more > 0 else "")


def _check_classic_files(path: Path, jang: dict) -> None:
    """Only apply the MLX text tokenizer contract to the current classic writer."""
    fmt = jang.get("format")
    quant = jang.get("quantization") or {}
    if not isinstance(quant, dict):
        return
    if not fmt and quant.get("method") == "jang-importance":
        raise ValueError("Missing format in jang_config.json")
    if fmt not in ("jang", "jjqf", "mxq"):
        return
    version = jang.get("format_version", "1.0")
    if int(str(version).split(".")[0]) > 2:
        raise ValueError(f"Unsupported JANG format version: {version}")
    if (fmt != "jang"
            or quant.get("tensor_quantization_manifest_schema") != 1
            or not isinstance(jang.get("capabilities"), dict)
            or jang["capabilities"].get("modality") != "text"):
        return

    config = path / "tokenizer_config.json"
    tc = read_json_object(config, purpose="tokenizer config") if config.exists() else {}
    tokenizer = path / "tokenizer.json"
    # MLX parses tokenizer.json if present, even with a fallback vocabulary.
    data = read_json_object(tokenizer, purpose="tokenizer") if tokenizer.exists() else None
    # A model-specific tokenizer (including a byte tokenizer) can be
    # declared in config.json alone. An absent class is no such declaration.
    model_config = read_json_object(path / "config.json", purpose="model config")
    cls = tc.get("tokenizer_class") or model_config.get("tokenizer_class")
    if cls and cls not in ("PreTrainedTokenizerFast", "TokenizersBackend"):
        return
    if tc.get("auto_map") or tc.get("tokenizer_file") or any(
        file.is_file() for pattern in ("*.model", "tokenizer.model.*", "*.tiktoken",
                                       "tekken.json", "vocab.*", "*.spm")
        for file in path.glob(pattern)
    ):
        return
    if data is None:
        raise ValueError("Missing tokenizer.json and no alternative vocabulary found")
    if cls and not data.get("model"):
        raise ValueError("Missing tokenizer model in tokenizer.json")


def check_v2_bundle(path: str | Path) -> tuple[dict[str, Any], list[str]]:
    """Return ``(summary, problems)``; the bundle is complete when ``problems`` is empty."""
    path = Path(path)
    problems: list[str] = []
    jang = read_json_object(path / JANG_CONFIG_FILENAME, purpose="JANG config")
    config = read_json_object(path / "config.json", purpose="model config")
    quant = config.get("quantization") or {}

    # Loaders read every model*.safetensors, whether or not the index names it
    on_disk = {p.name for p in path.glob("model*.safetensors")}
    weight_map: dict[str, str] | None = None
    if (path / JANG_V2_INDEX_FILENAME).exists():
        index = read_json_object(path / JANG_V2_INDEX_FILENAME, purpose="shard index")
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"shard index at {path / JANG_V2_INDEX_FILENAME} has no 'weight_map'")
        named = set(weight_map.values())
        bad = [s for s in named if ".." in s or s.startswith("/")]
        if bad:
            raise ValueError(f"Invalid shard path in index: {_listed(bad)}")
        missing = [s for s in named if not (path / s).is_file()]
        if missing:
            problems.append(f"shards missing from disk: {_listed(missing)}")
        extra = list(on_disk - named)
        if extra:
            problems.append(f"shards on disk that the index doesn't name (left by an earlier run?): {_listed(extra)}")
        shards = sorted(named - set(missing))
    else:
        shards = sorted(on_disk)
        missing_shards = _missing_shards(shards)
        if missing_shards:
            problems.append(missing_shards)
        elif len(shards) > 1:
            problems.append(f"{len(shards)} shards but no {JANG_V2_INDEX_FILENAME}")

    where: dict[str, str] = {}
    layouts = {}
    data_bytes = 0
    unread: set[str] = set()
    for shard in shards:
        try:
            header = _read_header(path / shard)
        except ValueError as exc:
            problems.append(f"{shard}: {exc}")
            unread.add(shard)
            continue
        twice = [k for k in header if k in where]
        if twice:
            problems.append(f"{shard}: tensors already in another shard: {_listed(twice)}")
        where.update(dict.fromkeys(header, shard))
        for key, tensor in header.items():
            if key.endswith((".weight", ".scales", ".biases")):
                layouts[key] = tensor["dtype"], tensor["shape"]
        data_bytes += sum(t["data_offsets"][1] - t["data_offsets"][0] for t in header.values())

    if weight_map is not None:
        absent = [k for k, s in weight_map.items() if s in shards and s not in unread and where.get(k) != s]
        if absent:
            problems.append(f"tensors not in the shard the index gives: {_listed(absent)}")
        unlisted = [k for k in where if k not in weight_map]
        if unlisted:
            problems.append(f"tensors the index doesn't name: {_listed(unlisted)}")

    known = set(where) | set(weight_map or ())
    kinds: Counter[str] = Counter()
    lacking: list[str] = []
    for key in where:
        for suffix, needed in _COMPANIONS.items():
            if key.endswith(suffix):
                base = key[: -len(suffix)]
                kinds[_KIND[suffix]] += 1
                lacking += [base + s for s in needed if base + s not in known]
    # Both v2 writers describe affine modules in config.json. A matching
    # index alone cannot tell us that the stored groups fit the matrix.
    ternary = ternary_packed_modules(jang)
    for key, (dtype, shape) in layouts.items():
        if not key.endswith(".weight") or not isinstance(quant, dict):
            continue
        base = key[:-7]
        if base in ternary:
            continue
        scales, biases = base + ".scales", base + ".biases"
        spec = quant.get(base, quant)
        if not isinstance(spec, dict) or spec.get("mode", "affine") != "affine":
            continue
        if base not in quant:
            # The global defaults also cover models with float passthrough
            # weights and MX weights (byte scales without affine biases).
            if "bits" not in spec or "group_size" not in spec:
                continue
            if biases not in known and (scales not in layouts or layouts[scales][0] == "U8"):
                continue
        if dtype != "U32":
            problems.append(f"{key}: affine packed weight must be U32, found {dtype}")
            continue
        lacking.extend(k for k in (scales, biases) if k not in known)
        if scales not in layouts or biases not in layouts:
            continue
        groups = layouts[scales][1]
        bits = spec.get("storage_bits", spec.get("bits"))
        size = spec.get("group_size")
        fits = (bool(shape and groups) and shape[:-1] == groups[:-1] and groups == layouts[biases][1]
                and isinstance(bits, int) and isinstance(size, int) and bits > 0 and size > 0)
        if fits and base in quant:
            fits = shape[-1] * 32 == groups[-1] * size * bits
        elif fits:
            # The loader works out the bits of a layer without its own entry
            # from the shapes. Packs with mixed bits rely on that.
            fits = any(shape[-1] * 32 == groups[-1] * g * b
                       for g in (size, 32, 64, 128) for b in (2, 3, 4, 5, 6, 8))
        if not fits:
            problems.append(f"{base}: affine weights, scales and biases do not match "
                            f"bits={bits}, group_size={size}")
    if lacking:
        problems.append(f"quantized modules without their companion tensors: {_listed(lacking)}")

    try:
        _check_classic_files(path, jang)
    except ValueError as exc:
        problems.append(str(exc))

    summary = {
        "format_name": jang.get("format_name") or jang.get("format", "unknown"),
        "whole_model_bpw": jang.get("whole_model_bpw"),
        "shards": len(shards),
        "tensors": len(where),
        "tensor_gib": round(data_bytes / 1024**3, 2),
        "quantized_modules": dict(sorted(kinds.items())),
    }
    return summary, problems
