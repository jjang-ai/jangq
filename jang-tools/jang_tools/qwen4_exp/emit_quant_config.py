"""Emit an explicit per-module ``quantization`` block into a Qwen4 / JANGHT bundle's config.json.

Derives every module's quantization contract directly from actual shard shapes
(never from tier names or defaults):
  - Affine (``.weight`` + ``.scales``): ``bits = 32 * packed_cols / in_dim``, ``group_size = in_dim / groups``
  - JANGH (``.tq2_packed`` + ``.tq2_scales``): ``bits = 32 * packed_cols / in_dim``, ``mode = "jangtq2"``
  - JANGT (``.jt_packed`` + ``.jt_scale``): exact ``kbits`` derived from ``words_per_row(in_dim, k)``, ``mode = "jangt"``

Fail-closed: any unresolved tensor aborts.
"""
from __future__ import annotations

import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

from ..jangt.fractional import L_DEFAULT, SUPPORTED_RATES, words_per_row


def read_headers(d: Path) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    idx = json.loads((d / "model.safetensors.index.json").read_text())
    for f in sorted(set(idx["weight_map"].values())):
        with open(d / f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                out[k] = v["shape"] if isinstance(v, dict) else v
    return out


def source_candidates(name: str):
    """Bundle tensor name (without suffix) -> (source key, in_axis) candidates."""
    cands = []
    m = re.search(r"\.ple\.ngram_embedding\.shards\.(\d+)$", name)
    if m:
        base = re.sub(
            r"\.ple\.ngram_embedding\.shards\.\d+$",
            f".ple.ple_embedding.ngram_embedding.shard_{m.group(1)}",
            name,
        )
        return [("model." + base + ".weight", -1), (base + ".weight", -1)]
    if ".switch_mlp.gate_proj" in name or ".switch_mlp.up_proj" in name:
        base = name.replace(".switch_mlp.gate_proj", ".experts.gate_up_proj")
        base = base.replace(".switch_mlp.up_proj", ".experts.gate_up_proj")
        stripped = base
        for _pref in ("model.language_model.", "language_model.", "model."):
            if stripped.startswith(_pref):
                stripped = stripped[len(_pref) :]
                break
        for p in ("model.language_model.", "language_model.", "model.", ""):
            cands.append((p + stripped, -1))
        cands.append((base, -1))
    elif ".switch_mlp.down_proj" in name:
        base = name.replace(".switch_mlp.down_proj", ".experts.down_proj")
        stripped = base
        for _pref in ("model.language_model.", "language_model.", "model."):
            if stripped.startswith(_pref):
                stripped = stripped[len(_pref) :]
                break
        for p in ("model.language_model.", "language_model.", "model.", ""):
            cands.append((p + stripped, -1))
        cands.append((base, -1))
    else:
        w = name + ".weight"
        variants = [w]
        if w.startswith("language_model."):
            variants.append("model." + w)
            variants.append("model.language_model." + w[len("language_model.") :])
        if w.startswith("visual."):
            variants.append("model." + w)
        if w.startswith("mtp."):
            variants.append("model." + w)
        variants.append("model." + w)
        for v in variants:
            cands.append((v, -1))
        cands.append((name, -1))
        cands.append(("model." + name, -1))
    return cands


def _resolve_in_dim(base: str, sh: dict[str, list[int]]) -> int | None:
    for src_key, axis in source_candidates(base):
        if src_key + ".weight" in sh:
            return int(sh[src_key + ".weight"][axis])
        if src_key in sh:
            return int(sh[src_key][axis])
    return None


def _infer_jangt_kbits(in_dim: int, packed_words: int, L: int = L_DEFAULT) -> int | float | None:
    for r in SUPPORTED_RATES:
        if words_per_row(in_dim, r, L) == packed_words:
            return int(r) if float(r).is_integer() else r
    return None


def emit(bundle: str, source: str) -> dict:
    b, s = Path(bundle).expanduser(), Path(source).expanduser()
    bh = read_headers(b)
    sh = read_headers(s)
    block: dict[str, dict] = {}
    unresolved = []

    for k, shape in bh.items():
        # 1. Affine quantized module (.weight + .scales)
        if k.endswith(".weight"):
            base = k[: -len(".weight")]
            scales = bh.get(base + ".scales")
            if scales is None:
                continue
            packed, groups = int(shape[-1]), int(scales[-1])
            in_dim = _resolve_in_dim(base, sh)
            if in_dim is None:
                legal = [
                    (g, 32 * packed // (groups * g))
                    for g in (32, 64, 128)
                    if (32 * packed) % (groups * g) == 0
                    and 32 * packed // (groups * g) in (2, 3, 4, 5, 6, 8)
                ]
                if len(legal) == 1:
                    gs, bits = legal[0]
                    block[base] = {"group_size": gs, "bits": bits}
                else:
                    unresolved.append((k, packed, groups, legal))
                continue
            if in_dim % groups or (32 * packed) % in_dim:
                unresolved.append((k, packed, groups, f"in={in_dim} not divisible"))
                continue
            gs, bits = in_dim // groups, 32 * packed // in_dim
            if bits not in (2, 3, 4, 5, 6, 8) or gs not in (32, 64, 128):
                unresolved.append((k, packed, groups, f"derived b={bits} g={gs}"))
                continue
            block[base] = {"group_size": gs, "bits": bits}
            continue

        # 2. JANGH module (.tq2_packed + .tq2_scales)
        if k.endswith(".tq2_packed"):
            base = k[: -len(".tq2_packed")]
            if base + ".tq2_scales" not in bh:
                unresolved.append((k, shape, "missing tq2_scales"))
                continue
            in_dim = _resolve_in_dim(base, sh)
            if in_dim is None:
                unresolved.append((k, shape, "unresolved in_dim for jangtq2"))
                continue
            packed = int(shape[-1])
            if (32 * packed) % in_dim != 0:
                unresolved.append((k, shape, f"in={in_dim} not divisible for jangtq2"))
                continue
            bits = 32 * packed // in_dim
            if bits not in (2, 3, 4, 6, 8):
                unresolved.append((k, shape, f"derived jangtq2 bits={bits}"))
                continue
            block[base] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
            continue

        # 3. JANGT module (.jt_packed + .jt_scale)
        if k.endswith(".jt_packed"):
            base = k[: -len(".jt_packed")]
            if base + ".jt_scale" not in bh:
                unresolved.append((k, shape, "missing jt_scale"))
                continue
            su_shape = bh.get(base + ".jt_su")
            in_dim = int(su_shape[-1]) if su_shape else _resolve_in_dim(base, sh)
            if in_dim is None:
                unresolved.append((k, shape, "unresolved in_dim for jangt"))
                continue
            kbits = _infer_jangt_kbits(in_dim, int(shape[-1]))
            if kbits is None:
                unresolved.append((k, shape, f"unmatched jangt words={shape[-1]} for in={in_dim}"))
                continue
            block[base] = {"mode": "jangt", "kbits": kbits}
            continue

    if unresolved:
        for row in unresolved[:20]:
            print("UNRESOLVED:", row)
        raise SystemExit(f"emit_quant_config: {len(unresolved)} unresolved tensors — aborting")

    affine_entries = [v for v in block.values() if "group_size" in v and "bits" in v]
    modal_g = Counter(v["group_size"] for v in affine_entries).most_common(1)[0][0] if affine_entries else 64
    modal_b = Counter(v["bits"] for v in affine_entries).most_common(1)[0][0] if affine_entries else 4
    q: dict = {"group_size": modal_g, "bits": modal_b}
    q.update(dict(sorted(block.items())))

    cfg_path = b / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["quantization"] = q
    tmp = cfg_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    tmp.replace(cfg_path)
    print(f"quantization block: {len(block)} modules, modal affine {modal_b}b/g{modal_g} -> {cfg_path}")
    return q


if __name__ == "__main__":
    emit(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "~/models/Qwen3.8-Flash-Next")
