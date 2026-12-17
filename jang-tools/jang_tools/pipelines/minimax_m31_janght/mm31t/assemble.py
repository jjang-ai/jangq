"""Assemble a MiniMax-M3.1-Flash JANGHT bundle (INTERNAL, 2026-10-27, local-mac).

Root tensors use the vMLX minimax_m3 module names after sanitize (sanitize passes them through unchanged):
  - routed experts, layers 3-59 -> JANGT `model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.jt_*` from the stage dir
    (mm31t.encode), quantization["model.layers.L.mlp.switch_mlp.<proj>"] = {"mode": "jangt", "kbits": K}
  - trunk linears by class (qo = q/o, kv = k/v, idx = indexer, shared = shared experts, dense = layers 0-2 MLP):
    "mxfp8" = byte-exact repack of the source FP8 (weight bytes viewed as U32, e8m0 scales U8 per 32) as MLX mxfp8;
    "aN" = mm31t.trunk stage TRUNK/aN/L##.safetensors (affine N-bit g64, GPTQ)
  - embed / lm_head: mm31t.trunk stage files (affine)
  - router gates + score-correction biases F32, norms BF16, as stored
  - vision tower / patch merge / projector: as stored, under the source names (sanitize maps them)
dspark/: the source drafter directory, copied as stored. The assembly report goes beside the bundle (OUT.assembly.json).
Every source tensor is consumed by exactly one rule (fail closed). bpw = shard bytes x 8 / source params (BF16
equivalent; NVFP4 = 2 per byte, FP8 = 1 per byte), drafter excluded.

  python -m mm31t.assemble --src SRC --stage STAGE --trunk-root TRUNK --trunk-plan qo=mxfp8,kv=mxfp8,idx=mxfp8,\
      shared=mxfp8,dense=mxfp8 --head TRUNK/a8/head.safetensors --embed TRUNK/a8/embed.safetensors \
      --capture CAP --out OUT [--name NAME]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mm31t.evalpass import trunk_class

DT = {"F64": (np.float64, 8), "I64": (np.int64, 8), "F32": (np.float32, 4), "U32": (np.uint32, 4), "I32": (np.int32, 4),
      "BF16": (np.uint16, 2), "F16": (np.float16, 2), "I16": (np.int16, 2), "U8": (np.uint8, 1), "F8_E4M3": (np.uint8, 1)}
SHARD_BYTES = 4 * 2**30
SRC_PRE = "language_model.model."


def np_of(a: mx.array):
    """mx -> (safetensors dtype, numpy view)."""
    if a.dtype == mx.bfloat16:
        return "BF16", np.array(a.view(mx.uint16))
    name = {mx.float32: "F32", mx.uint32: "U32", mx.int32: "I32", mx.float16: "F16", mx.uint8: "U8", mx.int16: "I16"}[a.dtype]
    return name, np.array(a)


def write_aligned(path: Path, tensors: dict):
    """tensors: name -> (dtype, ndarray). Payloads in descending element size, header padded to 16 (aligned shards)."""
    items = sorted(tensors.items(), key=lambda kv: (-DT[kv[1][0]][1], kv[0]))
    hdr, off = {"__metadata__": {"format": "mlx"}}, 0
    for n, (dt, arr) in items:
        hdr[n] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
        off += arr.nbytes
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-(8 + len(h)) % 16)
    tmp = path.with_name("." + path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for _, (_, arr) in items:
            f.write(np.ascontiguousarray(arr).tobytes())
    tmp.replace(path)
    return 8 + len(h) + off


class Src:
    """Raw source tensors (numpy, stored dtype) + headers for parameter counts."""

    def __init__(self, root: Path):
        self.root = root
        self.idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.hdr = {}
        for f in sorted(set(self.idx.values())):
            with open(root / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.hdr.update({k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"})
        self.used = set()

    def get(self, k):
        h = self.hdr[k]
        dt = DT[h["dtype"]][0]
        lo, hi = h["data_offsets"]
        with open(self.root / self.idx[k], "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            fh.seek(8 + n + lo)
            arr = np.frombuffer(fh.read(hi - lo), dt).reshape(h["shape"])
        self.used.add(k)
        return h["dtype"] if h["dtype"] != "F8_E4M3" else "U8", arr

    def params(self, k):
        """BF16-equivalent parameters of a source tensor (quantization scales are not parameters)."""
        if k.endswith(("weight_scale", "weight_scale_inv", "weight_global_scale", "input_global_scale")):
            return 0
        h = self.hdr[k]
        n = int(np.prod(h["shape"]))
        return 2 * n if k.endswith("weight_packed") else n


def mxfp8_pack(src: Src, base: str):
    """Source FP8 linear -> MLX mxfp8 (weight U32 view of the FP8 bytes, scales = e8m0 U8 per 32); byte-exact."""
    _, w = src.get(base + ".weight")
    _, s = src.get(base + ".weight_scale_inv")
    out_dim, in_dim = w.shape
    assert s.shape == (out_dim, in_dim // 32), (base, w.shape, s.shape)
    return {"weight": ("U32", np.ascontiguousarray(w).view(np.uint32)), "scales": ("U8", np.ascontiguousarray(s))}


def stage_affine(path: Path, name: str):
    sf = mx.load(str(path))
    t = {leaf: np_of(sf[f"{name}.{leaf}"]) for leaf in ("weight", "scales", "biases")}
    bits = t["weight"][1].shape[1] * 32 // (t["scales"][1].shape[1] * 64)
    return t, bits


def stage_jt(stage: Path, L: int):
    """JANGT stage L##.safetensors -> {proj: {leaf: (dt, arr)}}, kbits {gu, dn}, outlier column counts."""
    sf = mx.load(str(stage / f"L{L:02d}.safetensors"))
    rep = json.loads((stage / f"L{L:02d}.json").read_text())
    out, n_out = {}, {}
    for p in ("gate", "up", "down"):
        src = f"layers.{L}.experts.{p}_proj"
        sc = sf[src + ".jt_scale"]
        E, N = sc.shape
        kb, off = np.array(sf[src + ".jt_kbits"]), np.array(sf[src + ".jt_off"]).astype(np.int64)
        assert len(set(kb.tolist())) == 1, (L, p, "per-expert widths")
        W = int(off[1] - off[0]) // N
        assert np.array_equal(off, np.arange(E + 1) * N * W), (L, p, "non-uniform stride")
        t = {"jt_packed": np_of(sf[src + ".jt_packed"].reshape(E, N, W))}
        for leaf in ("jt_scale", "jt_su", "jt_ocol", "jt_wout") + (("jt_cs",) if p == "down" else ()):
            t[leaf] = np_of(sf[f"{src}.{leaf}"])
        oc = np.array(sf[src + ".jt_ocol"])
        n_out[p] = int((oc >= 0).sum(axis=1).max()) if (oc >= 0).any() else 0
        out[p] = t
    return out, {"gu": float(rep["kbits"]["gu"]), "dn": float(rep["kbits"]["dn"])}, n_out


def main():
    ap = argparse.ArgumentParser()
    for k in ("src", "stage", "trunk-root", "trunk-plan", "head", "embed", "capture", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--dspark", choices=("asis", "none"), default="asis")
    ap.add_argument("--layers", type=int, help="test bundle: only the first N layers (config set to N, no drafter)")
    a = ap.parse_args()
    t0 = time.time()
    srcd, stage, troot = (Path(x).expanduser() for x in (a.src, a.stage, a.trunk_root))
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(kv.split("=") for kv in a.trunk_plan.split(","))
    assert set(plan) == {"qo", "kv", "idx", "shared", "dense"}, plan
    src = Src(srcd)
    cfg = json.loads((srcd / "config.json").read_text())
    text = cfg["text_config"]
    NL = text["num_hidden_layers"]
    if a.layers:
        full = text["num_hidden_layers"]
        NL = text["num_hidden_layers"] = a.layers
        def cut(d):                                  # per-layer lists (moe_layer_freq, sparse_attention_config.
            for k, v in list(d.items()):             # sparse_attention_freq) follow the layer count
                if isinstance(v, list) and len(v) == full:
                    d[k] = v[:NL]
                elif isinstance(v, dict):
                    cut(v)
        cut(text)
        a.dspark = "none"
        for k in src.idx:                            # deeper layers are not part of a test bundle
            m = re.match(rf"{re.escape(SRC_PRE)}layers\.(\d+)\.", k)
            if m and int(m.group(1)) >= NL:
                src.used.add(k)
    moe_layers = [L for L in range(NL) if any(k.startswith(f"{SRC_PRE}layers.{L}.block_sparse_moe.experts.") for k in src.idx)]

    shard, shard_bytes, parts, sizes = {}, 0, [], {}
    quant, outlier, widths = {}, {}, {}

    def flush():
        nonlocal shard, shard_bytes
        if shard:
            fn = out / f".part-{len(parts):05d}.safetensors"
            nb = write_aligned(fn, shard)
            parts.append((fn, sorted(shard), nb))
            shard, shard_bytes = {}, 0

    def put(name, t, cls):
        nonlocal shard_bytes
        assert name not in shard, name
        shard[name] = t
        shard_bytes += t[1].nbytes
        sizes[cls] = sizes.get(cls, 0) + t[1].nbytes
        if shard_bytes >= SHARD_BYTES:
            flush()

    # ---- embed / head
    t, bits = stage_affine(Path(a.embed).expanduser(), "embed_tokens")
    for leaf, v in t.items():
        put(f"model.embed_tokens.{leaf}", v, "embed")
    quant["model.embed_tokens"] = {"group_size": 64, "bits": bits}
    src.used.add(f"{SRC_PRE}embed_tokens.weight")
    t, bits = stage_affine(Path(a.head).expanduser(), "lm_head")
    for leaf, v in t.items():
        put(f"lm_head.{leaf}", v, "head")
    quant["lm_head"] = {"group_size": 64, "bits": bits}
    src.used.add("language_model.lm_head.weight")
    put("model.norm.weight", src.get(f"{SRC_PRE}norm.weight"), "norms")

    # ---- layers
    for L in range(NL):
        moe = L in moe_layers
        stage_tr = {}
        for c, f in plan.items():
            if f != "mxfp8" and f not in stage_tr:
                stage_tr[f] = mx.load(str(troot / f / f"L{L:02d}.safetensors"))
        lin = [k[len(SRC_PRE):-len(".weight_scale_inv")] for k in src.idx
               if k.startswith(f"{SRC_PRE}layers.{L}.") and k.endswith(".weight_scale_inv")]
        for base in lin:                                   # every FP8 linear of the layer (trunk)
            live = base.replace(".block_sparse_moe.", ".mlp.").replace(".self_attn.index_", ".self_attn.indexer.index_")
            rel = live[len(f"layers.{L}."):]
            c = trunk_class(rel)
            f = plan[c]
            name = f"model.{live}"
            if f == "mxfp8":
                for leaf, v in mxfp8_pack(src, SRC_PRE + base).items():
                    put(f"{name}.{leaf}", v, f"trunk_{c}")
                quant[name] = {"mode": "mxfp8", "group_size": 32, "bits": 8}
            else:
                sf = stage_tr[f]
                for leaf in ("weight", "scales", "biases"):
                    put(f"{name}.{leaf}", np_of(sf[f"{rel}.{leaf}"]), f"trunk_{c}")
                bits = sf[f"{rel}.weight"].shape[1] * 32 // (sf[f"{rel}.scales"].shape[1] * 64)
                quant[name] = {"group_size": 64, "bits": int(bits)}
                src.used.update({f"{SRC_PRE}{base}.weight", f"{SRC_PRE}{base}.weight_scale_inv"})
        for k in [k for k in src.idx if k.startswith(f"{SRC_PRE}layers.{L}.")]:
            if k in src.used or ".experts." in k:
                continue
            live = "model." + k[len(SRC_PRE):].replace(".block_sparse_moe.", ".mlp.").replace(
                ".self_attn.index_", ".self_attn.indexer.index_")
            dt, arr = src.get(k)
            assert dt in ("BF16", "F32"), (k, dt)            # norms, router gate + bias
            put(live, (dt, arr), "router" if ".mlp.gate." in live or "correction_bias" in live else "norms")
        if moe:
            jt, kb, n_out = stage_jt(stage, L)
            widths[L] = kb
            for p, t in jt.items():
                key = f"model.layers.{L}.mlp.switch_mlp.{p}_proj"
                for leaf, v in t.items():
                    put(f"{key}.{leaf}", v, "experts")
                quant[key] = {"mode": "jangt", "kbits": kb["gu"] if p in ("gate", "up") else kb["dn"]}
                outlier[key] = n_out[p]
            for k in src.idx:
                if k.startswith(f"{SRC_PRE}layers.{L}.block_sparse_moe.experts."):
                    src.used.add(k)                        # replaced by JANGT
        print(f"L{L:02d} {'moe' if moe else 'dense'} {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- vision as stored (source names)
    for k in src.idx:
        if not k.startswith("language_model."):
            put(k, src.get(k), "vision")
    flush()
    missing = [k for k in src.idx if k not in src.used]
    assert not missing, f"source tensors not consumed: {missing[:8]} (+{len(missing) - 8})"

    # ---- shards + index
    nsh = len(parts)
    wm, total = {}, 0
    for i, (fn, names, nb) in enumerate(parts):
        final = out / f"model-{i + 1:05d}-of-{nsh:05d}.safetensors"
        fn.replace(final)
        wm.update({n: final.name for n in names})
        total += nb
    payload = sum(sizes.values())
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": payload},
                                                                  "weight_map": dict(sorted(wm.items()))}, indent=1))
    # ---- drafter as stored
    if a.dspark == "asis":
        shutil.copytree(srcd / "dspark", out / "dspark", dirs_exist_ok=True)
    # ---- config
    params = sum(src.params(k) for k in src.idx if not (a.layers and re.match(rf"{re.escape(SRC_PRE)}layers\.(\d+)\.", k)
                                                         and int(k.split(".layers.")[1].split(".")[0]) >= NL))
    bpw = total * 8 / params
    name = a.name or f"MiniMax-M3.1-Flash-JANGHT{bpw:.1f}"
    cfg.pop("quantization_config", None)
    cfg["quantization"] = {"group_size": 64, "bits": 8, **dict(sorted(quant.items()))}
    cfg["jangt"] = {"version": 1, "code": "v2_halfbits", "state_bits": 12, "rotation": "hadamard128-signs",
                    "outlier_columns": dict(sorted(outlier.items()))}
    gen = json.loads((srcd / "generation_config.json").read_text())
    cfg["jang_config"] = {
        "format": "jangtq2", "format_version": 2, "format_name": "JANGHT", "model_name": name, "bpw": round(bpw, 3),
        "source": "MiniMaxAI/MiniMax-M3.1-Flash", "source_params": params,
        "expert_widths": {str(L): w for L, w in widths.items()},
        "trunk": plan, "embed_bits": quant["model.embed_tokens"]["bits"], "head_bits": quant["lm_head"]["bits"],
        "drafter": "dspark/ as released (MXFP8 layers, BF16 fc / Markov head)",
        "chat": {"sampling_defaults": {"temperature": gen["temperature"], "top_p": gen["top_p"]}},
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "jang_config.json").write_text(json.dumps(cfg["jang_config"], indent=2))
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json",
               "merges.txt", "chat_template.jinja", "generation_config.json", "preprocessor_config.json",
               "processing_minimax.py", "image_processor.py", "video_processor.py", "configuration_minimax_m3_vl.py",
               "LICENSE"):
        if (srcd / fn).exists():
            shutil.copy2(srcd / fn, out / fn)
    rep = {"name": name, "bpw": round(bpw, 4), "shard_GiB": total / 2**30, "shards": nsh,
           "classes_GiB": {k: round(v / 2**30, 3) for k, v in sorted(sizes.items())},
           "expert_bpw": sizes.get("experts", 0) * 8 / max(1, sum(src.params(k) for k in src.idx if ".experts." in k and int(
               k.split(".layers.")[1].split(".")[0]) < NL)),
           "minutes": (time.time() - t0) / 60}
    out.with_name(out.name + ".assembly.json").write_text(json.dumps(rep, indent=1))   # beside the bundle, not in it
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
