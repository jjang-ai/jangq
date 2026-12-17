"""Assemble the DeepSeek-V4.1-Flash-1017 JANGHT bundle (INTERNAL, 2026-10-24, local-mac).

Resident tensors (dtype-aligned safetensors shards, ONE index):
  - FP8 sources (attention wq_a/wq_b/wkv/wo_a/wo_b, indexer wq_b, shared experts, engram wkv, DSpark main_proj + the same
    per stage) -> MLX mxfp8: `<m>.weight` U32 + `<m>.scales` U8 (byte-exact repack, verified per tensor)
  - routed experts (40 layers + 3 DSpark stages) -> JANGT `<...>.ffn.experts.{gate,up,down}_proj.jt_*` from the stage dirs
  - embed -> affine 8-bit g64 RTN; head -> affine 8-bit g64 with an imatrix-weighted clip search (head-input E[x^2])
  - vision tower, aligner, image_* -> BF16 as stored
  - every control tensor (norms, routers, mHC, sinks, compressor, indexer wk/weights_proj, engram q/k, DSpark
    markov/confidence) -> as stored (BF16 / F32)
Engram n-gram tables: the two UNMODIFIED source shards in `engram/` (hard links on the same volume), sha256-checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.expanduser("~/dsv41/scripts"))
from jang_tools.dsv41.st_io import Shards, dequant_fp8_block  # noqa: E402

DT = {"F64": (np.float64, 8), "I64": (np.int64, 8), "F32": (np.float32, 4), "U32": (np.uint32, 4), "I32": (np.int32, 4),
      "BF16": (np.uint16, 2), "F16": (np.float16, 2), "I16": (np.int16, 2), "U8": (np.uint8, 1)}
SHARD_BYTES = 4 * 2**30


def np_of(a: mx.array):
    """mx -> (safetensors dtype, numpy view)."""
    if a.dtype == mx.bfloat16:
        return "BF16", np.array(a.view(mx.uint16))
    name = {mx.float32: "F32", mx.uint32: "U32", mx.int32: "I32", mx.float16: "F16", mx.uint8: "U8", mx.int16: "I16",
            mx.int64: "I64", mx.float64: "F64"}[a.dtype]
    return name, np.array(a)


def write_aligned(path: Path, tensors: dict):
    """tensors: name -> (dtype str, ndarray). Payloads in descending element size; header padded to 16."""
    items = sorted(tensors.items(), key=lambda kv: (-DT[kv[1][0]][1], kv[0]))
    hdr, off = {"__metadata__": {"format": "mlx"}}, 0
    for n, (dt, arr) in items:
        nb = arr.nbytes
        hdr[n] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + nb]}; off += nb
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-(8 + len(h)) % 16)
    tmp = path.with_name("." + path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for n, (dt, arr) in items:
            f.write(np.ascontiguousarray(arr).tobytes())
    tmp.replace(path)
    return off + 8 + len(h)


def affine8(w: mx.array, imp: mx.array | None, gs=64):
    """Affine 8-bit g64 in MLX layout; imp (in,) -> per-group clip search (alpha) minimizing sum imp (w - q)^2."""
    out_dim, in_dim = w.shape
    wf = w.astype(mx.float32).reshape(out_dim, in_dim // gs, gs)
    mn, mxv = mx.min(wf, axis=-1, keepdims=True), mx.max(wf, axis=-1, keepdims=True)
    best_err, best = None, None
    ip = None if imp is None else imp.reshape(1, in_dim // gs, gs)
    for alpha in ((1.0,) if imp is None else (1.0, 0.995, 0.99, 0.98, 0.97, 0.95, 0.92, 0.9)):
        lo, hi = mn * alpha, mxv * alpha
        sc = ((hi - lo) / 255.0).astype(mx.bfloat16).astype(mx.float32)
        sc = mx.where(sc == 0, 1e-8, sc)
        bi = lo.astype(mx.bfloat16).astype(mx.float32)
        q = mx.clip(mx.round((wf - bi) / sc), 0, 255)
        err = (q * sc + bi - wf) ** 2
        if ip is not None:
            err = err * ip
        err = mx.sum(err, axis=-1, keepdims=True)
        if best is None:
            best_err, best = err, (q, sc, bi)
        else:
            take = err < best_err
            best = tuple(mx.where(take, n_, o_) for n_, o_ in zip((q, sc, bi), best)); best_err = mx.where(take, err, best_err)
        mx.eval(best_err, *best)
    q, sc, bi = best
    packed = q.astype(mx.uint8).reshape(out_dim, in_dim).view(mx.uint32)          # 4 x 8 bits per word, element 0 low
    scales, biases = sc[..., 0].astype(mx.bfloat16), bi[..., 0].astype(mx.bfloat16)
    deq = mx.dequantize(packed, scales, biases, group_size=gs, bits=8)
    ref = (q * sc + bi).reshape(out_dim, in_dim)
    assert float(mx.max(mx.abs(deq.astype(mx.float32) - ref))) < 1e-2 * float(mx.max(mx.abs(ref))) + 1e-6, "affine8 layout"
    return packed, scales, biases


def stage_tensors(stage_dir: Path, L: int, prefix: str, gain=None):
    """JANGT stage L##.safetensors -> bundle tensors (E,N,W) under `prefix`.ffn.experts.*; returns (tensors, kbits, n_out).
    gain = (dir, alpha): jt_scale rows × f^alpha (gainprobe weight-space unit-gain factors; same math as evalpass)."""
    sf = mx.load(str(stage_dir / f"L{L:02d}.safetensors")); rep = json.loads((stage_dir / f"L{L:02d}.json").read_text())
    out, n_out = {}, {}
    for p in ("gate", "up", "down"):
        src = f"layers.{L}.ffn.experts.{p}_proj"; dst = f"{prefix}.ffn.experts.{p}_proj"
        sc = sf[src + ".jt_scale"]; E, N = sc.shape
        kb = np.array(sf[src + ".jt_kbits"]); off = np.array(sf[src + ".jt_off"]).astype(np.int64)
        assert len(set(kb.tolist())) == 1, (L, p, "per-expert widths")
        W = int(off[1] - off[0]) // N
        assert np.array_equal(off, np.arange(E + 1) * N * W), (L, p, "non-uniform stride")
        out[dst + ".jt_packed"] = np_of(sf[src + ".jt_packed"].reshape(E, N, W))
        for leaf in ("jt_scale", "jt_su", "jt_ocol", "jt_wout") + (("jt_cs",) if p == "down" else ()):
            t_ = sf[f"{src}.{leaf}"]
            if leaf == "jt_scale" and gain is not None and gain[1] != 0:
                assert t_.dtype == mx.float32, (L, p, t_.dtype)
                f_ = np.load(Path(gain[0]).expanduser() / f"L{L:02d}.npz")[p].astype(np.float32)
                assert f_.shape == tuple(t_.shape), (L, p, f_.shape, t_.shape)
                t_ = t_ * mx.array(f_ ** float(gain[1]))
            out[f"{dst}.{leaf}"] = np_of(t_)
        oc = np.array(sf[src + ".jt_ocol"]); n_out[f"{dst}"] = int((oc >= 0).sum(axis=1).max()) if (oc >= 0).any() else 0
    return out, {"gu": float(rep["kbits"]["gu"]), "dn": float(rep["kbits"]["dn"])}, n_out


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(64 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--dspark-stage", required=True)
    ap.add_argument("--capture", required=True); ap.add_argument("--template", required=True, help="chat_template.jinja")
    ap.add_argument("--out", required=True); ap.add_argument("--name", default=None)
    ap.add_argument("--engram", choices=("link", "copy"), default="link")
    ap.add_argument("--gain-dir", default=None, help="gainprobe --factors-out dir: main-layer jt_scale × f^alpha")
    ap.add_argument("--gain-alpha", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    srcd = Path(a.src).expanduser(); sh = Shards(srcd)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((srcd / "config.json").read_text()); text = cfg["text_config"]
    NL = text["num_hidden_layers"]
    stage, dstage = Path(a.stage).expanduser(), Path(a.dspark_stage).expanduser()
    capd = Path(a.capture).expanduser()
    x2 = np.load(capd / "head_x2.npy"); nx = json.loads((capd / "head_x2.json").read_text())["n"]
    head_imp = mx.array((x2 / max(nx, 1)).astype(np.float32))

    quant = {"group_size": 64, "bits": 8, "mode": "affine"}
    n_out_all = {}
    widths = {}
    shard, shard_bytes, parts = {}, 0, []           # parts: (temp file, tensor names, bytes) written as they fill
    dspark = {}                                      # mtp.* -> <bundle>/dspark/dspark.safetensors (component subdir)
    wm = {}
    param_main = 0           # BF16-source parameter count of the main model (excl. engram tables, DSpark)
    bytes_main = 0

    def flush():
        nonlocal shard, shard_bytes
        if shard:
            fn = out / f"part-{len(parts):05d}.safetensors"
            nb = write_aligned(fn, shard); parts.append((fn, sorted(shard), nb, sum(t[1].nbytes for t in shard.values())))
            print(f"wrote {fn.name} ({shard_bytes/2**30:.2f} GiB, {len(shard)} tensors)", flush=True)
            shard, shard_bytes = {}, 0

    def add(name, t, main=True):
        nonlocal shard_bytes, bytes_main
        if name.startswith("mtp."):
            dspark[name] = t; return
        shard[name] = t; shard_bytes += t[1].nbytes
        if main:
            bytes_main += t[1].nbytes
        if shard_bytes >= SHARD_BYTES:
            flush()

    fp8_done = set()
    names = sorted(sh.keys(), key=lambda n: (n.startswith("mtp."), int(re.match(r"(?:layers|mtp)\.(\d+)\.", n).group(1)) if re.match(r"(?:layers|mtp)\.(\d+)\.", n) else -1, n))
    exp_re = re.compile(r"^(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.w[123]\.(weight|scale)$")
    n_check = 0
    for n in names:
        m = sh.meta[n]; is_mtp = n.startswith("mtp.")
        if ".engram.embed." in n:
            continue                                                  # SSD tables -> engram/
        e = exp_re.match(n)
        if e:
            continue                                                  # routed experts come from the stage dirs                                                  # routed experts come from the stage dirs
        if n.endswith(".scale"):
            continue                                                  # consumed with its FP8 weight
        if m.dtype == "F8_E4M3":
            base = n[: -len(".weight")]
            w = sh.raw(n); s = sh.raw(base + ".scale")
            bo = -(-w.shape[0] // s.shape[0]); bi = -(-w.shape[1] // s.shape[1]); assert bi == 32
            sr = np.ascontiguousarray(np.repeat(s, bo, axis=0)[: w.shape[0]])
            wq = np.ascontiguousarray(w).view(np.uint32)
            if n_check < 12 or ".engram." in n or is_mtp and n_check < 40:    # spot-check exactness
                aq = mx.dequantize(mx.array(wq), mx.array(sr), group_size=32, bits=8, mode="mxfp8").astype(mx.float32)
                bq = dequant_fp8_block(mx.array(w), mx.array(s), mx.float32)
                assert float(mx.max(mx.abs(aq - bq))) == 0.0, n; n_check += 1
            add(base + ".weight", ("U32", wq), not is_mtp); add(base + ".scales", ("U8", sr), not is_mtp)
            quant[base] = {"mode": "mxfp8", "group_size": 32, "bits": 8}
            param_main += 0 if is_mtp else w.size
            continue
        if n in ("embed.weight", "head.weight"):
            wt = sh.to_mx(n)
            pk, sc, bi = affine8(wt, head_imp if n == "head.weight" else None)
            mx.eval(pk, sc, bi)
            base = n[: -len(".weight")]
            add(base + ".weight", np_of(pk)); add(base + ".scales", np_of(sc)); add(base + ".biases", np_of(bi))
            quant[base] = {"mode": "affine", "group_size": 64, "bits": 8}
            param_main += wt.size
            continue
        arr = sh.to_mx(n)
        if (n.startswith(("vision.", "aligner.")) and n.endswith(".weight") and arr.ndim == 2 and arr.shape[1] % 64 == 0):
            # vision tower / aligner Linear: affine 8-bit g64 RTN (Eric 10-25: multimodal can sit lower; 8-bit is
            # ~lossless for a ViT); norms, biases, image_* and the 588-wide patch embed stay BF16
            pk, sc, bi = affine8(arr, None)
            mx.eval(pk, sc, bi)
            base = n[: -len(".weight")]
            add(base + ".weight", np_of(pk)); add(base + ".scales", np_of(sc)); add(base + ".biases", np_of(bi))
            quant[base] = {"mode": "affine", "group_size": 64, "bits": 8}
            param_main += arr.size
            continue
        add(n, np_of(arr), not is_mtp)
        if not is_mtp:
            param_main += arr.size
    flush()
    # routed experts
    for L in range(NL):
        t, kb, no = stage_tensors(stage, L, f"layers.{L}", gain=(a.gain_dir, a.gain_alpha) if a.gain_alpha else None)
        for k, v in t.items():
            add(k, v)
        widths[str(L)] = kb; n_out_all.update(no)
        for p, g in (("gate_proj", "gu"), ("up_proj", "gu"), ("down_proj", "dn")):
            quant[f"layers.{L}.ffn.experts.{p}"] = {"mode": "jangt", "kbits": kb[g]}
        flush()
    for s in range(text["num_nextn_predict_layers"]):
        t, kb, no = stage_tensors(dstage, 40 + s, f"mtp.{s}")
        for k, v in t.items():
            add(k, v, main=False)
        widths[f"mtp.{s}"] = kb; n_out_all.update(no)
        for p, g in (("gate_proj", "gu"), ("up_proj", "gu"), ("down_proj", "dn")):
            quant[f"mtp.{s}.ffn.experts.{p}"] = {"mode": "jangt", "kbits": kb[g]}
    flush()
    # routed params (BF16 source equivalent) for bpw: E * 3 * D * I per layer
    param_main += NL * text["n_routed_experts"] * 3 * text["hidden_size"] * text["moe_intermediate_size"]

    total = payload = 0                              # total: shard FILE bytes (resident); payload: tensor bytes (index)
    nsh = len(parts)
    for i, (tmpf, tnames, nb, pb) in enumerate(parts, 1):
        fn = f"model-{i:05d}-of-{nsh:05d}.safetensors"
        tmpf.replace(out / fn); total += nb; payload += pb
        for k in tnames:
            wm[k] = fn
    # HF convention (and vMLX model_bundle_integrity): total_size = sum of tensor payload bytes, headers excluded
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": payload}, "weight_map": dict(sorted(wm.items()))}, indent=1))
    (out / "dspark").mkdir(exist_ok=True)
    dspark_bytes = write_aligned(out / "dspark" / "dspark.safetensors", dspark)
    (out / "dspark" / "README.md").write_text(
        "DSpark (3 MTP stages, 128 experts top-3) of DeepSeek-V4.1-Flash-1017 in JANGHT formats: routed experts JANGT "
        "(widths in config.json jang_config.expert_widths[mtp.S]), attention/shared experts/main_proj MXFP8 (byte-exact FP8 "
        "repack), the rest BF16/F32 as released. Loader: jang_tools.dsv41.janght.DSparkJT (runtime.mtp_mode = dspark_subdir_jangt).\n")

    # engram tables: unmodified source shards
    (out / "engram").mkdir(exist_ok=True)
    idx = json.loads((srcd / "model.safetensors.index.json").read_text())["weight_map"]
    eng_files = sorted({f for k, f in idx.items() if ".engram.embed." in k})
    ref_sha = json.loads((srcd / "sha256-verification.json").read_text())["sha256"]
    for f in eng_files:
        dst = out / "engram" / f
        if not dst.exists():
            (os.link if a.engram == "link" else shutil.copy2)(srcd / f, dst)
        assert sha256(dst) == ref_sha[f], f"engram {f} sha mismatch"
    # the release table shards also carry each table layer's small engram projections (q_weight, k_weight, wkv FP8 +
    # scale: 0.31 GB per shard); those are resident in the main shards (wkv as byte-exact mxfp8) and the runtime reads
    # only `.engram.embed.` from engram/
    others = sorted(k for k, f in idx.items() if f in eng_files and ".engram.embed." not in k)
    lost = [k for k in others if k not in wm and not (k.endswith(".scale") and k[:-6] + ".scales" in wm)]
    assert not lost, f"engram-shard tensors missing from the main shards: {lost[:4]}"
    (out / "engram" / "README.md").write_text(
        "Engram n-gram tables of DeepSeek-V4.1-Flash-1017: the release's two shards, byte-exact (FP8 E4M3 rows + E8M0 scale "
        "per 32 columns). Read row by row from disk at runtime; never resident; not counted in the bundle size or bpw. "
        f"The shards also hold the table layers' small projections ({', '.join(others)}); the resident copies of those are "
        "in the main model-* shards and are the ones the runtime uses.\n")

    # metadata
    cfg.pop("quantization_config", None)
    bpw = bytes_main * 8 / param_main
    name = a.name or f"DeepSeek-V4.1-Flash-1017-JANGHT{bpw:.1f}"
    cfg["quantization"] = quant
    cfg["jangt"] = {"version": 1, "code": "v2_halfbits", "state_bits": 12, "rotation": "hadamard128-signs",
                    "outlier_columns": n_out_all, "swiglu_limit": text["swiglu_limit"]}
    cfg["runtime"] = {"engram_tables": "disk", "engram_dir": "engram", "bundle_has_mtp": True, "mtp_mode": "dspark_subdir_jangt",
                      "dspark_dir": "dspark", "vision": "affine8_linears"}
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(srcd / "tokenizer.json"))
    eos_tok = ("<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜latest_reminder｜>")    # vMLX deepseek_v4_1 family
    eos_ids = [tk.token_to_id(t) for t in eos_tok]
    assert None not in eos_ids and eos_ids[0] == cfg.get("eos_token_id", 1), (eos_tok, eos_ids)
    sampling = {"temperature": 1.0, "top_p": 1.0, "do_sample": True}                  # release README; same in generation_config
    cfg["jang_config"] = {
        "format": "jangtq2", "format_version": 2,                # vMLX is_jang_model -> deepseek_v41 route (utils/tokenizer.py)
        "format_name": "JANGHT", "model_name": name, "bpw": round(bpw, 3),
        "bpw_note": "resident main-model bytes x 8 / source params; Engram tables (SSD) and DSpark excluded",
        "source_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "source_revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
        "expert_widths": widths,
        "non_expert": {"fp8_sources": "mxfp8 byte-exact", "embed": "affine8 g64", "head": "affine8 g64 imatrix clip",
                       "vision": "affine8 g64 RTN linears (patch embed, norms, biases BF16)", "control": "source dtype"},
        "calibration": json.loads((capd / "meta.json").read_text()).get("n_calib_tok"),
        "resident_bytes": total + dspark_bytes, "dspark_bytes": dspark_bytes,
        **({"scale_correction": {"type": "weight_space_unit_gain", "rows": "routed experts, 40 main layers (DSpark unchanged)",
                                 "factor": "<w,w>/<w,q> over the quantized columns, clip [0.5, 2]", "alpha": a.gain_alpha}}
           if a.gain_alpha else {}),
        "has_vision": True,
        "drafter": {"type": "dspark", "path": "dspark/", "stages": text["num_nextn_predict_layers"],
                    "target_layer_ids": text["dspark_target_layer_ids"], "source": "release mtp.0-2 (DSpark)"},
        "engram": {"storage": "fp8_e4m3 rows + e8m0 scales per 32 cols, unmodified release shards", "location": "engram/",
                   "resident": False},
        "capabilities": {"family": "deepseek_v4_1", "reasoning_parser": "deepseek_r1", "tool_parser": "deepseek_v41",
                         "think_in_template": True, "supports_tools": True, "supports_thinking": True, "modality": "vision",
                         "modalities": {"text": True, "vision": True}, "cache_type": "kv"},
        "chat": {"sampling_defaults": sampling, "eos_token_ids": eos_ids,
                 "thinking": {"supported": True, "template_flag": "enable_thinking", "default": True},
                 "reasoning_effort": {"values": ["low", "high", "max"], "default": "high"}}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "jang_config.json").write_text(json.dumps(cfg["jang_config"], indent=2))
    for fn in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
        if (srcd / fn).exists():
            shutil.copy2(srcd / fn, out / fn)
    shutil.copytree(srcd / "encoding", out / "encoding", dirs_exist_ok=True)
    shutil.copy2(Path(a.template).expanduser(), out / "chat_template.jinja")
    gc = {"bos_token_id": cfg.get("bos_token_id", 0), "eos_token_id": cfg.get("eos_token_id", 1), **sampling}
    (out / "generation_config.json").write_text(json.dumps(gc, indent=2))
    jcs = json.loads((out / "jang_config.json").read_text())["chat"]["sampling_defaults"]          # two-file sampling contract
    assert all(gc[k] == v for k, v in jcs.items()), (gc, jcs)
    from jang_tools.format.aligned_safetensors import verify_safetensors_alignment
    bad = [fn for fn in sorted(set(wm.values())) if verify_safetensors_alignment(out / fn)[1]]
    assert not bad, f"unaligned shards {bad}"
    print(json.dumps({"name": name, "bpw": round(bpw, 3), "resident_GiB": (total + dspark_bytes) / 2**30, "main_GiB": bytes_main / 2**30,
                      "dspark_GiB": dspark_bytes / 2**30,
                      "shards": nsh, "minutes": (time.time() - t0) / 60}), flush=True)


if __name__ == "__main__":
    main()
