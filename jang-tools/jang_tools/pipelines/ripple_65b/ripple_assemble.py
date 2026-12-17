"""Assemble a Ripple-65B JANG affine bundle from an encoded arm (INTERNAL, 2026-11-05). MLX_ENABLE_TF32=0.

Bundle root = model-*.safetensors + ONE model.safetensors.index.json + metadata and tokenizer files. No code files.
  config.json             source config minus auto_map (no modeling code ships) + `quantization` (== `quantization_config`): top-level default plus an explicit
                          {group_size, bits, mode} entry for EVERY quantized module under its LIVE module path
  generation_config.json  the vendor ships none: ids from config.json, T 1.0 / top-p 0.95 (what the calibration traces used). jang_config.chat.sampling_defaults must agree
  jang_config.json        format / profile / source / calibration / quantization / runtime / capabilities / chat / drafter
  chat_template.jinja     vendor file verbatim
  tokenizer_config.json   vendor file with its inline chat_template REPLACED by chat_template.jinja: the inline one is a 204-character template with no tools and no
                          reasoning handling, so any runtime reading it instead of the .jinja would silently lose tool calling
  tokenizer.json, special_tokens_map.json, LICENSE  verbatim
  dflash2/                the raw Ripple-65B-Preview-DFlash2 download: model.safetensors + config.json + LICENSE verbatim, SOURCE_README.md, provenance.json
Refuses to overwrite: builds in a hidden sibling and renames at the end.
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment  # noqa: E402

ROOT = Path(os.environ.get("RIPPLE_ROOT", "/path/to/ripple65b"))
SRC = ROOT / "source/Ripple-65B-Preview"
DRAFT = ROOT / "source/Ripple-65B-Preview-DFlash2"
CAL = ROOT / "capture/calib"
REVISION, DRAFT_REVISION = "240d5966", "35609b3b"
GS = 64
SHARD_BYTES = 5 * 10 ** 9
SAMPLING = {"temperature": 1.0, "top_p": 0.95}
VERBATIM = ("chat_template.jinja", "tokenizer.json", "special_tokens_map.json", "LICENSE")


def order_key(k):
    if k.startswith("model.embed_tokens"):
        return (-1, k)
    if k.startswith("model.layers."):
        return (int(k.split(".")[2]), k)
    return (10 ** 6, k)


def sha(p, chunk=2 ** 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def drafter_block(weight_sha, weight_bytes):
    """Top-level jang_config `drafter`, the same keys the other raw-draft bundles carry (GLM-5.3-Flash JANGHT2.4); vMLX reads runtime_quantization from here."""
    return {"type": "dflash2", "path": "dflash2/", "source": "ricursiveAI/Ripple-65B-Preview-DFlash2", "source_revision": DRAFT_REVISION, "license": "apache-2.0",
            "files": "unmodified BF16", "weight_sha256": weight_sha, "weight_bytes": weight_bytes,
            "runtime_quantization": "affine 4-bit g64 at load",
            "runtime_quantization_basis": "the vMLX default the draft-on server gates ran with; the capture machine's 4-bit (NVFP4) draft acceptance was within the BF16 "
                                          "draft's range (position-1 accept 0.66-0.83 vs 0.68-0.83); 8-bit not measured on Apple silicon",
            "depth": "none stamped; Adaptive picks the live depth"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--profile", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--plan", required=True); ap.add_argument("--heldout", default="")
    ap.add_argument("--method-label", required=True, help='e.g. "GPTQ + AWQ + imatrix"')
    ap.add_argument("--vmlx", default="", help="JANGH arm: vMLX root, for the runtime codebook contract")
    ap.add_argument("--jh-gain", choices=("w", "none"), default="none", help="JANGH arm: fold the unit gain into the fp16 row scale")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    enc, out = Path(a.enc), Path(a.out)
    assert not out.exists(), f"{out} exists (never rewrite a bundle in place)"
    tmp = out.with_name("." + out.name + ".incoming"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    rep = json.loads((enc / "report.json").read_text())
    bits, tens, awq, jh = {}, {}, {}, {}
    for f in sorted(enc.glob("L*.safetensors")) + [enc / "head.safetensors"]:
        d, meta = mx.load(str(f), return_metadata=True)
        bits.update(json.loads(meta["bits"])); jh.update(json.loads(meta.get("jangh", "{}")))
        for k in json.loads(meta.get("jangh", "{}")):                          # JANGH: raw scale and unit gain -> the runtime's fp16 row scale
            raw, g = d.pop(k + ".tq2_scales_raw"), d.pop(k + ".tq2_gain")
            d[k + ".tq2_scales"] = ((raw * g) if a.jh_gain == "w" else raw).astype(mx.float16)
            assert bool(mx.all(mx.isfinite(d[k + ".tq2_scales"].astype(mx.float32)) & (d[k + ".tq2_scales"] > 0)).item()), f"{k}: bad fp16 scale"
        tens.update(d)
        awq.update({f"{f.stem}.{g}": v for g, v in json.loads(meta.get("awq", "{}")).items()})
    plan = json.loads(Path(a.plan).read_text())
    if jh:                                                                     # JANGH arm: the affine part follows its base plan, the rest is JANGH FFN
        assert a.vmlx, "--vmlx is required for a JANGH arm"
        sys.path.insert(0, a.vmlx)
        from vmlx_engine.jangh.contract import CUBIC_PARAMS, validate_format
        assert all(plan[k] == b for k, b in bits.items()) and set(bits) | set(jh) == set(plan), "encoded bits differ from the base plan"
        assert all(k.split(".")[-1] in ("gate_proj", "up_proj", "down_proj") for k in jh), "JANGH outside the FFN"
        base_rep = json.loads((Path(rep["_run"]["base"]) / "report.json").read_text())
        assert base_rep["_run"]["plan_sha256"] == hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(), "base arm used another plan file"
    else:
        assert bits == plan, "encoded bits differ from the plan"
        assert rep["_run"]["plan_sha256"] == hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(), "encode used another plan file"
    for k, e in jh.items():
        w, s = tens[k + ".tq2_packed"], tens[k + ".tq2_scales"]
        assert w.dtype == mx.uint32 and w.ndim == 3 and w.shape[0] == 1 and s.shape == (1, w.shape[1]), f"{k}: JANGH bank shape"
    for m, b in bits.items():                                                     # measured from the packed width, not trusted from the metadata
        w, s = tens[m + ".weight"], tens[m + ".scales"]
        assert w.shape[-1] * 32 // (s.shape[-1] * GS) == b, f"{m}: packed width differs from {b} bits"
    srcmap = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    live = {k for k in srcmap if not any(k == m + ".weight" for m in list(bits) + list(jh))}
    assert live <= set(tens), f"source tensors missing from the arm: {sorted(live - set(tens))[:5]}"

    keys = sorted(tens, key=order_key)
    shards, cur, size = [], [], 0
    for k in keys:
        nb = tens[k].nbytes
        if cur and size + nb > SHARD_BYTES:
            shards.append(cur); cur, size = [], 0
        cur.append(k); size += nb
    shards.append(cur)
    wmap, total = {}, 0
    for i, ks in enumerate(shards):
        fn = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(tmp / fn), {k: tens[k] for k in ks}, metadata={"format": "mlx"})
        rewrite_aligned_safetensors(tmp / fn)
        n, bad = verify_safetensors_alignment(tmp / fn)
        assert bad == 0, f"{fn}: {bad}/{n} payloads misaligned"
        wmap.update({k: fn for k in ks}); total += (tmp / fn).stat().st_size
        print(f"  {fn}: {len(ks)} tensors, aligned", flush=True)
    (tmp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"format": "mlx", "total_size": total}, "weight_map": wmap}, indent=2))

    cfg = json.loads((SRC / "config.json").read_text())
    cfg.pop("auto_map", None)
    top = max(set(bits.values()), key=lambda b: sum(1 for v in bits.values() if v == b))
    q = {"group_size": GS, "bits": top, "mode": "affine"}
    for k in sorted(bits, key=order_key):
        q[k] = {"group_size": GS, "bits": bits[k], "mode": "affine"}
    for k in sorted(jh, key=order_key):
        q[k] = {"mode": "jangtq2", "bits": jh[k]["bits"], "rotation": jh[k]["rotation"]}
    cfg["quantization"] = q; cfg["quantization_config"] = q
    header = None
    if jh:
        widths = sorted({2, 3, 4} | {v["bits"] for v in jh.values()})
        books = {}
        for b in widths:
            al, be = CUBIC_PARAMS[b]; n = 1 << b
            books[str(b)] = {"alpha": al, "beta": be, "levels": [float(np.float32((i - (n - 1) / 2) * (al + be * ((i - (n - 1) / 2) ** 2)))) for i in range(n)]}
        header = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic", "codebooks": books}
        cfg["jangtq"] = header
        assert validate_format(cfg), "runtime contract refuses the JANGH header"
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))

    gen = {"bos_token_id": cfg["bos_token_id"], "eos_token_id": cfg["eos_token_id"], "pad_token_id": 100277, "do_sample": True, **SAMPLING}
    (tmp / "generation_config.json").write_text(json.dumps(gen, indent=2))

    for f in VERBATIM:
        shutil.copy2(SRC / f, tmp / f)
    tc = json.loads((SRC / "tokenizer_config.json").read_text())
    template = (SRC / "chat_template.jinja").read_text(encoding="utf-8")
    inline_before = len(tc["chat_template"]); tc["chat_template"] = template
    (tmp / "tokenizer_config.json").write_text(json.dumps(tc, indent=2, ensure_ascii=False), encoding="utf-8")

    dd = tmp / "dflash2"; dd.mkdir()
    for f in ("model.safetensors", "config.json", "LICENSE"):
        shutil.copy2(DRAFT / f, dd / f)
    shutil.copy2(DRAFT / "README.md", dd / "README.md")              # the dflash2/README.md layout of the other OsaurusAI DFlash2 repos
    draft_sha = sha(dd / "model.safetensors"); assert draft_sha == sha(DRAFT / "model.safetensors"), "draft copy differs"
    dcfg = json.loads((dd / "config.json").read_text())
    (dd / "provenance.json").write_text(json.dumps({
        "source": "ricursiveAI/Ripple-65B-Preview-DFlash2", "revision": DRAFT_REVISION, "weight_sha256": draft_sha, "weight_bytes": (dd / "model.safetensors").stat().st_size,
        "license": "see LICENSE", "target": "ricursiveAI/Ripple-65B-Preview", "selected": "raw", "quantization": "none, stored BF16 as released",
        "note": "no quantization key in config.json, so a runtime may quantize the draft at load; acceptance is a runtime measurement"}, indent=2))

    H, I, V, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    Q, KV = cfg["num_attention_heads"] * cfg["head_dim"], cfg["num_key_value_heads"] * cfg["head_dim"]
    N_PARAMS = L * (3 * Q * H + 2 * KV * H + 3 * H * I) + 2 * V * H     # q, g, o; k, v; gate, up, down; embed, lm_head. Norms and lambda excluded
    cmeta = json.loads((CAL / "dense/meta.json").read_text())
    hist, methods = {}, {}
    for k, b in bits.items():
        c = k.split(".")[-1]
        hist.setdefault(c, {}); hist[c][str(b)] = hist[c].get(str(b), 0) + 1
        m = (base_rep if jh else rep).get(k, {}).get("method", "?")
        methods[m] = methods.get(m, 0) + 1
    jh_hist, jh_methods = {}, {}
    for k, e in jh.items():
        c = k.split(".")[-1]; L = k.split(".")[2]
        jh_hist.setdefault(c, {}); jh_hist[c][str(e["bits"])] = jh_hist[c].get(str(e["bits"]), 0) + 1
        jh_methods[e["method"]] = jh_methods.get(e["method"], 0) + 1
    alphas = {}
    for g, v in awq.items():
        alphas[str(v["alpha"])] = alphas.get(str(v["alpha"]), 0) + 1
    jc = {
        "format": "jang", "format_version": 2, "format_name": f"JANG affine ({a.method_label})",
        "model_name": a.name, "profile": a.profile,
        "bpw": {"whole_model": round(total * 8 / N_PARAMS, 3), "rule": f"model-* shard bytes x 8 / BF16 source linear+embedding parameter count ({N_PARAMS / 1e9:.2f}B)"},
        "source": {"repo": "ricursiveAI/Ripple-65B-Preview", "revision": REVISION, "model_type": "ricursive", "license": "see LICENSE"},
        "calibration": {
            "tokens": cmeta.get("rows"), "domains": cmeta.get("domain_tokens"),
            "capture": "native HF BF16 forward of the pinned release on B300, TF32 off, per-linear-input second moments, draft off",
            "held_out": "held-out conversations by salted corpus key, balanced across domains; none in any statistic"},
        "quantization": {
            "mode": "affine", "group_size": GS, "scales_biases": "bfloat16",
            "allocation": ("affine modules: the JANG_4D allocation. " if jh else "") + (
                          "measured (JANG_<n>D): per-module error tables converted to dev KL by per-class coefficients measured at attention 6 / FFN 4, water-filled under the "
                          "JANG_4M byte budget, attention and head floored at 6 bits" if (a.profile.endswith("D") or jh) else "fixed tiers (JANG_<n>M)"),
            "bits_per_class": hist, "methods": methods,
            "selection": "per module, out of sample on held-out input rows; GPTQ kept only where it beat imatrix there",
            "awq": "power-of-two scales folded into pre_feedforward_layernorm only (gate, up); no fold into input_layernorm because it also feeds v_in through the value "
                   "residual; alpha searched per layer with 0 always scored; fold proven exact per layer",
            "awq_alphas": alphas,
            "embed_tokens": f"affine {bits['model.embed_tokens']}-bit RTN", "lm_head": f"affine {bits['lm_head']}-bit, final-norm-output Hessian",
            "norms": "bf16 (pre_feedforward_layernorm folded where a fold was taken)"},
        "runtime": {"model_type": "ricursive", "norm_convention": "plain_rmsnorm (weight * x * rsqrt(mean(x^2) + eps), eps 1e-6 is not negligible); NO +1",
                    "embedding": "embed_scale product taken in float32 and rounded back to bf16; a bf16 product rounds the scale first and differs on 14% of elements",
                    "attention": "80 q / 8 kv heads, head_dim 128, per-head q/k RMSNorm, gated attention with sigmoid in float32, value residual from the scaled embedding; "
                                 "every 5th layer full attention without RoPE, the others sliding window 1024 (current token + 1023 before) with RoPE theta 1e4 in float32",
                    "mlp": "gate clamped above at 20, up clamped to +/-20, silu(gate) * up", "lm_head": "untied"},
        "capabilities": {"family": "ricursive", "reasoning_parser": "qwen3", "tool_parser": "hermes", "think_in_template": False, "supports_tools": True, "supports_thinking": True,
                         "modality": "text", "modalities": {"text": True, "vision": False, "audio": False, "video": False},
                         "has_vision": False, "has_audio": False, "has_video": False, "cache_type": "kv"},
        "architecture": {"modalities": ["text"], "mtp": "none",
                         "drafter": {"kind": "dflash2", "path": "dflash2", "selected": "raw", "source_revision": DRAFT_REVISION, "block_size_trained": dcfg["dflash_config"]["block_size"],
                                     "target_layer_ids": dcfg["dflash_config"]["target_layer_ids"], "note": "block size is the trained geometry, not a depth; Adaptive picks the live depth"}},
        "chat": {
            "reasoning": {"supported": True, "parser": "qwen3", "think_in_template": False, "note": "the model decides per turn whether to open <think>; no switch and no effort levels"},
            "tool_calling": {"supported": True, "parser": "hermes", "call_format": 'JSON in <tool_call>, {"name": ..., "arguments": {...}}',
                             "results": "role=tool messages render as <tool_response> blocks inside a user turn"},
            "sampling_defaults": {**SAMPLING, "source": "the vendor ships no sampling defaults; the calibration traces' values"},
            "stop_token_ids": cfg["eos_token_id"], "bos": "none for chat",
            "template_note": f"tokenizer_config.json inline chat_template replaced by chat_template.jinja (vendor inline was {inline_before} characters with no tools)",
            "context_length": {"native": cfg["max_position_embeddings"]}},
    }
    jc["drafter"] = drafter_block(draft_sha, (dd / "model.safetensors").stat().st_size)
    if jh:
        aff_layers = sorted({int(k.split(".")[2]) for k in bits if k.split(".")[-1] in ("gate_proj", "up_proj", "down_proj")})
        jc.update({"format": "jangtq2", "format_version": 2, "format_name": f"JANGH ({a.method_label})", "jangtq": header})
        summary = jc.pop("quantization")                                       # the Swift JANGH partition refuses a sidecar quantization plan (single owner: config.json)
        summary.update({
            "ffn_format": "jangtq2 (JANGH): Hadamard-32 over the input axis, odd-cubic codebook, one fp16 scale per output row",
            "ffn_bits_per_class": jh_hist, "ffn_methods": jh_methods, "ffn_affine_layers": aff_layers,
            "ffn_selection": "per module, out of sample on held-out input rows: RTN (least-squares row scale) or GPTQ (act order by the rotated diagonal)",
            "ffn_unit_gain": "folded into the fp16 row scale" if a.jh_gain == "w" else "not folded (raw row scales)",
            "attention_and_head": "affine, the JANG_4D allocation and encode", "affine_bits_per_class": hist, "affine_methods": methods,
            "awq": "pre_feedforward_layernorm is the source norm on JANGH layers (rotation replaces the fold); affine FFN layers keep their fold"})
        jc["quantization_summary"] = summary
    if a.heldout:
        jc["heldout"] = json.loads(Path(a.heldout).read_text())
    for k, v in SAMPLING.items():
        assert jc["chat"]["sampling_defaults"][k] == gen[k] == v, f"sampling contract: {k} differs between the two files"
    (tmp / "jang_config.json").write_text(json.dumps(jc, indent=1))
    roots = sorted(p.name for p in tmp.glob("*.safetensors"))
    assert all(r.startswith("model-") for r in roots) and len(list(tmp.glob("*index.json"))) == 1, roots
    tmp.rename(out)
    print(json.dumps({"bundle": str(out), "shards": len(shards), "bytes": total, "gib": round(total / 2 ** 30, 3), "bpw": jc["bpw"]["whole_model"], "methods": methods, "jangh_methods": jh_methods,
                      "n_params": N_PARAMS, "draft_sha256": draft_sha}, indent=1))


if __name__ == "__main__":
    main()
