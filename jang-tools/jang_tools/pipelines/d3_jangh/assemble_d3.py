"""Assemble a d3 / d3-turbo JANG bundle from an encode_d3.py layer directory (INTERNAL, 2026-10-22).

Layout (the shipped Qwen3.8-27B JANG bundle's, plus the decision sidecar):
  root      model-0000i-of-0000n.safetensors (aligned, <= 4 GiB) + ONE model.safetensors.index.json; config.json,
            jang_config.json, tokenizer.json / tokenizer_config.json / vocab.json / merges.txt, chat_template.jinja,
            preprocessor_config.json, video_preprocessor_config.json, LICENSE, NOTICE (Apache-2.0)
  decision/ decision_config.json + readout.safetensors (FP32 [255, 5120], byte-identical to the source; sha256 in
            jang_config) — never a root tensor file (bundle-root rule)
Tensors: language_model.model.layers.* from ENC (affine weight/scales/biases, JANGH tq2_packed/tq2_scales, folded raw
norms), language_model.model.embed_tokens affine 8, language_model.model.norm raw bf16, vision_tower.* affine 8 for every
Linear / Embedding whose input width divides 64 (blocks.N.mlp.linear_fc2, in 4304, and patch_embed stay bf16), biases
bf16. Norms are stored RAW (HF (1 + w) convention, AWQ-folded): config + text_config + jang_config declare
norm_convention "qwen3_5_language_mlx_plus_one" (vmlx-swift shifts only on a recognized marker).
Not shipped: the vendor's remote-code .py files and auto_map (they cannot load quantized weights), MODEL_MANIFEST.json
(its sha256 list describes the BF16 files), assets/.
  python assemble_d3.py --src SRC --enc ENC --out BUNDLE --profile JANG_4M [--calib-summary JSON]"""
from __future__ import annotations

import argparse, hashlib, json, shutil, sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment  # noqa: E402

GS = 64
MAX_SHARD = 4 * 1024**3
COPY = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja", "preprocessor_config.json",
        "video_preprocessor_config.json", "LICENSE", "NOTICE")
MARK = "qwen3_5_language_mlx_plus_one"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path); ap.add_argument("--enc", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--profile", required=True)
    ap.add_argument("--calib-summary", type=Path)
    a = ap.parse_args()
    assert not a.out.exists(), f"{a.out} exists (never rewrite a bundle in place)"
    part = a.out.with_name("." + a.out.name + ".partial")
    shutil.rmtree(part, ignore_errors=True); part.mkdir(parents=True)
    scfg = json.loads((a.src / "config.json").read_text())
    sidx = json.loads((a.src / "model.safetensors.index.json").read_text())["weight_map"]
    q = {"group_size": GS, "bits": 8, "mode": "affine"}
    tensors, reports = {}, []
    # ---- text layers
    for L in range(scfg["text_config"]["num_hidden_layers"]):
        f = a.enc / f"L{L:02d}.safetensors"
        assert f.exists(), f"missing {f}"
        tensors.update(mx.load(str(f)))
        rep = json.loads(f.with_suffix(".json").read_text()); reports.append(rep)
        for name, m in rep["modules"].items():
            fmt, bits = m["format"].split("-")
            key = f"language_model.model.layers.{L}.{name}"
            if fmt == "bf16":
                q[key] = False          # mlx convention: this Linear is not quantized (weight stored bf16)
            else:
                q[key] = {"group_size": GS, "bits": int(bits), "mode": "affine"} if fmt == "affine" else {"mode": "jangtq2", "bits": int(bits), "rotation": "hadamard32"}
    # ---- source tensors outside the text layers
    src_shards = {}

    def src(name):     # one mx.load per shard: every lazily loaded array keeps its file open (EMFILE at ~256)
        f = sidx[name]
        if f not in src_shards:
            src_shards[f] = mx.load(str(a.src / f))
        return src_shards[f][name]
    for name in sidx:
        if name.startswith("language_model.layers."):
            continue
        t = src(name)
        if name == "language_model.embed_tokens.weight":
            w, s, b = mx.quantize(t, group_size=GS, bits=8)
            k = "language_model.model.embed_tokens"
            tensors[f"{k}.weight"], tensors[f"{k}.scales"], tensors[f"{k}.biases"] = w, s, b
            q[k] = {"group_size": GS, "bits": 8, "mode": "affine"}
        elif name == "language_model.norm.weight":
            tensors["language_model.model.norm.weight"] = t
        elif name.startswith("visual."):
            k = "vision_tower." + name[len("visual."):]
            base = k.rsplit(".", 1)[0]
            quantizable = name.endswith(".weight") and t.ndim == 2 and t.shape[1] % GS == 0 and ("pos_embed" in name or "linear" in name or ".attn." in name or "merger" in name)
            if quantizable:
                w, s, b = mx.quantize(t, group_size=GS, bits=8)
                tensors[f"{base}.weight"], tensors[f"{base}.scales"], tensors[f"{base}.biases"] = w, s, b
                q[base] = {"group_size": GS, "bits": 8, "mode": "affine"}
            else:
                tensors[k] = t
        else:
            raise SystemExit(f"unexpected source tensor {name}")
    for k, v in tensors.items():
        assert not k.startswith("mtp.") and "lm_head" not in k, k
    # ---- shards
    shards, cur, cb, wmap = [], {}, 0, {}

    def flush():
        nonlocal cur, cb
        if cur:
            fn = f"model-{len(shards) + 1:05d}-of-XXXXX.safetensors"
            mx.save_safetensors(str(part / fn), cur, metadata={"format": "mlx"})
            rewrite_aligned_safetensors(part / fn)
            shards.append(fn); wmap.update({k: fn for k in cur}); cur, cb = {}, 0
    for k in sorted(tensors):
        cur[k] = tensors[k]; cb += tensors[k].nbytes
        if cb >= MAX_SHARD:
            flush()
    flush()
    n = len(shards)
    for fn in shards:
        (part / fn).rename(part / fn.replace("XXXXX", f"{n:05d}"))
    wmap = {k: v.replace("XXXXX", f"{n:05d}") for k, v in wmap.items()}
    total = sum((part / f).stat().st_size for f in set(wmap.values()))
    (part / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"format": "mlx", "total_size": total}, "weight_map": dict(sorted(wmap.items()))}, indent=1))
    assert sum(verify_safetensors_alignment(part / f)[1] for f in set(wmap.values())) == 0
    # ---- config
    cfg = {k: v for k, v in scfg.items() if k not in ("auto_map", "custom_pipelines")}
    cfg["text_config"] = dict(scfg["text_config"]); cfg["text_config"]["mtp_num_hidden_layers"] = 0
    cfg["norm_convention"] = MARK; cfg["text_config"]["norm_convention"] = MARK
    cfg["quantization"] = q; cfg["quantization_config"] = q
    if any(isinstance(v, dict) and v.get("mode") == "jangtq2" for v in q.values()):
        from jangtq2.format import codebook, cubic_params
        cfg["jangtq"] = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic",
                         "codebooks": {str(b): {"alpha": cubic_params(b)[0], "beta": cubic_params(b)[1], "levels": [float(x) for x in codebook(b)]} for b in (2, 3, 4)}}
    alphas = [r["awq"] for r in reports]
    cfg["awq"] = {"folded_into": "producing RMSNorm (gate/up input, attention / GDN input) and up rows (down input)",
                  "formula": "(stored+1)/s - 1", "per_layer_alpha": {str(r["layer"]): {g: v["alpha"] for g, v in r["awq"].items()} for r in reports}}
    (part / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in COPY:
        if (a.src / f).exists():
            shutil.copy2(a.src / f, part / f)
    (part / "decision").mkdir()
    for f in ("decision_config.json", "readout.safetensors"):
        shutil.copy2(a.src / f, part / "decision" / f)
        assert sha256(a.src / f) == sha256(part / "decision" / f)
    dc = json.loads((a.src / "decision_config.json").read_text())
    rev = (a.src / ".source_revision").read_text().split()
    bits_hist = {}
    for v in q.values():
        if isinstance(v, dict):
            key = f"{v['mode']}-{v['bits']}"; bits_hist[key] = bits_hist.get(key, 0) + 1
    methods = {}
    for r in reports:
        for m in r["modules"].values():
            methods[m["method"].split(" ")[0]] = methods.get(m["method"].split(" ")[0], 0) + 1
    jc = {
        "profile": a.profile,
        "source_model": {"repo": rev[0], "revision": rev[1], "architecture": scfg["architectures"][0], "model_type": scfg["model_type"]},
        "decision": {"format_id": dc["format_id"], "prompt": dc["prompt"], "attention_mode": dc["attention_mode"], "pooling": dc["pooling"],
                     "temperature": dc["temperature"], "codes": len(dc["codes"]), "readout": {"path": "decision/readout.safetensors", "dtype": "float32",
                     "shape": [255, scfg["text_config"]["hidden_size"]], "sha256": sha256(a.src / "readout.safetensors")},
                     "config": "decision/decision_config.json", "generates_text": False,
                     "contract": "one forward per question over the d3_format prompt (chat template, enable_thinking=False); last-position "
                                 "final-norm hidden (fp32) @ readout.T; codes past the question's option count masked; softmax(logits / T)"},
        "vision": {"supported": True, "video_supported": True, "processor": "preprocessor_config.json", "video_processor": "video_preprocessor_config.json"},
        "runtime": {"norm_convention": MARK, "bundle_has_mtp": False, "mtp_layers": 0, "lm_head": False},
        "quantization": {"bits": 8, "group_size": GS, "bit_widths_used": sorted({v["bits"] for v in q.values() if isinstance(v, dict)}),
                         "unquantized_linears": sorted(k for k, v in q.items() if v is False)},
        "quantization_summary": {"modes": bits_hist, "text_layer_methods": methods, "bundle_bytes": total, "bundle_gib": round(total / 2**30, 3),
                                 "method": "AWQ (alpha grid per group, folded) + GPTQ (Hessian from the d3 decision forward) with a never-worse-than-RTN guard; JANGH = Hadamard-32 + odd-cubic codebook + act-order GPTQ"},
    }
    if a.calib_summary and a.calib_summary.exists():
        jc["calibration"] = json.loads(a.calib_summary.read_text())
    (part / "jang_config.json").write_text(json.dumps(jc, indent=2))
    part.rename(a.out)
    print(f"ASSEMBLED {a.out}: {total / 2**30:.3f} GiB in {n} shards, modes {bits_hist}, text methods {methods}")


if __name__ == "__main__":
    main()
