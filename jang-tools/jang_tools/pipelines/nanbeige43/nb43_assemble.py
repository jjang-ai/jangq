"""Assemble a Nanbeige4.3-33B JANG affine bundle from an encoded arm (INTERNAL, 2026-10-25).

Bundle root = model-*.safetensors + ONE model.safetensors.index.json + metadata / tokenizer files (no sidecars).
  config.json            source config + `quantization` (== `quantization_config`): top-level default plus an explicit
                         {group_size, bits, mode} entry for EVERY quantized module under its LIVE module path
  generation_config.json vendor keys kept verbatim; the keys the vendor omitted filled from the model card's
                         "Agentic and tool-use tasks" row: temperature 1.0, top_p 0.95, max_new_tokens 65536
  jang_config.json       format / profile / source / calibration / quantization / runtime / capabilities / chat
                         (chat.sampling_defaults == generation_config sampling: hard-checked here)
  chat_template.jinja    the vendor template verbatim (also still inside tokenizer_config.json)
  tokenizer.json, tokenizer.model, tokenizer_config.json, special_tokens_map.json, added_tokens.json  (verbatim)
Capabilities family is `llama` (the checkpoint's model_type), NOT vMLX's `nanbeige` row: that row is the looped
Nanbeige 4.2 contract (44 KV slots, speculative verifier disabled); 4.3 is a plain 52-layer Llama, measured
(eval/ref_parity.json). Parsers are stamped explicitly: qwen3 reasoning (template opens <think>), xml_function tools.
"""
from __future__ import annotations

import argparse, hashlib, json, shutil, sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment  # noqa: E402

HOME = Path.home()
SRC = HOME / "models/Nanbeige/Nanbeige4.3-33B"
CAL = HOME / "nb43t/calib"
REVISION = "c1093c501cc6460427c0ac634db7223d0450c0ee"
GS = 64
SHARD_BYTES = 5 * 10 ** 9
TOK_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
AGENTIC = {"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 65536}
REASONING_CHAT = {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 262144}


def order_key(k):
    if k.startswith("model.embed_tokens"):
        return (-1, k)
    if k.startswith("model.layers."):
        return (int(k.split(".")[2]), k)
    return (10 ** 6, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--profile", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--plan", required=True); ap.add_argument("--heldout", default="")
    ap.add_argument("--method-label", required=True, help='e.g. "GPTQ + AWQ + imatrix"')
    a = ap.parse_args()
    enc, out = Path(a.enc), Path(a.out)
    assert not out.exists(), f"{out} exists (never rewrite a bundle in place)"
    tmp = out.with_name("." + out.name + ".incoming"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    rep = json.loads((enc / "report.json").read_text())
    bits, tens, awq = {}, {}, {}
    for f in sorted(enc.glob("L*.safetensors")) + [enc / "head.safetensors"]:
        d, meta = mx.load(str(f), return_metadata=True)
        bits.update(json.loads(meta["bits"])); tens.update(d)
        awq.update({f"{f.stem}.{g}": v for g, v in json.loads(meta.get("awq", "{}")).items()})
    plan = json.loads(Path(a.plan).read_text())
    assert bits == plan, "encoded bits differ from the plan"

    # shards in model order, then alignment rewrite (fails closed)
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
    (tmp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wmap}, indent=2))

    cfg = json.loads((SRC / "config.json").read_text())
    top = max(set(bits.values()), key=lambda b: sum(1 for v in bits.values() if v == b))
    q = {"group_size": GS, "bits": top, "mode": "affine"}
    for k in sorted(bits, key=order_key):
        q[k] = {"group_size": GS, "bits": bits[k], "mode": "affine"}
    cfg["quantization"] = q; cfg["quantization_config"] = q
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))

    gen = json.loads((SRC / "generation_config.json").read_text())
    filled = {}
    for k, v in {"do_sample": True, **AGENTIC}.items():
        if k not in gen:
            gen[k] = v; filled[k] = v
    (tmp / "generation_config.json").write_text(json.dumps(gen, indent=2))

    for f in TOK_FILES:
        shutil.copy2(SRC / f, tmp / f)
    template = json.loads((SRC / "tokenizer_config.json").read_text())["chat_template"]
    (tmp / "chat_template.jinja").write_text(template, encoding="utf-8")

    H, I, V, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    N_PARAMS = L * (2 * H * H + 2 * H * kv + 3 * H * I) + 2 * V * H     # linear + embedding params (norms excluded)
    cmeta = json.loads((CAL / "dense/meta.json").read_text())
    hist = {}
    for k, b in bits.items():
        c = k.split(".")[-1]
        hist.setdefault(c, {}); hist[c][str(b)] = hist[c].get(str(b), 0) + 1
    methods = {}
    for k in bits:
        m = rep.get(k, {}).get("method", "?").split(" (")[0]
        methods[m] = methods.get(m, 0) + 1
    alphas = [(g.split(".")[1], v["alpha"]) for g, v in awq.items()]          # one entry per fold site (layer x group)
    sampling = dict(AGENTIC)
    jc = {
        "format": "jang", "format_version": 2, "format_name": f"JANG affine ({a.method_label})",
        "model_name": a.name, "profile": a.profile,
        "bpw": {"whole_model": round(total * 8 / N_PARAMS, 3),
                "rule": f"model-* shard bytes x 8 / BF16 source linear+embedding parameter count ({N_PARAMS / 1e9:.2f}B)"},
        "source": {"repo": "Nanbeige/Nanbeige4.3-33B", "revision": REVISION, "license": "apache-2.0", "model_type": "llama"},
        "calibration": {
            "tokens": cmeta.get("rows"), "domains": cmeta.get("domain_tokens"),
            "thinking_split_tokens": cmeta.get("thinking_split_tokens"), "prompt_tokens": cmeta.get("prompt_tokens"),
            "model_generated_tokens": cmeta.get("generated_tokens"), "programming_languages": cmeta.get("programming_languages"),
            "capture": "native HF BF16 forward of the pinned release on 2x B300, TF32 off; uncentered E[x x^T] per linear input "
                       "(fp32 products folded into fp64), 1,048,576 rows every group, lm_head input included",
            "held_out": "40 B300 examples (5 domains, thinking on/off) + 316 local code / docs / agentic XML-tool sequences, "
                        "none in any statistic (exact-render and 32-gram checks)"},
        "quantization": {
            "mode": "affine", "group_size": GS, "scales_biases": "bfloat16",
            "allocation": "measured (JANG_<n>D): per-module RTN error under the captured Hessian, converted to dev KL by "
                          "per-class coefficients measured on this model, water-filled under a byte budget"
                          if a.profile.endswith("D") else "fixed tiers (JANG_<n>M)",
            "bits_per_class": hist, "methods": methods,
            "gptq": "column-sequential, block 128, natural order, damp 0.01*mean(diag) ladder x10..x1000; kept per tensor only "
                    "where it beat the imatrix fit on the same Hessian; shipped only after beating the AWQ+imatrix control "
                    "on held-out KL AND top-1" if methods.get("gptq") else "not used",
            "awq": "power-of-two scales folded into input_layernorm (q/k/v) and post_attention_layernorm (gate/up); alpha "
                   "searched per site from {0,0.1,..,0.5} with 0 always scored; fold proven exact per site",
            "awq_alphas": {f"{g}={al}": sum(1 for x in alphas if x == (g, al)) for g, al in sorted(set(alphas))},
            "imatrix": "per-group activation-weighted range search (weights diag(H) after the AWQ transform)",
            "embed_tokens": f"affine {bits['model.embed_tokens']}-bit RTN", "lm_head": f"affine {bits['lm_head']}-bit, final-norm-output Hessian",
            "norms": "bf16 (AWQ-folded where a fold was taken)"},
        "runtime": {"model_type": "llama", "num_hidden_layers": 52, "looped": False,
                    "looped_evidence": "no loop fields / tensors; plain 52-layer MLX forward matches the vendor HF BF16 reference "
                                       "(KL 0.0012, top-1 98.9%); a 4.2-style 2-loop forward gives KL 9.6",
                    "norm_convention": "plain_rmsnorm (weight * x_hat; NO +1)",
                    "attention": "56 q / 8 kv heads, head_dim 128, RoPE theta 1.2e8, no rope scaling, 512K context",
                    "lm_head": "untied", "massive_activation_channel": 4086},
        "capabilities": {"family": "llama", "reasoning_parser": "qwen3", "tool_parser": "xml_function",
                         "think_in_template": True, "supports_tools": True, "supports_thinking": True,
                         "modality": "text", "modalities": {"text": True, "vision": False, "audio": False, "video": False},
                         "has_vision": False, "has_audio": False, "has_video": False, "cache_type": "kv"},
        "chat": {
            "reasoning": {"supported": True, "parser": "qwen3", "default_enabled": True, "enable_kwarg": "enable_thinking",
                          "think_in_template": True, "off_prefill": "<think>\n\n</think>\n\n",
                          "preserve_thinking_kwarg": "preserve_thinking", "preserve_thinking_default": True,
                          "note": "the template keeps earlier turns' reasoning unless preserve_thinking=False is passed; the "
                                  "card recommends keeping it for multi-turn tool use and code-agent work"},
            "tool_calling": {"supported": True, "parser": "xml_function", "call_format": "xml", "template_kwarg": "tool_call_format",
                             "call_format_options": ["xml", "json"], "call_format_default": "xml",
                             "vendor_parser_names": {"vllm_sglang_tool_call_parser": "qwen3_coder", "reasoning_parser": "qwen3"},
                             "results": "role=tool messages render as <tool_response> blocks inside a user turn"},
            "sampling_defaults": {**sampling, "source": "vendor model card, 'Agentic and tool-use tasks' row (default preset)"},
            "sampling_presets": {"agentic": dict(AGENTIC), "reasoning_chat": dict(REASONING_CHAT)},
            "stop_token_ids": [166101],
            "bos": "the template renders <|im_start|> itself; never add another BOS when tokenizing the rendered prompt",
            "template_kwargs_defaults": {"enable_thinking": True, "preserve_thinking": True, "tool_call_format": "xml"},
            "context_length": {"native": cfg["max_position_embeddings"]}},
    }
    if a.heldout:
        jc["heldout"] = json.loads(Path(a.heldout).read_text())
    for k in ("temperature", "top_p", "max_new_tokens"):
        assert jc["chat"]["sampling_defaults"][k] == gen[k], f"sampling contract: {k} differs between the two files"
    (tmp / "jang_config.json").write_text(json.dumps(jc, indent=1))
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp.iterdir()) if p.is_file()}
    tmp.rename(out)
    print(json.dumps({"bundle": str(out), "shards": len(shards), "bytes": total, "gib": round(total / 2 ** 30, 3),
                      "bpw": jc["bpw"]["whole_model"], "generation_config_filled": filled, "sha256": sums}, indent=1))


if __name__ == "__main__":
    main()
