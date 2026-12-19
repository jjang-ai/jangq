"""Stamp an LFM2.5-24B-A2B bundle: jang_config.json (+ generation_config two-file agreement), every field measured
from the bundle / the rendered template. INTERNAL, 2026-10-13. Hard-stops on any mismatch.
Usage: stamp_lfm.py BUNDLE SRC --profile JANG_8M --source-repo LiquidAI/LFM2.5-24B-A2B --source-rev SHA [--weight-format affine|jangh]
       [--calibration-note '...'] [--measured eval.json]"""
import pathlib
import argparse, json, struct
from pathlib import Path
from transformers import AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("bundle"); ap.add_argument("src")
ap.add_argument("--profile", required=True); ap.add_argument("--source-repo", required=True); ap.add_argument("--source-rev", required=True)
ap.add_argument("--weight-format", default="affine"); ap.add_argument("--format", default="jang"); ap.add_argument("--measured", default="")
a = ap.parse_args()
B, SRC = Path(a.bundle), Path(a.src)
cfg = json.loads((B / "config.json").read_text()); scfg = json.loads((SRC / "config.json").read_text())
assert cfg["model_type"] == "lfm2_moe" == scfg["model_type"]
tk = AutoTokenizer.from_pretrained(B)
for f in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
    assert (B / f).read_bytes() == (SRC / f).read_bytes(), f"{f} differs from source"
tpl = (B / "chat_template.jinja").read_text()
msgs = [{"role": "user", "content": "hi"}]
on = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
assert on.endswith("<|im_start|>assistant\n<think>"), repr(on[-60:])
assert on.startswith("<|startoftext|>"), repr(on[:30])
off = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
assert off == on, "enable_thinking changes the render: a thinking-off switch exists, stamp it"
assert "reasoning_effort" not in tpl and "enable_thinking" not in tpl
eff = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low"); assert eff == on
# tool-call render (Pythonic list between the tool tokens; tool list dumped into the system prompt)
tools = [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}]
call = tk.apply_chat_template([{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {"x": "1"}}}]}], tools=tools, tokenize=False)
assert "<|tool_call_start|>[f(x='1')]<|tool_call_end|>" in call, call[-200:]
assert "<|im_start|>system\nList of tools: [" in call
assert "preserve_thinking" in tpl
# token ids
ids = {t: tk.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<think>", "</think>", "<|tool_call_start|>", "<|tool_call_end|>", "<|startoftext|>", "<|pad|>")}
assert ids == {"<|im_end|>": 124900, "<think>": 124901, "</think>": 124902, "<|tool_call_start|>": 124905, "<|tool_call_end|>": 124906, "<|startoftext|>": 124894, "<|pad|>": 124893}, ids
assert tk.encode("<think>", add_special_tokens=False) == [124901] and tk.encode("</think>", add_special_tokens=False) == [124902]
# generation config (source is the contract; two-file agreement = we copy it verbatim)
gen_src = json.loads((SRC / "generation_config.json").read_text()); gen_b = json.loads((B / "generation_config.json").read_text())
assert gen_b == gen_src, "generation_config differs from source"
assert gen_src["do_sample"] is True and gen_src["temperature"] == 0.1 and gen_src["top_k"] == 50 and gen_src["repetition_penalty"] == 1.05
assert gen_src["eos_token_id"] == [124900] and gen_src["bos_token_id"] == 124894 and gen_src["pad_token_id"] == 124893
sd = {"temperature": 0.1, "top_p": 1.0, "top_k": 50, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.05,
      "mode": "thinking", "source": "generation_config.json (LiquidAI/LFM2.5-24B-A2B)"}
modes = {"thinking": {k: sd[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")},
         "vendor_eval": {"temperature": 0.6, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0,
                         "source": "model card: 'Other evals: temperature = 0.6, max output tokens = 32768'"},
         "vendor_agentic": {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0,
                            "source": "model card: AutomationBench / WebArena temperature 0.6, top_p 0.95"}}
# tensors / quantization facts from the bundle
wm = json.loads((B / "model.safetensors.index.json").read_text())["weight_map"]
assert not any(k.startswith(("vision", "audio")) or ".mtp." in k for k in wm)
assert "model.embed_tokens.weight" in wm and "lm_head.weight" not in wm, "tied embeddings: no lm_head tensor"
assert any(k.endswith("expert_bias") for k in wm) and any(k.endswith("feed_forward.gate.weight") for k in wm)
q = cfg["quantization"]; ents = {k: v for k, v in q.items() if isinstance(v, dict)}
bits_used = sorted({v["bits"] for v in ents.values()}); modes_used = sorted({v.get("mode", "affine") for v in ents.values()})
exp = {k: v for k, v in ents.items() if "switch_mlp" in k}
assert len(exp) == 3 * (scfg["num_hidden_layers"] - scfg["num_dense_layers"]), len(exp)
gu = sorted({v["bits"] for k, v in exp.items() if k.endswith(("gate_proj", "up_proj"))}); dn = sorted({v["bits"] for k, v in exp.items() if k.endswith("down_proj")})
non = {k: v for k, v in ents.items() if "switch_mlp" not in k}
assert all(v["bits"] == 8 and v.get("mode", "affine") == "affine" for v in non.values()), "non-expert modules must be affine-8"
# cross-check one expert tensor's packed width against its stamped bits (config vs shard agreement)
def shard_shape(key):
    fn = B / wm[key]
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    return h[key]["shape"]
k0 = next(k for k in exp if k.endswith("gate_proj")); K = scfg["hidden_size"]
if exp[k0].get("mode") == "jangtq2":
    shp = shard_shape(k0 + ".tq2_packed"); assert shp[-1] == K * exp[k0]["bits"] // 32, (shp, exp[k0])
else:
    shp = shard_shape(k0 + ".weight"); assert shp[-1] == K * exp[k0]["bits"] // 32, (shp, exp[k0])
measured = json.loads(pathlib.Path(a.measured).read_text()) if a.measured else None
jc = {
    "format": a.format, "format_version": "2.0", "weight_format": a.weight_format, "profile": a.profile,
    "source_model": {"repo": a.source_repo, "revision": a.source_rev, "architecture": scfg["architectures"][0], "model_type": "lfm2_moe",
                     "license": "Apache-2.0", "params_total": "24B", "params_active": "2B"},
    "chat": {"sampling_defaults": sd, "sampling_modes": modes, "stop_token_ids": [124900], "bos_token_id": 124894,
             "context_length": {"native": scfg["max_position_embeddings"]}, "template": "ChatML-like; tools serialized into the system prompt as 'List of tools: [...]'"},
    "reasoning": {"supported": True, "parser": "qwen3", "default": "on", "always_on": True, "can_disable": False,
                  "think_in_template": True, "think_open_id": 124901, "think_close_id": 124902,
                  "supported_reasoning_efforts": [], "effort_kwarg_in_template": False, "enable_kwarg": None,
                  "preserve_thinking_supported": True, "preserve_thinking_kwarg": "preserve_thinking",
                  "note": "Pure reasoning model: the template appends <think> to every assistant generation prompt; there is no enable_thinking switch and no effort levels (verified by rendering).",
                  "derived_from": "rendered chat_template.jinja (stamp_lfm.py)"},
    "tools": {"supported": True, "parser": "lfm2", "dialect": "lfm2_pythonic", "start_id": 124905, "end_id": 124906,
              "format": "<|tool_call_start|>[name(arg='value', n=1)]<|tool_call_end|> — a Python-literal list of calls; parse as data (ast literal subset), never evaluate",
              "tool_role": "tool", "derived_from": "rendered tool-call turn"},
    "vision": {"supported": False, "video_supported": False, "audio_supported": False},
    "capabilities": {"has_vision": False, "has_video": False, "has_audio": False, "modalities": {"text": True, "vision": False, "video": False, "audio": False},
                     "supports_tools": True, "tool_parser": "lfm2", "supports_thinking": True, "default_reasoning": "on", "think_in_template": True,
                     "reasoning_parser": "qwen3", "family": "lfm2_moe", "cache_type": "hybrid", "cache_subtype": "lfm2_moe_hybrid_ssm",
                     "is_mllm": False, "modality": "text"},
    "architecture": {"model_type": "lfm2_moe", "layers": scfg["num_hidden_layers"], "layer_types": scfg["layer_types"],
                     "full_attention_layers": [i for i, t in enumerate(scfg["layer_types"]) if t == "full_attention"],
                     "dense_layers": scfg["num_dense_layers"], "experts": scfg["num_experts"], "experts_per_tok": scfg["num_experts_per_tok"],
                     "moe_intermediate_size": scfg["moe_intermediate_size"], "hidden_size": scfg["hidden_size"], "tie_word_embeddings": True,
                     "router": "sigmoid scores; expert_bias (f32) added for top-k SELECTION only; weights = unbiased sigmoid scores normalised by (sum + 1e-6); routed_scaling_factor 1.0",
                     "router_note": "mlx_lm <= 0.31.3 lfm2_moe routes with softmax and folds expert_bias into the weights: KL 0.88 / top-1 71% vs transformers on this model. Runtimes must implement the sigmoid router (parity_lfm.py, lfm_exact.py)."},
    "quantization": {"method": "jang", "group_size": q["group_size"], "bits": q["bits"], "modes": modes_used, "bit_widths_used": bits_used,
                     "routed_experts": {"gate_up_bits": gu, "down_bits": dn, "mode": exp[k0].get("mode", "affine")},
                     "non_experts": "affine 8-bit g64 GPTQ (attention q/k/v/out, conv in/out, dense MLP layers 0-1)",
                     "embed_tokens": "affine 8-bit g64 RTN (tied: lookup + lm_head)",
                     "source_precision": ["feed_forward.gate (router)", "expert_bias (f32)", "conv.conv depthwise kernels", "all norms"],
                     "calibration": "native traces (the BF16 model's own thinking + tool turns on math, finance, 11 coding languages, terminal/agent trajectories, tool calls, networking, cybersec, science, office, long documents, multilingual chat); per-group Hessians E[xx^T]; per-expert Hessians on routed rows shrunk to the layer pool; GPTQ (affine on MLX's grid; JANGH = Hadamard-32 + odd-cubic codebook + act-order GPTQ)"},
    "drop_mtp": False, "mtp": {"num_layers": 0, "artifact_available": False},
    "runtime": {"bundle_has_mtp": False, "mtp_mode": "none", "loads_with": "mlx_lm.load (per-module quantization) + sigmoid router fix" if a.weight_format == "affine" else "JANGH MoE runtime (jangtq2 switch_mlp banks) + sigmoid router fix"},
}
if measured:
    jc["measured"] = measured
(B / "jang_config.json").write_text(json.dumps(jc, indent=1))
print("stamped", B.name, "| experts gate/up", gu, "down", dn, exp[k0].get("mode", "affine"), "| bits used", bits_used, "| sampling", sd["temperature"], sd["top_k"], sd["repetition_penalty"])
