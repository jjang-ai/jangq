"""Finalize + stamp Kolibri-1 / K2-Horizon / Diplodocus bundles exactly like the shipped JANGH bundles (INTERNAL tool).

Created by Jinho Jang (eric@jangq.ai) — 2026-10-05.
  * capabilities (jang_tools.capabilities.build_capabilities + family extras) in BOTH config.json and jang_config.json
  * chat contract per family (sampling defaults == generation_config.json, stop ids, reasoning modes / template flags)
  * plan block (bytes by format, bits histogram), calibration block, evaluation/ folder (KL + build report copied in)
  * fail-closed checks: root = model-* shards + ONE index (no other tensor file, no .py), alignment, every per-module
    quant entry matches a tensor, template renders for every advertised reasoning mode, sampling contract equality.
Usage: python -m jang_tools.kolibri_k2_stamp BUNDLE --contract kolibri1|k2_horizon|diplodoc [--eval-dir DIR]
                                             [--calib-summary JSON] [--write]
Without --write it only verifies and prints the blocks it would write.
"""
from __future__ import annotations

import argparse, json, shutil, sys
from pathlib import Path

from jang_tools.capabilities import build_capabilities
from jang_tools.format.aligned_safetensors import verify_safetensors_alignment

CONTRACTS = {
    "kolibri1": {
        "extras": {"default_reasoning": "on", "tool_response_role": "tool", "cache_subtype": "kolibri1_swa513_nope_full",
                   "reasoning_efforts": [], "supports_reasoning_toggle": True},
        "chat": {
            "eos_token_ids": [127906, 127901], "stop_token_ids": [127906],
            "reasoning": {"supported": True, "parser": "qwen3", "default_enabled": True, "default_mode": "think",
                          "modes": ["think", "no_think"], "template_flag": "enable_thinking",
                          "note": "reasoning_effort low/medium/high only swaps one system-prompt sentence; it is not a "
                                  "separate mode and is not advertised. OFF (enable_thinking=false or "
                                  "reasoning_effort='none') renders a CLOSED empty <think> block; ON lets the model open "
                                  "<think> itself (think_in_template=false)."},
            "thinking": {"supported": True, "template_flag": "enable_thinking", "default": "on"},
            "template_kwargs_defaults": {"enable_thinking": True},
            "tool_calling": {"format": "hermes", "open": "<tool_call>", "close": "</tool_call>",
                             "tool_result": "user turn with <tool_response> blocks (template merges consecutive tool messages)"},
            "tokenizer_note": "digits are split one at a time by design; transformers' fix_mistral_regex warning is a "
                              "false positive — never apply the fix.",
        },
        "modes_to_render": [{"enable_thinking": True}, {"enable_thinking": False}],
    },
    "k2_horizon": {
        "extras": {"default_reasoning": "on", "tool_response_role": "tool", "cache_subtype": "dense_kv",
                   "reasoning_efforts": [], "supports_reasoning_toggle": False},
        "chat": {
            "eos_token_ids": [250019, 1], "stop_token_ids": [250019],
            "reasoning": {"supported": True, "parser": "k2_horizon", "default_enabled": True, "default_mode": "think",
                          "modes": ["think"], "template_flag": None,
                          "note": "ONE mode, measured by Eric (2026-10-05): only reasoning_effort high (default, "
                                  "<ifm|think>) closes its think block; low / medium / none never closed. No off mode "
                                  "and no effort switch is advertised. Every historical assistant turn "
                                  "must carry a thinking field (reasoning_content) or the template raises."},
            "thinking": {"supported": True, "template_flag": None, "default": "always on"},
            "template_kwargs_defaults": {},
            "tool_calling": {"format": "k2_horizon", "open": "<ifm|tool_calls>", "close": "</ifm|tool_calls>",
                             "template_kwarg": {"tool_call_format": "xml (default) | xml_typed | json"},
                             "tool_result": "role tool (<|ifm|im_start|>tool)"},
        },
        "modes_to_render": [{}],
    },
    "diplodoc": {
        "extras": {"default_reasoning": "on", "tool_response_role": "tool", "cache_subtype": "dense_kv",
                   "reasoning_efforts": [], "supports_reasoning_toggle": False},
        "chat": {
            "eos_token_ids": [250019, 1], "stop_token_ids": [250019],
            "reasoning": {"supported": True, "parser": "k2_horizon", "default_enabled": True, "default_mode": "think",
                          "modes": ["think"], "template_flag": "reasoning_effort",
                          "mode_kwargs": {"think": {"reasoning_effort": "high"}},
                          "note": "ONE mode, measured by Eric (2026-10-05): only reasoning_effort high closes its think "
                                  "block; low / medium / none never closed on the base model or Diplodocus, so no off "
                                  "or effort switch is advertised (the preview notes' OFF=low claim is superseded). "
                                  "Always send high. Every historical assistant turn carries reasoning_content."},
            "thinking": {"supported": True, "template_flag": "reasoning_effort", "default": "always on (high)"},
            "template_kwargs_defaults": {"reasoning_effort": "high"},
            "tool_calling": {"format": "k2_horizon", "open": "<ifm|tool_calls>", "close": "</ifm|tool_calls>",
                             "template_kwarg": {"tool_call_format": "xml (Osaurus) | json"},
                             "tool_result": "role tool", "mcp_tool_names": "provider_tool (single underscore)"},
        },
        "modes_to_render": [{"reasoning_effort": "high"}],
    },
}

# Explicit opt-in: never reinterpret historical preview-2 or base-K2 bundles.
CONTRACTS["diplodoc_preview3"] = json.loads(json.dumps(CONTRACTS["diplodoc"]))
CONTRACTS["diplodoc_preview3"]["extras"].update({
    "reasoning_efforts": ["low", "high"], "supports_reasoning_toggle": True,
})
CONTRACTS["diplodoc_preview3"]["chat"]["reasoning"].update({
    "modes": ["think", "no_think"],
    "mode_kwargs": {"think": {"reasoning_effort": "high"}, "no_think": {"reasoning_effort": "low"}},
    "supported_reasoning_efforts": ["low", "high"],
    "reasoning_effort_transport": "chat_template_kwarg",
    "note": "Preview 3: high ON; low OFF uses the supplied prefilled empty block. Never medium. Preserve the historical thinking field for every assistant turn.",
})
CONTRACTS["diplodoc_preview3"]["chat"]["thinking"]["default"] = "on (high)"
CONTRACTS["diplodoc_preview3"]["modes_to_render"] = [{"reasoning_effort": "high"}, {"reasoning_effort": "low"}]

# Preview 4 (R11 u220, 2026-10-14): same prefilled-OFF template and reasoning contract as preview 3.
CONTRACTS["diplodoc_preview4"] = json.loads(json.dumps(CONTRACTS["diplodoc_preview3"]))
CONTRACTS["diplodoc_preview4"]["chat"]["reasoning"]["note"] = ("Preview 4: high ON (<ifm|think>); low OFF renders the closed empty <ifm|think_faster> block "
    "so generation starts in the answer. Never medium. Preserve the historical thinking field for every assistant turn; "
    "collapse a doubled <ifm|tool_calls> opener. Money: reasoning ON with the calculate tool.")


def fail(msg):
    raise SystemExit(f"STAMP FAIL: {msg}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jang_tools.kolibri_k2_stamp")
    ap.add_argument("bundle", type=Path); ap.add_argument("--contract", choices=sorted(CONTRACTS), required=True)
    ap.add_argument("--eval-dir", type=Path, default=None); ap.add_argument("--calib-summary", type=Path, default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--greedy-default", action="store_true",
                    help="stamp temperature 0 / do_sample false as the default (Eric 2026-10-05: Diplodocus is a math / "
                         "finance / exact-specifics model) in generation_config.json AND jang_config.chat.sampling_defaults")
    a = ap.parse_args(argv)
    b, C = a.bundle, CONTRACTS[a.contract]
    cfg = json.loads((b / "config.json").read_text()); jc = json.loads((b / "jang_config.json").read_text())
    gen = json.loads((b / "generation_config.json").read_text())
    if a.greedy_default:
        gen.update({"do_sample": False, "temperature": 0.0}); gen.pop("top_p", None); gen.pop("top_k", None)

    # ---- layout
    tensors = sorted(p.name for p in b.glob("*.safetensors"))
    if not tensors or any(not t.startswith("model-") for t in tensors):
        fail(f"root tensor files must all be model-* shards: {tensors}")
    if len(list(b.glob("*index.json"))) != 1:
        fail("exactly ONE *index.json allowed in the root")
    if list(b.glob("*.py")):
        fail("no .py files in a bundle (auto_map / trust_remote_code prompts)")
    if "auto_map" in cfg:
        fail("auto_map must be dropped")
    idx = json.loads((b / "model.safetensors.index.json").read_text())["weight_map"]
    if set(idx.values()) != set(tensors):
        fail("index shards != files on disk")
    bad = sum(verify_safetensors_alignment(b / t)[1] for t in tensors)
    if bad:
        fail(f"{bad} misaligned tensors")
    # every per-module quant entry has its tensors
    q = cfg.get("quantization", {})
    for path, ent in q.items():
        if not isinstance(ent, dict):
            continue
        need = [f"{path}.tq2_packed", f"{path}.tq2_scales"] if ent.get("mode") == "jangtq2" else [f"{path}.weight", f"{path}.scales", f"{path}.biases"]
        miss = [n for n in need if n not in idx]
        if miss:
            fail(f"quant entry {path} has no tensors {miss}")
    if bool(cfg.get("jangtq")) != any(isinstance(e, dict) and e.get("mode") == "jangtq2" for e in q.values()):
        fail("jangtq header and jangtq2 entries disagree")

    # ---- sampling contract (two-file rule)
    chat = json.loads(json.dumps(C["chat"]))
    sd = {k: gen[k] for k in ("temperature", "top_p", "top_k", "do_sample") if k in gen}
    if "temperature" not in sd or ("top_p" not in sd and sd.get("do_sample", True)):
        fail("generation_config.json lacks sampling defaults")
    chat["sampling_defaults"] = {**sd, "source": ("greedy default by owner decision (exact math / finance answers); "
                                                  "model card sampling T1.0 / top_p 0.95 remains valid") if a.greedy_default
                                 else "model card + generation_config.json (identical by construction)"}
    ge = gen.get("eos_token_id"); ge = ge if isinstance(ge, list) else [ge]
    if not set(chat["stop_token_ids"]) <= set(ge):
        fail(f"stop ids {chat['stop_token_ids']} not in generation_config eos {ge}")

    # ---- template renders for every advertised mode
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(b, trust_remote_code=False)
    msgs = [{"role": "user", "content": "What is 17% of 2,350?"}]
    for kw in C["modes_to_render"]:
        out = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        if not out.strip():
            fail(f"template renders empty for {kw}")
        if a.contract in ("diplodoc_preview3", "diplodoc_preview4"):
            suffix = "<ifm|think_faster>\n</ifm|think_faster>" if kw["reasoning_effort"] == "low" else "<ifm|think>\n"
            if not out.endswith(suffix):
                fail(f"preview-3 template lacks the required generation suffix for {kw}")
    tool = [{"type": "function", "function": {"name": "file_read", "description": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    tok.apply_chat_template(msgs, tools=tool, tokenize=False, add_generation_prompt=True, **C["modes_to_render"][0])

    # ---- capabilities
    caps = build_capabilities({**jc, "source_model": {**jc.get("source_model", {}), "architecture": cfg["model_type"]}}, cfg, b)
    if caps is None:
        fail("family not resolvable by jang_tools.capabilities")
    caps.update(C["extras"]); caps["cache_type"] = "kv"; caps["modality"] = "text"
    if caps["has_vision"] or caps["has_audio"] or caps["has_video"]:
        fail("these families are text-only")

    # ---- plan
    sizes = {}
    for t in tensors:
        sizes[t] = (b / t).stat().st_size
    hist = {}
    for path, ent in q.items():
        if isinstance(ent, dict):
            k = f"{ent.get('mode')}{ent.get('bits')}"
            hist[k] = hist.get(k, 0) + 1
    plan = {"total_gib": round(sum(sizes.values()) / 2**30, 3), "module_format_histogram": hist}

    jc["capabilities"] = caps; jc["chat"] = chat; jc["plan"] = plan
    if jc.get("format") == "jangtq2":
        jc["format_name"] = "JANGH"; jc["jangtq"] = cfg["jangtq"]
        jc.pop("quantization", None)            # Swift JANGH partition: config.json owns the quantization plan
    if a.calib_summary:
        jc["calibration"] = json.loads(a.calib_summary.read_text())
    cfg["capabilities"] = caps
    print(json.dumps({"capabilities": caps, "chat": chat, "plan": plan}, indent=1)[:4000])
    if not a.write:
        print("verify-only: OK (pass --write to stamp)"); return
    if a.eval_dir:
        dst = b / "evaluation"; dst.mkdir(exist_ok=True)
        for f in a.eval_dir.glob("*.json"):
            shutil.copy2(f, dst / f.name)
    (b / "config.json").write_text(json.dumps(cfg, indent=2)); (b / "jang_config.json").write_text(json.dumps(jc, indent=2))
    (b / "generation_config.json").write_text(json.dumps(gen, indent=2))
    print(f"STAMPED {b.name} ({a.contract})")


if __name__ == "__main__":
    main()
