"""Stamp a Qwen3.8-27B JANG / JANGH bundle built without MTP and shipping the DFlash2 drafter (2026-10-05).

Every serving field is MEASURED from the bundle, never assumed:

  reasoning   rendered from the bundle's own chat template: the no-kwarg generation prompt must end with an OPEN
              think tag (think_in_template), enable_thinking=False must prefill a CLOSED block, the accepted
              reasoning_effort values are the ones the template does not raise on, the default effort is the one whose
              render equals the no-kwarg render, preserve_thinking default is read from a rendered history turn.
  tools       an assistant tool call is rendered through the template; the literal decides the dialect
              (`<function=` -> xml_function -> parser `qwen3_coder`; `<tool_call>{` -> json -> parser `qwen`).
  parsers     the derived names must (1) equal capabilities.FAMILY_MAP for the model_type, (2) be registered in the
              vMLX Python runtime (ToolParserManager / reasoning registry) when --vmlx-src is given, and (3) be named in
              vmlx-swift's ToolCallFormat when --swift-src is given. Any disagreement is a HARD STOP.
  sampling    the vendor card's two presets (stamp_qwen38_27b.SAMPLING_MODES); the thinking preset must equal the
              bundle's generation_config.json, else HARD STOP.
  modality    vision = model.visual.* tensors present in the index; video = video_preprocessor_config.json present.
  MTP         none: the index must hold no mtp.* tensor and text_config.mtp_num_hidden_layers must be 0.
  drafter     --drafter SRC copies the z-lab DFlash2 checkpoint into <bundle>/dflash2/ (subfolder: the bundle root keeps
              only model-* shards + ONE index), checks it against the target (hidden size, vocab, target layer count,
              target_layer_ids range, mask token id), records sha256, stamps capabilities.draft_strategy "dflash2".
  quant       format "jangtq2" when any module is JANGH (dense banks, needs the JANG loader); otherwise NO format key
              (Qwen D-series serving-metadata stamp: stock affine weights, vmlx is_jang_model -> stock mlx_vlm).
              Per-format module counts and bits from config.json quantization, bpw from shard bytes.
  layout      root holds only model-*.safetensors + one index; every shard 64-byte aligned.

  python -m jang_tools.stamp_qwen38_27b_jangh BUNDLE --profile JANGH2 --source-repo Qwen/Qwen3.8-27B \
      [--drafter DIR] [--calib-summary JSON] [--eval-dir DIR] [--vmlx-src DIR] [--swift-src DIR] [--write]
Without --write it prints the stamp and changes nothing."""
from __future__ import annotations

import argparse, hashlib, json, re, shutil, sys
from collections import Counter
from pathlib import Path

from ._json_utils import write_json_object_atomic
from .capabilities import FAMILY_MAP, build_capabilities, write_validated_jang_config
from .stamp_qwen38_27b import SAMPLING_MODES

EFFORT_CANDIDATES = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class StampError(RuntimeError):
    pass


def _fail(msg):
    raise StampError(msg)


def probe_template(b: Path) -> dict:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(str(b))
    u = [{"role": "user", "content": "hi"}]
    r = lambda msgs, **kw: tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    base = r(u)
    on = r(u, enable_thinking=True); off = r(u, enable_thinking=False)
    m = re.search(r"(<think>\n)$", base)
    think_in_template = bool(m)
    open_tag = "<think>" if m else None
    mo = re.search(r"(<think>\s*</think>\s*)$", off)
    if not mo:
        _fail("enable_thinking=False does not prefill a closed think block; reasoning-off contract unknown")
    efforts = []
    for e in EFFORT_CANDIDATES:
        try:
            r(u, reasoning_effort=e)
        except Exception:  # the template rejects this value: not a supported effort
            continue
        efforts.append(e)
    default_effort = [e for e in efforts if r(u, reasoning_effort=e) == base]
    if len(default_effort) != 1:
        _fail(f"default reasoning effort ambiguous: no-kwarg render equals {default_effort}")
    # an invalid value must raise, otherwise the effort list is meaningless
    try:
        r(u, reasoning_effort="__not_an_effort__")
        rejects_invalid = False
    except Exception:  # expected: the template raises on an unknown effort
        rejects_invalid = True
    if not rejects_invalid:
        _fail("template accepts any reasoning_effort; efforts not enumerable")
    # preserve_thinking: does a historical assistant turn keep its reasoning?
    hist = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "reasoning_content": "SECRET_REASONING"},
            {"role": "user", "content": "q2"}]
    keeps_default = "SECRET_REASONING" in r(hist)
    pk = {}
    for v in (True, False):
        try:
            pk[v] = "SECRET_REASONING" in r(hist, preserve_thinking=v)
        except Exception:
            pk[v] = None
    preserve_supported = pk.get(True) is True and pk.get(False) is False
    # tools
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    msgs = [{"role": "user", "content": "weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "content": "sunny"}]
    t = r(msgs, tools=tools)
    call = t[t.find("<tool_call>", t.find("weather in Paris")):][:200]
    if "<tool_call>\n<function=get_weather>\n<parameter=city>" in call:
        dialect, tool_parser = "xml_function", "qwen3_coder"
    elif re.match(r"<tool_call>\s*\{", call):
        dialect, tool_parser = "json", "qwen"
    else:
        _fail(f"unrecognised tool-call rendering: {call[:120]!r}")
    if "<tool_response>" not in t:
        _fail("tool result not rendered as <tool_response>")
    ids = lambda s: tk.convert_tokens_to_ids(s)
    for s in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
        if not isinstance(ids(s), int) or ids(s) == tk.unk_token_id:
            _fail(f"{s} is not a single special token")
    return {"think_in_template": think_in_template, "open_tag": open_tag, "off_prefill": mo.group(1),
            "efforts": efforts, "default_effort": default_effort[0], "preserve_default": keeps_default,
            "preserve_supported": preserve_supported, "dialect": dialect, "tool_parser": tool_parser,
            "reasoning_parser": "qwen3" if think_in_template and open_tag == "<think>" else None,
            "think_ids": [ids("<think>"), ids("</think>")], "tool_call_id": ids("<tool_call>")}


def check_runtimes(reasoning_parser, tool_parser, vmlx_src, swift_src) -> dict:
    out = {}
    if vmlx_src:
        sys.path.insert(0, str(vmlx_src))
        from vmlx_engine.tool_parsers import ToolParserManager
        from vmlx_engine.reasoning import get_parser
        try:
            ToolParserManager.get_tool_parser(tool_parser)
        except Exception as e:
            _fail(f"vMLX has no tool parser {tool_parser!r}: {e}")
        try:
            get_parser(reasoning_parser)
        except Exception as e:
            _fail(f"vMLX has no reasoning parser {reasoning_parser!r}: {e}")
        out["vmlx_python"] = "registered"
    if swift_src:
        src = Path(swift_src) / "Libraries/MLXLMCommon"
        text = "".join(p.read_text(errors="ignore") for p in (src / "Tool").glob("*.swift"))
        text += (src / "JangLoader.swift").read_text(errors="ignore") + (src / "ReasoningParser.swift").read_text(errors="ignore")
        for name in (tool_parser, reasoning_parser):
            if f'"{name}"' not in text and f"`{name}`" not in text:
                _fail(f"vmlx-swift does not name parser {name!r}")
        out["vmlx_swift"] = "named"
    return out


def index_and_layout(b: Path, cfg: dict) -> dict:
    from .format.aligned_safetensors import verify_safetensors_alignment
    roots = sorted(p.name for p in b.iterdir() if p.is_file() and p.suffix == ".safetensors")
    idxs = sorted(p.name for p in b.iterdir() if p.is_file() and p.name.endswith("index.json"))
    if idxs != ["model.safetensors.index.json"]:
        _fail(f"bundle root must hold exactly one index, found {idxs}")
    bad = [n for n in roots if not n.startswith("model-")]
    if bad:
        _fail(f"non model-* tensor files in bundle root: {bad}")
    wm = json.loads((b / "model.safetensors.index.json").read_text())["weight_map"]
    if set(wm.values()) != set(roots):
        _fail("index shards != root shards")
    for n in roots:
        cnt, un = verify_safetensors_alignment(b / n)
        if un:
            _fail(f"{n}: {un}/{cnt} tensors not aligned")
    mtp = [k for k in wm if k.startswith("mtp.")]
    if mtp:
        _fail(f"{len(mtp)} mtp.* tensors present; this bundle line ships without MTP")
    tc = cfg.get("text_config", cfg)
    if int(tc.get("mtp_num_hidden_layers", 0) or 0) != 0:
        _fail("text_config.mtp_num_hidden_layers must be 0 (MTP dropped)")
    q = cfg.get("quantization") or {}
    modes = Counter(); bits = Counter()
    for path, v in q.items():
        if not isinstance(v, dict):
            continue
        mode = v.get("mode", "affine"); modes[mode] += 1; bits[f"{mode}-{v.get('bits')}"] += 1
        if mode == "jangtq2":
            if f"{path}.tq2_packed" not in wm and not any(k.startswith(path + ".") and "tq2" in k for k in wm):
                _fail(f"{path}: jangtq2 in config but no packed tensor in the index")
        elif f"{path}.scales" not in wm and f"{path}.weight" in wm and v.get("bits", 16) < 16:
            _fail(f"{path}: quantized in config but no .scales tensor")
    size = sum((b / n).stat().st_size for n in roots)
    return {"weight_map": wm, "modes": dict(modes), "bits": dict(sorted(bits.items())), "bytes": size,
            "visual_tensors": sum(1 for k in wm if k.startswith(("vision_tower.", "visual.", "model.visual.")) or ".visual." in k)}


def install_drafter(b: Path, src: Path, cfg: dict, write: bool) -> dict:
    dc = json.loads((src / "config.json").read_text())
    if "DFlash2DraftModel" not in (dc.get("architectures") or []):
        _fail("drafter is not a DFlash2DraftModel")
    tc = cfg.get("text_config", cfg); d = dc["dflash_config"]
    checks = {"hidden_size": dc["hidden_size"] == tc["hidden_size"], "vocab_size": dc["vocab_size"] == tc["vocab_size"],
              "num_target_layers": dc["num_target_layers"] == tc["num_hidden_layers"],
              "target_layer_ids": all(0 <= i < tc["num_hidden_layers"] for i in d["target_layer_ids"]),
              "mask_token_id": 0 <= d["mask_token_id"] < tc["vocab_size"]}
    if not all(checks.values()):
        _fail(f"drafter does not fit the target: {checks}")
    files = [p for p in src.iterdir() if p.is_file() and p.name in ("config.json", "model.safetensors", "README.md")]
    h = hashlib.sha256()
    with open(src / "model.safetensors", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    sha = h.hexdigest()
    if write:
        dst = b / "dflash2"; dst.mkdir(exist_ok=True)
        for p in files:
            if not (dst / p.name).exists() or (dst / p.name).stat().st_size != p.stat().st_size:
                shutil.copy2(p, dst / p.name)
    return {"source_repo": "z-lab/Qwen3.8-27B-DFlash2", "path": "dflash2/", "architecture": "DFlash2DraftModel",
            "dtype": dc.get("dtype"), "block_size": d["block_size"], "target_layer_ids": d["target_layer_ids"],
            "mask_token_id": d["mask_token_id"], "num_layers": dc["num_hidden_layers"], "sha256": sha,
            "bytes": (src / "model.safetensors").stat().st_size, "fit_checks": checks}


def stamp(a) -> dict:
    b = Path(a.bundle)
    cfg = json.loads((b / "config.json").read_text())
    gen = json.loads((b / "generation_config.json").read_text())
    jang_p = b / "jang_config.json"
    old = json.loads(jang_p.read_text()) if jang_p.exists() else {}
    mt = cfg["model_type"]
    if mt not in FAMILY_MAP:
        _fail(f"{mt} not in capabilities.FAMILY_MAP")
    fam, fam_reason, fam_tool, _, fam_cache = FAMILY_MAP[mt]

    tp = probe_template(b)
    if tp["reasoning_parser"] != fam_reason or tp["tool_parser"] != fam_tool:
        _fail(f"template-derived parsers ({tp['reasoning_parser']}, {tp['tool_parser']}) != FAMILY_MAP ({fam_reason}, {fam_tool})")
    rt = check_runtimes(tp["reasoning_parser"], tp["tool_parser"], a.vmlx_src, a.swift_src)
    lay = index_and_layout(b, cfg)

    think = SAMPLING_MODES["thinking"]
    for k in ("temperature", "top_p", "top_k"):
        if gen.get(k) != think[k]:
            _fail(f"generation_config {k}={gen.get(k)} != card thinking preset {think[k]}")
    eos = gen["eos_token_id"] if isinstance(gen["eos_token_id"], list) else [gen["eos_token_id"]]

    has_vision = lay["visual_tensors"] > 0 and (b / "preprocessor_config.json").exists()
    has_video = has_vision and (b / "video_preprocessor_config.json").exists()
    drafter = install_drafter(b, Path(a.drafter), cfg, a.write) if a.drafter else old.get("speculative", {}).get("drafter")
    is_jangh = lay["modes"].get("jangtq2", 0) > 0
    tc = cfg.get("text_config", cfg)
    q = cfg.get("quantization") or {}

    jang = {}
    if is_jangh:
        jang["format"] = "jangtq2"; jang["format_version"] = "2.0"
    jang["profile"] = a.profile
    jang["source_model"] = {"repo": a.source_repo, "architecture": (cfg.get("architectures") or [None])[0], "model_type": mt}
    jang["chat"] = {
        "sampling_defaults": dict(think, source="vendor_card+generation_config", mode="thinking"),
        "sampling_modes": SAMPLING_MODES, "stop_token_ids": eos,
        "context_length": {"native": tc.get("max_position_embeddings")},
    }
    jang["reasoning"] = {
        "supported": True, "parser": tp["reasoning_parser"], "default": "on" if tp["think_in_template"] else "off",
        "think_in_template": tp["think_in_template"], "enable_kwarg": "enable_thinking",
        "off_is_prefilled_closed_block": True, "off_prefill": tp["off_prefill"],
        "supported_reasoning_efforts": [e for e in tp["efforts"]], "default_reasoning_effort": tp["default_effort"],
        "reasoning_effort_transport": "chat_template_kwarg",
        "preserve_thinking_supported": tp["preserve_supported"], "preserve_thinking_default": tp["preserve_default"],
        "preserve_thinking_transport": "chat_template_kwarg",
        "derived_from": "rendered chat_template.jinja (stamp_qwen38_27b_jangh.probe_template)",
    }
    jang["tools"] = {"supported": True, "parser": tp["tool_parser"], "dialect": tp["dialect"],
                     "derived_from": "rendered tool-call turn"}
    jang["vision"] = {"supported": has_vision, "video_supported": has_video, "visual_tensors": lay["visual_tensors"],
                      "processor": "preprocessor_config.json" if has_vision else None,
                      "video_processor": "video_preprocessor_config.json" if has_video else None}
    jang["drop_mtp"] = True
    jang["runtime"] = {"bundle_has_mtp": False, "mtp_layers": 0, "mtp_mode": "none",
                       "mtp_status": "MTP head dropped at conversion; speculative decoding uses the bundled DFlash2 drafter."}
    jang["mtp"] = {"num_layers": 0, "artifact_available": False, "tensor_count": 0}
    if drafter:
        jang["speculative"] = {
            "method": "dflash2", "drafter": drafter, "default": True, "text_only": True,
            "runtime_notes": {
                "vmlx_python": "pass --speculative-model <bundle>/dflash2 (no bundle auto-discovery yet); dflash2_runtime "
                               "is text-only: requests with images or video must decode without the drafter.",
                "vmlx_swift": "capabilities.draft_strategy 'dflash2' is not yet mapped by ParserResolution.draftStrategy "
                              "(only dflash / ddtree), so Swift currently ignores the drafter and decodes normally."},
        }
    quant = {"modes": lay["modes"], "bits": lay["bits"], "bundle_bytes": lay["bytes"],
             "bundle_gib": round(lay["bytes"] / 2**30, 3)}
    if is_jangh:
        quant["jangh"] = {"modules": "MLP projections planned as jangtq2 (dense one-bank layout)",
                          "codec": cfg.get("jangtq", {}).get("codebook_family"), "rotation": cfg.get("jangtq", {}).get("rotation"),
                          "scale_dtype": cfg.get("jangtq", {}).get("scale_dtype"),
                          "method": "GPTQ act-order on calibration Hessians, Hadamard-32, odd-cubic codebook"}
    quant["affine"] = {"method": "imatrix-weighted fit + AWQ (alpha 0.25, folded into producing RMSNorm) + GPTQ on the MLX grid "
                                 "for <8-bit modules; scales bf16"}
    if a.calib_summary:
        quant["calibration"] = json.loads(Path(a.calib_summary).read_text())
    # vMLX schema: jang_config.quantization.bits is the DEFAULT bit width (int, read by _jang_default_bits); per-module
    # widths live in config.json quantization. The descriptive summary goes under quantization_summary.
    widths = sorted({int(k.split("-")[1]) for k in lay["bits"]})
    jang["quantization"] = {"bits": int(q.get("bits", min(widths))), "group_size": int(q.get("group_size", 64)),
                            "bit_widths_used": widths}
    jang["quantization_summary"] = quant
    if a.plan:
        p = json.loads(Path(a.plan).read_text())
        jang["plan"] = {k: v for k, v in p.items() if k != "modules"}
    if a.eval_dir:
        ev = {}
        for f in sorted(Path(a.eval_dir).glob(f"*{a.profile}*.json")):
            try:
                ev[f.stem] = json.loads(f.read_text())
            except (OSError, ValueError) as exc:  # ValueError covers JSON/Unicode decode errors
                print(f"warning: skipping unreadable eval file {f}: {exc}", file=sys.stderr)
        jang["evaluation"] = ev
    jang["capabilities"] = {
        "has_vision": has_vision, "has_video": has_video, "has_audio": False,
        "modalities": {"text": True, "vision": has_vision, "video": has_video, "audio": False},
        "supports_tools": True, "tool_parser": tp["tool_parser"], "supports_thinking": True,
        "default_reasoning": "on" if tp["think_in_template"] else "off", "think_in_template": tp["think_in_template"],
        "reasoning_parser": tp["reasoning_parser"], "family": fam, "cache_type": fam_cache,
    }
    if drafter:
        jang["capabilities"].update({"draft_strategy": "dflash2", "drafter_path": "dflash2/", "block_size": drafter["block_size"]})
    canon = build_capabilities(jang, cfg, b)
    if canon:
        for k, v in canon.items():
            jang["capabilities"].setdefault(k, v)
        diff = {k: (jang["capabilities"].get(k), v) for k, v in canon.items() if jang["capabilities"].get(k) != v}
        if diff:
            _fail(f"capabilities disagree with build_capabilities: {diff}")
    cfg["capabilities"] = jang["capabilities"]
    if a.write:
        write_json_object_atomic(b / "config.json", cfg)
        write_validated_jang_config(b, jang, cfg)
        fr = b / "finish_report.json"
        if fr.exists():
            (b / "evaluation").mkdir(exist_ok=True); shutil.move(str(fr), b / "evaluation" / "finish_report.json")
    return {"bundle": b.name, "format": jang.get("format", "(none: stock affine)"), "reasoning": jang["reasoning"],
            "tools": jang["tools"], "capabilities": jang["capabilities"], "runtimes": rt, "quant": jang["quantization"],
            "drafter": bool(drafter)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle"); ap.add_argument("--profile", required=True); ap.add_argument("--source-repo", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--drafter"); ap.add_argument("--calib-summary"); ap.add_argument("--eval-dir"); ap.add_argument("--plan")
    ap.add_argument("--vmlx-src"); ap.add_argument("--swift-src"); ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = stamp(a)
    except StampError as e:
        print(f"STAMP REFUSED: {e}"); return 2
    print(json.dumps(r, indent=1, default=str)); print("STAMPED" if a.write else "DRY RUN (no --write)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
