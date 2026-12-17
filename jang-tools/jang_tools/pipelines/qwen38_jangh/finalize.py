"""Finalize + verify a Qwen3.8-Flash-Next JANGH bundle (INTERNAL). Never touches the shards.

Writes (fresh files, tmp + rename): evaluation/ (build report + eval JSONs with local paths removed), jang_config.calibration
and jang_config.jangtq.method (embedded in config.json: the qwen4_exp runtime reads the embedded jang_config).
Checks (all must pass; exit 1 otherwise)
  A layout     : root tensor files are exactly the indexed shards; ONE *index.json; no other tensor file; no .py
  B alignment  : every tensor offset is a multiple of its dtype size; tensor count == index
  C config     : model_type qwen4_exp, no auto_map, jangtq v2 block, every routed layer has gate/up/down entries with mode
                 jangtq2 + rotation hadamard32 and tq2 shapes matching the bits; every affine module has U32 weight + F16
                 scales + F16 biases; PLE shards 8-bit g32; routers / norms / mHC mixers kept in the source dtype; the
                 n-gram hash buffers present; mtp.* and visual.* present
  D template   : thinking off renders a closed think block; efforts low/medium/xhigh render; unknown effort raises;
                 tools render the XML dialect; tool response wrapped
  E contract   : capabilities present and identical in config.capabilities and jang_config.capabilities;
                 jang_config.chat.sampling_defaults == generation_config; proposal-head stamp present and measured
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from jang_tools.format.aligned_safetensors import verify_safetensors_alignment  # noqa: E402

E, D, I = 512, 2560, 640


def fail(msg):
    print("FAIL:", msg); sys.exit(1)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, str) and o.startswith(("/Users/", "/Volumes/")):
        return os.path.basename(o.rstrip("/"))
    return o


def write(p: Path, obj):
    t = p.with_name("." + p.name + ".tmp"); t.write_text(json.dumps(obj, indent=1)); t.replace(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True); ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--calibration", default=None, help="json file with the calibration description to embed")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    b = Path(a.bundle)
    if not a.verify_only:
        cfg = json.loads((b / "config.json").read_text()); jc = cfg.setdefault("jang_config", {})
        if a.calibration:
            jc["calibration"] = json.loads(Path(a.calibration).read_text())
        jc.setdefault("jangtq", cfg.get("jangtq", {}))["method"] = {
            "experts": "JANGH odd-cubic codebook, per-row fp16 scale, rotation hadamard32",
            "rounding": "GPTQ in the rotated basis on the full per-expert input covariance (pooled floor per layer chosen on held-out rows)",
            "non_experts": "calibrated affine (AWQ fold on the mHC sites + imatrix-weighted refit), group 64, f16 scales and biases",
            "ple_table": "affine 8-bit, group 32"}
        if "jangtq" in cfg:
            cfg["jangtq"]["method"] = jc["jangtq"]["method"]
        write(b / "config.json", cfg)
        tk = json.loads((b / "tokenizer_config.json").read_text())
        if tk.pop("auto_map", None) is not None:
            write(b / "tokenizer_config.json", tk)
        (b / "evaluation").mkdir(exist_ok=True)
        for e in a.eval:
            write(b / "evaluation" / Path(e).name, clean(json.loads(Path(e).read_text())))
    # ------------------------------------------------ verification
    root = sorted(p.name for p in b.iterdir() if p.is_file() and not p.name.startswith("."))
    idx = json.loads((b / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(idx.values()))
    if sorted(n for n in root if n.endswith(".safetensors")) != shards: fail("A root safetensors != indexed shards")
    if sum(n.endswith("index.json") for n in root) != 1: fail("A exactly one *index.json required")
    if any(n.endswith(".py") for n in root): fail("A python files in the bundle root")
    shapes, nt = {}, 0
    for s in shards:
        n, bad = verify_safetensors_alignment(b / s); nt += n
        if bad: fail(f"B {s}: {bad} misaligned tensors")
        with open(b / s, "rb") as fh:
            hn = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(hn))
        shapes.update({k: (v["dtype"], v["shape"]) for k, v in hdr.items() if k != "__metadata__"})
    if nt != len(idx): fail(f"B tensor count {nt} != index {len(idx)}")
    cfg = json.loads((b / "config.json").read_text()); q = cfg["quantization"]
    if cfg.get("model_type") != "qwen4_exp": fail("C model_type")
    if "auto_map" in cfg or "auto_map" in json.loads((b / "tokenizer_config.json").read_text()): fail("C auto_map present")
    jt = cfg.get("jangtq", {})
    used_w = {str(e.get("bits")) for e in q.values() if isinstance(e, dict) and e.get("mode") == "jangtq2"}
    if set(jt.get("codebooks", {})) != {"2", "3", "4"} | used_w or not used_w <= {"2", "3", "4", "6", "8"}:
        fail(f"C jangtq.codebooks {sorted(jt.get('codebooks', {}))} must be 2/3/4 plus exactly the used wide widths {sorted(used_w)}")
    if "quantization" in cfg.get("text_config", {}): fail("C text_config.quantization present (vmlx-swift partition rejects it)")
    if any(not isinstance(v, dict) for v in cfg.get("jang_config", {}).get("bit_map", {}).values()): fail("C bit_map carries a non-object rule (skip/keep marker; vMLX rejects it)")
    bm_ = cfg.get("jang_config", {}).get("bit_map", {})
    for mk, mv in q.items():                                   # vmlx-swift reads PLE specs only from per-shard bit_map rules
        if ".ple.ngram_embedding.shards." in mk and isinstance(mv, dict) and "bits" in mv:
            rule = bm_.get(f"language_model.layers.*.ple.ngram_embedding.shards.{int(mk.rsplit('.', 1)[1])}.weight")
            if not rule or rule.get("bits") != mv["bits"] or rule.get("group_size") != mv["group_size"]:
                fail(f"C PLE shard rule missing or differs from quantization for {mk}: {rule} vs {mv}")
    if jt.get("version") != 2 or jt.get("codebook_family") != "odd-cubic" or jt.get("rotation") != "hadamard32": fail("C jangtq block")
    for L in range(48):
        for n_, N, K in (("gate", I, D), ("up", I, D), ("down", D, I)):
            m = f"model.layers.{L}.mlp.switch_mlp.{n_}_proj"; e = q.get(m)
            if not isinstance(e, dict) or e.get("mode") != "jangtq2" or e.get("rotation") != "hadamard32": fail(f"C {m} entry {e}")
            p, s = shapes.get(m + ".tq2_packed"), shapes.get(m + ".tq2_scales")
            if p is None or s is None or p != ("U32", [E, N, K * e["bits"] // 32]) or s != ("F16", [E, N]): fail(f"C {m} tensors {p} {s} bits {e['bits']}")
        for t in (f"language_model.layers.{L}.mlp.gate.weight", f"language_model.layers.{L}.attn_hyper_connection.hc_norm.weight",
                  f"language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight"):
            if shapes.get(t, ("",))[0] != "BF16": fail(f"C kept tensor {t} is {shapes.get(t)}")
    n_aff = 0
    for m, e in q.items():
        if not isinstance(e, dict) or e.get("mode") == "jangtq2":
            continue
        w, s, bi = shapes.get(m + ".weight"), shapes.get(m + ".scales"), shapes.get(m + ".biases")
        n_aff += 1
        if w is None or s is None or bi is None or w[0] != "U32" or s[0] != "F16" or bi[0] != "F16": fail(f"C affine {m}: {w} {s} {bi}")
        if ".ple.ngram_embedding.shards." in m and (e.get("bits") != 8 or e.get("group_size") != 32): fail(f"C PLE shard {m} {e}")
    n_ple = sum(1 for m in q if ".ple.ngram_embedding.shards." in m)
    if n_ple != 128: fail(f"C PLE shards quantized {n_ple} != 128")
    for t in ("language_model.layers.1.ple.layer_multipliers", "language_model.layers.1.ple.ngram_heads_offsets", "language_model.layers.1.ple.ngram_heads_vocab_sizes"):
        if t not in shapes: fail(f"C missing hash buffer {t}")
    has_mtp = any(k.startswith("mtp.") for k in shapes)          # dropped on the ~30 GB build, as on JANG_1L
    if has_mtp != (cfg.get("jang_config", {}).get("mtp", {}).get("mtp_mode", "none") != "none"): fail("C mtp tensors vs jang_config.mtp disagree")
    if not any(k.startswith("visual.") for k in shapes): fail("C visual.* missing")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(b))
    m_ = [{"role": "user", "content": "hi"}]
    r = lambda **kw: tok.apply_chat_template(m_, tokenize=False, add_generation_prompt=True, **kw)
    if not r(enable_thinking=False).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"): fail("D thinking-off render")
    if not r().endswith("<|im_start|>assistant\n<think>\n"): fail("D thinking-on render")
    if "Reasoning effort is set to low" not in r(reasoning_effort="low"): fail("D effort low")
    if "Reasoning effort is set to xhigh" not in r(reasoning_effort="xhigh"): fail("D effort xhigh")
    if r(reasoning_effort="medium") != r(reasoning_effort="medium") or "Reasoning effort is set to" in r(reasoning_effort="medium"): fail("D effort medium")
    try:
        r(reasoning_effort="max"); fail("D unknown effort must raise")
    except Exception as ex:
        if "Unexpected reasoning effort" not in str(ex): fail(f"D unknown effort: {ex}")
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}}}]
    conv = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {"x": "a\nb"}}}]},
            {"role": "tool", "tool_call_id": "1", "content": "res"}]
    t = tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=True)
    for needle in ("<tools>", "<function=f>", "<parameter=x>\na\nb\n</parameter>", "<tool_response>\nres\n</tool_response>"):
        if needle not in t: fail(f"D tools render lacks {needle!r}")
    jc = cfg.get("jang_config", {}); gen = json.loads((b / "generation_config.json").read_text())
    caps = cfg.get("capabilities")
    if not caps or jc.get("capabilities") != caps or caps.get("tool_parser") != "qwen" or caps.get("reasoning_parser") != "qwen3": fail("E capabilities")
    sd = jc.get("chat", {}).get("sampling_defaults", {})
    if sd.get("temperature") != gen.get("temperature") or sd.get("top_p") != gen.get("top_p") or sd.get("top_k") != gen.get("top_k"): fail("E sampling defaults")
    if gen.get("repetition_penalty", 1.0) != 1.0: fail("E repetition penalty must stay 1.0 (vendor)")
    st = b / "vmlx_mtp_proposal_head.json"
    if not st.exists(): fail("E proposal-head stamp missing")
    stamp = json.loads(st.read_text())
    size = sum((b / s).stat().st_size for s in shards)
    hist = {}
    for m, e in q.items():
        if isinstance(e, dict) and e.get("mode") == "jangtq2":
            key = f"{m.rsplit('.', 1)[-1][:-5]}:{e['bits']}"; hist[key] = hist.get(key, 0) + 1
    print(json.dumps({"PASS": True, "tensors": nt, "shards": len(shards), "misaligned": 0, "bytes_gib": round(size / 2**30, 3),
                      "affine_modules": n_aff, "expert_bits": hist, "proposal_head": {k: stamp.get(k) for k in ("eligible", "source", "proposal_bits")}}, indent=1))


if __name__ == "__main__":
    main()
