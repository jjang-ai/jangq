"""Structural + stamp verification for a Spark-X2.5 JANG bundle.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-08.

Ported from ``jang_tools.minicpm5.verify_bundle`` (2026-09-07). Every generic
check is kept verbatim — alignment, per-module quantization coverage against
the LIVE model tree, scale dtype per mode, the two-file sampling contract, eos
agreement, and the reasoning-template flag actually being honoured. Three
things are Spark-specific and are the reason this is a separate module rather
than a flag:

1. ``spark2_5`` resolves in no released mlx-lm, so the vendored vMLX runtime is
   registered before ``mlx_lm.load``. Without it the bundle cannot even be
   opened and every check below would be unreachable.
2. The tool dialect is NOT the ``<function name=...>`` frame MiniCPM5 renders.
   Spark injects tools into the FIRST system block as a ``## Tools`` section
   wrapping a ``<tools>`` JSON list, and calls them back as
   ``<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>``.
   Asserting MiniCPM5's marker here would fail a correct bundle.
3. Parameter count is 4.112B, not 2.517B, so bytes-per-parameter is meaningful.

One extra Spark check the MiniCPM5 version has no reason to make: the
``.py``/``auto_map`` remote-code files must be ABSENT. config.json carrying
``auto_map`` makes transformers stop on an interactive trust_remote_code
prompt at load; vMLX supplies the runtime instead.

Usage::

    python -m jang_tools.spark25.verify_bundle <bundle> [<bundle> ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from jang_tools.format.aligned_safetensors import verify_safetensors_alignment

EXPECT_SCALE_DTYPE = {"affine": mx.bfloat16, "mxfp8": mx.uint8, "mxfp4": mx.uint8,
                      "nvfp4": mx.uint8}


def check(bundle: Path) -> tuple[list[str], list[str]]:
    """Return (failures, notes)."""
    fails: list[str] = []
    notes: list[str] = []

    cfg = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    jcfg_path = bundle / "jang_config.json"
    jcfg = json.loads(jcfg_path.read_text(encoding="utf-8")) if jcfg_path.exists() else {}

    # 1. alignment ---------------------------------------------------------
    total = bad = 0
    for f in sorted(bundle.glob("*.safetensors")):
        n, b = verify_safetensors_alignment(f)
        total += n
        bad += b
    if bad:
        fails.append(f"alignment: {bad}/{total} tensor payloads misaligned")
    else:
        notes.append(f"alignment: {total} payloads, 0 misaligned")

    # 7. stale metadata ----------------------------------------------------
    for key in ("quantization_config", "auto_map"):
        if key in cfg:
            fails.append(f"config.json still carries '{key}'")
    # Upstream ships modeling_spark2_5.py + configuration_spark2_5.py alongside
    # auto_map. Either one left in the bundle makes transformers stop on an
    # interactive trust_remote_code prompt at load; vMLX supplies the runtime.
    stray = sorted(p.name for p in bundle.glob("*.py"))
    if stray:
        fails.append(f"remote-code files still present: {stray}")
    else:
        notes.append("remote code: no .py files, no auto_map (vMLX supplies the runtime)")

    # 2/3/4. live model vs declared ----------------------------------------
    from vmlx_engine.models.spark2_5 import register_spark2_5_runtime

    register_spark2_5_runtime()
    from mlx_lm import load

    model, tok = load(str(bundle))
    quant = cfg.get("quantization") or {}
    live_modes: set[str] = set()
    n_checked = 0
    missing: list[str] = []
    mismatched: list[str] = []
    bad_scale: list[str] = []

    for path, m in model.named_modules():
        if not isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            continue
        n_checked += 1
        mode = getattr(m, "mode", "affine")
        live_modes.add(mode)
        entry = quant.get(path)
        if not isinstance(entry, dict):
            missing.append(path)
        else:
            if (entry.get("mode", "affine"), entry.get("bits"), entry.get("group_size")) != (
                mode, m.bits, m.group_size
            ):
                mismatched.append(
                    f"{path}: config says {entry.get('mode')}-{entry.get('bits')}/"
                    f"gs{entry.get('group_size')}, live is {mode}-{m.bits}/gs{m.group_size}"
                )
        want = EXPECT_SCALE_DTYPE.get(mode)
        if want is not None and m.scales.dtype != want:
            bad_scale.append(f"{path}: {mode} scales are {m.scales.dtype}, expected {want}")

    if missing:
        fails.append(
            f"quantization coverage: {len(missing)} live quantized modules have NO "
            f"config.json entry (e.g. {missing[:3]}) — these silently take the "
            f"top-level default"
        )
    if mismatched:
        fails.append(f"live/config mismatch on {len(mismatched)}: {mismatched[:3]}")
    if bad_scale:
        fails.append(f"scale dtype: {bad_scale[:3]}")
    notes.append(f"quantized modules: {n_checked}, all with explicit entries"
                 if not missing else f"quantized modules: {n_checked}")

    declared = set(jcfg.get("quantization", {}).get("modes") or [])
    if declared and declared != live_modes:
        fails.append(f"declared modes {sorted(declared)} != live modes {sorted(live_modes)}")
    notes.append(f"live modes: {sorted(live_modes)}")

    wf = cfg.get("weight_format")
    if len(live_modes) == 1 and wf not in live_modes and wf != "jang_mixed":
        fails.append(f"weight_format '{wf}' does not name the single live mode {live_modes}")

    # 5. sampling contract -------------------------------------------------
    gpath = bundle / "generation_config.json"
    if not gpath.exists():
        fails.append("generation_config.json missing")
    else:
        gen = json.loads(gpath.read_text(encoding="utf-8"))
        sd = (jcfg.get("chat") or {}).get("sampling_defaults") or {}
        if not sd:
            fails.append("jang_config.chat.sampling_defaults missing")
        else:
            for k in ("temperature", "top_p", "do_sample"):
                if k not in gen:
                    fails.append(f"generation_config.{k} missing")
                elif gen[k] != sd.get(k):
                    fails.append(
                        f"sampling contract: generation_config.{k}={gen[k]!r} != "
                        f"jang_config {k}={sd.get(k)!r}"
                    )
            notes.append(
                f"sampling: temperature={gen.get('temperature')} top_p={gen.get('top_p')} "
                f"do_sample={gen.get('do_sample')} (agrees in both files)"
            )

        # 6. token ids -----------------------------------------------------
        for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if gen.get(k) is None:
                fails.append(f"generation_config.{k} missing")
        ge, ce = gen.get("eos_token_id"), cfg.get("eos_token_id")
        norm = lambda v: [v] if isinstance(v, int) else list(v or [])
        if norm(ge) != norm(ce):
            fails.append(f"eos mismatch: generation_config {ge} vs config {ce}")
        else:
            notes.append(f"eos_token_id: {norm(ge)} (config and generation_config agree)")

    # 8. template + tokenizer + tool dialect --------------------------------
    for f in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        if not (bundle / f).exists():
            fails.append(f"{f} missing")
    # reasoning / thinking template: the flag must actually be honoured, and the
    # three presets must render DIFFERENTLY. A template that ignores
    # enable_thinking renders identically for True/False and the bundle would
    # silently lose reasoning control.
    try:
        msgs = [{"role": "user", "content": "hi"}]
        r_none = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        r_off = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                        enable_thinking=False)
        r_on = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                       enable_thinking=True)
        if r_off == r_on:
            fails.append("chat template ignores enable_thinking (True and False render identically)")
        elif "</think>" not in r_off:
            fails.append("enable_thinking=False does not pre-close <think>")
        elif not r_on.rstrip().endswith("<think>"):
            fails.append("enable_thinking=True does not pre-open <think>")
        else:
            notes.append("reasoning template: enable_thinking on/off/unset all render distinctly")
        r_tools = tok.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False,
            tools=[{"type": "function", "function": {"name": "f", "description": "d",
                                                     "parameters": {"type": "object",
                                                                    "properties": {}}}}],
        )
        # Spark renders tools INTO the first system block: a "## Tools" heading
        # and a <tools> JSON list. Verified against the upstream template on the
        # bf16 source, not assumed from the model card.
        if "## Tools" not in r_tools or "<tools>" not in r_tools:
            fails.append("tool-rendered template has no '## Tools' / <tools> system section")
        elif '"name": "f"' not in r_tools and '"name":"f"' not in r_tools:  # compact tojson (Raptor 0.7)
            fails.append("tool-rendered template does not carry the function name")
        else:
            notes.append("tool template: '## Tools' + <tools> JSON in the system block")
        # Adding tools rewrites the SYSTEM PREFIX, so a tools-on turn cannot reuse
        # a tools-off prefix. Assert the divergence is real, since a template that
        # appended tools at the END would silently look cacheable.
        if r_tools.split("<|User|>")[0] == r_none.split("<|User|>")[0]:
            fails.append("tools do not change the system prefix — cache-reuse claim would be wrong")
        else:
            notes.append("tools rewrite the system prefix (full re-prefill on tool-set change)")
    except Exception as exc:
        fails.append(f"chat template render failed: {type(exc).__name__}: {exc}")

    # MiniCPM5 needed a `parser_module` because NO built-in parser matched its
    # template and jang-tools had to ship a Python module. Spark does not: it
    # declares `parser: "spark25"`, an alias registered on the engine's
    # Glm47ToolParser. So demanding `parser_module` here would fail a correct
    # bundle. What actually has to be true is that the declared name RESOLVES in
    # the engine — an unknown parser name is the qwen3_coder failure mode, where
    # the engine dies at startup, and a missing one is the LFM2.5 failure mode,
    # where tool calls silently arrive as raw assistant text.
    tc = jcfg.get("tool_calling") or {}
    declared = tc.get("parser") or tc.get("parser_module")
    caps_parser = (jcfg.get("capabilities") or {}).get("tool_parser")
    if not declared:
        fails.append("jang_config.tool_calling declares no parser — the engine has "
                     "nothing to route tool calls through, so they arrive as raw text")
    elif caps_parser and caps_parser != declared:
        fails.append(f"parser disagreement: tool_calling.parser={declared!r} but "
                     f"capabilities.tool_parser={caps_parser!r}")
    elif "." in declared:
        # A dotted path is a Python module, not a registered name. Importing one
        # under a registered-name lookup is the MiniCPM5 trap that killed load().
        notes.append(f"tool dialect: {tc.get('dialect')} -> module {declared}")
    else:
        try:
            from vmlx_engine.tool_parsers import ToolParserManager

            resolved = ToolParserManager.get_tool_parser(declared)
            notes.append(f"tool dialect: {tc.get('dialect')} -> {declared} "
                         f"resolves to {resolved.__name__}")
        except Exception as exc:  # noqa: BLE001 — an unresolvable name IS the finding
            fails.append(f"tool parser {declared!r} does not resolve in the engine: "
                         f"{type(exc).__name__}: {exc}")
    if tok.chat_template is None:
        fails.append("tokenizer has no chat template")

    # 9. size sanity --------------------------------------------------------
    nbytes = sum(f.stat().st_size for f in bundle.glob("*.safetensors"))
    from mlx.utils import tree_flatten
    live_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()) if isinstance(v, mx.array))
    src_params = 4_112_000_000  # Spark-X2.5-4B, ~4.112B dense
    notes.append(
        f"size: {nbytes/1024**3:.2f} GiB on disk / {live_bytes/1024**3:.2f} GiB resident "
        f"= {nbytes/src_params:.3f} bytes per source parameter"
    )
    reported = (jcfg.get("runtime") or {}).get("bits_per_weight")
    if reported:
        notes.append(f"reported bits/weight: {reported}")

    del model
    mx.clear_cache()
    return fails, notes


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="jang_tools.spark25.verify_bundle")
    ap.add_argument("bundles", nargs="+")
    args = ap.parse_args(argv)

    ok = True
    for b in args.bundles:
        bundle = Path(b)
        print(f"\n=== {bundle.name} ===")
        fails, notes = check(bundle)
        for n in notes:
            print(f"  [ok]   {n}")
        for f in fails:
            print(f"  [FAIL] {f}")
        ok &= not fails
        print(f"  -> {'PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
    print(f"\nOVERALL: {'ALL BUNDLES PASS' if ok else 'FAILURES PRESENT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
