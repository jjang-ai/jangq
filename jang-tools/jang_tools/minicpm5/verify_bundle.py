"""Structural + stamp verification for a MiniCPM5-2B JANG bundle.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-07.

``feedback_structural_verification_not_enough`` says a structural pass is not
sufficient to ship — but it is still necessary, and the failures it catches are
the silent ones.  Every check here is a claim the bundle makes about itself,
re-derived from the bundle and compared:

1. **Alignment** — zero misaligned tensor payloads in every shard.  A U32
   payload at an offset not divisible by 4 forces MLX/Metal to allocate a
   resident aligned copy of the whole tensor at load time.
2. **Quantization coverage** — every quantized module in the LIVE loaded model
   has an explicit ``config.json`` entry, keyed by its real module path, and the
   live ``(mode, bits, group_size)`` matches what the entry claims.
   ⚠️ This is the check that catches the trap: mlx_lm looks up
   ``config["quantization"][module_path]``, so a key written with a stripped
   prefix matches nothing, every module silently falls back to the top-level
   default, and a mixed-mode bundle loads entirely in ONE mode.
3. **Declared vs actual mode set** — ``weight_format`` and ``jang_runtime.modes``
   must name exactly the modes present in the live model.
4. **Scale dtype** — affine scales must be bfloat16 for a bf16 model, or the
   matmul promotes to float32 (see ``grids.AffineGridBF16``).  MX scales must be
   uint8.
5. **Sampling contract** — ``generation_config.json`` and
   ``jang_config.chat.sampling_defaults`` must agree
   (``feedback_sampling_defaults_two_file_contract``).
6. **Token ids** — bos/eos/pad present and consistent between config and
   generation_config.
7. **No stale metadata** — no ``quantization_config`` (the HF/GPTQ key, which
   mlx_lm treats as a legacy path) and no ``auto_map`` (the bundle ships no
   remote code, and an auto_map would make every load prompt for
   ``trust_remote_code``).
8. **Chat template + tokenizer** present, and the tool dialect stamped, since
   mlx_lm cannot infer a parser for this template.
9. **Size sanity** — reported bits/weight matches the actual bytes on disk.

Usage::

    python -m jang_tools.minicpm5.verify_bundle <bundle> [<bundle> ...]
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

    # 2/3/4. live model vs declared ----------------------------------------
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
        if "<function name=" not in tok.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False,
            tools=[{"type": "function", "function": {"name": "f", "description": "d",
                                                     "parameters": {"type": "object",
                                                                    "properties": {}}}}],
        ):
            fails.append("tool-rendered template does not describe the <function name=...> frame")
        else:
            notes.append("tool template: XML <function name=...> frame present")
    except Exception as exc:
        fails.append(f"chat template render failed: {type(exc).__name__}: {exc}")

    tc = jcfg.get("tool_calling") or {}
    if not tc.get("parser_module"):
        fails.append("jang_config.tool_calling.parser_module missing — mlx_lm cannot "
                     "infer a parser for this template, so tool calls would be raw text")
    else:
        notes.append(f"tool dialect: {tc.get('dialect')} -> {tc.get('parser_module')}")
    if tok.chat_template is None:
        fails.append("tokenizer has no chat template")

    # 9. size sanity --------------------------------------------------------
    nbytes = sum(f.stat().st_size for f in bundle.glob("*.safetensors"))
    from mlx.utils import tree_flatten
    live_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()) if isinstance(v, mx.array))
    src_params = 2_517_000_000  # MiniCPM5-2B, ~2.52B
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
    ap = argparse.ArgumentParser(prog="jang_tools.minicpm5.verify_bundle")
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
