"""Final stamps + OsaurusAI card + osaurus.json + banner + SHA256SUMS for the two Bonsai 2.5 upload folders (max2)."""
import hashlib, json, shutil, sys
from pathlib import Path
ROOT = Path("/Volumes/EricMLWork/models/OsaurusAI")
BANNER = ROOT / "Inkling-2-Mini-JANGHT4.2" / "osaurus-x-banner.png"
OSAURUS_VERSION = sys.argv[1] if len(sys.argv) > 1 else "1.0.13"
CARD = """---
license: apache-2.0
base_model: prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit
pipeline_tag: image-text-to-text
library_name: mlx
tags:
  - mlx
  - jang
  - qwen3.8
  - bonsai
  - bonsai-2.5
  - ternary
  - hadamard
  - multimodal
  - vision
  - video
  - reasoning
  - agentic
  - tool-calling
  - mtp
---

<p align="center"><a href="https://osaurus.ai"><img src="./osaurus-x-banner.png" alt="OsaurusAI" width="100%"></a></p>

# {name}

JANG bundle of [prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit), Prism ML's agentic Ternary Bonsai 2.5 27B (built on Qwen3.8-27B). The language model is a **lossless repack** of Prism's ternary weights{storage_note}. The vision tower and the MTP draft head are Prism's own tensors, unchanged. Same quality as the source pack.

**Runtime: [Osaurus](https://osaurus.ai) {version} or newer.**

[OsaurusAI](https://huggingface.co/OsaurusAI) · [osaurus.ai](https://osaurus.ai)

## Bundle

| Property | Value |
|---|---|
| Architecture | Dense Qwen3.8-27B vision-language model (64 blocks: 48 GatedDeltaNet + 16 full attention) |
| Text weights | ternary {{-s, 0, +s}}, group size 128, exact; {storage_row} |
| Weight basis | blockwise Hadamard rotation (block 1024, explicit signs), applied to activations at runtime |
| Vision tower | float16, byte-identical to the Prism pack |
| Speculative decoding | Prism MTP v2 draft head included (4-bit, shares the embedding and output head) |
| Weight shards | {gib} GiB |
| Context | 262,144 tokens |
| Modalities | text, image, video |

The bundle carries the original tokenizer, the Qwen3.8 chat template (thinking, `reasoning_effort`, tools), image and video processor configs, Prism's `hadamard.json`, and the source license and notice. EOS is `<|im_end|>` (`248046`).

## Usage

- Thinking is on by default. `reasoning_effort`: `xhigh` (default, most accurate) or `medium` (shorter). The template also accepts `low`, but Prism notes it behaves close to `xhigh`.
- Sampling (Prism / Qwen3.8 recommendation): thinking `temperature 1.0, top_p 0.95, top_k 20, min_p 0`; instruct `temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5`.
- Tool calls use the Qwen3.8 XML function format (`qwen3_coder`); reasoning uses `<think>` blocks.
- Turn on speculative decoding (On, Adaptive) to use the MTP head. Every draft is checked by the full model before it is accepted.

## Verification (2026-11-24, Apple M5 Ultra)

| Gate | Result |
|---|---|
| Logit parity vs Prism's reference loader | PASS: argmax agreement 1.0 at every position on 4 prompts, identical greedy continuations |
| Weights | 2,057 language tensors and 333 vision tensors byte-identical to the Prism pack (plus 31 MTP head tensors) |
| Text, thinking off / on (`medium`) | PASS: `Paris`; closed think block with `391` |
| Multi-turn | PASS: exact code-word recall and combination |
| Long context | PASS: fact recalled from a 10,662-token prompt |
| Image / OCR | PASS: shapes and colors; exact OCR of overlaid text |
| Video | PASS: red frames then blue frames |
| Tool calling | PASS: `get_weather` call emitted, tool result folded into the answer |
| MTP speculative decoding | PASS: drafts verified by the full model; in 8 greedy repeats per prompt, code and prose matched plain decoding exactly, and a long story prompt split at one near-tie token in some repeats (batched verification numerics, not a weight change) |
{extra_gate}
## License and attribution

Apache-2.0. See `LICENSE` and `NOTICE.txt`. This repository is a repacked conversion of Prism ML's Ternary Bonsai 2.5 27B; the weights are Prism ML's work.
"""
VARIANTS = {
    "Bonsai-2.5-27B-Ternary-JANG": dict(storage_note=": every 2-bit code and scale is carried over unchanged after validation",
        storage_row="2-bit slots", extra_gate=""),
    "Bonsai-2.5-27B-1.75bit-JANG": dict(storage_note=", stored at 1.75 bits per weight (dense trits: 26 bytes + one fp16 scale per 128 weights) and expanded losslessly at load",
        storage_row="1.75 bpw dense-trit storage, expanded at load",
        extra_gate="| 1.75-bit vs ternary bundle | PASS: all 402 expanded modules and logits bit-identical |\n"),
}
for name, v in VARIANTS.items():
    d = ROOT / name
    j = json.loads((d / "jang_config.json").read_text())
    j["chat"]["sampling_defaults"]["source"] = "prism-ml Ternary-Bonsai-2.5-27B card 2026-11-24 (same values as the Qwen3.8 card)"
    j["chat"].get("context_length", {}).pop("extensible", None)
    note = j["reasoning"].get("note", "")
    if "Bonsai 2.5" not in note:
        j["reasoning"]["note"] = note + " Prism's Bonsai 2.5 card: use xhigh (default) or medium; low is accepted by the template but behaves close to xhigh."
    j["mtp"]["runtime_available"] = True
    j["mtp"]["verified_2026_11_24"] = ("vMLX main: greedy MTP == AR on code/prose (8 reps, D1-D3); a long story prompt split at one near-tie token in 4/8 reps at D3 pre-norm (0/8 at D3 post-norm). Adaptive governs depth.")
    (d / "jang_config.json").write_text(json.dumps(j, indent=2, ensure_ascii=False) + "\n")
    gib = j["runtime"]["total_weight_gib"]
    (d / "README.md").write_text(CARD.format(name=name, version=OSAURUS_VERSION, gib=gib, **v))
    (d / "osaurus.json").write_text(json.dumps({"required_osaurus_version": OSAURUS_VERSION, "model_version": "1"}, indent=2) + "\n")
    shutil.copy2(BANNER, d / "osaurus-x-banner.png")
    lines = []
    for f in sorted(p for p in d.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and ".cache" not in p.parts):
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for c in iter(lambda: fh.read(1 << 24), b""): h.update(c)
        lines.append(f"{h.hexdigest()}  {f.relative_to(d)}")
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(name, "files", len(lines), "gib", gib)
