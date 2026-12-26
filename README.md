<p align="center">
  <img src="https://raw.githubusercontent.com/jjang-ai/jangq/main/assets/jangq-logo-dark.png" alt="JANG" width="300">
</p>

<h3 align="center"><b>J</b>ang <b>A</b>daptive <b>N</b>-bit <b>G</b>rading</h3>
<h4 align="center">Adaptive Mixed-Precision, Hadamard-Codebook, and Trellis Quantization for Apple Silicon</h4>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-blue">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11+-green">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-black">
  <img alt="PyPI" src="https://img.shields.io/pypi/v/jang">
</p>

<p align="center">
  <a href="https://jangq.ai">Website</a> •
  <a href="https://huggingface.co/JANGQ-AI">Models</a> •
  <a href="https://pypi.org/project/jang/">PyPI</a> •
  <a href="FORMAT.md">Format Spec</a> •
  <a href="INTEGRATION.md">Integration Guide</a> •
  <a href="docs/QUANTIZATION-GUIDE.md">Quantization Guide</a> •
  <a href="examples/runtimes/README.md">Reference Runtimes</a>
</p>

---

**JANG** is an open quantization toolkit, file format family, and reference runtime collection for running frontier dense, MoE, Vision-Language (VLM), Omni (vision + audio), and speculative-decoding (MTP / DFlash / DSpark) models on Apple Silicon (MLX / Metal) and NVIDIA CUDA GPUs.

Weights stay quantized in unified GPU memory with **per-tensor / per-unit mixed precision** (from sub-2-bit trellis and Hadamard codebooks up to 8-bit / MXFP8 / NVFP4 control planes), loaded directly via zero-copy page-aligned `safetensors` mmap.

> **App Support:** [MLX Studio](https://mlx.studio) and [vMLX](https://github.com/jjang-ai/vmlx) support JANG, JANGTQ, JANGH, JANGT, and JANGHT natively. You can also run models in Python with `pip install "jang[mlx]"` or integrate the reference runtimes in [`examples/runtimes/`](examples/runtimes/).

---

## Quantization Format Family

JANG spans a family of MLX-native formats sharing one aligned `safetensors` bundle layout and `jang_config.json` contract:

| Format | Target | How It Works | Bundle Naming |
|--------|--------|--------------|---------------|
| **JANG v2 Affine** | Dense, MoE, VLM, Omni | Per-tensor mixed-precision affine (`2–8` bit, per-tensor `group_size`, `bfloat16`/`float16` scales) with MSE-Clip+LS, crest-guarded SmoothQuant + `up->down` / `v->o` folding, and dual-activation mismatch-corrected GPTQ | `<Model>-JANG_1L` … `JANG_8M` |
| **JANG Hadamard / Ternary** | Ultra-low-bit dense & MoE | Hadamard-rotated affine (`jang_hadamard`), 1-bit affine storage (`jang_affine_storage`), and 2-bit packed ternary (`PTQ1_0`) | `<Model>-JANG_2S` / `JANG_1.5` |
| **JANGTQ (TurboQuant)** | MoE, MLA, VLM | Rotation + Lloyd-Max codebook + QJL residual quantization with pre-stacked `SwitchGLU` experts and `mxtq_bits` (flat or per-role dict) | `<Model>-JANGTQ` / `JANGTQ_2L` |
| **JANGH (`tq2_*`)** | Sub-4-bit MoE & dense | Walsh-Hadamard-32 rotation + odd-cubic codebook (`2/3/4/6/8` bit) + per-row `fp16` scales + act-order mismatch-GPTQ / ALS with variance-preserving unit-gain (`tq2_packed`, `tq2_scales`) | `<Model>-JANGH2` / `JANGH3` / `JANGH4` |
| **JANGT** | Sub-2 to 4-bit MoE experts | Overlapping lookahead Schur-weighted Viterbi trellis (`L=12, V=2`, 11 rates `1.00..4.00 bpw` in `0.25` steps), `H128` min-crest signs, and closed-form LS per-column scale refit (`jt_cs`) | `<Model>-JANGT1.5` / `JANGT2` / `JANGT3` |
| **JANGHT** | Frontier MoE (30B–1T+) | **Mixed JANGT trellis + JANGH Hadamard-codebook + bit-exact MXFP8/MXFP4-INT8** all-component convex-hull knapsack allocation under an exact byte budget | `<Model>-JANGHT1.5`, `JANGHT2.3`, `JANGHT2.7`, … |
| **Codebook VQ** | Vector-quantized MoE | Lookup-table codebook experts with dedicated Metal matvec/MoE kernels | `<Model>-VQ` |
| **Image (mflux)** | Diffusion / DiT models | Mixed-precision quantization for Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein | `jang_tools.mflux_image` |

See [`FORMAT.md`](FORMAT.md) for the exact tensor schemas, bit-width shape formulas, aligned shard rules, and metadata contracts.

---

## Repository Structure

```
jangq/
├── jang-tools/                  # Python package (`jang`): CLI, converters, calibrators, allocators, stampers
│   ├── jang_tools/
│   │   ├── convert.py           # Core JANG v2 affine mixed-precision converter (AWQ / imatrix / GPTQ)
│   │   ├── allocate.py          # Sensitivity-based per-tensor bit allocator & tier profiles
│   │   ├── calibrate.py         # Activation / Hessian / imatrix calibration
│   │   ├── awq*.py              # AWQ salient-channel scaling & norm folding
│   │   ├── turboquant/          # JANGTQ (TurboQuant) codebooks, rotation, QJL, KV cache & Metal kernels
│   │   ├── pipeline/            # Unified multi-family JANG/JANGH/JANGHT/FP4-INT8/CUDA planner, mismatch-GPTQ, scale recovery, builder
│   │   ├── smoothquant.py       # INT8-NAX crest-guarded SmoothQuant norm, up->down, and GQA v->o folding
│   │   ├── qwen4_exp/           # Qwen4 MoE & Flash-Next JANG / JANGH / JANGHT converter, PLE isolation & MTP guard
│   │   ├── dsv41/               # DeepSeek-V4.1 Engram aux exporter, DSpark converter & MLA/DSA helpers
│   │   ├── jangh/               # JANGH (tq2_*) encoder, GPTQ, Metal kernels & unit-gain rescalers
│   │   ├── jangt/               # JANGT fractional-rate (1.00..4.00 bpw) trellis, CUDA/MPS lookahead Viterbi + LS jt_cs, Metal kernels
│   │   ├── mflux_image/         # Image model quantization (Qwen-Image-2.1, Turbo, Ideogram-4, FLUX-3)
│   │   ├── dflash/              # DFlash / DFlash2 speculative drafter quantization & runtime helpers
│   │   ├── format/              # 16 KiB APFS/dtype-aligned safetensors writer, JANG v2 spec & metadata contracts
│   │   ├── mtp_head_guard.py    # Measured-truth MTP proposal-head validator & stamper
│   │   └── capabilities.py      # Authoritative model-family capability & parser registry
│   └── tests/                   # Unit & contract test suite
├── examples/
│   ├── runtimes/                # Clean reference MLX runtimes extracted from vMLX for every JANG format
│   │   ├── jang_affine/         # Mixed-precision JANG loader, Hadamard, 1-bit affine, ternary bridges
│   │   ├── jangh/               # JANGH (tq2_*) routed & dense reference runtime + contract validation
│   │   ├── jangt/               # JANGT trellis & JANGHT mixed-expert reference runtime
│   │   ├── janght_adapters/     # Model-family JANGHT adapters (MiMo-V2.6, Inkling-2)
│   │   ├── codebook/            # Codebook VQ MoE runtime + Metal kernels + weight cache
│   │   ├── loaders/             # JANGTQ / JANG model-family loaders (text, VLM, DSV4, Laguna, Mistral 3, Zaya)
│   │   ├── models/              # Reference MLX model runtimes (Ergo, ERNIE-4.5, Gemma-4, MiMo-V2.6, MiniCPM-V, etc.)
│   │   └── speculative/         # Reference MTP, DFlash, and DSpark speculative decoding runtime
│   ├── convert_model.py         # Minimal conversion script
│   ├── inference_text.py        # Text generation example
│   ├── inference_reasoning.py   # Reasoning (<think>) example
│   └── inference_vlm.py         # Vision-Language example
├── jang-runtime/                # Swift + Metal JANG/JANGTQ runtime package
├── jang-server/                 # Local FastAPI quantization backend
├── JANGStudio/                  # Native macOS SwiftUI wizard for converting & verifying bundles
├── docs/                        # Adoption guides, porting checklist, JangPress memory policy
├── FORMAT.md                    # Complete JANG / JANGTQ / JANGH / JANGT / JANGHT specification
└── INTEGRATION.md               # App & runtime integration guide
```

---

## Quick Start

### Install

```bash
# Core quantization tools (macOS Apple Silicon)
pip install "jang[mlx]"

# With Vision-Language (VLM) support
pip install "jang[vlm]"

# With JANGH / JANGT / JANGHT calibration & conversion dependencies
pip install "jang[jangh]"

# Everything (MLX + VLM + PyTorch source loaders + JANGH/JANGT)
pip install "jang[all]"
```

From a local clone:

```bash
pip install -e "jang-tools[all]"
```

### Convert a Model (JANG v2 Affine)

```bash
# Automatic mixed-precision conversion (recommended profiles: JANG_2L, JANG_3M, JANG_4M, JANG_6M)
jang convert /path/to/source-model --profile JANG_4M --output /path/to/output-JANG_4M

# With activation-aware calibration (AWQ + imatrix)
jang calibrate /path/to/source-model --output calib.safetensors
jang convert /path/to/source-model --profile JANG_2L --imatrix calib.safetensors --output /path/to/output-JANG_2L

# Inspect any bundle's actual per-tensor bit widths and metadata
jang info /path/to/output-JANG_4M
```

### Run the Unified JANG / JANGH / JANGHT Pipeline (All Model Families, Apple Silicon & NVIDIA CUDA)

```bash
# List all 15 metadata-driven model families (or inspect any checkpoint's resolved contract)
jang families
jang families --model /path/to/checkpoint

# Zero-RAM header-based planning across all components under exact bpw or GiB budget
jang plan /path/to/Qwen4-35B-A3B --target-bpw 2.3
jang plan /path/to/DeepSeek-V4.1-Flash --target-bpw 1.5 --v2-fractional --cuda-tp 2

# Stream-convert to 16 KiB-aligned JANGHT (mixed JANGT + JANGH + MXFP8 + DSpark/PLE/MTP/VL)
jang janght /path/to/Qwen4-35B-A3B --target-bpw 2.3 -o /path/to/Qwen4-35B-A3B-JANGHT2.3

# Stream-convert to JANGH (H32 odd-cubic + unit-gain) or JANG Affine (MSE-Clip+LS / Mismatch-GPTQ + Mac INT8 NAX prefill opt)
jang jangh /path/to/Muse-Glimmer-1.5-30B --bits 2 -o /path/to/Muse-Glimmer-1.5-30B-JANGH2
jang affine /path/to/Muse-Glimmer-1.5-30B --target-bpw 4.5 \
  --smoothquant-stats stats.safetensors \
  -o /path/to/Muse-Glimmer-1.5-30B-JANG4.5

# Audit any bundle for Apple Silicon Mac INT8 NAX prefill readiness (Stage-1 crest, tile alignment, INT8 vs FP32 L2 parity)
jang audit-int8 /path/to/Muse-Glimmer-1.5-30B-JANG4.5

# Rewrite any existing bundle to strict 16 KiB APFS + dtype page alignment
jang align /path/to/bundle
```

See [`docs/QUANTIZATION-GUIDE.md`](docs/QUANTIZATION-GUIDE.md) for the complete calibration, sub-2-bpw JANGHT, JANGH, JANG Affine, Engram, DSpark, DFlash-2, MTP, and NVIDIA CUDA TP playbook.

### Run Inference / Inspect a Bundle

```bash
# Inspect format contract without loading weights into RAM
python examples/runtimes/run_example.py /path/to/bundle --inspect-only

# Generate with MLX for supported text bundles
python examples/runtimes/run_example.py /path/to/bundle --prompt "Explain mixed-precision quantization."
```

Check `text_loader` in the inspection output. For JANGH, JANGT, JANGHT and other bundles without a text loader here, use [a compatible runtime](examples/runtimes/README.md#quick-start). The Python snippet below is for classic JANG text packs with a chat template.

```python
from jang_tools.loader import load_jang_model
from mlx_lm import generate

model, tokenizer = load_jang_model("/path/to/model-JANG_4M")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Hello!"}],
    tokenize=False,
    add_generation_prompt=True,
)
print(generate(model, tokenizer, prompt=prompt, max_tokens=256))
```

---

## Supported Architectures & Model Families

JANG ships architecture detection, converters, calibration pipelines, and reference runtimes across dense, MoE, hybrid SSM/attention, multimodal (VL/Audio/Omni), and speculative-decoding architectures:

- **MoE & Frontier Architectures:** DeepSeek-V3 / V4 / V4.1 (MLA, SWA+CSA+HSA, mHC, Engram, DSpark), Qwen3 / Qwen3.5 / Qwen3.6 / Qwen3.8 Flash-Next / Qwen4 (GDN + QSA + MTP), GLM-5 / GLM-5.3, MiMo-V2.5 / V2.6 (VL + Audio + JANGHT), MiniMax-M2 / M3 / M3.1 (Eagle3 + JANGHT), ERNIE-4.5 / ERNIE-5.5 (MTP / DSpark + JANGHT), Kimi-K2.5 / K2.6 / K3.1 (MLA + VL + JANGT + JangPress), Inkling / Inkling-2 / Inkling-2-Mini (looped + VL + DFlash2 + JANGHT), Naive-N0.5 (SWA+DSA + JANGHT), Amazon Ergo (JANGHT + DSpark), Ling-3 / Bailing-MoE (KDA + VL + MTP), HY3 / HY4 (MTP), Nemotron-H / Nemotron-3.5 Bolt / Super-VL / Omni (Mamba-2 + Vision + Audio), LFM2 / LFM2.5 (LIV-conv + MoE), Mistral 3 / Small 4, Laguna, Zaya / Zaya-VL, OpenPangu V2, Ripple-65B, Flint-40B, Ornith-1.5 (+ DFlash2).
- **Dense, Looped & Edge Architectures:** Gemma-4 (unified text + vision + audio + QAT), Bonsai-2 / 2.5 (Hadamard affine & 2-bit ternary), Nanbeige 4.x (looped transformer), MiniCPM5 / MiniCPM-V 4.7, Spark-X2.5, Kolibri-1, K2-Horizon, Dots3-Note (omni), Muse-Glimmer (VL), Step-3.7 (VL), VoiceChat (speech).
- **Speculative Decoding:** Native **MTP** (with shard-measured proposal-head stamping via `jang_tools.mtp_head_guard`), **DFlash / DFlash2** drafter quantization & packaging (`jang_tools.dflash`), and **DSpark** drafter conversion.
- **Image Generation (`mflux_image`):** Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein.

---

## Guide for Coding Agents & Automated Pipelines

If you are an agent or developer automating model calibration, quantization, or runtime integration in this repository, read [`docs/QUANTIZATION-GUIDE.md`](docs/QUANTIZATION-GUIDE.md) first. Key rules and entry points:

- **Precision:** Set `export MLX_ENABLE_TF32=0` for all Hessian capture, calibration, and KL evaluation. Preserve `bfloat16` scales/biases on large MoE checkpoints.
- **Format choice:**
  - General 3–8 bit mixed precision → `jang calibrate` + `jang convert` (`jang_tools/convert.py`, `allocate.py`)
  - Ultra-low-bit dense (Hadamard affine / 2-bit ternary `PTQ1_0`) → `jang_tools/convert_bonsai2_jang_affine.py`, `jang_tools/ternary_packed.py`
  - Sub-4-bit Hadamard codebook (**JANGH**, `tq2_*`) → `jang_tools/jangh/` (+ `jangh_gptq_chunked.py` for wide dense layers, `jangh/tools/rescale_bundle*.py` for low-bit unit-gain scale correction)
  - Mixed trellis + Hadamard MoE (**JANGT / JANGHT**) and universal multi-family planning/conversion → `jang plan` / `jang janght` / `jang jangh` / `jang affine` (`jang_tools/pipeline/`, `jang_tools/jangt/`, `jang_tools/qwen4_exp/janght.py`)
  - TurboQuant (**JANGTQ**) → `jang_tools/turboquant/` + `jang_tools/convert_*_jangtq.py` (preserve dual-form `mxtq_bits`: flat int and per-role dict)
  - Speculative drafters → `jang_tools/mtp_head_guard.py` (MTP), `jang_tools/dflash/` (DFlash/DFlash2), `jang_tools/dsv41/convert_dspark_jang.py` & `jang_tools/pipeline/janght_builder.py` (DSpark JANGT + MXFP8)
  - Image models → `jang_tools/mflux_image/`
- **Hard bundle invariants:**
  1. Never trust top-level uniform `config.json["quantization"]["bits"]` — infer and cross-check per-tensor bits directly from shard shapes: `bits = (weight_cols * 32) / (scales_cols * group_size)`. Hard-stop on config-vs-shard disagreement.
  2. Text-only untied checkpoints (`tie_word_embeddings=false`) must emit bare `lm_head.weight` (no `language_model.` prefix).
  3. Bundle root must contain only 16 KB-aligned `model-*.safetensors` (`jang_tools.format.aligned_safetensors`) and a single `model.safetensors.index.json`; auxiliary draft sidecars go in subfolders referenced by metadata.
  4. Verify reconstruction vs source (`audit_dequant_vs_source.py`), capabilities (`verify_capabilities.py`), clean sidecars (`leakscan_bundle.py`), and coherent generation in the target mixed-precision runtime before publishing.

---

## JANG Studio (macOS App)

[JANG Studio](JANGStudio/README.md) is a native macOS SwiftUI wizard for converting HuggingFace models to JANG and JANGTQ formats with live logs, preflight checks, post-convert verification, chat preview, and HuggingFace publishing. See [`README-USER.md`](README-USER.md) for the full user guide.

---

## Documentation

- [`docs/QUANTIZATION-GUIDE.md`](docs/QUANTIZATION-GUIDE.md) — End-to-end calibration, quantization, stamping, and verification playbook for developers and coding agents
- [`FORMAT.md`](FORMAT.md) — Complete JANG v2 / JANGTQ / JANGH / JANGT / JANGHT / Hadamard / Ternary specification
- [`INTEGRATION.md`](INTEGRATION.md) — Integrating JANG formats into Python MLX or Swift runtimes
- [`examples/runtimes/README.md`](examples/runtimes/README.md) — Reference runtime modules extracted from vMLX
- [`jang-tools/jang_tools/jangh/README.md`](jang-tools/jang_tools/jangh/README.md) — JANGH Hadamard-codebook pipeline guide
- [`jang-tools/jang_tools/jangt/README.md`](jang-tools/jang_tools/jangt/README.md) — JANGT trellis & JANGHT mixed-expert pipeline guide
- [`docs/QUANTIZATION-GUIDE.md`](docs/QUANTIZATION-GUIDE.md) — Unified multi-family JANG, JANGH, JANGT, JANGHT, DSpark, DFlash-2, MTP, Engram, VL, and CUDA quantization guide
- [`jang-tools/jang_tools/mflux_image/README.md`](jang-tools/jang_tools/mflux_image/README.md) — Image model quantization scripts
- [`docs/JANGPRESS.md`](docs/JANGPRESS.md) — JangPress cold-tier MoE `mmap` + `madvise` memory policy
- [`docs/adoption/README.md`](docs/adoption/README.md) — App developer adoption kit & porting checklist

---

## License

Apache 2.0 — see [`LICENSE`](LICENSE). Created by Jinho Jang ([jangq.ai](https://jangq.ai)).
