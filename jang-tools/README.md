# jang

**JANG** (Jang Adaptive N-bit Grading) — adaptive mixed-precision, Hadamard-codebook (**JANGH**), trellis (**JANGT** / **JANGHT**), and TurboQuant (**JANGTQ**) quantization tools for Apple Silicon and MLX.

- Website: [jangq.ai](https://jangq.ai)
- Models: [huggingface.co/JANGQ-AI](https://huggingface.co/JANGQ-AI)
- Repository: [github.com/jjang-ai/jangq](https://github.com/jjang-ai/jangq)

## Installation

```bash
pip install "jang[mlx]"      # Core quantization + MLX inference
pip install "jang[vlm]"      # Vision-Language models
pip install "jang[jangh]"    # JANGH / JANGT / JANGHT pipelines
pip install "jang[all]"      # All optional dependencies
```

## Quick Start

```bash
# Convert a HuggingFace model to mixed-precision JANG v2 affine
jang convert /path/to/model --profile JANG_4M --output /path/to/model-JANG_4M

# Calibrate with activation/Hessian statistics
jang calibrate /path/to/model --output calib.safetensors
jang convert /path/to/model --profile JANG_2L --imatrix calib.safetensors --output /path/to/model-JANG_2L

# Inspect bundle metadata and per-tensor bit widths
jang info /path/to/model-JANG_4M
```

## Included Pipelines & Modules

- **`jang_tools.convert` / `allocate` / `calibrate` / `awq`** — Mixed-precision JANG v2 affine conversion, sensitivity allocation, AWQ norm folding, imatrix, and GPTQ.
- **`jang_tools.turboquant`** — JANGTQ (TurboQuant) rotation, Lloyd-Max codebooks, QJL residual quantization, KV cache, and Metal kernels.
- **`jang_tools.jangh`** — JANGH (`tq2_*`) Walsh-Hadamard-32 codebook encoding, Hessian GPTQ, unit-gain scale correction, and Metal `TQSwitchGLU` kernels.
- **`jang_tools.jangt`** — JANGT Viterbi trellis (`K=2, V=2, L=12/16`) and JANGHT mixed trellis + Hadamard expert allocation, encoding, and kernels.
- **`jang_tools.pipelines`** — 20 model-family quantization, calibration, DSpark, DFlash, MTP, and VL pipelines (DeepSeek-V4.1, MiMo-V2.6, MiniMax-M3.1, Qwen3.8/Qwen4, Inkling-2, ERNIE-5.5, Nemotron-3.5, Ornith-1.5, Kimi-K3.1, Ripple-65B, Flint-40B, D3, LFM2.5, Ling-3, Nanbeige, Bonsai-2.5, and more).
- **`jang_tools.dflash`** — DFlash / DFlash2 speculative drafter quantization and packaging.
- **`jang_tools.mtp_head_guard`** — Shard-measured MTP proposal-head validation and stamping.
- **`jang_tools.mflux_image`** — Mixed-precision quantization for Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein.

## License

Apache 2.0. Created by Jinho Jang (eric@jangq.ai).
