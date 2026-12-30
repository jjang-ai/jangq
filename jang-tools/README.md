# jang

**JANG** (Jang Adaptive N-bit Grading) — adaptive mixed-precision affine (**JANG**), Hadamard-codebook (**JANGH**), fractional-rate trellis (**JANGT** / **JANGHT**), TurboQuant (**JANGTQ**), and bit-exact **MXFP4-INT8 / MXFP8** quantization tools for Apple Silicon (MLX / Metal) and NVIDIA CUDA GPUs.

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
# List all 15 supported model families or inspect a checkpoint
jang families
jang families --model /path/to/model

# Zero-RAM all-component JANGHT / JANGH / JANG planning
jang plan /path/to/Qwen4-35B-A3B --target-bpw 2.3
jang plan /path/to/DeepSeek-V4.1-Flash --target-bpw 1.5 --v2-fractional --cuda-tp 2

# Stream-convert to 16 KiB-aligned JANGHT, JANGH, or JANG Affine (Mac INT8 NAX prefill opt enabled by default)
jang janght /path/to/Qwen4-35B-A3B --target-bpw 2.3 -o /path/to/Qwen4-35B-A3B-JANGHT2.3
jang jangh /path/to/Muse-Glimmer-1.5-30B --bits 2 -o /path/to/Muse-Glimmer-1.5-30B-JANGH2
jang affine /path/to/Muse-Glimmer-1.5-30B --target-bpw 4.5 --smoothquant-stats stats.safetensors -o /path/to/Muse-Glimmer-1.5-30B-JANG4.5

# Classic MLX-native mixed-precision profile conversion
jang convert /path/to/model --profile JANG_4M --output /path/to/model-JANG_4M

# Inspect bundle metadata, audit Apple Silicon Mac INT8 NAX prefill readiness, or align shards to 16 KiB APFS
jang inspect /path/to/model-JANG_4M
jang audit-int8 /path/to/model-JANG_4M
jang align /path/to/model-JANG_4M
```

## Included Pipelines & Modules

- **`jang_tools.pipeline`** — Unified multi-family planner, encoder, and 16 KiB-aligned bundle builder across 15 architecture families (Qwen4 MoE / Flash-Next, Muse-Glimmer 1.5, Qwen3-Next, DeepSeek-V4.1, Qwen Dense, Nemotron-H/Omni/Bolt, Gemma 4, Inkling 2, Ling 3, MiniMax M3, MiMo V2, GLM-5 Next, LFM2, and generic MoE/dense). Includes dual-activation mismatch-corrected GPTQ, MSE-Clip+LS, variance-preserving JANGH unit-gain + ALS, interleaved scale recovery + Dynamic-KL distillation, INT8-NAX prefill evaluation, MXFP4/NVFP4-INT8 bit-exact codecs, isolated SSD PLE shards, Engram FP8 + `engram_aux.safetensors`, DSpark JANGT+MXFP8, DFlash-2, VL aligner splitting, and NVIDIA CUDA TP alignment.
- **`jang_tools.jangt`** — Fractional-rate JANGT trellis (`1.00..4.00 bpw` in `0.25` steps), overlapping lookahead Schur-weighted Viterbi encoder (`cuda_encode.py`) with closed-form LS per-column scale refit (`jt_cs`), allocator, and Metal reference kernels.
- **`jang_tools.jangh` & `jangh_gptq_chunked`** — JANGH (`tq2_*`) Walsh-Hadamard-32 odd-cubic codebook (`2/3/4/6/8`-bit) encoding, act-order Hessian GPTQ, unit-gain scale correction, and Metal `TQSwitchGLU` kernels.
- **`jang_tools.smoothquant`** — INT8-NAX crest-guarded RMSNorm smoothing (standard & zero-centered), exact `up_proj -> down_proj` folding, and GQA `v_proj -> o_proj` folding.
- **`jang_tools.qwen4_exp` & `jang_tools.dsv41`** — Dedicated Qwen4 JANG/JANGHT (`python -m jang_tools.qwen4_exp.janght`) and DeepSeek-V4.1 Engram / DSpark utilities.
- **`jang_tools.convert` / `allocate` / `calibrate` / `awq`** — Mixed-precision JANG v2 affine conversion, sensitivity allocation, AWQ norm folding, imatrix, MSE-Clip+LS, and full-Hessian mismatch-GPTQ.
- **`jang_tools.turboquant`** — JANGTQ (TurboQuant) rotation, Lloyd-Max codebooks, QJL residual quantization, KV cache, and Metal kernels.
- **`jang_tools.dflash`** — DFlash / DFlash2 speculative drafter quantization and packaging.
- **`jang_tools.mtp_head_guard`** — Shard-measured MTP proposal-head validation and stamping.
- **`jang_tools.mflux_image`** — Mixed-precision quantization for Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein.

## License

Apache 2.0. Created by Jinho Jang (eric@jangq.ai).
