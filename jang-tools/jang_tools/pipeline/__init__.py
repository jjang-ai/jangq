"""Universal JANG / JANGH / JANGHT quantization pipeline across all model families.

Provides modular, metadata-driven stages:
  - ``families``: declarative architecture registry covering Qwen4 MoE, Muse-Glimmer,
    Qwen3-Next/3.5-3.8 MoE, DeepSeek V4/V4.1/V3, Qwen Dense, Nemotron-H/Omni/Bolt,
    Gemma 4, Inkling 2, Ling 3, MiniMax M3, MiMo V2, GLM-5 Next, LFM2, and generics.
  - ``janght_builder``: universal header-based all-component planner, CUDA/MPS/CPU
    JANGT/JANGH/Affine encoder, and 16 KiB APFS-aligned bundle assembler.
  - ``mismatch_gptq``: streaming dual-activation mismatch-corrected sequential rounding
    for affine (2/3/4/6/8-bit) and Hadamard-32 odd-cubic (2/3/4/6/8-bit) projections.
  - ``scale_recovery``: frozen-code interleaved per-layer scale reconstruction and
    whole-model candidate-wise dynamic-KL scale distillation.
  - ``joint_allocator``: all-component multiple-choice knapsack allocation with
    2-pass residual marginal-sensitivity refinement.
  - ``int8_prefill_eval``: row-normalized INT8 NAX prefill simulator (with 4-outlier
    gate) and dual in-distribution / out-of-distribution evaluation harness.
  - ``fp4_int8_codec``: INT8-direct E2M1 MXFP4 and NVFP4 preservation codecs.
  - ``runner``: streaming layer-by-layer orchestration helpers.
"""
from __future__ import annotations

__all__ = [
    "families",
    "fp4_int8_codec",
    "int8_prefill_eval",
    "janght_builder",
    "joint_allocator",
    "mismatch_gptq",
    "runner",
    "scale_recovery",
]
