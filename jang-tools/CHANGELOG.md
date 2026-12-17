# jang-tools Changelog

## 2.6.0

- Added `jang_tools.jangt` (JANGT trellis & JANGHT mixed trellis + Hadamard encoder, Viterbi core, allocator, and reference Metal kernels).
- Added `jang_tools.mflux_image` (Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein quantization scripts).
- Added `jang_tools.pipelines` covering 20 model-family quantization, calibration, DSpark, DFlash/DFlash2, MTP, and VL/Omni pipelines.
- Added `inkling2`, `k2_horizon`, `kolibri1`, `spark25`, `minicpm5`, calibrated `nanbeige` (AWQ + imatrix), `convert_bonsai2_jang_affine`, `jangh_gptq_chunked`, `ternary_packed`, and `dflash` Q8 drafter quantization.
- Updated `capabilities.py` with `spark2_5`, `nanbeige`, `kolibri1`, and `k2_horizon` alongside `inkling` and existing families.
- Wired shard-measured `mtp_head_guard` proposal-head stamping into MTP stampers.

## 2.5.53

- Contiguous aligned safetensors writing for all JANG v2 shards.
- DeepSeek-V4.1, MiMo-V2.6, Qwen3.8/Qwen4, GLM-5.3, and JANGH (`tq2_*`) conversion and calibration pipelines.
- Aligned safetensors writer (`jang_tools.format.aligned_safetensors`) and bundle capability verification.
