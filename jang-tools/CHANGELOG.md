# jang-tools Changelog

## 2.7.1

- Added native `compressed-tensors` NVFP4 (`nvfp4-pack-quantized`) detection and E2M1 dequantization, full `hy_v4_flash` family support (3D stacked `experts.gate_up_proj` + `experts.down_proj`, isolated BF16 SSD Engram shards, inline DFly2.1 & ViT quantization, clamped-SwiGLU fold guard), and 2-bit affine routed-expert planning.
- Added post-rounding Hessian-weighted closed-form `(scale, bias)` least-squares refinement in `affine_mismatch_gptq` guarded by exact mismatch loss and Stage-1 INT8 NAX crest cap.
- Landed pipeline & CLI fixes: shared `jt_su` for split `gate_proj`/`up_proj`, DeepSeek-V4.1 CUDA bundle layout alignment, faster CUDA JANGT chunking, `jang validate`/`inspect` v2 bundle checks, output-directory safety checks, calibration pre-flight validation & layer-Hessian MLP-input scoping, plan-checkpoint validation, LICENSE/template copying, single-copy expert stacking, stacked MXFP4-INT8 support, and default `up->down` balancing in `jang_tools.pipeline` CLI.
- Fixed `convert_model` mixed F32/BF16 `_load_bf16_tensor` `UnboundLocalError`, final on-disk capabilities re-stamping before `verify_directory`, and external-fixture skips in pytest.

## 2.7.0

- Added `jang_tools.pipeline`: unified multi-family planner, encoder, scale-recovery, INT8-NAX evaluator/auditor, MXFP4/NVFP4-INT8 codec, and 16 KiB-aligned bundle builder across 15 model families with CLI commands `jang families`, `jang plan`, `jang janght`, `jang jangh`, `jang affine`, `jang align`, and `jang audit-int8`.
- Added default-on Apple Silicon Mac INT8 NAX prefill optimizations (`--mac-int8`): Stage-1 row-crest guard (`<= 16.0`) in SmoothQuant and `affine_mismatch_gptq`, calibration-free exact weight-only `up_proj -> down_proj` RMS balancing, auto-enabled `up->down` and GQA `v->o` folding (with bias folding), `jang_config.json["mac_int8"]` telemetry, and `jang audit-int8`.
- Upgraded `jang_tools.jangt` with all 11 fractional bitrates (`1.00..4.00 bpw`), overlapping lookahead Schur-weighted Viterbi (`cuda_encode.py`), closed-form LS per-column scale refit (`jt_cs`), and diagonal-Hessian fast-path.
- Upgraded `jang_tools.convert`, `jangh_gptq_chunked.py`, `smoothquant.py`, `qwen4_exp`, `architectures.py`, `allocate.py`, and `format/aligned_safetensors.py` (16 KiB APFS alignment, MSE-Clip+LS, mismatch-GPTQ, JANGH unit-gain + ALS, crest-guarded norm/`up->down`/`v->o` folding, isolated Qwen4 PLE, DSpark JANGT+MXFP8, Engram aux, and CUDA TP alignment).
- Removed legacy per-model scratch scripts and scrubbed hardcoded paths and internal notes.

## 2.6.0

- Added `jang_tools.jangt` (JANGT trellis & JANGHT mixed trellis + Hadamard encoder, Viterbi core, allocator, and reference Metal kernels).
- Added `jang_tools.mflux_image` (Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein quantization scripts).
- Added `inkling2`, `k2_horizon`, `kolibri1`, `spark25`, `minicpm5`, calibrated `nanbeige` (AWQ + imatrix), `convert_bonsai2_jang_affine`, `jangh_gptq_chunked`, `ternary_packed`, and `dflash` Q8 drafter quantization.
- Updated `capabilities.py` with `spark2_5`, `nanbeige`, `kolibri1`, and `k2_horizon` alongside `inkling` and existing families.
- Wired shard-measured `mtp_head_guard` proposal-head stamping into MTP stampers.

## 2.5.53

- Contiguous aligned safetensors writing for all JANG v2 shards.
- DeepSeek-V4.1, MiMo-V2.6, Qwen3.8/Qwen4, GLM-5.3, and JANGH (`tq2_*`) conversion and calibration pipelines.
- Aligned safetensors writer (`jang_tools.format.aligned_safetensors`) and bundle capability verification.
