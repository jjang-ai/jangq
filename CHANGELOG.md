# Changelog

## 2.7.0

- **Unified multi-family quantization stack (`jang_tools.pipeline`):** Replaced legacy per-model scratch scripts with one metadata-driven planner, encoder, and 16 KiB-aligned bundle assembler covering 15 architecture families (Qwen4 MoE / Flash-Next, Muse-Glimmer 1.5, Qwen3-Next, DeepSeek-V4.1, Qwen Dense, Nemotron-H/Omni/Bolt, Gemma 4, Inkling 2, Ling 3, MiniMax M3, MiMo V2, GLM-5 Next, LFM2, and generic MoE/dense) with first-class CLI subcommands (`jang families`, `jang plan`, `jang janght`, `jang jangh`, `jang affine`, `jang align`, `jang audit-int8`) and NVIDIA CUDA TP alignment (`--cuda-tp`).
- **Apple Silicon Mac INT8 NAX prefill optimization (`--mac-int8`, enabled by default):** Added Stage-1 row crest-factor guarding (`rmax / row_rms <= 16.0`) inside SmoothQuant and `affine_mismatch_gptq`, calibration-free exact weight-only `up_proj -> down_proj` RMS balancing, automatic activation-aware `up->down` and GQA `v->o` folding (including bias folding), `jang_config.json["mac_int8"]` readiness telemetry, and O(1)-memory `jang audit-int8` bundle verification across `affine`, `jangtq2`, `jangt`, and `mxfp4_i8`.
- **Sub-2 bpw JANGT trellis upgrades (`jang_tools.jangt.{fractional,cuda_encode}`):** Added all 11 fractional bitrates (`1.00..4.00 bpw` in `0.25` steps; v1 rates bit-exact), overlapping lookahead Schur-weighted Viterbi (`block_size=32, lookahead=24`, minimum-crest `H128` signs), closed-form H-weighted least-squares per-column scale refit (`jt_cs`), and diagonal-Hessian fast-path.
- **JANG Affine & JANGH upgrades (`mismatch_gptq.py`, `smoothquant.py`, `jangh_gptq_chunked.py`, `convert.py`):** Added batched MSE-Clip+LS initialization, dual-activation mismatch-corrected GPTQ across dense & 6-bit models, INT8-NAX crest-guarded SmoothQuant RMSNorm + exact `up->down` + GQA `v->o` folding, 6/8-bit odd-cubic JANGH codebooks with ALS + variance-preserving unit-gain, interleaved scale recovery + Dynamic-KL distillation, and bit-exact MXFP4/NVFP4-INT8 + MXFP8 trunk preservation.
- **First-class multimodal & speculative components:** Automated isolated `q4/g32` Qwen4 SSD PLE shards, unshifted `mtp.pre_fc_norm_*` + calibrated `mtp_head_guard` stamping, separate VL vision vs aligner bit floors, unmodified DeepSeek-V4.1 `engram/` + `engram_aux.safetensors`, DSpark JANGT+MXFP8 sidecar packaging, and DFlash-2 Markov BF16 preservation.
- **Repository hygiene & CI boundary:** Removed legacy broken/hardcoded scratch scripts, scrubbed internal notes and attributions, and expanded `.github/scripts/check_public_hygiene.py` across all source and documentation files.

## 2.6.0

- **JANGT & JANGHT core:** Added Viterbi trellis (`jang_tools.jangt`) and mixed trellis + Hadamard-codebook (`JANGHT`) allocation, encoding, and assembly.
- **New architecture packages:** Added calibrated converters, calibrators, and MLX runtimes for `inkling2`, `k2_horizon`, `kolibri1`, `spark25`, `minicpm5`, `nanbeige` (AWQ + imatrix), Hadamard/ternary (`convert_bonsai2_jang_affine`, `ternary_packed`), and chunked dense JANGH GPTQ (`jangh_gptq_chunked`).
- **Image quantization (`jang_tools.mflux_image`):** Added mixed-precision quantization scripts for Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein.
- **MTP proposal-head guard:** Wired shard-measured `jang_tools.mtp_head_guard` verification and stamping across MTP-capable stampers.
- **Reference runtimes (`examples/runtimes/`):** Added clean MLX reference runtimes covering JANG v2 affine, Hadamard-rotated affine, 1-bit affine storage, 2-bit ternary packed (`PTQ1_0`), JANGH (`tq2_*`), JANGT/JANGHT, model-family JANGHT adapters, Codebook VQ (+ Metal kernels), JANGTQ loaders, model-family runtimes, and speculative decoding (MTP / DFlash / DSpark).

## 2.5.53

- Contiguous safetensors shard writing for all JANG v2 shards.
- DeepSeek-V4.1 runtime, vision prefill chunking, and DSpark speculative decoding support.
- MiMo-V2.6 calibrated mixed-precision conversion and multimodal (VL + audio) runtime support.
- JANGH (`tq2_*`) Hadamard-codebook package with GLM-5.3 and Naive-N0.5 pipelines and unit-gain scale rescaling tools.
- JANG Studio native macOS conversion wizard and local `jang-server` backend.
