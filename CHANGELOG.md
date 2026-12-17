# Changelog

## 2.6.0

- **JANGT & JANGHT pipelines:** Added full Viterbi trellis (`jang_tools.jangt`) and mixed trellis + Hadamard-codebook (`JANGHT`) calibration, sensitivity allocation, encoding, and assembly pipelines.
- **20 model-family pipelines (`jang_tools.pipelines`):** Added working quantization, calibration, DSpark, DFlash/DFlash2, MTP, and VL/Omni pipelines across DeepSeek-V4.1, MiMo-V2.6, MiniMax-M3.1, Qwen3.8/Qwen4, Inkling-2, ERNIE-5.5, Nemotron-3.5 Bolt, Ornith-1.5, Kimi-K3.1, Ripple-65B, Flint-40B, D3, LFM2.5-24B, Ling-3, Dense JANGH, Nanbeige-4.3, and Bonsai-2.5.
- **New architecture packages:** Added calibrated converters, calibrators, and MLX runtimes for `inkling2`, `k2_horizon`, `kolibri1`, `spark25`, `minicpm5`, `nanbeige` (AWQ + imatrix), Hadamard/ternary (`convert_bonsai2_jang_affine`, `ternary_packed`), and chunked dense JANGH GPTQ (`jangh_gptq_chunked`).
- **Image quantization (`jang_tools.mflux_image`):** Added mixed-precision quantization scripts for Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein.
- **MTP proposal-head guard:** Wired shard-measured `jang_tools.mtp_head_guard` verification and stamping across MTP-capable stampers.
- **Reference runtimes (`examples/runtimes/`):** Added clean MLX reference runtimes from vMLX covering JANG v2 affine, Hadamard-rotated affine, 1-bit affine storage, 2-bit ternary packed (`PTQ1_0`), JANGH (`tq2_*`), JANGT/JANGHT, model-family JANGHT adapters, Codebook VQ (+ Metal kernels), JANGTQ loaders, clean model-family runtimes, and speculative decoding (MTP / DFlash / DSpark).
- **Documentation & hygiene:** Rewrote `README.md`, `FORMAT.md`, `INTEGRATION.md`, and `jang-tools/README.md`; removed hardcoded paths and internal artifacts across the repository.

## 2.5.53

- Contiguous safetensors shard writing for all JANG v2 shards.
- DeepSeek-V4.1 runtime, vision prefill chunking, and DSpark speculative decoding support.
- MiMo-V2.6 calibrated mixed-precision conversion and multimodal (VL + audio) runtime support.
- JANGH (`tq2_*`) Hadamard-codebook package with GLM-5.3 and Naive-N0.5 pipelines and unit-gain scale rescaling tools.
- JANG Studio native macOS conversion wizard and local `jang-server` backend.
