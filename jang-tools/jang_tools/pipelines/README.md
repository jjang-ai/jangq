# Model-Family Quantization & Calibration Pipelines

This directory contains working, reproducible quantization, calibration, allocation, assembly, and speculative-drafter pipelines across model families.

All pipelines expect explicit CLI paths or environment variables (`JANG_SOURCE`, `JANG_WORK`, `JANG_CALIB_CORPUS`) — nothing is hardcoded to a specific machine.

> **Important:** Set `export MLX_ENABLE_TF32=0` during Hessian capture, calibration, and KL evaluation so TF32 rounding never contaminates curvature statistics.

## Pipeline Index

| Pipeline | Formats | Highlights |
|----------|---------|------------|
| [`dsv41_janght/`](dsv41_janght/) | JANGHT, DSpark | DeepSeek-V4.1 corpus build, layer capture, budget allocation, trellis/Hadamard encode, bundle assembly, and DSpark drafter conversion |
| [`mimo_v26_janght/`](mimo_v26_janght/) | JANGHT, JANGH, VL/Omni | MiMo-V2.6 multimodal corpus, capture, per-unit curves, mixed JANGT/JANGH allocation, encoding, and bundle verification |
| [`minimax_m31_janght/`](minimax_m31_janght/) | JANGHT | MiniMax-M3.1 prompt/corpus capture, allocation, assembly, floor checks, and bundle eval |
| [`qwen38_jangh/`](qwen38_jangh/) | JANGH, Affine, MTP | Qwen3.8 Flash-Next corpus, JANGH + affine curves, imatrix merge, PLE rules, MTP staging, and finalization |
| [`qwen38_janght/`](qwen38_janght/) | JANGHT | Qwen3.8 Flash-Next low-bit trellis/Hadamard measurement, allocation, encode, and assembly |
| [`qwen4_vl_affine/`](qwen4_vl_affine/) | Calibrated Affine, VL | Qwen4-35B-A3B Hessian capture, VL augmentation, staged quantization, and bundle finalization |
| [`inkling2_janght/`](inkling2_janght/) | JANGHT, JANGH, Affine, VL | Inkling-2 Mini/Small text + vision capture, curves, mixed JANGHT allocation, encode, assemble, and finalize |
| [`ernie55_janght/`](ernie55_janght/) | JANGHT, MXFP8, DSpark | ERNIE-5.5 Flash calibration prompts, MXFP8 trunk + packed JANGH/JANGT expert bank encoding, budget solver, and DSpark packaging |
| [`nemotron35_bolt_janght/`](nemotron35_bolt_janght/) | JANGHT, JANG_4M | Nemotron-3.5 Bolt 74B corpus, capture, curves, allocation, encode, and JANGHT / 4M assembly |
| [`ornith15_jangh/`](ornith15_jangh/) | JANGH, Affine, VL | Ornith-1.5 122B Hessian capture, curves, allocation, affine + JANGH encode, and assembly |
| [`dflash2_drafter/`](dflash2_drafter/) | DFlash2 | DFlash2 speculative drafter preparation, staging, and verified bundle installation |
| [`kimi_k31_jangt/`](kimi_k31_jangt/) | JANGT, VL | Kimi-K3.1 calibration corpus, MACA calibration, expert allocation, JANGT quantization, and VL bundle upgrade |
| [`ripple_65b/`](ripple_65b/) | JANGH, Drafter | Ripple-65B allocation, planning, JANGH encode, assembly, and drafter stamping |
| [`flint_40b/`](flint_40b/) | JANGH / Affine | Flint-40B allocation and bundle assembly |
| [`d3_jangh/`](d3_jangh/) | JANGH, MTP | D3 capture, calibration selection, plan derivation, encode, assembly, and MTP integration |
| [`lfm25_24b/`](lfm25_24b/) | Calibrated Affine | LFM2.5-24B-A2B capture, planning, conversion, and stamping |
| [`ling3_jangh/`](ling3_jangh/) | JANGH | Ling-3 corpus capture, JANGH build, and KL evaluation |
| [`dense_jangh/`](dense_jangh/) | Dense JANGH | Single-expert dense JANGH MLP encoding, bundle builder, and loader |
| [`nanbeige43/`](nanbeige43/) | JANGH / Affine | Nanbeige-4.3-33B allocation, planning, encode, assembly, and verification |
| [`bonsai25/`](bonsai25/) | Hadamard Affine / Ternary | Bonsai-2.5 finalization (paired with `jang_tools.convert_bonsai2_jang_affine`) |

## Related Top-Level Package Pipelines

- **`jang_tools.jangh.glm53` & `jang_tools.jangh.n05`** — GLM-5.3-Flash and Naive-N0.5-Flash JANGH pipelines + `jang_tools.jangh.tools` scale rescaling.
- **`jang_tools.jangt`** — Core JANGT Viterbi trellis (`v2core`, `v2l`), JANGHT allocator (`allocate`), and MoE encoder (`moe_encode`).
- **`jang_tools.dflash`** — DFlash Q8 drafter quantizer (`quantize_drafter_q8`) and MLX runner (`e2e_mlx`).
- **`jang_tools.mflux_image`** — Image quantization for Qwen-Image-2.1, Qwen-Image-2.1-Turbo, Ideogram-4, and FLUX-3 Klein.
- **`jang_tools.nanbeige` / `spark25` / `minicpm5` / `k2_horizon` / `kolibri1` / `inkling2` / `mimo_v2` / `dsv4` / `dsv41` / `qwen4_exp`** — Standalone architecture packages with converters, calibrators, and MLX model definitions.
