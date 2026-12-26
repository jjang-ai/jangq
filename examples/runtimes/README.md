# JANG Reference Runtimes (MLX / Apple Silicon)

Clean reference MLX runtime implementations extracted from [vMLX](https://github.com/jjang-ai/vmlx) covering every JANG quantization family and storage contract.

Use these modules to understand the on-disk tensor contracts, port JANG support to your own inference engine, or run JANG bundles directly in Python with MLX.

## Layout

| Directory | Format / Scope | Key Modules |
|-----------|----------------|-------------|
| [`jang_affine/`](jang_affine/) | **JANG v2 mixed-precision affine**, Hadamard-rotated affine, 1-bit affine storage, and 2-bit ternary packed (`PTQ1_0`) | `jang_loader.py`, `jang_hadamard.py`, `jang_affine_storage.py`, `jang_ternary_packed.py`, `quant_shape_inference.py`, `zero_centered_norms.py` |
| [`jangh/`](jangh/) | **JANGH** (`tq2_*` Hadamard-rotated Gaussian Lloyd-Max codebook experts & dense projections) | `format.py`, `contract.py`, `payload.py`, `runtime_identity.py`, `kernels.py`, `switch.py`, `dense.py`, `install.py` |
| [`jangt/`](jangt/) | **JANGT** (trellis-coded MoE experts) & **JANGHT** (mixed trellis + Hadamard per-unit experts) | `v2core.py`, `v2l.py`, `moe_kernels.py`, `switch.py` |
| [`janght_adapters/`](janght_adapters/) | **JANGHT model-family adapters** showing per-layer / per-unit mixed JANGT + JANGH + MXFP8/NVFP4 loading | `mimo_v26_janght.py`, `inkling2_jangh.py`, `inkling2_janght.py` |
| [`codebook/`](codebook/) | **Codebook VQ** MoE runtime + Metal kernels + weight cache | `codebook.py`, `codebook_expert_loader.py`, `codebook_moe_integration.py`, `codebook_cache.py`, `kernel_manager.py`, `codebook_matvec.metal`, `codebook_moe.metal` |
| [`loaders/`](loaders/) | **Model-family JANGTQ / JANG loaders** (text, VLM, Kimi VLM, DeepSeek-V4, Laguna, Mistral 3, Zaya) | `load_jangtq.py`, `load_jangtq_vlm.py`, `load_jangtq_kimi_vlm.py`, `load_jangtq_dsv4.py`, `load_laguna.py`, `load_mistral3.py`, `load_zaya.py` |
| [`models/`](models/) | **Clean model-family MLX reference runtimes** (VL, omni, MoE, MTP, DSpark, JANGHT) | `ergo/`, `ernie4_5/`, `gemma4_unified/`, `mimo_v26*.py`, `minicpmv4_7/`, `muse_glimmer/`, `naive_n05_flash/`, `nemotron_bolt_vl.py`, `spark2_5/`, `step3p7_mlx_vlm.py`, `zaya.py`, `zaya1_vl.py` |
| [`speculative/`](speculative/) | **Speculative decoding** reference (native MTP, DFlash, DSpark) | `speculative.py` |

## Quick Start

```bash
pip install "jang[mlx]"
python examples/runtimes/run_example.py /path/to/jang-bundle --prompt "Explain mixed-precision quantization."
```

Inspect the declared format, average bits when recorded and text loader without importing MLX or reading tensors.

```bash
python examples/runtimes/run_example.py /path/to/jang-bundle --inspect-only
```

The prompt command supports classic JANG text packs, text JANGTQ (Metal for the fused kernels), and unified generic dense packs using only MLX affine weights. If `text_loader` is null, use vMLX or MLX Studio with support for the model and format. The modules below are integration examples. For supported JANGTQ vision models see the [vision example](../../README-USER.md#using-jang-models-in-python).

## Bundle Detection Order

When integrating JANG into an inference engine, inspect `jang_config.json` (and `config.json`) in this order:

1. **JANGHT / JANGT** — `jang_config.json` contains a `jangt` section (optionally alongside `jangtq` / `jangtq2` / `jangh` for mixed JANGHT bundles). Replace routed MoE blocks with `JTMixedSwitchGLU` / `JTSwitchGLU` before calling `nn.quantize()` on the remaining affine layers.
2. **JANGH (`tq2_*`)** — `jang_config.json` or `config.json` contains a `jangtq` codebook section, `jangtq2` or `jangh` (and shards carry `*.tq2_codes` / `*.tq2_scales`). Validate the contract with `jangh/contract.py`, install routed experts via `jangh/install.py` (and dense projections via `jangh/dense.py`), then load remaining affine layers.
3. **JANGTQ (TurboQuant)** — `jang_config.json` sets `format: "jangtq"` (or `mxtq_bits` is present in `config.json`, supporting both flat integer and per-role dict forms). Dispatch via `loaders/load_jangtq.py` or `loaders/load_jangtq_vlm.py`.
4. **JANG v2 Affine (+ Hadamard / 1-bit / Ternary)** — standard `model-*.safetensors` with MLX `weight`/`scales`/`biases` tensors at per-tensor mixed bit widths (2–8 bit) and per-tensor group sizes. Infer actual per-tensor bit width from packed `uint32` shape (`bits = weight_cols * 32 / (scales_cols * group_size)`) rather than trusting top-level uniform `config.json["quantization"]["bits"]`.

See [`FORMAT.md`](../../FORMAT.md) and [`INTEGRATION.md`](../../INTEGRATION.md) for the complete specification.
