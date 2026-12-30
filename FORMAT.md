# JANG Format Specification v2.6

> Adaptive Mixed-Precision, Hadamard-Codebook, and Trellis Quantization for Apple Silicon
> Created by Jinho Jang (eric@jangq.ai)

---

## 1. Overview

JANG is a family of open, MLX-native safetensors quantization formats for Apple Silicon. All JANG bundles share:

1. **Page-aligned standard `safetensors` shards** (`model-00001-of-NNNNN.safetensors`, …, plus a single `model.safetensors.index.json`) written via `jang_tools.format.aligned_safetensors` so weights map directly into Metal unified memory via zero-copy `mmap`.
2. **Per-tensor / per-unit mixed precision** — sensitive projections (attention, embeddings, `lm_head`, shared experts, routers, norms, vision/audio towers) stay at higher precision (6–8 bit, MXFP8, or BF16) while routed experts and bulk MLPs compress to 1.5–4 bits.
3. **Explicit bundle metadata** in `jang_config.json` alongside standard HuggingFace `config.json`, tokenizer files, and `generation_config.json`.
4. **Clean bundle root** — only `model-*.safetensors` shards and a single `model.safetensors.index.json` live at the bundle root; any auxiliary drafter or sidecar tensors live in dedicated subdirectories referenced explicitly by metadata (never discovered by glob).

---

## 2. Format Variants

### 2.1 JANG v2 Affine (Mixed-Precision MLX Affine)

Each quantized matrix uses standard MLX affine triplet tensors:

- `<prefix>.weight` — packed `uint32` codes of shape `(out_features, in_features * bits // 32)` (or `(E, out_features, in_features * bits // 32)` for stacked MoE `SwitchLinear` experts)
- `<prefix>.scales` — `bfloat16` or `float16` per-group scales of shape `(..., in_features // group_size)`
- `<prefix>.biases` — `bfloat16` or `float16` per-group zero-point offsets of shape `(..., in_features // group_size)`

**Mandatory per-tensor bit-width rule:** Never assume every tensor uses the top-level `config.json["quantization"]["bits"]`. Runtimes must infer or cross-check actual per-tensor bits directly from tensor shapes:

```text
bits = (weight.shape[-1] * 32) / (scales.shape[-1] * group_size)
```

Supported bit widths: `2, 3, 4, 5, 6, 8` (plus `1`-bit via `jang_affine_storage` and MXFP4/MXFP8/NVFP4 per-tensor mixed groups). `group_size` is per-tensor (typically `32`, `64`, or `128`).

**Untied `lm_head` rule:** Text-only untied checkpoints (`tie_word_embeddings: false`) store a bare `lm_head.weight` (never `language_model.lm_head.weight`, which is reserved for vision-language wrappers).

### 2.2 Hadamard-Rotated Affine & 2-Bit Ternary Packed (`PTQ1_0`)

- **Hadamard-rotated affine** (`examples/runtimes/jang_affine/jang_hadamard.py`): Applies a fast Walsh-Hadamard transform along the input dimension before MLX affine quantization, spreading activation outliers across channels without changing the packed `weight`/`scales`/`biases` layout. Declared via `jang_config.json["hadamard"]`.
- **1-bit affine storage** (`examples/runtimes/jang_affine/jang_affine_storage.py`): Stores 1-bit affine weights in packed `uint32` tensors with per-group `scales` and `biases`.
- **2-bit ternary packed (`PTQ1_0`)** (`examples/runtimes/jang_affine/jang_ternary_packed.py`, `jang_tools/ternary_packed.py`): Packs ternary weights `{-1, 0, +1}` into 2-bit lanes (`storage: "ternary_packed_26b"`) with per-group scales.

### 2.3 JANGTQ (TurboQuant)

JANGTQ applies randomized orthogonal rotation (Walsh-Hadamard / Givens), Gaussian Lloyd-Max scalar quantization, and optional QJL inner-product residual correction.

- Metadata: `jang_config.json` sets `"format": "jangtq"`, and `config.json` / `jang_config.json` carries `mxtq_bits`.
- **Dual-form `mxtq_bits` contract:** Loaders MUST support both:
  - a flat integer (e.g., `"mxtq_bits": 3`), and
  - a per-role dictionary (e.g., `{"attn": 8, "mlp": 3, "moe": 2, "embed": 6, "lm_head": 8}`).
- Routed MoE experts are pre-stacked into 3D `switch_mlp` tensors for direct `SwitchGLU` dispatch.

### 2.4 JANGH (`tq2_*` Hadamard-Codebook)

JANGH stores routed MoE experts (and optional dense projections) using Walsh-Hadamard-32 (`H32`) input rotation, optimal Gaussian Lloyd-Max codebooks (`2`, `3`, or `4` bits), MLX-compatible LSB bitstream packing, and per-row `float16` scales:

- `<prefix>.tq2_packed` — packed `uint32` codebook indices of shape `(E, N, K * bits // 32)` (or `(1, N, K * bits // 32)` for single-expert dense layout)
- `<prefix>.tq2_scales` — `float16` per-row scales of shape `(E, N)`
- Optional calibration metadata in `jang_config.json["jangtq2"]` (runtime contract key preserved for backward compatibility; also mirrored in `"jangh"` where applicable): records codebook family, rotation (`hadamard32`), per-layer / per-projection bit widths, and any post-quantization unit-gain scale correction.

Reference implementation: `jang_tools/jangh/` and `examples/runtimes/jangh/`.

### 2.5 JANGT (Trellis-Coded Experts) & JANGHT (Mixed Trellis + Hadamard)

- **JANGT** encodes routed expert weights with a convolutional Viterbi trellis (`K=2, V=2, L=12` or `L=16`) in `2`-bit or `3`-bit operating points. Metadata lives under `jang_config.json["jangt"]`.
- **JANGHT** combines **JANGT trellis** and **JANGH Hadamard-codebook** (and optionally MXFP8 / NVFP4 / affine) on a **per-layer, per-projection-group** basis (`gate_up` vs `down`) solved by a convex KL/MSE budget allocator under an exact byte budget.
- **JANGHT Naming Convention:** Mixed trellis + Hadamard bundles are named `<Model>-JANGHT<bpw>`, where `bpw = (whole_model_shard_bytes * 8) / bf16_param_count` (excluding any standalone speculative drafter), rounded to one decimal place (e.g. `JANGHT2.5`, `JANGHT2.7`).
- **Contract Keys:** Runtime contract keys stay `jangt` and `jangtq2` inside `jang_config.json` regardless of bundle display name.

Reference implementation: `jang_tools/jangt/`, `examples/runtimes/jangt/`, and `examples/runtimes/janght_adapters/`.

### 2.6 Codebook VQ

Vector-quantized MoE bundles store learned centroids and index tables loaded via `examples/runtimes/codebook/` (`codebook_matvec.metal`, `codebook_moe.metal`).

---

## 3. Bundle Directory Layout

```text
<Model>-<Profile>/
├── config.json                        # HuggingFace model config + MLX quantization block
├── jang_config.json                   # Authoritative JANG format, allocation, and capability metadata
├── tokenizer.json                     # Tokenizer vocabulary
├── tokenizer_config.json              # Tokenizer config (chat template kept in sync with chat_template.jinja)
├── chat_template.jinja                # Standalone chat template (optional when inline)
├── generation_config.json             # Default sampling parameters & EOS token IDs
├── model-00001-of-NNNNN.safetensors   # 16KB-aligned safetensors shards
├── ...
├── model.safetensors.index.json       # Single canonical weight index
├── vmlx_mtp_proposal_head.json        # Optional: measured-truth MTP proposal-head stamp
└── mtp_draft/                         # Optional: calibrated draft sidecar (referenced by stamp, never root-globbed)
```

---

## 4. Key Sidecar Contracts

### 4.1 `jang_config.json`

Records:
- `format` / `format_version`
- `quantization`: profile name, target/actual average bits, group size, calibration method (`awq`, `imatrix`, `gptq`, `hessian`), per-layer or per-role bit summary
- `jangt` / `jangtq2` (for JANGH / JANGT / JANGHT bundles): per-layer expert format map (`jt2`, `jt3`, `jh2`, `jh3`, `jh4`, `mxfp8`, `nvfp4`, `affine`), rotation, codebook type, trellis state length
- `capabilities` / `reasoning` / `vision` / `mtp`: authoritative serving metadata (chat parser, reasoning parser, tool parser, thinking defaults, vision/video support, speculative depth)

### 4.2 MTP Proposal-Head Stamp (`vmlx_mtp_proposal_head.json`)

For calibrated JANG bundles carrying Multi-Token Prediction (`mtp.*`) layers:
- `mtp.*` tensors stay inside the main `model-*.safetensors` shards.
- `jang_tools.mtp_head_guard` measures the actual packed bit width and group size of `lm_head` directly from shard bytes and cross-checks it against `config.json` per-module quantization overrides (hard-stopping on any config-vs-shard mismatch).
- Emits `vmlx_mtp_proposal_head.json` recording eligibility and, when applicable, the path + SHA-256 of any subfolder draft head sidecar.

### 4.3 Speculative Drafters (DFlash / DFlash2 / DSpark) & SSD Tables (PLE / Engram)

- **DFlash / DFlash2:** Packaged drafter weights live in `dflash2/` quantized via `jang_tools.dflash` or preserved via `jang_tools.pipeline.janght_builder`, keeping Markov `predecessor_codebook` / `successor_codebook` raw BF16.
- **DSpark:** Companion speculative drafter weights live in `dspark/dspark.safetensors` converted via `jang_tools.pipeline.janght_builder` (JANGT + MXFP8) or `jang_tools.dsv41.convert_dspark_jang`.
- **SSD PLE & Engram Tables:** Qwen4 PLE n-gram tables are quantized to `q4/g32` into strictly isolated root shards; DeepSeek-V4.1 Engram FP8 tables live unmodified in `engram/` alongside `engram/engram_aux.safetensors`. Both are excluded from resident whole-model `bpw` accounting.
