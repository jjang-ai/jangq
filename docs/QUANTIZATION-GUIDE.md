# JANG Quantization & Calibration Guide (Reference for Developers & Coding Agents)

This document is a self-contained technical playbook for calibrating, quantizing, allocating, assembling, stamping, and verifying models with `jang-tools`.

---

## 1. Non-Negotiable Rules & Invariants

Follow these invariants across every quantization pipeline:

1. **Disable TF32 during calibration and evaluation:** Always run `export MLX_ENABLE_TF32=0` before capturing activations, computing Hessians, running AWQ/imatrix fits, or scoring held-out KL. Never allow TF32 rounding into Hessian matrices.
2. **Derive per-tensor bit widths from shard bytes, never trust top-level defaults:** Mixed-precision bundles mix 2–8 bit tensors in one checkpoint. Always cross-check `config.json` per-module quantization overrides against actual packed tensor shapes:
   ```text
   bits = (weight.shape[-1] * 32) / (scales.shape[-1] * group_size)
   ```
   A disagreement between metadata and shard bytes is a hard stop — fix the metadata or reconvert; never paper over it.
3. **Preserve `bfloat16` scales and biases on large MoE models:** Models with 128–512 experts overflow `float16` scales. Keep `bfloat16` scales/biases whenever the source is `bfloat16`.
4. **Untied text-only `lm_head` naming:** When `tie_word_embeddings=false` and the model has no vision encoder, the bundle MUST ship bare `lm_head.weight` (never `language_model.lm_head.weight`, which is reserved for vision-language wrappers).
5. **Clean bundle root:** Only `model-NNNNN-of-NNNNN.safetensors` shards and a single `model.safetensors.index.json` belong at the bundle root. Auxiliary sidecars (e.g., calibrated MTP draft heads or DFlash drafters) go in subdirectories referenced explicitly by metadata — never discovered by root glob.
6. **16 KB page-aligned shards:** Always finalize shards through `jang_tools.format.aligned_safetensors` (or `jang_tools.format.writer.write_jang_v2_model`) so MLX/Metal `mmap` loads zero-copy.
7. **Dual-form `mxtq_bits`:** Any JANGTQ bundle or loader must support both flat integer (`"mxtq_bits": 3`) and per-role dict (`{"attn": 8, "mlp": 3, "moe": 2, ...}`).
8. **Verify in the real target runtime:** Check bundle integrity, dequantized reconstruction error vs source, held-out KL/top-1, and end-to-end coherent generation in the target mixed-precision runtime (e.g. `vmlx` / `vmlx-swift`) before publishing.

---

## 2. Format Selection Matrix

Choose the format based on architecture, target size (bpw), and target runtime:

| Use Case | Recommended Format | Primary Entry Points |
|----------|--------------------|----------------------|
| General dense, MoE, VLM, Omni (3–8 bit) | **JANG v2 Affine** (MSE-Clip+LS / Mismatch-GPTQ + SmoothQuant) | `jang affine`, `jang calibrate`, `jang convert` |
| Ultra-low-bit dense / edge (1.5–2.5 bit) | **Hadamard Affine** or **Ternary Packed (`PTQ1_0`)** | `jang_tools.convert_bonsai2_jang_affine`, `jang_tools.ternary_packed` |
| TurboQuant MoE / MLA / VLM | **JANGTQ** | `jang_tools.turboquant`, `jang_tools.convert_*_jangtq` |
| Sub-4-bit MoE or dense (2–6 bit codebook) | **JANGH (`tq2_*`)** (H32 odd-cubic + unit-gain) | `jang jangh`, `jang_tools.jangh`, `jang_tools.jangh_gptq_chunked` |
| Sub-2 to 4-bit routed MoE experts (trellis) | **JANGT** (lookahead Viterbi + LS `jt_cs`) | `jang janght --mode jangt`, `jang_tools.jangt.cuda_encode` |
| Frontier MoE under a tight RAM budget (1.4–3.0 bpw) | **JANGHT** (mixed JANGT + JANGH + bit-exact MXFP8/MXFP4-INT8) | `jang plan`, `jang janght`, `jang_tools.qwen4_exp.janght` |
| Speculative drafters & SSD tables (MTP / DFlash2 / DSpark / Engram) | **MTP stamp / DFlash2 / DSpark JANGT / Engram** | `jang_tools.mtp_head_guard`, `jang_tools.dflash`, `jang_tools.pipeline.janght_builder`, `jang_tools.dsv41` |
| Diffusion / DiT image models | **mflux Image Quantization** | `jang_tools.mflux_image` |

---

## 3. End-to-End Workflows

### 3.1 JANG v2 Mixed-Precision Affine (Standard Pipeline)

```bash
export MLX_ENABLE_TF32=0

# 1. Inspect source architecture and recommended profiles
jang recommend --model /path/to/source-model

# 2. (Optional) Export a weight-only importance matrix for separate analysis.
#    Profile conversions read the source weights directly.
jang calibrate /path/to/source-model --output calib.safetensors

# 3. Convert with mixed-precision profile (e.g. JANG_2L, JANG_3M, JANG_4M, JANG_6M, JANG_8M)
jang convert /path/to/source-model \
  --profile JANG_4M \
  --output /path/to/output-JANG_4M

# 4. Inspect the bundle format, tensor counts and size
jang inspect /path/to/output-JANG_4M
```

The `--method` choices for `jang convert` are `mse` (default), `rtn` and `mse-all`. For Hessian-guided GPTQ, install the `jang[torch]` extra and put sample prompts in `corpus.txt`, one per line. Pass the same model and Hessian directory to both commands. Check the conversion summary for the methods selected.

```bash
jang calibrate /path/to/source-model --mode activations --corpus corpus.txt --hessians-out ./hessians -o ./calib.safetensors
jang affine /path/to/source-model --hessians ./hessians -o /path/to/out
```

### 3.2 JANGH (`tq2_*` Walsh-Hadamard-32 Codebook + Hessian GPTQ)

JANGH rotates expert inputs by Walsh-Hadamard-32 (`H32`), fits optimal Gaussian Lloyd-Max codebooks (`2`, `3`, or `4` bit) with per-row `fp16` scales, and solves GPTQ in the rotated basis.

```bash
export MLX_ENABLE_TF32=0

# 0. Run kernel & SwitchGLU self-tests first
python -m jang_tools.jangh.tests.test_jangtq2
python -m jang_tools.jangh.tests.test_switch

# 1. Layer-streamed BF16 capture (reservoir activations, router stats, per-expert E[x^2])
python -m jang_tools.jangh.glm53.stream_capture \
  --model /path/to/src \
  --seqs /path/to/corpus.jsonl \
  --stats-out diag.safetensors \
  --ref-out klref.safetensors

# 2. Per-layer error curves and byte-budget bit allocation
python -m jang_tools.jangh.glm53.calib_tq \
  --model /path/to/src --diag diag.safetensors --out ./calib --experts 32 --rotation hadamard32
python -m jang_tools.jangh.glm53.plan \
  --model /path/to/src --census grid_census.json --calib ./calib/calib_tq_h32.json --out plan.json

# 3. Convert, audit, evaluate held-out KL, and finalize aligned shards
python -m jang_tools.jangh.glm53.convert_tq \
  --model /path/to/src --plan plan.json --diag diag.safetensors --imatrix imatrix.safetensors \
  --out /path/to/bundle --rotation hadamard32
python -m jang_tools.jangh.glm53.audit /path/to/bundle
python -m jang_tools.jangh.glm53.kl_eval_tq --bundle /path/to/bundle --klref klref.safetensors --metrics-out kl.json
```

**Low-bit reasoning scale correction:** Error-minimizing row scales shrink matrix norms (`<w,q>/<w,w> ≈ 0.88` at 2-bit, `0.965` at 3-bit), which can cause long reasoning traces to fail to close `</think>`. If measured on transcripts, apply unit-gain rescaling without changing codes or bundle size:

```bash
python -m jang_tools.jangh.tools.rescale_bundle --help
python -m jang_tools.jangh.tools.rescale_bundle_data --help
```

For wide dense projections (e.g. `12288+` hidden width) that can exceed Metal command-buffer timeouts in single-shot `W @ H`, use `jang_tools.jangh_gptq_chunked.gptq_encode` (row-chunked GPU products + CPU-stream Cholesky damping).

### 3.3 Unified Multi-Family JANGHT / JANGH / JANG Affine (Apple Silicon & NVIDIA CUDA)

The unified `jang_tools.pipeline` engine handles 33+ architecture families (Qwen4 MoE / Flash-Next / Allosaurus, Muse-Glimmer 1.5, Qwen3-Next / 3.5 / 3.6 / 3.8, DeepSeek-V4.1 / V4 / V3, Qwen 27B Dense, Nemotron-H/Omni/Bolt, Gemma 4, Inkling 2, Ling 3 / BailingMoE-v3, MiniMax M3, MiMo V2 / V2.6 Omni, GLM-5 Next, LFM2 / LFM2.5, Hy4 / Hy4.1-Flash, Hy3, ERNIE 5.5 / 4.5, Step 3.5 / 3.7, ZAYA, Laguna, Mistral 3 / 4, Bonsai, OpenPangu v2, Spark-X2.5, Nanbeige, Kolibri 1, K2-Horizon, Dots-3, Ergo, MiniCPM-V 4.7 / MiniCPM 5, Ricursive / Ripple, GPT-OSS, and generic MoE/dense) from real safetensors headers with zero RAM overhead during planning:

```bash
# 1. Inspect resolved architectural contract
jang families --model /path/to/checkpoint

# 2. (Optional) Targeted calibration & GPTQ Hessian capture (up/down/experts/mlp/all)
jang calibrate /path/to/Qwen4-35B-A3B --mode activations --targets up_down \
  --capture-hessians --hessians-out ./hessians --stats-out ./stats.safetensors

# 3. Plan optimal all-component allocation (supports sub-2 bpw, 0.25-bpw v2 rates, MXFP4-INT8, CUDA TP)
jang plan /path/to/Qwen4-35B-A3B --target-bpw 2.3 --out plan.json
jang plan /path/to/DeepSeek-V4.1-Flash --target-bpw 1.5 --v2-fractional --cuda-tp 2 --out plan_dsv.json

# 4. Stream-convert to 16 KiB-aligned JANGHT with optional per-projection & modality/drafter overrides
jang janght /path/to/Qwen4-35B-A3B --plan plan.json -o /path/to/Qwen4-35B-A3B-JANGHT2.3 \
  --gate-up-spec jangt:2.0 --down-spec jangh:3 --vision-mode q6 --dflash-mode q4 --device auto

# 5. Or convert to JANGH (H32 odd-cubic + unit-gain) or JANG Affine (MSE-Clip+LS / Mismatch-GPTQ + Mac INT8 NAX prefill opt)
jang jangh /path/to/Muse-Glimmer-1.5-30B --bits 2 --hessians ./hessians -o /path/to/Muse-1.5-JANGH2
jang affine /path/to/Muse-Glimmer-1.5-30B --target-bpw 4.5 \
  --hessians ./hessians --smoothquant-stats stats.safetensors \
  --dflash-mode q4 -o /path/to/Muse-1.5-JANG4.5

# 6. Verify Apple Silicon Mac INT8 NAX prefill readiness (Stage-1 crest, NAX tile alignment, INT8 vs FP32 parity)
jang audit-int8 /path/to/Muse-1.5-JANG4.5
```

**Apple Silicon Mac INT8 NAX (`INT8 x INT8 -> INT32`) Prefill Optimizations (`--mac-int8`, enabled by default):**
- **Stage-1 row crest-factor cap (`rmax / row_rms <= 16.0`):** Apple Silicon NAX INT8 prefill normalizes each affine weight row by `rmax = max_g max(|b_g|, |b_g + maxQ * s_g|)`. Every SmoothQuant fold (RMSNorm, `up->down`, GQA `v->o`) and `affine_mismatch_gptq` candidate is guarded against single-group weight spikes that would otherwise starve row INT8 precision.
- **Automatic exact folding & calibration-free RMS balancing:** With `--smoothquant-stats`, `--mac-int8` auto-enables crest-guarded `up_proj -> down_proj` (`alpha=0.5`) and GQA `v_proj -> o_proj` (`alpha=0.5`) folding (including exact bias folding) on affine projections while never mutating norms feeding `H32` JANGH or `H128` JANGT rotated projections. Without stats, calibration-free weight-only `up_proj -> down_proj` RMS balancing still shrinks heavy-tailed `down_proj` column spikes with zero forward-output change.
- **Direct INT8 decode across all formats:** `jangtq2` (symmetric odd-cubic + `H32` rotation), `jangt` (`Q=55.0` fixed-scale + `H128` + `jt_cs`), and `mxfp4_i8` (`|12 * 8| <= 96 <= 127`) decode directly into `int8` NAX tiles alongside `32x32`-aligned affine projections.
- **Telemetry & audit:** Every bundle records `jang_config.json["mac_int8"]` (`nax_prefill_ready`, `weight_crest_p50/p95/max`, `nax_tile_aligned_pct`, folding counts), and `jang audit-int8 <bundle>` verifies real shard bytes in O(1) RAM. Pass `--no-mac-int8` to disable.

**Naming & contract keys:**
- Name mixed bundles `<Model>-JANGHT<bpw>` where `bpw = (whole_model_shard_bytes * 8) / bf16_param_count` (SSD PLE/Engram and drafters excluded, 1 decimal place).
- Keep runtime contract keys in `config.json` / `jang_config.json` as `"jangt"` and `"jangtq2"`.

### 3.4 Speculative Decoding & SSD Tables: MTP, DFlash-2, DSpark, PLE, and Engram

- **MTP proposal-head stamping (mandatory for calibrated MTP bundles):**
  Keep `mtp.*` tensors inside the main `model-*.safetensors` shards (keeping `mtp.pre_fc_norm_*` unshifted on zero-centered families). Always measure `lm_head` directly from shard bytes via `jang_tools.mtp_head_guard`:
  ```bash
  python -m jang_tools.stamp_mtp_proposal_head /path/to/bundle --family qwen3_5
  ```
- **DFlash / DFlash2 & DFly2 drafters:**
  Quantize drafters via `jang_tools.dflash.quantize_drafter_q8` or package/pre-quantize `dflash2/` & `dfly2/` cleanly via `--dflash-mode {preserve,q4,q8,strip}` / `--dfly-mode {preserve,q4,q8,strip}` (optionally bundling from `--dflash-path` / `--dfly-path` while keeping Markov `predecessor_codebook` / `successor_codebook` raw BF16).
- **DSpark drafters:**
  Converted automatically into `dspark/dspark.safetensors` using JANGT + MXFP8 trunk via `jang janght` (or `jang_tools.dsv41.convert_dspark_jang`).
- **SSD PLE & Engram:**
  Qwen4 PLE n-gram tables are automatically isolated into dedicated `q4/g32` shards; DeepSeek-V4.1 `engram/` FP8 shards are preserved byte-exact alongside auto-exported `engram/engram_aux.safetensors`.

### 3.5 Image Models (`mflux_image`)

```bash
python -m jang_tools.mflux_image.quantize_qwen_image21 --help
python -m jang_tools.mflux_image.quantize_qwen_image21_turbo --help
python -m jang_tools.mflux_image.quantize_ideogram4 --help
python -m jang_tools.mflux_image.quantize_flux3 --help
```

---

## 4. Post-Conversion Verification Checklist

Before declaring any bundle complete:

1. **Shard & header integrity:** Confirm a single `model.safetensors.index.json`, contiguous 16 KB-aligned `model-*.safetensors`, and zero unexpected `.safetensors` files at root (`jang_tools.format.aligned_safetensors.verify_safetensors_alignment`).
2. **Weight reconstruction spot-check:** Dequantize suspect tensors (especially `lm_head`, attention projections, and representative MoE layers) and compare relative L1 / MSE against the BF16 source (`jang_tools.audit_dequant_vs_source`, `jang_tools.jangh.tools.deq_check`).
3. **Chat template & capabilities sync:** Ensure `chat_template.jinja` and `tokenizer_config.json["chat_template"]` match (`jang_tools.chat_template_sync`) and capabilities validate (`jang_tools.verify_capabilities`).
4. **Mac INT8 NAX prefill audit:** Run `jang audit-int8 /path/to/bundle` to verify Stage-1 affine row crest `p95 <= 16.0`, 32×32 NAX tile alignment, and simulated INT8 NAX vs FP32 matmul parity across `affine`, `jangtq2`, `jangt`, and `mxfp4_i8` projections.
5. **Metadata / leak hygiene:** Run `python -m jang_tools.leakscan_bundle /path/to/bundle` to verify no local paths or stray metadata leaked into JSON sidecars.
6. **Runtime inspection & generation:**
   ```bash
   python examples/runtimes/run_example.py /path/to/bundle --inspect-only
   ```
   Then run end-to-end text / reasoning / tool-calling / multimodal generation in the target mixed-precision runtime.
