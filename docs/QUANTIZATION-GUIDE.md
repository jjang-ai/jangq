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
| General dense, MoE, VLM, Omni (3–8 bit) | **JANG v2 Affine** | `jang calibrate`, `jang convert`, `jang_tools.convert` |
| Ultra-low-bit dense / edge (1.5–2.5 bit) | **Hadamard Affine** or **Ternary Packed (`PTQ1_0`)** | `jang_tools.convert_bonsai2_jang_affine`, `jang_tools.ternary_packed` |
| TurboQuant MoE / MLA / VLM | **JANGTQ** | `jang_tools.turboquant`, `jang_tools.convert_*_jangtq` |
| Sub-4-bit MoE or dense (2–4 bit codebook) | **JANGH (`tq2_*`)** | `jang_tools.jangh`, `jang_tools.jangh_gptq_chunked` |
| 2–3 bit routed MoE experts (trellis) | **JANGT** | `jang_tools.jangt` |
| Frontier MoE under a tight RAM budget (2.2–3.0 bpw) | **JANGHT** (mixed JANGT + JANGH + optional MXFP8/NVFP4) | `jang_tools.jangt.allocate`, `jang_tools.pipelines.*` |
| Speculative drafters (MTP / DFlash / DSpark) | **MTP stamp / DFlash Q8 / DSpark** | `jang_tools.mtp_head_guard`, `jang_tools.dflash`, `jang_tools.pipelines.dflash2_drafter`, `jang_tools.dsv41.convert_dspark_jang` |
| Diffusion / DiT image models | **mflux Image Quantization** | `jang_tools.mflux_image` |

---

## 3. End-to-End Workflows

### 3.1 JANG v2 Mixed-Precision Affine (Standard Pipeline)

```bash
export MLX_ENABLE_TF32=0

# 1. Inspect source architecture and recommended profiles
jang recommend /path/to/source-model

# 2. (Optional, recommended for <= 4-bit) Capture activation / imatrix statistics
jang calibrate /path/to/source-model --output calib.safetensors

# 3. Convert with mixed-precision profile (e.g. JANG_2L, JANG_3M, JANG_4M, JANG_6M, JANG_8M)
jang convert /path/to/source-model \
  --profile JANG_4M \
  --imatrix calib.safetensors \
  --output /path/to/output-JANG_4M

# 4. Inspect resulting bundle metadata and per-tensor bit allocation
jang info /path/to/output-JANG_4M
```

For model families with AWQ norm folding + Hessian GPTQ (such as Nanbeige, Spark-X2.5, MiniCPM5, K2-Horizon, Kolibri-1, Gemma-4, MiMo-V2.6, Qwen4):

```bash
# Example: Spark-X2.5 / MiniCPM5 / Nanbeige calibrated pipeline
python -m jang_tools.nanbeige.calibrate --model /path/to/src --corpus /path/to/corpus.jsonl --out ./calib
python -m jang_tools.nanbeige.convert --model /path/to/src --calib ./calib --profile JANG_6M --out /path/to/out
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

### 3.3 JANGT (Trellis) & JANGHT (Mixed Trellis + Hadamard)

JANGHT assigns each MoE layer's `gate_up` and `down` projection groups independently to the optimal format (`jt2` / `jt3` Viterbi trellis vs `jh2` / `jh3` / `jh4` Hadamard codebook, plus optional `mxfp8` / `nvfp4`) under a strict byte budget:

```bash
export MLX_ENABLE_TF32=0

# 1. Measure per-layer JANGT and JANGH curves on the same captured Hessians
python -m jang_tools.jangt.curves_jt --help

# 2. Solve convex byte-budget allocation (produces per-layer gate_up / down format map)
python -m jang_tools.jangt.allocate \
  --curves ./work/curves.json \
  --curves-jt ./work/curves_jt.json \
  --sens ./work/sens.json \
  --jangh-plan ./work/jangh_plan.json \
  --target-gib 93.0

# 3. Encode routed experts with Viterbi trellis / JANGH GPTQ and assemble aligned bundle
python -m jang_tools.jangt.moe_encode --help
```

**Naming & contract keys:**
- Name mixed bundles `<Model>-JANGHT<bpw>` where `bpw = (whole_model_shard_bytes * 8) / bf16_param_count` (drafter excluded, 1 decimal place).
- Keep runtime contract keys in `jang_config.json` as `"jangt"` and `"jangtq2"`.

See [`jang-tools/jang_tools/pipelines/README.md`](../jang-tools/jang_tools/pipelines/README.md) for family-specific JANGHT pipelines (`dsv41_janght`, `mimo_v26_janght`, `minimax_m31_janght`, `qwen38_janght`, `inkling2_janght`, `ernie55_janght`, `nemotron35_bolt_janght`, `kimi_k31_jangt`, etc.).

### 3.4 Speculative Decoding: MTP, DFlash / DFlash2, and DSpark

- **MTP proposal-head stamping (mandatory for calibrated MTP bundles):**
  Keep `mtp.*` tensors inside the main `model-*.safetensors` shards. Always measure `lm_head` directly from shard bytes via `jang_tools.mtp_head_guard`:
  ```bash
  python -m jang_tools.stamp_mtp_proposal_head /path/to/bundle --family qwen3_5
  ```
- **DFlash / DFlash2 drafters:**
  Quantize drafters to 8-bit via `jang_tools.dflash.quantize_drafter_q8` or package verified DFlash2 drafters via `jang_tools.pipelines.dflash2_drafter`.
- **DSpark drafters:**
  Convert companion DSpark drafters via `jang_tools.dsv41.convert_dspark_jang` or `jang_tools.pipelines.dsv41_janght.dsv41t.dspark_t`.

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
4. **Metadata / leak hygiene:** Run `python -m jang_tools.leakscan_bundle /path/to/bundle` to verify no local paths or stray metadata leaked into JSON sidecars.
5. **Runtime inspection & generation:**
   ```bash
   python examples/runtimes/run_example.py /path/to/bundle --inspect-only
   ```
   Then run end-to-end text / reasoning / tool-calling / multimodal generation in the target mixed-precision runtime.
