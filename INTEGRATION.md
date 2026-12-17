# JANG Integration Guide for MLX & Swift Runtimes

> How to add JANG, JANGTQ, JANGH, JANGT, and JANGHT support to your inference engine.
> Created by Jinho Jang (eric@jangq.ai) — [jangq.ai](https://jangq.ai)

---

## Overview

Every JANG format stores weights in standard page-aligned `safetensors` shards so models load via instant `mmap` and stay quantized in Apple Silicon unified GPU memory.

Because different tensors (and in JANGHT, different MoE projection groups) use different quantization formats and bit widths, an inference engine must **inspect per-tensor metadata and tensor shapes** instead of applying a single uniform `nn.quantize(model, bits=...)` pass.

Complete working reference implementations extracted from [vMLX](https://github.com/jjang-ai/vmlx) live in [`examples/runtimes/`](examples/runtimes/).

---

## 1. Bundle Detection & Dispatch Order

Given a local `bundle_dir`, read `jang_config.json` (if present) and `config.json` and dispatch in this order:

1. **JANGT / JANGHT** — `jang_config.json` contains a `"jangt"` block (and optionally `"jangtq2"` / `"jangh"` for mixed JANGHT bundles).
   - Reference runtime: [`examples/runtimes/jangt/`](examples/runtimes/jangt/) + [`examples/runtimes/jangh/`](examples/runtimes/jangh/) + [`examples/runtimes/janght_adapters/`](examples/runtimes/janght_adapters/).
   - Install `JTMixedSwitchGLU` / `JTSwitchGLU` (and `TQSwitchGLU` for JANGH layers) on routed MoE blocks **before** calling `nn.quantize()` on the remaining affine layers.
2. **JANGH (`tq2_*`)** — `jang_config.json` contains `"jangtq2"` or `"jangh"` (or shard headers contain `*.tq2_packed` / `*.tq2_scales`).
   - Reference runtime: [`examples/runtimes/jangh/`](examples/runtimes/jangh/).
   - Validate checkpoint contract via `contract.py` (CPU-only header check), install routed experts via `install.py` and dense projections via `dense.py`, validate incoming arrays via `payload.py`, then quantize/load remaining affine layers.
3. **JANGTQ (TurboQuant)** — `jang_config.json` sets `"format": "jangtq"` or `"mxtq_bits"` is present in `config.json` / `jang_config.json`.
   - Reference runtime: [`examples/runtimes/loaders/`](examples/runtimes/loaders/) (`load_jangtq.py`, `load_jangtq_vlm.py`, `load_jangtq_kimi_vlm.py`, `load_jangtq_dsv4.py`).
   - **Important:** Preserve dual-form `mxtq_bits` decoding — handle both a flat integer (e.g. `3`) and a per-role dict (e.g. `{"attn": 8, "mlp": 3, "moe": 2}`).
4. **Codebook VQ** — `jang_config.json` declares codebook VQ experts.
   - Reference runtime: [`examples/runtimes/codebook/`](examples/runtimes/codebook/).
5. **JANG v2 Affine (+ Hadamard / 1-bit / Ternary)** — standard `model-*.safetensors` with MLX `weight` / `scales` / `biases` tensors at mixed per-tensor bit widths and group sizes.
   - Reference runtime: [`examples/runtimes/jang_affine/`](examples/runtimes/jang_affine/) (`jang_loader.py`, `jang_hadamard.py`, `jang_affine_storage.py`, `jang_ternary_packed.py`, `quant_shape_inference.py`, `zero_centered_norms.py`).

---

## 2. Python Quick Integration (`jang-tools`)

### Standard JANG v2 / JANGH / JANGT / JANGHT

```python
from pathlib import Path
from jang_tools.loader import load_jang_model, load_jang_vlm_model

def is_jang_bundle(model_path: str | Path) -> bool:
    p = Path(model_path)
    return any((p / name).is_file() for name in ("jang_config.json", "jjqf_config.json", "jang_cfg.json"))

model, tokenizer = load_jang_model("/path/to/model-JANG_4M")
```

### JANGTQ (TurboQuant)

```python
from jang_tools.load_jangtq import load_jangtq_model

model, tokenizer = load_jangtq_model("/path/to/model-JANGTQ")
```

### Reference Full-Featured Loader (`examples/runtimes/jang_affine/jang_loader.py`)

For full support across mixed-precision affine, Hadamard-rotated affine, 1-bit affine storage, 2-bit ternary packed (`PTQ1_0`), JANGH, JANGT, JANGHT, and Codebook VQ, see [`examples/runtimes/jang_affine/jang_loader.py`](examples/runtimes/jang_affine/jang_loader.py).

---

## 3. Critical Loader Invariants

If you are implementing a native loader in Python, Swift, C++, or Rust, follow these invariants:

### 3.1 Derive Per-Tensor Bits From Shard Shapes

Never rely solely on `config.json["quantization"]["bits"]`. Mixed-precision JANG bundles mix 2–8 bit weights in the same model (for example, 8-bit attention + 2-bit MoE experts). Always inspect the actual `weight` and `scales` shapes per module:

```python
# Given weight (..., packed_u32_cols) and scales (..., scales_cols):
in_features = scales_cols * group_size
bits = (packed_u32_cols * 32) // in_features
```

See [`examples/runtimes/jang_affine/quant_shape_inference.py`](examples/runtimes/jang_affine/quant_shape_inference.py).

### 3.2 Respect `bfloat16` Scales & Biases

Large MoE checkpoints (especially 128–512 expert models) overflow `float16` during quantization and dequantization. Preserve the exact `scales` / `biases` dtype stored in the shard (`bfloat16` or `float16`) rather than downcasting to `float16`.

### 3.3 Check Zero-Centered RMSNorm Weights

Some model families (e.g., Qwen3.5 / Gemma-4 variants) store RMSNorm weights either centered around `0` (requiring `+1.0`) or already shifted around `1.0`. Use [`examples/runtimes/jang_affine/zero_centered_norms.py`](examples/runtimes/jang_affine/zero_centered_norms.py) to detect the checkpoint's actual norm convention rather than guessing by repo name.

### 3.4 Keep `model-*.safetensors` Root Discovery Strict

Do not blindly glob `*.safetensors` at the bundle root if sidecars exist; read `model.safetensors.index.json` (or only `model-*.safetensors`) and load any speculative draft sidecar strictly via the explicit path in `vmlx_mtp_proposal_head.json` / `jang_config.json`.

### 3.5 Speculative Decoding (MTP / DFlash / DSpark)

See [`examples/runtimes/speculative/speculative.py`](examples/runtimes/speculative/speculative.py) for reference acceptance/verification loops covering native MTP, DFlash / DFlash2 drafters, and DSpark drafters.

---

## 4. Swift & Native macOS Integration

- **Swift + Metal Runtime:** See [`jang-runtime/`](jang-runtime/) for the Swift Package (`JANGCore`, `JANGCoreMetal`, `JANG`, `JANGCLI`) with Metal kernels for JANG v2 affine and JANGTQ decode.
- **Porting Checklist & Examples:** See [`docs/adoption/PORTING.md`](docs/adoption/PORTING.md) and [`docs/adoption/EXAMPLES/`](docs/adoption/EXAMPLES/) for Python, Swift, server, and web integration snippets.
- **Memory-Constrained MoE Serving:** See [`docs/JANGPRESS.md`](docs/JANGPRESS.md) for cold-tier routed-expert `mmap` + `madvise(MADV_DONTNEED)` policy.
