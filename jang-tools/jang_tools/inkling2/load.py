"""Inkling2 loading helpers: MXFP8 expert dequant + bundle loader.

MXFP8 source layout (thinkingmachines/Inkling-2-Small-MXFP8): routed experts are
``F8_E4M3`` codes with a ``U8`` ue8m0 scale per 32-element block along the
INPUT (last) axis:
    w13_weight [384, 4608, 4608] + w13_weight_scale [384, 4608, 144]
    w2_weight  [384, 4608, 2304] + w2_weight_scale  [384, 4608, 72]
value = e4m3(code) * 2**(scale - 127). ``mx.load`` returns both as uint8.

Usage:
    from jang_tools.inkling2.load import load_inkling2
    model, tok = load_inkling2("/path/to/models/.../Inkling-2-Small-JANG_4M")
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from jang_tools.loader import _bundle_weight_files

MXFP8_BLOCK = 32


def dequantize_mxfp8(codes: mx.array, scales: mx.array, dtype: mx.Dtype = mx.bfloat16,
                     stream: Any = mx.cpu, scale255: str = "nan") -> mx.array:
    """Dequantize MXFP8 (e4m3 codes, ue8m0 block-32 scales on the last axis).

    Uses the native ``mx.dequantize(mode="mxfp8")`` and then patches the two
    encodings where it is not the OCP / torch semantics (measured, MLX 0.31.2):
      * e4m3 code 0x7F / 0xFF is NaN in e4m3fn; MLX decodes it as +-480.
      * e8m0 byte 255 is NaN in float8_e8m0fnu; MLX gives inf/NaN by code.
    Result is bit-identical to transformers' ``Fp8Dequantize._dequantize_one``
    on the path its ue8m0 quantizer takes (uint8 viewed as float8_e8m0fnu) for
    all 256x256 code/byte pairs, fp32 and bf16. (That function's raw-uint8
    branch computes 2**(b-127) instead, i.e. inf for byte 255.)
    It runs on the CPU stream by default because the GPU path flushes fp32
    subnormals to zero: subnormal results, and the e8m0 code-0 scale itself
    (2**-127), which zeroes that whole 32-block even where the product would be
    a normal float. With
    ``stream=mx.cpu`` every finite result is bit-identical to the numpy
    reference (``tests/test_inkling2_runtime.py``). Pass ``stream=mx.gpu`` for
    speed if those tiny values do not matter to you.

    ``scale255="inf"`` reproduces Inkling2 Mini's ``Inkling2LoopDequantizeExperts``
    (PR #51050), which computes ``2**(byte - 127)`` on the raw byte, so byte 255 is
    inf (and 0 * inf = NaN) instead of NaN. No real checkpoint holds byte 255.
    """
    if codes.dtype != mx.uint8 or scales.dtype != mx.uint8:
        raise TypeError(f"expected uint8 codes/scales, got {codes.dtype}/{scales.dtype}")
    if codes.shape[-1] != scales.shape[-1] * MXFP8_BLOCK or codes.shape[:-1] != scales.shape[:-1]:
        raise ValueError(f"MXFP8 shape mismatch: codes {codes.shape} scales {scales.shape}")
    with mx.stream(stream):
        packed = mx.contiguous(codes).view(mx.uint32)
        out = mx.dequantize(packed, scales, group_size=MXFP8_BLOCK, bits=8,
                            mode="mxfp8", dtype=mx.float32)
        nan_code = (codes & 0x7F) == 0x7F
        bad = nan_code
        if scale255 == "nan":
            bad = bad | mx.repeat(scales == 255, MXFP8_BLOCK, axis=-1)
        out = mx.where(bad, mx.array(float("nan"), mx.float32), out)
        return out.astype(dtype)


NVFP4_BLOCK = 16
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
MLX_NVFP4_DENOMINATOR = 6.0 * 448.0       # MLX's fixed global-scale divisor (measured)


def _e4m3_to_f32(b: mx.array) -> mx.array:
    """e4m3fn bytes -> fp32 (0x7F/0xFF -> NaN; mx.from_fp8 alone gives +-480)."""
    v = mx.from_fp8(b, dtype=mx.float32)
    return mx.where((b & 0x7F) == 0x7F, mx.array(float("nan"), mx.float32), v)


def dequantize_nvfp4(codes: mx.array, scales: mx.array, amax: mx.array, denominator: mx.array,
                     dtype: mx.Dtype = mx.bfloat16, stream: Any = mx.cpu) -> mx.array:
    """Dequantize Inkling2 Mini's ModelOpt NVFP4 experts, bit-identical to PR #51050's
    ``Inkling2LoopDequantizeExperts``:

        value = (e2m1(nibble) * e4m3(scale16)) * (amax[e] / denominator)      (fp32)

    ``codes`` uint8 [E, R, C/2], two e2m1 codes per byte, EVEN element in the LOW
    nibble; ``scales`` uint8 (e4m3fn) [E, R, C/16]; ``amax`` f32 [E];
    ``denominator`` f32 [1] (2688 = 6*448 in the real checkpoint). The product
    ``e2m1 * e4m3`` is exact in fp32; the only rounding is the per-expert factor
    (one fp32 division) and its product, done in the same order as the PR.
    """
    if codes.dtype != mx.uint8 or scales.dtype != mx.uint8:
        raise TypeError(f"expected uint8 codes/scales, got {codes.dtype}/{scales.dtype}")
    C = codes.shape[-1] * 2
    if scales.shape[-1] * NVFP4_BLOCK != C or codes.shape[:-1] != scales.shape[:-1]:
        raise ValueError(f"NVFP4 shape mismatch: codes {codes.shape} scales {scales.shape}")
    with mx.stream(stream):
        lut = mx.array(E2M1_VALUES, dtype=mx.float32)
        c = codes.astype(mx.uint32)
        vals = mx.stack([lut[c & 0xF], lut[c >> 4]], axis=-1).reshape(*scales.shape, NVFP4_BLOCK)
        v = vals * _e4m3_to_f32(scales)[..., None]
        f = amax.astype(mx.float32) / denominator.astype(mx.float32)
        v = v * f.reshape(f.shape + (1,) * (v.ndim - f.ndim))
        return v.reshape(*codes.shape[:-1], C).astype(dtype)


def nvfp4_native(codes: mx.array, scales: mx.array, amax: mx.array, denominator: mx.array):
    """Same weights in MLX's native ``mode="nvfp4"`` layout: (packed uint32, e4m3 scales,
    per-expert ``global_scale``). Measured on MLX 0.32.4: native dequant is
    ``e2m1 * (e4m3 * (global_scale / 2688))``, so with ``global_scale = amax`` the
    effective weight equals the PR's ``(e2m1 * e4m3) * (amax / 2688)`` up to the
    rounding order: within 1 fp32 ulp, on ~4% of elements not bit-identical.
    ``gather_qmm(..., global_scale=[E])`` exists from MLX 0.32 (0.31.2 has no
    gather_qmm global_scale and no Metal dequantize global_scale)."""
    den = float(mx.array(denominator).reshape(-1)[0].item())
    gs = amax.astype(mx.float32)
    if den != MLX_NVFP4_DENOMINATOR:
        gs = gs * (MLX_NVFP4_DENOMINATOR / den)       # not exact; den is 2688 in the real checkpoint
    return mx.contiguous(codes).view(mx.uint32), scales, gs


# Parameters the reference keeps in fp32 (`_keep_in_fp32_modules_strict`), by
# module-tree suffix. Checkpoint stores some of them BF16 and the reference
# upcasts them on load.
FP32_PARAM_SUFFIXES = (
    "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias",
    "post_attention_convolution.weight",
    "post_mlp_convolution.weight",
    "attention_input.query",
    "mlp_input.query",
    "final_input.query",
    "message_input.query",                 # Inkling2 Mini
    "forget_gate_proj.weight",
    "message_gate_proj.weight",
    ".global_scale",                       # native NVFP4 experts
)


def _is_fp32_param(name: str, model) -> bool:
    if name.endswith(FP32_PARAM_SUFFIXES):
        return True
    # sliding-layer k/v conv1d (`k_sconv.conv1d` in the reference); the
    # full-layer dynamic conv's static_weight/weight_proj are NOT in that list.
    return name.endswith(("k_sconv.weight", "v_sconv.weight"))


def _decode_jangh(bundle: Path, weights: dict, expert_dtype, verbose: bool) -> int:
    """JANGH (``mode: jangtq2``) routed projections -> dense ``<module>.weight`` (evaluation path, see jangh.py).
    Bits / rotation from the bundle's per-module quantization entries; the input width from the packed shape."""
    from . import jangh as JH
    cfg = json.loads((bundle / "config.json").read_text())
    q = cfg.get("quantization", {}) or {}
    default_rot = (cfg.get("jangtq") or {}).get("rotation", "none")
    n = 0
    for k in [k for k in weights if k.endswith(".tq2_packed")]:
        mod = k[: -len(".tq2_packed")]
        spec = q.get(mod)
        if not isinstance(spec, dict) or spec.get("mode") != "jangtq2":
            raise RuntimeError(f"{mod}: tq2 tensors without a 'jangtq2' quantization entry")
        bits = int(spec["bits"]); rot = spec.get("rotation", default_rot)
        packed, scales = weights.pop(k), weights.pop(mod + ".tq2_scales")
        K = packed.shape[-1] * 32 // bits
        with mx.stream(mx.cpu):
            w = JH.decode(packed, scales, bits, K, rot, dtype=expert_dtype)
            mx.eval(w)
        weights[mod + ".weight"] = w
        n += 1
    if n and verbose:
        print(f"  JANGH: decoded {n} routed projections to dense {expert_dtype}")
    return n


def _load_quant_map(bundle: Path, model) -> dict[str, dict]:
    """Per-module {bits, group_size} keyed by MODEL-tree path (affine only)."""
    from .model import map_key

    cfg = json.loads((bundle / "config.json").read_text())
    q = cfg.get("quantization", {}) or {}
    out: dict[str, dict] = {}
    for base, v in q.items():
        if not isinstance(v, dict) or "bits" not in v:
            continue
        if base.startswith("model.mtp") or ".mtp." in base:
            continue
        if v.get("mode") == "jangtq2":
            continue                    # JANGH experts: decoded to dense weights after sanitize (see _decode_jangh)
        spec = {"bits": int(v["bits"]), "group_size": int(v.get("group_size", 64))}
        if "mode" in v:
            spec["mode"] = v["mode"]
        for leaf, tgts in (("w13_weight", ("gate_proj", "up_proj")), ("gate_up_proj", ("gate_proj", "up_proj")),
                           ("w2_weight", ("down_proj",)), ("gate_proj", ("gate_proj",)),
                           ("up_proj", ("up_proj",)), ("down_proj", ("down_proj",))):
            if base.endswith("mlp.experts." + leaf):
                b = map_key(base[: -len("experts." + leaf)])
                for t in tgts:
                    out[b + "switch_mlp." + t] = spec
                break
        else:
            out[map_key(base)] = spec
    return out


def load_inkling2(bundle: str | Path, verbose: bool = True, dtype: mx.Dtype = mx.bfloat16,
                  load_vision: bool = True, expert_dtype: mx.Dtype = mx.bfloat16,
                  load_drafter: bool = True, native_experts: bool = False):
    """Build the model, apply per-module affine quantization, load weights.

    Works on a JANG bundle (native tensor names + ``quantization`` map) and on
    the raw MXFP8 source (experts dequantized to bf16 by ``sanitize``).
    """
    from .model import Model, ModelArgs, is_drafter_key

    bundle = Path(bundle).expanduser()
    t0 = time.time()
    cfg = json.loads((bundle / "config.json").read_text())
    if not load_vision:
        cfg = {k: v for k, v in cfg.items() if k != "vision_config"}
    args = ModelArgs.from_dict(cfg)
    args.native_experts = native_experts
    model = Model(args)
    model.expert_dtype = expert_dtype          # dtype MXFP8/NVFP4 source experts dequantize to

    qmap = _load_quant_map(bundle, model)
    matched: list[str] = []
    if qmap:
        def class_predicate(path: str, module) -> Any:
            spec = qmap.get(path)
            if spec is None or not hasattr(module, "to_quantized"):
                return False
            matched.append(path)
            return spec

        nn.quantize(model, group_size=64, bits=8, class_predicate=class_predicate)
        if verbose:
            print(f"  nn.quantize matched {len(matched)}/{len(qmap)} modules")
        if not matched:
            raise RuntimeError("quantization map matched NOTHING: its keys do not line up "
                               "with the module tree (would build dense modules over packed weights)")
        missed = sorted(set(qmap) - set(matched))
        if missed and verbose:
            print(f"  WARNING: {len(missed)} quant-map modules unmatched, e.g. {missed[:3]}")

    # Sanitize per shard (each MXFP8 weight/scale pair lives in one shard).
    weights: dict[str, mx.array] = {}
    shards = _bundle_weight_files(bundle, pattern="*.safetensors")
    # Native Mini drafter weights may ship separately from the model index.
    mtp = bundle / "mtp.safetensors"
    if load_drafter and mtp.is_file() and mtp not in shards:
        shards.append(mtp)
    import re as _re
    for i, shard in enumerate(shards):
        raw = mx.load(str(shard))
        if not load_drafter:
            raw = {k: v for k, v in raw.items() if not is_drafter_key(k)}
        # Sanitize one decoder layer at a time so dequantized experts (and their
        # temporaries) never exist for the whole shard at once.
        groups: dict = {}
        for k, v in raw.items():
            m = _re.search(r"(?:^|\.)layers\.(\d+)\.", k)
            groups.setdefault(("mtp" if is_drafter_key(k) else "L", int(m.group(1))) if m else ("_", -1), {})[k] = v
        for gk in sorted(groups):
            # On the CPU stream end to end: the MXFP8/NVFP4 dequant runs there (exactness),
            # and a GPU command buffer waiting on a long CPU-stream dequant hits the Metal
            # watchdog ("GPU Timeout Error"), seen on a 2.7 GB NVFP4 expert tensor.
            with mx.stream(mx.cpu):
                part = model.sanitize(groups[gk])
                mx.eval(list(part.values()))
            weights.update(part)
            del part
        del raw, groups
        if verbose and (i + 1) % 8 == 0:
            print(f"    shard {i + 1}/{len(shards)}")

    _decode_jangh(bundle, weights, expert_dtype, verbose)

    # Native drafter tensors (Inkling2 Mini): no runtime, kept under their native names.
    for k in [k for k in weights if k.startswith("mtp_drafter.")]:
        v = weights.pop(k)
        if hasattr(model, "mtp_drafter"):
            model.mtp_drafter[k[len("mtp_drafter."):]] = v
    expected = {k for k in dict(tree_flatten(model.parameters())) if not k.startswith("mtp_drafter.")}
    got = set(weights)
    missing, extra = sorted(expected - got), sorted(got - expected)
    if verbose:
        print(f"  after sanitize: {len(got)} tensors | missing {len(missing)} | extra {len(extra)}")
    if missing:
        raise RuntimeError(f"missing {len(missing)} parameters, e.g. {missing[:5]}")
    if extra:
        raise RuntimeError(f"{len(extra)} unbound tensors (rename gap), e.g. {extra[:5]}")

    model.update(tree_unflatten(list(weights.items())))
    del weights
    if dtype is not None:
        keep = [(n, v) for n, v in tree_flatten(model.parameters())
                if (n.endswith((".scales", ".biases")) and v.dtype in (mx.float16, mx.float32))]
        model.set_dtype(dtype)
        fp32 = [(n, v.astype(mx.float32)) for n, v in tree_flatten(model.parameters())
                if _is_fp32_param(n, model) and mx.issubdtype(v.dtype, mx.floating)]
        model.update(tree_unflatten(keep + fp32))
    mx.eval(model.parameters())
    model.eval()
    if verbose:
        print(f"  loaded in {time.time() - t0:.1f}s")

    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(bundle))
    except Exception as exc:  # tokenizer is optional for a logits probe
        if verbose:
            print(f"  tokenizer unavailable ({type(exc).__name__}); id-level probes only")
    return model, tok


def greedy(model, prompt_ids: list[int], n: int = 32, cache: Optional[Any] = None,
           prefill_chunk: Optional[int] = None) -> list[int]:
    """Greedy decode with optional chunked prefill."""
    cache = cache if cache is not None else model.make_cache()
    ids = list(prompt_ids)
    step = prefill_chunk or len(ids)
    for lo in range(0, len(ids), step):
        logits = model(mx.array([ids[lo:lo + step]]), cache)
    mx.eval(logits)
    out = [int(mx.argmax(logits[0, -1]).item())]
    for _ in range(n - 1):
        logits = model(mx.array([[out[-1]]]), cache)
        out.append(int(mx.argmax(logits[0, -1]).item()))
    return out
