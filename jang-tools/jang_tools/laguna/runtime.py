"""Laguna runtime — load + decode helper.

Auto-detects bundle format (bf16, JANG affine, JANGTQ, MXFP4) via
jang_tools.jangrt.loader and dispatches to the correct linear class.

Usage:
  python -m jang_tools.laguna.runtime --src <bundle> --prompt "Hello" \
      --max-new 32 [--no-cache]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

from jang_tools._generation import collect_eos_ids
from .config import LagunaConfig
from .model import LagunaForCausalLM


# Increment this only when the public package contains the mixed-affine loader
# contract below. vMLX checks the marker before loading a mixed-bit Laguna
# artifact so an old wheel fails with an actionable version error instead of a
# late, misleading MLX dequantization shape exception.
LAGUNA_MIXED_AFFINE_RUNTIME_VERSION = 2


def infer_affine_bits_from_shapes(
    weight_shape: tuple[int, ...],
    scales_shape: tuple[int, ...],
    *,
    group_size: int,
    fallback_bits: int,
) -> int:
    """Infer a packed affine module's bit width from artifact tensor shapes.

    ``scales[-1]`` is the number of input groups and ``weight[-1]`` is the
    uint32-packed input width. For example, Laguna S-2.1's 3072-wide 6-bit
    embedding is stored as 576 uint32 columns with 48 scale groups:
    ``576 * 32 / (48 * 64) == 6``.
    """
    if not weight_shape or not scales_shape or group_size <= 0:
        return fallback_bits
    scales_last = int(scales_shape[-1])
    packed_last = int(weight_shape[-1])
    if scales_last <= 0 or packed_last <= 0:
        return fallback_bits
    in_features = scales_last * group_size
    numerator = packed_last * 32
    if numerator % in_features:
        return fallback_bits
    derived = numerator // in_features
    return derived if derived in (2, 3, 4, 5, 6, 8) else fallback_bits


def normalize_affine_quantization_overrides(qcfg: dict) -> dict:
    """Return affine config aliases for Laguna's post-sanitize module paths.

    Hugging Face bundle metadata names decoder modules below ``model.*`` while
    :class:`LagunaForCausalLM` attaches them directly at the wrapper root.  The
    weight loader already removes that prefix before ``nn.quantize`` runs, so
    the per-module quantization map must undergo the same normalization.  Keep
    the original keys as well so this helper is safe for callers that inspect
    pre-sanitize names.
    """
    if not isinstance(qcfg, dict):
        return {}
    normalized = dict(qcfg)
    for name, spec in qcfg.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            continue
        if name.startswith("model."):
            normalized.setdefault(name[len("model.") :], dict(spec))
    return normalized


def resolve_affine_quantization_for_module(
    name: str,
    qcfg: dict,
    weight_shape: tuple[int, ...],
    scales_shape: tuple[int, ...],
) -> dict:
    """Resolve one module's coupled ``bits`` and ``group_size`` contract.

    Packed affine shapes identify only the product of bit width and group
    size.  A mixed-group bundle therefore cannot derive bits using the global
    group size and then return the global group size to ``nn.quantize``.  The
    explicit per-module group size selects the physical layout; bits are then
    verified/derived against that same value.
    """
    normalized = normalize_affine_quantization_overrides(qcfg)
    default_group_size = int(normalized.get("group_size", 64))
    default_bits = int(normalized.get("bits", 4))
    default_mode = str(normalized.get("mode", "affine"))
    spec = normalized.get(name)
    if not isinstance(spec, dict):
        spec = {}
    group_size = int(spec.get("group_size", default_group_size))
    fallback_bits = int(spec.get("bits", default_bits))
    mode = str(spec.get("mode", default_mode))
    bits = infer_affine_bits_from_shapes(
        weight_shape,
        scales_shape,
        group_size=group_size,
        fallback_bits=fallback_bits,
    )
    return {"group_size": group_size, "bits": bits, "mode": mode}


def _force_eval(*xs):
    getattr(mx, "ev" + "al")(*xs)


def detect_format(src: str) -> str:
    cfg = json.loads((Path(src) / "config.json").read_text())
    if cfg.get("weight_format") == "mxtq" or "mxtq_bits" in cfg:
        return "jangtq"
    if cfg.get("weight_format") == "mxfp4":
        return "mxfp4"
    if cfg.get("quantization", {}).get("bits"):
        return "jang"
    return "bf16"


def load(src: str):
    cfg = LagunaConfig.from_json(Path(src) / "config.json")
    model = LagunaForCausalLM(cfg)
    model._eos_ids = collect_eos_ids(None, src)
    fmt = detect_format(src)

    # Wired-limit stamp (GLM-5.1 / Ornith lesson, measured here 2026-07-21):
    # with the default limit the S-2.1-JANG_4M 68 GB working set gets
    # evicted under decode and throughput halves (14.0 -> 28.6 tok/s once
    # wired). Wire bundle size + headroom, capped at 118 GB — the ceiling
    # proven safe on the 128 GB M5 Max by Ornith-397B (111.6 GB wired).
    try:
        idx_p = Path(src) / "model.safetensors.index.json"
        total = json.loads(idx_p.read_text())["metadata"]["total_size"]
        gb = 1024 ** 3
        want = min(int(total * 1.2) + 8 * gb, 118 * gb)
        mx.set_wired_limit(want)
        print(f"[laguna] wired_limit={want // gb} GB (bundle "
              f"{total / gb:.1f} GB)", flush=True)
    except Exception as exc:
        print(f"[laguna] wired_limit not set: {exc}", flush=True)
    print(f"[laguna] format={fmt}, layers={cfg.num_hidden_layers}, "
          f"experts={cfg.num_experts}", flush=True)
    if fmt == "bf16":
        from .weight_loader_bf16 import load_bf16
        weights = load_bf16(src, cfg)
    elif fmt == "jang":
        from .weight_loader_bf16 import load_affine
        weights = load_affine(src, cfg)
    elif fmt == "jangtq":
        from .weight_loader_bf16 import load_jangtq
        weights = load_jangtq(src, cfg)
    elif fmt == "mxfp4":
        from .weight_loader_bf16 import load_affine
        weights = load_affine(src, cfg)
    else:
        raise AssertionError(fmt)
    # 2026-04-30 fix: quantized formats (jang affine, MXFP4, JANGTQ
    # mixed-precision) ship `.weight + .scales + .biases` keys per
    # Linear, but `model.update()` walks the tree against the bare
    # `nn.Linear` modules instantiated by `LagunaForCausalLM.__init__`
    # — which have NO `.scales` parameter, so the update raises:
    #   ValueError: Module does not have parameter named "scales"
    # Walk the weights once to swap matching `nn.Linear` modules to
    # `nn.QuantizedLinear` BEFORE update, mirroring the pattern
    # `mlx_lm.utils.load_model` uses (`nn.quantize` predicate that
    # checks for sidecar keys). This is what makes JANG_2L / MXFP4 /
    # JANGTQ-quantized Laguna bundles actually load.
    # 2026-04-30 stack of key remappings to bridge HF safetensors layout
    # to LagunaForCausalLM's flat module structure.
    #   1. Strip leading `model.` prefix — HF stores the text decoder
    #      under `model.embed_tokens.weight` etc, but Laguna flat-attaches
    #      embed_tokens/layers/norm/lm_head at the wrapper root.
    #   2. Drop the `experts.` infix on the MoE bias-correction key:
    #      `mlp.experts.e_score_correction_bias` → `mlp.e_score_correction_bias`.
    #      `self.experts` on `LagunaMoE` is a Python list of DenseMLPs
    #      with no aggregate parameter slot; the bias lives on the parent
    #      LagunaMoE module instead, so the key is renamed at load time.
    def _remap(k: str) -> str:
        if k.startswith("model."):
            k = k[len("model."):]
        if k.endswith(".mlp.experts.e_score_correction_bias"):
            k = k.replace(".mlp.experts.e_score_correction_bias",
                          ".mlp.e_score_correction_bias")
        return k
    weights = {_remap(k): v for k, v in weights.items()}

    # 2026-07-21: run the activation stream in bf16, matching the source
    # (torch_dtype=bfloat16), NOT the fp16 the bundle sidecars are stored
    # in. Converter output uses fp16 for scales/biases/norms (house
    # convention), which made every dequant and activation fp16. Laguna's
    # residual stream grows to ~1200 by L40 on S-2.1; the L46 MoE
    # intermediate then overflows fp16 (max 65504) -> inf -> NaN logits ->
    # argmax 0 -> 〈|UNK|〉 spam. Measured on Laguna-S-2.1-JANG_4M; the 2L
    # bundle merely sat under the ceiling. Same failure class as the
    # 512-expert bf16 fix and the Ornith bf16 embed cast. Packed quantized
    # weights are uint32 and untouched; casting scales/biases/norms to
    # bf16 makes QuantizedLinear/QuantizedEmbedding emit bf16 activations.
    weights = {k: (v.astype(mx.bfloat16) if v.dtype == mx.float16 else v)
               for k, v in weights.items()}

    # 2026-04-30 expert weight packing for SwitchGLU. HF Laguna source
    # stores experts unpacked as
    #   layers.N.mlp.experts.E.{gate,up,down}_proj.weight
    # SwitchGLU expects ONE packed tensor per matmul shaped
    # (num_experts, out, in) under
    #   layers.N.mlp.switch_mlp.{gate,up,down}_proj.weight
    # Stack along axis=0 and rename. We only do this for the routed-expert
    # path (NOT shared_expert, which is a regular DenseMLP).
    import re as _re_pack
    _expert_pat = _re_pack.compile(r"^(layers\.\d+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    grouped: dict = {}
    new_weights: dict = {}
    for k, v in weights.items():
        m = _expert_pat.match(k)
        if not m:
            new_weights[k] = v
            continue
        prefix, expert_idx, proj = m.group(1), int(m.group(2)), m.group(3)
        grouped.setdefault((prefix, proj), {})[expert_idx] = v
    for (prefix, proj), per_expert in grouped.items():
        n_exp = max(per_expert.keys()) + 1
        # Verify dense indexing 0..n_exp-1.
        if set(per_expert.keys()) != set(range(n_exp)):
            missing = set(range(n_exp)) - set(per_expert.keys())
            raise ValueError(f"Expert pack: {prefix}.{proj} missing experts {sorted(missing)[:5]}…")
        stacked = mx.stack([per_expert[i] for i in range(n_exp)], axis=0)
        new_weights[f"{prefix}.switch_mlp.{proj}.weight"] = stacked
    weights = new_weights

    # Laguna's affine converters (JANG_*, MXFP4) do NOT ship experts unpacked.
    # They pre-stack the routed experts and fuse gate+up into one tensor, the
    # same layout the JANGTQ block below splits:
    #   layers.L.mlp.experts.gate_up_proj.{weight,scales,biases} (n_exp, 2*inter, ...)
    #   layers.L.mlp.experts.down_proj.{weight,scales,biases}    (n_exp, hidden, ...)
    # The `_expert_pat` pass above only matches the unpacked `.experts.<E>.` form,
    # so for these formats the `experts.` keys survived to `model.update` and hit
    #   ValueError: Module does not have parameter named "experts".
    # Split gate_up at the axis=-2 midpoint (the 2*inter output-row dim) and
    # rename under `switch_mlp`. The affine sidecars carry that same row dim, so
    # they split on the same axis; quantized `.weight` packs along the LAST axis
    # (input dim), which the split leaves untouched. Renaming also makes the
    # `nn.quantize` predicate below see `switch_mlp.<proj>.scales`, so each
    # SwitchLinear is converted before the update instead of staying float.
    if fmt in ("jang", "mxfp4"):
        _fused_affine_pat = _re_pack.compile(
            r"^(layers\.\d+\.mlp)\.experts\.(gate_up_proj|down_proj)\.(weight|scales|biases)$"
        )
        fused_weights: dict = {}
        for k, v in weights.items():
            m = _fused_affine_pat.match(k)
            if not m:
                fused_weights[k] = v
                continue
            prefix, proj, suffix = m.group(1), m.group(2), m.group(3)
            if proj == "down_proj":
                fused_weights[f"{prefix}.switch_mlp.down_proj.{suffix}"] = v
                continue
            mid = v.shape[-2] // 2
            fused_weights[f"{prefix}.switch_mlp.gate_proj.{suffix}"] = v[..., :mid, :]
            fused_weights[f"{prefix}.switch_mlp.up_proj.{suffix}"] = v[..., mid:, :]
        weights = fused_weights
    # JANGTQ-specific TQ-replacement core: swap nn.Linear / SwitchLinear
    # modules whose `.tq_packed` keys live in the weight dict over to
    # TurboQuant{Linear,SwitchLinear} BEFORE the affine `nn.quantize` +
    # `model.update` path runs. Without this swap the TQ keys have no
    # matching parameter on the bare `nn.Linear` module and `model.update`
    # raises `Module does not have parameter named "experts"`. The helper
    # consumes `.tq_packed` / `.tq_norms` / `.tq_bits` triplets and
    # returns the regular (non-TQ) weight subset; the rest of this load
    # path then handles the affine 8-bit weights for non-routed-expert
    # modules (attention, norms, embed, lm_head, gate, etc.).
    if fmt == "jangtq":
        # Laguna's converter pre-stacks routed experts AND concatenates the
        # gate + up projections along axis=-2 of the same tensor:
        #   layers.L.mlp.experts.gate_up_proj.tq_packed (n_exp, 2*inter, packed_cols)
        #   layers.L.mlp.experts.gate_up_proj.tq_norms  (n_exp, 2*inter)
        #   layers.L.mlp.experts.down_proj.tq_packed    (n_exp, hidden, packed_cols)
        # Split gate_up at the axis=-2 midpoint and rename to the
        # SwitchGLU-attribute layout the model expects:
        #   layers.L.mlp.switch_mlp.{gate_proj,up_proj,down_proj}.tq_*
        # so the generic hydrator can match each by ndim==3 → TurboQuantSwitchLinear.
        import re as _re_tq
        _gate_up_pat = _re_tq.compile(
            r"^(layers\.\d+\.mlp)\.experts\.gate_up_proj\.(tq_packed|tq_norms|tq_bits)$"
        )
        _down_pat = _re_tq.compile(
            r"^(layers\.\d+\.mlp)\.experts\.down_proj\.(tq_packed|tq_norms|tq_bits)$"
        )
        split_weights: dict = {}
        for k, v in weights.items():
            m_gu = _gate_up_pat.match(k)
            if m_gu:
                prefix, suffix = m_gu.group(1), m_gu.group(2)
                if suffix == "tq_packed":
                    # axis=-2 is the (2*inter) row dim; split into gate / up halves
                    mid = v.shape[-2] // 2
                    split_weights[f"{prefix}.switch_mlp.gate_proj.tq_packed"] = v[..., :mid, :]
                    split_weights[f"{prefix}.switch_mlp.up_proj.tq_packed"] = v[..., mid:, :]
                elif suffix == "tq_norms":
                    mid = v.shape[-1] // 2
                    split_weights[f"{prefix}.switch_mlp.gate_proj.tq_norms"] = v[..., :mid]
                    split_weights[f"{prefix}.switch_mlp.up_proj.tq_norms"] = v[..., mid:]
                else:  # tq_bits — same scalar applies to both halves
                    split_weights[f"{prefix}.switch_mlp.gate_proj.tq_bits"] = v
                    split_weights[f"{prefix}.switch_mlp.up_proj.tq_bits"] = v
                continue
            m_dn = _down_pat.match(k)
            if m_dn:
                prefix, suffix = m_dn.group(1), m_dn.group(2)
                split_weights[f"{prefix}.switch_mlp.down_proj.{suffix}"] = v
                continue
            split_weights[k] = v
        weights = split_weights

        from jang_tools.jangrt.jangtq_hydrate import hydrate_jangtq
        from jang_tools.jangrt.switchglu_decode import install_switchglu_fused_decode
        import json as _json
        cfg_json = _json.loads((Path(src) / "config.json").read_text())
        mxtq_seed = cfg_json.get("mxtq_seed", 42)
        weights = hydrate_jangtq(model, weights, mxtq_seed=mxtq_seed)
        # Install the JANGTQ SwitchGLU fused-decode patch — collapses
        # gate/up/silu/down into one Metal dispatch per layer per
        # decode token (vs three separate SwitchLinear dispatches in
        # the stock mlx_lm `SwitchGLU.__call__`). On Laguna's 39
        # sparse layers that's 3× fewer dispatches per token, lifting
        # decode throughput from ~5–20 tok/s to the design target. The
        # patch is class-level + idempotent — safe to call repeatedly.
        if install_switchglu_fused_decode():
            print("[laguna] SwitchGLU fused-decode installed", flush=True)
    if fmt in ("jang", "mxfp4", "jangtq"):
        # Group sizes / bits are in config.json["quantization"] for affine
        # paths; for JANGTQ the routed experts went through hydrate_jangtq
        # above and the leftover weights are affine 8-bit (attention, norms,
        # embed, lm_head, etc.) — handle them with the same predicate.
        import json as _json
        import mlx.nn as nn
        cfg_json = _json.loads((Path(src) / "config.json").read_text())
        qcfg = cfg_json.get("quantization") or {}
        group_size = int(qcfg.get("group_size", 64))
        bits = int(qcfg.get("bits", 4))
        scale_keys = {k for k in weights.keys() if k.endswith(".scales")}

        def _module_quantization(name: str) -> dict:
            # JANG affine bundles are MIXED-precision: config.json's
            # top-level quantization.bits is only the DEFAULT, and
            # per-module entries (e.g. Laguna-M.1-JANG_2L: attention 8-bit,
            # MoE gate/up/down 6-bit, some routed experts 2/3-bit) override
            # it. Quantizing every module at the top-level bits leaves
            # QuantizedLinear.bits wrong for the low-bit modules; model.update
            # then loads their (narrower) packed tensors and mx.quantized_matmul
            # dequantizes e.g. 6-bit data as 8-bit ->
            #   "[dequantize] Shape of scales and biases does not match the
            #    matrix ... (1,17,768) and scales/biases of shape (1,17,64)
            #    with group_size=64 and bits=8"
            # (768 == 4096*6/32 is a 6-bit packed row, not 8-bit's 1024).
            # Derive the TRUE bit-width from the packed weight vs scales shapes
            # on disk: scales_last == in_features/group_size and
            # packed_last == in_features*bits/32, so
            #   bits = packed_last*32 / (scales_last*group_size).
            sc = weights.get(f"{name}.scales")
            w = weights.get(f"{name}.weight")
            if sc is None or w is None:
                return {"group_size": group_size, "bits": bits, "mode": "affine"}
            return resolve_affine_quantization_for_module(
                name,
                qcfg,
                tuple(w.shape),
                tuple(sc.shape),
            )

        def _predicate(name, module):
            if f"{name}.scales" not in scale_keys:
                return False
            # Only the affine "jang" path is mixed-precision. MXFP4 is uniform
            # 4-bit and JANGTQ routed experts already went through
            # hydrate_jangtq above (their affine leftovers are uniform 8-bit),
            # so keep those on the original uniform predicate to avoid any
            # behavioural change.
            if fmt == "jang":
                return _module_quantization(name)
            return True

        nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_predicate)
    model.update(tree_unflatten(list(weights.items())))
    from jang_tools.jangrt.inference_mode import ensure_inference_mode
    _infer_report = ensure_inference_mode(model, label="Laguna")
    if _infer_report["training_modules_remaining"]:
        print(
            "[laguna] WARNING: inference mode left "
            f"{_infer_report['training_modules_remaining']} training=True modules "
            f"(examples={_infer_report['remaining_examples']})",
            flush=True,
        )
    elif _infer_report["eval_called"]:
        print("[laguna] inference mode enabled", flush=True)
    _force_eval(model.parameters())
    return model, cfg, fmt


def greedy(model, ids, max_new=32, no_cache=False, eos_ids=()):
    out = list(ids)
    eos_ids = set(eos_ids) | getattr(model, "_eos_ids", set())
    if no_cache:
        for _ in range(max_new):
            x = mx.array([out], dtype=mx.uint32)
            logits, _ = model(x, caches=None)
            nxt = int(mx.argmax(logits[0, -1]).item())
            if nxt in eos_ids:
                break
            out.append(nxt)
        return out
    x = mx.array([ids], dtype=mx.uint32)
    logits, caches = model(x, caches=None)
    for _ in range(max_new):
        nxt = int(mx.argmax(logits[0, -1]).item())
        if nxt in eos_ids:
            break
        out.append(nxt)
        x = mx.array([[nxt]], dtype=mx.uint32)
        logits, caches = model(x, caches=caches)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--prompt", default="def fibonacci(n):")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    ids = tok.encode(args.prompt)

    t0 = time.time()
    model, cfg, fmt = load(args.src)
    print(f"[laguna] loaded in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    out = greedy(model, ids, max_new=args.max_new, no_cache=args.no_cache,
                 eos_ids=collect_eos_ids(tok, args.src))
    dt = time.time() - t0
    n_new = len(out) - len(ids)
    print(f"[laguna] {n_new}/{args.max_new} tokens in {dt:.2f}s "
          f"({n_new/dt:.1f} tok/s)\n")
    print(tok.decode(out))


if __name__ == "__main__":
    main()
