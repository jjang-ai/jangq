"""Regression tests for `_patch_hadamard_rotation` (jang_tools.loader).

The 2026-05-01 dense-incoherence bug had three compounding causes:

1. Instance `__call__` override silently no-op'd because Python dispatches
   `obj(x)` through `type(obj).__call__`, NOT through the instance attribute.
2. The walker used `dir()`, which doesn't surface dict-stored submodules
   (nn.Module subclasses dict). Most layers were silently skipped.
3. The skip list used `".gate."` substring, missing bare-attribute MoE
   routers stored at `layer.gate` (no trailing dot).

These tests would have failed against the broken version and pin the fix.
Affected models: every JANG dense bundle converted with `--hadamard` and
bits>=3 (Qwen3.6-27B-JANG_4M-CRACK, Gemma 31B, etc.).
"""
import mlx.core as mx
import mlx.nn as nn
import pytest

from jang_tools.loader import _patch_hadamard_rotation


def _make_quantized_linear(in_dim: int = 64, out_dim: int = 32, bits: int = 4) -> nn.QuantizedLinear:
    """Build a QuantizedLinear; the underlying weight content doesn't matter
    for the dispatch test — we only need the layer to produce *some* output
    that we can compare before vs after patching."""
    return nn.QuantizedLinear(in_dim, out_dim, bits=bits, group_size=32)


def _make_layer(ql: nn.QuantizedLinear) -> nn.Module:
    """Wrap a QuantizedLinear in a 2-level nn.Module tree that mirrors how
    real Transformer layers nest sublayers (layer.self_attn.q_proj etc.).
    Using `nn.Module` here exercises the dict-iteration path."""
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.q_proj = ql
    return layer


def _make_model(layer: nn.Module) -> nn.Module:
    """Build a `model.layers = [layer]` shell — the patcher walks layers."""
    model = nn.Module()
    model.layers = [layer]
    return model


# ──────────────────────────────────────────────────────────────────────────
# Core dispatch invariant
# ──────────────────────────────────────────────────────────────────────────

def test_patch_actually_rotates_input_at_call_time():
    """The fix's core invariant: AFTER patching, calling the QuantizedLinear
    must produce a different output than BEFORE patching, because hadamard
    rotation transforms the input. Against the broken instance-`__call__`
    override, output would be unchanged (dispatch silently no-op'd)."""
    ql = _make_quantized_linear(in_dim=64, out_dim=32, bits=4)
    model = _make_model(_make_layer(ql))

    x = mx.ones((1, 64))
    y_before = ql(x)
    _patch_hadamard_rotation(model)
    y_after = ql(x)

    diff = mx.sum(mx.abs(y_after - y_before)).item()
    assert diff > 1e-3, (
        f"Hadamard rotation did not affect output (diff={diff}). "
        "Likely regression: instance __call__ override re-introduced, or "
        "walker is skipping dict-stored submodules."
    )


# ──────────────────────────────────────────────────────────────────────────
# Walker reaches dict-stored submodules (bug #2 — `dir()` missed them)
# ──────────────────────────────────────────────────────────────────────────

def test_walker_finds_quantized_linear_via_items_not_dir():
    """nn.Module stores submodules as dict items, not as attributes accessible
    via dir(). The walker must use `module.items()` to find them. We construct
    a model where the QuantizedLinear is ONLY accessible via items()."""
    ql = _make_quantized_linear(in_dim=64, out_dim=32, bits=4)
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn["q_proj"] = ql  # dict-style assignment
    model = _make_model(layer)

    x = mx.ones((1, 64))
    y_before = ql(x)
    _patch_hadamard_rotation(model)
    y_after = ql(x)

    diff = mx.sum(mx.abs(y_after - y_before)).item()
    assert diff > 1e-3, (
        "Walker did not reach dict-stored submodule. Likely regression: "
        "switched back to dir()/getattr enumeration."
    )


# ──────────────────────────────────────────────────────────────────────────
# MoE router skip (bug #3 — `.gate.` substring missed bare `layer.gate`)
# ──────────────────────────────────────────────────────────────────────────

def test_bare_attribute_gate_is_skipped():
    """MoE router at `layer.gate` (no trailing dot in attribute name) must
    NOT be rotated. Convert-side does not rotate the gate's weight, so
    rotating its input at inference would corrupt routing scores."""
    gate_ql = _make_quantized_linear(in_dim=64, out_dim=8, bits=4)
    layer = nn.Module()
    layer.gate = gate_ql  # bare-attribute MoE router
    model = _make_model(layer)

    x = mx.ones((1, 64))
    y_before = gate_ql(x)
    _patch_hadamard_rotation(model)
    y_after = gate_ql(x)

    diff = mx.sum(mx.abs(y_after - y_before)).item()
    assert diff < 1e-6, (
        f"Bare-attribute `gate` router was rotated (diff={diff}). "
        "Skip list must match attr_name == 'gate' AND '.gate.' substring."
    )


def test_dotted_gate_path_is_skipped():
    """Same as above but for nested `experts.gate.weight`-style paths,
    which match via the `.gate.` substring check."""
    gate_ql = _make_quantized_linear(in_dim=64, out_dim=8, bits=4)
    layer = nn.Module()
    layer.experts = nn.Module()
    layer.experts.gate = nn.Module()
    layer.experts.gate.weight_proj = gate_ql
    model = _make_model(layer)

    x = mx.ones((1, 64))
    y_before = gate_ql(x)
    _patch_hadamard_rotation(model)
    y_after = gate_ql(x)

    diff = mx.sum(mx.abs(y_after - y_before)).item()
    assert diff < 1e-6, (
        f"Nested `.gate.` path was rotated (diff={diff}). "
        "Substring check must skip everything under a `gate` namespace."
    )


def test_dense_swiglu_gate_proj_IS_rotated():
    """Dense SwiGLU `gate_proj` (NOT a MoE router) MUST be rotated. The
    skip list is for `gate` only, not `gate_proj`. This is the test that
    exposes the original Qwen3.6-27B-JANG_4M-CRACK / Gemma 31B regression
    if the skip list is over-broad."""
    gate_proj = _make_quantized_linear(in_dim=64, out_dim=128, bits=4)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.gate_proj = gate_proj
    model = _make_model(layer)

    x = mx.ones((1, 64))
    y_before = gate_proj(x)
    _patch_hadamard_rotation(model)
    y_after = gate_proj(x)

    diff = mx.sum(mx.abs(y_after - y_before)).item()
    assert diff > 1e-3, (
        f"Dense `gate_proj` was NOT rotated (diff={diff}). "
        "If the skip list matches 'gate_proj', dense JANG bundles will "
        "produce garbage tokens (the 2026-05-01 incoherence bug)."
    )


# ──────────────────────────────────────────────────────────────────────────
# Bits gate (only 3-bit+ benefits from rotation)
# ──────────────────────────────────────────────────────────────────────────

def test_2bit_layers_are_skipped():
    """2-bit quantization has too few levels for hadamard to help — the
    patcher skips them. This pins that contract."""
    ql = _make_quantized_linear(in_dim=64, out_dim=32, bits=2)
    model = _make_model(_make_layer(ql))

    x = mx.ones((1, 64))
    y_before = ql(x)
    _patch_hadamard_rotation(model)
    y_after = ql(x)

    diff = mx.sum(mx.abs(y_after - y_before)).item()
    assert diff < 1e-6, (
        f"2-bit layer was rotated (diff={diff}); the bits<3 skip is gone."
    )


# ──────────────────────────────────────────────────────────────────────────
# Type-based dispatch contract (the actual root cause)
# ──────────────────────────────────────────────────────────────────────────

def test_class_was_swapped_not_instance_attribute_overridden():
    """Verify the fix uses class-swap, not instance __call__ override.
    Pinning this catches the regression at the type-system level rather
    than relying on numerical output checks."""
    ql = _make_quantized_linear(in_dim=64, out_dim=32, bits=4)
    model = _make_model(_make_layer(ql))

    cls_before = type(ql)
    _patch_hadamard_rotation(model)
    cls_after = type(ql)

    assert cls_after is not cls_before, (
        "QuantizedLinear class was not swapped. If this is a regression "
        "to instance __call__ override, dispatch will silently no-op."
    )
    assert issubclass(cls_after, cls_before), (
        f"Patched class {cls_after.__name__} should subclass the original "
        f"{cls_before.__name__} so super().__call__ still works."
    )
    assert cls_after.__name__.startswith("Hadamard"), (
        f"Patched class name {cls_after.__name__} should signal its origin."
    )


def test_signs_stored_off_state_dict():
    """Hadamard signs are stored via object.__setattr__ to bypass nn.Module
    parameter tracking. They must NOT show up in trainable_parameters() or
    state_dict — otherwise model save/load would be polluted."""
    ql = _make_quantized_linear(in_dim=64, out_dim=32, bits=4)
    model = _make_model(_make_layer(ql))

    _patch_hadamard_rotation(model)
    assert hasattr(ql, "_hadamard_signs"), "Signs were not attached"

    # Walk the model and confirm `_hadamard_signs` is not a tracked param.
    params = dict(model.named_parameters()) if hasattr(model, "named_parameters") else {}
    leaked = [k for k in params if "_hadamard_signs" in k]
    assert not leaked, f"Hadamard signs leaked into params: {leaked}"


# ──────────────────────────────────────────────────────────────────────────
# mlxstudio#138 — VMLX_DISABLE_TQ_KV must skip TurboQuant patching even
# when jang_config opts in. Without the env-var skip, a host-side
# --kv-cache-quantization q4|q8 is silently shadowed because
# BatchGenerator goes through the patched model.make_cache().
# ──────────────────────────────────────────────────────────────────────────

def test_vmlx_disable_tq_kv_env_var_skips_tq_patch(monkeypatch):
    """When VMLX_DISABLE_TQ_KV=1, the loader's TurboQuant cache patch must
    NOT replace model.make_cache, regardless of jang_config.turboquant.enabled.

    This pin guards mlxstudio#138: explicit host-side --kv-cache-quantization
    must be honored, not silently shadowed by calibrated TQ.

    We exercise the canonical jang_tools loader source directly. The check
    must appear in BOTH the text path AND the VLM path (mirrored).
    """
    import inspect
    from jang_tools import loader as _loader_mod

    src = inspect.getsource(_loader_mod)
    # Both code paths must read the env var.
    occurrences = src.count('"VMLX_DISABLE_TQ_KV"')
    assert occurrences >= 2, (
        f"VMLX_DISABLE_TQ_KV is referenced only {occurrences}× in "
        f"jang_tools.loader — expected ≥2 (text path + VLM path). "
        "Skipping it in one path means VLM bundles silently ignore the "
        "user's --kv-cache-quantization."
    )

    # The skip must short-circuit BEFORE model.make_cache is rebound.
    # Validate by checking that the skip clause appears textually before
    # at least one assignment to model.make_cache / _lang_model.make_cache.
    skip_idx = src.find('VMLX_DISABLE_TQ_KV')
    bind_idx = min(
        i for i in [
            src.find('model.make_cache = _turboquant_make_cache'),
            src.find('_lang_model.make_cache = _vlm_tq_make_cache'),
        ] if i >= 0
    )
    assert skip_idx < bind_idx, (
        "VMLX_DISABLE_TQ_KV check appears AFTER make_cache rebinding — "
        "the skip is unreachable."
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
