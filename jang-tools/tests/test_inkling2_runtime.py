"""Inkling2 MLX runtime parity tests (tiny synthetic configs only).

Ground truth is the vendor reference, transformers main @42efcfde
(`transformers.models.inkling2`), run at fp32 on random weights by
`tests/fixtures/inkling2/make_reference.py` (needs a transformers-main venv;
see its docstring). The fixture stores every weight under its ORIGINAL
checkpoint name, so every test here also exercises `Model.sanitize()`.

Precision note: MLX's GPU fp32 matmul defaults to TF32 on this hardware
(relative error ~1e-3; it moved router logits by 2.5e-3 here). The parity tests
therefore run on the CPU stream, where fp32 is fp32; `test_gpu_default_path`
checks the GPU path at a TF32-sized tolerance. Real-model Hessian capture and
reference logits must run with MLX_ENABLE_TF32=0.

Run:  cd jang-tools && .venv/bin/python -m pytest tests/test_inkling2_runtime.py -q -s
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from jang_tools.inkling2 import Model, ModelArgs, dequantize_mxfp8, map_key, split_w13

FIXTURE = Path(__file__).parent / "fixtures" / "inkling2" / "reference.npz"
SOURCE_META = (Path(__file__).resolve().parents[2] / "docs" / "runtime"
               / "inkling2-small-2026-11-20" / "source-meta")
CAPTURED = (0, 1, 3, 5, 6)
METRICS: list[tuple[str, float, float, float]] = []


def record(name: str, got, ref, rel_tol: float = 1e-5) -> None:
    """Max-abs + cosine vs reference; fails above rel_tol * max(1, max|ref|)."""
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    assert g.shape == r.shape, (name, g.shape, r.shape)
    err = float(np.abs(g - r).max())
    cos = float((g.ravel() @ r.ravel()) / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-300))
    scale = max(1.0, float(np.abs(r).max()))
    METRICS.append((name, err, cos, scale))
    print(f"  {name:44s} max_abs={err:.3e} cos={cos:.12f} (|ref|max={scale:.2f})")
    assert err <= rel_tol * scale, f"{name}: max_abs {err:.3e} > {rel_tol * scale:.3e}"


@pytest.fixture(scope="module", autouse=True)
def cpu_fp32():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


@pytest.fixture(scope="module")
def ref():
    if not FIXTURE.exists():
        if os.environ.get("JANG_REQUIRE_EXTERNAL_FIXTURES") == "1":
            raise AssertionError("reference fixture missing; run tests/fixtures/inkling2/make_reference.py")
        pytest.skip("reference fixture missing; run tests/fixtures/inkling2/make_reference.py")
    return np.load(FIXTURE)


def _build(ref, dtype=None) -> Model:
    meta = json.loads(bytes(ref["config_json"]).decode())
    m = Model(ModelArgs.from_dict(meta))
    weights = {k[2:]: mx.array(ref[k]) for k in ref.files if k.startswith("w/")}
    m.update(tree_unflatten(list(m.sanitize(weights).items())))
    if dtype is not None:
        m.set_dtype(dtype)
    m.eval()
    mx.eval(m.parameters())
    return m


@pytest.fixture(scope="module")
def model(ref, cpu_fp32):
    return _build(ref)


def cap(ref, key):
    return mx.array(ref["cap/" + key])


def blocks(ref, key):
    bs = cap(ref, key)
    return [bs[:, :, j] for j in range(bs.shape[2])]


# ── config / weight bridge ─────────────────────────────────────────────────

def test_real_config_layout():
    if not (SOURCE_META / "config.json").exists():
        pytest.skip(f"External Inkling2 metadata not present: {SOURCE_META}")
    cfg = json.loads((SOURCE_META / "config.json").read_text())
    a = ModelArgs.from_dict(cfg)
    full = [i for i in range(48) if not a.is_sliding(i)]
    assert full == [5, 11, 17, 23, 29, 35, 41, 47]
    # transformers ignores local_layer_ids and uses (i+1) % 6; both must agree.
    assert full == [i for i in range(48) if (i + 1) % 6 == 0]
    assert [i for i in range(48) if a.is_block_boundary(i)] == [0, 6, 12, 18, 24, 30, 36, 42]
    assert a.rel_extent_for(4) == 1024 and a.rel_extent_for(5) == 1024
    assert a.log_scaling_n_floor == 8192 and a.log_scaling_alpha == 0.1
    assert a.n_routed_experts == 384 and a.num_experts_per_tok == 8
    assert a.moe_intermediate_size == 2304 and a.route_scale == 8.0
    assert a.unpadded_vocab_size == 200058 and a.final_logit_softcapping == 30.0


def test_real_checkpoint_keys_bind_to_module_tree():
    """Every tensor in the real MXFP8 checkpoint maps onto exactly one parameter
    of the right shape (lazy zeros: nothing is allocated or evaluated)."""
    if not (SOURCE_META / "headers.json").exists():
        pytest.skip(f"External Inkling2 metadata not present: {SOURCE_META}")
    headers = json.loads((SOURCE_META / "headers.json").read_text())
    cfg = json.loads((SOURCE_META / "config.json").read_text())
    m = Model(ModelArgs.from_dict(cfg))
    params = {k: v.shape for k, v in tree_flatten(m.parameters())}
    dt = {"BF16": mx.bfloat16, "F32": mx.float32, "F8_E4M3": mx.uint8, "U8": mx.uint8}
    lazy = {}
    for shard in headers.values():
        for k, v in shard.items():
            if k != "__metadata__":
                lazy[k] = mx.zeros(tuple(v["shape"]), dt[v["dtype"]])
    assert len(lazy) == 1610
    out = m.sanitize(lazy)
    missing, extra = set(params) - set(out), set(out) - set(params)
    assert not missing, sorted(missing)[:5]
    assert not extra, sorted(extra)[:5]
    bad = [(k, out[k].shape, params[k]) for k in out if tuple(out[k].shape) != tuple(params[k])]
    assert not bad, bad[:5]
    g = out["model.layers.0.mlp.switch_mlp.gate_proj.weight"]
    assert g.shape == (384, 2304, 4608) and g.dtype == mx.bfloat16   # dequantized MXFP8
    assert out["model.layers.11.attention_input.query"].shape == (3, 4608)
    assert out["model.layers.12.attention_input.query"].shape == (4608,)
    assert "model.layers.0.attention_input.query" not in out
    assert out["model.layers.0.self_attn.k_sconv.weight"].shape == (1024, 4, 1)
    assert out["model.layers.5.self_attn.k_sconv.static_weight"].shape == (4, 1024)
    assert out["vision_tower.embeddings.position_embedding.weight"].shape == (1024, 1024)
    print(f"  real checkpoint: {len(lazy)} tensors -> {len(out)} parameters, all bound")


def test_sanitize_is_idempotent_on_tree_names(model):
    names = [k for k, _ in tree_flatten(model.parameters())]
    for k in names:
        base = k[: -len(".weight")] if k.endswith(".weight") else k
        assert map_key(base) == base or map_key(k) == k, k


def test_w13_split_is_row_interleaved():
    gate = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    up = gate + 100
    native = np.empty((2, 6, 4), np.float32)
    native[:, 0::2], native[:, 1::2] = gate, up    # checkpoint: row 2i gate, 2i+1 up
    g, u = split_w13(mx.array(native), 3)
    assert np.array_equal(np.array(g), gate) and np.array_equal(np.array(u), up)
    g2, u2 = split_w13(mx.array(np.concatenate([gate, up], 1)), 3, interleaved=False)
    assert np.array_equal(np.array(g2), gate) and np.array_equal(np.array(u2), up)


# ── submodule parity vs the reference ──────────────────────────────────────

@pytest.mark.parametrize("i", CAPTURED)
def test_attention_parity(model, ref, i):
    L = model.layers[i]
    P = f"L{i}.attn"
    assert L.self_attn.scale == L.self_attn.head_dim ** -0.5     # v1 used 1/head_dim
    if L.is_sliding:
        out = L.self_attn(cap(ref, P + "/hidden_states"))
        kind = "sliding"
    else:
        out = L.self_attn(cap(ref, P + "/hidden_states"), cap(ref, P + "/key_hidden_states"),
                          cap(ref, P + "/value_hidden_states"))
        kind = "full+logscale"
    record(f"L{i} {kind} attention", out, ref["cap/" + P + "/out"])


@pytest.mark.parametrize("i", CAPTURED)
def test_short_conv_parity(model, ref, i):
    L = model.layers[i]
    P = f"L{i}"
    if L.is_sliding:
        out = L.self_attn.k_sconv(cap(ref, P + ".k_sconv/in"))
        record(f"L{i} static k_sconv", out, ref[f"cap/{P}.k_sconv/out"])
    else:
        for kv in ("k_sconv", "v_sconv"):
            mod = getattr(L.self_attn, kv)
            out = mod(cap(ref, f"{P}.{kv}/hidden_states"), cap(ref, f"{P}.{kv}/dynamic_input"))
            record(f"L{i} dynamic {kv}", out, ref[f"cap/{P}.{kv}/out"])
    record(f"L{i} attn_sconv", L.post_attention_convolution(cap(ref, P + ".attn_sconv/in")),
           ref[f"cap/{P}.attn_sconv/out"])
    record(f"L{i} mlp_sconv", L.post_mlp_convolution(cap(ref, P + ".mlp_sconv/in")),
           ref[f"cap/{P}.mlp_sconv/out"])


@pytest.mark.parametrize("i", CAPTURED)
def test_block_attention_residual_parity(model, ref, i):
    L = model.layers[i]
    P = f"L{i}"
    if i > 0:
        nq = L.attention_input.num_queries
        out = mx.stack(L.attention_input(blocks(ref, P + ".attention_input/block_states"),
                                         cap(ref, P + ".attention_input/partial")))
        record(f"L{i} attention_input ({nq}q, {len(blocks(ref, P + '.attention_input/block_states')) + 1} src)",
               out, ref[f"cap/{P}.attention_input/out"])
    out = mx.stack(L.mlp_input(blocks(ref, P + ".mlp_input/block_states"), cap(ref, P + ".mlp_input/partial")))
    record(f"L{i} mlp_input", out, ref[f"cap/{P}.mlp_input/out"])


def test_final_input_parity(model, ref):
    out = mx.stack(model.model.final_input(blocks(ref, "final_input/block_states"),
                                           cap(ref, "final_input/partial")))
    record("final_input", out, ref["cap/final_input/out"])


@pytest.mark.parametrize("i", CAPTURED)
def test_router_parity(model, ref, i):
    gate = model.layers[i].mlp.gate
    x = cap(ref, f"L{i}.router/in")
    logits, inds, w = gate(x)
    order = np.argsort(np.array(inds), -1)
    got_i = np.take_along_axis(np.array(inds), order, -1)
    got_w = np.take_along_axis(np.array(w), order, -1)
    ref_i = ref[f"cap/L{i}.router/indices"]
    assert np.array_equal(got_i, ref_i), "top-k selection differs from the reference"
    record(f"L{i} router logits (fp32)", logits, ref[f"cap/L{i}.router/logits"])
    record(f"L{i} router weights", got_w, ref[f"cap/L{i}.router/weights"])
    # Non-vacuous: the correction bias must change the selection somewhere,
    # and the weights must come from the RAW scores (they sum to route_scale).
    scores = 1 / (1 + np.exp(-np.array(logits, dtype=np.float64)))
    k = gate.top_k
    unbiased = np.sort(np.argsort(-scores, -1)[:, :k], -1)
    assert (unbiased != ref_i).any(), "fixture bias never changes top-k; test is vacuous"
    assert np.allclose(got_w.sum(-1), gate.route_scale, atol=1e-5)


@pytest.mark.parametrize("i", CAPTURED)
def test_expert_activation_and_experts_parity(model, ref, i):
    sw = model.layers[i].mlp.switch_mlp
    P = f"L{i}"
    record(f"L{i} softcapped swiglu", sw.activation(cap(ref, P + ".act/up"), cap(ref, P + ".act/gate")),
           ref[f"cap/{P}.act/out"])
    g = ref[f"cap/{P}.act/gate"]
    cap_g = model.args.mlp_gate_softcap
    assert (np.abs(g) > cap_g).mean() > 0.05, "gate softcap never active; test is vacuous"
    x = cap(ref, P + ".experts/hidden")
    y = sw(x, cap(ref, P + ".experts/indices").astype(mx.int32))
    y = (y.astype(mx.float32) * cap(ref, P + ".experts/weights")[..., None]).sum(-2)
    record(f"L{i} experts (top-k, fp32 accumulate)", y, ref[f"cap/{P}.experts/out"])


@pytest.mark.parametrize("i", CAPTURED)
def test_decoder_layer_parity(model, ref, i):
    L = model.layers[i]
    out = L(cap(ref, f"L{i}/hidden_states"), blocks(ref, f"L{i}/block_states"))
    tag = ("boundary" if L.is_block_boundary else "in-block") + ("/sliding" if L.is_sliding else "/full")
    record(f"L{i} decoder layer ({tag})", out, ref[f"cap/L{i}/out"])


def test_log_scaling_is_exercised(model, ref):
    """Disabling the full-layer log scaling must break parity by orders of magnitude."""
    attn = model.layers[3].self_attn
    P = "L3.attn"
    args = (cap(ref, P + "/hidden_states"), cap(ref, P + "/key_hidden_states"),
            cap(ref, P + "/value_hidden_states"))
    saved = attn.log_n_floor
    try:
        attn.log_n_floor = 1e12
        off = np.array(attn(*args))
    finally:
        attn.log_n_floor = saved
    err_off = float(np.abs(off - ref["cap/" + P + "/out"]).max())
    print(f"  L3 attention without log scaling: max_abs={err_off:.3e}")
    assert err_off > 1e-2


# ── full model ─────────────────────────────────────────────────────────────

def test_full_forward_text_logits(model, ref):
    logits = model(mx.array(ref["text/input_ids"]))
    assert logits.shape == (2, 47, 90)          # sliced to unpadded_vocab_size
    record("full model logits (B=2,T=47, one-shot)", logits, ref["text/logits"], rel_tol=1e-4)


def test_vision_tower_parity(model, ref):
    feats, hidden = model.vision_tower(mx.array(ref["mm/pixel_values"]), ref["mm/image_grid_thw"],
                                       return_hidden=True)
    record("vision last hidden (2 images + cls)", hidden, ref["mm/vision_last_hidden"])
    record("vision projected features", feats, ref["mm/image_features"])


def test_full_forward_multimodal_logits(model, ref):
    logits = model(mx.array(ref["mm/input_ids"]), pixel_values=mx.array(ref["mm/pixel_values"]),
                   image_grid_thw=ref["mm/image_grid_thw"])
    record("multimodal logits (8 image tokens)", logits, ref["mm/logits"], rel_tol=1e-4)


# ── cache ──────────────────────────────────────────────────────────────────

def _run_schedule(model, ids, sched, step=4, check_bounds=True):
    cache = model.make_cache(step=step)
    a = model.args
    outs, lo = [], 0
    for n in sched:
        outs.append(np.array(model(ids[:, lo:lo + n], cache)))
        lo += n
        if check_bounds:
            for i, c in enumerate(cache):
                assert c.seen == lo
                if c.window is None:
                    assert c.count == lo and c.start == 0
                else:
                    bound = c.window - 1 + max(n, step)
                    assert c.count <= bound, (i, c.count, bound)
                    assert c.keys.shape[2] <= bound + step, (i, c.keys.shape[2], bound + step)
                    assert c.start + c.count == lo           # temporal order, absolute positions
                for s in range(4):
                    assert c.conv_state(s).shape[1] == a.sconv_kernel_size - 1
    assert lo == ids.shape[1]
    return np.concatenate(outs, axis=1), cache


def test_prefill_then_decode_matches_one_shot(model, ref):
    ids = mx.array(ref["text/input_ids"])
    got, _ = _run_schedule(model, ids, [17] + [1] * 30)
    record("prefill 17 + 30 decode vs ref one-shot", got, ref["text/logits"], rel_tol=1e-4)
    record("MLX decode vs ref's own DynamicCache decode", got[:, 16:],
           ref["text/ref_cached_decode_logits"], rel_tol=1e-4)


@pytest.mark.parametrize("sched", [
    [5] * 9 + [2],           # chunk 5: divides neither window 8, extent 12, nor 47
    [7] * 6 + [5],
    [10] * 4 + [7],          # chunk > window
    [11] * 4 + [3],
    [13, 1, 9, 2, 22],       # ragged, last chunk ~3x window
    [1] * 47,
], ids=lambda s: "-".join(map(str, s[:5])))
def test_chunked_prefill_matches_one_shot(model, ref, sched):
    got, _ = _run_schedule(model, mx.array(ref["text/input_ids"]), sched)
    record(f"chunked {sched[:5]} vs ref one-shot", got, ref["text/logits"], rel_tol=1e-4)


def test_long_sequence_cached_vs_uncached(model):
    """131 tokens = 16x window, 11x rel_extent; MLX self-consistency past the fixture length."""
    rng = np.random.default_rng(3)
    ids = mx.array(rng.integers(2, 90, size=(1, 131)))
    one = np.array(model(ids))
    got, cache = _run_schedule(model, ids, [37, 1, 1, 23, 9] + [1] * 60)
    record("T=131 cached/chunked vs uncached (MLX)", got, one, rel_tol=1e-4)
    assert (got.argmax(-1) == one.argmax(-1)).all()


def test_big_prefill_does_not_pin_buffer(model):
    """A prefill chunk far larger than the window must not leave a chunk-sized
    buffer on the sliding layers after the next step."""
    ids = mx.array(np.arange(2, 2 + 100)[None] % 88 + 2)
    cache = model.make_cache(step=4)
    model(ids, cache)
    model(mx.array([[5]]), cache)
    for c in cache:
        if c.window is not None:
            assert c.keys.shape[2] <= c.window - 1 + 2 * c.step, c.keys.shape
            assert c.count <= c.window - 1 + 1 + c.step
        else:
            assert c.count == 101


# ── MXFP8 dequant ──────────────────────────────────────────────────────────

def _e4m3_np(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.int64)
    s = np.where(b >> 7, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7))
    return s * np.where((e == 15) & (m == 7), np.nan, v)


def _mxfp8_np(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    sc = np.where(scales == 255, np.nan, 2.0 ** (scales.astype(np.float64) - 127))
    with np.errstate(over="ignore", invalid="ignore"):
        return (_e4m3_np(codes) * np.repeat(sc, 32, axis=-1)).astype(np.float32)


def test_mxfp8_dequant_exhaustive_bit_exact(ref):
    """All 256 e4m3 codes x all 256 e8m0 bytes vs transformers' own
    `Fp8Dequantize._dequantize_one` (fixture) and a numpy decoder.

    The ue8m0 quantizer views the uint8 scales as float8_e8m0fnu (byte 255 =
    NaN); the raw-uint8 branch of the same function computes 2**(b-127) (byte
    255 = inf). We match the e8m0fnu path everywhere and the uint8 path
    everywhere except byte 255.
    """
    codes = np.tile(np.arange(256, dtype=np.uint8), (256, 1))           # 8 blocks per row
    scales = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 8, axis=1)
    want = _mxfp8_np(codes, scales)
    for dt, tag in ((mx.float32, "float32"), (mx.bfloat16, "bfloat16")):
        got = np.array(dequantize_mxfp8(mx.array(codes), mx.array(scales), dtype=dt).astype(mx.float32))
        for path in ("e8m0", "u8"):
            r = ref[f"mxfp8/{path}/{tag}"]
            diff = ~((got == r) | (np.isnan(got) & np.isnan(r)))
            if path == "e8m0":
                assert not diff.any(), f"{tag}/{path}: {int(diff.sum())} mismatches"
            else:
                assert not diff[:255].any() and diff[255].sum() == 252, (tag, path, int(diff.sum()))
        if dt == mx.float32:
            assert ((got == want) | (np.isnan(got) & np.isnan(want))).all()
    print("  mxfp8 dequant: 65536 code/byte pairs bit-exact vs transformers (e8m0fnu path), fp32 + bf16;"
          " raw-uint8 path differs only at byte 255 (NaN vs inf, 252 values)")


def test_mxfp8_native_op_differences_are_characterized():
    """Why dequantize_mxfp8 patches the native op: raw mx.dequantize(mode='mxfp8')
    differs from OCP semantics ONLY on NaN encodings (and, on GPU, fp32 subnormals)."""
    codes = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    scales = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 8, axis=1)
    want = _mxfp8_np(codes, scales)
    nan_enc = ((codes & 0x7F) == 0x7F) | np.repeat(scales == 255, 32, axis=1)
    # GPU flushes fp32 subnormals: subnormal results AND the e8m0 code-0 scale
    # itself (2**-127 is subnormal, so every value in such a block becomes 0).
    tiny = (np.abs(want) < np.finfo(np.float32).tiny) | np.repeat(scales == 0, 32, axis=1)
    devices = (mx.cpu, mx.gpu) if mx.is_available(mx.gpu) else (mx.cpu,)
    for dev in devices:
        raw = np.array(mx.dequantize(mx.array(codes).view(mx.uint32), mx.array(scales),
                                     group_size=32, bits=8, mode="mxfp8", dtype=mx.float32,
                                     stream=dev))
        diff = ~((raw == want) | (np.isnan(raw) & np.isnan(want)))
        allowed = nan_enc | (tiny if dev == mx.gpu else False)
        assert not (diff & ~allowed).any()
        print(f"  native mxfp8 on {dev}: {int(diff.sum())} diffs, all NaN-encoding"
              + (" or fp32-subnormal (GPU FTZ)" if dev == mx.gpu else ""))
    # Finite, non-subnormal codes: native from_fp8 is exact.
    fin = np.isfinite(_e4m3_np(np.arange(256)))
    nat = np.array(mx.from_fp8(mx.array(np.arange(256, dtype=np.uint8)), dtype=mx.float32))
    assert np.array_equal(nat[fin], _e4m3_np(np.arange(256))[fin].astype(np.float32))


def test_sanitize_dequantizes_and_splits_mxfp8_experts():
    rng = np.random.default_rng(0)
    E, I, H = 3, 8, 64
    codes = rng.integers(0, 256, size=(E, 2 * I, H), dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x10                 # keep it finite
    scales = rng.integers(110, 135, size=(E, 2 * I, H // 32), dtype=np.uint8)
    w2c = rng.integers(0, 256, size=(E, H, I * 4), dtype=np.uint8)
    w2c[(w2c & 0x7F) == 0x7F] = 0x22
    w2s = rng.integers(110, 135, size=(E, H, I * 4 // 32), dtype=np.uint8)
    a = ModelArgs(hidden_size=H, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                  head_dim=8, vocab_size=8, unpadded_vocab_size=8, d_rel=2, rel_extent=4,
                  sliding_window_size=4, n_routed_experts=E, num_experts_per_tok=2,
                  intermediate_size=I)
    m = Model(a)
    out = m.sanitize({
        "model.llm.layers.0.mlp.experts.w13_weight": mx.array(codes),
        "model.llm.layers.0.mlp.experts.w13_weight_scale": mx.array(scales),
    })
    dense = _mxfp8_np(codes, scales)
    g = np.array(out["model.layers.0.mlp.switch_mlp.gate_proj.weight"].astype(mx.float32))
    u = np.array(out["model.layers.0.mlp.switch_mlp.up_proj.weight"].astype(mx.float32))
    assert np.array_equal(g, np.array(mx.array(dense[:, 0::2]).astype(mx.bfloat16).astype(mx.float32)))
    assert np.array_equal(u, np.array(mx.array(dense[:, 1::2]).astype(mx.bfloat16).astype(mx.float32)))
    assert len([k for k in out if "scale" in k]) == 0
    with pytest.raises(ValueError):
        m.sanitize({"model.llm.layers.0.mlp.experts.w2_weight": mx.array(w2c)})


# ── other paths ────────────────────────────────────────────────────────────

def _cos(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_bf16_submodules_track_fp32_reference(ref):
    """bf16 dtype flow on routing-free paths (attention, convs, attn-res,
    experts at fixed top-k). CPU gather_mm is fp32-only, so this runs on GPU."""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        m = _build(ref, dtype=mx.bfloat16)
        bf = lambda k: cap(ref, k).astype(mx.bfloat16)
        rows = []
        L1, L3 = m.layers[1], m.layers[3]
        rows.append(("L1 sliding attention", L1.self_attn(bf("L1.attn/hidden_states")), "L1.attn/out"))
        rows.append(("L3 full attention", L3.self_attn(bf("L3.attn/hidden_states"), bf("L3.attn/key_hidden_states"),
                                                         bf("L3.attn/value_hidden_states")), "L3.attn/out"))
        rows.append(("L3 dynamic k_sconv", L3.self_attn.k_sconv(bf("L3.k_sconv/hidden_states"),
                                                                bf("L3.k_sconv/dynamic_input")), "L3.k_sconv/out"))
        sw = m.layers[5].mlp.switch_mlp
        y = sw(bf("L5.experts/hidden"), cap(ref, "L5.experts/indices").astype(mx.int32))
        y = (y.astype(mx.float32) * cap(ref, "L5.experts/weights")[..., None]).sum(-2)
        rows.append(("L5 experts (fixed top-k)", y, "L5.experts/out"))
        for name, got, key in rows:
            c = _cos(np.array(got.astype(mx.float32)), ref["cap/" + key])
            print(f"  bf16 {name:32s} cos={c:.6f}")
            assert c > 0.999, name
    finally:
        mx.set_default_device(prev)


def test_bf16_full_model_report(ref):
    """Full bf16 model vs fp32. In this tiny random model (top-3 of 8, small
    margins) bf16 rounding flips routing and the flips dominate the error.
    Control: the same comparison with top_k = all experts (no selection, same
    weights) must be close; the baseline for that control is the fp32 MLX
    model on CPU, which matches the reference to 1e-5 above."""
    r = ref["text/logits"]
    ids = mx.array(ref["text/input_ids"])
    res = {}
    for topk in (None, "all"):
        m32 = _build(ref)                                  # CPU fp32 (module default)
        prev = mx.default_device()
        mx.set_default_device(mx.gpu)
        try:
            m16 = _build(ref, dtype=mx.bfloat16)
            if topk == "all":
                for L in (*m16.layers, *m32.layers):
                    L.mlp.gate.top_k = L.mlp.gate.weight.shape[0]
            b16 = np.array(m16(ids))
        finally:
            mx.set_default_device(prev)
        base = r if topk is None else np.array(m32(ids))
        res[topk] = (_cos(b16, base), float((b16.argmax(-1) == base.argmax(-1)).mean()))
    print(f"  bf16 full model vs fp32: top-3 routing cos={res[None][0]:.6f} top1={res[None][1]:.3f} | "
          f"control top_k=all cos={res['all'][0]:.6f} top1={res['all'][1]:.3f}")
    assert res["all"][0] > 0.99


def test_gpu_path_exact_without_tf32(tmp_path):
    """The GPU kernels (gather_mm etc.) at true fp32: run in a child with
    MLX_ENABLE_TF32=0 (the flag is read once per process)."""
    if not FIXTURE.exists():
        pytest.skip("reference fixture missing; run tests/fixtures/inkling2/make_reference.py")
    import os
    import subprocess
    import sys
    code = (
        "import json, numpy as np, mlx.core as mx\n"
        "from mlx.utils import tree_unflatten\n"
        "from jang_tools.inkling2 import Model, ModelArgs\n"
        f"z = np.load({str(FIXTURE)!r})\n"
        "m = Model(ModelArgs.from_dict(json.loads(bytes(z['config_json']).decode())))\n"
        "m.update(tree_unflatten(list(m.sanitize({k[2:]: mx.array(z[k]) for k in z.files if k.startswith('w/')}).items())))\n"
        "c = m.make_cache(step=4); ids = mx.array(z['text/input_ids'])\n"
        "a = np.array(m(ids)); b = np.concatenate([np.array(m(ids[:, :19], c))] + [np.array(m(ids[:, t:t+1], c)) for t in range(19, 47)], 1)\n"
        "print(float(np.abs(a - z['text/logits']).max()), float(np.abs(b - z['text/logits']).max()))\n"
    )
    env = dict(os.environ, MLX_ENABLE_TF32="0")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[1]), timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    one, cached = map(float, out.stdout.split())
    print(f"  GPU, MLX_ENABLE_TF32=0: one-shot max_abs={one:.3e}, prefill19+decode max_abs={cached:.3e}")
    assert one < 1.5e-4 and cached < 1.5e-4


def test_gpu_default_tf32_report(ref):
    """GPU with MLX's default TF32 fp32 matmul: reported only. TF32 error (~1e-3
    relative) flips routing in this tiny model exactly like bf16 does. For the
    real model's Hessian capture / reference logits use MLX_ENABLE_TF32=0."""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        m = _build(ref)
        logits = np.array(m(mx.array(ref["text/input_ids"])))
    finally:
        mx.set_default_device(prev)
    r = ref["text/logits"]
    print(f"  GPU default (TF32 unless disabled) vs fp32 reference: max_abs={np.abs(logits - r).max():.3e} "
          f"cos={_cos(logits, r):.6f}")
    assert np.isfinite(logits).all()


def test_load_bundle_native_names_fp32(ref, tmp_path):
    """load_inkling2 on a bundle holding the native checkpoint names."""
    from jang_tools.inkling2.load import load_inkling2
    meta = json.loads(bytes(ref["config_json"]).decode())
    (tmp_path / "config.json").write_text(json.dumps(meta))
    w = {k[2:]: mx.array(ref[k]) for k in ref.files if k.startswith("w/")}
    keys = sorted(w)
    mx.save_safetensors(str(tmp_path / "model-00001-of-00002.safetensors"), {k: w[k] for k in keys[::2]})
    mx.save_safetensors(str(tmp_path / "model-00002-of-00002.safetensors"), {k: w[k] for k in keys[1::2]})
    m, _ = load_inkling2(tmp_path, verbose=False, dtype=None)
    record("load_inkling2 (2 shards, native names)", m(mx.array(ref["text/input_ids"])),
           ref["text/logits"], rel_tol=1e-4)


def test_load_bundle_quantized_and_fp32_islands(ref, tmp_path):
    """Affine-quantized bundle (per-leg expert bits from the quant map) loads to
    exactly the in-memory quantized model, and the reference's fp32 islands
    (router, correction bias, attn-res queries, sconvs) stay fp32 under bf16."""
    import mlx.nn as nn
    from jang_tools.inkling2.load import load_inkling2
    meta = json.loads(bytes(ref["config_json"]).decode())
    m = _build(ref)
    spec = {}
    for i in range(len(m.layers)):
        p = f"model.layers.{i}.mlp.switch_mlp."
        spec[p + "gate_proj"] = {"bits": 4, "group_size": 32}
        spec[p + "up_proj"] = {"bits": 6, "group_size": 32}
        # down_proj input dim (24) is not a multiple of any affine group size
        spec[f"model.layers.{i}.self_attn.q_proj"] = {"bits": 8, "group_size": 32}
    nn.quantize(m, class_predicate=lambda path, mod: spec.get(path, False))
    want = np.array(m(mx.array(ref["text/input_ids"])))
    cfg = dict(meta, quantization=spec)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(m.parameters())))
    m2, _ = load_inkling2(tmp_path, verbose=False, dtype=None)
    got = np.array(m2(mx.array(ref["text/input_ids"])))
    assert np.array_equal(got, want)
    l0 = m2.layers[0].mlp.switch_mlp
    assert (l0.gate_proj.bits, l0.up_proj.bits) == (4, 6)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        m3, _ = load_inkling2(tmp_path, verbose=False, dtype=mx.bfloat16)
    finally:
        mx.set_default_device(prev)
    dt = {k: v.dtype for k, v in tree_flatten(m3.parameters())}
    for k in ("model.layers.1.mlp.gate.weight", "model.layers.1.mlp.gate.e_score_correction_bias",
              "model.layers.1.attention_input.query", "model.final_input.query",
              "model.layers.1.post_attention_convolution.weight", "model.layers.1.self_attn.k_sconv.weight"):
        assert dt[k] == mx.float32, (k, dt[k])
    assert dt["model.layers.1.self_attn.k_proj.weight"] == mx.bfloat16


def test_mlx_lm_registration():
    import sys
    import jang_tools.inkling2  # noqa: F401
    assert sys.modules["mlx_lm.models.inkling2"].Model is Model
    assert sys.modules["mlx_lm.models.inkling2_text"].ModelArgs is ModelArgs


def test_zz_report():
    if not METRICS:
        pytest.skip("no metrics collected")
    worst = max(METRICS, key=lambda t: t[1] / t[3])
    print(f"\n  {len(METRICS)} parity checks; worst relative: {worst[0]} "
          f"max_abs={worst[1]:.3e} (scale {worst[3]:.2f}); min cos="
          f"{min(t[2] for t in METRICS):.12f}")
