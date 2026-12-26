"""Inkling2 Mini (``inkling2_loop``) MLX runtime parity tests (tiny synthetic config only).

Ground truth: transformers PR #51050 @6173a2f6 (`transformers.models.inkling2_loop`), run by
`tests/fixtures/inkling2/make_reference_loop.py`, whose reference model is built by the PR's
own `from_pretrained` from an ORIGINAL-format checkpoint (NVFP4 / MXFP8 expert codes,
controllers.*, split middle_cycle queries, padded unembed, drafter tensors). The fixture holds
those raw tensors, so every test also runs `Model.sanitize()` and the NVFP4/MXFP8 dequant.

Precision: the loop model is 3x deeper in effect and amplifies fp32 summation-order noise
(torch fp32 vs fp64 grows from 2e-6 at layer 0 to ~1e-3 after the third pass on this
fixture). So full-model / chain checks compare against an fp64 run of the SAME reference:
    relL2(MLX, fp64) <= 4 * relL2(torch fp32, fp64)
i.e. MLX must be as close to exact as torch fp32 is (within 4x). Isolated submodules use
the Inkling2 Small tolerance (max_abs <= 1e-5 * max(1, |ref|)). CPU stream (exact fp32).

Run:  cd jang-tools && .venv/bin/python -m pytest tests/test_inkling2_loop_runtime.py -q -s
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from jang_tools.inkling2 import (Model, ModelArgs, dequantize_mxfp8, dequantize_nvfp4,
                                 merge_message_queries, nvfp4_native)
from jang_tools.inkling2 import model as M

FIXTURE = Path(__file__).parent / "fixtures" / "inkling2" / "reference_loop.npz"
MINI_META = (Path(__file__).resolve().parents[2] / "docs" / "runtime"
             / "inkling2-mini-2026-11-20" / "source-meta")
FLOOR_X = 4.0


def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def check(name, got, ref, rel_tol=1e-5):
    g, r = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    assert g.shape == r.shape, (name, g.shape, r.shape)
    assert np.abs(r).max() > 0, f"{name}: empty reference"
    err = float(np.abs(g - r).max())
    scale = max(1.0, float(np.abs(r).max()))
    print(f"  {name:52s} max_abs={err:.3e} relL2={rel(g, r):.3e}")
    assert err <= rel_tol * scale, f"{name}: {err:.3e} > {rel_tol * scale:.3e}"


def check_vs_fp64(name, got, ref32, ref64, x=FLOOR_X):
    mine, floor = rel(got, ref64), rel(ref32, ref64)
    print(f"  {name:52s} relL2 vs fp64: MLX {mine:.3e} | torch32 {floor:.3e} ({mine / floor:.2f}x)")
    assert floor > 0
    assert mine <= x * floor, f"{name}: {mine:.3e} > {x} x {floor:.3e}"
    return mine, floor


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
            raise AssertionError("run tests/fixtures/inkling2/make_reference_loop.py")
        pytest.skip("reference fixture missing; run tests/fixtures/inkling2/make_reference_loop.py")
    return np.load(FIXTURE)


def build(ref, expert_dtype=mx.float32) -> Model:
    meta = json.loads(bytes(ref["config_json"]).decode())
    m = Model(ModelArgs.from_dict(meta))
    m.expert_dtype = expert_dtype
    sw = m.sanitize({k[2:]: mx.array(ref[k]) for k in ref.files if k.startswith("w/")})
    for k in [k for k in sw if k.startswith("mtp_drafter.")]:
        m.mtp_drafter[k[len("mtp_drafter."):]] = sw.pop(k)
    m.update(tree_unflatten(list(sw.items())))
    m.eval()
    mx.eval(m.parameters())
    return m


@pytest.fixture(scope="module")
def model(ref, cpu_fp32):
    return build(ref)


def cap(ref, k):
    return mx.array(ref["cap/" + k])


def blocks(ref, k):
    b = cap(ref, k)
    return [b[:, :, j] for j in range(b.shape[2])]


def calls(ref, prefix):
    return sorted({k[4:].split("/")[0] for k in ref.files if k.startswith("cap/" + prefix + "#")},
                  key=lambda s: int(s.split("#")[1]))


# ── config / weight bridge ─────────────────────────────────────────────────

def test_real_mini_config():
    if not (MINI_META / "config.json").exists():
        pytest.skip(f"External Inkling2-Mini metadata not present: {MINI_META}")
    cfg = json.loads((MINI_META / "config.json").read_text())
    a = ModelArgs.from_dict(cfg)
    assert a.model_type == "inkling2_loop" and a.is_loop
    assert (a.loop_layer_index_start, a.loop_layer_index_end, a.loop_num_passes, a.loop_gate_rank) == (6, 18, 3, 64)
    assert [i for i in range(24) if not a.is_sliding(i)] == [5, 11, 17, 23]
    assert [i for i in range(24) if a.is_loop_layer(i)] == list(range(6, 18))
    assert a.num_cache_layers == 24 + 2 * 12
    # pass p of loop layer L -> reference's layer_idx + cache_offset
    for p in (1, 2):
        off = 24 + (p - 1) * 12 - 6
        assert all(a.cache_index(L, p) == L + off for L in range(6, 18))
    assert a.cache_index(3, 2) == 3 and a.cache_index(20, 1) == 20
    assert a.n_routed_experts == 128 and a.moe_intermediate_size == 1152 and a.hidden_size == 2304
    assert a.log_scaling_n_floor == 8192 and a.mtp_config is not None


def test_real_mini_checkpoint_binds():
    """All 1298 real tensors (model + drafter) map onto the module tree with the right shapes
    (lazy arrays: nothing is allocated). NVFP4 layers 0-19, MXFP8 20-23."""
    if not (MINI_META / "headers.json").exists():
        pytest.skip(f"External Inkling2-Mini metadata not present: {MINI_META}")
    headers = json.loads((MINI_META / "headers.json").read_text())
    m = Model(ModelArgs.from_dict(json.loads((MINI_META / "config.json").read_text())))
    params = {k: v.shape for k, v in tree_flatten(m.parameters())}
    dt = {"BF16": mx.bfloat16, "F32": mx.float32, "F8_E4M3": mx.uint8, "U8": mx.uint8}
    lazy = {k: mx.zeros(tuple(v["shape"]), dt[v["dtype"]])
            for shard in headers.values() for k, v in shard.items() if k != "__metadata__"}
    assert len(lazy) == 1298
    out = m.sanitize(lazy)
    drafter = {k for k in out if k.startswith("mtp_drafter.")}
    assert len(drafter) == sum(1 for k in lazy if not k.startswith("model."))
    rest = set(out) - drafter
    assert rest == set(params), (sorted(set(params) - rest)[:5], sorted(rest - set(params))[:5])
    bad = [(k, out[k].shape, params[k]) for k in rest if tuple(out[k].shape) != tuple(params[k])]
    assert not bad, bad[:5]
    assert out["model.message_input.query"].shape == (12, 4, 2304)
    assert out["model.layers.6.q_message_gate.down_proj.weight"].shape == (64, 4608)
    assert out["model.layers.0.mlp.switch_mlp.gate_proj.weight"].shape == (128, 1152, 2304)   # NVFP4
    assert out["model.layers.20.mlp.switch_mlp.down_proj.weight"].shape == (128, 2304, 1152)  # MXFP8
    print(f"  real Mini: {len(lazy)} tensors -> {len(rest)} params + {len(drafter)} drafter passthrough")


def test_sanitize_tiny_binds_and_keeps_drafter(ref, model):
    meta = json.loads(bytes(ref["config_json"]).decode())
    assert sorted(model.mtp_drafter.keys()) == sorted(meta["drafter_keys"])
    for k in meta["drafter_keys"]:
        assert np.array_equal(np.array(model.mtp_drafter[k]), ref["w/" + k])


def test_message_query_merge_matches_pr(ref, model):
    got = np.array(model.model.message_input.query)
    assert np.array_equal(got, ref["hf/message_input.query"])
    q, kv = ref["w/model.llm.middle_cycle_cross_pass_queries"], ref["w/model.llm.middle_cycle_cross_pass_kv_queries"]
    assert np.array_equal(np.array(merge_message_queries(mx.array(q), mx.array(kv))), got)
    assert not np.array_equal(got[:, [0, 3, 1, 2]], got)          # the order is observable


@pytest.mark.parametrize("L", [0, 3, 9])
def test_expert_dequant_matches_pr_loader(ref, model, L):
    """NVFP4 (layers 0, 3) and MXFP8 (layer 9) experts after sanitize == the PR loader's
    gate_up_proj / down_proj (Inkling2LoopDequantizeExperts + Interleave(dim=1)), bit-exact."""
    sw = model.layers[L].mlp.switch_mlp
    gu = np.concatenate([np.array(sw.gate_proj.weight), np.array(sw.up_proj.weight)], axis=1)
    assert np.array_equal(gu, ref[f"deq/L{L}.gate_up_proj"])
    assert np.array_equal(np.array(sw.down_proj.weight), ref[f"deq/L{L}.down_proj"])


def _nan_eq(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))


def test_nvfp4_dequant_exhaustive_bit_exact(ref):
    """All 256 code bytes (both nibbles) x all 256 e4m3 scale bytes x 5 expert factors, vs the
    PR's Inkling2LoopDequantizeExperts, fp32 and bf16 outputs."""
    codes = np.tile(np.arange(256, dtype=np.uint8), (256, 1))[None]
    sb = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 32, axis=1)[None]
    amax = ref["op/nvfp4/amax"]
    n = 0
    for i, a in enumerate(amax):
        for dt, tag in ((mx.float32, "float32"), (mx.bfloat16, "bfloat16")):
            got = np.array(dequantize_nvfp4(mx.array(codes), mx.array(sb), mx.array(np.float32([a])),
                                            mx.array(np.float32([2688.0])), dtype=dt).astype(mx.float32))
            r = ref[f"op/nvfp4/a{i}/{tag}"]
            assert _nan_eq(got, r).all(), (a, tag, int((~_nan_eq(got, r)).sum()))
            n += got.size
    print(f"  NVFP4 dequant: {n} values bit-exact vs the PR op (incl. NaN scale bytes 0x7F/0xFF)")


def test_mxfp8_loop_semantics_bit_exact(ref):
    """Mini's MXFP8 path: 2**(byte-127) on the raw byte (byte 255 = inf, PR op)."""
    codes = np.tile(np.arange(256, dtype=np.uint8), (256, 1))[None]
    sb = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 8, axis=1)[None]
    for dt, tag in ((mx.float32, "float32"), (mx.bfloat16, "bfloat16")):
        got = np.array(dequantize_mxfp8(mx.array(codes), mx.array(sb), dtype=dt, scale255="inf").astype(mx.float32))
        assert _nan_eq(got, ref[f"op/mxfp8/{tag}"]).all(), tag
        nan_mode = np.array(dequantize_mxfp8(mx.array(codes), mx.array(sb), dtype=dt).astype(mx.float32))
        assert not _nan_eq(nan_mode, ref[f"op/mxfp8/{tag}"])[0, 255].all()   # Small's mode differs at 255


def test_native_nvfp4_representation(ref):
    """MLX mode='nvfp4' holds the checkpoint's codes + e4m3 scales verbatim; with
    global_scale = amax its dequant is e2m1 * (s * (amax/2688)) vs the PR's
    (e2m1 * s) * (amax/2688): <= 1 fp32 ulp apart, not always bit-identical."""
    codes = np.tile(np.arange(256, dtype=np.uint8), (256, 1))[None]
    sb = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 32, axis=1)[None]
    amax = ref["op/nvfp4/amax"]
    worst, frac = 0, []
    for i, a in enumerate(amax):
        w, s, gs = nvfp4_native(mx.array(codes), mx.array(sb), mx.array(np.float32([a])), mx.array(np.float32([2688.0])))
        nat = np.array(mx.dequantize(w[0], s[0], group_size=16, bits=4, mode="nvfp4", global_scale=gs[0],
                                     dtype=mx.float32, stream=mx.cpu))
        r = ref[f"op/nvfp4/a{i}/float32"][0]
        ok = np.isfinite(r) & (r != 0)
        d = np.abs(nat[ok].view(np.int32).astype(np.int64) - r[ok].view(np.int32).astype(np.int64))
        worst = max(worst, int(d.max()))
        frac.append(float((d > 0).mean()))
    print(f"  native nvfp4 + global_scale: max {worst} fp32 ulp from the PR op; differing fraction "
          f"{min(frac):.3f}..{max(frac):.3f}")
    assert worst <= 1


def test_native_nvfp4_gather_qmm_per_expert_global_scale():
    """Per-expert global scales need gather_qmm(global_scale=[E]) (MLX >= 0.32)."""
    rng = np.random.default_rng(0)
    E, R, C = 3, 32, 64
    codes = rng.integers(0, 256, (E, R, C // 2), dtype=np.uint8)
    sb = rng.integers(0x30, 0x50, (E, R, C // 16), dtype=np.uint8)
    amax = rng.uniform(0.1, 0.6, E).astype(np.float32)
    w, s, gs = nvfp4_native(mx.array(codes), mx.array(sb), mx.array(amax), mx.array(np.float32([2688.0])))
    x = mx.random.normal((5, 1, 1, C))
    idx = mx.array([[0], [1], [2], [1], [0]])
    try:
        y = mx.gather_qmm(x, w, s, rhs_indices=idx, transpose=True, group_size=16, bits=4, mode="nvfp4",
                          global_scale=gs, stream=mx.gpu)          # global_scale: GPU only (0.32.4)
        mx.eval(y)
    except (TypeError, ValueError) as e:
        pytest.skip(f"MLX {mx.__version__}: gather_qmm has no per-expert global_scale ({str(e)[:80]})")
    dense = dequantize_nvfp4(mx.array(codes), mx.array(sb), mx.array(amax), mx.array(np.float32([2688.0])),
                             dtype=mx.float32)
    ref = np.stack([np.array(x[t, 0, 0]) @ np.array(dense[int(idx[t, 0])]).T for t in range(5)])
    r = rel(np.array(y).reshape(5, R), ref)
    print(f"  gather_qmm nvfp4 + per-expert global_scale vs dense PR-dequant matmul: relL2 {r:.2e}")
    assert r < 1e-5


# ── submodules vs the PR ───────────────────────────────────────────────────

def test_message_gates(ref, model):
    names = sorted({k[4:].split("/")[0] for k in ref.files if "_gate#" in k})
    assert len(names) == 4 * 4 * 2      # 4 captured loop layers x 4 gates x passes 2,3
    for n in names:
        L = int(n[1:].split(".")[0])
        gate = getattr(model.layers[L], n.split(".")[1].split("#")[0].replace("_gate", "_message_gate"))
        check(f"{n} message gate", gate(cap(ref, n + "/h"), cap(ref, n + "/msg")), ref["cap/" + n + "/out"])


def test_message_input(ref, model):
    names = calls(ref, "message_input")
    assert len(names) == 2 * 6
    for n in names:
        idx = int(ref["cap/" + n + "/idx"])
        out = model.model.message_input(blocks(ref, n + "/block_states"), cap(ref, n + "/partial"), idx)
        check(f"{n} (loop layer {idx}, {ref['cap/' + n + '/block_states'].shape[2] + 1} sources)", out,
              ref["cap/" + n + "/out"])


@pytest.mark.parametrize("L", [0, 1, 2, 3, 4, 7, 8, 9])
def test_decoder_layer_every_call(ref, model, L):
    for n in calls(ref, f"L{L}"):
        msgs = cap(ref, n + "/messages") if f"cap/{n}/messages" in ref.files else None
        out = model.layers[L](cap(ref, n + "/hidden_states"), blocks(ref, n + "/block_states"), messages=msgs)
        kind = ("loop " if model.layers[L].is_loop_layer else "") + ("sliding" if model.layers[L].is_sliding else "full")
        check(f"{n} decoder layer ({kind}{', messages' if msgs is not None else ''})", out, ref["cap/" + n + "/out"])


@pytest.mark.parametrize("L", [2, 3, 7])
def test_loop_attention_with_gated_kv(ref, model, L):
    for n in calls(ref, f"L{L}.attn"):
        args = [cap(ref, n + "/hidden_states")]
        if f"cap/{n}/key_hidden_states" in ref.files:
            args += [cap(ref, n + "/key_hidden_states"), cap(ref, n + "/value_hidden_states")]
        check(f"{n} attention ({len(args)} input streams)", model.layers[L].self_attn(*args), ref["cap/" + n + "/out"])


@pytest.mark.parametrize("n", ["L3.router#0", "L3.router#1", "L3.router#2", "L9.router#0"])
def test_router_and_experts(ref, model, n):
    L = int(n[1])
    mlp = model.layers[L].mlp
    logits, inds, w = mlp.gate(cap(ref, n + "/in"))
    o = np.argsort(np.array(inds), -1)
    assert np.array_equal(np.take_along_axis(np.array(inds), o, -1), ref["cap/" + n + "/indices"])
    check(f"{n} router logits", logits, ref["cap/" + n + "/logits"])
    check(f"{n} router weights", np.take_along_axis(np.array(w), o, -1), ref["cap/" + n + "/weights"])
    e = n.replace("router", "experts")
    y = mlp.switch_mlp(cap(ref, e + "/hidden"), cap(ref, e + "/indices").astype(mx.int32))
    y = (y.astype(mx.float32) * cap(ref, e + "/weights")[..., None]).sum(-2)
    check(f"{e} ({'MXFP8' if L == 9 else 'NVFP4'} experts)", y, ref["cap/" + e + "/out"])


# ── full model ─────────────────────────────────────────────────────────────

def test_full_model_logits_3_passes(ref, model):
    ids = mx.array(ref["text/input_ids"])
    lg = np.array(model(ids))
    assert lg.shape == (2, 47, 90)
    check_vs_fp64("full model logits (3 passes, B=2, T=47)", lg, ref["text/logits"], ref["text/logits64"])
    top = (lg.argmax(-1) == ref["text/logits64"].argmax(-1)).mean()
    top32 = (ref["text/logits"].argmax(-1) == ref["text/logits64"].argmax(-1)).mean()
    print(f"  top-1 agreement with fp64: MLX {top:.4f}, torch32 {top32:.4f}")
    assert top >= top32 - 1 / lg[..., 0].size
    # non-vacuous: one pass is far away
    assert rel(ref["text/logits_1pass"], ref["text/logits64"]) > 100 * rel(lg, ref["text/logits64"])


def test_chain_every_layer_call_vs_fp64(ref, model):
    capd = {}
    model.model(mx.array(ref["text/input_ids"]), capture=capd)
    a = model.args
    for (L, p), h in capd.items():
        k = f"L{L}#{p if a.is_loop_layer(L) else 0}"
        if f"cap64/{k}/out" in ref.files:
            check_vs_fp64(f"chain {k}", np.array(h), ref[f"cap/{k}/out"], ref[f"cap64/{k}/out"])


def test_multimodal_logits(ref, model):
    lg = model(mx.array(ref["mm/input_ids"]), pixel_values=mx.array(ref["mm/pixel_values"]),
               image_grid_thw=ref["mm/image_grid_thw"])
    r = rel(np.array(lg), ref["mm/logits"])
    print(f"  multimodal logits relL2 vs torch32 {r:.3e}")
    assert r < 5e-4


# ── cache ──────────────────────────────────────────────────────────────────

def run_sched(model, ids, sched, step=4, check=True):
    cache = model.make_cache(step=step)
    a = model.args
    outs, lo = [], 0
    for n in sched:
        outs.append(np.array(model(ids[:, lo:lo + n], cache)))
        lo += n
        if check:
            assert len(cache) == a.num_cache_layers
            for slot, c in enumerate(cache):
                assert c.seen == lo, (slot, c.seen, lo)
                src = cache[a.cache_source_layer(slot)]
                assert c.window == src.window
                if c.window is not None:
                    assert c.count <= c.window - 1 + max(n, step)
                    assert c.keys.shape[2] <= c.window - 1 + max(n, step) + step
                if slot >= a.num_hidden_layers:          # per-pass copy: own state, not the source's
                    assert c.keys is not src.keys
                    assert not np.array_equal(np.array(c.keys[..., :c.count, :]), np.array(src.keys[..., :src.count, :]))
                    assert not np.array_equal(np.array(c.conv_state(3)), np.array(src.conv_state(3)))
    return np.concatenate(outs, axis=1), cache


def test_prefill_then_decode(ref, model):
    got, _ = run_sched(model, mx.array(ref["text/input_ids"]), [17] + [1] * 30)
    check_vs_fp64("prefill 17 + 30 decode", got, ref["text/logits"], ref["text/logits64"])


@pytest.mark.parametrize("sched", [[5] * 9 + [2], [10] * 4 + [7], [13, 1, 9, 2, 22], [1] * 47],
                         ids=lambda s: "-".join(map(str, s[:5])))
def test_chunked_prefill(ref, model, sched):
    got, _ = run_sched(model, mx.array(ref["text/input_ids"]), sched)
    check_vs_fp64(f"chunked {sched[:5]}", got, ref["text/logits"], ref["text/logits64"])


def test_long_sequence_cached_vs_uncached(model):
    ids = mx.array(np.random.default_rng(5).integers(2, 90, (1, 131)))
    one = np.array(model(ids))
    got, _ = run_sched(model, ids, [37, 1, 1, 23, 9] + [1] * 60, check=False)
    print(f"  T=131 cached vs one-shot relL2 {rel(got, one):.3e}")
    assert rel(got, one) < 1e-4 and (got.argmax(-1) == one.argmax(-1)).mean() > 0.99


# ── mutations: each must break parity by far more than the fp64 floor ─────

def _broken(ref, model, fn, label, cached=False):
    floor = rel(ref["text/logits"], ref["text/logits64"])
    ids = mx.array(ref["text/input_ids"])
    with fn():
        lg = run_sched(model, ids, [17] + [1] * 30, check=False)[0] if cached else np.array(model(ids))
    e = rel(lg, ref["text/logits64"])
    print(f"  mutation {label:44s} relL2 {e:.3e} = {e / floor:.0f}x floor")
    assert e > 100 * floor
    # and the unmutated model is fine again
    assert rel(np.array(model(ids)), ref["text/logits64"]) <= FLOOR_X * floor


class _patch:
    def __init__(self, obj, name, value):
        self.obj, self.name, self.value = obj, name, value

    def __call__(self):
        return self

    def __enter__(self):
        self.old = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.value)

    def __exit__(self, *exc):
        setattr(self.obj, self.name, self.old)


def test_mutation_skip_message_gates(ref, model):
    orig = M.Inkling2DecoderLayer.__call__
    _broken(ref, model, _patch(M.Inkling2DecoderLayer, "__call__",
                               lambda self, h, bs, cache=None, messages=None: orig(self, h, bs, cache)),
            "skip message gates")


def test_mutation_shared_cache_across_passes(ref, model):
    a = model.args
    _broken(ref, model, _patch(a, "cache_index", lambda i, p=0: i), "one cache shared by all passes", cached=True)


def test_mutation_wrong_previous_block_slice(ref, model):
    _broken(ref, model, _patch(M.Inkling2TextModel, "_prev_block_skip", 0), "previous_block_states[n_pre:]")


def test_mutation_no_restart_from_pre_loop(ref, model):
    _broken(ref, model, _patch(M.Inkling2TextModel, "_restart_from_pre_loop", False), "passes chain instead of restart")


def test_mutation_wrong_query_merge_order(ref, model):
    q = model.model.message_input.query
    _broken(ref, model, _patch(model.model.message_input, "query", q[:, [0, 3, 1, 2]]), "query merge order q,mlp,k,v")


def test_load_inkling2_loop_bundle(ref, tmp_path):
    """load_inkling2 on native-name shards (model + drafter shard): experts dequantized layer by
    layer, message queries merged, drafter kept, logits == the in-memory model's."""
    from jang_tools.inkling2.load import load_inkling2
    meta = json.loads(bytes(ref["config_json"]).decode())
    (tmp_path / "config.json").write_text(json.dumps(meta))
    w = {k[2:]: mx.array(ref[k]) for k in ref.files if k.startswith("w/")}
    dr = set(meta["drafter_keys"])
    mx.save_safetensors(str(tmp_path / "model-00001-of-00001.safetensors"), {k: v for k, v in w.items() if k not in dr})
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), {k: w[k] for k in dr})
    m, _ = load_inkling2(tmp_path, verbose=False, dtype=None, expert_dtype=mx.float32)
    assert sorted(m.mtp_drafter.keys()) == sorted(dr)
    lg = np.array(m(mx.array(ref["text/input_ids"])))
    check_vs_fp64("load_inkling2 (loop bundle) logits", lg, ref["text/logits"], ref["text/logits64"])


# ── batched generation (jang_tools.inkling2.generate) ──────────────────────

def _gen(model, prompts, B, temperature=0.0, max_new=20, eos=1, mode="padded"):
    from jang_tools.inkling2.generate import BatchedGenerator, Row, stable_seed
    done, steps = {}, {}

    def hook(row, step, logits):
        steps.setdefault(row.meta["id"], []).append(np.array(logits))

    g = BatchedGenerator(model, batch_size=B, max_new_tokens=max_new, temperature=temperature, eos=eos,
                         prefill_chunk=7, record_opening=False, step_logits_hook=hook, mode=mode,
                         on_finish=lambda r: done.__setitem__(r.meta["id"], (list(r.gen), r.finish)))
    g.run([Row(meta={"id": f"p{i}"}, ids=p, seed=stable_seed(f"p{i}")) for i, p in enumerate(prompts)])
    return done, steps


def _prompts(ref):
    ids = ref["text/input_ids"]
    return [ids[0][:5].tolist(), ids[1][:31].tolist(), ids[0][:47].tolist(), ids[1][:13].tolist(), ids[0][3:22].tolist()]


@pytest.mark.parametrize("mode", ["padded", "rows"])
@pytest.mark.parametrize("B", [2, 3, 5])
def test_batched_greedy_equals_per_row(ref, model, B, mode):
    """Ragged continuous batching (prompts 5..47 tokens, chunked prefill of 7, B < #prompts so rows
    are admitted mid-flight) == per-row B=1 greedy, token for token.

    Logits: with 1 loop pass (no noise amplification) batched vs per-row must be fp32-exact
    (relL2 < 1e-5). With 3 passes the loop amplifies the batched-vs-B=1 matmul summation-order
    difference like any fp32 noise; two independent fp32 runs may then differ by up to 2 x the
    4 x fp64-floor allowance used everywhere else (8 x relL2(torch32, fp64))."""
    prompts = _prompts(ref)
    floor = rel(ref["text/logits"], ref["text/logits64"])
    a = model.args
    try:
        for passes, tol in ((1, 1e-5), (3, 8 * floor)):
            a.loop_num_passes = passes
            solo, solo_steps = _gen(model, prompts, 1, mode="rows")
            bat, bat_steps = _gen(model, prompts, B, mode=mode)
            worst = 0.0
            for k in solo:
                assert bat[k] == solo[k], (passes, k, bat[k], solo[k])
                for x, y in zip(bat_steps[k], solo_steps[k]):
                    worst = max(worst, rel(x, y))
            print(f"  {mode} B={B}, {passes} pass(es): {len(solo)} rows token-identical; worst per-step logits "
                  f"relL2 {worst:.2e} (tol {tol:.1e})")
            assert worst < tol
    finally:
        a.loop_num_passes = 3


def test_batched_sampling_is_batch_independent(ref, model):
    prompts = _prompts(ref)
    solo, _ = _gen(model, prompts, 1, temperature=1.0)
    bat, _ = _gen(model, prompts, 4, temperature=1.0)
    assert bat == solo
    again, _ = _gen(model, prompts, 4, temperature=1.0)
    assert again == bat
    assert len({tuple(v[0]) for v in bat.values()}) == len(bat)         # rows really sampled differently


def test_batched_decode_matches_full_forward(ref, model):
    """Batched decode logits == a full no-cache forward over prompt + generated tokens."""
    prompts = _prompts(ref)[:3]
    bat, steps = _gen(model, prompts, 3, max_new=12)
    for i, p in enumerate(prompts):
        toks, _ = bat[f"p{i}"]
        full = np.array(model(mx.array([p + toks[:-1]])))[0, len(p) - 1:]
        got = np.stack(steps[f"p{i}"])
        floor = rel(ref["text/logits"], ref["text/logits64"])
        assert rel(got, full) < 8 * floor, (rel(got, full), floor)


def test_native_quant_experts_model(ref):
    """Whole model with experts kept native (NVFP4 gather_qmm + per-expert global_scale, MXFP8
    gather_qmm) vs the fp32-dequantized model. Needs MLX >= 0.32 on the GPU."""
    meta = json.loads(bytes(ref["config_json"]).decode())
    args = ModelArgs.from_dict(meta)
    args.native_experts = True
    m = Model(args)
    sw = m.sanitize({k[2:]: mx.array(ref[k]) for k in ref.files if k.startswith("w/")})
    for k in [k for k in sw if k.startswith("mtp_drafter.")]:
        sw.pop(k)
    assert sw["model.layers.0.mlp.switch_mlp.gate_proj.weight"].dtype == mx.uint32
    m.update(tree_unflatten(list(sw.items())))
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        lg = np.array(m(mx.array(ref["text/input_ids"])))
    except (TypeError, ValueError, RuntimeError) as e:
        pytest.skip(f"MLX {mx.__version__}: native nvfp4 gather_qmm with global_scale unavailable ({str(e)[:80]})")
    finally:
        mx.set_default_device(prev)
    check_vs_fp64("native NVFP4/MXFP8 experts (gather_qmm) logits", lg, ref["text/logits"], ref["text/logits64"])
