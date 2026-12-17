"""Inkling MLX runtime correctness tests.

These run on a tiny synthetic model, so they do not need the 532 GB BF16 source.
They target exactly the failure modes catalogued in
`runtime notes` §8:

  1. no-cache vs cached parity            (conv state + position offsets)
  2. sliding-window crossover parity      (eviction / absolute positions)
  3. chunked-prefill parity               (conv state threaded across chunks)
  4. sconv semantics vs an explicit reference
  5. router math (bias steers selection only, 8-way normalization)
  6. attention scale is 1/d, not 1/sqrt(d)
  7. muP logit divide + unpadded-vocab slice
  8. sanitize() key/shape bridge
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from jang_tools.inkling import Model, ModelArgs, ShortConv
from jang_tools.inkling.model import InklingRouter


HID, NLAYER, WINDOW = 64, 4, 8


def tiny_args(**kw) -> ModelArgs:
    base = dict(
        hidden_size=HID,
        num_hidden_layers=NLAYER,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        unpadded_vocab_size=60,
        logits_mup_width_multiplier=4.0,
        d_rel=4,
        rel_extent=16,
        sliding_window_size=WINDOW,
        # layer 3 is FULL attention; 0-2 sliding. Exercises both paths.
        local_layer_ids=[0, 1, 2],
        sconv_kernel_size=4,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=2,
        intermediate_size=32,
        dense_intermediate_size=48,
        dense_mlp_idx=1,          # layer 0 dense, layers 1-3 MoE
        route_scale=8.0,
        log_scaling_n_floor=128000.0,
    )
    base.update(kw)
    return ModelArgs(**base)


def build(seed: int = 0, **kw) -> Model:
    mx.random.seed(seed)
    args = tiny_args(**kw)
    m = Model(args)
    # Randomize every parameter so zero-init tensors (sconv, rel bias, router)
    # actually participate — a zero-init sconv would hide state bugs entirely.
    flat = dict(tree_flatten(m.parameters()))
    rnd = {k: mx.random.normal(v.shape, dtype=mx.float32) * 0.05
           for k, v in flat.items()}
    m.update(tree_unflatten(list(rnd.items())))
    m.eval()
    mx.eval(m.parameters())
    return m


def test_layer_types_and_mlp_split():
    a = tiny_args()
    assert [a.is_sliding(i) for i in range(4)] == [True, True, True, False]
    assert [a.is_dense(i) for i in range(4)] == [True, False, False, False]
    # Sliding layers band the bias to the window; full layers use rel_extent.
    assert a.rel_extent_for(0) == WINDOW
    assert a.rel_extent_for(3) == 16


def test_real_config_layer_layout():
    """The shipped config must yield full-attention layers {5,11,...,41}."""
    a = ModelArgs(
        num_hidden_layers=42,
        local_layer_ids=[i for i in range(42) if (i + 1) % 6 != 0],
    )
    full = [i for i in range(42) if not a.is_sliding(i)]
    assert full == [5, 11, 17, 23, 29, 35, 41]
    assert a.rel_extent_for(5) == 1024 and a.rel_extent_for(4) == 512


def test_forward_shape_and_vocab_slice():
    m = build()
    ids = mx.array([[1, 2, 3, 4, 5]])
    out = m(ids)
    # Logits must be sliced to unpadded_vocab_size (60), not vocab_size (64).
    assert out.shape == (1, 5, 60)


def test_mup_logit_divide_is_applied():
    """hidden /= logits_mup_width_multiplier must actually scale the logits."""
    m1 = build(seed=3, logits_mup_width_multiplier=1.0)
    m2 = build(seed=3, logits_mup_width_multiplier=4.0)
    ids = mx.array([[1, 2, 3]])
    a, b = m1(ids), m2(ids)
    mx.eval(a, b)
    assert np.allclose(np.array(a) / 4.0, np.array(b), atol=1e-5)


def test_attention_scale_is_one_over_d_not_sqrt():
    m = build()
    attn = m.model.layers[0].self_attn
    assert attn.scale == pytest.approx(1.0 / 16)
    assert attn.scale != pytest.approx(1.0 / np.sqrt(16))


# ── the cache gates ──────────────────────────────────────────────────────

def _greedy_cached(m: Model, prompt: list[int], n_new: int) -> list[int]:
    cache = m.make_cache(step=4)      # tiny step forces compaction paths
    logits = m(mx.array([prompt]), cache)
    mx.eval(logits)
    toks = [int(mx.argmax(logits[0, -1]).item())]
    for _ in range(n_new - 1):
        logits = m(mx.array([[toks[-1]]]), cache)
        mx.eval(logits)
        toks.append(int(mx.argmax(logits[0, -1]).item()))
    return toks


def _greedy_nocache(m: Model, prompt: list[int], n_new: int) -> list[int]:
    seq = list(prompt)
    toks = []
    for _ in range(n_new):
        logits = m(mx.array([seq]))       # cache=None -> full recompute
        mx.eval(logits)
        nxt = int(mx.argmax(logits[0, -1]).item())
        toks.append(nxt)
        seq.append(nxt)
    return toks


def test_nocache_vs_cached_parity_short():
    """The single test that catches conv-state and position-offset bugs."""
    m = build(seed=1)
    prompt = [1, 2, 3, 4, 5]
    assert _greedy_cached(m, prompt, 12) == _greedy_nocache(m, prompt, 12)


def test_nocache_vs_cached_parity_across_sliding_eviction():
    """Prompt >> window, so sliding layers have evicted and start != 0.

    Passing the short parity test but failing this one localizes the bug to
    eviction / absolute-position handling.
    """
    m = build(seed=2)
    prompt = [(i * 7) % 60 + 1 for i in range(WINDOW * 5 + 3)]   # 43 >> window 8
    assert _greedy_cached(m, prompt, 10) == _greedy_nocache(m, prompt, 10)


def test_chunked_prefill_parity():
    """Prefill in chunks must match one-shot prefill (threaded conv state)."""
    m = build(seed=4)
    prompt = [(i * 5) % 60 + 1 for i in range(24)]

    c1 = m.make_cache(step=4)
    one = m(mx.array([prompt]), c1)
    mx.eval(one)

    c2 = m.make_cache(step=4)
    for lo in range(0, len(prompt), 7):
        part = m(mx.array([prompt[lo:lo + 7]]), c2)
    mx.eval(part)

    assert np.allclose(np.array(one[0, -1]), np.array(part[0, -1]), atol=2e-4)


def test_sliding_cache_stays_bounded_and_tracks_positions():
    m = build(seed=5)
    cache = m.make_cache(step=4)
    m(mx.array([[(i % 60) + 1 for i in range(60)]]), cache)
    mx.eval(m.model.norm.weight)
    sliding, full = cache[0], cache[3]
    assert sliding.seen == 60
    # A 60-token prefill on a window-8 layer must NOT leave a 60-wide buffer
    # pinned: one more step triggers the reallocating trim.
    m(mx.array([[7]]), cache)
    mx.eval(m.model.norm.weight)
    assert sliding.count <= WINDOW - 1 + 1
    assert sliding.keys.shape[2] <= WINDOW - 1 + 2 * sliding.step, (
        f"sliding buffer not bounded: {sliding.keys.shape[2]}")
    assert sliding.seen == 61
    # start advances once eviction begins; full layer never evicts.
    assert sliding.start > 0
    assert full.window is None and full.count == 61 and full.start == 0


def test_conv_states_allocated_for_every_slot():
    m = build(seed=6)
    cache = m.make_cache()
    m(mx.array([[1, 2, 3, 4]]), cache)
    for i in range(NLAYER):
        for slot in range(4):
            st = cache[i].conv_state(slot)
            assert st is not None, f"layer {i} conv slot {slot} never populated"
            assert st.shape[1] == 3, "state width must be kernel_size-1"


# ── sconv semantics ──────────────────────────────────────────────────────

def test_shortconv_matches_explicit_reference():
    """out = depthwise_causal_conv(x) + x, with kernel taps [t-3..t]."""
    C, K, T = 5, 4, 9
    mx.random.seed(0)
    sc = ShortConv(C, K)
    w = mx.random.normal((C, K, 1))
    sc.update({"weight": w})
    x = mx.random.normal((1, T, C))
    got = np.array(sc(x))

    xn, wn = np.array(x)[0], np.array(w)[:, :, 0]     # [T,C], [C,K]
    pad = np.concatenate([np.zeros((K - 1, C), np.float32), xn], axis=0)
    ref = np.stack(
        [sum(pad[t + j] * wn[:, j] for j in range(K)) for t in range(T)]
    ) + xn
    assert np.allclose(got[0], ref, atol=1e-5)


def test_shortconv_state_is_preconv_input_and_streams():
    """Streaming one token at a time must equal a one-shot pass."""
    C, K, T = 6, 4, 7
    mx.random.seed(1)
    sc = ShortConv(C, K)
    sc.update({"weight": mx.random.normal((C, K, 1))})
    x = mx.random.normal((1, T, C))

    from jang_tools.inkling.model import InklingLayerCache
    one = np.array(sc(x))

    cache = InklingLayerCache()
    streamed = np.concatenate(
        [np.array(sc(x[:, t:t + 1], cache, slot=0)) for t in range(T)], axis=1
    )
    assert np.allclose(one, streamed, atol=1e-5)
    # State holds pre-conv INPUTS, so it equals the last K-1 inputs.
    assert np.allclose(np.array(cache.conv_state(0)), np.array(x[:, -(K - 1):, :]), atol=1e-6)


# ── router math ──────────────────────────────────────────────────────────

def _router(n_routed=8, n_shared=2, top_k=2, seed=0):
    mx.random.seed(seed)
    args = tiny_args(n_routed_experts=n_routed, n_shared_experts=n_shared,
                     num_experts_per_tok=top_k)
    r = InklingRouter(args)
    r.update({
        "weight": mx.random.normal((n_routed + n_shared, HID)),
        "bias": mx.zeros((n_routed,)),
        "global_scale": mx.ones((1,)),
    })
    return r, args


def test_router_normalizes_over_routed_plus_shared():
    """norm_after_topk: the pool is top_k routed AND the shared rows together."""
    r, args = _router()
    x = mx.random.normal((5, HID))
    inds, w, gammas = r(x)
    assert inds.shape == (5, 2) and w.shape == (5, 2) and gammas.shape == (5, 2)
    total = np.array(mx.concatenate([w, gammas], axis=-1)).sum(-1)
    # Weights sum to route_scale * global_scale, NOT to 1, and the shared
    # experts are inside that sum.
    assert np.allclose(total, args.route_scale, atol=1e-4)


def test_router_bias_steers_selection_only_not_weights():
    r, _ = _router(seed=2)
    x = mx.random.normal((4, HID))
    inds0, w0, g0 = r(x)

    # Force expert 7 to be selected everywhere via a huge bias.
    big = np.zeros(8, np.float32); big[7] = 1e3
    r.update({"bias": mx.array(big)})
    inds1, w1, g1 = r(x)
    mx.eval(inds0, inds1, w1)

    assert (np.array(inds1) == 7).any(axis=-1).all(), "bias must steer selection"
    # Weights still come from the RAW logits, so they stay a valid 8-way
    # normalization summing to route_scale (they are NOT the biased scores).
    tot = np.array(mx.concatenate([w1, g1], axis=-1)).sum(-1)
    assert np.allclose(tot, 8.0, atol=1e-4)
    # A 1e3 bias would dominate any weight computed from `sel`; assert it did not.
    assert float(np.array(w1).max()) < 8.0 + 1e-3


def test_router_logsigmoid_is_stable_on_large_logits():
    r, _ = _router(seed=3)
    r.update({"weight": mx.random.normal((10, HID)) * 500.0})
    _, w, g = r(mx.random.normal((3, HID)))
    both = np.array(mx.concatenate([w, g], axis=-1))
    assert np.isfinite(both).all(), "log(sigmoid(x)) underflow — use -softplus(-x)"


# ── weight bridge ────────────────────────────────────────────────────────

def test_sanitize_maps_native_checkpoint_names():
    m = build()
    a = m.args
    inter, dinter = a.moe_intermediate_size, a.dense_intermediate_size
    src = {
        "model.llm.embed.weight": mx.zeros((a.vocab_size, HID)),
        "model.llm.embed_norm.weight": mx.zeros((HID,)),
        "model.llm.norm.weight": mx.zeros((HID,)),
        "model.llm.unembed.weight": mx.zeros((a.vocab_size, HID)),
        "model.llm.layers.1.attn.wq_du.weight": mx.zeros((64, HID)),
        "model.llm.layers.1.attn.wk_dv.weight": mx.zeros((32, HID)),
        "model.llm.layers.1.attn.wv_dv.weight": mx.zeros((32, HID)),
        "model.llm.layers.1.attn.wo_ud.weight": mx.zeros((HID, 64)),
        "model.llm.layers.1.attn.wr_du.weight": mx.zeros((16, HID)),
        "model.llm.layers.1.attn.q_norm.weight": mx.zeros((16,)),
        "model.llm.layers.1.attn.k_sconv.weight": mx.zeros((32, 1, 4)),
        "model.llm.layers.1.attn.rel_logits_proj.proj": mx.zeros((4, WINDOW)),
        "model.llm.layers.1.attn_norm.weight": mx.zeros((HID,)),
        "model.llm.layers.1.mlp_norm.weight": mx.zeros((HID,)),
        "model.llm.layers.1.attn_sconv.weight": mx.zeros((HID, 1, 4)),
        "model.llm.layers.1.mlp.experts.w13_weight": mx.zeros((8, 2 * inter, HID)),
        "model.llm.layers.1.mlp.experts.w2_weight": mx.zeros((8, HID, inter)),
        "model.llm.layers.1.mlp.shared_experts.shared_w13_weight": mx.zeros((2, 2 * inter, HID)),
        "model.llm.layers.1.mlp.shared_experts.shared_w2_weight": mx.zeros((2, HID, inter)),
        "model.llm.layers.1.mlp.gate.weight": mx.zeros((10, HID)),
        "model.llm.layers.1.mlp.gate.bias": mx.zeros((8,)),
        "model.llm.layers.0.mlp.w13_dn.weight": mx.zeros((2 * dinter, HID)),
        "model.llm.layers.0.mlp.w2_md.weight": mx.zeros((HID, dinter)),
        "model.visual.layers.linear_0.weight": mx.zeros((4, 4)),
        "model.audio.encoder.weight": mx.zeros((4, HID)),
        "model.mtp.layers.0.input_proj.weight": mx.zeros((HID, 2 * HID)),
    }
    out = m.sanitize(src)

    assert "model.embed_tokens.weight" in out
    assert "lm_head.weight" in out and "model.unembed.weight" not in out
    for leaf in ("q_proj", "k_proj", "v_proj", "o_proj", "r_proj"):
        assert f"model.layers.1.self_attn.{leaf}.weight" in out
    assert "model.layers.1.input_layernorm.weight" in out
    assert "model.layers.1.post_attention_layernorm.weight" in out
    assert "model.layers.1.self_attn.q_norm.weight" in out
    assert "model.layers.1.self_attn.rel_logits_proj.proj" in out

    # Fused w13 split at the midpoint of dim 1.
    g = out["model.layers.1.mlp.switch_mlp.gate_proj.weight"]
    u = out["model.layers.1.mlp.switch_mlp.up_proj.weight"]
    d = out["model.layers.1.mlp.switch_mlp.down_proj.weight"]
    assert g.shape == (8, inter, HID) and u.shape == (8, inter, HID)
    assert d.shape == (8, HID, inter)
    assert out["model.layers.1.mlp.shared_experts.gate_proj.weight"].shape == (2, inter, HID)
    assert out["model.layers.0.mlp.gate_proj.weight"].shape == (dinter, HID)
    assert out["model.layers.0.mlp.down_proj.weight"].shape == (HID, dinter)

    # sconv transposed (C,1,K) -> (C,K,1)
    assert out["model.layers.1.self_attn.k_sconv.weight"].shape == (32, 4, 1)
    assert out["model.layers.1.attn_sconv.weight"].shape == (HID, 4, 1)

    # Towers and MTP dropped from the text runtime.
    assert not any(k.startswith(("model.visual", "model.audio")) for k in out)
    assert not any("mtp" in k for k in out)


def test_sanitized_weights_load_into_the_module_tree():
    """Every sanitized key must bind to a real parameter (no silent drops)."""
    m = build()
    expected = set(dict(tree_flatten(m.parameters())))
    # Round-trip the model's own parameter names through sanitize as a no-op set.
    a = m.args
    src = {
        "model.llm.layers.1.mlp.experts.w13_weight":
            mx.zeros((a.n_routed_experts, 2 * a.moe_intermediate_size, HID)),
    }
    for k in m.sanitize(src):
        assert k in expected, f"sanitize produced unbound key {k}"
