from types import SimpleNamespace


def _fake_model(ratios, *, sliding_window=128):
    return SimpleNamespace(
        args=SimpleNamespace(sliding_window=sliding_window),
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(compress_ratio=ratio)
                )
                for ratio in ratios
            ]
        ),
    )


def test_dsv4_long_context_uses_swa_ring_for_zero_compression_layers(
    monkeypatch,
):
    from jang_tools.dsv4.mlx_model import DeepseekV4Cache, Model
    from mlx_lm.models.cache import RotatingKVCache

    monkeypatch.setenv("DSV4_LONG_CTX", "1")
    monkeypatch.setenv("DSV4_POOL_QUANT", "0")

    cache = Model.make_cache(_fake_model([0, 0, 4, 128, 4]))

    assert [type(layer).__name__ for layer in cache] == [
        "RotatingKVCache",
        "RotatingKVCache",
        "DeepseekV4Cache",
        "DeepseekV4Cache",
        "DeepseekV4Cache",
    ]
    assert all(
        layer.max_size == 128 and layer.keep == 0
        for layer in cache[:2]
        if isinstance(layer, RotatingKVCache)
    )
    assert all(
        isinstance(layer, DeepseekV4Cache)
        for layer in cache[2:]
    )
    assert [layer.compress_ratio for layer in cache[2:]] == [4, 128, 4]


def test_dsv4_legacy_short_mode_keeps_plain_kv_cache(monkeypatch):
    from jang_tools.dsv4.mlx_model import Model

    monkeypatch.setenv("DSV4_LONG_CTX", "0")
    monkeypatch.setenv("DSV4_POOL_QUANT", "0")

    cache = Model.make_cache(_fake_model([0, 4, 128]))

    assert [type(layer).__name__ for layer in cache] == [
        "KVCache",
        "KVCache",
        "KVCache",
    ]


def test_default_cache_matches_fresh_compressed_reads(monkeypatch):
    import mlx.core as mx
    from jang_tools.dsv4.mlx_model import Model, ModelArgs

    monkeypatch.delenv("DSV4_LONG_CTX", raising=False)
    monkeypatch.setenv("DSV4_POOL_QUANT", "0")
    mx.random.seed(7)
    model = Model(ModelArgs(
        vocab_size=96, hidden_size=64, num_hidden_layers=3,
        num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
        q_lora_rank=32, o_lora_rank=16, o_groups=2,
        n_routed_experts=4, num_experts_per_tok=2, num_hash_layers=0,
        moe_intermediate_size=32, compress_ratios=[0, 4, 128],
        index_n_heads=2, index_head_dim=16, index_topk=64,
    ))
    tokens = mx.arange(137)[None, :] % 96
    cache = model.make_cache()
    start = 0
    for end in (11, 12, 13, 128, 129, 137):
        actual = model(tokens[:, start:end], cache=cache)
        expected = model(tokens[:, :end])
        assert mx.allclose(actual, expected, atol=1e-5, rtol=1e-5), end
        start = end
