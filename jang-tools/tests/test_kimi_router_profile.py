"""Kimi routing statistics must describe the choices each layer actually made."""
import numpy as np
import pytest

from jang_tools.kimi_prune.profile import _hook_routers


def test_profile_two_deepseek_routers(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    ds = pytest.importorskip("mlx_lm.models.deepseek_v3")
    # Restore the class even if an older hook fails in the first forward pass.
    monkeypatch.setattr(ds.DeepseekV3MoE, "__call__", ds.DeepseekV3MoE.__call__)
    cfg = ds.ModelArgs(hidden_size=64, moe_intermediate_size=64, n_shared_experts=1,
                       n_routed_experts=4, num_experts_per_tok=2, routed_scaling_factor=2.5)
    model = nn.Module()
    model.layers = [nn.Linear(64, 64), ds.DeepseekV3MoE(cfg), ds.DeepseekV3MoE(cfg)]
    x = mx.ones((1, 3, 64))
    expected = {}
    for i, layer in enumerate(model.layers[1:], 1):
        layer.gate.weight = mx.broadcast_to(mx.arange(4)[:, None] / 64, (4, 64))
        bias = [1, 1, 0, 0] if i == 1 else [0, 0, 1, 1]
        layer.gate.e_score_correction_bias = mx.array(bias, dtype=mx.float32)
        expected[i] = layer(x), layer.gate(x)

    stats = _hook_routers(model)
    for i, layer in enumerate(model.layers[1:], 1):
        y, (ids, scores) = expected[i]
        for _ in range(i):
            np.testing.assert_array_equal(np.asarray(layer(x)), np.asarray(y))
    ds.DeepseekV3MoE(cfg)(x)  # Another model must not contribute to this one.

    assert set(stats["layer_names"]) == {"layers.1", "layers.2"}
    for name, row in zip(stats["layer_names"], stats["layers"]):
        i = int(name.split(".")[-1])
        ids, scores = expected[i][1]
        indices = np.asarray(ids).ravel()
        mass = np.bincount(indices, weights=np.asarray(scores).ravel(), minlength=4)
        assert row["n_tokens"] == 3 * i
        np.testing.assert_array_equal(row["freq"], i * np.bincount(indices, minlength=4))
        np.testing.assert_allclose(row["weighted_freq"], i * mass, rtol=1e-6)
        coact = np.zeros((4, 4))
        for a, b in indices.reshape(-1, 2):
            coact[a, b] += i
            coact[b, a] += i
        np.testing.assert_array_equal(row["coact"], coact)


def test_profile_linear_gate_still_returns_logits():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")

    class MoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(4, 4, bias=False)
            self.gate.weight = mx.eye(4)
            self.switch_mlp = nn.Identity()
            self.top_k = 2

        def __call__(self, x):
            return self.gate(x)

    layer = MoE()
    stats = _hook_routers(layer)
    x = mx.array([[1., 2., 3., 4.]])
    np.testing.assert_array_equal(layer(x), x)
    np.testing.assert_array_equal(stats["layers"][0]["freq"], [0, 0, 1, 1])


def test_wrapped_checkpoint_profiles_the_saved_gate(tmp_path, monkeypatch):
    import json
    from dataclasses import asdict

    mx = pytest.importorskip("mlx.core")
    ds = pytest.importorskip("mlx_lm.models.deepseek_v3")
    from mlx.utils import tree_flatten
    from jang_tools.kimi_prune.int4_codec import pack_int4
    from jang_tools.kimi_prune.profile import _load_model_mlx

    cfg = ds.ModelArgs(vocab_size=32, hidden_size=64, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=2,
                       kv_lora_rank=32, q_lora_rank=32, qk_nope_head_dim=16,
                       qk_rope_head_dim=16, v_head_dim=32, moe_intermediate_size=64,
                       num_experts_per_tok=2, n_routed_experts=4)
    config = dict(model_type="kimi_k25", text_config=dict(asdict(cfg), model_type="kimi_k2"),
                  quantization_config=dict(quant_method="compressed-tensors", format="pack-quantized"))
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = ds.Model(cfg)
    gate = model.layers[0].mlp.gate
    gate.weight = mx.full((4, 64), 0.125)
    gate.e_score_correction_bias = mx.array([0., 1., 0., 1.])
    weights = {}
    for name, value in tree_flatten(model.parameters()):
        key = "language_model." + name
        if ".switch_mlp." in key:
            for i, expert in enumerate(np.asarray(value)):
                base = key.replace("switch_mlp", f"experts.{i}")
                for suffix, part in zip(("packed", "scale", "shape"), pack_int4(expert)):
                    weights[base + "_" + suffix] = mx.array(part)
        else:
            weights[key] = value
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda path: None)
    loaded, _, _ = _load_model_mlx(tmp_path)
    np.testing.assert_array_equal(loaded.layers[0].mlp.gate.weight, gate.weight)
    stats = _hook_routers(loaded)
    mx.eval(loaded(mx.array([[2, 1, 3]])))
    np.testing.assert_array_equal(stats["layers"][0]["freq"], [0, 3, 0, 3])
