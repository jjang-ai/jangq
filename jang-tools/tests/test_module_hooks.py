"""Calibration hooks on MLX modules must see the inputs of a real forward pass."""

import json
import sys
import types

import numpy as np
import pytest
from safetensors.numpy import load_file

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from jang_tools import calibrate, routing_profile
from jang_tools.module_hooks import watch_module_calls

VOCAB, HIDDEN, EXPERTS, TOP_K = 32, 64, 4, 2


class Tokenizer:
    def encode(self, text):
        return [ord(c) % VOCAB for c in text]


class PickingGate(nn.Module):
    """Returns (experts, scores), like DeepSeek's gate."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(HIDDEN, EXPERTS, bias=False)

    def __call__(self, x):
        scores = self.proj(x)
        return mx.argpartition(-scores, kth=TOP_K - 1, axis=-1)[..., :TOP_K], scores


class MoE(nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.gate = gate

    def __call__(self, x):
        return x


class Layer(nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.up_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.mlp = MoE(gate)

    def __call__(self, x):
        return self.mlp(self.up_proj(x))


class Model(nn.Module):
    def __init__(self, gate=PickingGate):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.layers = [Layer(gate()) for _ in range(2)]

    def __call__(self, ids):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x)
        return x


def _model_dir(path):
    path.mkdir()
    config = {"model_type": "llama", "hidden_size": HIDDEN, "num_hidden_layers": 2, "n_routed_experts": EXPERTS,
              "num_experts_per_tok": TOP_K}
    (path / "config.json").write_text(json.dumps(config))
    return path


def _fake_mlx_lm(monkeypatch, model):
    load = lambda path: (model, Tokenizer())  # noqa: E731
    utils = types.ModuleType("mlx_lm.utils")
    utils.load = load
    package = types.ModuleType("mlx_lm")
    package.load, package.utils = load, utils
    monkeypatch.setitem(sys.modules, "mlx_lm", package)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)


def test_only_watched_modules_report_and_hooks_come_off():
    before = nn.Linear.__call__
    watched, other = nn.Linear(4, 4), nn.Linear(4, 4)
    seen = []
    remove = watch_module_calls([(watched, seen.append)])
    x = mx.ones((1, 4))
    watched(x), other(x)
    assert len(seen) == 1
    remove()
    watched(x)
    assert len(seen) == 1 and nn.Linear.__call__ is before


def test_subclass_without_its_own_call_reports_once():
    class Child(nn.Linear):
        pass

    child, parent, seen = Child(4, 4), nn.Linear(4, 4), []
    remove = watch_module_calls([(child, lambda x: seen.append("child")), (parent, lambda x: seen.append("parent"))])
    child(mx.ones((1, 4))), parent(mx.ones((1, 4)))
    remove()
    assert seen == ["child", "parent"] and "__call__" not in vars(Child)


def test_mlx_calibration_saves_stats_and_hessians(tmp_path, monkeypatch):
    model = Model()
    _fake_mlx_lm(monkeypatch, model)
    src = _model_dir(tmp_path / "src")
    texts = ["hello world", "abc"]
    importance = calibrate.calibrate_with_activations(
        src, calibration_data=texts, backend="mlx", output_path=tmp_path / "imatrix.safetensors",
        stats_output_path=tmp_path / "stats.safetensors", hessians_output_dir=tmp_path / "hessians",
    )
    # What layer 0's up_proj really reads
    x = np.concatenate([np.array(model.embed(mx.array(Tokenizer().encode(t)))) for t in texts])
    stats = load_file(str(tmp_path / "stats.safetensors"))
    absmax = next(v for k, v in stats.items() if k.startswith("layers.0.up_proj") and "max" in k)
    np.testing.assert_allclose(absmax, np.abs(x).max(0), rtol=1e-5)
    assert any((tmp_path / "hessians").iterdir())
    np.testing.assert_allclose(
        importance[f"layers.0.up_proj{calibrate.ACT_NORMS_SUFFIX}"], np.sqrt((x**2).mean(0)), rtol=1e-4
    )


def test_awq_capture_records_its_modules(tmp_path, monkeypatch):
    from jang_tools import awq_capture

    model = Model()
    monkeypatch.setattr(awq_capture, "TurboQuantLinear", nn.Linear)
    stats, remove = awq_capture._register_hooks(model)
    x = mx.random.normal((3, HIDDEN))
    model.layers[0](x)
    remove()
    np.testing.assert_allclose(np.array(stats["layers.0.up_proj"]), np.abs(np.array(x)).max(0), rtol=1e-6)


def test_routing_profile_counts_every_token(tmp_path, monkeypatch):
    _fake_mlx_lm(monkeypatch, Model())
    src = _model_dir(tmp_path / "src")
    texts = ["hello world", "abc"]
    result = routing_profile.collect_routing_profile(src, calibration_data=texts)
    assert result["n_calibration_tokens"] == 2 * sum(map(len, texts))  # two MoE layers
    frequency = load_file(result["file"])["routing.frequency"]
    np.testing.assert_allclose(frequency.sum(1), 1.0, rtol=1e-5)


def _record_routing(moe, *args, **kwargs):
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=moe)])
    info, remove = routing_profile._find_and_patch_moe_layers(model)
    try:
        moe(*args, **kwargs)
    finally:
        remove()
    (captured,) = info[0]["captured"]
    return captured


def test_routing_follows_the_selection_bias():
    pytest.importorskip("mlx_lm")
    from jang_tools.glm5_next.modeling import Glm5Args, MoEBlock

    moe = MoEBlock(Glm5Args(hidden_size=HIDDEN, moe_intermediate_size=HIDDEN, n_routed_experts=EXPERTS,
                            num_experts_per_tok=TOP_K, n_shared_experts=1))
    moe.e_score_correction_bias = mx.array([0.0, 9.0, 0.0, 9.0])
    x = mx.random.normal((1, 5, HIDDEN))
    np.testing.assert_array_equal(np.sort(_record_routing(moe, x), -1), np.tile([1, 3], (1, 5, 1)))


def test_routing_of_a_hash_routed_layer():
    pytest.importorskip("mlx_lm")
    from jang_tools.dsv4.mlx_model import ModelArgs, MoE as DeepseekMoE

    args = ModelArgs(vocab_size=VOCAB, hidden_size=HIDDEN, moe_intermediate_size=HIDDEN, n_routed_experts=EXPERTS,
                     n_shared_experts=1, num_experts_per_tok=TOP_K, num_hash_layers=1)
    moe = DeepseekMoE(args, 0)
    table = np.random.default_rng(0).integers(0, EXPERTS, (VOCAB, TOP_K)).astype(np.int32)
    moe.gate.tid2eid = mx.array(table)
    ids = mx.array([[3, 1, 4, 1, 5]])
    got = _record_routing(moe, mx.random.normal((1, 5, HIDDEN)), input_ids=ids)
    np.testing.assert_array_equal(got, table[np.array(ids)])
