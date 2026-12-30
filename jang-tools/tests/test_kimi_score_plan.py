"""Profiles include routed layers only, in module traversal order."""
import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.kimi_prune import profile, score
from jang_tools.kimi_prune.int4_codec import pack_int4


def _profile(tmp_path, names=("model.layers.2.mlp", "model.layers.1.mlp")):
    mx = pytest.importorskip("mlx.core")
    rows = []
    for counts in ([9, 1, 8, 2], [1, 9, 2, 8]):
        rows.append(dict(freq=mx.array(counts), weighted_freq=mx.array(counts),
                         coact=mx.zeros((4, 4)), energy=mx.zeros(4), n_tokens=10))
    path = tmp_path / "profile.safetensors"
    profile._save_profile(dict(layer_names=names, layers=rows, topk=2, n_experts=4), path, {}, {})
    return path


def test_score_then_prune_after_dense_layer(tmp_path):
    pytest.importorskip("torch")
    from jang_tools.kimi_prune.prune import execute

    plan = score.plan_prune(_profile(tmp_path), 0.5, False, 1, 4)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    cfg = dict(num_hidden_layers=3, first_k_dense_replace=1, n_routed_experts=4)
    (src / "config.json").write_text(json.dumps({"text_config": cfg}))
    dense = "language_model.model.layers.0.mlp.up_proj.weight"
    weights = {dense: np.eye(32, dtype=np.float32)}
    expected = weights.copy()
    rng = np.random.default_rng(20)
    for layer, keep in [(1, [1, 3]), (2, [0, 2])]:
        prefix = f"language_model.model.layers.{layer}.mlp."
        for key, shape in [("gate.weight", (4, 32)), ("gate.e_score_correction_bias", (4,))]:
            weights[prefix + key] = rng.standard_normal(shape, dtype=np.float32)
            expected[prefix + key] = weights[prefix + key][keep]
        for e in range(4):
            for proj in ("gate", "up", "down"):
                parts = pack_int4(rng.standard_normal((32, 32)))
                for part, value in zip(("packed", "scale", "shape"), parts):
                    name = f"{prefix}experts.{e}.{proj}_proj.weight_{part}"
                    weights[name] = value
                    if e in keep:
                        expected[name.replace(f"experts.{e}", f"experts.{keep.index(e)}")] = value
    save_file(weights, src / "model-00001-of-00001.safetensors")
    execute(src, dst, path)
    result = load_file(dst / "model-00001-of-00001.safetensors")
    assert result.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(result[name], expected[name])
    assert json.loads((dst / "config.json").read_text())["text_config"]["n_routed_experts"] == 2

    # A profile of only some routers must not leave an unpruned layer.
    plan["per_layer"].pop()
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="(?i)prune plan"):
        execute(src, tmp_path / "partial", path)
    assert not (tmp_path / "partial").exists()


@pytest.mark.parametrize("names", [[], ["layers.1.mlp", "layers.1.mlp"], ["a", "b"]])
def test_ambiguous_profile_layers_are_rejected(tmp_path, names):
    with pytest.raises(ValueError, match="layer_names"):
        score.plan_prune(_profile(tmp_path, names), 0.5, False, 1, 4)


def test_reject_adaptive_plan_with_different_layer_sizes(tmp_path):
    pytest.importorskip("mlx.core")
    path = _profile(tmp_path)
    tensors = load_file(path)
    tensors["freq"] = np.array([[1, 1, 1, 1], [4, 0, 0, 0]], dtype=np.float32)
    save_file(tensors, path)
    with pytest.raises(ValueError, match="uniform"):
        score.plan_prune(path, 0.5, True, 1, 4)
