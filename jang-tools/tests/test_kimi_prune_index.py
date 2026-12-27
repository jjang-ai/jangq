"""The index must locate each surviving tensor under its new name."""
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from jang_tools.kimi_prune.prune import execute


@pytest.mark.parametrize("rerun", [False, True])
def test_pruned_index_tracks_renumbered_experts_across_shards(tmp_path, rerun):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    cfg = dict(n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
               first_k_dense_replace=1, num_hidden_layers=2, hidden_size=32)
    (src / "config.json").write_text(json.dumps({"text_config": cfg}))
    (src / "tokenizer.json").write_text("{}")
    plan = tmp_path / "plan.json"

    def prune(keep, drop):
        plan.write_text(json.dumps(dict(n_keep_per_layer=2, n_drop_per_layer=2,
                                        n_experts_per_layer=4, base_ratio=0.5,
                                        per_layer=[dict(layer=1, keep=keep, drop=drop)])))
        execute(src, dst, plan)

    layers = "language_model.model.layers"
    mlp = f"{layers}.1.mlp"
    gate = f"{mlp}.gate.weight"
    bias = f"{mlp}.gate.e_score_correction_bias"
    first = {gate: torch.arange(128, dtype=torch.bfloat16).view(4, 32),
             bias: torch.tensor([0.3, -0.2, 0.1, 0.4]),
             f"{layers}.0.mlp.up_proj.weight": torch.eye(32)}
    expected = {**first, gate: first[gate][[1, 3]], bias: first[bias][[1, 3]]}
    shards = [first, {}, {}]
    # The middle shard loses its only expert. Both survivors move to new slots.
    layout = [
        ("experts.0", 0, None),
        ("experts.1", 2, "experts.0"),
        ("experts.2", 1, None),
        ("experts.3", 2, "experts.1"),
        ("shared_experts", 0, "shared_experts"),
    ]
    for i, (name, shard, new) in enumerate(layout):
        for j, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
            base = f"{mlp}.{name}.{proj}"
            tag = 3 * i + j + 1
            tensors = {
                f"{base}.weight_packed": torch.full((32, 4), tag, dtype=torch.int32),
                f"{base}.weight_scale": torch.full((32, 1), tag / 32, dtype=torch.bfloat16),
                f"{base}.weight_shape": torch.tensor([32, 32], dtype=torch.int32),
            }
            shards[shard].update(tensors)
            if new is not None:
                expected.update({k.replace(name, new): v for k, v in tensors.items()})

    owners = {}
    for n, tensors in enumerate(shards, 1):
        filename = f"model-{n:05d}-of-00003.safetensors"
        save_file(tensors, src / filename)
        owners.update(dict.fromkeys(tensors, filename))
    index = "model.safetensors.index.json"
    size = sum(t.nbytes for shard in shards for t in shard.values())
    (src / index).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": owners}))

    if rerun:
        prune([0, 2], [1, 3])  # Fills the middle shard, which the next plan empties.
    prune([1, 3], [0, 2])

    files = sorted(dst.glob("*.safetensors"))
    result = json.loads((dst / index).read_text())
    actual = {k: p.name for p in files for k in load_file(p)}
    assert result["weight_map"] == actual
    assert actual.keys() == expected.keys()
    assert result["metadata"]["total_size"] == sum(t.nbytes for t in expected.values())
    for p in files:
        for key, tensor in load_file(p).items():
            torch.testing.assert_close(tensor, expected[key], rtol=0, atol=0)
    assert json.loads((dst / "config.json").read_text())["text_config"] == {**cfg, "n_routed_experts": 2}
    assert (dst / "tokenizer.json").read_text() == "{}"
