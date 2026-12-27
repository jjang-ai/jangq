"""A pruned MoE should match the original with the discarded routes masked."""
import json
from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from jang_tools.kimi_prune import jangreap, prune, verify, weight_loader
from jang_tools.kimi_prune.layer_forward import KimiCfg, moe_forward_observe


def _forward(folder, layer, x, drop=()):
    cfg = KimiCfg.from_config_json(folder / "config.json")
    idx = weight_loader.build_index(folder)
    router, bias = weight_loader.read_router(idx, layer)
    bias[list(drop)] = -float("inf")
    shared = weight_loader.read_shared_expert(idx, layer)
    experts, _ = jangreap._make_expert_loader(idx, layer, x.device, x.dtype, cfg.n_routed_experts)
    out, _, _ = moe_forward_observe(
        x, torch.from_numpy(router), torch.from_numpy(bias), experts,
        {k: torch.from_numpy(v) for k, v in shared.items()}, cfg, x.device,
    )
    return out


def test_plain_experts_follow_the_selected_router_rows(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    cfg = KimiCfg(hidden_size=4, num_hidden_layers=3, first_k_dense_replace=1,
                  n_routed_experts=6, num_experts_per_tok=2, moe_intermediate_size=4)
    (src / "config.json").write_text(json.dumps({"text_config": asdict(cfg)}))
    rng = torch.Generator().manual_seed(5)
    weights = {}
    scores = torch.zeros(3, 6)
    keep = {1: [1, 3, 5], 2: [0, 2, 4]}
    for layer, ids in keep.items():
        scores[layer, ids] = 1
        mlp = f"language_model.model.layers.{layer}.mlp"
        weights[f"{mlp}.gate.weight"] = torch.randn(6, 4, generator=rng).bfloat16()
        weights[f"{mlp}.gate.e_score_correction_bias"] = torch.linspace(-0.2, 0.2, 6)
        for name in [f"experts.{e}" for e in range(6)] + ["shared_experts"]:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                weights[f"{mlp}.{name}.{proj}.weight"] = torch.randn(4, 4, generator=rng).bfloat16()
    save_file(weights, src / "model-00001-of-00001.safetensors")
    save_file({"saliency_sum": scores, "counts": scores.long()}, tmp_path / "saliency.safetensors")
    jangreap.score_and_plan(tmp_path, src / "config.json", [0.5])
    prune.execute(src, dst, tmp_path / "prune_plan_50.json")

    assert not verify.level1_structural(dst, 3)["fails"]
    # The check must notice experts that the router no longer has.
    text = json.loads((src / "config.json").read_text())["text_config"]
    (src / "config.json").write_text(json.dumps({"text_config": {**text, "n_routed_experts": 3}}))
    assert any("expert ids" in fail for fail in verify.level1_structural(src, 3)["fails"])
    (src / "config.json").write_text(json.dumps({"text_config": text}))

    result = load_file(dst / "model-00001-of-00001.safetensors")
    x = torch.randn(2, 5, 4, generator=rng)
    for layer, ids in keep.items():
        drop = sorted(set(range(6)) - set(ids))
        torch.testing.assert_close(_forward(dst, layer, x), _forward(src, layer, x, drop))
        mlp = f"language_model.model.layers.{layer}.mlp"
        for suffix in ("weight", "e_score_correction_bias"):
            key = f"{mlp}.gate.{suffix}"
            assert torch.equal(result.pop(key), weights[key][ids])
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"{mlp}.shared_experts.{proj}.weight"
            assert torch.equal(result.pop(key), weights[key])
            for new, old in enumerate(ids):
                assert torch.equal(result.pop(f"{mlp}.experts.{new}.{proj}.weight"),
                                   weights[f"{mlp}.experts.{old}.{proj}.weight"])
    assert not result
