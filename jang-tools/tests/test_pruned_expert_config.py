"""Both ways of pruning a Qwen3.5 MoE must preserve the text model layout."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.architectures import detect_architecture
from jang_tools.convert import convert_model


@pytest.mark.parametrize("layout", ["flat", "nested", "mirrored"])
@pytest.mark.parametrize("after_conversion", [False, True])
def test_prune_preserves_text_config(tmp_path, layout, after_conversion):
    pytest.importorskip("mlx.core")
    src, bundle, dst = tmp_path / "src", tmp_path / "bundle", tmp_path / "pruned"
    src.mkdir()
    text = dict(model_type="qwen3_5_moe", hidden_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, vocab_size=64,
                layer_types=["linear_attention", "full_attention"], intermediate_size=64,
                num_experts=512, num_experts_per_tok=8, moe_intermediate_size=32,
                shared_expert_intermediate_size=32)
    cfg = text if layout == "flat" else dict(model_type="qwen3_5_moe", text_config=text)
    if layout == "mirrored":
        cfg["num_experts"] = text["n_routed_experts"] = 512
    (src / "config.json").write_text(json.dumps(cfg))

    rng = np.random.default_rng(7)
    weights = {}
    for layer in range(2):
        mlp = f"model.language_model.layers.{layer}.mlp"
        weights[f"{mlp}.gate.weight"] = rng.random((512, 32)).astype(np.float16)
        weights[f"{mlp}.shared_expert_gate.weight"] = rng.random((1, 32)).astype(np.float16)
        weights[f"{mlp}.experts.gate_up_proj"] = rng.random((512, 64, 32)).astype(np.float16)
        weights[f"{mlp}.experts.down_proj"] = rng.random((512, 32, 32)).astype(np.float16)
    save_file(weights, src / "model.safetensors")
    convert_model(src, bundle if after_conversion else dst, profile="JANG_4M",
                  quantization_method="rtn", expert_prune_keep=None if after_conversion else 416)
    if after_conversion:
        subprocess.run([sys.executable, "-m", "jang_tools.prune_n2_jang_experts",
                        str(bundle), str(dst)], check=True, timeout=60)

    config = json.loads((dst / "config.json").read_text())
    actual = config.get("text_config", config)
    assert actual["num_hidden_layers"] == 2
    assert actual["hidden_size"] == 32
    assert actual["layer_types"] == text["layer_types"]
    assert actual["num_experts_per_tok"] == 8
    assert actual["num_experts"] == detect_architecture(dst).num_experts == 416
    if layout == "mirrored":
        assert config["num_experts"] == actual["n_routed_experts"] == 416
    owners = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    output = {k: v for file in set(owners.values()) for k, v in load_file(dst / file).items()}
    for layer in range(2):
        mlp = f"language_model.model.layers.{layer}.mlp"
        assert output[f"{mlp}.gate.weight"].shape == (416, 32)
        assert output[f"{mlp}.shared_expert_gate.weight"].shape == (1, 32)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert output[f"{mlp}.switch_mlp.{proj}.weight"].shape[0] == 416


def test_kimi_prune_updates_both_copies_of_the_routed_count(tmp_path):
    pytest.importorskip("torch")
    from jang_tools.kimi_prune.prune import execute
    from jang_tools.kimi_prune.verify import level1_structural

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    text = dict(num_hidden_layers=2, first_k_dense_replace=1, hidden_size=32,
                n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2)
    cfg = dict(model_type="kimi_k25", n_routed_experts=4, text_config=text)
    (src / "config.json").write_text(json.dumps(cfg))
    gate = "language_model.model.layers.1.mlp.gate.weight"
    save_file({gate: np.arange(128, dtype=np.float32).reshape(4, 32)}, src / "model-00001-of-00001.safetensors")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(n_keep_per_layer=2, n_drop_per_layer=2,
                                    n_experts_per_layer=4, base_ratio=0.5,
                                    per_layer=[dict(layer=1, keep=[1, 3], drop=[0, 2])])))
    execute(src, dst, plan)
    assert not level1_structural(dst, 2)["fails"]
    assert detect_architecture(dst).num_experts == 2
    config = json.loads((dst / "config.json").read_text())
    assert config["text_config"] == {**text, "n_routed_experts": 2}
