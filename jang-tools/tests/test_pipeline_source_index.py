"""A readable shard from another revision can lack an indexed tensor."""
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


def test_pipeline_checks_index_when_planning_and_converting(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    cfg = dict(model_type="qwen4_moe", vision_config={"hidden_size": 64},
               text_config=dict(model_type="qwen4_moe_text", num_hidden_layers=1,
                                num_experts=2, hidden_size=256, moe_intermediate_size=64,
                                mtp_num_hidden_layers=1, vocab_size=256))
    (src / "config.json").write_text(json.dumps(cfg))
    first = src / "model-00001-of-00002.safetensors"
    second = src / "model-00002-of-00002.safetensors"
    experts = "model.language_model.layers.0.mlp.experts."
    down = experts + "down_proj"
    rng = torch.Generator().manual_seed(2)

    def weight(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16)

    a = {"model.language_model.embed_tokens.weight": weight(256, 256),
         experts + "gate_up_proj": weight(2, 128, 256)}
    b = {down: weight(2, 256, 64), "lm_head.weight": weight(256, 256),
         "mtp.pre_fc_norm_embedding.weight": weight(256),
         "model.visual.blocks.0.norm1.bias": weight(64)}
    save_file(a, first)
    save_file(b, second)
    wm = {**dict.fromkeys(a, first.name), **dict.fromkeys(b, second.name)}
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))

    plan = plan_model_janght(src, target_bpw=4.5)
    good = tmp_path / "good"
    convert_model_janght(src, good, plan, device="cpu")
    keys = json.loads((good / "model.safetensors.index.json").read_text())["weight_map"]
    assert "mtp.pre_fc_norm_embedding.weight" in keys
    assert "visual.blocks.0.norm1.bias" in keys
    assert any(".switch_mlp.down_proj." in k for k in keys)

    # Replace only the second shard. The index and the saved plan still list down_proj.
    del b[down]
    save_file(b, second)
    bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="down_proj"):
        convert_model_janght(src, bad, plan, device="cpu")
    assert not (bad / "model.safetensors.index.json").exists()
    with pytest.raises(ValueError, match=second.name):
        plan_model_janght(src, target_bpw=4.5)
