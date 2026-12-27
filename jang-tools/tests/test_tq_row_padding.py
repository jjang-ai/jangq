"""TurboQuant stores whole words per row, even at three bits."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from jang_tools.turboquant.linear import (
    TurboQuantLinear, TurboQuantSwitchLinear, tq_quantize_experts,
)


@pytest.mark.parametrize("bits,width", [(3, 1536), (3, 2048), (3, 4096), (3, 320), (4, 2048)])
def test_expert_rows_match_dense_forward(bits, width):
    rng = np.random.default_rng(17)
    w = rng.standard_normal((2, 8, width), dtype=np.float32)
    x = mx.array(rng.standard_normal((32, width), dtype=np.float32))
    data = tq_quantize_experts(w, bits=bits)
    switch = TurboQuantSwitchLinear(width, 8, 2, bits=bits)
    assert data["packed"].shape == switch.packed.shape
    switch.packed, switch.norms = mx.array(data["packed"]), mx.array(data["norms"])
    indices = mx.broadcast_to(mx.array([0, 1]), (1, 32, 2))
    outputs = switch(x[None], indices)
    for expert in range(2):
        dense = TurboQuantLinear(width, 8, bits=bits)
        dense.packed, dense.norms = switch.packed[expert], switch.norms[expert]
        y = np.array(dense(x))
        np.testing.assert_array_equal(np.array(outputs[0, :, expert]), y)
        ref = np.array(x @ mx.array(w[expert]).T)
        assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 0.28


@pytest.mark.parametrize("width", [128, 320])
def test_mxtq_shared_expert_rows(tmp_path, width):
    import json

    glm = pytest.importorskip("mlx_lm.models.glm4_moe")
    from mlx.utils import tree_flatten
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer, models
    from jang_tools.load_mxtq import load_mxtq_model
    from jang_tools.turboquant.linear import tq_quantize_weight

    base = "model.layers.0.mlp.shared_experts.down_proj"
    cfg = dict(model_type="glm4_moe", vocab_size=64, hidden_size=128, intermediate_size=256,
               moe_intermediate_size=width, num_hidden_layers=1, num_attention_heads=4,
               num_key_value_heads=2, n_routed_experts=2, n_shared_experts=1,
               num_experts_per_tok=1, head_dim=32, max_position_embeddings=256,
               norm_topk_prob=True, n_group=1, topk_group=1, routed_scaling_factor=1.0,
               first_k_dense_replace=0, rms_norm_eps=1e-5, rope_theta=10000.0,
               rope_scaling=None, use_qk_norm=False, tie_word_embeddings=False,
               attention_bias=False, partial_rotary_factor=1.0)
    model = glm.Model(glm.ModelArgs(**cfg))
    weights = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    data = tq_quantize_weight(weights.pop(base + ".weight"), bits=3)
    weights.update({base + ".tq_packed": data["packed"], base + ".tq_norms": data["norms"],
                    base + ".tq_bits": np.array([3], np.uint8)})
    name = "model-00001-of-00001.safetensors"
    save_file(weights, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, name)}))
    cfg["quantization"] = {"bits": 8, "group_size": 64, base: {"bits": 2, "group_size": 64}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')

    loaded, _ = load_mxtq_model(tmp_path)
    proj = loaded.model.layers[0].mlp.shared_experts.down_proj
    # The dense implementation unpacks each row independently.
    dense = TurboQuantLinear(width, 128, bits=3)
    dense.packed, dense.norms = mx.array(data["packed"]), mx.array(data["norms"])
    want = mx.quantize(dense(mx.eye(width)).T.astype(mx.float16), group_size=64, bits=2)
    for actual, expected in zip((proj.weight, proj.scales, proj.biases), want):
        np.testing.assert_array_equal(np.array(actual), np.array(expected))
    assert np.isfinite(np.array(loaded(mx.array([[2, 4, 5]])))).all()
