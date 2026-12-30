"""Loading through the registry must restore the actual bundle."""
import json

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.ministral3")
from mlx.utils import tree_flatten

from jang_tools.jangrt import load_bundle
from jang_tools.mistral3 import Mistral3Config, Mistral3ForConditionalGeneration


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
@pytest.mark.parametrize("bits", [None, (4, 4), (4, 8)])   # q_proj and the default, then o_proj
def test_load_mistral_bundle(tmp_path, bits, prefix):
    text = dict(model_type="ministral3", vocab_size=64, hidden_size=64,
                intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
    cfg = {"model_type": "mistral3", "text_config": text}
    if bits:
        cfg["quantization"] = {"bits": bits[0], "group_size": 64}
        if bits[1] != bits[0]:
            cfg["quantization"][f"{prefix}layers.0.self_attn.o_proj"] = {"bits": bits[1], "group_size": 32}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    model = Mistral3ForConditionalGeneration(Mistral3Config.from_json(path))
    if bits:
        import mlx.nn as nn
        nn.quantize(model, bits=bits[0], group_size=64,
                    class_predicate=lambda name, mod: name.endswith("q_proj"))
        nn.quantize(model, bits=bits[1], group_size=64 if bits[1] == bits[0] else 32,
                    class_predicate=lambda name, mod: name.endswith("o_proj"))
    weights = dict(tree_flatten(model.parameters()))
    index = {}
    for i in range(2):
        name = f"part-{i}.safetensors"
        part = {prefix + k[len("model."):] if k.startswith("model.") else k: v
                for k, v in list(weights.items())[i::2]}
        mx.save_safetensors(str(tmp_path / name), part)
        index.update(dict.fromkeys(part, name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    loaded, _, _ = load_bundle(str(tmp_path))
    restored = dict(tree_flatten(loaded.parameters()))
    assert restored.keys() == weights.keys()
    for name, value in weights.items():
        assert restored[name].dtype == value.dtype, name
        assert mx.array_equal(restored[name], value).item(), name
    ids = mx.array([[1, 4, 2]])
    assert mx.array_equal(loaded(ids)[0], model(ids)[0]).item()
