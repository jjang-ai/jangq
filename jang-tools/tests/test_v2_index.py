"""An indexed shard may be valid safetensors but belong to a different run."""
import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.format.writer import write_jang_v2_model
from jang_tools.loader import _get_v2_weight_files


def test_v2_shard_ownership(tmp_path):
    tensors = {"a.weight": np.full((2, 4), 7, np.uint32),
               "b.weight": np.full((2, 4), 9, np.uint32)}
    write_jang_v2_model(tmp_path, tensors, {}, {}, max_shard_bytes=32)
    first, last = _get_v2_weight_files(tmp_path)
    assert set(load_file(first)) == {"a.weight"}
    data = load_file(last)
    data["a.weight"] = np.zeros((2, 4), np.uint32)
    save_file(data, last)
    with pytest.raises(ValueError, match="a.weight"):
        _get_v2_weight_files(tmp_path)


def test_v2_missing_norm_is_not_replaced_by_initial_value(tmp_path):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    pytest.importorskip("mlx_lm")
    from mlx.utils import tree_flatten
    from mlx_lm.models.llama import Model, ModelArgs
    from tokenizers import Tokenizer, models

    from jang_tools.loader import load_jang_model

    cfg = dict(model_type="llama", hidden_size=64, num_hidden_layers=1,
               num_attention_heads=2, num_key_value_heads=2, intermediate_size=128,
               rms_norm_eps=1e-5, vocab_size=64, tie_word_embeddings=False)
    model = Model(ModelArgs(**cfg))
    nn.quantize(model, group_size=64, bits=4)
    model.model.norm.weight = mx.full((64,), 0.75)
    tensors = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    write_jang_v2_model(tmp_path, tensors, cfg, {})
    Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    loaded, _ = load_jang_model(tmp_path)
    actual = dict(tree_flatten(loaded.parameters()))
    assert actual.keys() == tensors.keys()
    for k, v in tensors.items():
        np.testing.assert_array_equal(np.array(actual[k]), v)

    shard, = _get_v2_weight_files(tmp_path)
    del tensors["model.norm.weight"]
    save_file(tensors, shard, metadata={"format": "mlx"})
    with pytest.raises(ValueError, match="model.norm.weight"):
        load_jang_model(tmp_path)
