"""An interrupted conversion may have written more shards than the retry."""
import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.format.writer import write_jang_v2_model


def test_retry_only_publishes_current_shards(tmp_path, capsys):
    stray = tmp_path / "model-00003-of-NNNNN.safetensors"
    stray.write_bytes(b"partial")
    previous = tmp_path / (stray.name + ".leftover")
    previous.write_bytes(b"earlier partial")
    first = tmp_path / "model-00001-of-NNNNN.safetensors"
    tail = np.arange(64, dtype=np.float16)
    save_file({"head.weight": -tail}, first)
    write_jang_v2_model(tmp_path, {"tail.weight": tail}, {}, {},
                        preflushed_map={"head.weight": first.name})
    moved = tmp_path / (stray.name + ".1.leftover")
    warnings = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]
    assert len(warnings) == 1 and moved.name in warnings[0]
    assert not stray.exists()
    assert previous.read_bytes() == b"earlier partial"
    assert moved.read_bytes() == b"partial"
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {
        "head.weight": "model-00001-of-00002.safetensors",
        "tail.weight": "model-00002-of-00002.safetensors",
    }
    paths = [tmp_path / name for name in index["weight_map"].values()]
    assert index["metadata"]["total_size"] == sum(p.stat().st_size for p in paths)
    np.testing.assert_array_equal(load_file(paths[0])["head.weight"], -tail)
    np.testing.assert_array_equal(load_file(paths[1])["tail.weight"], tail)


@pytest.mark.parametrize("completed", [0, 1])
def test_retry_loads_every_model_weight(tmp_path, monkeypatch, completed):
    pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    pytest.importorskip("mlx_lm")
    from mlx.utils import tree_flatten
    from mlx_lm.models.llama import Model, ModelArgs
    from tokenizers import Tokenizer, models

    from jang_tools.format import writer
    from jang_tools.loader import load_jang_model

    cfg = dict(model_type="llama", hidden_size=64, num_hidden_layers=1,
               num_attention_heads=2, num_key_value_heads=2, intermediate_size=128,
               rms_norm_eps=1e-5, vocab_size=64, tie_word_embeddings=False)
    model = Model(ModelArgs(**cfg))
    nn.quantize(model, group_size=64, bits=4)
    tensors = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))

    # Interrupt a real multi-shard write before the first or second shard.
    save_shard = writer._save_jang_v2_shard

    def interrupt(data, path):
        if len(list(tmp_path.glob("model-*.safetensors"))) == completed:
            raise KeyboardInterrupt
        save_shard(data, path)

    with monkeypatch.context() as patch:
        patch.setattr(writer, "_save_jang_v2_shard", interrupt)
        with pytest.raises(KeyboardInterrupt):
            write_jang_v2_model(tmp_path, tensors, cfg, {}, max_shard_bytes=4096)
    with pytest.raises(FileNotFoundError, match="No JANG config"):
        load_jang_model(tmp_path)

    stray = tmp_path / "model-00002-of-NNNNN.safetensors"
    stray.write_bytes(b"partial")
    write_jang_v2_model(tmp_path, tensors, cfg, {})
    loaded, _ = load_jang_model(tmp_path)
    actual = dict(tree_flatten(loaded.parameters()))
    assert actual.keys() == tensors.keys()
    for key, expected in tensors.items():
        np.testing.assert_array_equal(np.array(actual[key]), expected)
    assert not stray.exists()
    assert (tmp_path / (stray.name + ".leftover")).read_bytes() == b"partial"
