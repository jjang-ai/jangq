"""A classic v2 model copied without its index and some of its shards must not load."""
import json
from shutil import copytree

import numpy as np
import pytest
from safetensors.numpy import save_file


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    pytest.importorskip("mlx.core")
    llama = pytest.importorskip("mlx_lm.models.llama")
    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models
    from jang_tools.convert import convert_model

    src = tmp_path_factory.mktemp("src")
    cfg = dict(model_type="llama", hidden_size=128, intermediate_size=256,
               num_hidden_layers=1, vocab_size=128, num_attention_heads=4,
               num_key_value_heads=4, rms_norm_eps=1e-5, tie_word_embeddings=False)
    model = llama.Model(llama.ModelArgs(**cfg))
    save_file({k: np.array(w).astype(np.float16) for k, w in tree_flatten(model.parameters())},
              str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(cfg))
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(src / "tokenizer.json"))
    (src / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    convert_model(src, src / "out", profile="JANG_4M", quantization_method="rtn")
    return src / "out"


@pytest.mark.parametrize("check", ["load", "validate"])
def test_partial_copy_without_index(converted, tmp_path, check):
    import mlx.core as mx
    from safetensors.numpy import load_file
    from jang_tools.format.v2_check import check_v2_bundle
    from jang_tools.loader import load_jang_model

    pack = copytree(converted, tmp_path / "model")
    ids = mx.array([[0, 1, 0]])
    expected = np.array(load_jang_model(pack)[0](ids))
    (pack / "model.safetensors.index.json").unlink()
    single, = pack.glob("model-*.safetensors")
    weights = load_file(single)
    single.unlink()
    first = pack / "model-00001-of-00002.safetensors"
    last = pack / "model-00002-of-00002.safetensors"
    head = {k: weights.pop(k) for k in list(weights) if k.startswith("lm_head.")}
    assert head
    save_file(weights, first, metadata={"format": "mlx"})

    if check == "load":
        with pytest.raises(ValueError, match="1 of 2"):
            load_jang_model(pack)
    else:
        assert any("1 of 2" in p for p in check_v2_bundle(pack)[1])

    save_file(head, last, metadata={"format": "mlx"})
    np.testing.assert_array_equal(np.array(load_jang_model(pack)[0](ids)), expected)
    # A leftover shard of another conversion doesn't make a complete set incomplete.
    stray = pack / "model-00001-of-00005.safetensors"
    save_file({"stray": np.zeros(1, dtype=np.float32)}, stray)
    assert not any("Incomplete" in p for p in check_v2_bundle(pack)[1])
    stray.unlink()
    first.rename(pack / "model-body.safetensors")
    last.rename(pack / "model-head.safetensors")
    np.testing.assert_array_equal(np.array(load_jang_model(pack)[0](ids)), expected)
