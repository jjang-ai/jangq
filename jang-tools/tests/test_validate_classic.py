"""Validate the files alongside a classic v2 conversion before loading weights."""
import json
from shutil import copytree
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from jang_tools.__main__ import cmd_validate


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


@pytest.mark.parametrize("case", ["format", "3.0", "missing", "tokenizer.json",
                                  "tokenizer_config.json", "empty", "no_model", "good", "legacy", "vocab"])
def test_validate_agrees_with_loader(converted, tmp_path, case):
    from jang_tools.loader import load_jang_model

    pack = copytree(converted, tmp_path / "model")
    path = pack / "jang_config.json"
    cfg = json.loads(path.read_text())
    if case == "format":
        del cfg["format"]
    elif case == "3.0":
        cfg["format_version"] = case
    elif case == "missing":
        (pack / "tokenizer.json").unlink()
    elif case.endswith(".json"):
        (pack / case).write_text("{")
    elif case == "empty":
        (pack / "tokenizer.json").write_text("{}")
    elif case == "no_model":
        (pack / "tokenizer.json").write_text('{"model": {}}')
    elif case == "vocab":
        (pack / "tokenizer.json").unlink()
        (pack / "tokenizer_config.json").write_text('{"tokenizer_class":"BertTokenizer"}')
        (pack / "vocab.txt").write_text("[UNK]\n[CLS]\n[SEP]\n[PAD]\n[MASK]\nabc\n")
    elif case == "legacy":
        cfg["format"] = "jjqf"
        del cfg["format_version"]
        (pack / "tokenizer_config.json").unlink()
    path.write_text(json.dumps(cfg))

    args = SimpleNamespace(model=str(pack))
    if case in ("good", "legacy", "vocab"):
        load_jang_model(pack)
        cmd_validate(args)
    else:
        with pytest.raises((ValueError, KeyError, OSError)):
            load_jang_model(pack)
        with pytest.raises(SystemExit) as exc:
            cmd_validate(args)
        assert exc.value.code == 1


@pytest.mark.parametrize("source", ["none", "json", "sentencepiece", "bytes", "vocab"])
def test_text_without_tokenizer_config(converted, tmp_path, source, capsys):
    import mlx.core as mx
    from jang_tools.loader import load_jang_model

    pack = copytree(converted, tmp_path / "model")
    (pack / "tokenizer_config.json").unlink()
    if source != "json":
        (pack / "tokenizer.json").unlink()
    if source == "sentencepiece":
        from io import BytesIO
        sp = pytest.importorskip("sentencepiece")
        vocab = BytesIO()
        sp.SentencePieceTrainer.train(
            sentence_iterator=iter(["abc def", "ghi jkl mno", "pqr stu", "abc abc def"]),
            model_writer=vocab, model_type="bpe", vocab_size=32, num_threads=1,
        )
        (pack / "tokenizer.model").write_bytes(vocab.getvalue())
    elif source in ("bytes", "vocab"):
        path = pack / "config.json"
        cfg = json.loads(path.read_text())
        cfg["tokenizer_class"] = "ByT5Tokenizer" if source == "bytes" else "BertTokenizer"
        path.write_text(json.dumps(cfg))
        if source == "vocab":
            (pack / "vocab.txt").write_text("[UNK]\n[CLS]\n[SEP]\n[PAD]\n[MASK]\nabc\n")

    args = SimpleNamespace(model=str(pack))
    if source == "none":
        with pytest.raises((ValueError, OSError)):
            load_jang_model(pack)
        with pytest.raises(SystemExit) as exc:
            cmd_validate(args)
        assert exc.value.code == 1 and "tokenizer" in capsys.readouterr().out
    else:
        model, tokenizer = load_jang_model(pack)
        tokens = tokenizer.encode("abc")
        assert tokens and np.isfinite(np.array(model(mx.array([tokens])))).all()
        cmd_validate(args)
