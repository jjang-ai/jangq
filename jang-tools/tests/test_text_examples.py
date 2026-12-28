"""Run the checkout examples with one local layer and a two-word reply."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture
def source(tmp_path):
    pytest.importorskip("mlx.core")
    llama = pytest.importorskip("mlx_lm.models.llama")
    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models

    src = tmp_path / "source"
    src.mkdir()
    cfg = dict(model_type="llama", hidden_size=64, num_hidden_layers=1, intermediate_size=128,
               num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-5,
               vocab_size=64, tie_word_embeddings=False)
    (src / "config.json").write_text(json.dumps(cfg))
    model = llama.Model(llama.ModelArgs(**cfg))
    weights = {k: np.array(v).astype(np.float16) for k, v in tree_flatten(model.parameters())}
    # Leave the residual unchanged and predict the next vocabulary entry.
    weights["model.layers.0.self_attn.o_proj.weight"].fill(0)
    weights["model.layers.0.mlp.down_proj.weight"].fill(0)
    weights["model.embed_tokens.weight"] = np.eye(64, dtype=np.float16)
    weights["lm_head.weight"] = np.roll(np.eye(64, dtype=np.float16), 1, axis=0)
    save_file(weights, src / "model.safetensors")
    vocab = {"<unk>": 0, "reply": 1, "hello": 2, "world": 3, "<end>": 4}
    Tokenizer(models.WordLevel(vocab, unk_token="<unk>")).save(str(src / "tokenizer.json"))
    tokenizer = dict(tokenizer_class="PreTrainedTokenizerFast", eos_token="<end>",
                     unk_token="<unk>", chat_template="{{ 'reply' }}")
    (src / "tokenizer_config.json").write_text(json.dumps(tokenizer))
    return src


def run(monkeypatch, name, *args):
    script = str(EXAMPLES / name)
    monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
    runpy.run_path(script, run_name="__main__")


@pytest.mark.parametrize("profile, bits, options", [("JANG_4S", 4, []), ("JANG_3K", 3, ["-m", "rtn"])])
def test_convert_example(source, tmp_path, monkeypatch, profile, bits, options):
    pack = tmp_path / "converted"
    run(monkeypatch, "convert_model.py", source, "-p", profile, "-o", pack, *options)
    quant = json.loads((pack / "jang_config.json").read_text())["quantization"]
    assert quant["profile"] == profile
    assert quant["target_bits"] == bits
    assert quant["quantization_method"] == ("rtn" if options else "mse")
    assert (pack / "model.safetensors.index.json").is_file()


@pytest.mark.parametrize("script", ["inference_text.py", "inference_reasoning.py"])
def test_reply_printed_once(source, tmp_path, monkeypatch, capsys, script):
    from jang_tools.convert import convert_model

    pack = tmp_path / "converted"
    convert_model(source, pack, profile="JANG_4S")
    capsys.readouterr()
    run(monkeypatch, script, pack, "A short reply")
    assert capsys.readouterr().out.count("hello world") == 1
