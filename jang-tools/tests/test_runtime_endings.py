"""End IDs from the tokenizer and local bundle must all stop generation."""
import importlib
import sys
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("tokenizers")
from ._reply import Scores, Tokens


@pytest.mark.parametrize("stop", [4, 5, 8])
def test_qwen_stream(stop, capsys):
    from jang_tools.qwen4_exp.generate import greedy

    class Target(Scores):
        __call__ = Scores.logits

    model = Target([0, 1, stop, 2])
    ids, _, _ = greedy(model, [3], 5, {8}, Tokens())
    assert capsys.readouterr().out == "é\n"
    assert ids == [0, 1, stop]
    assert model.calls == 3


@pytest.mark.parametrize("limit", [5, 6])
def test_qwen_stream_keeps_a_last_replacement_character(limit, capsys):
    from jang_tools.qwen4_exp.generate import greedy

    class Target(Scores):
        __call__ = Scores.logits

    greedy(Target([0, 1, 9, 10, 11, 4]), [3], limit, {4}, Tokens())
    assert capsys.readouterr().out == "é\ufffd\n"


@pytest.mark.parametrize("family", ["laguna", "mistral3"])
@pytest.mark.parametrize("stop", [4, 5, 8])
def test_runtime_cli(family, stop, tmp_path, capsys, monkeypatch):
    auto = pytest.importorskip("transformers").AutoTokenizer
    runtime = importlib.import_module(f"jang_tools.{family}.runtime")
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [4, 8]}')
    model = Scores([0, 1, stop, 2])
    monkeypatch.setattr(auto, "from_pretrained", lambda *a, **kw: Tokens())
    monkeypatch.setattr(runtime, "load", lambda *a: (model, None, None))
    argv = ["runtime", "--src", str(tmp_path), "--prompt", "!", "--max-new", "5"]
    monkeypatch.setattr(sys, "argv", argv)
    runtime.main()
    assert capsys.readouterr().out.splitlines()[-1] == "!é"
    assert model.calls == 3


@pytest.mark.parametrize("stop", [4, 5, 8])
def test_mimo(stop):
    pytest.importorskip("mlx_lm")
    from jang_tools.mimo_v2.vlm.load import generate_vl

    class Processor(Tokens):
        tokenizer = Tokens()

        def __call__(self, **kwargs):
            return {"input_ids": [[3]]}

    model = Scores([0, 1, stop, 2])
    model.text = model.logits
    model.config = SimpleNamespace(eos_token_id=[4, 8])
    model.get_input_embeddings = lambda *a, **kw: mx.ones((1, 1, 8))
    assert generate_vl(model, Processor(), [], max_tokens=5, temp=0) == "é"
    assert model.calls == 3


@pytest.mark.parametrize("stop", [4, 5, 8])
def test_laguna_without_cache(stop):
    from jang_tools.laguna.runtime import greedy

    model = Scores([0, 1, stop, 2])
    model._eos_ids = {8}
    assert greedy(model, [3], 5, no_cache=True, eos_ids={4, 5}) == [3, 0, 1]
    assert model.calls == 3
