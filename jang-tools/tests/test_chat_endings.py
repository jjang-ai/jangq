"""Run the chat examples locally with scripted token scores."""
import importlib
from pathlib import Path
import runpy
import sys

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("tokenizers")
from ._reply import Scores, Tokens


def run_example(name, tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "examples" / (name + ".py")
    monkeypatch.setattr(sys, "argv", [str(script), str(tmp_path)])
    monkeypatch.setattr(mx, "set_memory_limit", lambda n: None)
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [4, 8]}')
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(main.__globals__, "PROMPTS", ["!"])
    main()


@pytest.mark.parametrize("name", ["laguna/02_thinking", "mistral3/01_chat"])
@pytest.mark.parametrize("stop", [4, 5, 8])
def test_chat_end(name, stop, tmp_path, monkeypatch, capsys):
    auto = pytest.importorskip("transformers").AutoTokenizer
    runtime = importlib.import_module("jang_tools." + name.split("/")[0] + ".runtime")
    model = Scores([0, 1, stop, 2, 4])
    monkeypatch.setattr(runtime, "load", lambda *a: (model, None, None))
    monkeypatch.setattr(auto, "from_pretrained", lambda *a, **kw: Tokens())
    run_example(name, tmp_path, monkeypatch)
    lines = capsys.readouterr().out.splitlines()
    assert ("CONTENT: 'é'" if name.startswith("laguna") else "ASSISTANT: é") in lines
    assert model.calls == 3


@pytest.mark.parametrize("stop", [4, 5, 8])
@pytest.mark.parametrize("prefix", [[], [6, 2, 7]])
def test_streaming_end(prefix, stop, tmp_path, monkeypatch, capsys):
    pytest.importorskip("mlx_lm")
    from jang_tools import load_jangtq
    generate = importlib.import_module("mlx_lm.generate")
    monkeypatch.setattr(load_jangtq, "load_jangtq_model", lambda path: (None, Tokens()))
    ids = iter(prefix + [0, 1, stop, 2, 4])
    monkeypatch.setattr(generate, "generate_step", lambda **kw: ((i, None) for i in ids))
    run_example("dsv4_flash/05_streaming_generation", tmp_path, monkeypatch)
    text = capsys.readouterr().out
    assert "[CONTENT] é\n" in text and "content:   'é'" in text
    assert ("[REASONING] x" in text) == bool(prefix)
    assert next(ids) == 2


def test_streaming_keeps_a_last_replacement_character(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mlx_lm")
    from jang_tools import load_jangtq
    generate = importlib.import_module("mlx_lm.generate")
    monkeypatch.setattr(load_jangtq, "load_jangtq_model", lambda path: (None, Tokens()))
    monkeypatch.setattr(generate, "generate_step", lambda **kw: ((i, None) for i in [0, 1, 9, 10, 11, 4]))
    run_example("dsv4_flash/05_streaming_generation", tmp_path, monkeypatch)
    assert "[CONTENT] é\ufffd\n" in capsys.readouterr().out
