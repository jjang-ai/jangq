"""An MMLU prediction must come from the final answer."""
import json
import sys
from types import SimpleNamespace

import pytest

from jang_tools import benchmark


@pytest.mark.parametrize(("text", "expected"), [
    ("B", "B"),
    ("The answer is (A).", "A"),
    ("The answer is definitely B.", "B"),
    ("No answer.", None),
    ("I cannot decide.", None),
    ("The answer is a prime number, so C", "C"),
    ("the answer is a", "A"),
    ("The answer is a (first).", "A"),
    ("The answer is a, because it fits", "A"),
    ("The answer is b (the only valid choice).", "B"),
    ("The answer is c because it fits", "C"),
    ("answer: d, since", "D"),
    ("<think>Maybe C</think>**D**", "D"),
    ("The answer is D.</think>B", "B"),
    ("<think>The answer is C", None),
])
def test_answer_letter(text, expected):
    assert benchmark._extract_answer(text, thinking=True)[0] == expected


@pytest.mark.parametrize("opening", ["", "<think>\n"])   # some templates open the thought in the prompt
def test_forced_answer_and_score(tmp_path, monkeypatch, opening):
    pytest.importorskip("mlx.core")
    rows = [dict(subject="test", question="pick", choices=list("abcd"), answer=i)
            for i in (0, 1, 2)]
    start, close = ("", "</think>") if opening else ("<think>", "")
    replies = iter([close + "No answer.", start + "maybe C", "B", close + "C"])
    tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: "question" + opening)
    monkeypatch.setattr(benchmark, "SUBJECTS", ["test"])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: rows))
    monkeypatch.setitem(sys.modules, "jang_tools.loader",
                        SimpleNamespace(load_jang_model=lambda path: (None, tok)))
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(generate=lambda *a, **kw: next(replies)))

    summary = benchmark.run_mmlu(str(tmp_path))
    records = (tmp_path / "benchmark/mmlu_outputs_thinking.jsonl").read_text().splitlines()
    assert [json.loads(row)["predicted"] for row in records] == [None, "B", "C"]
    assert summary["forced_answers"] == 1
    assert summary["overall_pct"] == 66.7
