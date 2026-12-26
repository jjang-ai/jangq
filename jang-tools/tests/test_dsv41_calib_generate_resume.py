"""A calib_generate run killed while writing a row must resume and finish."""

import json
import sys
import types

import pytest

pytest.importorskip("mlx.core")

from jang_tools.dsv41 import calib_generate as cg  # noqa: E402


def _row(i, text="x"):
    return {"_ord": i, "text": text, "gen": {"turns": [{"reason_chars": 1}]}}


def _line(row):
    return json.dumps(row, ensure_ascii=False).encode() + b"\n"


@pytest.mark.parametrize("cut", [1, 8, 20])
def test_torn_row_is_dropped_and_the_next_row_stays_readable(tmp_path, cut):
    path = tmp_path / "out.partial"
    torn = _line(_row(1, "é" * 20))
    path.write_bytes(_line(_row(0)) + torn[:-cut - 1])
    assert set(cg.load_partial(path)) == {0}
    with open(path, "ab") as f:
        f.write(_line(_row(1)))
    assert cg.load_partial(path) == {0: _row(0), 1: _row(1)}


def test_complete_file_is_left_alone(tmp_path):
    path = tmp_path / "out.partial"
    path.write_bytes(_line(_row(0)) + _line(_row(1)))
    before = path.stat().st_mtime_ns, path.stat().st_ino
    assert set(cg.load_partial(path)) == {0, 1}
    assert (path.stat().st_mtime_ns, path.stat().st_ino) == before
    assert cg.load_partial(tmp_path / "missing") == {}


def test_rerun_after_a_kill_writes_every_row(tmp_path, monkeypatch):
    """The whole command, with a stand-in for the model that answers every turn at once."""

    class Tokenizer:
        def token_to_id(self, _):
            return 1

        def encode(self, *_args, **_kwargs):
            return types.SimpleNamespace(ids=[5])

    class Model:
        tokenizer, eos_id = Tokenizer(), 1

        def __init__(self, *_):
            pass

        def new_session(self):
            return None

        def forward(self, *_):
            return None

    model = types.ModuleType("jang_tools.dsv41.model")
    model.DSV41 = Model
    generate = types.ModuleType("jang_tools.dsv41.generate")
    generate.load_encoding = lambda _: types.SimpleNamespace(encode_messages=lambda *_a, **_k: "")
    monkeypatch.setitem(sys.modules, model.__name__, model)
    monkeypatch.setitem(sys.modules, generate.__name__, generate)
    monkeypatch.setattr(cg, "_sample", lambda *_: 1)
    monkeypatch.setattr(cg, "_apply", lambda *a: a[-1]["gen"]["turns"].append({"reason_chars": 1}))

    rows, out = tmp_path / "rows.jsonl", tmp_path / "out.jsonl"
    source = [{"domain": "ml_inference", "effort": 50, "kind": "single", "messages": [], "n": i} for i in range(3)]
    rows.write_text("".join(json.dumps(r) + "\n" for r in source))
    monkeypatch.setattr(sys, "argv", ["x", "--bundle", str(tmp_path), "--rows", str(rows), "--out", str(out)])
    cg.main()
    finished = out.read_bytes()

    partial = tmp_path / "out.jsonl.partial"
    partial.write_bytes(partial.read_bytes()[:-15])  # killed while writing the last row
    out.unlink()
    cg.main()
    assert out.read_bytes() == finished


def test_legacy_non_utf8_row_is_not_deleted(tmp_path):
    path = tmp_path / "out.partial"
    saved = (json.dumps(_row(1, "café"), ensure_ascii=False) + "\r\n").encode("cp1252")
    path.write_bytes(saved)
    with pytest.raises(ValueError, match="UTF-8"):
        cg.load_partial(path)
    assert path.read_bytes() == saved


def test_row_torn_inside_a_character_is_dropped(tmp_path):
    torn = b'{"_ord":1,"text":"\xc3'
    path = tmp_path / "out.partial"
    # at the end, and with the next run's row glued to it
    for saved in (_line(_row(0)) + torn, _line(_row(0)) + torn + _line(_row(2))):
        path.write_bytes(saved)
        assert cg.load_partial(path) == {0: _row(0)}
        assert path.read_bytes() == _line(_row(0))
