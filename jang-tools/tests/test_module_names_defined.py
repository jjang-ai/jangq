"""Names that are only used on rarely run lines must exist too."""

import builtins
import contextlib
import dis
import json
import sys
import types
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parent.parent / "jang_tools"
FILES = ["convert_nemotron_omni_jang.py", "jangh/n05/expert_audit.py", "load_jangtq.py", "nemotron_omni_kl_eval.py"]


def _code_objects(code):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _code_objects(const)


@pytest.mark.parametrize("name", FILES)
def test_global_names_are_defined(name):
    top = compile((PACKAGE / name).read_text(encoding="utf-8"), name, "exec")
    used, defined = set(), set(dir(builtins)) | {"__file__"}
    for code in _code_objects(top):
        for op in dis.get_instructions(code):
            if op.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
                used.add(op.argval)
            elif op.opname in ("STORE_GLOBAL", "STORE_NAME"):
                defined.add(op.argval)
    assert not used - defined


def test_failed_model_registration_warns(tmp_path, monkeypatch):
    pytest.importorskip("mlx_lm")
    from jang_tools.load_jangtq import load_jangtq_model

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "zaya"}))
    monkeypatch.setitem(sys.modules, "jang_tools.zaya", None)  # makes the import fail
    with pytest.warns(UserWarning, match="zaya register failed"), contextlib.suppress(Exception):
        load_jangtq_model(tmp_path)
