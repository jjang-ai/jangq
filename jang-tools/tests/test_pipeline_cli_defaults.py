"""``python -m jang_tools.pipeline`` and ``python -m jang_tools`` share the converter's defaults."""
from __future__ import annotations

import pytest

from jang_tools.pipeline import __main__ as cli


@pytest.mark.parametrize(("extra", "want"), [([], None), (["--up-down-fold-alpha", "0"], 0.0)])
def test_up_down_balancing_is_on_unless_disabled(monkeypatch, extra, want):
    seen = {}
    monkeypatch.setattr(cli, "plan_model_janght", lambda *_a, **_k: {})
    monkeypatch.setattr(cli, "convert_model_janght", lambda *_a, **k: seen.update(k) or {})
    assert cli.main(["affine", "src", "-o", "out", *extra]) == 0
    assert seen["up_down_fold_alpha"] == want
