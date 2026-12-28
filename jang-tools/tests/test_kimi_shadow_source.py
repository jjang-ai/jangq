"""Building a serving shadow must leave the original bundle intact."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


BUILDER = Path(__file__).resolve().parents[2] / "scripts/jangpress/build_kimi_shadow.py"


@pytest.mark.parametrize(
    "root", ["models", "models/tiny/..", "models/new/..", "alias", "shadows", "separate"]
)
def test_shadow_source(tmp_path, root, monkeypatch):
    monkeypatch.delenv("KIMI_TOKENIZER_JSON", raising=False)
    src = tmp_path / "models/tiny"
    src.mkdir(parents=True)
    (src / "config.json").write_text('{"text_config": {"hidden_size": 64}}')
    (src / "jang_config.json").write_text('{"has_vision": true}')
    (src / "tokenizer.json").write_text("{}")
    (src / "model.safetensors").write_bytes(b"original weights")
    before = {p.name: p.read_bytes() for p in src.iterdir()}

    (tmp_path / "alias").symlink_to(src.parent, target_is_directory=True)
    (tmp_path / "shadows").mkdir()
    (tmp_path / "shadows/tiny").symlink_to(src, target_is_directory=True)
    result = subprocess.run(
        [sys.executable, BUILDER, src, root], cwd=tmp_path, capture_output=True, text=True
    )

    if root == "separate":
        assert result.returncode == 0, result.stderr
        dst = tmp_path / root / src.name
        assert json.loads((dst / "config.json").read_text())["hidden_size"] == 64
        assert (dst / "model.safetensors").resolve() == src / "model.safetensors"
    else:
        assert result.returncode != 0
        assert "source" in result.stderr
        assert not (src.parent / "new").exists()
    assert not any(p.is_symlink() for p in src.iterdir())
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before
