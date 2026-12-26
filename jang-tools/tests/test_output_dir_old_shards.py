"""Converting into a folder that still holds a bundle must not mix the old shards into the new one."""

import importlib
import sys

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("torch")


@pytest.mark.parametrize(
    "module",
    ["qwen4_exp.convert", "qwen4_exp.convert_driver", "glm5_next.convert", "glm5_next.convert_driver"],
)
def test_old_shards_stop_the_run_before_any_work(tmp_path, monkeypatch, module):
    if module == "qwen4_exp.convert":
        pytest.importorskip("mlx_lm")
    out = tmp_path / "out"
    out.mkdir()
    old = out / "model-00001-of-00002.safetensors"
    old.write_bytes(b"old")
    monkeypatch.setattr(
        sys, "argv", ["x", "--model", str(tmp_path / "src"), "--out", str(out), "--bit-map", str(tmp_path / "map.json")]
    )
    with pytest.raises(FileExistsError, match="already holds 1 model shard"):
        importlib.import_module(f"jang_tools.{module}").main()
    assert old.read_bytes() == b"old"
