"""safetensors 0.8 reads NumPy arrays that aren't contiguous wrongly, without an error."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

import jang_tools
from jang_tools.numpy_save import save_file

STACK = np.arange(4 * 6 * 5, dtype=np.uint32).reshape(4, 6, 5)


@pytest.mark.parametrize("array", [
    STACK[:, :3], STACK[:, 3:], STACK.transpose(0, 2, 1), STACK[::2], np.asfortranarray(STACK),
    STACK, np.array(27, np.int32),
], ids=["gate", "up", "transpose", "step", "fortran", "whole", "scalar"])
def test_saved_array_reads_back(tmp_path, array):
    path = tmp_path / "x.safetensors"
    save_file({"x": array}, path)
    np.testing.assert_array_equal(load_file(path)["x"], array)


def test_package_saves_through_the_helper():
    package = Path(jang_tools.__file__).parent
    direct = [str(f.relative_to(package)) for f in package.rglob("*.py") if f.name != "numpy_save.py"
              and re.search(r"from safetensors\.numpy import .*save_file", f.read_text(encoding="utf-8"))]
    assert not direct


def test_capture_script_saves_without_the_package(tmp_path):
    pytest.importorskip("torch")
    script = tmp_path / "capture_torch.py"
    shutil.copy(Path(jang_tools.__file__).parent / "qwen4_exp/capture_torch.py", script)
    code = """
import sys
sys.modules["jang_tools"] = None  # not installed
import torch
from pathlib import Path
from capture_torch import STATS, save_stats
STATS.add("lm_head", torch.ones(4, 8), False)
save_stats(Path("."))
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
    saved = load_file(tmp_path / "diag.safetensors")
    np.testing.assert_array_equal(saved["lm_head.diag"], np.ones(8, np.float32))
