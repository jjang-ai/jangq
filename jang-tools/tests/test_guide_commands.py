"""Check the published install name and the Hessian workflow in the guides."""
import shlex
import sys
import tomllib
from pathlib import Path

from jang_tools import __main__ as cli, calibrate_cli

TOOLS = Path(__file__).resolve().parents[1]


def test_omni_install_uses_mlx_extra():
    project = tomllib.loads((TOOLS / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    guide = (TOOLS / "examples/nemotron_omni/README.md").read_text(encoding="utf-8")
    install = next(line for line in guide.replace("\\\n", " ").splitlines() if line.startswith("pip install "))
    assert f'{project["name"]}[mlx]' in shlex.split(install)


def test_guide_passes_captured_hessians_to_affine(monkeypatch):
    guide = (TOOLS.parent / "docs/QUANTIZATION-GUIDE.md").read_text(encoding="utf-8")
    section = guide.split("### 3.1 ", 1)[1].split("### 3.2 ", 1)[0]
    calls = []
    monkeypatch.setattr(calibrate_cli, "cmd_calibrate", calls.append)
    monkeypatch.setattr(cli, "cmd_affine", calls.append)
    for line in section.replace("\\\n", " ").splitlines():
        if line.startswith(("jang calibrate ", "jang affine ")) and "--hessians" in line:
            monkeypatch.setattr(sys, "argv", shlex.split(line))
            cli.main()
    assert [args.command for args in calls] == ["calibrate", "affine"]
    capture, convert = calls
    assert capture.mode == "activations"
    assert capture.model == convert.model
    assert capture.hessians_out and capture.hessians_out == convert.hessians
