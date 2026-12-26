"""Smoke tests for the new --progress=json and --quiet-text global flags."""
import json
import subprocess
import sys

import pytest


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "jang_tools", *args],
        capture_output=True, text=True, check=False,
    )


def test_version_still_works():
    r = _run(["--version"])
    assert r.returncode == 0
    assert "jang-tools" in r.stdout


def test_help_lists_progress_flag():
    r = _run(["--help"])
    assert "--progress" in r.stdout
    assert "--quiet-text" in r.stdout


def test_progress_json_emits_jsonl_on_stderr_for_inspect():
    # inspect on a nonexistent path should emit a "done ok:false" JSON line
    r = _run(["--progress=json", "inspect", "/tmp/definitely_does_not_exist_xyz"])
    assert r.returncode != 0
    lines = [json.loads(l) for l in r.stderr.splitlines() if l.strip().startswith("{")]
    assert any(ev.get("type") == "done" and ev.get("ok") is False for ev in lines)


def test_convert_accepts_recommended_dtype(tmp_path, monkeypatch):
    from jang_tools import __main__ as cli, convert
    from jang_tools.recommend import recommend

    (tmp_path / "config.json").write_text('{"model_type":"llama","num_experts":512}')
    dtype = recommend(tmp_path)["recommended"]["force_dtype"]
    seen = []

    def record(**kwargs):
        seen.append(kwargs["force_dtype"])
        return {"actual_bits": 4, "total_weight_gb": 0}

    monkeypatch.setattr(convert, "convert_model", record)
    for spelling in (dtype, "bf16"):
        monkeypatch.setattr(sys, "argv", ["jang", "convert", str(tmp_path),
                            "-o", str(tmp_path / "out"), "--force-dtype", spelling])
        cli.main()
    assert seen == ["bf16", "bf16"]


def test_already_v2_upgrade_reports_success(tmp_path):
    import numpy as np
    from jang_tools.format.writer import write_jang_v2_model

    write_jang_v2_model(tmp_path, {"norm.weight": np.ones(64, np.float16)},
                        {"model_type": "llama"}, {})
    result = _run(["--progress=json", "upgrade", str(tmp_path)])
    assert result.returncode == 0 and "Already v2" in result.stdout
    events = [json.loads(line) for line in result.stderr.splitlines() if line.startswith("{")]
    assert [event["ok"] for event in events if event["type"] == "done"] == [True]


@pytest.mark.parametrize("level", [1, 2])
def test_readme_convert_and_inspect_examples_parse(monkeypatch, level):
    import shlex
    from pathlib import Path
    from jang_tools import __main__ as cli

    # Parse the examples without touching the example paths.
    monkeypatch.setattr(cli, "cmd_convert", lambda args: None)
    monkeypatch.setattr(cli, "cmd_inspect", lambda args: None)
    root = Path(__file__).resolve().parents[level]
    commands = set()
    for line in (root / "README.md").read_text(encoding="utf-8").splitlines():
        if line.startswith(("jang convert ", "jang inspect ", "jang info ")):
            argv = shlex.split(line)
            monkeypatch.setattr(sys, "argv", argv)
            cli.main()
            commands.add(argv[1])
    assert commands == {"convert", "inspect"}
