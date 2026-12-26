"""Every module in the package has to parse, also the ones no other test imports."""

from pathlib import Path

PACKAGE = Path(__file__).parent.parent / "jang_tools"


def test_every_module_compiles():
    broken = []
    for path in sorted(PACKAGE.rglob("*.py")):
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            broken.append(f"{path.relative_to(PACKAGE)}:{exc.lineno}: {exc.msg}")
    assert not broken, "\n".join(broken)
