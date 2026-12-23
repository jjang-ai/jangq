"""Reject private working documents, local paths, and internal/external leaks before publication."""
from pathlib import PurePosixPath
import re
import subprocess
import sys

PRIVATE_PREFIXES = (
    "docs/internal/", "docs/plans/", "docs/runtime/", "docs/superpowers/",
    "research/", "notes/", "botes/", ".agents/", ".claude/", ".codex/",
    "proof-artifacts/", "screen-recordings/", "reports/", "ralph_runner/results/",
)
PRIVATE_NAMES = {
    "AGENTS.md", "CLAUDE.md", "HANDOFF.md", "PLAN.md", "TODO.md",
    "AUDIT_CHECKLIST.md", "INVESTIGATION_LOG.md", "PROMPT.md",
}
SCAN_SUFFIXES = {".md", ".rst", ".txt", ".py", ".swift", ".sh", ".json", ".toml", ".yml", ".yaml"}
SELF_EXEMPT = {
    ".github/scripts/check_public_hygiene.py",
    ".github/tests/test_public_hygiene.py",
    "jang-tools/jang_tools/leakscan_bundle.py",
}


def violations(path: str, content: bytes = b"") -> list[str]:
    p = PurePosixPath(path)
    reasons = []
    if path.startswith(PRIVATE_PREFIXES) or p.name in PRIVATE_NAMES:
        reasons.append("private document or evidence path")
    if path in SELF_EXEMPT:
        return reasons
    if p.suffix.lower() in SCAN_SUFFIXES and content:
        text = content.decode("utf-8", errors="replace")
        if re.search(r"(?im)^>?.*(?:required sub-skill|for claude:|internal only|do not publish).*$", text):
            reasons.append("internal document marker")
        if re.search(r"/Users/eric/|/Volumes/Eric|/private/tmp/claude|erics-m5-max|erics-mac-studio|~/dsv41/|~/minicpm47/|~/d3t/|/tmp/glm5tf", text):
            reasons.append("maintainer-specific machine path")
        if re.search(r"(?i)\b(?:feedback_[a-z0-9_]+|co-authored-by|claude_code|src_claude_code)\b", text):
            reasons.append("internal memory or AI attribution reference")
        if re.search(r"(?i)\b(?:dealignai|CRACK|abliterat|UNCENSORED|QuIP#|QTIP|ExLlamaV?3|BRECQ|Unsloth)\b", text):
            reasons.append("disallowed external or internal project reference")
    return reasons


def main() -> int:
    paths = subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0")
    failures = []
    for raw in filter(None, paths):
        path = raw.decode("utf-8")
        # Read staged bytes, not a possibly unsanitized working copy.
        content = b""
        if PurePosixPath(path).suffix.lower() in SCAN_SUFFIXES and path not in SELF_EXEMPT:
            content = subprocess.check_output(["git", "show", ":" + path])
        reasons = violations(path, content)
        if reasons:
            failures.append((path, reasons))
    for path, reasons in failures:
        print(path + ": " + "; ".join(reasons), file=sys.stderr)
    if failures:
        return 1
    print("Public document & code hygiene boundary: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
