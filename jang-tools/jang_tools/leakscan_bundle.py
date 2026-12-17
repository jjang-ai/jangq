"""Pre-publish leak scan for a model bundle.

Created by Jinho Jang (eric@osaurus.ai) — 2026-08-22.

Run before every push. Two classes of leak, both of which have actually
happened in this project:

  1. **AI attribution** — any co-author trailer, "generated with", assistant
     names. Absolute rule: none of it reaches a public surface.
  2. **Internal research / paths** — internal doc names, local filesystem
     paths, hostnames, and method detail we do not publish. A competitor
     replicated a pipeline from published docs within days; the card should
     describe what the artifact IS, not how it was derived.

Exits non-zero on any hit, naming file and line. Fail closed: an unreadable
text file is reported rather than skipped silently.

    python -m jang_tools.leakscan_bundle <bundle_dir> [more...]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEXT_SUFFIXES = {".md", ".json", ".txt", ".py", ".yaml", ".yml"}
# tokenizer.json / index are huge machine files with no prose — skip by name.
SKIP_NAMES = {"tokenizer.json", "model.safetensors.index.json"}

PATTERNS: list[tuple[str, str]] = [
    (r"(?i)co-authored-by:\s*claude", "AI attribution"),
    (r"(?i)\bgenerated with\b.*\b(claude|copilot|gpt|codex)\b", "AI attribution"),
    (r"(?i)\b(claude|anthropic)\b", "AI attribution"),
    (r"(?i)\bgithub copilot\b", "AI attribution"),
    (r"(?i)\bchatgpt\b", "AI attribution"),
    (r"(?i)\bai[- ]assisted\b", "AI attribution"),
    (r"/Users/[a-z]+/", "local filesystem path"),
    (r"(?i)docs/internal", "internal doc reference"),
    (r"(?i)\bfeedback_[a-z0-9_]+\b", "internal memory reference"),
    (r"(?i)\berics?-m5-max\b|\bexploit\.(team|bot)\b", "internal hostname"),
    (r"(?i)\bkimi_v3_calib\b|corpus_v3\.jsonl", "internal corpus path"),
]


def scan(path: Path) -> list[tuple[Path, int, str, str]]:
    hits = []
    for f in sorted(path.rglob("*")):
        if not f.is_file() or f.name in SKIP_NAMES:
            continue
        if f.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = f.read_text(errors="strict")
        except (UnicodeDecodeError, OSError) as e:
            hits.append((f, 0, "UNREADABLE", f"could not scan: {e}"))
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for pat, label in PATTERNS:
                if re.search(pat, line):
                    hits.append((f, i, label, line.strip()[:120]))
    return hits


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    rc = 0
    for d in argv[1:]:
        p = Path(d).expanduser()
        hits = scan(p)
        if hits:
            rc = 1
            print(f"  ✗ {p.name}: {len(hits)} leak(s)")
            for f, ln, label, snippet in hits:
                print(f"      {f.relative_to(p)}:{ln}  [{label}]  {snippet}")
        else:
            print(f"  ✓ {p.name}: clean")
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
