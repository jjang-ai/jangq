"""Remember the settings of an unfinished conversion, so a resume can't mix parts made with different ones."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

RECORD = ".jang_run_settings.json"


def file_stamp(path: Optional[str | Path]) -> Optional[list[int]]:
    """Size and modification time: enough to notice that a large input file was replaced."""
    if not path:
        return None
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]


def begin_run(out_dir: Path, settings: dict[str, Any], *, has_parts: bool) -> None:
    """Record ``settings`` in ``out_dir``; fail if its finished parts were made with other settings."""
    record = out_dir / RECORD
    settings = json.loads(json.dumps(settings))
    if has_parts:
        if record.exists():
            old = json.loads(record.read_text(encoding="utf-8"))
            # Compared as text: between equally long bit-map patterns the first one wins, so order counts
            changed = sorted(
                k for k in old.keys() | settings.keys() if json.dumps(old.get(k)) != json.dumps(settings.get(k))
            )
            if changed:
                raise ValueError(
                    f"{out_dir} holds an unfinished conversion with other settings (changed: {', '.join(changed)}). "
                    "Resume with the same settings, or choose a new directory."
                )
        else:
            print(f"  Resume: {out_dir} has no record of its settings; assuming they are the same", flush=True)
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    tmp.replace(record)


def end_run(out_dir: Path) -> None:
    """Drop the record once the bundle is complete."""
    (out_dir / RECORD).unlink(missing_ok=True)
