"""Add the top-level jang_config `drafter` block to an assembled Ripple bundle (INTERNAL, 2026-11-06). Metadata only: weights are not touched.
Recomputes the draft sha256 and refuses unless it matches dflash2/provenance.json. Writes a temp file and renames it atomically.
Usage: ripple_stamp_drafter.py <bundle> <vmlx_root>
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ripple_assemble import drafter_block, sha  # noqa: E402

B = Path(sys.argv[1]); dd = B / "dflash2"
prov = json.loads((dd / "provenance.json").read_text())
got = sha(dd / "model.safetensors"); assert got == prov["weight_sha256"], f"draft sha {got} != provenance {prov['weight_sha256']}"
jc = json.loads((B / "jang_config.json").read_text())
jc["drafter"] = drafter_block(got, (dd / "model.safetensors").stat().st_size)
tmp = B / ".jang_config.json.tmp"; tmp.write_text(json.dumps(jc, indent=1)); os.replace(tmp, B / "jang_config.json")
back = json.loads((B / "jang_config.json").read_text()); assert back["drafter"] == jc["drafter"]
sys.path.insert(0, sys.argv[2])
from vmlx_engine.speculative import _bundled_dflash2_target, find_bundled_dflash2  # noqa: E402
p = find_bundled_dflash2(str(B)); assert p and Path(p).name == "dflash2", p
print(json.dumps({"bundle": str(B), "drafter": back["drafter"], "vmlx_finds": p, "vmlx_target_and_bits": _bundled_dflash2_target(p)}, indent=1))
