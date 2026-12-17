"""Add explicit per-shard PLE bit_map rules (vmlx-swift format) to an assembled bundle's config.json, from its own
per-module quantization entries (same transform as q38/assemble.py since 2026-10-02)."""
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "config.json"; c = json.loads(p.read_text()); q = c["quantization"]; jc = c["jang_config"]
ple = {}
for mk, mv in q.items():
    if ".ple.ngram_embedding.shards." in mk and isinstance(mv, dict) and "bits" in mv:
        shard = int(mk.rsplit(".", 1)[1])
        ple[f"language_model.layers.*.ple.ngram_embedding.shards.{shard}.weight"] = {"bits": int(mv["bits"]), "group_size": int(mv["group_size"])}
assert len(ple) == 128, len(ple)
jc["bit_map"].pop("language_model.layers.*.ple.ngram_embedding", None)
jc["bit_map"].update(dict(sorted(ple.items(), key=lambda kv: int(kv[0].split(".shards.")[1].split(".")[0]))))
p.write_text(json.dumps(c, indent=1)); print(len(ple), "PLE shard rules", set(json.dumps(v) for v in ple.values()))
