"""Plan files (module path -> bits) for Nanbeige4.3-33B allocation work (INTERNAL, 2026-10-25)."""
import json, sys
from pathlib import Path

NL = 52
CLS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PFX = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
       "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


def modules():
    out = {}
    for L in range(NL):
        for c in CLS:
            out[f"model.layers.{L}.{PFX[c]}.{c}"] = c
    out["lm_head"] = "lm_head"; out["model.embed_tokens"] = "embed_tokens"
    return out


def uniform(b, **raise_cls):
    return {m: raise_cls.get(c, b) for m, c in modules().items()}


if __name__ == "__main__":
    d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
    (d / "u4.json").write_text(json.dumps(uniform(4)))
    for c in CLS + ("lm_head", "embed_tokens"):
        (d / f"u4_{c}8.json").write_text(json.dumps(uniform(4, **{c: 8})))
    (d / "m4.json").write_text(json.dumps(uniform(4, q_proj=8, k_proj=8, v_proj=8, o_proj=8)))
    print(sorted(p.name for p in d.glob("*.json")))
