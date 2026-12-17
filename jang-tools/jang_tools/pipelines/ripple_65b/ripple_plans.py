"""Plan files (module path -> bits) for Ripple-65B (INTERNAL, 2026-11-05). JANG_4M: FFN affine 4, attention + embed + lm_head affine 8."""
import json, sys
from pathlib import Path

NL = 80
CLS = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PFX = {c: "self_attn" for c in ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj")} | {c: "mlp" for c in ("gate_proj", "up_proj", "down_proj")}
SHAPES = {"q_proj": 10240 * 5120, "k_proj": 1024 * 5120, "v_proj": 1024 * 5120, "g_proj": 10240 * 5120, "o_proj": 5120 * 10240,
          "gate_proj": 40960 * 5120, "up_proj": 40960 * 5120, "down_proj": 5120 * 40960}
VOCAB = 100352
ALL = CLS + ("lm_head", "embed_tokens")


def modules():
    out = {}
    for L in range(NL):
        for c in CLS:
            out[f"model.layers.{L}.{PFX[c]}.{c}"] = c
    out["lm_head"] = "lm_head"; out["model.embed_tokens"] = "embed_tokens"
    return out


def numel(c):
    return VOCAB * 5120 if c in ("lm_head", "embed_tokens") else SHAPES[c]


def nbytes(plan):
    """Tensor bytes of a plan: codes + bf16 scale + bf16 bias per 64-element group. Norms and lambda excluded."""
    m = modules()
    return sum(numel(m[k]) * b / 8 + numel(m[k]) / 64 * 4 for k, b in plan.items())


def uniform(b, **raise_cls):
    return {m: raise_cls.get(c, b) for m, c in modules().items()}


def m4():
    return uniform(4, q_proj=8, k_proj=8, v_proj=8, g_proj=8, o_proj=8, lm_head=8, embed_tokens=8)


UP = {2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 8: 8}
B6 = dict(q_proj=6, k_proj=6, v_proj=6, g_proj=6, o_proj=6, lm_head=6, embed_tokens=6, gate_proj=4, up_proj=4, down_proj=4)


def local_base():
    """Operating point near JANG_4M from which every class can still move: attention + head at 6, FFN at 4. Sensitivities at uniform 4-bit did not predict JANG_4M."""
    return {m: B6[c] for m, c in modules().items()}


if __name__ == "__main__":
    d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
    (d / "u4.json").write_text(json.dumps(uniform(4)))
    for c in ALL:
        (d / f"u4_{c}8.json").write_text(json.dumps(uniform(4, **{c: 8})))
    (d / "m4.json").write_text(json.dumps(m4()))
    (d / "b6.json").write_text(json.dumps(local_base()))
    for c in ALL:
        (d / f"b6_{c}.json").write_text(json.dumps({m: (UP[B6[c]] if k == c else B6[k]) for m, k in modules().items()}))
    for p in sorted(d.glob("*.json")):
        print(p.name, round(nbytes(json.loads(p.read_text())) / 1e9, 2), "GB")
