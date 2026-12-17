"""MiMo-V2.6-Flash-MOPD JANGHT allocator (INTERNAL, 2026-10-14). Port of glmt.allocate (GLM-5.3) / jang_tools.jangt.allocate.

Objective = predicted frozen-selection KL = sum over units of c[L][group] * held-out NMSE (mimot.sens c, mimot.curves
NMSE of the format AS SHIPPED: --gain w = weight-space unit gain, the GLM r2 rule). Units per MoE layer: gate_up (tied:
one fused kernel) and down; options JANGT K 2 / 2.5 / 3 and JANGH 2 / 3 / 4. Exact bytes for 256 experts.
Fixed bytes (computed, not estimated): text non-experts at affine-8 g64 (bf16 scales+biases) from the stage's shapes, norms
/ sinks bf16|fp32 as stored, routers + e_score bias fp32; vision tower BF16, audio encoder + speech embeddings BF16,
audio-tokenizer ENCODER (decoder = speech output only, not shipped), DFlash drafter affine-8 g64 (+ its small files).
Targets in GiB of the whole bundle on disk (shard payload; headers ~0.1 MiB each ignored).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

from jang_tools.jangt.allocate import solve
from jang_tools.jangt.expert_alloc import words_per_row_k

GIB = 2 ** 30
E, D, I = 256, 4096, 2048
B = {"BF16": 2, "F32": 4, "F16": 2, "U8": 1, "F8_E4M3": 1, "I64": 8}


def jt_bytes(proj: str, k) -> int:
    n, kin = (I, D) if proj in ("gate", "up") else (D, I)
    b = E * n * (words_per_row_k(kin, k) * 4 + 4 + 8 * 2) + E * 8 * 4 + kin * 4 + (E + 1) * 8 + E * 4
    if proj == "down":
        b += E * kin * 4
    return b


def jh_bytes(proj: str, bits: int) -> int:
    n, kin = (I, D) if proj in ("gate", "up") else (D, I)
    return E * n * (math.ceil(kin * bits / 32) * 4 + 2)


def a8(n, k):
    return n * k + n * (k // 64) * 2 * 2


def _hdr(f):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def fixed_bytes(src: Path, stage: Path) -> dict:
    out = {}
    ne = _hdr(stage / "nonexp.safetensors")
    t = 0
    for k, v in ne.items():
        sh = v["shape"]
        if len(sh) == 2 and k.endswith(".weight") and ".mlp.gate." not in k and sh[1] % 64 == 0:
            t += a8(*sh)
        else:
            t += math.prod(sh) * (4 if (".mlp.gate." in k or "sink" in k) else B[v["dtype"]])
    out["text_nonexpert_affine8"] = t
    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    med = {"visual": 0, "audio_encoder": 0, "speech_embeddings": 0}
    for f in sorted(set(wm.values())):
        if "ep0_" not in f:
            continue
        for k, v in _hdr(src / f).items():
            g = k.split(".")[0]
            if g in med:
                med[g] += math.prod(v["shape"]) * B[v["dtype"]]
    out.update({f"{g}_bf16": b for g, b in med.items()})
    at = _hdr(src / "audio_tokenizer/model.safetensors")
    out["audio_tokenizer_encoder"] = sum(math.prod(v["shape"]) * B[v["dtype"]] for k, v in at.items() if k.startswith("encoder."))
    dfl = _hdr(src / "dflash/dflash_draft_model.safetensors")
    out["dflash_affine8"] = sum(a8(*v["shape"]) if len(v["shape"]) == 2 and v["shape"][1] % 64 == 0 else math.prod(v["shape"]) * B[v["dtype"]]
                                for v in dfl.values()) + (src / "dflash/mask_embedding.pt").stat().st_size
    out["total"] = sum(out.values())
    return out


def units(C: dict, cw: dict, fmts_gu, fmts_dn, gain: str):
    U = {}
    sfx = "w" if gain == "w" else ""
    for L in sorted(int(x) for x in C):
        j = C[str(L)]

        def opt(f, grp):
            kind, k = f[:2], f[2:]
            key = f"{kind}_{'gate_up' if grp == 'gu' else 'down'}{k}{sfx}"
            if key not in j:
                return None
            kk = float(k); kk = int(kk) if kk.is_integer() else kk
            by = (2 * jt_bytes("gate", kk) if grp == "gu" else jt_bytes("down", kk)) if kind == "jt" else \
                 (2 * jh_bytes("gate", int(kk)) if grp == "gu" else jh_bytes("down", int(kk)))
            return (f, by, cw[(L, grp)] * j[key])
        U[(L, "gate_up")] = [o for o in (opt(f, "gu") for f in fmts_gu) if o]
        U[(L, "down")] = [o for o in (opt(f, "dn") for f in fmts_dn) if o]
    return U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True)
    ap.add_argument("--curves", required=True); ap.add_argument("--sens", required=True)
    ap.add_argument("--targets", default="92.5,93,93.5,94,94.5")
    ap.add_argument("--gain", choices=("w", "h"), default="w")
    ap.add_argument("--slack-gib", type=float, default=0.0, help="subtract from every target (byte-model error margin)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = json.loads(Path(a.curves).read_text()); layers = sorted(int(x) for x in C)
    S = json.loads(Path(a.sens).read_text())
    assert S.get("valid_for_planning"), "sens json is not valid for planning (debug / partial run)"
    S = S["layers"]
    missing = [L for L in layers if str(L) not in S]
    assert not missing, f"no sensitivity for layers {missing}"
    cw = {(L, g): S[str(L)][g]["c"] for L in layers for g in ("gu", "dn")}
    fx = fixed_bytes(Path(a.src), Path(a.stage))
    print("fixed bytes:", {k: f"{v/GIB:.3f} GiB" for k, v in fx.items()})
    res = {"gain": a.gain, "fixed": fx, "layers": layers}
    JH = ("jh2", "jh3", "jh4"); JT = ("jt2", "jt2.5", "jt3")
    sfx = "w" if a.gain == "w" else ""
    ref = sum(cw[(L, "gu")] * C[str(L)][f"jh_gate_up2{sfx}"] + cw[(L, "dn")] * C[str(L)][f"jh_down3{sfx}"] for L in layers)
    print(f"reference plan (JANGH gate/up 2 + down 3 everywhere): objective {ref:.5f}")
    res["ref_objective"] = ref
    for t in [float(x) for x in a.targets.split(",")]:
        budget = int((t - a.slack_gib) * GIB - fx["total"])
        for name, fg, fd in (("jangh_only", JH, JH), ("jangt_only", JT, JT), ("free", JT + JH, JT + JH)):
            ch, spent, obj = solve(units(C, cw, fg, fd, a.gain), budget)
            hist = {}
            for (L, p), c_ in ch.items():
                hist[f"{p}:{c_[0]}"] = hist.get(f"{p}:{c_[0]}", 0) + 1
            res[f"{t}:{name}"] = {"objective": obj, "experts_gib": spent / GIB, "total_gib": (spent + fx["total"]) / GIB,
                                  "bpw_experts": spent * 8 / (E * 3 * D * I * len(layers)),
                                  "formats": {f"{L}:{p}": c_[0] for (L, p), c_ in ch.items()}, "hist": hist}
            print(f"{t:5.1f} GiB {name:10s} objective {obj:.5f} ({obj/ref-1:+.1%} vs ref)  experts {spent/GIB:.2f} GiB "
                  f"({res[f'{t}:{name}']['bpw_experts']:.3f} bpw)  {dict(sorted(hist.items()))}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
