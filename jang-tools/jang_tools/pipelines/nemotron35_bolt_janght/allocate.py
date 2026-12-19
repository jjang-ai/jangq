"""Bolt JANGHT allocator (INTERNAL, 2026-10-15). Port of mimot.allocate (<- glmt.allocate / jang_tools.jangt.allocate).

Objective = predicted frozen-selection KL = sum over units of c[L][group] * held-out NMSE (boltt.sens c x boltt.curves NMSE
of the format AS SHIPPED; --gain w = weight-space unit gain, the GLM r2 rule). Units per MoE layer: gate_up (= fc1, ONE
matrix (I, 1024)) and down (= fc2, (1024, I)); options JANGT K 2 / 2.5 / 3 and JANGH 2 / 3 / 4. Exact bytes per layer
(Bolt: per-layer E 240-496 and I 1536-2560).
Fixed bytes (computed from the BF16 headers, not estimated): non-expert linears at affine g64 (bf16 scales + biases) with
--mamba-bits for Mamba-2 in/out_proj, --shared-bits for the shared experts, --rest-bits for attention q/k/v/o, latent
fc1/fc2, lm_head and embeddings; routers / norms / conv1d / A_log / D / dt_bias as stored; vision tower + projector as
stored (BF16) unless --vision-bits.
Targets in GiB of the shard payload (NVIDIA's "24GB" release is 24.1e9 bytes = 22.45 GiB).
"""
from __future__ import annotations

import pathlib
import argparse
import json
import math
import re
import struct
from pathlib import Path

from jang_tools.jangt.allocate import solve
from jang_tools.jangt.expert_alloc import words_per_row_k

GIB = 2 ** 30
DT = {"BF16": 2, "F32": 4, "F16": 2, "U8": 1, "I64": 8}
MAMBA = re.compile(r"mixer\.(in|out)_proj\.weight$")
SHARED = re.compile(r"mixer\.shared_experts\.(up|down)_proj\.weight$")
REST = re.compile(r"(mixer\.[qkvo]_proj\.weight|mixer\.fc[12]_latent_proj\.weight|lm_head\.weight|embeddings\.weight)$")
EXPERT = re.compile(r"mixer\.experts\.\d+\.")


def jt_bytes(E, n, kin, k, down) -> int:
    b = E * n * (words_per_row_k(kin, k) * 4 + 4 + 8 * 2) + E * 8 * 4 + kin * 4 + (E + 1) * 8 + E * 4
    if down:
        b += E * kin * 4
    return b


def jh_bytes(E, n, kin, bits) -> int:
    return E * n * (math.ceil(kin * bits / 32) * 4 + 2)


def affine(n, k, bits, gs=64):
    return n * k * bits // 8 + n * (k // gs) * 2 * 2


def _hdr(f):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def fixed_bytes(src: Path, mamba_bits: int, shared_bits: int, rest_bits: int, vision_bits: int) -> dict:
    out = {"mamba": 0, "shared": 0, "rest_linear": 0, "router_norm_ssm": 0, "vision": 0}
    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted(set(wm.values()))
    for f in files:
        for k, v in _hdr(src / f).items():
            sh, nb = v["shape"], math.prod(v["shape"]) * DT[v["dtype"]]
            if EXPERT.search(k):
                continue
            if not k.startswith("language_model."):
                if vision_bits and len(sh) == 2 and k.endswith(".weight") and sh[1] % 64 == 0:
                    out["vision"] += affine(sh[0], sh[1], vision_bits)
                else:
                    out["vision"] += nb
            elif MAMBA.search(k):
                out["mamba"] += affine(*sh, mamba_bits)
            elif SHARED.search(k):
                out["shared"] += affine(*sh, shared_bits)
            elif REST.search(k):
                out["rest_linear"] += affine(*sh, rest_bits)
            else:
                out["router_norm_ssm"] += nb
    side = src / "model-summary-idxs.safetensors"
    if side.exists():
        out["vision"] += sum(math.prod(v["shape"]) * DT[v["dtype"]] for v in _hdr(side).values())
    out["total"] = sum(out.values())
    return out


def units(C: dict, cw: dict, bc: list, D: int, fmts, gain: str):
    U = {}
    sfx = "w" if gain == "w" else ""
    for L in sorted(int(x) for x in C):
        j = C[str(L)]; E, I = bc[L]["n_routed_experts"], bc[L]["moe_intermediate_size"]

        def opt(f, grp):
            kind, k = f[:2], f[2:]
            key = f"{kind}_{'gate_up' if grp == 'gu' else 'down'}{k}{sfx}"
            if key not in j:
                return None
            kk = float(k); kk = int(kk) if kk.is_integer() else kk
            n, kin = (I, D) if grp == "gu" else (D, I)
            by = jt_bytes(E, n, kin, kk, grp == "dn") if kind == "jt" else jh_bytes(E, n, kin, int(kk))
            return (f, by, cw[(L, grp)] * j[key])
        U[(L, "gate_up")] = [o for o in (opt(f, "gu") for f in fmts) if o]
        U[(L, "down")] = [o for o in (opt(f, "dn") for f in fmts) if o]
    return U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--curves", required=True); ap.add_argument("--sens", required=True)
    ap.add_argument("--targets", default="21.8,22.1,22.45,22.8")
    ap.add_argument("--gain", choices=("w", "h"), default="w")
    ap.add_argument("--mamba-bits", type=int, default=4); ap.add_argument("--shared-bits", type=int, default=4)
    ap.add_argument("--rest-bits", type=int, default=8); ap.add_argument("--vision-bits", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(pathlib.Path(Path(a.src) / "config.json").read_text())["llm_config"]; bc = cfg["block_configs"]; D = cfg["moe_latent_size"]
    C = json.loads(Path(a.curves).read_text()); layers = sorted(int(x) for x in C)
    moe_layers = [i for i, b in enumerate(bc) if b["block_type"] == "moe"]
    assert layers == moe_layers, f"curves cover {len(layers)} of {len(moe_layers)} MoE layers"
    S = json.loads(Path(a.sens).read_text())
    assert S.get("valid_for_planning"), "sens json is not valid for planning (debug / partial run)"
    S = S["layers"]
    missing = [L for L in layers if str(L) not in S]
    assert not missing, f"no sensitivity for layers {missing}"
    cw = {(L, g): S[str(L)][g]["c"] for L in layers for g in ("gu", "dn")}
    fx = fixed_bytes(Path(a.src), a.mamba_bits, a.shared_bits, a.rest_bits, a.vision_bits)
    print("fixed bytes:", {k: f"{v/GIB:.3f} GiB" for k, v in fx.items()})
    n_exp_params = sum(bc[L]["n_routed_experts"] * 2 * D * bc[L]["moe_intermediate_size"] for L in layers)
    res = {"gain": a.gain, "fixed": fx, "layers": layers, "nonexpert_bits": {"mamba": a.mamba_bits, "shared": a.shared_bits,
           "rest": a.rest_bits, "vision": a.vision_bits or "bf16"}, "expert_params": n_exp_params}
    JH = ("jh2", "jh3", "jh4"); JT = ("jt2", "jt2.5", "jt3")
    sfx = "w" if a.gain == "w" else ""
    ref = sum(cw[(L, "gu")] * C[str(L)][f"jh_gate_up2{sfx}"] + cw[(L, "dn")] * C[str(L)][f"jh_down2{sfx}"] for L in layers)
    print(f"reference plan (JANGH 2 everywhere): objective {ref:.5f}")
    res["ref_objective"] = ref
    for t in [float(x) for x in a.targets.split(",")]:
        budget = int(t * GIB - fx["total"])
        for name, fm in (("jangh_only", JH), ("jangt_only", JT), ("free", JT + JH)):
            try:
                ch, spent, obj = solve(units(C, cw, bc, D, fm, a.gain), budget)
            except (Exception, SystemExit) as e:         # e.g. all-jt2 does not fit this target (solve exits): infeasible, not fatal
                print(f"{t:6.2f} GiB {name:10s} infeasible: {e}", flush=True); continue
            hist = {}
            for (L, p), c_ in ch.items():
                hist[f"{p}:{c_[0]}"] = hist.get(f"{p}:{c_[0]}", 0) + 1
            res[f"{t}:{name}"] = {"objective": obj, "experts_gib": spent / GIB, "total_gib": (spent + fx["total"]) / GIB,
                                  "total_gb": (spent + fx["total"]) / 1e9, "bpw_experts": spent * 8 / n_exp_params,
                                  "formats": {f"{L}:{p}": c_[0] for (L, p), c_ in ch.items()}, "hist": hist}
            print(f"{t:6.2f} GiB {name:10s} objective {obj:.5f} ({obj/ref-1:+.1%} vs ref)  experts {spent/GIB:.2f} GiB "
                  f"({res[f'{t}:{name}']['bpw_experts']:.3f} bpw)  total {(spent + fx['total'])/1e9:.2f} GB  {dict(sorted(hist.items()))}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
