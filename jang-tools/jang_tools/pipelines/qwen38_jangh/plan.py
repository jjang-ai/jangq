"""Qwen3.8-Flash-Next JANGH build plan: expert bits per layer + resident-set formats + exact byte ledger (INTERNAL).

Inputs
  --source   bf16 source dir (headers give exact parameter counts per component)
  --curves   q38/curves.py output (held-out NMSE per layer for JANGH 2/3/4/6/8 and affine 3/4/6/8; recipe m_min)
  --experts  "6" (uniform JANGH bits) | "auto:<tol>" : per layer the LOWEST bits whose joint held-out NMSE is within
             (1+tol) x the 8-bit JANGH floor of that layer (HQ rule: quality first, SSD bytes second)
  --resident "gdn=4,qsa=6,idx=8,shared=6,ple=8,emb=8,head=8,vision=4,mtp=4" affine bits (g64; PLE table 8-bit g32
             always; routers/norms/mHC mixers/gates kept bf16)
Outputs
  <out>/plan.json : expert_bits {"L:gate"...}, recipe_m_min, resident, ledger (GiB per component), totals
  <out>/bit_map.json : for jang_tools.qwen4_exp.convert_driver (routed experts "skip")
"""
from __future__ import annotations
import os

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("JANG_WORK", "./work"))))
from q38.stream_fwd import read_headers  # noqa: E402

E, D, I = 512, 2560, 640
KEEP_SUFFIXES = ("A_log", "dt_bias", "conv1d.weight", "norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
                 "q_norm.weight", "k_norm.weight", "q_layernorm.weight", "k_layernorm.weight", "layer_multipliers",
                 "ngram_heads_offsets", "ngram_heads_vocab_sizes", "block_inject_weight.weight", "shared_expert_gate.weight",
                 "input_mix_weight_down.weight", "input_mix_weight_up.weight", "pos_embed.weight", "patch_embed.proj.bias", "mlp.gate.weight")


def component(k: str) -> str:
    if k.startswith("mtp."):
        return "mtp"
    if k.startswith("model.visual."):
        return "vision"
    if ".ngram_embedding.shard_" in k:
        return "ple_table"
    if ".mlp.experts." in k:
        return "experts"
    if "embed_tokens" in k:
        return "emb"
    if k == "lm_head.weight":
        return "head"
    if ".linear_attn." in k:
        return "gdn"
    if ".self_attn.indexer." in k:
        return "idx"
    if ".self_attn." in k:
        return "qsa"
    if ".mlp.shared_expert." in k:
        return "shared"
    if ".ple." in k:
        return "ple"
    return "keep"


def affine_bytes(n: int, bits: int, gs: int) -> int:
    return n * bits // 8 + (n // gs) * 4                    # packed + fp16 scale + fp16 bias per group


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True); ap.add_argument("--curves", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--experts", default="auto:0.5"); ap.add_argument("--resident", required=True)
    ap.add_argument("--tie-gate-up", action="store_true", default=True)
    a = ap.parse_args()
    H = read_headers(Path(a.source))
    curves = json.loads(Path(a.curves).read_text())
    res = {}
    for item in a.resident.split(","):
        g, _, v = item.partition("="); res[g] = int(v)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # ---- expert bits
    ebits, mmin, per_layer = {}, {}, {}
    for L in range(48):
        c = curves[str(L)]
        mmin[str(L)] = {"gu": c["gu_m_min"], "dn": c["dn_m_min"]}
        if a.experts.startswith("auto:"):
            tol = float(a.experts.split(":")[1])
            floor = c["jangh_joint8"]
            b = next(b_ for b_ in (2, 3, 4) if f"jangh_joint{b_}" in c and c[f"jangh_joint{b_}"] <= (1 + tol) * floor) if c["jangh_joint4"] <= (1 + tol) * floor else 4
        elif a.experts.startswith("lift:"):
            # lift:<GiB>[:<base>:<lifted>] — default 2->3 (JANGH2); JANGH4 uses lift:<GiB>:4:6 (floor 4, lifts to 6)
            lp = a.experts.split(":")
            lift_base, lift_to = (int(lp[2]), int(lp[3])) if len(lp) == 4 else (2, 3)
            assert lift_base in (2, 3, 4, 6, 8) and lift_to in (2, 3, 4, 6, 8) and lift_to > lift_base, a.experts
            b = lift_base                                       # lifted below, after the ledger of the resident set is known
        else:
            b = int(a.experts)
        for p in ("gate", "up", "down"):
            ebits[f"{L}:{p}"] = b
        per_layer[L] = {"bits": b, "joint_nmse": c[f"jangh_joint{b}"], "floor8": c["jangh_joint8"],
                        "affine_same_bits": c.get(f"affine_joint{b}"), "affine8": c.get("affine_joint8")}
    # ---- lift rule: start all-<base>, promote whole layers to <lifted> (gate/up/down) by held-out NMSE drop per extra byte
    # until the RESIDENT budget (experts + resident affine set) is reached; the budget is Eric's RAM target.
    # Granularity is a layer: the runtime holds ONE bit width per stacked projection (all experts of a layer share it).
    if a.experts.startswith("lift:"):
        budget = float(a.experts.split(":")[1]) * 2 ** 30
        def expert_bytes(b):
            return 2 * E * I * (D * b // 8 + 2) + E * D * (I * b // 8 + 2)
        resident_fixed = 0
        for k, (f, dt, shp) in H.items():
            n = 1
            for s_ in shp:
                n *= s_
            comp = component(k)
            if comp in ("experts", "ple_table") or (comp == "mtp" and res.get("mtp", 4) == 0):
                continue
            keep = any(k.endswith(s_) for s_ in KEEP_SUFFIXES) or len(shp) < 2 or dt in ("I64", "I32") or shp[-1] % 32 != 0
            resident_fixed += n * (4 if dt == "F32" else 2) if keep else affine_bytes(n, res.get(comp, 8), 64)
        lb, lt = lift_base, lift_to
        # GGUF-style granularity (Eric 2026-10-04: "best quality … KL per GB"): the unit is one stacked projection group
        # of one layer — gate+up together (one fused gate/up walk in both runtimes, so they share a width) or down —
        # ranked by held-out NMSE drop per extra byte. The curves are additive (joint ≈ gate_up + down at every width),
        # so per-projection gains are comparable. Down is half the bytes of gate+up, and its 4-bit error is often larger.
        def gu_bytes(b):
            return 2 * E * I * (D * b // 8 + 2)
        def dn_bytes(b):
            return E * D * (I * b // 8 + 2)
        used = resident_fixed + 48 * expert_bytes(lb)
        units = []
        for L in range(48):
            c = curves[str(L)]
            units.append(((c[f"jangh_gate_up{lb}"] - c[f"jangh_gate_up{lt}"]) / (gu_bytes(lt) - gu_bytes(lb)), L, "gu", gu_bytes(lt) - gu_bytes(lb)))
            units.append(((c[f"jangh_down{lb}"] - c[f"jangh_down{lt}"]) / (dn_bytes(lt) - dn_bytes(lb)), L, "dn", dn_bytes(lt) - dn_bytes(lb)))
        lifted = []
        for g, L, kind, step in sorted(units, reverse=True):
            if g <= 0:
                break
            if used + step > budget:
                continue                                     # a smaller unit may still fit
            used += step; lifted.append((L, kind))
            for p in (("gate", "up") if kind == "gu" else ("down",)):
                ebits[f"{L}:{p}"] = lt
        for L in range(48):
            c = curves[str(L)]
            gu_b, dn_b = ebits[f"{L}:gate"], ebits[f"{L}:down"]
            per_layer[L].update({"bits": max(gu_b, dn_b), "gate_up_bits": gu_b, "down_bits": dn_b,
                                 "joint_nmse": c[f"jangh_gate_up{gu_b}"] + c[f"jangh_down{dn_b}"]})
        n_gu = sum(1 for _, k in lifted if k == "gu"); n_dn = len(lifted) - n_gu
        nmse_before = sum(curves[str(L)][f"jangh_joint{lb}"] for L in range(48))
        nmse_after = sum(per_layer[L]["joint_nmse"] for L in range(48))
        print(f"lift rule (per projection): resident fixed {resident_fixed/2**30:.2f} GiB, all-{lb}-bit experts {48*expert_bytes(lb)/2**30:.2f} GiB, "
              f"budget {budget/2**30:.1f} GiB, used {used/2**30:.2f} GiB -> {n_dn} down + {n_gu} gate/up groups lifted to {lt}-bit; "
              f"summed layer NMSE {nmse_before:.4f} -> {nmse_after:.4f}")
        print("  down lifted:", sorted(L for L, k in lifted if k == "dn"))
        print("  gate/up lifted:", sorted(L for L, k in lifted if k == "gu"))
    # ---- byte ledger
    ledger = defaultdict(int); params = defaultdict(int)
    for k, (f, dt, shp) in H.items():
        n = 1
        for s in shp:
            n *= s
        comp = component(k)
        if comp == "mtp" and res.get("mtp", 4) == 0:
            continue                                         # MTP dropped from the bundle (the ~30 GB build, as on JANG_1L)
        params[comp] += n
        keep = any(k.endswith(s) for s in KEEP_SUFFIXES) or len(shp) < 2 or dt in ("I64", "I32") or shp[-1] % 32 != 0
        if comp == "experts":
            L = int(k.split(".layers.")[1].split(".")[0])
            b = ebits[f"{L}:gate"]
            if k.endswith("gate_up_proj"):
                ledger[comp] += 2 * E * I * (D * b // 8 + 2)
            else:
                ledger[comp] += E * D * (I * ebits[f"{L}:down"] // 8 + 2)
        elif comp == "ple_table":
            ledger[comp] += affine_bytes(n, 8, 32)
        elif keep:
            ledger["keep"] += n * (4 if dt == "F32" else 2)
        else:
            bits = res.get(comp, 8)
            ledger[comp] += affine_bytes(n, bits, 64)
    GiB = 2 ** 30
    resident_comps = ("gdn", "qsa", "idx", "shared", "ple", "emb", "head", "vision", "mtp", "keep")
    resident_gib = sum(ledger[c] for c in resident_comps) / GiB
    total_gib = sum(ledger.values()) / GiB
    # SSD bytes per decoded token on a full expert miss (10 experts x 48 layers) + 16 PLE rows
    bpt = sum(10 * (2 * I * (D * ebits[f"{L}:gate"] // 8 + 2) + D * (I * ebits[f"{L}:down"] // 8 + 2)) for L in range(48))
    plan = {"expert_bits": ebits, "recipe_m_min": mmin, "expert_rule": a.experts, "per_layer": per_layer, "resident": res,
            "ple_table": {"mode": "affine", "bits": 8, "group_size": 32},
            "ledger_gib": {k: round(v / GiB, 3) for k, v in sorted(ledger.items())},
            "params": {k: int(v) for k, v in sorted(params.items())},
            "total_gib": round(total_gib, 3), "resident_gib": round(resident_gib, 3),
            "ssd_gib": round((ledger["experts"] + ledger["ple_table"]) / GiB, 3),
            "expert_bytes_per_token_full_miss_mb": round(bpt / 1e6, 1)}
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    bm = {"default": {"bits": 8, "group_size": 64},
          "language_model.layers.*.mlp.switch_mlp": "skip",
          # MoE routers stay unquantized (KEEP_SUFFIXES; the scorer never quantizes them). Without these two entries the
          # converter fell through to "default"/"mtp" and stored them 8-/4-bit — finalize caught it (2026-10-02).
          "language_model.layers.*.mlp.gate.weight": "keep",
          "mtp.layers.*.mlp.gate.weight": "keep",
          "mtp.layers.*.mlp.switch_mlp": {"bits": res.get("mtp", 4), "group_size": 64},
          "mtp": {"bits": res.get("mtp", 4), "group_size": 64},
          "language_model.layers.*.ple.ngram_embedding": {"bits": 8, "group_size": 32},
          "language_model.layers.*.ple.key_proj": {"bits": res["ple"], "group_size": 64},
          "language_model.layers.*.ple.value_proj": {"bits": res["ple"], "group_size": 64},
          "language_model.layers.*.linear_attn": {"bits": res["gdn"], "group_size": 64},
          "language_model.layers.*.self_attn.indexer": {"bits": res["idx"], "group_size": 64},
          "language_model.layers.*.self_attn": {"bits": res["qsa"], "group_size": 64},
          "language_model.layers.*.mlp.shared_expert": {"bits": res["shared"], "group_size": 64},
          "language_model.embed_tokens": {"bits": res["emb"], "group_size": 64},
          "lm_head": {"bits": res["head"], "group_size": 64},
          "visual": {"bits": res.get("vision", 4), "group_size": 64}}
    (out / "bit_map.json").write_text(json.dumps(bm, indent=1))
    print(json.dumps({k: plan[k] for k in ("ledger_gib", "total_gib", "resident_gib", "ssd_gib", "expert_bytes_per_token_full_miss_mb", "expert_rule")}, indent=1))
    hist = defaultdict(int)
    for L in range(48):
        hist[per_layer[L]["bits"]] += 1
    print("expert bits histogram (layers):", dict(hist))


if __name__ == "__main__":
    main()
