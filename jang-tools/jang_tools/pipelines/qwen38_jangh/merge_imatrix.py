import os
"""Merge the H200 capture diag (backbone) with the MTP capture (mtp.*) into ONE imatrix file for
jang_tools.qwen4_exp.convert --imatrix. Fails closed if any MTP linear that the converter will quantize lacks a diag."""
import sys, json
import mlx.core as mx
base, mtp, out = sys.argv[1], sys.argv[2], sys.argv[3]
b = dict(mx.load(base)); m = dict(mx.load(mtp))
assert not any(k.startswith("mtp.") for k in b), "backbone diag already has mtp keys"
need = ["mtp.fc_embedding", "mtp.fc_hidden", "mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.k_proj",
        "mtp.layers.0.self_attn.v_proj", "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.self_attn.indexer.index_qk_proj",
        "mtp.layers.0.mlp.shared_expert.gate_proj", "mtp.layers.0.mlp.shared_expert.up_proj", "mtp.layers.0.mlp.shared_expert.down_proj"]
miss = [n for n in need if n + ".diag" not in m]
miss += [n for n in ("mtp.layers.0.mlp.switch_mlp.gate_proj.expert_diag", "mtp.layers.0.mlp.switch_mlp.down_proj.expert_diag") if n not in m]
assert not miss, f"MTP diag missing: {miss}"
b.update({k: v for k, v in m.items() if not k.startswith("mtp.layers.0.mlp.te_rows")})
# The converter quantizes the MTP experts under their FUSED source names (mtp.layers.0.mlp.experts.gate_up_proj /
# .down_proj) and resolves the imatrix by those names; the MTP capture writes switch_mlp names. Without these aliases the
# MTP experts silently get RTN (found 2026-10-02). gate/up share the input -> gate's expert_diag serves gate_up_proj.
for src_, dst_ in (("switch_mlp.gate_proj", "experts.gate_up_proj"), ("switch_mlp.down_proj", "experts.down_proj")):
    for suf in ("expert_diag", "expert_rows"):
        kk = f"mtp.layers.0.mlp.{src_}.{suf}"
        if kk in b:
            b[f"mtp.layers.0.mlp.{dst_}.{suf}"] = b[kk]
# Vision tower imatrix (v5/vision_capture.py + vision_ab.py, 2026-10-02): the H200 capture has NO visual.* stats, so the
# vision tower was quantized RTN. Merged only when <run>/vision/vision_ab.json shows the imatrix refit beating RTN on
# held-out image AND video features at every tested width; absent files leave the merge exactly as before.
from pathlib import Path
vdir = Path(out).parent / "vision"
ab, vim = vdir / "vision_ab.json", vdir / "vision_ab.vision_imatrix.safetensors"
if ab.exists() and vim.exists():
    dec = json.loads(ab.read_text())["decision"]
    if dec and all(v == "imatrix" for v in dec.values()):
        v = dict(mx.load(str(vim)))
        assert all(k.startswith("visual.") and k.endswith(".diag") for k in v) and len(v) >= 100, f"bad vision imatrix ({len(v)} keys)"
        assert not any(k.startswith("visual.") for k in b), "backbone diag already has visual keys"
        b.update(v); print(f"vision imatrix merged: {len(v)} modules (A/B decision {dec})")
    else:
        print(f"vision imatrix NOT merged: A/B decision {dec}")
else:
    print("vision imatrix absent: vision stays RTN")
# Fail closed: every MTP tensor the converter will quantize must resolve an imatrix through ITS lookup.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
src_dir = Path(os.environ.get("JANG_SOURCE", "./model"))
if (src_dir / "model.safetensors.index.json").exists():
    from jang_tools.qwen4_exp.convert import FORCE_KEEP_SUFFIXES
    wm = json.loads((src_dir / "model.safetensors.index.json").read_text())["weight_map"]
    unresolved = []
    for name in sorted(k for k in wm if k.startswith("mtp.")):
        # kept unquantized: converter FORCE_KEEP_SUFFIXES + plan.KEEP_SUFFIXES' router gate + norms
        if any(name.endswith(s_) for s_ in FORCE_KEEP_SUFFIXES) or "norm" in name or name.endswith("mlp.gate.weight"):
            continue
        mod = name[: -len(".weight")] if name.endswith(".weight") else name
        ok = (mod + ".diag" in b or mod + ".expert_diag" in b
              or any(mod.rsplit(".", 1)[0] + f".{sib}.expert_diag" in b for sib in ("gate_proj", "up_proj")))
        if not ok:
            unresolved.append(name)
    assert not unresolved, f"MTP tensors that would be quantized WITHOUT an imatrix: {unresolved}"
    print(f"imatrix resolves for every quantizable MTP tensor")
mx.save_safetensors(out, b); print(f"merged imatrix: {len(b)} tensors ({sum(k.startswith('mtp.') for k in b)} mtp) -> {out}")
