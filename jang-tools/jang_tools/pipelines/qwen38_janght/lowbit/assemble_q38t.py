"""Assemble the 48 GB Qwen3.8-Flash-Next JANGHT bundle (INTERNAL, 2026-10-16).

Inputs
  --affine  <dir> : jang_tools.qwen4_exp.convert_driver output with routed experts "skip" and visual "skip" (non-expert
                    tensors: calibrated affine per bit_map_48gb.json; PLE table 8-bit g32 on SSD; MTP incl. its experts)
  --experts <dir> : encode_q38t.py stage files L00..L47 (ragged jt_* tensors, ONE width per (layer, projection))
  --plan    <json>: alloc_lowbit.py plan (cross-checked against the widths actually stored)
  --source  <dir> : bf16 source (support files, emit_quant_config shape reference)
  --out     <dir> : fresh bundle directory (refuses to write into an existing bundle: never rewrite artifacts in place)
Layout written: jt_packed reshaped to (E, N, words_per_row) (the runtime module layout; jt_off / jt_kbits dropped),
jt_scale / jt_su / jt_ocol / jt_wout / jt_cs as stored. config.json: per-module quantization from shard shapes
(emit_quant_config) + {"mode": "jangt", "kbits": K} for every routed projection + the `jangt` block (codes incl. the
sub-2-bit hash multipliers) + measured proposal-head stamp (mtp_head_guard). Vision is not shipped.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Volumes/EricMLWork/q38t-mac/nonexpert/jang-tools-snapshot")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import jt_patch  # noqa: E402,F401
from jang_tools.jangt import v2l as VL  # noqa: E402

PROJ_KIN = {"gate": 2560, "up": 2560, "down": 640}
SUPPORT = ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
           "chat_template.jinja", "LICENSE")


def header(p: Path) -> dict:
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return {k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--affine", required=True); ap.add_argument("--experts", required=True); ap.add_argument("--plan", required=True)
    ap.add_argument("--source", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
    aff, exp, out, src = Path(a.affine), Path(a.experts), Path(a.out), Path(a.source)
    if out.exists() and any(out.glob("model-*.safetensors")):
        raise SystemExit(f"refusing: {out} already holds shards (never rewrite artifacts in place)")
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.plan).read_text())["expert_k"]
    aidx = json.loads((aff / "model.safetensors.index.json").read_text())["weight_map"]
    assert not any(k.startswith("visual.") for k in aidx), "vision tensors in the affine part (bit map must skip visual)"
    assert not any(k.startswith("language_model.layers.") and ".mlp.switch_mlp." in k for k in aidx), "affine routed experts present"
    mx.set_cache_limit(2 * 2**30)
    # 1) expert files: reshape to the module layout, drop stage-only tensors, verify widths vs the plan
    exp_dir = out.parent / (out.name + ".experts-bundle"); exp_dir.mkdir(exist_ok=True)
    kbits, outliers, exp_files = {}, {}, []
    for L in range(48):
        f = exp / f"L{L:02d}.safetensors"; assert f.exists(), f"missing expert stage {f}"
        dst = exp_dir / f.name
        sf = mx.load(str(f)); t2 = {}
        for p in ("gate", "up", "down"):
            m = f"model.layers.{L}.mlp.switch_mlp.{p}_proj"
            kb = np.array(sf[m + ".jt_kbits"]).reshape(-1); assert (kb == kb[0]).all(), f"{m}: per-expert widths"
            K = float(kb[0]); K = int(K) if K.is_integer() else K
            want = plan[str(L)]["dn" if p == "down" else "gu"]; want = int(want) if float(want).is_integer() else float(want)
            assert K == want, (m, K, want)
            E, N = sf[m + ".jt_scale"].shape; W = VL.words_per_row(PROJ_KIN[p], 12, K)
            flat = sf[m + ".jt_packed"]; assert flat.size == E * N * W, (m, flat.size, E * N * W)
            off = np.array(sf[m + ".jt_off"]).astype(np.int64)
            assert np.array_equal(off, np.arange(E + 1, dtype=np.int64) * N * W), f"{m}: non-uniform stride"
            t2[m + ".jt_packed"] = flat.reshape(E, N, W)
            for s in ("jt_scale", "jt_su", "jt_ocol", "jt_wout") + (("jt_cs",) if p == "down" else ()):
                t2[f"{m}.{s}"] = sf[f"{m}.{s}"]
            oc = sf[m + ".jt_ocol"]
            outliers[m] = int(oc.shape[-1]) if int(mx.max(oc).item()) >= 0 else 0
            kbits[m] = K
        if not dst.exists():
            mx.eval(list(t2.values())); tmp = exp_dir / ("." + f.name); mx.save_safetensors(str(tmp), t2); tmp.replace(dst)
        exp_files.append(dst); sf = t2 = None; mx.clear_cache()
    # 2) aligned shards + ONE index
    aff_files = [aff / f for f in sorted(set(aidx.values()))]
    files = aff_files + exp_files
    wm, total = {}, 0
    for i, f in enumerate(files, 1):
        final = out / f"model-{i:05d}-of-{len(files):05d}.safetensors"
        rewrite_aligned_safetensors(f, final)
        n, bad = verify_safetensors_alignment(final); assert bad == 0, f"{final}: {bad} misaligned tensors"
        for k, v in header(final).items():
            assert k not in wm, f"duplicate tensor {k}"
            assert not k.startswith("visual."), k
            wm[k] = final.name; total += v["data_offsets"][1] - v["data_offsets"][0]
        print(f"{final.name} <- {f.name} ({n} tensors)", flush=True)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total, "format": "jangt"}, "weight_map": wm}, indent=1))
    shutil.copy2(aff / "config.json", out / "config.json")
    for f in SUPPORT:
        if (aff / f).exists():
            shutil.copy2(aff / f, out / f)
        elif (src / f).exists():
            shutil.copy2(src / f, out / f)
    # 3) stamps: contract, quantization from shard shapes, measured proposal-head stamp, then the jangt entries
    from jang_tools.qwen4_exp.stamp import stamp
    from jang_tools.qwen4_exp.emit_quant_config import emit
    from jang_tools.mtp_head_guard import write_proposal_head_stamp
    stamp(out)
    q = emit(str(out), str(src))
    print(write_proposal_head_stamp(str(out), family="qwen4_exp"))
    for m, K in kbits.items():
        q.pop("language_model" + m[len("model"):], None)
        q[m] = {"mode": "jangt", "kbits": K}
    cfg = json.loads((out / "config.json").read_text())
    cfg.pop("auto_map", None); cfg.pop("vision_config", None)
    jt = {"version": 1, "code": "v2_halfbits", "state_bits": 12, "rotation": "hadamard128-signs", "outlier_columns": outliers,
          "code_multipliers": {"1": VL.MULTS[1], "1.5": VL.MULTS[1.5], "2": VL.MULTS[2], "2.5": VL.MULTS[2.5]},
          "step_bits": {"1": [2, 2], "1.5": [4, 2], "2": [4, 4], "2.5": [6, 4]}}
    cfg["quantization"] = q; cfg["quantization_config"] = q; cfg["jangt"] = jt
    jc = cfg.setdefault("jang_config", {})
    if isinstance(jc.get("bit_map"), dict):
        jc["bit_map"] = {k: v for k, v in jc["bit_map"].items() if isinstance(v, dict)}
        ple = {}
        for mk, mv in q.items():
            if ".ple.ngram_embedding.shards." in mk and isinstance(mv, dict) and "bits" in mv:
                shard = int(mk.rsplit(".", 1)[1])
                ple[f"language_model.layers.*.ple.ngram_embedding.shards.{shard}.weight"] = {"bits": int(mv["bits"]), "group_size": int(mv["group_size"])}
        assert ple, "no PLE shard quantization entries found"
        jc["bit_map"].pop("language_model.layers.*.ple.ngram_embedding", None)
        jc["bit_map"].update(dict(sorted(ple.items(), key=lambda kv: int(kv[0].split(".shards.")[1].split(".")[0]))))
        jc["bit_map"].pop("visual", None)
    params = 120_795_955_200
    exp_bytes = sum(header(f_)[k]["data_offsets"][1] - header(f_)[k]["data_offsets"][0] for f_ in exp_files for k in header(f_))
    jc.update({"format": "jangtq2", "format_version": 2, "format_name": "JANGHT (mixed trellis + Hadamard experts)", "family": "qwen4_exp",
               "jangt": jt, "expert_k": json.loads(Path(a.plan).read_text())["expert_k"], "vision": False,
               "expert_bits_per_weight": exp_bytes * 8 / params})
    jc.setdefault("quantization", {})["gptq"] = True
    jc["quantization"]["experts"] = ("JANGT trellis (v2 half-bit codes, L=12, Hadamard-128 + signs) at K in {1, 1.5, 2, 2.5} per "
                                     "(layer, gate+up | down) unit, GPTQ/LDL feedback on per-expert covariance (merged native + generic capture)")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"DONE: {len(files)} shards, {total / 2**30:.3f} GiB weights (experts {exp_bytes / 2**30:.3f} GiB, "
          f"{exp_bytes * 8 / params:.3f} bits/weight) -> {out}", flush=True)


if __name__ == "__main__":
    main()
