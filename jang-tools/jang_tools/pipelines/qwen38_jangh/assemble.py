"""Assemble the final Qwen3.8-Flash-Next JANGH bundle (INTERNAL).

Inputs
  --affine <dir>  : output of jang_tools.qwen4_exp.convert_driver run with the routed experts set to "skip"
                    (non-expert tensors: calibrated affine; PLE 8-bit g32; vision; MTP; config.json with jang_config)
  --experts <dir> : JANGH stage files L00..L47 from q38/convert.py (+ jangh_build_report.json)
  --out <dir>     : fresh bundle directory (never rewritten in place)
Steps: stream every affine shard and every stage file into alignment-safe shards, verify alignment, write ONE index,
copy support files, write config.json: quantization block from shard shapes (emit_quant_config) + jangtq2 entries for the
routed experts + the jangtq block; jang_config (embedded) gains format/jangtq/expert_bits; stamp (contract, capabilities,
MTP head stamp measured from the shards) runs last.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "q38fn-jangh" / "ref" / "jangtq-v2" / "src")); sys.path.insert(0, str(HOME / "jang" / "jang-tools")); sys.path.insert(0, str(HOME / "q38fn-jangh" / "jang-tools-snapshot"))

SUPPORT = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
           "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json", "LICENSE")


def header(p: Path) -> dict:
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return {k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--affine", required=True); ap.add_argument("--experts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True); ap.add_argument("--plan", required=True)
    ap.add_argument("--drop-affine-experts", action="store_true", help="PREVIEW: the affine dir is a shipped affine tier; drop its routed experts")
    a = ap.parse_args()
    from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
    from jangtq2.format import codebook, cubic_params
    aff, exp, out, src = Path(a.affine), Path(a.experts), Path(a.out), Path(a.source)
    if out.exists() and any(out.glob("model-*.safetensors")):
        raise SystemExit(f"refusing: {out} already holds shards (never rewrite artifacts in place)")
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.plan).read_text()); ebits = plan["expert_bits"]
    aidx = json.loads((aff / "model.safetensors.index.json").read_text())["weight_map"]
    assert len(sorted(exp.glob("L*.safetensors"))) == 48, "48 expert stage files required"
    # routed experts are stored as model.layers.L.mlp.switch_mlp.*_proj.tq2_* : the namespace the vmlx-swift JANGH
    # partition (6-component module paths) and the MLX fork's named-mmap regex require; vMLX Python maps it explicitly
    import mlx.core as mx
    renamed_dir = out.parent / (out.name + ".experts-renamed"); renamed_dir.mkdir(exist_ok=True)
    exp_files = []
    for f in sorted(exp.glob("L*.safetensors")):
        dst = renamed_dir / f.name
        if not dst.exists():
            t = mx.load(str(f))
            t2 = {("model." + k[len("language_model."):] if k.startswith("language_model.layers.") else k): v for k, v in t.items()}
            assert all(k.startswith("model.layers.") and ".mlp.switch_mlp." in k for k in t2), f"{f}: unexpected tensor names"
            tmp = renamed_dir / ("." + f.name); mx.save_safetensors(str(tmp), t2); tmp.replace(dst)
        exp_files.append(dst)
    aff_files = [aff / f for f in sorted(set(aidx.values()))]
    if a.drop_affine_experts:
        fdir = out.parent / (out.name + ".affine-filtered"); fdir.mkdir(exist_ok=True); kept = []
        for f in aff_files:
            dst = fdir / f.name
            if not dst.exists():
                t = mx.load(str(f))
                t2 = {k: v for k, v in t.items() if not (k.startswith("language_model.layers.") and ".mlp.switch_mlp." in k)}
                if not t2:
                    continue
                tmp = fdir / ("." + f.name); mx.save_safetensors(str(tmp), t2); tmp.replace(dst)
            kept.append(dst)
        aff_files = kept
    files = aff_files + exp_files
    wm, total = {}, 0
    for i, f in enumerate(files, 1):
        final = out / f"model-{i:05d}-of-{len(files):05d}.safetensors"
        rewrite_aligned_safetensors(f, final)
        n, bad = verify_safetensors_alignment(final)
        assert bad == 0, f"{final}: {bad} misaligned tensors"
        for k, v in header(final).items():
            assert k not in wm, f"duplicate tensor {k}"
            assert "switch_mlp" not in k or k.startswith("mtp.") or (k.startswith("model.layers.") and ".tq2_" in k), f"affine routed expert leaked into the bundle: {k}"
            wm[k] = final.name; total += v["data_offsets"][1] - v["data_offsets"][0]
        print(f"{final.name} <- {f.name} ({n} tensors)", flush=True)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total, "format": "jangtq2"}, "weight_map": wm}, indent=1))
    for f in SUPPORT:
        if (aff / f).exists():
            shutil.copy2(aff / f, out / f)
        elif (src / f).exists():
            shutil.copy2(src / f, out / f)
    for L in range(48):
        for n in ("gate", "up", "down"):
            m = f"model.layers.{L}.mlp.switch_mlp.{n}_proj"
            assert m + ".tq2_packed" in wm and m + ".tq2_scales" in wm, m
    # contract stamp first (sampling, efforts, capabilities, MTP block), then the quantization block measured from the
    # shard shapes + the MEASURED proposal-head stamp (mtp_head_guard), THEN the JANGH entries (emit() rewrites the
    # whole block, so the jangtq2 entries must come after it)
    from jang_tools.qwen4_exp.stamp import stamp
    from jang_tools.qwen4_exp.emit_quant_config import emit
    from jang_tools.mtp_head_guard import write_proposal_head_stamp
    stamp(out)
    q = emit(str(out), str(src))
    print(write_proposal_head_stamp(str(out), family="qwen4_exp"))
    for L in range(48):
        for n in ("gate", "up", "down"):
            q.pop(f"language_model.layers.{L}.mlp.switch_mlp.{n}_proj", None)
            q[f"model.layers.{L}.mlp.switch_mlp.{n}_proj"] = {"mode": "jangtq2", "bits": int(ebits[f"{L}:{n}"]), "rotation": "hadamard32"}
    jtq = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic",
           "codebooks": {str(b): {"alpha": cubic_params(b)[0], "beta": cubic_params(b)[1], "levels": codebook(b).tolist()}
                         for b in sorted({2, 3, 4} | {int(v) for v in ebits.values()})}}
    # vMLX jangh.contract: codebooks 2/3/4 always declared; 6/8 declared exactly when a projection uses them
    # (needs the widened contract, vmlx feat/qwen4-jangh tests/test_jangh_wide_widths.py). 5-bit does not exist.
    assert all(int(v) in (2, 3, 4, 6, 8) for v in ebits.values()), "JANGH expert bits must be 2/3/4/6/8"
    cfg = json.loads((out / "config.json").read_text())
    cfg.pop("auto_map", None)
    cfg["quantization"] = q; cfg["quantization_config"] = q; cfg["jangtq"] = jtq
    jc = cfg.setdefault("jang_config", {})
    if isinstance(jc.get("bit_map"), dict):
        # converter-only markers ("skip", "keep") are not runtime rules: vMLX requires every bit_map rule to be an object
        jc["bit_map"] = {k: v for k, v in jc["bit_map"].items() if isinstance(v, dict)}
        # vmlx-swift (Qwen4ExpNGramTable.readAffineSpecs) reads the PLE table spec ONLY from explicit per-shard rules
        # "language_model.layers.*.ple.ngram_embedding.shards.N.weight" (the shipped-tier format); a wildcard rule
        # makes it refuse to load. Emit them from the per-module quantization entries actually written (2026-10-02).
        ple = {}
        for mk, mv in q.items():
            if ".ple.ngram_embedding.shards." in mk and isinstance(mv, dict) and "bits" in mv:
                shard = int(mk.rsplit(".", 1)[1])
                ple[f"language_model.layers.*.ple.ngram_embedding.shards.{shard}.weight"] = {"bits": int(mv["bits"]), "group_size": int(mv["group_size"])}
        assert ple, "no PLE shard quantization entries found"
        jc["bit_map"].pop("language_model.layers.*.ple.ngram_embedding", None)
        jc["bit_map"].update(dict(sorted(ple.items(), key=lambda kv: int(kv[0].split(".shards.")[1].split(".")[0]))))
    jc.update({"format": "jangtq2", "format_version": 2, "format_name": "JANGH", "family": "qwen4_exp", "jangtq": jtq,
               "expert_bits": ebits, "plan": {k: plan[k] for k in plan if k not in ("expert_bits", "recipe_m_min")}})
    jc.setdefault("quantization", {})["gptq"] = True
    jc["quantization"]["experts"] = "JANGH odd-cubic codebook, per-row fp16 scale, hadamard32, GPTQ on per-expert covariance"
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    rep = exp / "jangh_build_report.json"
    (out / "evaluation").mkdir(exist_ok=True)
    if rep.exists():
        shutil.copy2(rep, out / "evaluation" / "jangh_build_report.json")
    print(f"ASSEMBLED {len(files)} shards, {total/2**30:.3f} GiB tensor payload -> {out}", flush=True)


if __name__ == "__main__":
    main()
