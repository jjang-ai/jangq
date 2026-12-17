"""Assemble an Ornith-1.5-122B JANG bundle (MLX affine experts, or JANGH experts) (INTERNAL, 2026-10-17).
Port of boltt.assemble_4m to qwen3_5_moe (mlx_vlm runtime naming). Contents:
  * routed experts: ornt.encode_affine stage (MLX affine g64 stacked switch_mlp.{gate,up,down}_proj; MTP per-expert keys),
    bits MEASURED from the packed widths == stage metadata; or (--experts-jangh) ornt.encode_jh units (tq2_packed /
    tq2_scales, mode jangtq2) with affine-stage tensors for any unit the plan left affine;
  * non-expert linears + AWQ-folded norms + bf16 routers / shared-expert gates: ornt.quant_ne stage;
  * every other source tensor AS STORED (source conventions: RMSNorm w without the +1, conv1d (C, 1, K), patch_embed
    5-D; the runtime's sanitize converts at load — same as the shipped Ornith-1.5 JANG bundles);
  * vision tower from quant_ne's vision job (8-bit GPTQ; linears no group size divides stay bf16).
Keys: model.language_model.* -> language_model.model.*, lm_head -> language_model.lm_head, model.visual.* -> vision_tower.*,
mtp.* unchanged (MTP stays in the model-* shards; repo rule). config.json = source config + per-module "quantization".
Then jang_tools.stamp_ornith15 (sampling / reasoning / modality / capabilities / MTP contract) and the measured MTP
proposal-head stamp. Root = aligned model-* shards + ONE index. Refuses a non-empty --out.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
from ornt.encode_affine import BF16Source
from ornt.names import mlx_name

COPY_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json", "generation_config.json")
EXPERTS = re.compile(r"(mlp\.experts\.(gate_up_proj|down_proj)$)|(mlp\.experts\.\d+\.)")


def jangtq_declaration():
    """The JANGTQ2 v2 format block (config.json "jangtq"): odd-cubic codebooks, levels u*(alpha+beta*u^2)."""
    from jangtq2.format import CUBIC_PARAMS
    books = {}
    for b in (2, 3, 4):
        a, be = CUBIC_PARAMS[b]; n = 1 << b; u = np.arange(n, dtype=np.float64) - (n - 1) / 2
        books[str(b)] = {"alpha": a, "beta": be, "levels": [float(x) for x in (u * (a + be * u * u)).astype(np.float32)]}
    return {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32",
            "codebook_family": "odd-cubic", "codebooks": books}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--ne", required=True); ap.add_argument("--experts", required=True)
    ap.add_argument("--experts-jangh", default=None, help="ornt.encode_jh output (JANGH units override affine ones)")
    ap.add_argument("--model-name", required=True); ap.add_argument("--out", required=True); ap.add_argument("--profile", required=True)
    ap.add_argument("--shard-gib", type=float, default=4.0)
    ap.add_argument("--calibration", required=True); ap.add_argument("--source-repo", required=True)
    ap.add_argument("--source-revision", required=True); ap.add_argument("--heldout", default=None, help="eval JSON (recorded)")
    a = ap.parse_args()
    out, srcd = Path(a.out), Path(a.src)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} exists and is not empty")
    stg = out.parent / (out.name + ".staging"); stg.mkdir(parents=True, exist_ok=False); out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 2 ** 30)
    src = BF16Source(srcd); cfg_src = src.cfg; tc = cfg_src["text_config"]
    L, E, I, D = tc["num_hidden_layers"], tc["num_experts"], tc["moe_intermediate_size"], tc["hidden_size"]
    quant = {"group_size": 64, "bits": 8, "mode": "affine"}
    items = []; done_names = set()

    def add(name, loader):
        assert name not in done_names, f"duplicate tensor {name}"
        done_names.add(name); items.append((name, loader))
    # ---- non-expert stage
    ne_bits, ne_bf16 = {}, set()
    for f in sorted(Path(a.ne).glob("*.safetensors")):
        arrs, meta = mx.load(str(f), return_metadata=True)
        bits = json.loads(meta["bits"]); norms = json.loads(meta.get("norms", "[]"))
        for base, b in bits.items():
            quant[base] = {"group_size": 64, "bits": int(b), "mode": "affine"}; ne_bits[base] = int(b)
            for s in ("weight", "scales", "biases"):
                add(f"{base}.{s}", lambda f=f, k=f"{base}.{s}": mx.load(str(f))[k])
        for k in arrs:                                                     # bf16 tensors written by the stage (folded norms,
            base = k.rsplit(".", 1)[0]                                     # scaled routers / shared-expert gates, vision bf16)
            if base in bits:
                continue
            ne_bf16.add(k); add(k, lambda f=f, k=k: mx.load(str(f))[k])
            if k.endswith(".weight") and k not in norms:
                quant[base] = False                                        # explicitly unquantized linear
    # ---- routed experts
    jh = {}
    if a.experts_jangh:
        for f in sorted(Path(a.experts_jangh).glob("L*.safetensors")):
            if ".wgain." in f.name:
                continue
            arrs = mx.load(str(f))
            for k in arrs:
                jh.setdefault(k.rsplit(".", 1)[0], []).append((f, k))
    exp_bits = {}
    for i in list(range(L)) + [None]:
        name = f"L{i:02d}" if i is not None else "MTP"
        f = Path(a.experts) / f"{name}.safetensors"
        arrs, meta = mx.load(str(f), return_metadata=True)
        mb, gs = int(meta["bits"]), int(meta["group_size"])
        for proj, kin, nout in (("gate_proj", D, I), ("up_proj", D, I), ("down_proj", I, D)):
            mods = [f"language_model.model.layers.{i}.mlp.switch_mlp.{proj}"] if i is not None else \
                   [f"mtp.layers.0.mlp.experts.{e}.{proj}" for e in range(E)]
            for m in mods:
                if m in jh:                                                # JANGH unit
                    ks = dict((k.rsplit(".", 1)[1], (ff, k)) for ff, k in jh[m])
                    P = mx.load(str(ks["tq2_packed"][0]))[ks["tq2_packed"][1]]
                    bits = int(P.shape[-1]) * 32 // kin
                    assert bits * kin == int(P.shape[-1]) * 32, (m, P.shape, kin)
                    quant[m] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}; exp_bits[m] = f"jh{bits}"
                    for s, (ff, k) in ks.items():
                        add(k, lambda ff=ff, k=k: mx.load(str(ff))[k])
                    continue
                P, S, B = arrs[m + ".weight"], arrs[m + ".scales"], arrs[m + ".biases"]
                bits = int(P.shape[-1]) * 32 // kin
                assert bits * kin == int(P.shape[-1]) * 32 and bits == mb, (m, P.shape, kin, mb)
                lead = (E, nout) if i is not None else (nout,)
                assert tuple(P.shape[:-1]) == lead and tuple(S.shape) == lead + (kin // gs,) == tuple(B.shape), (m, P.shape, S.shape)
                assert bool(mx.all(mx.isfinite(S.astype(mx.float32))).item()) and bool(mx.all(mx.isfinite(B.astype(mx.float32))).item()), m
                quant[m] = {"group_size": gs, "bits": bits, "mode": "affine"}; exp_bits[m] = bits
                for s in ("weight", "scales", "biases"):
                    add(f"{m}.{s}", lambda f=f, k=f"{m}.{s}": mx.load(str(f))[k])
    assert len(exp_bits) == 3 * L + 3 * E, len(exp_bits)
    # ---- every other source tensor as stored
    for k in sorted(src.wm):
        if EXPERTS.search(k):
            continue
        n = mlx_name(k)
        base = n[: -len(".weight")] if n.endswith(".weight") else None
        if n in done_names or (base is not None and base in ne_bits):
            continue
        add(n, lambda k=k: src.get(k))
    print(f"routed {len(exp_bits)} (affine {sum(isinstance(v, int) for v in exp_bits.values())}, jangh "
          f"{sum(isinstance(v, str) for v in exp_bits.values())}), non-expert affine {len(ne_bits)}, stage bf16 {len(ne_bf16)}, "
          f"tensors {len(items)}", flush=True)
    # every source tensor must be accounted for
    covered = 0
    for k in src.wm:
        n = mlx_name(k)
        if EXPERTS.search(k) or n in done_names or (n.endswith(".weight") and n[:-7] in ne_bits):
            covered += 1
    assert covered == len(src.wm), f"source tensors not covered: {len(src.wm) - covered}"
    # ---- shards
    limit = int(a.shard_gib * 2 ** 30); shards, cur, cur_b = [], {}, 0

    def flush():
        nonlocal cur, cur_b
        if cur:
            j = len(shards) + 1; p_ = stg / f"part-{j:05d}.safetensors"
            mx.eval(list(cur.values())); mx.save_safetensors(str(p_), cur, metadata={"format": "mlx"}); shards.append((p_, list(cur)))
            print(f"  staged shard {j} ({p_.stat().st_size / 2**30:.2f} GiB)", flush=True)
            cur, cur_b = {}, 0; src.release(); mx.clear_cache()
    for name, ld in items:
        t = ld(); cur[name] = t; cur_b += t.nbytes
        if cur_b >= limit:
            flush()
    flush()
    n = len(shards); weight_map = {}; total = 0
    for j, (p_, names) in enumerate(shards, 1):
        dst = out / f"model-{j:05d}-of-{n:05d}.safetensors"
        rewrite_aligned_safetensors(p_, dst); nn_, bad = verify_safetensors_alignment(dst); assert not bad, (dst, bad)
        p_.unlink(); total += dst.stat().st_size
        for k in names:
            weight_map[k] = dst.name
    stg.rmdir()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=1))
    # ---- config / sidecars
    cfg = {k: v for k, v in cfg_src.items() if k not in ("quantization_config",)}
    cfg["quantization"] = quant
    if any(isinstance(v, dict) and v.get("mode") == "jangtq2" for v in quant.values()):
        cfg["jangtq"] = jangtq_declaration()                         # runtimes refuse jangtq2 entries without it
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    for f in COPY_FILES:
        if (srcd / f).exists():
            shutil.copyfile(srcd / f, out / f)          # not copy2: the source is read-only (KEEP lock), stamps rewrite these
    # ---- bpw over the BF16 source parameter count
    src_params = 0
    for f in sorted(set(src.wm.values())):
        with open(srcd / f, "rb") as fh:
            hdr = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        src_params += sum(int(np.prod(m_["shape"])) for k, m_ in hdr.items() if k != "__metadata__")
    bpw = total * 8 / src_params
    rep_e = json.loads((Path(a.experts) / "report.json").read_text())
    rep_n = json.loads((Path(a.ne) / "report.json").read_text())
    from collections import Counter
    e_awq = [v["awq"] for k, v in rep_e.items() if isinstance(v, dict) and v.get("awq") and k.endswith("gate_proj")]
    n_awq = [g for k, v in rep_n.items() if k.startswith("awq:") for g in v.values()]
    # count only the affine-stage modules that actually shipped (JANGH units replace their affine counterparts)
    aff = {k for k, v in exp_bits.items() if isinstance(v, int)}
    shipped = lambda k: k in aff or (k.startswith("mtp.") and k.replace("*", "0") in aff)
    gptq_e = sum(v.get("gptq", 0) for k, v in rep_e.items() if isinstance(v, dict) and shipped(k))
    rtn_e = sum(v.get("rtn", 0) for k, v in rep_e.items() if isinstance(v, dict) and shipped(k))
    jc = {"format": "jangtq2" if any(isinstance(v, str) for v in exp_bits.values()) else "jang", "format_version": "2.0",
          "model_name": a.model_name,
          "quantization": {"method": "jang-gptq", "profile": a.profile, "actual_bits": round(bpw, 3), "block_size": 64,
                           "calibrated": True, "imatrix": True, "gptq": True, "awq_layers": len(e_awq),
                           "calibration_method": "activations (native traces: Q5_K_M GGUF generations, BF16 statistics)",
                           "quantization_method": "gptq (per-expert router-weight^2 Hessians; dense input Hessians)",
                           "bit_widths_used": sorted({v["bits"] for v in quant.values() if isinstance(v, dict)}),
                           "quantization_scheme": "asymmetric", "quantization_backend": "mx.quantize",
                           "experts_gptq_vs_rtn": {"gptq": gptq_e, "rtn": rtn_e},
                           "awq": {"experts": {"folds": "gate/up input: one per-channel scale folded into post_attention_layernorm "
                                                        "((1+w)/s - 1, bf16 rounding compensated: realized s = (1+w)/(1+w')), applied to "
                                                        "every expert, the shared expert, the router and the shared-expert gate; down input: "
                                                        "per-expert scale through that expert's up rows (silu(g)*u linear in u, exact)",
                                               "alpha_gu_hist": dict(Counter(str(v["alpha_gu"]) for v in e_awq)),
                                               "alpha_dn_hist": dict(Counter(str(v["alpha_dn"]) for v in e_awq))},
                                   "nonexpert": {"folds": "input_layernorm -> GDN in_proj_qkv/z/b/a and attention q/k/v; MTP "
                                                          "pre_fc_norm_embedding / pre_fc_norm_hidden -> fc halves",
                                                 "alpha_hist": dict(Counter(str(g["alpha"]) for g in n_awq))}}},
          "bpw": {"whole_model": round(bpw, 3), "rule": f"model-* shard bytes x 8 / BF16 source parameter count ({src_params/1e9:.3f}B, incl. vision + MTP)"},
          "source_model": {"repo": a.source_repo, "revision": a.source_revision, "dtype": "bfloat16"},
          "calibration": json.loads(Path(a.calibration).read_text()),
          "architecture": {"type": "hybrid_moe", "attention": "gated_deltanet+gqa", "has_vision": True, "has_ssm": True, "has_moe": True,
                           "has_mtp": True},
          "plan": {"routed_experts": dict(Counter(str(v) for v in exp_bits.values())),
                   "nonexpert": dict(Counter(str(v) for v in ne_bits.values())), "weights_gb": total / 1e9, "weights_gib": total / 2 ** 30},
          "runtime": {"total_weight_bytes": total, "total_weight_gb": round(total / 2 ** 30, 2)},
          "heldout": json.loads(Path(a.heldout).read_text()) if a.heldout else None}
    if any(isinstance(v, str) for v in exp_bits.values()):
        jc["weight_format"] = "jangtq2+affine"
        gains = Counter(g["gain"] for f in Path(a.experts_jangh).glob("L*.json") for g in json.loads(f.read_text())["groups"].values())
        gain_txt = {"w": "weight-space unit gain folded in", "none": "the encoder's own scales, no gain"}
        jc["quantization"]["layout"] = ("routed experts JANGH (Hadamard-32 odd-cubic codebook, GPTQ act-order per expert, fp16 row scales: "
                                        + "; ".join(f"{gain_txt[g]} x{n}" for g, n in sorted(gains.items())) + "): " + json.dumps(dict(Counter(f"{k.rsplit('.', 1)[1]}:{v}" for k, v in exp_bits.items()
                                                                                                   if isinstance(v, str)))) +
                                        "; MTP experts affine; attention, GDN, shared expert, embed, lm_head affine GPTQ; routers bf16; vision affine")
        jc["quantization"]["experts_jangh_units"] = {"units": sum(isinstance(v, str) for v in exp_bits.values()),
                                                     "rounding": "GPTQ act-order, every expert (pooled-shrinkage Hessians)"}
    (out / "jang_config.json").write_text(json.dumps(jc, indent=1))
    r = subprocess.run([sys.executable, "-m", "jang_tools.stamp_ornith15", str(out)], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-500:], flush=True)
    assert r.returncode == 0, "stamp_ornith15 failed"
    # RMSNorm weights are stored raw (deviation from 1, AWQ-folded): declare it, because folded norms have means > 0.5 and
    # weight-based detection (vmlx-swift NormConventionResolver vote) would then skip the (1 + w) shift -> word salad.
    NC = "qwen3_5_language_mlx_plus_one"                                  # a marker the vmlx-swift resolver recognizes
    c_ = json.loads((out / "config.json").read_text()); c_["norm_convention"] = NC; c_["text_config"]["norm_convention"] = NC
    (out / "config.json").write_text(json.dumps(c_, indent=1))
    j_ = json.loads((out / "jang_config.json").read_text()); j_.setdefault("runtime", {})["norm_convention"] = NC
    (out / "jang_config.json").write_text(json.dumps(j_, indent=1))
    from jang_tools.mtp_head_guard import write_proposal_head_stamp
    print("proposal-head stamp: " + str(write_proposal_head_stamp(out, family="qwen3_5_moe")), flush=True)
    # ---- fail-closed layout checks
    for f in sorted(out.rglob("*.safetensors")):
        nn_, bad = verify_safetensors_alignment(f)
        assert nn_ > 0 and not bad, f"unaligned or empty tensor file: {f}"
    root_st = sorted(p.name for p in out.glob("*.safetensors")); root_idx = sorted(p.name for p in out.glob("*index.json"))
    assert root_st and all(x.startswith("model-") for x in root_st), root_st
    assert root_idx == ["model.safetensors.index.json"], root_idx
    assert set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"].values()) == set(root_st)
    print(f"DONE: {n} shards {total/1e9:.3f} GB ({total/2**30:.3f} GiB); bpw {bpw:.3f} over {src_params/1e9:.3f} B source params -> {out}", flush=True)


if __name__ == "__main__":
    main()
