"""Assemble a Flint JANG bundle (INTERNAL, 2026-10-21). MLX_ENABLE_TF32=0.

Contents (keys = checkpoint keys = flint_mlx keys; experts stacked under mlp.switch_mlp):
  * routed experts: encode_affine_flint stage (affine g64, packed .weight/.scales/.biases) or, per unit, the
    encode_jh_flint stage (tq2_packed / tq2_scales, mode jangtq2) with affine-stage tensors for units left affine;
  * non-experts: quant_ne_flint stage (8-bit GPTQ linears, AWQ-folded norms, bf16 routers, quantized embed + lm_head);
  * every other source tensor AS STORED (norms not folded, q/k norms, softmax_offset sinks, final norm).
config.json = source config + per-module "quantization" (bits MEASURED from the packed widths and asserted equal to the
stage metadata) + for JANGH the "jangtq" v2 declaration. Root = aligned model-* shards + ONE index (repo rule).
Refuses a non-empty --out. Usage:
  assemble_flint.py --src SRC --ne ENC/ne --experts ENC/e4 [--experts-jangh ENC/jh2] --model-name NAME --profile JANG_4M
                    --out DIR --calibration work/calibration_summary.json [--heldout eval.json --heldout-key 4M]"""
from __future__ import annotations

import argparse, json, os, re, shutil, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ornt.encode_affine import BF16Source  # noqa: E402

COPY = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE")
GS = 64


def jangtq_declaration():
    from jangtq2.format import CUBIC_PARAMS, codebook
    books = {str(b): {"alpha": float(CUBIC_PARAMS[b][0]), "beta": float(CUBIC_PARAMS[b][1]), "levels": [float(x) for x in codebook(b)]} for b in (2, 3, 4)}
    return {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic", "codebooks": books}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--ne", required=True); ap.add_argument("--experts", required=True)
    ap.add_argument("--experts-jangh", default=None); ap.add_argument("--model-name", required=True); ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--calibration", required=True)
    ap.add_argument("--source-repo", default="RecursiveSI/flint"); ap.add_argument("--source-revision", default="2a247be0c0aec895ccb0ac7ca92229ec6df37288")
    ap.add_argument("--heldout", default=None); ap.add_argument("--heldout-key", default=None)
    ap.add_argument("--shard-gib", type=float, default=4.0)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    out = Path(a.out)
    assert not out.exists() or not any(out.iterdir()), f"{out} is not empty"
    src = BF16Source(a.src); cfg = dict(src.cfg)
    NL, E = cfg["num_hidden_layers"], cfg["num_experts"]
    moe = [L for L in range(NL) if L not in set(cfg["mlp_only_layers"])]
    tens, quant = {}, {"group_size": GS, "bits": 8, "mode": "affine"}
    ne = Path(a.ne); ex = Path(a.experts); jh = Path(a.experts_jangh) if a.experts_jangh else None
    stage_bits, ne_awq, ne_methods = {}, {}, {}
    # ---- non-expert stage
    ne_rep = json.loads((ne / "report.json").read_text())
    for f in sorted(ne.glob("*.safetensors")):
        t, meta = mx.load(str(f), return_metadata=True)
        tens.update(t)
        stage_bits.update(json.loads(meta["bits"]))
        if meta.get("awq"):
            ne_awq[f.stem] = json.loads(meta["awq"])
    # ---- experts: affine stage, JANGH units override
    ex_rep = json.loads((ex / "report.json").read_text())
    jh_units = {}
    for L in moe:
        t, meta = mx.load(str(ex / f"L{L:02d}.safetensors"), return_metadata=True)
        b = int(meta["bits"])
        jt = mx.load(str(jh / f"L{L:02d}.safetensors")) if jh and (jh / f"L{L:02d}.safetensors").exists() else {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            m = f"model.layers.{L}.mlp.switch_mlp.{proj}"
            if m + ".tq2_packed" in jt:
                tens[m + ".tq2_packed"], tens[m + ".tq2_scales"] = jt[m + ".tq2_packed"], jt[m + ".tq2_scales"]
                K = cfg["hidden_size"] if proj != "down_proj" else cfg["moe_intermediate_size"]
                bits = jt[m + ".tq2_packed"].shape[-1] * 32 // K
                quant[m] = {"mode": "jangtq2", "bits": int(bits), "rotation": "hadamard32"}; jh_units[m] = int(bits)
            else:
                for k in ("weight", "scales", "biases"):
                    tens[f"{m}.{k}"] = t[f"{m}.{k}"]
                stage_bits[m] = b
    # ---- measured bits for every affine module; must equal the stage metadata
    for k in [k for k in tens if k.endswith(".scales")]:
        m = k[: -len(".scales")]
        w = tens[m + ".weight"]
        bits = int(w.shape[-1] * 32 // (tens[k].shape[-1] * GS))
        assert stage_bits.get(m) == bits, f"{m}: packed width says {bits}-bit, stage metadata {stage_bits.get(m)}"
        if m == "model.embed_tokens" or bits != quant["bits"]:
            quant[m] = {"group_size": GS, "bits": bits, "mode": "affine"}
    # ---- passthrough: every source tensor not replaced (no per-expert keys, nothing already written)
    qbase = {k.rsplit(".", 1)[0] for k in tens if k.endswith((".scales", ".tq2_packed"))}
    for k in src.wm:
        if ".mlp.experts." in k or k in tens or k.rsplit(".", 1)[0] in qbase:
            continue
        tens[k] = src.get(k)
    assert not any(".mlp.experts." in k for k in tens)
    assert all(f"model.layers.{L}.mlp.gate.weight" in tens for L in moe)
    # ---- write shards (aligned) + one index
    out.mkdir(parents=True, exist_ok=True)
    from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
    limit = int(a.shard_gib * 2**30); shards, cur, sz = [], {}, 0
    for k in sorted(tens):
        nb = tens[k].nbytes
        if cur and sz + nb > limit:
            shards.append(cur); cur, sz = {}, 0
        cur[k] = tens[k]; sz += nb
    shards.append(cur)
    idx = {}
    for i, sh in enumerate(shards, 1):
        fn = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(out / fn), sh, metadata={"format": "mlx"}); rewrite_aligned_safetensors(out / fn)
        assert verify_safetensors_alignment(out / fn)[1] == 0, fn
        idx.update({k: fn for k in sh})
    total = sum((out / f).stat().st_size for f in set(idx.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"format": "mlx", "total_size": total}, "weight_map": idx}, indent=1))
    cfg["quantization"] = quant; cfg["quantization_config"] = quant
    if jh_units:
        cfg["jangtq"] = jangtq_declaration()
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in COPY:
        if (Path(a.src) / f).exists():
            shutil.copy(Path(a.src) / f, out / f)
    gen_cfg = json.loads((Path(a.src) / "generation_config.json").read_text())
    # parameter count of the BF16 source: index total_size / 2 bytes
    src_bytes = json.loads((Path(a.src) / "model.safetensors.index.json").read_text())["metadata"]["total_size"]
    nparam = src_bytes // 2
    calib = json.loads(Path(a.calibration).read_text())
    # JANGH units: n05.gptq_stable.quantize_group GPTQs every expert matrix (no RTN fallback), so count them as GPTQ
    gptq = {"experts_gptq": sum(v.get("gptq", 0) for k, v in ex_rep.items() if isinstance(v, dict) and "switch_mlp" in k and k in stage_bits)
                            + len(jh_units) * cfg["num_experts"],
            "experts_rtn": sum(v.get("rtn", 0) for k, v in ex_rep.items() if isinstance(v, dict) and "switch_mlp" in k and k in stage_bits),
            "non_expert_gptq": sum(1 for k, v in ne_rep.items() if isinstance(v, dict) and v.get("method") == "gptq"),
            "non_expert_rtn": sum(1 for k, v in ne_rep.items() if isinstance(v, dict) and str(v.get("method", "")).startswith("rtn"))}
    # only layers whose experts come from the affine stage carry its AWQ folds (JANGH units are encoded from the unfolded
    # source and the JANGH non-expert stage is built without the MoE-input fold)
    alphas = {k: v.get("awq", {}) for k, v in ex_rep.items() if isinstance(v, dict) and "awq" in v and k.endswith("gate_proj")
              and k in stage_bits}
    jc = {"format": "jangtq2" if jh_units else "jang", "format_version": 2,
          "format_name": "JANGH (Hadamard-32 codebook experts)" if jh_units else "JANG affine (GPTQ + AWQ + imatrix)",
          "model_name": a.model_name, "profile": a.profile,
          "bpw": {"whole_model": round(total * 8 / nparam, 3), "rule": f"model-* shard bytes x 8 / BF16 source parameter count ({nparam / 1e9:.2f}B)"},
          "source": {"repo": a.source_repo, "revision": a.source_revision, "license": "apache-2.0", "model_type": "flint"},
          "calibration": calib,
          "quantization": {
              "routed_experts": (f"JANGH units {sorted(set(jh_units.values()))}-bit (Hadamard-32 + odd-cubic codebook, fp16 row scales, GPTQ in the rotated basis, pooled-shrinkage Hessians)"
                                 if jh_units else f"affine {sorted({v for k, v in stage_bits.items() if 'switch_mlp' in k})}-bit g64, GPTQ (router-weight^2 Hessians) + AWQ (gate/up input fold into post_attention_layernorm, down input fold into up rows)"),
              "non_experts": "affine 8-bit g64 GPTQ (dense input Hessians); q/k/v AWQ fold into input_layernorm; shared expert / router compensated for the MoE-input fold",
              "router": "bf16 (sigmoid scores), expert_bias none", "embed_tokens": f"affine {quant.get('model.embed_tokens', {}).get('bits', 8)}-bit g64",
              "lm_head": "affine 8-bit g64 GPTQ (final-norm-output Hessian)", "norms_sinks": "bf16 / source dtype",
              "gptq_vs_rtn": gptq, "awq_moe_in": alphas, "awq_attn": ne_awq,
              "expert_units_jangh": len(jh_units)},
          "runtime": {"model_type": "flint", "norm_convention": "plain_rmsnorm (weight * x_hat; NO +1)",
                      "attention": "32 q / 4 kv heads, head_dim 128, per-head QK RMSNorm, learned per-head sinks (softmax_offset); 35 sliding-window layers (513 incl. current token, RoPE neox theta 1e4) + 14 full-attention layers WITHOUT positional encoding",
                      "moe": "layers 2-48: 256 experts top-6 (SwiGLU, width 512), sigmoid router, selection on sigmoid + expert_bias, weights = unbiased sigmoid renormalized; + ungated shared SwiGLU expert (1024); layers 0-1 dense SwiGLU (6144)",
                      "lm_head": "untied"},
          # authoritative runtime stamp (vMLX schema: model_config_registry._try_jang_stamp); family "flint" = registry family
          "capabilities": {"family": "flint", "reasoning_parser": "qwen3", "tool_parser": "glm47", "think_in_template": False,
                           "supports_tools": True, "supports_thinking": True, "modality": "text", "cache_type": "kv"},
          "architecture": {"modalities": ["text"],
                           "mtp": "none: the release has no MTP / nextn head (no config keys, no mtp.* tensors)",
                           "drafter": "none: no DFlash / DSpark / EAGLE drafter exists for Flint (RecursiveSI publishes flint, flint-int4, flint-int4-gguf, flint-nvfp4-gguf only; speculative decoding is not validated upstream)",
                           "super_experts": "massive-activation experts in layers 45-48 (e.g. L46 e193, L48 e136: output norms 2e4-5e4 vs 2-80 typical)"},
          "chat": {"reasoning": "the model decides per turn whether to write <think>...</think>; no switch, no effort tiers (enable_thinking has no effect)",
                   "tool_format": "GLM-4.7 style: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>; results as <|observation|><tool_response>...</tool_response>",
                   "stop_token_ids": gen_cfg["eos_token_id"], "bos": "none for chat",
                   "sampling": {k: gen_cfg[k] for k in ("temperature", "top_p", "top_k")}}}
    if a.heldout:
        h = json.loads(Path(a.heldout).read_text()); key = a.heldout_key
        if key in h:
            jc["heldout"] = {k: h[key][k] for k in ("positions", "kl_mean", "kl_median", "kl_p99", "top1", "dnll_mean", "decisions") if k in h[key]}
    (out / "jang_config.json").write_text(json.dumps(jc, indent=1))
    assert jc["chat"]["sampling"] == {k: gen_cfg[k] for k in ("temperature", "top_p", "top_k")}, "sampling must agree in both files"
    roots = sorted(p.name for p in out.glob("*.safetensors"))
    assert all(r.startswith("model-") for r in roots) and len(list(out.glob("*index.json"))) == 1, roots
    print(f"ASSEMBLED {a.model_name}: {total / 2**30:.2f} GiB, {len(shards)} shards, bpw {jc['bpw']['whole_model']}, "
          f"jangh units {len(jh_units)}, overrides {len(quant) - 3}", flush=True)


if __name__ == "__main__":
    main()
