"""Assemble an Inkling-2-Mini JANG bundle (INTERNAL, 2026-11-20).

  python assemble_mini.py --srcview SV --src SRC --experts DIR --kind {jangh,affine} --out BUNDLE --name NAME
                          [--plan plans.json --plan-key K] [--awq DIR] [--gs 64] [--bits 4]

Tensors (runtime module-tree names, loadable by jang_tools.inkling2.load.load_inkling2):
  * routed experts from the encoder output: JANGH {tq2_packed, tq2_scales} or affine {weight, scales, biases};
  * non-experts, affine 8-bit @gs64 (RTN): self_attn.{q,k,v,o,gate,r}_proj, embed_tokens, lm_head — the explicit
    tensor map of 00-PLAN section 3 (generic TIER_RULES misclassify this family);
  * everything else passthrough in its source dtype (router + selection bias, sinks, attn-res / message queries and
    gates, clip scales, rel_logits_proj, short convs, norms, vision tower, native drafter); fp32 stays fp32;
  * affine + AWQ: post_attention_layernorm.weight -> folded norm (bf16), mlp.gate.weight -> folded router (fp32).
config.json = source config + per-module `quantization` (+ `jangtq` declaration accepted by vMLX's contract for JANGH);
jang_config.json records format / method / sources. Shards <= 4 GiB + index. Fails closed: every expert module of every
layer present, shapes checked, no non-finite values.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent / "pylib"))
NE_8BIT = re.compile(r"^(model\.layers\.\d+\.self_attn\.(q|k|v|o|gate|r)_proj|model\.embed_tokens|lm_head)$")
SHARD = 4 * 2 ** 30
TOKFILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
            "generation_config.json", "processor_config.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--src", required=True); ap.add_argument("--experts", required=True)
    ap.add_argument("--kind", choices=("jangh", "affine"), required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--plan"); ap.add_argument("--plan-key")
    ap.add_argument("--awq"); ap.add_argument("--gs", type=int, default=64); ap.add_argument("--bits", type=int, default=4)
    a = ap.parse_args()
    from jang_tools.inkling2 import jangh as JH
    t0 = time.time()
    sv, src, exd, out = Path(a.srcview), Path(a.src), Path(a.experts), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never rewrite a bundle in place")
    tmp = out.with_name("." + out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg["text_config"]; nL = tc["num_hidden_layers"]
    quant, tensors = {}, {}
    # ---- non-experts
    ne = mx.load(str(sv / "nonexperts.safetensors"))
    awq = {}
    if a.kind == "affine" and a.awq:
        for L in range(nL):
            f = Path(a.awq) / f"L{L:02d}.safetensors"
            if f.exists():
                awq[L] = mx.load(str(f))
    for k, v in ne.items():
        mod = k[: -len(".weight")] if k.endswith(".weight") else None
        m_ = re.match(r"model\.layers\.(\d+)\.", k)
        L = int(m_.group(1)) if m_ else None
        if L in awq and k == f"model.layers.{L}.post_attention_layernorm.weight":
            tensors[k] = awq[L]["norm_new"].astype(mx.bfloat16); continue
        if L in awq and k == f"model.layers.{L}.mlp.gate.weight":
            tensors[k] = awq[L]["router_new"].astype(mx.float32); continue
        if mod is not None and NE_8BIT.match(mod):
            q, s, b = mx.quantize(v.astype(mx.bfloat16), group_size=64, bits=8)
            tensors.update({mod + ".weight": q, mod + ".scales": s, mod + ".biases": b})
            quant[mod] = {"bits": 8, "group_size": 64}
        else:
            tensors[k] = v
    n8 = len(quant)
    # ---- experts
    plan = json.loads(Path(a.plan).read_text())[a.plan_key] if a.plan else None
    for L in range(nL):
        f = exd / f"L{L:02d}.safetensors"
        if not f.exists():
            raise SystemExit(f"missing expert layer file {f}")
        et = mx.load(str(f))
        base = f"model.layers.{L}.mlp.switch_mlp"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = f"{base}.{proj}"
            if a.kind == "jangh":
                grp = "down" if proj == "down_proj" else "gate_up"
                bits = int(plan["formats"][f"{L}:{grp}"][2:]) if plan else None
                p, s = et[mod + ".tq2_packed"], et[mod + ".tq2_scales"]
                kin = tc["intermediate_size"] if proj == "down_proj" else tc["hidden_size"]
                bits = bits or p.shape[-1] * 32 // kin
                assert p.shape[-1] == kin * bits // 32 and s.dtype == mx.float16, (mod, p.shape, s.dtype)
                assert bool(mx.all(mx.isfinite(s.astype(mx.float32))).item()), mod
                tensors[mod + ".tq2_packed"], tensors[mod + ".tq2_scales"] = p, s
                quant[mod] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
            else:
                for suf in ("weight", "scales", "biases"):
                    tensors[f"{mod}.{suf}"] = et[f"{mod}.{suf}"]
                assert bool(mx.all(mx.isfinite(et[f"{mod}.scales"].astype(mx.float32))).item()), mod
                quant[mod] = {"bits": a.bits, "group_size": a.gs}
        if a.kind == "jangh":
            g, u = quant[f"{base}.gate_proj"], quant[f"{base}.up_proj"]
            assert g == u, f"L{L}: gate/up formats differ ({g} vs {u}): the fused kernel needs one format"
    cfg_out = dict(cfg); cfg_out["quantization"] = quant
    # the source's ModelOpt `quantization_config` describes the SOURCE encoding (NVFP4 experts); a JANG bundle carries
    # exactly one plan (`quantization`), else loaders see two conflicting owners (Swift JANGH partition refuses it)
    cfg_out.pop("quantization_config", None)
    # root defaults (the trunk's affine format) first, as every shipped JANGH bundle: the Swift config decoder
    # requires them; loaders quantize only modules whose `.scales` exist, so unlisted modules stay as released
    cfg_out["quantization"] = {"group_size": 64, "bits": 8, "mode": "affine", **quant}
    if a.kind == "jangh":
        widths = sorted({v["bits"] for v in quant.values() if v.get("mode") == "jangtq2"})
        cfg_out["jangtq"] = JH.jangtq_declaration(widths)
    # ---- shards
    names = sorted(tensors); shards, cur, size = [], [], 0
    for k in names:
        nb = tensors[k].nbytes
        if cur and size + nb > SHARD:
            shards.append(cur); cur, size = [], 0
        cur.append(k); size += nb
    shards.append(cur)
    wm, total = {}, 0
    for i, ks in enumerate(shards):
        fn = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        part = {k: tensors[k] for k in ks}
        mx.save_safetensors(str(tmp / fn), part, metadata={"format": "mlx"})
        # dtype-aligned payload offsets: runtimes map JANGH banks as zero-copy typed views (Swift refuses misaligned
        # banks; mx.save_safetensors does not align). Byte-identical tensors, in-place atomic rewrite of the tmp shard.
        from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
        rewrite_aligned_safetensors(tmp / fn)
        assert verify_safetensors_alignment(tmp / fn)[1] == 0, fn
        for k in ks:
            wm[k] = fn; total += tensors[k].nbytes
    (tmp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=1))
    (tmp / "config.json").write_text(json.dumps(cfg_out, indent=1))
    for fn in TOKFILES:
        if (src / fn).exists():
            shutil.copy2(src / fn, tmp / fn)
    if (src / "tiktoken").exists():
        shutil.copytree(src / "tiktoken", tmp / "tiktoken")
    exp_bytes = sum(tensors[k].nbytes for k in names if ".switch_mlp." in k)
    jc = {"format": "jang", "name": a.name, "architecture": "inkling2_loop",
          "source": {"repo": "thinkingmachines/Inkling-2-Mini", "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7"},
          "experts": {"kind": a.kind, "plan_key": a.plan_key, "bytes": exp_bytes, "gib": exp_bytes / 2 ** 30},
          "non_experts": {"affine_8bit_gs64_modules": n8, "passthrough": "router fp32, sinks, loop/attn-res control tensors, "
                          "convs, norms, vision tower, native drafter (source dtype)"},
          "awq": ({"gate_up_input": "folded into post_attention_layernorm (plain w*x_hat convention) and router (fp32)",
                   "down_input": "none (softcap(up) is not linear in up)"} if awq else None),
          "total_bytes": total, "total_gib": total / 2 ** 30}
    (tmp / "jang_config.json").write_text(json.dumps(jc, indent=1))
    tmp.replace(out)
    print(json.dumps({"bundle": str(out), "shards": len(shards), "total_gib": round(total / 2 ** 30, 3),
                      "experts_gib": round(exp_bytes / 2 ** 30, 3), "modules_quantized": len(quant), "minutes": round((time.time() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()
