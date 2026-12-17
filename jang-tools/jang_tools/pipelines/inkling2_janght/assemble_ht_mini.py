"""Assemble an Inkling-2-Mini JANGHT bundle (mixed JANGH codebook + JANGT trellis experts) (INTERNAL, 2026-11-23).

  python assemble_ht_mini.py --srcview SV --src SRC --units UNITS --plan plans.json --plan-key K --out BUNDLE \
      --name NAME [--jh-alpha 0.5]

Routed experts per unit from the encode_ht_mini cache:
  jhB   {tq2_packed, tq2_scales}: scales = encoder scale x f^alpha (f = weight-space unit gain, clipped [0.5, 2]; the
        shipped JANGH2 used alpha 0.5), quantization {"mode": "jangtq2", "bits": B, "rotation": "hadamard32"};
  nat   the source's own NVFP4 (layers 0-19: weight u32, scales e4m3, global_scale f32 per expert; quantization
        {"mode": "nvfp4", "group_size": 16, "bits": 4}) or MXFP8 (layers 20-23: {"mode": "mxfp8", "group_size": 32,
        "bits": 8}) tensors, byte-exact (error 0);
  jtK   {jt_packed, jt_scale, jt_su, jt_ocol, jt_wout[, jt_cs]}: quantization {"mode": "jangt", "kbits": K}.
gate_proj and up_proj always share one format (fused kernel). Non-experts exactly as assemble_mini (affine 8-bit gs64
for attention q/k/v/o/gate/r, embed, lm_head; router fp32; everything else passthrough incl. vision tower and the
native drafter). config.json: source config without the ModelOpt `quantization_config`, root quantization defaults,
`jangtq` codebook declaration (when any jangtq2 unit) and the `jangt` header (version 1, v2_halfbits, 12-bit state,
hadamard128-signs, outlier_columns per module). jang_config.json: format jangtq2, format_name JANGHT, bpw per
runtime notes (bundle model-*.safetensors bytes x 8 / BF16-equivalent source params; the native
drafter `mtp_drafter.*` is excluded from both sides, the shipped vision tower counts). Dtype-aligned shards.
Fails closed: every unit present, shapes checked, finite scales.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pylib")); sys.path.insert(0, str(HERE / "lib"))
import mlx.core as mx  # noqa: E402

NE_8BIT = re.compile(r"^(model\.layers\.\d+\.self_attn\.(q|k|v|o|gate|r)_proj|model\.embed_tokens|lm_head)$")
SHARD = 4 * 2 ** 30
TOKFILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
            "generation_config.json", "processor_config.json")
DRAFTER = "mtp_drafter."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcview", required=True); ap.add_argument("--src", required=True); ap.add_argument("--units", required=True)
    ap.add_argument("--plan", required=True); ap.add_argument("--plan-key", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--jh-alpha", type=float, default=0.5)
    ap.add_argument("--keep-bf16", default="", help="regex of non-expert modules kept BF16 instead of 8-bit (e.g. self_attn)")
    ap.add_argument("--native-cfg", help="source config dir without vision (evals/stage1/mlx_cfg) for 'nat' units")
    a = ap.parse_args()
    from jang_tools.inkling2 import jangh as JH
    from jang_tools.jangt import v2l as VL
    t0 = time.time()
    sv, src, units, out = Path(a.srcview), Path(a.src), Path(a.units), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never rewrite a bundle in place")
    tmp = out.with_name("." + out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg["text_config"]; nL, D, I, E = tc["num_hidden_layers"], tc["hidden_size"], tc["intermediate_size"], tc["n_routed_experts"]
    P_ = json.loads(Path(a.plan).read_text()); plan = (P_["plans"] if "plans" in P_ else P_)[a.plan_key]; fm = plan["formats"]
    quant, tensors, n_out = {}, {}, {}
    # ---- non-experts
    ne = mx.load(str(sv / "nonexperts.safetensors"))
    src_params_ne = 0
    for k, v in ne.items():
        if not k.startswith(DRAFTER):
            src_params_ne += v.size
        mod = k[: -len(".weight")] if k.endswith(".weight") else None
        if mod is not None and NE_8BIT.match(mod) and not (a.keep_bf16 and re.search(a.keep_bf16, mod)):
            q, s, b = mx.quantize(v.astype(mx.bfloat16), group_size=64, bits=8)
            tensors.update({mod + ".weight": q, mod + ".scales": s, mod + ".biases": b})
            quant[mod] = {"bits": 8, "group_size": 64}
        else:
            tensors[k] = v
    n8 = len(quant)
    # ---- experts
    widths = {"jh": set(), "jt": set()}
    nat_layers = sorted({int(k.split(":")[0]) for k, f in fm.items() if f == "nat"})
    native = {}
    if nat_layers:
        # the source's own NVFP4 / MXFP8 expert tensors, byte-exact, under runtime names (the model's sanitize splits the
        # row-interleaved w13 into gate / up rows; packed rows are independent, so the split is exact)
        from jang_tools.inkling2.load import load_inkling2
        from mlx.utils import tree_flatten
        cfgdir = Path(a.native_cfg)
        nm, _ = load_inkling2(cfgdir, load_vision=False, native_experts=True, dtype=None, verbose=False)
        for k, v in tree_flatten(nm.parameters()):
            mm_ = re.match(r"model\.layers\.(\d+)\.mlp\.switch_mlp\.", k)
            if mm_ and int(mm_.group(1)) in nat_layers:
                native[k] = v
        mx.eval(list(native.values())); del nm
    for L in range(nL):
        base = f"model.layers.{L}.mlp.switch_mlp"
        for grp, names in (("gate_up", ("gate", "up")), ("down", ("down",))):
            f = fm[f"{L}:{grp}"]
            uf = units / f"L{L:02d}_{grp}_{f}.safetensors"
            if f != "nat" and not uf.exists():
                raise SystemExit(f"missing unit {uf}")
            ut = mx.load(str(uf)) if f != "nat" else None; kin = I if grp == "down" else D
            for n in names:
                mod = f"{base}.{n}_proj"
                if f == "nat":
                    w_, sc_ = native[mod + ".weight"], native[mod + ".scales"]
                    if w_.shape[-1] == 2 * sc_.shape[-1]:          # NVFP4: 8 e2m1 per uint32, one e4m3 scale per 16
                        tensors[mod + ".weight"], tensors[mod + ".scales"] = w_, sc_
                        tensors[mod + ".global_scale"] = native[mod + ".global_scale"]
                        quant[mod] = {"mode": "nvfp4", "group_size": 16, "bits": 4}
                    else:                                         # MXFP8: 4 e4m3 per uint32, one e8m0 per 32
                        assert w_.shape[-1] == 8 * sc_.shape[-1], (mod, w_.shape, sc_.shape)
                        tensors[mod + ".weight"], tensors[mod + ".scales"] = w_, sc_
                        quant[mod] = {"mode": "mxfp8", "group_size": 32, "bits": 8}
                    widths.setdefault("nat", set()).add(quant[mod]["mode"])
                elif f.startswith("jh"):
                    bits = int(f[2:]); widths["jh"].add(bits)
                    p, S, g = ut[f"{n}.packed"], ut[f"{n}.scales"], ut[f"{n}.gain"]
                    s = (S * mx.power(g, a.jh_alpha)).astype(mx.float16) if a.jh_alpha else S.astype(mx.float16)
                    assert p.shape == (E, I if n != "down" else D, kin * bits // 32), (mod, p.shape)
                    assert bool(mx.all(mx.isfinite(s.astype(mx.float32))).item()), mod
                    tensors[mod + ".tq2_packed"], tensors[mod + ".tq2_scales"] = p, s
                    quant[mod] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
                else:
                    K = float(f[2:]); K = int(K) if K.is_integer() else K; widths["jt"].add(K)
                    keys = ("jt_packed", "jt_scale", "jt_su", "jt_ocol", "jt_wout") + (("jt_cs",) if n == "down" else ())
                    for k in keys:
                        tensors[f"{mod}.{k}"] = ut[f"{n}.{k}"]
                    N = I if n != "down" else D
                    assert ut[f"{n}.jt_packed"].shape == (E, N, VL.words_per_row(kin, 12, K)), (mod, ut[f"{n}.jt_packed"].shape)
                    for k in ("jt_scale", "jt_wout") + (("jt_cs",) if n == "down" else ()):
                        assert bool(mx.all(mx.isfinite(ut[f"{n}.{k}"].astype(mx.float32))).item()), (mod, k)
                    oc = ut[f"{n}.jt_ocol"]
                    n_out[mod] = int(oc.shape[-1]) if int(mx.max(oc).item()) >= 0 else 0
                    quant[mod] = {"mode": "jangt", "kbits": K}
        assert quant[f"{base}.gate_proj"] == quant[f"{base}.up_proj"], f"L{L}: gate/up formats differ"
    cfg_out = dict(cfg)
    cfg_out.pop("quantization_config", None)
    cfg_out["quantization"] = {"group_size": 64, "bits": 8, "mode": "affine", **quant}
    if widths["jh"]:
        cfg_out["jangtq"] = JH.jangtq_declaration(sorted(widths["jh"]))
    if widths["jt"]:
        cfg_out["jangt"] = {"version": 1, "code": "v2_halfbits", "state_bits": 12, "rotation": "hadamard128-signs",
                            "outlier_columns": n_out}
    # ---- shards
    from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
    names = sorted(tensors); shards, cur, size = [], [], 0
    for k in names:
        nb = tensors[k].nbytes
        if cur and size + nb > SHARD:
            shards.append(cur); cur, size = [], 0
        cur.append(k); size += nb
    shards.append(cur)
    wm, total, file_bytes = {}, 0, 0
    for i, ks in enumerate(shards):
        fn = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(tmp / fn), {k: tensors[k] for k in ks}, metadata={"format": "mlx"})
        rewrite_aligned_safetensors(tmp / fn)
        assert verify_safetensors_alignment(tmp / fn)[1] == 0, fn
        file_bytes += (tmp / fn).stat().st_size
        for k in ks:
            wm[k] = fn; total += tensors[k].nbytes
    (tmp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=1))
    for fn in TOKFILES:
        if (src / fn).exists():
            shutil.copy2(src / fn, tmp / fn)
    if (src / "tiktoken").exists():
        shutil.copytree(src / "tiktoken", tmp / "tiktoken")
    exp_bytes = sum(tensors[k].nbytes for k in names if ".switch_mlp." in k)
    drafter_bytes = sum(tensors[k].nbytes for k in names if k.startswith(DRAFTER))
    exp_params = nL * E * 3 * D * I
    src_params = src_params_ne + exp_params
    # bpw numerator = the model-*.safetensors files minus the drafter's tensor bytes (headers/padding stay counted)
    bpw = (file_bytes - drafter_bytes) * 8 / src_params
    hist = {}
    for k, f in fm.items():
        L, grp = k.split(":"); key = f"{grp}:{f}"; hist[key] = hist.get(key, 0) + 1
    jc = {"format": "jangtq2", "format_version": 2, "format_name": "JANGHT (mixed trellis + Hadamard experts)",
          "model_name": a.name, "name": a.name, "architecture": "inkling2_loop",
          "source": {"repo": "thinkingmachines/Inkling-2-Mini", "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7"},
          "bpw": {"whole_model": round(bpw, 3), "experts": round(exp_bytes * 8 / exp_params, 3),
                  "rule": "model-*.safetensors bytes x 8 / BF16-equivalent source params; native drafter (mtp_drafter.*) "
                          "excluded from both sides; the shipped vision tower counts",
                  "source_params": src_params, "counted_bytes": file_bytes - drafter_bytes},
          "experts": {"kind": "janght", "plan_key": a.plan_key, "bytes": exp_bytes, "gib": exp_bytes / 2 ** 30,
                      "units": hist, "jangh_scale_alpha": a.jh_alpha},
          "non_experts": {"affine_8bit_gs64_modules": n8, "kept_bf16": a.keep_bf16 or None, "passthrough": "router fp32, sinks, loop/attn-res control tensors, "
                          "convs, norms, vision tower, native drafter (source dtype)"},
          "total_bytes": total, "total_gib": total / 2 ** 30}
    if a.jh_alpha and widths["jh"]:
        jc["scale_correction"] = {"alpha": a.jh_alpha, "applies_to": "jangtq2 (JANGH) units",
                                  "kind": "fp16 row scale x f^alpha, f = weight-space unit gain <w,w>/<w,q> per row "
                                          "(clipped [0.5, 2]); codes unchanged"}
    (tmp / "config.json").write_text(json.dumps(cfg_out, indent=1))
    (tmp / "jang_config.json").write_text(json.dumps(jc, indent=1))
    tmp.replace(out)
    print(json.dumps({"bundle": str(out), "shards": len(shards), "total_gib": round(total / 2 ** 30, 3),
                      "experts_gib": round(exp_bytes / 2 ** 30, 3), "bpw_whole": round(bpw, 3), "units": hist,
                      "minutes": round((time.time() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()
