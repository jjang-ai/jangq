"""Assemble a JANG_4M (MLX affine) bundle of a uniform latent-MoE Nemotron-H VL model (INTERNAL, 2026-10-15).

Built for Nemotron-3.5-Super-VL-120B-A12B. Contents = exactly what boltt.streval scores with
--experts affine:<experts> --nonexpert stages:<ne>:
  * routed experts (backbone MoE blocks + the MTP MoE sub-layer): boltt.encode_affine stage, MLX affine g64 stacked
    SwitchLinear tensors <block>.mixer.switch_mlp.fc1|fc2.{weight,scales,biases}; bits MEASURED from the packed widths
    and required to equal the stage metadata;
  * non-expert linears (Mamba in/out, attention, latent fc1/fc2, shared experts, lm_head, embeddings, MTP eh_proj and
    the MTP linears): boltt.quant_ne stage, per-module bits;
  * every other LLM tensor as stored (routers bf16 + e_score_correction_bias fp32, norms, conv1d -> MLX (C, K, 1),
    A_log, D, dt_bias, MTP enorm / hnorm / final_layernorm / router);
  * vision tower + projector + the MTP-implied vision_final_layernorm (vision_projector.*), --vision-bits affine g64
    for 2-D weights whose input width is a multiple of 64, everything else as stored;
  * config.json = the flattened llm_config (model_type nemotron_h, MTP fields kept: the bundle carries the MTP head) +
    per-module quantization; config_omni.json = the original wrapper config.
Root = model-* aligned shards + ONE index. MTP tensors stay in the model-* shards (repo rule). Never rewrites an output.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment

from boltt.model import SourceIndex, PREFIX, load_llm_config, mtp_pattern

COPY_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json",
              "processor_config.json", "LICENSE", "ultra_v3_reasoning_parser.py", "configuration_nemotron_h_omni.py",
              "configuration_radio.py", "modeling_nemotron_h_omni.py", "modeling_radio.py", "image_processing_nemotron_h_omni.py",
              "processing_nemotron_h_omni.py", "__init__.py")
EXPERT = re.compile(r"mixer\.experts\.\d+\.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--ne", required=True); ap.add_argument("--experts", required=True)
    ap.add_argument("--vision-bits", type=int, default=8)
    ap.add_argument("--model-name", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="JANG_4M"); ap.add_argument("--shard-gib", type=float, default=4.0)
    ap.add_argument("--calibration", required=True, help="calibration_summary.json (boltt.calib_summary)")
    ap.add_argument("--source-repo", required=True); ap.add_argument("--source-revision", required=True)
    ap.add_argument("--mtp-eval", default=None, help="streval JSON with the bundle's MTP numbers (recorded in jang_config)")
    a = ap.parse_args()
    out, src = Path(a.out), Path(a.src)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} exists and is not empty")
    stg = out.parent / (out.name + ".staging"); stg.mkdir(parents=True, exist_ok=False); out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 2 ** 30)
    wrapper = json.loads((src / "config.json").read_text()); llm = wrapper["llm_config"]
    lc = load_llm_config(src); bc = lc["block_configs"]; pat = mtp_pattern(lc)
    D, I, E = llm["moe_latent_size"], llm["moe_intermediate_size"], llm["n_routed_experts"]
    si = SourceIndex(src)
    quant = {"group_size": 64, "bits": 8, "mode": "affine"}
    items = []
    # ---- non-expert GPTQ stage (+ AWQ-folded norms, stored raw)
    from boltt.stream import check_awq_pairing
    check_awq_pairing(Path(a.experts), Path(a.ne))
    ne_bits, ne_norms = {}, set()
    for f in sorted(Path(a.ne).glob("*.safetensors")):
        arrs, meta = mx.load(str(f), return_metadata=True)
        for nk in json.loads(meta.get("norms", "[]")):
            assert nk in arrs and nk not in ne_norms, (f, nk)
            ne_norms.add(nk); items.append((nk, lambda f=f, k=nk: mx.load(str(f))[k]))
        bits = json.loads(meta["bits"]); ne_bits.update(bits)
        for base, b in bits.items():
            quant[base] = {"group_size": 64, "bits": int(b), "mode": "affine"}
            for s in ("weight", "scales", "biases"):
                assert f"{base}.{s}" in arrs, (f, base, s)
                items.append((f"{base}.{s}", lambda f=f, k=f"{base}.{s}": mx.load(str(f))[k]))
    # ---- routed experts (affine stage): measured bits must equal the stage metadata
    targets = [(f"L{i:02d}", f"backbone.layers.{i}.mixer") for i, b in enumerate(bc) if b["block_type"] == "moe"]
    targets += [(f"MTP{j}", f"mtp.layers.{j}.mixer") for j, t in enumerate(pat) if t == "moe"]
    exp_bits = {}
    for name, mod in targets:
        f = Path(a.experts) / f"{name}.safetensors"
        arrs, meta = mx.load(str(f), return_metadata=True)
        mb, gs = int(meta["bits"]), int(meta["group_size"])
        for fc, kin, nout in (("fc1", D, I), ("fc2", I, D)):
            m = f"{mod}.switch_mlp.{fc}"
            P, S, B = arrs[m + ".weight"], arrs[m + ".scales"], arrs[m + ".biases"]
            bits = int(P.shape[-1]) * 32 // kin
            assert bits * kin == int(P.shape[-1]) * 32 and bits == mb, (m, P.shape, kin, mb)
            assert tuple(P.shape[:2]) == (E, nout) and tuple(S.shape) == (E, nout, kin // gs) == tuple(B.shape), (m, P.shape, S.shape)
            assert bool(mx.all(mx.isfinite(S.astype(mx.float32))).item()) and bool(mx.all(mx.isfinite(B.astype(mx.float32))).item()), m
            quant[m] = {"group_size": gs, "bits": bits, "mode": "affine"}; exp_bits[m] = bits
            for s in ("weight", "scales", "biases"):
                items.append((f"{m}.{s}", lambda f=f, k=f"{m}.{s}": mx.load(str(f))[k]))
    assert len(exp_bits) == 2 * len(targets), len(exp_bits)
    # ---- every other LLM tensor as stored
    for k in sorted(k for k in si.wm if k.startswith(PREFIX)):
        name = k[len(PREFIX):]
        if EXPERT.search(name) or name[: -len(".weight")] in ne_bits or name in ne_norms:
            continue
        if name.endswith("conv1d.weight"):
            items.append((name, lambda k=k: si.get(k).moveaxis(2, 1) if si.get(k).shape[-1] != 1 else si.get(k)))
        else:
            items.append((name, lambda k=k: si.get(k)))
    # ---- vision tower + projector (+ vision_projector.vision_final_layernorm)
    vis = sorted(k for k in si.wm if not k.startswith(PREFIX))
    assert all(k.startswith(("vision_model.", "mlp1.", "vision_projector.")) for k in vis), [k for k in vis if not k.startswith(("vision_model.", "mlp1.", "vision_projector."))]
    side = src / "model-summary-idxs.safetensors"
    side_t = mx.load(str(side)) if side.exists() else {}
    vq = 0
    for k in vis:
        if a.vision_bits and k.endswith(".weight") and si.get(k).ndim == 2 and si.get(k).shape[1] % 64 == 0:
            base = k[: -len(".weight")]; memo = {}

            def qv(k=k, memo=memo):
                q, s, b = mx.quantize(si.get(k).astype(mx.bfloat16), group_size=64, bits=a.vision_bits)
                memo["s"], memo["b"] = s, b; return q
            items += [(base + ".weight", qv), (base + ".scales", lambda memo=memo: memo["s"]), (base + ".biases", lambda memo=memo: memo.pop("b"))]
            quant[base] = {"group_size": 64, "bits": a.vision_bits, "mode": "affine"}; vq += 1
            continue
        items.append((k, lambda k=k: si.get(k)))
    for k in side_t:
        if k not in si.wm:                                   # Super-VL also indexes summary_idxs in the main weight map
            items.append((k, lambda k=k: side_t[k]))
    print(f"routed projections {len(exp_bits)} (incl. MTP), non-expert affine {len(ne_bits)}, vision quantized {vq}, tensors {len(items)}", flush=True)
    # ---- shards
    limit = int(a.shard_gib * 2 ** 30); shards, cur, cur_b = [], {}, 0

    def flush():
        nonlocal cur, cur_b
        if cur:
            i = len(shards) + 1; p_ = stg / f"part-{i:05d}.safetensors"
            mx.eval(list(cur.values())); mx.save_safetensors(str(p_), cur, metadata={"format": "mlx"}); shards.append((p_, list(cur)))
            print(f"  staged shard {i} ({p_.stat().st_size / 2**30:.2f} GiB)", flush=True)
            cur, cur_b = {}, 0; si.release(); mx.clear_cache()
    seen = set()
    for name, ld in items:
        assert name not in seen, f"duplicate tensor {name}"; seen.add(name)
        t = ld(); cur[name] = t; cur_b += t.nbytes
        if cur_b >= limit:
            flush()
    flush()
    n = len(shards); weight_map = {}; total = 0
    for i, (p_, names) in enumerate(shards, 1):
        dst = out / f"model-{i:05d}-of-{n:05d}.safetensors"
        rewrite_aligned_safetensors(p_, dst); nn_, bad = verify_safetensors_alignment(dst); assert not bad, (dst, bad)
        p_.unlink(); total += dst.stat().st_size
        for k in names:
            weight_map[k] = dst.name
    stg.rmdir()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=1))
    # ---- config
    gen = json.loads((src / "generation_config.json").read_text()); eos = gen["eos_token_id"]; eos = list(eos) if isinstance(eos, list) else [eos]
    cfg = {k: v for k, v in llm.items() if k not in ("auto_map", "architectures", "_megatron_bridge_hf_prefix")}
    cfg["time_step_limit"] = [float(x["__float__"]) if isinstance(x, dict) else x for x in cfg["time_step_limit"]]
    cfg["time_step_limit"] = [x if math.isfinite(x) else 1e30 for x in cfg["time_step_limit"]]
    cfg.update({"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "num_hidden_layers": len(bc),
                "layers_block_type": [b["block_type"] for b in bc], "eos_token_id": eos, "tie_word_embeddings": False,
                "quantization": quant, "_jang_source": wrapper["architectures"][0], "_jang_modality": "vision"})
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "config_omni.json").write_text(json.dumps({k: v for k, v in wrapper.items() if k != "quantization_config"}, indent=1))
    (out / "generation_config.json").write_text(json.dumps({"bos_token_id": gen.get("bos_token_id"), "eos_token_id": eos, "pad_token_id": 0,
                                                            "do_sample": True, "temperature": 1.0, "top_p": 0.95}, indent=2))
    for f in COPY_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    tc = out / "tokenizer_config.json"
    if tc.exists() and (out / "chat_template.jinja").exists():
        c = json.loads(tc.read_text()); c["chat_template"] = (out / "chat_template.jinja").read_text()
        tc.write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n")
    # ---- bpw over the BF16 source parameter count (every source tensor incl. vision + MTP)
    src_params = 0
    for f in sorted(set(si.wm.values()) | ({side.name} if side.exists() else set())):
        with open(src / f, "rb") as fh:
            hdr = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        src_params += sum(int(np.prod(m_["shape"])) for k, m_ in hdr.items() if k != "__metadata__")
    bpw = total * 8 / src_params
    calibration = json.loads(Path(a.calibration).read_text())
    mtp_eval = json.loads(Path(a.mtp_eval).read_text()).get("mtp") if a.mtp_eval else None
    used_bits = sorted({v["bits"] for k, v in quant.items() if isinstance(v, dict)})
    rep_e = json.loads((Path(a.experts) / "report.json").read_text()) if (Path(a.experts) / "report.json").exists() else {}
    rep_n = json.loads((Path(a.ne) / "report.json").read_text()) if (Path(a.ne) / "report.json").exists() else {}
    e_awq = {k.rsplit(".switch_mlp", 1)[0]: v["awq"] for k, v in rep_e.items() if isinstance(v, dict) and v.get("awq") and k.endswith("fc1")}
    n_awq = {k[4:]: v for k, v in rep_n.items() if k.startswith("awq:")}
    awq = None
    if e_awq or n_awq:
        from collections import Counter
        awq = {"experts": {"folds": "fc1 input: per-latent-channel scale folded into fc1_latent_proj rows (shared by all experts); "
                                    "fc2 input: per-expert scale through fc1 rows (relu2(r u) = r^2 relu2(u), exact)",
                           "alpha_fc1_hist": dict(Counter(str(v["alpha_fc1"]) for v in e_awq.values())),
                           "alpha_fc2_hist": dict(Counter(str(v["alpha_fc2"]) for v in e_awq.values()))},
               "nonexpert": {"folds": "norm -> Mamba in_proj, gated norm -> Mamba out_proj, norm -> attention q/k/v, MTP enorm/hnorm -> eh_proj, "
                                      "MTP norm -> q/k/v; realized scale n / bf16(n / s) compensated exactly",
                             "alpha_hist": dict(Counter(str(g["alpha"]) for v in n_awq.values() for g in v.values())),
                             "folded_norms": len(ne_norms)},
               "alpha_search": "per layer, min Hessian-weighted RTN error over a grid incl. 0 (identity)"}
    ne_groups = lambda f: sorted({v for k, v in ne_bits.items() if f(k)})
    jc = {"format": "jang", "format_version": "2.0", "model_name": a.model_name,
          "quantization": {"method": "jang-gptq", "profile": a.profile, "actual_bits": round(bpw, 3), "block_size": 64,
                           "calibration_method": "activations (native BF16 traces)", "quantization_method": "gptq (per-expert Hessians)",
                           "bit_widths_used": used_bits, "quantization_scheme": "asymmetric", "quantization_backend": "mx.quantize",
                           **({"awq": awq} if awq else {})},
          "bpw": {"whole_model": round(bpw, 3), "rule": f"model-* shard bytes x 8 / BF16 source parameter count ({src_params/1e9:.3f}B, incl. vision + MTP)"},
          "source_model": {"repo": a.source_repo, "revision": a.source_revision, "dtype": "bfloat16"},
          "calibration": calibration,
          "architecture": {"type": "hybrid_moe", "attention": "gqa", "has_vision": True, "has_ssm": True, "has_moe": True, "has_mtp": bool(pat)},
          "plan": {"routed_experts": f"affine {sorted(set(exp_bits.values()))}-bit g64, GPTQ (per-expert w^2-weighted Hessians)",
                   "nonexpert": {"mamba_in_out": ne_groups(lambda k: ".mixer.in_proj" in k or ".mixer.out_proj" in k),
                                 "shared_experts": ne_groups(lambda k: ".shared_experts." in k),
                                 "attention_latent_head_embed_mtp": ne_groups(lambda k: not (".mixer.in_proj" in k or ".mixer.out_proj" in k or ".shared_experts." in k)),
                                 "method": "GPTQ (MLX affine g64, bf16 scales/biases); embeddings RTN"},
                   "vision": f"affine {a.vision_bits}-bit g64 (2-D weights)" if a.vision_bits else "BF16 as stored",
                   "weights_gb": total / 1e9, "weights_gib": total / 2 ** 30},
          "runtime": {"total_weight_bytes": total, "total_weight_gb": round(total / 2 ** 30, 2)},
          "has_vision": True, "has_video": False, "has_audio": False,
          "capabilities": {"family": "nemotron_h", "reasoning_parser": "deepseek_r1", "tool_parser": "qwen3_coder", "think_in_template": True,
                           "supports_tools": True, "supports_thinking": True, "modality": "vision", "cache_type": "hybrid",
                           "reasoning_modes": {"on": {"enable_thinking": True}, "medium": {"enable_thinking": True, "medium_effort": True},
                                               "off": {"enable_thinking": False}}},
          "chat": {"sampling_defaults": {"temperature": 1.0, "top_p": 0.95, "do_sample": True}, "eos_token_ids": eos,
                   "thinking": {"supported": True, "template_flag": "enable_thinking", "default": True}}}
    if pat:
        jc["mtp"] = {"num_nextn_predict_layers": 1, "pattern": "".join({"attention": "*", "moe": "E"}[t] for t in pat),
                     "tensors": "mtp.layers.* in the model-* shards", "hidden_input": "target backbone output AFTER norm_f (vLLM NemotronH MTP)",
                     "fusion": "eh_proj(cat(enorm(embed(token t+1)), hnorm(h_t))) -> pattern blocks -> final_layernorm -> shared lm_head",
                     "quantization": {"experts": f"affine {sorted(set(v for k, v in exp_bits.items() if k.startswith('mtp.')))}-bit g64 GPTQ",
                                      "linears": "affine 8-bit g64 GPTQ (eh_proj, attention, latent, shared)"},
                     "heldout": mtp_eval}
    (out / "jang_config.json").write_text(json.dumps(jc, indent=1))
    if pat:                                                      # MTP block written -> measured proposal-head stamp (contract)
        from jang_tools.mtp_head_guard import write_proposal_head_stamp
        print("proposal-head stamp: " + write_proposal_head_stamp(out, family="nemotron_h"), flush=True)
    # ---- fail-closed layout checks
    for f in sorted(out.rglob("*.safetensors")):
        nn_, bad = verify_safetensors_alignment(f)
        assert nn_ > 0 and not bad, f"unaligned or empty tensor file: {f} ({bad}/{nn_})"
    root_st = sorted(p.name for p in out.glob("*.safetensors"))
    root_idx = sorted(p.name for p in out.glob("*index.json"))
    assert root_st and all(n_.startswith("model-") for n_ in root_st), root_st
    assert root_idx == ["model.safetensors.index.json"], root_idx
    assert set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"].values()) == set(root_st)
    print(f"layout OK: {len(root_st)} shards + 1 index, all aligned", flush=True)
    print(f"DONE: {n} shards {total/1e9:.3f} GB ({total/2**30:.3f} GiB); bpw {bpw:.3f} over {src_params/1e9:.3f} B source params -> {out}", flush=True)


if __name__ == "__main__":
    main()
