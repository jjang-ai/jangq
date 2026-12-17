"""Assemble the Nemotron-3.5-Bolt-74B-A9B JANG bundle (INTERNAL, 2026-10-15). Port of mimot.assemble.

Contents (exactly what boltt.streval scores with --experts stages:<jt>+<jh> --nonexpert stages:<ne>):
  * routed experts: per projection the FIRST holder wins (--jt JANGT stage, then --jh JANGH stage); every unit's
    MEASURED format (widths read from the tensors) must equal the plan's (--plan / --plan-key, boltt.allocate);
  * non-expert linears from the GPTQ stage (boltt.quant_ne): MLX affine g64, bf16 scales / biases, per-module bits;
  * routers (bf16) + e_score_correction_bias (fp32), norms, conv1d (MLX layout (C, K, 1)), A_log, D, dt_bias: as stored;
  * vision tower + projector (vision_model.*, mlp1.*, summary_idxs): BF16 as stored, or --vision-bits affine g64 for
    2-D weights whose input width is a multiple of 64;
  * config.json = the flattened llm_config (model_type nemotron_h, block_configs kept: per-block MoE widths) +
    quantization + jangtq declaration; config_omni.json = the original wrapper config (no quantization_config).
No MTP in the source. Root = model-* aligned shards + ONE index. Never rewrites an existing output.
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
from jang_tools.jangt import v2l as VL

from boltt.model import SourceIndex, PREFIX

COPY_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "processor_config.json",
              "LICENSE", "ultra_v3_reasoning_parser.py", "configuration_nemotron_h.py", "configuration_nemotron_h_omni.py",
              "configuration_nemotron_h_puzzle.py", "configuration_radio.py", "modeling_nemotron_h.py", "modeling_nemotron_h_omni.py",
              "modeling_nemotron_h_puzzle.py", "modeling_radio.py", "image_processing_nemotron_h_omni.py",
              "processing_nemotron_h_omni.py", "__init__.py")
JANGTQ = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic"}
EXPERT = re.compile(r"mixer\.experts\.\d+\.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--ne", required=True)
    ap.add_argument("--jt", default=None); ap.add_argument("--jh", default=None)
    ap.add_argument("--plan", required=True); ap.add_argument("--plan-key", required=True)
    ap.add_argument("--vision-bits", type=int, default=0)
    ap.add_argument("--codebooks-from", required=True, help="a JANGH(T) bundle config.json holding the jangtq codebooks")
    ap.add_argument("--model-name", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard-gib", type=float, default=4.0)
    ap.add_argument("--lilicorr", default=None, help="NVIDIA LiLiCorr drafter dir -> lilicorr/ (NVFP4 values exact as MLX nvfp4)")
    a = ap.parse_args()
    out, src = Path(a.out), Path(a.src)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} exists and is not empty")
    stg = out.parent / (out.name + ".staging"); stg.mkdir(parents=True, exist_ok=False); out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 2 ** 30)
    wrapper = json.loads((src / "config.json").read_text()); llm = wrapper["llm_config"]; bc = llm["block_configs"]
    D = llm["moe_latent_size"]
    plan = json.loads(Path(a.plan).read_text())[a.plan_key]["formats"]
    calibration = json.loads((Path(a.plan).parent / "calibration_summary.json").read_text())
    si = SourceIndex(src)
    ne = Path(a.ne); ne_bits = {}
    quant = {"group_size": 64, "bits": 8, "mode": "affine"}
    items = []                                      # (name, loader) in shard order

    # ---- non-expert GPTQ stage
    for f in sorted(ne.glob("*.safetensors")):
        arrs, meta = mx.load(str(f), return_metadata=True)
        bits = json.loads(meta["bits"]); ne_bits.update(bits)
        for base, b in bits.items():
            quant[base] = {"group_size": 64, "bits": int(b)}
            for s in ("weight", "scales", "biases"):
                items.append((f"{base}.{s}", lambda f=f, k=f"{base}.{s}": mx.load(str(f))[k]))
    # ---- every other LLM tensor as stored (routers, norms, SSM params); conv1d -> MLX (C, K, 1)
    llm_keys = sorted(k for k in si.wm if k.startswith(PREFIX))
    for k in llm_keys:
        name = k[len(PREFIX):]
        if EXPERT.search(name) or name[: -len(".weight")] in ne_bits:
            continue
        if name.endswith("conv1d.weight"):
            items.append((name, lambda k=k: si.get(k).moveaxis(2, 1) if si.get(k).shape[-1] != 1 else si.get(k)))
        else:
            items.append((name, lambda k=k: si.get(k)))
    # ---- vision tower + projector
    vis = sorted(k for k in si.wm if not k.startswith(PREFIX))
    side = src / "model-summary-idxs.safetensors"
    side_t = mx.load(str(side)) if side.exists() else {}
    vq = 0
    for k in vis:
        if a.vision_bits and k.endswith(".weight"):
            shp = None
            if si.get(k).ndim == 2 and si.get(k).shape[1] % 64 == 0:
                shp = si.get(k).shape
            if shp is not None:
                base = k[: -len(".weight")]; memo = {}

                def qv(k=k, memo=memo):
                    q, s, b = mx.quantize(si.get(k).astype(mx.bfloat16), group_size=64, bits=a.vision_bits)
                    memo["s"], memo["b"] = s, b; return q
                items += [(base + ".weight", qv), (base + ".scales", lambda memo=memo: memo["s"]), (base + ".biases", lambda memo=memo: memo.pop("b"))]
                quant[base] = {"group_size": 64, "bits": a.vision_bits}; vq += 1
                continue
        items.append((k, lambda k=k: si.get(k)))
    for k in side_t:
        items.append((k, lambda k=k: side_t[k]))
    # ---- routed experts
    counts = {"jt": 0, "jh": 0}
    moe = [i for i, b in enumerate(bc) if b["block_type"] == "moe"]
    jtd, jhd = (Path(a.jt) if a.jt else None), (Path(a.jh) if a.jh else None)
    outliers = {}
    for L in moe:
        E, I = bc[L]["n_routed_experts"], bc[L]["moe_intermediate_size"]
        jf = jtd / f"L{L:02d}.safetensors" if jtd else None; hf = jhd / f"L{L:02d}.safetensors" if jhd else None
        jsf = mx.load(str(jf)) if jf is not None and jf.exists() else {}
        hsf = mx.load(str(hf)) if hf is not None and hf.exists() else {}
        for fc, grp, kin in (("fc1", "gate_up", D), ("fc2", "down", I)):
            m = f"backbone.layers.{L}.mixer.switch_mlp.{fc}"; want = plan[f"{L}:{grp}"]
            if m + ".jt_packed" in jsf:
                kb = np.array(jsf[m + ".jt_kbits"]).reshape(-1); assert (kb == kb[0]).all(), f"{m}: per-expert widths"
                K = float(kb[0]); K = int(K) if K.is_integer() else K
                assert want == f"jt{K}", (m, want, K)
                scale = jsf[m + ".jt_scale"]; E_, N = scale.shape; W = VL.words_per_row(kin, 12, K)
                assert E_ == E and jsf[m + ".jt_packed"].size == E * N * W, (m, jsf[m + ".jt_packed"].size, E * N * W)
                assert bool(mx.all(mx.isfinite(scale)).item()), f"non-finite scale in {m}"
                items.append((m + ".jt_packed", lambda jf=jf, m=m, s=(E, N, W): mx.load(str(jf))[m + ".jt_packed"].reshape(*s)))
                for s in ("jt_scale", "jt_su", "jt_ocol", "jt_wout") + (("jt_cs",) if fc == "fc2" else ()):
                    items.append((f"{m}.{s}", lambda jf=jf, key=f"{m}.{s}": mx.load(str(jf))[key]))
                quant[m] = {"mode": "jangt", "kbits": K}
                oc = jsf[m + ".jt_ocol"]; outliers[m] = int(oc.shape[-1]) if int(mx.max(oc).item()) >= 0 else 0
                counts["jt"] += 1
                continue
            assert m + ".tq2_packed" in hsf, f"{m}: in neither the JANGT nor the JANGH stage"
            pk = hsf[m + ".tq2_packed"]; bits = int(pk.shape[-1]) * 32 // kin
            assert bits * kin == int(pk.shape[-1]) * 32 and pk.shape[0] == E, (m, pk.shape, kin, E)
            assert want == f"jh{bits}", (m, want, bits)
            assert bool(mx.all(mx.isfinite(hsf[m + ".tq2_scales"].astype(mx.float32))).item()), f"non-finite scale in {m}"
            for s in ("tq2_packed", "tq2_scales"):
                items.append((f"{m}.{s}", lambda hf=hf, key=f"{m}.{s}": mx.load(str(hf))[key]))
            quant[m] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
            counts["jh"] += 1
    assert counts["jt"] + counts["jh"] == 2 * len(moe), counts
    print(f"routed projections {counts}, non-expert affine {len(ne_bits)}, vision quantized {vq}, tensors {len(items)}", flush=True)
    # ---- shards
    limit = int(a.shard_gib * 2 ** 30); shards, cur, cur_b = [], {}, 0

    def flush():
        nonlocal cur, cur_b
        if cur:
            i = len(shards) + 1; p_ = stg / f"part-{i:05d}.safetensors"
            mx.eval(list(cur.values())); mx.save_safetensors(str(p_), cur, metadata={"format": "mlx"}); shards.append((p_, list(cur)))
            print(f"  staged shard {i} ({p_.stat().st_size / 2**30:.2f} GiB)", flush=True)
            cur, cur_b = {}, 0; si.release(); mx.clear_cache()
    for name, ld in items:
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
    # ---- config: flattened LLM config (+ block_configs) + quantization; wrapper -> config_omni.json
    gen = json.loads((src / "generation_config.json").read_text()); eos = list(gen["eos_token_id"])
    cfg = {k: v for k, v in llm.items() if k not in ("auto_map", "architectures", "_megatron_bridge_hf_prefix", "mtp_block_configs",
                                                    "mtp_layers_block_type", "mtp_num_hidden_layers")}
    cfg["time_step_limit"] = [float(x["__float__"]) if isinstance(x, dict) else x for x in cfg["time_step_limit"]]
    cfg["time_step_limit"] = [x if math.isfinite(x) else 1e30 for x in cfg["time_step_limit"]]
    cfg.update({"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "num_hidden_layers": len(bc),
                "layers_block_type": [b["block_type"] for b in bc], "eos_token_id": eos, "num_nextn_predict_layers": 0,
                "tie_word_embeddings": False, "quantization": quant,
                "_jang_source": wrapper["architectures"][0], "_jang_modality": "vision"})
    cb = json.loads(Path(a.codebooks_from).read_text())["jangtq"]
    cfg["jangtq"] = {**JANGTQ, "codebooks": cb["codebooks"]}
    if counts["jt"]:
        cfg["jangt"] = {"version": 1, "code": "v2_halfbits", "state_bits": 12, "rotation": "hadamard128-signs", "outlier_columns": outliers}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    w2 = {k: v for k, v in wrapper.items() if k != "quantization_config"}
    (out / "config_omni.json").write_text(json.dumps(w2, indent=1))
    (out / "generation_config.json").write_text(json.dumps({"bos_token_id": gen.get("bos_token_id"), "eos_token_id": eos, "pad_token_id": 0,
                                                            "do_sample": True, "temperature": 1.0, "top_p": 0.95}, indent=2))
    for f in COPY_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    tc = out / "tokenizer_config.json"
    if tc.exists():
        c = json.loads(tc.read_text()); c["chat_template"] = (out / "chat_template.jinja").read_text()
        tc.write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n")
    # ---- LiLiCorr drafter (Eric 2026-10-15: include it, like MiMo's dflash/): NVIDIA's NVFP4 values carried EXACTLY.
    # MLX nvfp4 = e2m1 x fp8-e4m3 scale per 16, same bits as modelopt (bytes viewed little-endian as uint32 = MLX
    # packing; measured max |diff| 0.0); modelopt's per-tensor weight_scale_2 has no MLX slot -> stored as
    # <m>.weight_scale_2 (y = (W_nvfp4 x) * weight_scale_2). Every other tensor BF16 as shipped.
    drafter = None
    if a.lilicorr:
        import torch
        from safetensors import safe_open
        ld = Path(a.lilicorr); dd = out / "lilicorr"; dd.mkdir()
        dcfg = json.loads((ld / "config.json").read_text())
        dq, dquant = {}, {}
        with safe_open(str(ld / "model.safetensors"), "pt") as fh:
            keys = list(fh.keys())
            nv = sorted({k[: -len(".weight_scale_2")] for k in keys if k.endswith(".weight_scale_2")})
            for k in keys:
                base = k.rsplit(".", 1)[0] if k.endswith((".weight", ".weight_scale", ".weight_scale_2")) else None
                if base in nv:
                    t = fh.get_tensor(k)
                    if k.endswith(".weight"):
                        dq[base + ".weight"] = mx.array(np.ascontiguousarray(t.numpy()).view(np.uint32))
                    elif k.endswith(".weight_scale"):
                        dq[base + ".scales"] = mx.array(t.view(torch.uint8).numpy())
                    else:
                        dq[base + ".weight_scale_2"] = mx.array(np.array([float(t.float())], np.float32))
                    continue
                t = fh.get_tensor(k)
                dq[k] = mx.array(t.float().numpy()).astype(mx.bfloat16) if t.dtype == torch.bfloat16 else mx.array(t.numpy())
        for b in nv:
            dquant[b] = {"mode": "nvfp4", "group_size": 16, "bits": 4, "global_scale": f"{b}.weight_scale_2"}
        mx.save_safetensors(str(dd / "lilicorr_draft_model.safetensors"), dq, metadata={"format": "mlx"})
        rewrite_aligned_safetensors(dd / "lilicorr_draft_model.safetensors")
        dcfg["source_quantization_config"] = dcfg.pop("quantization_config", None)
        dcfg["quantization"] = {"mode": "nvfp4", "group_size": 16, "bits": 4, **dquant}
        (dd / "config.json").write_text(json.dumps(dcfg, indent=2))
        (dd / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": (dd / "lilicorr_draft_model.safetensors").stat().st_size},
                                                                     "weight_map": {k: "lilicorr_draft_model.safetensors" for k in sorted(dq)}}, indent=1))
        for f in ("LICENSE", "README.md"):
            if (ld / f).exists():
                shutil.copy2(ld / f, dd / f)
        dfc = dcfg.get("dflash_config") or {}
        drafter = {"type": "lilicorr", "path": "lilicorr/", "source": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr",
                   "license": "OpenMDW-1.1", "trained_against": "NVIDIA's 24GB (IQ2_XXS QAD) target, not this quant",
                   "weights": "NVIDIA's NVFP4 values exactly: MLX nvfp4 (group 16, fp8 e4m3 scales) x per-tensor weight_scale_2; rest BF16",
                   "block_size": dcfg.get("block_size"), "mask_token_id": dfc.get("mask_token_id"), "target_layer_ids": dfc.get("target_layer_ids"),
                   "swa_window": dfc.get("swa_window_size"), "candidate_topk": dfc.get("lilicorr_candidate_topk"),
                   "uses_target_embeddings_and_lm_head": True, "runtime": "not wired in vMLX yet (DFlash-style lane needed)"}
        print(f"lilicorr: {len(nv)} NVFP4 modules exact, {len(dq)} tensors, {(dd / 'lilicorr_draft_model.safetensors').stat().st_size/1e9:.3f} GB", flush=True)
    # ---- bpw over the BF16 source parameter count (every source tensor incl. vision)
    src_params = 0
    for f in sorted(set(si.wm.values())) + ([side.name] if side.exists() else []):
        with open(src / f, "rb") as fh:
            hdr = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        src_params += sum(int(np.prod(m_["shape"])) for k, m_ in hdr.items() if k != "__metadata__")
    bpw = total * 8 / src_params
    hist = {}
    for k, v in quant.items():
        if isinstance(v, dict) and ".switch_mlp." in k:
            h = f"{k.rsplit('.', 1)[1]}:{v['mode']}:{v.get('kbits', v.get('bits'))}"; hist[h] = hist.get(h, 0) + 1
    mixed = counts["jt"] > 0
    jc = {"format": "jangtq2", "format_version": 2,
          "format_name": "JANGHT (mixed trellis + Hadamard experts)" if mixed else "JANGH (Hadamard-32 codebook experts)",
          "model_name": a.model_name, "former_internal_name": out.name,
          "bpw": {"whole_model": round(bpw, 3), "rule": f"model-* shard bytes x 8 / BF16 source parameter count ({src_params/1e9:.3f}B, incl. vision)"},
          "calibration": calibration,
          "expert_units": {f"{k.split('.')[2]}:{k.rsplit('.', 1)[1]}": f"{'jangt' if v['mode'] == 'jangt' else 'jangh'}:{v.get('kbits', v.get('bits'))}"
                           for k, v in quant.items() if isinstance(v, dict) and ".switch_mlp." in k},
          "jangtq": cfg["jangtq"], **({"jangt": cfg["jangt"]} if mixed else {}),
          "source": {"repo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", "revision": "a6a1e5030819a130a1ea08aadb1fe42f4cc86777",
                     "precision": "BF16 (the pre-QAD teacher of NVIDIA's 24GB release)"},
          "plan": {"plan_key": a.plan_key, "weights_gb": total / 1e9, "weights_gib": total / 2 ** 30, "routed_formats_histogram": hist,
                   "units": counts, "nonexpert": {"mamba_in_out": sorted({v for k, v in ne_bits.items() if ".mixer.in_proj" in k or ".mixer.out_proj" in k}),
                                                  "shared_experts": sorted({v for k, v in ne_bits.items() if ".shared_experts." in k}),
                                                  "attention_latent_head_embed": sorted({v for k, v in ne_bits.items() if not (".mixer.in_proj" in k or ".mixer.out_proj" in k or ".shared_experts." in k)}),
                                                  "method": "GPTQ (MLX affine g64, bf16 scales/biases); embeddings RTN"},
                   "vision": f"affine {a.vision_bits}-bit g64 (2-D weights)" if a.vision_bits else "BF16 as stored"},
          **({"drafter": drafter} if drafter else {}),
          "has_vision": True, "has_video": True, "has_audio": False,
          # tool_parser qwen3_coder (NVIDIA's own vLLM recipe for Bolt; vMLX maps it to its XML-function parser). With
          # "nemotron", vMLX treats the Qwen-style template as "qwen native" and injects 754 chars of extra tool_choice=
          # required instructions; A/B on this bundle: template-only -> complete calls, injected -> empty <function>.
          "capabilities": {"family": "nemotron_h", "reasoning_parser": "deepseek_r1", "tool_parser": "qwen3_coder", "think_in_template": True,
                           "supports_tools": True, "supports_thinking": True, "modality": "vision",
                           "reasoning_modes": {"on": {"enable_thinking": True}, "medium": {"enable_thinking": True, "medium_effort": True},
                                               "off": {"enable_thinking": False}}, "cache_type": "hybrid"},
          "chat": {"sampling_defaults": {"temperature": 1.0, "top_p": 0.95, "do_sample": True}, "eos_token_ids": eos,
                   "thinking": {"supported": True, "template_flag": "enable_thinking", "default": True}}}
    (out / "jang_config.json").write_text(json.dumps(jc, indent=1))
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
