"""Assemble the MiMo-V2.6-Flash-MOPD JANGHT bundle (INTERNAL, 2026-10-14). Port of glmt.assemble / jangt.n05_assemble.

Per routed projection the FIRST holder wins (exactly what mimot.streval scores):  --jt JANGT stage, --jh JANGH stage.
Every unit's MEASURED format (widths read from the tensors) must equal the plan's (--plan/--plan-key, mimot.allocate).
Non-experts from the verified stage (mimot.stage): 2-D text weights (qkv, o_proj, dense L0 MLP, embed, lm_head) affine-8 g64
with bf16 scales/biases; routers + e_score bias fp32, sinks fp32, norms bf16. MTP dropped (DFlash replaces it).
Media verbatim from the source: visual.* / audio_encoder.* / speech_embeddings.* (BF16) into the model shards, and
audio_tokenizer/ with ONLY the encoder tensors (the decoder is speech OUTPUT, not used by the runtime: v26_audio reads
"encoder.*"). DFlash drafter (MIT) -> dflash/ with its 2-D weights affine-8 g64 (--dflash-mode bf16 copies it verbatim).
Root = model-* aligned shards + ONE index. Never rewrites an existing output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
from jang_tools.jangt import v2l as VL
from mimot.stage import Stage

PROJ_KIN = {"gate": 4096, "up": 4096, "down": 2048}
COPY_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE",
              "configuration_mimo_v2.py", "preprocessor_config.json")   # vMLX reads config.json processor_config; HF/SGLang read this
A8 = {"group_size": 64, "bits": 8, "mode": "affine"}
JANGTQ = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic"}


def q8(w):
    q, s, b = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=8)
    return q, s.astype(mx.bfloat16), b.astype(mx.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True)
    ap.add_argument("--jt", required=True); ap.add_argument("--jh", default=None)
    ap.add_argument("--plan", required=True); ap.add_argument("--plan-key", required=True)
    ap.add_argument("--dflash-mode", choices=("affine8", "bf16"), default="affine8")
    ap.add_argument("--codebooks-from", required=True, help="a JANGH(T) bundle config.json holding the jangtq codebooks")
    ap.add_argument("--model-name", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard-gib", type=float, default=5.0)
    a = ap.parse_args()
    out, src = Path(a.out), Path(a.src)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} exists and is not empty")
    stg = out.parent / (out.name + ".staging"); stg.mkdir(parents=True, exist_ok=False); out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 2 ** 30)
    st = Stage(a.stage, a.src); A = st.args
    plan = json.loads(Path(a.plan).read_text())[a.plan_key]["formats"]
    calib_p = Path(a.plan).parent / "calibration_summary.json"          # written by hand from the build logs; must exist
    calibration = json.loads(calib_p.read_text())
    jtd, jhd = Path(a.jt), (Path(a.jh) if a.jh else None)
    quant = dict(A8); outliers = {}
    items = []                                  # (name, loader) loader() -> mx.array (consumed in order)
    memo = {}
    # ---- non-experts
    for k in sorted(st.ne):
        v = st.ne[k]
        if v.ndim == 2 and k.endswith(".weight") and ".mlp.gate." not in k and v.shape[1] % 64 == 0:
            base = k[: -len(".weight")]

            def wq(k=k):
                q, s_, b_ = q8(st.ne[k]); memo[k] = (s_, b_); return q
            items.append((base + ".weight", wq))
            items.append((base + ".scales", lambda k=k: memo[k][0]))
            items.append((base + ".biases", lambda k=k: memo.pop(k)[1]))
        else:
            items.append((k, lambda k=k: st.ne[k]))
    # ---- media (verbatim BF16 from the source shards)
    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    media = sorted(k for k in wm if k.startswith(("visual.", "audio_encoder.", "speech_embeddings.")))
    files = {}
    for k in media:
        files.setdefault(wm[k], []).append(k)

    def media_loader(f, k):
        return lambda: mx.load(str(src / f))[k]
    for f, ks in files.items():
        for k in ks:
            items.append((k, media_loader(f, k)))
    # ---- routed experts
    counts = {"jt": 0, "jh": 0}
    moe = [i for i in range(A.num_hidden_layers) if A.moe_layer_freq[i]]
    for L in moe:
        jf = jtd / f"L{L:02d}.safetensors"; hf = jhd / f"L{L:02d}.safetensors" if jhd else None
        jsf = mx.load(str(jf)) if jf.exists() else {}
        hsf = mx.load(str(hf)) if hf is not None and hf.exists() else {}
        for p in ("gate", "up", "down"):
            m = f"model.layers.{L}.mlp.switch_mlp.{p}_proj"; grp = "gate_up" if p != "down" else "down"; want = plan[f"{L}:{grp}"]
            if m + ".jt_packed" in jsf:
                kb = np.array(jsf[m + ".jt_kbits"]).reshape(-1); assert (kb == kb[0]).all(), f"{m}: per-expert widths"
                K = float(kb[0]); K = int(K) if K.is_integer() else K
                assert want == f"jt{K}", (m, want, K)
                scale = jsf[m + ".jt_scale"]; E, N = scale.shape; W = VL.words_per_row(PROJ_KIN[p], 12, K)
                assert jsf[m + ".jt_packed"].size == E * N * W, (m, jsf[m + ".jt_packed"].size, E * N * W)
                assert bool(mx.all(mx.isfinite(scale)).item()), f"non-finite scale in {m}"
                items.append((m + ".jt_packed", lambda jf=jf, m=m, s=(E, N, W): mx.load(str(jf))[m + ".jt_packed"].reshape(*s)))
                for s in ("jt_scale", "jt_su", "jt_ocol", "jt_wout") + (("jt_cs",) if p == "down" else ()):
                    items.append((f"{m}.{s}", lambda jf=jf, key=f"{m}.{s}": mx.load(str(jf))[key]))
                quant[m] = {"mode": "jangt", "kbits": K}
                oc = jsf[m + ".jt_ocol"]
                outliers[m] = int(oc.shape[-1]) if int(mx.max(oc).item()) >= 0 else 0
                counts["jt"] += 1
                continue
            assert m + ".tq2_packed" in hsf, f"{m}: in neither the JANGT nor the JANGH stage"
            bits = int(hsf[m + ".tq2_packed"].shape[-1]) * 32 // PROJ_KIN[p]
            assert want == f"jh{bits}", (m, want, bits)
            assert bool(mx.all(mx.isfinite(hsf[m + ".tq2_scales"].astype(mx.float32))).item()), f"non-finite scale in {m}"
            for s in ("tq2_packed", "tq2_scales"):
                items.append((f"{m}.{s}", lambda hf=hf, key=f"{m}.{s}": mx.load(str(hf))[key]))
            quant[m] = {"mode": "jangtq2", "bits": bits, "rotation": "hadamard32"}
            counts["jh"] += 1
    assert counts["jt"] + counts["jh"] == 3 * len(moe), counts
    print(f"routed projections {counts}, tensors {len(items)}", flush=True)
    # ---- shards
    limit = int(a.shard_gib * 2 ** 30); shards, cur, cur_b = [], {}, 0

    def flush():
        nonlocal cur, cur_b
        if cur:
            i = len(shards) + 1; p_ = stg / f"part-{i:05d}.safetensors"
            mx.eval(list(cur.values())); mx.save_safetensors(str(p_), cur, metadata={"format": "mlx"}); shards.append((p_, list(cur)))
            print(f"  staged shard {i} ({p_.stat().st_size / 2**30:.2f} GiB)", flush=True)
            cur, cur_b = {}, 0; mx.clear_cache()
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
    # ---- audio tokenizer: encoder only
    (out / "audio_tokenizer").mkdir()
    for f in (src / "audio_tokenizer").iterdir():
        if f.name != "model.safetensors":
            shutil.copy2(f, out / "audio_tokenizer" / f.name)
    at = mx.load(str(src / "audio_tokenizer/model.safetensors"))
    enc = {k: v for k, v in at.items() if k.startswith("encoder.")}
    mx.save_safetensors(str(out / "audio_tokenizer/model.safetensors"), enc, metadata={"note": "encoder only (decoder = speech output, not shipped)"})
    rewrite_aligned_safetensors(out / "audio_tokenizer/model.safetensors")
    # ---- DFlash drafter
    dd = out / "dflash"; dd.mkdir()
    for f in (src / "dflash").iterdir():
        if f.name not in ("dflash_draft_model.safetensors", "model.safetensors.index.json"):
            shutil.copy2(f, dd / f.name)
    import torch                                                   # mask_embedding.pt -> safetensors (runtimes have no torch)
    me = torch.load(str(src / "dflash/mask_embedding.pt"), map_location="cpu", weights_only=True)
    assert not me.get("per_position"), "per-position mask embeddings are not supported"
    mx.save_safetensors(str(dd / "mask_embedding.safetensors"),
                        {"embedding": mx.array(me["embedding"].float().numpy()).astype(mx.bfloat16),
                         "mask_token_id": mx.array([int(me["mask_token_id"])], dtype=mx.int32)})
    rewrite_aligned_safetensors(dd / "mask_embedding.safetensors")
    dw = mx.load(str(src / "dflash/dflash_draft_model.safetensors"))
    dq, dquant = {}, {}
    for k, v in dw.items():
        if a.dflash_mode == "affine8" and v.ndim == 2 and k.endswith(".weight") and v.shape[1] % 64 == 0:
            q, s, b = q8(v); base = k[: -len(".weight")]
            dq[base + ".weight"], dq[base + ".scales"], dq[base + ".biases"] = q, s, b; dquant[base] = A8
        else:
            dq[k] = v
    mx.save_safetensors(str(dd / "dflash_draft_model.safetensors"), dq, metadata={"format": "mlx"})
    rewrite_aligned_safetensors(dd / "dflash_draft_model.safetensors")
    dcfg = json.loads((src / "dflash/config.json").read_text())
    if dquant:
        dcfg["quantization"] = {**A8, **dquant}
    (dd / "config.json").write_text(json.dumps(dcfg, indent=2))
    (dd / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": (dd / "dflash_draft_model.safetensors").stat().st_size},
                                                                 "weight_map": {k: "dflash_draft_model.safetensors" for k in sorted(dq)}}, indent=1))
    dbytes = sum(p.stat().st_size for p in dd.rglob("*") if p.is_file())
    abytes = sum(p.stat().st_size for p in (out / "audio_tokenizer").rglob("*") if p.is_file())
    # ---- metadata
    cfg = json.loads((src / "config.json").read_text())
    gen = json.loads((src / "generation_config.json").read_text())
    eos = list(gen["eos_token_id"])
    cfg.pop("quantization_config", None); cfg["eos_token_id"] = eos
    cfg["num_nextn_predict_layers"] = 0                     # MTP dropped: config 0 + jang_config drop_mtp=true (server MTP contract)
    cb = json.loads(Path(a.codebooks_from).read_text())["jangtq"]
    cfg["quantization"] = quant
    cfg["jangt"] = {"version": 1, "code": "v2_halfbits", "state_bits": 12, "rotation": "hadamard128-signs", "outlier_columns": outliers}
    cfg["jangtq"] = {**JANGTQ, "codebooks": cb["codebooks"]}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "generation_config.json").write_text(json.dumps({"bos_token_id": gen.get("bos_token_id"), "eos_token_id": eos,
                                                            "do_sample": True, "temperature": 1.0, "top_p": 0.95}, indent=2))
    for f in COPY_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    tc = out / "tokenizer_config.json"
    if tc.exists():                                         # one authoritative template in both loader conventions
        c = json.loads(tc.read_text()); c["chat_template"] = (out / "chat_template.jinja").read_text()
        tc.write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n")
    hist = {}
    for k, v in quant.items():
        if isinstance(v, dict) and ".mlp.switch_mlp." in k:
            f = f"{k.rsplit('.', 1)[1].split('_')[0]}:{v['mode']}:{v.get('kbits', v.get('bits'))}"; hist[f] = hist.get(f, 0) + 1
    src_params = 0
    for f in sorted(set(wm.values())):
        with open(src / f, "rb") as fh:
            hdr = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if k.endswith((".weight_scale", ".weight_scale_inv")):
                continue
            nel = int(np.prod(meta["shape"]))
            src_params += nel * 2 if meta["dtype"] == "U8" and ".experts." in k else nel     # MXFP4: 2 weights per byte
    bpw = total * 8 / src_params
    # Runtime keys as in the published JANGHT bundles (runtime notes): format "jangtq2", no branded
    # weight_format; the product name lives in format_name / model_name only.
    jc = {"format": "jangtq2", "format_version": 2, "format_name": "JANGHT (mixed trellis + Hadamard experts)",
          # published convention (N0.5 JANGHT2.7): the name carries bpw to one decimal; the build dir name is kept as
          # former_internal_name, so renaming the directory afterwards never rewrites a file
          "model_name": a.model_name + (f"{round(bpw, 1):.1f}" if a.model_name.endswith("JANGHT") else ""),
          "former_internal_name": out.name,
          "bpw": {"whole_model": round(bpw, 3), "rule": f"model-* shard bytes x 8 / source parameter count ({src_params/1e9:.2f}B, all source "
                  "tensors incl. media + the dropped MTP, as GLM-5.3 / N0.5), drafter + audio tokenizer excluded; name = one decimal, nearest"},
          "drop_mtp": True,
          "calibration": calibration,
          "expert_units": {f"{k.split('.')[2]}:{k.rsplit('.', 1)[1].split('_')[0]}": f"{'jangt' if v['mode'] == 'jangt' else 'jangh'}:{v.get('kbits', v.get('bits'))}"
                           for k, v in quant.items() if isinstance(v, dict) and ".mlp.switch_mlp." in k},
          "jangt": cfg["jangt"], "jangtq": cfg["jangtq"],
          "source": {"repo": "XiaomiMiMo/MiMo-V2.6-Flash-MOPD", "revision": "b12f5573350bb1704513fcf119fca48e498b0423",
                     "precision": "routed experts MXFP4 (QAT, official), attention/dense FP8 e4m3 block-128 (qkv per TP rank), rest BF16"},
          "plan": {"plan_key": a.plan_key, "weights_gib": total / 2 ** 30, "dflash_gib": dbytes / 2 ** 30, "audio_tokenizer_gib": abytes / 2 ** 30,
                   "total_gib": (total + dbytes + abytes) / 2 ** 30, "routed_formats_histogram": hist, "units": counts,
                   "nonexpert": "affine8 g64 bf16 scales/biases (routers + e_score bias fp32)",
                   "media": "vision tower BF16, audio encoder + speech embeddings BF16, audio tokenizer encoder verbatim",
                   "bpw_definition": "model shard bytes x 8 / source parameter count (MTP + media included in the count, drafter and audio tokenizer excluded)"},
          "drafter": {"type": "dflash", "path": "dflash/", "source": "XiaomiMiMo/MiMo-V2.6-Flash-MOPD dflash/", "license": "MIT",
                      "weights": "2-D weights affine 8-bit g64" if a.dflash_mode == "affine8" else "unmodified BF16",
                      "target_layer_ids": dcfg.get("dflash_config", {}).get("target_layer_ids"), "block_size": dcfg.get("block_size")},
          "has_vision": True, "has_video": True, "has_audio": True,
          "capabilities": {"family": "mimo_v2", "reasoning_parser": "think_xml", "tool_parser": "xml_function", "think_in_template": False,
                           "supports_tools": True, "supports_thinking": True, "modality": "omni",
                           "modalities": {"text": True, "vision": True, "audio": True, "video": True}, "cache_type": "kv",
                           "attention": "hybrid full + SWA(128) with sink bias on SWA"},
          "chat": {"sampling_defaults": {"temperature": 1.0, "top_p": 0.95, "do_sample": True}, "eos_token_ids": eos,
                   "thinking": {"supported": True, "template_flag": "enable_thinking", "default": True}}}
    (out / "jang_config.json").write_text(json.dumps(jc, indent=1))
    # ---- fail-closed layout checks: EVERY tensor file aligned (sidecars too); root = model-* shards + ONE index
    for f in sorted(out.rglob("*.safetensors")):
        nn_, bad = verify_safetensors_alignment(f)
        assert nn_ > 0 and not bad, f"unaligned or empty tensor file: {f} ({bad}/{nn_})"
    root_st = sorted(p.name for p in out.glob("*.safetensors"))
    root_idx = sorted(p.name for p in out.glob("*index.json"))
    assert root_st and all(n_.startswith("model-") for n_ in root_st), root_st
    assert root_idx == ["model.safetensors.index.json"], root_idx
    assert set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"].values()) == set(root_st)
    print(f"layout OK: {len(list(out.rglob('*.safetensors')))} tensor files aligned; root {len(root_st)} shards + 1 index", flush=True)
    print(f"DONE: {n} shards {total/2**30:.3f} GiB + dflash {dbytes/2**30:.3f} + audio tokenizer {abytes/2**30:.3f} = "
          f"{(total+dbytes+abytes)/2**30:.3f} GiB; bpw {bpw:.3f} over {src_params/1e9:.2f} B source params -> {out}", flush=True)


if __name__ == "__main__":
    main()
