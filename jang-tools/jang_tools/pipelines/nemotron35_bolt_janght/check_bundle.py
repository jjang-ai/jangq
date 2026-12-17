"""Fail-closed bundle check for the Nemotron-3.5-Bolt JANG bundle (INTERNAL, 2026-10-15). Port of mimot.check_bundle.
Reads only headers and small JSON; no MLX.

  python -m boltt.check_bundle BUNDLE --src SOURCE --alloc work/alloc.json:22.45:jangh_only --out-md X.md --out-json X.json

Checks (every one must hold; mismatches are listed and the exit code is 1):
  layout     root = model-* shards + ONE model.safetensors.index.json; every *.safetensors aligned and non-empty; index
             weight_map == the union of the shard headers; no osaurus.json; config_omni.json present
  routed     per MoE block: fc1 / fc2 present with that block's OWN E / I (config block_configs) in the packed shapes;
             measured format/bits from packed bytes == config quantization == jang_config expert_units == the plan
  affine     EVERY tensor with .scales: bits = packed_u32_cols x 32 / (scales_cols x group_size) == the declared
             per-module or top-level quantization; lm_head / embeddings / mamba in+out / shared / attention measured
  unquant    2-D LLM weights stored unquantized: only the routers (mixer.gate.weight) may be
  stamps     format jangtq2 v2, no weight_format, num_nextn_predict_layers 0; bpw.whole_model recomputed from shard
             bytes / BF16 source params; directory == jang_config.model_name once renamed; sampling equal in
             generation_config and jang_config; eos equal in config / generation_config / jang_config; tokenizer_config
             chat_template == chat_template.jinja; time_step_limit finite (JSON has no inf)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import struct
from pathlib import Path

from jang_tools.format.aligned_safetensors import verify_safetensors_alignment


def header(f: Path) -> dict:
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle"); ap.add_argument("--src", required=True); ap.add_argument("--alloc")
    ap.add_argument("--out-md", required=True); ap.add_argument("--out-json", required=True)
    ap.add_argument("--target-gb", type=float, default=24.1)
    ap.add_argument("--org", choices=("jangq-ai", "osaurusai"), default="jangq-ai",
                    help="JANGQ-AI: osaurus.json forbidden; OsaurusAI: osaurus.json required (2 string keys)")
    a = ap.parse_args()
    B, SRC = Path(a.bundle), Path(a.src)
    err, notes = [], []
    cfg = json.loads((B / "config.json").read_text()); jc = json.loads((B / "jang_config.json").read_text())
    gen = json.loads((B / "generation_config.json").read_text())
    quant = cfg["quantization"]; bc = cfg.get("block_configs") or []; D = cfg.get("moe_latent_size")
    if not bc or D is None:
        err.append("config.json lacks block_configs / moe_latent_size")
    # ---------------------------------------------------------------- layout
    root_st = sorted(p.name for p in B.glob("*.safetensors")); root_idx = sorted(p.name for p in B.glob("*index.json"))
    if not root_st or not all(n.startswith("model-") for n in root_st):
        err.append(f"root tensor files not all model-*: {root_st}")
    if root_idx != ["model.safetensors.index.json"]:
        err.append(f"root index files {root_idx}")
    if a.org == "jangq-ai" and (B / "osaurus.json").exists():
        err.append("osaurus.json present (JANGQ-AI target)")
    if a.org == "osaurusai":
        try:
            oj = json.loads((B / "osaurus.json").read_text())
            if set(oj) != {"required_osaurus_version", "model_version"} or not all(isinstance(v, str) for v in oj.values()):
                err.append(f"osaurus.json must hold exactly two strings: {oj}")
        except (OSError, ValueError) as e:
            err.append(f"osaurus.json missing / unreadable (OsaurusAI target): {e}")
    if not (B / "config_omni.json").exists():
        err.append("config_omni.json missing")
    for f in sorted(B.rglob("*.safetensors")):
        n, bad = verify_safetensors_alignment(f)
        if n == 0 or bad:
            err.append(f"unaligned/empty: {f.relative_to(B)} ({bad}/{n})")
    wm = json.loads((B / "model.safetensors.index.json").read_text())["weight_map"]
    hdr, where = {}, {}
    for f in root_st:
        for k, v in header(B / f).items():
            if k in hdr:
                err.append(f"duplicate tensor {k} in {f} and {where[k]}")
            hdr[k] = (v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0]); where[k] = f
    if set(wm) != set(hdr):
        err.append(f"index vs shards: {len(set(wm) - set(hdr))} only in index, {len(set(hdr) - set(wm))} only in shards")
    err += [f"index maps {k} to {wm[k]}, tensor is in {where[k]}" for k in wm if k in where and wm[k] != where[k]][:5]
    if any(k.startswith("language_model.") for k in hdr):
        err.append("tensors still carry the language_model. prefix")
    # ---------------------------------------------------------------- routed experts
    units = jc.get("expert_units") or {}
    alloc = None
    if a.alloc:
        path, key = a.alloc.split(":", 1)
        alloc = json.loads(Path(path).read_text())[key]["formats"]
    rows, routed_keys = [], set()
    moe = [i for i, b in enumerate(bc) if b.get("block_type") == "moe"]
    for L in moe:
        E, I = bc[L]["n_routed_experts"], bc[L]["moe_intermediate_size"]
        row = {"layer": L, "E": E, "I": I}
        for fc, kin, nout, grp in (("fc1", D, I, "gate_up"), ("fc2", I, D, "down")):
            m = f"backbone.layers.{L}.mixer.switch_mlp.{fc}"
            ks = [k for k in hdr if k.startswith(m + ".")]
            if not ks:
                err.append(f"{m}: missing"); continue
            routed_keys |= set(ks); nbytes = sum(hdr[k][2] for k in ks); weights = E * nout * kin; q = quant.get(m, {})
            if m + ".tq2_packed" in hdr:
                shp = hdr[m + ".tq2_packed"][1]
                meas = hdr[m + ".tq2_packed"][2] * 8 / weights; bits = q.get("bits")
                if q.get("mode") != "jangtq2" or bits is None or abs(meas - bits) > 1e-6 or shp[:2] != [E, nout] \
                        or hdr[m + ".tq2_scales"][1] != [E, nout]:
                    err.append(f"{m}: contract {q} vs measured {meas:.4f} bpw shape {shp} (block E {E} out {nout})")
                cell = {"fmt": "jangh", "bits": bits, "packed_bpw": round(meas, 4)}
            elif m + ".jt_packed" in hdr:
                meas = hdr[m + ".jt_packed"][2] * 8 / weights; K = q.get("kbits")
                if q.get("mode") != "jangt" or K is None or not (K <= meas < K + 0.2) or hdr[m + ".jt_scale"][1] != [E, nout]:
                    err.append(f"{m}: contract {q} vs measured {meas:.3f} bpw (jangt)")
                cell = {"fmt": "jangt", "bits": K, "packed_bpw": round(meas, 3)}
            else:
                err.append(f"{m}: unknown routed storage {ks}"); continue
            cell["gb"] = nbytes / 1e9; row[fc] = cell
            if units.get(f"{L}:{fc}") != f"{cell['fmt']}:{cell['bits']}":
                err.append(f"L{L} {fc}: expert_units {units.get(f'{L}:{fc}')} vs shards {cell['fmt']}:{cell['bits']}")
            if alloc is not None:
                want = alloc.get(f"{L}:{grp}"); got = ("jt" if cell["fmt"] == "jangt" else "jh") + str(cell["bits"])
                if want != got:
                    err.append(f"L{L} {fc}: alloc {want} vs shards {got}")
        rows.append(row)
    # ---------------------------------------------------------------- affine tensors: measure EVERY one
    def declared(base):
        q = quant.get(base)
        return q if isinstance(q, dict) and q.get("mode", "affine") == "affine" else {"bits": quant.get("bits"), "group_size": quant.get("group_size")}
    affine = collections.Counter(); measured_named = {}
    for k in hdr:
        if not k.endswith(".scales") or k in routed_keys:
            continue
        base = k[: -len(".scales")]; w = hdr.get(base + ".weight")
        if w is None or w[0] != "U32":
            err.append(f"{base}: scales without a U32 weight"); continue
        d = declared(base); gs = d.get("group_size")
        bits = w[1][-1] * 32 / (hdr[k][1][-1] * gs) if gs else None
        if bits != d.get("bits"):
            err.append(f"{base}: declared {d} vs measured {bits} bits")
        if base + ".biases" not in hdr:
            err.append(f"{base}: affine without biases")
        kind = re.sub(r"\.layers\.\d+\.", ".layers.N.", base)
        affine[f"{kind} {bits:g}b"] += 1
        if re.fullmatch(r"(lm_head|backbone\.embeddings|backbone\.layers\.(0|1|7)\.mixer\.(in_proj|out_proj|q_proj|o_proj|fc1_latent_proj|shared_experts\.(up|down)_proj))", base):
            measured_named[base] = f"{bits:g}-bit g{gs}"
    for need in ("lm_head", "backbone.embeddings", "backbone.layers.0.mixer.in_proj", "backbone.layers.1.mixer.shared_experts.up_proj"):
        if need not in measured_named:
            err.append(f"{need} not stored affine")
    # ---------------------------------------------------------------- unquantized 2-D LLM weights
    unq = collections.Counter()
    for k, (dt, shape, nb) in hdr.items():
        if k in routed_keys or k.endswith((".scales", ".biases")) or len(shape) != 2 or not k.startswith(("backbone.", "lm_head")):
            continue
        if dt != "U32":
            unq[f"{re.sub(r'.layers.[0-9]+.', '.layers.N.', k)} {dt}"] += 1
            if not k.endswith(".mixer.gate.weight"):
                err.append(f"unquantized 2-D LLM weight {k} {dt} {shape}")
    vis = collections.Counter(("quantized" if k.endswith(".scales") else "tensor") for k in hdr if k.startswith(("vision_model.", "mlp1.")))
    if not vis:
        err.append("vision tower / projector missing")
    # ---------------------------------------------------------------- LiLiCorr drafter (optional subfolder)
    dinfo = {}
    dd = B / "lilicorr"
    if dd.is_dir():
        dcfg = json.loads((dd / "config.json").read_text()); dq = dcfg.get("quantization", {})
        dh = header(dd / "lilicorr_draft_model.safetensors")
        didx = json.loads((dd / "model.safetensors.index.json").read_text())["weight_map"]
        if set(didx) != set(dh):
            err.append("lilicorr index != lilicorr_draft_model.safetensors")
        n_nv = 0
        for base, q in dq.items():
            if not isinstance(q, dict):
                continue
            w, sc, g = dh.get(base + ".weight"), dh.get(base + ".scales"), dh.get(base + ".weight_scale_2")
            if q.get("mode") != "nvfp4" or not w or not sc or not g or w["dtype"] != "U32" or sc["dtype"] != "U8" \
                    or w["shape"][-1] * 8 != sc["shape"][-1] * 16:
                err.append(f"lilicorr {base}: declared {q} vs tensors {w and w['shape']} {sc and sc['shape']} {g and g['shape']}")
            n_nv += 1
        dr = jc.get("drafter") or {}
        if dr.get("path") != "lilicorr/" or dr.get("target_layer_ids") != (dcfg.get("dflash_config") or {}).get("target_layer_ids"):
            err.append(f"jang_config.drafter {dr} does not describe lilicorr/")
        dinfo = {"nvfp4_modules": n_nv, "tensors": len(dh), "gb": sum(p.stat().st_size for p in dd.rglob("*") if p.is_file()) / 1e9}
    # ---------------------------------------------------------------- stamps
    if jc.get("format") != "jangtq2" or jc.get("format_version") != 2:
        err.append(f"format {jc.get('format')} v{jc.get('format_version')}")
    if "weight_format" in jc:
        err.append(f"branded weight_format present: {jc['weight_format']}")
    if cfg.get("num_nextn_predict_layers") != 0:
        err.append(f"num_nextn_predict_layers {cfg.get('num_nextn_predict_layers')}")
    if "jangtq" not in cfg:
        err.append("config.json lacks the jangtq block")
    if any(not (isinstance(x, (int, float)) and math.isfinite(x)) for x in cfg.get("time_step_limit", [0])):
        err.append(f"time_step_limit not finite numbers: {cfg.get('time_step_limit')}")
    shard_bytes = sum((B / f).stat().st_size for f in root_st)
    swm = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]; src_params = 0
    files = sorted(set(swm.values())) + (["model-summary-idxs.safetensors"] if (SRC / "model-summary-idxs.safetensors").exists() else [])
    for f in files:
        for k, meta in header(SRC / f).items():
            src_params += math.prod(meta["shape"])
    bpw = shard_bytes * 8 / src_params
    if abs(jc.get("bpw", {}).get("whole_model", -1) - round(bpw, 3)) > 0.0015:
        err.append(f"bpw.whole_model {jc.get('bpw')} vs recomputed {bpw:.3f}")
    if B.name != jc.get("model_name"):
        notes.append(f"directory {B.name} != jang_config.model_name {jc.get('model_name')} (rename before upload)")
    sd = jc.get("chat", {}).get("sampling_defaults", {})
    for k in ("temperature", "top_p"):
        if gen.get(k) != sd.get(k):
            err.append(f"sampling {k}: generation_config {gen.get(k)} vs jang_config {sd.get(k)}")
    eos = [cfg.get("eos_token_id"), gen.get("eos_token_id"), jc.get("chat", {}).get("eos_token_ids")]
    if not (eos[0] == eos[1] == eos[2]):
        err.append(f"eos differ config/generation/jang_config: {eos}")
    tcfg = json.loads((B / "tokenizer_config.json").read_text())
    if tcfg.get("chat_template") != (B / "chat_template.jinja").read_text():
        err.append("tokenizer_config chat_template != chat_template.jinja")
    total = sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e9
    if abs(total - a.target_gb) > 0.5:
        notes.append(f"total {total:.3f} GB is {total - a.target_gb:+.3f} from the {a.target_gb} GB target")
    hist = collections.Counter(f"{fc}:{c['fmt']}:{c['bits']}" for r in rows for fc in ("fc1", "fc2") if (c := r.get(fc)))
    expert_gb = sum(c["gb"] for r in rows for fc in ("fc1", "fc2") if (c := r.get(fc)))
    out = {"bundle": B.name, "total_gb": total, "shard_gb": shard_bytes / 1e9, "bpw": bpw, "src_params": src_params,
           "expert_gb": expert_gb, "hist": dict(hist), "affine": dict(affine), "measured_named": measured_named,
           "unquantized_llm_2d": dict(unq), "vision": dict(vis), "lilicorr": dinfo, "rows": rows, "errors": err, "notes": notes}
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    md = [f"# {B.name}: bundle check (measured from the shards)", "",
          f"**{'PASS (0 mismatches)' if not err else 'FAIL: ' + str(len(err)) + ' mismatches'}** — total {total:.3f} GB "
          f"(shards {shard_bytes / 1e9:.3f} GB = {shard_bytes / 2**30:.3f} GiB); bpw {bpw:.3f} over {src_params / 1e9:.3f} B source params.", ""]
    md += [f"- note: {n}" for n in notes]
    md += ["", "Measured affine: " + ", ".join(f"{k} ×{v}" for k, v in sorted(affine.items())),
           "", "Named: " + ", ".join(f"`{k}` {v}" for k, v in sorted(measured_named.items())),
           f"Unquantized 2-D LLM weights: {dict(unq)}; vision {dict(vis)}; LiLiCorr drafter {dinfo or 'not shipped'}", "",
           f"Routed expert bytes {expert_gb:.2f} GB. Histogram: " + ", ".join(f"{k} ×{v}" for k, v in sorted(hist.items())), "",
           "| block | E | I | fc1 | fc2 | GB |", "|---|---|---|---|---|---|"]
    tag = lambda c: f"{'JANGT' if c['fmt'] == 'jangt' else 'JANGH'}{c['bits']}"
    for r in rows:
        if "fc1" in r and "fc2" in r:
            md.append(f"| {r['layer']} | {r['E']} | {r['I']} | {tag(r['fc1'])} | {tag(r['fc2'])} | {r['fc1']['gb'] + r['fc2']['gb']:.3f} |")
    if err:
        md += ["", "## Mismatches", ""] + [f"- {e}" for e in err]
    Path(a.out_md).write_text("\n".join(md) + "\n")
    print(f"{B.name}: total {total:.3f} GB bpw {bpw:.3f}; hist {dict(hist)}; notes {notes}")
    print(f"BUNDLE CHECK {'PASS' if not err else 'FAIL'}: {len(err)} mismatches", *err[:20], sep="\n  ")
    raise SystemExit(1 if err else 0)


if __name__ == "__main__":
    main()
