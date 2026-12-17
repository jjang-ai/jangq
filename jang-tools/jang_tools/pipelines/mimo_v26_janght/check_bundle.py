"""Fail-closed bundle check for the MiMo-V2.6-Flash-MOPD JANGHT bundle (INTERNAL, 2026-10-14). Port of glmt/layer_map.py
plus the 02-TODO §B checks. Reads only headers and small JSON; no MLX.

  python -m mimot.check_bundle BUNDLE --src SOURCE --alloc work/alloc.json:94.4:free --out-md X.md --out-json X.json

Checks (every one must hold; mismatches are listed and the exit code is 1):
  layout     root = model-* shards + ONE model.safetensors.index.json; every *.safetensors aligned and non-empty; index
             weight_map == the union of the shard headers (no orphans either way); no mtp.* tensors; no osaurus.json
  routed     per projection: measured format/bits from packed bytes == config quantization == jang_config expert_units
             == the allocation plan; JANGT outlier columns == jang_config.jangt.outlier_columns
  affine     EVERY tensor with .scales: bits = packed_u32_cols x 32 / (scales_cols x group_size) == the declared
             per-module or top-level quantization (so lm_head / embed / qkv / o_proj / dense MLP are measured, not assumed)
  bf16       2-D text weights stored unquantized are listed; only routers (fp32) may be unquantized in the text model
  dflash     dflash/ quantization block == bytes; mask embedding = [hidden] + mask_token_id; index == file
  stamps     format jangtq2 / format_version 2 / no weight_format / drop_mtp + num_nextn_predict_layers 0; bpw.whole_model
             recomputed from shard bytes / source params; directory suffix -JANGHT<bpw one decimal> when renamed;
             sampling equal in generation_config and jang_config; eos equal in config / generation_config / jang_config;
             tokenizer_config chat_template == chat_template.jinja
"""
from __future__ import annotations

import argparse
import collections
import json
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
    ap.add_argument("--target-gib", type=float, default=94.0)
    a = ap.parse_args()
    B, SRC = Path(a.bundle), Path(a.src)
    err, notes = [], []
    cfg = json.loads((B / "config.json").read_text()); jc = json.loads((B / "jang_config.json").read_text())
    gen = json.loads((B / "generation_config.json").read_text())
    quant = cfg["quantization"]
    H, I, E, NL = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["n_routed_experts"], cfg["num_hidden_layers"]

    # ---------------------------------------------------------------- layout
    root_st = sorted(p.name for p in B.glob("*.safetensors")); root_idx = sorted(p.name for p in B.glob("*index.json"))
    if not root_st or not all(n.startswith("model-") for n in root_st):
        err.append(f"root tensor files not all model-*: {root_st}")
    if root_idx != ["model.safetensors.index.json"]:
        err.append(f"root index files {root_idx}")
    if (B / "osaurus.json").exists():
        err.append("osaurus.json present (JANGQ-AI target)")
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
    mtp = [k for k in hdr if k.startswith(("mtp.", "model.mtp")) or ".mtp." in k]
    if mtp:
        err.append(f"{len(mtp)} MTP tensors shipped (drop_mtp)")

    # ---------------------------------------------------------------- routed experts
    units = jc.get("expert_units") or {}
    if not units:
        err.append("jang_config.expert_units missing")
    alloc = None
    if a.alloc:
        path, key = a.alloc.split(":", 1)
        alloc = json.loads(Path(path).read_text())[key]["formats"]
    KIN = {"gate": H, "up": H, "down": I}; OUT = {"gate": I, "up": I, "down": H}
    rows, routed_keys = [], set()
    ocj = jc.get("jangt", {}).get("outlier_columns", {})
    for L in range(NL):
        row = {"layer": L}
        for p in ("gate", "up", "down"):
            m = f"model.layers.{L}.mlp.switch_mlp.{p}_proj"
            ks = [k for k in hdr if k.startswith(m + ".")]
            if not ks:
                continue
            routed_keys |= set(ks); nbytes = sum(hdr[k][2] for k in ks); weights = E * OUT[p] * KIN[p]; q = quant.get(m, {})
            if m + ".jt_packed" in hdr:
                meas = hdr[m + ".jt_packed"][2] * 8 / weights; K = q.get("kbits")
                if q.get("mode") != "jangt" or K is None or not (K <= meas < K + 0.1):
                    err.append(f"{m}: contract {q} vs measured {meas:.3f} bpw (jangt)")
                ocs = hdr[m + ".jt_ocol"][1][-1] if m + ".jt_ocol" in hdr else None
                if ocj.get(m) not in (0, ocs):
                    err.append(f"{m}: jang_config outlier_columns {ocj.get(m)} vs jt_ocol width {ocs}")
                cell = {"fmt": "jangt", "bits": K, "packed_bpw": round(meas, 3), "outlier_cols": ocj.get(m)}
            elif m + ".tq2_packed" in hdr:
                meas = hdr[m + ".tq2_packed"][2] * 8 / weights; bits = q.get("bits")
                if q.get("mode") != "jangtq2" or bits is None or abs(meas - bits) > 1e-6:
                    err.append(f"{m}: contract {q} vs measured {meas:.4f} bpw (jangh)")
                cell = {"fmt": "jangh", "bits": bits, "packed_bpw": round(meas, 4), "outlier_cols": None}
            else:
                err.append(f"{m}: unknown routed storage {ks}"); continue
            cell["gib"] = nbytes / 2 ** 30; row[p] = cell
            if units.get(f"{L}:{p}") != f"{cell['fmt']}:{cell['bits']}":
                err.append(f"L{L} {p}: expert_units {units.get(f'{L}:{p}')} vs shards {cell['fmt']}:{cell['bits']}")
            if alloc is not None:
                want = alloc.get(f"{L}:{'down' if p == 'down' else 'gate_up'}")
                got = ("jt" if cell["fmt"] == "jangt" else "jh") + str(cell["bits"])
                if want != got:
                    err.append(f"L{L} {p}: alloc {want} vs shards {got}")
        if len(row) > 1:
            rows.append(row)
    moe = [i for i, f in enumerate(cfg["moe_layer_freq"]) if f]
    if [r["layer"] for r in rows] != moe or any(len(r) != 4 for r in rows):
        err.append(f"routed layers {[r['layer'] for r in rows]} != moe_layer_freq layers")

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
        affine[f"{bits:g}b g{gs}"] += 1
        if re.fullmatch(r"(lm_head|model\.embed_tokens|model\.layers\.(0|1|5)\.self_attn\.(qkv_proj|q_proj|o_proj)|model\.layers\.0\.mlp\.(gate|up|down)_proj)", base):
            measured_named[base] = f"{bits:g}-bit g{gs}"
    for need in ("lm_head", "model.embed_tokens"):
        if need not in measured_named:
            err.append(f"{need} not stored affine (expected 8-bit g64)")

    # ---------------------------------------------------------------- unquantized 2-D text weights
    bf16_text = collections.Counter()
    for k, (dt, shape, nb) in hdr.items():
        if k in routed_keys or k.endswith((".scales", ".biases")) or len(shape) != 2 or k.startswith(("visual.", "audio_encoder.", "speech_embeddings.")):
            continue
        if dt != "U32":
            r = re.sub(r"\.layers\.\d+\.", ".layers.N.", k)
            bf16_text[f"{r} {dt}"] += 1
            if not k.endswith(".mlp.gate.weight"):
                err.append(f"unquantized 2-D text weight {k} {dt} {shape}")

    # ---------------------------------------------------------------- dflash
    dd = B / "dflash"; dinfo = {}
    if not dd.is_dir():
        err.append("dflash/ missing")
    else:
        dcfg = json.loads((dd / "config.json").read_text()); dq = dcfg.get("quantization", {})
        dh = header(dd / "dflash_draft_model.safetensors")
        didx = json.loads((dd / "model.safetensors.index.json").read_text())["weight_map"]
        if set(didx) != set(dh):
            err.append("dflash index != dflash_draft_model.safetensors")
        nq = 0
        for k in dh:
            if k.endswith(".scales"):
                base = k[: -len(".scales")]; d = dq.get(base, dq); gs = d.get("group_size")
                bits = dh[base + ".weight"]["shape"][-1] * 32 / (dh[k]["shape"][-1] * gs)
                if bits != d.get("bits"):
                    err.append(f"dflash {base}: declared {d.get('bits')} vs measured {bits}")
                nq += 1
        unq = [k for k, v in dh.items() if len(v["shape"]) == 2 and v["dtype"] != "U32" and not k.endswith((".scales", ".biases"))]
        me = header(dd / "mask_embedding.safetensors")
        if me.get("embedding", {}).get("shape") != [H] or "mask_token_id" not in me:
            err.append(f"dflash mask embedding header {me}")
        if dcfg.get("dflash_config", {}).get("target_layer_ids") != jc.get("drafter", {}).get("target_layer_ids"):
            err.append("dflash target_layer_ids differ between dflash/config.json and jang_config.drafter")
        dinfo = {"quantized_linears": nq, "unquantized_2d": unq, "gib": sum(p.stat().st_size for p in dd.rglob("*") if p.is_file()) / 2 ** 30}

    # ---------------------------------------------------------------- stamps
    if jc.get("format") != "jangtq2" or jc.get("format_version") != 2:
        err.append(f"format {jc.get('format')} v{jc.get('format_version')}")
    if "weight_format" in jc:
        err.append(f"branded weight_format present: {jc['weight_format']}")
    if jc.get("drop_mtp") is not True or cfg.get("num_nextn_predict_layers") != 0:
        err.append(f"MTP stamps: drop_mtp {jc.get('drop_mtp')} num_nextn_predict_layers {cfg.get('num_nextn_predict_layers')}")
    if "jangt" not in cfg or "jangtq" not in cfg:
        err.append("config.json lacks jangt / jangtq blocks")
    shard_bytes = sum((B / f).stat().st_size for f in root_st)
    swm = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]; src_params = 0
    for f in sorted(set(swm.values())):
        for k, meta in header(SRC / f).items():
            if k.endswith((".weight_scale", ".weight_scale_inv")):
                continue
            nel = 1
            for s in meta["shape"]:
                nel *= s
            src_params += nel * 2 if meta["dtype"] == "U8" and ".experts." in k else nel
    bpw = shard_bytes * 8 / src_params
    if abs(jc.get("bpw", {}).get("whole_model", -1) - round(bpw, 3)) > 0.0015:
        err.append(f"bpw.whole_model {jc.get('bpw')} vs recomputed {bpw:.3f}")
    name = f"JANGHT{round(bpw, 1):.1f}"
    m = re.search(r"-JANGHT(\d+\.\d)$", B.name)
    if m and m.group(1) != f"{round(bpw, 1):.1f}":
        err.append(f"directory suffix -JANGHT{m.group(1)} vs measured {name}")
    elif not m:
        notes.append(f"not renamed yet: directory should be {jc.get('model_name')}")
    if not str(jc.get("model_name", "")).endswith("-" + name):
        err.append(f"jang_config.model_name {jc.get('model_name')} does not end with -{name}")
    if m and B.name != jc.get("model_name"):
        err.append(f"directory {B.name} != jang_config.model_name {jc.get('model_name')}")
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

    total = sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 2 ** 30
    if abs(total - a.target_gib) > 0.4:
        notes.append(f"total {total:.3f} GiB is {total - a.target_gib:+.3f} from the {a.target_gib} target")
    hist = collections.Counter(f"{p}:{c['fmt']}:{c['bits']}" for r in rows for p in ("gate", "up", "down") if (c := r.get(p)))
    expert_gib = sum(c["gib"] for r in rows for p in ("gate", "up", "down") if (c := r.get(p)))
    lt = ["full" if t == 0 else f"SWA-{cfg.get('sliding_window')}" for t in cfg["hybrid_layer_pattern"]]
    out = {"bundle": B.name, "total_gib": total, "shard_gib": shard_bytes / 2 ** 30, "bpw": bpw, "name_suffix": name,
           "src_params": src_params, "expert_gib": expert_gib, "hist": dict(hist), "affine": dict(affine),
           "measured_named": measured_named, "unquantized_text_2d": dict(bf16_text), "dflash": dinfo, "rows": rows,
           "errors": err, "notes": notes}
    Path(a.out_json).write_text(json.dumps(out, indent=1))

    md = [f"# {B.name}: bundle check (measured from the shards)", "",
          f"**{'PASS (0 mismatches)' if not err else 'FAIL: ' + str(len(err)) + ' mismatches'}** — total {total:.3f} GiB "
          f"(shards {shard_bytes / 2**30:.3f}, dflash {dinfo.get('gib', 0):.3f}); bpw {bpw:.3f} over {src_params / 1e9:.2f} B "
          f"source params → `-{name}`.", ""]
    md += [f"- note: {n}" for n in notes]
    md += ["", f"Measured affine: {dict(affine)}; named: " + ", ".join(f"`{k}` {v}" for k, v in sorted(measured_named.items())),
           f"Unquantized 2-D text weights: {dict(bf16_text)}", f"DFlash: {dinfo}", "",
           f"Routed expert bytes {expert_gib:.2f} GiB. Histogram: " + ", ".join(f"{k} ×{v}" for k, v in sorted(hist.items())), "",
           "| layer | type | gate | up | down | outlier g/u/d | GiB |", "|---|---|---|---|---|---|---|"]
    tag = lambda c: f"{'JANGT' if c['fmt'] == 'jangt' else 'JANGH'}{c['bits']}"
    for r in rows:
        oc = "/".join(str(r[p]["outlier_cols"]) if r[p]["fmt"] == "jangt" else "–" for p in ("gate", "up", "down"))
        md.append(f"| {r['layer']} | {lt[r['layer']]} | {tag(r['gate'])} | {tag(r['up'])} | {tag(r['down'])} | {oc} | "
                  f"{sum(r[p]['gib'] for p in ('gate', 'up', 'down')):.3f} |")
    if err:
        md += ["", "## Mismatches", ""] + [f"- {e}" for e in err]
    Path(a.out_md).write_text("\n".join(md) + "\n")
    print(f"{B.name}: total {total:.3f} GiB bpw {bpw:.3f} -> -{name}; hist {dict(hist)}; affine {dict(affine)}; notes {notes}")
    print(f"BUNDLE CHECK {'PASS' if not err else 'FAIL'}: {len(err)} mismatches", *err[:20], sep="\n  ")
    raise SystemExit(1 if err else 0)


if __name__ == "__main__":
    main()
