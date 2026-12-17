"""Fail-closed check of a JANG (MLX affine) Nemotron-H VL bundle with MTP — Super-VL JANG_4M (INTERNAL, 2026-10-15).
Reads only headers and small JSON; no MLX.

  python -m boltt.check_bundle_4m BUNDLE --src SOURCE --org jangq-ai|osaurusai --out-md X.md --out-json X.json

Checks (every one must hold; mismatches listed, exit 1):
  layout    root = model-* shards + ONE model.safetensors.index.json; every *.safetensors aligned, non-empty; index ==
            the union of the shard headers, no duplicates; config_omni.json present; osaurus.json per org
  coverage  EVERY source tensor has its bundle counterpart: routed experts.N.{up,down}_proj -> the stacked
            switch_mlp.fc1 / fc2; every other tensor (LLM incl. mtp.*, vision, projector LN) stored raw or as affine
            .weight/.scales/.biases; no bundle tensor without a source origin
  routed    per MoE block AND each MTP MoE sub-layer: fc1 (E, I, D) / fc2 (E, D, I) packed shapes with the config's E / I /
            latent D; bits = packed_u32_cols x 32 / (scales_cols x group_size) == the per-module quantization
  affine    every .scales tensor: measured bits == declared (per-module or top-level); biases present
  unquant   2-D LLM weights stored unquantized: only routers (mixer.gate.weight)
  mtp       num_nextn_predict_layers == 1, distinct mtp.layers.N == len(mtp_layers_block_type); jang_config.mtp present;
            vmlx_mtp_proposal_head.json source == the MEASURED lm_head (jang_tools.mtp_head_guard)
  vision    tower + projector present; vision_projector.vision_final_layernorm present iff the model has MTP
  stamps    format jang 2.0, profile; bpw recomputed from shard bytes / BF16 source params; sampling equal in
            generation_config and jang_config; eos equal everywhere; tokenizer_config chat_template == chat_template.jinja;
            time_step_limit finite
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

EXPERT = re.compile(r"^(.*\.mixer)\.experts\.(\d+)\.(up_proj|down_proj)\.weight$")


def header(f: Path) -> dict:
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle"); ap.add_argument("--src", required=True)
    ap.add_argument("--out-md", required=True); ap.add_argument("--out-json", required=True)
    ap.add_argument("--org", choices=("jangq-ai", "osaurusai"), required=True)
    ap.add_argument("--profile", default="JANG_4M")
    a = ap.parse_args()
    B, SRC = Path(a.bundle), Path(a.src)
    err, notes = [], []
    cfg = json.loads((B / "config.json").read_text()); jc = json.loads((B / "jang_config.json").read_text())
    gen = json.loads((B / "generation_config.json").read_text())
    quant = cfg["quantization"]
    D, I, E = cfg.get("moe_latent_size"), cfg.get("moe_intermediate_size"), cfg.get("n_routed_experts")
    pat = cfg.get("mtp_layers_block_type") or []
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
    # ---------------------------------------------------------------- coverage vs the source
    swm = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    side = SRC / "model-summary-idxs.safetensors"
    src_keys = set(swm) | (set(header(side)) if side.exists() else set())
    expected, stacks = set(), collections.defaultdict(set)
    for k in src_keys:
        name = k[len("language_model."):] if k.startswith("language_model.") else k
        m = EXPERT.match(name)
        if m:
            stacks[f"{m.group(1)}.switch_mlp.{'fc1' if m.group(3) == 'up_proj' else 'fc2'}"].add(int(m.group(2))); continue
        base = name[: -len(".weight")] if name.endswith(".weight") else None
        if base is not None and base + ".scales" in hdr:
            expected |= {base + ".weight", base + ".scales", base + ".biases"}
        else:
            expected.add(name)
    for m, es in stacks.items():
        if es != set(range(len(es))):
            err.append(f"source experts of {m} not contiguous")
        expected |= {m + ".weight", m + ".scales", m + ".biases"}
    miss = sorted(expected - set(hdr)); extra = sorted(set(hdr) - expected)
    if miss:
        err.append(f"{len(miss)} source tensors missing from the bundle: {miss[:6]}")
    if extra:
        err.append(f"{len(extra)} bundle tensors without a source origin: {extra[:6]}")
    # ---------------------------------------------------------------- routed experts (backbone + MTP)
    lbt = cfg.get("layers_block_type") or []
    moe_mods = [f"backbone.layers.{i}.mixer" for i, t in enumerate(lbt) if t == "moe"]
    moe_mods += [f"mtp.layers.{j}.mixer" for j, t in enumerate(pat) if t == "moe"]
    rows, routed_keys = [], set()
    for mod in moe_mods:
        row = {"module": mod}
        for fc, kin, nout in (("fc1", D, I), ("fc2", I, D)):
            m = f"{mod}.switch_mlp.{fc}"; q = quant.get(m, {})
            w, s, b = hdr.get(m + ".weight"), hdr.get(m + ".scales"), hdr.get(m + ".biases")
            if not (w and s and b):
                err.append(f"{m}: missing weight/scales/biases"); continue
            routed_keys |= {m + ".weight", m + ".scales", m + ".biases"}
            gs = q.get("group_size")
            bits = w[1][-1] * 32 / kin if kin else None
            if w[0] != "U32" or w[1][:2] != [E, nout] or s[1] != [E, nout, kin // (gs or 1)] or b[1] != s[1] \
                    or q.get("mode", "affine") != "affine" or bits != q.get("bits") or s[1][-1] * gs != kin:
                err.append(f"{m}: declared {q} vs packed {w[1]} {w[0]} scales {s[1]} (E {E} out {nout} in {kin})")
            row[fc] = {"bits": bits, "gs": gs, "gb": (w[2] + s[2] + b[2]) / 1e9}
        rows.append(row)
    if len(moe_mods) != 40 + sum(t == "moe" for t in pat):
        notes.append(f"{len(moe_mods)} routed modules")
    # ---------------------------------------------------------------- affine tensors: measure EVERY one
    def declared(base):
        q = quant.get(base)
        return q if isinstance(q, dict) else {"bits": quant.get("bits"), "group_size": quant.get("group_size")}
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
        if re.fullmatch(r"(lm_head|backbone\.embeddings|backbone\.layers\.(0|1|7)\.mixer\.(in_proj|out_proj|q_proj|o_proj|fc1_latent_proj|shared_experts\.(up|down)_proj)|mtp\.layers\.0\.(eh_proj|mixer\.q_proj))", base):
            measured_named[base] = f"{bits:g}-bit g{gs}"
    for need in ("lm_head", "backbone.embeddings", "backbone.layers.0.mixer.in_proj", "backbone.layers.1.mixer.shared_experts.up_proj"):
        if need not in measured_named:
            err.append(f"{need} not stored affine")
    # ---------------------------------------------------------------- unquantized 2-D LLM weights
    unq = collections.Counter()
    for k, (dt, shape, nb) in hdr.items():
        if k in routed_keys or k.endswith((".scales", ".biases")) or len(shape) != 2 or not k.startswith(("backbone.", "lm_head", "mtp.")):
            continue
        if dt != "U32":
            unq[f"{re.sub(r'.layers.[0-9]+.', '.layers.N.', k)} {dt}"] += 1
            if not k.endswith(".mixer.gate.weight"):
                err.append(f"unquantized 2-D LLM weight {k} {dt} {shape}")
    # ---------------------------------------------------------------- MTP
    mtp_info = {}
    if pat:
        if cfg.get("num_nextn_predict_layers") != 1:
            err.append(f"num_nextn_predict_layers {cfg.get('num_nextn_predict_layers')} with an MTP pattern {pat}")
        idx = {int(m.group(1)) for k in hdr for m in [re.match(r"^mtp\.layers\.(\d+)\.", k)] if m}
        if idx != set(range(len(pat))):
            err.append(f"mtp.layers indexes {sorted(idx)} vs pattern {pat}")
        if not jc.get("mtp"):
            err.append("jang_config.mtp missing")
        from jang_tools.mtp_head_guard import measure_lm_head, proposal_head_verdict
        hb, hg, hm, ht = measure_lm_head(B)
        stamp_f = B / "vmlx_mtp_proposal_head.json"
        if not stamp_f.exists():
            err.append("vmlx_mtp_proposal_head.json missing (an mtp block is declared)")
        else:
            st = json.loads(stamp_f.read_text())
            if st.get("source") != {"bits": hb, "group_size": hg, "mode": hm, "tied": ht}:
                err.append(f"proposal-head stamp source {st.get('source')} != measured lm_head {(hb, hg, hm, ht)}")
            v = proposal_head_verdict(hb, hg, hm, ht)
            if st.get("eligible") != v.get("eligible"):
                err.append(f"proposal-head stamp eligible {st.get('eligible')} != verdict {v.get('eligible')}")
        mtp_info = {"sub_layers": sorted(idx), "lm_head": f"{hb}-bit g{hg} {hm} tied={ht}",
                    "tensors": sum(1 for k in hdr if k.startswith("mtp."))}
    elif any(k.startswith("mtp.") for k in hdr):
        err.append("mtp.* tensors without an MTP config")
    # ---------------------------------------------------------------- vision
    vis = collections.Counter(("quantized" if k.endswith(".scales") else "tensor") for k in hdr if k.startswith(("vision_model.", "mlp1.")))
    if not vis:
        err.append("vision tower / projector missing")
    has_ln = all(k in hdr for k in ("vision_projector.vision_final_layernorm.weight", "vision_projector.vision_final_layernorm.bias"))
    if bool(pat) != has_ln:
        err.append(f"vision final LayerNorm present={has_ln} but MTP={bool(pat)} (the HF code ties them)")
    # ---------------------------------------------------------------- stamps
    if jc.get("format") != "jang" or jc.get("format_version") != "2.0":
        err.append(f"format {jc.get('format')} v{jc.get('format_version')}")
    if jc.get("quantization", {}).get("profile") != a.profile:
        err.append(f"profile {jc.get('quantization', {}).get('profile')} != {a.profile}")
    if any(not (isinstance(x, (int, float)) and math.isfinite(x)) for x in cfg.get("time_step_limit", [0])):
        err.append(f"time_step_limit not finite numbers: {cfg.get('time_step_limit')}")
    shard_bytes = sum((B / f).stat().st_size for f in root_st)
    src_params = 0
    for f in sorted(set(swm.values()) | ({side.name} if side.exists() else set())):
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
    expert_gb = sum(r[fc]["gb"] for r in rows for fc in ("fc1", "fc2") if fc in r)
    hist = collections.Counter(f"{fc}:{r[fc]['bits']:g}b g{r[fc]['gs']}" for r in rows for fc in ("fc1", "fc2") if fc in r)
    out = {"bundle": B.name, "total_gb": total, "shard_gb": shard_bytes / 1e9, "bpw": bpw, "src_params": src_params,
           "expert_gb": expert_gb, "routed_hist": dict(hist), "affine": dict(affine), "measured_named": measured_named,
           "unquantized_llm_2d": dict(unq), "vision": dict(vis), "vision_final_ln": has_ln, "mtp": mtp_info,
           "errors": err, "notes": notes}
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    md = [f"# {B.name}: bundle check (measured from the shards)", "",
          f"**{'PASS (0 mismatches)' if not err else 'FAIL: ' + str(len(err)) + ' mismatches'}** — total {total:.3f} GB "
          f"(shards {shard_bytes / 1e9:.3f} GB = {shard_bytes / 2**30:.3f} GiB); bpw {bpw:.3f} over {src_params / 1e9:.3f} B source params.", ""]
    md += [f"- note: {n}" for n in notes]
    md += ["", f"Routed experts ({len(rows)} modules incl. MTP): {expert_gb:.2f} GB; " + ", ".join(f"{k} ×{v}" for k, v in sorted(hist.items())),
           "", "Measured affine: " + ", ".join(f"{k} ×{v}" for k, v in sorted(affine.items())),
           "", "Named: " + ", ".join(f"`{k}` {v}" for k, v in sorted(measured_named.items())),
           f"", f"Unquantized 2-D LLM weights: {dict(unq)}; vision {dict(vis)}, final LN {has_ln}; MTP {mtp_info}"]
    if err:
        md += ["", "## Mismatches", ""] + [f"- {e}" for e in err]
    Path(a.out_md).write_text("\n".join(md) + "\n")
    print(f"{B.name}: total {total:.3f} GB bpw {bpw:.3f}; routed {dict(hist)}; notes {notes}")
    print(f"BUNDLE CHECK {'PASS' if not err else 'FAIL'}: {len(err)} mismatches", *err[:20], sep="\n  ")
    raise SystemExit(1 if err else 0)


if __name__ == "__main__":
    main()
