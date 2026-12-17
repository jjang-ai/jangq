"""K2-Horizon dense -> JANG_4M (calibrated affine) or JANGH4 (JANGH MLP) bundles.

Created by Jinho Jang (eric@jangq.ai) — 2026-10-05. Machinery from ``jang_tools.spark25.convert`` /
``jang_tools.minicpm5.grids`` (affine grids, GPTQ on E[xx^T], AWQ scale rule) and the Raptor dense-JANGH builder
(odd-cubic codebook, per-row fp16 scale, Hadamard-32, GPTQ act-order).

Both profiles share EVERYTHING outside the MLP (same AWQ attention fold, same GPTQ, same bits), so a KL / speed A/B
between them isolates the MLP format:
  attention q/k/v/o   affine 5-bit gs64 (bf16 scales), AWQ fold input_layernorm -> q,k,v; GPTQ
  embed_tokens        affine 6-bit gs64 RTN (a lookup: no input Hessian)
  lm_head (untied)    affine 6-bit gs64, AWQ fold final norm -> lm_head, GPTQ on the captured lm_head input
  MLP  JANG_4M        gate/up affine 4 gs64, down affine 5 gs64; AWQ fold post_attention_layernorm -> gate/up; GPTQ
  MLP  JANGH4         gate/up/down JANGH 4-bit (H32 rotation, GPTQ act-order in the rotated basis, 1% damping);
                      post_attention_layernorm NOT folded (rotation replaces AWQ — measured on Raptor/N0.5).
                      Stored as a ONE-EXPERT routed stack ``mlp.switch_mlp.{gate,up,down}_proj.tq2_{packed,scales}``
                      (1, N, K*4/32) / (1, N) so the released vMLX JANGH contract (routed-only) loads it unchanged;
                      ``config.mlp_layout = "switch1"`` tells the k2_horizon runtime to build the MLP that way.
Grouped RMSNorm (4 groups) and AWQ: the norm weight is applied elementwise AFTER the per-group normalisation, so
``norm.weight[j] /= s_j ; W[:, j] *= s_j`` is exactly function-preserving (verified numerically per fold).

Usage: python -m jang_tools.k2_horizon.convert SRC OUT --profile JANG_4M|JANGH4 --calib CAPTURE_DIR
"""
from __future__ import annotations

import argparse, gc, hashlib, json, shutil, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
from jang_tools.minicpm5.grids import awq_scales
from jang_tools.minicpm5.grids import gptq_codes_h, hessian_factor, make_grid, pack_self_test, scale_dtype_self_test

MAX_SHARD = 4 * 1024**3
SIDECARS = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "chat_template.jinja")

# tensor suffix -> (activation group, producing norm or None)
TENSOR_ACT = {
    "self_attn.q_proj": ("attn_in", "input_layernorm"), "self_attn.k_proj": ("attn_in", "input_layernorm"),
    "self_attn.v_proj": ("attn_in", "input_layernorm"), "self_attn.o_proj": ("o_in", None),
    "mlp.gate_proj": ("ffn_in", "post_attention_layernorm"), "mlp.up_proj": ("ffn_in", "post_attention_layernorm"),
    "mlp.down_proj": ("down_in", None),
}
A = lambda b, g=64: ("affine", b, g)
PROFILES = {
    "JANG_4M": {"self_attn.q_proj": A(5), "self_attn.k_proj": A(5), "self_attn.v_proj": A(5), "self_attn.o_proj": A(5),
                "mlp.gate_proj": A(4), "mlp.up_proj": A(4), "mlp.down_proj": A(5), "embed_tokens": A(6), "lm_head": A(6)},
}
PROFILES["JANGH4"] = {**PROFILES["JANG_4M"], "mlp.gate_proj": ("jangtq2", 4, 0), "mlp.up_proj": ("jangtq2", 4, 0), "mlp.down_proj": ("jangtq2", 4, 0)}
# Diplodocus (Osaurus SFT of K2-Horizon-7B): the fine-tune lives mostly in attention and the envelope/tag tokens in
# embed/lm_head (diplodocus/JANGH4-NOTES.md §2) -> attention, embed and lm_head affine 8; MLP JANGH 4.
PROFILES["JANGH4_A8"] = {**{k: A(8) for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "embed_tokens", "lm_head")},
                         "mlp.gate_proj": ("jangtq2", 4, 0), "mlp.up_proj": ("jangtq2", 4, 0), "mlp.down_proj": ("jangtq2", 4, 0)}
# Diplodocus mixed (Eric 2026-10-05): gate/up affine 6 (AWQ + GPTQ), down JANGH 4 as a DENSE one-expert projection
# (mlp_layout dense_jangh_down, runtime vmlx_engine.jangh.dense.TQLinear); attention / embed / lm_head affine 8.
PROFILES["MIX6H4"] = {**{k: A(8) for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "embed_tokens", "lm_head")},
                      "mlp.gate_proj": A(6), "mlp.up_proj": A(6), "mlp.down_proj": ("jangtq2", 4, 0)}
PROFILES["JANG_A8M4"] = {**{k: A(8) for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "embed_tokens", "lm_head")},
                         "mlp.gate_proj": A(4), "mlp.up_proj": A(4), "mlp.down_proj": A(4)}


def spec_for(base, profile):
    for key, spec in profile.items():
        if base == key or base.endswith("." + key):
            return spec
    return None


def verify_fold(W, norm, s, label):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, W.shape[1])).astype(np.float32)
    b = (x * norm) @ W.T; a = (x * (norm / s)) @ (W * s).T
    rel = float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))
    if not np.isfinite(rel) or rel > 1e-4:
        raise SystemExit(f"AWQ fold invariant failed for {label}: {rel:.3e}")
    if float(np.abs(s - 1).max()) < 1e-3:
        raise SystemExit(f"AWQ fold is a no-op for {label}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jang_tools.k2_horizon.convert")
    ap.add_argument("src", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--awq-alpha", type=float, default=0.25)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--affine-group-size", type=int, choices=(32, 64, 128), default=64)
    ap.add_argument("--preserve-head-basis", action="store_true",
                    help="Do not fold final norm into the shared LM head: an external DFlash drafter uses the original hidden coordinate basis.")
    ap.add_argument("--output-row-chunk", type=int, default=0,
                    help="Quantize independent output rows in bounded chunks (0 = whole matrix).")
    ap.add_argument("--affine-override", action="append", default=[],
                    help="TENSOR_BASE:BITS[:GROUP_SIZE] keeps that tensor affine instead of its profile format, "
                         "e.g. model.layers.1.mlp.down_proj:8 (the super-weight down_proj: JANGH's per-row scale + H32 "
                         "rotation cannot hold its outlier column — measured KL 0.141 from that one layer on Diplodocus)")
    ap.add_argument("--source-repo", default="IFM/K2-Horizon-7B@3b6ae394c1b863c27a306d168b25555837955192")
    ap.add_argument("--reuse-nonmlp", type=Path, default=None,
                    help="JANGH4 only: copy attention/embed/lm_head tensors + entries from a finished JANG_4M bundle "
                         "(identical by construction: same AWQ attention/head folds, same deterministic GPTQ)")
    ap.add_argument("--reuse-compatible-affine", type=Path,
                    help="Reuse unchanged affine modules from a verified same-source/calibration/AWQ bundle; rebuild changed bit/group overrides from source.")
    a = ap.parse_args(argv)
    src, out = a.src, a.out
    profile = {k: (mode, bits, a.affine_group_size if mode == "affine" else gs)
               for k, (mode, bits, gs) in PROFILES[a.profile].items()}
    if a.output_row_chunk < 0:
        ap.error("--output-row-chunk must be nonnegative")
    if a.preserve_head_basis and a.reuse_nonmlp:
        ap.error("--preserve-head-basis cannot reuse tensors from a differently folded bundle")
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["model_type"] == "k2_horizon" and not cfg.get("tie_word_embeddings") and cfg["hidden_act"] == "silu"
    assert not cfg.get("num_experts") and not cfg.get("query_key_norm")
    L = cfg["num_hidden_layers"]
    jangh = a.profile.startswith("JANGH") or a.profile == "MIX6H4"
    mixed = a.profile == "MIX6H4"                 # only down_proj is JANGH (dense); gate/up affine with the ffn AWQ fold
    affine_reuse, affine_reuse_q, affine_reuse_report, reuse_provenance = {}, {}, {}, None
    if a.reuse_compatible_affine:
        base_dir = a.reuse_compatible_affine.resolve()
        if jangh or a.reuse_nonmlp or out.resolve() == base_dir or out.resolve() == src.resolve():
            ap.error("compatible affine reuse requires an affine profile and distinct source/base/output directories")
        if out.exists() and any(out.iterdir()):
            ap.error("compatible affine reuse requires an empty output directory")
        jc_base = json.loads((base_dir / "jang_config.json").read_text())
        qs_base = jc_base["quantization_summary"]
        source_base = jc_base["source_model"]
        expected_source = {"repo": a.source_repo.split("@")[0], "revision": a.source_repo.split("@")[-1], "architecture": "k2_horizon"}
        if source_base != expected_source:
            ap.error("reuse source identity differs")
        if qs_base["calibration"] != json.loads((a.calib / "meta.json").read_text()):
            ap.error("reuse calibration identity differs")
        if qs_base["awq"]["alpha"] != a.awq_alpha or qs_base["awq"].get("shared_head_basis_preserved", False) != a.preserve_head_basis:
            ap.error("reuse AWQ/head basis differs")
        affine_reuse_q = json.loads((base_dir / "config.json").read_text())["quantization"]
        if any(v.get("mode", "affine") != "affine" for v in affine_reuse_q.values() if isinstance(v, dict)):
            ap.error("reuse base contains non-affine modules")
        report_path = base_dir / "build_report.json"
        if not report_path.exists():
            report_path = base_dir / "evaluation/build_report.json"
        affine_reuse_report = json.loads(report_path.read_text())
        ridx = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
        hashes = {}
        for filename in sorted(set(ridx.values())):
            fp = base_dir / filename
            with fp.open("rb") as stream:
                hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
            tensors = mx.load(str(fp))
            assert all(ridx[k] == filename for k in tensors), "reuse shard/index disagreement"
            affine_reuse.update(tensors)
        assert set(affine_reuse) == set(ridx), "reuse index/tensor disagreement"
        reuse_provenance = {"base": str(base_dir), "shard_sha256": hashes, "modules_reused": 0,
                            "scope": "Unchanged calibrated affine bytes; changed modules rebuilt from BF16 source"}
    pack_self_test(); scale_dtype_self_test()
    if jangh:
        sys.path.insert(0, JANGTQ2_SRC)
        from jang_tools.jangh.format import h32, h32_both, codebook, cubic_params, pack_bitstream
        from jang_tools.jangh.encode import dequant
        from jang_tools.jangh_gptq_chunked import gptq_encode, hweighted

    stats = mx.load(str(a.calib / "stats.safetensors")); hess = mx.load(str(a.calib / "hessians.safetensors"))
    W = {}
    for f in sorted(src.glob("model-*.safetensors")):
        W.update(mx.load(str(f)))
    out.mkdir(parents=True, exist_ok=True)
    for stale in list(out.glob("*.safetensors")) + list(out.glob("*.json")):
        stale.unlink()

    # AWQ scales per fold site
    folds = {}
    for l in range(L):
        folds[f"layers.{l}.attn_in"] = awq_scales(np.asarray(stats[f"layers.{l}.attn_in.absmax"]), a.awq_alpha)
        if not jangh or mixed:
            folds[f"layers.{l}.ffn_in"] = awq_scales(np.asarray(stats[f"layers.{l}.ffn_in.absmax"]), a.awq_alpha)
    if not a.preserve_head_basis:
        folds["lm_head_in"] = awq_scales(np.asarray(stats["lm_head_in.absmax"]), a.awq_alpha)
    NORM_OF = {"attn_in": "input_layernorm", "ffn_in": "post_attention_layernorm"}

    def act_key(base):
        if base == "lm_head":
            return "lm_head_in", "model.norm.weight"
        for suf, (g, norm) in TENSOR_ACT.items():
            if base.endswith(suf):
                l = base.split(".")[2]
                return f"layers.{l}.{g}", (f"model.layers.{l}.{norm}.weight" if norm else None)
        return None, None

    shard, shard_bytes, shards, wmap, quant, report = {}, 0, [], {}, {}, {}
    def flush():
        nonlocal shard, shard_bytes
        if shard:
            fn = f"model-{len(shards)+1:05d}-of-XXXXX.safetensors"
            mx.save_safetensors(str(out / fn), shard); rewrite_aligned_safetensors(out / fn)
            shards.append(fn); wmap.update({k: fn for k in shard}); shard, shard_bytes = {}, 0
    def add(k, v):
        nonlocal shard_bytes
        shard[k] = v; shard_bytes += v.nbytes
        if shard_bytes >= MAX_SHARD:
            flush()

    # norms (folded)
    moved = 0
    for name in sorted(k for k in W if "norm" in k):
        w = np.asarray(W[name].astype(mx.float32))
        if name == "model.norm.weight":
            if "lm_head_in" in folds:
                w = w / folds["lm_head_in"]; moved += 1
        else:
            l, nm = name.split(".")[2], name.split(".")[3]
            for g, n in NORM_OF.items():
                if nm == n and f"layers.{l}.{g}" in folds:
                    w = w / folds[f"layers.{l}.{g}"]; moved += 1
        norm = mx.array(w).astype(mx.bfloat16)
        if affine_reuse:
            assert bool(mx.array_equal(norm, affine_reuse[name]).item()), f"reuse folded norm differs: {name}"
        add(name, norm)
    want_moved = L * (1 if (jangh and not mixed) else 2) + int(not a.preserve_head_basis)
    assert moved == want_moved, (moved, want_moved)

    factors, t0 = {}, time.time()
    order = sorted(k for k in W if "norm" not in k)
    overrides = {}
    override_groups = {}
    for override in a.affine_override:
        parts = override.split(":")
        if len(parts) not in (2, 3):
            ap.error("affine overrides must be TENSOR_BASE:BITS[:GROUP_SIZE]")
        key, bits = parts[:2]
        overrides[key] = int(bits)
        override_groups[key] = int(parts[2]) if len(parts) == 3 else a.affine_group_size
        if overrides[key] not in (2, 3, 4, 5, 6, 8) or override_groups[key] not in (32, 64, 128):
            ap.error(f"invalid affine override: {override}")
        if f"{key}.weight" not in W:
            ap.error(f"override does not name a source weight: {key}")
    reuse = {}
    if a.reuse_nonmlp is not None:
        assert jangh, "--reuse-nonmlp is for JANGH4 builds"
        rc = json.loads((a.reuse_nonmlp / "config.json").read_text())["quantization"]
        ridx = json.loads((a.reuse_nonmlp / "model.safetensors.index.json").read_text())["weight_map"]
        for f in sorted(set(ridx.values())):
            for k, v in mx.load(str(a.reuse_nonmlp / f)).items():
                if ".mlp." not in k and "norm" not in k:
                    reuse[k] = v
        reuse_q = {k: v for k, v in rc.items() if isinstance(v, dict) and ".mlp." not in k}
        for k in list(reuse):
            if k.startswith("lm_head") or k.startswith("model.embed_tokens") or ".self_attn." in k:
                pass
        assert reuse_q, "no non-MLP quant entries to reuse"
        for k in sorted(reuse):
            add(k, reuse[k])
        quant.update(reuse_q)
        print(f"  reused {len(reuse)} non-MLP tensors / {len(reuse_q)} entries from {a.reuse_nonmlp}", flush=True)
    for i, name in enumerate(order):
        if reuse and ".mlp." not in name:
            continue
        base = name[:-len(".weight")]
        spec = spec_for(base, profile)
        if base in overrides:
            spec = ("affine", overrides[base], override_groups[base])
        assert spec is not None, f"no spec for {name}"
        mode, bits, gs = spec
        if mode == "jangtq2":
            continue                                           # MLP handled per layer below
        desired = {"group_size": gs, "bits": bits, "mode": mode}
        if affine_reuse and affine_reuse_q.get(base) == desired:
            packed, scales = affine_reuse[base + ".weight"], affine_reuse[base + ".scales"]
            assert packed.shape[0] == W[name].shape[0] and packed.shape[1] * 32 == W[name].shape[1] * bits, base
            assert scales.shape == (W[name].shape[0], W[name].shape[1] // gs), base
            assert packed.shape[1] * 32 == scales.shape[1] * gs * bits, base
            for suffix in (".weight", ".scales", ".biases"):
                add(base + suffix, affine_reuse[base + suffix])
            quant[base] = desired
            report[base] = affine_reuse_report[base]
            reuse_provenance["modules_reused"] += 1
            continue
        Wn = np.asarray(W[name].astype(mx.float32))
        ak, norm_name = act_key(base)
        s = folds.get(ak) if ak else None
        if s is not None:
            verify_fold(Wn, np.asarray(W[norm_name].astype(mx.float32)), s, base)
            Wn = Wn * s[None, :]
        H = U = None
        if ak and f"{ak}.H" in hess:
            if ak not in factors:
                factors.clear()
                H = np.asarray(hess[f"{ak}.H"], dtype=np.float32)
                if s is not None:
                    H = H / s[:, None] / s[None, :]
                factors[ak] = (H, hessian_factor(H, label=ak, verbose=False))
            H, U = factors[ak]
        chunk = a.output_row_chunk or Wn.shape[0]
        emitted, chunk_reports = {}, []
        for row_start in range(0, Wn.shape[0], chunk):
            block = Wn[row_start:row_start + chunk]
            grid = make_grid(block, mode, gs, bits)
            if H is not None:
                codes, st = gptq_codes_h(block, grid, H, label=base, verbose=False, factor=U)
            else:
                codes, st = grid.rtn_codes(block), {"used": "rtn", "reason": "lookup / no Hessian"}
            chunk_reports.append(st)
            for k, v in grid.emit(base, codes).items():
                emitted.setdefault(k, []).append(v if isinstance(v, mx.array) else mx.array(v))
            mx.eval(*[v[-1] for v in emitted.values()])
            del grid, codes
        st = chunk_reports[0] if len(chunk_reports) == 1 else {
            "used": "gptq" if any(r["used"] == "gptq" for r in chunk_reports) else "rtn",
            "output_row_chunk": chunk, "chunks": chunk_reports}
        report[base] = st
        for k, values in emitted.items():
            v = values[0] if len(values) == 1 else mx.concatenate(values, axis=0)
            mx.eval(v)
            add(k, v)
        quant[base] = {"group_size": gs, "bits": bits, "mode": mode}
        if (i + 1) % 25 == 0:
            gc.collect(); mx.clear_cache(); print(f"  [{i+1}/{len(order)}] {base} {mode}-{bits} {time.time()-t0:.0f}s", flush=True)

    if jangh:
        rot = "hadamard32"
        gains = {}
        def pack(Wm, H, b):
            Wr = h32(Wm); perm = mx.argsort(-mx.diagonal(H[0])); inv = mx.argsort(perm)
            Q, sc = gptq_encode(Wr[..., perm], H[:, perm][:, :, perm], b, damp=a.damp, U=None)
            deq = dequant(Q, sc, b)
            E = deq - Wr[..., perm]; Hp = H[:, perm][:, :, perm]
            err = float(mx.sum(hweighted(E, Hp)) / mx.sum(hweighted(Wr[..., perm], Hp)))
            gain = float(mx.sum(Wr[..., perm] * deq) / mx.sum(Wr[..., perm] * Wr[..., perm]))
            Q = mx.array(np.asarray(Q[..., inv]).astype(np.uint8))
            pk = pack_bitstream(Q, b); mx.eval(pk, sc)
            return pk, sc.astype(mx.float16), err, gain
        for l in range(L):
            p = f"model.layers.{l}.mlp"
            if mixed and f"{p}.down_proj" in overrides:
                print(f"  [down {l+1}/{L}] affine-{overrides[f'{p}.down_proj']} override (kept out of JANGH)", flush=True)
                continue
            if mixed:                                   # down_proj only, dense one-expert banks at mlp.down_proj
                Hd = h32_both(hess[f"layers.{l}.down_in.H"].astype(mx.float32)[None])
                pk, sc, e_d, g_d = pack(W[f"{p}.down_proj.weight"].astype(mx.float32)[None], Hd, 4)
                add(f"{p}.down_proj.tq2_packed", pk); add(f"{p}.down_proj.tq2_scales", sc)
                quant[f"{p}.down_proj"] = {"mode": "jangtq2", "bits": 4, "rotation": rot}
                report[f"{p}.down_proj"] = {"down_rel_err_H": e_d, "gain_down": g_d}
                del Hd; mx.clear_cache()
                print(f"  [down {l+1}/{L}] relerr {e_d:.3e} gain {g_d:.4f} {time.time()-t0:.0f}s", flush=True)
                continue
            Hg = h32_both(hess[f"layers.{l}.ffn_in.H"].astype(mx.float32)[None])
            Hd = h32_both(hess[f"layers.{l}.down_in.H"].astype(mx.float32)[None])
            Wgu = mx.stack([W[f"{p}.gate_proj.weight"].astype(mx.float32), W[f"{p}.up_proj.weight"].astype(mx.float32)])
            pk, sc, e_gu, g_gu = pack(Wgu, Hg, 4)
            for j, nm in enumerate(("gate_proj", "up_proj")):
                add(f"{p}.switch_mlp.{nm}.tq2_packed", pk[j][None]); add(f"{p}.switch_mlp.{nm}.tq2_scales", sc[j][None])
                quant[f"{p}.switch_mlp.{nm}"] = {"mode": "jangtq2", "bits": 4, "rotation": rot}
            pk, sc, e_d, g_d = pack(W[f"{p}.down_proj.weight"].astype(mx.float32)[None], Hd, 4)
            add(f"{p}.switch_mlp.down_proj.tq2_packed", pk); add(f"{p}.switch_mlp.down_proj.tq2_scales", sc)
            quant[f"{p}.switch_mlp.down_proj"] = {"mode": "jangtq2", "bits": 4, "rotation": rot}
            report[f"{p}"] = {"gate_up_rel_err_H": e_gu, "down_rel_err_H": e_d, "gain_gate_up": g_gu, "gain_down": g_d}
            del Hg, Hd; mx.clear_cache()
            print(f"  [mlp {l+1}/{L}] relerr gate/up {e_gu:.3e} down {e_d:.3e} gain {g_gu:.4f}/{g_d:.4f} {time.time()-t0:.0f}s", flush=True)
    flush()
    n = len(shards)
    for j, fn in enumerate(shards):
        (out / fn).rename(out / fn.replace("XXXXX", f"{n:05d}"))
    wmap = {k: v.replace("XXXXX", f"{n:05d}") for k, v in wmap.items()}
    total = sum((out / f).stat().st_size for f in set(wmap.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"format": "mlx", "total_size": total}, "weight_map": wmap}, indent=1))
    bad = sum(verify_safetensors_alignment(out / f)[1] for f in set(wmap.values()))
    assert bad == 0, f"{bad} misaligned tensors"

    for f in SIDECARS:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    oc = {k: v for k, v in cfg.items() if k not in ("auto_map", "_name_or_path", "id2label", "label2id")}
    q = {"group_size": a.affine_group_size, "bits": 4, "mode": "affine", **quant}
    oc["quantization"] = q; oc["quantization_config"] = q
    if jangh:
        books = {str(b): {"alpha": cubic_params(b)[0], "beta": cubic_params(b)[1], "levels": [float(x) for x in codebook(b)]} for b in (2, 3, 4)}
        oc["jangtq"] = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": rot, "codebook_family": "odd-cubic", "codebooks": books}
        oc["mlp_layout"] = "dense_jangh_down" if mixed else "switch1"
    (out / "config.json").write_text(json.dumps(oc, indent=2))
    gen = json.loads((src / "generation_config.json").read_text())
    gen.update({"do_sample": True, "temperature": 1.0, "top_p": 0.95})
    (out / "generation_config.json").write_text(json.dumps(gen, indent=2))
    tensor_bytes = sum(v for v in [total])
    src_params = sum(v.size for v in W.values())
    avg_bpw = total * 8 / src_params
    profile_name = f"JANGH{round(avg_bpw)}" if mixed else a.profile        # mixed builds are named by measured average bpw (Eric)
    jc = {
        "format": "jangtq2" if jangh else "jang", "format_version": 2, "format_name": "JANGH" if jangh else "JANG",
        "profile": profile_name, "average_bits_per_weight": round(avg_bpw, 3), "source_model": {"repo": a.source_repo.split("@")[0], "revision": a.source_repo.split("@")[-1], "architecture": "k2_horizon"},
        "architecture": {"model_type": "k2_horizon", "dense": True, "grouped_rmsnorm_groups": cfg["layernorm_num_groups"], "mlp_layout": ("dense_jangh_down" if mixed else "switch1") if jangh else "dense"},
        "quantization_summary": {
            "profile_bits": {k: {"mode": v[0], "bits": v[1], "group_size": v[2]} for k, v in profile.items()},
            "scale_dtype": "bfloat16 (affine), float16 row scale (jangtq2)",
            "awq": {"alpha": a.awq_alpha, "fold_sites": ["input_layernorm -> q,k,v"] + ([] if a.preserve_head_basis else ["model.norm -> lm_head"]) + ([] if (jangh and not mixed) else ["post_attention_layernorm -> gate,up"]), "norms_moved": moved, "shared_head_basis_preserved": a.preserve_head_basis},
            "gptq": {"tensors": sum(1 for v in report.values() if v.get("used") == "gptq" or "gate_up_rel_err_H" in v), "damp_jangh": a.damp if jangh else None, "act_order_jangh": jangh},
            "imatrix": "diag(H) inside the GPTQ objective (same capture)",
            "calibration": json.loads((a.calib / "meta.json").read_text()) if (a.calib / "meta.json").exists() else str(a.calib),
        },
        "chat": {"reasoning": "on = reasoning_effort high (<ifm|think>); off = reasoning_effort low (<ifm|think_faster>; Diplodoc closes it empty). Never medium.", "think_close_tokens": ["</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>"],
                 "tool_call_open": "<ifm|tool_calls>", "tool_call_formats": ["xml (default)", "json", "xml_typed"], "eos_token_ids": gen["eos_token_id"],
                 "sampling_defaults": {"temperature": 1.0, "top_p": 0.95}},
        "runtime": {"total_weight_bytes": total, "total_weight_gib": round(total / 2**30, 3)},
    }
    (out / "jang_config.json").write_text(json.dumps(jc, indent=2))
    if reuse_provenance:
        (out / "conversion_reuse.json").write_text(json.dumps(reuse_provenance, indent=2))
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(f"done {a.profile}: {total/2**30:.3f} GiB in {n} shards, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
