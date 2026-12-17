"""Kolibri-1 -> JANGH4 / JANG_4M / MLX4 bundles from a layer-streamed capture (jang_tools.kolibri1 runtime).

Created by Jinho Jang (eric@jangq.ai) — 2026-10-05.
Inputs: bf16 source, HESS_DIR/L{L:02d}.safetensors + head.safetensors and STATS from
runtime notes

Profiles (router `mlp.gate` and its fp32 `expert_bias` are never quantized; all norms bf16):
  JANGH4   routed experts JANGH 4-bit (odd-cubic codebook, fp16 row scale, Hadamard-32 input rotation, GPTQ act-order
           in the rotated basis on the per-expert router-w^2-weighted Hessian shrunk toward the layer pool:
           H_e' = (1-m) H_e + m H_pool, m = max(m_min, tau/(n_e+tau)), tau = d_in, m_min 0.5 gate/up / 0 down — the
           Naive-N0.5 recipe); attention + shared expert + embed + lm_head affine 8 gs64 (bf16 scales); AWQ on the
           attention input only (rotation replaces it on the expert input).
  JANG_4M  routed experts affine 4 gs64 bf16 scales, GPTQ on the same Hessians with MLX's own per-group grid;
           AWQ fold post_attention_layernorm -> {router, shared gate/up, every expert gate/up} and input_layernorm ->
           q/k/v; final norm -> lm_head; non-experts affine 8.
  MLX4     stock MLX affine 4-bit gs64 RTN on every Linear incl. attention/embed/lm_head (what `mlx_lm.convert -q`
           produces; uncalibrated control), router kept bf16.
On disk: model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases | tq2_packed,tq2_scales},
model.layers.L.mlp.gate.{weight,expert_bias}, model.layers.L.mlp.shared_experts.*; ONE index; aligned shards.
"""
from __future__ import annotations

import argparse, json, shutil, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
from jang_tools.minicpm5.grids import awq_scales

from jang_tools.jangh.format import h32, h32_both, codebook, cubic_params, pack_bitstream  # noqa: E402
from jang_tools.jangh.encode import dequant  # noqa: E402
from jang_tools.jangh_gptq_chunked import gptq_encode, hweighted, _hinv_upper  # noqa: E402

MAX_SHARD = 4 * 1024**3
SIDECARS = ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE")


# ------------------------------------------------------------------------------------------- affine helpers
def affine_rtn(W, bits, gs):
    """MLX's own quantizer: (packed uint32, scales bf16, biases bf16)."""
    w, s, b = mx.quantize(W.astype(mx.bfloat16), group_size=gs, bits=bits)
    return w, s, b


def pack_affine_lsb(q, bits):
    """MLX affine packing for ANY width (2/3/4/5/6/8): continuous LSB-first bitstream per row. Verified bit-identical to
    mx.quantize's packed output at every width (2026-10-05). jangtq2.format.pack_bitstream asserts bits != 5."""
    *lead, K = q.shape
    g = q.astype(mx.uint32).reshape(*lead, K // 32, 32); words = []
    for w in range(bits):
        acc = mx.zeros(g.shape[:-1], dtype=mx.uint32)
        for j in range(32):
            st = j * bits; en = st + bits
            if en <= w * 32 or st >= (w + 1) * 32:
                continue
            off = st - w * 32; v = g[..., j]
            acc = acc | (v << off) if off >= 0 else acc | (v >> (-off))
        words.append(acc)
    return mx.stack(words, -1).reshape(*lead, K * bits // 32)


def affine_gptq(W, H, bits, gs, damp=0.01, block=128, row_chunk=1024):
    """Row-chunked wrapper: GPTQ rows are independent given chol(H^-1), so W is processed row_chunk rows at a time
    (identical codes / grid; each Metal command buffer stays far below the GPU watchdog). U is factored once."""
    B, N, Kd = W.shape
    U = _hinv_upper(H, damp); mx.eval(U)
    outs = [_affine_gptq_rows(W[:, r0:r0 + row_chunk], U, bits, gs, block) for r0 in range(0, N, row_chunk)]
    return (mx.concatenate([o[0] for o in outs], axis=1), mx.concatenate([o[1] for o in outs], axis=1),
            mx.concatenate([o[2] for o in outs], axis=1))


def _affine_gptq_rows(W, U, bits, gs, block=128):
    """Batched GPTQ on MLX's per-group affine grid. W (B,N,K) f32, H (B,K,K) f32 -> (packed, scales, biases) whose
    mx.dequantize is exactly the GPTQ solution. The grid (bf16 scale/bias per group) is MLX's own RTN grid of the
    ORIGINAL weights (static groups), codes chosen column by column with error feedback through chol(H^-1)."""
    B, N, Kd = W.shape
    _, s, b = mx.quantize(W.astype(mx.bfloat16), group_size=gs, bits=bits)       # (B,N,K/gs) bf16
    sf, bf = s.astype(mx.float32), b.astype(mx.float32)
    qmax = (1 << bits) - 1
    Q = mx.zeros((B, N, Kd), dtype=mx.uint8)
    Wc = W.astype(mx.float32)
    for b0 in range(0, Kd, block):
        b1 = min(b0 + block, Kd)
        Wb = Wc[..., b0:b1]; Ub = U[:, b0:b1, b0:b1]; errs, qs = [], []
        for j in range(b1 - b0):
            g = (b0 + j) // gs
            w = Wb[..., j]
            q = mx.clip(mx.round((w - bf[..., g]) / sf[..., g]), 0, qmax)
            e = (w - (q * sf[..., g] + bf[..., g])) / Ub[:, j, j][:, None]
            Wb = Wb - e[..., None] * Ub[:, j, :][:, None, :] * (mx.arange(b1 - b0) > j)[None, None, :]
            errs.append(e); qs.append(q.astype(mx.uint8))
            if (j + 1) % 32 == 0:
                mx.eval(Wb, *errs[-32:], *qs[-32:])
        Q[..., b0:b1] = mx.stack(qs, axis=-1)
        if b1 < Kd:
            Wc = mx.concatenate([Wc[..., :b1], Wc[..., b1:] - mx.matmul(mx.stack(errs, -1), U[:, b0:b1, b1:])], axis=-1)
        mx.eval(Q, Wc)
    packed = pack_affine_lsb(Q, bits)                                              # MLX affine packing == LSB-first
    mx.eval(packed)
    return packed, s, b


def pack_self_test():
    """Layout check independent of rounding: mx.dequantize(pack_bitstream(q), s, b) must equal q*s+b for random codes."""
    for bits in (4, 8):
        q = mx.random.randint(0, 1 << bits, (2, 64, 256)).astype(mx.uint8)
        _, s, b = mx.quantize(mx.random.normal((2, 64, 256)), group_size=64, bits=bits)
        got = mx.dequantize(pack_bitstream(q, bits), s, b, group_size=64, bits=bits).astype(mx.float32)
        want = q.astype(mx.float32) * mx.repeat(s.astype(mx.float32), 64, -1) + mx.repeat(b.astype(mx.float32), 64, -1)
        err = float(mx.abs(got - want).max() / mx.abs(want).max())
        assert err < 1e-2, f"pack layout mismatch at {bits} bits: {err}"
    print("[self-test] MLX affine packing == LSB-first bitstream (4, 8 bits)")


def shrink(He, Hpool, n, tau, m_min):
    m = np.maximum(m_min, tau / (n + tau)).astype(np.float32)
    m = mx.array(m)[:, None, None]
    return (1 - m) * He + m * Hpool[None]


def jangh_pack(W, H, bits=4, damp=0.01):
    """W (B,N,K) f32, H (B,K,K) in the ORIGINAL basis -> packed (B,N,K*b/32) u32, scales (B,N) f16, relerr, gain."""
    Wr = h32(W); Hr = h32_both(H)
    perm = mx.argsort(-mx.diagonal(Hr, axis1=-2, axis2=-1), axis=-1)               # act-order per expert
    inv = mx.argsort(perm, axis=-1)
    Wp = mx.take_along_axis(Wr, perm[:, None, :], axis=-1)
    Hp = mx.take_along_axis(mx.take_along_axis(Hr, perm[:, :, None], axis=1), perm[:, None, :], axis=2)
    mx.eval(Wp, Hp)
    Q, sc = gptq_encode(Wp, Hp, bits, damp=damp)
    mx.eval(Q, sc)
    deq = dequant(Q, sc, bits)
    E = deq - Wp
    num = mx.sum(hweighted(E, Hp), axis=-1)                                  # row-chunked: one fused 0.4 TFLOP graph
    den = mx.sum(hweighted(Wp, Hp), axis=-1)                                 # hit the GPU watchdog
    err = num / mx.maximum(den, 1e-20)
    gain = mx.sum(Wp * deq, axis=(-1, -2)) / mx.sum(Wp * Wp, axis=(-1, -2))
    Q = mx.take_along_axis(Q, inv[:, None, :], axis=-1)
    Q = mx.array(np.asarray(Q).astype(np.uint8))
    pk = pack_bitstream(Q, bits); mx.eval(pk, sc, err, gain)
    return pk, sc.astype(mx.float16), np.array(err), np.array(gain)


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="jang_tools.kolibri1.convert")
    ap.add_argument("src", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--profile", choices=("JANGH4", "JANG_4M", "MLX4", "MLX8"), required=True)
    ap.add_argument("--hess-dir", type=Path); ap.add_argument("--stats", type=Path)
    ap.add_argument("--awq-alpha", type=float, default=0.25); ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--chunk", type=int, default=8, help="experts per batched GPTQ call")
    ap.add_argument("--layers", type=int, default=0, help="debug: convert only the first N layers")
    a = ap.parse_args(argv)
    src, out, prof = a.src, a.out, a.profile
    cfg = json.loads((src / "config.json").read_text()); assert cfg["model_type"] == "kolibri1"
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    L, E = cfg["num_hidden_layers"], cfg["num_experts"]
    nL = a.layers or L
    calib = prof not in ("MLX4", "MLX8")
    pack_self_test()
    stats = mx.load(str(a.stats)) if calib else {}
    out.mkdir(parents=True, exist_ok=True)
    for stale in list(out.glob("*.safetensors")) + list(out.glob("*.json")):
        stale.unlink()

    shard, sbytes, shards, wmap, quant, report = {}, 0, [], {}, {}, {}
    def flush():
        nonlocal shard, sbytes
        if shard:
            fn = f"model-{len(shards)+1:05d}-of-XXXXX.safetensors"
            mx.save_safetensors(str(out / fn), shard); rewrite_aligned_safetensors(out / fn)
            shards.append(fn); wmap.update({k: fn for k in shard}); shard, sbytes = {}, 0
    def add(k, v):
        nonlocal sbytes
        mx.eval(v); shard[k] = v; sbytes += v.nbytes
        if sbytes >= MAX_SHARD:
            flush()
    def emit_affine(base, W, bits, gs, H=None):
        if H is not None and bits < 8:
            pk, s, b = affine_gptq(W[None].astype(mx.float32), H[None], bits, gs, a.damp); pk, s, b = pk[0], s[0], b[0]
        else:
            pk, s, b = affine_rtn(W, bits, gs)
        add(f"{base}.weight", pk); add(f"{base}.scales", s); add(f"{base}.biases", b)
        quant[base] = {"group_size": gs, "bits": bits, "mode": "affine"}

    def load(names):
        by = {}
        for k in names:
            by.setdefault(idx[k], []).append(k)
        r = {}
        for f, ks in by.items():
            d = mx.load(str(src / f)); r.update({k: d[k] for k in ks}); del d
        return r

    t0 = time.time()
    nb = 4 if prof == "MLX4" else 8
    for l in range(nL):
        p = f"model.layers.{l}."
        raw = load([k for k in idx if k.startswith(p)])
        f32 = lambda k: raw[p + k].astype(mx.float32)
        Hl = mx.load(str(a.hess_dir / f"L{l:02d}.safetensors")) if calib else {}
        s_att = awq_scales(np.asarray(stats[f"layers.{l}.attn_in.absmax"]), a.awq_alpha) if calib else None
        s_ffn = awq_scales(np.asarray(stats[f"layers.{l}.ffn_in.absmax"]), a.awq_alpha) if prof == "JANG_4M" else None
        # norms
        for nm in ("input_layernorm", "post_attn_norm", "post_attention_layernorm", "post_ffn_norm", "self_attn.q_norm", "self_attn.k_norm"):
            w = f32(nm + ".weight")
            if nm == "input_layernorm" and s_att is not None:
                w = w / mx.array(s_att)
            if nm == "post_attention_layernorm" and s_ffn is not None:
                w = w / mx.array(s_ffn)
            add(p + nm + ".weight", w.astype(mx.bfloat16))
        # attention
        for nm in ("q_proj", "k_proj", "v_proj"):
            W = f32(f"self_attn.{nm}.weight")
            if s_att is not None:
                W = W * mx.array(s_att)[None]
            emit_affine(p + f"self_attn.{nm}", W, nb, 64)
        emit_affine(p + "self_attn.o_proj", f32("self_attn.o_proj.weight"), nb, 64)
        # router (never quantized) + bias
        G = f32("mlp.gate.weight")
        if s_ffn is not None:
            G = G * mx.array(s_ffn)[None]
        add(p + "mlp.gate.weight", G.astype(mx.bfloat16) if s_ffn is None else G)   # folded router kept fp32 (exact)
        add(p + "mlp.gate.expert_bias", raw[p + "moe.router.expert_bias"].astype(mx.float32))
        # shared expert
        for nm in ("gate_proj", "up_proj"):
            W = f32(f"mlp.shared_experts.{nm}.weight")
            if s_ffn is not None:
                W = W * mx.array(s_ffn)[None]
            emit_affine(p + f"mlp.shared_experts.{nm}", W, nb, 64)
        emit_affine(p + "mlp.shared_experts.down_proj", f32("mlp.shared_experts.down_proj.weight"), nb, 64)
        # routed experts
        lrep = {}
        if prof in ("MLX4", "MLX8"):
            for nm in ("gate_proj", "up_proj", "down_proj"):
                W = mx.stack([raw[f"{p}mlp.experts.{e}.{nm}.weight"] for e in range(E)])
                emit_affine(p + f"mlp.switch_mlp.{nm}", W, nb, 64)
        else:
            cnt = np.asarray(Hl["ffn_cnt"]); wsum = np.asarray(Hl["down_wsum"])
            Hpool_f = Hl["shared_ffn_H"].astype(mx.float32)
            dn = [Hl[f"down_H.{e}"] for e in range(E)]
            wn = wsum / max(wsum.sum(), 1e-12)
            Hpool_d = sum(dn[e] * float(wn[e]) for e in range(E))
            outs = {nm: [] for nm in ("gate_proj", "up_proj", "down_proj")}
            errs = {"gate_up": [], "down": []}; gains = {"gate_up": [], "down": []}
            for c0 in range(0, E, a.chunk):
                es = list(range(c0, min(E, c0 + a.chunk)))
                Hf = shrink(mx.stack([Hl[f"ffn_H.{e}"] for e in es]), Hpool_f, cnt[es], 2560.0, 0.5)
                Hd = shrink(mx.stack([dn[e] for e in es]), Hpool_d, cnt[es], 512.0, 0.0)
                Wg = mx.stack([raw[f"{p}mlp.experts.{e}.gate_proj.weight"] for e in es]).astype(mx.float32)
                Wu = mx.stack([raw[f"{p}mlp.experts.{e}.up_proj.weight"] for e in es]).astype(mx.float32)
                Wd = mx.stack([raw[f"{p}mlp.experts.{e}.down_proj.weight"] for e in es]).astype(mx.float32)
                if prof == "JANGH4":
                    pk, sc, er, gn = jangh_pack(mx.concatenate([Wg, Wu]), mx.concatenate([Hf, Hf]))
                    n = len(es)
                    outs["gate_proj"].append((pk[:n], sc[:n])); outs["up_proj"].append((pk[n:], sc[n:]))
                    errs["gate_up"] += er.tolist(); gains["gate_up"] += gn.tolist()
                    pk, sc, er, gn = jangh_pack(Wd, Hd)
                    outs["down_proj"].append((pk, sc)); errs["down"] += er.tolist(); gains["down"] += gn.tolist()
                else:  # JANG_4M: AWQ-folded gate/up, Hessian moves with the fold
                    sf = mx.array(s_ffn)
                    Hf2 = Hf / sf[None, :, None] / sf[None, None, :]
                    for nm, Wx in (("gate_proj", Wg * sf[None, None, :]), ("up_proj", Wu * sf[None, None, :])):
                        outs[nm].append(affine_gptq(Wx, Hf2, 4, 64, a.damp))
                    outs["down_proj"].append(affine_gptq(Wd, Hd, 4, 64, a.damp))
                mx.clear_cache()
            for nm, parts in outs.items():
                base = p + f"mlp.switch_mlp.{nm}"
                if prof == "JANGH4":
                    add(base + ".tq2_packed", mx.concatenate([x[0] for x in parts])); add(base + ".tq2_scales", mx.concatenate([x[1] for x in parts]))
                    quant[base] = {"mode": "jangtq2", "bits": 4, "rotation": "hadamard32"}
                else:
                    add(base + ".weight", mx.concatenate([x[0] for x in parts])); add(base + ".scales", mx.concatenate([x[1] for x in parts]))
                    add(base + ".biases", mx.concatenate([x[2] for x in parts])); quant[base] = {"group_size": 64, "bits": 4, "mode": "affine"}
            if prof == "JANGH4":
                lrep = {k: {"median": float(np.median(v)), "max": float(np.max(v)), "argmax": int(np.argmax(v))} for k, v in errs.items()}
                lrep["gain"] = {k: float(np.median(v)) for k, v in gains.items()}
            lrep["experts_without_tokens"] = int((cnt == 0).sum()); lrep["min_tokens"] = int(cnt.min())
        report[l] = lrep
        del raw, Hl; mx.clear_cache()
        print(f"[L{l+1}/{nL}] {prof} {time.time()-t0:.0f}s {lrep}", flush=True)
    # embeddings / head
    head = load(["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"])
    s_head = awq_scales(np.asarray(stats["lm_head_in.absmax"]), a.awq_alpha) if calib else None
    nw = head["model.norm.weight"].astype(mx.float32)
    lw = head["lm_head.weight"].astype(mx.float32)
    if s_head is not None:
        nw = nw / mx.array(s_head); lw = lw * mx.array(s_head)[None]
    add("model.norm.weight", nw.astype(mx.bfloat16))
    emit_affine("model.embed_tokens", head["model.embed_tokens.weight"], nb, 64)
    Hh = None
    if calib and nb < 8:
        Hh = mx.load(str(a.hess_dir / "head.safetensors"))["lm_head_H"] / mx.array(s_head)[:, None] / mx.array(s_head)[None]
    emit_affine("lm_head", lw, nb, 64, Hh)
    flush()
    n = len(shards)
    for fn in shards:
        (out / fn).rename(out / fn.replace("XXXXX", f"{n:05d}"))
    wmap = {k: v.replace("XXXXX", f"{n:05d}") for k, v in wmap.items()}
    total = sum((out / f).stat().st_size for f in set(wmap.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"format": "mlx", "total_size": total}, "weight_map": wmap}, indent=1))
    bad = sum(verify_safetensors_alignment(out / f)[1] for f in set(wmap.values())); assert bad == 0, bad
    for f in SIDECARS:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    tc = json.loads((src / "tokenizer_config.json").read_text())
    (out / "chat_template.jinja").write_text(tc["chat_template"])
    oc = dict(cfg); q = {"group_size": 64, "bits": 4, "mode": "affine", **quant}
    if a.layers:
        oc["num_hidden_layers"] = nL; oc["layer_types"] = cfg["layer_types"][:nL]
    oc["quantization"] = q; oc["quantization_config"] = q
    if prof == "JANGH4":
        books = {str(b): {"alpha": cubic_params(b)[0], "beta": cubic_params(b)[1], "levels": [float(x) for x in codebook(b)]} for b in (2, 3, 4)}
        oc["jangtq"] = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic", "codebooks": books}
    (out / "config.json").write_text(json.dumps(oc, indent=2))
    jc = {"format": {"JANGH4": "jangtq2", "JANG_4M": "jang", "MLX4": "mlx", "MLX8": "mlx"}[prof], "format_version": 2, "profile": prof,
          "source_model": {"repo": "Aleph-Alpha/Kolibri-1-BF16", "revision": "7a8f290e7858825c3cf5e4c447ba68345de9f1d3", "architecture": "kolibri1"},
          "quantization_summary": {"routed_experts": {"JANGH4": "jangtq2 4-bit odd-cubic, fp16 row scale, hadamard32, GPTQ act-order, shrinkage to layer pool",
                                                       "JANG_4M": "affine 4-bit gs64 bf16, AWQ + GPTQ (MLX grid)", "MLX4": "affine 4-bit gs64 RTN", "MLX8": "affine 8-bit gs64 RTN (floor reference)"}[prof],
                                   "non_experts": f"affine {nb}-bit gs64 bf16" + (" (AWQ attn fold, GPTQ<8b)" if calib else " RTN"),
                                   "router": "bf16 weight (fp32 when AWQ-folded) + fp32 expert_bias, never quantized; fp32 routing",
                                   "awq_alpha": a.awq_alpha if calib else None, "calibration": "kolibri1-k2horizon7b-2026-10-04 corpus (1.42M tokens)" if calib else None},
          "chat": {"reasoning": "on/off (enable_thinking or reasoning_effort='none'); efforts only change a system sentence",
                   "think_close": "</think>", "tool_call": "hermes <tool_call>{json}</tool_call>", "eos_token_ids": [127906, 127901],
                   "sampling_defaults": {"temperature": 1.0, "top_p": 0.97, "top_k": 128},
                   "tokenizer_note": "digits split one at a time by design; transformers' fix_mistral_regex warning is a false positive — do NOT apply it"},
          "runtime": {"total_weight_bytes": total, "total_weight_gib": round(total / 2**30, 3),
                      "cache": "RotatingKVCache(513) on 40 sliding layers + KVCache on 10 NoPE full layers"}}
    (out / "jang_config.json").write_text(json.dumps(jc, indent=2))
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(f"done {prof}: {total/2**30:.3f} GiB, {n} shards, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
