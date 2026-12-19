"""LFM2.5-24B-A2B builder: routed experts JANGH (MoE jangtq2) or affine GPTQ, everything else affine-8 GPTQ.
INTERNAL, 2026-10-13. Adapted from the MiniCPM-V-4.7 build_moe.py (verified pieces: affine GPTQ on MLX's grid + LSB
packer, batched per-expert JANGH encode, CPU-stream encoders for MLX 0.32.3).
Model namespace = mlx_lm lfm2_moe after sanitize (live keys):
  model.layers.L.feed_forward.switch_mlp.{gate,up,down}_proj.weight  (E, N, K)   routed experts (layers >= 2)
  model.layers.L.feed_forward.{gate,up,down}_proj                     dense SwiGLU (layers 0, 1): affine-8 GPTQ (mlp_in / mlp_down_in)
  model.layers.L.self_attn.{q,k,v,out}_proj                           affine-8 GPTQ (attn_in / o_in)
  model.layers.L.conv.{in,out}_proj                                   affine-8 GPTQ (conv_in / conv_out_in)
  model.layers.L.feed_forward.gate (router) + expert_bias (f32)       SOURCE precision
  model.layers.L.conv.conv.weight (depthwise k=3), all norms           SOURCE precision
  model.embed_tokens (tied lm_head)                                    affine-8 g64 RTN (dual use: lookup + head)
Experts: per-expert H_e shrunk toward the layer-pooled H: H' = (1-m) H_e + m H_pool, m = max(m_min, tau/(n_e+tau)),
tau = K, m_min gate/up 0.5, down 0 (N0.5's measured best).
  --experts affine:<gu>[:<down>]   affine GPTQ per expert, g64
  --experts jangh:<plan.json>      per-layer bits {L: {"gate_up": b, "down": b}} (gate and up share bits)
  --measure-jangh 2,3 --curves X   H-weighted error curves per (layer, unit, bits) for plan_lfm.py, no bundle
Usage: build_lfm.py SRC HESS_DIR OUT --experts ... | --measure-jangh 2,3 --curves X.json"""
import pathlib
import argparse, glob, json, os, re, sys, time
import gc; gc.disable()   # CPython cyclic GC segfaulted mid-build on the MiniCPM 35B (3x); MLX arrays need no cycle GC
os.environ.setdefault("MLX_ENABLE_TF32", "0")
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/minicpm47/lib")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, mlx.core as mx, mlx.nn as nn
if os.environ.get("MLX_CPU_ONLY") == "1":
    mx.set_default_device(mx.cpu)
from jangtq2.format import h32, h32_both, codebook, cubic_params, pack_bitstream
from jangtq2.encode import dequant
from jangh_gptq_chunked import gptq_encode, hweighted

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("hess_dir"); ap.add_argument("out", nargs="?")
ap.add_argument("--experts", default=""); ap.add_argument("--measure-jangh", default=""); ap.add_argument("--curves")
ap.add_argument("--gs", type=int, default=64); ap.add_argument("--damp", type=float, default=0.01)
ap.add_argument("--chunk", type=int, default=16); ap.add_argument("--layers", default="")
ap.add_argument("--expert-range", default=""); ap.add_argument("--experts-only", action="store_true")
ap.add_argument("--hess-prefix", default="hess_L")
a = ap.parse_args()
SRC = Path(a.src)
mx.set_cache_limit(8 << 30)


def pack_affine_lsb(q, bits):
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


def hinv_upper_b(H, damp):
    with mx.stream(mx.cpu):
        H = H.astype(mx.float32)
        d = mx.diagonal(H, axis1=-2, axis2=-1); dead = d <= 0
        H = H + mx.eye(H.shape[-1])[None] * mx.where(dead, 1.0, 0.0)[..., None]
        H = H + damp * mx.mean(mx.diagonal(H, axis1=-2, axis2=-1), -1)[:, None, None] * mx.eye(H.shape[-1])[None]
        L = mx.linalg.cholesky(H); Li = mx.linalg.inv(L); Hinv = mx.swapaxes(Li, -1, -2) @ Li
        U = mx.swapaxes(mx.linalg.cholesky(Hinv), -1, -2); mx.eval(U, dead)
    return U, dead


def gptq_affine_b(W, H, bits, gs, damp, block=128):
    with mx.stream(mx.cpu):
        return _gptq_affine_b(W, H, bits, gs, damp, block)


def _gptq_affine_b(W, H, bits, gs, damp, block=128):
    U, dead = hinv_upper_b(H, damp)
    U = mx.array(np.asarray(U)); dead = mx.array(np.asarray(dead))
    W = mx.where(dead[:, None, :], 0.0, W.astype(mx.float32))
    qmax = (1 << bits) - 1
    _, s, b = mx.quantize(W.astype(mx.bfloat16), group_size=gs, bits=bits)
    sf, bf = s.astype(mx.float32), b.astype(mx.float32)
    B, N, K = W.shape; Wc = W; Q = []
    for b0 in range(0, K, block):
        b1 = min(b0 + block, K); Wb = mx.contiguous(Wc[..., b0:b1]); Ub = mx.contiguous(U[:, b0:b1, b0:b1]); Ecol = []
        for j in range(b1 - b0):
            g = (b0 + j) // gs; w = Wb[..., j]
            q = mx.clip(mx.round((w - bf[..., g]) / sf[..., g]), 0, qmax)
            e = (w - (q * sf[..., g] + bf[..., g])) / Ub[:, j, j][:, None]
            Wb = Wb - e[..., None] * Ub[:, j, :][:, None, :] * (mx.arange(b1 - b0) > j)[None, None, :]
            Q.append(q); Ecol.append(e)
            if (j + 1) % 32 == 0:
                mx.eval(Wb, *Q[-32:])
        Ee = mx.stack(Ecol, axis=-1)
        if b1 < K:
            Wc = mx.concatenate([Wc[..., :b1], Wc[..., b1:] - Ee @ mx.contiguous(U[:, b0:b1, b1:])], axis=-1)
        mx.eval(Wc)
    Qm = mx.stack(Q, axis=-1).astype(mx.uint32)
    wq = pack_affine_lsb(Qm, bits)
    back = mx.dequantize(wq, sf, bf, group_size=gs, bits=bits)
    deq = Qm.astype(mx.float32) * mx.repeat(sf, gs, axis=-1) + mx.repeat(bf, gs, axis=-1)
    err = mx.abs(back - deq).max(); mx.eval(err, wq)
    assert float(err) < 1e-5, float(err)
    return wq, s, b


def jangh_b(W, H, bits, damp):
    if os.environ.get("JANGH_CPU") == "1":
        with mx.stream(mx.cpu):
            return _jangh_b(W, H, bits, damp)
    return _jangh_b(W, H, bits, damp)


def _jangh_b(W, H, bits, damp):
    Wr = h32(W.astype(mx.float32)); Hr = h32_both(H.astype(mx.float32))
    perm = mx.argsort(-mx.diagonal(Hr, axis1=-2, axis2=-1), axis=-1); inv = mx.argsort(perm, axis=-1)
    Wp = mx.take_along_axis(Wr, perm[:, None, :], axis=-1)
    Hp = mx.take_along_axis(mx.take_along_axis(Hr, perm[:, :, None], axis=1), perm[:, None, :], axis=2); mx.eval(Wp, Hp)
    Qc, sc = gptq_encode(Wp, Hp, bits, damp=damp); mx.eval(Qc, sc)
    deq = dequant(Qc, sc, bits)
    num = mx.sum(hweighted(deq - Wp, Hp), axis=-1).sum(-1); den = mx.sum(hweighted(Wp, Hp), axis=-1).sum(-1)
    gain = mx.sum(Wp * deq, axis=(-1, -2)) / mx.sum(Wp * Wp, axis=(-1, -2))
    Qc = mx.take_along_axis(Qc, inv[:, None, :], axis=-1)
    Qc = mx.array(np.asarray(Qc).astype(np.uint8)); pk = pack_bitstream(Qc, bits); mx.eval(pk, sc, num, den, gain)
    return pk, sc.astype(mx.float16), np.array(num), np.array(den), np.array(gain)


# ---------------------------------------------------------------- model + weights + Hessians
from mlx_lm.models import lfm2_moe
cfg = json.loads((SRC / "config.json").read_text())
model = lfm2_moe.Model(lfm2_moe.ModelArgs.from_dict(cfg))
raw = {}
for f in sorted(SRC.glob("*.safetensors")):
    raw.update(mx.load(str(f)))
live = model.sanitize(dict(raw))
mods = dict(model.named_modules())
HF = {}
for f in sorted(glob.glob(os.path.join(a.hess_dir, f"{a.hess_prefix}*.safetensors"))):
    HF[tuple(map(int, re.search(r"L(\d+)-(\d+)", f).groups()))] = f
assert HF, "no Hessian passes"
_hc = {}


def hfile(L):
    f = next((f for (lo, hi), f in HF.items() if lo <= L < hi), None)
    assert f is not None, f"no Hessian pass covers layer {L}"
    if f not in _hc:
        _hc.clear(); _hc[f] = mx.load(f)
    return _hc[f]


NL = cfg["num_hidden_layers"]; E = cfg["num_experts"]; NDENSE = cfg["num_dense_layers"]
layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(NDENSE, NL))


def expert_H(L, which):
    hf = hfile(L)
    He = hf[f"layers.{L}.{which}.H"]; Hp = hf[f"layers.{L}.{which}.pooled"]; n = np.array(hf[f"layers.{L}.experts.count"]).astype(np.float64)
    K = He.shape[-1]; tau = float(K); m_min = 0.5 if which == "experts_in" else 0.0
    m = np.maximum(m_min, tau / (n + tau)).astype(np.float32)
    mm = mx.array(m)[:, None, None]
    return (1 - mm) * He + mm * Hp[None], n


def ew(L, proj):
    return live[f"model.layers.{L}.feed_forward.switch_mlp.{proj}_proj.weight"]


if a.measure_jangh:
    bits_list = [int(b) for b in a.measure_jangh.split(",")]
    curves = json.loads(pathlib.Path(a.curves).read_text()) if a.curves and Path(a.curves).exists() else {}
    t0 = time.time()
    for L in layers:
        Hin, n = expert_H(L, "experts_in"); Hdn, _ = expert_H(L, "experts_down_in")
        for b in bits_list:
            key = f"{L}:{b}"
            if key in curves:
                continue
            res = {}
            for proj, Hx in (("gate", Hin), ("up", Hin), ("down", Hdn)):
                W = ew(L, proj); num = den = 0.0
                for c0 in range(0, E, a.chunk):
                    _, _, nm, dn, _ = jangh_b(W[c0:c0 + a.chunk], Hx[c0:c0 + a.chunk], b, a.damp)
                    w = n[c0:c0 + a.chunk]
                    num += float((nm * w).sum()); den += float((dn * w).sum())
                res[proj] = {"num": num, "den": den, "rel": num / den}
            curves[key] = res
            pathlib.Path(a.curves).write_text(json.dumps(curves, indent=0))
            print(f"L{L} b{b} gate {res['gate']['rel']:.4f} up {res['up']['rel']:.4f} down {res['down']['rel']:.4f} {time.time()-t0:.0f}s", flush=True)
        mx.clear_cache()
    sys.exit(0)

# ---------------------------------------------------------------- build
OUT = Path(a.out); assert a.experts_only or not OUT.exists(), f"{OUT} exists (stage dir {OUT}.stage is the resumable part)"
kind, arg = a.experts.split(":", 1)
plan = json.loads(pathlib.Path(arg).read_text()) if kind == "jangh" else None
GROUP = {"self_attn": {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "out_proj": "o_in"},
         "conv": {"in_proj": "conv_in", "out_proj": "conv_out_in"},
         "feed_forward": {"gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "mlp_down_in"}}
out_w, quant, report = {}, {"group_size": a.gs, "bits": 8, "mode": "affine"}, []
t0 = time.time()
STAGE = Path(str(OUT) + ".stage"); STAGE.mkdir(exist_ok=True)
for L in range(NDENSE, NL):
    pre = f"model.layers.{L}.feed_forward.switch_mlp"
    sf_ = STAGE / f"L{L:02d}.safetensors"
    if a.expert_range:
        lo_, hi_ = map(int, a.expert_range.split(":"))
        if not (lo_ <= L < hi_) and not sf_.exists():
            continue
    if sf_.exists():
        out_w.update(mx.load(str(sf_))); sq = json.loads((STAGE / f"L{L:02d}.json").read_text()); quant.update(sq["quant"]); report.extend(sq["report"])
        for proj in ("gate", "up", "down"):
            live.pop(f"{pre}.{proj}_proj.weight", None)
        for k in [k for k in raw if f".layers.{L}.feed_forward.experts." in k]:
            raw.pop(k)
        print(f"experts L{L} resumed from stage", flush=True); continue
    Hin, n = expert_H(L, "experts_in"); Hdn, _ = expert_H(L, "experts_down_in")
    if kind == "jangh":
        bgu, bdn = plan[str(L)]["gate_up"], plan[str(L)]["down"]
        for proj, Hx, b in (("gate", Hin, bgu), ("up", Hin, bgu), ("down", Hdn, bdn)):
            W = ew(L, proj); pks, scs, gains = [], [], []
            for c0 in range(0, E, a.chunk):
                pk, sc, _, _, g = jangh_b(W[c0:c0 + a.chunk], Hx[c0:c0 + a.chunk], b, a.damp); pks.append(pk); scs.append(sc); gains.append(g)
            out_w[f"{pre}.{proj}_proj.tq2_packed"] = mx.concatenate(pks); out_w[f"{pre}.{proj}_proj.tq2_scales"] = mx.concatenate(scs)
            quant[f"{pre}.{proj}_proj"] = {"mode": "jangtq2", "bits": b, "rotation": "hadamard32"}
            report.append((f"{pre}.{proj}_proj", "jangh", b, float(np.median(np.concatenate(gains)))))
    else:
        bl = [int(x) for x in arg.split(":")]; bgu = bl[0]; bdn = bl[1] if len(bl) > 1 else bl[0]
        for proj, Hx in (("gate", Hin), ("up", Hin), ("down", Hdn)):
            bits = bdn if proj == "down" else bgu
            W = ew(L, proj); parts_ = []
            for c0 in range(0, E, a.chunk):
                parts_.append(gptq_affine_b(W[c0:c0 + a.chunk], Hx[c0:c0 + a.chunk], bits, a.gs, a.damp))
            out_w[f"{pre}.{proj}_proj.weight"] = mx.concatenate([p[0] for p in parts_])
            out_w[f"{pre}.{proj}_proj.scales"] = mx.concatenate([p[1] for p in parts_])
            out_w[f"{pre}.{proj}_proj.biases"] = mx.concatenate([p[2] for p in parts_])
            quant[f"{pre}.{proj}_proj"] = {"group_size": a.gs, "bits": bits, "mode": "affine"}
            report.append((f"{pre}.{proj}_proj", "gptq_experts", bits))
    for proj in ("gate", "up", "down"):
        live.pop(f"{pre}.{proj}_proj.weight", None)
    for k in [k for k in raw if f".layers.{L}.feed_forward.experts." in k]:
        raw.pop(k)
    lk_ = {k: out_w[k] for k in out_w if f".layers.{L}.feed_forward.switch_mlp." in k}
    _hc.clear(); mx.eval(*lk_.values()); mx.save_safetensors(str(sf_), lk_)
    (STAGE / f"L{L:02d}.json").write_text(json.dumps({"quant": {k: v for k, v in quant.items() if f".layers.{L}.feed_forward.switch_mlp." in k},
                                                      "report": [r for r in report if f".layers.{L}.feed_forward.switch_mlp." in r[0]]}))
    mx.clear_cache()
    print(f"experts L{L} done {time.time()-t0:.0f}s", flush=True)
if a.experts_only:
    print(f"[worker {a.expert_range}] experts done {time.time()-t0:.0f}s", flush=True); sys.stdout.flush(); os._exit(0)
# 2) everything else
lin = {p: m for p, m in mods.items() if isinstance(m, (nn.Linear, nn.Embedding))}
for path, m in sorted(lin.items()):
    wk = path + ".weight"; W = live[wk]
    if isinstance(m, nn.Embedding):
        assert path == "model.embed_tokens", path
        wq, s, b = mx.quantize(W, group_size=a.gs, bits=8)
        out_w[wk], out_w[path + ".scales"], out_w[path + ".biases"] = wq, s, b
        quant[path] = {"group_size": a.gs, "bits": 8, "mode": "affine"}; report.append((path, "rtn", 8)); continue
    parts = path.split(".")
    if path.endswith("feed_forward.gate"):
        report.append((path, "source", 16)); continue
    assert "switch_mlp" not in parts, path
    L = int(parts[parts.index("layers") + 1]); blk = parts[parts.index("layers") + 2]
    Hm = hfile(L)[f"layers.{L}.{GROUP[blk][parts[-1]]}.H"]
    wq, s, b = gptq_affine_b(W[None], Hm[None], 8, a.gs, a.damp)
    out_w[wk], out_w[path + ".scales"], out_w[path + ".biases"] = wq[0], s[0], b[0]
    quant[path] = {"group_size": a.gs, "bits": 8, "mode": "affine"}; report.append((path, "gptq", 8))
for qp in quant:
    if qp in ("group_size", "bits", "mode"):
        continue
    if "switch_mlp" not in qp:
        assert qp in mods and hasattr(mods[qp], "to_quantized"), f"quant key {qp} not a quantizable live module"
print(f"all modules quantized {time.time()-t0:.0f}s", flush=True)
# 3) passthrough (source values under live keys): router gate, expert_bias, conv kernels, norms
qbase = {k.rsplit(".", 1)[0] for k in out_w}
for lk, v in live.items():
    if ".feed_forward.switch_mlp." in lk and lk.endswith(".weight"):
        continue
    if lk in out_w or (lk.rsplit(".", 1)[0] in qbase and lk.endswith((".weight", ".scales", ".biases"))):
        continue
    out_w[lk] = v
assert any(k.endswith("expert_bias") for k in out_w) and any(k.endswith("feed_forward.gate.weight") for k in out_w)
# 4) write
OUT.mkdir(parents=True)
from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors, verify_safetensors_alignment
LIMIT = 4 << 30; shards, cur, sz = [], {}, 0
for k in sorted(out_w):
    if sz + out_w[k].nbytes > LIMIT and cur:
        shards.append(cur); cur, sz = {}, 0
    cur[k] = out_w[k]; sz += out_w[k].nbytes
shards.append(cur); idx = {}
for i, sh in enumerate(shards, 1):
    fn = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
    mx.save_safetensors(str(OUT / fn), sh, metadata={"format": "mlx"}); rewrite_aligned_safetensors(OUT / fn)
    assert verify_safetensors_alignment(OUT / fn)[1] == 0
    idx.update({k: fn for k in sh})
total = sum((OUT / f).stat().st_size for f in set(idx.values()))
(OUT / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"format": "mlx", "total_size": total}, "weight_map": idx}, indent=1))
cfg["quantization"] = quant; cfg["quantization_config"] = quant
if kind == "jangh":
    books = {str(b): {"alpha": cubic_params(b)[0], "beta": cubic_params(b)[1], "levels": [float(x) for x in codebook(b)]} for b in (2, 3, 4)}
    cfg["jangtq"] = {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "rotation": "hadamard32", "codebook_family": "odd-cubic", "codebooks": books}
(OUT / "config.json").write_text(json.dumps(cfg, indent=2))
import shutil
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE"):
    if (SRC / f).exists():
        shutil.copy(SRC / f, OUT / f)
pathlib.Path(str(OUT) + ".build_report.json").write_text(json.dumps(report, indent=0))
from collections import Counter
print("report:", Counter((r[1], r[2]) for r in report))
print(f"bytes {total/2**30:.3f} GiB, {len(shards)} shards, {time.time()-t0:.0f}s")
sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
