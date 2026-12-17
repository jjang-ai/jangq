"""d3 / d3-turbo dense layer encoder: AWQ + GPTQ (affine) / JANGH (Hadamard-32 + odd-cubic + GPTQ) (INTERNAL, 2026-10-22).
MLX_ENABLE_TF32=0. Numerics are the tested Ornith / N0.5 pieces (src/ornt = copy of runtime notes
(jang_tools.jangh), applied to a dense qwen3_5 layer (batch dim 1).

Per text layer L, from capture_d3.py (raw second moments H = XᵀX / n, mean |x| per channel):
  AWQ (alpha grid-searched per group, 0 = identity always scored, on the H-weighted error of the TARGET quantizer;
  groups without a full H use the diagonal of E[xxᵀ]):
    post_attention_layernorm -> gate, up       s1 (5120)  n' = bf16((1+n)/s1 - 1), realized s1 = (1+n)/(1+n')
    down input a = silu(g) * u (linear in u)   s2 (17408) up rows / s2, down columns * s2 (exact)
    input_layernorm -> GDN in_proj_{qkv,z,a,b} or attention q/k/v (8-bit)   s0, same (1+n) fold
    o_proj, out_proj: no producer norm (no fold)
  quantizers per module (plan): affine b<8: GPTQ on MLX's own RTN grid (Ornith gptq_batch), kept only if its H-weighted
  error beats RTN; affine 8: RTN; jangh b: Hadamard-32, act-order GPTQ with the JANGH codebook (n05 prepare + jangtq2
  gptq_encode), kept only if it beats JANGH RTN; optional unit gain <w,w>/<w,q> per row (clip [0.5, 2]) into the fp16
  row scale. --rtn: RTN control for every module (AWQ still applied unless --no-awq).
Output OUT/L##.safetensors in bundle naming (language_model.model.layers.L.*: affine .weight/.scales/.biases, JANGH
.tq2_packed (1, N, K*b/32) u32 + .tq2_scales (1, N) f16, folded norms, untouched layer tensors) + OUT/L##.json.
Resumable per layer.
  python encode_d3.py --src SRC --cap CAP --plan PLAN.json --out ENC [--layers 0-63] [--rtn] [--no-awq] [--gain unit]"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("MLX_ENABLE_TF32", "0")
import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh")); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ornt.encode_affine import hinv_chol, pack, gptq_batch, rel_err, fold_1p, assert_refold, awq_norm, GS  # noqa: E402
from n05.hess_cpu import prepare  # noqa: E402
from jangtq2.gptq import gptq_encode  # noqa: E402
from jangtq2.encode import encode as jh_rtn, dequant as jh_dequant  # noqa: E402
from jangtq2.format import h32, pack_bitstream  # noqa: E402

PRE = "language_model.model.layers."
AWQ_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


class Src:
    """BF16 source tensors by checkpoint name (``language_model.layers.L...``); each tensor is materialized (copied out
    of the mmap) before any GPU work uses it."""

    def __init__(self, root: Path):
        self.root = root
        self.idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def get(self, name: str) -> mx.array:
        t = mx.array(mx.load(str(self.root / self.idx[name]))[name])
        mx.eval(t)
        return t


class Cap:
    """Capture tensors of one layer: raw second moments (float64) and per-channel stats."""

    def __init__(self, cap: Path):
        import glob, re
        self.files = {}
        for f in glob.glob(str(cap / "hess_L*.safetensors")):
            lo, hi = map(int, re.search(r"L(\d+)-(\d+)", f).groups())
            self.files[(lo, hi)] = (f, f.replace("hess_", "stats_"))

    def layer(self, L: int):
        from safetensors import safe_open
        fh, fs = next(v for (lo, hi), v in self.files.items() if lo <= L < hi)
        out = {}
        with safe_open(fh, framework="numpy") as h:
            for g in ("ffn_in", "down_in"):
                n = float(h.get_tensor(f"layers.{L}.{g}.count"))
                out[f"H_{g}"] = h.get_tensor(f"layers.{L}.{g}.xtx").astype(np.float64) / n
        with safe_open(fs, framework="numpy") as s:
            for k in s.keys():
                if k.startswith(f"layers.{L}.") and k.endswith(".sum_abs"):
                    g = k.split(".")[2]
                    n = float(s.get_tensor(f"layers.{L}.{g}.count"))
                    out[f"mabs_{g}"] = s.get_tensor(k).astype(np.float64) / n
                    out[f"msq_{g}"] = s.get_tensor(f"layers.{L}.{g}.sum_sq").astype(np.float64) / n
        return out


# ---------------------------------------------------------------- error models
def h_err(D: mx.array, H) -> float:
    """sum_rows d H d^T for D (N, K) f32; H (K, K) mx f32 or a (K,) diagonal."""
    if H.ndim == 1:
        return float(mx.sum(D * D * H[None, :]).item())
    return float(mx.sum((D @ H) * D).item())


def rtn_err(W: mx.array, H, spec) -> float:
    """H-weighted error of the target quantizer's RTN on W (N, K) f32 (alpha search proxy)."""
    fmt, bits = spec["format"], spec["bits"]
    if fmt == "affine":
        q, s, b = mx.quantize(W.astype(mx.bfloat16), group_size=GS, bits=bits)
        D = mx.dequantize(q, s, b, group_size=GS, bits=bits).astype(mx.float32) - W
        return h_err(D, H)
    Wr = h32(W)                                       # error is rotation-invariant: measure in the rotated basis
    Hr = H if H.ndim == 1 else h32(mx.swapaxes(h32(H), -1, -2))
    q, s = jh_rtn(Wr[None], bits)
    D = jh_dequant(q, s, bits)[0] - Wr
    return h_err(D, Hr if Hr.ndim == 2 else H)


def awq_pick(Ws, H_np, mabs, spec, side="cols"):
    """alpha in AWQ_GRID minimizing the summed target-quantizer error of Ws under the transformed H; returns (alpha, s, errs).
    side "cols": W -> W * s (columns), H -> H / s s^T."""
    errs = {}
    for al in AWQ_GRID:
        s = awq_norm(mabs[None], al)[0] if al > 0 else np.ones_like(mabs)
        sm = mx.array(s.astype(np.float32))
        if H_np.ndim == 1:
            Ht = mx.array((H_np / (s * s)).astype(np.float32))
        else:
            Ht = mx.array((H_np / np.outer(s, s)).astype(np.float32))
        errs[al] = sum(rtn_err(W * sm[None, :], Ht, spec) for W in Ws)
    best = min(errs, key=errs.get)
    s = awq_norm(mabs[None], best)[0] if best > 0 else np.ones_like(mabs)
    return best, s, {str(k): v / max(errs[0.0], 1e-30) for k, v in errs.items()}


# ---------------------------------------------------------------- quantizers
def q_affine(W: mx.array, H_np, bits: int, rtn_only: bool, label: str):
    """W (N, K) f32 (transformed) -> (packed, scales, biases) bf16 grid, method, errors."""
    q_r, s_r, b_r = mx.quantize(W.astype(mx.bfloat16), group_size=GS, bits=bits)
    mx.eval(q_r, s_r, b_r)
    if rtn_only or bits >= 8 or H_np is None or H_np.ndim == 1:
        return (q_r, s_r, b_r), "rtn", {}
    U, Hd, dmp, dead = hinv_chol(H_np)
    if U is None:
        return (q_r, s_r, b_r), "rtn (H indefinite)", {}
    Q, S, B = gptq_batch(W[None], mx.array(U.astype(np.float32))[None], bits)
    P = pack(Q, bits)[0]; Sb, Bb = S[0].astype(mx.bfloat16), B[0].astype(mx.bfloat16)
    Wq = mx.dequantize(P, Sb, Bb, group_size=GS, bits=bits).astype(mx.float32)
    ref = (Q[0].astype(mx.float32).reshape(W.shape[0], -1, GS) * Sb.astype(mx.float32)[..., None] + Bb.astype(mx.float32)[..., None]).reshape(W.shape)
    assert float(mx.max(mx.abs(Wq - ref)).item()) <= 1e-2 * float(mx.max(mx.abs(ref)).item()) + 1e-6, f"{label}: packing mismatch"
    W0 = np.asarray(W, np.float64)
    eg = rel_err(W0, np.asarray(Wq, np.float64), H_np)
    er = rel_err(W0, np.asarray(mx.dequantize(q_r, s_r, b_r, group_size=GS, bits=bits).astype(mx.float32), np.float64), H_np)
    if not np.isfinite(eg) or eg >= er:
        return (q_r, s_r, b_r), f"rtn (gptq {eg:.4f} >= rtn {er:.4f})", {"gptq": eg, "rtn": er}
    return (P, Sb, Bb), "gptq", {"gptq": eg, "rtn": er, "damp": dmp, "dead": dead}


def q_jangh(W: mx.array, H_np, bits: int, rtn_only: bool, gain: str):
    """W (N, K) f32 (transformed) -> (tq2_packed (1,N,K*b/32), tq2_scales (1,N) f16), method, errors (rotated basis)."""
    Wr = h32(W)
    q_r, s_r = jh_rtn(Wr[None], bits)
    if rtn_only:
        Q, S, method = q_r, s_r, "rtn"
        errs = {}
    else:
        U, Hp, perm, extra = prepare(H_np, True, damp=0.01)
        perm_m = mx.array(perm); inv = mx.argsort(perm_m)
        Qp, S = gptq_encode(Wr[None][..., perm_m], mx.array(Hp)[None], bits, U=mx.array(U)[None])
        Q = Qp[..., inv]
        Hr = h32(mx.swapaxes(h32(mx.array(H_np.astype(np.float32))), -1, -2))
        eg = h_err(jh_dequant(Q, S, bits)[0] - Wr, Hr); er = h_err(jh_dequant(q_r, s_r, bits)[0] - Wr, Hr)
        base = h_err(Wr, Hr)
        errs = {"gptq": (eg / base) ** 0.5, "rtn": (er / base) ** 0.5, "extra_damp": extra}
        method = "gptq"
        if not np.isfinite(eg) or eg >= er:
            Q, S, method = q_r, s_r, f"rtn (gptq {errs['gptq']:.4f} >= rtn {errs['rtn']:.4f})"
    if gain == "unit":
        Wh = jh_dequant(Q, S, bits)[0]
        g = mx.clip(mx.sum(Wr * Wr, -1) / mx.maximum(mx.sum(Wr * Wh, -1), 1e-30), 0.5, 2.0)
        S = S * g[None]
        errs["gain_median"] = float(mx.median(g).item()) if hasattr(mx, "median") else float(np.median(np.asarray(g)))
    P = pack_bitstream(mx.array(np.asarray(Q).astype(np.uint8)), bits)   # materialize codes first (lazy-gather pack trap)
    mx.eval(P, S)
    return (P, S.astype(mx.float16)), method, errs


# ---------------------------------------------------------------- one layer
def encode_layer(src: Src, cap: Cap, L: int, plan: dict, a) -> tuple[dict, dict]:
    c = cap.layer(L)
    is_lin = any(k.startswith(f"language_model.layers.{L}.linear_attn.") for k in src.idx)
    p = f"language_model.layers.{L}."
    out, rep = {}, {"layer": L, "kind": "gdn" if is_lin else "attn", "modules": {}}

    def spec(name):
        if name.split(".")[-1] in plan.get("bf16", ()):   # kept unquantized (vendor packages keep GDN in_proj_a/b BF16)
            return {"format": "bf16", "bits": 16}
        return plan.get(f"layers.{L}.{name}", plan["default"] if not name.startswith("mlp.") else plan["mlp"])

    def put(name, enc, sp):
        if sp["format"] == "bf16":
            out[f"{PRE}{L}.{name}.weight"] = enc
        elif sp["format"] == "affine":
            w, s, b = enc
            out[f"{PRE}{L}.{name}.weight"], out[f"{PRE}{L}.{name}.scales"], out[f"{PRE}{L}.{name}.biases"] = w, s, b
        else:
            pk, sc = enc
            out[f"{PRE}{L}.{name}.tq2_packed"], out[f"{PRE}{L}.{name}.tq2_scales"] = pk[None] if pk.ndim == 2 else pk, sc[None] if sc.ndim == 1 else sc

    def quant(name, W, H, sp):
        if sp["format"] == "bf16":       # AWQ-transformed weight stored as is (bf16 rounding only)
            put(name, W.astype(mx.bfloat16), sp)
            rep["modules"][name] = {"format": "bf16-16", "method": "none"}
            return
        if sp["format"] == "affine":
            enc, m, e = q_affine(W, H, sp["bits"], a.rtn, f"L{L}.{name}")
        else:
            enc, m, e = q_jangh(W, H, sp["bits"], a.rtn, a.gain)
        put(name, enc, sp)
        rep["modules"][name] = {"format": f"{sp['format']}-{sp['bits']}", "method": m, **e}

    # ---- MLP: s1 into post_attention_layernorm, s2 into up rows / down columns
    Wg = src.get(p + "mlp.gate_proj.weight").astype(mx.float32)
    Wu = src.get(p + "mlp.up_proj.weight").astype(mx.float32)
    Wd = src.get(p + "mlp.down_proj.weight").astype(mx.float32)
    n_post = np.asarray(src.get(p + "post_attention_layernorm.weight").astype(mx.float32), np.float64)
    Hf, Hd = c["H_ffn_in"], c["H_down_in"]
    sg, su, sd = spec("mlp.gate_proj"), spec("mlp.up_proj"), spec("mlp.down_proj")
    if a.no_awq:
        a1, s1, e1, a2, s2, e2 = 0.0, np.ones(Wg.shape[1]), {}, 0.0, np.ones(Wd.shape[1]), {}
    else:
        a1, s1r, e1 = awq_pick([Wg, Wu], Hf, c["mabs_ffn_in"], sg)
        s1, n_post_new = fold_1p(n_post, s1r); assert_refold(n_post, s1r, n_post_new, f"L{L} post_attention_layernorm")
        a2, s2, e2 = awq_pick([Wd], Hd, c["mabs_down_in"], sd)
    if a.no_awq:
        n_post_new = n_post
    s1m, s2m = mx.array(s1.astype(np.float32)), mx.array(s2.astype(np.float32))
    Hf_t = Hf / np.outer(s1, s1)
    Hd_t = Hd / np.outer(s2, s2)
    quant("mlp.gate_proj", Wg * s1m[None, :], Hf_t, sg)
    quant("mlp.up_proj", (Wu * s1m[None, :]) / s2m[:, None], Hf_t, su)
    quant("mlp.down_proj", Wd * s2m[None, :], Hd_t, sd)
    out[f"{PRE}{L}.post_attention_layernorm.weight"] = mx.array(n_post_new.astype(np.float32)).astype(mx.bfloat16)
    rep["awq"] = {"ffn_in": {"alpha": a1, "rel_err_by_alpha": e1}, "down_in": {"alpha": a2, "rel_err_by_alpha": e2}}
    awq_s = {"s1": s1m, "s2": s2m}          # realized scales (not shipped): post-passes rebuild W*s and H/(s s^T) from them
    del Wg, Wu, Wd

    # ---- attention / GDN input group: s0 into input_layernorm (diagonal-H proxy), 8-bit by default
    n_in = np.asarray(src.get(p + "input_layernorm.weight").astype(mx.float32), np.float64)
    if is_lin:
        names, grp, oname, ogrp = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b"], "gdn_in", "linear_attn.out_proj", "gdn_out_in"
    else:
        names, grp, oname, ogrp = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "attn_in", "self_attn.o_proj", "o_in"
    Ws = [src.get(p + n + ".weight").astype(mx.float32) for n in names]
    sp0 = spec(names[0])
    if a.no_awq:
        a0, s0, e0, n_in_new = 0.0, np.ones(Ws[0].shape[1]), {}, n_in
    else:
        a0, s0r, e0 = awq_pick(Ws, c[f"msq_{grp}"], c[f"mabs_{grp}"], sp0)
        s0, n_in_new = fold_1p(n_in, s0r); assert_refold(n_in, s0r, n_in_new, f"L{L} input_layernorm")
    s0m = mx.array(s0.astype(np.float32))
    awq_s["s0"] = s0m
    for n, W in zip(names, Ws):
        quant(n, W * s0m[None, :], None, spec(n))
    Wo = src.get(p + oname + ".weight").astype(mx.float32)
    quant(oname, Wo, None, spec(oname))
    out[f"{PRE}{L}.input_layernorm.weight"] = mx.array(n_in_new.astype(np.float32)).astype(mx.bfloat16)
    rep["awq"][grp] = {"alpha": a0, "rel_err_by_alpha": e0}

    # ---- untouched layer tensors (norm weights of q/k and the GDN norm, A_log, dt_bias, conv1d)
    for k in src.idx:
        if k.startswith(p):
            rest = k[len(p):]
            leaf = rest.rsplit(".", 1)[0]
            done = leaf in ("input_layernorm", "post_attention_layernorm") or leaf in names or leaf == oname or leaf.startswith("mlp.")
            if not done:
                out[f"{PRE}{L}.{rest}"] = src.get(k)
    mx.eval(list(out.values()))
    rep["_awq_s"] = awq_s
    return out, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path); ap.add_argument("--cap", required=True, type=Path)
    ap.add_argument("--plan", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--layers", default="0-63"); ap.add_argument("--rtn", action="store_true")
    ap.add_argument("--no-awq", action="store_true"); ap.add_argument("--gain", default="none", choices=("none", "unit"))
    a = ap.parse_args()
    assert os.environ["MLX_ENABLE_TF32"] == "0"
    plan = json.loads(a.plan.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()} | {"plan_body": plan}, indent=1))
    src, cap = Src(a.src), Cap(a.cap)
    lo, hi = map(int, a.layers.split("-"))
    mx.set_cache_limit(2 * 1024**3)     # runs beside an evaluation (eval <= 57 GB): keep the freed-buffer cache small
    for L in range(lo, hi + 1):
        f = a.out / f"L{L:02d}.safetensors"
        if f.exists() and (a.out / f"L{L:02d}.json").exists():
            continue
        t0 = time.time()
        out, rep = encode_layer(src, cap, L, plan, a)
        mx.save_safetensors(str(a.out / f"L{L:02d}.awq.safetensors"), rep.pop("_awq_s"))
        mx.save_safetensors(str(f), out)
        rep["seconds"] = round(time.time() - t0, 1)
        (a.out / f"L{L:02d}.json").write_text(json.dumps(rep, indent=1))
        ms = {k: v["method"][:4] for k, v in rep["modules"].items()}
        print(f"L{L:02d} {rep['kind']} awq a1={rep['awq']['ffn_in']['alpha']} a2={rep['awq']['down_in']['alpha']} "
              f"mlp {[(k.split('.')[-1], round(v.get('gptq', float('nan')), 4), v['method'][:4]) for k, v in rep['modules'].items() if k.startswith('mlp.')]} "
              f"{rep['seconds']}s", flush=True)
        mx.clear_cache()
    print("ENCODE DONE", a.out)


if __name__ == "__main__":
    main()
