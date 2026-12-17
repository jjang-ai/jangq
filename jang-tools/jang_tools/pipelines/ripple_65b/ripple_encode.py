"""Ripple-65B MLX affine encoder (INTERNAL, 2026-11-05): AWQ + (GPTQ | imatrix | RTN) at a per-module bit map. MLX_ENABLE_TF32=0.
Adapted from nb43_encode.py; numerics from ornt.encode_affine (gptq_batch, hinv_chol, pack).

Per decoder layer L:
  q/k/g_proj (attn_in) ...... METHOD on attn_in. NO fold: input_layernorm also feeds v_in through the value-residual lerp, and sigmoid(lambda)
                              is below 0.9 on 35 layers and about 0 on L6, so scaling that norm cannot be undone in v_proj.
  v_proj (v_in) ............. METHOD on its own v_in group
  o_proj (o_in) ............. METHOD, no fold partner
  gate/up_proj (mlp_in) ..... AWQ fold into pre_feedforward_layernorm, which feeds only these two (alpha searched, 0 always scored) + METHOD
  down_proj (mlp_down_in) ... METHOD. The full H is not on the Mac: imatrix uses diag(H); GPTQ uses the pod's U_nat factor when --factors is given.
lm_head: METHOD on the final-norm Hessian. embed_tokens: RTN. Norms and value_res_lambda are copied bit-exact except the folded norm.

AWQ: s = awq_norm(sqrt(diag H), alpha) rounded to powers of two, so n' = bf16(n / s) and W * s are exact exponent shifts; proven per site.
Selection between methods is OUT OF SAMPLE: E||dW x||^2 on heldout_rows_bal (balanced across domains, assistant positions only), never in-sample on H,
because GPTQ overfits in-sample. A method is kept only if it beats imatrix there.
Every packed tensor passes an integer round trip. Output <out>/L##.safetensors, <out>/head.safetensors in HF / mlx_lm key names (packed uint32 .weight,
bf16 .scales / .biases, bf16 norms), metadata {"bits", "awq"}; <out>/report.json. Resumable per file; atomic writes.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ornt.encode_affine import BF16Source, GS, awq_norm as _awq_norm, gptq_batch, hinv_chol, pack  # noqa: E402

ROOT = Path(os.environ.get("RIPPLE_ROOT", "/path/to/ripple65b"))
SRC = ROOT / "source/Ripple-65B-Preview"
CAL = ROOT / "capture/calib"
CAND = (1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85)
ATTN = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.g_proj": "attn_in", "self_attn.v_proj": "v_in",
        "self_attn.o_proj": "o_in", "mlp.gate_proj": "mlp_in", "mlp.up_proj": "mlp_in", "mlp.down_proj": "mlp_down_in"}
COPY = ("input_layernorm.weight", "post_attention_layernorm.weight", "post_feedforward_layernorm.weight", "self_attn.q_norm.weight",
        "self_attn.k_norm.weight", "self_attn.value_res_lambda")


def unpack_triu(t, d: int, dtype=np.float64) -> np.ndarray:
    """numpy.triu_indices order -> full symmetric matrix."""
    a = np.asarray(t)
    assert a.size == d * (d + 1) // 2, (a.size, d)
    H = np.zeros((d, d), dtype=dtype)
    H[np.triu_indices(d)] = a
    H = H + H.T
    H[np.diag_indices(d)] /= 2
    return H


def unpack_upper(t, d: int) -> np.ndarray:
    a = np.asarray(t)
    assert a.size == d * (d + 1) // 2, (a.size, d)
    U = np.zeros((d, d), dtype=np.float32)
    U[np.triu_indices(d)] = a
    return U


def awq_scale(sx, alpha):
    return np.exp2(np.round(np.log2(_awq_norm(sx, alpha))))


def fold_plain(n0, s):
    n_new = np.asarray(mx.array((n0 / s).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32), np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_eff = n0 / n_new
    bad = ~(np.isfinite(s_eff) & (s_eff > 0))
    return np.where(bad, 1.0, s_eff), np.where(bad, n0, n_new)


def rtn(W, bits):
    return mx.quantize(W.astype(mx.bfloat16), group_size=GS, bits=bits)


def deq(q, s, b, bits):
    return mx.dequantize(q, s, b, group_size=GS, bits=bits).astype(mx.float32)


def herr(D, Hm):
    return float(mx.sum((D @ Hm) * D).item())


def rerr(D, X):
    """E||D x||^2 over rows X (R, K), chunked so a 40960-wide group fits."""
    tot = 0.0
    for i in range(0, X.shape[0], 512):
        y = D @ X[i:i + 512].T
        tot += float(mx.sum(y * y).item())
        del y
    return tot / X.shape[0]


def check_pack(P, codes, bits):
    N, K = codes.shape
    one = mx.ones((N, K // GS), dtype=mx.bfloat16); zero = mx.zeros((N, K // GS), dtype=mx.bfloat16)
    rt = mx.dequantize(P, one, zero, group_size=GS, bits=bits)
    assert bool(mx.array_equal(rt.astype(mx.float32), codes.astype(mx.float32)).item()), "MLX packing round trip failed"


def imatrix_fit(W, v, bits):
    """W (N, K) float32 (bf16-representable), v (K,) >= 0 -> packed, scales bf16, biases bf16."""
    N, K = W.shape; G = K // GS; maxq = 2 ** bits - 1
    w = W.reshape(N, G, GS)
    vv = mx.array((v / max(float(np.mean(v)), 1e-30)).astype(np.float32)).reshape(1, G, GS)
    q0, s0, b0 = rtn(W, bits)
    best_s = s0.astype(mx.float32); best_b = b0.astype(mx.float32)
    best = mx.sum(vv * (w - deq(q0, s0, b0, bits).reshape(N, G, GS)) ** 2, axis=-1)
    lo0 = mx.min(w, axis=-1); hi0 = mx.max(w, axis=-1); ctr = (hi0 + lo0) / 2; half = (hi0 - lo0) / 2
    for c in CAND:
        lo = (ctr - half * c).astype(mx.bfloat16).astype(mx.float32)
        sc = mx.maximum((2 * half * c) / maxq, 1e-12).astype(mx.bfloat16).astype(mx.float32)
        q = mx.clip(mx.round((w - lo[..., None]) / sc[..., None]), 0, maxq)
        err = mx.sum(vv * (w - (q * sc[..., None] + lo[..., None])) ** 2, axis=-1)
        take = err < best
        best = mx.where(take, err, best); best_s = mx.where(take, sc, best_s); best_b = mx.where(take, lo, best_b)
        mx.eval(best, best_s, best_b)
    codes = mx.clip(mx.round((w - best_b[..., None]) / best_s[..., None]), 0, maxq).reshape(N, K).astype(mx.uint8)
    P = pack(codes, bits)
    S, B = best_s.astype(mx.bfloat16), best_b.astype(mx.bfloat16)
    mx.eval(P, S, B, codes)
    check_pack(P, codes, bits)
    return P, S, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=("gptq", "imatrix", "rtn"), required=True)
    ap.add_argument("--gptq-classes", default="", help="comma list of class names GPTQ may touch; empty: all, down_proj only if --factors")
    ap.add_argument("--factors", default="", help="directory with L##.safetensors holding down.U_nat_triu")
    ap.add_argument("--awq-grid", default="0,0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--only", default=""); ap.add_argument("--damp", type=float, default=0.01)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    mx.set_cache_limit(4 * 2 ** 30)
    plan = json.loads(Path(a.plan).read_text())
    grid = [float(x) for x in a.awq_grid.split(",")] if a.awq_grid else []
    assert not grid or 0.0 in grid
    only = set(a.only.split(",")) if a.only else None
    allowed = set(a.gptq_classes.split(",")) if a.gptq_classes else None
    src = BF16Source(SRC); NL = src.cfg["num_hidden_layers"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    repf = out / "report.json"; rep = json.loads(repf.read_text()) if repf.exists() else {}
    rep["_run"] = {"plan": a.plan, "plan_sha256": hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(), "method": a.method, "damp": a.damp,
                   "awq_grid": grid, "group_size": GS, "gptq_classes": a.gptq_classes, "factors": a.factors,
                   "selection": "out of sample on heldout_rows_bal", "attention_fold": False}
    t0 = time.time()

    def save(fname, tens, bits, extra):
        tmp = out / f".{fname}.tmp.safetensors"
        mx.save_safetensors(str(tmp), tens, metadata={"bits": json.dumps(bits), **{k: json.dumps(v) for k, v in extra.items()}})
        tmp.replace(out / fname); repf.write_text(json.dumps(rep, indent=1))

    def encode(tens, bits, mods, H, v, X, L=None):
        """mods: (key, W float32 already AWQ-scaled, class). H may be None (down_proj); v = diag(H); X = held-out rows on the same scale, or None."""
        Hm = mx.array(H.astype(np.float32)) if H is not None else None
        score = (lambda D: rerr(D, X)) if X is not None else (lambda D: herr(D, Hm))
        for key, W, cls in mods:
            b = plan[key]
            q, s, z = rtn(W, b); e_rtn = score(deq(q, s, z, b) - W); base = max(score(W), 1e-30)
            r = {"bits": b, "rel_rtn": (e_rtn / base) ** 0.5}
            if a.method == "rtn":
                P, S, B, choice = q, s, z, "rtn"
            else:
                P, S, B = imatrix_fit(W, v, b); e_im = score(deq(P, S, B, b) - W)
                r["rel_imatrix"] = (e_im / base) ** 0.5; choice = "imatrix"
                if a.method == "gptq" and (allowed is None or cls in allowed):
                    U = info = None
                    if cls == "down_proj":
                        if a.factors:
                            F = mx.load(str(Path(a.factors) / f"L{L:02d}.safetensors"))
                            U = unpack_upper(F["down.U_nat_triu"], W.shape[1]); info = {"damp": float(F["down.damp_nat"].item()), "dead": int(F["down.dead"].item())}
                            del F
                    elif H is not None:
                        Uf, _, dmp, dead = hinv_chol(H, damp=a.damp); info = {"damp": dmp, "dead": dead}
                        U = Uf.astype(np.float32) if Uf is not None else None
                    if U is not None:
                        Q, Sg, Bg = gptq_batch(W[None], mx.array(U)[None], b)
                        Q, Sg, Bg = Q[0], Sg[0].astype(mx.bfloat16), Bg[0].astype(mx.bfloat16)
                        Pg = pack(Q, b); mx.eval(Pg, Sg, Bg); check_pack(Pg, Q, b)
                        e_g = score(deq(Pg, Sg, Bg, b) - W)
                        r.update({"rel_gptq": (e_g / base) ** 0.5, **info})
                        if np.isfinite(e_g) and e_g < e_im:
                            P, S, B, choice = Pg, Sg, Bg, "gptq"
                        del U, Q
            tens.update({key + ".weight": P, key + ".scales": S, key + ".biases": B}); bits[key] = b
            r["method"] = choice; rep[key] = r
            print(f"  {key} {b}-bit {choice} rel-oos rtn {r['rel_rtn']:.5f}" + (f" im {r['rel_imatrix']:.5f}" if "rel_imatrix" in r else "")
                  + (f" gptq {r['rel_gptq']:.5f}" if "rel_gptq" in r else ""), flush=True)
            mx.clear_cache()

    for L in range(NL):
        fname = f"L{L:02d}.safetensors"
        if (out / fname).exists() or (only is not None and str(L) not in only):
            continue
        tl = time.time(); hp = f"model.layers.{L}."
        D = mx.load(str(CAL / f"dense_nodown/{fname}"))
        Rows = mx.load(str(CAL / f"heldout_rows_bal/{fname}"))
        H_of = lambda g, d: unpack_triu(D[f"{g}.H_triu"], d)  # noqa: E731
        X_of = lambda g: Rows[f"{g}.rows_bf16"].astype(mx.float32)  # noqa: E731
        tens, bits, extra = {}, {}, {}
        for n in COPY:
            tens[hp + n] = src.get(hp + n)
        W_of = lambda m: src.get(hp + m + ".weight").astype(mx.float32)  # noqa: E731

        # attention: no fold
        H = H_of("attn_in", 5120)
        encode(tens, bits, [(hp + m, W_of(m), m.split(".")[1]) for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.g_proj")],
               H, np.diag(H).copy(), X_of("attn_in"), L)
        H = H_of("v_in", 5120); encode(tens, bits, [(hp + "self_attn.v_proj", W_of("self_attn.v_proj"), "v_proj")], H, np.diag(H).copy(), X_of("v_in"), L)
        H = H_of("o_in", 10240); encode(tens, bits, [(hp + "self_attn.o_proj", W_of("self_attn.o_proj"), "o_proj")], H, np.diag(H).copy(), X_of("o_in"), L)

        # FFN input: AWQ fold into pre_feedforward_layernorm
        H = H_of("mlp_in", 5120)
        Ws = {m: W_of(m) for m in ("mlp.gate_proj", "mlp.up_proj")}
        nk = hp + "pre_feedforward_layernorm.weight"
        n0 = np.asarray(src.get(nk).astype(mx.float32), np.float64)
        al, s_eff, n_new = 0.0, None, n0
        if grid:
            sx = np.sqrt(np.maximum(np.diag(H), 0)); errs = {}
            for alpha in sorted(set(grid)):
                se, n2 = (np.ones_like(sx), n0) if alpha == 0 else fold_plain(n0, awq_scale(sx, alpha))
                Ht = mx.array((H / np.outer(se, se)).astype(np.float32)); sm = mx.array(se.astype(np.float32))[None, :]
                tot = 0.0
                for m, W in Ws.items():
                    Wt = W * sm; q, s, z = rtn(Wt, plan[hp + m]); tot += herr(deq(q, s, z, plan[hp + m]) - Wt, Ht)
                errs[alpha] = (tot, se, n2)
            al = min(grid, key=lambda x: errs[x][0])
            if al > 0:
                s_eff, n_new = errs[al][1], errs[al][2]
            extra.setdefault("awq", {})["mlp_in"] = {"alpha": al, "rel_rtn_err_vs_no_awq": errs[al][0] / max(errs[0.0][0], 1e-30)}
            del errs
        X = X_of("mlp_in")
        mods = []
        if s_eff is not None:
            sm = mx.array(s_eff.astype(np.float32))[None, :]; nb = mx.array(n_new.astype(np.float32)).astype(mx.bfloat16)
            moved = float(np.mean(s_eff != 1.0)); worst = 0.0
            for m, W in Ws.items():
                Wf = (W * sm).astype(mx.bfloat16).astype(mx.float32)
                lhs = Wf * nb.astype(mx.float32)[None, :]; rhs = W * mx.array(n0.astype(np.float32))[None, :]
                dev = float(mx.max(mx.abs(lhs - rhs)).item()) / max(float(mx.max(mx.abs(rhs)).item()), 1e-30)
                assert dev <= 1e-6, f"L{L} {m}: fold changed n*W (rel {dev:.3g})"
                worst = max(worst, dev); mods.append((hp + m, Wf, m.split(".")[1]))
            assert moved > 0, f"L{L}: alpha {al} but no channel moved"
            extra["awq"]["mlp_in"].update({"channels_moved": moved, "fold_max_rel_dev": worst})
            tens[nk] = nb
            H = H / np.outer(s_eff, s_eff)
            X = X / sm                                       # the fold moves the held-out inputs too: x' = x / s
        else:
            tens[nk] = src.get(nk)
            mods = [(hp + m, W, m.split(".")[1]) for m, W in Ws.items()]
        print(f"  AWQ L{L:02d} mlp_in: alpha {al}", flush=True)
        encode(tens, bits, mods, H, np.diag(H).copy(), X, L)
        del mods, H, X, Ws

        # down_proj: no full H on the Mac
        encode(tens, bits, [(hp + "mlp.down_proj", W_of("mlp.down_proj"), "down_proj")], None,
               np.asarray(D["mlp_down_in.diag"], np.float64), X_of("mlp_down_in"), L)
        if extra.get("awq"):
            rep[f"awq:L{L:02d}"] = extra["awq"]
        mx.eval(list(tens.values()))
        save(fname, tens, bits, extra)
        del D, Rows, tens; mx.clear_cache()
        print(f"L{L:02d} done {time.time() - tl:.0f}s total {(time.time() - t0) / 60:.1f} min", flush=True)

    if not (out / "head.safetensors").exists() and (only is None or "head" in only):
        tens, bits = {}, {}
        Hh = mx.load(str(CAL / "dense/head.safetensors"))
        H = unpack_triu(Hh["head.H_triu"], 5120)
        encode(tens, bits, [("lm_head", src.get("lm_head.weight").astype(mx.float32), "lm_head")], H, np.diag(H).copy(), None, None)
        b = plan["model.embed_tokens"]
        q, s, z = rtn(src.get("model.embed_tokens.weight"), b)
        tens.update({"model.embed_tokens.weight": q, "model.embed_tokens.scales": s, "model.embed_tokens.biases": z})
        bits["model.embed_tokens"] = b; rep["model.embed_tokens"] = {"bits": b, "method": "rtn"}
        tens["model.norm.weight"] = src.get("model.norm.weight")
        mx.eval(list(tens.values()))
        save("head.safetensors", tens, bits, {})
    print(f"ENCODE DONE {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
