"""Nanbeige4.3-33B MLX affine encoder (INTERNAL, 2026-10-25): AWQ + (GPTQ | imatrix | RTN) at a per-module bit map.
MLX_ENABLE_TF32=0. Numerics from ornt.encode_affine (hinv_chol, gptq_batch, pack; the Ornith-1.5 / Flint path).

Per decoder layer L (plain Llama, 52 layers, one pass; plain RMSNorm, no +1):
  q/k/v_proj (attn_in) ..... AWQ fold into input_layernorm (alpha searched, 0 always scored) + METHOD
  o_proj (o_in) ............ METHOD (no fold partner)
  gate/up_proj (mlp_in) .... AWQ fold into post_attention_layernorm + METHOD
  down_proj (mlp_down_in) .. METHOD (no fold partner)
lm_head: METHOD on the final-norm-output Hessian (model.norm is not folded). embed_tokens: RTN (an embedding row's
groups are independent of token frequency, so an imatrix weighting cannot change its fit).
AWQ: s = awq_norm(sqrt(diag H), alpha) rounded to powers of two, so n' = bf16(n / s) and W * s are exact exponent
shifts and the fold is bit-exact; proven per site (n'_c W'_:c == n_c W_:c) and the norm must actually move when
alpha > 0 (a fold that did nothing would pass the invariant vacuously). GPTQ / imatrix run on W' under H' = H / s s^T.
METHOD
  gptq     column-sequential GPTQ, block 128, natural column order, g64 grid from mx.quantize on the error-updated
           group (ornt.gptq_batch); damp 0.01 * mean(diag), ladder x10..x1000. Kept only if its H-weighted error is
           below the imatrix fit's on the same H (in-sample guard: it cannot detect overfitting, the held-out A/B does).
  imatrix  per-group activation-weighted range search, weights v = diag(H'): mx.quantize's own grid plus min/max
           shrunk by CAND, every candidate scored on its REALIZED bf16 scale / bias; lowest weighted error per group.
  rtn      mx.quantize.
Every packed tensor passes an integer round trip (dequantize with scale 1 / bias 0 returns the codes exactly).
Output <out>/L##.safetensors, <out>/head.safetensors in HF / mlx_lm key names (packed uint32 .weight, bf16 .scales /
.biases, bf16 norms), metadata {"bits", "norms", "awq"}; <out>/report.json. Resumable per file; atomic writes.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ornt.encode_affine import BF16Source, GS, awq_norm as _awq_norm, gptq_batch, hinv_chol, pack  # noqa: E402

SRC = Path(os.environ.get("JANG_SOURCE", "./model"))
CAL = Path(os.environ.get("JANG_WORK", "./work")) / "calib"
CAND = (1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85)


def awq_scale(sx, alpha):
    s = _awq_norm(sx, alpha)
    return np.exp2(np.round(np.log2(s)))


def fold_plain(n0, s):
    n_new = np.asarray(mx.array((n0 / s).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32), np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_eff = n0 / n_new
    bad = ~(np.isfinite(s_eff) & (s_eff > 0))
    return np.where(bad, 1.0, s_eff), np.where(bad, n0, n_new)


def rtn(W, bits):
    q, s, b = mx.quantize(W.astype(mx.bfloat16), group_size=GS, bits=bits)
    return q, s, b


def deq(q, s, b, bits):
    return mx.dequantize(q, s, b, group_size=GS, bits=bits).astype(mx.float32)


def herr(D, Hm):
    return float(mx.sum((D @ Hm) * D).item())


def check_pack(P, codes, bits):
    N, K = codes.shape
    one = mx.ones((N, K // GS), dtype=mx.bfloat16); zero = mx.zeros((N, K // GS), dtype=mx.bfloat16)
    rt = mx.dequantize(P, one, zero, group_size=GS, bits=bits)
    ok = bool(mx.array_equal(rt.astype(mx.float32), codes.astype(mx.float32)).item())
    assert ok, "MLX packing round trip failed"


def imatrix_fit(W, v, bits):
    """W (N, K) float32 (bf16-representable), v (K,) >= 0 -> packed, scales bf16, biases bf16, codes."""
    N, K = W.shape; G = K // GS; maxq = 2 ** bits - 1
    w = W.reshape(N, G, GS)
    vv = mx.array((v / max(float(np.mean(v)), 1e-30)).astype(np.float32)).reshape(1, G, GS)
    q0, s0, b0 = rtn(W, bits)
    best_s = s0.astype(mx.float32); best_b = b0.astype(mx.float32)
    dq = deq(q0, s0, b0, bits).reshape(N, G, GS)
    best = mx.sum(vv * (w - dq) ** 2, axis=-1)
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


class HinvCache:
    def __init__(self, d, damp=0.01):
        self.d = Path(d) if d else None; self.damp = damp
        if self.d:
            self.d.mkdir(parents=True, exist_ok=True)

    def get(self, key, H):
        f = self.d / f"{key}.npy" if self.d else None
        if f is not None and f.exists():
            U = np.load(f); return U, json.loads((self.d / f"{key}.json").read_text())
        U, _, dmp, dead = hinv_chol(H, damp=self.damp)
        if U is None:
            return None, {"damp": None, "dead": dead}
        U = U.astype(np.float32); info = {"damp": dmp, "dead": dead}
        if f is not None:
            tmp = self.d / f".{key}.tmp.npy"; np.save(tmp, U); tmp.replace(f)
            (self.d / f"{key}.json").write_text(json.dumps(info))
        return U, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=("gptq", "imatrix", "rtn"), required=True)
    ap.add_argument("--awq-grid", default="0,0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--only", default="")
    ap.add_argument("--hinv-cache", default=str(Path(os.environ.get("JANG_WORK", "./work")) / "hinv"))
    ap.add_argument("--damp", type=float, default=0.01, help="GPTQ damping as a fraction of mean(diag H); ladder x10..x1000 above it")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    mx.set_cache_limit(4 * 2 ** 30)
    plan = json.loads(Path(a.plan).read_text())
    grid = [float(x) for x in a.awq_grid.split(",")] if a.awq_grid else []
    assert not grid or 0.0 in grid
    only = set(a.only.split(",")) if a.only else None
    src = BF16Source(SRC); NL = src.cfg["num_hidden_layers"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    repf = out / "report.json"; rep = json.loads(repf.read_text()) if repf.exists() else {}
    rep["_run"] = {"plan": a.plan, "plan_sha256": hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(),
                   "method": a.method, "damp": a.damp, "awq_grid": grid, "group_size": GS, "awq_scales": "power of two (bit-exact fold)"}
    hdir = a.hinv_cache if a.damp == 0.01 else f"{a.hinv_cache}_d{a.damp:g}"      # factors depend on the damping
    cache = HinvCache(hdir if a.method == "gptq" else "", a.damp)
    t0 = time.time()

    def save(fname, tens, bits, norms, extra):
        tmp = out / f".{fname}.tmp.safetensors"
        mx.save_safetensors(str(tmp), tens, metadata={"bits": json.dumps(bits), "norms": json.dumps(sorted(norms)),
                                                      **{k: json.dumps(v) for k, v in extra.items()}})
        tmp.replace(out / fname); repf.write_text(json.dumps(rep, indent=1))

    def encode(tens, bits, mods, H, ukey):
        """mods: list of (key, W float32 already AWQ-scaled). Shares one H (and one GPTQ factor) across mods."""
        Hm = mx.array(H.astype(np.float32)); v = np.diag(H).copy()
        U = None; uinfo = {}
        if a.method == "gptq":
            U, uinfo = cache.get(ukey, H)
        by_bits = {}
        for key, W in mods:
            by_bits.setdefault(plan[key], []).append((key, W))
        for b, group in sorted(by_bits.items()):
            res = {}
            for key, W in group:
                q, s, z = rtn(W, b); e_rtn = herr(deq(q, s, z, b) - W, Hm)
                base = max(herr(W, Hm), 1e-30)
                r = {"bits": b, "rel_err_H_rtn": (e_rtn / base) ** 0.5}
                if a.method == "rtn":
                    res[key] = (q, s, z, r | {"method": "rtn"}); continue
                P, S, B = imatrix_fit(W, v, b); e_im = herr(deq(P, S, B, b) - W, Hm)
                r["rel_err_H_imatrix"] = (e_im / base) ** 0.5
                res[key] = (P, S, B, r | {"method": "imatrix"}, e_im, base)
            if a.method == "gptq":
                if U is None:
                    for key in res:
                        res[key][3]["method"] = "imatrix (H indefinite after damping ladder)"
                else:
                    Wst = mx.concatenate([W for _, W in group], axis=0)
                    Q, S, B = gptq_batch(Wst[None], mx.array(U)[None], b)
                    Q, S, B = Q[0], S[0].astype(mx.bfloat16), B[0].astype(mx.bfloat16)
                    P = pack(Q, b); mx.eval(P, S, B); check_pack(P, Q, b)
                    o = 0
                    for key, W in group:
                        n = W.shape[0]
                        Pk, Sk, Bk = P[o:o + n], S[o:o + n], B[o:o + n]; o += n
                        e_g = herr(deq(Pk, Sk, Bk, b) - W, Hm)
                        Pi, Si, Bi, r, e_im, base = res[key]
                        r.update({"rel_err_H_gptq": (e_g / base) ** 0.5, "damp": uinfo.get("damp"), "dead": uinfo.get("dead")})
                        if np.isfinite(e_g) and e_g < e_im:
                            res[key] = (Pk, Sk, Bk, r | {"method": "gptq"}, e_g, base)
                        else:
                            r["method"] = "imatrix (gptq not better in-sample)"
            for key, val in res.items():
                P, S, B, r = val[:4]
                tens.update({key + ".weight": P, key + ".scales": S, key + ".biases": B}); bits[key] = b
                rep[key] = r
                print(f"  {key} {b}-bit {r['method']} rel-H rtn {r['rel_err_H_rtn']:.5f}"
                      + (f" im {r['rel_err_H_imatrix']:.5f}" if "rel_err_H_imatrix" in r else "")
                      + (f" gptq {r['rel_err_H_gptq']:.5f}" if "rel_err_H_gptq" in r else ""), flush=True)
            mx.clear_cache()

    def fold_group(tens, norms, extra, hp, g, mods, norm_key, H, L):
        Ws = {m: src.get(hp + m + ".weight").astype(mx.float32) for m in mods}
        n0 = np.asarray(src.get(hp + norm_key).astype(mx.float32), np.float64)
        al, s_eff, n_new = 0.0, None, n0
        if grid:
            sx = np.sqrt(np.maximum(np.diag(H), 0))
            errs = {}
            for alpha in sorted(set(grid)):
                if alpha == 0:
                    se, n2 = np.ones_like(sx), n0
                else:
                    se, n2 = fold_plain(n0, awq_scale(sx, alpha))
                Ht = mx.array((H / np.outer(se, se)).astype(np.float32)); sm = mx.array(se.astype(np.float32))[None, :]
                tot = 0.0
                for m, W in Ws.items():
                    Wt = W * sm; q, s, z = rtn(Wt, plan[hp + m]); tot += herr(deq(q, s, z, plan[hp + m]) - Wt, Ht)
                errs[alpha] = (tot, se, n2)
            al = min(grid, key=lambda x: errs[x][0])
            if al > 0:
                s_eff, n_new = errs[al][1], errs[al][2]
            extra.setdefault("awq", {})[g] = {"alpha": al, "rel_rtn_err_vs_no_awq": errs[al][0] / max(errs[0.0][0], 1e-30)}
        out_mods = []
        if s_eff is not None:
            sm = mx.array(s_eff.astype(np.float32))[None, :]
            nb = mx.array(n_new.astype(np.float32)).astype(mx.bfloat16)
            moved = float(np.mean(s_eff != 1.0))
            worst = 0.0
            for m, W in Ws.items():
                Wf = (W * sm).astype(mx.bfloat16).astype(mx.float32)
                # fold proof: the norm-times-column product is unchanged (bit-exact with power-of-two scales)
                lhs = Wf * nb.astype(mx.float32)[None, :]; rhs = W * mx.array(n0.astype(np.float32))[None, :]
                dev = float(mx.max(mx.abs(lhs - rhs)).item()) / max(float(mx.max(mx.abs(rhs)).item()), 1e-30)
                assert dev <= 1e-6, f"L{L} {m}: fold changed n*W (rel {dev:.3g})"
                worst = max(worst, dev)
                out_mods.append((hp + m, Wf))
            assert moved > 0, f"L{L} {g}: alpha {al} but no channel moved"
            extra["awq"][g].update({"channels_moved": moved, "fold_max_rel_dev": worst})
            tens[hp + norm_key] = nb; norms.append(hp + norm_key)
            H = H / np.outer(s_eff, s_eff)
        else:
            tens[hp + norm_key] = src.get(hp + norm_key)
            out_mods = [(hp + m, W) for m, W in Ws.items()]
        print(f"  AWQ L{L:02d} {g}: alpha {al}", flush=True)
        return out_mods, H, al

    for L in range(NL):
        fname = f"L{L:02d}.safetensors"
        if (out / fname).exists() or (only is not None and str(L) not in only):
            continue
        tl = time.time()
        hp = f"model.layers.{L}."
        Hs = mx.load(str(CAL / f"dense/{fname}"))
        Hf = lambda g: np.asarray(Hs[f"{g}.H"]).astype(np.float64)  # noqa: E731
        tens, bits, norms, extra = {}, {}, [], {}
        mods, H, al = fold_group(tens, norms, extra, hp, "attn_in", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                                 "input_layernorm.weight", Hf("attn_in"), L)
        encode(tens, bits, mods, H, f"L{L:02d}_attn_in_a{al}")
        encode(tens, bits, [(hp + "self_attn.o_proj", src.get(hp + "self_attn.o_proj.weight").astype(mx.float32))], Hf("o_in"), f"L{L:02d}_o_in")
        mods, H, al = fold_group(tens, norms, extra, hp, "mlp_in", ["mlp.gate_proj", "mlp.up_proj"],
                                 "post_attention_layernorm.weight", Hf("mlp_in"), L)
        encode(tens, bits, mods, H, f"L{L:02d}_mlp_in_a{al}")
        del mods, H
        encode(tens, bits, [(hp + "mlp.down_proj", src.get(hp + "mlp.down_proj.weight").astype(mx.float32))], Hf("mlp_down_in"), f"L{L:02d}_mlp_down_in")
        if extra.get("awq"):
            rep[f"awq:L{L:02d}"] = extra["awq"]
        save(fname, tens, bits, norms, {"awq": extra.get("awq", {})})
        del Hs, tens; mx.clear_cache()
        print(f"L{L:02d} done {time.time() - tl:.0f}s total {(time.time() - t0) / 60:.1f} min", flush=True)
    if not (out / "head.safetensors").exists() and (only is None or "head" in only):
        tens, bits = {}, {}
        Hh = mx.load(str(CAL / "dense/head.safetensors"))
        encode(tens, bits, [("lm_head", src.get("lm_head.weight").astype(mx.float32))], np.asarray(Hh["head.H"]).astype(np.float64), "head")
        b = plan["model.embed_tokens"]
        q, s, z = rtn(src.get("model.embed_tokens.weight"), b)
        tens.update({"model.embed_tokens.weight": q, "model.embed_tokens.scales": s, "model.embed_tokens.biases": z})
        bits["model.embed_tokens"] = b; rep["model.embed_tokens"] = {"bits": b, "method": "rtn"}
        tens["model.norm.weight"] = src.get("model.norm.weight")
        save("head.safetensors", tens, bits, [], {})
    print(f"ENCODE DONE {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
