"""Layer-outer calibration capture for MiniMax-M3.1-Flash with SOURCE-EXACT weights (INTERNAL, 2026-10-27, m5-max).

All corpus rows advance one decoder layer at a time; their hidden states live in two SSD state files (ping-pong,
pread / pwrite + F_NOCACHE). A row runs through a layer in chunks through that layer's own sparse cache (keys,
values, indexer keys), which matches a whole-row forward (02-RUNTIME-REBUILD R1: chunked prefill parity). Per MoE
layer (3..59), on calibration rows only:
  - gate / up input x (post_attention_layernorm output) and down input h = SwiGLU-OAI(up, gate) (before the routing
    weight), per expert, weighted by the routing weight^2 -> hess/L##.safetensors (capture-v3 schema, as DSV4.1).
Per layer (0..59), on calibration rows only, unweighted second moments of the always-on modules' inputs
(hess_trunk/L##.safetensors): attn_in (input_layernorm output: q / k / v / index_q / index_k), o_in (o_proj input),
mlp_in (post_attention_layernorm output: router + shared expert / dense MLP gate / up), dn_in (dense MLP or shared
expert down input); after layer 59 head_in (final norm output) -> hess_trunk/head.safetensors. They let the trunk /
head format A/B use Hessian-aware quantizers, not RTN only.
The capture forward of an MoE block, and of a dense MLP, must equal the module's own forward bit for bit on its first
chunk (fail closed).
After layer 59: final norm -> lm_head.
  - held-out rows: top-128 log-probs, logsumexp and argmax per position (the KL / top-1 reference);
  - calibration rows: NLL of the next token; head-input x^2 sums (imatrix for the head);
  - every row: M3.1's own adaptive decision at each assistant turn start, log P(<mm:think>) and log P(</mm:think>).
Resumable per layer (progress.json + per-layer Hessian files).

  MLX_ENABLE_TF32=0 python -m mm31t.capture --src ~/mm31f/src/MiniMax-M3.1-Flash --vmlx ~/mm31f/rt/vmlx_pkg \
      --corpus ~/mm31f/corpus/corpus_m31_janght.jsonl --out ~/mm31f/capture
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mm31t import layers as LY
from mm31t.store import ExpertStats, StateFile, StreamST, hess_spec, triu_flat

TOPK_LOGITS, THINK, SKIP = 128, 200059, 200060


class Cap:
    def __init__(self, gu=None, dn=None):
        self.gu, self.dn = gu, dn
        self.checked = False


class TrunkStats:
    """Unweighted second moments of named module inputs on calibration tokens (one 'expert' per input)."""

    def __init__(self, dims: dict):
        self.s = {k: ExpertStats(1, d) for k, d in dims.items()}

    def add(self, k, X):
        X2 = X.reshape(-1, X.shape[-1]).astype(mx.float32)
        n = X2.shape[0]
        st = self.s[k]
        st.add(0, X2, mx.ones((n,), mx.float32))
        st.W[0] += n; st.R[0] += n
        mx.eval(st.arrays())

    def write(self, path, iu):
        spec = {}
        for k, st in self.s.items():
            d = st.D
            spec.update({f"{k}_rows": (np.float64, (1,)), f"{k}_wsum": (np.float64, (1,)),
                         f"{k}_mean": (np.float32, (1, d)), f"{k}_diag": (np.float32, (1, d)),
                         f"{k}_tri": (np.int16, (1, d * (d + 1) // 2)), f"{k}_top_idx": (np.int32, (1, 32)),
                         f"{k}_top_rows": (np.float32, (1, 32, d))})
        tmp = path.with_name("." + path.name + ".tmp")
        out = StreamST(tmp, spec)
        for k, st in self.s.items():
            out.put(f"{k}_rows", st.R); out.put(f"{k}_wsum", st.W)
            st.finalize(k, out, iu(st.D))
        out.close(); tmp.replace(path)


def moe_forward(M, block, x, cap: Cap | None, trunk: TrunkStats | None = None):
    """SparseMoeBlock.__call__ with the expert inputs exposed (same ops, same order)."""
    from mlx_lm.models.deepseek_v3 import group_expert_select
    B, S, D = x.shape
    k = block.top_k
    inds, scores = group_expert_select(block.gate(x), block.e_score_correction_bias, k, 1, 1,
                                       block.routed_scaling_factor, block.norm_topk_prob)
    sw = block.switch_mlp
    xf = x.reshape(-1, D)
    n = xf.shape[0]
    flat = inds.reshape(-1)
    order = mx.argsort(flat)
    inv = mx.argsort(order)
    xe = xf[order // k][:, None, :]
    e_idx = flat[order]
    srt = flat.size >= 64          # SwitchGLU sorts at indices.size >= 64; unsorted below (same as the block)
    if srt:
        up = sw.up_proj(xe, e_idx, sorted_indices=True)
        gate = sw.gate_proj(xe, e_idx, sorted_indices=True)
        hu = M.swiglu(up, gate)
        y = sw.down_proj(hu, e_idx, sorted_indices=True)[inv].reshape(B, S, k, D)
    else:
        xq = mx.expand_dims(x, (-2, -3))
        up = sw.up_proj(xq, inds)
        gate = sw.gate_proj(xq, inds)
        hu_u = M.swiglu(up, gate)
        y = sw.down_proj(hu_u, inds).squeeze(-2)
        hu = hu_u.reshape(-1, 1, hu_u.shape[-1])[order]
    sh = block.shared_experts                     # SwiGLUOAIMLP.__call__, with its down input exposed
    hd = M.swiglu(sh.up_proj(x), sh.gate_proj(x), sh.alpha, sh.limit)
    if trunk is not None:
        trunk.add("dn_in", hd)
    out = ((y * scores[..., None]).sum(axis=-2) + sh.down_proj(hd)).astype(x.dtype)
    if cap is not None and cap.gu is not None:
        w2 = scores.reshape(-1)[order].astype(mx.float32) ** 2
        mx.eval(e_idx, w2, hu)
        cnt = np.bincount(np.array(e_idx), minlength=cap.gu.E)
        off = np.concatenate([[0], np.cumsum(cnt)])
        w2n = np.array(w2)
        X = xe.reshape(-1, D).astype(mx.float32)
        H = hu.reshape(-1, hu.shape[-1]).astype(mx.float32)
        for e in np.nonzero(cnt)[0]:
            a, b = int(off[e]), int(off[e + 1])
            ww = float(w2n[a:b].sum())
            if ww <= 0:
                continue
            cap.gu.add(int(e), X[a:b], w2[a:b]); cap.dn.add(int(e), H[a:b], w2[a:b])
            cap.gu.W[e] += ww; cap.dn.W[e] += ww
            cap.gu.R[e] += b - a; cap.dn.R[e] += b - a
        mx.eval(cap.gu.arrays() + cap.dn.arrays())
    return out


class _Rec(nn.Module):
    """Calls ``fn`` on the input, then the wrapped module (records o_proj's input)."""

    def __init__(self, inner, fn):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_fn", fn)

    def __call__(self, x):
        self._fn(x)
        return self.inner(x)


def layer_forward(M, layer, x, mask, cache, moe: bool, cap: Cap, stats: bool, trunk: TrunkStats | None = None):
    """DecoderLayer.__call__; on MoE layers through moe_forward (expert statistics when ``stats``); trunk input
    statistics when ``trunk``."""
    xa = layer.input_layernorm(x)
    attn = layer.self_attn
    if trunk is not None:
        trunk.add("attn_in", xa)
        o = attn.o_proj
        attn.o_proj = _Rec(o, lambda t: trunk.add("o_in", t))
        try:
            h = x + attn(xa, mask, cache)
        finally:
            attn.o_proj = o
    else:
        h = x + attn(xa, mask, cache)
    xn = layer.post_attention_layernorm(h)
    if trunk is not None:
        trunk.add("mlp_in", xn)
    if not moe:
        mlp = layer.mlp                            # SwiGLUOAIMLP.__call__, with its down input exposed
        hd = M.swiglu(mlp.up_proj(xn), mlp.gate_proj(xn), mlp.alpha, mlp.limit)
        if trunk is not None:
            trunk.add("dn_in", hd)
        m = mlp.down_proj(hd)
        if not cap.checked:      # fail closed: same as the module's own forward, bit for bit
            d = float(mx.max(mx.abs(m.astype(mx.float32) - mlp(xn).astype(mx.float32))))
            if d != 0.0:
                raise RuntimeError(f"capture dense MLP forward differs from the module's forward by {d}")
            cap.checked = True
        return h + m
    m = moe_forward(M, layer.mlp, xn, cap if stats else None, trunk)
    if not cap.checked:          # fail closed: the capture path must be the block's own forward, bit for bit
        ref = layer.mlp(xn)
        d = float(mx.max(mx.abs(m.astype(mx.float32) - ref.astype(mx.float32))))
        if d != 0.0:
            raise RuntimeError(f"capture MoE forward differs from the block's forward by {d}")
        cap.checked = True
    return h + m


def load_rows(path, limit=None):
    rows = [json.loads(l) for l in open(path)]
    rows.sort(key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    off = 0
    for r in rows:
        r["off"] = off
        off += r["n_tok"]
    return rows, off


TURN_HEAD = (200019, 1361, 10)  # ]~b] ai \n (checked against the source tokenizer)


def decisions(ids):
    """Positions p whose token is an assistant turn's first token (right after ']~b]ai\\n')."""
    return [p for p in range(3, len(ids)) if ids[p] in (THINK, SKIP) and tuple(ids[p - 3:p]) == TURN_HEAD]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--vmlx", required=True)
    ap.add_argument("--corpus", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int); ap.add_argument("--layers", type=int, help="stop after this many layers")
    ap.add_argument("--chunk", type=int, default=4000); ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--cache-limit-gb", type=float, default=8)
    a = ap.parse_args()
    mx.set_cache_limit(int(a.cache_limit_gb * 2**30))
    M, SF = LY.vmlx(a.vmlx)
    src = LY.Source(a.src)
    args = LY.model_args(M, src)
    out = Path(a.out).expanduser()
    (out / "hess").mkdir(parents=True, exist_ok=True)
    (out / "hess_trunk").mkdir(parents=True, exist_ok=True)
    rows, N = load_rows(a.corpus, a.limit)
    n_layers = args.num_hidden_layers if a.layers is None else min(a.layers, args.num_hidden_layers)
    D, I, E = args.hidden_size, args.intermediate_size, args.num_local_experts
    prog_path = out / "progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {"embedded": False, "layers_done": 0}
    if prog.get("rows") not in (None, len(rows)) or prog.get("tokens") not in (None, N):
        raise SystemExit("progress.json belongs to a different corpus / limit")
    prog.update(rows=len(rows), tokens=N)
    files = [StateFile(out / f"state_{i}.bin", N, (D,), create=not (out / f"state_{i}.bin").exists()) for i in (0, 1)]
    t0 = time.time()
    print(f"rows {len(rows)} tokens {N} layers {n_layers}", flush=True)

    if not prog["embedded"]:
        emb = LY.load_embed(src)
        for r in rows:
            h = emb[mx.array(r["ids"])]
            mx.eval(h)
            files[0].write(r["off"], np.array(mx.view(h, mx.uint16)))
        del emb
        prog["embedded"] = True
        prog_path.write_text(json.dumps(prog))
        print(f"embedded {time.time() - t0:.0f}s", flush=True)

    iu = {d: triu_flat(d) for d in (D, I)} if not a.no_stats else None
    iu_cache = {}

    def iu_of(d):
        if d not in iu_cache:
            iu_cache.clear(); iu_cache[d] = triu_flat(d)
        return iu_cache[d]
    HQ = args.num_attention_heads * args.head_dim
    for L in range(prog["layers_done"], n_layers):
        tl = time.time()
        fin, fout = files[L % 2], files[(L + 1) % 2]
        layer = LY.load_layer(M, SF, src, args, L)
        moe = args.is_moe(L)
        stats = moe and not a.no_stats and not (out / "hess" / f"L{L:02d}.safetensors").exists()
        cap = Cap(ExpertStats(E, D), ExpertStats(E, I)) if stats else Cap()
        tpath = out / "hess_trunk" / f"L{L:02d}.safetensors"
        trunk = (TrunkStats({"attn_in": D, "o_in": HQ, "mlp_in": D,
                             "dn_in": args.shared_intermediate_size if moe else args.dense_intermediate_size})
                 if not a.no_stats and not tpath.exists() else None)
        for r in rows:
            h = mx.view(mx.array(fin.read(r["off"], r["n_tok"])), mx.bfloat16)[None]
            cache = M.MiniMaxM3SparseCache() if args.is_sparse(L) else None
            parts, row_stats = [], stats and r["set"] == "calib"
            for s in range(0, r["n_tok"], a.chunk):
                x = h[:, s:s + a.chunk]
                y = layer_forward(M, layer, x, "causal" if x.shape[1] > 1 else None, cache, moe, cap, row_stats,
                                  trunk if r["set"] == "calib" else None)
                mx.eval(y)
                parts.append(y)
            y = mx.concatenate(parts, axis=1)[0]
            mx.eval(y)
            fout.write(r["off"], np.array(mx.view(y, mx.uint16)))
            del h, cache, parts, y
        if stats:
            tmp = out / "hess" / f".L{L:02d}.tmp.safetensors"
            st = StreamST(tmp, hess_spec(E, D, I))
            st.put("rows", cap.gu.R); st.put("wsum", cap.gu.W)
            cap.gu.finalize("gu", st, iu[D]); cap.dn.finalize("dn", st, iu[I])
            st.close(); tmp.replace(out / "hess" / f"L{L:02d}.safetensors")
        if trunk is not None:
            trunk.write(tpath, iu_of)
        del layer, cap, trunk
        gc.collect(); mx.clear_cache()
        prog["layers_done"] = L + 1
        prog_path.write_text(json.dumps(prog))
        print(f"L{L:02d} {'moe' if moe else 'dense'} {time.time() - tl:.0f}s  total {(time.time() - t0) / 60:.1f} min",
              flush=True)

    if n_layers < args.num_hidden_layers:
        print("stopped before the head (--layers)", flush=True)
        return
    head = LY.Head(M, src, args)
    fin = files[n_layers % 2]
    ref, nll, dec = {}, {}, []
    x2 = np.zeros(D, np.float64)
    head_stats = TrunkStats({"head_in": D}) if not a.no_stats else None
    for r in rows:
        h = mx.view(mx.array(fin.read(r["off"], r["n_tok"])), mx.bfloat16)
        ids = np.array(r["ids"])
        row_dec = decisions(r["ids"])
        top_i, top_lp, lse_all, amax, tok_lp = [], [], [], [], []
        for s in range(0, r["n_tok"], 1024):
            xn, logits = head(h[s:s + 1024])
            lf = logits.astype(mx.float32)
            lse = mx.logsumexp(lf, axis=-1, keepdims=True)
            lp = lf - lse
            if r["set"] == "ref":
                ti = mx.argpartition(-lp, kth=TOPK_LOGITS - 1, axis=-1)[:, :TOPK_LOGITS]
                tv = mx.take_along_axis(lp, ti, axis=-1)
                top_i.append(np.array(ti.astype(mx.int32))); top_lp.append(np.array(tv))
                lse_all.append(np.array(lse[:, 0])); amax.append(np.array(mx.argmax(lf, axis=-1).astype(mx.int32)))
            else:
                x2 += np.array(mx.sum(xn.astype(mx.float32) ** 2, axis=0)).astype(np.float64)
                if head_stats is not None:
                    head_stats.add("head_in", xn)
            nxt = ids[s + 1:s + 1 + lp.shape[0]]
            tok_lp.append(np.array(mx.take_along_axis(lp[: len(nxt)], mx.array(nxt)[:, None], axis=-1)[:, 0]))
            for p in row_dec:
                if s <= p - 1 < s + lp.shape[0]:
                    q = p - 1 - s
                    dec.append({"id": r["id"], "set": r["set"], "domain": r["domain"], "effort": r["effort"], "pos": p,
                                "actual": "think" if ids[p] == THINK else "skip",
                                "lp_think": float(lp[q, THINK]), "lp_skip": float(lp[q, SKIP])})
        nll[r["id"]] = float(-np.concatenate(tok_lp).mean()) if tok_lp else None
        if r["set"] == "ref":
            k = r["id"]
            ref[f"{k}|top_idx"] = np.concatenate(top_i); ref[f"{k}|top_lp"] = np.concatenate(top_lp).astype(np.float32)
            ref[f"{k}|lse"] = np.concatenate(lse_all); ref[f"{k}|argmax"] = np.concatenate(amax)
    np.savez(out / "ref_logits.npz", **ref)
    np.save(out / "head_x2.npy", x2)
    if head_stats is not None:
        head_stats.write(out / "hess_trunk" / "head.safetensors", iu_of)
    (out / "nll.json").write_text(json.dumps(nll))
    with open(out / "decisions.jsonl", "w") as f:
        for d in dec:
            f.write(json.dumps(d) + "\n")
    print(f"head done; total {(time.time() - t0) / 60:.1f} min; decisions {len(dec)}", flush=True)


if __name__ == "__main__":
    main()
