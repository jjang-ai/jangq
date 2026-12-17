"""Layer-outer calibration capture for DSV4.1-Flash-1017 with SOURCE-EXACT weights (INTERNAL, 2026-10-24, local-mac).

All corpus rows advance one layer at a time. Their hyper-connection states live in SSD state files (ping-pong, pread/pwrite + F_NOCACHE). Each
row keeps its own layer caches + Shared state (compressed KV, indexer keys, top-k, candidates), so the release's
cross-layer KV / index / candidate sharing is exact. Per layer:
  - experts: w^2-weighted per-expert statistics of the gate/up input x (ffn_norm output) and of the down input
    h = silu(gate)*up (pre routing weight), with a per-expert provisional shift (no fp32 cancellation). Written in the
    capture-v3 / n05 HessStore schema: rows, wsum, {gu,dn}_{mean,diag,tri(int16 corr),top_idx,top_rows}.
  - held-out rows: routed expert ids (frozen-routing evals).
  - layers 37..39 (DSpark targets): mean-over-hc input hidden of the rows flagged for DSpark.
After layer 39: final hc_pre -> norm -> head. Calib rows give head-input x^2 sums (imatrix) and NLL. Held-out rows give
top-K log-probs + logsumexp + argmax (the reference for KL / top-1).
Statistics use only `set == calib` tokens at positions >= stats_from. Resumable per layer (state files + done markers).

  MLX_ENABLE_TF32=0 python -m dsv41t.capture --src ~/dsv41/src/DeepSeek-V4.1-Flash-1017 \
      --corpus ~/dsv41/corpus/corpus_v41_janght.jsonl --out ~/dsv41/capture
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
import types
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn

from dsv41t import srcmodel as SM  # noqa: F401  (patches the port before any class is built)
import jang_tools.dsv41.model as M
from jang_tools.dsv41.engram import EngramLayout, NgramHasher, open_engram_tables

NTOP, TRI_SCALE, TOPK_LOGITS = 32, 32767.0, 128


# ----------------------------------------------------------------------------------------------- disk I/O
class StateFile:
    """[N, *row] bf16/uint16 rows on disk via pread/pwrite with F_NOCACHE (memmap dirty pages of 70 GB state files
    pushed the 128 GB Mac into the compressor: memguard kill 2026-10-24 15:15)."""

    def __init__(self, path, n, row_shape, create=False):
        import fcntl
        self.row = int(np.prod(row_shape)) * 2; self.shape = tuple(row_shape)
        flags = os.O_RDWR | (os.O_CREAT if create else 0)
        self.fd = os.open(str(path), flags, 0o644)
        if create:
            os.ftruncate(self.fd, n * self.row)
        fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)

    def read(self, ranges):
        tot = sum(n for _, n in ranges)
        buf = np.empty((tot, *self.shape), np.uint16); mv = memoryview(buf.reshape(-1).view(np.uint8)); o = 0
        for lo, n in ranges:
            want = n * self.row; got = 0
            while got < want:
                k = os.preadv(self.fd, [mv[o + got:o + want]], lo * self.row + got)
                assert k > 0, "short read"; got += k
            o += want
        return buf

    def write(self, ranges, arr):
        mv = memoryview(np.ascontiguousarray(arr).reshape(-1).view(np.uint8)); o = 0
        for lo, n in ranges:
            want = n * self.row; got = 0
            while got < want:
                got += os.pwritev(self.fd, [mv[o + got:o + want]], lo * self.row + got)
            o += want

    def close(self):
        os.fsync(self.fd); os.close(self.fd)


class StreamST:
    """Safetensors written tensor-region by tensor-region (no in-RAM copy of the 12 GB Hessian file)."""

    DT = {np.dtype("float32"): "F32", np.dtype("float64"): "F64", np.dtype("int16"): "I16", np.dtype("int32"): "I32"}

    def __init__(self, path, spec):
        import struct
        hdr, off = {}, 0
        self.off = {}
        for name, (dt, shape) in spec.items():
            nb = int(np.prod(shape)) * np.dtype(dt).itemsize
            hdr[name] = {"dtype": self.DT[np.dtype(dt)], "shape": list(shape), "data_offsets": [off, off + nb]}
            self.off[name] = (off, np.dtype(dt), tuple(shape)); off += nb
        h = json.dumps(hdr).encode(); h += b" " * (-len(h) % 8)
        self.base = 8 + len(h)
        self.fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.write(self.fd, struct.pack("<Q", len(h)) + h); os.ftruncate(self.fd, self.base + off)

    def put(self, name, arr, index=None):
        """Whole tensor, or row `index` of its leading axis."""
        o, dt, shape = self.off[name]
        a = np.ascontiguousarray(arr, dtype=dt)
        if index is not None:
            o += index * int(np.prod(shape[1:])) * dt.itemsize
        mv = memoryview(a.reshape(-1).view(np.uint8)); got = 0
        while got < len(mv):
            got += os.pwrite(self.fd, mv[got:], self.base + o + got)

    def close(self):
        os.fsync(self.fd); os.close(self.fd)



class PreadEngram:
    """Engram table lookups by threaded pread of exactly the needed rows (F_NOCACHE). The release port's memmap gather
    maps every touched 16 KB page of the 98 GB tables into the process; at capture scale (millions of distinct rows per
    layer) that drove the 128 GB Mac into the compressor (memguard kill 2026-10-24 15:27)."""

    def __init__(self, table):
        import fcntl
        from concurrent.futures import ThreadPoolExecutor
        self.t = table
        self.fd = os.open(table.rows.filename, os.O_RDONLY); fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
        self.pool = ThreadPoolExecutor(48)

    def lookup(self, ids):
        from jang_tools.dsv41.st_io import e8m0_to_float
        t = self.t
        flat = ids.reshape(-1); uniq, inv = np.unique(flat, return_inverse=True)
        rows = np.empty((len(uniq), t.dim), np.uint8); scs = np.empty((len(uniq), t.sdim), np.uint8)
        parts = np.array_split(np.arange(len(uniq)), max(1, min(192, len(uniq) // 256)))

        def job(ix):
            for k in ix:
                r = int(uniq[k])
                os.preadv(self.fd, [rows[k]], t.w_off + r * t.dim); os.preadv(self.fd, [scs[k]], t.s_off + r * t.sdim)
        list(self.pool.map(job, parts))
        vals = mx.from_fp8(mx.array(rows), dtype=mx.float32).reshape(len(uniq), -1, t.block) * e8m0_to_float(mx.array(scs))[..., None]
        vals = vals.reshape(len(uniq), t.dim).astype(mx.bfloat16)
        return vals[mx.array(inv.reshape(-1).astype(np.int32))].reshape(*ids.shape, t.dim)

# ----------------------------------------------------------------------------------------------- statistics
class ExpertStats:
    """Per-expert shifted second moments for one input space (D = 5120 gate/up or 2304 down)."""

    def __init__(self, E, D):
        self.E, self.D = E, D
        self.S = [None] * E          # sum w2 (x-c)(x-c)^T  f32
        self.m = [None] * E          # sum w2 (x-c)
        self.c = [None] * E          # provisional shift (first chunk's weighted mean)
        self.W = np.zeros(E)         # sum w2
        self.R = np.zeros(E)         # rows with w2 > 0

    def add(self, e, X, w2):
        """X [n, D] f32 rows routed to expert e, w2 [n] f32 (0 for masked tokens)."""
        if self.c[e] is None:
            sw = mx.sum(w2)
            self.c[e] = mx.sum(X * w2[:, None], axis=0) / mx.maximum(sw, 1e-30)
            self.S[e] = mx.zeros((self.D, self.D), mx.float32)
            self.m[e] = mx.zeros((self.D,), mx.float32)
        Xc = X - self.c[e][None]
        Xw = Xc * mx.sqrt(w2)[:, None]
        self.S[e] = mx.addmm(self.S[e], Xw.T, Xw)
        self.m[e] = self.m[e] + mx.sum(Xc * w2[:, None], axis=0)

    def arrays(self):
        return [a for a in self.S + self.m + self.c if a is not None]

    def finalize(self, prefix, st: "StreamST", iu_flat: mx.array):
        """Per expert -> capture-v3 rows {prefix}_{mean,diag,tri,top_idx,top_rows}, streamed into `st`."""
        E, D = self.E, self.D
        for e in range(E):
            if self.S[e] is None or self.W[e] <= 0:
                st.put(f"{prefix}_mean", np.zeros(D, np.float32), e); st.put(f"{prefix}_diag", np.zeros(D, np.float32), e)
                st.put(f"{prefix}_tri", np.zeros(D * (D + 1) // 2, np.int16), e)
                st.put(f"{prefix}_top_idx", np.arange(NTOP, dtype=np.int32), e); st.put(f"{prefix}_top_rows", np.zeros((NTOP, D), np.float32), e)
                continue
            W = float(self.W[e])
            mu_c = self.m[e] / W
            cov = self.S[e] / W - mu_c[:, None] * mu_c[None, :]
            cov = (cov + cov.T) * 0.5
            d = mx.maximum(mx.diagonal(cov), 0.0)
            s = mx.sqrt(mx.maximum(d, 1e-30))
            corr = mx.clip(cov / (s[:, None] * s[None, :]), -1.0, 1.0)
            t = mx.round(mx.take(corr.reshape(-1), iu_flat) * TRI_SCALE).astype(mx.int16)
            top = mx.argsort(-d)[:NTOP].astype(mx.int32)
            rows = mx.take(cov, top, axis=0)
            mean = self.c[e] + mu_c
            mx.eval(t, top, rows, d, mean)
            st.put(f"{prefix}_mean", np.array(mean), e); st.put(f"{prefix}_diag", np.array(d), e)
            st.put(f"{prefix}_tri", np.array(t), e); st.put(f"{prefix}_top_idx", np.array(top), e)
            st.put(f"{prefix}_top_rows", np.array(rows), e)
            self.S[e] = None; self.m[e] = None
            del cov, corr, t, rows


def hess_spec(E, D, I):
    sp = {"rows": (np.float64, (E,)), "wsum": (np.float64, (E,))}
    for p, n in (("gu", D), ("dn", I)):
        sp.update({f"{p}_mean": (np.float32, (E, n)), f"{p}_diag": (np.float32, (E, n)), f"{p}_tri": (np.int16, (E, n * (n + 1) // 2)),
                   f"{p}_top_idx": (np.int32, (E, NTOP)), f"{p}_top_rows": (np.float32, (E, NTOP, n))})
    return sp


def moe_capture(self, x, image_mask=None):
    """jang_tools.dsv41.model.Block.moe + statistics (self._cap = dict(mask, gu, dn, route) or None)."""
    B, S, D = x.shape
    xf = x.reshape(-1, D)
    g = self.ffn.gate
    scores = mx.sqrt(nn.softplus(xf.astype(mx.float32) @ g.weight.astype(mx.float32).T))
    bias = g.bias if image_mask is None else mx.where(image_mask.reshape(-1, 1), g.bias_vl, g.bias)
    idx = mx.argpartition(-(scores + bias), kth=self.topk - 1, axis=-1)[:, : self.topk]
    w = mx.take_along_axis(scores, idx, axis=-1)
    if self.norm_topk and self.topk > 1:
        w = w / (mx.sum(w, -1, keepdims=True) + 1e-20)
    w = w * self.route_scale
    sw = self.ffn.experts
    n = xf.shape[0]
    flat = idx.reshape(-1)
    order = mx.argsort(flat)
    inv = mx.argsort(order)
    tok = order // self.topk
    xe = xf[tok][:, None, :]
    e_idx = flat[order]
    gate = sw.gate_proj(xe, e_idx, True).astype(mx.float32)
    up = sw.up_proj(xe, e_idx, True).astype(mx.float32)
    lim = self.swiglu_limit
    if lim > 0:
        up = mx.clip(up, -lim, lim)
        gate = mx.minimum(gate, lim)
    hu = nn.silu(gate) * up                                   # [Nk,1,F] down input before the routing weight
    ws = w.reshape(-1)[order]
    h = hu * ws[:, None, None]
    cap = getattr(self, "_cap", None)
    if cap is not None:
        if cap.route is not None:
            cap.route.append(idx.astype(mx.int16))
        if cap.mask is not None:
            w2 = (ws * cap.mask[tok]) ** 2
            mx.eval(e_idx, w2, hu)
            ei = np.array(e_idx)
            cnt = np.bincount(ei, minlength=sw.gate_proj.weight.shape[0])
            off = np.concatenate([[0], np.cumsum(cnt)])
            w2n = np.array(w2)
            X = xe.reshape(-1, D).astype(mx.float32); Hd = hu.reshape(-1, hu.shape[-1])
            for e in np.nonzero(cnt)[0]:
                a, b = int(off[e]), int(off[e + 1])
                ww = float(w2n[a:b].sum())
                if ww <= 0:
                    continue
                cap.gu.add(int(e), X[a:b], w2[a:b]); cap.dn.add(int(e), Hd[a:b], w2[a:b])
                cap.gu.W[e] += ww; cap.dn.W[e] += ww
                nz = int((w2n[a:b] > 0).sum()); cap.gu.R[e] += nz; cap.dn.R[e] += nz
    y = sw.down_proj(h.astype(mx.bfloat16), e_idx, True).astype(mx.float32)
    y = y[inv].reshape(n, self.topk, D)
    y = mx.sum(y, axis=1)
    se = self.ffn.shared_experts
    sg = se.w1(xf).astype(mx.float32)
    su = se.w3(xf).astype(mx.float32)
    if lim > 0:
        su = mx.clip(su, -lim, lim)
        sg = mx.minimum(sg, lim)
    y = y + se.w2((nn.silu(sg) * su).astype(mx.bfloat16)).astype(mx.float32)
    return y.astype(x.dtype).reshape(B, S, D)


# ----------------------------------------------------------------------------------------------- rows
class Cap:
    """Hook state for moe_capture (a plain object: nn.Module would treat a dict attribute as parameters)."""

    def __init__(self, route=None, mask=None, gu=None, dn=None):
        self.route, self.mask, self.gu, self.dn = route, mask, gu, dn


class Row:
    __slots__ = ("i", "ids", "types", "images", "set", "stats_from", "lo", "n", "caches", "shared", "hashes",
                 "dspark", "domain", "mh_lo")

    def __init__(self, i, ids, types_, images, set_, stats_from, domain):
        self.i, self.ids, self.types, self.images = i, ids, types_, images
        self.set, self.stats_from, self.domain = set_, stats_from, domain
        self.caches = self.shared = self.hashes = None
        self.n, self.lo = len(ids), 0
        self.dspark = False
        self.mh_lo = -1


def load_rows(path, va, limit=None, only=None):
    from jang_tools.dsv41.vision import prepare_vl_inputs
    rows = []
    for k, line in enumerate(open(path)):
        r = json.loads(line)
        if only and r["set"] not in only:
            continue
        ids, types_, images = list(r["ids"]), None, None
        if r.get("images"):
            paths = [im["path"] for im in sorted(r["images"], key=lambda z: z["index"])]
            ids, types_, images = prepare_vl_inputs(ids, paths, va)
        rows.append(Row(k, np.asarray(ids, np.int64), None if types_ is None else np.asarray(types_, np.int8),
                        images, r["set"], int(r.get("stats_from", 0)), r.get("domain", "?")))
        if limit and len(rows) >= limit:
            break
    return rows


def chunks_of(rows, chunk_tok):
    """Same-set row groups of <= chunk_tok tokens (long rows alone), similar lengths together."""
    out = []
    for st in ("calib", "ref"):
        rs = sorted([r for r in rows if r.set == st], key=lambda r: -r.n)
        cur, tot = [], 0
        for r in rs:
            if cur and tot + r.n > chunk_tok:
                out.append(cur); cur, tot = [], 0
            cur.append(r); tot += r.n
        if cur:
            out.append(cur)
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--corpus", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0-39", help="layers that collect expert statistics")
    ap.add_argument("--upto", type=int, default=39, help="run the stack through this layer (39 = full, + head)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk-tok", type=int, default=16384)
    ap.add_argument("--no-stats", action="store_true", help="forward only (smoke / reference logits)")
    ap.add_argument("--dspark-frac", type=float, default=0.35, help="fraction of calib rows whose layer-37..39 inputs are saved")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "run with MLX_ENABLE_TF32=0"
    mx.set_cache_limit(4 * 2**30)
    out = Path(a.out).expanduser(); (out / "hess").mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True)
    src = SM.Source(a.src)
    cfg = json.loads((Path(a.src).expanduser() / "config.json").read_text()); text = cfg["text_config"]
    args = M.Args.from_config(text); layout = EngramLayout.from_config(text)
    lo, hi = (int(x) for x in a.layers.split("-"))
    t0 = time.time()

    # rows + images ----------------------------------------------------------------------------------------------
    from jang_tools.dsv41.vision import VisionArgs
    va = VisionArgs.from_config(cfg)
    rows = load_rows(a.corpus, va, a.limit or None)
    pos = 0
    rng = np.random.default_rng(20261024)
    mh_n = 0
    for r in rows:
        r.lo, r.n = pos, len(r.ids); pos += r.n
        r.dspark = r.set == "ref" or rng.random() < a.dspark_frac
        if r.dspark:
            r.mh_lo = mh_n; mh_n += r.n
    N = pos
    meta = {"n_rows": len(rows), "n_tok": N, "n_calib_tok": int(sum(r.n for r in rows if r.set == "calib")),
            "n_ref_tok": int(sum(r.n for r in rows if r.set == "ref")), "mh_tok": mh_n,
            "rows": [{"i": r.i, "lo": r.lo, "n": r.n, "set": r.set, "domain": r.domain, "stats_from": r.stats_from,
                      "dspark": r.dspark, "mh_lo": r.mh_lo, "vl": r.images is not None} for r in rows]}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"rows {len(rows)} tokens {N} (calib {meta['n_calib_tok']} ref {meta['n_ref_tok']}) dspark-saved {mh_n}", flush=True)
    D, HC = args.hidden_size, args.hc_mult
    # embeddings in their own file (never overwritten, so a replay can start again); layer L writes buffer L % 2
    hemb, pemb = out / "h_emb.bin", out / "pre_emb.npy"
    hfile = [out / "h_a.bin", out / "h_b.bin"]
    pfile = [out / "pre_a.npy", out / "pre_b.npy"]
    mhf = StateFile(out / "mh.bin", max(mh_n, 1), (3, D), create=not (out / "mh.bin").exists())
    tgt = tuple(text["dspark_target_layer_ids"])

    # state at the input of layer `lo`: embedding (+ images) when starting from scratch
    start_file = out / "state_in_L00.json"
    if not start_file.exists():
        emb = SM.load_embed(src)
        H = StateFile(hemb, N, (HC, D), create=True)
        vis = None
        for r in rows:
            h = emb(mx.array(r.ids.astype(np.int32)))[None]
            if r.images:
                if vis is None:
                    vis = SM.load_vision(src, cfg)
                _, vit, al, ex = vis
                h = splice_images(h, r, vit, al, ex)
            h = mx.repeat(h[:, :, None, :], HC, axis=2)
            mx.eval(h)
            H.write([(r.lo, r.n)], np.array(h[0].view(mx.uint16)))
        H.close(); del H, emb, vis; mx.clear_cache()
        pre = np.zeros((N, HC), np.float32); pre[:, 0] = 1.0
        np.save(pemb, pre)
        start_file.write_text(json.dumps({"n_tok": N}))
        print(f"embedded {N} tokens {time.time()-t0:.0f}s", flush=True)
    assert json.loads(start_file.read_text())["n_tok"] == N, "corpus changed since the embedding pass"

    # engram hashes (CPU, once)
    hasher = NgramHasher(text, layout, Path(a.src).expanduser() / "tokenizer.json")
    tables = {k: PreadEngram(v) for k, v in open_engram_tables(Path(a.src).expanduser(), layout.layer_ids).items()}
    for r in rows:
        keep = None if r.types is None else (r.types < 0)
        r.hashes, _ = hasher.hash(r.ids, 0, np.zeros(0, np.int64), keep)
    print(f"hashed {time.time()-t0:.0f}s", flush=True)

    # per-row caches + Shared state cannot be restored mid-stack: every run replays the stack from layer 0 and computes
    # statistics only for layers in --layers whose file does not exist yet (resume = forward-only replay up to there)
    for r in rows:
        r.caches = [M.LayerCache() for _ in range(args.num_hidden_layers)]
        r.shared = M.Shared()
    chunks = chunks_of(rows, a.chunk_tok)
    iu = {d: mx.array(np.ravel_multi_index(np.triu_indices(d), (d, d)).astype(np.uint32)) for d in (D, args.moe_intermediate_size)}

    for L in range(0, a.upto + 1):
        tl = time.time()
        blk = SM.load_block(src, args, layout, L)
        bad = SM.check_exact(src, blk, L) if L in (0, 1, 2, 20) else []
        assert not bad, (L, bad)
        blk.moe = types.MethodType(moe_capture, blk)
        do_stats = not a.no_stats and L >= lo and not (out / "hess" / f"L{L:02d}.safetensors").exists()
        stats = None if not do_stats else {"gu": ExpertStats(args.n_routed_experts, D),
                                          "dn": ExpertStats(args.n_routed_experts, args.moe_intermediate_size)}
        fin, pin = (hemb, pemb) if L == 0 else (hfile[(L - 1) % 2], pfile[(L - 1) % 2])
        fout, pout = hfile[L % 2], pfile[L % 2]
        Hin = StateFile(fin, N, (HC, D))
        Hout = StateFile(fout, N, (HC, D), create=not fout.exists())
        Pin = np.load(pin); Pout = np.zeros_like(Pin)
        route = {}
        for ch in chunks:
            idx = np.concatenate([np.arange(r.lo, r.lo + r.n) for r in ch]); rng_ = [(r.lo, r.n) for r in ch]
            x = mx.array(Hin.read(rng_)).view(mx.bfloat16)[None]                             # [1,n,hc,D]
            pre = mx.array(Pin[idx])[None]
            segs, off = [], 0
            for r in ch:
                s = M.Seg(off, r.n, 0, r.caches); s.shared = r.shared; segs.append(s); off += r.n
            vl = any(r.types is not None for r in ch)
            tt = np.concatenate([r.types if r.types is not None else np.full(r.n, -1, np.int8) for r in ch]) if vl else None
            image_mask = None if tt is None else mx.array((tt >= 0)[None])
            if L in layout.layer_ids:
                j = layout.layer_ids.index(L)
                hs = np.concatenate([r.hashes[:, j] for r in ch])
                er = tables[L].lookup(hs)[None]
                x = blk.engram(x, er, None if tt is None else mx.array((tt < 0)[None].astype(np.float32)))
            if L in tgt:
                k = tgt.index(L); mh = mx.mean(x.astype(mx.float32), axis=2).astype(mx.bfloat16)[0]
                mx.eval(mh); mhn = np.array(mh.view(mx.uint16)); o2 = 0
                for r in ch:
                    if r.dspark:
                        cur_ = mhf.read([(r.mh_lo, r.n)]); cur_[:, k] = mhn[o2:o2 + r.n]; mhf.write([(r.mh_lo, r.n)], cur_)
                    o2 += r.n
            cap = Cap(route=[] if ch[0].set == "ref" else None)
            if stats is not None and ch[0].set == "calib":
                m = np.concatenate([(np.arange(r.n) >= r.stats_from).astype(np.float32) for r in ch])
                cap.mask, cap.gu, cap.dn = mx.array(m), stats["gu"], stats["dn"]
            blk._cap = cap
            y, pmix = blk(x, segs, pre, image_mask)
            mx.eval(y, pmix, *(stats["gu"].arrays() + stats["dn"].arrays() if cap.mask is not None else []))
            Hout.write(rng_, np.array(y[0].view(mx.uint16))); Pout[idx] = np.array(pmix[0])
            if cap.route:
                rt = np.array(mx.concatenate(cap.route, axis=0)); o2 = 0
                for r in ch:
                    route[r.i] = rt[o2:o2 + r.n]; o2 += r.n
            for r in ch:                                   # within-layer cache state is not needed later
                c = r.caches[L]; c.window = None; c.pend_kv = None; c.pend_score = None
        Hout.close(); Hin.close(); np.save(pout, Pout); del Hin, Hout
        if route:
            np.savez(out / "hess" / f"route_L{L:02d}.npz", **{str(k): v for k, v in route.items()})
        if stats is not None:
            tmp = out / "hess" / f".L{L:02d}.tmp.safetensors"
            st = StreamST(tmp, hess_spec(args.n_routed_experts, D, args.moe_intermediate_size))
            st.put("rows", stats["gu"].R.astype(np.float64)); st.put("wsum", stats["gu"].W.astype(np.float64))
            stats["gu"].finalize("gu", st, iu[D]); stats["dn"].finalize("dn", st, iu[args.moe_intermediate_size])
            st.close(); tmp.replace(out / "hess" / f"L{L:02d}.safetensors")
            rr = stats["gu"].R
            info = {"layer": L, "min_rows": float(rr.min()), "median_rows": float(np.median(rr)), "zero": int((rr == 0).sum()),
                    "seconds": time.time() - tl}
            (out / "hess" / f"L{L:02d}.json").write_text(json.dumps(info))
        if L in args.kv_source_layer_ids:                    # older kv-source pools are dead once a newer source exists
            for k_old in [k for k in args.kv_source_layer_ids if k < L]:
                for r in rows:
                    r.caches[k_old].compress_kv = M.GrowBuffer(); r.caches[k_old].index_k = M.GrowBuffer()
        blk.moe = None; blk._cap = None                    # break the block <-> bound-method cycle (else every layer leaks)
        del blk, stats; gc.collect(); mx.clear_cache()
        print(f"L{L} done {time.time()-tl:.0f}s  total {(time.time()-t0)/60:.1f} min", flush=True)
    mhf.close()

    if a.upto == args.num_hidden_layers - 1:
        final_head(out, rows, chunks, hfile[a.upto % 2], pfile[a.upto % 2], N, HC, D, src, a.chunk_tok)
    print(f"CAPTURE_DONE {(time.time()-t0)/60:.1f} min", flush=True)


def splice_images(h, r, vit, al, ex):
    """Release merge_image_embeddings: image spans <- [image_start, features (+newline per row), image_end]."""
    from jang_tools.dsv41.vision import IMAGE, IMAGE_START, IMAGE_END
    for img in r.images:
        feats = al(vit(img.patches, img.n_vit_h, img.n_vit_w), img.n_vit_h, img.n_vit_w).astype(h.dtype)
        rows_, fi = [], 0
        for t in img.types:
            if t == IMAGE:
                rows_.append(feats[fi]); fi += 1
            elif t == IMAGE_START:
                rows_.append(ex["image_start"].astype(h.dtype))
            elif t == IMAGE_END:
                rows_.append(ex["image_end"].astype(h.dtype))
            else:
                rows_.append(ex["image_newline"].astype(h.dtype))
        assert fi == feats.shape[0], (fi, feats.shape)
        h[0, img.start:img.start + len(img.types)] = mx.stack(rows_, axis=0)
    return h


def final_head(out, rows, chunks, hf, pf, N, HC, D, src, chunk_tok):
    """hc_pre -> norm -> head over every row. Calib: head-input x^2 sums + NLL. Ref: top-K log-probs, lse, argmax."""
    norm, head = SM.load_head(src)
    H = StateFile(hf, N, (HC, D)); P = np.load(pf)
    x2 = mx.zeros((D,), mx.float32); nx = 0
    nll = {}; ref = {}
    for ch in chunks:
        idx = np.concatenate([np.arange(r.lo, r.lo + r.n) for r in ch])
        x = mx.array(H.read([(r.lo, r.n) for r in ch])).view(mx.bfloat16)[None]
        xh = norm(M.Block.hc_pre(x, mx.array(P[idx])[None]))[0]                   # [n, D] head input
        off = 0
        for r in ch:
            xi = xh[off:off + r.n]; off += r.n
            if r.set == "calib":
                m = mx.array((np.arange(r.n) >= r.stats_from).astype(np.float32))[:, None]
                x2 = x2 + mx.sum(xi.astype(mx.float32) ** 2 * m, axis=0); nx += int((np.arange(r.n) >= r.stats_from).sum())
            for c0 in range(0, r.n, 2048):
                lg = head(xi[c0:c0 + 2048]).astype(mx.float32)
                lse = mx.logsumexp(lg, axis=-1)
                tgt_ids = mx.array(r.ids[c0 + 1:c0 + 1 + lg.shape[0]].astype(np.int32))
                k = tgt_ids.shape[0]
                lp_t = mx.take_along_axis(lg[:k], tgt_ids[:, None], axis=-1)[:, 0] - lse[:k]
                if r.types is not None:      # targets inside an image span are not predictions
                    lp_t = mx.where(mx.array(r.types[c0 + 1:c0 + 1 + k] < 0), lp_t, mx.nan)
                if r.set == "ref":
                    top = mx.argpartition(-lg, kth=TOPK_LOGITS - 1, axis=-1)[:, :TOPK_LOGITS]
                    tl = mx.take_along_axis(lg, top, axis=-1) - lse[:, None]
                    am = mx.argmax(lg, axis=-1)
                    mx.eval(top, tl, am, lp_t)
                    d = ref.setdefault(r.i, {"top": [], "lp": [], "lse": [], "am": [], "nll": []})
                    d["top"].append(np.array(top.astype(mx.int32))); d["lp"].append(np.array(tl.astype(mx.float16)))
                    d["lse"].append(np.array(lse)); d["am"].append(np.array(am.astype(mx.int32))); d["nll"].append(-np.array(lp_t))
                else:
                    mx.eval(lp_t)
                    nll.setdefault(r.i, []).append(-np.array(lp_t))
        mx.eval(x2)
    np.save(out / "head_x2.npy", np.array(x2)); (out / "head_x2.json").write_text(json.dumps({"n": nx}))
    np.savez(out / "ref_logits.npz", **{f"{i}.{k}": np.concatenate(v[k]) for i, v in ref.items() for k in v})
    dom = {}
    for r in rows:
        v = np.concatenate(nll[r.i]) if r.i in nll else (np.concatenate(ref[r.i]["nll"]) if r.i in ref else None)
        if v is not None:
            v = v[np.isfinite(v)]
            d = dom.setdefault((r.set, r.domain), [0.0, 0]); d[0] += float(v.sum()); d[1] += len(v)
    rep = {f"{s}/{dm}": {"nll": t / max(n, 1), "ppl": float(np.exp(t / max(n, 1))), "tokens": n} for (s, dm), (t, n) in sorted(dom.items())}
    (out / "ref_nll.json").write_text(json.dumps(rep, indent=1))
    print("reference NLL by set/domain:", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
