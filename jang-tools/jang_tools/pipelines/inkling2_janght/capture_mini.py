"""Inkling-2-Mini expert statistics capture (stage 4) — INTERNAL, 2026-11-20.

One forward per corpus row (chunked prefill through the real runtime cache), hooks on every MoE call. Statistics are
kept PER (layer, pass): the loop layers 6-17 run 3 passes with the same weights and a different input distribution in
each, so each pass gets its own accumulators (merge later if the A/B says pooled is as good).

Per (layer, pass, expert), router-w^2 weighted (playbook section 5.2/5.3):
  gate/up input x [H]:     S_gu = sum w^2 (x-c)(x-c)^T, d_gu = sum w^2 (x-c), c_gu (provisional mean), w2, cnt
  down input h = act(up(x), gate(x)) [I]:  S_dn, d_dn, c_dn likewise
  -> uncentered sum w^2 x x^T = S + c d^T + d c^T + w2 c c^T ;  mean = c + d / w2
Centering on a provisional per-expert mean (set from that expert's first rows) keeps fp32 accumulation exact when the
inputs are dominated by a constant vector (N0.5 lesson). Held-out rows (`set == ref`): a reservoir of up to
--reservoir x rows (bf16) + their router weights per (layer, pass, expert), never mixed into S.

Accumulation uses mx.segmented_mm over expert-sorted rows (exact with MLX_ENABLE_TF32=0, checked 2026-11-20).
Memory: S_gu is E*H*H*4 = 2.72 GB per (layer, pass) -> shard the layer range (--layers 0-11 / 12-23).

  MLX_ENABLE_TF32=0 python capture_mini.py --model SRC --corpus corpus.jsonl [--corpus traces.jsonl ...] \
      --layers 0-11 --out calib/cap --chunk 2040
  python capture_mini.py --selftest         # tiny fixture model, fp64 numpy ground truth
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

F32 = mx.float32


class Acc:
    def __init__(self, E: int, D: int):
        self.S = mx.zeros((E, D, D), F32)
        self.d = mx.zeros((E, D), F32)
        self.c = mx.zeros((E, D), F32)
        self.has_c = np.zeros(E, bool)
        self.w2 = np.zeros(E, np.float64)
        self.cnt = np.zeros(E, np.int64)

    def add(self, X: mx.array, eid: np.ndarray, ww: mx.array, seg_np: np.ndarray):
        """X [M, D] fp32 rows sorted by expert eid [M]; ww [M] = w^2; seg_np [E, 2] row ranges."""
        new = [e for e in np.nonzero((seg_np[:, 1] > seg_np[:, 0]) & ~self.has_c)[0]]
        if new:  # provisional mean = this batch's weighted mean for experts seen for the first time
            cs = []
            for e in new:
                a, b = seg_np[e]
                xe, we = X[a:b], ww[a:b]
                cs.append(mx.sum(xe * we[:, None], axis=0) / mx.maximum(mx.sum(we), 1e-30))
            self.c[mx.array(np.array(new, np.int32))] = mx.stack(cs)
            self.has_c[new] = True
        Xc = X - self.c[mx.array(eid.astype(np.int32))]
        Xw = Xc * ww[:, None]
        seg = mx.array(seg_np.astype(np.int32))
        self.S = self.S + mx.segmented_mm(Xw.T, Xc, seg)
        self.d = self.d + mx.segmented_mm(ww[None, :], Xc, seg)[:, 0, :]
        w2 = np.array(ww.astype(F32), np.float64)
        np.add.at(self.w2, eid, w2)
        np.add.at(self.cnt, eid, 1)

    def arrays(self, p: str) -> dict:
        return {f"{p}S": self.S, f"{p}d": self.d, f"{p}c": self.c,
                f"{p}w2": mx.array(self.w2.astype(np.float32)), f"{p}cnt": mx.array(self.cnt.astype(np.int32))}


class Reservoir:
    def __init__(self, E: int, cap: int, seed: int):
        self.cap, self.rng = cap, np.random.default_rng(seed)
        self.x = [[] for _ in range(E)]
        self.w = [[] for _ in range(E)]
        self.seen = np.zeros(E, np.int64)

    def add(self, X: np.ndarray, eid: np.ndarray, w: np.ndarray):
        for e in np.unique(eid):
            rows = np.nonzero(eid == e)[0]
            for r in rows:  # classic reservoir sampling, per expert
                self.seen[e] += 1
                # .copy(): X[r] is a VIEW that pins the whole batch array (2026-11-21 OOM: ~2.5 GB per held-out row)
                if len(self.x[e]) < self.cap:
                    self.x[e].append(X[r].copy()); self.w[e].append(float(w[r]))
                else:
                    j = self.rng.integers(0, self.seen[e])
                    if j < self.cap:
                        self.x[e][j] = X[r].copy(); self.w[e][j] = float(w[r])


class Capture:
    """Patches Inkling2MoE.__call__; tags the loop pass by counting calls per layer within one forward."""

    def __init__(self, model, layers: set, reservoir: int):
        from jang_tools.inkling2 import model as M
        self.M, self.model, self.layers = M, model, layers
        a = model.args
        self.E, self.H, self.I = a.n_routed_experts, a.hidden_size, a.moe_intermediate_size
        self.npass = {i: (a.loop_num_passes if a.is_loop_layer(i) else 1) for i in range(a.num_hidden_layers)}
        self.acc_gu, self.acc_dn, self.res = {}, {}, {}
        self.calls = {}
        self.mode = "calib"
        self.reservoir = reservoir
        self.row_weight = 1.0      # per-row multiplier on router w^2 (vision rows: capture_vis_mini)
        moe_to_layer = {id(L.mlp): i for i, L in enumerate(model.model.layers)}
        cap = self
        orig = M.Inkling2MoE.__call__

        def hooked(moe, x):
            i = moe_to_layer.get(id(moe))
            if i is not None:
                p = cap.calls.get(i, 0)
                cap.calls[i] = p + 1
                if i in cap.layers:
                    cap.record(moe, x, i, p % cap.npass[i])
            return orig(moe, x)

        M.Inkling2MoE.__call__ = hooked
        self._orig = orig

    def new_forward(self):
        self.calls = {}

    def record(self, moe, x, i, p):
        H = self.H
        flat = x.reshape(-1, H)
        _, inds, w = moe.gate(flat)                                   # same router call as the real forward
        N, k = inds.shape
        e_flat = inds.reshape(-1)
        order = mx.argsort(e_flat)
        eid = np.array(e_flat[order]).astype(np.int64)
        rows = order // k
        Xs = flat[rows].astype(F32)                                   # [M, H] sorted by expert
        ws = w.reshape(-1)[order].astype(F32)
        counts = np.bincount(eid, minlength=self.E)
        ends = np.cumsum(counts); seg_np = np.stack([ends - counts, ends], 1)
        sm = moe.switch_mlp
        # reshape, NOT [:, None, :] / expand_dims: MLX 0.31.2 gather_mm(sorted_indices=True) returns garbage on
        # an expand-dims view (even after mx.contiguous); reshape is correct on 0.31.2 and 0.32.4 (checked 2026-11-20)
        xin = Xs.astype(flat.dtype).reshape(Xs.shape[0], 1, H)
        idx = mx.array(eid.astype(np.uint32))
        up = sm.up_proj(xin, idx, sorted_indices=True)
        gate = sm.gate_proj(xin, idx, sorted_indices=True)
        Hd = sm.activation(up, gate).astype(F32)[:, 0, :]             # [M, I] = down_proj input
        key = (i, p)
        if self.mode == "calib":
            if key not in self.acc_gu:
                self.acc_gu[key], self.acc_dn[key] = Acc(self.E, H), Acc(self.E, self.I)
            ww = ws * ws * self.row_weight
            self.acc_gu[key].add(Xs, eid, ww, seg_np)
            self.acc_dn[key].add(Hd, eid, ww, seg_np)
            g, dd = self.acc_gu[key], self.acc_dn[key]
            mx.eval(g.S, g.d, dd.S, dd.d)
        elif self.reservoir > 0:
            if key not in self.res:
                self.res[key] = (Reservoir(self.E, self.reservoir, 1000 * i + p),
                                 Reservoir(self.E, self.reservoir, 1000 * i + p + 500))
            xs = np.array(Xs.astype(mx.bfloat16).view(mx.uint16)); hs = np.array(Hd.astype(mx.bfloat16).view(mx.uint16))
            wn = np.array(ws)
            self.res[key][0].add(xs, eid, wn); self.res[key][1].add(hs, eid, wn)

    def save_calib(self, out: Path, meta: dict):
        """Written as soon as the calib phase ends, so a held-out-phase failure cannot lose it."""
        out.mkdir(parents=True, exist_ok=True)
        for key in sorted(self.acc_gu):
            i, p = key
            arrs = {**self.acc_gu[key].arrays("gu_"), **self.acc_dn[key].arrays("dn_")}
            mx.save_safetensors(str(out / f"L{i:02d}_p{p}.safetensors"), arrs,
                                metadata={"layer": str(i), "pass": str(p), "set": "calib"})
        (out / "CALIB.json").write_text(json.dumps(meta, indent=1))

    def save_ref(self, out: Path, meta: dict):
        out.mkdir(parents=True, exist_ok=True)
        for key, (rx, rh) in sorted(self.res.items()):
            i, p = key
            arrs = {}
            for e in range(self.E):
                if rx.x[e]:
                    arrs[f"x.{e}"] = mx.array(np.stack(rx.x[e])).view(mx.bfloat16)
                    arrs[f"h.{e}"] = mx.array(np.stack(rh.x[e])).view(mx.bfloat16)
                    arrs[f"w.{e}"] = mx.array(np.array(rx.w[e], np.float32))
            mx.save_safetensors(str(out / f"R{i:02d}_p{p}.safetensors"), arrs,
                                metadata={"layer": str(i), "pass": str(p), "set": "ref",
                                          "seen": json.dumps(rx.seen.tolist())})
        (out / "CAPTURE.json").write_text(json.dumps(meta, indent=1))


def mem_gib():
    import resource
    return mx.get_active_memory() / 2 ** 30, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30  # macOS: bytes


def forward_row(model, ids, chunk, cap):
    cap.new_forward()
    cache = model.make_cache()
    for s in range(0, len(ids), chunk):
        cap.new_forward()  # pass counting is per forward call (each chunk calls every loop layer 3x)
        h = model.model(mx.array([ids[s:s + chunk]]), cache)
        mx.eval(h)


def save_ckpt(cap, out: Path, rows_done: int, tok_done: int, base: dict):
    """Calib-phase checkpoint (exact): S/d/c f32 + w2 f64 / cnt / has_c per (layer, pass). Atomic: ckpt.new -> ckpt."""
    import shutil
    new, cur = out / "ckpt.new", out / "ckpt"
    shutil.rmtree(new, ignore_errors=True); new.mkdir(parents=True)
    for (i, p), g in cap.acc_gu.items():
        dn = cap.acc_dn[(i, p)]
        mx.save_safetensors(str(new / f"L{i:02d}_p{p}.safetensors"),
                            {"gu_S": g.S, "gu_d": g.d, "gu_c": g.c, "dn_S": dn.S, "dn_d": dn.d, "dn_c": dn.c})
        np.savez(new / f"L{i:02d}_p{p}.npz", gu_w2=g.w2, gu_cnt=g.cnt, gu_has=g.has_c, dn_w2=dn.w2, dn_cnt=dn.cnt, dn_has=dn.has_c)
    (new / "CKPT.json").write_text(json.dumps({**base, "rows_done": rows_done, "tok_done": tok_done}, indent=1))
    shutil.rmtree(cur, ignore_errors=True); new.replace(cur)


def load_ckpt(cap, out: Path, base: dict):
    ck = out / "ckpt" / "CKPT.json"
    if not ck.exists():
        return 0, 0
    meta = json.loads(ck.read_text())
    for k in ("model", "corpus", "layers", "chunk", "expert_dtype"):
        if meta[k] != base[k]:
            raise SystemExit(f"checkpoint written with {k}={meta[k]!r}, now {base[k]!r}")
    for f in sorted((out / "ckpt").glob("L*_p*.safetensors")):
        i, p = int(f.name[1:3]), int(f.name.split("_p")[1].split(".")[0])
        t = mx.load(str(f)); z = np.load(f.with_suffix(".npz"))
        g, dn = Acc(cap.E, cap.H), Acc(cap.E, cap.I)
        g.S, g.d, g.c, dn.S, dn.d, dn.c = t["gu_S"], t["gu_d"], t["gu_c"], t["dn_S"], t["dn_d"], t["dn_c"]
        g.w2, g.cnt, g.has_c = z["gu_w2"], z["gu_cnt"], z["gu_has"].astype(bool)
        dn.w2, dn.cnt, dn.has_c = z["dn_w2"], z["dn_cnt"], z["dn_has"].astype(bool)
        mx.eval(g.S, dn.S)
        cap.acc_gu[(i, p)], cap.acc_dn[(i, p)] = g, dn
    print(f"resume from checkpoint: {meta['rows_done']} calib rows, {len(cap.acc_gu)} layer-pass accumulators", flush=True)
    return meta["rows_done"], meta["tok_done"]


def parse_layers(s, n):
    if s in (None, "all"):
        return set(range(n))
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def rows_of(paths, sets, max_rows):
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if r.get("set") not in sets:
                    continue
                ids = r.get("ids")
                if "gen_ids" in r:   # native trace rows: prompt + generation
                    ids = r["prompt_ids"] + r["gen_ids"] if "prompt_ids" in r else r["ids"] + r["gen_ids"]
                yield r["id"], r["set"], ids
                max_rows -= 1
                if max_rows == 0:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--corpus", action="append", default=[])
    ap.add_argument("--layers", default="all"); ap.add_argument("--out")
    ap.add_argument("--chunk", type=int, default=2040)
    ap.add_argument("--reservoir", type=int, default=512)
    ap.add_argument("--max-rows", type=int, default=-1)
    ap.add_argument("--expert-dtype", default="native32", choices=["native32", "float32", "bfloat16"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=400, help="calib rows between checkpoints (0 = off)")
    a = ap.parse_args()
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        print("WARNING: MLX_ENABLE_TF32 is not 0: fp32 statistics will carry TF32 error (~1e-3)", flush=True)
    if a.selftest:
        sys.exit(selftest())
    from jang_tools.inkling2.load import load_inkling2
    t0 = time.time()
    if a.expert_dtype == "native32":
        # same mode as the native traces: experts in their native NVFP4 / MXFP8 format (lossless, MLX >= 0.32),
        # fp32 activations and non-expert params (batched == single gate passed in this mode)
        model, _ = load_inkling2(a.model, load_vision=False, native_experts=True, dtype=None, verbose=False)
        model.set_dtype(mx.float32)
    else:
        model, _ = load_inkling2(a.model, load_vision=False, expert_dtype=getattr(mx, a.expert_dtype))
    mx.set_cache_limit(16 << 30)
    layers = parse_layers(a.layers, model.args.num_hidden_layers)
    cap = Capture(model, layers, a.reservoir)
    out = Path(a.out)
    n_tok, n_rows = {"calib": 0, "ref": 0}, {"calib": 0, "ref": 0}
    base = {"model": a.model, "corpus": a.corpus, "layers": sorted(layers), "chunk": a.chunk,
            "reservoir": a.reservoir, "expert_dtype": a.expert_dtype, "weighting": "router w^2",
            "centering": "provisional per-expert mean"}
    done = json.loads((out / "CALIB.json").read_text()) if (out / "CALIB.json").exists() else None
    if done is not None:  # resume: calib statistics already on disk; must be the same capture
        for k in ("model", "corpus", "layers", "chunk", "expert_dtype"):
            if done[k] != base[k]:
                raise SystemExit(f"{out}/CALIB.json was written with {k}={done[k]!r}, now {base[k]!r}")
        n_tok["calib"], n_rows["calib"] = done["tokens"]["calib"], done["rows"]["calib"]
        print(f"resume: calib statistics on disk ({n_rows['calib']} rows), held-out phase only", flush=True)
    skip = 0
    if done is None:
        skip, n_tok["calib"] = load_ckpt(cap, out, base); n_rows["calib"] = skip
    for st in ("calib", "ref"):
        if st == "calib" and done is not None:
            continue
        cap.mode = st
        t_st, tok_st = time.time(), 0
        for j, (rid, s, ids) in enumerate(rows_of(a.corpus, {st}, a.max_rows)):
            if st == "calib" and j < skip:
                continue
            forward_row(model, ids, a.chunk, cap)
            n_tok[st] += len(ids); n_rows[st] += 1; tok_st += len(ids)
            if st == "calib" and a.ckpt_every and n_rows[st] % a.ckpt_every == 0:
                tc = time.time(); save_ckpt(cap, out, n_rows[st], n_tok[st], base)
                print(f"checkpoint at {n_rows[st]} calib rows ({time.time()-tc:.0f}s)", flush=True)
                if os.environ.get("CAPTURE_TEST_STOP_AFTER_CKPT") == "1":
                    sys.exit(3)
            if n_rows[st] % 50 == 0:
                el = time.time() - t0; act, peak = mem_gib()
                print(f"{st} rows {n_rows[st]} tok {n_tok[st]} {tok_st/max(time.time()-t_st,1):.0f} tok/s "
                      f"elapsed {el/60:.1f} min; MLX active {act:.1f} GiB, peak RSS {peak:.1f} GiB", flush=True)
        if st == "calib":
            cap.save_calib(out, {**base, "rows": dict(n_rows), "tokens": dict(n_tok), "seconds": time.time() - t0})
            print(f"calib statistics saved ({len(cap.acc_gu)} layer-pass files)", flush=True)
            cap.acc_gu.clear(); cap.acc_dn.clear()   # free ~3.4 GB per (layer, pass) before the held-out phase
            import shutil; shutil.rmtree(out / "ckpt", ignore_errors=True)
    cap.save_ref(out, {**base, "rows": n_rows, "tokens": n_tok, "seconds": time.time() - t0})
    print(json.dumps({"rows": n_rows, "tokens": n_tok, "minutes": (time.time() - t0) / 60}), flush=True)


def selftest() -> int:
    """Tiny loop fixture model (tests/fixtures/inkling2/reference_loop.npz): capture vs an fp64 numpy recompute
    from the SAME router decisions and expert weights; a constant-dominated input control; and a pass-tag control."""
    root = Path(__file__).resolve()
    sys.path.insert(0, "/path/to/jang-tools")
    from mlx.utils import tree_unflatten
    from jang_tools.inkling2 import Model, ModelArgs
    fx = Path("/path/to/reference_loop.npz")
    ref = np.load(fx)
    meta = json.loads(bytes(ref["config_json"]).decode())
    m = Model(ModelArgs.from_dict(meta)); m.expert_dtype = F32
    sw = m.sanitize({k[2:]: mx.array(ref[k]) for k in ref.files if k.startswith("w/")})
    for k in [k for k in sw if k.startswith("mtp_drafter.")]:
        m.mtp_drafter[k[len("mtp_drafter."):]] = sw.pop(k)
    m.update(tree_unflatten(list(sw.items()))); m.eval(); mx.eval(m.parameters())
    a = m.args
    cap = Capture(m, set(range(a.num_hidden_layers)), 4)
    # ground truth: record raw (x, inds, w) per (layer, pass) with an independent hook layer
    raw = {}
    M = cap.M
    inner = M.Inkling2MoE.__call__
    def spy(moe, x):
        i = [j for j, L in enumerate(m.model.layers) if L.mlp is moe][0]
        flat = x.reshape(-1, a.hidden_size)
        _, inds, w = moe.gate(flat)
        raw.setdefault(i, []).append((np.array(flat.astype(F32), np.float64), np.array(inds), np.array(w, np.float64)))
        return inner(moe, x)
    M.Inkling2MoE.__call__ = spy
    rng = np.random.default_rng(0)
    seqs = [rng.integers(0, a.vocab_size, size=n).tolist() for n in (37, 53)]
    for s in seqs:
        forward_row(m, s, 23, cap)   # 23 does not divide 37 / 53: chunked path with carried cache
    # held-out reservoir: rows must be owned copies (a view pins its whole batch array -> unbounded memory)
    M.Inkling2MoE.__call__ = inner   # capture hook only: the fp64 spy (ground truth) covers the calib rows
    cap.mode = "ref"
    for s in seqs:
        forward_row(m, s, 23, cap)
    cap.mode = "calib"
    views = [(k, e) for k, (rx, rh) in cap.res.items() for R in (rx, rh) for e in range(len(R.x)) for v in R.x[e]
             if v.base is not None]
    nres = sum(len(v) for rx, rh in cap.res.values() for v in rx.x)
    M.Inkling2MoE.__call__ = cap._orig
    fails = []
    if nres == 0:
        fails.append("reservoir control: no held-out rows recorded")
    if views:
        fails.append(f"reservoir holds {len(views)} views (pins batch arrays)")
    for i, lst in raw.items():
        npass = cap.npass[i]
        for p in range(npass):
            calls = lst[p::npass]
            X = np.concatenate([c[0] for c in calls]); ind = np.concatenate([c[1] for c in calls])
            W = np.concatenate([c[2] for c in calls])
            g = cap.acc_gu[(i, p)]
            S = np.array(g.S, np.float64); d = np.array(g.d, np.float64); c = np.array(g.c, np.float64)
            for e in range(a.n_routed_experts):
                r, kk = np.nonzero(ind == e)
                if not len(r):
                    continue
                x = X[r]; w2 = W[r, kk] ** 2
                U = (x * w2[:, None]).T @ x
                Ucap = S[e] + np.outer(c[e], d[e]) + np.outer(d[e], c[e]) + g.w2[e] * np.outer(c[e], c[e])
                err = np.abs(Ucap - U).max() / max(np.abs(U).max(), 1e-30)
                if err > 2e-5 or abs(g.w2[e] - w2.sum()) > 1e-5 * w2.sum() or g.cnt[e] != len(r):
                    fails.append(f"L{i}p{p}e{e} err {err:.2e} cnt {g.cnt[e]} vs {len(r)}")
    # down-proj input: independent fp64 recompute h = softcap(g,4)*sigmoid(g)*softcap(u,25) from the raw weights
    def sc(v, cap_):
        return np.tanh(v / cap_) * cap_
    for i, lst in raw.items():
        npass = cap.npass[i]
        sm = m.model.layers[i].mlp.switch_mlp
        Wg = np.array(sm.gate_proj.weight.astype(F32), np.float64); Wu = np.array(sm.up_proj.weight.astype(F32), np.float64)
        for p in range(npass):
            calls = lst[p::npass]
            X = np.concatenate([c[0] for c in calls]); ind = np.concatenate([c[1] for c in calls])
            W = np.concatenate([c[2] for c in calls])
            g = cap.acc_dn[(i, p)]
            S = np.array(g.S, np.float64); d = np.array(g.d, np.float64); c = np.array(g.c, np.float64)
            for e in range(a.n_routed_experts):
                r, kk = np.nonzero(ind == e)
                if not len(r):
                    continue
                gg = X[r] @ Wg[e].T; uu = X[r] @ Wu[e].T
                hh = sc(gg, a.mlp_gate_softcap) / (1 + np.exp(-gg)) * sc(uu, a.mlp_up_softcap)
                w2 = W[r, kk] ** 2
                U = (hh * w2[:, None]).T @ hh
                Ucap = S[e] + np.outer(c[e], d[e]) + np.outer(d[e], c[e]) + g.w2[e] * np.outer(c[e], c[e])
                err = np.abs(Ucap - U).max() / max(np.abs(U).max(), 1e-30)
                if err > 5e-5:
                    fails.append(f"dn L{i}p{p}e{e} err {err:.2e}")
    # pass tags: loop layers must have npass accumulators with DIFFERENT statistics, others exactly one
    for i in range(a.num_hidden_layers):
        keys = [k for k in cap.acc_gu if k[0] == i]
        if len(keys) != cap.npass[i]:
            fails.append(f"layer {i}: {len(keys)} pass accumulators, expected {cap.npass[i]}")
    loop = [i for i in range(a.num_hidden_layers) if cap.npass[i] > 1]
    if loop:
        s0 = np.array(cap.acc_gu[(loop[0], 0)].S); s1 = np.array(cap.acc_gu[(loop[0], 1)].S)
        if np.allclose(s0, s1):
            fails.append("control: loop passes 0 and 1 have identical statistics (pass tags not separating)")
    # constant-dominated control: centering must keep fp32 accumulation accurate
    acc = Acc(1, 64)
    base = rng.normal(size=64) * 100.0
    tot = np.zeros((64, 64))
    for _ in range(50):
        x = base + rng.normal(size=(400, 64)) * 1e-2
        acc.add(mx.array(x.astype(np.float32)), np.zeros(400, np.int64), mx.ones((400,)), np.array([[0, 400]]))
        tot += x.astype(np.float32).astype(np.float64).T @ x.astype(np.float32).astype(np.float64)
    mean = tot / 20000.0
    S = np.array(acc.S[0], np.float64); d = np.array(acc.d[0], np.float64); c = np.array(acc.c[0], np.float64)
    cov_cap = (S - np.outer(d, d) / acc.w2[0]) / acc.w2[0]
    xs = None
    true_cov = mean - np.outer(np.array(acc.c[0], np.float64) + d / acc.w2[0], np.array(acc.c[0], np.float64) + d / acc.w2[0])
    rel = np.abs(np.diag(cov_cap) - 1e-4).max() / 1e-4
    print(f"constant-dominated control: captured var {np.diag(cov_cap).mean():.3e} (true 1.000e-04), max rel dev {rel:.3f}")
    if rel > 0.2:
        fails.append(f"centered covariance off by {rel:.2f} on a constant-dominated input")
    print("FAIL" if fails else "PASS", fails[:10], f"({len(fails)} failures)")
    return 1 if fails else 0


if __name__ == "__main__":
    main()
