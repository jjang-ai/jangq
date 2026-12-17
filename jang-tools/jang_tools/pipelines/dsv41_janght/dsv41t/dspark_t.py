"""DSpark (3 MTP stages, 128 experts top-3) calibration capture and acceptance proxy (INTERNAL, 2026-10-24, m5-max).

Teacher-forced drafts at many frontiers c of a row at once.
- Inputs: the main hidden (mean over hc at the inputs of layers 37..39, saved by the capture in mh.bin) gives
  main_x = main_norm(main_proj(mh)). Each stage's window holds rope(kv_norm(wkv(main_x))) at every committed position.
- Drafting frontier c: block tokens [tok[c+1], noise x4] at positions c+1..c+5. Every block query attends to the last
  128 window positions (<= c) plus the 5 block positions (release DSparkBlock / jang_tools.dsv41.dspark).
- Last stage: head(norm(hc_pre)) + the Markov bias chain gives drafts d1..d5 for positions c+2..c+6.
- capture: w^2-weighted expert statistics of ONE stage per pass (calib rows) -> <out>/L{40+s}.safetensors (HessStore
  schema, E=128).
- accept: drafts vs the backbone's greedy argmax (ref rows; `am` from the capture's ref_logits or from an eval
  branch). Reports the accepted-prefix length distribution per domain, with experts from the source (mxfp4) or a
  JANGT stage dir (L40..L42).
Weights are source-exact: FP8 -> mxfp8, experts mxfp4 (or JANGT), control tensors BF16/F32.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.expanduser("~/dsv41/vmlx-v41-janght")); sys.path.insert(0, os.path.expanduser("~/dsv41/scripts"))
import jt_patch  # noqa: E402,F401
from dsv41t import srcmodel as SM  # noqa: E402
from dsv41t.capture import ExpertStats, StreamST, StateFile, hess_spec  # noqa: E402
import jang_tools.dsv41.model as M  # noqa: E402

BS, WIN = 5, 128


class Stage(nn.Module):
    def __init__(self, args, s, first, last, n_exp, src: SM.Source, expert_spec="mxfp4"):
        super().__init__()
        p = f"mtp.{s}"
        d, H = args.hidden_size, args.num_attention_heads
        self.H, self.hd, self.rd, self.G, self.R = H, args.head_dim, args.qk_rope_head_dim, args.o_groups, args.o_lora_rank
        self.topk = args.raw["dspark_num_experts_per_tok"]; self.route_scale = args.routed_scaling_factor
        self.norm_topk, self.lim = args.norm_topk_prob, args.swiglu_limit
        self.hc, self.iters, self.hc_eps, self.eps = args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps, args.rms_norm_eps
        self.rope = M.Rope(self.rd, M.yarn_inv_freq(self.rd, args.rope_theta, 0, 1, 0, 0))
        self.scale = self.hd ** -0.5

        def q8(name, i, o):
            m = nn.QuantizedLinear(i, o, bias=False, group_size=32, bits=8, mode="mxfp8")
            m.weight, m.scales = src.mxfp8(f"{p}.{name}"); return m

        def nrm(name, n):
            m = M.RMSNorm(n, args.rms_norm_eps); m.weight = src.plain(f"{p}.{name}.weight"); return m
        self.wq_a, self.wq_b = q8("attn.wq_a", d, args.q_lora_rank), q8("attn.wq_b", args.q_lora_rank, H * self.hd)
        self.wkv, self.wo_a, self.wo_b = q8("attn.wkv", d, self.hd), q8("attn.wo_a", H * self.hd // self.G, self.G * self.R), q8("attn.wo_b", self.G * self.R, d)
        self.q_norm, self.kv_norm = nrm("attn.q_norm", args.q_lora_rank), nrm("attn.kv_norm", self.hd)
        self.attn_norm, self.ffn_norm = nrm("attn_norm", d), nrm("ffn_norm", d)
        self.sink = src.plain(f"{p}.attn.attn_sink").astype(mx.float32)
        for k in ("attn", "ffn"):
            for leaf in ("fn", "base", "scale"):
                setattr(self, f"hc_{k}_{leaf}", src.plain(f"{p}.hc_{k}_{leaf}").astype(mx.float32))
        self.gate_w = src.plain(f"{p}.ffn.gate.weight"); self.gate_b = src.plain(f"{p}.ffn.gate.bias").astype(mx.float32)
        self.sw1, self.sw2, self.sw3 = (q8(f"ffn.shared_experts.{w}", i, o) for w, i, o in
                                        (("w1", d, args.moe_intermediate_size), ("w2", args.moe_intermediate_size, d), ("w3", d, args.moe_intermediate_size)))
        self.experts = None
        if expert_spec == "mxfp4":
            self.experts = M.SwitchMLP.__new__(M.SwitchMLP); nn.Module.__init__(self.experts)
            for proj, mat in SM.PROJ_SRC.items():
                sp = SM.SwitchProj(n_exp, *((d, args.moe_intermediate_size) if proj != "down_proj" else (args.moe_intermediate_size, d)), "mxfp4")
                sp.weight, sp.scales = src.mxfp4_stack(f"{p}.ffn.experts", mat, n_exp)
                setattr(self.experts, proj, sp)
        self.jt = None
        if first:
            self.main_proj = q8("main_proj", d * 3, d); self.main_norm = nrm("main_norm", d)
        if last:
            self.norm = nrm("norm", d)
            self.markov_embed = src.plain(f"{p}.markov_head.embed.weight"); self.markov_head = src.plain(f"{p}.markov_head.head.weight")
        mx.eval(self.parameters())
        self.cap = None

    def mixes(self, x, k):
        B, S = x.shape[:2]
        xf = x.reshape(B, S, -1).astype(mx.float32)
        m = (xf @ getattr(self, f"hc_{k}_fn").T) * mx.rsqrt(mx.mean(xf * xf, -1, keepdims=True) + self.eps)
        return M._hc_split_metal(m, getattr(self, f"hc_{k}_scale"), getattr(self, f"hc_{k}_base"), self.iters, self.hc_eps)

    def window(self, main_x, pos):
        return self.rope(self.kv_norm(self.wkv(main_x)), pos)                     # [1,S,512]

    def attend(self, h, pos, kvw, cs):
        """h [1,Q,d] block queries (Q = F*5), pos [Q], kvw [1,S,512] roped window, cs [F] frontiers."""
        Q = h.shape[1]; F = Q // BS; S = kvw.shape[1]
        qr = self.q_norm(self.wq_a(h))
        q = self.rope(self.wq_b(qr).reshape(1, Q, self.H, self.hd), pos)
        kvb = self.rope(self.kv_norm(self.wkv(h)), pos)
        kv = mx.concatenate([kvw, kvb], axis=1)
        c = np.asarray(cs, np.int64)
        widx = c[:, None] - (WIN - 1) + np.arange(WIN)[None]                      # [F,WIN] committed positions
        widx = np.where(widx < 0, -1, widx)
        bidx = S + BS * np.arange(F)[:, None] + np.arange(BS)[None]                # [F,BS] own block
        ix = np.concatenate([widx, bidx], axis=1)                                   # [F, WIN+BS]
        ix = np.repeat(ix, BS, axis=0)[None].astype(np.int32)                       # every block query sees the same set
        o = M.sparse_attention(q, kv, self.sink, mx.array(ix), self.scale)
        o = self.rope(o, pos, inverse=True).astype(mx.bfloat16).reshape(Q, self.G, 1, -1)
        wa = self.wo_a
        o = mx.quantized_matmul(o, wa.weight.reshape(self.G, self.R, -1), wa.scales.reshape(self.G, self.R, -1), None,
                                transpose=True, group_size=32, bits=8, mode="mxfp8")
        return self.wo_b(o.reshape(1, Q, -1))

    def moe(self, x):
        B, S, D = x.shape
        xf = x.reshape(-1, D)
        scores = mx.sqrt(nn.softplus(xf.astype(mx.float32) @ self.gate_w.astype(mx.float32).T))
        idx = mx.argpartition(-(scores + self.gate_b), kth=self.topk - 1, axis=-1)[:, : self.topk]
        w = mx.take_along_axis(scores, idx, axis=-1)
        if self.norm_topk and self.topk > 1:
            w = w / (mx.sum(w, -1, keepdims=True) + 1e-20)
        w = w * self.route_scale
        if self.jt is not None:
            y = self.jt.routed(xf, idx, w).astype(mx.float32)
        else:
            n = xf.shape[0]; flat = idx.reshape(-1); order = mx.argsort(flat); inv = mx.argsort(order)
            tok = order // self.topk; xe = xf[tok][:, None, :]; e_idx = flat[order]; sw = self.experts
            gate = sw.gate_proj(xe, e_idx, True).astype(mx.float32); up = sw.up_proj(xe, e_idx, True).astype(mx.float32)
            if self.lim > 0:
                up = mx.clip(up, -self.lim, self.lim); gate = mx.minimum(gate, self.lim)
            hu = nn.silu(gate) * up; ws = w.reshape(-1)[order]
            if self.cap is not None:
                gu, dn = self.cap
                w2 = ws ** 2
                mx.eval(e_idx, w2, hu); ei = np.array(e_idx); cnt = np.bincount(ei, minlength=sw.gate_proj.weight.shape[0])
                off = np.concatenate([[0], np.cumsum(cnt)]); w2n = np.array(w2)
                X = xe.reshape(-1, D).astype(mx.float32); Hd = hu.reshape(-1, hu.shape[-1])
                for e in np.nonzero(cnt)[0]:
                    a_, b_ = int(off[e]), int(off[e + 1])
                    gu.add(int(e), X[a_:b_], w2[a_:b_]); dn.add(int(e), Hd[a_:b_], w2[a_:b_])
                    ww = float(w2n[a_:b_].sum()); gu.W[e] += ww; dn.W[e] += ww; gu.R[e] += b_ - a_; dn.R[e] += b_ - a_
            y = sw.down_proj((hu * ws[:, None, None]).astype(mx.bfloat16), e_idx, True).astype(mx.float32)
            y = mx.sum(y[inv].reshape(n, self.topk, D), axis=1)
        sg, su = self.sw1(xf).astype(mx.float32), self.sw3(xf).astype(mx.float32)
        if self.lim > 0:
            su = mx.clip(su, -self.lim, self.lim); sg = mx.minimum(sg, self.lim)
        y = y + self.sw2((nn.silu(sg) * su).astype(mx.bfloat16)).astype(mx.float32)
        return y.astype(x.dtype).reshape(B, S, D)

    def __call__(self, x, pre, pos, kvw, cs):
        res = x
        a_pre, a_post, a_comb = self.mixes(x, "attn")
        h = self.attend(self.attn_norm(M._hc_pre(x, pre)), pos, kvw, cs)
        x = M._hc_post(h, res, a_post, a_comb)
        res = x
        f_pre, f_post, f_comb = self.mixes(x, "ffn")
        h = self.moe(self.ffn_norm(M._hc_pre(x, a_pre)))
        return M._hc_post(h, res, f_post, f_comb), f_pre


def draft(stages, emb, head, ids_row, mh_row, cs, noise, n_stages_run=3, need_out=True):
    """Drafts for frontiers cs of one row. Returns d [F, BS] int (None if fewer stages run)."""
    S = mh_row.shape[0]
    main_x = stages[0].main_norm(stages[0].main_proj(mh_row.reshape(1, S, -1)))
    posw = mx.arange(S)
    kvws = [st.window(main_x, posw) for st in stages[:n_stages_run]]
    F = len(cs)
    blk = np.full((F, BS), noise, np.int32); blk[:, 0] = ids_row[np.asarray(cs) + 1]
    pos = mx.array((np.asarray(cs)[:, None] + 1 + np.arange(BS)[None]).reshape(-1).astype(np.int32))
    x = emb(mx.array(blk.reshape(-1)))[None]
    hc = stages[0].hc
    x = mx.repeat(x[:, :, None, :], hc, axis=2)
    pre = mx.zeros((1, F * BS, hc), mx.float32); pre[..., 0] = 1.0
    for s in range(n_stages_run):
        x, pre = stages[s](x, pre, pos, kvws[s], cs)
    if not need_out:
        mx.eval(x); return None
    last = stages[-1]
    xc = M._hc_pre(x, pre)
    lg = head(last.norm(xc)).astype(mx.float32)[0].reshape(F, BS, -1)
    out = mx.array(blk[:, 0])
    ds = []
    for i in range(BS):
        bias = last.markov_embed[out].astype(mx.float32) @ last.markov_head.astype(mx.float32).T
        out = mx.argmax(lg[:, i] + bias, axis=-1).astype(mx.int32); ds.append(out)
    d = mx.stack(ds, axis=1); mx.eval(d)
    return np.array(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--corpus", required=True); ap.add_argument("--capture", required=True)
    ap.add_argument("--mode", choices=("capture", "accept"), required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=4); ap.add_argument("--stage-dir", default=None, help="JANGT L40..L42 for accept")
    ap.add_argument("--am", default=None, help="npz with per-row greedy argmax (default: capture ref_logits.npz)")
    ap.add_argument("--mh", default=None, help="main-hidden StateFile (default: capture mh.bin)")
    ap.add_argument("--frontiers", type=int, default=768, help="frontiers per batch")
    ap.add_argument("--mh-index", default=None, help="json {row: [lo, n]} for --mh (evalpass --save-mh layout)")
    ap.add_argument("--sets", default=None, help="capture: row sets to use (default calib; smoke tests: calib,ref)")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    mx.set_cache_limit(4 * 2**30)
    t0 = time.time()
    src = SM.Source(a.src)
    cfg = json.loads((Path(a.src).expanduser() / "config.json").read_text()); text = cfg["text_config"]
    args = M.Args.from_config(text)
    cap = Path(a.capture).expanduser(); meta = json.loads((cap / "meta.json").read_text())
    want_sets = set(a.sets.split(",")) if a.sets else {"calib" if a.mode == "capture" else "ref"}
    rows_meta = [r for r in meta["rows"] if r["dspark"] and r["set"] in want_sets]
    corpus = [json.loads(l) for l in open(Path(a.corpus).expanduser())]
    from jang_tools.dsv41.vision import VisionArgs
    from dsv41t.capture import load_rows
    va = VisionArgs.from_config(cfg)
    rows = {r.i: r for r in load_rows(a.corpus, va)}                               # expanded ids (image spans)
    for r in rows.values():
        r.n = len(r.ids)
    mhidx = json.loads(Path(a.mh_index).expanduser().read_text()) if a.mh_index else None
    if mhidx is not None:
        rows_meta = [dict(r, mh_lo=mhidx[str(r["i"])][0]) for r in meta["rows"]
                     if str(r["i"]) in mhidx and r["dspark"] and r["set"] in want_sets]   # same rows as the capture-mh runs
    mh_n = meta["mh_tok"] if mhidx is None else sum(v[1] for v in mhidx.values())
    mh = StateFile(Path(a.mh).expanduser() if a.mh else cap / "mh.bin", mh_n, (3, args.hidden_size))
    n_exp, noise, D, I = text["dspark_n_routed_experts"], text["dspark_noise_token_id"], args.hidden_size, args.moe_intermediate_size
    emb = SM.load_embed(src); _, head = SM.load_head(src)
    out = Path(a.out).expanduser()

    if a.mode == "capture":
        out.mkdir(parents=True, exist_ok=True)
        iu = {d_: mx.array(np.ravel_multi_index(np.triu_indices(d_), (d_, d_)).astype(np.uint32)) for d_ in (D, I)}
        for s in range(3):
            dst = out / f"L{40 + s:02d}.safetensors"
            if dst.exists():
                print(f"stage {s}: exists", flush=True); continue
            ts = time.time()
            stages = [Stage(args, k, k == 0, k == 2, n_exp, src) for k in range(s + 1)]
            gu, dn = ExpertStats(n_exp, D), ExpertStats(n_exp, I)
            stages[s].cap = (gu, dn)
            nf = 0
            for rm in rows_meta:
                r = rows[rm["i"]]
                if r.types is not None:
                    continue
                cs_all = np.arange(rm["stats_from"], r.n - 6, a.stride)
                if len(cs_all) == 0:
                    continue
                mhr = mx.array(mh.read([(rm["mh_lo"], r.n)])).view(mx.bfloat16)
                for b0 in range(0, len(cs_all), a.frontiers):
                    draft(stages, emb, head, r.ids, mhr, cs_all[b0:b0 + a.frontiers], noise, n_stages_run=s + 1, need_out=False)
                    mx.eval(*(gu.arrays() + dn.arrays())); nf += len(cs_all[b0:b0 + a.frontiers])
            assert nf > 0 and gu.R.sum() > 0, f"stage {s}: no frontiers / no routed rows (fail closed)"
            tmp = out / f".L{40 + s:02d}.tmp.safetensors"
            st = StreamST(tmp, hess_spec(n_exp, D, I))
            st.put("rows", gu.R.astype(np.float64)); st.put("wsum", gu.W.astype(np.float64))
            gu.finalize("gu", st, iu[D]); dn.finalize("dn", st, iu[I]); st.close(); tmp.replace(dst)
            (out / f"L{40 + s:02d}.json").write_text(json.dumps({"stage": s, "frontiers": nf, "min_rows": float(gu.R.min()),
                                                                  "median_rows": float(np.median(gu.R)), "seconds": time.time() - ts}))
            print(f"stage {s}: {nf} frontiers, rows min {gu.R.min():.0f} median {np.median(gu.R):.0f}  {time.time()-ts:.0f}s", flush=True)
            del stages, gu, dn; mx.clear_cache()
        print(f"DSPARK_CAPTURE_DONE {(time.time()-t0)/60:.1f} min", flush=True)
        return

    # accept
    am_file = Path(a.am).expanduser() if a.am else cap / "ref_logits.npz"
    AM = np.load(am_file)
    stages = [Stage(args, k, k == 0, k == 2, n_exp, src, expert_spec="mxfp4" if not a.stage_dir else "none") for k in range(3)]
    if a.stage_dir:
        from dsv41t.evalpass import load_jt
        for k in range(3):
            stages[k].jt, _ = load_jt(Path(a.stage_dir).expanduser(), 40 + k, D, I, n_exp, args.swiglu_limit)
    hist = {}
    for rm in rows_meta:
        r = rows[rm["i"]]
        if r.types is not None or f"{rm['i']}.am" not in AM:
            continue
        am = AM[f"{rm['i']}.am"]
        cs_all = np.arange(0, r.n - 6, a.stride)
        mhr = mx.array(mh.read([(rm["mh_lo"], r.n)])).view(mx.bfloat16)
        for b0 in range(0, len(cs_all), a.frontiers):
            cs = cs_all[b0:b0 + a.frontiers]
            d = draft(stages, emb, head, r.ids, mhr, cs, noise)
            truth = np.stack([am[cs + 1 + i] for i in range(BS)], axis=1)
            ok = (d == truth)
            k = np.where(ok.all(axis=1), BS, np.argmin(ok, axis=1))
            h = hist.setdefault(rm["domain"], np.zeros(BS + 1, np.int64))
            np.add.at(h, k, 1)
    def acc_stats(h):
        """Accepted-prefix length distribution (0..BS): mean, median, percentiles, P(first), per-position conditional
        acceptance P(accept i | reached i), and tokens per verify round (1 + mean) -- the speedup driver."""
        n = int(h.sum()); k = np.arange(BS + 1)
        cdf = np.cumsum(h) / max(n, 1)
        q = lambda f: int(np.searchsorted(cdf, f))                      # smallest k with CDF >= f
        reach = np.array([h[i:].sum() for i in range(BS + 1)])           # frontiers that reached position i
        cond = [float(h[i + 1:].sum() / reach[i]) if reach[i] else None for i in range(BS)]
        mean = float((k * h).sum() / max(n, 1))
        return {"frontiers": n, "mean_accepted": mean, "median_accepted": q(0.5), "p10_accepted": q(0.1), "p90_accepted": q(0.9),
                "p_first": float(h[1:].sum() / max(n, 1)), "p_full_block": float(h[BS] / max(n, 1)), "cond_accept": cond,
                "tokens_per_round": 1.0 + mean, "hist": h.tolist()}

    res = {dmn: acc_stats(h) for dmn, h in sorted(hist.items())}
    assert hist and sum(int(h.sum()) for h in hist.values()) > 0, "accept: no frontiers (fail closed)"
    tot = np.sum(list(hist.values()), axis=0)
    res["all"] = acc_stats(tot)
    res["experts"] = a.stage_dir or "source mxfp4"
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["all"]), f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
