"""Layer-streamed EXACT BF16 capture of Nemotron-3.5-Bolt-74B-A9B for the JANG build (INTERNAL, 2026-10-15).
MLX_ENABLE_TF32=0. Port of mimot.capture (MiMo) / n05.stream_capture (N0.5).

Rows: boltt.build_corpus. ref=true -> held-out: only the source top-128 log-prob reference. Calibration: every 10th
row (cal_te) -> held-out reservoir rows; the rest (cal_tr) -> statistics:
  * routed experts, per MoE block: the n05 Stats accumulator unchanged (D = latent 1024 = expert fc1 input, I = that
    block's moe_intermediate_size = fc2 input after relu2): diag stats, train / held-out row reservoirs, FULL per-expert
    centered Hessians (router-weight^2 weighted, 16-bit correlation + exact top-32 rows) -> hess/L{i:02d}.safetensors
    ("gu_*" = fc1 input, "dn_*" = fc2 input), so curves / encoders / allocator read Bolt like N0.5 / GLM / MiMo;
  * every non-expert linear: raw second moment H = X^T X / n (fp32) per input group (stream.INPUT_GROUPS) + per-channel
    E[x^2] -> hess_dense/B{i:02d}.safetensors; lm_head input (final norm) -> hess_dense/head.safetensors.
The capture path replicates the stock block op-for-op (stream.WITH_INPUTS); --self-check requires bit-identical output.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh"))
from n05.stream_capture import Stats, tri_index  # noqa: E402

from boltt.model import SourceIndex, bf16_getter, load_llm_config, BLOCK_CHAR, PREFIX, mtp_pattern  # noqa: E402
from boltt.stream import build_block, run_block, embed_row, WITH_INPUTS, INPUT_GROUPS, mtp_extra, mtp_fuse  # noqa: E402


class DenseH:
    """Raw second moments of the inputs of one block's non-expert linears (calibration-train tokens only)."""

    def __init__(self):
        self.H, self.x2, self.n = {}, {}, 0

    def add(self, ins: dict[str, mx.array], groups):
        T = None
        for g in groups:
            X = ins[g].reshape(-1, ins[g].shape[-1]).astype(mx.float32)
            T = X.shape[0]
            self.H[g] = self.H.get(g, 0) + X.T @ X
            self.x2[g] = self.x2.get(g, 0) + mx.sum(X * X, axis=0)
        self.n += T
        mx.eval(list(self.H.values()) + list(self.x2.values()))

    def save(self, path: Path, groups: dict):
        out = {"n": mx.array([float(self.n)])}
        for g, H in self.H.items():
            out[f"{g}.H"] = H / max(self.n, 1); out[f"{g}.x2"] = self.x2[g] / max(self.n, 1)
        meta = {"groups": json.dumps({g: groups[g] for g in self.H})}
        tmp = path.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(tmp), out, metadata=meta); tmp.replace(path)


def main():
    mx.set_cache_limit(int(float(os.environ.get("MLX_CACHE_LIMIT_GB", "2")) * 2 ** 30))
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--seqs", required=True)
    ap.add_argument("--stats-out", required=True); ap.add_argument("--ref-out", required=True)
    ap.add_argument("--hess-dir", default=None); ap.add_argument("--dense-dir", default=None)
    ap.add_argument("--reservoir", type=int, default=8192); ap.add_argument("--reservoir-te", type=int, default=4096)
    ap.add_argument("--max-layers", type=int, default=0); ap.add_argument("--limit-seqs", type=int, default=0)
    ap.add_argument("--self-check", action="store_true", help="also run the stock block on the first rows and require equality")
    ap.add_argument("--ref-only", action="store_true", help="forward only the held-out rows and write --ref-out")
    ap.add_argument("--no-mtp", action="store_true", help="skip the MTP step even if the model has one")
    ap.add_argument("--max-cal-tokens", type=int, default=0, help="cap calibration tokens: prompt-only rows dropped first (seeded)")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "run with MLX_ENABLE_TF32=0"
    cfg = load_llm_config(a.src); bc = cfg["block_configs"]
    si = SourceIndex(a.src); get = bf16_getter(si)
    seqs = [json.loads(l) for l in open(a.seqs)]
    for j, s in enumerate(seqs):
        s["_j"] = j                                                 # reference keys are CORPUS indices
    if a.limit_seqs:                                                # evenly spaced: the corpus starts with held-out rows
        seqs = seqs[:: max(1, len(seqs) // a.limit_seqs)][: a.limit_seqs]
    if a.max_cal_tokens:
        import random
        cal_tok = sum(len(s["ids"]) for s in seqs if not s["ref"])
        po = [s for s in seqs if not s["ref"] and s.get("finish") == "prompt_only"]
        random.Random(5).shuffle(po)
        drop = set()
        for s in po:
            if cal_tok <= a.max_cal_tokens:
                break
            drop.add(s["_j"]); cal_tok -= len(s["ids"])
        n_po = len(drop)
        # still over budget (Super-VL: every calibration row is a native turn): drop random native text rows, seeded;
        # image rows are always kept (180 rows, the only multimodal signal)
        nat = [s for s in seqs if not s["ref"] and s["_j"] not in drop and not s.get("mm_file")]
        random.Random(6).shuffle(nat)
        for s in nat:
            if cal_tok <= a.max_cal_tokens:
                break
            drop.add(s["_j"]); cal_tok -= len(s["ids"])
        seqs = [s for s in seqs if s["_j"] not in drop]
        print(f"--max-cal-tokens {a.max_cal_tokens}: dropped {n_po} prompt-only + {len(drop) - n_po} native rows -> "
              f"{cal_tok} calibration tokens", flush=True)
    n_cal = 0
    for s in seqs:
        s["cal_te"] = False
        if not s["ref"]:
            s["cal_te"] = n_cal % 10 == 9; n_cal += 1
    if a.ref_only:
        seqs = [s for s in seqs if s["ref"]]
    hess_dir = Path(a.hess_dir) if a.hess_dir and not a.ref_only else None
    dense_dir = Path(a.dense_dir) if a.dense_dir and not a.ref_only else None
    for d in (hess_dir, dense_dir):
        if d:
            d.mkdir(parents=True, exist_ok=True)
    tok = lambda f: sum(len(s["ids"]) for s in seqs if f(s))
    print(f"{len(seqs)} sequences, {tok(lambda s: True)} tokens; held-out {tok(lambda s: s['ref'])}, "
          f"cal_tr {tok(lambda s: not s['ref'] and not s['cal_te'])}, cal_te {tok(lambda s: s['cal_te'])}; "
          f"expert hessians {hess_dir or 'off'}, dense {dense_dir or 'off'}", flush=True)
    t0 = time.time()
    emb = get("backbone.embeddings.weight")
    hs = []
    for s in seqs:
        hs.append(embed_row(emb, s))
    del emb; si.release(); mx.clear_cache()
    stats_out = {}
    L = cfg["block_configs"]
    nL = a.max_layers or len(L)
    D = cfg["moe_latent_size"]
    iu_d = tri_index(D) if hess_dir else None
    pat = mtp_pattern(cfg)
    def capture_block(blk, t, H, label, E, I, k, seed, hess_name, dense_name, stats_prefix):
        """Stream every row's hidden state H[j] through blk (in place); accumulate expert stats / Hessians and the dense
        second moments of the calibration-train rows. label: 'block 12' / 'mtp 1'."""
        tl = time.time()
        if a.ref_only:
            for j in range(len(H)):
                H[j] = run_block(blk, H[j]); mx.eval(H[j])
            print(f"{label} {t} {time.time()-tl:5.1f}s (ref-only)", flush=True)
            return
        stt = Stats(E, D, I, k, a.reservoir, a.reservoir_te, seed=seed, hess=hess_dir is not None) if t == "E" else None
        dh = DenseH() if dense_dir else None
        groups = INPUT_GROUPS[t]
        maxdiff, nchecked = 0.0, 0
        for j, s in enumerate(seqs):
            h = H[j]
            if s["ref"] or s["cal_te"] and t != "E":
                H[j] = run_block(blk, h); mx.eval(H[j]); continue
            new, ins = WITH_INPUTS[t](blk, h)
            if a.self_check and nchecked < 3:
                ref_ = run_block(blk, h); mx.eval(ref_, new); nchecked += 1
                maxdiff = max(maxdiff, float(mx.max(mx.abs(ref_.astype(mx.float32) - new.astype(mx.float32))).item()))
            if t == "E":
                T = h.shape[1]
                xr = ins["z"].reshape(T, -1); mx.eval(new, xr, ins["act"], ins["idx"], ins["w"])
                stt.add(xr, ins["idx"].reshape(T, -1), ins["w"].reshape(T, -1), ins["act"].reshape(T, k, -1), s["cal_te"])
            if dh is not None and not s["cal_te"]:
                dh.add(ins, groups)
            mx.eval(new)
            H[j] = new
            del ins
        if a.self_check:
            print(f"  self-check {label} ({t}): max |capture path - stock block| = {maxdiff:.3e} over {nchecked} rows", flush=True)
            if maxdiff != 0.0 or nchecked == 0:                     # fail closed: a check over zero rows is no check
                print("CAPTURE SELF-CHECK FAILED"); sys.exit(1)
        extra = ""
        if dh is not None:
            dh.save(dense_dir / dense_name, groups); extra += f"  dense n={dh.n}"
        if t == "E":
            b = stats_prefix + ".experts"
            if hess_dir:
                stt.save_hess(hess_dir / hess_name, iu_d, tri_index(I))
                extra += (f"  H rows/expert min {int(stt.nrows.min())} median {int(np.median(stt.nrows))}"
                          f"  var<=0 gu {stt.nonpos[0]} dn {stt.nonpos[1]}  max dm^2/var gu {stt.cancel[0]:.1f} dn {stt.cancel[1]:.1f}")
            stats_out.update({b + ".sum_x2": stt.sum_x2, b + ".count": mx.array([float(stt.count)]),
                              b + ".expert_sum_x2": stt.e_x2, b + ".expert_count": stt.e_cnt,
                              b + ".rows": mx.array(stt.tr.rows), b + ".rows_topk_idx": mx.array(stt.tr.tidx),
                              b + ".rows_topk_w": mx.array(stt.tr.tw),
                              b + ".te_rows": mx.array(stt.te.rows), b + ".te_rows_topk_idx": mx.array(stt.te.tidx),
                              b + ".te_rows_topk_w": mx.array(stt.te.tw),
                              stats_prefix + ".switch_mlp.fc2.expert_sum_a2": stt.e_a2,
                              stats_prefix + ".switch_mlp.fc2.expert_count": stt.e_cnt})
            tmp = a.stats_out + ".tmp.safetensors"
            mx.save_safetensors(tmp, stats_out); Path(tmp).replace(a.stats_out)
            cnt = np.asarray(stt.e_cnt)
            extra = f"  experts>=1000 rows {int((cnt >= 1000).sum())}/{E} never-routed {int((cnt == 0).sum())}" + extra
        del stt, dh; mx.clear_cache()
        print(f"{label} {t} {time.time()-tl:6.1f}s  total {(time.time()-t0)/60:.1f} min" + extra, flush=True)

    for i in range(nL):
        t = BLOCK_CHAR[bc[i]["block_type"]]
        blk = build_block(cfg, i, get); si.release()
        E, I, k = bc[i].get("n_routed_experts", 0), bc[i].get("moe_intermediate_size", 0), bc[i].get("num_experts_per_tok", 0)
        capture_block(blk, t, hs, f"block {i:2d}", E, I, k, 1000 + i, f"L{i:02d}.safetensors", f"B{i:02d}.safetensors",
                      f"backbone.layers.{i}.mixer")
        del blk; mx.clear_cache()
    if a.max_layers:
        print("DEBUG STOP", flush=True); return
    norm_w = get("backbone.norm_f.weight"); head = get("lm_head.weight"); eps = cfg["layer_norm_epsilon"]
    ms = None
    if pat and not a.no_mtp:
        # MTP step (vLLM NemotronHMultiTokenPredictor): position t sees the TARGET's norm_f(h_t) and the embedding of
        # token t+1 (image rows: the spliced projector rows, as in training) and predicts token t+2. Rows are T-1 long.
        tm = time.time()
        emb = get("backbone.embeddings.weight"); ex = mtp_extra(cfg, get)
        dh = DenseH() if dense_dir else None
        ms = []
        for j, s in enumerate(seqs):
            en = embed_row(emb, s)[:, 1:]
            x, cat = mtp_fuse(ex, en, mx.fast.rms_norm(hs[j], norm_w, eps)[:, :-1], eps)
            if dh is not None and not s["ref"] and not s["cal_te"]:
                dh.add({"eh": cat}, ["eh"])
            mx.eval(x); ms.append(x); del cat
        if dh is not None:
            dh.save(dense_dir / "MTP_eh.safetensors", {"eh": ["mtp.layers.0.eh_proj.weight"]})
        del emb; si.release(); mx.clear_cache()
        print(f"mtp fuse {time.time()-tm:.0f}s", flush=True)
        for jj, bt in enumerate(pat):
            t = BLOCK_CHAR[bt]
            blk = build_block(cfg, ("mtp", jj), get); si.release()
            E, I, k = (cfg["n_routed_experts"], cfg["moe_intermediate_size"], cfg["num_experts_per_tok"]) if t == "E" else (0, 0, 0)
            capture_block(blk, t, ms, f"mtp {jj}", E, I, k, 3000 + jj, f"MTP{jj}.safetensors", f"MTP{jj}.safetensors",
                          f"mtp.layers.{jj}.mixer")
            del blk; mx.clear_cache()
        fl = ex["final_layernorm.weight"]
        if dense_dir:                                                   # MTP logits input = final_layernorm output (shared lm_head)
            dh = DenseH()
            for j, s in enumerate(seqs):
                if not s["ref"] and not s["cal_te"]:
                    dh.add({"head": mx.fast.rms_norm(ms[j], fl, eps)}, ["head"])
            dh.save(dense_dir / "MTP_head.safetensors", {"head": ["lm_head.weight"]})
    if dense_dir:                                                       # lm_head input (calibration-train rows)
        dh = DenseH()
        for j, s in enumerate(seqs):
            if not s["ref"] and not s["cal_te"]:
                dh.add({"head": mx.fast.rms_norm(hs[j], norm_w, eps)}, ["head"])
        dh.save(dense_dir / "head.safetensors", {"head": ["lm_head.weight"]})
    # top-128 per position, copied OUT of the T x vocab buffers (a slice of a full argsort pins the parent: MiMo trap)
    ref = {}
    mtp_acc = [0, 0, 0, 0]
    for j, s in enumerate(seqs):
        if not s["ref"]:
            continue
        logits = (mx.fast.rms_norm(hs[j], norm_w, eps) @ head.T)[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        part = mx.argpartition(-lp, kth=127, axis=-1)[:, :128]
        pv = mx.take_along_axis(lp, part, axis=-1)
        order = mx.argsort(-pv, axis=-1)
        top_ids = np.array(mx.take_along_axis(part, order, axis=-1).astype(mx.int32))
        top_lp = np.array(mx.take_along_axis(pv, order, axis=-1))
        k0 = s["_j"]
        if ms is not None:
            ml = (mx.fast.rms_norm(ms[j], fl, eps) @ head.T)[0].astype(mx.float32)
            ml = ml - mx.logsumexp(ml, axis=-1, keepdims=True)
            mp = mx.argpartition(-ml, kth=127, axis=-1)[:, :128]
            mv = mx.take_along_axis(ml, mp, axis=-1); mo = mx.argsort(-mv, axis=-1)
            mids = mx.take_along_axis(mp, mo, axis=-1).astype(mx.int32)
            ref[f"p{k0}.mtp_top_ids"] = mx.array(np.array(mids)); ref[f"p{k0}.mtp_top_logprobs"] = mx.array(np.array(mx.take_along_axis(mv, mo, axis=-1)))
            tgt = np.array(s["ids"][2:], np.int32); top1 = np.array(mids[:-1, 0]); g0 = max(0, s.get("gen_start", 0) - 2)
            mtp_acc[0] += int((top1 == tgt).sum()); mtp_acc[1] += len(tgt)
            mtp_acc[2] += int((top1[g0:] == tgt[g0:]).sum()); mtp_acc[3] += len(tgt[g0:])
            ms[j] = None; del ml, mp, mv, mo
        ref[f"p{k0}.input_ids"] = mx.array(np.array(s["ids"], np.int32))
        ref[f"p{k0}.top_ids"] = mx.array(top_ids)
        ref[f"p{k0}.top_logprobs"] = mx.array(top_lp)
        hs[j] = None
        del logits, lp, part, pv, order
        mx.clear_cache()
    mx.save_safetensors(a.ref_out, ref, metadata={"reference_precision": "exact BF16 source (nvidia/...-BF16 a6a1e503), layer-streamed"})
    if ms is not None:
        print(f"MTP held-out top-1 = token t+2: all positions {mtp_acc[0]/max(mtp_acc[1],1):.4f} ({mtp_acc[1]}), "
              f"generated part {mtp_acc[2]/max(mtp_acc[3],1):.4f} ({mtp_acc[3]})", flush=True)
    print(f"DONE stats {len(stats_out)} tensors, ref sequences {len(ref)//3}, {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
