"""Layer-streamed EXACT-source capture of MiMo-V2.6-Flash-MOPD for the JANGHT build (INTERNAL, 2026-10-14).
MLX_ENABLE_TF32=0. Port of glmt.capture (GLM-5.3) / n05.stream_capture (N0.5).

The source is read from the verified stage (mimot.stage: raw MXFP4 experts, SourceStream non-experts) one decoder
layer at a time; every sequence's hidden state (1, T, 4096) bf16 goes through it before the next layer is loaded.
Masks are built exactly as MiMoV2Model does (create_attention_mask: "causal" for full layers, window-128 for SWA).

Statistics: the N0.5 capture-v2 accumulator (n05.stream_capture.Stats) unchanged, so HessStore / curves / encoders /
allocator read MiMo exactly like N0.5 and GLM:
  ref=true -> source top-128 log-prob reference only; calibration every 10th sequence (cal_te) -> held-out row reservoir;
  the rest (cal_tr) -> diag stats, train reservoir, FULL per-expert Hessians (router-w^2 weighted, centered,
  16-bit correlation + exact top-32 rows). Down input = silu(gate) * up of the source (MXFP4) expert.
The MoE output is computed with the SAME op sequence as SwitchGLU + v26 MoE (sorted gather, fp32 weighted sum), so the
hidden states that reach the next layer are the source's.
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
from mlx_lm.models.base import create_attention_mask  # noqa: E402
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort  # noqa: E402

from jang_tools.mimo_v2.v26_model import MoE  # noqa: E402
from mimot.stage import Stage  # noqa: E402


def masks(h, sw):
    return create_attention_mask(h, None), create_attention_mask(h, None, window_size=sw)


MEDIA_PADS = (151655, 151656, 151669)                                   # <|image_pad|> <|video_pad|> <|audio_pad|>


def embed_row(emb, s) -> mx.array:
    """(1, T, H) bf16 input embeddings; media rows replay the saved prompt embeddings (towers' outputs at pad positions)."""
    x = emb[mx.array(s["ids"])]
    if s.get("emb_file"):
        d = mx.load(s["emb_file"]); pe = d["emb"].astype(x.dtype); ids = np.asarray(d["ids"]); n = pe.shape[0]
        assert np.array_equal(ids, np.asarray(s["ids"][:n])), "media embedding ids differ from the row"
        pos = np.nonzero(np.isin(ids, MEDIA_PADS))[0]                  # only the tower rows; text rows use `emb`
        assert len(pos) > 0, "media row without media pads"
        x[mx.array(pos)] = pe[mx.array(pos)]
    x = x[None]; mx.eval(x)
    return x


def moe_with_act(self: MoE, x):
    """v26 MoE.__call__ + the routed SwiGLU activations (B,T,k,1,I) and routing."""
    idx, w = self.gate(x)
    sw = self.switch_mlp
    xe = mx.expand_dims(x, (-2, -3))
    do_sort = idx.size >= 64
    if do_sort:
        xs, ids_s, inv = _gather_sort(xe, idx)
    else:
        xs, ids_s, inv = xe, idx, None
    x_up = sw.up_proj(xs, ids_s, sorted_indices=do_sort)
    x_gate = sw.gate_proj(xs, ids_s, sorted_indices=do_sort)
    act_s = sw.activation(x_up, x_gate)
    y = sw.down_proj(act_s, ids_s, sorted_indices=do_sort)
    if do_sort:
        y = _scatter_unsort(y, inv, idx.shape); act = _scatter_unsort(act_s, inv, idx.shape)
    else:
        act = act_s
    y = y.squeeze(-2)
    out = (y.astype(mx.float32) * w[..., None]).sum(axis=-2).astype(x.dtype)
    return out, act, idx, w


def main():
    mx.set_cache_limit(int(float(os.environ.get("MLX_CACHE_LIMIT_GB", "2")) * 2 ** 30))
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--seqs", required=True)
    ap.add_argument("--stats-out", required=True); ap.add_argument("--ref-out", required=True)
    ap.add_argument("--hess-dir", default=None)
    ap.add_argument("--reservoir", type=int, default=8192); ap.add_argument("--reservoir-te", type=int, default=4096)
    ap.add_argument("--max-layers", type=int, default=0); ap.add_argument("--limit-seqs", type=int, default=0)
    ap.add_argument("--self-check", action="store_true", help="also run the stock module on layer 1 and require equality")
    ap.add_argument("--ref-only", action="store_true", help="forward only the held-out rows and write --ref-out (stats / Hessians untouched)")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "run with MLX_ENABLE_TF32=0"
    st = Stage(a.stage, a.src); A = st.args
    seqs = [json.loads(l) for l in open(a.seqs)]
    if a.limit_seqs:
        seqs = seqs[: a.limit_seqs]
    for j, s in enumerate(seqs):
        s["_j"] = j                                                  # reference keys are CORPUS indices (streval looks up p{j})
    n_cal = 0
    for s in seqs:
        s["cal_te"] = False
        if not s["ref"]:
            s["cal_te"] = n_cal % 10 == 9; n_cal += 1
        assert len(s["ids"]) <= 6144, "fast SDPA with sinks is wrong above ~8 GiB of scores: keep sequences <= 6k"
    E, D, I, k = A.n_routed_experts, A.hidden_size, A.moe_intermediate_size, A.num_experts_per_tok
    hess_dir = Path(a.hess_dir) if a.hess_dir and not a.ref_only else None
    if a.ref_only:
        seqs = [s for s in seqs if s["ref"]]                         # each row is forwarded on its own: same hidden states
    if hess_dir:
        hess_dir.mkdir(parents=True, exist_ok=True)
        iu_d, iu_i = tri_index(D), tri_index(I)
    tok = lambda f: sum(len(s["ids"]) for s in seqs if f(s))
    print(f"{len(seqs)} sequences, {tok(lambda s: True)} tokens; held-out reference {tok(lambda s: s['ref'])}, "
          f"cal_tr {tok(lambda s: not s['ref'] and not s['cal_te'])}, cal_te {tok(lambda s: s['cal_te'])}; "
          f"hessians {'ON -> ' + str(hess_dir) if hess_dir else 'off'}", flush=True)
    t0 = time.time()
    emb, norm_w, head = st.embed_head()
    hs = []
    for s in seqs:
        hs.append(embed_row(emb, s))
    stats_out = {}
    nL = a.max_layers or A.num_hidden_layers
    for i in range(nL):
        tl = time.time()
        layer = st.build_layer(i)
        is_moe = bool(A.moe_layer_freq[i])
        stt = Stats(E, D, I, k, a.reservoir, a.reservoir_te, seed=1000 + i, hess=hess_dir is not None) if is_moe and not a.ref_only else None
        maxdiff = 0.0
        for j, s in enumerate(seqs):
            h = hs[j]
            fm, sm = masks(h, A.sliding_window)
            if not is_moe or a.ref_only:
                hs[j] = layer(h, sm if layer.is_swa else fm); mx.eval(hs[j]); continue
            hm = h + layer.self_attn(layer.input_layernorm(h), sm if layer.is_swa else fm)
            xin = layer.post_attention_layernorm(hm)
            out, act, idx, w = moe_with_act(layer.mlp, xin)
            new = hm + out
            if a.self_check and j < 3:
                ref_ = layer(h, sm if layer.is_swa else fm); mx.eval(ref_, new)
                maxdiff = max(maxdiff, float(mx.max(mx.abs(ref_.astype(mx.float32) - new.astype(mx.float32))).item()))
            if not s["ref"]:
                T = xin.shape[1]
                xr = xin.reshape(T, -1); mx.eval(new, xr, act, idx, w)
                stt.add(xr, idx.reshape(T, -1), w.reshape(T, -1), act.reshape(T, k, -1), s["cal_te"])
            else:
                mx.eval(new)
            hs[j] = new
        if a.self_check and is_moe:
            print(f"  self-check layer {i}: max |capture path - stock DecoderLayer| = {maxdiff:.3e}", flush=True)
            if maxdiff != 0.0:
                print("CAPTURE SELF-CHECK FAILED"); sys.exit(1)
        extra = ""
        if is_moe and not a.ref_only:
            b = f"model.layers.{i}.mlp.experts"
            if hess_dir:
                stt.save_hess(hess_dir / f"L{i:02d}.safetensors", iu_d, iu_i)
                extra = (f"  H rows/expert min {int(stt.nrows.min())} median {int(np.median(stt.nrows))}"
                         f"  var<=0 units gu {stt.nonpos[0]} dn {stt.nonpos[1]}  max dm^2/var gu {stt.cancel[0]:.1f} dn {stt.cancel[1]:.1f}")
            stats_out.update({b + ".sum_x2": stt.sum_x2, b + ".count": mx.array([float(stt.count)]),
                              b + ".expert_sum_x2": stt.e_x2, b + ".expert_count": stt.e_cnt,
                              b + ".rows": mx.array(stt.tr.rows), b + ".rows_topk_idx": mx.array(stt.tr.tidx),
                              b + ".rows_topk_w": mx.array(stt.tr.tw),
                              b + ".te_rows": mx.array(stt.te.rows), b + ".te_rows_topk_idx": mx.array(stt.te.tidx),
                              b + ".te_rows_topk_w": mx.array(stt.te.tw),
                              f"model.layers.{i}.mlp.switch_mlp.down_proj.expert_sum_a2": stt.e_a2,
                              f"model.layers.{i}.mlp.switch_mlp.down_proj.expert_count": stt.e_cnt})
            tmp = a.stats_out + ".tmp.safetensors"
            mx.save_safetensors(tmp, stats_out); Path(tmp).replace(a.stats_out)
            cov = int((np.asarray(stt.e_cnt) >= 1000).sum())
            extra = f"  experts>=1000 rows: {cov}/{E}  never-routed: {int((np.asarray(stt.e_cnt) == 0).sum())}" + extra
        del layer, stt; mx.clear_cache()
        if a.ref_only:
            extra = "  (ref-only)"
        print(f"layer {i:2d} {'moe' if is_moe else 'dense'} {'SWA' if A.hybrid_layer_pattern[i] == 1 else 'FULL'} "
              f"{time.time()-tl:6.1f}s  total {(time.time()-t0)/60:.1f} min" + extra, flush=True)
    if a.max_layers:
        print("DEBUG STOP", flush=True); return
    # Top-128 per position, copied OUT of the T x vocab buffers: a slice of a full argsort keeps the whole parent alive
    # (2026-10-14: 154 k held-out tokens x 152 k vocab x 4 B = 93 GB pinned -> memguard kill after the 100 min capture).
    ref = {}
    for j, s in enumerate(seqs):
        if not s["ref"]:
            continue
        logits = (mx.fast.rms_norm(hs[j], norm_w, A.layernorm_epsilon) @ head.T)[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        part = mx.argpartition(-lp, kth=127, axis=-1)[:, :128]
        pv = mx.take_along_axis(lp, part, axis=-1)
        order = mx.argsort(-pv, axis=-1)
        top_ids = np.array(mx.take_along_axis(part, order, axis=-1).astype(mx.int32))
        top_lp = np.array(mx.take_along_axis(pv, order, axis=-1))
        k0 = s["_j"]
        ref[f"p{k0}.input_ids"] = mx.array(np.array(s["ids"], np.int32))
        ref[f"p{k0}.top_ids"] = mx.array(top_ids)
        ref[f"p{k0}.top_logprobs"] = mx.array(top_lp)
        hs[j] = None
        del logits, lp, part, pv, order
        mx.clear_cache()
    mx.save_safetensors(a.ref_out, ref, metadata={"reference_precision": "exact source (MXFP4 experts, FP8->bf16 non-experts), layer-streamed"})
    print(f"DONE stats {'(ref-only pass; stats + Hessians from the full capture) ' if a.ref_only else ''}{len(stats_out)} tensors, ref sequences {len(ref)//3}, {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
