"""MTP head: calibration capture, bf16 reference and quantized scoring for Qwen3.8-Flash-Next (INTERNAL).

Why this exists: on the shipped affine tiers the MTP layer was quantized UNCALIBRATED (the H200 capture had no mtp.*
statistics, so the imatrix lookup returned None for every mtp tensor, and the AWQ fold only covers language_model.*).

MTP forward (mirrors vmlx_engine.models.qwen4_exp.language.MTPModule, 1.7.2):
  h      = main-model hyper stream after the last decoder layer, BEFORE the final mixer   (T, 4*2560)
  e      = embed_tokens(next token ids)                                                    (T, 2560)
  fused  = fc_embedding(ZRMS_e(e))[..., None, :] + fc_hidden(ZRMS_h(h).reshape(T, 4, 2560))  -> (T, 4*2560)
           ZRMS = RMSNorm with weight (1 + w): the pre_fc_norm_* tensors are zero-centered (Gemma convention)
  fused  = DecoderLayer(full attention + 512-expert MoE, no PLE)(fused, input_ids=next ids)
  logits = lm_head(hyper_connection_mixer(fused))          position t predicts token t+2
Inputs come from the hidden-state checkpoints written by stream_fwd (`--mode ref` held-out, `--mode hidden` calib).

Modes
  capture : calibration sequences -> mtp_stats.safetensors: <module>.diag (imatrix) for every MTP linear incl. the
            routed experts per expert (<switch>.expert_diag, .expert_rows) in the SAME key layout as the H200 capture
            (so jang_tools.qwen4_exp.convert --imatrix picks them up), + per-expert Hessians mtp_hess.safetensors
            (capture-v3 format) for GPTQ of the MTP experts.
  ref     : held-out sequences -> mtp_ref.safetensors (top-128 log-probs of the bf16 MTP head per position).
  score   : MTP weights from a BUNDLE (every tensor as stored) -> KL vs mtp_ref, MTP top-1 agreement with the bf16
            MTP, and the acceptance proxy P(mtp argmax == actual token t+2) for bf16 vs bundle.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HOME = Path.home()
sys.path.insert(0, str(HOME / "q38fn-jangh")); sys.path.insert(0, str(HOME / "q38fn-jangh" / "ref" / "jangtq-v2" / "src"))
sys.path.insert(0, str(HOME / "jang" / "jang-tools")); sys.path.insert(0, str(HOME / "q38fn-jangh" / "jang-tools-snapshot"))
from jang_tools.qwen4_exp.modeling import DecoderLayer, GatedResidual, Qwen4ExpTextArgs  # noqa: E402
from jang_tools.qwen4_exp.convert import sanitize_stream  # noqa: E402
from q38.stream_fwd import read_headers, Source, Stats, ResidentDiag, tri_index, layer_forward  # noqa: E402

TOPK = 128


def zrms(x, w, eps):
    return mx.fast.rms_norm(x, 1.0 + w.astype(x.dtype), eps)


class MTPHead:
    def __init__(self, args: Qwen4ExpTextArgs, weights: dict, eps: float):
        """weights: runtime names (mtp.*) after sanitize_stream (+1 applied to hc/q/k norms, experts split), bf16 or
        already dequantized."""
        self.eps = eps; self.args = args
        margs = replace(args, num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[])
        self.layer = DecoderLayer(margs, 0)
        lw = {k[len("mtp.layers.0."):]: v for k, v in weights.items() if k.startswith("mtp.layers.0.")}
        self.layer.load_weights(list(lw.items()), strict=True)
        self.mixer = GatedResidual(args, use_combine=False)
        mw = {k[len("mtp.hyper_connection_mixer."):]: v for k, v in weights.items() if k.startswith("mtp.hyper_connection_mixer.")}
        self.mixer.load_weights(list(mw.items()), strict=True)
        self.fc_e = weights["mtp.fc_embedding.weight"]; self.fc_h = weights["mtp.fc_hidden.weight"]
        self.n_e = weights["mtp.pre_fc_norm_embedding.weight"]; self.n_h = weights["mtp.pre_fc_norm_hidden.weight"]
        mx.eval(self.layer.parameters(), self.mixer.parameters(), self.fc_e, self.fc_h, self.n_e, self.n_h)

    def fuse(self, h, e):
        T = h.shape[1]
        emb = zrms(e, self.n_e, self.eps) @ self.fc_e.T                                   # (1,T,D)
        hid = zrms(h, self.n_h, self.eps).reshape(1, T, self.args.hc_count, self.args.hidden_size) @ self.fc_h.T
        return (emb[..., None, :] + hid).reshape(1, T, -1).astype(h.dtype)


def split_mtp_experts(w: dict) -> dict:
    """Source AND bundles keep the MTP experts fused (mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}; sanitize_stream
    passes mtp.* through apart from the +1 norm shift); the vMLX runtime splits them at load. The harness layer expects
    switch_mlp.{gate,up,down}_proj.weight, so split here (2026-10-02: the JANGH2 chain stopped on exactly this)."""
    out = {}
    for k, v in w.items():
        if k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.gate_up_proj.weight"):
            base = k[: k.index("mlp.experts.")] + "mlp.switch_mlp"; h = v.shape[1] // 2
            out[base + ".gate_proj.weight"] = v[:, :h, :]; out[base + ".up_proj.weight"] = v[:, h:, :]
        elif k.endswith("mlp.experts.down_proj") or k.endswith("mlp.experts.down_proj.weight"):
            out[k[: k.index("mlp.experts.")] + "mlp.switch_mlp.down_proj.weight"] = v
        else:
            out[k] = v
    return out


def source_mtp_weights(S: Source) -> dict:
    raw = {k: S.get(k) for k in S.H if k.startswith("mtp.")}
    return split_mtp_experts({k: v for k, v in sanitize_stream(raw, keep_mtp=True).items() if k.startswith("mtp.")})


def bundle_mtp_weights(bdir: Path) -> dict:
    from q38.bundle_source import BundleSource
    BS = BundleSource(bdir); out = {}
    for k in BS.wm:
        if not k.startswith("mtp.") or k.endswith((".scales", ".biases")):
            continue
        base = k[:-len(".weight")] if k.endswith(".weight") else k
        out[k] = BS.deq(base, mx.bfloat16) if (k.endswith(".weight") and base + ".scales" in BS.wm) else BS.get(k)
    return split_mtp_experts(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "ref", "score"])
    ap.add_argument("--model", required=True); ap.add_argument("--seqs", required=True)
    ap.add_argument("--hidden", required=True, help="hidden-state checkpoint from stream_fwd (h{j} keys, corpus order of the selected sequences)")
    ap.add_argument("--hidden-sets", required=True, help="sets whose sequences the checkpoint holds, in order (e.g. calib or klref,reasoning_ref,agentic_ref,office_ref)")
    ap.add_argument("--out", required=True); ap.add_argument("--ref", default=None); ap.add_argument("--bundle", default=None)
    ap.add_argument("--hess-out", default=None)
    ap.add_argument("--main-ref", default=None, help="q38_ref.safetensors: greedy acceptance = MTP argmax at t == main-model argmax at t+1")
    ap.add_argument("--min-accept", type=float, default=50.0, help="ref mode fails closed below this bf16 acceptance (hand-rolled MTP forwards have scored 0.00 %% before)")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    mx.set_memory_limit(int(float(os.environ.get("Q38_MLX_LIMIT_GB", "48")) * 2**30)); mx.set_cache_limit(4 * 2**30)
    src = Path(a.model); cfg = json.loads((src / "config.json").read_text()); args = Qwen4ExpTextArgs.from_config(cfg)
    S = Source(src, read_headers(src))
    allseqs = [json.loads(l) for l in open(a.seqs)]
    sets = a.hidden_sets.split(",")
    if sets == ["calib"]:
        seqs = [(j, s) for j, s in enumerate(allseqs) if not s["ref"]]
    else:
        seqs = [(j, s) for j, s in enumerate(allseqs) if s["ref"] and s["set"] in sets]
    # the hidden checkpoint doubles as stream_fwd's mid-pass checkpoint (--ckpt-every): a crashed pass leaves a
    # non-empty file holding mid-stack states. Fail closed unless it is the final post-layer-47 state (2026-10-03).
    hmeta = json.loads(Path(a.hidden + ".json").read_text())
    assert hmeta.get("next_layer") == args.num_hidden_layers, f"{a.hidden} is a partial checkpoint (next_layer {hmeta.get('next_layer')} of {args.num_hidden_layers}); rerun stream_fwd --mode hidden"
    hz = mx.load(a.hidden)
    assert len([k for k in hz if k.startswith("h")]) == len(seqs), f"checkpoint holds {len(hz)} sequences, selection has {len(seqs)}"
    emb = S.get("model.language_model.embed_tokens.weight")
    head_w = S.get("lm_head.weight").astype(mx.bfloat16)
    W = bundle_mtp_weights(Path(a.bundle)) if a.mode == "score" else source_mtp_weights(S)
    mtp = MTPHead(args, W, args.rms_norm_eps)
    k = args.num_experts_per_tok
    t0 = time.time()
    if a.mode == "capture":
        st = Stats(args.num_experts, args.hidden_size, args.moe_intermediate_size, k, 8192, 2048, seed=7, hess=a.hess_out is not None)
        rd = ResidentDiag(); rd.install(mtp.layer, "mtp.layers.0")
        fus_diag = {"mtp.fc_embedding": [0, 0], "mtp.fc_hidden": [0, 0]}
        n_cal = 0
        for q, (j, s) in enumerate(seqs):
            if s.get("ref"):
                continue
            ids = mx.array(s["ids"]); T = len(s["ids"])
            if T < 3:
                continue
            h = hz[f"h{q}"][:, : T - 1]; e = emb[ids[1:]][None].astype(mx.bfloat16)
            ze = zrms(e, mtp.n_e, mtp.eps); zh = zrms(h, mtp.n_h, mtp.eps).reshape(1, T - 1, args.hc_count, args.hidden_size)
            for nm, x in (("mtp.fc_embedding", ze), ("mtp.fc_hidden", zh)):
                xf = x.reshape(-1, x.shape[-1]).astype(mx.float32); d = mx.sum(xf * xf, axis=0); mx.eval(d)
                fus_diag[nm][0] = fus_diag[nm][0] + d; fus_diag[nm][1] += xf.shape[0]
            fused = mtp.fuse(h, e)
            cal_te = n_cal % 10 == 9; n_cal += 1
            rec = lambda xs, inds, w, act, _te=cal_te: st.add(xs, inds, w, act, _te)
            out, _ = layer_forward(mtp.layer, fused, ids[1:][None], k, record=rec)
            mixed = mtp.mixer(out); mx.eval(mixed)                                # mixer input diag via the hook too
            if q % 100 == 0:
                print(f"  mtp capture {q}/{len(seqs)} ({(time.time()-t0)/60:.1f} min) active {mx.get_active_memory()/2**30:.1f} GiB", flush=True)
            mx.clear_cache()
        rd.uninstall()
        stats = rd.dump()
        for nm, (d, n) in fus_diag.items():
            stats[nm + ".diag"] = d / max(n, 1); stats[nm + ".rows"] = mx.array([float(n)])
        sw = "mtp.layers.0.mlp.switch_mlp"
        cnt = mx.maximum(st.e_cnt, 1.0)[:, None]
        stats[f"{sw}.gate_proj.expert_diag"] = st.e_x2 / cnt; stats[f"{sw}.gate_proj.expert_rows"] = st.e_cnt.astype(mx.int64)
        stats[f"{sw}.down_proj.expert_diag"] = st.e_a2 / cnt; stats[f"{sw}.down_proj.expert_rows"] = st.e_cnt.astype(mx.int64)
        stats["mtp.layers.0.mlp.te_rows"] = mx.array(st.te.rows); stats["mtp.layers.0.mlp.te_rows_topk_idx"] = mx.array(st.te.tidx)
        stats["mtp.layers.0.mlp.te_rows_topk_w"] = mx.array(st.te.tw)
        stats = {kk: v for kk, v in stats.items() if v.size > 0}
        mx.save_safetensors(a.out, stats)
        if a.hess_out:
            st.save_hess(Path(a.hess_out), tri_index(args.hidden_size), tri_index(args.moe_intermediate_size))
        cov = int((np.asarray(st.e_cnt) >= 1000).sum())
        print(f"DONE mtp capture: {len(stats)} stat tensors, experts>=1000 rows {cov}/{args.num_experts}, {(time.time()-t0)/60:.1f} min", flush=True)
        return
    ref = mx.load(a.ref) if a.mode == "score" else {}
    mref = mx.load(a.main_ref) if a.main_ref else None
    out = {}; kls, agree, acc_q, acc_r, npos = [], 0, 0, 0, 0
    g_acc, g_n = 0, 0
    for q, (j, s) in enumerate(seqs):
        ids = mx.array(s["ids"]); T = len(s["ids"])
        if T < 3:
            continue
        h = hz[f"h{q}"][:, : T - 1]; e = emb[ids[1:]][None].astype(mx.bfloat16)
        fused = mtp.fuse(h, e)
        o, _ = layer_forward(mtp.layer, fused, ids[1:][None], k)
        mixed = mtp.mixer(o)[0]
        tops, lps = [], []
        for s0 in range(0, mixed.shape[0], 128):
            lg = (mixed[s0:s0 + 128] @ head_w.T).astype(mx.float32); lp = lg - mx.logsumexp(lg, -1, keepdims=True)
            if mref is not None:                                  # greedy acceptance vs the main model's next prediction
                main_next = mref[f"p{j}.top_ids"][s0 + 1: s0 + 1 + lp.shape[0], 0]; n_ = main_next.shape[0]
                g_acc += int(mx.sum(mx.argmax(lp[:n_], -1) == main_next).item()); g_n += n_
            if a.mode == "ref":
                top = mx.argpartition(-lp, kth=TOPK - 1, axis=-1)[:, :TOPK]; tv = mx.take_along_axis(lp, top, -1)
                o_ = mx.argsort(-tv, -1); top = mx.take_along_axis(top, o_, -1); tv = mx.take_along_axis(tv, o_, -1)
                mx.eval(top, tv); tops.append(top.astype(mx.int32)); lps.append(tv)
            else:
                rt = ref[f"m{j}.top_ids"][s0:s0 + 128]; rl = ref[f"m{j}.top_logprobs"][s0:s0 + 128].astype(mx.float32)
                qv = mx.take_along_axis(lp, rt, -1)
                rp = mx.softmax(rl, -1); qp = mx.softmax(qv, -1)
                kl = mx.sum(rp * (mx.log(rp + 1e-12) - mx.log(qp + 1e-12)), -1)
                am = mx.argmax(lp, -1)
                nxt = ids[s0 + 2: s0 + 2 + lp.shape[0]]; n = nxt.shape[0]
                mx.eval(kl, am)
                kls.append(np.asarray(kl)); agree += int(mx.sum(am == rt[:, 0]).item())
                acc_q += int(mx.sum(am[:n] == nxt).item()); acc_r += int(mx.sum(rt[:n, 0] == nxt).item()); npos += n
        if a.mode == "ref":
            out[f"m{j}.top_ids"] = mx.concatenate(tops); out[f"m{j}.top_logprobs"] = mx.concatenate(lps)
        mx.clear_cache()
    g_pct = 100 * g_acc / max(g_n, 1)
    if a.mode == "ref":
        print(f"bf16 MTP greedy acceptance (argmax_t == main argmax_t+1): {g_pct:.2f}% over {g_n} positions", flush=True)
        if mref is not None and g_pct < a.min_accept:
            raise SystemExit(f"MTP FORWARD SUSPECT: bf16 acceptance {g_pct:.2f}% < {a.min_accept}% -> fix the forward before calibrating")
        mx.save_safetensors(a.out, out, metadata={"what": "bf16 MTP head top-128 log-probs (position t predicts token t+2)",
                                                  "bf16_greedy_acceptance_pct": f"{g_pct:.3f}"})
        print(f"DONE mtp ref {len(out)//2} sequences {(time.time()-t0)/60:.1f} min", flush=True)
        return
    k_ = np.concatenate(kls); tot = int(k_.size)
    res = {"bundle": a.bundle, "positions": tot, "median_kl": float(np.median(k_)), "mean_kl": float(k_.mean()),
           "top1_agree_with_bf16_mtp_pct": 100 * agree / tot,
           "acceptance_proxy_bundle_pct": 100 * acc_q / max(npos, 1), "acceptance_proxy_bf16_pct": 100 * acc_r / max(npos, 1),
           "greedy_acceptance_vs_bf16_main_pct": g_pct}
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
