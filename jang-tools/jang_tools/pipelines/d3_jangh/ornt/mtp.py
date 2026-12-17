"""Ornith-1.5-122B native MTP head on the Spark: calibration statistics + per-expert Hessians, and the BF16 reference
(INTERNAL, 2026-10-17). Port of q38t.mtp to the qwen3-next / qwen3_5 MTP layout:

  h      = main-model hidden after layer 47 (capture.py hidden store, PRE final norm); --h post applies the final norm
           first (vLLM's Qwen3.5 / Qwen3-Next model returns the NORMED stream to its MTP drafter)
  e      = embed_tokens(ids[t+1])
  fused  = fc( cat( pre_fc_norm_embedding(e), pre_fc_norm_hidden(h) ) )        (D, 2D) linear; (1+w) RMSNorms
  o      = DecoderLayer(full attention + MoE)(fused)                             experts stored UNSTACKED -> stacked here
  logits = lm_head( mtp.norm(o) )                                               position t predicts token t+2
Outputs: mtp_stats.safetensors (<module>.diag/.rows/.amax, MLX naming mtp.layers.0.*, + MoE stats), mtp_hess.safetensors
(capture-v3), hess_dense_mtp.safetensors (DenseH groups incl. fc), mtp_ref.safetensors (m{j}.top_ids / top_logprobs)
with the BF16 greedy acceptance printed and gated (fail closed < --min-accept).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ornt.common import Guard, HiddenStore, Source, Timer, cuda_gib, jdump, mem_avail_gib, rss_gib, set_exact  # noqa: E402
from ornt import hess as HS  # noqa: E402
from ornt import moe as MOE  # noqa: E402
from ornt import capture as C  # noqa: E402

DEV = C.DEV
TOPK = 128
log = C.log


class StackedSource:
    """Source view that presents the MTP layer's per-expert tensors as the stacked gate_up_proj / down_proj."""

    def __init__(self, src: Source, E: int):
        self.src, self.E = src, E

    def keys(self, prefix):
        ks = [k for k in self.src.keys(prefix) if ".mlp.experts." not in k]
        return ks + [prefix + "mlp.experts.gate_up_proj", prefix + "mlp.experts.down_proj"]

    def get(self, k):
        if k.endswith("mlp.experts.gate_up_proj"):
            b = k[: -len("gate_up_proj")]
            return torch.stack([torch.cat([self.src.get(f"{b}{e}.gate_proj.weight"), self.src.get(f"{b}{e}.up_proj.weight")], 0)
                                for e in range(self.E)])
        if k.endswith("mlp.experts.down_proj"):
            b = k[: -len("down_proj")]
            return torch.stack([self.src.get(f"{b}{e}.down_proj.weight") for e in range(self.E)])
        return self.src.get(k)


class MTPHead:
    def __init__(self, src: Source, tcfg):
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
        mcfg = copy.deepcopy(tcfg)
        mcfg.num_hidden_layers = 1
        mcfg.layer_types = ["full_attention"]
        D = tcfg.hidden_size
        self.layer = C.build(lambda: M.Qwen3_5MoeDecoderLayer(mcfg, 0), StackedSource(src, tcfg.num_experts), "mtp.layers.0.")
        mk = lambda name: C.build(lambda: M.Qwen3_5MoeRMSNorm(D, eps=tcfg.rms_norm_eps), src, f"mtp.{name}.")
        self.norm_e, self.norm_h, self.norm_o = mk("pre_fc_norm_embedding"), mk("pre_fc_norm_hidden"), mk("norm")
        self.fc = src.get("mtp.fc.weight").to(DEV)
        assert self.fc.shape == (D, 2 * D), self.fc.shape
        handled = {"mtp.fc.weight", "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight"}
        other = [k for k in src.keys("mtp.") if k not in handled and not k.startswith("mtp.layers.0.")]
        assert not other, f"unhandled mtp tensors: {other}"
        self.fc_x2 = torch.zeros(2 * D, device=DEV); self.fc_n = 0; self.fc_am = torch.zeros(2 * D, device=DEV)
        self.fc_H = torch.zeros((2 * D, 2 * D), device=DEV)

    @torch.no_grad()
    def fuse(self, h, e, record: bool):
        x = torch.cat([self.norm_e(e), self.norm_h(h)], dim=-1)                 # (1, T, 2D) bf16
        if record:
            xf = x.reshape(-1, x.shape[-1]).float()
            self.fc_x2 += (xf * xf).sum(0); self.fc_n += xf.shape[0]; torch.maximum(self.fc_am, xf.abs().amax(0), out=self.fc_am)
            self.fc_H.addmm_(xf.T, xf)
        return torch.nn.functional.linear(x, self.fc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "ref"])
    ap.add_argument("--model", required=True); ap.add_argument("--seqs", required=True)
    ap.add_argument("--hidden-json", required=True); ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hess-out", default=None); ap.add_argument("--dense-out", default=None)
    ap.add_argument("--h", default="post", choices=["pre", "post"], help="main hidden before / after the final norm")
    ap.add_argument("--main-ref", default=None); ap.add_argument("--min-accept", type=float, default=50.0)
    ap.add_argument("--limit-seqs", type=int, default=0)
    ap.add_argument("--bundle", default=None, help="score a bundle's MTP head (weights via ornt.bundle_source); mode ref only")
    ap.add_argument("--compare", default=None, help="BF16 mtp_ref.safetensors: report top-1 agreement with the BF16 MTP head")
    a = ap.parse_args()
    assert not a.bundle or a.mode == "ref"
    torch.set_grad_enabled(False)
    set_exact(); guard = Guard(); tm = Timer()
    torch.cuda.set_per_process_memory_fraction(0.35)
    if a.bundle:
        from ornt.bundle_source import BundleSource
        src = BundleSource(a.bundle)
    else:
        src = Source(a.model)
    cfg = C.load_cfg(a.model); tcfg = cfg.text_config
    E, D, I, k = tcfg.num_experts, tcfg.hidden_size, tcfg.moe_intermediate_size, tcfg.num_experts_per_tok
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    hmeta = json.loads(Path(a.hidden_json).read_text())
    assert hmeta["next_layer"] == tcfg.num_hidden_layers and hmeta.get("pre_norm"), hmeta
    allseqs = {json.loads(l)["j"]: json.loads(l) for l in open(a.seqs)}
    order = hmeta["order"]; offsets = [tuple(o) for o in hmeta["offsets"]]
    store = HiddenStore(Path(a.work) / hmeta["store"], offsets, hmeta["width"], create=False)
    sel = [(q, j, allseqs[j]) for q, j in enumerate(order) if (a.mode == "capture") != allseqs[j]["ref"]]
    if a.limit_seqs:
        sel = sel[: a.limit_seqs]
    log(f"mtp {a.mode} (h={a.h}): {len(sel)} sequences, {sum(len(s['ids']) for _, _, s in sel)} tokens")
    emb = src.get(C.LM + "embed_tokens.weight").to(DEV)
    head_w = src.get("lm_head.weight").to(DEV)
    fnorm = C.build(lambda: M.Qwen3_5MoeRMSNorm(D, eps=tcfg.rms_norm_eps), src, C.LM + "norm.")
    mtp = MTPHead(src, tcfg)
    rot = C.Rotary(tcfg)
    pos_dir = Path(a.work) / "pos"

    def run(q, s, record_fc):
        T = len(s["ids"])
        ids = torch.tensor(s["ids"], device=DEV)
        h = store.get(q, DEV)[: T - 1]
        if a.h == "post":
            h = fnorm(h)
        e = emb[ids[1:]]
        if "image" in s:                                   # image rows: the row's M-RoPE positions of tokens 1..T-1
            pos3 = torch.load(pos_dir / f"p{s['j']}.pt", weights_only=True).to(DEV).long()[:, :, 1:]
        else:
            pos3 = torch.arange(T - 1, device=DEV).view(1, 1, -1).expand(3, 1, -1)
        fused = mtp.fuse(h[None], e[None], record=record_fc)
        cos, sin = rot(pos3)
        o = mtp.layer(fused, position_embeddings=(cos, sin), attention_mask=C.causal_mask(T - 1), position_ids=None, past_key_values=None)
        return ids, o
    from safetensors.numpy import save_file
    if a.mode == "capture":
        spill = HS.Spill(Path(a.work) / "spill" / "mtp", E) if a.hess_out else None
        st = HS.LayerStats(E, D, I, k, 8192, 2048, seed=7, spill=spill, device=DEV)
        rd = HS.ResidentDiag(); rd.install(mtp.layer, "mtp.layers.0")
        groups = {**C.DENSE_GROUPS["full_attention"], **C.DENSE_GROUPS["moe"]}
        dh = C.DenseH(); dh.install(mtp.layer, groups)
        o_x2 = torch.zeros(D, device=DEV); o_n = 0; o_am = torch.zeros(D, device=DEV); Ho = torch.zeros((D, D), device=DEV)
        rec = [None]; MOE.install(mtp.layer.mlp, rec)
        n_cal = 0
        for n_, (q, j, s) in enumerate(sel):
            if n_ % 100 == 0:
                guard.check(f"mtp seq {n_}")
            if len(s["ids"]) < 3:
                continue
            cal_te = n_cal % 10 == 9; n_cal += 1
            rec[0] = st.recorder(heldout_reservoir=cal_te)
            rd.enabled = dh.enabled = not cal_te
            ids, o = run(q, s, record_fc=not cal_te)
            if not cal_te:
                no = mtp.norm_o(o[0]).float()
                o_x2 += (no * no).sum(0); o_n += no.shape[0]; torch.maximum(o_am, no.abs().amax(0), out=o_am); Ho.addmm_(no.T, no)
            if n_ % 200 == 0 and n_:
                log(f"  mtp capture {n_}/{len(sel)} ({tm.min():.1f} min) rss {rss_gib():.1f} GiB avail {mem_avail_gib():.0f} GiB cuda {cuda_gib()[1]:.1f} GiB")
        rd.uninstall(); dh.uninstall()
        stats = rd.dump()
        stats["mtp.fc.diag"] = (mtp.fc_x2 / max(mtp.fc_n, 1)).cpu().numpy(); stats["mtp.fc.rows"] = np.array([float(mtp.fc_n)], np.float32)
        stats["mtp.fc.amax"] = mtp.fc_am.cpu().numpy()
        stats["mtp.lm_head.diag"] = (o_x2 / max(o_n, 1)).cpu().numpy(); stats["mtp.lm_head.rows"] = np.array([float(o_n)], np.float32)
        stats["mtp.lm_head.amax"] = o_am.cpu().numpy()
        stats.update(st.stats_dict("mtp.layers.0"))
        stats = {kk: v for kk, v in stats.items() if v.size > 0}
        save_file(stats, a.out)
        if a.dense_out:
            dh.save(Path(a.dense_out), groups, "mtp.layers.0.")
            extra = {"fc.H": (mtp.fc_H / max(mtp.fc_n, 1)).cpu().numpy(), "fc.x2": stats["mtp.fc.diag"],
                     "fc.n": np.array([float(mtp.fc_n)], np.float32), "head.H": (Ho / max(o_n, 1)).cpu().numpy(),
                     "head.x2": stats["mtp.lm_head.diag"], "head.n": np.array([float(o_n)], np.float32)}
            save_file(extra, str(Path(a.dense_out).with_name("hess_dense_mtp_fc_head.safetensors")),
                      metadata={"groups": json.dumps({"fc": ["mtp.fc"], "head": ["lm_head (mtp input: mtp.norm output)"]})})
        if spill is not None:
            spill.flush()
            diag = HS.build_hess_file(spill, Path(a.hess_out), E, D, I, DEV); spill.remove()
            jdump(diag, Path(a.hess_out).with_suffix(".json")); log("mtp hess:", json.dumps(diag))
        log(f"DONE mtp capture: {len(stats)} stat tensors, experts>=1000 rows {int((st.e_cnt.cpu().numpy() >= 1000).sum())}/{E}, {tm.min():.1f} min")
        return 0
    mref = None
    if a.main_ref:
        from safetensors.numpy import load_file
        mref = load_file(a.main_ref)
    cref = None
    if a.compare:
        from safetensors.numpy import load_file
        cref = load_file(a.compare)
    agree = agree_n = 0
    out = {}; g_acc = g_n = 0; acc_self = acc_n = 0
    for n_, (q, j, s) in enumerate(sel):
        if n_ % 100 == 0:
            guard.check(f"mtp ref {n_}")
        if len(s["ids"]) < 3:
            continue
        ids, o = run(q, s, record_fc=False)
        no = mtp.norm_o(o[0])
        tops, lps = [], []
        for s0 in range(0, no.shape[0], 128):
            lg = (no[s0:s0 + 128] @ head_w.T).float(); lp = lg - torch.logsumexp(lg, -1, keepdim=True)
            tv, top = torch.topk(lp, TOPK, dim=-1)
            am = top[:, 0]
            nxt = ids[s0 + 2: s0 + 2 + lp.shape[0]]; n = nxt.shape[0]
            acc_self += int((am[:n] == nxt).sum().item()); acc_n += n
            if mref is not None:
                mn = torch.from_numpy(mref[f"p{j}.top_ids"][s0 + 1: s0 + 1 + lp.shape[0], 0].astype(np.int64)).to(DEV); m_ = mn.shape[0]
                g_acc += int((am[:m_] == mn).sum().item()); g_n += m_
            if cref is not None:
                rt = torch.from_numpy(cref[f"m{j}.top_ids"][s0:s0 + lp.shape[0], 0].astype(np.int64)).to(DEV)
                agree += int((am[: rt.shape[0]] == rt).sum().item()); agree_n += rt.shape[0]
            tops.append(top.to(torch.int32).cpu().numpy()); lps.append(tv.cpu().numpy())
        out[f"m{j}.top_ids"] = np.concatenate(tops); out[f"m{j}.top_logprobs"] = np.concatenate(lps)
    g_pct = 100 * g_acc / max(g_n, 1); s_pct = 100 * acc_self / max(acc_n, 1)
    tag = "bundle" if a.bundle else "bf16"
    log(f"{tag} MTP (h={a.h}): argmax_t == actual t+2 {s_pct:.2f}% ({acc_n} pos); greedy acceptance vs main argmax_t+1 {g_pct:.2f}% ({g_n} pos)"
        + (f"; top-1 agreement with the BF16 MTP head {100*agree/max(agree_n,1):.2f}% ({agree_n} pos)" if cref is not None else ""))
    if cref is not None:
        jdump({"accept_vs_bf16_main_pct": g_pct, "actual_t2_pct": s_pct, "agree_bf16_mtp_pct": 100 * agree / max(agree_n, 1),
               "positions": agree_n, "h": a.h}, Path(a.out).with_suffix(".json"))
    if mref is not None and g_pct < a.min_accept:
        raise SystemExit(f"MTP FORWARD SUSPECT: acceptance {g_pct:.2f}% < {a.min_accept}%")
    save_file(out, a.out, metadata={"what": "bf16 MTP top-128 log-probs (position t predicts t+2)", "h": a.h,
                                    "bf16_greedy_acceptance_pct": f"{g_pct:.3f}", "bf16_actual_t2_pct": f"{s_pct:.3f}"})
    log(f"DONE mtp ref {len(out)//2} sequences ({tm.min():.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
