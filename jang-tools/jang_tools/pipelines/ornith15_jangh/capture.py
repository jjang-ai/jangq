"""Layer-streamed EXACT BF16 capture of Ornith-1.5-122B (qwen3_5_moe) on erics-dgx-spark (INTERNAL, 2026-10-17).

Port of q38t.capture (Qwen3.8-Flash-Next) to qwen3_5_moe. One transformers `Qwen3_5MoeDecoderLayer` at a time on CUDA;
every sequence's residual stream (T, D) lives in a plain disk file and goes through the layer before the next one loads.
Image rows: the BF16 vision tower runs once at the start (source processor pixels), its merged features replace the
<|image_pad|> embeddings and the row keeps its 3-D M-RoPE positions (get_rope_index). Produces:
  <out>/stats.safetensors      per-layer MoE statistics (moe.py / hess.py schema) + per-linear .diag/.rows/.amax
                               (MLX runtime naming `language_model.model.layers.L.<path>`, vision `vision_tower.<path>`)
  <out>/hess/L{L:02d}.safetensors   per-expert centered covariances (capture-v3 schema: gu = gate_up input, dn = down input)
  <out>/hess_dense/L{L:02d}.safetensors  raw second moments of the non-expert linear inputs (boltt DenseH schema:
                               {g}.H, {g}.x2, n; metadata groups) + head.safetensors (final-norm output) + vision.safetensors
  <out>/ref.safetensors        held-out top-128 log-probs / nll / <tool_call> log-prob (p{j}.*), plus p{j}.spans
  <work>/hs_*.u16 + <out>/hidden.json   final PRE-norm hidden states (input of the MTP stage)
Modes: capture (everything), ref (held-out sequences only, no statistics). Resumable per layer (<work>/state.json), with
mid-layer checkpoints on a memory stop. TF32 off. Run ALONE on the GPU, under guard_mine.sh.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ornt.common import (Guard, HiddenStore, Source, StopRequested, Timer, cuda_gib, drop_file_cache, fsync_path, jdump,  # noqa: E402
                         mem_avail_gib, rss_gib, set_exact)
from ornt import hess as HS  # noqa: E402
from ornt import moe as MOE  # noqa: E402

TOPK = 128
DEV = torch.device(os.environ.get("ORNT_DEVICE", "cuda"))
ATTN_IMPL = os.environ.get("ORNT_ATTN", "sdpa")
LM = "model.language_model."
MLX_LM = "language_model.model."                  # mlx_vlm qwen3_5_moe runtime naming of the text decoder
DENSE_GROUPS = {                                   # group -> (module whose INPUT is the group's input, consumers)
    "linear_attention": {"gdn_in": ("linear_attn.in_proj_qkv", ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                                                 "linear_attn.in_proj_b", "linear_attn.in_proj_a"]),
                         "gdn_out": ("linear_attn.out_proj", ["linear_attn.out_proj"])},
    "full_attention": {"attn_in": ("self_attn.q_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
                       "o_in": ("self_attn.o_proj", ["self_attn.o_proj"])},
    "moe": {"moe_in": ("mlp.shared_expert.gate_proj", ["mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                                                        "mlp.shared_expert_gate", "mlp.experts.gate_up_proj"]),
            "shexp_down": ("mlp.shared_expert.down_proj", ["mlp.shared_expert.down_proj"])},
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_cfg(model_dir: str):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg.text_config._attn_implementation = ATTN_IMPL
    cfg.vision_config._attn_implementation = ATTN_IMPL
    return cfg


def prefetch(src: Source, prefix: str):
    import threading
    files = sorted({src.wm[k] for k in src.keys(prefix)})

    def run():
        for f in files:
            try:
                with open(src.d / f, "rb", buffering=0) as fh:
                    while fh.read(64 << 20):
                        pass
            except OSError:
                return
    th = threading.Thread(target=run, daemon=True); th.start()
    return th


def build(cls_ctor, src: Source, prefix: str, real: bool = False):
    """Instantiate a module (bf16) and load the checkpoint tensors under `prefix` strictly, on CUDA.
    Default: built on meta + to_empty (no init cost) — only legal when the module has NO non-persistent buffers (those are
    not in the checkpoint, so to_empty would leave them as garbage: 2026-10-17 the vision rotary inv_freq). real=True
    builds it normally on the CPU (computed buffers intact) and moves it."""
    prev = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        if real:
            m = cls_ctor()
        else:
            with torch.device("meta"):
                m = cls_ctor()
    finally:
        torch.set_default_dtype(prev)
    npb = [f"{mn}.{b}" for mn, mod in m.named_modules() for b in mod._non_persistent_buffers_set]
    if not real:
        assert not npb, f"{prefix}: non-persistent buffers {npb[:4]} would be garbage after to_empty -> build(real=True)"
        m = m.to_empty(device=DEV)
    sd = {k[len(prefix):]: src.get(k) for k in src.keys(prefix)}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    # buffers that are derived, not stored (rotary inv_freq etc.) may be missing; parameters may not
    pnames = {n for n, _ in m.named_parameters()}
    miss_p = [x for x in missing if x in pnames]
    assert not miss_p and not unexpected, (prefix, miss_p[:5], unexpected[:5])
    for n, b in m.named_buffers():
        if n in missing:
            raise AssertionError(f"{prefix}: buffer {n} not in checkpoint and not re-initialized")
    if real:
        m = m.to(DEV)
    for n_, p_ in m.named_parameters():
        assert p_.device.type == DEV.type and p_.dtype == torch.bfloat16, (n_, p_.dtype, p_.device)
    m.eval()
    return m


class DenseH:
    """Raw second moments (fp32, GPU) of the inputs of a layer's non-expert linear groups, calibration tokens only."""

    def __init__(self):
        self.H, self.x2, self.n = {}, {}, {}
        self.handles = []
        self.enabled = True
        self.stats_from = 0

    def install(self, root: torch.nn.Module, groups: dict):
        mods = dict(root.named_modules())
        for g, (tap, _) in groups.items():
            def hook(mod, args, _g=g):
                if not self.enabled:
                    return
                x = args[0]
                if self.stats_from:
                    x = x[:, self.stats_from:] if x.ndim == 3 else x[self.stats_from:]
                X = x.reshape(-1, x.shape[-1]).float()
                if X.shape[0] == 0:
                    return
                if _g not in self.H:
                    self.H[_g] = torch.zeros((X.shape[1], X.shape[1]), dtype=torch.float32, device=X.device)
                    self.x2[_g] = torch.zeros(X.shape[1], dtype=torch.float32, device=X.device); self.n[_g] = 0
                self.H[_g].addmm_(X.T, X); self.x2[_g] += (X * X).sum(0); self.n[_g] += X.shape[0]
            self.handles.append(mods[tap].register_forward_pre_hook(hook))

    def uninstall(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def state(self):
        return {g: (self.H[g].cpu(), self.x2[g].cpu(), self.n[g]) for g in self.H}

    def load_state(self, s):
        for g, (H, x2, n) in s.items():
            self.H[g], self.x2[g], self.n[g] = H.to(DEV), x2.to(DEV), n

    def save(self, path: Path, groups: dict, prefix: str):
        from safetensors.numpy import save_file
        out = {}
        for g in self.H:
            n = max(self.n[g], 1)
            out[f"{g}.H"] = (self.H[g] / n).cpu().numpy(); out[f"{g}.x2"] = (self.x2[g] / n).cpu().numpy()
            out[f"{g}.n"] = np.array([float(self.n[g])], np.float32)
        out["n"] = np.array([float(max(self.n.values()) if self.n else 0)], np.float32)
        meta = {"groups": json.dumps({g: [f"{prefix}{c}" for c in groups[g][1]] for g in self.H})}
        tmp = path.with_suffix(".tmp.safetensors")
        save_file(out, str(tmp), metadata=meta); tmp.replace(path)


_MASKS = {}


def causal_mask(T: int):
    if T not in _MASKS:
        _MASKS.clear()
        _MASKS[T] = torch.ones((T, T), dtype=torch.bool, device=DEV).tril_()[None, None]
    return _MASKS[T]


class Rotary:
    def __init__(self, tcfg):
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
        self.r = M.Qwen3_5MoeTextRotaryEmbedding(tcfg).to(DEV)

    @torch.no_grad()
    def __call__(self, pos3: torch.Tensor):                 # (3, 1, T) long
        dummy = torch.zeros(1, dtype=torch.bfloat16, device=DEV)
        return self.r(dummy, pos3)


def rope_index_fn(cfg):
    """Bound Qwen3_5MoeModel.get_rope_index on a stub that only carries the config (no weights)."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    stub = types.SimpleNamespace(config=cfg)
    stub.get_vision_position_ids = types.MethodType(M.Qwen3_5MoeModel.get_vision_position_ids, stub)
    return types.MethodType(M.Qwen3_5MoeModel.get_rope_index, stub)


@torch.no_grad()
def reference_for(normed: torch.Tensor, head_w: torch.Tensor, ids: np.ndarray, tc_id: int, block: int = 128) -> dict:
    T = normed.shape[0]
    tops, lps, nll, lptc = [], [], [], []
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(DEV)
    for s0 in range(0, T, block):
        lg = (normed[s0:s0 + block] @ head_w.T).float()
        lp = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
        tv, top = torch.topk(lp, TOPK, dim=-1)
        b = lp.shape[0]
        nxt = ids_t[s0 + 1: s0 + 1 + b]
        n = -lp[: nxt.shape[0]].gather(1, nxt[:, None])[:, 0]
        tops.append(top.to(torch.int32)); lps.append(tv); nll.append(n); lptc.append(lp[:, tc_id])
    return {"top_ids": torch.cat(tops).cpu().numpy(), "top_logprobs": torch.cat(lps).cpu().numpy(),
            "nll_actual": torch.cat(nll).cpu().numpy(), "lp_toolcall": torch.cat(lptc).cpu().numpy()}


@torch.no_grad()
def compare_for(normed, head_w, ids, tc_id, ref_top, ref_lp, block: int = 128) -> dict:
    """Per position vs the BF16 reference: KL(ref || q) over the reference's top-128 (both renormalized), top-1
    agreement, q's NLL of the actual next token, q's log-prob of <tool_call>."""
    T = normed.shape[0]
    rt = torch.from_numpy(ref_top.astype(np.int64)).to(DEV); rl = torch.from_numpy(ref_lp.astype(np.float32)).to(DEV)
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(DEV)
    kl, t1, nll, lptc = [], [], [], []
    for s0 in range(0, T, block):
        lg = (normed[s0:s0 + block] @ head_w.T).float()
        lp = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
        b = lp.shape[0]
        qs = lp.gather(1, rt[s0:s0 + b])
        p_r = torch.softmax(rl[s0:s0 + b], dim=-1); lq = torch.log_softmax(qs, dim=-1); lr = torch.log_softmax(rl[s0:s0 + b], dim=-1)
        kl.append((p_r * (lr - lq)).sum(-1)); t1.append((lp.argmax(-1) == rt[s0:s0 + b, 0]).to(torch.int8))
        nxt = ids_t[s0 + 1: s0 + 1 + b]
        nll.append(-lp[: nxt.shape[0]].gather(1, nxt[:, None])[:, 0]); lptc.append(lp[:, tc_id])
    return {"kl": torch.cat(kl).cpu().numpy(), "top1": torch.cat(t1).cpu().numpy(), "nll_q": torch.cat(nll).cpu().numpy(),
            "lp_toolcall_q": torch.cat(lptc).cpu().numpy()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--mode", default="capture", choices=["capture", "ref"])
    ap.add_argument("--limit-seqs", type=int, default=0); ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--no-hess", action="store_true"); ap.add_argument("--reservoir", type=int, default=8192)
    ap.add_argument("--reservoir-te", type=int, default=4096)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--bundle", default=None, help="score an assembled JANG bundle (weights via ornt.bundle_source); --model = source config")
    ap.add_argument("--compare", default=None, help="BF16 ref.safetensors: write per-position metrics (metrics.safetensors) instead of a ref")
    a = ap.parse_args()
    assert not a.bundle or a.mode == "ref", "--bundle only scores (mode ref)"
    torch.set_grad_enabled(False)
    set_exact()
    if DEV.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("ORNT_CUDA_FRACTION", "0.35")))
    guard = Guard(); tm = Timer()
    out = Path(a.out); work = Path(a.work)
    out.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    (out / "stats_parts").mkdir(exist_ok=True)
    cap = a.mode == "capture"
    hess_dir = out / "hess" if (cap and not a.no_hess) else None
    dense_dir = out / "hess_dense" if cap else None
    for d_ in (hess_dir, dense_dir):
        if d_:
            d_.mkdir(exist_ok=True)
    if a.bundle:
        from ornt.bundle_source import BundleSource
        src = BundleSource(a.bundle)
    else:
        src = Source(a.model)
    cfg = load_cfg(a.model); tcfg = cfg.text_config
    L = tcfg.num_hidden_layers; D = tcfg.hidden_size; E = tcfg.num_experts
    I = tcfg.moe_intermediate_size; k = tcfg.num_experts_per_tok
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    # ---- sequences
    allseqs = [json.loads(l) for l in open(a.seqs)]
    seqs = allseqs if cap else [s for s in allseqs if s["ref"]]
    if a.limit_seqs:
        seqs = seqs[: a.limit_seqs]
    n_cal = 0
    for s in seqs:
        s["cal_te"] = False
        if not s["ref"]:
            s["cal_te"] = n_cal % 10 == 9; n_cal += 1
    corpus_sha = hashlib.sha256(json.dumps([(s["j"], len(s["ids"])) for s in seqs]).encode()).hexdigest()[:16]
    tok_of = lambda f: sum(len(s["ids"]) for s in seqs if f(s))
    log(f"{len(seqs)} sequences / {tok_of(lambda s: True)} tokens; held-out {tok_of(lambda s: s['ref'])}, "
        f"cal_tr {tok_of(lambda s: not s['ref'] and not s['cal_te'])}, cal_te {tok_of(lambda s: s['cal_te'])}; "
        f"image rows {sum(1 for s in seqs if 'image' in s)}; mode {a.mode}")
    offsets, p = [], 0
    for s in seqs:
        offsets.append((p, len(s["ids"]))); p += len(s["ids"])
    pos_dir = work / "pos"; pos_dir.mkdir(exist_ok=True)
    # ---- state / hidden stores
    state_p = work / "state.json"
    state = json.loads(state_p.read_text()) if (state_p.exists() and not a.fresh) else None
    if state and (state.get("corpus_sha") != corpus_sha or state.get("mode") != a.mode):
        log("state.json belongs to another run; starting fresh"); state = None
    start = state["next_layer"] if state else 0
    stores = [HiddenStore(work / "hs_0.u16", offsets, D, create=state is None),
              HiddenStore(work / "hs_1.u16", offsets, D, create=state is None)]
    if state is None:
        emb = src.get(LM + "embed_tokens.weight").to(DEV)
        img_rows = [j for j, s in enumerate(seqs) if "image" in s]
        vis = None
        if img_rows:
            from PIL import Image
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(os.environ.get("ORNT_PROCESSOR", a.model))
            vis = build(lambda: M.Qwen3_5MoeVisionModel(cfg.vision_config), src, "model.visual.", real=True)
            rope_index = rope_index_fn(cfg)
            vrd = HS.ResidentDiag(); vdh = DenseH()
            if cap:
                vrd.install(vis, "vision_tower")
                vg = {}
                for path, m_ in vis.named_modules():
                    if isinstance(m_, torch.nn.Linear):
                        vg[path] = (path, [path])
                vdh.install(vis, vg)
            img_id = cfg.image_token_id
        for j, s in enumerate(seqs):
            ids = torch.tensor(s["ids"], device=DEV)
            x = emb[ids]
            if "image" in s:
                im = Image.open(s["image"]["file"]).convert("RGB")
                pv = proc.image_processor(images=[im], return_tensors="pt")
                grid = pv["image_grid_thw"].to(DEV)
                assert grid[0].tolist() == s["image"]["grid_thw"], (grid, s["image"]["grid_thw"])
                vrd.enabled = vdh.enabled = cap and not s["ref"]
                feats = vis(pv["pixel_values"].to(DEV, torch.bfloat16), grid_thw=grid).pooler_output
                mask = ids == img_id
                assert int(mask.sum()) == feats.shape[0], (int(mask.sum()), feats.shape)
                x = x.clone(); x[mask] = feats.to(x.dtype)
                tt = mask.to(torch.int32)[None]
                pos3, _ = rope_index(ids[None], tt, image_grid_thw=grid)
                torch.save(pos3.to("cpu").to(torch.int32), pos_dir / f"p{s['j']}.pt")
            stores[0].put(j, x)
        if vis is not None and cap:
            vrd.uninstall(); vdh.uninstall()
            np.savez(out / "stats_parts" / "vision.npz", **vrd.dump())
            vdh.save(dense_dir / "vision.safetensors", vg, "vision_tower.")
            del vis
        del emb; torch.cuda.empty_cache()
        stores[0].flush()
        jdump({"next_layer": 0, "corpus_sha": corpus_sha, "mode": a.mode, "offsets": offsets}, state_p)
        log(f"embeddings written ({len(img_rows)} image rows through the BF16 vision tower; {tm.min():.1f} min)")
    else:
        log(f"resuming at layer {start}")
    rot = Rotary(tcfg)
    pos_cache: dict[int, torch.Tensor] = {}

    def pos3_for(s):
        if "image" in s:
            return torch.load(pos_dir / f"p{s['j']}.pt", weights_only=True).to(DEV).long()
        T = len(s["ids"])
        if T not in pos_cache:
            pos_cache.clear(); pos_cache[T] = torch.arange(T, device=DEV).view(1, 1, -1).expand(3, 1, -1)
        return pos_cache[T]

    nL = a.max_layers or L
    pf = prefetch(src, f"{LM}layers.{start}.") if start < nL else None
    for i in range(start, nL):
        tl = time.time()
        if pf is not None:
            pf.join()
        layer = build(lambda: M.Qwen3_5MoeDecoderLayer(tcfg, i), src, f"{LM}layers.{i}.")
        pf = prefetch(src, f"{LM}layers.{i + 1}.") if i + 1 < nL else None
        lt = tcfg.layer_types[i]
        full_attn = lt == "full_attention"
        mlx_prefix = f"{MLX_LM}layers.{i}"
        groups = {**DENSE_GROUPS[lt], **DENSE_GROUPS["moe"]}
        hin, hout = stores[i % 2], stores[(i + 1) % 2]
        st = rd = spill = dh = None
        rec_ref = [None]
        partial_p = work / f"partial_L{i:02d}.pt"
        start_seq = 0
        if cap:
            resume_partial = partial_p.exists()
            spill = HS.Spill(work / "spill" / f"L{i:02d}", E, resume=resume_partial) if hess_dir else None
            st = HS.LayerStats(E, D, I, k, a.reservoir, a.reservoir_te, seed=1000 + i, spill=spill, device=DEV)
            rd = HS.ResidentDiag(); rd.install(layer, mlx_prefix)
            dh = DenseH(); dh.install(layer, groups)
            MOE.install(layer.mlp, rec_ref)
            if resume_partial:
                ps = torch.load(partial_p, weights_only=False)
                if ps.get("corpus_sha") == corpus_sha and ps.get("layer") == i:
                    st.load_state(ps["stats"]); rd.load_state(ps["resident"], DEV); dh.load_state(ps["dense"])
                    start_seq = int(ps["next_seq"])
                    log(f"  layer {i}: resuming mid-layer at seq {start_seq}")
                else:
                    log(f"  layer {i}: stale partial checkpoint ignored"); partial_p.unlink()
                    if spill is not None:
                        spill.remove(); spill = HS.Spill(work / "spill" / f"L{i:02d}", E); st.spill = spill
        try:
            for j, s in enumerate(seqs):
                if j < start_seq:
                    continue
                try:
                    guard.check(f"layer {i} seq {j}")
                except StopRequested:
                    if st is not None:
                        if spill is not None:
                            spill.flush()
                        torch.save({"corpus_sha": corpus_sha, "layer": i, "next_seq": j, "stats": st.state(),
                                    "resident": rd.state(), "dense": dh.state()}, partial_p)
                        log(f"  layer {i}: mid-layer checkpoint at seq {j}")
                    raise
                h = hin.get(j, DEV)[None]
                if st is not None:
                    if s["ref"]:
                        rec_ref[0] = None; rd.enabled = dh.enabled = False
                    else:
                        sf = int(s.get("stats_from", 0) or 0)
                        rec_ref[0] = st.recorder(heldout_reservoir=s["cal_te"], stats_from=sf)
                        rd.enabled = dh.enabled = not s["cal_te"]; rd.stats_from = dh.stats_from = sf
                T = h.shape[1]
                cos, sin = rot(pos3_for(s))
                o = layer(h, position_embeddings=(cos, sin), attention_mask=causal_mask(T) if full_attn else None,
                          position_ids=None, past_key_values=None)
                hout.put(j, o[0])
                if j % 100 == 99:
                    hin.drop_cache(); hout.drop_cache()
                if j % 400 == 0 and j:
                    log(f"  layer {i} seq {j}/{len(seqs)} {(time.time()-tl)/60:.1f} min  rss {rss_gib():.1f} GiB  "
                        f"avail {mem_avail_gib():.0f} GiB  cuda {cuda_gib()[0]:.1f}/{cuda_gib()[1]:.1f} GiB")
        except StopRequested as e:
            log(f"STOP requested: {e}")
            if spill is not None and not partial_p.exists():
                spill.remove()
            hout.flush(); return 3
        hout.flush()
        extra = ""
        if st is not None:
            parts = st.stats_dict(mlx_prefix)
            rd.uninstall(); parts.update(rd.dump())
            np.savez(out / "stats_parts" / f"L{i:02d}.npz", **parts)
            dh.uninstall(); dh.save(dense_dir / f"L{i:02d}.safetensors", groups, f"{mlx_prefix}.")
            extra = f"  experts>=1000 rows {int((st.e_cnt.cpu().numpy() >= 1000).sum())}/{E}"
            if spill is not None:
                spill.flush()
                t2 = time.time()
                diag = HS.build_hess_file(spill, hess_dir / f"L{i:02d}.safetensors", E, D, I, DEV)
                spill.remove()
                diag["seconds"] = time.time() - t2
                jdump(diag, hess_dir / f"L{i:02d}.json")
                extra += (f"  H rows/expert min {diag['rows_min']} median {int(diag['rows_median'])} var<=0 gu {diag['var_le0_gu']} "
                          f"dn {diag['var_le0_dn']} ({diag['seconds']:.0f}s)")
        if partial_p.exists():
            partial_p.unlink()
        layer.mlp.__dict__.pop("forward", None)      # MOE.install's bound method is a self-cycle: without this the routed
        del layer, st, rd, spill, dh                  # experts (4.5 GiB) of EVERY layer stayed on the GPU (2026-10-18)
        gc.collect(); src.close(); torch.cuda.empty_cache()
        hin.drop_cache(); hout.drop_cache()
        for f in {src.wm[k_] for k_ in src.keys(f"{LM}layers.{i}.")}:
            drop_file_cache(src.d / f)
        jdump({"next_layer": i + 1, "corpus_sha": corpus_sha, "mode": a.mode, "offsets": offsets}, state_p)
        log(f"layer {i:2d} {'ATT' if full_attn else 'GDN'} {time.time()-tl:6.1f}s  total {tm.min():.1f} min  rss {rss_gib():.1f} GiB "
            f"avail {mem_avail_gib():.0f} GiB cuda peak {cuda_gib()[1]:.1f} GiB" + extra)
    if a.max_layers:
        log("DEBUG STOP"); return 0
    final = stores[nL % 2]
    jdump({"store": final.path.name, "offsets": offsets, "order": [s["j"] for s in seqs], "width": D, "next_layer": nL,
           "seqs_file": a.seqs, "mode": a.mode, "pre_norm": True}, out / "hidden.json")
    # ---- head
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("ORNT_PROCESSOR", a.model))
    tc_id = tok.convert_tokens_to_ids("<tool_call>")
    assert isinstance(tc_id, int) and tc_id >= 0, tc_id
    norm = build(lambda: M.Qwen3_5MoeRMSNorm(D, eps=tcfg.rms_norm_eps), src, LM + "norm.")
    head_w = src.get("lm_head.weight").to(DEV)
    assert head_w.dtype == torch.bfloat16 and head_w.shape[1] == D
    ref = {}
    cmp = None
    if a.compare:
        from safetensors.numpy import load_file
        cmp = load_file(a.compare)
    n_ref = sum(1 for s in seqs if s["ref"])
    log(f"head stage: {n_ref} held-out sequences, {len(seqs) - n_ref} calibration sequences")
    sq = torch.zeros(D, dtype=torch.float32, device=DEV); am = torch.zeros(D, dtype=torch.float32, device=DEV); nrow = 0
    Hh = torch.zeros((D, D), dtype=torch.float32, device=DEV) if cap else None
    for j, s in enumerate(seqs):
        if j % 200 == 0:
            guard.check(f"head seq {j}")
        h = final.get(j, DEV)
        nh = norm(h)
        if s["ref"] and cmp is not None:
            jj = s["j"]
            r = compare_for(nh, head_w, np.asarray(s["ids"], np.int64), tc_id, cmp[f"p{jj}.top_ids"], cmp[f"p{jj}.top_logprobs"])
            for kk, v in r.items():
                ref[f"p{jj}.{kk}"] = v
            ref[f"p{jj}.spans"] = np.asarray(s.get("spans") or [[0, len(s["ids"])]], np.int32)
        elif s["ref"]:
            r = reference_for(nh, head_w, np.asarray(s["ids"], np.int64), tc_id)
            jj = s["j"]
            ref[f"p{jj}.input_ids"] = np.asarray(s["ids"], np.int32)
            ref[f"p{jj}.spans"] = np.asarray(s.get("spans") or [[0, len(s["ids"])]], np.int32)
            for kk, v in r.items():
                ref[f"p{jj}.{kk}"] = v
        elif cap and not s["cal_te"]:
            m = nh[int(s.get("stats_from", 0) or 0):].float()
            sq += (m * m).sum(0); torch.maximum(am, m.abs().amax(0), out=am); nrow += m.shape[0]
            Hh.addmm_(m.T, m)
    from safetensors.numpy import save_file
    if ref and cmp is not None:
        save_file(ref, str(out / "metrics.safetensors"), metadata={"scored": str(a.bundle or a.model), "vs": a.compare})
        log(f"metrics.safetensors: {n_ref} sequences")
    elif ref:
        save_file(ref, str(out / "ref.safetensors"), metadata={"reference_precision": "BF16 (layer-streamed source, torch cu130, TF32 off)"})
        log(f"ref.safetensors: {n_ref} sequences")
    if cap:
        save_file({"head.H": (Hh / max(nrow, 1)).cpu().numpy(), "head.x2": (sq / max(nrow, 1)).cpu().numpy(),
                   "head.n": np.array([float(nrow)], np.float32), "n": np.array([float(nrow)], np.float32)},
                  str(dense_dir / "head.safetensors"), metadata={"groups": json.dumps({"head": ["lm_head"]})})
        stats = {}
        for pth in sorted((out / "stats_parts").glob("*.npz")):
            z = np.load(pth)
            stats.update({kk: z[kk] for kk in z.files})
        stats["lm_head.diag"] = (sq / max(nrow, 1)).cpu().numpy(); stats["lm_head.amax"] = am.cpu().numpy()
        stats["lm_head.rows"] = np.array([float(nrow)], np.float32)
        save_file(stats, str(out / "stats.safetensors"))
        fsync_path(out / "stats.safetensors")
        log(f"stats.safetensors: {len(stats)} tensors")
    log(f"DONE {a.mode} ({tm.min():.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
