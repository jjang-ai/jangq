"""Layer-streamed EXACT bf16 capture of Qwen3.8-Flash-Next on the DGX Spark (INTERNAL, 2026-10-15).

One transformers `Qwen4ExpTextDecoderLayer` at a time on CUDA; every sequence's hyper-residual (T, hc*D) lives in a
disk memmap and goes through the layer before the next one is loaded. Produces the Mac capture's files:
  <out>/stats.safetensors   per-layer MoE statistics + resident .diag/.rows/.amax (MLX runtime naming) + lm_head.*
  <out>/hess/L{L:02d}.safetensors  per-expert centered covariances (capture-v3 schema, exact two-pass)
  <out>/ref.safetensors     held-out top-128 log-probs / nll / <tool_call> log-prob (p{j}.* in corpus order)
  <work>/hs_{0,1}.u16 + <out>/hidden.json   final hyper states (input of the MTP stage)
Modes: capture (everything), ref (held-out sequences only, no statistics), hidden (calibration states only).
Resumable per layer (<work>/state.json). TF32 off. Run ALONE on the GPU with memguard.sh beside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from q38t.common import (Guard, HiddenStore, Source, StopRequested, Timer, cuda_gib, drop_file_cache, fsync_path, jdump,  # noqa: E402
                         mem_avail_gib, rss_gib, set_exact)
from q38t import hess as HS  # noqa: E402
from q38t import indexer as IDX  # noqa: E402
from q38t import moe as MOE  # noqa: E402
from q38t.ngram import FileBackedNGram  # noqa: E402

TOPK = 128
DEV = torch.device(os.environ.get("Q38T_DEVICE", "cuda"))
TEST_STOP_AT = int(os.environ.get("Q38T_TEST_STOP_AT_SEQ", "0"))   # test hook: raise StopRequested once at this seq


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ model pieces
ATTN_IMPL = os.environ.get("Q38T_ATTN", "sdpa")          # diagnostics: "eager" (float mask) vs "sdpa" (bool mask)
GDN_IMPL = os.environ.get("Q38T_GDN", "chunk")           # diagnostics: "recurrent" = token-by-token reference rule


def text_config(model_dir: str):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    t = cfg.text_config if hasattr(cfg, "text_config") else cfg
    t._attn_implementation = ATTN_IMPL
    if GDN_IMPL == "recurrent":
        from transformers.models.qwen4_exp import modeling_qwen4_exp as M
        M.torch_chunk_gated_delta_rule = M.torch_recurrent_gated_delta_rule
        log("GDN: recurrent reference rule installed (diagnostic)")
    return t


def prefetch_layer(src: Source, i: int):
    """Warm the page cache with layer i's shard files on a background thread (the next layer loads from RAM)."""
    import threading

    files = sorted({src.wm[k] for k in src.keys(f"model.language_model.layers.{i}.") if ".ngram_embedding.shard_" not in k})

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


def build_layer(src: Source, tcfg, i: int, model_dir: str):
    """Instantiate decoder layer i on CUDA (bf16) with the checkpoint's weights; the n-gram table is file-backed."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            layer = M.Qwen4ExpTextDecoderLayer(tcfg, i)
    finally:
        torch.set_default_dtype(prev)
    ngram = None
    if layer.ple is not None:
        ngram = FileBackedNGram(model_dir, i, DEV)
        emb = layer.ple.ple_embedding
        expected_rows = emb.ngram_embedding.num_embeddings
        assert ngram.total_rows == expected_rows, (ngram.total_rows, expected_rows)
        assert ngram.head_dim == emb.ngram_embedding.embedding_dim, (ngram.head_dim, emb.ngram_embedding.embedding_dim)
        emb.ngram_embedding = ngram
    layer = layer.to_empty(device=DEV)
    prefix = f"model.language_model.layers.{i}."
    sd = {}
    for k in src.keys(prefix):
        sub = k[len(prefix):]
        if ".ngram_embedding.shard_" in sub:
            continue
        sd[sub] = src.get(k)
    missing, unexpected = layer.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith("ngram_embedding.weight")]
    assert not missing and not unexpected, (missing, unexpected)
    if ngram is not None:
        # control: the hash buffers stored in the checkpoint must equal the ones transformers derives from the config
        emb = layer.ple.ple_embedding
        ple_idx = tcfg.ple_layer_ids.index(i + 1)
        mult = M._build_layer_multipliers(tcfg.vocab_size, tcfg.ngram_size, ple_idx, tcfg.seed)
        assert torch.equal(emb.layer_multipliers.cpu(), mult), "layer_multipliers in checkpoint != config-derived"
        assert torch.equal(emb.ngram_heads_vocab_sizes.cpu(), torch.tensor(emb.head_vocab_sizes, dtype=torch.long))
        assert torch.equal(emb.ngram_heads_offsets.cpu(), torch.tensor(emb.head_offsets, dtype=torch.long))
    for n_, p_ in layer.named_parameters():
        assert p_.device.type == "cuda" and p_.dtype in (torch.bfloat16,), (n_, p_.dtype, p_.device)
    layer.eval()
    return layer


class Mixer:
    def __init__(self, src: Source, tcfg):
        from transformers.models.qwen4_exp import modeling_qwen4_exp as M
        prev = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                self.m = M.Qwen4ExpTextGatedResidual(tcfg, use_combine=False)
        finally:
            torch.set_default_dtype(prev)
        self.m = self.m.to_empty(device=DEV)
        p = "model.language_model.hyper_connection_mixer."
        sd = {k[len(p):]: src.get(k) for k in src.keys(p)}
        self.m.load_state_dict(sd, strict=True)
        self.m.eval()

    @torch.no_grad()
    def __call__(self, h):          # (1, T, hc*D) -> (T, D)
        return self.m(h)[0]


class Rotary:
    def __init__(self, tcfg):
        from transformers.models.qwen4_exp import modeling_qwen4_exp as M
        self.r = M.Qwen4ExpTextRotaryEmbedding(tcfg).to(DEV)
        self.cache = {}

    @torch.no_grad()
    def __call__(self, T: int):
        if T not in self.cache:
            pos = torch.arange(T, device=DEV).view(1, 1, -1).expand(3, 1, -1)
            dummy = torch.zeros(1, dtype=torch.bfloat16, device=DEV)
            self.cache = {T: self.r(dummy, pos)}            # keep one entry
        return self.cache[T]


_MASKS = {}


def causal_mask(T: int):
    if T not in _MASKS:
        _MASKS.clear()
        m = torch.ones((T, T), dtype=torch.bool, device=DEV).tril_()[None, None]
        if ATTN_IMPL == "eager":
            m = torch.where(m, torch.zeros((), dtype=torch.bfloat16, device=DEV), torch.tensor(torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=DEV))
        _MASKS[T] = m
    return _MASKS[T]


@torch.no_grad()
def layer_forward(layer, h, ids, rot, is_full_attention: bool):
    T = h.shape[1]
    cos, sin = rot(T)
    return layer(h, position_embeddings=(cos, sin), attention_mask=causal_mask(T) if is_full_attention else None,
                 conv_mask=None, past_key_values=None, ple_input_ids=ids)


# ------------------------------------------------------------------------------------------------ head
@torch.no_grad()
def reference_for(mixer: Mixer, head_w: torch.Tensor, h: torch.Tensor, ids: np.ndarray, tc_id: int, block: int = 128) -> dict:
    mixed = mixer(h)                                          # (T, D) bf16
    T = mixed.shape[0]
    tops, lps, nll, lptc = [], [], [], []
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(DEV)
    for s0 in range(0, T, block):
        lg = (mixed[s0:s0 + block] @ head_w.T).float()
        lp = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
        tv, top = torch.topk(lp, TOPK, dim=-1)                # sorted descending
        b = lp.shape[0]
        nxt = ids_t[s0 + 1: s0 + 1 + b]
        n = -lp[: nxt.shape[0]].gather(1, nxt[:, None])[:, 0]
        tops.append(top.to(torch.int32)); lps.append(tv); nll.append(n); lptc.append(lp[:, tc_id])
    return {"top_ids": torch.cat(tops).cpu().numpy(), "top_logprobs": torch.cat(lps).cpu().numpy(),
            "nll_actual": torch.cat(nll).cpu().numpy(), "lp_toolcall": torch.cat(lptc).cpu().numpy()}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--mode", default="capture", choices=["capture", "ref", "hidden"])
    ap.add_argument("--sets", default="all", help="held-out sets to keep in ref mode (comma list or all)")
    ap.add_argument("--limit-seqs", type=int, default=0); ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--no-hess", action="store_true"); ap.add_argument("--reservoir", type=int, default=8192)
    ap.add_argument("--reservoir-te", type=int, default=4096)
    ap.add_argument("--verify-indexer", action="store_true", help="compare the vectorized QSA indexer with transformers' loop on the first full-attention layer")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing state.json")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    set_exact()
    if DEV.type == "cuda":                                   # hard cap: an overrun fails in-process instead of wedging the GB10 node
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("Q38T_CUDA_FRACTION", "0.30")))
    guard = Guard()
    tm = Timer()
    out = Path(a.out); work = Path(a.work)
    out.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    (out / "stats_parts").mkdir(exist_ok=True)
    hess_dir = out / "hess" if (a.mode == "capture" and not a.no_hess) else None
    if hess_dir:
        hess_dir.mkdir(exist_ok=True)
    src = Source(a.model)
    tcfg = text_config(a.model)
    L = tcfg.num_hidden_layers; D = tcfg.hidden_size; HC = tcfg.hc_count; E = tcfg.num_experts
    I = tcfg.moe_intermediate_size; k = tcfg.num_experts_per_tok
    IDX.install()
    # ---- sequences
    allseqs = [json.loads(l) for l in open(a.seqs)]
    for j, s in enumerate(allseqs):
        s["_j"] = j
    if a.mode == "hidden":
        seqs = [s for s in allseqs if not s["ref"]]
    elif a.mode == "ref":
        keep = None if a.sets == "all" else set(a.sets.split(","))
        seqs = [s for s in allseqs if s["ref"] and (keep is None or s["set"] in keep)]
    else:
        seqs = allseqs
    if a.limit_seqs:
        seqs = seqs[: a.limit_seqs]
    n_cal = 0
    for s in seqs:
        s["cal_te"] = False
        if not s["ref"]:
            s["cal_te"] = n_cal % 10 == 9; n_cal += 1
    assert all("mm" not in s for s in seqs), "media rows are not supported (vision tower dropped)"
    corpus_sha = hashlib.sha256(json.dumps([(s["_j"], len(s["ids"])) for s in seqs]).encode()).hexdigest()[:16]
    tok_of = lambda f: sum(len(s["ids"]) for s in seqs if f(s))
    log(f"{len(seqs)} sequences / {tok_of(lambda s: True)} tokens; held-out {tok_of(lambda s: s['ref'])}, "
        f"cal_tr {tok_of(lambda s: not s['ref'] and not s['cal_te'])}, cal_te {tok_of(lambda s: s['cal_te'])}; mode {a.mode} hess {hess_dir}")
    offsets, p = [], 0
    for s in seqs:
        offsets.append((p, len(s["ids"]))); p += len(s["ids"])
    # ---- state / hidden stores
    state_p = work / "state.json"
    state = json.loads(state_p.read_text()) if (state_p.exists() and not a.fresh) else None
    if state and (state.get("corpus_sha") != corpus_sha or state.get("mode") != a.mode):
        log("state.json belongs to another run; starting fresh"); state = None
    start = state["next_layer"] if state else 0
    stores = [HiddenStore(work / "hs_0.u16", offsets, HC * D, create=state is None),
              HiddenStore(work / "hs_1.u16", offsets, HC * D, create=state is None)]
    if state is None:
        emb = src.get("model.language_model.embed_tokens.weight").to(DEV)
        for j, s in enumerate(seqs):
            ids = torch.tensor(s["ids"], device=DEV)
            stores[0].put(j, emb[ids].repeat(1, HC))
        del emb; torch.cuda.empty_cache()
        stores[0].flush()
        jdump({"next_layer": 0, "corpus_sha": corpus_sha, "mode": a.mode, "offsets": offsets, "order": [s["_j"] for s in seqs]}, state_p)
        log(f"embeddings written ({tm.min():.1f} min)")
    else:
        log(f"resuming at layer {start}")
    rot = Rotary(tcfg)
    nL = a.max_layers or L
    tc_check = None
    # ---- layers
    pf = prefetch_layer(src, start) if start < nL else None
    for i in range(start, nL):
        tl = time.time()
        if pf is not None:
            pf.join()
        layer = build_layer(src, tcfg, i, a.model)
        pf = prefetch_layer(src, i + 1) if i + 1 < nL else None
        full_attn = tcfg.layer_types[i] != "linear_attention"
        prefix = f"language_model.layers.{i}"
        hin, hout = stores[i % 2], stores[(i + 1) % 2]
        st = rd = spill = None
        rec_ref = [None]
        partial_p = work / f"partial_L{i:02d}.pt"
        start_seq = 0
        if a.mode == "capture":
            resume_partial = partial_p.exists()
            spill = HS.Spill(work / "spill" / f"L{i:02d}", E, resume=resume_partial) if hess_dir else None
            st = HS.LayerStats(E, D, I, k, a.reservoir, a.reservoir_te, seed=1000 + i, spill=spill, device=DEV)
            rd = HS.ResidentDiag(); rd.install(layer, prefix)
            MOE.install(layer.mlp, rec_ref)
            if resume_partial:
                ps = torch.load(partial_p, weights_only=False)
                if ps.get("corpus_sha") == corpus_sha and ps.get("layer") == i:
                    st.load_state(ps["stats"]); rd.load_state(ps["resident"], DEV); start_seq = int(ps["next_seq"])
                    log(f"  layer {i}: resuming mid-layer at seq {start_seq} (spill rows {int(spill.rows.sum()) if spill else 0})")
                else:
                    log(f"  layer {i}: stale partial checkpoint ignored"); partial_p.unlink()
                    if spill is not None:
                        spill.remove(); spill = HS.Spill(work / "spill" / f"L{i:02d}", E); st.spill = spill
        if a.verify_indexer and full_attn and tc_check is None:
            tc_check = []
            cands = sorted(seqs, key=lambda s: -len(s["ids"]))[:1] + [s for s in seqs if 600 < len(s["ids"]) <= 2048][:1]
            for s in cands:
                h = hin.get(seqs.index(s), DEV)[None]
                x_in, _, _ = layer.attn_hyper_connection(h)
                cos, sin = rot(h.shape[1])
                r = IDX.verify_against_loop(layer.self_attn.indexer, x_in, (cos, sin), causal_mask(h.shape[1]))
                tc_check.append(r); log("indexer check", r)
            jdump(tc_check, out / "indexer-check.json")
            assert all(r["identical"] for r in tc_check), "vectorized indexer != transformers loop"
        try:
            for j, s in enumerate(seqs):
                if j < start_seq:
                    continue
                if True:                                        # memory check every sequence (cheap /proc read)
                    try:
                        if TEST_STOP_AT and j == TEST_STOP_AT and not partial_p.exists():
                            raise StopRequested("test hook")
                        guard.check(f"layer {i} seq {j}")
                    except StopRequested:
                        if st is not None:
                            if spill is not None:
                                spill.flush()
                            torch.save({"corpus_sha": corpus_sha, "layer": i, "next_seq": j, "stats": st.state(), "resident": rd.state()}, partial_p)
                            log(f"  layer {i}: mid-layer checkpoint at seq {j} -> {partial_p.name}")
                        raise
                ids = torch.tensor(s["ids"], device=DEV)[None]
                h = hin.get(j, DEV)[None]
                if st is not None:
                    if s["ref"]:
                        rec_ref[0] = None; rd.enabled = False
                    else:
                        sf = int(s.get("stats_from", 0) or 0)
                        rec_ref[0] = st.recorder(heldout_reservoir=s["cal_te"], stats_from=sf); rd.enabled = True; rd.stats_from = sf
                o = layer_forward(layer, h, ids, rot, full_attn)
                hout.put(j, o[0])
                if j % 100 == 99:
                    hin.drop_cache(); hout.drop_cache()
                if j % 400 == 0 and j:
                    log(f"  layer {i} seq {j}/{len(seqs)} {(time.time()-tl)/60:.1f} min  rss {rss_gib():.1f} GiB  avail {mem_avail_gib():.0f} GiB  cuda {cuda_gib()[0]:.1f}/{cuda_gib()[1]:.1f} GiB")
        except StopRequested as e:
            log(f"STOP requested: {e}; layer {i} resumes from its checkpoint" if partial_p.exists() else f"STOP requested: {e}; layer {i} will be redone on resume")
            if spill is not None and not partial_p.exists():
                spill.remove()
            hout.flush(); return 3
        hout.flush()
        extra = ""
        if st is not None:
            parts = st.stats_dict(prefix)
            rd.uninstall(); parts.update(rd.dump())
            np.savez(out / "stats_parts" / f"L{i:02d}.npz", **parts)
            cov = int((st.e_cnt.cpu().numpy() >= 1000).sum())
            extra = f"  experts>=1000 rows {cov}/{E}"
            if spill is not None:
                spill.flush()
                t2 = time.time()
                diag = HS.build_hess_file(spill, hess_dir / f"L{i:02d}.safetensors", E, D, I, DEV)
                spill.remove()
                diag["seconds"] = time.time() - t2
                jdump(diag, hess_dir / f"L{i:02d}.json")
                extra += f"  H rows/expert min {diag['rows_min']} median {int(diag['rows_median'])} var<=0 gu {diag['var_le0_gu']} dn {diag['var_le0_dn']} mean2/var gu {diag['max_mean2_over_var_gu']:.1f} dn {diag['max_mean2_over_var_dn']:.1f} ({diag['seconds']:.0f}s)"
        if partial_p.exists():
            partial_p.unlink()
        del layer, st, rd, spill
        src.close(); torch.cuda.empty_cache()
        hin.drop_cache(); hout.drop_cache()
        for f in {src.wm[k_] for k_ in src.keys(f"model.language_model.layers.{i}.") if ".ngram_embedding.shard_" not in k_}:
            drop_file_cache(src.d / f)
        jdump({"next_layer": i + 1, "corpus_sha": corpus_sha, "mode": a.mode, "offsets": offsets, "order": [s["_j"] for s in seqs]}, state_p)
        log(f"layer {i:2d} {'QSA' if full_attn else 'GDN'}{' +PLE' if i + 1 in tcfg.ple_layer_ids else ''} {time.time()-tl:6.1f}s  total {tm.min():.1f} min"
            f"  rss {rss_gib():.1f} GiB avail {mem_avail_gib():.0f} GiB cuda peak {cuda_gib()[1]:.1f} GiB" + extra)
    if a.max_layers:
        log("DEBUG STOP"); return 0
    final = stores[nL % 2]
    jdump({"store": final.path.name, "offsets": offsets, "order": [s["_j"] for s in seqs], "width": HC * D,
           "next_layer": nL, "seqs_file": a.seqs, "mode": a.mode}, out / "hidden.json")
    if a.mode == "hidden":
        log(f"DONE hidden states -> {final.path} ({tm.min():.1f} min)"); return 0
    # ---- head
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tc_id = tok.convert_tokens_to_ids("<tool_call>")
    assert isinstance(tc_id, int) and tc_id >= 0, tc_id
    mixer = Mixer(src, tcfg)
    head_w = src.get("lm_head.weight").to(DEV)
    assert head_w.dtype == torch.bfloat16
    ref = {}
    sq = torch.zeros(D, dtype=torch.float32, device=DEV); am = torch.zeros(D, dtype=torch.float32, device=DEV); nrow = 0
    n_ref = sum(1 for s in seqs if s["ref"])
    log(f"head stage: {n_ref} held-out sequences, {len(seqs) - n_ref} calibration sequences")
    for j, s in enumerate(seqs):
        if j % 200 == 0:
            guard.check(f"head seq {j}")
        h = final.get(j, DEV)[None]
        if s["ref"]:
            r = reference_for(mixer, head_w, h, np.asarray(s["ids"], np.int64), tc_id)
            jj = s["_j"]
            ref[f"p{jj}.input_ids"] = np.asarray(s["ids"], np.int32)
            for kk, v in r.items():
                ref[f"p{jj}.{kk}"] = v
        elif a.mode == "capture":
            m = mixer(h).float()
            sq += (m * m).sum(0); torch.maximum(am, m.abs().amax(0), out=am); nrow += m.shape[0]
    from safetensors.numpy import save_file
    if ref:
        save_file(ref, str(out / "ref.safetensors"), metadata={"reference_precision": "BF16 (layer-streamed source, torch cu130, TF32 off)"})
        log(f"ref.safetensors: {n_ref} sequences")
    if a.mode == "capture":
        stats = {}
        for pth in sorted((out / "stats_parts").glob("L*.npz")):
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
