"""LFM2.5-24B-A2B calibration capture in LAYER-RANGE passes (INTERNAL, 2026-10-13). Adapted from the MiniCPM-V-4.7
capture_moe.py (same Hessian conventions). Model = mlx_lm lfm2_moe with the exact sigmoid router (lfm_exact.py).
Each pass taps layers [lo, hi) and runs the forward only up to layer hi (the final pass runs to the logits and also
captures the lm_head input = embedding_norm output, since lm_head is the tied embedding).
Per layer L in range, dense groups E[x x^T] over all tokens:
  attention layers: attn_in (q/k/v input), o_in (out_proj input)
  conv layers:      conv_in (in_proj input), conv_out_in (out_proj input)
  dense MLP (L < num_dense_layers): mlp_in (gate/up input), mlp_down_in (down input)
  MoE layers: per expert e, E[x x^T] of the rows ROUTED to e: experts_in (gate/up input, 2048^2) and experts_down_in
  (down input = silu(gate)*up, 1536^2), plus per-expert row counts (shrinkage to the pooled H at build time).
Files: OUT/hess_L{lo:02d}-{hi:02d}.safetensors (fp32 sums / counts; counts stored). Final pass also writes
ref_bf16.safetensors for the held-out rows (top-128 logprobs + exact NLL, bf16 model).
Usage: capture_lfm.py SRC OUTDIR TRACES.jsonl --lo 0 --hi 4 [--max-calib-tokens 900000]"""
import os, sys, json, time, argparse
os.environ.setdefault("MLX_ENABLE_TF32", "0")
from pathlib import Path
import numpy as np, mlx.core as mx, mlx.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm_exact import load_exact

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("corpus")
ap.add_argument("--lo", type=int, required=True); ap.add_argument("--hi", type=int, required=True)
ap.add_argument("--max-calib-tokens", type=int, default=900_000); ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--flush-rows", type=int, default=16384)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
tag = f"L{a.lo:02d}-{a.hi:02d}"
if os.environ.get("MLX_CPU_ONLY") == "1":
    mx.set_default_device(mx.cpu)
mx.set_cache_limit(2 << 30)
model, tok = load_exact(a.src)
inner = model.model
NL = len(inner.layers)
FINAL = a.hi >= NL
if (OUT / f"hess_{tag}.safetensors").exists() and (not FINAL or (OUT / "ref_bf16.safetensors").exists()):
    print("SKIP", tag, "already captured"); sys.exit(0)
rows = [json.loads(l) for l in open(a.corpus)]
cal = [r for r in rows if r["set"] == "calib"]; ref = [r for r in rows if r["set"] != "calib"]
rng = np.random.default_rng(a.seed); order = rng.permutation(len(cal)); sel, ntok = [], 0
for i in order:
    if ntok >= a.max_calib_tokens:
        break
    sel.append(cal[i]); ntok += len(cal[i]["ids"])
dense_t = {}
for path, m in model.named_modules():
    if not isinstance(m, nn.Linear):
        continue
    parts = path.split(".")
    if "layers" not in parts:
        continue
    L = int(parts[parts.index("layers") + 1]); leaf = parts[-1]
    if not (a.lo <= L < a.hi):
        continue
    if "self_attn" in parts:
        g = "o_in" if leaf == "out_proj" else "attn_in"
    elif "conv" in parts:
        g = "conv_out_in" if leaf == "out_proj" else "conv_in"
    elif "feed_forward" in parts and "switch_mlp" not in parts and leaf in ("gate_proj", "down_proj"):
        g = "mlp_down_in" if leaf == "down_proj" else "mlp_in"
    else:
        continue          # router gate: stays source precision; up_proj shares mlp_in with gate_proj
    dense_t[id(m)] = f"layers.{L}.{g}"
S, C, H = {}, {}, {}
ON = [False]; orig_lin = nn.Linear.__call__


def lin_patched(self, x):
    k = dense_t.get(id(self))
    if ON[0] and k is not None:
        xf = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        h, s = xf.T @ xf, xf.square().sum(0)
        if k in H:
            H[k], S[k] = H[k] + h, S[k] + s
        else:
            H[k], S[k] = h, s
        C[k] = C.get(k, 0) + xf.shape[0]; mx.eval(H[k], S[k])
    return orig_lin(self, x)


nn.Linear.__call__ = lin_patched
E = None; moe_of = {}
for L in range(a.lo, min(a.hi, NL)):
    ff = inner.layers[L].feed_forward
    if hasattr(ff, "switch_mlp"):
        moe_of[id(ff.switch_mlp)] = L; E = ff.switch_mlp.gate_proj.weight.shape[0]
EX, EXD, EN = {}, {}, {}
from mlx_lm.models.switch_layers import SwitchGLU
orig_sw = SwitchGLU.__call__
BUF = {}; SWMOD = {}


def flush(L, sw):
    xs_l, id_l = zip(*BUF.pop(L))
    xs = mx.concatenate(xs_l); idx = mx.concatenate(id_l)
    flat = idx.reshape(-1); order = mx.argsort(flat); fe = np.array(flat[order]); rows_ = order // idx.shape[1]
    Xs = xs[rows_].astype(mx.float32)
    bounds = np.searchsorted(fe, np.arange(E + 1))
    if L not in EX:
        EX[L] = mx.zeros((E, xs.shape[-1], xs.shape[-1]), mx.float32)
        EXD[L] = mx.zeros((E, sw.down_proj.weight.shape[-1], sw.down_proj.weight.shape[-1]), mx.float32); EN[L] = np.zeros(E, np.int64)
    Wg, Wu = sw.gate_proj.weight, sw.up_proj.weight
    upd, updd, es = [], [], []
    for e in np.nonzero(bounds[1:] > bounds[:-1])[0]:
        Xe = Xs[int(bounds[e]):int(bounds[e + 1])]
        Ae = nn.silu(Xe @ Wg[e].astype(mx.float32).T) * (Xe @ Wu[e].astype(mx.float32).T)
        upd.append(Xe.T @ Xe); updd.append(Ae.T @ Ae); es.append(int(e)); EN[L][e] += Xe.shape[0]
    if es:
        ei = mx.array(es)
        EX[L] = EX[L].at[ei].add(mx.stack(upd)); EXD[L] = EXD[L].at[ei].add(mx.stack(updd)); mx.eval(EX[L], EXD[L])
    mx.clear_cache()


def sw_patched(self, x, indices):
    L = moe_of.get(id(self))
    if ON[0] and L is not None:
        xs = x.reshape(-1, x.shape[-1]); idx = indices.reshape(xs.shape[0], -1)
        mx.eval(xs, idx)
        BUF.setdefault(L, []).append((xs, idx)); SWMOD[L] = self
        if sum(b[0].shape[0] for b in BUF[L]) >= a.flush_rows:
            flush(L, self)
    return orig_sw(self, x, indices)


SwitchGLU.__call__ = sw_patched
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
LMH = {"H": None, "S": None, "C": 0}


def forward_to(ids, hi):
    h = inner.embed_tokens(mx.array([ids]))
    fa = create_attention_mask(h, None); ssm = create_ssm_mask(h, None)
    for layer in inner.layers[:hi]:
        h = layer(h, fa if layer.is_attention_layer else ssm, cache=None)
    if hi >= NL:
        hn = inner.embedding_norm(h)
        xf = hn.reshape(-1, hn.shape[-1]).astype(mx.float32)
        hh, ss = xf.T @ xf, xf.square().sum(0)
        LMH["H"] = hh if LMH["H"] is None else LMH["H"] + hh; LMH["S"] = ss if LMH["S"] is None else LMH["S"] + ss
        LMH["C"] += xf.shape[0]; mx.eval(LMH["H"], LMH["S"])
        return inner.embed_tokens.as_linear(hn)
    return h


print(f"pass {tag}: {len(dense_t)} dense taps, {len(moe_of)} MoE layers; calib {len(sel)} rows {ntok} tok", flush=True)
t0, seen = time.time(), 0; ON[0] = True
for i, r in enumerate(sel):
    mx.eval(forward_to(r["ids"], a.hi)); mx.clear_cache()
    seen += len(r["ids"])
    if (i + 1) % 50 == 0:
        print(f"[{i+1}/{len(sel)}] {seen} tok {time.time()-t0:.0f}s {seen/(time.time()-t0):.0f} tok/s", flush=True)
ON[0] = False
for L in list(BUF):
    flush(L, SWMOD[L])
outd = {}
for k in H:
    outd[f"{k}.H"] = H[k] / C[k]; outd[f"{k}.mean_sq"] = S[k] / C[k]
if FINAL:
    outd["lm_head_in.H"] = LMH["H"] / LMH["C"]; outd["lm_head_in.mean_sq"] = LMH["S"] / LMH["C"]
for L in EX:
    n = mx.array(np.maximum(EN[L], 1).astype(np.float32))[:, None, None]
    outd[f"layers.{L}.experts_in.H"] = EX[L] / n; outd[f"layers.{L}.experts_down_in.H"] = EXD[L] / n
    outd[f"layers.{L}.experts.count"] = mx.array(EN[L].astype(np.int64))
    tot = mx.array(float(EN[L].sum()))
    outd[f"layers.{L}.experts_in.pooled"] = EX[L].sum(0) / tot; outd[f"layers.{L}.experts_down_in.pooled"] = EXD[L].sum(0) / tot
assert len(EX) == len(moe_of) and all(EN[L].sum() > 0 for L in EN), "empty MoE capture"
assert all(C.get(k, 0) > 0 for k in set(dense_t.values())), f"empty dense capture: {[k for k in set(dense_t.values()) if C.get(k, 0) == 0]}"
mx.save_safetensors(str(OUT / f"hess_{tag}.safetensors"), outd, metadata={"tokens": str(seen), "rows": str(len(sel)), "corpus": a.corpus})
print(f"[pass done] {tag} {len(outd)} tensors, {seen} tok, {time.time()-t0:.0f}s; dead experts per layer:",
      {L: int((EN[L] == 0).sum()) for L in EN}, flush=True)
if FINAL:
    del EX, EXD, H; mx.clear_cache()
    from mlx_lm.models.cache import make_prompt_cache
    refo, t1 = {}, time.time()
    for j, r in enumerate(ref):
        ids = r["ids"]; tids, tlp, nll = [], [], []
        cache = make_prompt_cache(model)
        for s0 in range(0, len(ids), 2048):
            lg = model(mx.array([ids[s0:s0 + 2048]]), cache=cache)[0].astype(mx.float32)
            lp = lg - mx.logsumexp(lg, -1, keepdims=True); ti = mx.argpartition(-lp, 127, -1)[:, :128]; tl = mx.take_along_axis(lp, ti, -1)
            nx = mx.array(ids[s0 + 1:s0 + 1 + lp.shape[0]]); nl = -mx.take_along_axis(lp[: nx.shape[0]], nx[:, None], -1)[:, 0]
            mx.eval(ti, tl, nl); tids.append(np.array(ti, dtype=np.int32)); tlp.append(np.array(tl).astype(np.float32)); nll.append(np.array(nl))
        refo[f"p{j}.ids"] = mx.array(np.array(ids, dtype=np.int32)); refo[f"p{j}.top_ids"] = mx.array(np.concatenate(tids))
        refo[f"p{j}.top_lp"] = mx.array(np.concatenate(tlp)); refo[f"p{j}.nll"] = mx.array(np.concatenate(nll))
        mx.clear_cache()
    mx.save_safetensors(str(OUT / "ref_bf16.safetensors"), refo, metadata={"rows": json.dumps([{k: r.get(k) for k in ("pid", "family", "mode", "n_prompt", "close", "tool_call", "finish")} for r in ref]), "precision": "bf16 exact router"})
    print(f"[ref bf16] {len(ref)} rows {time.time()-t1:.0f}s", flush=True)
