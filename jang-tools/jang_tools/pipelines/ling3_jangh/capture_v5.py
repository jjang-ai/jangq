"""Calibration capture v5 for Ling-3.0-tiny routed experts on a RENDERED token corpus.

Input: jsonl of {"ids": [...], "source": "..."} — full harness transcripts already rendered through the model's
chat template (system + tools + user/assistant/tool turns, reasoning on/off), plus self-generations and a
general slice. Every sequence is forwarded once; SwitchLinear inputs are tapped and accumulated as
  * pooled  H_pool[layer.proj]      = sum over all routed rows of x x^T           (fp32, as gptq_capture)
  * per-expert H_e[layer.proj][e]   = sum over rows routed to expert e (any top-k slot)  (fp32, E×K×K)
  * counts per expert (rank check: rows/K per expert; token-starved experts fall back to the pooled H at build time)
Output: <out>/pooled.npz, <out>/experts_L<L>.safetensors (gate_up: [E,K,K], down: [E,K,K], counts), <out>/meta.json

Usage: capture_v5.py MODEL_DIR CORPUS.jsonl OUT_DIR [--max-tokens 4096]
"""
import pathlib
import argparse, json, os, sys, time
from pathlib import Path
import mlx.core as mx
import numpy as np

sys.path.insert(0, "/path/to/jang-tools")
from mlx_lm.models.switch_layers import SwitchLinear
from jang_tools.ling3.load import load_model

ap = argparse.ArgumentParser()
ap.add_argument("model_dir"); ap.add_argument("corpus"); ap.add_argument("out")
ap.add_argument("--max-tokens", type=int, default=4096)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

model = load_model(a.model_dir)
targets = {}
for path, mod in model.named_modules():
    if isinstance(mod, SwitchLinear):
        targets[id(mod)] = path
assert targets, "no SwitchLinear found"
# gate and up share the input; accumulate once under the gate path and alias at save time
paths = sorted(set(p for p in targets.values() if not p.endswith("up_proj")))
E = next(iter(m for m in model.modules() if isinstance(m, SwitchLinear))).num_experts
H_pool = {}; H_exp = {}; N_pool = {}; N_exp = {}
_expert_eye = mx.arange(E, dtype=mx.int32)

def accum(path, x, indices):
    """x [..., 1, 1, K] (one row per token), indices [..., k]."""
    K = x.shape[-1]
    xf = x.reshape(-1, K).astype(mx.float32)                    # [T, K]
    idx = indices.reshape(xf.shape[0], -1)                       # [T, k]
    onehot = (idx[:, :, None] == _expert_eye[None, None, :]).any(axis=1).astype(mx.float32)  # [T, E]
    # per-expert H_e = sum_t onehot[t,e] x_t x_t^T  ->  batched: (E, T, K)^T ... use einsum-free form
    xe = xf[None] * onehot.T[:, :, None]                         # [E, T, K] (rows not routed to e are zero)
    he = mx.matmul(xe.swapaxes(1, 2), xf[None])                  # [E, K, K]
    hp = xf.T @ xf
    ne = onehot.sum(axis=0)
    mx.eval(he, hp, ne)
    if path in H_pool:
        H_pool[path] = H_pool[path] + hp; H_exp[path] = H_exp[path] + he
        N_pool[path] += xf.shape[0]; N_exp[path] = N_exp[path] + ne
    else:
        H_pool[path] = hp; H_exp[path] = he; N_pool[path] = xf.shape[0]; N_exp[path] = ne
    mx.eval(H_pool[path], H_exp[path], N_exp[path])

orig = SwitchLinear.__call__
def patched(self, x, indices, sorted_indices=False):
    p = targets.get(id(self))
    if p is not None and not p.endswith("up_proj"):
        accum(p, x, indices)
    return orig(self, x, indices, sorted_indices)
SwitchLinear.__call__ = patched

rows = [json.loads(l) for l in open(a.corpus)]
t0 = time.time(); seen = 0; by_source = {}
for i, r in enumerate(rows):
    ids = r["ids"][: a.max_tokens]
    if len(ids) < 8:
        continue
    out_ = model(mx.array([ids])); mx.eval(out_)
    seen += len(ids); by_source[r.get("source", "?")] = by_source.get(r.get("source", "?"), 0) + len(ids)
    if (i + 1) % 25 == 0:
        print(f"[{i+1}/{len(rows)}] {seen} tok {time.time()-t0:.0f}s {seen/max(time.time()-t0,1):.0f} tok/s", flush=True)
        mx.clear_cache()
SwitchLinear.__call__ = orig

# ---- save
pooled = {}
for p in paths:
    pooled[p] = np.asarray(H_pool[p], dtype=np.float32)
    if p.endswith("gate_proj"):
        pooled[p.replace("gate_proj", "up_proj")] = pooled[p]
np.savez_compressed(out / "pooled.npz", **pooled, __counts__=np.array([N_pool[p] for p in paths]), __paths__=np.array(paths))
worst = None
for p in paths:
    L = p.split(".")[2]
    ne = np.asarray(N_exp[p]); K = pooled[p].shape[0]
    ratio = ne / K
    if worst is None or ratio.min() < worst[1]:
        worst = (p, float(ratio.min()), int(ratio.argmin()))
    mx.save_safetensors(str(out / f"experts_L{L}_{p.split('.')[-1]}.safetensors"),
                        {"H": H_exp[p], "counts": N_exp[p]})
meta = {"tokens": seen, "by_source": by_source, "experts": E, "paths": paths,
        "pooled_rows_over_K": {p: N_pool[p] / pooled[p].shape[0] for p in paths},
        "worst_expert_rows_over_K": worst, "seconds": time.time() - t0}
pathlib.Path(out / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"[done] {seen} tokens; worst expert rows/K = {worst[1]:.1f}x ({worst[0]} expert {worst[2]}) -> {out}", flush=True)
