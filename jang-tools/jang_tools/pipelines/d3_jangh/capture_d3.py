"""d3 / d3-turbo calibration capture in layer-range passes (INTERNAL, 2026-10-22).

The real decision forward (d3_mlx: full-attention layers bidirectional or prefix_bidir, GDN causal, media through the
vision tower) over every calibration row. Pass [lo, hi) starts from the hidden states saved at layer lo by the previous
pass (pass 0 from the input embeddings), taps the Linear inputs of layers lo..hi-1 and saves the hidden states at hi,
so a whole capture costs one forward. Per layer N (keys layers.N.<group>):
  full XᵀX (fp32, TF32 off) + sum x + count  : ffn_in (gate/up input, 5120) and down_in (down input, 17408)
  diagonal stats sum x², sum |x|, max |x|      : every group (gdn_in, gdn_out_in, attn_in, o_in, ffn_in, down_in)
down_in's XᵀX uses every other position plus each row's last 64 (the question / options / answer prefix the readout
reads), deterministic; ffn_in and all diagonal stats use every position. Files: OUT/hess_L{lo}-{hi}.safetensors,
OUT/stats_L{lo}-{hi}.safetensors, boundaries OUT/bound_L{hi}/<row>.safetensors (deleted by the next pass).
  python capture_d3.py SRC CALIB.jsonl OUT --lo 0 --hi 16 [--media-root DIR] [--max-rows N]"""
import pathlib
import argparse, json, os, sys, time
os.environ.setdefault("MLX_ENABLE_TF32", "0")
from pathlib import Path
sys.path.insert(0, os.path.dirname(__file__))
import mlx.core as mx
import mlx.nn as nn
from d3_mlx import D3, load_video

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("calib"); ap.add_argument("out")
ap.add_argument("--lo", type=int, required=True); ap.add_argument("--hi", type=int, required=True)
ap.add_argument("--media-root", default=os.path.expanduser("~/d3t/calsrc/media")); ap.add_argument("--max-rows", type=int)
a = ap.parse_args()
assert os.environ["MLX_ENABLE_TF32"] == "0"
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
tag = f"L{a.lo:02d}-{a.hi:02d}"
NL = json.loads(pathlib.Path(os.path.join(a.src, "config.json")).read_text())["text_config"]["num_hidden_layers"]   # 64 (27B), 32 (d3-flash)
# A pass is done when its Hessians + stats exist and its output boundary is either complete or already consumed by
# the next pass (which deletes it). The first version required the boundary, so a restart redid every finished pass.
nxt = OUT / f"hess_L{a.hi:02d}-{a.hi + 16:02d}.safetensors"
if (OUT / f"hess_{tag}.safetensors").exists() and (OUT / f"stats_{tag}.safetensors").exists() and (
        a.hi == NL or (OUT / f"bound_L{a.hi:02d}" / "DONE").exists() or nxt.exists() or (OUT / f"bound_L{a.hi + 16:02d}" / "DONE").exists()):
    print(f"SKIP {tag}: already captured"); sys.exit(0)
d = D3(a.src, layers=(a.lo, a.hi))      # only this pass's layers (+ embed / vision for pass 0): ~13 GB instead of 49 GB
rows = [json.loads(l) for l in open(a.calib)][: a.max_rows]
GROUP = {"in_proj_qkv": "gdn_in", "out_proj": "gdn_out_in", "q_proj": "attn_in", "o_proj": "o_in", "gate_proj": "ffn_in", "down_proj": "down_in"}
FULL = {"ffn_in", "down_in"}
targets = {}
for path, m in d.lm.named_modules():
    if isinstance(m, nn.Linear):
        parts = path.split(".")
        L = int(parts[parts.index("layers") + 1])
        if a.lo <= L < a.hi and parts[-1] in GROUP:
            targets[id(m)] = (f"layers.{L}.{GROUP[parts[-1]]}", GROUP[parts[-1]])
assert len(targets) == (a.hi - a.lo) * 4, len(targets)
S2, S1, MX, H, MU, CNT, CNTH = {}, {}, {}, {}, {}, {}, {}
SEL = [None]   # positions used for down_in's XᵀX in the current row
orig = nn.Linear.__call__


def patched(self, x):
    t = targets.get(id(self))
    if t is not None:
        k, g = t
        xf = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        s2, s1, am = xf.square().sum(0), mx.abs(xf).sum(0), mx.abs(xf).max(0)
        if k in S2:
            S2[k], S1[k], MX[k] = S2[k] + s2, S1[k] + s1, mx.maximum(MX[k], am)
        else:
            S2[k], S1[k], MX[k] = s2, s1, am
        CNT[k] = CNT.get(k, 0) + xf.shape[0]
        if g in FULL:
            xs = xf[SEL[0]] if g == "down_in" else xf
            h, mu = xs.T @ xs, xs.sum(0)
            H[k], MU[k] = (H[k] + h, MU[k] + mu) if k in H else (h, mu)
            CNTH[k] = CNTH.get(k, 0) + xs.shape[0]
            mx.eval(H[k], MU[k])
        mx.eval(S2[k], S1[k], MX[k])
    return orig(self, x)


nn.Linear.__call__ = patched
src_b = OUT / f"bound_L{a.lo:02d}"
dst_b = OUT / f"bound_L{a.hi:02d}"
if a.hi < NL:
    dst_b.mkdir(exist_ok=True)
if a.lo > 0:
    assert (src_b / "DONE").exists(), f"pass ending at {a.lo} not finished"
from PIL import Image

t0, ntok = time.time(), 0
for i, r in enumerate(rows):
    if a.lo == 0:
        if r["question"].get("type") in ("box", "track"):
            imgs = [Image.open(f"{a.media_root}/{p}").convert("RGB") for p in r.get("images", [])]
            x, pos, s, _, _ = d.box_inputs(r["state"], r["question"], imgs)
        elif r.get("images") or r.get("videos"):
            imgs = [Image.open(f"{a.media_root}/{p}").convert("RGB") for p in r.get("images", [])]
            vids = [load_video(f"{a.media_root}/{p}") for p in r.get("videos", [])]
            inputs, _ = d.render_media(r["state"], r["question"], imgs, vids)
            x, pos = d.media_inputs(inputs)
            s = inputs.get("_state_tokens")
        else:
            ids, _, s = d.render(r["state"], r["question"])
            x, pos = d.text_inputs(ids)
    else:
        b = mx.load(str(src_b / f"{i:05d}.safetensors"))
        x, pos = b["h"], b["pos"]
        s = int(b["s"].item()) if "s" in b else None
    L = x.shape[1]
    keep = [p for p in range(L) if p % 2 == 0 or p >= L - 64]
    SEL[0] = mx.array(keep)
    x = d.layers_from(x, pos, s, a.lo, a.hi)
    mx.eval(x)
    if a.hi < NL:
        save = {"h": x, "pos": pos}
        if s is not None:
            save["s"] = mx.array(s)
        mx.save_safetensors(str(dst_b / f"{i:05d}.safetensors"), save)
    ntok += L
    if i % 50 == 0 or i == len(rows) - 1:
        el = time.time() - t0
        print(f"[{tag}] {i + 1}/{len(rows)} rows {ntok:,} tok {ntok / el:.0f} tok/s eta {(len(rows) - i - 1) * el / (i + 1) / 60:.0f} min", flush=True)
nn.Linear.__call__ = orig
stats = {}
for k in S2:
    stats[f"{k}.sum_sq"], stats[f"{k}.sum_abs"], stats[f"{k}.max_abs"] = S2[k], S1[k], MX[k]
    stats[f"{k}.count"] = mx.array(CNT[k])
hess = {}
for k in H:
    hess[f"{k}.xtx"], hess[f"{k}.sum"], hess[f"{k}.count"] = H[k], MU[k], mx.array(CNTH[k])
mx.save_safetensors(str(OUT / f"stats_{tag}.safetensors"), stats)
mx.save_safetensors(str(OUT / f"hess_{tag}.safetensors"), hess, metadata={"rows": str(len(rows)), "tokens": str(ntok), "calib": a.calib})
if a.hi < NL:
    (dst_b / "DONE").write_text(f"{len(rows)} rows {ntok} tokens\n")
if a.lo > 0:
    import shutil
    shutil.rmtree(src_b)
print(f"CAPTURE {tag} DONE rows {len(rows)} tokens {ntok:,} in {(time.time() - t0) / 60:.1f} min", flush=True)
