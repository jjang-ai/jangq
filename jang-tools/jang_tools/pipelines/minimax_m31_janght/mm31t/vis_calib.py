"""Vision calibration rows for the M3.1 expert recalibration (INTERNAL, 2026-10-28, local-mac).

vis_isolate / vis_routing: the JANGT routed experts of L3-31 turn the source's "Green" into "Black" on solid-colour images
although the experts image tokens use saw plenty of (text) calibration: GPTQ protected text-activation directions only.
These rows add image-token activations to the expert statistics (the capture's own weighting: routing weight^2).

Rows: COCO-Caption2017 photos + a caption, ChartQA charts + question / answer, DocVQA pages + question, synthetic colour
fields / shapes / text / code / terminal renders (the evaluation colours red / green / blue / yellow are EXCLUDED, so
vis_color stays a held-out probe). Images capped at --max-side px. Each row = the chat template's full conversation (user:
image + question; assistant: `</mm:think>` + answer, i.e. thinking skipped) tokenized by the bundle processor; the image
features come from the bundle's vision stack (weights byte-identical to the source) and are spliced into the SOURCE
embedding: <work>/capture/state_0.bin + progress.json, rows marked "calib", ready for
`mm31t.capture --layers 32` (statistics on) -> hess/L03..L31.

  MLX_ENABLE_TF32=0 VMLX_M3_VL=1 python -m mm31t.vis_calib --bundle B --src SRC --vmlx WT --raw RAW --work DIR
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from mm31t import layers as LY
from mm31t.capture import load_rows
from mm31t.store import StateFile
from mm31t.vis_set import font

IMG = 200025
CAL_COLOURS = {"orange": (255, 140, 0), "purple": (128, 0, 160), "cyan": (0, 200, 220), "pink": (255, 150, 190),
               "brown": (120, 70, 20), "gray": (128, 128, 128), "white": (250, 250, 250), "black": (8, 8, 8),
               "teal": (0, 128, 128), "navy": (0, 0, 110), "olive": (128, 128, 0), "maroon": (128, 0, 0),
               "lime": (190, 255, 0), "magenta": (230, 0, 230), "beige": (225, 210, 170), "gold": (212, 175, 55)}


def capped(im: Image.Image, side: int) -> Image.Image:
    im = im.convert("RGB")
    s = max(im.size)
    return im if s <= side else im.resize((max(28, im.size[0] * side // s), max(28, im.size[1] * side // s)))


def parquet_rows(path: Path, n: int, seed: int):
    t = pq.read_table(path).to_pylist()
    random.Random(seed).shuffle(t)
    return t[:n]


def synthetic(out: Path, rng: random.Random):
    items = []
    for name, rgb in CAL_COLOURS.items():
        for px in (140, 420):
            p = out / f"col_{name}_{px}.png"
            Image.new("RGB", (px, px), rgb).save(p)
            q = rng.choice(["What color is this image? One word.", "Describe this image."])
            items.append((p, q, f"{name.capitalize()}." if "One word" in q
                          else f"A solid {name} square, a single uniform {name} color."))
    for i in range(10):
        w, h = rng.randint(300, 700), rng.randint(220, 520)
        im = Image.new("RGB", (w, h), tuple(rng.randint(180, 255) for _ in range(3)))
        d = ImageDraw.Draw(im)
        shapes = []
        for _ in range(rng.randint(2, 6)):
            c = rng.choice(list(CAL_COLOURS))
            x, y, r = rng.randint(30, w - 30), rng.randint(30, h - 30), rng.randint(12, 28)
            d.ellipse([x - r, y - r, x + r, y + r], fill=CAL_COLOURS[c]); shapes.append(c)
        p = out / f"shapes_{i}.png"; im.save(p)
        items.append((p, "How many circles are there, and what colors are they?",
                      f"There are {len(shapes)} circles: " + ", ".join(shapes) + "."))
    texts = ["Quarterly revenue grew 14% to $3.2M.", "Meeting moved to Thursday 3:30 PM, room 4B.",
             "WARNING: disk usage at 92% on /dev/sda1", "def merge(a, b):\n    return sorted(a + b)",
             "$ git push origin main\nerror: failed to push some refs", "SELECT name, total FROM orders WHERE total > 100;",
             "Temperature: 21.5 C  Humidity: 48%", "Flight UA 2214 departs 07:45 from gate C12",
             "npm ERR! code ERESOLVE\nnpm ERR! unable to resolve dependency tree", "Total due: EUR 418.90 by 2026-12-01"]
    for i, t in enumerate(texts):
        dark = i % 2 == 1
        im = Image.new("RGB", (760, 260), (24, 24, 28) if dark else (250, 250, 248))
        d = ImageDraw.Draw(im)
        for j, line in enumerate(t.split("\n")):
            d.text((24, 40 + j * 54), line, font=font(30, "Menlo.ttc"), fill=(220, 220, 220) if dark else (20, 20, 20))
        p = out / f"text_{i}.png"; im.save(p)
        items.append((p, "Transcribe the text in this image.", t))
    return items


def main():
    ap = argparse.ArgumentParser()
    for k in ("bundle", "src", "vmlx", "raw", "work"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--coco", type=int, default=200); ap.add_argument("--chart", type=int, default=120)
    ap.add_argument("--doc", type=int, default=80); ap.add_argument("--max-side", type=int, default=896)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0" and os.environ.get("VMLX_M3_VL") == "1"
    work, raw = Path(a.work).expanduser(), Path(a.raw).expanduser()
    imgdir = work / "images"; imgdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261028)
    items = []
    for i, r in enumerate(parquet_rows(next(raw.glob("COCO-Caption2017/data/*.parquet")), a.coco, 1)):
        p = imgdir / f"coco_{i}.jpg"; capped(Image.open(io.BytesIO(r["image"]["bytes"])), a.max_side).save(p, quality=92)
        cap = r["answer"][0] if isinstance(r["answer"], list) else str(r["answer"])
        items.append((p, rng.choice(["Describe this image.", "What is happening in this picture?", r["question"]]), cap))
    for i, r in enumerate(parquet_rows(next(raw.glob("ChartQA/data/*.parquet")), a.chart, 2)):
        p = imgdir / f"chart_{i}.png"; capped(Image.open(io.BytesIO(r["image"]["bytes"])), a.max_side).save(p)
        items.append((p, r["question"], str(r["answer"])))
    for i, r in enumerate(parquet_rows(next(raw.glob("DocVQA/DocVQA/*.parquet")), a.doc, 3)):
        p = imgdir / f"doc_{i}.png"; capped(Image.open(io.BytesIO(r["image"]["bytes"])), a.max_side).save(p)
        ans = r.get("answers")
        items.append((p, r["question"], (ans[0] if isinstance(ans, list) and ans else "I need to look closely at the document.")))
    items += synthetic(imgdir, rng)
    print(f"{len(items)} calibration images", flush=True)

    sys.path.insert(0, str(Path(a.vmlx).expanduser()))
    from vmlx_engine.models.minimax_m3.m3_vl_preprocess import preprocess_m3_vl_messages
    from vmlx_engine.utils import jang_loader

    bundle = Path(a.bundle).expanduser()
    model, _ = jang_loader.load_jang_model(str(bundle))
    rows, feats = [], {}
    for i, (p, q, ans) in enumerate(items):
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(p)}}, {"type": "text", "text": q}]},
                {"role": "assistant", "content": ans}]
        ids, pv, grid, _, _ = preprocess_m3_vl_messages(str(bundle), msgs, add_generation_prompt=False)
        f = model.vision(pv, grid)
        mx.eval(f)
        n_img = int(sum(1 for t in ids if t == IMG))
        if f.shape[0] != n_img:
            raise SystemExit(f"{p.name}: {f.shape[0]} features for {n_img} image tokens")
        rid = f"viscal:{i:04d}:{p.stem}"
        rows.append({"id": rid, "set": "calib", "domain": "vision", "effort": None, "ids": ids, "n_tok": len(ids)})
        feats[rid] = np.array(mx.view(f.astype(mx.bfloat16), mx.uint16))
        if i % 50 == 0:
            print(f"[{i}/{len(items)}] {p.name}: {len(ids)} tokens ({n_img} image)", flush=True)
    del model
    mx.clear_cache()
    with open(work / "rows.jsonl", "w") as f:
        for r in sorted(rows, key=lambda r: r["id"]):
            f.write(json.dumps(r) + "\n")
    cap = work / "capture"; cap.mkdir(exist_ok=True)
    for q in cap.glob("*"):
        if q.is_file():
            q.unlink()
    rws, N = load_rows(work / "rows.jsonl")
    emb = LY.load_embed(LY.Source(Path(a.src).expanduser()))
    sf = StateFile(cap / "state_0.bin", N, (emb.shape[1],), create=True)
    for r in rws:
        h = emb[mx.array(r["ids"])]
        pos = np.where(np.array(r["ids"]) == IMG)[0]
        h[mx.array(pos)] = mx.view(mx.array(feats[r["id"]]), mx.bfloat16).astype(h.dtype)
        mx.eval(h)
        sf.write(r["off"], np.array(mx.view(h, mx.uint16)))
    sf.close()
    (cap / "progress.json").write_text(json.dumps({"embedded": True, "layers_done": 0, "rows": len(rws), "tokens": N}))
    n_img = sum(int((np.array(r["ids"]) == IMG).sum()) for r in rws)
    print(f"vision calibration: {len(rws)} rows, {N} tokens ({n_img} image tokens); state written", flush=True)


if __name__ == "__main__":
    main()
