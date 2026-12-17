"""Image prompts for the Ornith-1.5-122B native corpus (INTERNAL, 2026-10-17). Port of boltt.gen_mm.

Each row = chat template (user turn = image + question, the row's thinking mode) rendered by the SOURCE processor
(Qwen3-VL image processor: dynamic resolution, 2x2 merge -> <|image_pad|> runs), the capped PNG saved next to it.
ornt.gen_llama sends the PNG + messages to llama-server (Q6_K + f16 mmproj) for the native answer; the capture renders
the prompt with the same processor and runs the BF16 vision tower in torch, so the experts are calibrated and scored on
real image tokens. Sources (calibration and held-out disjoint by stream position): COCO-Caption2017 val (photos), DocVQA
validation (documents), ChartQA test (charts). Long side capped at 768 px (photos) / 1024 px (documents, charts).
Appends rows (same schema as ornt.gen_prompts + image_file, prompt_text) to --out.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from ornt.gen_prompts import MODE_KW, MODES, MODE_P, MAX_NEW, MAX_NEW_REF

COCO_Q = ["Describe this image in detail.", "What is happening in this picture?", "List the main objects you can see and where they are.",
          "Write a one-paragraph caption for this photo.", "Décris cette image en quelques phrases.", "¿Qué se ve en esta imagen?",
          "この画像について説明してください。", "Is there anything unusual in this image? Explain."]
SRCS = [("coco", "lmms-lab/COCO-Caption2017", None, "val", 64, 12, 3000, 768, lambda r, g: g.choice(COCO_Q)),
        ("docvqa", "lmms-lab/DocVQA", "DocVQA", "validation", 44, 8, 3000, 1024,
         lambda r, g: r["question"] + g.choice(["", " Answer from the document.", " Quote the relevant text."])),
        ("chartqa", "lmms-lab/ChartQA", None, "test", 44, 8, 1500, 1024,
         lambda r, g: r["question"] + g.choice(["", " Explain how you read it from the chart."]))]


def cap(img, side):
    img = img.convert("RGB")
    w, h = img.size; s = side / max(w, h)
    return img.resize((max(32, int(w * s)), max(32, int(h * s)))) if s < 1 else img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir with the source processor / tokenizer files")
    ap.add_argument("--out", required=True); ap.add_argument("--img-dir", required=True)
    ap.add_argument("--pid-base", type=int, default=100000); ap.add_argument("--seed", type=int, default=20261017)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoProcessor
    rng = random.Random(a.seed)
    proc = AutoProcessor.from_pretrained(a.src)
    d = Path(a.img_dir); d.mkdir(parents=True, exist_ok=True)
    rows, pid = [], a.pid_base
    for key, name, cfg, split, ncal, nho, skip, side, q in SRCS:
        for set_, n, sk in (("calib", ncal, 0), ("klref", nho, skip)):
            t0 = time.time()
            ds = load_dataset(name, cfg, split=split, streaming=True) if cfg else load_dataset(name, split=split, streaming=True)
            if sk:
                ds = ds.skip(sk)
            got = 0
            for r in ds:
                if got >= n:
                    break
                m = rng.choices(MODES, MODE_P)[0]
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q(r, rng)}]}]
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **MODE_KW[m])
                img = cap(r["image"], side)
                try:
                    enc = proc(text=[text], images=[img], return_tensors="pt")
                except Exception as e:
                    print(f"  skip {key} row: {e!r}"[:200], flush=True); continue
                n_ids = int(enc["input_ids"].shape[1])
                if n_ids > 4500:
                    continue
                f = d / f"p{pid}.png"
                img.save(str(f))
                rows.append({"pid": pid, "set": set_, "domain": "image", "src": key, "messages": msgs, "tools": None, "mode": m,
                             "think": m != "off", "max_new": MAX_NEW[m] if set_ == "calib" else MAX_NEW_REF, "prompt_tokens": n_ids,
                             "scenario": None, "image_file": str(f), "prompt_text": text,
                             "image_grid_thw": enc["image_grid_thw"][0].tolist()})
                pid += 1; got += 1
            print(f"{key:8s} {set_:6s} {got}/{n}  {time.time()-t0:.0f}s", flush=True)
    with open(a.out, "a") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"MM PROMPTS DONE {len(rows)} rows, {sum(r['prompt_tokens'] for r in rows)} prompt tokens", flush=True)


if __name__ == "__main__":
    main()
