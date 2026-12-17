"""Multimodal prompts for the MiMo-MOPD native corpus (INTERNAL, 2026-10-14), Eric: "also multimodality".

The vision and audio towers ship unquantized (BF16; audio tokenizer fp32 as the runtime runs it), but their outputs feed the
SAME routed experts we quantize. So image and audio prompts go through the exact towers (jang_tools.mimo_v2.v26_omni,
the module vMLX's mimo_v26 runtime uses, weights read from the source), and the source model writes the answer natively
(mimot.gen_native, input embeddings). Capture / streval replay the saved prompt embeddings.

  prep: <out_dir>/<pid>.safetensors {"ids": expanded prompt ids int32, "emb": (L, 4096) bf16} + rows appended to a
        prompts file (schema of mimot.gen_prompts + "emb_file"). Every 6th item -> held-out "klref" (domain image/audio).
"""
from __future__ import annotations

import argparse
import io
import signal
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.mimo_v2.v26_omni import Media, MiMoV26Omni

IMG = [  # (dataset, config, n) from HuggingFaceM4/the_cauldron: image + question/answer pairs
    ("chartqa", 30), ("docvqa", 30), ("vqav2", 30), ("screen2words", 20), ("ai2d", 20), ("textcaps", 20), ("infographic_vqa", 15),
]
IMG_FREE = ["Describe this image in detail.", "What is going on in this picture? Be specific.", "请详细描述这张图片。",
            "Extract all the text you can read in this image.", "What would you click next in this screen to change a setting, and why?"]
AUD = [("openslr/librispeech_asr", "clean", "validation", 40, "en"), ("google/fleurs", "cmn_hans_cn", "validation", 20, "zh")]
AUD_Q = {"en": ["Transcribe this audio.", "What is the speaker talking about? Summarize in two sentences.", "Transcribe the audio, then translate it into Chinese."],
         "zh": ["请转写这段音频。", "这段音频讲了什么？", "Transcribe this audio and translate it into English."]}


class _Shim:
    """MiMoV26Omni only needs model.model.embed_tokens."""

    def __init__(self, emb):
        class M: pass
        self.model = M(); self.model.embed_tokens = lambda ids: emb[ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True)
    ap.add_argument("--base", required=True, help="prompts file to extend (pids continue after its max)")
    ap.add_argument("--out", required=True); ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261016)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from datasets import load_dataset
    from PIL import Image
    tok = AutoTokenizer.from_pretrained(a.src)
    tmpl = (Path(a.src) / "chat_template.jinja").read_text()
    emb = mx.load(str(Path(a.stage) / "nonexp.safetensors"))["model.embed_tokens.weight"]
    omni = MiMoV26Omni(a.src, _Shim(emb), tok)
    rng = random.Random(a.seed)

    def _timeout(*_):
        raise TimeoutError("dataset stream timed out")
    signal.signal(signal.SIGALRM, _timeout)
    rows = [json.loads(l) for l in open(a.base)]
    pid = max(r["pid"] for r in rows) + 1
    ed = Path(a.emb_dir); ed.mkdir(parents=True, exist_ok=True)
    new = []

    def add(content, media, domain, src):
        nonlocal pid
        think = rng.random() >= 0.15
        msgs = [{"role": "user", "content": content}]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think, chat_template=tmpl)
        ids0 = tok.encode(s, add_special_tokens=False)
        ids, e = omni.build(ids0, media)
        if e is None or ids.shape[0] > 3500:
            return False
        mx.eval(ids, e)
        f = ed / f"{pid}.safetensors"
        mx.save_safetensors(str(f), {"ids": ids.astype(mx.int32), "emb": e.astype(mx.bfloat16)})
        set_ = "klref" if len(new) % 6 == 5 else "calib"
        new.append({"pid": pid, "set": set_, "domain": domain, "src": src, "messages": msgs, "tools": None, "think": think,
                    "max_new": 512, "prompt_tokens": int(ids.shape[0]), "scenario": None, "emb_file": str(f)})
        pid += 1
        return True
    for cfg, n in IMG:
        t0 = time.time(); got = 0
        try:
            ds = load_dataset("HuggingFaceM4/the_cauldron", cfg, split="train", streaming=True)
            signal.alarm(600)                                                  # a stuck stream skips the config
            for i, r in enumerate(ds):
                if got >= n or i > 20 * n:
                    break
                ims = r.get("images") or []
                if len(ims) != 1:
                    continue
                im = ims[0]
                im = im if isinstance(im, Image.Image) else Image.open(io.BytesIO(im["bytes"]))
                im = im.convert("RGB")
                texts = r.get("texts") or []
                q = texts[0]["user"].strip() if texts and rng.random() < 0.7 else rng.choice(IMG_FREE)
                if add([{"type": "image"}, {"type": "text", "text": q}], Media(images=[im]), "image", f"cauldron:{cfg}"):
                    got += 1
        except BaseException as ex:
            print(f"SKIP image {cfg}: {str(ex)[:200]}", flush=True)
        signal.alarm(0)
        print(f"image {cfg:16s} {got}/{n}  {time.time()-t0:.0f}s", flush=True)
    for d, cfg, split, n, lang in AUD:
        t0 = time.time(); got = 0
        try:
            from datasets import Audio
            import soundfile as sf
            ds = load_dataset(d, cfg, split=split, streaming=True).cast_column("audio", Audio(decode=False))
            signal.alarm(600)
            for i, r in enumerate(ds):
                if got >= n or i > 10 * n:
                    break
                au = r.get("audio") or {}
                wav, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32", always_2d=False)
                if wav.size < sr * 2 or wav.size > sr * 30:
                    continue
                q = rng.choice(AUD_Q[lang])
                if add([{"type": "audio"}, {"type": "text", "text": q}], Media(audios=[(wav, sr)]), "audio", f"{d}:{cfg}"):
                    got += 1
        except BaseException as ex:
            print(f"SKIP audio {d}: {str(ex)[:200]}", flush=True)
        signal.alarm(0)
        print(f"audio {d:28s} {got}/{n}  {time.time()-t0:.0f}s", flush=True)
    with open(a.out, "w") as f:
        for r in rows + new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(json.dumps(Counter(f"{r['set']}:{r['domain']}" for r in new)))
    print(f"MM PROMPTS DONE +{len(new)} ({sum(r['prompt_tokens'] for r in new)} prompt tokens)")


if __name__ == "__main__":
    main()
