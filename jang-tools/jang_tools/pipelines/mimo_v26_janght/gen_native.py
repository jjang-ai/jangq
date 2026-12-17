"""Native traces from the exact MiMo-V2.6-Flash-MOPD source (INTERNAL, 2026-10-14). MLX_ENABLE_TF32=0.

Prompts: mimot.gen_prompts. Model: mimot.gen_model (stock v26 modules, raw MXFP4 experts streamed from the stage).
  * prefill: LAYER-MAJOR over a wave of prompts (one pass over the 150 GiB of experts serves every prompt of the wave);
    SWA rotating caches are trimmed to their window after every chunk so a wave fits in memory;
  * decode: mlx_lm BatchGenerator (continuous batching, BatchKVCache / BatchRotatingKVCache), T=1.0, top-p 0.95 (the
    model card's sampling), stop on <|im_end|> / <|endoftext|> / <|mimo_audio_eod|>; when the active batch drops
    below --refill x batch, the next wave is prefilled and inserted;
  * agent scenarios: the native turn is parsed like the runtime parsers do (<think>…</think>, XML tool calls); calls are
    answered with the tool catalogue's results and the conversation is re-rendered through the chat template for the
    next native round (that is what a serving runtime feeds the model).
Output jsonl (append, resumable by pid:round): {"pid","round","set","domain","src","think","ids","gen_start",
"finish","text","calls"}; ids = rendered prompt + generated tokens.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import deque
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm.generate import BatchGenerator
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import RotatingKVCache
from mlx_lm.sample_utils import make_sampler

from mimot.gen_model import build_model
from mimot.stage import PROJ

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh"))

STOP = [151645, 151643, 151672]
CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.S)


def parse_turn(text: str, think: bool):
    """Native assistant text -> (reasoning, content, calls) the way think_xml + xml_function parsers split it."""
    reasoning = ""
    if think:
        if "</think>" not in text:
            return None
        r, text = text.split("</think>", 1)
        reasoning = r.replace("<think>", "", 1).strip()
    calls = [{"type": "function", "function": {"name": n.strip(), "arguments": {k.strip(): v.strip() for k, v in PARAM_RE.findall(body)}}}
             for n, body in CALL_RE.findall(text)]
    content = CALL_RE.sub("", text).replace("<|im_end|>", "").strip()
    return reasoning, content, calls


def trim_swa(cache):
    for c in cache:
        if isinstance(c, RotatingKVCache) and c.keys is not None and c.keys.shape[2] > c.max_size:
            c.keys = c.keys[..., -c.max_size:, :]; c.values = c.values[..., -c.max_size:, :]
            c._idx = c.max_size


def prefill_wave(model, store, prompts: list[list[int]], chunk: int, embs=None):
    """Layer-major prefill of prompt[:-1] for every prompt; returns per-prompt caches.
    embs[j] (optional): (L, H) input embeddings of prompt j (media rows: tower outputs spliced at the pad positions)."""
    layers = model.model.layers
    caches = [model.make_cache() for _ in prompts]
    hs = []
    for j, p in enumerate(prompts):
        e = embs[j] if embs is not None else None
        if e is not None:
            assert e.shape[0] == len(p), (e.shape, len(p))
            h = e[:-1][None].astype(mx.bfloat16)
        else:
            h = model.model.embed_tokens(mx.array(p[:-1])[None])
        mx.eval(h); hs.append(h)
    sw = model.args.sliding_window
    for li, layer in enumerate(layers):
        pinned = li in store.streamed
        if pinned:
            d = mx.load(str(store.path(li)))
            for q in PROJ:
                lin = getattr(layer.mlp.switch_mlp, q)
                lin.weight = d[f"model.layers.{li}.mlp.switch_mlp.{q}.weight"]; lin.scales = d[f"model.layers.{li}.mlp.switch_mlp.{q}.scales"]
            store.resident.add(li)                       # StreamedMoE uses the module's weights as they are
        try:
            for j in range(len(prompts)):
                outs, c = [], caches[j][li]
                for c0 in range(0, hs[j].shape[1], chunk):
                    h = hs[j][:, c0:c0 + chunk]
                    mask = create_attention_mask(h, c, window_size=sw) if layer.is_swa else create_attention_mask(h, c)
                    o = layer(h, mask, c); mx.eval(o, c.state); outs.append(o)
                    if layer.is_swa:
                        trim_swa([c])
                hs[j] = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
                mx.eval(hs[j])
        finally:
            if pinned:
                store.resident.discard(li)
                for q in PROJ:
                    lin = getattr(layer.mlp.switch_mlp, q); lin.weight = store.ph_w; lin.scales = store.ph_s
                del d
        mx.clear_cache()
    del hs
    return caches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--stage", required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=320); ap.add_argument("--resident", type=int, default=10)
    ap.add_argument("--refill", type=float, default=0.6); ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--sets", default="calib,klref,agentic_ref")
    ap.add_argument("--max-new-cap", type=int, default=0, help="debug: cap max_new")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only-media", action="store_true", help="run only rows with an emb_file (mimot.gen_mm)")
    ap.add_argument("--deadline-min", type=float, default=0, help="no new round-0 wave after this many minutes")
    ap.add_argument("--drain-frac", type=float, default=0.3, help="after the deadline, cut live turns once fewer than this x batch remain")
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    mx.set_cache_limit(4 * 2 ** 30)       # freed expert stacks / grown KV buffers must not pile up in MLX's buffer cache
    from transformers import AutoTokenizer
    from n05.build_corpus import T
    tok = AutoTokenizer.from_pretrained(a.src)
    tmpl = (Path(a.src) / "chat_template.jinja").read_text()
    rng = random.Random(a.seed)
    mx.random.seed(a.seed)
    sets = set(a.sets.split(","))
    rows = [json.loads(l) for l in open(a.prompts)]
    rows = [r for r in rows if r["set"] in sets and (not a.only_media or r.get("emb_file"))]
    if a.limit:
        rows = rows[: a.limit]
    def render(job):
        if job.get("emb_file"):
            return np.asarray(mx.load(job["emb_file"])["ids"]).astype(np.int64).tolist()
        s = tok.apply_chat_template(job["messages"], tools=job["tools"] or None, tokenize=False, add_generation_prompt=True,
                                    enable_thinking=job["think"], chat_template=tmpl)
        return tok.encode(s, add_special_tokens=False)

    def next_round(job, text, reason):
        """Agent scenario: the runtime-parsed native turn + the catalogue's tool results -> the next round's job."""
        sc = job.get("scenario")
        parsed = parse_turn(text, job["think"])
        if not (sc and parsed and parsed[2] and reason == "stop" and job["round"] + 1 < sc["rounds_left"]):
            return None
        reasoning, content, calls = parsed
        msgs = job["messages"] + [{"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": calls}]
        for c in calls:
            n = c["function"]["name"]
            res = T[n][1](rng, sc["fam"])[2] if n in T else {"error": f"unknown tool: {n}"}
            msgs.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False)})
        nxt = {**job, "messages": msgs, "round": job["round"] + 1}
        nxt.pop("gen", None); nxt.pop("ids", None)
        nxt["prompt_tokens"] = len(render(nxt))
        return nxt if nxt["prompt_tokens"] <= 3500 else None

    done, recs = set(), {}
    outp = Path(a.out)
    if outp.exists():
        for l in open(outp):
            x = json.loads(l); done.add((x["pid"], x["round"])); recs[(x["pid"], x["round"])] = x
    queue = deque()
    resumed = []
    for r in rows:
        if (r["pid"], 0) not in done:
            queue.append({**r, "round": 0})
        elif r.get("scenario"):                                             # rebuild a pending later round from the records
            job = {**r, "round": 0}
            while (job["pid"], job["round"]) in done:
                rec = recs[(job["pid"], job["round"])]
                job = next_round(job, rec["text"], rec["finish"])
                if job is None:
                    break
            if job is not None:
                resumed.append(job)
    queue = deque(list(queue) + resumed)
    # long prompts last so a wave's left padding stays short; within the queue keep similar lengths together
    # held-out sets first, then agent scenarios, then documents (shuffled); long prompts after short ones within a group
    # so a wave's left padding stays short (ascending prompt length). After --deadline-min no new wave starts (unrun documents become prompt-only
    # calibration rows in mimot.build_corpus).
    prio = lambda j: 0 if j["set"] != "calib" else (1 if (j.get("scenario") or j.get("emb_file")) else 2)
    queue = deque(sorted(queue, key=lambda j: (prio(j), j["prompt_tokens"])))
    print(f"{len(rows)} prompts, {len(queue)} jobs to run ({len(resumed)} resumed later rounds), batch {a.batch}, resident MoE layers {a.resident}", flush=True)
    t0 = time.time()
    model, store = build_model(a.stage, a.src, a.resident)
    print(f"model built {time.time()-t0:.0f}s  active {mx.get_active_memory()/2**30:.1f} GiB", flush=True)
    gen = BatchGenerator(model, max_tokens=4096, stop_tokens=[[s] for s in STOP], sampler=make_sampler(temp=1.0, top_p=0.95),
                         completion_batch_size=a.batch, prefill_batch_size=a.batch, prefill_step_size=2048)
    live = {}                                                               # uid -> job
    fout = open(outp, "a")
    n_tok = n_done = steps = 0; t_start = time.time(); t_pref = 0.0

    def finish(job, reason):
        nonlocal n_done
        g = job["gen"]
        text = tok.decode(g)
        parsed = parse_turn(text, job["think"])
        calls = parsed[2] if parsed else []
        rec = {"pid": job["pid"], "round": job["round"], "set": job["set"], "domain": job["domain"], "src": job["src"],
               "think": job["think"], "ids": job["ids"] + g, "gen_start": len(job["ids"]), "finish": reason, "text": text,
               "calls": [c["function"]["name"] for c in calls], "emb_file": job.get("emb_file")}
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush(); n_done += 1
        nxt = next_round(job, text, reason)
        if nxt is not None:
            queue.appendleft(nxt)

    stop_file = Path(a.out).parent / "STOP_GEN"
    while live or (queue and (not a.deadline_min or time.time() - t_start < a.deadline_min * 60 or queue[0]["round"] > 0)):
        past = a.deadline_min and time.time() - t_start >= a.deadline_min * 60
        if stop_file.exists() or (past and live and len(live) <= a.drain_frac * a.batch):
            # every decode step streams all experts whatever the batch size: a draining batch wastes the I/O. Cut the
            # remaining turns where they are (still native text, finish = "cut") and stop.
            gen.remove(list(live))
            for u, j in list(live.items()):
                finish(j, "cut")
            live.clear(); queue.clear()
            print(f"drain cut ({'stop file' if stop_file.exists() else 'deadline'})", flush=True)
            break
        if queue and len(live) <= a.refill * a.batch and (not a.deadline_min or time.time() - t_start < a.deadline_min * 60
                                                            or queue[0]["round"] > 0):
            wave = []
            while queue and len(live) + len(wave) < a.batch:
                j = queue.popleft(); j["ids"] = render(j); j["gen"] = []
                if a.max_new_cap:
                    j["max_new"] = min(j["max_new"], a.max_new_cap)
                wave.append(j)
            tp = time.time()
            embs = [mx.load(j["emb_file"])["emb"] if j.get("emb_file") else None for j in wave]
            caches = prefill_wave(model, store, [j["ids"] for j in wave], a.chunk, embs)
            del embs
            uids = gen.insert([[j["ids"][-1]] for j in wave], max_tokens=[j["max_new"] for j in wave], caches=caches)
            del caches
            for u, j in zip(uids, wave):
                live[u] = j
            t_pref += time.time() - tp
            print(f"[wave] prefilled {len(wave)} prompts ({sum(len(j['ids']) for j in wave)} tokens) in {time.time()-tp:.0f}s; "
                  f"live {len(live)} queue {len(queue)}  active {mx.get_active_memory()/2**30:.1f} GiB peak {mx.get_peak_memory()/2**30:.1f}", flush=True)
        ts = time.time()
        resps = gen.next_generated()
        steps += 1
        for r in resps:
            j = live.get(r.uid)
            if j is None:
                continue
            j["gen"].append(int(r.token)); n_tok += 1
            if r.finish_reason is not None:
                del live[r.uid]
                finish(j, r.finish_reason)
        if steps % 10 == 0:
            el = time.time() - t_start
            print(f"step {steps}  live {len(live)}  done {n_done}  gen tokens {n_tok}  {n_tok/el:.1f} tok/s overall  "
                  f"last step {time.time()-ts:.1f}s  prefill {t_pref/60:.1f} min  elapsed {el/60:.1f} min  "
                  f"active {mx.get_active_memory()/2**30:.1f} GiB peak {mx.get_peak_memory()/2**30:.1f}  loads {store.loads}", flush=True)
    gen.close(); fout.close()
    print(f"GEN DONE {n_done} turns, {n_tok} generated tokens, {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
