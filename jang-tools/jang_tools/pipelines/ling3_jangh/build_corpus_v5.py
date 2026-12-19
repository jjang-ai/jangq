"""Assemble the v5 calibration / held-out corpora for Ling-3.0-tiny as RENDERED token ids.

Slices (all rendered through the model's own chat_template.jinja, so the capture sees exactly what Osaurus sends):
  harness      datagen examples (validated): Osaurus system prompt blocks + fresh tool schemas + multi-turn
               user/assistant/tool turns with XML-arg <tool_call>s, grouped <tool_response>s, reasoning on/off
  orchestrator the same conversations under the CURRENT Osaurus orchestrator system prompt (full or compact),
               with spawn_agent / osaurus_config / osaurus_help in the tool set — delegation-shaped traffic
  selfgen      the model's own assistant turns on held-out-disjoint prompts (added by selfgen_v5.py)
  general      corpus_v3 text rendered as a user turn (general / code / zh / science), reasoning on and off
Usage: build_corpus_v5.py MODEL_DIR TRAIN_JSONL HELDOUT_JSONL OUT_TRAIN OUT_HELDOUT [--general-tokens 300000]
"""
import pathlib
import argparse, json, random, sys
from pathlib import Path
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("model_dir"); ap.add_argument("train"); ap.add_argument("heldout"); ap.add_argument("out_train"); ap.add_argument("out_heldout")
ap.add_argument("--general", default="/path/to/corpus_v3.jsonl")
ap.add_argument("--general-tokens", type=int, default=300_000)
ap.add_argument("--orchestrator", default="/path/to/osaurus_orchestrator_prompt_fresh.json")
ap.add_argument("--catalog", default="/path/to/osaurus_tools_fresh.json")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
catalog = json.loads(pathlib.Path(a.catalog).read_text())["tools"]
catalog = catalog if isinstance(catalog, dict) else {t["name"]: t for t in catalog}
orch = json.loads(pathlib.Path(a.orchestrator).read_text())
rng = random.Random(5)

def schema(name):
    t = catalog.get(name)
    if not t:
        return None
    return {"type": "function", "function": {"name": name, "description": t.get("description", ""), "parameters": t.get("parameters", {"type": "object", "properties": {}})}}

def render(system, tools, messages, thinking):
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    return tok.apply_chat_template(msgs, tools=tools or None, tokenize=True, add_generation_prompt=False, enable_thinking=thinking)

def load_examples(path):
    exs = []
    for line in open(path):
        try: exs.append(json.loads(line))
        except json.JSONDecodeError: pass
    return exs

def emit(exs, out, tag):
    n = 0; toks = 0
    for ex in exs:
        tools = [s for s in (schema(t) for t in ex["tools"]) if s]
        thinking = bool(ex.get("thinking", True)) if not isinstance(ex.get("thinking"), str) else ex["thinking"] == "True"
        ids = render(ex["system"], tools, ex["messages"], thinking)
        out.write(json.dumps({"ids": ids, "source": f"{tag}:{ex['family']}", "thinking": thinking}) + "\n"); n += 1; toks += len(ids)
        # orchestrator-framed twin for a third of the examples: same conversation, current orchestrator prompt on top,
        # delegation tools added to the tool set
        if rng.random() < 0.34:
            variant = "compact" if rng.random() < 0.5 else "full"
            otools = tools + [s for s in (schema(t) for t in ("spawn_agent", "osaurus_help", "osaurus_config", "osaurus_inspect")) if s and t not in ex["tools"]]
            ids = render(orch[variant], otools, ex["messages"], thinking)
            out.write(json.dumps({"ids": ids, "source": f"{tag}:orchestrator-{variant}", "thinking": thinking}) + "\n"); n += 1; toks += len(ids)
    return n, toks

def emit_general(out, budget):
    recs = [json.loads(l) for l in open(a.general) if l.strip()]
    rng.shuffle(recs); n = toks = 0
    for r in recs:
        if toks >= budget: break
        text = (r.get("text") or "").strip()
        if not text: continue
        thinking = rng.random() < 0.6
        ids = render(None, None, [{"role": "user", "content": text[:6000]}], thinking)[:2048]
        out.write(json.dumps({"ids": ids, "source": f"general:{r.get('domain','general')}", "thinking": thinking}) + "\n"); n += 1; toks += len(ids)
    return n, toks

with open(a.out_train, "w") as f:
    n1, t1 = emit(load_examples(a.train), f, "harness")
    n2, t2 = emit_general(f, a.general_tokens)
with open(a.out_heldout, "w") as f:
    n3, t3 = emit(load_examples(a.heldout), f, "heldout")
print(json.dumps({"train_harness": [n1, t1], "train_general": [n2, t2], "heldout_harness": [n3, t3]}))
