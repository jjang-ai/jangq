"""Prompts for native MiniMax-M3.1 adaptive traces (INTERNAL, 2026-10-27, CPU only).

Reuses build_corpus_m31's source readers. Each conversation is cut before one of its assistant turns (a random one
for multi-turn sources, keeping the earlier turns with their reasoning, the template's history), so M3.1 writes that
turn itself: its own think / skip decision, reasoning and tool calls. Held-out keys stay held-out (same hash as the
corpus). Effort follows the corpus split (none on ~60%, the rest over low..max).

Output jsonl: id, key, domain, sub, source, set, effort, prompt_ids (rendered with add_generation_prompt).

  python make_prompts_m31.py --out ~/mm31f/corpus/prompts_native.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_corpus_m31 as B  # noqa: E402

# prompts per domain (Eric 2026-10-27: text / coding / agentic / adaptive reasoning first; multimodal last)
QUOTA = {"agentic": 110, "terminal": 80, "coding": 110, "reasoning": 70, "science": 25, "multilingual": 30, "story": 25,
         "long": 10}
TASKS = ("Review this {lang} code: point out bugs, risky edge cases and style problems, then show the fixed version.",
         "Write thorough unit tests for this {lang} code.",
         "Explain what this {lang} code does, step by step, and how it could fail.",
         "Refactor this {lang} code for readability and performance without changing its behaviour.",
         "Add robust error handling and input validation to this {lang} code.",
         "Port this {lang} code to {other}, keeping the behaviour identical.")
LANGS = ("c", "cpp", "go", "java", "javascript", "python", "rust", "shell", "sql", "swift", "typescript")


def src_code_tasks(b, per_lang=10):
    """Coding work across 11 languages on real source files (review / tests / explain / refactor / harden / port)."""
    rnd = random.Random(29)
    for lang in LANGS:
        rows = [r for _, r in B.jl(B.OLD / f"raw/code_{lang}.jsonl")]
        rnd.shuffle(rows)
        k = 0
        for r in rows:
            code = r.get("code") or r.get("content") or ""
            if not 400 <= len(code) <= 6000:
                continue
            task = TASKS[k % len(TASKS)].format(lang=lang, other=rnd.choice([x for x in LANGS if x not in (lang, "sql", "shell")]))
            b.chat(f"{lang}:{r.get('repo_name')}:{r.get('path')}", "coding", f"task_{lang}", "codetask",
                   [{"role": "user", "content": f"{task}\n\n```{lang}\n{code}\n```"}, {"role": "assistant", "content": ""}])
            k += 1
            if k >= per_lang:
                break


SOURCES = (src_code_tasks, B.src_nemotron, B.src_toucan, B.src_hermes, B.src_openhands, B.src_terminal, B.src_trove, B.src_m3_distill,
           B.src_math, B.src_openthoughts, B.src_science, B.src_creative, B.src_long, B.src_multilingual)


class PromptBuilder(B.Builder):
    """Records the conversation cut before an assistant turn instead of rendering whole rows."""

    def __init__(self):
        super().__init__()
        self.rnd = random.Random(23)

    def chat(self, key, domain, sub, source, messages, tools=None, cap=8100):
        if messages is None:
            return
        idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        if not idx or B.has_special(messages) or B.has_special(tools):
            return
        t = self.rnd.choice(idx) if len(idx) > 1 else idx[0]
        ctx = messages[:t]
        if not ctx or ctx[-1]["role"] not in ("user", "tool"):
            return
        eff = B.effort_for(f"{source}:{key}")
        try:
            ids = B.RA.ids_of(self.tok, B.RA.render(self.tok, ctx, tools=tools, effort=eff, add_generation_prompt=True))
        except Exception as e:  # noqa: BLE001
            self.fail[f"{source}: {type(e).__name__}"] += 1
            return
        if len(ids) > 6000:  # leave room to generate inside the 8100-token rows
            self.fail[f"{source}: prompt too long"] += 1
            return
        self.rows.append({"id": f"native:{source}:{key}:{t}", "key": f"{source}:{key}", "domain": domain, "sub": sub,
                          "source": source, "set": "ref" if B.is_ref(f"{source}:{key}") else "calib",
                          "effort": eff, "prompt_ids": ids})

    def raw(self, *a, **k):  # prose rows have no assistant turn to generate
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b = PromptBuilder()
    for fn in SOURCES:
        n0 = len(b.rows)
        fn(b)
        print(f"{fn.__name__:20s} +{len(b.rows) - n0}", flush=True)
    by = collections.defaultdict(list)
    for r in b.rows:
        if not any(t in (r["source"] + r["sub"]).lower() for t in B.EXCLUDE):
            by[r["domain"]].append(r)
    keep = []
    for d, q in QUOTA.items():
        rs = sorted(by.get(d, []), key=lambda r: B.h64("native|" + r["id"]))
        srcs = collections.Counter()
        cap = max(1, int(0.5 * q)) if len({r["source"] for r in rs}) > 1 else q
        got = []
        for r in rs:
            if len(got) >= q:
                break
            if srcs[r["source"]] >= cap:
                continue
            got.append(r); srcs[r["source"]] += 1
        keep += got
        print(f"{d:12s} {len(got):4d} prompts  {dict(srcs)}  held-out {sum(r['set'] == 'ref' for r in got)}")
    with open(a.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    eff = collections.Counter(r["effort"] for r in keep)
    print(f"total {len(keep)} prompts, prompt tokens {sum(len(r['prompt_ids']) for r in keep)}, effort {dict(eff)}")
    print("failures:", dict(b.fail))


if __name__ == "__main__":
    main()
