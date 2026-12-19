"""Build the MiniMax-M3.1-Flash JANGHT calibration + held-out corpus (INTERNAL, 2026-10-27, local-mac, CPU only).

Chat rows are rendered through the source chat template (adaptive reasoning only; scripts/render_adaptive.py) and
tokenized with the source tokenizer:
  - an assistant turn with reasoning text renders as a think turn (<mm:think>..</mm:think>answer), one without as a
    skip turn (</mm:think>answer); past turns keep their reasoning (the template's all-turn-visible history);
  - effort: none on ~60% of rows, the rest split over low / medium / high / xhigh / max (stable hash per item).
Raw-text rows (encyclopedic / multilingual prose) are ]~!b[ + text, no template.
Held-out = ~10% of source items (stable hash), disjoint from calibration by item key.
Security-labeled sources are not read here (see 00-PLAN open question 1).

Truncation caps are not multiples of 256 (8100 / 6100 / 2040 / 16300), so no row length divides evenly by a cache step.
Row schema: id, key, domain, sub, source, set (calib | ref), kind (chat | raw), effort, ids, n_tok, stats_from,
n_think, n_skip (assistant turns by their first token).

  python build_corpus_m31.py --out ~/mm31f/corpus/corpus_m31_janght.jsonl
"""
from __future__ import annotations

import pathlib
import argparse
import collections
import glob
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import render_adaptive as RA  # noqa: E402

HOME = Path.home()
SRC_MODEL = HOME / "mm31f/src/MiniMax-M3.1-Flash"
OLD = HOME / "dsv41/corpus/src"          # sources shared with the DSV4.1 campaign
NEW = HOME / "mm31f/corpus/src"          # sources fetched for this campaign (fetch_sources.sh, pinned revisions)
BOD = 200034                             # ]~!b[
EXCLUDE = ("sec", "cyber", "vuln", "exploit", "attack", "pentest")
SPECIAL = ["]~b]", "[e~[", "]~!b[", "]<]minimax[>[", "<mm:think>", "</mm:think>", "]<]image[>[", "]<]video[>[",
           "<think>", "</think>"]
_SPECIAL_RX = re.compile("|".join(re.escape(s) for s in SPECIAL))
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
EFFORTS = (None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
           "low", "low", "medium", "medium", "high", "high", "xhigh", "xhigh", "max", "max")  # 15 / 25 none


def h64(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], 16)


def is_ref(key: str) -> bool:
    return h64("mm31-ref|" + key) % 10 == 0


def effort_for(key: str):
    return EFFORTS[h64("mm31-effort|" + key) % len(EFFORTS)]


def has_special(obj) -> bool:
    if isinstance(obj, str):
        return bool(_SPECIAL_RX.search(obj))
    if isinstance(obj, dict):
        return any(has_special(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_special(v) for v in obj)
    return False


def split_think(text):
    m = THINK_RE.search(text or "")
    if not m:
        return "", (text or "").strip()
    return m.group(1).strip(), (text[: m.start()] + text[m.end():]).strip()


def args_obj(a):
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:  # noqa: BLE001
            return {"input": a}
    return a if isinstance(a, dict) else {"input": a}


def tool_messages(msgs, tools=None):
    """OpenAI-style messages -> the template's: reasoning split out, tool-call arguments as objects, tool turns
    only after an assistant tool call (the template raises otherwise)."""
    out, open_call = [], False
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            reason = m.get("reasoning_content") or ""
            r2, content = split_think(m.get("content") if isinstance(m.get("content"), str) else "")
            reason = (reason + "\n\n" + r2).strip() if r2 else reason
            a = {"role": "assistant", "content": content}
            if reason:
                a["reasoning_content"] = reason
            calls = [{"type": "function", "function": {"name": tc.get("function", tc)["name"],
                                                      "arguments": args_obj(tc.get("function", tc).get("arguments"))}}
                     for tc in m.get("tool_calls") or []]
            if calls:
                a["tool_calls"] = calls
            open_call = bool(calls)
            out.append(a)
        elif role == "tool":
            if not open_call:
                return None
            c = m.get("content")
            out.append({"role": "tool", "content": c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)})
        elif role in ("user", "system"):
            c = m.get("content")
            out.append({"role": role, "content": c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)})
            open_call = False
    return out


class Builder:
    def __init__(self):
        self.tok = RA.load(str(SRC_MODEL))
        self.rows, self.fail = [], collections.Counter()

    def _row(self, key, domain, sub, source, kind, effort, ids):
        pos = RA.decision_positions(self.tok, ids) if kind == "chat" else []
        first = [ids[p] for p in pos]
        self.rows.append({"id": f"{source}:{key}", "key": key, "domain": domain, "sub": sub, "source": source,
                          "set": "ref" if is_ref(f"{source}:{key}") else "calib", "kind": kind, "effort": effort,
                          "ids": ids, "n_tok": len(ids), "stats_from": 0,
                          "n_think": first.count(RA.THINK), "n_skip": first.count(RA.SKIP)})

    def chat(self, key, domain, sub, source, messages, tools=None, cap=8100):
        if messages is None or not any(m["role"] == "assistant" for m in messages):
            self.fail[f"{source}: no assistant turn"] += 1
            return
        if has_special(messages) or has_special(tools):
            self.fail[f"{source}: special"] += 1
            return
        eff = effort_for(f"{source}:{key}")
        try:
            ids = RA.ids_of(self.tok, RA.render(self.tok, messages, tools=tools, effort=eff))
        except Exception as e:  # noqa: BLE001
            self.fail[f"{source}: {type(e).__name__}"] += 1
            return
        self._row(key, domain, sub, source, "chat", eff, ids[:cap])

    def raw(self, key, domain, sub, source, text, cap=2040):
        if not text or has_special(text):
            self.fail[f"{source}: special/empty"] += 1
            return
        self._row(key, domain, sub, source, "raw", None, [BOD] + RA.ids_of(self.tok, text)[: cap - 1])


def jl(path, n=None):
    with open(path) as f:
        for i, line in enumerate(f):
            if n is not None and i >= n:
                return
            yield i, json.loads(line)


# ------------------------------------------------------------------------------------------------- sources
def src_m3_claude_code(b):
    """MiniMax-M3 coding agent sessions (armand0e, 31 sessions): adaptive think / skip turns in agent loops. Tool
    schemas are not in the logs; each tool gets a schema from the argument names it was called with."""
    for f in sorted(glob.glob(str(NEW / "m3_claude_code/*.jsonl"))):
        msgs, seen, last_id = [], {}, None
        for _, r in jl(f):
            t, m = r.get("type"), r.get("message")
            if t not in ("user", "assistant") or not isinstance(m, dict):
                continue
            blocks = m.get("content") if isinstance(m.get("content"), list) else [{"type": "text", "text": m.get("content") or ""}]
            if t == "assistant":
                if m.get("id") == last_id and msgs and msgs[-1]["role"] == "assistant":
                    a = msgs[-1]
                else:
                    a = {"role": "assistant", "content": ""}
                    msgs.append(a)
                    last_id = m.get("id")
                for bl in blocks:
                    if bl.get("type") == "thinking" and bl.get("thinking"):
                        a["reasoning_content"] = (a.get("reasoning_content", "") + "\n" + bl["thinking"]).strip()
                    elif bl.get("type") == "text":
                        a["content"] = (a["content"] + "\n" + (bl.get("text") or "")).strip()
                    elif bl.get("type") == "tool_use":
                        inp = bl.get("input") or {}
                        a.setdefault("tool_calls", []).append({"function": {"name": bl["name"], "arguments": inp}})
                        seen.setdefault(bl["name"], set()).update(inp if isinstance(inp, dict) else [])
            else:
                last_id = None
                res = [bl for bl in blocks if bl.get("type") == "tool_result"]
                if res:
                    for bl in res:
                        c = bl.get("content")
                        if isinstance(c, list):
                            c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                        msgs.append({"role": "tool", "content": c or ""})
                else:
                    text = "\n".join(bl.get("text", "") for bl in blocks if bl.get("type") == "text").strip()
                    if text:
                        msgs.append({"role": "user", "content": text})
        tools = [{"type": "function", "function": {"name": n, "description": "", "parameters": {
            "type": "object", "properties": {k: {"type": "string"} for k in sorted(ks)}}}} for n, ks in sorted(seen.items())]
        conv = tool_messages(msgs, tools)
        if conv is None:
            b.fail["m3cc: tool order"] += 1
            continue
        # one row per user turn window keeps rows inside the cap with whole tool loops
        starts = [i for i, m in enumerate(conv) if m["role"] == "user"] + [len(conv)]
        for k in range(len(starts) - 1):
            b.chat(f"{Path(f).stem}:{k}", "agentic", "m3_claude_code", "m3cc", conv[starts[k]:starts[k + 1]], tools)


def src_m3_distill(b, n=6000):
    """MiniMax-M3 API distill rows (empero-ai, verified): think turns for math / code / MC / ifeval."""
    for i, r in jl(next(iter(glob.glob(str(NEW / "m3_distill/*.jsonl")))), n * 4):
        if not r.get("verified") or h64(f"m3d|{i}") % 4:
            continue
        dom = "coding" if r["task"] == "code" else "reasoning"
        b.chat(f"{r['prompt_id']}", dom, f"m3_{r['task']}", "m3d", [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "reasoning_content": r.get("reasoning") or "", "content": r.get("output") or ""}])


def src_nemotron(b, n=1400):
    for i, r in jl(OLD / "raw/agent_nemotron.jsonl", n):
        conv = tool_messages(r["messages"], r.get("tools"))
        if conv and any(m.get("tool_calls") for m in conv):
            b.chat(r["uuid"], "agentic", "nemotron", "nemotron", conv, r.get("tools"))


def src_toucan(b, n=900):
    for i, r in jl(OLD / "raw/agent_toucan.jsonl", n):
        try:
            tools = json.loads(r["tools"]); msgs = json.loads(r["messages"])
        except Exception:  # noqa: BLE001
            continue
        tools = [t if "type" in t else {"type": "function", "function": t} for t in tools]
        b.chat(r["uuid"], "agentic", "toucan", "toucan", tool_messages(msgs, tools), tools)


def src_hermes(b, n=600):
    rows = json.loads(pathlib.Path(OLD / "datasets/hermes/func-calling.json").read_text())
    role_map = {"human": "user", "gpt": "assistant", "tool": "tool"}
    call_rx = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
    for i, r in enumerate(rows[:n]):
        try:
            tools = json.loads(r["tools"]) if isinstance(r.get("tools"), str) else r.get("tools")
        except Exception:  # noqa: BLE001
            continue
        msgs = []
        for c in r["conversations"]:
            role, text = role_map.get(c.get("from")), c.get("value") or ""
            if role == "assistant":
                calls = []
                for raw in call_rx.findall(text):
                    try:
                        o = json.loads(raw.replace("'", '"'))
                        calls.append({"function": {"name": o["name"], "arguments": o.get("arguments", {})}})
                    except Exception:  # noqa: BLE001
                        pass
                msgs.append({"role": "assistant", "content": call_rx.sub("", text).strip(), "tool_calls": calls})
            elif role == "tool":
                msgs.append({"role": "tool", "content": re.sub(r"</?tool_response>", "", text).strip()})
            elif role:
                msgs.append({"role": role, "content": text})
        tools = tools if isinstance(tools, list) else None
        b.chat(r.get("id", f"h{i}"), "agentic", "hermes", "hermes", tool_messages(msgs, tools), tools)


def src_openhands(b, n=400):
    import pyarrow.parquet as pq
    for i, r in enumerate(pq.read_table(OLD / "datasets/oh/data/train.success.oss-00000-of-00001.parquet").to_pylist()[:n]):
        b.chat(f"oh{i}", "agentic", "openhands", "openhands", tool_messages([dict(m) for m in r["messages"]]))


def src_terminal(b, files=("term_mixed", "term_sysadmin"), n=500):
    rnd = random.Random(11)
    for f in files:
        for i, r in jl(OLD / f"raw/{f}.jsonl", n):
            conv = r["conversations"]
            idx = [k for k, m in enumerate(conv) if m["role"] == "assistant"]
            if not idx:
                continue
            for t in sorted({idx[-1]} | ({rnd.choice(idx[:-1])} if len(idx) > 2 else set())):
                msgs = []
                for m in conv[: t + 1]:
                    if m["role"] == "assistant":
                        reason, ans = split_think(m["content"])
                        msgs.append({"role": "assistant", "reasoning_content": reason, "content": ans})
                    else:
                        msgs.append({"role": "user", "content": m["content"]})
                b.chat(f"{i}:{t}", "terminal", f, f, msgs, cap=6100)  # run_id repeats across trajectories


def src_trove(b, n=500):
    for i, r in jl(OLD / "raw/agent_trove.jsonl", n):
        msgs = [{"role": m["role"] if m["role"] in ("user", "assistant", "system") else "user", "content": m["content"]}
                for m in r["conversations"]]
        b.chat(str(i), "terminal", "trove", "trove", msgs, cap=6100)


def src_code(b, per_lang=90):
    rnd = random.Random(5)
    for lang in ("c", "cpp", "go", "java", "javascript", "python", "rust", "shell", "sql", "swift", "typescript"):
        rows = [r for _, r in jl(OLD / f"raw/code_{lang}.jsonl")]
        rnd.shuffle(rows)
        k = 0
        for r in rows:
            code = r.get("code") or r.get("content") or ""
            if not 300 <= len(code) <= 14000:
                continue
            path = r.get("path", "file")
            b.chat(f"{lang}:{r.get('repo_name')}:{path}", "coding", f"code_{lang}", "code", [
                {"role": "user", "content": f"Write the {lang} source file `{path}` for the `{r.get('repo_name', 'project')}` repository."},
                {"role": "assistant", "content": f"```{lang}\n{code}\n```"}])
            k += 1
            if k >= per_lang:
                break


def src_math(b, n=600):
    for i, r in jl(OLD / "raw/math_omr.jsonl", n):
        reason, ans = split_think(r.get("generated_solution", ""))
        if reason and ans:
            b.chat(f"omr{i}", "reasoning", "math_omr", "omr", [{"role": "user", "content": r["problem"]},
                   {"role": "assistant", "reasoning_content": reason, "content": ans}])
    for name in ("math_numina", "math_comp"):
        for i, r in jl(OLD / f"raw/{name}.jsonl", n):
            b.chat(f"{name}{i}", "reasoning", name, name, [{"role": "user", "content": r["problem"]},
                   {"role": "assistant", "content": r["solution"]}])


def src_openthoughts(b, n=500):
    import pyarrow.parquet as pq
    for i, r in enumerate(pq.read_table(OLD / "datasets/ot/data/train-00005-of-00006.parquet").to_pylist()[:n]):
        conv = r["conversations"]
        if len(conv) < 2:
            continue
        txt = ((conv[1].get("value") or conv[1].get("content") or "").replace("<|begin_of_thought|>", "<think>")
               .replace("<|end_of_thought|>", "</think>").replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", ""))
        reason, ans = split_think(txt)
        if reason and ans:
            b.chat(f"ot{i}", "reasoning", "openthoughts", "ot", [{"role": "user", "content": conv[0].get("value") or conv[0].get("content")},
                   {"role": "assistant", "reasoning_content": reason, "content": ans}])


def src_science(b, n=900):
    for i, r in jl(OLD / "raw/sci_instruct.jsonl", n):
        b.chat(f"sci{i}", "science", r.get("subject", "sci"), "sci", [
            {"role": "user", "content": f"Summarize this {r.get('subject', 'science')} text.\n\n{r['content']}"},
            {"role": "assistant", "content": r["summary"]}])
    for i, r in jl(OLD / "raw/ml_papers.jsonl", n):
        b.chat(f"mlp{i}", "science", "ml_papers", "mlp", [
            {"role": "user", "content": f"Write the abstract of a paper titled \"{r['title']}\"."},
            {"role": "assistant", "content": r["abstract"]}])
    for i, r in jl(OLD / "raw/bio_r2med.jsonl", n):
        b.raw(f"bio{i}", "science", "bio_r2med", "bio", r["text"])


def src_creative(b, n=700):
    for i, r in jl(OLD / "raw/creative_hq.jsonl", n):
        msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + [
            {"role": "user", "content": (r["instruction"] + ("\n\n" + r["input"] if r.get("input") else ""))},
            {"role": "assistant", "content": r["output"]}]
        b.chat(f"chq{i}", "story", "creative_hq", "chq", msgs)
    for i, r in jl(OLD / "raw/creative_wp.jsonl", n):
        b.chat(f"cwp{i}", "story", "writing_prompts", "cwp", [{"role": "user", "content": r["prompt"]},
               {"role": "assistant", "content": r["body"]}])


def src_long(b, n=160):
    for i, r in jl(OLD / "raw/long_align.jsonl", n):
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"] if m["role"] in ("user", "assistant")]
        b.chat(r.get("id", str(i)), "long", "long_align", "long", msgs, cap=16300)


def src_multilingual(b, per_lang=60, wiki_per_lang=40):
    import pyarrow.parquet as pq
    t = pq.read_table(next(iter(glob.glob(str(NEW / "aya/data/train-*.parquet")))),
                      columns=["inputs", "targets", "language"]).to_pylist()
    rnd = random.Random(13)
    rnd.shuffle(t)
    per = collections.Counter()
    for i, r in enumerate(t):
        lang = r["language"]
        if per[lang] >= per_lang or len(r["targets"] or "") < 40:
            continue
        per[lang] += 1
        b.chat(f"aya{i}", "multilingual", f"aya_{lang}", "aya", [{"role": "user", "content": r["inputs"]},
               {"role": "assistant", "content": r["targets"]}])
    for f in sorted(glob.glob(str(NEW / "wikipedia/20231101.*/train-00000-of-*.parquet"))):
        lang = Path(f).parent.name.split(".")[1]
        rows = pq.read_table(f, columns=["id", "text"]).slice(0, 4000).to_pylist()
        rnd.shuffle(rows)
        for r in [r for r in rows if len(r["text"]) > 1500][:wiki_per_lang]:
            b.raw(f"wiki{lang}{r['id']}", "multilingual", f"wiki_{lang}", "wiki", r["text"])


def src_encyclopedic(b, n=600):
    """WikiText-103 train articles (the WikiText-2 test passages used by the Sushi-style gate are not in train)."""
    import pyarrow.parquet as pq
    lines = pq.read_table(NEW / "wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet").column("text").to_pylist()
    art, arts = [], []
    for ln in lines:
        if re.match(r"^ = [^=].* = $", ln) and art:
            arts.append("".join(art)); art = []
        art.append(ln)
    rnd = random.Random(17)
    rnd.shuffle(arts)
    for k, a in enumerate([a for a in arts if len(a) > 3000][:n]):
        b.raw(f"wt{h64(a[:200]) % 10**12}", "encyclopedic", "wikitext103", "wt103", a.strip())


SOURCES = (src_m3_claude_code, src_m3_distill, src_nemotron, src_toucan, src_hermes, src_openhands, src_terminal,
           src_trove, src_code, src_math, src_openthoughts, src_science, src_creative, src_long, src_multilingual,
           src_encyclopedic)
# calib token shares (Eric's domains first; broad coverage per the DSV4.1 Sushi comparison)
TARGET = {"agentic": 0.20, "coding": 0.17, "terminal": 0.12, "reasoning": 0.12, "long": 0.07, "multilingual": 0.09,
          "encyclopedic": 0.06, "story": 0.06, "science": 0.06, "general": 0.05}
PRIORITY = ("m3cc", "m3d")  # MiniMax's own traces first in their domains


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-tok", type=int, default=2_000_000)
    a = ap.parse_args()
    b = Builder()
    for fn in SOURCES:
        n0 = len(b.rows)
        fn(b)
        print(f"{fn.__name__:20s} +{len(b.rows) - n0} rows", flush=True)
    rows, seen = [], set()
    for r in b.rows:
        if any(t in (r["source"] + r["sub"]).lower() for t in EXCLUDE):
            continue
        if r["id"] in seen:  # the same source item twice (e.g. one prompt with several completions): keep the first
            b.fail[f"{r['source']}: duplicate item"] += 1
            continue
        seen.add(r["id"])
        rows.append(r)
    by_dom = collections.defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    keep = []
    for d, rs in by_dom.items():
        budget = TARGET.get(d, 0.03) * a.calib_tok
        rs.sort(key=lambda r: (r["source"] not in PRIORITY, h64(r["id"])))
        sources = {r["source"] for r in rs if r["set"] == "calib"}
        # MiniMax's own traces go first but take at most half the domain; with several sources none takes > 45%
        src_cap = {s: (0.5 if s in PRIORITY else 0.45) * budget if len(sources) > 1 else budget for s in sources}
        got, per_src = 0, collections.Counter()
        for r in rs:
            if r["set"] != "calib" or got >= budget or per_src[r["source"]] + r["n_tok"] > src_cap[r["source"]]:
                continue
            keep.append(r); got += r["n_tok"]; per_src[r["source"]] += r["n_tok"]
        cap_tok = {"long": 16300, "agentic": 6100, "terminal": 6100}.get(d, 4096)
        ref = sorted([r for r in rs if r["set"] == "ref" and r["n_tok"] <= cap_tok], key=lambda r: h64("cap|" + r["id"]))
        rt, rn = 0, 0
        for r in ref:
            if rn >= 40 or rt >= 40_000:
                break
            keep.append(r); rt += r["n_tok"]; rn += 1
    ids_seen = collections.Counter(r["id"] for r in keep)
    assert max(ids_seen.values()) == 1, "duplicate row ids"
    calib_keys = {r["key"] for r in keep if r["set"] == "calib"}
    overlap = sum(1 for r in keep if r["set"] == "ref" and r["key"] in calib_keys)
    with open(a.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = collections.defaultdict(collections.Counter)
    for r in keep:
        c = rep[(r["set"], r["domain"])]
        c["rows"] += 1; c["tok"] += r["n_tok"]; c["think_turns"] += r["n_think"]; c["skip_turns"] += r["n_skip"]
        c[f"effort/{r['effort']}"] += 1; c[f"kind/{r['kind']}"] += 1
    by = {f"{s}/{d}": dict(c) for (s, d), c in sorted(rep.items())}
    tot = {s: sum(r["n_tok"] for r in keep if r["set"] == s) for s in ("calib", "ref")}
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(
        {"totals": tot, "ref_key_overlap": overlap, "by": by, "fail": dict(b.fail)}, indent=1))
    print(json.dumps({"totals": tot, "ref_key_overlap": overlap}), flush=True)
    for k, v in by.items():
        print(f"{k:24s} rows {v['rows']:5d} tok {v['tok']:8d} think {v['think_turns']:5d} skip {v['skip_turns']:5d}")
    print("failures:", dict(b.fail))


if __name__ == "__main__":
    main()
