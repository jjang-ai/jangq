"""Build the DSV4.1-1017 JANGHT calibration + held-out corpus (INTERNAL, 2026-10-24, local-mac, CPU only).

Every row is rendered through the release encoding/encoding.py and tokenized with the release tokenizer.
Thinking rows use effort high or max (stable hash per source item); sources without reasoning text are rendered in chat
mode. Held-out = ~10% of source items (stable hash), disjoint from calibration by item key.
Output schema per row: id, domain, sub, source, set, mode, effort, ids, n_tok, stats_from, images[{path,index}].

  ./work build_corpus.py --out ~/dsv41/corpus/corpus_v41_janght.jsonl
"""
from __future__ import annotations

import pathlib
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MAXTOK = 8192
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
EXCLUDE_TOKENS = ("sec", "cyber", "vuln", "exploit", "attack", "pentest")   # security-labeled sources stay out


def reasoning_split(text):
    m = THINK_RE.search(text or "")
    if not m:
        return "", (text or "").strip()
    return m.group(1).strip(), (text[: m.start()] + text[m.end():]).strip()


class Builder:
    def __init__(self):
        self.enc = C.load_encoder()
        self.tok = C.load_tokenizer()
        self.rows = []
        self.fail = collections.Counter()

    def add(self, key, domain, sub, source, messages, mode, effort=None, images=None, partial_tail=None):
        """Render + tokenize one conversation. partial_tail: raw text appended after the generation prefix (a reasoning
        trace cut off before its answer; no </think>, no EOS)."""
        try:
            if C.has_special(messages) or (partial_tail and C.has_special(partial_tail)):
                self.fail[f"{source}: special"] += 1
                return
            if mode == "thinking":
                eff = effort or C.effort_for(key)
                text = self.enc.encode_messages(messages, thinking_mode="thinking", reasoning_effort=eff)
            else:
                eff = None
                text = self.enc.encode_messages(messages, thinking_mode="chat")
            if partial_tail:
                text = text + partial_tail
            ids = self.tok.encode(text, add_special_tokens=False).ids
        except Exception as e:  # noqa: BLE001
            self.fail[f"{source}: {type(e).__name__}"] += 1
            return
        cap = {"terminal": 4096, "agentic": 6144}.get(domain, MAXTOK)
        if len(ids) > cap:
            ids = ids[:cap]
        n_img = ids.count(C.IMAGE_ID) if hasattr(C, "IMAGE_ID") else ids.count(129264)
        if (images or []) and n_img != len(images):
            self.fail[f"{source}: image count"] += 1
            return
        if not images and n_img:
            self.fail[f"{source}: stray image token"] += 1
            return
        self.rows.append({"id": f"{source}:{key}", "key": key, "domain": domain, "sub": sub, "source": source,
                          "set": "ref" if C.is_ref(f"{source}:{key}") else "calib", "mode": mode, "effort": eff,
                          "ids": ids, "n_tok": len(ids), "stats_from": 0,
                          "images": [{"path": p, "index": k} for k, p in enumerate(images or [])]})


# ----------------------------------------------------------------------------------------------- sources
def src_native(b: Builder):
    """V4.1-generated technical traces (Studio, 2026-10-24). Truncated single-turn traces keep their partial reasoning."""
    for line in open(C.SRC / "native/traced_technical.jsonl"):
        r = json.loads(line)
        msgs = r["messages"]
        turns = r.get("gen", {}).get("turns", [])
        dom = {"reason_long": "reasoning", "reason_53flash": "reasoning", "ml_inference": "coding", "v3_coding": "coding",
               "v3_agentic": "agentic", "v3_systems": "coding", "v3_longctx": "reasoning", "toolcall_53flash": "agentic"}.get(r["domain"], "general")
        key = f"t{r['_ord']}"
        if r["kind"] == "single" and turns and not turns[-1]["eos"]:
            last = msgs[-1]
            if last["role"] != "assistant":
                continue
            b.add(key, dom, r["domain"] + "_partial", "native", msgs[:-1], "thinking", r["effort"],
                  partial_tail=(last.get("reasoning_content") or ""))
        else:
            mm = [dict(m) for m in msgs]
            for m in mm:
                if m["role"] == "assistant" and r["kind"] == "agentic":
                    m.setdefault("reasoning_content", "")
            b.add(key, dom, r["domain"], "native", mm, "thinking", r["effort"])


def src_traces6s(b: Builder):
    """Qwen3.8 traces with reasoning (math / office / networking / science / coding / agentic families)."""
    fam_dom = {"math": "reasoning", "science": "reasoning", "office": "office", "networking": "reasoning",
               "coding": "coding", "agentic": "agentic"}
    for line in open(C.SRC / "q38v5/traces_6s.checked.jsonl"):
        r = json.loads(line)
        if r["family"] not in fam_dom or r.get("finish") != "stop" or r.get("tools"):
            continue
        eff = "max" if r.get("effort") == "xhigh" else "high"
        msgs = [{"role": "user", "content": r["prompt"]},
                {"role": "assistant", "reasoning_content": r.get("reasoning") or "", "content": r.get("answer") or ""}]
        b.add(f"{r['pid']}:{r['effort']}", fam_dom[r["family"]], r["family"], "traces6s", msgs, "thinking", eff)


def src_vision(b: Builder):
    """Image Q&A: answered rows (reasoning + answer) and prompt-only rows (image + question, generation prefix)."""
    man = [json.loads(l) for l in open(C.SRC / "q38v5/manifest_rel.jsonl")]
    by_base = {Path(m["path"]).name: m for m in man}
    done = set()
    for line in open(C.SRC / "q38v5/media_answers_6s.jsonl"):
        r = json.loads(line)
        base = Path(r["path"]).name
        m = by_base.get(base)
        p = C.MEDIA / r["kind"] / base
        if m is None or not p.exists() or r.get("finish") != "stop":
            continue
        eff = None                                           # stable-hash high/max split
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(p)}}, {"type": "text", "text": m["prompt"]}]},
                {"role": "assistant", "reasoning_content": r.get("reasoning") or "", "content": r.get("answer") or ""}]
        b.add(base + ":" + r.get("effort", ""), "vision", r["kind"], "vision", msgs, "thinking", eff, images=[str(p)])
        done.add(base)
    rnd = random.Random(7)
    rest = [m for m in man if Path(m["path"]).name not in done and m["kind"] != "screen_video"]
    rnd.shuffle(rest)
    for m in rest[:160]:
        p = C.MEDIA / m["kind"] / Path(m["path"]).name
        if not p.exists():
            continue
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(p)}}, {"type": "text", "text": m["prompt"]}]}]
        b.add(Path(p).name, "vision", m["kind"] + "_prompt", "vision_p", msgs, "thinking", images=[str(p)])


def src_math_omr(b: Builder, n=900):
    for i, line in enumerate(open(C.SRC / "raw/math_omr.jsonl")):
        if i >= n:
            break
        r = json.loads(line)
        reason, ans = reasoning_split(r.get("generated_solution", ""))
        if not reason or not ans:
            continue
        b.add(f"omr{i}", "reasoning", "math_omr", "omr", [{"role": "user", "content": r["problem"]},
              {"role": "assistant", "reasoning_content": reason, "content": ans}], "thinking")


def src_openthoughts(b: Builder, n=700):
    import pyarrow.parquet as pq
    t = pq.read_table(C.SRC / "datasets/ot/data/train-00005-of-00006.parquet").to_pylist()
    for i, r in enumerate(t[:n]):
        conv = r["conversations"]
        if len(conv) < 2:
            continue
        user = conv[0].get("value") or conv[0].get("content")
        reason, ans = reasoning_split((conv[1].get("value") or conv[1].get("content") or "")
                                      .replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                                      .replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", ""))
        if not reason or not ans:
            continue
        b.add(f"ot{i}", "reasoning", "openthoughts", "ot", [{"role": "user", "content": user},
              {"role": "assistant", "reasoning_content": reason, "content": ans}], "thinking")


def _norm_tool_conv(msgs, tools):
    """Structured OpenAI-style messages -> V4.1 messages (call ids linked, tools on the system message)."""
    out, pending, n = [], [], 0
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            a = {"role": "assistant", "content": (m.get("content") or "").strip()}
            reason = m.get("reasoning_content") or ""
            r2, c2 = reasoning_split(a["content"])
            if r2:
                reason, a["content"] = (reason + "\n\n" + r2).strip(), c2
            a["reasoning_content"] = reason
            calls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                calls.append({"id": f"call_{n}", "type": "function",
                              "function": {"name": fn["name"], "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
                n += 1
            if calls:
                a["tool_calls"] = calls
            pending = [c["id"] for c in calls]
            out.append(a)
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": pending.pop(0) if pending else f"call_x{len(out)}", "content": m.get("content") or ""})
        elif role in ("user", "system"):
            c = m.get("content")
            out.append({"role": role, "content": c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)})
    if tools:
        if not out or out[0]["role"] != "system":
            out.insert(0, {"role": "system", "content": ""})
        out[0]["tools"] = tools
    return out


def src_nemotron(b: Builder, n=1400):
    for i, line in enumerate(open(C.SRC / "raw/agent_nemotron.jsonl")):
        if i >= n:
            break
        r = json.loads(line)
        msgs = _norm_tool_conv(r["messages"], r.get("tools"))
        if not any(m.get("tool_calls") for m in msgs):
            continue
        b.add(r["uuid"], "agentic", "nemotron", "nemotron", msgs, "thinking")


def src_hermes(b: Builder, n=600):
    rows = json.loads(pathlib.Path(C.SRC / "datasets/hermes/func-calling.json").read_text())
    role_map = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
    call_rx = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
    for i, r in enumerate(rows[:n]):
        try:
            tools = json.loads(r["tools"]) if isinstance(r.get("tools"), str) else r.get("tools")
        except Exception:  # noqa: BLE001
            continue
        msgs = []
        for c in r["conversations"]:
            role = role_map.get(c.get("from"))
            text = c.get("value") or ""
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
            elif role == "system":
                continue                                     # hermes system prompt embeds the tool list; tools go native
            elif role:
                msgs.append({"role": role, "content": text})
        msgs = _norm_tool_conv(msgs, tools if isinstance(tools, list) else None)
        if any(m.get("tool_calls") for m in msgs):
            b.add(r.get("id", f"h{i}"), "agentic", "hermes", "hermes", msgs, "chat")


def src_toucan(b: Builder, n=900):
    for i, line in enumerate(open(C.SRC / "raw/agent_toucan.jsonl")):
        if i >= n:
            break
        r = json.loads(line)
        try:
            tools = json.loads(r["tools"]); msgs = json.loads(r["messages"])
        except Exception:  # noqa: BLE001
            continue
        msgs = _norm_tool_conv(msgs, [t if "type" in t else {"type": "function", "function": t} for t in tools])
        mode = "thinking" if any(m.get("reasoning_content") for m in msgs if m["role"] == "assistant") else "chat"
        b.add(r["uuid"], "agentic", "toucan", "toucan", msgs, mode)


def src_terminal(b: Builder, files=("term_mixed", "term_sysadmin"), n=500):
    """Terminal-agent trajectories with <think> reasoning (user/assistant turns): one row per trajectory through a
    sampled assistant turn (its reasoning kept; earlier turns render without reasoning, the native multi-turn format)."""
    rnd = random.Random(11)
    for f in files:
        for i, line in enumerate(open(C.SRC / f"raw/{f}.jsonl")):
            if i >= n:
                break
            r = json.loads(line)
            conv = r["conversations"]
            idx = [k for k, m in enumerate(conv) if m["role"] == "assistant"]
            if not idx:
                continue
            picks = {idx[-1]} | ({rnd.choice(idx[:-1])} if len(idx) > 2 else set())
            for t in sorted(picks):
                msgs = []
                for m in conv[: t + 1]:
                    if m["role"] == "assistant":
                        reason, ans = reasoning_split(m["content"])
                        msgs.append({"role": "assistant", "reasoning_content": reason, "content": ans})
                    else:
                        msgs.append({"role": "user", "content": m["content"]})
                b.add(f"{r.get('run_id', i)}:{t}", "terminal", f, f, msgs, "thinking")


def src_trove(b: Builder, n=500):
    for i, line in enumerate(open(C.SRC / "raw/agent_trove.jsonl")):
        if i >= n:
            break
        r = json.loads(line)
        msgs = [{"role": m["role"] if m["role"] in ("user", "assistant", "system") else "user", "content": m["content"]}
                for m in r["conversations"]]
        b.add(r.get("run_id", str(i)), "terminal", "trove", "trove", msgs, "chat")


def src_code(b: Builder, per_lang=90):
    """Source files as generated code: the user asks for the file, the assistant writes it (chat mode)."""
    rnd = random.Random(5)
    for lang in ("c", "cpp", "go", "java", "javascript", "python", "rust", "shell", "sql", "swift", "typescript"):
        rows = [json.loads(l) for l in open(C.SRC / f"raw/code_{lang}.jsonl")]
        rnd.shuffle(rows)
        k = 0
        for r in rows:
            code = r.get("code") or r.get("content") or ""
            if not (300 <= len(code) <= 14000):
                continue
            path = r.get("path", "file")
            msgs = [{"role": "user", "content": f"Write the {lang} source file `{path}` for the `{r.get('repo_name', 'project')}` repository."},
                    {"role": "assistant", "content": f"```{lang}\n{code}\n```"}]
            b.add(f"{lang}:{r.get('repo_name')}:{path}", "coding", f"code_{lang}", "code", msgs, "chat")
            k += 1
            if k >= per_lang:
                break


def src_openhands(b: Builder):
    import pyarrow.parquet as pq
    for i, r in enumerate(pq.read_table(C.SRC / "datasets/oh/data/train.success.oss-00000-of-00001.parquet").to_pylist()):
        msgs = _norm_tool_conv([dict(m) for m in r["messages"]], None)
        b.add(f"oh{i}", "agentic", "openhands", "openhands", msgs, "chat")


def src_long(b: Builder, n=120):
    for i, line in enumerate(open(C.SRC / "raw/long_align.jsonl")):
        if i >= n:
            break
        r = json.loads(line)
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"] if m["role"] in ("user", "assistant")]
        b.add(r.get("id", str(i)), "general", "long_align", "long", msgs, "chat")


# ----------------------------------------------------------------------------------------------- selection
TARGET = {"coding": 0.27, "agentic": 0.27, "terminal": 0.16, "reasoning": 0.20, "office": 0.03, "vision": 0.05, "general": 0.02}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--calib-tok", type=int, default=1_500_000)
    a = ap.parse_args()
    b = Builder()
    for fn in (src_native, src_traces6s, src_vision, src_math_omr, src_openthoughts, src_nemotron, src_hermes, src_toucan,
               src_terminal, src_trove, src_code, src_openhands, src_long):
        n0 = len(b.rows); fn(b)
        print(f"{fn.__name__:18s} +{len(b.rows) - n0} rows", flush=True)
    rows = [r for r in b.rows if not any(t in (r["source"] + r["sub"]).lower() for t in EXCLUDE_TOKENS)]
    # per-domain calib budget: native first, then thinking rows, then chat rows; no source above 45% of its domain
    by_dom = collections.defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    keep = []
    for d, rs in by_dom.items():
        budget = TARGET.get(d, 0.02) * a.calib_tok
        rs.sort(key=lambda r: (r["source"] != "native", r["mode"] != "thinking", C.h64(r["id"])))
        got, per_src = 0, collections.Counter()
        for r in rs:
            if r["set"] != "calib":
                continue
            if r["source"] != "native" and (got >= budget or per_src[r["source"]] + r["n_tok"] > 0.45 * budget):
                continue
            keep.append(r); got += r["n_tok"]; per_src[r["source"]] += r["n_tok"]
        # held-out: rows <= 6000 tokens, thinking first, <= 40 rows and ~30k tokens per domain
        ref = sorted([r for r in rs if r["set"] == "ref" and r["n_tok"] <= 3000],
                     key=lambda r: (r["mode"] != "thinking", C.h64("cap|" + r["id"])))
        rt, rn = 0, 0
        for r in ref:
            if rn >= 40 or rt >= 36_000:
                break
            keep.append(r); rt += r["n_tok"]; rn += 1
    with open(a.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = collections.defaultdict(lambda: collections.Counter())
    for r in keep:
        rep[(r["set"], r["domain"])]["rows"] += 1; rep[(r["set"], r["domain"])]["tok"] += r["n_tok"]
        rep[(r["set"], r["domain"])][f"{r['mode']}/{r['effort']}"] += r["n_tok"]
    out = {f"{s}/{d}": dict(c) for (s, d), c in sorted(rep.items())}
    tot = {s: sum(r["n_tok"] for r in keep if r["set"] == s) for s in ("calib", "ref")}
    Path(a.out).with_suffix(".report.json").write_text(json.dumps({"totals": tot, "by": out, "fail": dict(b.fail)}, indent=1))
    print(json.dumps({"totals": tot}), flush=True)
    for k, v in out.items():
        print(f"{k:22s} rows {v['rows']:5d} tok {v['tok']:8d}  " + " ".join(f"{x}:{y}" for x, y in v.items() if "/" in x))
    print("failures:", dict(b.fail))


if __name__ == "__main__":
    main()
