"""Inkling-2-Small calibration + held-out corpus, v1 (INTERNAL, 2026-11-20, Studio, CPU only).

Eric (2026-11-20): calibrate for reasoning, coding and agentic. Those three lead the mix; coverage domains stay in
because light domains lose 2-3x more KL (N0.5 playbook section 4; DSV4.1 vs Sushi comparison).

Every chat row goes through the SOURCE chat template unchanged (render_ink2.py). Inkling-2 has no generation prompt:
each assistant turn opens with <|message_model|> + think / text / call, and that first token is recorded per turn
(`openings`) so stage 3 can compare the source model's own P(think) / P(call) at those positions with the borrowed
trace's shape.

v1 is TEACHER-FORCED ONLY: borrowed traces (other models' reasoning / tool loops) re-rendered in Inkling-2's format.
No Inkling-2 native traces exist yet: the source does not fit any machine available to this campaign
(00-PLAN.md, open question 1).

Effort (the template always renders one; default 0.9) follows the row's shape, because a borrowed no-reasoning
answer under effort 0.9 is off the model's native distribution:
  - rows whose assistant turns carry reasoning: default (0.9) / medium / high / xhigh / max;
  - rows with no reasoning anywhere: none / minimal / low, plus a little default;
  - mixed rows (agent loops: think turns between skip turns): default / medium / high.
ASSUMPTION to check in stage 3 against the source's P(<|content_thinking|>) at every opening.

Held-out = 1 in 10 source items (stable hash), disjoint from calibration by item key.
Osaurus suites under ripple-calib-seed/osaurus_suites are eval-only ("never_train") and are NOT read here.
Security sources are off unless --with-cyber (open question 3).
Truncation caps 8100 / 6100 / 2040 / 16300: not multiples of 256 / 1024, so lengths don't divide the sliding
window, rel_extent or cache steps.

v2: --prompts-out writes, for every kept chat row, the conversation up to its last non-assistant turn under a
native effort spread over every level (EFF_NATIVE), for Inkling-2-Mini to generate its own traces.

Row schema: id, key, domain, sub, source, set (calib | ref), kind (chat | raw), effort, ids, n_tok, openings
[[pos, kind]...], n_think, n_text, n_call.

  python -I build_corpus_ink2.py --tok TOKDIR --seed SEEDROOT --out corpus/corpus_ink2_v1.jsonl [--calib-tok 4400000]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_ink2 as R  # noqa: E402

SPECIAL_RX = re.compile(r"<\|[a-z_0-9]+\|>")  # any Inkling special-token spelling inside source text
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
CYBER = ("cyber", "sec", "vuln", "exploit", "attack", "pentest", "net_commands")
BOT = None  # set from the tokenizer: <|begin_of_text|> for raw rows
EFF_REASON = (None, None, None, None, "medium", "medium", "high", "high", "xhigh", "max")
EFF_PLAIN = ("none", "none", "none", "minimal", "minimal", "low", "low", "low", None)
EFF_MIXED = (None, None, None, "medium", "medium", "high")
# native-trace prompts (v2): the model writes its own reasoning, so effort is spread over every level
EFF_NATIVE = (None, None, None, "none", "minimal", "low", "low", "medium", "medium", "high", "xhigh", "max")


def h64(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], 16)


def is_ref(key: str) -> bool:
    return h64("ink2-ref|" + key) % 10 == 0


def has_special(obj) -> bool:
    if isinstance(obj, str):
        return bool(SPECIAL_RX.search(obj))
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
    """OpenAI-style messages -> the template's: reasoning split out, call args as objects, tool turns only after a
    call."""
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


def effort_for(key, messages):
    a = [m for m in messages if m["role"] == "assistant"]
    n_r = sum(1 for m in a if m.get("reasoning_content"))
    table = EFF_REASON if n_r == len(a) else EFF_PLAIN if n_r == 0 else EFF_MIXED
    return table[h64("ink2-effort|" + key) % len(table)]


class Builder:
    def __init__(self, tok_dir):
        global BOT
        self.tok = R.load(tok_dir)
        BOT = self.tok.convert_tokens_to_ids("<|begin_of_text|>")
        self.rows, self.fail = [], collections.Counter()
        self.prompts = {}  # row id -> native-trace prompt (conversation up to its LAST assistant turn)

    def _row(self, key, domain, sub, source, kind, effort, ids, group=None, force_set=None):
        op = R.turn_openings(self.tok, ids) if kind == "chat" else []
        kinds = [k for _, k in op]
        grp = f"{source}:{group if group is not None else key}"
        st = force_set if force_set in ("calib", "ref") else ("ref" if is_ref(grp) else "calib")
        self.rows.append({"id": f"{source}:{key}", "key": grp, "domain": domain, "sub": sub, "source": source,
                          "set": st, "kind": kind, "effort": effort,
                          "ids": ids, "n_tok": len(ids), "openings": [list(x) for x in op],
                          "n_think": kinds.count("think"), "n_text": kinds.count("text"), "n_call": kinds.count("call")})

    def chat(self, key, domain, sub, source, messages, tools=None, cap=8100, group=None, force_set=None, effort=None):
        if messages is None or not any(m["role"] == "assistant" for m in messages):
            self.fail[f"{source}: no assistant turn"] += 1
            return
        if has_special(messages) or has_special(tools):
            self.fail[f"{source}: special"] += 1
            return
        eff = effort if effort is not None else effort_for(f"{source}:{key}", messages)
        try:
            ids = R.ids_of(self.tok, R.render(self.tok, messages, tools=tools, effort=eff))
        except Exception as e:  # noqa: BLE001
            self.fail[f"{source}: {type(e).__name__}"] += 1
            return
        self._row(key, domain, sub, source, "chat", eff, ids[:cap], group=group, force_set=force_set)
        last = max(i for i, m in enumerate(messages) if m["role"] != "assistant") if any(
            m["role"] != "assistant" for m in messages) else -1
        if last >= 0:
            neff = EFF_NATIVE[h64("ink2-native-effort|" + f"{source}:{key}") % len(EFF_NATIVE)]
            try:
                pids = R.ids_of(self.tok, R.render(self.tok, messages[: last + 1], tools=tools, effort=neff))
            except Exception as e:  # noqa: BLE001
                self.fail[f"{source}: prompt {type(e).__name__}"] += 1
                return
            if len(pids) <= 12000:
                self.prompts[f"{source}:{key}"] = {"effort": neff, "ids": pids, "n_tok": len(pids)}
            else:
                self.fail[f"{source}: prompt > 12000"] += 1

    def raw(self, key, domain, sub, source, text, cap=2040):
        if not text or has_special(text):
            self.fail[f"{source}: special/empty"] += 1
            return
        self._row(key, domain, sub, source, "raw", None, [BOT] + R.ids_of(self.tok, text)[: cap - 1])


def jl(path, n=None):
    with open(path) as f:
        for i, line in enumerate(f):
            if n is not None and i >= n:
                return
            yield i, json.loads(line)


# ------------------------------------------------------------------------------------------------ sources
# OLD = <seed>/src_dsv41 (shared with DSV4.1 / M3.1 / Ripple), NEW = <seed>/src_mm31
def src_claude_code(b, NEW, OLD):
    """MiniMax-M3 coding agent sessions (31): agent loops with think / skip turns. Schemas from argument names."""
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
            b.fail["claude_code: tool order"] += 1
            continue
        starts = [i for i, m in enumerate(conv) if m["role"] == "user"] + [len(conv)]
        for k in range(len(starts) - 1):
            b.chat(f"{Path(f).stem}:{k}", "agentic", "claude_code", "cc", conv[starts[k]:starts[k + 1]], tools)


def src_distill(b, NEW, OLD, n=6000):
    """Verified API distill rows (math / code / MC / ifeval) with reasoning."""
    files = glob.glob(str(NEW / "m3_distill/*.jsonl"))
    if not files:
        return
    for i, r in jl(files[0], n * 4):
        if not r.get("verified") or h64(f"m3d|{i}") % 4:
            continue
        dom = "coding" if r["task"] == "code" else "reasoning"
        b.chat(f"{r['prompt_id']}", dom, f"distill_{r['task']}", "distill", [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "reasoning_content": r.get("reasoning") or "", "content": r.get("output") or ""}])


def src_nemotron(b, NEW, OLD, n=4000):
    for i, r in jl(OLD / "raw/agent_nemotron.jsonl", n):
        conv = tool_messages(r["messages"], r.get("tools"))
        if conv and any(m.get("tool_calls") for m in conv):
            b.chat(r["uuid"], "agentic", "nemotron", "nemotron", conv, r.get("tools"))


def src_toucan(b, NEW, OLD, n=6000):
    for i, r in jl(OLD / "raw/agent_toucan.jsonl", n):
        try:
            tools = json.loads(r["tools"]); msgs = json.loads(r["messages"])
        except Exception:  # noqa: BLE001
            continue
        tools = [t if "type" in t else {"type": "function", "function": t} for t in tools]
        b.chat(r["uuid"], "agentic", "toucan", "toucan", tool_messages(msgs, tools), tools)


def src_hermes(b, NEW, OLD, n=1500):
    p = OLD / "datasets/hermes/func-calling.json"
    if not p.exists():
        return
    rows = json.loads(pathlib.Path(p).read_text())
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


def src_openhands(b, NEW, OLD, n=800):
    f = OLD / "datasets/oh/data/train.success.oss-00000-of-00001.parquet"
    if not f.exists():
        return
    import pyarrow.parquet as pq
    for i, r in enumerate(pq.read_table(f).to_pylist()[:n]):
        b.chat(f"oh{i}", "agentic", "openhands", "openhands", tool_messages([dict(m) for m in r["messages"]]), cap=8100)


def src_swe(b, NEW, OLD, n=1500):
    """SWE-agent trajectories (nebius): text-protocol agent (commands in the answer text, observations as user
    turns), one row per trajectory, truncated at the cap."""
    for i, r in jl(OLD / "raw/agent_swe.jsonl", n):
        traj = r.get("trajectory")
        if not isinstance(traj, list):
            continue
        msgs = []
        for m in traj:
            role = {"system": "system", "user": "user", "ai": "assistant"}.get(m.get("role"))
            text = m.get("system_prompt") if role == "system" else m.get("text")
            if role and isinstance(text, str) and text and text != "None":
                msgs.append({"role": role, "content": text})
        iid = str(r.get("instance_id", i))  # one issue has several trajectories: key per row, split per issue
        b.chat(f"{iid}:{i}", "coding", "swe_agent", "swe", msgs, cap=8100, group=iid)


def src_terminal(b, NEW, OLD, files=("term_mixed", "term_sysadmin"), n=1500):
    rnd = random.Random(11)
    for f in files:
        p = OLD / f"raw/{f}.jsonl"
        if not p.exists():
            continue
        for i, r in jl(p, n):
            conv = r.get("conversations") or []
            idx = [k for k, m in enumerate(conv) if m.get("role") == "assistant"]
            if not idx:
                continue
            for t in sorted({idx[-1]} | ({rnd.choice(idx[:-1])} if len(idx) > 2 else set())):
                msgs = []
                for m in conv[: t + 1]:
                    if m["role"] == "assistant":
                        reason, ans = split_think(m["content"])
                        msgs.append({"role": "assistant", "reasoning_content": reason, "content": ans})
                    else:
                        msgs.append({"role": "user" if m["role"] != "system" else "system", "content": m["content"]})
                b.chat(f"{i}:{t}", "terminal", f, f, msgs, cap=6100)


def src_trove(b, NEW, OLD, n=2000):
    for i, r in jl(OLD / "raw/agent_trove.jsonl", n):
        msgs = [{"role": m["role"] if m["role"] in ("user", "assistant", "system") else "user", "content": m["content"]}
                for m in r["conversations"]]
        b.chat(str(i), "terminal", "trove", "trove", msgs, cap=6100)


def src_code(b, NEW, OLD, per_lang=400):
    rnd = random.Random(5)
    for lang in ("c", "cpp", "go", "java", "javascript", "python", "rust", "shell", "sql", "swift", "typescript"):
        p = OLD / f"raw/code_{lang}.jsonl"
        if not p.exists():
            continue
        rows = [r for _, r in jl(p)]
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
    for name in ("ml_code", "ml_code_more", "ml_pytorch"):
        p = OLD / f"raw/{name}.jsonl"
        if p.exists():
            for i, r in jl(p):
                code = r.get("code") or r.get("content") or r.get("text") or ""
                if 300 <= len(code) <= 14000:
                    b.raw(f"{name}{i}", "coding", name, "mlcode", code)


Q_CALL_RX = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
Q_PARAM_RX = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
Q_RESP_RX = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)


def _qwen_param(v):
    try:
        return json.loads(v)
    except Exception:  # noqa: BLE001
        return v


def qwen_to_messages(txt):
    """Qwen3.x rendered conversation (XML tool calls) -> (messages, tools). The Qwen tool preamble (tools list, call
    format, IMPORTANT reminder) is template boilerplate and is dropped; the real system text after it is kept."""
    parts = re.split(r"<\|im_start\|>(system|user|assistant)\n", txt)
    msgs, tools = [], None
    for role, body in zip(parts[1::2], parts[2::2]):
        body = body.split("<|im_end|>")[0]
        if role == "system":
            if "<tools>" in body:
                tl = body[body.index("<tools>") + 7: body.index("</tools>")]
                tools = [json.loads(x) for x in tl.strip().splitlines() if x.strip()]
                rest = body[body.index("</tools>"):]
                body = rest.split("</IMPORTANT>", 1)[1] if "</IMPORTANT>" in rest else ""
            if body.strip():
                msgs.append({"role": "system", "content": body.strip()})
        elif role == "assistant":
            reason, ans = split_think(body)
            calls = [{"type": "function", "function": {"name": name.strip(), "arguments": {
                k.strip(): _qwen_param(v) for k, v in Q_PARAM_RX.findall(inner)}}} for name, inner in Q_CALL_RX.findall(ans)]
            ans = Q_CALL_RX.sub("", ans).strip()
            a = {"role": "assistant", "content": ans}
            if reason:
                a["reasoning_content"] = reason
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
        else:
            resp = Q_RESP_RX.findall(body)
            if resp:
                msgs.extend({"role": "tool", "content": x} for x in resp)
            else:
                msgs.append({"role": "user", "content": body.strip()})
    return msgs, tools


def src_q38_native(b, NEW, OLD, n=None):
    """Qwen3.8 native decision traces on Osaurus agent environments (Osaurus tool menus + system prompts; domains
    terminal / agentic / agent_code / finance / workbook / docs / pdf / reasoning ...). Token ids in the Qwen
    tokenizer -> decoded -> parsed (XML calls, <tool_response> turns) -> re-rendered in Inkling-2's format.
    The source's own calib / ref split is kept, grouped by session id so no shared prefix crosses the split."""
    d = OLD / "q38t"
    if not (d / "tokenizer.json").exists():
        b.fail["q38n: tokenizer missing"] += 1
        return
    from transformers import PreTrainedTokenizerFast
    qt = PreTrainedTokenizerFast(tokenizer_file=str(d / "tokenizer.json"))
    for i, r in jl(d / "native_r1.final.jsonl", n):
        if r.get("finish") != "stop":
            b.fail["q38n: truncated trace"] += 1
            continue
        msgs, tools = qwen_to_messages(qt.decode(r["ids"], skip_special_tokens=False))
        dom = str(r.get("domain", ""))
        dom = ("terminal" if dom == "terminal" else "coding" if dom.startswith("coding") or dom == "agent_code"
               else "reasoning" if dom in ("reasoning", "math_gsm") else "agentic")
        # cap 16300: these are long Osaurus sessions whose LAST turn is the native step; 8100 cut it off.
        # effort = the trace's own generation effort (low / medium / high), same names in Inkling-2's template.
        b.chat(f"{r['sid']}:{r['turn']}", dom, f"q38_{r.get('domain')}", "q38n", msgs, tools, cap=16300,
               group=str(r["sid"]), force_set=r.get("set"),
               effort=r.get("effort") if r.get("effort") in R.EFFORT_NAMES else None)


def src_math(b, NEW, OLD, n=3000):
    for i, r in jl(OLD / "raw/math_omr.jsonl", n):
        reason, ans = split_think(r.get("generated_solution", ""))
        if reason and ans:
            b.chat(f"omr{i}", "reasoning", "math_omr", "omr", [{"role": "user", "content": r["problem"]},
                   {"role": "assistant", "reasoning_content": reason, "content": ans}])
    for name in ("math_numina", "math_comp"):
        for i, r in jl(OLD / f"raw/{name}.jsonl", n):
            b.chat(f"{name}{i}", "reasoning", name, name, [{"role": "user", "content": r["problem"]},
                   {"role": "assistant", "content": r["solution"]}])


def src_openthoughts(b, NEW, OLD, n=1500):
    f = OLD / "datasets/ot/data/train-00005-of-00006.parquet"
    if not f.exists():
        return
    import pyarrow.parquet as pq
    for i, r in enumerate(pq.read_table(f).to_pylist()[:n]):
        conv = r["conversations"]
        if len(conv) < 2:
            continue
        txt = ((conv[1].get("value") or conv[1].get("content") or "").replace("<|begin_of_thought|>", "<think>")
               .replace("<|end_of_thought|>", "</think>").replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", ""))
        reason, ans = split_think(txt)
        if reason and ans:
            dom = "coding" if "```" in ans and ("def " in ans or "#include" in ans) else "reasoning"
            b.chat(f"ot{i}", dom, "openthoughts", "ot", [{"role": "user", "content": conv[0].get("value") or conv[0].get("content")},
                   {"role": "assistant", "reasoning_content": reason, "content": ans}])


def src_science(b, NEW, OLD, n=900):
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


def src_creative(b, NEW, OLD, n=700):
    for i, r in jl(OLD / "raw/creative_hq.jsonl", n):
        msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + [
            {"role": "user", "content": (r["instruction"] + ("\n\n" + r["input"] if r.get("input") else ""))},
            {"role": "assistant", "content": r["output"]}]
        b.chat(f"chq{i}", "story", "creative_hq", "chq", msgs)
    for i, r in jl(OLD / "raw/creative_wp.jsonl", n):
        b.chat(f"cwp{i}", "story", "writing_prompts", "cwp", [{"role": "user", "content": r["prompt"]},
               {"role": "assistant", "content": r["body"]}])


def src_long(b, NEW, OLD, n=600):
    for i, r in jl(OLD / "raw/long_align.jsonl", n):
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"] if m["role"] in ("user", "assistant")]
        b.chat(r.get("id", str(i)), "long", "long_align", "long", msgs, cap=16300)


def src_multilingual(b, NEW, OLD, per_lang=80):
    files = glob.glob(str(NEW / "aya/data/train-*.parquet"))
    if not files:
        return
    import pyarrow.parquet as pq
    t = pq.read_table(files[0], columns=["inputs", "targets", "language"]).to_pylist()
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


def src_encyclopedic(b, NEW, OLD, n=600):
    f = NEW / "wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet"
    if not f.exists():
        return
    import pyarrow.parquet as pq
    lines = pq.read_table(f).column("text").to_pylist()
    art, arts = [], []
    for ln in lines:
        if re.match(r"^ = [^=].* = $", ln) and art:
            arts.append("".join(art)); art = []
        art.append(ln)
    rnd = random.Random(17)
    rnd.shuffle(arts)
    for a in [a for a in arts if len(a) > 3000][:n]:
        b.raw(f"wt{h64(a[:200]) % 10**12}", "encyclopedic", "wikitext103", "wt103", a.strip())


def src_cyber(b, NEW, OLD, n=1500):
    for name in ("cyber_cve", "cyber_cvefixes", "cyber_fenrir", "cyber_trendyol"):
        p = OLD / f"raw/{name}.jsonl"
        if not p.exists():
            continue
        for i, r in jl(p, n):
            msgs = r.get("messages")
            if msgs:
                b.chat(f"{name}{i}", "cyber", name, name, tool_messages(msgs) or None)
            elif r.get("text"):
                b.raw(f"{name}{i}", "cyber", name, name, r["text"])
    for f in ("term_easy_sec",):
        src_terminal(b, NEW, OLD, files=(f,), n=n)


SOURCES = (src_claude_code, src_distill, src_nemotron, src_toucan, src_hermes, src_openhands, src_swe, src_terminal,
           src_trove, src_code, src_q38_native, src_math, src_openthoughts, src_science, src_creative, src_long,
           src_multilingual, src_encyclopedic)
# calib token shares: Eric's three domains lead (reasoning / coding / agentic incl. terminal), coverage kept
TARGET = {"agentic": 0.22, "coding": 0.22, "reasoning": 0.20, "terminal": 0.10, "long": 0.06, "science": 0.05,
          "multilingual": 0.05, "story": 0.05, "encyclopedic": 0.05}
TARGET_CYBER = 0.08  # only with --with-cyber; taken pro rata from the others


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--seed", required=True, help="ripple-calib-seed root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-tok", type=int, default=4_400_000)
    ap.add_argument("--ref-rows-per-domain", type=int, default=48)
    ap.add_argument("--with-cyber", action="store_true")
    ap.add_argument("--prompts-out", help="native-trace prompt set for the kept rows (v2)")
    a = ap.parse_args()
    seed = Path(a.seed)
    OLD, NEW = seed / "src_dsv41", seed / "src_mm31"
    target = dict(TARGET)
    sources = list(SOURCES)
    if a.with_cyber:
        target = {k: v * (1 - TARGET_CYBER) for k, v in target.items()}
        target["cyber"] = TARGET_CYBER
        sources.append(src_cyber)
    b = Builder(a.tok)
    for fn in sources:
        n0 = len(b.rows)
        try:
            fn(b, NEW, OLD)
        except FileNotFoundError as e:
            b.fail[f"{fn.__name__}: missing {e.filename}"] += 1
        print(f"{fn.__name__:20s} +{len(b.rows) - n0} rows", flush=True)
    rows, seen = [], set()
    for r in b.rows:
        if not a.with_cyber and any(t in (r["source"] + r["sub"]).lower() for t in CYBER):
            continue
        if r["id"] in seen:
            b.fail[f"{r['source']}: duplicate item"] += 1
            continue
        seen.add(r["id"])
        rows.append(r)
    by_dom = collections.defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    keep, short = [], {}
    for d, rs in by_dom.items():
        budget = target.get(d, 0.02) * a.calib_tok
        rs.sort(key=lambda r: h64(r["id"]))
        srcs = {r["source"] for r in rs if r["set"] == "calib"}
        src_cap = {s: 0.45 * budget if len(srcs) > 2 else 0.6 * budget if len(srcs) == 2 else budget for s in srcs}
        got, per_src = 0, collections.Counter()
        for r in rs:
            if r["set"] != "calib" or got >= budget or per_src[r["source"]] + r["n_tok"] > src_cap[r["source"]]:
                continue
            keep.append(r); got += r["n_tok"]; per_src[r["source"]] += r["n_tok"]
        if got < 0.9 * budget:
            short[d] = {"budget": int(budget), "got": got}
        cap_tok = {"long": 16300, "agentic": 16300, "terminal": 6100, "coding": 16300}.get(d, 4096)
        ref = sorted([r for r in rs if r["set"] == "ref" and r["n_tok"] <= cap_tok], key=lambda r: h64("cap|" + r["id"]))
        rt, rn = 0, 0
        for r in ref:
            if rn >= a.ref_rows_per_domain or rt >= 60_000:
                break
            keep.append(r); rt += r["n_tok"]; rn += 1
    ids_seen = collections.Counter(r["id"] for r in keep)
    assert max(ids_seen.values()) == 1, "duplicate row ids"
    calib_keys = {r["key"] for r in keep if r["set"] == "calib"}
    overlap = sum(1 for r in keep if r["set"] == "ref" and r["key"] in calib_keys)
    assert overlap == 0, f"{overlap} held-out keys also in calibration"
    with open(a.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.prompts_out:
        with open(a.prompts_out, "w") as f:
            np_, by_eff = 0, collections.Counter()
            for r in keep:
                p = b.prompts.get(r["id"])
                if p:
                    f.write(json.dumps({"id": r["id"], "key": r["key"], "domain": r["domain"], "sub": r["sub"],
                                        "source": r["source"], "set": r["set"], **p}, ensure_ascii=False) + "\n")
                    np_ += 1; by_eff[str(p["effort"])] += 1
        print(json.dumps({"prompts": np_, "by_effort": by_eff}), flush=True)
    rep = collections.defaultdict(collections.Counter)
    for r in keep:
        c = rep[(r["set"], r["domain"])]
        c["rows"] += 1; c["tok"] += r["n_tok"]
        c["open_think"] += r["n_think"]; c["open_text"] += r["n_text"]; c["open_call"] += r["n_call"]
        c[f"effort/{r['effort']}"] += 1; c[f"kind/{r['kind']}"] += 1
        c["len%256==0"] += int(r["n_tok"] % 256 == 0)
    by = {f"{s}/{d}": dict(c) for (s, d), c in sorted(rep.items())}
    tot = {s: sum(r["n_tok"] for r in keep if r["set"] == s) for s in ("calib", "ref")}
    srcs = collections.Counter((r["set"], r["source"]) for r in keep)
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(
        {"totals": tot, "ref_key_overlap": overlap, "short_domains": short, "by": by,
         "rows_by_source": {f"{s}/{k}": v for (s, k), v in sorted(srcs.items())}, "fail": dict(b.fail)}, indent=1))
    print(json.dumps({"totals": tot, "ref_key_overlap": overlap, "short_domains": short}), flush=True)


if __name__ == "__main__":
    main()
