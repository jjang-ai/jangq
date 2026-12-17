"""Qwen3.8-Flash-Next calibration + held-out reference corpus (INTERNAL) — weighted to CODING, CYBERSEC, AGENTIC and
REASONING use, rendered with the model's OWN chat template (XML tool calls, reasoning efforts low/medium/xhigh).

Output jsonl rows: {"ids", "ref", "set", "domain", "decisions": [[pos, kind], ...], "spans": {kind: [[a, b], ...]}}
  calib (~600k tokens)  : corpus_v3 documents by domain quota + reasoning traces (random effort) + tool conversations
  klref                 : held-out documents per domain (1.5-2k tokens) + 6 long ones (4-6k tokens, QSA selection active)
  reasoning_ref         : held-out reasoning traces, EACH rendered at low / medium / xhigh (3 sequences per trace);
                          spans "think" and "answer" mark the assistant tokens (positions predicting them)
  agentic_ref           : 96 held-out tool conversations on tools never seen in calibration, decision positions marked
decisions: the position whose NEXT token is the first content token after "</think>\n\n" in an assistant turn:
  "call" (<tool_call>) or "answer". spans "call" are derived by the scorer from <tool_call>...</tool_call>.
Held-out tools, phrasings and documents are DISJOINT from the calibration ones (record level).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jangh"))
from n05.build_corpus import T, CAL_TOOLS, REF_TOOLS, NO_TOOL, NO_TOOL_ANS, REASON, REASON_ANS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

QUOTA = {"coding": 0.27, "cybersec": 0.12, "agentic": 0.09, "general": 0.09, "chinese": 0.06, "science": 0.03,
         "academic_mc": 0.03, "systems": 0.03}
REASON_FRAC, TOOL_FRAC, LONG_FRAC = 0.10, 0.12, 0.06
KLREF = [("coding", 6), ("cybersec", 6), ("agentic", 4), ("general", 3), ("chinese", 3), ("science", 2), ("academic_mc", 2), ("systems", 2)]
EFFORTS = ("low", "medium", "xhigh")
N_REASON_REF = 40
N_AGENTIC_REF = 96

THOUGHT = re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", re.S)
SOLUTION = re.compile(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", re.S)


def load_reasoning(path: str) -> list:
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    out = []
    for r in rows:
        conv = r["conversations"]
        if len(conv) != 2 or conv[0]["from"] != "user":
            continue
        a = conv[1]["value"]
        mt, ms = THOUGHT.search(a), SOLUTION.search(a)
        if not mt or not ms:
            continue
        think, sol = mt.group(1).strip(), ms.group(1).strip()
        if len(think) < 200 or len(sol) < 20:
            continue
        out.append({"q": conv[0]["value"].strip(), "think": think, "answer": sol})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--corpus", required=True); ap.add_argument("--reasoning", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tokens", type=int, default=600_000); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-reason-tokens", type=int, default=3072)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    r = random.Random(a.seed)
    TC, ENDT, IMS = (tok.convert_tokens_to_ids(t) for t in ("<tool_call>", "</think>", "<|im_start|>"))
    assert all(isinstance(x, int) and x >= 0 for x in (TC, ENDT, IMS)), (TC, ENDT, IMS)
    ASSIST = tok("assistant", add_special_tokens=False)["input_ids"]; assert len(ASSIST) == 1
    ids_of = lambda text: list(tok(text, add_special_tokens=False)["input_ids"])

    def chat(text, **kw):
        return ids_of(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=False, **kw))

    docs = {}
    for l in open(a.corpus):
        d = json.loads(l); docs.setdefault(d.get("domain"), []).append(d["text"])
    for v in docs.values():
        r.shuffle(v)
    reason = load_reasoning(a.reasoning); r.shuffle(reason)
    print(f"documents: { {k: len(v) for k, v in docs.items()} }  reasoning traces: {len(reason)}", flush=True)
    rows = []

    def doc_block(dom, lo):
        text = ""
        while len(ids_of(text)) < lo:
            text += docs[dom].pop(0)[:14000] + "\n\n"
        return text

    # ---- held-out KL reference FIRST (records never reused)
    for dom, n in KLREF:
        for _ in range(n):
            rows.append({"ids": chat(doc_block(dom, 1500))[:2048], "ref": True, "set": "klref", "domain": dom, "decisions": [], "spans": {}})
    for i in range(6):
        dom = ("coding", "cybersec", "longctx", "agentic", "coding", "systems")[i]
        pool = dom if len(docs.get(dom, [])) > 10 else "coding"
        rows.append({"ids": chat(doc_block(pool, 4200 + 350 * i))[: 4096 + 350 * i], "ref": True, "set": "klref", "domain": "long_" + dom, "decisions": [], "spans": {}})

    # ---- reasoning traces: render with spans
    def render_reason(t, effort):
        msgs = [{"role": "user", "content": t["q"]}, {"role": "assistant", "content": t["answer"], "reasoning_content": t["think"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=effort)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        if len(ids) > a.max_reason_tokens:
            return None
        spans = {}
        for kind, needle in (("think", t["think"]), ("answer", t["answer"])):
            c0 = text.rfind(needle); c1 = c0 + len(needle)
            assert c0 >= 0, kind
            ta = next(i for i, (s, e) in enumerate(offs) if e > c0)
            tb = next((i for i, (s, e) in enumerate(offs) if s >= c1), len(ids))
            spans[kind] = [[max(ta - 1, 0), max(tb - 1, 0)]]            # prediction positions
        # the close-of-reasoning decision: the position whose NEXT token is </think> (rare, decisive; GLM-5.3 lesson)
        closes = [[i - 1, "close"] for i, t in enumerate(ids) if t == ENDT and i > 0]
        assert len(closes) == 1, closes
        return ids, spans, closes

    n_ref = 0
    while n_ref < N_REASON_REF and reason:
        t = reason.pop(0)
        rendered = [render_reason(t, e) for e in EFFORTS]
        if any(x is None for x in rendered):
            continue
        for e, (ids, spans, closes) in zip(EFFORTS, rendered):
            rows.append({"ids": ids, "ref": True, "set": "reasoning_ref", "domain": f"reasoning_{e}", "decisions": closes, "spans": spans})
        n_ref += 1

    # ---- calibration documents
    total = 0
    for dom, frac in QUOTA.items():
        got = 0
        while got < int(a.tokens * frac) and docs.get(dom):
            ids = chat(docs[dom].pop(0)[:14000])[:2048]
            if len(ids) >= 64:
                rows.append({"ids": ids, "ref": False, "set": "calib", "domain": dom, "decisions": [], "spans": {}}); got += len(ids)
        total += got
    got = 0
    while got < int(a.tokens * REASON_FRAC) and reason:
        t = reason.pop(0)
        x = render_reason(t, r.choice(EFFORTS))
        if x is None:
            continue
        rows.append({"ids": x[0], "ref": False, "set": "calib", "domain": "reasoning", "decisions": x[2], "spans": x[1]}); got += len(x[0])
    total += got
    got = 0
    while got < int(a.tokens * LONG_FRAC):
        dom = r.choice(["coding", "agentic", "cybersec", "longctx", "systems"])
        pool = dom if len(docs.get(dom, [])) > 40 else "coding"
        ids = chat(doc_block(pool, 6000))[: r.randint(4096, 8192)]
        rows.append({"ids": ids, "ref": False, "set": "calib", "domain": "long_" + dom, "decisions": [], "spans": {}}); got += len(ids)
    total += got

    # ---- tool conversations (Qwen XML tool calls via the template)
    def decisions(ids):
        out, in_asst = [], False
        for p in range(len(ids) - 1):
            if ids[p] == IMS:
                in_asst = ids[p + 1] == ASSIST[0]
            elif ids[p] == ENDT and in_asst:
                q = p + 1
                while q < len(ids) and tok.decode([ids[q]]).strip() == "":
                    q += 1
                if q < len(ids):
                    out.append([q - 1, "call" if ids[q] == TC else "answer"])
        assert out and out[-1][1] == "answer", "every conversation must end with an answer decision"
        return out

    def conv(pool, fam):
        present = r.sample(sorted(pool), min(r.randint(2, 6), len(pool)))
        tools = [T[t][0] for t in present]
        think = r.random() < 0.4
        kind = r.random()
        if kind < 0.2:
            q = r.choice(NO_TOOL[fam])
            msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": NO_TOOL_ANS + q.lower()}]
        else:
            steps = [T[n][1](r, fam) + (n,) for n in (r.sample(present, 2) if kind > 0.65 and len(present) > 1 else [r.choice(present)])]
            user = steps[0][0] if len(steps) == 1 else steps[0][0] + " Then: " + steps[1][0][0].lower() + steps[1][0][1:]
            msgs = [{"role": "user", "content": user}]
            for i, (_, args, res, _, n) in enumerate(steps):
                m = {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": args}}]}
                if think:
                    m["reasoning_content"] = r.choice(REASON).format(n=n)
                msgs += [m, {"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps(res)}]
            m = {"role": "assistant", "content": " ".join(s[3] for s in steps)}
            if think:
                m["reasoning_content"] = r.choice(REASON_ANS)
            msgs.append(m)
        ids = ids_of(tok.apply_chat_template(msgs, tools=tools, tokenize=False, reasoning_effort=r.choice(EFFORTS)))
        return ids if len(ids) <= 2048 else None
    got = 0
    while got < int(a.tokens * TOOL_FRAC):
        ids = conv(CAL_TOOLS, 0)
        if ids:
            rows.append({"ids": ids, "ref": False, "set": "calib", "domain": "tool_conv", "decisions": decisions(ids), "spans": {}}); got += len(ids)
    total += got
    n_ag = 0
    while n_ag < N_AGENTIC_REF:
        ids = conv(REF_TOOLS, 1)
        if ids:
            rows.append({"ids": ids, "ref": True, "set": "agentic_ref", "domain": "tool_conv", "decisions": decisions(ids), "spans": {}}); n_ag += 1
    with open(a.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    by = {}
    for x in rows:
        kk = (x["set"], x["domain"]); by[kk] = by.get(kk, 0) + len(x["ids"])
    for kk in sorted(by):
        print(f"{kk[0]:14s} {kk[1]:18s} {by[kk]:8d}")
    dec = [d for x in rows if x["set"] == "agentic_ref" for d in x["decisions"]]
    kl = [x for x in rows if x["set"] == "klref"]; rr = [x for x in rows if x["set"] == "reasoning_ref"]
    print(f"TOTAL calib tokens {total} in {sum(1 for x in rows if x['set']=='calib')} sequences; klref {len(kl)} prompts "
          f"{sum(len(x['ids']) for x in kl)} positions; reasoning_ref {len(rr)} sequences {sum(len(x['ids']) for x in rr)} positions; "
          f"agentic_ref {n_ag} conversations, decisions call {sum(d[1]=='call' for d in dec)} answer {sum(d[1]=='answer' for d in dec)}")
    # decode two probe positions so that the decision bookkeeping is visible, not assumed
    ag = next(x for x in rows if x["set"] == "agentic_ref" and any(d[1] == "call" for d in x["decisions"]))
    for p, kind in ag["decisions"][:2]:
        print(f"  decision {kind} @ {p}: ...{tok.decode(ag['ids'][max(0, p-6):p+1])!r} -> {tok.decode([ag['ids'][p+1]])!r}")
    rs = next(x for x in rows if x["set"] == "reasoning_ref")
    for p, kind in rs["decisions"]:
        print(f"  decision {kind} @ {p}: ...{tok.decode(rs['ids'][max(0, p-6):p+1])!r} -> {tok.decode([rs['ids'][p+1]])!r}")
    for kind, [[s0, s1]] in rs["spans"].items():
        print(f"  span {kind} [{s0},{s1}): starts {tok.decode(rs['ids'][s0+1:s0+8])!r} ends {tok.decode(rs['ids'][max(s0+1, s1-6):s1+1])!r}")


if __name__ == "__main__":
    main()
