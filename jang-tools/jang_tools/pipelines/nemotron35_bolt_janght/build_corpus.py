"""Native calibration + held-out reference corpus for the Nemotron-3.5-Bolt JANG build (INTERNAL, 2026-10-15).
Port of mimot.build_corpus; rows also carry the reasoning mode (on / medium / off).

Input: boltt.gen_prompts rows + boltt.gen_native records (rendered prompt + the source model's own turn).
Output rows (capture / streval format of glmt): {"ids","ref","set","domain","decisions","gen_start","src","think","round"}
  * every generated turn (all rounds of agent scenarios) is one sequence;
  * calibration prompts the generator never reached (deadline) become prompt-only rows (real user-side text);
  * held-out sets (klref, agentic_ref) must be complete (fail closed otherwise).
decisions ONLY at native positions (N0.5 lesson: the template position is a format the model never writes): inside the
GENERATED span, after "</think>" (or right after the prompt's "<think></think>" when thinking is off), skip whitespace
tokens; the decision position p is the last token before the first content token; kind = "call" if ids[p+1] is
<tool_call>, else "answer".
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from boltt.gen_prompts import MODE_KW

MAXT = 6144


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--prompts", required=True, nargs="+"); ap.add_argument("--native", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mm-dir", default=None, help="image rows: take the embedding file of the same basename from this dir "
                    "(Super-VL: the vision_final_layernorm re-embed, boltt.reembed_mm)")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.src)
    TC, ENDT = tok.convert_tokens_to_ids("<tool_call>"), tok.convert_tokens_to_ids("</think>")
    assert isinstance(TC, int) and isinstance(ENDT, int) and TC != tok.unk_token_id and ENDT != tok.unk_token_id
    ws = {}

    def is_ws(t):
        if t not in ws:
            ws[t] = tok.decode([t]).strip() == ""
        return ws[t]

    def decisions(ids, g0):
        out = []
        cands = [p for p in range(g0, len(ids)) if ids[p] == ENDT]
        if g0 >= 1 and ids[g0 - 1] == ENDT:                                   # thinking off: "<think></think>" in the prompt
            cands = [g0 - 1] + cands
        for p in cands[:1]:                                                  # the turn's own </think> only
            q = p
            while q + 1 < len(ids) and is_ws(ids[q + 1]):
                q += 1
            if q + 1 < len(ids):
                out.append([q, "call" if ids[q + 1] == TC else "answer"])
        return out
    prompts = {r["pid"]: r for p in a.prompts for r in map(json.loads, open(p))}
    mm = lambda f: (str(Path(a.mm_dir) / Path(f).name) if a.mm_dir else f) if f else None
    recs = [json.loads(l) for l in open(a.native)]
    seen, rows = set(), []
    for r in recs:
        key = (r["pid"], r["round"])
        if key in seen:
            continue
        seen.add(key)
        ids = r["ids"][:MAXT]
        rows.append({"ids": ids, "ref": r["set"] != "calib", "set": r["set"], "domain": r["domain"] if r["set"] != "agentic_ref" else "tool_conv",
                     "decisions": decisions(ids, r["gen_start"]), "gen_start": r["gen_start"], "src": r["src"], "think": r["think"],
                     "mode": r["mode"], "round": r["round"], "finish": r["finish"], "mm_file": mm(r.get("mm_file"))})
        if rows[-1]["mm_file"]:
            assert Path(rows[-1]["mm_file"]).exists(), rows[-1]["mm_file"]
    done0 = {p for p, rd in seen if rd == 0}
    missing_ref = [p for p, r in prompts.items() if r["set"] != "calib" and p not in done0]
    if missing_ref:
        print(f"INVALID: {len(missing_ref)} held-out prompts have no native turn: {missing_ref[:10]}"); sys.exit(2)
    n_po = 0
    for p, r in prompts.items():
        if p in done0:
            continue
        if r.get("mm_file"):
            continue                                                 # image prompts only with their native turn
        s = tok.apply_chat_template(r["messages"], tools=r["tools"] or None, tokenize=False, add_generation_prompt=False,
                                    **MODE_KW[r["mode"]])
        ids = tok.encode(s, add_special_tokens=False)[:MAXT]
        rows.append({"ids": ids, "ref": False, "set": "calib", "domain": r["domain"], "decisions": [], "gen_start": len(ids),
                     "src": r["src"], "think": r["think"], "mode": r["mode"], "round": 0, "finish": "prompt_only"}); n_po += 1
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tok_ = lambda f: sum(len(r["ids"]) for r in rows if f(r))
    gen_ = lambda f: sum(len(r["ids"]) - r["gen_start"] for r in rows if f(r))
    print(f"{len(rows)} sequences ({n_po} prompt-only calibration rows); tokens: calib {tok_(lambda r: not r['ref'])} "
          f"(native generated {gen_(lambda r: not r['ref'])}), held-out {tok_(lambda r: r['ref'])} (native {gen_(lambda r: r['ref'])})")
    print("by set:domain", json.dumps(Counter(f"{r['set']}:{r['domain']}" for r in rows)))
    print("finish", json.dumps(Counter(r["finish"] for r in rows)))
    print("mode", json.dumps(Counter(f"{r['set']}:{r['mode']}" for r in rows)))
    d = Counter((r["set"], k) for r in rows for _, k in r["decisions"])
    print("decisions", json.dumps({f"{s}:{k}": v for (s, k), v in d.items()}))
    print("CORPUS DONE")


if __name__ == "__main__":
    main()
