"""Merge the Mac campaign corpora into the Spark calibration corpus (INTERNAL).

Rows keep the Mac schema {"ids","ref","set","domain","decisions","spans",...} and gain "src". Order: corpus_v5
(minus media rows: the vision tower is dropped) → corpus_q38 → trace_check → close_long. Held-out rows are
de-duplicated by content hash (first occurrence wins); a held-out row that also appears as a calibration row is
dropped from calibration. Writes <out>.jsonl and <out>.manifest.json.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def h(ids):
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.corpus_dir)
    files = [("v5", "corpus_v5.jsonl"), ("q38", "corpus_q38.jsonl"), ("trace_check", "trace_check_seqs.jsonl"), ("close_long", "close_long.jsonl")]
    rows, seen_ref, seen_cal, dropped = [], {}, set(), collections.Counter()
    for src, f in files:
        for line in open(d / f):
            r = json.loads(line)
            if "mm" in r or "media_token" in r:
                dropped[f"{src}:media"] += 1; continue
            key = h(r["ids"])
            r = {k: v for k, v in r.items() if k not in ("_keep_j",)}
            r["src"] = src
            if r["ref"]:
                if key in seen_ref:
                    dropped[f"{src}:dup_ref"] += 1; continue
                seen_ref[key] = len(rows)
            else:
                if key in seen_cal:
                    dropped[f"{src}:dup_cal"] += 1; continue
                seen_cal.add(key)
            rows.append(r)
    # held-out content must not appear in calibration (record level)
    keep = []
    for r in rows:
        if not r["ref"] and h(r["ids"]) in seen_ref:
            dropped[f"{r['src']}:cal_in_ref"] += 1; continue
        keep.append(r)
    rows = keep
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    man = {"rows": len(rows), "tokens": sum(len(r["ids"]) for r in rows),
           "by_set": {f"{s}/{'ref' if rf else 'cal'}": {"rows": n, "tokens": t} for (s, rf), (n, t) in
                      sorted({(s_, rf_): (sum(1 for r in rows if r["set"] == s_ and r["ref"] == rf_), sum(len(r["ids"]) for r in rows if r["set"] == s_ and r["ref"] == rf_))
                              for s_, rf_ in {(r["set"], r["ref"]) for r in rows}}.items())},
           "by_src": dict(collections.Counter(r["src"] for r in rows)),
           "calib_by_domain_tokens": dict(sorted(collections.Counter({}).items())),
           "dropped": dict(dropped), "max_len": max(len(r["ids"]) for r in rows)}
    dom = collections.Counter()
    for r in rows:
        if not r["ref"]:
            dom[r.get("domain")] += len(r["ids"])
    man["calib_by_domain_tokens"] = dict(dom.most_common())
    Path(a.out + ".manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
