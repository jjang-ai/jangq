"""Pick the calibration and generated-held-out rows from a d3 corpus by token budget (INTERNAL, 2026-10-22).
Per family: round-robin over source documents (at most `--per-state` questions per state), rows over `--max-len`
tokens dropped, until the family's token budget is reached. Long rows are kept on purpose (a family's own length mix
is preserved by drawing in shuffled order, not shortest-first). Writes OUT_calib.jsonl and OUT_genheld.jsonl.
  python calib_select.py CORPUS.jsonl OUT_PREFIX"""
import pathlib
import sys, json, random
from collections import defaultdict

CALIB = {"router": 300_000, "tools": 220_000, "trace": 260_000, "code": 200_000, "security": 150_000, "longdoc": 260_000,
         "typed": 150_000, "image": 240_000, "video": 84_000}
HELD = {"router": 40_000, "tools": 60_000, "trace": 45_000, "code": 50_000, "security": 40_000, "longdoc": 110_000,
        "typed": 23_000, "image": 35_000, "video": 18_000}
MAX_LEN, PER_STATE = 16_384, 2
corpus, out = sys.argv[1], sys.argv[2]
tok = json.loads(pathlib.Path(corpus.replace(".jsonl", ".tokens.json")).read_text())
rows = [json.loads(l) for l in open(corpus)]
R = random.Random(7)
for split, budget in (("calib", CALIB), ("genheld", HELD)):
    picked, stats = [], {}
    for fam, cap in budget.items():
        by_src = defaultdict(list)
        for r in rows:
            if r["split"] == split and r["family"] == fam and tok.get(r["id"], MAX_LEN + 1) <= MAX_LEN:
                by_src[r["src"]].append(r)
        srcs = list(by_src); R.shuffle(srcs)
        used, n = 0, 0
        for rnd in range(PER_STATE):
            for s in srcs:
                if rnd < len(by_src[s]) and used + tok[by_src[s][rnd]["id"]] <= cap:
                    picked.append(by_src[s][rnd]); used += tok[by_src[s][rnd]["id"]]; n += 1
        stats[fam] = (n, used)
    R.shuffle(picked)
    with open(f"{out}_{split}.jsonl", "w") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = sorted(tok[r["id"]] for r in picked)
    print(split, len(picked), "rows", sum(lens), "tokens;", {k: f"{v[0]}r/{v[1]//1000}k" for k, v in stats.items()},
          "p50/p90/max", lens[len(lens) // 2], lens[int(len(lens) * .9)], lens[-1])
