"""Served DSpark vs plain decode on the real bundle (INTERNAL, 2026-10-29, local-mac): the serving generators
(vMLX SingleBatchGenerator = plain, DSparkTextGenerator = the bundled dspark/ drafter attached by
vmlx_engine.dspark.runtime.attach_text_lane, Adaptive widths), greedy, chat-format prompts through the bundle template.

Per prompt and probe, both arms in alternating order on fresh caches: decode tok/s = (tokens - 1) / time after the
first token, the token-sequence hash (greedy DSpark must equal plain: verify rows equal decode steps bit for bit) and
the DSpark request stats (acceptance, tokens per round, widths). Median over --probes; identity is required on EVERY
probe (any mismatch -> exit 1).

  MLX_ENABLE_TF32=0 [VMLX_M3_FUSED_ATTN=1 VMLX_M3_FUSED_MOE=1 VMLX_JANGT_FAST=1] [VMLX_DSPARK_AR_CARRY=0]
      python -m mm31t.served_dspark --bundle B --vmlx WT --out f.json [--probes 3] [--max-tokens 320]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H12M' into total seconds. "
            "Include type hints, a docstring and handle invalid input with ValueError. Then show three example calls.",
    "prose": "Write a short story (about 250 words) about a lighthouse keeper who finds a message in a bottle "
             "written in their own handwriting.",
    "agentic": "You are operating a Linux terminal. The disk on /var is 97% full and the web server stopped writing "
               "logs. List, step by step, the exact shell commands you would run to diagnose and fix this, and explain "
               "each one briefly.",
    "reasoning": "A train leaves city A at 09:10 at 84 km/h; another leaves city B, 312 km away, at 09:40 toward A at "
                 "96 km/h. At what time do they meet and how far from A? Show the calculation.",
    # Easy / predictable outputs (Eric 2026-10-29: "test easy code and prose and get easy code speedups"): boilerplate,
    # repetition and copy-with-edits, where a drafter should get long accepted runs.
    "easy_code": "Write a Python dataclass `ServerConfig` with these 12 fields and type hints: name: str, version: str, "
                 "host: str, port: int, user: str, password: str, timeout: float, retries: int, debug: bool, "
                 "log_level: str, cache_dir: str, workers: int. Then add a `to_dict` method and a `from_dict` "
                 "classmethod that each list every field explicitly, one per line. Code only.",
    "easy_html": "Write a complete HTML page with a table of the 12 months of the year. Each row: month number, month "
                 "name, number of days in a non-leap year. Use one <tr> per month. Code only.",
    "easy_rewrite": "Rewrite the following text exactly, word for word, but replace every 'cat' with 'dog' and every "
                    "'cats' with 'dogs'. Output only the rewritten text.\n\nThe cat sat by the window every morning, "
                    "watching the street below. Other cats in the neighbourhood came and went, but this cat never "
                    "left its spot. When the cat finally stood up, the cats outside scattered. Everyone in the house "
                    "agreed the cat was the true owner of the window, and no other cat would ever take its place. "
                    "Years later, the cat still sat there, and the cats outside still scattered.",
    "easy_list": "List the integers from 1 to 40, one per line, in the format 'n squared is n*n' (for example "
                 "'3 squared is 9'). Output only the list.",
}


def main():
    ap = argparse.ArgumentParser()
    for k in ("bundle", "vmlx", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--probes", type=int, default=3); ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--ab-env", default="", help="NAME=VALUE: also run a 'dspark_ab' arm with this env lever set, "
                    "interleaved per probe in the same process (same thermal state); its tokens must equal plain's")
    ap.add_argument("--planner-only", action="store_true",
                    help="the served pipelined Adaptive planner without its wall-clock AR fallback (never an AR burst): "
                         "every arm's width schedule then depends only on acceptance, so arms are comparable round for "
                         "round (the production fallback makes each arm follow its own timing-chaotic path)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.vmlx).expanduser()))
    from transformers import AutoTokenizer
    from vmlx_engine.dspark.runtime import attach_text_lane
    from vmlx_engine.sampling import make_minimax_m3_sampler
    from vmlx_engine.utils import jang_loader
    from vmlx_engine.utils.dspark_text_generator import DSparkTextGenerator
    from vmlx_engine.utils.single_batch_generator import SingleBatchGenerator

    if a.planner_only:
        from vmlx_engine.dspark.generate import ARFallback
        ARFallback.next_is_ar = lambda self: False
        ARFallback.continues_after = lambda self, steps: False
    bundle = str(Path(a.bundle).expanduser())
    model, _ = jang_loader.load_jang_model(bundle)
    if attach_text_lane(model, bundle) is None:
        raise SystemExit("no DSpark runtime attached (bundle dspark/ missing or unusable)")
    tok = AutoTokenizer.from_pretrained(bundle)
    stops = sorted({i for i in [tok.eos_token_id, tok.convert_tokens_to_ids("[e~[")] if isinstance(i, int) and i >= 0})
    sampler = make_minimax_m3_sampler(temp=0.0)
    sampler._vmlx_greedy = True
    levers = {k: os.environ.get(k) for k in ("VMLX_M3_FUSED_ATTN", "VMLX_M3_FUSED_MOE", "VMLX_JANGT_FAST",
                                              "VMLX_M3_DECODE_OVERLAP", "VMLX_DSPARK_AR_CARRY", "VMLX_M3_EXACT_FLAT",
                                              "VMLX_DSPARK_MEASURED_WIDTH", "VMLX_DSPARK_EXPLORE",
                                              "VMLX_DSPARK_AR_FALLBACK")}
    res = {"vmlx": a.vmlx, "bundle": bundle, "levers": levers, "stops": stops, "prompts": {}}
    bad = 0
    det_bad = 0
    ab = tuple(a.ab_env.split("=", 1)) if a.ab_env else None
    ab_prev = os.environ.get(ab[0]) if ab else None
    res["ab_env"] = a.ab_env or None
    res["planner_only"] = bool(a.planner_only)

    def run(cls, ids):
        gen = cls(model, sampler=sampler, max_tokens=a.max_tokens, prefill_step_size=2048, stop_tokens=stops)
        gen.insert([ids], max_tokens=[a.max_tokens])
        (first,), _ = gen.next()
        t1 = time.perf_counter()
        toks, fin, uid = [first.token], first.finish_reason, first.uid
        while fin is None:
            _, (resp,) = gen.next()
            toks.append(resp.token); fin = resp.finish_reason
        dt = time.perf_counter() - t1
        stats = gen.pop_spec_stats(uid) if hasattr(gen, "pop_spec_stats") else None
        del gen
        mx.clear_cache()
        return {"tok_s": round((len(toks) - 1) / dt, 2), "tokens": len(toks),
                "sha": hashlib.sha256(json.dumps(toks).encode()).hexdigest()[:16], "stats": stats}

    warm = tok.apply_chat_template([{"role": "user", "content": "Say hello in five words."}], add_generation_prompt=True,
                                   tokenize=True)
    warm = list(warm["input_ids"] if hasattr(warm, "keys") else warm)
    for cls in (SingleBatchGenerator, DSparkTextGenerator):                   # discarded: kernel JIT, first-use costs
        run(cls, warm)
    for name in a.prompts.split(","):
        ids = tok.apply_chat_template([{"role": "user", "content": PROMPTS[name]}], add_generation_prompt=True,
                                      tokenize=True)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)    # BatchEncoding is a UserDict, not a dict
        assert ids and all(isinstance(t, int) for t in ids), f"bad prompt ids for {name}: {ids[:8]}"
        probes = []
        arms = ("plain", "dspark") + (("dspark_ab",) if ab else ())
        for p in range(a.probes):
            order = arms[p % len(arms):] + arms[:p % len(arms)]
            r = {}
            for arm in order:
                if ab:
                    if arm == "dspark_ab":
                        os.environ[ab[0]] = ab[1]
                    elif ab_prev is None:
                        os.environ.pop(ab[0], None)
                    else:
                        os.environ[ab[0]] = ab_prev
                r[arm] = run(SingleBatchGenerator if arm == "plain" else DSparkTextGenerator, ids)
            if ab:
                if ab_prev is None:
                    os.environ.pop(ab[0], None)
                else:
                    os.environ[ab[0]] = ab_prev
            same = all(r[arm]["sha"] == r["plain"]["sha"] for arm in arms)
            bad += not same
            st = r["dspark"]["stats"] or {}
            ab_txt = ""
            if ab:
                sb = r["dspark_ab"]["stats"] or {}
                ab_txt = (f" | ab {r['dspark_ab']['tok_s']} tok/s acc {sb.get('acceptance')} "
                          f"tok/round {sb.get('tokens_per_round')} widths {sb.get('widths')}")
            print(f"{name} p{p}: plain {r['plain']['tok_s']} dspark {r['dspark']['tok_s']} tok/s "
                  f"({r['plain']['tokens']} tok) identical {same} acc {st.get('acceptance')} "
                  f"tok/round {st.get('tokens_per_round')} widths {st.get('widths')}{ab_txt}", flush=True)
            probes.append(r)
        # determinism control (2026-10-29): the same greedy prompt must hash the same on every probe, per arm
        nondet = [arm for arm in arms if len({x[arm]["sha"] for x in probes}) != 1]
        if nondet:
            print(f"{name}: NONDETERMINISTIC {nondet}: " + ", ".join(f"{arm} {[x[arm]['sha'] for x in probes]}"
                                                                     for arm in nondet), flush=True)
        det_bad += len(nondet)
        med = {arm: statistics.median(x[arm]["tok_s"] for x in probes) for arm in arms}
        res["prompts"][name] = {"prompt_tokens": len(ids), "median_tok_s": med,
                                "speedup": round(med["dspark"] / med["plain"], 3), "probes": probes}
        if ab:
            res["prompts"][name]["speedup_ab"] = round(med["dspark_ab"] / med["plain"], 3)
        print(f"{name}: median plain {med['plain']} dspark {med['dspark']} speedup {res['prompts'][name]['speedup']}"
              + (f" | ab {med['dspark_ab']} speedup {res['prompts'][name]['speedup_ab']}" if ab else ""), flush=True)
    res["identity_failures"] = bad
    res["determinism_failures"] = det_bad
    Path(a.out).expanduser().write_text(json.dumps(res, indent=1))
    print(f"identity failures: {bad}; determinism failures: {det_bad}", flush=True)
    sys.exit(1 if (bad or det_bad) else 0)


if __name__ == "__main__":
    main()
