"""End-to-end DFlash-2 on the REAL JANG_6M target in MLX (z-lab dflash.model_mlx loop).

Arms per prompt, interleaved: plain greedy decode | DFlash bf16 drafter | DFlash 8-bit drafter.
Greedy, fixed max_tokens. Reports tok/s, tokens per target verify forward, and whether the
DFlash output equals plain greedy token-for-token (lossless up to near-tie flips).

Target adaptations (semantics-preserving, stated so they can be checked):
  * sliding layers use a plain KVCache instead of RotatingKVCache so rejected draft rows can be
    trimmed; the window is still enforced because mlx_lm builds an explicit windowed causal
    mask whenever window_size is given (cache.create_attention_mask).
  * `model.embed_tokens` aliases Spark's `model.embedding` so the drafter can bind the target's
    (tied, quantized) embedding and use embedding.as_linear as its lm_head.
Usage: dflash_e2e_mlx.py TARGET BF16_DRAFTER Q8_DRAFTER HELDOUT.jsonl OUT.json [N] [MAX_TOKENS]
"""
import pathlib
import json, random, sys, time
import mlx.core as mx
import mlx.nn as nn
from vmlx_engine.models.spark2_5 import register_spark2_5_runtime
register_spark2_5_runtime()
from mlx_lm import load
from mlx_lm.generate import stream_generate as plain_stream
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models.cache import KVCache
import dflash.model_mlx as D

D.snapshot_download = lambda p, **k: p          # local directories only
target_dir, bf16_dir, q8_dir, data, out = sys.argv[1:6]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 20
MAXT = int(sys.argv[7]) if len(sys.argv) > 7 else 256
BOT, THINK, ENDTHINK = 130976, 3, 4

model, tok = load(target_dir)
assert hasattr(model.model.layers[0].mlp.gate_proj, "scales"), "target must be the quantized bundle"
model.make_cache = lambda: [KVCache() for _ in model.model.layers]
model.model.embed_tokens = model.model.embedding

def load_q8(src_bf16, q8):
    d = D.load_draft(src_bf16)                   # module skeleton + config from the reference loader
    cfg = json.loads(pathlib.Path(f"{q8}/config.json").read_text())["quantization"]
    w = mx.load(f"{q8}/model.safetensors")
    for name in ("predecessor_codebook", "successor_codebook"):
        w[f"candidate_selector.{name}.weight"] = w.pop(f"candidate_selector.{name}")
    nn.quantize(d, group_size=cfg["group_size"], bits=cfg["bits"],
                class_predicate=lambda p, m: f"{p}.scales" in w)
    d.load_weights(list(w.items()), strict=True)
    mx.eval(d.parameters())
    nq = sum(1 for _, m in d.named_modules() if isinstance(m, nn.QuantizedLinear))
    assert nq == 47, nq
    return d

drafters = {"bf16": D.load_draft(bf16_dir), "q8": load_q8(bf16_dir, q8_dir)}

rows = [json.loads(l) for l in open(data)]
rng = random.Random(11)
by = {}
for r in rows:
    by.setdefault(r["source"], []).append(r)
picked = []
for s in sorted(by):
    picked += rng.sample(by[s], min(len(by[s]), max(1, N // len(by))))
prompts = []
for r in picked[:N]:
    ids = r["ids"]
    cut = max(i for i, t in enumerate(ids) if t == BOT) + 1
    if cut < len(ids) and ids[cut] in (THINK, ENDTHINK):
        cut += 1
    prompts.append((r["id"], r["source"], ids[:cut]))

def run_plain(p):
    toks, t0 = [], None
    for resp in plain_stream(model, tok, mx.array(p), max_tokens=MAXT, sampler=make_sampler(temp=0.0)):
        if t0 is None:
            t0 = time.perf_counter()       # first token = end of prefill
        toks.append(resp.token)
    dt = time.perf_counter() - t0
    return toks, (len(toks) - 1) / dt, None

def run_dflash(d, p):
    toks, cycles, t0 = [], 0, None
    for resp in D.stream_generate(model, d, tok, mx.array(p), max_tokens=MAXT, temperature=0.0):
        if t0 is None:
            t0 = time.perf_counter()
        else:
            cycles += 1
        toks.extend(resp.tokens)
    dt = time.perf_counter() - t0
    return toks, (len(toks) - 1) / dt, (len(toks) - 1) / max(cycles, 1)

# warm-up (excluded)
for _ in range(2):
    run_plain(prompts[0][2]); run_dflash(drafters["q8"], prompts[0][2]); run_dflash(drafters["bf16"], prompts[0][2])

res = []
for pid, src, p in prompts:
    base, b_tps, _ = run_plain(p)
    row = {"id": pid, "source": src, "prompt_tokens": len(p), "plain_tps": b_tps, "plain_tokens": len(base)}
    for name, d in drafters.items():
        toks, tps, tpf = run_dflash(d, p)
        same = toks[:len(base)] == base
        first_div = next((i for i, (a, b) in enumerate(zip(toks, base)) if a != b), None)
        row[name] = {"tps": tps, "speedup": tps / b_tps, "tokens_per_forward": tpf,
                     "identical": same, "first_divergence": first_div, "tokens": len(toks)}
    res.append(row)
    print(f"{src:22s} plain {b_tps:6.1f} | bf16 {row['bf16']['speedup']:.2f}x {row['bf16']['tokens_per_forward']:.2f}t/f "
          f"{'=' if row['bf16']['identical'] else row['bf16']['first_divergence']} | q8 {row['q8']['speedup']:.2f}x "
          f"{row['q8']['tokens_per_forward']:.2f}t/f {'=' if row['q8']['identical'] else row['q8']['first_divergence']}", flush=True)

def med(x):
    x = sorted(x); return x[len(x) // 2] if len(x) % 2 else (x[len(x) // 2 - 1] + x[len(x) // 2]) / 2
summary = {"prompts": len(res), "max_tokens": MAXT, "plain_tps_median": med([r["plain_tps"] for r in res])}
for name in drafters:
    summary[name] = {"speedup_median": med([r[name]["speedup"] for r in res]),
                     "speedup_aggregate": sum(r[name]["tokens"] for r in res) / sum(r[name]["tokens"] / r[name]["tps"] for r in res)
                                          / (sum(r["plain_tokens"] for r in res) / sum(r["plain_tokens"] / r["plain_tps"] for r in res)),
                     "tokens_per_forward_mean": sum(r[name]["tokens_per_forward"] for r in res) / len(res),
                     "identical": f"{sum(r[name]['identical'] for r in res)}/{len(res)}"}
    summary[name]["by_source_tpf"] = {s: sum(r[name]["tokens_per_forward"] for r in res if r["source"] == s) /
                                      max(1, sum(1 for r in res if r["source"] == s)) for s in sorted(by)}
print(json.dumps(summary, indent=1))
pathlib.Path(out).write_text(json.dumps({"summary": summary, "rows": res}, indent=1))
