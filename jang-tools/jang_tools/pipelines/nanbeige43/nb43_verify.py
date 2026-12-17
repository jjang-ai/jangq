"""Verify an assembled Nanbeige4.3-33B JANG bundle (INTERNAL, 2026-10-25). MLX_ENABLE_TF32=0. Fails closed.

1. root layout: model-*.safetensors + ONE model.safetensors.index.json + the metadata / tokenizer files, nothing else;
   index covers every tensor of every shard and nothing more; every payload aligned to its dtype
2. stock `mlx_lm.load(bundle)`: every QuantizedLinear / QuantizedEmbedding's live (bits, group_size, mode) equals its
   config.json `quantization` entry, every config entry names a live module, no Linear left unquantized
3. packed tensors byte-identical to the encoded arm they came from (sha256 per tensor)
4. sampling contract: jang_config.chat.sampling_defaults == generation_config (temperature, top_p, max_new_tokens) ==
   the vendor card's agentic row; chat_template.jinja == vendor template; tokenizer files == vendor (sha256)
5. capabilities block: family llama, qwen3 / xml_function, think_in_template; runtime.looped False
6. the B300 held-out eval through the STOCK loader reproduces the arm's numbers (same weights -> same logits)
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aligned_safetensors import verify_safetensors_alignment  # noqa: E402
import nb43_eval as E  # noqa: E402

SRC = Path(os.environ.get("JANG_SOURCE", "./model"))
ALLOWED = {"config.json", "generation_config.json", "jang_config.json", "chat_template.jinja", "tokenizer.json",
           "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
           "model.safetensors.index.json", "README.md", "osaurus.json", "LICENSE", "osaurus-x-banner.png"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle"); ap.add_argument("--enc", required=True); ap.add_argument("--arm-eval", required=True)
    a = ap.parse_args()
    assert os.environ.get("MLX_ENABLE_TF32") == "0"
    B = Path(a.bundle); enc = Path(a.enc)
    res, bad = {"bundle": str(B)}, []

    names = sorted(p.name for p in B.iterdir())
    shards = [n for n in names if n.startswith("model-") and n.endswith(".safetensors")]
    extra = [n for n in names if n not in ALLOWED and n not in shards]
    if extra: bad.append(f"unexpected root files {extra}")
    idx = json.loads((B / "model.safetensors.index.json").read_text())["weight_map"]
    keys_in_shards = {}
    for s in shards:
        n_, misaligned = verify_safetensors_alignment(B / s)
        if misaligned: bad.append(f"{s}: {misaligned}/{n_} misaligned")
        for k in mx.load(str(B / s)):
            keys_in_shards[k] = s
    if keys_in_shards != idx: bad.append("index != shard contents")
    res["shards"] = len(shards); res["tensors"] = len(idx)

    cfg = json.loads((B / "config.json").read_text()); q = cfg["quantization"]
    entries = {k: v for k, v in q.items() if isinstance(v, dict)}
    if cfg.get("quantization_config") != q: bad.append("quantization_config != quantization")
    from mlx_lm import load
    model, tok = load(str(B))
    live = {}
    for path, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            live[path] = {"group_size": m.group_size, "bits": m.bits, "mode": getattr(m, "mode", "affine")}
        elif isinstance(m, (nn.Linear, nn.Embedding)):
            bad.append(f"unquantized {type(m).__name__} {path}")
    if set(live) != set(entries): bad.append(f"config entries vs live modules differ: {sorted(set(live) ^ set(entries))[:6]}")
    mism = [p for p in live if p in entries and live[p] != entries[p]]
    if mism: bad.append(f"live bits != config for {mism[:6]}")
    res["quantized_modules"] = len(live)

    encd = {}
    for f in sorted(enc.glob("L*.safetensors")) + [enc / "head.safetensors"]:
        encd.update(mx.load(str(f)))
    bt = {}
    for s in shards:
        bt.update(mx.load(str(B / s)))
    diff = 0
    for k, v in encd.items():
        w = bt.get(k)
        if w is None or w.dtype != v.dtype or w.shape != v.shape or not bool(mx.array_equal(w, v).item()):
            diff += 1
    del bt
    if diff: bad.append(f"{diff} tensors differ from the encoded arm")
    if set(encd) != set(idx): bad.append("bundle tensors != encoded tensors")

    jc = json.loads((B / "jang_config.json").read_text()); gen = json.loads((B / "generation_config.json").read_text())
    sd = jc["chat"]["sampling_defaults"]
    for k, want in {"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 65536}.items():
        if not (sd.get(k) == gen.get(k) == want): bad.append(f"sampling {k}: jang {sd.get(k)} gen {gen.get(k)} want {want}")
    if "top_k" in sd or "top_k" in gen: bad.append("top_k stamped (the card sets none)")
    vt = json.loads((SRC / "tokenizer_config.json").read_text())["chat_template"]
    if (B / "chat_template.jinja").read_text() != vt: bad.append("chat_template.jinja != vendor template")
    for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        if sha((B / f).read_bytes()) != sha((SRC / f).read_bytes()): bad.append(f"{f} != vendor")
    caps = jc["capabilities"]
    want_caps = {"family": "llama", "reasoning_parser": "qwen3", "tool_parser": "xml_function", "think_in_template": True,
                 "supports_tools": True, "supports_thinking": True, "modality": "text", "cache_type": "kv"}
    for k, v in want_caps.items():
        if caps.get(k) != v: bad.append(f"capabilities.{k} = {caps.get(k)!r}, want {v!r}")
    if jc["runtime"].get("looped") is not False: bad.append("runtime.looped must be False")
    rendered = tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=True)
    rendered = list(rendered) if isinstance(rendered, list) else list(rendered["input_ids"])
    if rendered[:2] == [166100, 166100]: bad.append("double BOS through the bundle tokenizer")

    held, _ = E.load_ref(E.CAL / "ref.safetensors")
    got = E.eval_set(model, held, E.heldout_domains())["assistant"]
    want = json.loads(Path(a.arm_eval).read_text())["heldout"]["assistant"]
    res["stock_loader_heldout"] = got
    if abs(got["kl"] - want["kl"]) > 1e-6 or abs(got["top1"] - want["top1"]) > 1e-9:
        bad.append(f"stock-loader held-out {got['kl']:.6f}/{got['top1']:.4f} != arm {want['kl']:.6f}/{want['top1']:.4f}")
    res["problems"] = bad; res["status"] = "VALID" if not bad else "INVALID"
    (B.parent / f"VERIFY-{B.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
