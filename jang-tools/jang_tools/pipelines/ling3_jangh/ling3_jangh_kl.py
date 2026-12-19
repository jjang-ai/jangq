"""Held-out KL / top-1 / flip curve of a Ling-3.0-tiny bundle (affine JANG or JANGH) vs the bf16 source, through the
jang_tools.ling3 model with the vmlx_engine JANGH routed kernels installed for jangtq2 bundles.
Same protocol as jang_tools.ling3.kl_eval (corpus_v2 held-out, n prompts, 512 tokens). Writes OUT.json.

Usage: ling3_jangh_kl.py SRC_BF16 BUNDLE OUT.json [--n 64] [--max-tokens 512]
"""
import pathlib
import argparse, json, sys
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, "/path/to/jang-tools")
from jang_tools.ling3.load import load_config, load_weights, load_model
from jang_tools.ling3.model import Model
from jang_tools.ling3.kl_eval import build_holdout, load_quantized, MARGIN_BINS

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("bundle"); ap.add_argument("out")
ap.add_argument("--corpus", default="/path/to/corpus_v2.jsonl")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--max-tokens", type=int, default=512)
a = ap.parse_args()


def load_jangh(bundle: Path) -> Model:
    from vmlx_engine.jangh.install import install_jangh
    cfg = json.loads((bundle / "config.json").read_text())
    model = Model(load_config(bundle))
    plan = cfg["quantization"]["per_tensor"]

    def predicate(path, module):
        spec = plan.get(path)
        if spec is None or spec.get("mode") == "jangtq2":
            return False
        return {"group_size": spec["group_size"], "bits": spec["bits"], **({"mode": spec["mode"]} if spec.get("mode", "affine") != "affine" else {})}

    nn.quantize(model, group_size=cfg["quantization"]["group_size"], bits=cfg["quantization"].get("bits", 8),
                class_predicate=predicate)
    n = install_jangh(model, cfg)
    assert n > 0, "no JANGH modules installed"
    weights = load_weights(bundle)
    expected = dict(tree_flatten(model.parameters()))
    missing = sorted(set(expected) - set(weights)); unexpected = sorted(set(weights) - set(expected))
    if missing or unexpected:
        raise ValueError(f"bundle/module mismatch missing({len(missing)}): {missing[:6]} unexpected({len(unexpected)}): {unexpected[:6]}")
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters()); model.eval()
    print(f"[jangh] installed {n} routed layers", flush=True)
    return model


from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.src, trust_remote_code=True)
prompts = build_holdout(tok, Path(a.corpus), a.n, a.max_tokens)
print(f"[holdout] {len(prompts)} prompts", flush=True)
src_model = load_model(a.src)
ref_logits = []
for ids in prompts:
    lg = src_model(mx.array([ids]))[0].astype(mx.float32); mx.eval(lg); ref_logits.append(np.array(lg))
del src_model; mx.clear_cache()
is_jangh = json.loads((Path(a.bundle) / "config.json").read_text()).get("jangtq") is not None
q_model = load_jangh(Path(a.bundle)) if is_jangh else load_quantized(Path(a.bundle))
tot_kl = 0.0; tot_tok = 0; agree = 0
bin_tot = np.zeros(len(MARGIN_BINS) - 1); bin_flip = np.zeros(len(MARGIN_BINS) - 1)
for ids, ref in zip(prompts, ref_logits):
    lg = q_model(mx.array([ids]))[0].astype(mx.float32); mx.eval(lg); got = np.array(lg)
    p = ref - ref.max(-1, keepdims=True); p = np.exp(p); p /= p.sum(-1, keepdims=True)
    lq = got - got.max(-1, keepdims=True); lq = lq - np.log(np.exp(lq).sum(-1, keepdims=True))
    kl = (p * (np.log(np.maximum(p, 1e-12)) - lq)).sum(-1)
    tot_kl += float(kl.sum()); tot_tok += kl.shape[0]
    srt = np.sort(ref, axis=-1); margin = srt[:, -1] - srt[:, -2]
    flip = ref.argmax(-1) != got.argmax(-1); agree += int((~flip).sum())
    idx = np.clip(np.digitize(margin, MARGIN_BINS) - 1, 0, len(bin_tot) - 1)
    for b in range(len(bin_tot)):
        m = idx == b; bin_tot[b] += int(m.sum()); bin_flip[b] += int(flip[m].sum())
rates = [100.0 * bin_flip[b] / bin_tot[b] for b in range(len(bin_tot)) if bin_tot[b]]
mono = all(rates[i] >= rates[i + 1] - 1e-9 for i in range(len(rates) - 1))
res = {"bundle": a.bundle, "jangh": is_jangh, "tokens": tot_tok, "mean_kl": tot_kl / tot_tok,
       "top1_agreement": agree / tot_tok, "flip_curve": rates, "monotone": mono}
print(json.dumps(res, indent=1)); pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
