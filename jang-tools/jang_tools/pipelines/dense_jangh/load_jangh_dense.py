"""Load a dense-JANGH Spark bundle in the Python vMLX runtime (reference loader for evaluation).

1. ordinary pass: mlx_lm.load with the jangtq2 entries turned into `False` (attention/embedding affine as usual)
2. install_jangh_dense: replace the MLP Linears with TQLinear
3. load the tq2_packed / tq2_scales tensors into them (strict: every module must receive both)
"""
import json, sys
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_unflatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vmlx_engine.models.spark2_5 import register_spark2_5_runtime
register_spark2_5_runtime()
from mlx_lm.utils import load_model, load_tokenizer
from jangh_dense import install_jangh_dense, dense_contracts


def load_jangh_dense(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    q = cfg["quantization"]
    ordinary = {k: (False if isinstance(v, dict) and v.get("mode") == "jangtq2" else v) for k, v in q.items()}
    ordinary = {k: v for k, v in ordinary.items() if not (k in ("quantization_config",))}
    # strict=False: the shard has no bf16 MLP weights (they are tq2 banks) and the placeholders are replaced below
    model, _ = load_model(path, lazy=False, strict=False, model_config={"quantization": ordinary, "quantization_config": ordinary})
    tok = load_tokenizer(path)
    n = install_jangh_dense(model, cfg)
    contracts = dense_contracts(cfg)
    assert n == len(contracts) == 3 * cfg["num_hidden_layers"], (n, len(contracts))
    idx = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    tq = {}
    for f in sorted(set(idx.values())):
        for k, v in mx.load(str(path / f)).items():
            if k.endswith((".tq2_packed", ".tq2_scales")):
                tq[k] = v
    assert len(tq) == 2 * len(contracts), (len(tq), len(contracts))
    model.update(tree_unflatten(list(tq.items())))
    mx.eval(model.parameters())
    # fail closed: every TQLinear must hold non-zero banks
    for p, m in model.named_modules():
        if getattr(m, "is_jangtq2", False):
            assert p in contracts, p
            assert float(mx.abs(m.tq2_scales).max()) > 0, f"{p} scales not loaded"
    return model, tok


if __name__ == "__main__":
    from mlx_lm import generate
    model, tok = load_jangh_dense(sys.argv[1])
    prompt = tok.apply_chat_template([{"role": "user", "content": sys.argv[2] if len(sys.argv) > 2 else "What is 84 * 3 / 2? Reply with the number."}],
                                     add_generation_prompt=True, enable_thinking=False)
    print(generate(model, tok, prompt=prompt, max_tokens=120, verbose=False))
