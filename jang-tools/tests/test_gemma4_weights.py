"""The Gemma converters must describe the weights that they actually wrote."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


INDEX = "model.safetensors.index.json"


def _source(src):
    src.mkdir()
    text = dict(model_type="gemma4_unified_text", hidden_size=64, intermediate_size=128,
                num_hidden_layers=1, layer_types=["full_attention"], vocab_size=128,
                tie_word_embeddings=True)
    (src / "config.json").write_text(json.dumps(dict(model_type="gemma4_unified", text_config=text)))


def _run(module, src, out, *args):
    pytest.importorskip("mlx.core")
    return subprocess.run([sys.executable, "-m", "jang_tools.convert_gemma4_" + module, src, out, *args],
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("module", ["jang", "mxfp"])
@pytest.mark.parametrize("case", ["config", "empty_index", "scales"])
def test_empty_source_preserves_previous_pack(tmp_path, module, case):
    src, out = tmp_path / "src", tmp_path / "out"
    _source(src)
    if case == "empty_index":
        (src / INDEX).write_text('{"weight_map": {}}')
    elif case == "scales":
        save_file({"model.language_model.embed_tokens.weight_scale_inv": np.ones((1, 1), np.float32)},
                  src / "model.safetensors")
    out.mkdir()
    shard = "model-00001-of-00001.safetensors"
    save_file({"model.norm.weight": np.ones(64, np.float16)}, out / shard)
    (out / INDEX).write_text(json.dumps({"weight_map": {"model.norm.weight": shard}}))
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    result = _run(module, src, out)
    assert result.returncode != 0 and "weight" in result.stderr
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("module,bits", [("jang", None), ("mxfp", None), ("jang", 8), ("jang", 4)])
def test_tied_embedding_storage(tmp_path, module, bits):
    mx = pytest.importorskip("mlx.core")
    src, out = tmp_path / "src", tmp_path / "out"
    _source(src)
    embedding = (np.arange(128 * 64).reshape(128, 64) % 16).astype(np.float16)
    prefix = "model.language_model."
    tensors = {prefix + "embed_tokens.weight": embedding,
               prefix + "layers.0.self_attn.q_proj.weight": embedding[:64],
               prefix + "layers.0.mlp.up_proj.weight": embedding,
               prefix + "norm.weight": np.ones(64, np.float16)}
    save_file(tensors, src / "model.safetensors")
    args = ["--embed-bits", str(bits)] if bits else []
    result = _run(module, src, out, *args)
    assert result.returncode == 0, result.stderr
    owners = json.loads((out / INDEX).read_text())["weight_map"]
    pack = {k: v for file in set(owners.values()) for k, v in load_file(out / file).items()}
    base = "language_model.model.embed_tokens"
    if bits:
        parts = [mx.array(pack[base + "." + k]) for k in ("weight", "scales", "biases")]
        decoded = mx.dequantize(*parts, group_size=32, bits=bits)
        np.testing.assert_allclose(np.array(decoded), embedding, atol=0.01)
    else:
        assert base + ".scales" not in pack
        np.testing.assert_array_equal(pack[base + ".weight"], embedding)
    storage = f"affine-{bits}" if bits else "fp16_passthrough"
    for name in ("config.json", "jang_config.json"):
        quant = json.loads((out / name).read_text())["quantization"]
        assert quant["tied_embedding"] == storage
    if module == "jang":
        assert quant["tier_bits"]["embed"] == (bits or 16)
