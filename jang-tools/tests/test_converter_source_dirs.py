"""Family converters must leave their checkpoint intact, even on a path alias."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


INDEX = "model.safetensors.index.json"


def _source(src, subdir=""):
    folder = src / subdir
    folder.mkdir(parents=True)
    model = "gemma4_unified" if "gemma" in src.name else "qwen3_5"
    config = dict(model_type=model, hidden_size=64, num_hidden_layers=1, intermediate_size=128)
    (src / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(3)
    weights = {"model.language_model.layers.0.self_attn.q_proj.weight": (64, 64),
               "model.language_model.embed_tokens.weight": (128, 64)}
    owners = {}
    for i, (name, shape) in enumerate(weights.items(), 1):
        file = folder / f"model-{i:05d}-of-00002.safetensors"
        save_file({name: rng.standard_normal(shape).astype(np.float16)}, file)
        owners[name] = str(file.relative_to(src))
    (src / INDEX).write_text(json.dumps({"weight_map": owners}))


def _snapshot(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _run(module, src, dest):
    pytest.importorskip("mlx.core")
    return subprocess.run([sys.executable, "-m", "jang_tools.convert_" + module, str(src), str(dest)],
                          text=True, capture_output=True, timeout=60)


@pytest.mark.parametrize("module", ["gemma4_jang", "gemma4_mxfp", "qwen35_mxfp4", "qwen35_mxfp8"])
def test_source_is_never_cleaned(tmp_path, module):
    src = tmp_path / module
    _source(src)
    link = tmp_path / "alias"
    link.symlink_to(src, target_is_directory=True)
    before = _snapshot(src)
    for dest in (src, link, str(src) + "/", src / ".." / module, src / "new" / ".."):
        result = _run(module, src, dest)
        assert _snapshot(src) == before
        assert result.returncode and "source" in result.stderr, result.stderr

    # An ordinary output below the source is safe, including on a repeat run.
    out = src / "packed"
    for _ in range(2):
        result = _run(module, src, out)
        assert result.returncode == 0, result.stderr
        owners = json.loads((out / INDEX).read_text())["weight_map"]
        assert any(name.endswith(".scales") for name in owners)
        for name, shard in owners.items():
            assert name in load_file(out / shard)
        assert all((src / p).read_bytes() == b for p, b in before.items())


def test_shards_in_output_subdirectory(tmp_path):
    src = tmp_path / "gemma"
    _source(src, "weights")
    before = _snapshot(src)
    result = _run("gemma4_mxfp", src, src / "weights")
    assert _snapshot(src) == before
    assert result.returncode and "source" in result.stderr


@pytest.mark.parametrize("location", ["pack/.cache/source", "pack.prestack_tmp", "pack.per_expert_backup"])
def test_prestack_does_not_remove_source(tmp_path, location):
    src, out = tmp_path / location, tmp_path / "pack"
    src.mkdir(parents=True)
    config = dict(model_type="minimax_m2", num_local_experts=32, num_hidden_layers=1,
                  hidden_size=64, intermediate_size=64)
    (src / "config.json").write_text(json.dumps(config))
    names = ["lm_head.weight"] + [f"model.layers.0.block_sparse_moe.experts.{e}.w{i}.weight"
                                  for e in range(32) for i in (1, 2, 3)]
    rng = np.random.default_rng(7)
    save_file({k: rng.standard_normal((64, 64), dtype=np.float32) for k in names}, src / "model.safetensors")
    before = _snapshot(tmp_path)
    result = _run("minimax_jangtq", src, out)
    assert _snapshot(tmp_path) == before
    assert result.returncode and "source" in result.stderr


def test_bonsai_keeps_source_shards(tmp_path):
    from jang_tools.convert_bonsai_jang_affine import convert_bonsai_jang_affine

    src = tmp_path / "bonsai"
    src.mkdir()
    cfg = dict(model_type="qwen3_5", tie_word_embeddings=False,
               text_config=dict(model_type="qwen3_5_text", num_hidden_layers=64))
    (src / "config.json").write_text(json.dumps(cfg))
    names = ["lm_head.weight", "model.visual.blocks.0.attn.qkv.weight"]
    file = "model-00001-of-00001.safetensors"
    save_file({k: np.ones((128, 128), np.float16) for k in names}, src / file)
    (src / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(names, file)}))
    before = _snapshot(src)
    with pytest.raises(ValueError, match="source"):
        convert_bonsai_jang_affine(src, src, text_bits=2)
    assert _snapshot(src) == before


def test_convert_model_api_keeps_source(tmp_path):
    from jang_tools.convert import convert_model

    src = tmp_path / "source"
    _source(src)
    before = _snapshot(src)
    with pytest.raises(ValueError, match="source"):
        convert_model(src, src, profile="JANG_4M", quantization_method="rtn")
    assert _snapshot(src) == before


def test_laguna_protects_the_second_checkpoint(tmp_path):
    pytest.importorskip("mlx.core")
    pytest.importorskip("torch")
    src, packed = tmp_path / "model", tmp_path / "experts"
    cfg = dict(model_type="laguna", num_hidden_layers=1, num_experts=2, hidden_size=128, moe_intermediate_size=128)
    layer = "model.layers.0."
    weights = {"model.embed_tokens.weight": (64, 128), "lm_head.weight": (64, 128),
               "model.norm.weight": (128,), layer + "input_layernorm.weight": (128,),
               layer + "post_attention_layernorm.weight": (128,), layer + "mlp.gate.weight": (2, 128),
               layer + "mlp.experts.e_score_correction_bias": (2,)}
    codes = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        weights[layer + f"mlp.shared_expert.{proj}.weight"] = (128, 128)
        for expert in range(2):
            stem = layer + f"mlp.experts.{expert}.{proj}"
            codes[stem + ".weight_packed"] = np.ones((128, 16), np.int32)
            codes[stem + ".weight_scale"] = np.ones((128, 1), np.float16)
    for folder, tensors in ((src, {k: np.ones(s, np.float16) for k, s in weights.items()}), (packed, codes)):
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(cfg))
        file = "model-00001-of-00001.safetensors"
        save_file(tensors, folder / file)
        (folder / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(tensors, file)}))
    before = _snapshot(packed)
    cmd = [sys.executable, "-m", "jang_tools.convert_laguna_jang", "--profile", "JANG_4M",
           "--src", src, "--qat-packed", packed, "--out", packed]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert _snapshot(packed) == before
    assert result.returncode and "source" in result.stderr


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_nested_pack_sharing_the_source_config(tmp_path, kind):
    src = tmp_path / "gemma"
    _source(src)
    out = src / "packed"
    out.mkdir()
    config = out / "config.json"
    if kind == "symlink":
        config.symlink_to(src / "config.json")
    else:
        config.hardlink_to(src / "config.json")
    before = _snapshot(src)
    result = _run("gemma4_jang", src, out)
    assert _snapshot(src) == before
    assert result.returncode and "source" in result.stderr
