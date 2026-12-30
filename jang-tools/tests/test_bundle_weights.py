"""The index, the skeleton and the final model must agree on the shards."""
import json

import numpy as np
import pytest
from safetensors.numpy import save_file


@pytest.fixture
def bundle(tmp_path):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from mlx.utils import tree_flatten
    from mlx_lm.models.llama import Model, ModelArgs
    from tokenizers import Tokenizer, models

    from jang_tools.turboquant.linear import tq_quantize_weight

    cfg = dict(model_type="llama", hidden_size=64, num_hidden_layers=1,
               num_attention_heads=4, num_key_value_heads=4, intermediate_size=128,
               rms_norm_eps=1e-5, vocab_size=64, tie_word_embeddings=False)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    model = Model(ModelArgs(**cfg))
    w = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    w["model.norm.weight"] = np.full(64, 0.75, np.float32)
    base = "model.layers.0.mlp.up_proj"
    tq = tq_quantize_weight(w.pop(base + ".weight"))
    tq["bits"] = np.array([2], np.uint8)
    return w, {base + ".tq_" + key: val for key, val in tq.items()}


@pytest.mark.parametrize("layout", ["numbered", "single", "unindexed", "missing", "partial", "stale"])
@pytest.mark.parametrize("kind", ["jangtq", "mxtq", "vlm"])
def test_bundle_weights(bundle, tmp_path, kind, layout, monkeypatch):
    from mlx_lm.models.switch_layers import SwitchGLU
    from jang_tools.load_jangtq import load_jangtq_model
    from jang_tools.load_mxtq import load_mxtq_model

    # The loader installs a process-wide SwitchGLU patch.
    monkeypatch.setattr(SwitchGLU, "__call__", SwitchGLU.__call__)
    regular, tq = bundle
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    if layout in ("single", "unindexed"):
        first = second = "model.safetensors"
        save_file({**regular, **tq}, tmp_path / first)
    else:
        save_file(regular, tmp_path / first)
        if layout not in ("missing", "partial"):
            save_file(tq, tmp_path / second)
    if layout not in ("unindexed", "partial"):
        owners = {**dict.fromkeys(regular, first), **dict.fromkeys(tq, second)}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": owners}))
    load = load_jangtq_model if kind == "jangtq" else load_mxtq_model
    if kind == "vlm":
        from mlx_lm.models.llama import Model, ModelArgs
        from jang_tools import load_jangtq_vlm
        cfg = json.loads((tmp_path / "config.json").read_text())
        # Stand in for the processor and architecture, run the real VLM hydration.
        monkeypatch.setattr(load_jangtq_vlm, "_mlx_vlm_skeleton",
                            lambda path: (Model(ModelArgs(**cfg)), None, cfg, cfg))
        load = load_jangtq_vlm.load_jangtq_vlm_model
    if layout == "partial":
        with pytest.raises(ValueError, match="Incomplete"):
            load(tmp_path)
        return
    if layout == "missing":
        with pytest.raises(FileNotFoundError, match=second):
            load(tmp_path)
        return
    if layout == "stale":
        extra = "model-00003-of-00003.safetensors"
        save_file({"model.norm.weight": np.full(64, 7, np.float32)}, tmp_path / extra)
        if kind != "vlm":
            # MLX-LM reads every model*.safetensors while building the skeleton.
            with pytest.raises(ValueError, match=extra):
                load(tmp_path)
            return
    model, _ = load(tmp_path)
    np.testing.assert_array_equal(np.array(model.model.norm.weight), regular["model.norm.weight"])
    proj = model.model.layers[0].mlp.up_proj
    if kind != "mxtq":
        np.testing.assert_array_equal(np.array(proj.packed), tq["model.layers.0.mlp.up_proj.tq_packed"])
    else:
        import mlx.core as mx
        from jang_tools.load_mxtq import _dequant_tq
        packed = tq["model.layers.0.mlp.up_proj.tq_packed"]
        norms = tq["model.layers.0.mlp.up_proj.tq_norms"]
        want = mx.quantize(_dequant_tq(mx.array(packed), mx.array(norms), 2, 64), group_size=64, bits=2)
        np.testing.assert_array_equal(np.array(proj.weight), np.array(want[0]))
        scores = np.array(model(mx.array([[2, 4, 5]])))
        assert scores.shape == (1, 3, 64) and np.isfinite(scores).all()


@pytest.mark.parametrize("first_part", ["packed", "norms", "missing"])
def test_mxtq_split_projection(bundle, tmp_path, first_part):
    import mlx.core as mx
    from jang_tools.load_mxtq import load_mxtq_model

    regular, tq = bundle
    base = "model.layers.0.mlp.up_proj"
    config = tmp_path / "config.json"
    cfg = json.loads(config.read_text())
    cfg["quantization"] = {"group_size": 64, "bits": 2, base: {"bits": 2, "group_size": 64}}
    config.write_text(json.dumps(cfg))
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"

    def load(a, b):
        save_file(a, tmp_path / first)
        save_file(b, tmp_path / second)
        owners = {**dict.fromkeys(a, first), **dict.fromkeys(b, second)}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": owners}))
        return load_mxtq_model(tmp_path)[0]

    ids = mx.array([[2, 4, 5]])
    expected = np.array(load(regular, tq)(ids))
    if first_part == "missing":
        del tq[base + ".tq_norms"]
        with pytest.raises(ValueError, match="up_proj"):
            load(regular, tq)
    else:
        key = base + ".tq_" + first_part
        actual = load({**regular, key: tq.pop(key)}, tq)
        np.testing.assert_array_equal(np.array(actual(ids)), expected)


def test_mxtq_convert_and_prompt(tmp_path):
    import os
    import subprocess
    import sys

    mx = pytest.importorskip("mlx.core")
    glm = pytest.importorskip("mlx_lm.models.glm4_moe")
    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models
    from jang_tools.load_mxtq import load_mxtq_model

    # A multiple of 64 and 10 keeps the 3-bit shared projection unpadded.
    cfg = dict(model_type="glm4_moe", vocab_size=64, hidden_size=320,
               intermediate_size=640, moe_intermediate_size=320, num_hidden_layers=1,
               num_attention_heads=4, num_key_value_heads=2, n_routed_experts=2,
               n_shared_experts=1, num_experts_per_tok=1, head_dim=80,
               max_position_embeddings=256, norm_topk_prob=True, n_group=1, topk_group=1,
               routed_scaling_factor=1.0, first_k_dense_replace=0, rms_norm_eps=1e-5,
               rope_theta=10000.0, rope_scaling=None, use_qk_norm=False,
               tie_word_embeddings=False, attention_bias=False, partial_rotary_factor=1.0)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    model = glm.Model(glm.ModelArgs(**cfg))
    weights = {}
    for key, value in tree_flatten(model.parameters()):
        if ".switch_mlp." in key:
            for e, matrix in enumerate(value):
                weights[key.replace(".switch_mlp.", f".experts.{e}.")] = np.array(matrix, dtype=np.float16)
        else:
            weights[key] = np.array(value, dtype=np.float16)
    name = "model-00001-of-00001.safetensors"
    save_file(weights, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, name)}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "jang_tools.convert_mxtq"], check=True, timeout=60,
                   env={**os.environ, "JANG_SRC": str(tmp_path), "JANG_OUT": str(out)})
    loaded, _ = load_mxtq_model(out)
    scores = np.array(loaded(mx.array([[2, 4, 5]])))
    assert scores.shape == (1, 3, 64) and np.isfinite(scores).all()
    layer = loaded.model.layers[0]
    assert layer.mlp.switch_mlp.up_proj.bits == layer.mlp.shared_experts.up_proj.bits == 2
    assert layer.self_attn.q_proj.bits == 8


def test_strict_loader_uses_only_indexed_shards(tmp_path):
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from jang_tools.glm5_next.load import load_bundle
    from jang_tools.glm5_next.modeling import Glm5Args, Glm5NextForCausalLM

    cfg = dict(hidden_size=64, vocab_size=64, num_hidden_layers=1, num_attention_heads=2,
               layer_types=["full_attention"], q_lora_rank=64, kv_lora_rank=64,
               qk_nope_head_dim=32, v_head_dim=32, intermediate_size=128,
               n_routed_experts=2, num_experts_per_tok=1, moe_intermediate_size=64,
               quantization={"lm_head": {"bits": 4, "group_size": 64}})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    original = Glm5NextForCausalLM(Glm5Args.from_config(cfg))
    nn.quantize(original, group_size=64, bits=4, class_predicate=lambda p, m: p == "lm_head")
    weights = {k: np.array(v) for k, v in tree_flatten(original.parameters())}
    real = "model-00001-of-00001.safetensors"
    save_file(weights, tmp_path / real)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, real)}))
    ids = mx.array([[1, 4, 5]])
    expected = np.array(original(ids))
    np.testing.assert_array_equal(np.array(load_bundle(tmp_path)(ids)), expected)
    save_file({"model.norm.weight": np.full(64, 7, np.float32)}, tmp_path / "model-00002-of-00002.safetensors")
    np.testing.assert_array_equal(np.array(load_bundle(tmp_path)(ids)), expected)
