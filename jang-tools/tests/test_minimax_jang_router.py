"""The MiniMax gate sees the same post-attention norm as the experts."""
import json
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


@pytest.mark.parametrize("awq", [False, True])
def test_router_after_norm_fold(tmp_path, monkeypatch, awq):
    pytest.importorskip("mlx.core")
    from jang_tools.convert_minimax_jang import main

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    cfg = dict(model_type="minimax_m2", num_hidden_layers=1, num_local_experts=16,
               num_experts_per_tok=8, hidden_size=256, intermediate_size=128,
               vocab_size=128, tie_word_embeddings=False)
    (src / "config.json").write_text(json.dumps(cfg))
    layer = "model.layers.0."
    moe = layer + "block_sparse_moe."
    gate = moe + "gate.weight"
    bias = moe + "e_score_correction_bias"
    norm = layer + "post_attention_layernorm.weight"
    rng = np.random.default_rng(1)

    def matrix(rows, cols):
        return rng.standard_normal((rows, cols), dtype=np.float32) / 16

    weights = {"model.embed_tokens.weight": matrix(128, 256), "lm_head.weight": matrix(128, 256),
               "model.norm.weight": np.ones(256, np.float32),
               layer + "input_layernorm.weight": np.ones(256, np.float32),
               norm: np.ones(256, np.float32), gate: np.eye(16, 256, dtype=np.float32),
               bias: np.arange(16, dtype=np.float32) / 1024}
    for proj, dims in {"q": (512, 256), "k": (128, 256), "v": (128, 256), "o": (256, 512)}.items():
        weights[layer + f"self_attn.{proj}_proj.weight"] = matrix(*dims)
    for e in range(16):
        for proj, dims in {"w1": (128, 256), "w2": (256, 128), "w3": (128, 256)}.items():
            weights[moe + f"experts.{e}.{proj}.weight"] = matrix(*dims)
    name = "model-00000-of-00001.safetensors"
    save_file(weights, src / name)
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(weights, name)}))
    scale = np.ones(256, np.float32)
    scale[0], scale[10] = 4, 2
    path = tmp_path / "awq.safetensors"
    save_file({moe + "input_scale": scale}, path)
    flags = ["--awq", str(path)] if awq else ["--no-awq"]
    monkeypatch.setattr(sys, "argv", ["convert", "--src", str(src), "--out", str(out), *flags])
    main()

    pack = load_file(out / "model-00001-of-00001.safetensors")
    np.testing.assert_array_equal(pack[norm], weights[norm] / scale if awq else weights[norm])
    # Seven clear winners. The eighth depends on the two competing channels.
    x = np.ones(256, np.float32)
    x[:9] = [1, .5, 2, 2, 2, 2, 2, 2, 2]
    x[9:16] = -1

    def scores(tensors):
        logits = tensors[gate] @ (x * tensors[norm])
        return 1 / (1 + np.exp(-logits)) + tensors[bias]

    actual, expected = scores(pack), scores(weights)
    np.testing.assert_array_equal(actual.argsort()[-8:], expected.argsort()[-8:])
    np.testing.assert_allclose(actual, expected)
