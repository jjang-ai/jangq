"""With --hadamard, GPTQ must use the Hessian of the rotated inputs, not of the original ones."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from safetensors.torch import save_file  # noqa: E402

from jang_tools.convert import convert_model  # noqa: E402
from jang_tools.turboquant.rotation import generate_random_signs, hadamard_rotate, rotate_hessian  # noqa: E402

DIM = 128


@pytest.mark.parametrize("dim", [128, 192])
def test_rotated_hessian_is_the_hessian_of_rotated_inputs(dim):
    x = np.random.default_rng(0).standard_normal((512, dim)).astype(np.float32)
    signs = generate_random_signs(dim, seed=42)
    rotated = np.array(hadamard_rotate(mx.array(x), signs))
    np.testing.assert_allclose(rotate_hessian(x.T @ x, signs), rotated.T @ rotated, atol=1e-2)


def _output_error(src, out, weights, x, **kwargs):
    """Relative output error of the 3-bit MLP layers of a model converted with rotation."""
    convert_model(
        model_path=str(src),
        output_path=str(out),
        profile="JANG_3M",
        calibration_method="weights",
        quantization_method="rtn",
        hadamard=True,
        **kwargs,
    )
    packed = {}
    for shard in out.glob("model-*.safetensors"):
        packed.update(mx.load(str(shard)))
    x_rotated = np.array(hadamard_rotate(mx.array(x), generate_random_signs(DIM, seed=42)))
    errors = []
    for name in (f"model.layers.0.mlp.{p}_proj" for p in ("gate", "up", "down")):
        q, s, b = (packed[f"{name}.{k}"] for k in ("weight", "scales", "biases"))
        assert q.shape[-1] == DIM * 3 // 32
        w = np.array(mx.dequantize(q, s, b, group_size=DIM // s.shape[-1], bits=3).astype(mx.float32))
        want = x @ weights[f"{name}.weight"].numpy().T
        errors.append(np.linalg.norm(x_rotated @ w.T - want) / np.linalg.norm(want))
    return float(np.mean(errors))


def test_hessian_lowers_the_error_of_a_rotated_model(tmp_path):
    src, hessians = tmp_path / "src", tmp_path / "hessians"
    src.mkdir()
    hessians.mkdir()
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": DIM,
                "intermediate_size": DIM,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 256,
            }
        )
    )
    (src / "tokenizer_config.json").write_text("{}")
    g = torch.Generator().manual_seed(0)
    shapes = {
        "model.embed_tokens": (256, DIM),
        "lm_head": (256, DIM),
        **{f"model.layers.0.self_attn.{p}_proj": (DIM, DIM) for p in "qkvo"},
        **{f"model.layers.0.mlp.{p}_proj": (DIM, DIM) for p in ("gate", "up", "down")},
    }
    weights = {f"{k}.weight": torch.randn(v, generator=g) for k, v in shapes.items()}
    save_file(weights, str(src / "model.safetensors"))

    # Correlated inputs: 24 directions carry nearly all of the energy.
    rng = np.random.default_rng(0)
    mix = rng.standard_normal((DIM, 24)) @ rng.standard_normal((24, DIM)) / 10
    x = (rng.standard_normal((2048, DIM)) @ mix + 0.1 * rng.standard_normal((2048, DIM))).astype(np.float32)
    np.save(hessians / "H_L0.npy", x.T @ x / len(x))

    plain = _output_error(src, tmp_path / "plain", weights, x)
    with_hessian = _output_error(src, tmp_path / "gptq", weights, x, gptq_hessian_dir=str(hessians))
    assert with_hessian < 0.6 * plain
