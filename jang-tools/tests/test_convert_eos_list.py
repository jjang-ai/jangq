"""Qwen3.5-family sources may list several eos ids; that must not stop the conversion at its last step."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mlx.core")

from safetensors.torch import save_file  # noqa: E402

from jang_tools.convert import convert_model  # noqa: E402


@pytest.mark.parametrize(
    "source, expected",
    [(248044, 248046), (248046, 248046), ([248046, 248044], [248046, 248046]), ([7, 248044], [7, 248046])],
)
def test_eos_ids_are_fixed_in_every_config(tmp_path, source, expected):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    text = {
        "model_type": "qwen3_5",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 256,
        "eos_token_id": source,
    }
    (src / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": text, "eos_token_id": source})
    )
    (src / "tokenizer_config.json").write_text(json.dumps({"eos_token_id": source}))
    (src / "generation_config.json").write_text(json.dumps({"eos_token_id": source}))
    g = torch.Generator().manual_seed(0)
    shapes = {
        "embed_tokens": (256, 128),
        **{f"layers.0.self_attn.{p}_proj": (128, 128) for p in "qkvo"},
        "layers.0.mlp.gate_proj": (256, 128),
        "layers.0.mlp.up_proj": (256, 128),
        "layers.0.mlp.down_proj": (128, 256),
    }
    tensors = {f"model.language_model.{k}.weight": torch.randn(v, generator=g) for k, v in shapes.items()}
    save_file(tensors, str(src / "model.safetensors"))

    convert_model(
        model_path=str(src),
        output_path=str(out),
        profile="JANG_4M",
        calibration_method="weights",
        quantization_method="rtn",
    )

    config = json.loads((out / "config.json").read_text())
    assert config["eos_token_id"] == config["text_config"]["eos_token_id"] == expected
    for name in ("tokenizer_config.json", "generation_config.json"):
        assert json.loads((out / name).read_text())["eos_token_id"] == expected
