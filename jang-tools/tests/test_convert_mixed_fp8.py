"""Forcing FP8 on a checkpoint with a wider embedding."""

import json
import sys

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from jang_tools import __main__ as cli


@pytest.mark.parametrize("dtype, raw_bytes", [(torch.float16, False), (torch.bfloat16, True)])
def test_force_fp8_mixed_weights(tmp_path, monkeypatch, dtype, raw_bytes):
    embed = "model.embed_tokens.weight"
    proj = "model.layers.0.mlp.up_proj.weight"
    values = torch.linspace(-3, 3, 256 * 128).reshape(256, 128).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.5], [2.0]])
    embedding = torch.linspace(-1, 1, 128 * 128).reshape(128, 128).to(dtype)

    def pack(name, tensors, *flags):
        src, out = tmp_path / name, tmp_path / (name + "-pack")
        src.mkdir()
        config = dict(model_type="llama", hidden_size=128, intermediate_size=256,
                      num_hidden_layers=1, num_attention_heads=4, vocab_size=128)
        if flags:
            config["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        (src / "config.json").write_text(json.dumps(config))
        save_file(tensors, src / "model.safetensors")
        monkeypatch.setattr(sys, "argv", ["jang", "--progress=json", "--quiet-text",
                            "convert", str(src), "-o", str(out), "-p", "JANG_4K", *flags])
        cli.main()
        files = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        return {k: load_file(out / f)[k] for k, f in files.items()}

    reference = (values.float() * scales.repeat_interleave(128, dim=0)).half()
    expected = pack("half", {embed: embedding.half(), proj: reference})
    actual = pack("mixed", {embed: embedding, proj + "_scale_inv": scales,
                           proj: values.view(torch.uint8) if raw_bytes else values},
                  "--force-dtype", "fp8")
    assert {embed, proj} <= actual.keys()
    assert actual.keys() == expected.keys()
    for key in expected:
        assert torch.equal(actual[key], expected[key]), key
