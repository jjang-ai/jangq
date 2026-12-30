"""Studio passes the same FP8 override for both FP8 encodings."""

import json
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file


def test_e5m2_matches_scaled_half_weights(tmp_path):
    key = "model.layers.0.mlp.up_proj.weight"
    values = torch.linspace(-3, 3, 256 * 128).reshape(256, 128).to(torch.float8_e5m2)
    scales = torch.tensor([[0.5], [2.0]])
    reference = values.float() * scales.repeat_interleave(128, dim=0)

    def pack(name, tensors, *options):
        src, out = tmp_path / name, tmp_path / (name + "-pack")
        src.mkdir()
        config = dict(model_type="llama", hidden_size=128, intermediate_size=256,
                      num_hidden_layers=1, num_attention_heads=4, vocab_size=128)
        if key + "_scale_inv" in tensors:
            config["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        (src / "config.json").write_text(json.dumps(config))
        save_file(tensors, src / "model.safetensors")
        subprocess.run([
            sys.executable, "-m", "jang_tools", "--progress=json", "--quiet-text",
            "convert", str(src), "-o", str(out), "-p", "JANG_4K", "-m", "mse", *options,
        ], check=True)
        files = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        return load_file(out / files[key])

    expected = pack("half", {key: reference.half()})
    fp8 = {key: values, key + "_scale_inv": scales}
    for actual in (pack("auto", fp8), pack("forced", fp8, "--force-dtype", "fp8")):
        for k in (key, key.replace(".weight", ".scales"), key.replace(".weight", ".biases")):
            assert torch.equal(actual[k], expected[k]), k
