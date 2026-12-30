"""A partial final FP8 block does not shrink the preceding blocks."""

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from jang_tools.convert import convert_model
from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


@pytest.mark.parametrize("size,block", [(256, 128), (192, 128), (192, 96)])
@pytest.mark.parametrize("pipeline", ["classic", "janght"])
def test_fp8_block_edges(tmp_path, size, block, pipeline):
    key = "model.layers.0.mlp.up_proj.weight"
    w = torch.tensor([1., -1.]).repeat(size, size // 2)
    scales = torch.tensor([[1., 2.], [4., 8.]])
    idx = torch.arange(size) // block
    reference = w * scales[idx[:, None], idx]

    def pack(name, tensors, **extra):
        src, out = tmp_path / name, tmp_path / (name + "_out")
        src.mkdir()
        cfg = dict(model_type="llama", hidden_size=size, intermediate_size=size,
                   num_hidden_layers=1, num_attention_heads=4, vocab_size=128, **extra)
        (src / "config.json").write_text(json.dumps(cfg))
        save_file(tensors, src / "model.safetensors")
        if pipeline == "classic":
            pytest.importorskip("mlx.core")
            from jang_tools.calibrate import calibrate_from_weights
            stats = calibrate_from_weights(src, output_path=tmp_path / (name + ".safetensors"))
            convert_model(src, out, profile="JANG_4M", quantization_method="rtn")
        else:
            plan = plan_model_janght(src, mode="affine", target_bpw=4.5,
                                     component_overrides={"gate_up_spec": "affine:4:64"})
            convert_model_janght(src, out, plan, device="cpu", use_mse_clip=False)
        index = json.loads((out / "model.safetensors.index.json").read_text())
        packed = {k: load_file(out / f)[k] for k, f in index["weight_map"].items()}
        if pipeline == "classic":
            packed.update({k: torch.from_numpy(v) for k, v in stats.items()})
        return packed

    expected = pack("half", {key: reference.half()})
    actual = pack("fp8", {key: w.to(torch.float8_e4m3fn), key + "_scale_inv": scales},
                  quantization_config={"quant_method": "fp8", "weight_block_size": [block, block]})
    assert actual.keys() == expected.keys() and key in actual
    for k in expected:
        assert torch.equal(expected[k], actual[k]), k
