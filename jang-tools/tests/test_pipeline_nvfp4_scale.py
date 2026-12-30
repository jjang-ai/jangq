"""Check the two NVFP4 global scale conventions through the universal converter."""
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


@pytest.mark.parametrize("field", ["weight_scale_2", "weight_global_scale"])
def test_nvfp4_expert_scales(tmp_path, field):
    src, dst = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({
        "model_type": "glm_moe_dsa", "hidden_size": 128, "num_hidden_layers": 4,
        "n_routed_experts": 3, "moe_intermediate_size": 64,
    }))
    codes, scales, expected = {}, {}, {}
    for expert, factor in enumerate((0.125, 0.25, 0.5)):
        base = f"model.language_model.layers.3.mlp.experts.{expert}.gate_proj"
        # E2M1 low nibble +1, high nibble -1. Change the block scale by row and group.
        codes[base + ".weight"] = torch.full((64, 64), 0xA2, dtype=torch.uint8)
        block = (1 + torch.arange(64)[:, None] % 3) * torch.tensor([1., 2.]).repeat_interleave(4)
        scales[base + ".weight_scale"] = block.to(torch.float8_e4m3fn)
        scales[base + "." + field] = torch.tensor([factor if field == "weight_scale_2" else 1 / factor])
        scales[base + ".input_scale"] = torch.tensor([8.])
        expected[base] = block.repeat_interleave(16, dim=1) * factor * torch.tensor([1., -1.]).repeat(64)
    save_file(codes, src / "weights.safetensors")
    save_file(scales, src / "scales.safetensors")
    plan = plan_model_janght(src, mode="affine", target_bpw=4.0, component_overrides={"gate_up_spec": "affine:4"})
    convert_model_janght(src, dst, plan, device="cpu")
    out = {}
    for shard in dst.glob("model-*.safetensors"):
        out.update(load_file(shard))
    for base, want in expected.items():
        words = out[base + ".weight"].long()
        q = ((words[..., None] >> (4 * torch.arange(8))) & 15).flatten(1)
        s, b = (out[base + suffix].float().repeat_interleave(64, dim=1) for suffix in (".scales", ".biases"))
        torch.testing.assert_close(q * s + b, want, rtol=0.01, atol=0)
        assert base + "." + field not in out
