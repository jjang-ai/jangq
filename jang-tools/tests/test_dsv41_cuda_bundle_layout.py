"""A DeepSeek-V4.1 bundle must use the tensor names and dtypes janght-cuda's loader binds."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors import safe_open
from safetensors.torch import save_file

from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


def _fp8(t, base, rows, cols):
    # Native 1214 dense FP8 has one E8M0 scale per 32x32 block, i.e. [rows/32, cols/32].
    t[base + ".weight"] = torch.randn(rows, cols).to(torch.float8_e4m3fn)
    t[base + ".scale"] = torch.randint(110, 125, (rows // 32, cols // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)


def _read(path):
    with safe_open(str(path), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def test_dsv41_bundle_matches_cuda_loader(tmp_path: Path):
    torch.manual_seed(0)
    D, src, out = 128, tmp_path / "src", tmp_path / "out"
    src.mkdir()
    bf16 = [
        "layers.2.ffn.gate.weight", "layers.2.attn.compressor.wkv.weight", "layers.2.attn.compressor.wgate.weight",
        "layers.2.attn.indexer.wk.weight", "layers.2.attn.indexer.weights_proj.weight",
        "layers.1.engram.q_weight", "layers.1.engram.k_weight",
    ]
    affine = ["embed", "head", "aligner.w1", "vision.blocks.0.mlp.w1"]
    fp8 = ["layers.2.attn.wq_a", "layers.2.attn.wo_b", "layers.2.attn.indexer.wq_b",
           "layers.2.ffn.shared_experts.w1", "layers.1.engram.wkv"]
    t = {k: (torch.randn(8, D) * 0.02).to(torch.bfloat16) for k in bf16}
    t.update({k + ".weight": (torch.randn(8, D) * 0.02).to(torch.bfloat16) for k in affine})
    t.update({f"layers.2.hc_{p}_fn": torch.randn(24, D) for p in ("attn", "ffn")})
    for k in [*fp8, "mtp.0.main_proj"]:
        _fp8(t, k, 64, D)
    save_file(t, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "text_config": {
        "model_type": "deepseek_v41", "hidden_size": D, "num_hidden_layers": 40, "n_routed_experts": 384,
        "dspark_n_routed_experts": 128, "engram_layer_ids": [1, 14],
        "quantization_config": {"quant_method": "fp8"}}}))

    convert_model_janght(src, out, plan_model_janght(src, target_bpw=8.0), device="cpu")
    got = {}
    for shard in out.glob("model-*.safetensors"):
        got.update(_read(shard))

    for k in [*bf16, "layers.2.hc_attn_fn", "layers.2.hc_ffn_fn"]:
        assert got[k].dtype == t[k].dtype and torch.equal(got[k], t[k]), k
    for k in fp8:
        assert got[k + ".weight"].dtype == torch.float8_e4m3fn, k
        per_row = t[k + ".scale"].view(torch.uint8).repeat_interleave(32, dim=0)
        assert torch.equal(got[k + ".scales"].view(torch.uint8), per_row), k
    for k in affine:
        assert got[k + ".scales"].dtype == got[k + ".biases"].dtype == torch.bfloat16, k
        assert got[k + ".weight"].shape[1] * 32 // D in (6, 8), k
    assert _read(out / "dspark" / "dspark.safetensors")["mtp.0.main_proj.scales"].shape == (64, D // 32)


@pytest.mark.parametrize("use_mse_clip", [True, False])
def test_stacked_experts_keep_bfloat16_scales(use_mse_clip):
    from jang_tools.pipeline.janght_builder import encode_tensor_affine_torch

    w = torch.randn(3, 64, 128, generator=torch.Generator().manual_seed(0)) * 0.02
    _, scales, biases, _ = encode_tensor_affine_torch(
        w, bits=4, use_mse_clip=use_mse_clip, scale_dtype=torch.bfloat16
    )
    for a in map(torch.from_numpy, (scales, biases)):
        assert a.dtype == torch.float32 and torch.equal(a, a.to(torch.bfloat16).float())


@pytest.mark.parametrize("indexed", [False, True])
def test_external_dspark_jangt(tmp_path, indexed):
    src, draft, out = (tmp_path / name for name in ("src", "dspark", "out"))
    src.mkdir()
    draft.mkdir()
    (src / "config.json").write_text(json.dumps(dict(
        model_type="deepseek_v4", hidden_size=128, num_hidden_layers=1, dspark_n_routed_experts=4)))
    save_file({"embed.weight": torch.ones(32, 128)}, src / "model.safetensors")
    plan = plan_model_janght(src, target_bpw=4.5)
    rng = torch.Generator().manual_seed(7)
    prefix = "mtp.0.ffn.experts"
    weights = {f"{prefix}.{i}.{proj}.weight": torch.randn(128, 128, dtype=torch.bfloat16, generator=rng)
               for i in range(4) for proj in ("w1", "w2", "w3")}
    weights["mtp.0.norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
    _fp8(weights, "mtp.0.main_proj", 64, 128)
    if indexed:
        # One shard shares its name with the main checkpoint.
        files = {k: ("model.safetensors" if i % 2 else "other.safetensors") for i, k in enumerate(weights)}
        (draft / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
        for name in set(files.values()):
            save_file({k: weights[k] for k in files if files[k] == name}, draft / name)
    else:
        save_file(weights, draft / "dspark.safetensors")

    result = convert_model_janght(src, out, plan, device="cpu", dspark_path=draft, dspark_mode="jangt", dspark_kbits=2)
    assert result["sidecars"] == ["dspark"]
    saved = _read(out / "dspark" / "dspark.safetensors")
    assert sum(k.endswith(".jt_packed") for k in saved) == 3
    assert not any(k.startswith(prefix) and k.endswith(".weight") for k in saved)
    assert not (out / "dspark" / "model.safetensors.index.json").exists()
    assert torch.equal(saved["mtp.0.norm.weight"], weights["mtp.0.norm.weight"])
    assert saved["mtp.0.main_proj.scales"].shape == (64, 4)
    cfg = json.loads((out / "dspark" / "dspark_config.json").read_text())
    root = json.loads((out / "config.json").read_text())
    for proj in ("gate_proj", "up_proj", "down_proj"):
        base = f"{prefix}.{proj}"
        assert saved[base + ".jt_packed"].shape[:2] == (4, 128)
        assert cfg["quantization"][base]["kbits"] == 2
        assert root["quantization"][base] == cfg["quantization"][base]

    # Converting directly over the external draft would destroy the source weights.
    with pytest.raises(ValueError, match="overwritten"):
        convert_model_janght(src, draft.parent, plan, device="cpu", dspark_path=draft, dspark_mode="jangt")


def test_external_dspark_jangt_rejects_unsupported_draft(tmp_path):
    src = tmp_path / "src"
    draft = src / "dspark"
    draft.mkdir(parents=True)
    (src / "config.json").write_text(json.dumps(dict(model_type="deepseek_v4", hidden_size=128, num_hidden_layers=1)))
    save_file({"embed.weight": torch.ones(32, 128)}, src / "model.safetensors")
    save_file({"mtp.0.ffn.experts.gate_proj.weight": torch.ones(4, 128, 128)}, draft / "dspark.safetensors")
    plan = plan_model_janght(src, target_bpw=4.5)
    with pytest.raises(ValueError, match="--dspark-mode jangt"):
        convert_model_janght(src, tmp_path / "out", plan, device="cpu", dspark_mode="jangt")
    assert not list((tmp_path / "out").glob("*.safetensors"))


def _source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(dict(model_type="deepseek_v4", hidden_size=128, num_hidden_layers=1)))
    save_file({"embed.weight": torch.ones(32, 128)}, src / "model.safetensors")
    return src, plan_model_janght(src, target_bpw=4.5)


@pytest.mark.parametrize("name", ["attn.wq_a", "attn.wo_a", "ffn.shared_experts.w2", "main_proj"])
def test_external_dspark_jangt_needs_fp8_projections(tmp_path, name):
    # The draft loader has no format for a BF16 projection in a JANGT bundle.
    src, plan = _source(tmp_path)
    draft = tmp_path / "dspark"
    draft.mkdir()
    weights = {f"mtp.0.ffn.experts.0.{proj}.weight": torch.ones(128, 128) for proj in ("w1", "w2", "w3")}
    weights[f"mtp.0.{name}.weight"] = torch.ones(64, 128, dtype=torch.bfloat16)
    save_file(weights, draft / "dspark.safetensors")
    with pytest.raises(ValueError, match=f"FP8 weights for mtp.0.{name}"):
        convert_model_janght(src, tmp_path / "out", plan, device="cpu", dspark_path=draft, dspark_mode="jangt")
    assert not list((tmp_path / "out").glob("**/*.safetensors"))


@pytest.mark.parametrize("field, stored", [("weight_global_scale", 64.0), ("weight_scale_2", 1 / 64)])
def test_external_dspark_jangt_applies_nvfp4_global_scale(tmp_path, field, stored):
    src, plan = _source(tmp_path)
    rng = torch.Generator().manual_seed(3)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    nvfp4, plain = {}, {}
    for proj in ("w1", "w2", "w3"):
        base = f"mtp.0.ffn.experts.0.{proj}"
        codes = torch.randint(0, 16, (128, 128), generator=rng)
        scale = torch.tensor([0.5, 1.0, 2.0, 4.0])[torch.randint(0, 4, (128, 8), generator=rng)]
        nvfp4[base + ".weight_packed"] = (codes[:, 0::2] | codes[:, 1::2] << 4).to(torch.uint8)
        nvfp4[base + ".weight_scale"] = scale.to(torch.float8_e4m3fn)
        nvfp4[f"{base}.{field}"] = torch.tensor([stored])
        plain[base + ".weight"] = values[codes] * scale.repeat_interleave(16, dim=1) / 64
    packed = []
    for name, weights in (("nvfp4", nvfp4), ("plain", plain)):
        draft, out = tmp_path / name, tmp_path / f"out-{name}"
        draft.mkdir()
        save_file(weights, draft / "dspark.safetensors")
        convert_model_janght(src, out, plan, device="cpu", dspark_path=draft, dspark_mode="jangt")
        packed.append(_read(out / "dspark" / "dspark.safetensors"))
    assert packed[0].keys() >= packed[1].keys()
    for key, value in packed[1].items():
        assert torch.equal(packed[0][key], value), key
