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


@pytest.mark.parametrize("linked", [False, True])
def test_jangt_replaces_preserved_split_draft(tmp_path, linked):
    first, second, out = (tmp_path / name for name in ("first", "second", "out"))
    for src in (first, second):
        src.mkdir()
        (src / "config.json").write_text(json.dumps(dict(
            model_type="deepseek_v41", hidden_size=128, num_hidden_layers=1, dspark_n_routed_experts=1)))
    main = {"embed.weight": torch.ones(32, 128)}
    save_file(main, first / "model.safetensors")
    draft = first / "dspark"
    draft.mkdir()
    torch.manual_seed(1)
    old = {}
    _fp8(old, "mtp.0.main_proj", 64, 128)
    weight, scale = "mtp.0.main_proj.weight", "mtp.0.main_proj.scale"
    index = "model.safetensors.index.json"
    shards = {weight: "one.safetensors", scale: "two.safetensors"}
    for key, name in shards.items():
        save_file({key: old[key]}, draft / name)
    (draft / index).write_text(json.dumps({"weight_map": shards}))
    before = {p.name: p.read_bytes() for p in draft.iterdir()}
    convert_model_janght(first, out, plan_model_janght(first, target_bpw=4.5), device="cpu")
    saved = out / "dspark"
    assert json.loads((saved / index).read_text())["weight_map"] == shards

    # Reuse the folder after moving the main shards elsewhere. The draft is still there.
    for path in out.glob("model-*.safetensors"):
        path.rename(tmp_path / path.name)
    if linked:
        saved.rename(tmp_path / "copy")
        saved.symlink_to(draft, target_is_directory=True)
    new = dict(main)
    _fp8(new, "mtp.0.main_proj", 64, 128)
    new["mtp.0.ffn.experts.0.w1.weight"] = torch.randn(128, 128, dtype=torch.bfloat16)
    save_file(new, second / "model.safetensors")
    convert_model_janght(second, out, plan_model_janght(second, target_bpw=4.5), device="cpu", dspark_mode="jangt")

    # The packer reads an index in preference to the new single file.
    assert (saved / index).exists() is linked
    got = _read(saved / "dspark.safetensors")
    assert torch.equal(got[weight].view(torch.uint8), new[weight].view(torch.uint8))
    assert "mtp.0.ffn.experts.gate_proj.jt_packed" in got
    assert {name: (draft / name).read_bytes() for name in before} == before


@pytest.mark.parametrize("use_mse_clip", [True, False])
def test_stacked_experts_keep_bfloat16_scales(use_mse_clip):
    from jang_tools.pipeline.janght_builder import encode_tensor_affine_torch

    w = torch.randn(3, 64, 128, generator=torch.Generator().manual_seed(0)) * 0.02
    _, scales, biases, _ = encode_tensor_affine_torch(
        w, bits=4, use_mse_clip=use_mse_clip, scale_dtype=torch.bfloat16
    )
    for a in map(torch.from_numpy, (scales, biases)):
        assert a.dtype == torch.float32 and torch.equal(a, a.to(torch.bfloat16).float())
