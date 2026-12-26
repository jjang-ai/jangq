"""Calibration that cannot be used must stop the run; partial calibration must be reported."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from jang_tools.pipeline import janght_builder
from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght

D, I, E = 128, 256, 2
MLP = "model.layers.0.mlp"


def _model(root: Path, *, moe: bool = False) -> tuple[Path, dict]:
    src = root / "src"
    src.mkdir()
    cfg = {"model_type": "llama", "hidden_size": D, "num_hidden_layers": 1}
    if moe:
        cfg.update(model_type="mixtral", num_local_experts=E, num_experts_per_tok=1)
    (src / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(0)
    prefixes = [f"{MLP}.experts.{e}" for e in range(E)] if moe else [MLP]
    tensors = {}
    for p in prefixes:
        tensors[f"{p}.gate_proj.weight"] = rng.standard_normal((I, D)).astype(np.float16)
        tensors[f"{p}.up_proj.weight"] = rng.standard_normal((I, D)).astype(np.float16)
        tensors[f"{p}.down_proj.weight"] = rng.standard_normal((D, I)).astype(np.float16)
    save_file(tensors, str(src / "model-00001-of-00001.safetensors"))
    mode, bpw = ("jangh", 2.2) if moe else ("affine", 4.5)
    return src, plan_model_janght(src, mode=mode, target_bpw=bpw)


def _hess(path: Path, width: int, name: str = "H_q", experts: int = 0) -> None:
    path.parent.mkdir(exist_ok=True)
    h = np.eye(width, dtype=np.float32)
    save_file({name: np.stack([h] * experts) if experts else h}, str(path))


def _fails_before_encoding(monkeypatch, src, out, plan, hdir, exc, match):
    def _no_encode(*_a, **_k):
        raise AssertionError("encoding started before calibration was checked")

    monkeypatch.setattr(janght_builder, "encode_tensor_affine_torch", _no_encode)
    monkeypatch.setattr(janght_builder, "encode_tensor_jangh_torch", _no_encode)
    with pytest.raises(exc, match=match):
        convert_model_janght(src, out, plan, device="cpu", hessian_dir=hdir)


def test_missing_directory(tmp_path, monkeypatch):
    src, plan = _model(tmp_path)
    _fails_before_encoding(monkeypatch, src, tmp_path / "out", plan, tmp_path / "nope", FileNotFoundError, "not found")


def test_names_that_match_nothing(tmp_path, monkeypatch):
    src, plan = _model(tmp_path)
    _hess(tmp_path / "h" / "layer0_gate.safetensors", D)
    _fails_before_encoding(monkeypatch, src, tmp_path / "out", plan, tmp_path / "h", ValueError, "nothing would be calibrated")


def test_wrong_shape_and_missing_tensor(tmp_path, monkeypatch):
    src, plan = _model(tmp_path)
    _hess(tmp_path / "h" / f"{MLP}.down_proj.safetensors", D)  # needs I
    _fails_before_encoding(monkeypatch, src, tmp_path / "out", plan, tmp_path / "h", ValueError, "does not fit")
    _hess(tmp_path / "h2" / f"{MLP}.down_proj.safetensors", I, name="triu")
    _fails_before_encoding(monkeypatch, src, tmp_path / "out", plan, tmp_path / "h2", ValueError, "no 'H_q' or 'H'")


def test_partial_calibration_is_reported(tmp_path):
    src, plan = _model(tmp_path)
    _hess(tmp_path / "h" / f"{MLP}.gate_proj.safetensors", D)
    res = convert_model_janght(src, tmp_path / "out", plan, device="cpu", hessian_dir=tmp_path / "h")
    assert res["calibrated_modules"] == 1
    assert res["uncalibrated_modules"] == [f"{MLP}.down_proj", f"{MLP}.up_proj"]


def test_stacked_experts_and_layer_files(tmp_path):
    src, plan = _model(tmp_path, moe=True)
    _hess(tmp_path / "h" / f"{MLP}.experts.down_proj.safetensors", I, experts=E)
    np.save(tmp_path / "h" / "H_L0.npy", np.eye(D, dtype=np.float32))
    res = convert_model_janght(src, tmp_path / "out", plan, device="cpu", hessian_dir=tmp_path / "h")
    assert res["calibrated_modules"] == 3 and res["uncalibrated_modules"] == []


def test_no_calibration_requested(tmp_path):
    src, plan = _model(tmp_path)
    res = convert_model_janght(src, tmp_path / "out", plan, device="cpu")
    assert res["calibrated_modules"] == 0 and res["uncalibrated_modules"] == []
