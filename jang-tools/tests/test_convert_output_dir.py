"""The pipeline must never overwrite its source or leave old shards next to new ones."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


def _model(root: Path) -> Path:
    src = root / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    save_file(
        {
            "model.layers.0.mlp.gate_proj.weight": rng.standard_normal((64, 128)).astype(np.float16),
            "model.layers.0.mlp.up_proj.weight": rng.standard_normal((64, 128)).astype(np.float16),
            "model.layers.0.mlp.down_proj.weight": rng.standard_normal((128, 64)).astype(np.float16),
        },
        str(src / "model-00001-of-00001.safetensors"),
    )
    return src


def test_source_directory_is_refused_and_untouched(tmp_path):
    src = _model(tmp_path)
    plan = plan_model_janght(src, mode="affine", target_bpw=4.5)
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    link = tmp_path / "link"
    link.symlink_to(src, target_is_directory=True)
    for out in (src, link):
        with pytest.raises(ValueError, match="source checkpoint"):
            convert_model_janght(src, out, plan, device="cpu")
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before


def test_second_run_does_not_mix_shards(tmp_path):
    src = _model(tmp_path)
    plan = plan_model_janght(src, mode="affine", target_bpw=4.5)
    out = tmp_path / "out"
    first = convert_model_janght(src, out, plan, device="cpu", shard_gib=1e-6)
    assert first["num_shards"] > 1
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError, match="already holds"):
        convert_model_janght(src, out, plan, device="cpu")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_existing_directory_without_weights_is_fine(tmp_path):
    src = _model(tmp_path)
    plan = plan_model_janght(src, mode="affine", target_bpw=4.5)
    out = tmp_path / "out"
    (out / ".staging_shards").mkdir(parents=True)  # left by an interrupted run
    (out / "notes.txt").write_text("keep me")
    assert convert_model_janght(src, out, plan, device="cpu")["num_shards"] == 1
    assert (out / "notes.txt").read_text() == "keep me"
