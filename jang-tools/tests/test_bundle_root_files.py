"""Bundles keep the source's licence, notice, chat template and added-token files."""
from __future__ import annotations

import json

import numpy as np
from safetensors.numpy import save_file

from jang_tools.pipeline.janght_builder import convert_model_janght, plan_model_janght


def test_licence_and_template_files_are_copied(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1}))
    save_file({"model.layers.0.mlp.gate_proj.weight": np.ones((64, 128), np.float16)}, str(src / "model.safetensors"))
    wanted = {"LICENSE", "LICENSE.txt", "License-Model.md", "NOTICE", "NOTICE.txt", "chat_template.json", "added_tokens.json"}
    for name in wanted | {"noticeboard.txt", "training_args.bin"}:
        (src / name).write_text(name)

    convert_model_janght(src, out, plan_model_janght(src, mode="affine", target_bpw=4.5), device="cpu")

    copied = {p.name for p in out.iterdir()}
    assert wanted <= copied
    assert not copied & {"noticeboard.txt", "training_args.bin"}
    assert all((out / name).read_text() == name for name in wanted)
