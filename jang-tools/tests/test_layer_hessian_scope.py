"""Per-layer H_L<layer>.npy files describe the MLP input and must not calibrate other projections."""
from __future__ import annotations

import json

import numpy as np
import torch
from safetensors.numpy import save_file

from jang_tools.pipeline.janght_builder import _load_stats_for_tensor, convert_model_janght, plan_model_janght

D = 128
P = "model.layers.0."
MLP_IN = ("mlp.gate_proj", "mlp.up_proj")
OTHER = ("mlp.down_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.gate_proj")


def _convert(root, name, hdir):
    out = root / name
    src = root / "src"
    if not src.exists():
        src.mkdir()
        (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": D, "num_hidden_layers": 1}))
        rng = np.random.default_rng(0)
        # Every width is D, so shape alone cannot tell the projections apart
        save_file(
            {f"{P}{m}.weight": rng.standard_normal((D, D)).astype(np.float16) for m in MLP_IN + OTHER},
            str(src / "model-00001-of-00001.safetensors"),
        )
    convert_model_janght(src, out, plan_model_janght(src, mode="affine", target_bpw=5), device="cpu", hessian_dir=hdir)
    from safetensors.numpy import load_file

    return load_file(str(out / "model-00001-of-00001.safetensors"))


def test_layer_hessian_only_changes_mlp_inputs(tmp_path):
    hdir = tmp_path / "h"
    hdir.mkdir()
    x = np.random.default_rng(1).standard_normal((512, D)) * np.linspace(0.05, 4.0, D)
    np.save(hdir / "H_L0.npy", (x.T @ x / 512).astype(np.float32))
    plain, calibrated = _convert(tmp_path, "plain", None), _convert(tmp_path, "cal", hdir)
    changed = {m for m in MLP_IN + OTHER if not np.array_equal(plain[f"{P}{m}.weight"], calibrated[f"{P}{m}.weight"])}
    assert changed == set(MLP_IN)


def test_shared_expert_inputs_and_per_module_files(tmp_path):
    np.save(tmp_path / "H_L0.npy", np.eye(D, dtype=np.float32))
    get = lambda mod, role: _load_stats_for_tensor(tmp_path, f"{P}{mod}.weight", f"{P}{mod}.weight", 0, 1, D, role=role)
    assert get("mlp.shared_expert.gate_proj", "shared_expert") is not None
    assert get("mlp.shared_expert.down_proj", "shared_expert") is None
    save_file({"H_q": np.eye(D, dtype=np.float32) * 3}, str(tmp_path / f"{P}self_attn.o_proj.safetensors"))
    assert torch.equal(get("self_attn.o_proj", "attn_o")[0].H_q, torch.eye(D) * 3)
