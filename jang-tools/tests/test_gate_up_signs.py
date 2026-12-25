"""gate_proj and up_proj of one MLP carry the same ``jt_su``: runtimes rotate their input once, with the gate's."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file, save_file

from jang_tools.jangt.cuda_encode import dequant_jangt_matrix_torch
from jang_tools.pipeline.janght_builder import _build_dspark_jangt_sidecar, convert_model_janght

EXPERTS = range(2)
STYLES = {
    "dense": {p: [f"model.layers.0.mlp.{p}_proj"] for p in ("gate", "up", "down")},
    "experts": {p: [f"model.layers.0.mlp.experts.{e}.{p}_proj" for e in EXPERTS] for p in ("gate", "up", "down")},
}


@pytest.mark.parametrize("style", STYLES)
def test_converted_gate_and_up_share_signs(tmp_path, style):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    w = {f"{m}.weight": rng.standard_normal((128, 128)).astype(np.float16) for ms in STYLES[style].values() for m in ms}
    save_file(w, str(src / "model.safetensors"))
    convert_model_janght(src, out, {"tensor_specs": {k: {"mode": "jangt", "kbits": 3.0} for k in w}}, device="cpu")

    got: dict[str, np.ndarray] = {}
    for shard in out.glob("model-*.safetensors"):
        got.update(load_file(str(shard)))
    signs = {k.rsplit(".", 2)[-2]: v for k, v in got.items() if k.endswith(".jt_su")}
    np.testing.assert_array_equal(signs["gate_proj"], signs["up_proj"])

    # Decode up_proj the way a runtime does, with the gate's signs
    base = next(k[: -len(".jt_su")] for k in got if k.endswith("up_proj.jt_su"))
    enc = {
        "packed": got[base + ".jt_packed"][0],
        "scale": torch.from_numpy(got[base + ".jt_scale"][0]),
        "su": torch.from_numpy(signs["gate_proj"]),
        "kbits": 3.0,
    }
    ref = torch.from_numpy(w[STYLES[style]["up"][0] + ".weight"]).float()
    err = (dequant_jangt_matrix_torch(enc, 128) - ref).pow(2).sum() / ref.pow(2).sum()
    assert err < 0.05, float(err)


def test_drafter_sidecar_shares_signs(tmp_path):
    rng = np.random.default_rng(1)
    w = {f"mtp.0.ffn.experts.{e}.{p}.weight": torch.from_numpy(rng.standard_normal((64, 128)).astype(np.float32))
         for e in EXPERTS for p in ("w1", "w3")}
    _build_dspark_jangt_sidecar(
        dspark_keys=list(w), meta={k: {"shape": (64, 128)} for k in w}, load_raw_fn=w.__getitem__,
        odir=tmp_path, dspark_kbits=2.0, page_align=0, dev=torch.device("cpu"),
    )
    got = load_file(str(tmp_path / "dspark" / "dspark.safetensors"))
    np.testing.assert_array_equal(got["mtp.0.ffn.experts.gate_proj.jt_su"], got["mtp.0.ffn.experts.up_proj.jt_su"])
