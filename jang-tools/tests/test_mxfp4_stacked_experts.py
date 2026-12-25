"""Native MXFP4 experts stored as one [E, N, K] tensor must survive the mxfp4_i8 path."""
from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.pipeline.fp4_int8_codec import E2M1_FLOAT, _unpack_nibbles, dequant_mxfp4_int8_direct
from jang_tools.pipeline.int8_prefill_eval import audit_bundle_mac_int8
from jang_tools.pipeline.janght_builder import convert_model_janght, read_checkpoint_headers

N, K = 64, 256


@pytest.mark.parametrize("lead", [(N,), (3, N)])
def test_mxfp4_int8_direct(tmp_path, lead):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "mixtral", "num_local_experts": 3, "hidden_size": K, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 256, (*lead, K // 2), dtype=np.uint8)
    exps = rng.integers(118, 122, (*lead, K // 32), dtype=np.uint8)  # within 3 steps: exact
    base = "model.layers.0.mlp.switch_mlp.gate_proj"
    save_file({f"{base}.weight": codes, f"{base}.weight_scale": exps}, str(src / "model-00001-of-00001.safetensors"))
    assert read_checkpoint_headers(src)[0][f"{base}.weight"]["native_format"] == "mxfp4"

    out = tmp_path / "out"
    plan = {"tensor_specs": {f"{base}.weight": {"mode": "mxfp4_i8"}}, "resident_bf16_params": codes.size * 2}
    convert_model_janght(src, out, plan, device="cpu")
    t = load_file(str(out / "model-00001-of-00001.safetensors"))
    packed, shifts, scale = (t[f"{base}.{s}"] for s in ("mxfp4_packed", "mxfp4_shifts", "mxfp4_row_scale"))
    assert packed.shape == (*lead, K // 2) and shifts.shape == (*lead, K // 128) and scale.shape == lead

    got = dequant_mxfp4_int8_direct(
        {"e2m1_packed": packed.reshape(-1, K // 2), "shifts_packed": shifts.reshape(-1, K // 128), "row_scale": scale.reshape(-1)}
    )
    want = E2M1_FLOAT[_unpack_nibbles(codes.reshape(-1, K // 2))] * np.repeat(np.exp2(exps.reshape(-1, K // 32).astype(np.float32) - 127), 32, axis=1)
    np.testing.assert_array_equal(got, want)
    assert audit_bundle_mac_int8(out)["modules_sampled"] == 1
