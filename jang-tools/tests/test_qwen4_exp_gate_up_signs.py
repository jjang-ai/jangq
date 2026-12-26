"""qwen4_exp JANGT: gate and up share ``jt_su``, also when they are converted in different segments."""

import json
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

mx = pytest.importorskip("mlx.core")
pytest.importorskip("torch")
pytest.importorskip("mlx_lm")

from jang_tools.qwen4_exp import convert


@pytest.mark.parametrize("segments", [[(0, 0)], [(0, 1), (1, 2), (2, 3)]], ids=["one_run", "one_tensor_per_segment"])
def test_gate_and_up_share_signs(tmp_path, monkeypatch, segments):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "hidden_size": 128, "num_hidden_layers": 1}))
    rng = np.random.default_rng(0)
    moe = "model.language_model.layers.0.mlp.experts"
    w = {f"{moe}.gate_up_proj": rng.standard_normal((2, 256, 128)), f"{moe}.down_proj": rng.standard_normal((2, 128, 128))}
    save_file({k: v.astype(np.float32) for k, v in w.items()}, str(src / "model-00001.safetensors"))
    bit_map = tmp_path / "map.json"
    bit_map.write_text(json.dumps({"default": {"mode": "jangt", "kbits": 3.0}}))

    for start, end in segments:
        argv = ["convert", "--model", str(src), "--out", str(out), "--bit-map", str(bit_map), "--device", "cpu"]
        if len(segments) > 1:
            argv += ["--tensor-start", str(start), "--tensor-end", str(end), "--segment", f"seg_{start:05d}"]
        monkeypatch.setattr(sys, "argv", argv)
        convert.main()

    signs = {}
    for shard in out.rglob("model-*.safetensors"):
        signs.update({k.split(".")[-2]: np.array(v) for k, v in mx.load(str(shard)).items() if k.endswith(".jt_su")})
    assert set(signs) == {"gate_proj", "up_proj", "down_proj"}
    np.testing.assert_array_equal(signs["gate_proj"], signs["up_proj"])
