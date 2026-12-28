"""The first dimension of a routed stack is the original expert number."""
import json
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from jang_tools import __main__ as cli


@pytest.mark.parametrize("missing", [None, 0, 1, 2])
def test_jangh_expert_ids(tmp_path, monkeypatch, missing):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "text_config": {
        "model_type": "deepseek_v41", "hidden_size": 128, "num_hidden_layers": 1,
        "moe_intermediate_size": 256, "n_routed_experts": 3, "quantization_config": {"quant_method": "fp8"}}}))
    weights, scales = {}, {}
    for e in (2, 0, 1):
        if e == missing:
            continue
        for proj in ("w1", "w2", "w3"):
            key = f"layers.0.ffn.experts.{e}.{proj}"
            rows, cols = (128, 256) if proj == "w2" else (256, 128)
            weights[key + ".weight"] = torch.full((rows, cols // 2), 0x21 + e, dtype=torch.uint8)
            scales[key + ".scale"] = torch.full((rows, cols // 32), 124, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    index = {}
    for name, tensors in (("a.safetensors", weights), ("b.safetensors", scales)):
        save_file(tensors, src / name)
        index.update(dict.fromkeys(tensors, name))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    monkeypatch.setattr(sys, "argv", ["jang", "jangh", str(src), "--bits", "3", "--device", "cpu", "-o", str(out)])
    if missing is not None:
        with pytest.raises(ValueError, match=rf"layers\.0\.ffn\.experts.*expert {missing}\b"):
            cli.main()
        assert not (out / "model.safetensors.index.json").exists()
        return
    cli.main()
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    for proj in ("gate", "up", "down"):
        key = f"layers.0.ffn.experts.{proj}_proj.tq2_packed"
        assert load_file(out / wm[key])[key].shape[0] == 3
