"""Run the vision example on CPU with real MLX weights and a stand-in processor."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("layout", ["numbered", "single", "indexed", "partial", "empty"])
def test_vlm_example_weights(tmp_path, monkeypatch, layout):
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    class Tiny(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.one = nn.Linear(64, 64, bias=False)
            self.two = nn.Linear(64, 64, bias=False)

        def sanitize(self, weights):
            return weights

    script = Path(__file__).resolve().parents[2] / "examples/inference_vlm.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(tmp_path), "sample.png"])
    generated = []
    module = SimpleNamespace(Model=Tiny, ModelConfig=SimpleNamespace(from_dict=lambda cfg: cfg))
    utils = SimpleNamespace(
        get_model_and_args=lambda config: (module, None),
        update_module_configs=lambda cfg, *args: cfg,
        skip_multimodal_module=lambda path: False,
        load_processor=lambda *a, **kw: None,
    )
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", utils)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", SimpleNamespace(
        apply_chat_template=lambda *a, **kw: "describe"))
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(
        generate=lambda model, *a, **kw: generated.append(model)))

    (tmp_path / "config.json").write_text('{"quantization": {"bits": 4}}')
    with mx.stream(mx.cpu):
        original = Tiny({})
        nn.quantize(original, group_size=64, bits=4)
        weights = dict(tree_flatten(original.parameters()))
        if layout == "single":
            mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
        elif layout != "empty":
            owners = {}
            for i, layer in enumerate(("one", "two"), 1):
                if layout == "partial" and i == 2:
                    break
                name = f"model-{i:05d}-of-00002.safetensors"
                shard = {k: v for k, v in weights.items() if k.startswith(layer + ".")}
                mx.save_safetensors(str(tmp_path / name), shard)
                owners.update(dict.fromkeys(shard, name))
            if layout == "indexed":
                (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": owners}))

        if layout in ("partial", "empty"):
            error = ValueError if layout == "partial" else FileNotFoundError
            with pytest.raises(error, match="Incomplete|No model weights"):
                runpy.run_path(str(script))
            assert not generated
            return

        runpy.run_path(str(script))
        loaded, = generated
        for key, value in tree_flatten(loaded.parameters()):
            assert mx.array_equal(value, weights[key].astype(value.dtype)).item(), key
