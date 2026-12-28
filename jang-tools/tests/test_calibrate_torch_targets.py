"""The imatrix, stats and Hessians should all follow --targets."""
import argparse
import json
import sys
from types import SimpleNamespace

import pytest
from safetensors.numpy import load_file

from jang_tools.calibrate_cli import register

torch = pytest.importorskip("torch")


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(64, 64)
        self.mlp = torch.nn.Module()
        self.mlp.gate_proj = torch.nn.Linear(64, 128)
        self.mlp.up_proj = torch.nn.Linear(64, 128)
        self.mlp.down_proj = torch.nn.Linear(128, 64)

    def forward(self, input_ids):
        x = self.self_attn.q_proj(input_ids)
        return self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))


@pytest.mark.parametrize("scope,expected", [
    ("up_only", {"mlp.up_proj", "mlp.gate_proj"}),
    ("down_only", {"mlp.down_proj"}),
    ("experts", set()),
    ("all", {"self_attn.q_proj", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj"}),
])
def test_torch_calibration_targets(tmp_path, monkeypatch, scope, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    def tokenize(text, **kwargs):
        return {"input_ids": torch.ones(1, 3, 64)}

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path: tokenize),
    ))
    cfg = dict(model_type="llama", hidden_size=64, num_hidden_layers=1)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    corpus = tmp_path / "text.txt"
    corpus.write_text("three sample tokens")
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers())
    argv = ["calibrate", str(tmp_path), "--mode", "activations", "--backend", "torch",
            "--capture-hessians", "--corpus", str(corpus)]
    if scope != "all":
        argv += ["--targets", scope]
    args = parser.parse_args(argv)
    args.func(args)

    scores = load_file(tmp_path / "jang_imatrix.safetensors")
    assert set(scores) == {f"{name}.{suffix}" for name in expected for suffix in ("importance", "act_norms")}
    assert {p.stem for p in (tmp_path / "hessians").glob("*.safetensors")} == expected
    if expected:
        stats = load_file(tmp_path / "stats.safetensors")
        assert set(stats) == {f"{name}.{suffix}" for name in expected for suffix in ("mean_sq", "absmax")}
