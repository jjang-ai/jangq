"""Run the checkout example against the headers written by each converter."""
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples/runtimes/run_example.py"


def run(tmp_path, monkeypatch, config, meta, *args):
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "jang_config.json").write_text(json.dumps(meta))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path), *args])
    return runpy.run_path(str(SCRIPT))["main"]()


@pytest.mark.parametrize("kind,config,meta", [
    ("jangh", {}, {"format": "jang_v2", "jangtq": {"version": 2}}),
    ("jangh", {"jangtq": {"version": 2}}, {"format": "jangtq2"}),
    ("jangt", {}, {"format": "jang_v2", "jangt": {"version": 2}}),
    ("janght", {"jangtq": {"version": 2}}, {"format": "jang_v2", "jangt": {"version": 2}}),
    ("jang_ternary", {}, {"format": "jang", "runtime": {"requires_jang_ternary_packed_expansion": True}}),
    ("jang_affine1", {}, {"format": "jang", "runtime": {"requires_jang_affine1_expansion": True}}),
    *[(fmt, {}, {"weight_format": fmt}) for fmt in
      ("mxfp4", "mxfp8", "mxrq", "mlx", "mixed_affine_mxfp4", "native_fp4_fp8", "bf16")],
])
def test_specialized_bundle(tmp_path, monkeypatch, capsys, kind, config, meta):
    # Neither inspection nor the redirect should need MLX installed.
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    assert run(tmp_path, monkeypatch, config, meta, "--inspect-only") == 0
    assert json.loads(capsys.readouterr().out)["runtime_kind"] == kind
    assert run(tmp_path, monkeypatch, config, meta) != 0
    assert "vMLX" in capsys.readouterr().err


@pytest.mark.parametrize("loader,config,meta", [
    ("classic", {}, {"format": "jang", "quantization": {"hadamard_rotation": True}}),
    ("classic", {}, {"format": "jang", "format_version": "2.0"}),
    ("turbo", {}, {"weight_format": "mxtq", "mxtq_bits": {"expert": 3}}),
    ("turbo", {}, {"format": "jangtq"}),
    ("mlx", {"quantization": {"proj": {"mode": "affine"}}},
     {"format": "jang_v2", "family": "generic_dense", "format_name": "JANG4.5", "whole_model_bpw": 4.5}),
])
def test_text_loader(tmp_path, monkeypatch, capsys, loader, config, meta):
    def load(label):
        return lambda path: (label, SimpleNamespace(has_chat_template=False))

    def generate(model, tokenizer, prompt, max_tokens):
        assert (model, prompt, max_tokens) == (loader, "hello", 3)
        return "reply"

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(generate=generate, load=load("mlx")))
    monkeypatch.setitem(sys.modules, "jang_tools.loader", SimpleNamespace(load_jang_model=load("classic")))
    monkeypatch.setitem(sys.modules, "jang_tools.load_jangtq", SimpleNamespace(load_jangtq_model=load("turbo")))
    assert run(tmp_path, monkeypatch, config, meta, "--prompt", "hello", "--max-tokens", "3") == 0
    output = capsys.readouterr().out
    assert output.rstrip().endswith("reply")
    if loader == "mlx":
        assert '"actual_bits": 4.5' in output
    if meta.get("quantization"):
        assert '"runtime_kind": "jang_hadamard"' in output


def test_vision_redirect(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    meta = {"weight_format": "mxtq", "has_vision": True, "mxtq_bits": 3}
    assert run(tmp_path, monkeypatch, {}, meta) == 2
    assert "load_jangtq_vlm_model" in capsys.readouterr().err


def test_turboquant_needs_metal(tmp_path, monkeypatch, capsys):
    def generate(*args, **kwargs):
        raise RuntimeError("[metal_kernel] No Metal back-end.")

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "jang_tools.load_jangtq",
                        SimpleNamespace(load_jangtq_model=lambda path: (None, None)))
    assert run(tmp_path, monkeypatch, {}, {"format": "jangtq"}) == 2
    assert "Metal" in capsys.readouterr().err
