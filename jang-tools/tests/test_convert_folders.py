"""jang convert checks its input and output folders before the work starts."""
import json
import subprocess
import sys

import numpy as np
from safetensors.numpy import save_file


def _source(path):
    path.mkdir()
    config = dict(model_type="llama", hidden_size=128, num_hidden_layers=1,
                  intermediate_size=256, num_attention_heads=4, num_key_value_heads=4,
                  vocab_size=128, rms_norm_eps=1e-5)
    (path / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(1)
    weights = {"model.layers.0.mlp." + k + ".weight": rng.normal(size=shape).astype(np.float16)
               for k, shape in [("up_proj", (256, 128)), ("down_proj", (128, 256))]}
    index = {}
    for i, (key, data) in enumerate(weights.items(), 1):
        name = f"model-{i:05d}-of-00002.safetensors"
        save_file({key: data}, path / name)
        index[key] = name
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def _convert(src, out):
    return subprocess.run([sys.executable, "-m", "jang_tools", "convert", str(src),
                           "--profile", "JANG_4M", "--output", str(out)],
                          capture_output=True, text=True, timeout=60)


def test_convert_does_not_replace_its_input(tmp_path):
    src = tmp_path / "src"
    _source(src)
    (src / "chat_template.jinja").write_text("{{ messages[0].content }}")
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    out = tmp_path / "pack"
    result = _convert(src, out)
    assert result.returncode == 0, result.stderr
    assert (out / "model.safetensors.index.json").is_file()
    assert (out / "chat_template.jinja").read_bytes() == before["chat_template.jinja"]
    for dest in (src, out / ".." / "src"):
        result = _convert(src, dest)
        assert result.returncode != 0 and "source" in result.stderr
        assert {p.name: p.read_bytes() for p in src.iterdir()} == before


def test_indexed_source_rejects_a_shadow_copy(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "out"
    _source(src)
    key = "model.layers.0.mlp.up_proj.weight"
    stale = src / "older.safetensors"
    save_file({key: np.full((256, 128), 0.625, np.float16)}, stale)
    r = _convert(src, dst)
    assert r.returncode != 0 and key in r.stderr
    assert not (dst / "model.safetensors.index.json").exists()

    stale.unlink()
    r = _convert(src, dst)
    assert r.returncode == 0, r.stderr
    assert key in json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]


def test_incomplete_source_is_rejected_before_conversion(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "out"
    _source(src)
    (src / "model-00002-of-00002.safetensors").unlink()
    r = _convert(src, dst)
    assert r.returncode != 0 and "down_proj.weight" in r.stderr
    assert not (dst / "model.safetensors.index.json").exists()


def test_inline_template_cannot_be_shadowed_on_reconversion(tmp_path):
    src, out = tmp_path / "source", tmp_path / "converted"
    _source(src)
    old = "old {{ messages[0].content }}"
    new = "new {{ messages[0].content }}"
    (src / "tokenizer_config.json").write_text("{}")
    template = src / "chat_template.jinja"
    template.write_text(old)
    assert _convert(src, out).returncode == 0
    assert (out / template.name).read_text() == old

    template.unlink()
    (src / "tokenizer_config.json").write_text(json.dumps({"chat_template": new}))
    result = _convert(src, out)
    assert result.returncode != 0
    assert template.name in result.stderr
    assert (out / template.name).read_text() == old

    clean = tmp_path / "fresh"
    assert _convert(src, clean).returncode == 0
    assert not (clean / template.name).exists()
    assert json.loads((clean / "tokenizer_config.json").read_text())["chat_template"] == new
