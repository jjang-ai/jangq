"""An incomplete Omni checkpoint must not replace any part of a finished pack."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

pytest.importorskip("mlx.core")

REQUIRED = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "preprocessor_config.json", "generation_config.json")
NORM = "backbone.layers.0.norm.weight"


def _source(src, version):
    src.mkdir()
    llm = dict(n_routed_experts=2, hybrid_override_pattern="E", hidden_size=64,
               num_hidden_layers=1, eos_token_id=version)
    (src / "config.json").write_text(json.dumps({"llm_config": llm}))
    for name in REQUIRED:
        (src / name).write_text(json.dumps({"version": version}))
    rng = np.random.default_rng(version)
    weights = {f"language_model.backbone.layers.0.mixer.experts.{i}.{proj}_proj.weight":
               rng.normal(size=(64, 64)).astype(np.float16) for i in range(2) for proj in ("up", "down")}
    weights["language_model." + NORM] = np.full(64, version, dtype=np.float16)
    weights["vision_model.norm.weight"] = np.ones(64, dtype=np.float16)
    shard = "model-00001-of-00001.safetensors"
    save_file(weights, src / shard)
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, shard)}))


def _run(src, out):
    return subprocess.run([sys.executable, "-m", "jang_tools.convert_nemotron_omni_jang", src, out],
                          text=True, capture_output=True, timeout=60)


def _contents(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


@pytest.mark.parametrize("missing", [*REQUIRED, None])
def test_replace_omni_pack(tmp_path, missing):
    first, second, out = tmp_path / "first", tmp_path / "second", tmp_path / "out"
    _source(first, 1)
    _source(second, 2)
    result = _run(first, out)
    assert result.returncode == 0, result.stderr
    original = _contents(out)
    if missing:
        (second / missing).unlink()
    result = _run(second, out)
    if missing:
        assert result.returncode != 0 and missing in result.stderr
        assert _contents(out) == original
    else:
        assert result.returncode == 0, result.stderr
        files = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        np.testing.assert_array_equal(load_file(out / files[NORM])[NORM], np.full(64, 2))
        assert json.loads((out / "config.json").read_text())["eos_token_id"] == 2
        for name in REQUIRED:
            assert (out / name).read_bytes() == (second / name).read_bytes()


def test_invalid_tokenizer_before_creating_output(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    _source(src, 1)
    (src / "tokenizer.json").unlink()
    (src / "tokenizer.json").mkdir()
    result = _run(src, out)
    assert result.returncode != 0 and "tokenizer.json" in result.stderr
    assert not out.exists()
