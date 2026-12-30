"""Converting into an existing pack should use only the new model's chat settings."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from jang_tools.capabilities import _read_chat_template


def _stop_ids(pack):
    """generation_config.json overrides config.json."""
    file = pack / "generation_config.json"
    ids = json.loads((file if file.exists() else pack / "config.json").read_text())["eos_token_id"]
    return set(ids if isinstance(ids, list) else [ids])


@pytest.mark.parametrize("module", ["gemma4_jang", "gemma4_mxfp", "qwen35_mxfp4", "qwen35_mxfp8"])
def test_replace_chat_settings(tmp_path, module):
    pytest.importorskip("mlx.core")
    out = tmp_path / "pack"
    gemma = module.startswith("gemma")
    old = "{% if add_generation_prompt %}{{ 'answer' }}{% endif %}"
    new = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}{{ '<think>' }}{% endif %}"
    separate = {"chat_template.jinja": old, "chat_template.json": json.dumps({"chat_template": old}),
                "generation_config.json": json.dumps({"eos_token_id": [2, 7]})}

    def convert(name, stop, inline=None):
        src = tmp_path / name
        src.mkdir()
        config = dict(model_type="gemma4_unified" if gemma else "qwen3_5", hidden_size=64,
                      num_hidden_layers=1, intermediate_size=128, eos_token_id=stop)
        (src / "config.json").write_text(json.dumps(config))
        tokenizer = {"eos_token_id": stop}
        if inline:
            tokenizer["chat_template"] = inline
        else:
            for file, text in separate.items():
                (src / file).write_text(text)
        (src / "tokenizer_config.json").write_text(json.dumps(tokenizer))
        rng = np.random.default_rng(stop)
        save_file({"model.language_model.layers.0.self_attn.q_proj.weight": rng.normal(size=(64, 64)).astype("f2"),
                   "model.language_model.embed_tokens.weight": rng.normal(size=(128, 64)).astype("f2")},
                  src / "model.safetensors")
        subprocess.run([sys.executable, "-m", "jang_tools.convert_" + module, src, out],
                       check=True, timeout=60)

    convert("first", 2)
    assert _read_chat_template(out) == old
    assert _stop_ids(out) == {2, 7}
    (out / "notes.txt").write_text("keep")
    convert("second", 3, new)
    assert (_read_chat_template(out), _stop_ids(out)) == (new, {3})
    assert json.loads((out / "tokenizer_config.json").read_text())["chat_template"] == new
    for file, text in separate.items():
        assert not (out / file).exists()
        saved, = out.glob(file + ".*.leftover")
        assert saved.read_text() == text
    assert (out / "notes.txt").read_text() == "keep"
    if gemma:
        for file in ("config.json", "jang_config.json"):
            assert json.loads((out / file).read_text())["capabilities"]["think_in_template"]
