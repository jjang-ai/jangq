"""A rebuilt shadow should serve only the current bundle's weights and template."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


BUILDER = Path(__file__).resolve().parents[2] / "scripts/jangpress/build_kimi_shadow.py"


def _build(src, root):
    subprocess.run([sys.executable, BUILDER, src, root], check=True)
    return root / src.name


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.delenv("KIMI_TOKENIZER_JSON", raising=False)

    def make(owner, count, template):
        src = tmp_path / owner / "tiny"
        src.mkdir(parents=True)
        (src / "config.json").write_text('{"text_config": {"hidden_size": 64}}')
        (src / "tokenizer.json").write_text("{}")
        (src / "tokenizer_config.json").write_text("{}")
        (src / "chat_template.jinja").write_text(template)
        for i in range(1, count + 1):
            (src / f"model-{i:05d}-of-{count:05d}.safetensors").write_bytes(bytes([i]))
        return src

    return make


def test_rebuild_drops_old_shard_links(tmp_path, bundle):
    first = bundle("one", 2, "{{ messages }}")
    second = bundle("two", 1, "{{ messages }}")
    (first / "model.safetensors.index.json").write_text("{}")
    root = tmp_path / "shadow"
    dst = _build(first, root)
    assert len(list(dst.glob("*.safetensors"))) == 2
    (dst / "notes.txt").write_text("keep")
    _build(second, root)

    assert {p.resolve() for p in dst.glob("*.safetensors")} == set(second.glob("*.safetensors"))
    assert not (dst / "model.safetensors.index.json").is_symlink()
    assert len(list(first.glob("*.safetensors"))) == 2
    assert (dst / "notes.txt").read_text() == "keep"


@pytest.mark.parametrize("inline", [None, "{% include 'chat_template.jinja' %}"])
def test_inline_sidecar_without_thinking(tmp_path, bundle, inline):
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    src = bundle("one", 1, template)
    if inline:
        (src / "tokenizer_config.json").write_text(json.dumps({"chat_template": inline}))
    dst = _build(src, tmp_path / "shadow")
    assert json.loads((dst / "tokenizer_config.json").read_text()).get("chat_template") == template


def test_preserve_inline_template_and_alias_on_rerun(tmp_path, bundle):
    src = bundle("one", 1, "unused")
    template = "{% if thinking is defined %}{{ thinking }}{% endif %}{{ messages }}"
    (src / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    root = tmp_path / "shadow"
    config = _build(src, root) / "tokenizer_config.json"
    patched = json.loads(config.read_text())["chat_template"]
    assert patched.endswith(template)
    assert patched.count("set thinking = enable_thinking") == 1
    before = config.stat().st_mtime_ns
    _build(src, root)
    assert config.stat().st_mtime_ns == before
