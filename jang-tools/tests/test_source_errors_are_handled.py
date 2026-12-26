"""Errors that come from safetensors and jinja2, which are not ValueError, KeyError or RuntimeError."""

import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from jang_tools.calibrate import calibrate_from_weights


def test_bf16_source_without_fp8_scales_is_calibrated(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 1}))
    name = "model.layers.0.mlp.up_proj"
    save_file({f"{name}.weight": torch.randn(64, 64).to(torch.bfloat16)}, str(tmp_path / "model.safetensors"))
    importance = calibrate_from_weights(tmp_path, output_path=tmp_path / "imatrix.safetensors")
    assert any(k.startswith(name) for k in importance)


def test_template_that_refuses_an_effort_is_probed(tmp_path, monkeypatch):
    pytest.importorskip("jinja2")
    from jinja2.exceptions import TemplateError

    from jang_tools.stamp_qwen38_27b_jangh import probe_template

    class Tokenizer:
        """Renders like the Qwen3.8 template: unknown efforts end in raise_exception()."""

        unk_token_id = -1

        def convert_tokens_to_ids(self, token):
            return 1

        def apply_chat_template(self, messages, tools=None, reasoning_effort="medium", enable_thinking=True, **kwargs):
            if reasoning_effort not in ("low", "medium", "high"):
                raise TemplateError("unexpected reasoning effort")
            text = f"[{reasoning_effort}]"
            for m in messages:
                text += m["content"]
                if m.get("tool_calls"):
                    text += "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis"
                if m["role"] == "tool":
                    text += "<tool_response>"
            return text + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda path: Tokenizer())
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    result = probe_template(tmp_path)
    assert ["low", "medium", "high"] in result.values()
