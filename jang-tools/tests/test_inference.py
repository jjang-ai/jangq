"""Tests for jang_tools.inference CLI.

These are UNIT tests that verify the CLI shape + error handling without
actually loading MLX weights (tests would be slow + need a real model).
End-to-end inference is tested separately via ralph_runner/audit.py.
"""
import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("platform, rss, expected_mb", [
    ("darwin", 400_000_000, 400),
    ("darwin", 1_200_000_000, 1200),
    ("linux", 390_625, 400),
])
def test_inference_peak_rss_mb(tmp_path, monkeypatch, capsys, platform, rss, expected_mb):
    from jang_tools import __main__ as cli, inference

    resource = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: SimpleNamespace(ru_maxrss=rss))
    monkeypatch.setitem(sys.modules, "resource", resource)
    monkeypatch.setattr(inference, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(inference, "_load_llm", lambda path: (None, None))
    monkeypatch.setattr(inference, "_generate_text", lambda *a, **kw: {"text": "hi"})
    monkeypatch.setattr(sys, "argv", ["jang", "inference", "--model", str(tmp_path),
                                      "--prompt", "hello", "--json"])
    cli.main()
    assert json.loads(capsys.readouterr().out)["peak_rss_mb"] == expected_mb

import pytest


def test_cli_rejects_missing_model(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "jang_tools", "inference",
         "--model", str(tmp_path / "nope"),
         "--prompt", "Hello"],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 2
    assert "model dir not found" in r.stderr.lower()


def test_cli_json_error_on_load_failure(tmp_path):
    """Empty dir — loader will raise; --json should emit a structured error."""
    d = tmp_path / "empty"
    d.mkdir()
    # Add an incomplete config to trigger load failure
    (d / "config.json").write_text('{"model_type":"nonexistent_arch_xyz"}')
    r = subprocess.run(
        [sys.executable, "-m", "jang_tools", "inference",
         "--model", str(d),
         "--prompt", "Hello",
         "--json",
         "--max-tokens", "5"],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 3
    data = json.loads(r.stdout)
    assert "error" in data
    assert data["model"] == str(d)


def test_inference_json_counts_generated_tokens(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace
    from jang_tools import __main__, inference

    # Two generated tokens can merge into one when the reply is encoded again.
    tokenizer = SimpleNamespace(encode=lambda text: [7])
    monkeypatch.setattr(inference, "_load_llm", lambda path: (object(), tokenizer))

    def stream(model, tokenizer, prompt, max_tokens):
        assert (prompt, max_tokens) == ("hi", 150)
        yield SimpleNamespace(text="", generation_tokens=1)
        yield SimpleNamespace(text="hello", generation_tokens=2)
        yield SimpleNamespace(text="", generation_tokens=3)  # stop token

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(
        generate=lambda *args, **kwargs: "hello", stream_generate=stream))
    monkeypatch.setattr(sys, "argv", [
        "jang", "inference", "--model", str(tmp_path), "--prompt", "hi",
        "--max-tokens", "150", "--temperature", "0.0", "--json",
    ])
    __main__.main()
    result = json.loads(capsys.readouterr().out)
    assert result["text"] == "hello"
    assert result["tokens"] == 3
    assert result["tokens_per_sec"] == (3 / result["elapsed_s"] if result["elapsed_s"] else 0)


def test_vl_counts_generated_tokens_not_words(monkeypatch):
    from types import SimpleNamespace
    from jang_tools.inference import _generate_vl

    reply = SimpleNamespace(text="hello", generation_tokens=3)
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(generate=lambda **kwargs: reply))
    result = _generate_vl(object(), object(), "hi", 150, None, None)
    assert result["text"] == reply.text
    assert result["tokens"] == 3


class _FakeInnerTokenizer:
    """Minimal stand-in for a HF tokenizer with a chat template."""
    def __init__(self, template: str | None):
        self.chat_template = template
        # M121: record what kwargs the last apply_chat_template call received,
        # so tests can pin that enable_thinking is piped through correctly.
        self.last_call_kwargs: dict = {}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.last_call_kwargs = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
            **kwargs,
        }
        # Reflect enable_thinking in the output so callers can see the toggle
        # took effect even if the tokenizer doesn't actually know the kwarg.
        thinking_tag = "[THINKING]" if kwargs.get("enable_thinking", True) else "[NO-THINK]"
        return f"<|user|>{thinking_tag}{messages[0]['content']}<|assistant|>"


class _FakeWrappedTokenizer:
    """Mimics mlx_lm's TokenizerWrapper (outer object with `.tokenizer` inner)."""
    def __init__(self, inner):
        self.tokenizer = inner


def test_apply_chat_template_when_present_on_wrapped_tokenizer():
    from jang_tools.inference import _apply_chat_template_if_any
    inner = _FakeInnerTokenizer(template="<|user|>{content}<|assistant|>")
    wrapped = _FakeWrappedTokenizer(inner)
    out = _apply_chat_template_if_any(wrapped, "Hello")
    # Default enable_thinking=True → template marks the thinking path.
    assert out == "<|user|>[THINKING]Hello<|assistant|>"


def test_apply_chat_template_falls_through_when_absent():
    from jang_tools.inference import _apply_chat_template_if_any
    inner = _FakeInnerTokenizer(template=None)
    wrapped = _FakeWrappedTokenizer(inner)
    out = _apply_chat_template_if_any(wrapped, "Hello")
    assert out == "Hello"


def test_apply_chat_template_on_bare_tokenizer():
    """A tokenizer without a `.tokenizer` wrapper attr should still work."""
    from jang_tools.inference import _apply_chat_template_if_any
    bare = _FakeInnerTokenizer(template="<|user|>{content}<|assistant|>")
    out = _apply_chat_template_if_any(bare, "Ping")
    assert out == "<|user|>[THINKING]Ping<|assistant|>"


# M121: reasoning-model smoke-test flag — enable_thinking=False short-circuits
# the <think>...</think> block that eats 100+ tokens on GLM-5.1/Qwen3.6/
# MiniMax M2.7. Pre-fix, TestInferenceSheet smoke tests on reasoning models
# showed partial thinking with no answer. Now opt-in via --no-thinking CLI.

def test_apply_chat_template_pipes_enable_thinking_false():
    """When enable_thinking=False, the kwarg must arrive at the template."""
    from jang_tools.inference import _apply_chat_template_if_any
    inner = _FakeInnerTokenizer(template="<|user|>{content}<|assistant|>")
    wrapped = _FakeWrappedTokenizer(inner)
    out = _apply_chat_template_if_any(wrapped, "2+2?", enable_thinking=False)
    # Output reflects the no-think branch of our fake template.
    assert out == "<|user|>[NO-THINK]2+2?<|assistant|>"
    # And the kwarg actually reached apply_chat_template.
    assert inner.last_call_kwargs.get("enable_thinking") is False
    assert inner.last_call_kwargs.get("add_generation_prompt") is True


def test_apply_chat_template_default_keeps_thinking_on():
    """Regression guard: omitting the kwarg preserves existing behavior."""
    from jang_tools.inference import _apply_chat_template_if_any
    inner = _FakeInnerTokenizer(template="<|user|>{content}<|assistant|>")
    wrapped = _FakeWrappedTokenizer(inner)
    out = _apply_chat_template_if_any(wrapped, "Explain quantum mechanics.")
    # No explicit toggle → kwarg defaults to True (existing behavior).
    assert "[THINKING]" in out
    assert inner.last_call_kwargs.get("enable_thinking") is True


def test_apply_chat_template_no_thinking_survives_template_error(monkeypatch):
    """If the template RAISES on the enable_thinking kwarg (ancient tokenizer
    that strictly rejects unknown kwargs), we must still produce something
    usable rather than silently dropping the prompt to raw form."""
    from jang_tools.inference import _apply_chat_template_if_any

    class _StrictTokenizer:
        chat_template = "strict"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            if "enable_thinking" in kwargs:
                raise TypeError("unexpected kwarg enable_thinking")
            return f"<|user|>{messages[0]['content']}<|assistant|>"

    out = _apply_chat_template_if_any(_StrictTokenizer(), "Hi", enable_thinking=False)
    # Retry without the kwarg must succeed — not fall all the way to raw "Hi".
    assert out == "<|user|>Hi<|assistant|>"


def test_cli_help_lists_no_thinking_flag():
    """Surface the flag in --help so wizard users can discover it via the CLI."""
    r = subprocess.run(
        [sys.executable, "-m", "jang_tools", "inference", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--no-thinking" in r.stdout


# ─────────────────────────────────────────────────────────────────────────────
# M123 (iter 47): VL path honors enable_thinking too.
#
# Pre-iter-47, _generate_vl passed the raw user prompt straight through to
# mlx_vlm.generate, which re-templated internally with default
# enable_thinking=True. So wizard users ticking "Skip thinking" on a VL
# reasoning model (Qwen3.6-VL, future VL reasoners) saw zero effect — silent
# no-op, same UX pathology M121 tried to fix.
# ─────────────────────────────────────────────────────────────────────────────


class _FakeVLProcessor:
    """Stand-in for mlx_vlm processors.

    Processors typically wrap a tokenizer AND expose their own
    apply_chat_template for multimodal messages. Our helper should prefer
    the processor-level template when present + accepting the kwarg, and
    fall through gracefully otherwise.
    """
    def __init__(self, template_str: str, accepts_enable_thinking: bool):
        self.tokenizer = _FakeInnerTokenizer(template=template_str)
        self._accepts = accepts_enable_thinking
        self.last_processor_level_call: dict = {}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        if "enable_thinking" in kwargs and not self._accepts:
            raise TypeError("processor rejects enable_thinking")
        self.last_processor_level_call = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
            **kwargs,
        }
        tag = "[P-NO-THINK]" if kwargs.get("enable_thinking", True) is False else "[P-THINK]"
        return f"<processor>{tag}{messages[0]['content']}</processor>"


def _capture_vl_generate(monkeypatch):
    """Replace mlx_vlm.generate with a recorder. Returns a dict the caller
    can inspect for the prompt that the VL helper would have passed through."""
    captured: dict = {}

    def fake_generate(*, model, processor, prompt, max_tokens, **options):
        captured.update(options)
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        return "fake-vl-output"

    # mlx_vlm is an optional dep — create a shim module if absent.
    import types
    import sys as _sys
    mod = _sys.modules.get("mlx_vlm")
    if mod is None:
        mod = types.ModuleType("mlx_vlm")
        monkeypatch.setitem(_sys.modules, "mlx_vlm", mod)
    monkeypatch.setattr(mod, "generate", fake_generate, raising=False)
    return captured


def test_vl_cli_passes_temperature_with_media(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from jang_tools import __main__ as cli, inference

    (tmp_path / "preprocessor_config.json").write_text("{}")
    monkeypatch.setattr(inference, "_load_vlm", lambda path: (object(), object()))
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=SimpleNamespace(open=Path)))
    captured = _capture_vl_generate(monkeypatch)
    for media, options, expected in [
        (["--image", "frame.png"], ["--temperature", "0.7"], 0.7),
        (["--video", "clip.mp4"], ["--temperature", "0.25"], 0.25),
        (["--image", "frame.png", "--video", "clip.mp4"], [], 0.0),
    ]:
        captured.clear()
        monkeypatch.setattr(sys, "argv", [
            "jang", "inference", "--model", str(tmp_path), "--prompt", "describe",
            "--max-tokens", "150", "--json", *media, *options,
        ])
        cli.main()
        assert json.loads(capsys.readouterr().out)["text"] == "fake-vl-output"
        assert captured.get("temperature") == expected
        assert captured["max_tokens"] == 150
        if "--image" in media:
            assert captured["image"] == Path("frame.png")
        if "--video" in media:
            assert captured["video"] == "clip.mp4"


def test_vl_legacy_temperature_keyword(monkeypatch):
    from types import SimpleNamespace
    from jang_tools.inference import _generate_vl

    captured = _capture_vl_generate(monkeypatch)
    # Early mlx-vlm releases passed the extra options to utils.generate_step.
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils",
                        SimpleNamespace(generate_step=lambda temp=0.0: None))
    _generate_vl(object(), object(), "describe", 32, None, None, temperature=0.7)
    assert captured["temp"] == 0.7
    assert "temperature" not in captured


def test_vl_generate_preserves_raw_prompt_when_thinking_on(monkeypatch):
    """Regression guard: the default path (enable_thinking=True) must NOT
    pre-template — that would double-template for non-reasoning VL models
    that mlx_vlm handles correctly on its own."""
    from jang_tools.inference import _generate_vl
    captured = _capture_vl_generate(monkeypatch)
    processor = _FakeVLProcessor(template_str="ignored", accepts_enable_thinking=True)
    _ = _generate_vl(
        model=object(), processor=processor,
        prompt="describe this image", max_tokens=32,
        image_path=None, video_path=None,
        # default enable_thinking=True
    )
    assert captured["prompt"] == "describe this image", (
        f"default VL path should pass prompt raw, got {captured['prompt']!r}"
    )
    assert processor.last_processor_level_call == {}, (
        "default VL path should not touch processor.apply_chat_template"
    )


def test_vl_generate_pretemplates_when_thinking_off(monkeypatch):
    """M123: with enable_thinking=False, the VL helper must pre-template so
    mlx_vlm sees a no-think prompt — otherwise mlx_vlm silently re-templates
    with default enable_thinking=True."""
    from jang_tools.inference import _generate_vl
    captured = _capture_vl_generate(monkeypatch)
    processor = _FakeVLProcessor(template_str="yes", accepts_enable_thinking=True)
    _ = _generate_vl(
        model=object(), processor=processor,
        prompt="what color is the sky",
        max_tokens=16, image_path=None, video_path=None,
        enable_thinking=False,
    )
    assert "[P-NO-THINK]" in captured["prompt"], (
        f"expected no-think tag in VL prompt, got {captured['prompt']!r}"
    )
    assert processor.last_processor_level_call.get("enable_thinking") is False


def test_vl_generate_falls_back_to_tokenizer_when_processor_rejects_kwarg(monkeypatch):
    """Strict VL processor that rejects enable_thinking — we must still get
    a no-think-tagged prompt via the tokenizer-level template, not fall
    silently back to raw user prompt."""
    from jang_tools.inference import _generate_vl
    captured = _capture_vl_generate(monkeypatch)
    processor = _FakeVLProcessor(template_str="yes", accepts_enable_thinking=False)
    _ = _generate_vl(
        model=object(), processor=processor,
        prompt="count the cats",
        max_tokens=16, image_path=None, video_path=None,
        enable_thinking=False,
    )
    # Tokenizer-level fallback's no-think tag leaks into the final prompt.
    assert "[NO-THINK]" in captured["prompt"], (
        f"expected tokenizer-level NO-THINK fallback tag, got {captured['prompt']!r}"
    )


def test_make_sampler_returns_none_for_greedy():
    from jang_tools.inference import _make_sampler
    assert _make_sampler(0.0) is None
    assert _make_sampler(-0.5) is None  # treat negative as greedy, don't crash


def test_make_sampler_returns_callable_for_positive_temp():
    from jang_tools.inference import _make_sampler
    s = _make_sampler(0.7)
    # Either mlx_lm is present (callable) or absent (None); both are acceptable —
    # the important invariant is we never raise for a valid positive temperature.
    assert s is None or callable(s)


def test_cli_help():
    r = subprocess.run(
        [sys.executable, "-m", "jang_tools", "inference", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--model" in r.stdout
    assert "--prompt" in r.stdout
    assert "--max-tokens" in r.stdout
    assert "--image" in r.stdout
    assert "--video" in r.stdout
    assert "--json" in r.stdout


@pytest.mark.parametrize("sidecar, config, expected", [
    ({"version": 2, "weight_format": "mxtq", "mxtq_bits": {"routed_expert": 2}}, {}, "jangtq"),
    ({"format": "jangtq"}, {}, "jangtq"),
    (None, {"weight_format": "mxtq"}, "jangtq"),  # convert_mxtq marks config.json only
    ({"format": "jang", "format_version": "2.0"}, {"mxtq_bits": 2}, "jang"),
    ({"format": "jang", "weight_format": "affine"}, {}, "jang"),
    (None, {}, "jang"),
])
def test_text_loader_follows_the_pack_format(tmp_path, monkeypatch, capsys, sidecar, config, expected):
    """JANGTQ text packs need their own loader; its progress must stay off stdout."""
    from jang_tools import inference

    def loader(name):
        def load(path):
            print("loading")
            return name, path
        return load

    # Stand-ins, so that the test needs no MLX.
    for module, function, name in [
        ("jang_tools.loader", "load_jang_model", "jang"),
        ("jang_tools.load_jangtq", "load_jangtq_model", "jangtq"),
    ]:
        stub = types.ModuleType(module)
        setattr(stub, function, loader(name))
        monkeypatch.setitem(sys.modules, module, stub)
    (tmp_path / "config.json").write_text(json.dumps(config))
    if sidecar is not None:
        (tmp_path / "jang_config.json").write_text(json.dumps(sidecar))
    assert inference._load_llm(tmp_path) == (expected, str(tmp_path))
    if expected == "jangtq":
        assert capsys.readouterr().out == ""
