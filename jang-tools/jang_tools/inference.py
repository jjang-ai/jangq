"""Load a converted JANG/JANGTQ model and generate text.

Dispatches between classic JANG, JANGTQ text and VL/video loaders.
Outputs either plain text or JSON with timing info.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
from typing import Any


def _is_vl(model_dir: Path) -> bool:
    return (model_dir / "preprocessor_config.json").exists()


def _resolve_resource_mb() -> float:
    """Return peak process RSS in MB (best-effort)."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # getrusage reports bytes on macOS and KiB on Linux.
        return rss / 1_000_000 if sys.platform == "darwin" else rss * 1024 / 1_000_000
    except Exception:
        return 0.0


def _load_llm(model_dir: Path):
    """Choose the text loader from the saved weight format."""
    from contextlib import redirect_stdout
    from jang_tools._json_utils import read_json_object

    path = model_dir / "jang_config.json"
    meta = read_json_object(path, purpose="JANG config") if path.is_file() else {}
    fmt = meta.get("format")
    # Some converters put the weight marker only in config.json. An
    # explicit classic format takes precedence over leftover source keys.
    if not fmt and not meta.get("weight_format"):
        path = model_dir / "config.json"
        if path.is_file():
            meta = {**read_json_object(path, purpose="model config"), **meta}
    weights = meta.get("weight_format")
    is_tq = weights == "mxtq" or (not weights and meta.get("mxtq_bits"))
    if fmt == "jangtq" or (not fmt and is_tq):
        from jang_tools.load_jangtq import load_jangtq_model
        # Loader progress must not become part of the answer or --json.
        with redirect_stdout(sys.stderr):
            return load_jangtq_model(str(model_dir))

    from jang_tools.loader import load_jang_model
    return load_jang_model(str(model_dir))


def _load_vlm(model_dir: Path):
    """Load a VL/video model via jang_tools.load_jangtq_vlm if JANGTQ, else via mlx_vlm.

    M112 (iter 37): only fall back to mlx_vlm on ImportError / "not a JANGTQ
    model" errors. Pre-iter-37 the `except Exception: pass` caught EVERY
    error from the JANGTQ path — including genuine load failures — and
    silently fell through to mlx_vlm which produces a confusing error
    instead of the informative JANGTQ one. See iter-20 M45 for the
    original symptom (load_jangtq_vlm → load_jangtq_vlm_model rename was
    masked by exactly this except-all pattern).
    """
    # Try the JANGTQ-VL loader first. Narrow catch: only retry via mlx_vlm if
    # the module itself can't be imported (e.g. mlx_vlm standalone install
    # without jang_tools) OR if load_jangtq_vlm_model raises a specific
    # "not a JANGTQ model" sentinel. Any other error — corrupted shard,
    # missing file, kernel crash — should propagate up so the user sees
    # the real problem.
    try:
        from jang_tools.load_jangtq_vlm import load_jangtq_vlm_model
    except ImportError:
        # jang_tools.load_jangtq_vlm module not importable — only happens
        # if someone ran `pip install mlx_vlm` standalone without the
        # jang_tools JANGTQ extras. Fall back to vanilla mlx_vlm.
        from mlx_vlm import load
        return load(str(model_dir))
    # Module imported — use the JANGTQ path. Any failure here is a real
    # problem with the model dir, not a fallback trigger.
    return load_jangtq_vlm_model(str(model_dir))


def _apply_chat_template_if_any(
    tokenizer,
    prompt: str,
    *,
    enable_thinking: bool = True,
) -> str | list[int]:
    """Apply the tokenizer's chat template if it has one — otherwise return the
    raw prompt string unchanged. Without this, Qwen/Llama/Gemma models see
    "Hello" rather than "<|im_start|>user\\nHello<|im_end|>\\n<|im_start|>assistant\\n"
    and either loop forever or emit garbage.

    ``enable_thinking`` (M121): opt-in smoke-test toggle for reasoning models.
    GLM-5.1 / Qwen3.6 / MiniMax M2.7 chat templates wrap the prompt with a
    <think>…</think> block when enable_thinking=True (the HF default). For
    a 150-token in-wizard smoke test that's a black hole — the 100+ tokens
    of thinking consume the whole budget before an answer emits. Pass False
    from `cmd_inference` when the user sets `--no-thinking`, and the kwarg
    flows through to apply_chat_template. Non-reasoning templates simply
    ignore the unknown kwarg — tokenizers that strictly reject it hit the
    fallback path below and get retried without the kwarg (so we still
    produce a templated prompt, not a raw string).
    """
    # TokenizerWrapper (mlx_lm wraps HF tokenizers — chat_template attr lives on
    # the inner HF tokenizer, not the wrapper).
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    if not getattr(inner, "chat_template", None):
        return prompt
    messages = [{"role": "user", "content": prompt}]
    try:
        return inner.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        # Strict tokenizer rejected the enable_thinking kwarg — retry without
        # it. We still get a properly templated prompt (the old code path);
        # only the reasoning-toggle behavior degrades.
        try:
            return inner.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt
    except Exception:
        # Some templates require other vars the user didn't supply. Fall back
        # to raw prompt rather than crashing generation.
        return prompt


def _make_sampler(temperature: float):
    """Return an mlx_lm sampler or None. temp<=0 → argmax (greedy), no sampler needed."""
    if temperature <= 0.0:
        return None
    try:
        from mlx_lm.sample_utils import make_sampler
        return make_sampler(temp=temperature)
    except Exception:
        return None


def _generate_text(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int,
    temperature: float,
    *,
    enable_thinking: bool = True,
) -> dict:
    """Generate via mlx_lm. Returns dict with text + timing.

    Applies the tokenizer's chat template when available and wires temperature
    through mlx_lm's sampler API. Prior to M29, both were silently ignored:
    temperature slider was a UI lie, and chat models ran with no chat template
    causing infinite loops / garbage output. M121 adds the enable_thinking
    passthrough for reasoning-model smoke tests.
    """
    from mlx_lm import stream_generate
    templated = _apply_chat_template_if_any(tokenizer, prompt, enable_thinking=enable_thinking)
    sampler = _make_sampler(temperature)

    t0 = time.time()
    kwargs: dict[str, Any] = {"prompt": templated, "max_tokens": max_tokens}
    if sampler is not None:
        kwargs["sampler"] = sampler
    # A decoded reply can tokenize differently, and the stop token has no text.
    parts = []
    n_toks = 0
    for response in stream_generate(model, tokenizer, **kwargs):
        parts.append(response.text)
        n_toks = response.generation_tokens
    text = "".join(parts)
    elapsed = time.time() - t0
    tok_s = n_toks / elapsed if elapsed > 0 else 0.0
    return {"text": text, "elapsed_s": elapsed, "tokens": n_toks, "tokens_per_sec": tok_s}


def _generate_vl(
    model,
    processor,
    prompt: str,
    max_tokens: int,
    image_path: str | None,
    video_path: str | None,
    *,
    temperature: float = 0.0,
    enable_thinking: bool = True,
) -> dict:
    """Generate for a VL model using mlx_vlm.

    M123 (iter 47): when the caller requested ``--no-thinking`` (i.e. the
    opt-in M121 smoke-test toggle) AND the VL processor exposes a
    ``tokenizer.chat_template``, pre-apply the chat template with
    ``enable_thinking=False`` here so the resulting string lands in
    ``mlx_vlm.generate`` pre-formatted. Pre-iter-47 the VL path passed the
    raw user prompt straight through and mlx_vlm re-templated it internally
    with default ``enable_thinking=True`` — so the wizard smoke-test toggle
    was silently a no-op for VL reasoning models like Qwen3.6-VL. Defaulting
    to True preserves the existing always-thinking behavior when the user
    hasn't ticked the toggle.
    """
    from inspect import signature
    from mlx_vlm import generate
    t0 = time.time()

    # Reuse the LLM-side helper so the template-kwarg handling (including
    # the strict-tokenizer retry-without-kwarg fallback) stays in one place.
    prompt_for_generate: Any = prompt
    if not enable_thinking:
        tokenizer = getattr(processor, "tokenizer", None) or processor
        templated = _apply_chat_template_if_any(
            tokenizer, prompt, enable_thinking=False
        )
        # Some VL processors also expose an `apply_chat_template` at the
        # processor level that wants a messages-list; prefer that when it
        # exists, falling back to the tokenizer-level template we already
        # applied. Only activate when the processor path exists AND accepts
        # enable_thinking — otherwise we'd double-template.
        if hasattr(processor, "apply_chat_template"):
            try:
                templated = processor.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                pass  # processor rejected the kwarg; keep tokenizer-level result
            except Exception:
                pass  # unexpected failure; fall back to raw prompt path below
        prompt_for_generate = templated if isinstance(templated, str) else prompt

    kwargs: dict[str, Any] = {
        "model": model,
        "processor": processor,
        "prompt": prompt_for_generate,
        "max_tokens": max_tokens,
    }
    # Early mlx-vlm releases forwarded "temp" to utils.generate_step.
    try:
        from mlx_vlm.utils import generate_step
    except ImportError:
        generate_step = None
    legacy = generate_step is not None and "temp" in signature(generate_step).parameters
    kwargs["temp" if legacy else "temperature"] = temperature
    if image_path:
        from PIL import Image
        kwargs["image"] = Image.open(image_path)
    if video_path:
        # video path support varies by mlx-vlm version — pass through
        kwargs["video"] = video_path
    response = generate(**kwargs)
    text = getattr(response, "text", response)
    elapsed = time.time() - t0
    n_toks = getattr(response, "generation_tokens", None)
    if n_toks is None:  # Older mlx_vlm returns just the text.
        n_toks = len(str(text).split())
    return {"text": str(text), "elapsed_s": elapsed, "tokens": n_toks, "tokens_per_sec": n_toks / max(elapsed, 1e-6)}


def cmd_inference(args) -> None:
    model_dir = Path(args.model)
    if not model_dir.exists():
        print(f"ERROR: model dir not found: {model_dir}", file=sys.stderr)
        sys.exit(2)

    t_load = time.time()
    result: dict[str, Any]
    try:
        if _is_vl(model_dir):
            model, processor = _load_vlm(model_dir)
            load_s = time.time() - t_load
            result = _generate_vl(
                model, processor, args.prompt, args.max_tokens,
                args.image, args.video, temperature=args.temperature,
                enable_thinking=not args.no_thinking,
            )
        else:
            model, tokenizer = _load_llm(model_dir)
            load_s = time.time() - t_load
            result = _generate_text(
                model, tokenizer, args.prompt, args.max_tokens, args.temperature,
                enable_thinking=not args.no_thinking,
            )
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if args.json:
            print(json.dumps({"error": msg, "model": str(model_dir)}, indent=None))
        else:
            print(f"ERROR: {msg}", file=sys.stderr)
        sys.exit(3)

    result["load_time_s"] = load_s
    result["peak_rss_mb"] = _resolve_resource_mb()
    result["model"] = str(model_dir)

    if args.json:
        print(json.dumps(result, indent=None))
    else:
        print(result["text"])


def register(subparsers) -> None:
    p = subparsers.add_parser("inference", help="Generate from a converted JANG/JANGTQ model")
    p.add_argument("--model", required=True, help="Path to converted model dir")
    p.add_argument("--prompt", required=True, help="Prompt text")
    p.add_argument("--max-tokens", type=int, default=50, help="Max new tokens")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--image", help="Image path (VL models)")
    p.add_argument("--video", help="Video path (video VL models)")
    p.add_argument("--json", action="store_true", help="JSON output with timing")
    # M121 (iter 45): short-answer smoke-test toggle for reasoning models.
    # GLM-5.1, Qwen3.6, and MiniMax M2.7 chat templates default to
    # enable_thinking=True, wrapping the prompt with a <think>…</think> block
    # that eats 100+ tokens. For wizard smoke tests with --max-tokens 150,
    # pass --no-thinking to skip the reasoning wrapper and see a direct answer.
    # Non-reasoning templates silently ignore the kwarg.
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="Skip the chat template's <think> block on reasoning models "
             "(GLM-5.1 / Qwen3.6 / MiniMax M2.7) — use for short-answer smoke tests",
    )
    p.set_defaults(func=cmd_inference)
