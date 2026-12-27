"""05 — Token-by-token streaming with per-frame reasoning vs content split.

Demonstrates the same reasoning-leak guarantees as 02_thinking but at the
streaming boundary: as each token arrives, we maintain the parser state
and emit two SSE-style streams — `reasoning_delta` and `content_delta`
— with no overlap, no leak, and no out-of-order emission.

This is the pattern an OpenAI-compatible server must implement.

Run: python3 05_streaming_generation.py [bundle_path]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

DEFAULT_BUNDLE = Path.home() / ".mlxstudio/models/_bundles/DeepSeek-V4-Flash-JANGTQ"


class StreamingThinkSplitter:
    """Stream parser that splits `<think>...</think>` from final content.

    Tracks state across token boundaries — works even if `<think>` or
    `</think>` arrives split across multiple tokens. Emits `(kind, text)`
    where kind ∈ {"reasoning", "content"} and text is the new fragment
    since the last call.
    """
    OPEN  = "<think>"
    CLOSE = "</think>"

    def __init__(self, enable_thinking: bool):
        self.in_thought = False
        self.expecting_open = enable_thinking
        self.pending = ""    # buffered chars not yet committed (for tag boundary)
        self.reasoning = ""
        self.content = ""

    def feed(self, new_text: str, *, final=False):
        """Returns list of (kind, fragment) for this delta."""
        out = []
        self.pending += new_text
        # Resolve as much of pending as possible
        while self.pending:
            if self.expecting_open:
                idx = self.pending.find(self.OPEN)
                if idx == -1:
                    # No <think> yet — could be partial. Hold last len(OPEN)-1 chars.
                    safe = self.pending if final else self.pending[:1 - len(self.OPEN)]
                    if safe:
                        self.content += safe
                        out.append(("content", safe))
                        self.pending = self.pending[len(safe):]
                    return out
                # Pre-tag content goes to content
                pre = self.pending[:idx]
                if pre:
                    self.content += pre
                    out.append(("content", pre))
                self.pending = self.pending[idx + len(self.OPEN):]
                self.in_thought = True
                self.expecting_open = False
                continue
            if self.in_thought:
                idx = self.pending.find(self.CLOSE)
                if idx == -1:
                    # Hold last len(CLOSE)-1 chars in case of partial
                    safe = self.pending if final else self.pending[:1 - len(self.CLOSE)]
                    if safe:
                        self.reasoning += safe
                        out.append(("reasoning", safe))
                        self.pending = self.pending[len(safe):]
                    return out
                # In-thought content
                pre = self.pending[:idx]
                if pre:
                    self.reasoning += pre
                    out.append(("reasoning", pre))
                self.pending = self.pending[idx + len(self.CLOSE):]
                self.in_thought = False
                continue
            # After </think> → all content
            self.content += self.pending
            out.append(("content", self.pending))
            self.pending = ""
            return out
        return out


def main():
    bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BUNDLE
    if not bundle.exists():
        print(f"bundle not found: {bundle}"); sys.exit(2)

    os.environ.setdefault("DSV4_LONG_CTX", "1")
    import mlx.core as mx
    mx.set_memory_limit(int(os.environ.get("JANG_MEMORY_LIMIT_GB", "200")) * 1024**3)

    from jang_tools.load_jangtq import load_jangtq_model
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    from jang_tools._generation import collect_eos_ids, decode_delta
    from jang_tools.dsv4.runtime import _inject_chat_template

    print(f"=== Loading DSV4-Flash from {bundle.name} ===", flush=True)
    t0 = time.time()
    model, tok = load_jangtq_model(str(bundle))
    _inject_chat_template(tok, str(bundle))
    print(f"  loaded in {time.time()-t0:.1f}s\n", flush=True)

    prompt = "What is 17 + 28? Think briefly, then answer."
    text = tok.apply_chat_template(
        [{"role":"user","content":prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    ids = mx.array(tok.encode(text))

    splitter = StreamingThinkSplitter(enable_thinking=True)
    sampler = make_sampler(temp=0.6, top_p=0.95)
    print("=== Streaming ===")
    print(f"USER: {prompt}\n")
    last_kind = None

    def emit(delta, *, final=False):
        nonlocal last_kind
        for kind, frag in splitter.feed(delta, final=final):
            if kind != last_kind:
                print(f"\n[{kind.upper()}] ", end="", flush=True)
                last_kind = kind
            print(frag, end="", flush=True)

    eos_ids = collect_eos_ids(tok, bundle)
    out_ids = []
    sent = 0
    for tid, _ in generate_step(prompt=ids, model=model, max_tokens=512, sampler=sampler):
        if int(tid) in eos_ids:
            break
        out_ids.append(int(tid))
        delta = decode_delta(tok, out_ids, sent)
        sent += len(delta)
        emit(delta)
    emit(decode_delta(tok, out_ids, sent, final=True), final=True)
    print("\n\n=== Final ===")
    print(f"reasoning: {len(splitter.reasoning)} chars")
    print(f"content:   {splitter.content!r}")
    # Leak audit
    for tag in ("<think>", "</think>"):
        if tag in splitter.content:
            print(f"FAIL — {tag!r} leaked into content"); sys.exit(3)
    print("PASS — streaming split clean")


if __name__ == "__main__":
    main()
