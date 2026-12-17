"""Tool-call parser for MiniCPM5's XML dialect — and the mlx_lm plumbing for it.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-07.

**Why this file exists.** mlx_lm selects a tool parser by *string-searching the
chat template* (``tokenizer_utils._infer_tool_parser``).  MiniCPM5-2B's template
matches **none** of the eleven built-in parsers — verified against every literal
in that function:

    <minimax:tool_call> 0   <|tool_call> 0   <start_function_call> 0
    <longcat_tool_call> 0   <arg_key>    0   [TOOL_CALLS]          0
    <tool_call>         0   <|tool_list_start|> 0 ...

so ``_infer_tool_parser`` returns ``None`` and every tool call the model emits
is passed through as **raw assistant text, silently**.  Nothing errors; tool
calling just does not work.  This is exactly the LFM2.5 failure recorded in
``project_lfm_tool_parser_fix``, and the Ling-3.0 one in
``project_ling3_tiny_jang`` ("XML-arg tool calls need custom parser").

The dialect, from the model's own template
------------------------------------------
::

    <function name="get_weather"><param name="city">Seoul</param></function>

Properties a parser MUST handle, each covered by a test vector below:

* **CDATA wrapping.**  The template wraps a value in ``<![CDATA[ ... ]]>``
  whenever it contains ``<``, ``&`` or a newline.  A parser that ignores CDATA
  returns the literal ``<![CDATA[...]]>`` text as the argument value.
* **Multi-line values** are legal and common (code arguments).
* **Multiple calls** may appear in one assistant turn, concatenated.
* **Reasoning first.**  ``<think>...</think>`` precedes calls and must not be
  scanned for functions.
* **Types come from the schema.**  Values are emitted raw, so ``"3"`` is the
  string "3" or the integer 3 depending on the tool's declared parameter type;
  with no schema the raw string is returned rather than guessed.

Module contract for mlx_lm
--------------------------
``tool_call_start`` / ``tool_call_end`` / ``parse_tool_call(text, tools)`` are
the three names ``mlx_lm.server`` imports from a tool-parser module.
:func:`install` monkey-patches ``_infer_tool_parser`` so a MiniCPM5 template
resolves here; :func:`bundle_hint` returns the metadata a bundle should carry so
a runtime that reads ``jang_config`` can wire it without patching.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Optional

__all__ = [
    "tool_call_start",
    "tool_call_end",
    "parse_tool_call",
    "parse_tool_calls",
    "install",
    "bundle_hint",
    "TEMPLATE_MARKER",
]

# The literal that identifies this dialect in a chat template. Both halves are
# required: `<function name="` alone would also match prose about functions.
TEMPLATE_MARKER = ('<function name="', "<param name=")

tool_call_start = '<function name="'
tool_call_end = "</function>"

_CALL_RE = re.compile(r'<function\s+name="([^"]+)"\s*>(.*?)</function>', re.DOTALL)
_PARAM_RE = re.compile(r'<param\s+name="([^"]+)"\s*>(.*?)</param>', re.DOTALL)
_CDATA_RE = re.compile(r"^\s*<!\[CDATA\[(.*?)\]\]>\s*$", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

_STRING_TYPES = {"string", "str", "text", "varchar", "char", "enum"}
_BOOL_TYPES = {"boolean", "bool", "binary"}
_OBJ_TYPES = {"object", "array", "arr"}


def _schema_for(func_name: str, tools: Optional[Any]) -> dict:
    if not tools:
        return {}
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not fn:
            fn = tool if isinstance(tool, dict) and "name" in tool else None
        if fn and fn.get("name") == func_name:
            return (fn.get("parameters") or {}).get("properties", {}) or {}
    return {}


def _unwrap_cdata(value: str) -> str:
    m = _CDATA_RE.match(value)
    return m.group(1) if m else value


def _coerce(value: str, name: str, schema: dict) -> Any:
    """Convert a raw string value using the tool schema.

    With no schema entry the RAW STRING is returned. Guessing would silently
    turn a version string like "3.10" into a float, or an ID like "007" into 7.
    """
    spec = schema.get(name)
    if not spec:
        return value
    ptype = str(spec.get("type", "string")).strip().lower()
    if ptype in _STRING_TYPES:
        return value
    if value.strip().lower() == "null":
        return None
    try:
        if ptype.startswith(("int", "uint", "long", "short", "unsigned")):
            return int(value.strip())
        if ptype.startswith(("num", "float", "double")):
            f = float(value.strip())
            return int(f) if f.is_integer() else f
        if ptype in _BOOL_TYPES:
            return value.strip().lower() in ("true", "1", "yes")
        if ptype in _OBJ_TYPES or ptype.startswith(("dict", "list")):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        # A malformed value is returned verbatim rather than dropped: the caller
        # can see and report what the model actually emitted.
        return value
    return value


def parse_tool_calls(model_output: str, tools: Optional[Any] = None) -> list[dict]:
    """Parse every ``<function>`` block in an assistant turn. Reasoning is stripped."""
    text = _THINK_RE.sub("", model_output)
    calls: list[dict] = []
    for name, body in _CALL_RE.findall(text):
        schema = _schema_for(name, tools)
        args: dict[str, Any] = {}
        for pname, raw in _PARAM_RE.findall(body):
            args[pname] = _coerce(_unwrap_cdata(raw), pname, schema)
        calls.append({"name": name, "arguments": args})
    return calls


def parse_tool_call(model_output: str, tools: Optional[Any] = None) -> dict:
    """mlx_lm contract: parse ONE call out of a tool-state segment."""
    calls = parse_tool_calls(model_output, tools)
    if not calls:
        # The server hands us a segment it already decided is a tool call, so an
        # empty parse is a real defect, not an empty result.
        raise ValueError(f"no <function> block in tool segment: {model_output[:200]!r}")
    return calls[0]


def matches_template(chat_template: Optional[str]) -> bool:
    return isinstance(chat_template, str) and all(m in chat_template for m in TEMPLATE_MARKER)


PARSER_NAME = "minicpm5"


def install() -> None:
    """Teach mlx_lm to select this parser for MiniCPM5 templates.

    Two steps, and BOTH are required:

    1. Register this module as ``mlx_lm.tool_parsers.minicpm5`` in
       ``sys.modules``.  mlx_lm resolves a parser with
       ``importlib.import_module(f"mlx_lm.tool_parsers.{name}")``, so the name it
       is given must be a bare module name inside that package — a dotted path
       like ``jang_tools.minicpm5.tool_parser`` makes the import fail and takes
       the whole ``load()`` down with it.  ``import_module`` consults
       ``sys.modules`` first, so pre-seeding the entry is enough.
    2. Wrap ``_infer_tool_parser`` so a MiniCPM5 template resolves to that name.
       Wrapping rather than replacing keeps every existing family resolving
       exactly as before.

    Idempotent.
    """
    import sys

    from mlx_lm import tokenizer_utils as tu

    if getattr(tu, "_minicpm5_tool_parser_installed", False):
        return

    sys.modules.setdefault(f"mlx_lm.tool_parsers.{PARSER_NAME}", sys.modules[__name__])

    original = tu._infer_tool_parser

    def patched(chat_template):
        got = original(chat_template)
        if got is None and matches_template(chat_template):
            return PARSER_NAME
        return got

    tu._infer_tool_parser = patched
    tu._minicpm5_tool_parser_installed = True


def bundle_hint() -> dict:
    """Metadata for ``jang_config.json`` so a runtime can wire this without patching."""
    return {
        "dialect": "minicpm5_xml_function",
        "parser_module": "jang_tools.minicpm5.tool_parser",
        "mlx_lm_parser_name": PARSER_NAME,
        "install": "jang_tools.minicpm5.tool_parser.install() before mlx_lm.load()",
        "tool_call_start": tool_call_start,
        "tool_call_end": tool_call_end,
        "cdata_wrapped_values": True,
        "note": (
            "mlx_lm's _infer_tool_parser matches NONE of the built-in literals "
            "against this template; without this parser tool calls are emitted "
            "as unparsed assistant text with no error."
        ),
    }


# ── contract tests ────────────────────────────────────────────────────────

_VECTORS: list[tuple[str, str, Optional[list], list[dict]]] = [
    (
        "simple",
        '<function name="get_weather"><param name="city">Seoul</param></function>',
        None,
        [{"name": "get_weather", "arguments": {"city": "Seoul"}}],
    ),
    (
        "typed by schema",
        '<function name="f"><param name="n">3</param><param name="s">3</param></function>',
        [{"function": {"name": "f", "parameters": {"properties": {
            "n": {"type": "integer"}, "s": {"type": "string"}}}}}],
        [{"name": "f", "arguments": {"n": 3, "s": "3"}}],
    ),
    (
        "cdata multiline",
        '<function name="run"><param name="code"><![CDATA[if a < b:\n    x & y\n]]></param></function>',
        None,
        [{"name": "run", "arguments": {"code": "if a < b:\n    x & y\n"}}],
    ),
    (
        "two calls after reasoning",
        '<think>I should check both.</think>Sure.\n'
        '<function name="a"><param name="x">1</param></function>'
        '<function name="b"><param name="y">2</param></function>',
        None,
        [{"name": "a", "arguments": {"x": "1"}}, {"name": "b", "arguments": {"y": "2"}}],
    ),
    (
        "no schema keeps raw string",
        '<function name="pin"><param name="v">007</param><param name="ver">3.10</param></function>',
        None,
        [{"name": "pin", "arguments": {"v": "007", "ver": "3.10"}}],
    ),
    (
        "a <function> mentioned inside reasoning is not a call",
        '<think>I could call <function name="ghost"><param name="p">1</param></function></think>'
        '<function name="real"><param name="p">1</param></function>',
        None,
        [{"name": "real", "arguments": {"p": "1"}}],
    ),
]


def _self_test() -> None:
    for label, text, tools, expect in _VECTORS:
        got = parse_tool_calls(text, tools)
        if got != expect:
            raise SystemExit(f"TOOL PARSER SELF-TEST FAILED [{label}]\n  got    {got}\n  expect {expect}")
    print(f"TOOL_PARSER_SELF_TEST_OK ({len(_VECTORS)} vectors)")


if __name__ == "__main__":
    _self_test()
