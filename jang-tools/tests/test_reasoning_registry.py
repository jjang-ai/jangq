"""The registry loads all built-ins, even when a caller asks for just one."""

import pytest


def test_import_and_use_qwen_parser():
    from jang_tools.reasoning import get_parser, list_parsers

    for name in list_parsers():
        get_parser(name)()
    assert get_parser("qwen3")().extract_reasoning("<think>why</think>yes") == ("why", "yes")


@pytest.mark.parametrize("name, tag", [
    ("minimax_m3", "mm:think"), ("minimax_m3", "think"),
    ("hy4", "think:opensource"), ("hy4", "thinking"), ("ernie", "ernie:think"),
])
def test_reasoning_markers_across_stream_chunks(name, tag):
    from jang_tools.reasoning import get_parser

    parser = get_parser(name)()
    text = f"<{tag}>why</{tag}>yes"
    assert parser.extract_reasoning(text) == ("why", "yes")
    for i in range(1, len(text)):
        parser.reset_state()
        first = parser.extract_reasoning_streaming("", text[:i], text[:i])
        last = parser.extract_reasoning_streaming(text[:i], text, text[i:], finished=True)
        assert "".join(m.reasoning or "" for m in (first, last) if m) == "why"
        assert "".join(m.content or "" for m in (first, last) if m) == "yes"


def test_adaptive_m3_waits_for_a_marker_or_finish():
    from jang_tools.reasoning import get_parser

    parser = get_parser("minimax_m3")()
    parser.reset_state(adaptive_mode=True)
    assert parser.extract_reasoning_streaming("", "why</mm:", "why</mm:") is None
    msg = parser.extract_reasoning_streaming("why</mm:", "why</mm:think>yes", "think>yes")
    assert (msg.reasoning, msg.content) == ("why", "yes")
    parser.reset_state(adaptive_mode=True)
    assert parser.extract_reasoning_streaming("", "yes", "yes", finished=True).content == "yes"


@pytest.mark.parametrize("name", ["muse_glimmer", "inkling"])
def test_channel_parser_plain_reply(name):
    from jang_tools.reasoning import get_parser

    parser = get_parser(name)()
    msg = parser.extract_reasoning_streaming("", "yes", "yes")
    assert msg.content == "yes"


@pytest.mark.parametrize("name", ["deepseek_r1", "poolside_v1", "glm_think_block", "think_xml"])
def test_tag_cut_by_a_stream_chunk(name):
    from jang_tools.reasoning import get_parser

    parser = get_parser(name)()
    text = f"{parser.start_token}why{parser.end_token}yes"
    for i in range(1, len(text)):
        parser.reset_state()
        first = parser.extract_reasoning_streaming("", text[:i], text[:i])
        last = parser.extract_reasoning_streaming(text[:i], text, text[i:])
        assert "".join(m.reasoning or "" for m in (first, last) if m) == "why"
        assert "".join(m.content or "" for m in (first, last) if m) == "yes"


def test_deepseek_keeps_a_held_back_character():
    from jang_tools.reasoning import get_parser

    parser = get_parser("deepseek_r1")()
    parser.reset_state(think_in_prompt=True)
    text, i = "Check 2 < 3</think>yes", len("Check 2 <")
    first = parser.extract_reasoning_streaming("", text[:i], text[:i])
    last = parser.extract_reasoning_streaming(text[:i], text, text[i:])
    assert "".join(m.reasoning or "" for m in (first, last) if m) == "Check 2 < 3"
    assert last.content == "yes"
