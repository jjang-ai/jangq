"""Splitting next to a backtick must not end a thinking block."""
import pytest

from jang_tools.reasoning import get_parser


@pytest.mark.parametrize("name", ["qwen3", "deepseek_r1"])
@pytest.mark.parametrize("opening", ["<think>", ""])
@pytest.mark.parametrize("thought", ["check the value", "keep `</think>` inside"])
def test_stream_matches_complete_reply(name, opening, thought):
    parser = get_parser(name)()
    answer = "Done.\n<tool_call>lookup</tool_call>"
    text = opening + thought + "</think>" + answer
    parser.reset_state(think_in_prompt=not opening)
    assert parser.extract_reasoning(text) == (thought, answer)

    for cut in range(1, len(text)):
        parser.reset_state(think_in_prompt=not opening)
        first = parser.extract_reasoning_streaming("", text[:cut], text[:cut])
        last = parser.extract_reasoning_streaming(text[:cut], text, text[cut:], finished=True)
        parts = [piece for piece in (first, last) if piece]
        assert "".join(piece.content or "" for piece in parts) == answer, cut
        assert "".join(piece.reasoning or "" for piece in parts) == thought, cut
