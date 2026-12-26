"""Stacking per-expert weights keeps one source tensor in memory at a time."""
from __future__ import annotations

import weakref

import pytest
import torch

from jang_tools.pipeline.janght_builder import _stack_as_f32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_same_values_as_torch_stack_with_one_source_alive(dtype):
    source = {f"e{i}": torch.randn(6, 8, generator=torch.Generator().manual_seed(i)).to(dtype) for i in range(5)}
    loaded: list[weakref.ref] = []

    def load(key: str) -> torch.Tensor:
        assert not [r for r in loaded if r() is not None], "earlier experts are still in memory"
        t = source[key].clone()
        loaded.append(weakref.ref(t))
        return t

    got = _stack_as_f32(list(source), load)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.stack([t.float() for t in source.values()]))


def test_uneven_experts_are_refused():
    shapes = {"a": (4, 8), "b": (1, 8)}
    with pytest.raises(ValueError, match="b: shape"):
        _stack_as_f32(list(shapes), lambda k: torch.zeros(shapes[k]))
