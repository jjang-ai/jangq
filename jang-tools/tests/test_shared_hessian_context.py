"""Calibrated affine / JANGH encoding: right device, one factorization per Hessian, same bytes."""
from __future__ import annotations

import weakref

import numpy as np
import pytest
import torch

from jang_tools.pipeline import janght_builder, mismatch_gptq
from jang_tools.pipeline.janght_builder import encode_tensor_affine_torch, encode_tensor_jangh_torch
from jang_tools.pipeline.mismatch_gptq import MismatchStats, StreamingMismatchAccumulator

E, N, K = 3, 64, 128
ENCODERS = {
    "affine": (lambda w, st, **kw: encode_tensor_affine_torch(w, bits=4, stats_list=st, **kw), 1),
    "jangh": (lambda w, st, **kw: encode_tensor_jangh_torch(w, bits=3, stats_list=st, **kw), 2),
}


def _stats(seed: int) -> MismatchStats:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(512, K, generator=g) * torch.linspace(0.1, 3.0, K)
    acc = StreamingMismatchAccumulator(K)
    acc.update(x + 0.1 * torch.randn(512, K, generator=g), x)
    return acc.finalize()


@pytest.mark.parametrize("name", ENCODERS)
def test_shared_hessian_is_factorized_once_with_identical_output(name, monkeypatch):
    encode, per_hessian = ENCODERS[name]
    w = torch.randn(E, N, K, generator=torch.Generator().manual_seed(9)) * 0.02
    a, b = _stats(1), _stats(2)
    calls = []
    real = mismatch_gptq.factorize_damped_hessian
    monkeypatch.setattr(mismatch_gptq, "factorize_damped_hessian", lambda *x, **k: calls.append(1) or real(*x, **k))

    for stats, distinct in (([a, a, a], 1), ([a, b, b], 2)):
        calls.clear()
        got = encode(w, stats)
        assert len(calls) == distinct * per_hessian
        for e in range(E):
            alone = encode(w[e : e + 1], [stats[e]])
            for x, y in zip(got[:-1], alone[:-1]):
                np.testing.assert_array_equal(x[e], y[0])


@pytest.mark.parametrize("name", ENCODERS)
def test_previous_context_is_freed_before_the_next(name, monkeypatch):
    made, alive = [], []
    real = janght_builder.compute_mismatch_context

    def _compute(stats, **kw):
        alive.append(sum(ref() is not None for ref in made))
        ctx = real(stats, **kw)
        made.extend(weakref.ref(x) for x in map(ctx.get, ("L", "Hinv", "U", "P")))
        return ctx

    monkeypatch.setattr(janght_builder, "compute_mismatch_context", _compute)
    ENCODERS[name][0](torch.randn(E, N, K) * 0.02, [_stats(1), _stats(2), _stats(3)])
    assert made and alive == [0, 0, 0]


@pytest.mark.parametrize("name", ENCODERS)
def test_calibration_moves_to_the_encode_device(name, monkeypatch):
    class Reached(Exception):
        pass

    def _record(stats, **_kw):
        raise Reached({stats.H_q.device.type, stats.C.device.type, stats.D.device.type})

    monkeypatch.setattr(janght_builder, "compute_mismatch_context", _record, raising=False)
    monkeypatch.setattr(mismatch_gptq, "compute_mismatch_context", _record)
    # "meta" stands in for a GPU: a CPU-only machine can still see where the work would run
    with pytest.raises(Reached) as hit:
        ENCODERS[name][0](torch.zeros(1, N, K), [_stats(1)], device=torch.device("meta"))
    assert hit.value.args[0] == {"meta"}
