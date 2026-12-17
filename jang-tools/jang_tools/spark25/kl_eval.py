"""Held-out KL / top-1 / flip-curve eval for Spark-X2.5 JANG bundles.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-08.

The scoring itself is family-agnostic and is reused verbatim from
``jang_tools.minicpm5.kl_eval`` (2026-09-07): mean/median KL in bits against
the bf16 source, top-1 agreement, and the margin-conditioned flip curve whose
monotone-decreasing shape is the healthy signature
(``feedback_margin_conditioned_flip_test``).

The only thing Spark needs on top is the runtime: ``spark2_5`` exists in no
released mlx-lm, so ``mlx_lm.load`` cannot resolve the architecture until the
vendored vMLX port is registered under ``mlx_lm.models.spark2_5``.  Registering
inside ``main`` — before the delegate does its own ``from mlx_lm import load``
— is what makes the control and every arm load the SAME class.

The eval corpus must differ from the calibration corpus; the delegate asserts
that, and the default calibration corpus here is the one
``jang_tools.spark25.calibrate`` actually used (corpus_v3), not minicpm5's.

Usage::

    python -m jang_tools.spark25.kl_eval <bf16-src> <bundle> [<bundle> ...] \
        [--n 64] [--max-tokens 512] [--out results.json]
"""

from __future__ import annotations

import sys

CALIB_CORPUS = "/path/to/corpus_v3.jsonl"


def main(argv: list[str]) -> int:
    from vmlx_engine.models.spark2_5 import register_spark2_5_runtime

    register_spark2_5_runtime()
    from jang_tools.minicpm5 import kl_eval as _base

    # The delegate defaults --calib-corpus to minicpm5's; Spark calibrated on
    # corpus_v3, so pin it here or the "eval corpus IS the calibration corpus"
    # guard would compare against the wrong file and pass vacuously.
    if not any(a == "--calib-corpus" for a in argv):
        argv = list(argv) + ["--calib-corpus", CALIB_CORPUS]
    return _base.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
