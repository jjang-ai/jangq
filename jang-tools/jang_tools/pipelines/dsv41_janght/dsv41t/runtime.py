"""Verification runtime for the DSV4.1-Flash-1017 JANGHT bundle (INTERNAL, 2026-10-24).

Exactly the code proposed for jang_tools.dsv41 (scripts/janght_runtime/janght.py, installed here as
jang_tools.dsv41.janght): DSV41 + init_janght (mxfp8 / affine-8 / vMLX JANGT experts / vision / engram/) and DSparkJT
for jang_tools.dsv41.dspark.DSparkRunner (speculative greedy, token-identical to plain greedy)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.expanduser("~/dsv41/vmlx-v41-janght")); sys.path.insert(0, os.path.expanduser("~/dsv41/scripts"))
import jang_tools.dsv41.model as M  # noqa: E402
from jang_tools.dsv41.janght import init_janght, DSparkJT  # noqa: E402


class DSV41JT(M.DSV41):
    def __init__(self, bundle, engram_dir=None, wired=True):
        init_janght(self, bundle, engram_dir=engram_dir, wired=wired)

    def load_dspark(self):
        return DSparkJT(self)
