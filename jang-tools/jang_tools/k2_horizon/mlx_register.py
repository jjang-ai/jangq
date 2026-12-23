"""Register ``k2_horizon`` with mlx_lm so ``mlx_lm.load()`` / ``mlx_lm.generate`` find the model.

    from jang_tools.k2_horizon import mlx_register  # noqa: F401
"""

from __future__ import annotations

import sys


def register() -> None:
    from jang_tools.k2_horizon import model as mlx_model

    sys.modules["mlx_lm.models.k2_horizon"] = mlx_model


register()
