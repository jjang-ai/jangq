"""Register ``kolibri1`` with mlx_lm:  from jang_tools.kolibri1 import mlx_register  # noqa: F401"""

import sys


def register() -> None:
    from jang_tools.kolibri1 import model as mlx_model

    sys.modules["mlx_lm.models.kolibri1"] = mlx_model


register()
