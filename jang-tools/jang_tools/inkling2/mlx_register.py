"""Register the Inkling2 family with mlx_lm.

Import side effect:

    from jang_tools.inkling2 import mlx_register  # noqa: F401

makes ``mlx_lm.utils.load_model`` resolve ``model_type`` ``inkling2`` (the
multimodal wrapper the checkpoint reports, text stack under ``text_config``)
and ``inkling2_text``, plus Inkling-2-Mini's ``inkling2_loop`` / ``inkling2_loop_text``
(same module; ``ModelArgs`` switches on the loop config). Loaders must import ``jang_tools.inkling2`` BEFORE
building the MLX skeleton.
"""

from __future__ import annotations

import importlib
import sys

_MODEL_TYPES = ("inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text")


def register() -> None:
    from jang_tools.inkling2 import model as mlx_model

    for name in _MODEL_TYPES:
        sys.modules[f"mlx_lm.models.{name}"] = mlx_model
    try:
        mlx_lm_models = importlib.import_module("mlx_lm.models")
        if hasattr(mlx_lm_models, "_MODEL_MAPPING"):
            for name in _MODEL_TYPES:
                mlx_lm_models._MODEL_MAPPING[name] = mlx_model  # type: ignore[attr-defined]
    except Exception as exc:  # pragma: no cover - registration is best-effort
        setattr(mlx_model, "_jang_register_warning", repr(exc))


register()
