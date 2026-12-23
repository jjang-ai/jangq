"""Inkling2 (thinkingmachines/Inkling-2-Small; Inkling-2-Mini = looped `inkling2_loop`) JANG family: MLX runtime.

Notes and gates: ``runtime notes`` and
``tests/test_inkling2_runtime.py``.
"""

from __future__ import annotations

from .model import (  # noqa: F401
    BlockAttentionResidual,
    DynamicShortConv,
    Inkling2Attention,
    Inkling2Cache,
    Inkling2DecoderLayer,
    Inkling2LayerCache,
    Inkling2MoE,
    Inkling2Router,
    Inkling2TextModel,
    MessageAttentionResidual,
    MessageGate,
    Model,
    ModelArgs,
    RelLogits,
    ShortConv,
    SoftcappedSwiGLU,
    map_key,
    merge_message_queries,
    split_w13,
)
from .load import dequantize_mxfp8, dequantize_nvfp4, nvfp4_native  # noqa: F401
from . import mlx_register  # noqa: F401  (registers mlx_lm.models.inkling2)

__all__ = [
    "Model",
    "ModelArgs",
    "Inkling2Cache",
    "Inkling2LayerCache",
    "Inkling2TextModel",
    "Inkling2DecoderLayer",
    "Inkling2Attention",
    "Inkling2MoE",
    "Inkling2Router",
    "BlockAttentionResidual",
    "DynamicShortConv",
    "RelLogits",
    "ShortConv",
    "SoftcappedSwiGLU",
    "dequantize_mxfp8",
    "dequantize_nvfp4",
    "nvfp4_native",
    "MessageGate",
    "MessageAttentionResidual",
    "merge_message_queries",
    "map_key",
    "split_w13",
]
