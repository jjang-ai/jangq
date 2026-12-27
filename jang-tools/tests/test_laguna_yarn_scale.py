"""YaRN's attention_factor is the final scale of the rotated channels."""
import pytest

mx = pytest.importorskip("mlx.core")

from jang_tools.laguna.config import LagunaConfig
from jang_tools.laguna.model import LagunaAttention


# 1.0 stands for the usual 0.1 * ln(32) + 1, as in some published packs.
@pytest.mark.parametrize("setting, scale", [(1.25, 1.25), (1.3465735902799727, 1.3465736), (1.0, 1.3465736)])
def test_yarn_attention_factor_scales_only_rotated_channels(setting, scale):
    cfg = LagunaConfig(
        hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_hidden_layers=2, max_position_embeddings=131072, sliding_window=8,
        layer_types=["full_attention", "sliding_attention"], num_attention_heads_per_layer=[4, 4],
        rope_parameters={
            "full_attention": dict(rope_type="yarn", factor=32.0, original_max_position_embeddings=4096,
                                   attention_factor=setting, rope_theta=500000.0, partial_rotary_factor=0.5),
            "sliding_attention": dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=1.0),
        },
    )
    full, sliding = (LagunaAttention(cfg, i) for i in range(2))
    x = mx.arange(1, 25, dtype=mx.float32).reshape(1, 1, 3, 8)

    # A rotation preserves length, so the rotated half gains exactly the scale.
    y = full._rope(x, offset=8192)
    assert mx.allclose(mx.linalg.norm(y[..., :4], axis=-1), scale * mx.linalg.norm(x[..., :4], axis=-1))
    assert mx.array_equal(y[..., 4:], x[..., 4:])
    y = sliding._rope(x, offset=8192)
    assert mx.allclose(mx.linalg.norm(y, axis=-1), mx.linalg.norm(x, axis=-1))
