"""The K-profile budget includes the extra bits on the first and last layers."""

import numpy as np

from jang_tools.allocate import allocate_bits_budget, allocate_bits_budget_compact


def test_compensation_stops_when_layer_bonus_has_paid_the_balance():
    # Four layers, hidden size 64, grouped attention, MLP width 256.
    # Each counts as a first or last layer. Block size is 64.
    info = [("model.embed_tokens.weight", 64)]
    for layer in range(4):
        prefix = f"model.layers.{layer}."
        for proj, rows in (("q", 64), ("k", 16), ("v", 16), ("o", 64)):
            info.append((f"{prefix}self_attn.{proj}_proj.weight", rows))
        for proj in ("gate", "up", "down"):
            info.append((f"{prefix}mlp.{proj}_proj.weight", 256))

    # Attention at 8 and MLPs at 5 cost 640*4 + 3072 = 5632 extra bits
    # per block position. Eleven 5 -> 3 cuts save exactly 11*256*2.
    plan = allocate_bits_budget_compact(info, target_bits=4)
    assert sum(plan[name] * n for name, n in info) == 4 * sum(n for _, n in info)
    assert sum(bits == 5 for bits in plan.values()) == 1
    assert plan == allocate_bits_budget_compact(info, target_bits=4)

    names = [name for name, n in info for _ in range(n)]
    expanded = allocate_bits_budget(names, target_bits=4)
    np.testing.assert_array_equal(expanded, [plan[name] for name in names])
