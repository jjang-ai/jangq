"""Hy3 all-affine JANG conversion policy checks."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_hy3_jang_converter_exists_for_smallest_all_affine():
    path = ROOT / "jang_tools" / "convert_hy3_jang.py"

    assert path.exists()


def test_hy3_jang_smallest_policy_uses_all_affine_2_2_2_and_group128():
    from jang_tools.convert_hy3_jang import classify_tensor, profile_policy

    policy = profile_policy("JANG_2L")

    assert policy.group_size == 128
    assert policy.routed_bits == {
        "gate_proj": 2,
        "up_proj": 2,
        "down_proj": 2,
    }
    assert policy.attention_bits == 8
    assert policy.shared_expert_bits == 8
    assert policy.dense_ffn_bits == 8
    assert policy.embed_bits == 6
    assert policy.lm_head_bits == 8

    assert classify_tensor(
        "model.layers.1.mlp.experts.7.gate_proj.weight", policy
    ) == (2, "affine")
    assert classify_tensor(
        "model.layers.1.mlp.experts.7.up_proj.weight", policy
    ) == (2, "affine")
    assert classify_tensor(
        "model.layers.1.mlp.experts.7.down_proj.weight", policy
    ) == (2, "affine")
    assert classify_tensor("model.layers.1.self_attn.q_proj.weight", policy) == (
        8,
        "affine",
    )
    assert classify_tensor(
        "model.layers.1.mlp.shared_mlp.gate_proj.weight", policy
    ) == (8, "affine")
    assert classify_tensor("model.embed_tokens.weight", policy) == (6, "affine")
    assert classify_tensor("lm_head.weight", policy) == (8, "affine")
    assert classify_tensor("model.layers.1.mlp.router.gate.weight", policy) == (
        16,
        "passthrough",
    )
    assert classify_tensor("model.layers.1.mlp.expert_bias", policy) == (
        16,
        "passthrough",
    )


def test_hy3_jang_2l_drops_mtp_by_default():
    """The smallest-affine profile ships WITHOUT the MTP head: native
    speculative decode measured a ~-3% net loss on the 2-bit routed backbone
    (2026-07-10). Preserving it is still possible via --mtp-policy."""
    from jang_tools.convert_hy3_jang import profile_policy

    assert profile_policy("JANG_2L").mtp_policy == "drop"


def test_hy3_jang_smallest_policy_can_preserve_mtp_explicitly():
    from jang_tools.convert_hy3_jang import classify_tensor, profile_policy

    policy = profile_policy("JANG_2L", mtp_policy="preserve-affine8")

    assert policy.mtp_policy == "preserve-affine8"
    assert classify_tensor("model.layers.80.eh_proj.weight", policy) == (8, "affine")
    assert classify_tensor("model.layers.80.enorm.weight", policy) == (
        16,
        "passthrough",
    )
    assert classify_tensor(
        "model.layers.80.mlp.experts.7.down_proj.weight", policy
    ) == (8, "affine")
    assert classify_tensor("model.layers.80.mlp.expert_bias", policy) == (
        16,
        "passthrough",
    )


def test_hy3_jang_2k_policy_is_all_affine_2_2_3_and_drops_mtp():
    from jang_tools.convert_hy3_jang import classify_tensor, profile_policy

    policy = profile_policy("JANG_2K")

    assert policy.group_size == 128
    assert policy.routed_bits == {
        "gate_proj": 2,
        "up_proj": 2,
        "down_proj": 3,
    }
    assert policy.mtp_policy == "drop"
    assert classify_tensor(
        "model.layers.1.mlp.experts.7.gate_proj.weight", policy
    ) == (2, "affine")
    assert classify_tensor(
        "model.layers.1.mlp.experts.7.up_proj.weight", policy
    ) == (2, "affine")
    assert classify_tensor(
        "model.layers.1.mlp.experts.7.down_proj.weight", policy
    ) == (3, "affine")
    assert classify_tensor("model.layers.80.eh_proj.weight", policy) == (
        0,
        "drop",
    )


def test_hy3_chat_sampling_defaults_keep_tail_floors():
    """The 2-bit routed tail loops at temp 0.9 with top_p>=0.95 (audited
    2026-07-10). The stamped chat defaults must keep at least one tail floor
    (top_p <= 0.9 or min_p >= 0.05) so app users never get untruncated
    sampling by default on a 2-bit routed backbone."""
    from jang_tools.convert_hy3_jang import HY3_CHAT_SAMPLING_DEFAULTS as d

    top_p_floor = d.get("top_p", 1.0) <= 0.9
    min_p_floor = d.get("min_p", 0.0) >= 0.05
    assert top_p_floor or min_p_floor
    assert d.get("top_k", 0) >= 0  # -1 is not a valid engine value
