"""Greedy MTP must leave the same continuation as ordinary decode."""
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.nemotron_h")
from mlx_lm.models.nemotron_h import Model, ModelArgs

from jang_tools.nemotron_mtp import NemotronHMTP
from jang_tools.nemotron_mtp_decode import generate_d1, generate_dn


class Target(Model):
    def make_cache(self):
        self._saved = super().make_cache()
        return self._saved


def target():
    mx.random.seed(1)
    return Target(ModelArgs(
        model_type="nemotron_h", vocab_size=16, hidden_size=32,
        intermediate_size=64, max_position_embeddings=128,
        num_attention_heads=4, num_key_value_heads=2, attention_bias=False,
        mamba_num_heads=4, mamba_head_dim=8, mamba_proj_bias=False,
        ssm_state_size=32,  # the Metal kernel of MLX-LM needs a multiple of 32
        conv_kernel=4, n_groups=1, mlp_bias=False,
        layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True,
        hybrid_override_pattern="M*-*", head_dim=8, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16, n_group=1, n_routed_experts=4,
        n_shared_experts=1, topk_group=1, num_experts_per_tok=2,
        norm_topk_prob=True, routed_scaling_factor=1.0,
    ))


def compare(model, draft, depth, limit, eos):
    prompt = [5, 2, 7, 1, 3]
    tok = SimpleNamespace(eos_token_ids=eos)
    plain, _, _ = generate_d1(model, tok, prompt, limit)
    reference = model._saved
    actual, _, stats = generate_dn(model, tok, draft, prompt, limit, depth)
    assert actual == plain
    assert model._saved[1].offset == reference[1].offset
    follow_up = mx.array([[9, 2, 5]])
    assert mx.allclose(model(follow_up, cache=model._saved),
                       model(follow_up, cache=reference), atol=1e-3)
    return stats


@pytest.mark.parametrize("depth", [2, 3])
def test_real_mtp_rejection_and_next_turn(depth):
    model = target()
    stats = compare(model, NemotronHMTP(model.args), depth, 8, [14])
    assert stats["accepted"] < stats["proposed"]


@pytest.mark.parametrize("limit,stop", [(1, False), (2, False), (6, True)])
def test_matching_proposals_at_limit_or_eos(limit, stop):
    model = target()
    # Use the target's own first predictions to guarantee a matching draft.
    model.lm_head.weight = mx.eye(16, 32)
    tokens, _, _ = generate_d1(model, SimpleNamespace(eos_token_ids=[-1]),
                               [5, 2, 7, 1, 3], 4)
    assert tokens[0] != tokens[1]
    proposals = iter(tokens[1:])

    def draft(embedding, hidden, cache):
        return model.lm_head.weight[next(proposals, 0)][None, None, :]

    compare(model, draft, 3, limit, [-1, tokens[1]] if stop else [-1])


def test_compare_rejects_extra_tokens_after_matching_prefix(monkeypatch):
    from jang_tools import nemotron_mtp_decode as decode

    tok = SimpleNamespace(encode=lambda text: [1], apply_chat_template=lambda *a, **k: "")
    monkeypatch.setattr(decode, "load", lambda path: (None, tok))
    monkeypatch.setattr(decode, "load_mtp", lambda *a: object())
    monkeypatch.setattr(decode, "generate_d1", lambda *a: ([2, 3], 1, {}))
    stats = dict(accepted=1, proposed=1, steps=1)
    monkeypatch.setattr(decode, "generate_dn", lambda *a, **k: ([2, 3, 4], 1, stats))
    assert decode.compare("tiny") != 0
