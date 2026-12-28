"""The readiness verdict must reflect the projections the audit actually checked."""
import numpy as np
import pytest

from jang_tools.format.writer import write_jang_v2_model
from jang_tools.pipeline.int8_prefill_eval import audit_bundle_mac_int8


@pytest.mark.parametrize("vocab, ready", [(128, True), (129, False)])
def test_audit_checks_tile_alignment_of_each_projection(tmp_path, vocab, ready):
    rng = np.random.default_rng(1)
    weights = {}
    for name, rows in [("model.embed_tokens", vocab), ("model.layers.0.self_attn.q_proj", 128),
                       ("lm_head", vocab)]:
        weights[name + ".weight"] = rng.integers(0, 2**32, (rows, 16), dtype=np.uint32)
        weights[name + ".scales"] = np.ones((rows, 2), dtype=np.float16)
        weights[name + ".biases"] = np.full((rows, 2), -8, dtype=np.float16)
    write_jang_v2_model(tmp_path, weights, {"vocab_size": vocab}, {})

    result = audit_bundle_mac_int8(tmp_path)
    assert result["modules_sampled"] == 2  # Skip the embedding lookup.
    assert result["nax_tile_aligned_pct"] == (100 if ready else 50)
    assert result["nax_prefill_ready"] is ready


def test_audit_without_quantized_projections_cannot_confirm_readiness(tmp_path):
    weights = {"model.layers.0.self_attn.q_proj.weight": np.ones((128, 128), np.float16)}
    write_jang_v2_model(tmp_path, weights, {}, {})

    result = audit_bundle_mac_int8(tmp_path)
    assert result["modules_sampled"] == 0
    assert not result["nax_prefill_ready"]
    assert result["nax_tile_aligned_pct"] == 0
    assert result["warnings"]
