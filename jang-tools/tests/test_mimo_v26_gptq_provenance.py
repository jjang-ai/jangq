import json

import numpy as np
import pytest

from jang_tools.mimo_v2.v26_gptq_provenance import bind_run, validate_conversion


def test_smoke_corpus_cannot_silently_resume_as_full(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text('{"model_type":"mimo_v2"}')
    (src / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    stats = tmp_path / "stats"
    stats.write_bytes(b"calibration-statistics")
    plan = {"stats": str(stats), "awq_alpha": {"1": 0.15}, "profile": "first"}
    output = tmp_path / "gptq"
    tokens = np.arange(32, dtype=np.int32).reshape(4, 8)
    bind_run(output, src, tokens[:1], plan, tau_scale=1.0, damp=0.01)
    bind_run(output, src, tokens[:1], plan, tau_scale=1.0, damp=0.01)
    with pytest.raises(ValueError, match="tokens_"):
        bind_run(output, src, tokens, plan, tau_scale=1.0, damp=0.01)
    assert validate_conversion(output, dict(plan, profile="renamed", gptq_dir=str(output)), src)
    with pytest.raises(ValueError, match="different quantization plan"):
        validate_conversion(output, dict(plan, awq_alpha={"1": 0.25}), src)
    stats.write_bytes(b"different-statistics")
    with pytest.raises(ValueError, match="different calibration statistics"):
        validate_conversion(output, plan, src)


def test_unstamped_existing_codes_are_not_adopted(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("config.json", "model.safetensors.index.json"):
        (src / name).write_text("{}")
    stats = tmp_path / "stats"
    stats.write_bytes(b"stats")
    output = tmp_path / "gptq"
    output.mkdir()
    (output / "L1.up_proj.safetensors").write_bytes(b"unattributed codes")
    with pytest.raises(ValueError, match="lack run provenance"):
        bind_run(output, src, np.zeros((1, 8), dtype=np.int32), {"stats": str(stats)}, tau_scale=1.0, damp=0.01)
