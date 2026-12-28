"""The last real weights determine their own score, even in a short block."""
import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from jang_tools.calibrate import calibrate_from_weights


@pytest.mark.parametrize("block_size,constant_tail", [(128, False), (128, True), (64, False)])
def test_embedding_block_scores(tmp_path, block_size, constant_tail):
    # GPT-2 XL has an odd vocabulary size and width 1600. Keep five rows.
    cfg = dict(model_type="gpt2", n_embd=1600, n_layer=1, vocab_size=5)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    weights = np.tile(np.array([-1, 1], dtype=np.float16), (5, 800))
    if constant_tail:
        weights[-1, -64:] = 10
    save_file({"wte.weight": weights}, tmp_path / "model.safetensors")

    calibrate_from_weights(tmp_path, block_size=block_size)
    saved = load_file(tmp_path / "jang_imatrix.safetensors")["wte.importance"]
    expected = np.ones((weights.size + block_size - 1) // block_size, dtype=np.float32)
    if constant_tail:
        expected[-1] = 0
    np.testing.assert_array_equal(saved, expected)
