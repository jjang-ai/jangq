import json

import numpy as np

from jang_tools.format.writer import write_jang_v2_model


def test_v2_writer_preserves_affine_storage_bits_in_config(tmp_path):
    module = "language_model.model.layers.0.self_attn.q_proj"
    tensors = {
        f"{module}.weight": np.zeros((2, 4), dtype=np.uint32),
        f"{module}.scales": np.ones((2, 1), dtype=np.float16),
        f"{module}.biases": np.zeros((2, 1), dtype=np.float16),
    }
    jang_config = {
        "quantization": {
            "bits": 1,
            "block_size": 128,
            "bit_widths_used": [1],
            "tensor_quantization_manifest": {
                module: {
                    "bits": 1,
                    "storage_bits": 1,
                    "group_size": 128,
                }
            },
        }
    }

    write_jang_v2_model(
        output_dir=tmp_path,
        tensors=tensors,
        model_config={"model_type": "qwen3_5"},
        jang_config=jang_config,
    )

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["quantization"][module] == {
        "group_size": 128,
        "bits": 1,
        "mode": "affine",
        "storage_bits": 1,
    }
