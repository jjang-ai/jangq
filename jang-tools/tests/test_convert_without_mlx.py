"""Without MLX or PyTorch the converter falls back to plain rounding. It must finish with a readable pack."""
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

# A child process, so that hiding a package can't leak into other tests.
CONVERT = """
import sys
if "no-torch" in sys.argv:
    sys.modules["torch"] = None
else:
    sys.modules["mlx"] = sys.modules["mlx.core"] = None
from jang_tools.convert import convert_model
convert_model(sys.argv[1], sys.argv[2], target_bits=4, profile="JANG_4M", hadamard="hadamard" in sys.argv)
"""


def _unpack(packed, bits, n):
    """MLX's layout: codes in a row follow each other from the lowest bit up."""
    raw = np.unpackbits(packed.view(np.uint8), axis=-1, bitorder="little")
    codes = raw[..., : n * bits].reshape(*packed.shape[:-1], n, bits)
    return (codes * (1 << np.arange(bits))).sum(-1)


def _convert(tmp_path, width, *flags):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(dict(
        model_type="llama", hidden_size=width, num_hidden_layers=1, intermediate_size=256,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=128, rms_norm_eps=1e-5)))
    base = "model.layers.0.mlp.up_proj"
    weight = np.random.default_rng(1).normal(size=(256, width)).astype(np.float16)
    save_file({base + ".weight": weight}, src / "model.safetensors")

    run = subprocess.run([sys.executable, "-c", CONVERT, str(src), str(out), *flags],
                         capture_output=True, text=True, timeout=60)
    return run, out, base, weight


def _check_weights(out, base, weight):
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    pack = {k: load_file(out / f)[k] for k, f in index.items()}
    packed, scales, biases = (pack[f"{base}.{k}"] for k in ("weight", "scales", "biases"))
    rows, width = weight.shape
    bits = packed.shape[1] * 32 // width
    codes = _unpack(packed, bits, width).reshape(rows, scales.shape[1], -1)
    step = scales[..., None].astype(np.float32)
    restored = codes * step + biases[..., None].astype(np.float32)
    assert np.all(np.abs(restored - weight.reshape(restored.shape)) <= step * 0.51 + 0.01)


@pytest.mark.parametrize("width", [128, 96])
def test_converts_without_mlx(tmp_path, width):
    run, out, base, weight = _convert(tmp_path, width)
    assert run.returncode == 0, run.stderr[-2000:]
    _check_weights(out, base, weight)


def test_rotation_is_not_skipped_without_mlx(tmp_path):
    # The pack would say its weights are rotated although they aren't.
    run, out, _, _ = _convert(tmp_path, 128, "hadamard")
    assert run.returncode != 0 and "Hadamard rotation needs MLX" in run.stderr
    assert not (out / "model.safetensors.index.json").exists()


def test_rotated_weights_survive_a_missing_torch(tmp_path):
    # The rotation is done by MLX. Only the clipping search after it needs PyTorch.
    mx = pytest.importorskip("mlx.core")
    from jang_tools.turboquant.rotation import generate_random_signs, hadamard_rotate

    run, out, base, weight = _convert(tmp_path, 128, "hadamard", "no-torch")
    assert run.returncode == 0, run.stderr[-2000:]
    assert "WARNING: mlx not available" not in run.stdout
    rotated = hadamard_rotate(mx.array(weight.astype(np.float32)), generate_random_signs(128, seed=42))
    _check_weights(out, base, np.array(rotated))
