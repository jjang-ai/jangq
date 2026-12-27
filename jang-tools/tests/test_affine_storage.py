import numpy as np
import pytest

from jang_tools.affine import (
    affine1_storage_modules,
    dequantize_affine_numpy,
    expand_packed_1bit_to_2bit_numpy,
    expand_packed_1bit_to_2bit_mlx,
    prepare_affine1_runtime_config,
    quantize_discrete_affine,
    quantize_imatrix_affine_numpy,
    quantize_native_affine_numpy,
)
from jang_tools.pack import pack_bits, unpack_bits


def test_pack_bits_round_trips_one_bit_values():
    values = np.array(
        [0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1],
        dtype=np.uint8,
    )
    packed = pack_bits(values, 1)
    assert packed.tolist() == [0b10010110, 0b10100011]
    assert np.array_equal(unpack_bits(packed, 1, len(values)), values)


def test_binary_affine_storage_is_lossless_and_uses_full_scale_bias():
    scales = np.array([0.0135498046875, 0.01708984375], dtype=np.float32)
    codes = np.tile(np.array([0, 1], dtype=np.float32), 64)
    weights = np.stack(
        [np.where(codes == 0, -scale, scale) for scale in scales]
    )

    packed, stored_scales, biases, rel_l1, max_abs_error = quantize_discrete_affine(
        weights, bits=1, group_size=128, chunk_rows=1
    )
    reconstructed = dequantize_affine_numpy(
        packed,
        stored_scales,
        biases,
        bits=1,
        group_size=128,
    )

    assert packed.dtype == np.uint32
    assert packed.shape == (2, 4)
    assert np.array_equal(reconstructed, weights)
    assert np.array_equal(biases[:, 0], -scales.astype(np.float16))
    assert np.array_equal(stored_scales[:, 0], (2 * scales).astype(np.float16))
    assert rel_l1 == 0
    assert max_abs_error == 0


def test_ternary_affine_storage_is_lossless_and_leaves_code_three_unused():
    scale = np.float32(0.013671875)
    pattern = np.resize(np.array([-scale, 0.0, scale], dtype=np.float32), 128)
    weights = np.stack((pattern, -pattern))

    packed, stored_scales, biases, rel_l1, max_abs_error = quantize_discrete_affine(
        weights, bits=2, group_size=128, chunk_rows=2
    )
    reconstructed = dequantize_affine_numpy(
        packed,
        stored_scales,
        biases,
        bits=2,
        group_size=128,
    )
    codes = unpack_bits(packed.view(np.uint8), 2, weights.size)

    assert packed.shape == (2, 8)
    assert np.array_equal(reconstructed, weights)
    assert set(np.unique(codes)) == {0, 1, 2}
    assert 3 not in codes
    assert np.all(stored_scales == scale)
    assert np.all(biases == -scale)
    assert rel_l1 == 0
    assert max_abs_error == 0


def test_discrete_affine_reports_only_float16_sidecar_rounding():
    scale = np.float32(5.632638931274414e-06)
    weights = np.resize(np.array([-scale, scale], dtype=np.float32), (1, 128))

    _, _, _, rel_l1, max_abs_error = quantize_discrete_affine(
        weights, bits=1, group_size=128
    )

    assert 0 < rel_l1 < 0.01
    assert max_abs_error == np.float32(2.9802322387695312e-08)


def test_discrete_affine_refuses_nonrepresentable_ternary_group():
    weights = np.zeros((1, 128), dtype=np.float32)
    weights[0, :3] = (-1.0, 0.2, 1.0)
    with pytest.raises(ValueError, match="not losslessly representable"):
        quantize_discrete_affine(weights, bits=2, group_size=128)


def test_one_to_two_bit_expansion_preserves_codes_exactly():
    codes = np.resize(np.array([0, 1, 1, 0, 1], dtype=np.uint8), 256)
    one_bit = pack_bits(codes, 1).view(np.uint32).reshape(2, 4)
    two_bit = expand_packed_1bit_to_2bit_numpy(one_bit)
    expanded_codes = unpack_bits(two_bit.view(np.uint8), 2, codes.size)

    assert two_bit.shape == (2, 8)
    assert np.array_equal(expanded_codes, codes)


def test_mlx_one_to_two_bit_expansion_matches_numpy():
    mx = pytest.importorskip("mlx.core")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        source = np.array(
            [[0x01234567, 0x89ABCDEF], [0xAAAAAAAA, 0x55555555]], dtype=np.uint32
        )
        expanded = expand_packed_1bit_to_2bit_mlx(mx.array(source))
        mx.eval(expanded)
        assert np.array_equal(np.array(expanded), expand_packed_1bit_to_2bit_numpy(source))
    finally:
        mx.set_default_device(prev)


def test_cpu_native_affine_matches_mlx_exactly():
    mx = pytest.importorskip("mlx.core")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(7)
        source = (rng.standard_normal((11, 1152)) * 0.2).astype(np.float16)

        packed, scales, biases, rel_l1 = quantize_native_affine_numpy(
            source, bits=4, group_size=64, chunk_rows=3
        )
        mlx_packed, mlx_scales, mlx_biases = mx.quantize(
            mx.array(source), group_size=64, bits=4
        )
        mx.eval(mlx_packed, mlx_scales, mlx_biases)

        assert np.array_equal(packed, np.array(mlx_packed))
        assert np.array_equal(scales, np.array(mlx_scales))
        assert np.array_equal(biases, np.array(mlx_biases))
        assert 0 < rel_l1 < 0.1
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_native_affine_keeps_small_scales(bits, group_size):
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(7)
    # Mix ordinary groups with narrower ones in the same projection.
    widths = np.array([0.02, 0.0002, 0.001, 0.00002])
    source = rng.standard_normal((7, 4, group_size)) * widths[:, None]
    source = source.reshape(7, -1).astype(np.float16)
    packed, scales, biases, _ = quantize_native_affine_numpy(
        source, bits=bits, group_size=group_size, chunk_rows=3
    )
    with mx.stream(mx.cpu):
        ref = mx.quantize(mx.array(source), group_size=group_size, bits=bits)
        got = mx.dequantize(
            mx.array(packed), mx.array(scales), mx.array(biases),
            group_size=group_size, bits=bits,
        )
        expected = mx.dequantize(*ref, group_size=group_size, bits=bits)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
        np.testing.assert_array_equal(scales, np.asarray(ref[1]))


def test_imatrix_keeps_small_steps_and_avoids_zero_scales():
    step = np.float32(2**-16)
    ramp = (np.arange(64, dtype=np.float32) - 32) * step
    source = np.stack([ramp, -ramp, np.zeros_like(ramp)])
    packed, scales, biases, _ = quantize_imatrix_affine_numpy(
        source, np.ones(64), bits=6, group_size=64
    )
    assert np.all(scales != 0)
    restored = dequantize_affine_numpy(packed, scales, biases, bits=6, group_size=64)
    np.testing.assert_array_equal(restored, source)


def test_runtime_config_rewrites_only_affine_one_modules():
    config = {
        "quantization": {
            "bits": 1,
            "group_size": 128,
            "mode": "affine",
            "language_model.model.embed_tokens": {
                "bits": 1,
                "storage_bits": 1,
                "group_size": 128,
                "mode": "affine",
            },
            "vision_tower.blocks.0.attn.qkv": {
                "bits": 4,
                "storage_bits": 4,
                "group_size": 64,
                "mode": "affine",
            },
        }
    }
    jang_config = {
        "quantization": {
            "tensor_quantization_manifest": {
                "language_model.model.embed_tokens": {
                    "bits": 1,
                    "storage_bits": 1,
                    "group_size": 128,
                },
                "vision_tower.blocks.0.attn.qkv": {
                    "bits": 4,
                    "storage_bits": 4,
                    "group_size": 64,
                },
            }
        }
    }

    runtime, modules = prepare_affine1_runtime_config(config, jang_config)

    assert modules == frozenset({"language_model.model.embed_tokens"})
    assert affine1_storage_modules(jang_config) == modules
    assert runtime["quantization"]["bits"] == 2
    assert runtime["quantization"]["language_model.model.embed_tokens"]["bits"] == 2
    assert (
        runtime["quantization"]["vision_tower.blocks.0.attn.qkv"]["bits"] == 4
    )
    assert config["quantization"]["bits"] == 1
