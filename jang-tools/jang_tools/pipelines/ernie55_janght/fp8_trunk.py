"""Repack exact ERNIE block FP8 data into MLX MXFP8 for compatible linear shapes."""

import mlx.core as mx


def mxfp8_view(weight, scale):
    """Return packed E4M3 codes and repeated E8M0 exponents without changing weight values."""
    if weight.dtype != mx.uint8 or weight.ndim != 2 or scale.dtype != mx.float32:
        raise ValueError("Expected a 2-D E4M3 byte array and FP32 block scales")
    rows, columns = weight.shape
    if columns % 32 or scale.shape != ((rows + 127) // 128, (columns + 127) // 128):
        raise ValueError("Invalid shape for an ERNIE 128-by-128 FP8 projection")
    raw = scale.view(mx.uint32)
    exponent = (raw >> 23) & 255
    positive_normal_power_of_two = ((raw & 0x807FFFFF) == 0) & (exponent > 0) & (exponent < 255)
    if not bool(mx.all(positive_normal_power_of_two)):
        raise ValueError("The source uses a scale outside the finite E8M0 power-of-two representation")
    packed_scale = mx.repeat(mx.repeat(exponent.astype(mx.uint8), 128, 0), 4, 1)
    return mx.contiguous(weight).view(mx.uint32), mx.contiguous(packed_scale[:rows, :columns // 32])
