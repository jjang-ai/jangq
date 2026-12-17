"""JANGH (jangtq2 v2) expert decode for the Inkling2 MLX runtime — evaluation path.

Decodes ``tq2_packed`` (LSB bitstream, uint32 words) + ``tq2_scales`` (fp16, one per output row) to dense weights:
``W = H32( codebook_b[code] * scale )`` where the codebook is the odd-cubic family ``u * (alpha + beta * u^2)``,
``u = q - (2^b - 1)/2`` and H32 is the blockwise normalized Walsh-Hadamard over 32-wide input blocks (self-inverse;
the encoder quantizes ``W @ H32``). Constants and math mirror vMLX's ``vmlx_engine.jangh`` (format / contract); the
test suite checks bit-identity against it when that package is importable.

Dense decode keeps the model's math identical to the packed kernels (up to their accumulation order) at the cost of
dense expert memory: it is the fidelity-evaluation path, not the serving path.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

CUBIC_PARAMS = {
    2: (0.8929999999999999, 0.05065),
    3: (0.47124999999999995, 0.011599999999999997),
    4: (0.2405, 0.002100000000000002),
    6: (0.10413533834586466, 0.0),
    8: (0.030780075187969925, 0.0),
}


def codebook(bits: int) -> np.ndarray:
    a, b = CUBIC_PARAMS[bits]
    n = 1 << bits
    u = np.arange(n, dtype=np.float64) - (n - 1) / 2
    return (u * (a + b * u * u)).astype(np.float32)


def unpack_bitstream(p: mx.array, bits: int, K: int) -> mx.array:
    *lead, W = p.shape
    if W != K * bits // 32:
        raise ValueError(f"jangh: packed width {W} != K*bits/32 = {K * bits // 32}")
    g = p.reshape(*lead, K // 32, bits)
    mask = (1 << bits) - 1
    vals = []
    for j in range(32):
        w, off = divmod(j * bits, 32)
        v = g[..., w] >> off
        if off + bits > 32:
            v = v | (g[..., w + 1] << (32 - off))
        vals.append(v & mask)
    return mx.stack(vals, axis=-1).reshape(*lead, K).astype(mx.uint8)


def h32(x: mx.array) -> mx.array:
    shp = x.shape
    return mx.hadamard_transform(x.astype(mx.float32).reshape(*shp[:-1], shp[-1] // 32, 32)).reshape(shp)


def decode(packed: mx.array, scales: mx.array, bits: int, K: int, rotation: str = "hadamard32",
           dtype: mx.Dtype = mx.float32) -> mx.array:
    """(E, N, K*bits/32) uint32 + (E, N) fp16 -> (E, N, K) dense weight in the ORIGINAL basis."""
    q = unpack_bitstream(packed, bits, K)
    w = mx.array(codebook(bits))[q] * scales.astype(mx.float32)[..., None]
    if rotation == "hadamard32":
        w = h32(w)
    elif rotation != "none":
        raise ValueError(f"jangh: unsupported rotation {rotation!r}")
    return w.astype(dtype)


def jangtq_declaration(widths=(2, 3, 4), rotation: str = "hadamard32") -> dict:
    """config['jangtq'] block that vMLX's contract.validate_format accepts (codebooks equal to the runtime's)."""
    books = {}
    for b in sorted(set(widths) | {2, 3, 4}):
        a_, b_ = CUBIC_PARAMS[b]
        books[str(b)] = {"alpha": a_, "beta": b_, "levels": [float(x) for x in codebook(b)]}
    return {"version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16", "codebook_family": "odd-cubic",
            "rotation": rotation, "codebooks": books}
