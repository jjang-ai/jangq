"""Dense-Linear JANGH runtime for the Python vMLX engine (reference for the Swift port).

A dense JANGH projection is the routed-expert format with ONE expert: banks
`tq2_packed` (1, N, K*bits/32) uint32 and `tq2_scales` (1, N) float16, every token routed to
expert 0. Both existing kernels are reused unchanged:
  decode  (< SORT_THRESHOLD tokens): `gather_qmv`  — MLX qmv_fast structure, optional in-kernel H32 rotation of x
  prefill (>= SORT_THRESHOLD)      : `gather_qmm_sorted` — NAX gather_qmm_rhs with the TQ tile loader; x rotated
                                     host-side (`rotate_rows`, one hadamard_transform launch)
Spark's MLP is GELU(gate) * up, so the fused SwiGLU gate/up kernel is NOT used; gate and up are two single
projections and the activation stays on the host exactly as in the bf16 module.

Config contract (per module path, checkpoint namespace, same strings as the routed format):
  config["jangtq"] = {"version": 2, "codebook_family": "odd-cubic", "packing": "lsb-bitstream",
                      "scale_dtype": "float16", "rotation": "hadamard32", "codebooks": {...}}
  config["quantization"]["model.layers.<L>.mlp.<gate|up|down>_proj"] = {"mode": "jangtq2", "bits": b, "rotation": "hadamard32"|"none"}
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.jangh import kernels as K
from vmlx_engine.jangh.format import codebook

SORT_THRESHOLD = 64          # same switch point as TQSwitchGLU / MLX SwitchGLU
ROTATIONS = ("none", "hadamard32")


class TQLinear(nn.Module):
    """Dense y = x W^T with W stored in the JANGH codebook format (one expert bank)."""

    def __init__(self, input_dims: int, output_dims: int, bits: int, rotation: str = "hadamard32"):
        super().__init__()
        if rotation not in ROTATIONS:
            raise ValueError(f"jangtq2: unknown rotation {rotation!r}")
        if input_dims % 32:
            raise ValueError("jangtq2: input_dims must be a multiple of 32")
        self.bits, self.rotation = bits, rotation
        self.input_dims, self.output_dims = input_dims, output_dims
        self.tq2_packed = mx.zeros((1, output_dims, input_dims * bits // 32), dtype=mx.uint32)
        self.tq2_scales = mx.zeros((1, output_dims), dtype=mx.float16)
        self._cb = mx.array(codebook(bits))

    @property
    def rotated(self) -> bool:
        return self.rotation == "hadamard32"

    def to_quantized(self, *a, **k):            # fail-closed no-op: never re-quantize a JANGH module
        return self

    def __call__(self, x: mx.array) -> mx.array:
        lead, Kd = x.shape[:-1], x.shape[-1]
        x2 = x.reshape(-1, Kd)
        T = x2.shape[0]
        idx = mx.zeros((T,), dtype=mx.uint32)
        if T < SORT_THRESHOLD:
            y = K.gather_qmv(x2, self.tq2_packed, self.tq2_scales, self._cb, idx, self.bits,
                             x_per_dispatch=True, rotate=self.rotated).astype(x.dtype)
        else:
            xr = x2
            if self.rotated:
                xr = mx.hadamard_transform(x2.astype(mx.float32).reshape(T, Kd // 32, 32)).reshape(T, Kd).astype(x.dtype)
            y = K.gather_qmm_sorted(xr, self.tq2_packed, self.tq2_scales, self._cb, idx, self.bits)
        return y.reshape(*lead, self.output_dims)


def dense_contracts(config: dict) -> dict[str, dict]:
    """{module_path: {"bits", "rotation"}} for every dense jangtq2 entry (paths in checkpoint namespace)."""
    q = config.get("quantization") or {}
    out = {}
    for path, spec in q.items():
        if isinstance(spec, dict) and spec.get("mode") == "jangtq2":
            out[path] = {"bits": int(spec["bits"]), "rotation": spec.get("rotation", config.get("jangtq", {}).get("rotation", "none"))}
    return out


def install_jangh_dense(model: nn.Module, config: dict) -> int:
    """Replace every nn.Linear whose checkpoint path has a jangtq2 entry with a TQLinear. Fails closed on
    entries that match no module or modules whose shapes cannot be packed."""
    contracts = dense_contracts(config)
    if not contracts:
        return 0
    seen = set()
    for path, mod in list(model.named_modules()):
        for name, child in list(mod.children().items()) if hasattr(mod, "children") else []:
            full = f"{path}.{name}" if path else name
            if full not in contracts or not isinstance(child, nn.Linear):
                continue
            N, Kd = child.weight.shape
            spec = contracts[full]
            rep = TQLinear(Kd, N, spec["bits"], spec["rotation"])
            rep.is_jangh = rep.is_jangtq2 = True
            setattr(mod, name, rep)
            seen.add(full)
    missing = set(contracts) - seen
    if missing:
        raise ValueError(f"jangtq2: dense entries with no matching Linear: {sorted(missing)[:5]}")
    return len(seen)
