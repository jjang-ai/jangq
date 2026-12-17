"""Packed JANGH and JANGT projections for ERNIE's existing SiTU SwitchGLU in the MLX reference."""

import mlx.core as mx
from vmlx_engine.jangh import kernels
from vmlx_engine.jangh.switch import TQSwitchLinear, rotate_rows
from vmlx_engine.jangt import moe_kernels as trellis_kernels
from vmlx_engine.jangt.prefill import gather_qmm_sorted_jt
from vmlx_engine.jangt.switch import JTSwitchLinear, nax_prefill


class ErnieJangHProjection(TQSwitchLinear):
    """Project one packed expert bank and let the ERNIE caller apply SiTU."""

    def __call__(self, x, indices, sorted_indices=False):
        dtype = x.dtype
        flat = x.reshape(-1, self.input_dims)
        expert = indices.reshape(-1).astype(mx.uint32)
        rotated = rotate_rows(flat, self)
        if sorted_indices:
            if rotated.shape[0] != expert.size:
                raise ValueError("Expected one sorted row for each expert dispatch")
            output = kernels.gather_qmm_sorted(
                rotated, self.tq2_packed, self.tq2_scales, self._cb, expert, self.bits,
            )
        else:
            if expert.size % rotated.shape[0]:
                raise ValueError("Expected a fixed set of expert dispatches per row")
            output = kernels.gather_qmv(
                rotated, self.tq2_packed, self.tq2_scales, self._cb, expert, self.bits,
                x_per_dispatch=rotated.shape[0] == expert.size,
            )
        return output.astype(dtype).reshape(*indices.shape, 1, self.output_dims)


class ErnieJangTProjection(JTSwitchLinear):
    """Use a single packed trellis projection without fusing another model's activation."""

    def prepare(self):
        """Build the small masked per-expert rotation state after weight load."""
        unit = self.unit()
        columns = unit["ocol"]
        targets = mx.arange(self.input_dims)[None, :, None]
        valid = ~mx.any(targets == columns[:, None, :], axis=-1)
        signs = self.jt_su[None, :] * valid
        if unit["cs"] is not None:
            signs *= unit["cs"]
        mx.eval(signs)
        self._unit_and_signs = (unit, signs)

    def __call__(self, x, indices, sorted_indices=False):
        unit, signs = self._unit_and_signs
        flat = x.reshape(-1, self.input_dims)
        experts = indices.reshape(-1).astype(mx.uint32)
        if flat.shape[0] != experts.size:
            if sorted_indices or experts.size % flat.shape[0]:
                raise ValueError("Invalid trellis dispatch shape")
            flat = mx.repeat(flat, experts.size // flat.shape[0], axis=0)
        transformed = trellis_kernels.rotate_rows(flat, signs, experts)
        if sorted_indices and nax_prefill():
            output = gather_qmm_sorted_jt(transformed.astype(mx.bfloat16), unit, experts).astype(mx.float32)
            if unit["n_out"]:
                columns = unit["ocol"][experts]
                original = mx.take_along_axis(flat, mx.maximum(columns, 0), axis=-1)
                original = mx.where(columns >= 0, original, 0).astype(mx.float32)
                outliers = unit["wout"].astype(mx.float32).swapaxes(-1, -2)
                output += mx.gather_mm(
                    original[:, None, :], outliers, rhs_indices=experts, sorted_indices=True,
                )[:, 0]
        else:
            selected = experts[:, None]
            weights = mx.ones(selected.shape, dtype=mx.float32)
            output = trellis_kernels.gather_down_weighted_v3(
                transformed, flat, selected, weights, {"down": unit, "K_dn": self.kbits, "L": self.state_bits},
            )
        return output.astype(x.dtype).reshape(*indices.shape, 1, self.output_dims)
