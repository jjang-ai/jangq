"""Fixed quantization grids + Hessian-driven GPTQ for MiniCPM5-2B.

Created by Jinho Jang (eric@jangq.ai) — 2026-09-07.

Extends ``jang_tools.lfm25.qat_gptq`` (which is family-agnostic and reused
verbatim for its packers, its MXFP8 grid and its parity self-test) with the two
things this campaign needs:

1. :class:`AffineGridBF16` — an affine grid whose ``scales``/``biases`` are
   stored **bfloat16**, not float16.

   This is not cosmetic.  MLX's affine ``quantized_matmul`` computes at
   ``promote(x.dtype, result_type(scales, biases))``.  MiniCPM5-2B is a bf16
   model, so **float16 scales promote the matmul output to float32**, which then
   disqualifies the fp16/bf16-gated fused kernels downstream — the measured ~3x
   decode-cost class on GLM-5.3 and the 13->40 tok/s PLE seam on Flash-Next.
   Verified on this box, mlx 0.31.2, gate/up shape (6144, 2048)::

       scales f16  -> quantized_matmul out dtype float32
       scales bf16 -> quantized_matmul out dtype bfloat16

   The MX modes are structurally immune (uint8 e8m0 scales cannot promote), so
   this only ever applies to the affine tensors — which is exactly where a
   mixed-mode bundle keeps its quality floors.

2. :func:`gptq_codes_h` — GPTQ that consumes a **precomputed Hessian**
   ``H = E[x x^T]`` instead of a matrix of sampled activations.

   ``jang_tools.minicpm5.calibrate`` accumulates H on-device across the whole
   corpus rather than reservoir-sampling rows, so the down_proj Hessian is
   overdetermined by the full token count instead of by whatever fits in RAM
   (the LFM2.5 run shipped at ~1.0x d_in and flagged it as too thin).  The
   reconstruction error is then evaluated in the same H metric:

       mean_o (e H e^T)_oo   where  e = dequant(codes) - W

   which is exactly ``mean(square(e @ X.T))`` when ``H = X^T X / K`` — the same
   objective as the sampled form, computed without holding X.
"""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from jang_tools.lfm25.qat_gptq import (  # noqa: F401  (re-exported)
    Mxfp8Grid,
    pack_rows_affine,
    pack_rows_fp8,
    pack_self_test,
)

__all__ = [
    "AffineGridBF16",
    "Mxfp8Grid",
    "make_grid",
    "gptq_codes_h",
    "hessian_factor",
    "recon_err_h",
    "pack_self_test",
    "scale_dtype_self_test",
]


class AffineGridBF16:
    """Fixed affine grid with **bfloat16** scales/biases.

    Constructed by round-tripping through ``mx.quantize`` on a bf16 cast of the
    weight, so the grid this class models is byte-identical to the one MLX will
    reconstruct at load time.  The snapping maths runs in float32 against the
    float32 *widening* of those bf16 values, which is exact — bf16 -> f32 is
    lossless.
    """

    mode = "affine"

    def __init__(self, w_f32: np.ndarray, group_size: int, bits: int):
        self.gs = group_size
        self.bits = bits
        self.qmax = (1 << bits) - 1
        qw, s, b = mx.quantize(
            mx.array(w_f32).astype(mx.bfloat16), group_size=group_size, bits=bits
        )
        mx.eval(qw, s, b)
        # Keep the canonical bf16 arrays for emission (numpy has no bfloat16),
        # and a lossless float32 widening for the arithmetic.
        self.s_bf16 = s
        self.b_bf16 = b
        s32 = np.asarray(s.astype(mx.float32))
        b32 = np.asarray(b.astype(mx.float32))
        s_exp = np.repeat(s32, group_size, axis=-1)
        self.b_exp = np.repeat(b32, group_size, axis=-1)
        self.s_safe = np.where(np.abs(s_exp) < 1e-12, 1.0, s_exp)

        # MLX evaluates `round((w - b) / s)` in the INPUT dtype (bf16 here), so a
        # float32 re-derivation disagrees with it on ~19% of codes by +/-1 — the
        # bf16 rounding of `w - b` is enough to cross a code boundary. The RTN
        # baseline is therefore taken from mx.quantize's own output rather than
        # recomputed, so "RTN" in every report below means *exactly* the bundle a
        # plain mx.quantize would have produced. Only the GPTQ sweep uses the
        # float32 `snap()`, where the codes are chosen deliberately anyway.
        # Decode with an identity grid. Applying the BF16 scale and bias
        # first can map adjacent 8-bit codes to the same rounded weight.
        self._rtn = np.asarray(mx.dequantize(
            qw, mx.ones(s.shape), mx.zeros(b.shape), group_size=group_size, bits=bits
        ))

    def snap(self, w: np.ndarray, col0: int, col1: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.s_safe[:, col0:col1]
        b = self.b_exp[:, col0:col1]
        codes = np.clip(np.rint((w - b) / s), 0, self.qmax)
        return codes, s * codes + b

    def rtn_codes(self, w_f32: np.ndarray) -> np.ndarray:
        return self._rtn

    def dequant(self, codes: np.ndarray) -> np.ndarray:
        return self.s_safe * codes + self.b_exp

    def emit(self, base: str, codes: np.ndarray) -> dict[str, mx.array]:
        return {
            f"{base}.weight": mx.array(pack_rows_affine(codes.astype(np.uint32), self.bits)),
            f"{base}.scales": self.s_bf16,
            f"{base}.biases": self.b_bf16,
        }


def make_grid(w_f32: np.ndarray, mode: str, group_size: int, bits: int):
    if mode == "mxfp8":
        return Mxfp8Grid(w_f32, group_size, bits)
    if mode == "affine":
        return AffineGridBF16(w_f32, group_size, bits)
    raise ValueError(f"unsupported grid mode {mode!r}")


def _emit_mx(grid, base: str, codes: np.ndarray) -> dict[str, mx.array]:
    """Uniform mx.array emission for either grid type."""
    out = grid.emit(base, codes)
    return {k: (v if isinstance(v, mx.array) else mx.array(v)) for k, v in out.items()}


# ── error metric ──────────────────────────────────────────────────────────


def recon_err_h(err: np.ndarray, H: np.ndarray) -> float:
    """``mean_o (e H e^T)_oo`` — activation-weighted reconstruction error.

    Equal to ``mean(square(e @ X.T))`` for ``H = X^T X / K``; computed in
    float32 on the GPU because ``e`` is (out, in) and H is (in, in).
    """
    e = mx.array(err)
    h = mx.array(H) if not isinstance(H, mx.array) else H
    v = ((e @ h) * e).sum(axis=1).mean()
    mx.eval(v)
    return float(v)


# ── GPTQ ──────────────────────────────────────────────────────────────────


def hessian_factor(H: np.ndarray, label: str = "", verbose: bool = True) -> np.ndarray | None:
    """Cholesky factor U of H^-1, with escalating damping. ``None`` if it fails.

    Split out of :func:`gptq_codes_h` because tensors that share an input share
    this factor exactly: q/k/v all consume ``attn_in`` and gate/up both consume
    ``ffn_in``, so the factorization is computed once per (layer, activation
    group) instead of once per tensor. On MiniCPM5-2B that removes 2 of every 3
    attention factorizations and half the FFN ones — and the down_proj factor is
    a 6144x6144 float64 inverse, which is the single most expensive step in the
    build.

    The DSV4 lesson is why the damping escalates rather than falling back: an f32
    inversion of a rank-deficient H silently degrades to RTN and the log says
    nothing.
    """
    in_dim = H.shape[0]
    Hd0 = np.asarray(H, dtype=np.float64).copy()
    diag_idx = np.arange(in_dim)
    diag = Hd0[diag_idx, diag_idx]
    Hd0[diag_idx, diag_idx] = np.where(diag <= 0, 1.0, diag)
    mean_diag = max(float(diag.mean()), 1e-10)
    for damp_frac in (0.01, 0.05, 0.2, 1.0):
        try:
            Hd = Hd0.copy()
            Hd[diag_idx, diag_idx] += damp_frac * mean_diag
            Hinv = np.linalg.inv(Hd)
            Hinv = 0.5 * (Hinv + Hinv.T)
            U = np.ascontiguousarray(np.linalg.cholesky(Hinv).T).astype(np.float32)
            if damp_frac != 0.01 and verbose:
                print(f"    [{label}] WARN: damping escalated to {damp_frac}", flush=True)
            return U
        except np.linalg.LinAlgError:
            continue
    return None


def gptq_codes_h(
    w_f32: np.ndarray,
    grid,
    H: np.ndarray,
    label: str = "",
    blk: int = 128,
    verbose: bool = True,
    factor: np.ndarray | None = None,
):
    """GPTQ error-compensated rounding of one dense tensor on a fixed grid.

    ``w_f32``: (out, in) weight in the FOLDED domain.
    ``H``:     (in, in) ``E[x x^T]`` captured in the same domain.

    Returns ``(codes, stats)``.  Codes are best-of: GPTQ ships only if it beats
    RTN on the calibration reconstruction error, so a tensor can never regress
    (the DSV4 / LFM2.5 guard — 90/90 tensors won there, but the guard is what
    makes that a measurement rather than a hope).
    """
    out_dim, in_dim = w_f32.shape
    assert H.shape == (in_dim, in_dim), (H.shape, w_f32.shape)
    t0 = time.time()

    H_mx = mx.array(np.asarray(H, dtype=np.float32))
    base_codes = grid.rtn_codes(w_f32)
    base_err = recon_err_h(grid.dequant(base_codes) - w_f32, H_mx)

    U = factor if factor is not None else hessian_factor(H, label=label, verbose=verbose)
    diag_idx = np.arange(in_dim)

    if U is None:
        if verbose:
            print(f"    [{label}] WARN: Cholesky failed — keeping RTN codes", flush=True)
        return base_codes, {
            "base_recon": base_err,
            "qat_recon": base_err,
            "improvement": 0.0,
            "flipped_frac": 0.0,
            "used": "rtn",
            "seconds": round(time.time() - t0, 1),
        }

    wq_work = w_f32.astype(np.float32).copy()
    codes = np.zeros_like(base_codes)
    u_diag = U[diag_idx, diag_idx]
    u_diag = np.where(np.abs(u_diag) < 1e-10, 1.0, u_diag)
    for b0 in range(0, in_dim, blk):
        b1 = min(b0 + blk, in_dim)
        err_blk = np.zeros((out_dim, b1 - b0), dtype=np.float32)
        for i in range(b0, b1):
            wcol = wq_work[:, i : i + 1]
            q, deq = grid.snap(wcol, i, i + 1)
            codes[:, i] = q[:, 0]
            err = (wcol[:, 0] - deq[:, 0]) / u_diag[i]
            err_blk[:, i - b0] = err
            if i + 1 < b1:
                wq_work[:, i + 1 : b1] -= err[:, None] * U[i, i + 1 : b1][None, :]
        if b1 < in_dim:
            wq_work[:, b1:] -= err_blk @ U[b0:b1, b1:]
    del wq_work, U

    gptq_err = recon_err_h(grid.dequant(codes) - w_f32, H_mx)
    use_gptq = gptq_err < base_err
    final = codes if use_gptq else base_codes
    flipped = float((final != base_codes).mean())
    stats = {
        "base_recon": base_err,
        "qat_recon": gptq_err if use_gptq else base_err,
        "improvement": 0.0 if base_err == 0 else 1.0 - (gptq_err if use_gptq else base_err) / base_err,
        "flipped_frac": flipped,
        "used": "gptq" if use_gptq else "rtn",
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print(
            f"    [{label}] {stats['used']}: recon {base_err:.5e} -> "
            f"{stats['qat_recon']:.5e} ({stats['improvement']:+.1%}) "
            f"flipped {flipped:.2%} in {stats['seconds']}s",
            flush=True,
        )
    return final, stats


# ── self-tests ────────────────────────────────────────────────────────────


def scale_dtype_self_test() -> None:
    """The bf16 grid must be byte-identical to mx.quantize AND not promote.

    Two separate claims, both asserted, because either one failing silently is
    exactly the class of defect that ships: a layout mismatch corrupts weights,
    and a dtype mismatch costs speed while producing correct numbers.
    """
    rng = np.random.default_rng(11)
    for bits, gs in ((8, 32), (8, 64), (8, 128), (6, 32), (6, 64)):
        # Weights must be bf16-exact, which is what the real source is: the
        # checkpoint is bfloat16 and the converter only widens it. Testing on
        # arbitrary float32 would compare two different snapping problems.
        w = np.asarray(
            mx.array(rng.standard_normal((16, 512)).astype(np.float32))
            .astype(mx.bfloat16)
            .astype(mx.float32)
        )
        grid = AffineGridBF16(w, gs, bits)
        emitted = grid.emit("t", grid.rtn_codes(w))

        qw, s, b = mx.quantize(mx.array(w).astype(mx.bfloat16), group_size=gs, bits=bits)
        mx.eval(qw, s, b)
        if not np.array_equal(np.asarray(emitted["t.weight"]), np.asarray(qw)):
            raise SystemExit(f"BF16 GRID SELF-TEST FAILED (layout) bits={bits} gs={gs}")
        for key, ref in (("t.scales", s), ("t.biases", b)):
            if emitted[key].dtype != mx.bfloat16:
                raise SystemExit(f"BF16 GRID SELF-TEST FAILED ({key} dtype) bits={bits}")
            if not np.array_equal(
                np.asarray(emitted[key].astype(mx.float32)), np.asarray(ref.astype(mx.float32))
            ):
                raise SystemExit(f"BF16 GRID SELF-TEST FAILED ({key} values) bits={bits}")

        # No fp32 promotion with bf16 activations.
        x = mx.random.normal((1, 512)).astype(mx.bfloat16)
        out = mx.quantized_matmul(
            x, emitted["t.weight"], emitted["t.scales"], emitted["t.biases"],
            transpose=True, group_size=gs, bits=bits,
        )
        mx.eval(out)
        if out.dtype != mx.bfloat16:
            raise SystemExit(
                f"BF16 GRID SELF-TEST FAILED (promotion) bits={bits} gs={gs}: "
                f"got {out.dtype}, expected bfloat16"
            )
    print("SCALE_DTYPE_SELF_TEST_OK (affine bf16 6/8-bit gs32/64/128, no fp32 promotion)", flush=True)


if __name__ == "__main__":
    pack_self_test()
    scale_dtype_self_test()


def awq_scales(absmax: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """AWQ per-input-channel scale, geomean-normalized and clipped."""
    a = np.maximum(np.asarray(absmax, dtype=np.float64), 1e-8)
    s = a**alpha
    s = s / np.exp(np.mean(np.log(s)))
    return np.clip(s, 0.5, 2.0).astype(np.float32)
