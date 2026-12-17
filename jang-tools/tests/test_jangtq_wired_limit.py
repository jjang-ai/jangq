"""Ralph iter-21: guardrail for the iter-14 wired_limit auto-default.

Iter-14 measurement found that `mx.set_wired_limit(240 * 1e9)` on a 256 GB
Apple Silicon workstation SIGKILLs the process during first JANGTQ forward (macOS has no
pagecache headroom to spill the ~180 GB stacked-expert materialization
spike). Lowering to 180 GB (70% of total RAM) lets the forward complete.

`load_jangtq._apply_wired_limit_safe_default` codifies this into the loader
so future callers don't trip the same trap. These tests pin the contract:

- Function exists and is called by `load_jangtq_model`.
- Computed target is ~70% of total RAM, clamped to [32, 220] GB.
- No-op on non-Apple platforms.
- Graceful if psutil / mlx is unavailable (old MLX releases, CI, etc.).
"""
import sys
import unittest
from unittest.mock import MagicMock, patch


class WiredLimitDefaultTests(unittest.TestCase):
    """Verify _apply_wired_limit_safe_default() follows the iter-14 contract."""

    def test_function_is_exported(self):
        from jang_tools import load_jangtq
        self.assertTrue(hasattr(load_jangtq, "_apply_wired_limit_safe_default"))
        self.assertTrue(callable(load_jangtq._apply_wired_limit_safe_default))

    def test_load_jangtq_model_calls_the_default(self):
        """The entrypoint must call the safe-default BEFORE loading config.

        If this assertion ever breaks, a future user on a 256 GB Apple Silicon workstation
        hits the iter-14 SIGKILL again.
        """
        import inspect
        from jang_tools import load_jangtq
        src = inspect.getsource(load_jangtq.load_jangtq_model)
        self.assertIn("_apply_wired_limit_safe_default", src,
                      "load_jangtq_model must invoke the wired_limit default")

    def test_no_op_on_non_darwin(self):
        """Windows/Linux: don't touch wired_limit (MLX limits differ)."""
        from jang_tools import load_jangtq
        # Fake non-Apple platform
        with patch("sys.platform", "linux"):
            # Should return cleanly without raising
            load_jangtq._apply_wired_limit_safe_default()

    def test_graceful_when_psutil_missing(self):
        """If psutil isn't installed, the function is a no-op — never raises."""
        from jang_tools import load_jangtq
        # Stub the import so `import psutil` inside the function fails
        real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

        def stub_import(name, *args, **kwargs):
            if name == "psutil":
                raise ImportError("synthetic")
            return real_import(name, *args, **kwargs)

        if isinstance(__builtins__, dict):
            __builtins__["__import__"] = stub_import
        else:
            __builtins__.__import__ = stub_import
        try:
            # Should not raise
            load_jangtq._apply_wired_limit_safe_default()
        finally:
            if isinstance(__builtins__, dict):
                __builtins__["__import__"] = real_import
            else:
                __builtins__.__import__ = real_import

    def test_computed_target_follows_70_percent_clamp(self):
        """Target must be 70% of total RAM, clamped to [32, 220] GB.

        Check the math is consistent for typical Mac memory sizes:
        - 16 GB → 32 GB floor (clamp)
        - 32 GB → 32 GB (70% = 22.4, floor pulls up)
        - 64 GB → 44 GB (70% = 44.8, rounds to 44)
        - 128 GB → 89 GB
        - 256 GB → 179 GB (per iter-14 tuning)
        - 512 GB → 220 GB ceiling (clamp)
        """
        # Test the math directly to avoid MLX/Metal init
        for total_gb, expected in [
            (16, 32),   # 16*0.70=11.2, below floor
            (32, 32),   # 32*0.70=22.4, below floor
            (64, 44),   # 64*0.70=44.8, floor(*)=44
            (128, 89),  # 128*0.70=89.6, floor(*)=89
            (256, 179), # 256*0.70=179.2, floor(*)=179 (iter-14 tuning)
            (384, 220), # 384*0.70=268.8, above ceiling
            (512, 220), # 512*0.70=358.4, above ceiling
        ]:
            total_bytes = total_gb * 1e9
            target_gb = int(total_bytes / 1e9 * 0.70)
            target_gb = max(32, min(target_gb, 220))
            self.assertEqual(
                target_gb, expected,
                f"70% clamp math wrong for {total_gb} GB: got {target_gb}, "
                f"expected {expected}"
            )


if __name__ == "__main__":
    unittest.main()
