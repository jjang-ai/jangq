"""Shared pytest configuration for jang-tools.

Many tests exercise MLX (Apple Silicon) or torch code paths. On a machine
without those optional extras (``pip install "jang[mlx]"`` / ``"jang[torch]"``),
importing such a test module raises ``ModuleNotFoundError`` and pytest reports
a collection *error*, which stops the whole run. Turn exactly those failures
into module-level skips so the rest of the suite runs on Linux/CUDA machines.
Any other import error, or a missing module that is not one of the optional
backends below, still fails as before. Nothing changes when the extras are
installed (e.g. the macOS CI job).
"""
import importlib.util

import pytest

# Optional backends from pyproject.toml [project.optional-dependencies].
OPTIONAL_BACKENDS = frozenset({
    "mlx", "mlx_lm", "mlx_vlm",
    "torch", "transformers", "scipy",
})


def _absent_backend(err: BaseException):
    """Name of the optional backend this ModuleNotFoundError is about, if that
    backend's top-level package is genuinely not installed. A missing submodule
    of an installed backend (an API/compat break) is NOT treated as absent."""
    if not isinstance(err, ModuleNotFoundError) or not err.name:
        return None
    root = err.name.split(".", 1)[0]
    if root not in OPTIONAL_BACKENDS:
        return None
    try:
        installed = importlib.util.find_spec(root) is not None
    except (ImportError, ValueError):
        installed = False
    return None if installed else root


def _missing_backend(exc: BaseException):
    return _absent_backend(exc.__cause__)


class _OptionalBackendModule(pytest.Module):
    def _getobj(self):
        try:
            return super()._getobj()
        except pytest.Collector.CollectError as exc:
            backend = _missing_backend(exc)
            if backend is None:
                raise
            pytest.skip(
                f"optional backend '{backend}' is not installed",
                allow_module_level=True,
            )


def pytest_pycollect_makemodule(module_path, parent):
    if module_path.name == "__init__.py":
        return None  # let pytest build the Package as usual
    return _OptionalBackendModule.from_parent(parent, path=module_path)


def _backend_from_exc(exc: BaseException):
    # Follow only explicit `raise ... from err` chains. An implicit __context__
    # means the import error was handled and something else failed afterwards;
    # that later failure is real and must not become a skip.
    while exc is not None:
        backend = _absent_backend(exc)
        if backend is not None:
            return backend
        exc = exc.__cause__
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    # Same rule for tests that import an optional backend lazily, inside the
    # test body or in code it calls: report a skip, not a failure.
    outcome = yield
    report = outcome.get_result()
    if not report.failed or call.excinfo is None:
        return
    backend = _backend_from_exc(call.excinfo.value)
    if backend is not None:
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path), item.location[1] or 0,
            f"Skipped: optional backend '{backend}' is not installed",
        )
