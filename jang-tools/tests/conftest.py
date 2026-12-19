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
import pytest

# Optional backends from pyproject.toml [project.optional-dependencies].
OPTIONAL_BACKENDS = frozenset({
    "mlx", "mlx_lm", "mlx_vlm",
    "torch", "transformers", "scipy",
})


def _missing_backend(exc: BaseException):
    cause = exc.__cause__
    if isinstance(cause, ModuleNotFoundError) and cause.name:
        root = cause.name.split(".", 1)[0]
        if root in OPTIONAL_BACKENDS:
            return root
    return None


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
    while exc is not None:
        if isinstance(exc, ModuleNotFoundError) and exc.name:
            root = exc.name.split(".", 1)[0]
            if root in OPTIONAL_BACKENDS:
                return root
        exc = exc.__cause__ or exc.__context__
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
