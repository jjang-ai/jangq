"""Watch what goes into chosen MLX modules during a forward pass.

``module(x)`` looks ``__call__`` up on the class, so a function set on the module object is never called.
The class is wrapped instead, and only the registered modules are reported.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable


def watch_module_calls(targets: Iterable[tuple[Any, Callable[..., None]]]) -> Callable[[], None]:
    """Run each target's callback with the call's arguments before the module runs.

    ``targets`` holds ``(module, callback)`` pairs. Returns a function that removes the hooks.
    """
    callbacks = {id(mod): (mod, fn) for mod, fn in targets}
    originals = {type(mod): type(mod).__call__ for mod, _ in callbacks.values()}
    own = {cls for cls in originals if "__call__" in vars(cls)}

    def _wrap(cls: type, original: Callable[..., Any]) -> Callable[..., Any]:
        def watched(self, *args, **kwargs):
            # A subclass that calls its parent's __call__ is reported once, for its own class
            if type(self) is cls and id(self) in callbacks:
                callbacks[id(self)][1](*args, **kwargs)
            return original(self, *args, **kwargs)

        return watched

    for cls, original in originals.items():
        cls.__call__ = _wrap(cls, original)

    def remove() -> None:
        for cls, original in originals.items():
            if cls in own:
                cls.__call__ = original
            else:
                del cls.__call__

    return remove
