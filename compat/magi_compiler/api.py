"""Compatibility-only replacement for MAGI compiler's decode decorator.

TurboVAED applies ``magi_compile`` only as a decorator.  On Apple/MPS the
compiler is unavailable, so retaining the original callable exactly preserves
its eager PyTorch operations and numerical semantics.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def magi_compile(*args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    del args, kwargs

    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        return function

    return decorate
