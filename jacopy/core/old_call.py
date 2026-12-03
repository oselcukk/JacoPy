"""THE refusal of an old call: a public signature the library no longer has.

When a public signature changes, the old call is refused with a message that says what to write; nothing is
built from it (no compatibility layer). The function keeps its real signature (``inspect.signature``, the
reference docs and Python's own binding read it), so a required parameter stays required. The message is
given only to a call that does not bind to that signature and that the function's ``old_call`` recognizes as
the old spelling; every other call that does not bind gets Python's own error.
"""

from __future__ import annotations

import functools
import inspect
from typing import Callable, Optional


def refuses_old_call(old_call: Callable[..., Optional[str]]):
    """Decorate a function (or ``__init__``) whose signature changed. ``old_call`` receives the arguments of
    a call that does not bind and returns the message saying what to write, or ``None`` when the call is
    not the old spelling; the message is raised as :class:`TypeError`."""

    def wrap(f):
        signature = inspect.signature(f)

        @functools.wraps(f)
        def call(*args, **kwargs):
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                message = old_call(*args, **kwargs)
                if message is not None:
                    raise TypeError(message) from None
            return f(*args, **kwargs)

        return call

    return wrap


__all__ = ["refuses_old_call"]
