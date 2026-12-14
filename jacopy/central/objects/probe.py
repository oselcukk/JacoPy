"""
:class:`ProbeFunction` — a generic test function minted by the
derivation kernel.

A degree-0 form whose type is INTRINSIC: nothing is declared in any
property registry, so minting a probe never touches a caller's
registry (no fixed auxiliary names, no ``Graded(0)`` writes). It is
distinct by type from a user ``Symbol`` or ``Form`` of the same name;
the fresh-name service keeps its display name distinct as well.
Probes are minted and certified by
:mod:`jacopy.proof.kernel.extensionality`.
"""

from __future__ import annotations

from jacopy.central.objects.form import Form


class ProbeFunction(Form):
    """A generic test function (module docstring)."""

    __slots__ = ()

    def __init__(self, name: str) -> None:
        super().__init__(name, degree=0)

    def with_name(self, name: str) -> "ProbeFunction":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, ProbeFunction(name))

    def __reduce__(self):
        return (ProbeFunction, (self._name,))


__all__ = ["ProbeFunction"]
