"""No unknown-to-known passage (K-SAG F26-T T0.3, the known ratchet).

When an operator branch goes from the legacy typing to its signature (``real_typing``), no corpus row whose
legacy typing is unknown or a mismatch may become KNOWN (``Kind.known``: a zero, an operator, a tensor with
parts and a form of an unknown degree count as known) — the one dangerous direction of the passage. A row may
pass only with a SOURCE label (:data:`LEGACY_GAP_SOURCES`: the decision that defines the object the legacy
branch left undefined: G5-n, lead decisions 5 / 6 / 9 / 10), never a list of labels without one; an
``inexpressible`` row of the shadow table (``i_Df *``: a bare-name section value whose bundle is not stated)
never passes until lane B decides it.

The corpus is the shadow corpus (``tests/test_shadow_signature.py``); the rows are computed, not listed.
"""
from __future__ import annotations

import contextlib
import os
import sys

import pytest

from jacopy.central.objects.kind import kind_of, reset_active_memo
from jacopy.central.objects.signature import _signature_of, real_branches, real_typing, shadow_typing

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_shadow_signature as SH  # noqa: E402

#: label -> the decision source that makes a legacy unknown / mismatch row defined (none at T0)
LEGACY_GAP_SOURCES: dict = {}

#: every signature node a branch can be made real by
BRANCHES = ("Interior", "MultivectorInterior")


@contextlib.contextmanager
def _as_if_real(real):
    """The typing a block making ``real`` real WOULD give, a branch not marked real included (``real_typing``
    refuses one at runtime: the question this ratchet asks is what it would turn known)."""
    import jacopy.central.objects.signature as S

    token = S._REAL.set(frozenset(real))
    reset_active_memo()
    try:
        yield
    finally:
        S._REAL.reset(token)
        reset_active_memo()


def known_violations(real):
    """The corpus rows of a branch in ``real`` whose real typing is known while the legacy one is unknown or a
    mismatch, and that carry no source label."""
    out = []
    for label, expr, reg in SH.corpus():
        sig = _signature_of(expr.op)
        if sig is None or sig.node not in real:
            continue
        with shadow_typing(False), real_typing(()):
            legacy = kind_of(expr, reg)  # the legacy typing: no branch real
        with _as_if_real(real):
            new = kind_of(expr, reg)
        if legacy.kind in ("unknown", "mismatch") and new.known and new.kind != "mismatch" \
                and label not in LEGACY_GAP_SOURCES:
            out.append(label)
    return sorted(out)


def test_no_real_branch_turns_an_unknown_row_known():
    assert known_violations(real_branches()) == []


def test_the_branches_the_ratchet_holds_back():
    """Two-way: the ratchet is live — making ``Interior`` real today would turn the inexpressible ``i_Df`` rows
    known (``ι_{Df} a`` typed a function), so that branch cannot go real before lane B decides them; the
    multivector interior has no such row."""
    inexpressible = sorted(k for k, v in SH.EXPECTED_DIVERGENCES.items() if v[2] == "inexpressible")
    assert known_violations({"Interior"}) == inexpressible
    assert known_violations({"MultivectorInterior"}) == []


def test_an_inexpressible_row_is_never_a_source_labelled_exception():
    for label, (legacy, shadow, cls) in SH.EXPECTED_DIVERGENCES.items():
        if cls == "inexpressible":
            assert label not in LEGACY_GAP_SOURCES, label
    assert all(isinstance(src, str) and src for src in LEGACY_GAP_SOURCES.values())


def test_wrong_fix_a_branch_made_real_without_the_ratchet(monkeypatch):
    """WRONG-FIX (xii): with ``Interior`` real and the row passed as an exception, ``ι_{Df} a`` is typed a
    function where the legacy typing refuses it; the ratchet (without the exception) reports it."""
    import contextvars

    import jacopy.central.objects.signature as S

    monkeypatch.setattr(S, "_REAL", contextvars.ContextVar("wrong_fix_real", default=frozenset({"Interior"})))
    assert "i_Df a" in known_violations(real_branches())
    monkeypatch.setitem(LEGACY_GAP_SOURCES, "i_Df a", "no decision")  # WRONG-FIX: an exception without a source
    with pytest.raises(AssertionError):
        test_an_inexpressible_row_is_never_a_source_labelled_exception()
