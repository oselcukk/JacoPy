"""A restored object passes its constructor's judgment (K-SAG F26-T fix round 8, item 4; gate r8 adversary S3 and
M1, verifier K1 S-1 and K-1).

Pickle and copy restore a slotted object without calling ``__init__``. Round 7 refused another anchor on the
tangent bundle in the constructor, but an algebroid ``("T", TM, anchor "sigma")`` pickled by the round-7 library
came back on HEAD and closed ``T.act(X, f) = X(f)`` (false for σ = 0) on every path; the legitimate
``algebroid("E")`` from the same pickle lost ``==``, ``hash`` and ``repr`` (no ``_base`` slot). The carrier's
restoration now fills the fields an older version did not save with today's defaults and asks the constructor's
judgment with the constructor's own code: what today's constructor refuses is refused on load, with the same
message; what it accepts comes back whole.

The fixtures are written by hand, not stored: ``_saved(cls, fields)`` pickles a reduction of ``cls`` with exactly
the fields an older library saved (the round-7 carrier had ``_name``, ``_bundle``, ``_anchor_name``; the round-7
HEAD derived carrier had ``_base`` and the label ``_derivation="∇"``), so the bytes are what that library wrote with
the standard ``pickle`` module (default protocol, ``copyreg.__newobj__`` reduction of a slotted class).
"""

from __future__ import annotations

import copy
import copyreg
import pickle

import pytest

import jacopy
from jacopy.central.algebroid.context import AlgebroidCarrier, Algebroid, AnchoredVF, algebroid
from jacopy.central.objects import functions, vector_fields
from jacopy.central.objects.bundle import TM, Bundle
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")


class _Saved:
    """The reduction an older library's pickle holds for ``cls`` with the saved ``fields``."""

    def __init__(self, cls, fields):
        self._cls, self._fields = cls, fields

    def __reduce_ex__(self, protocol):
        return (copyreg.__newobj__, (self._cls,), (None, dict(self._fields)))


#: protocol 1 writes the hand-built reduction as a call of ``copyreg.__newobj__`` (protocol 2 insists that the
#: class be the pickled object's own); loading runs the same path as a default-protocol pickle: ``cls.__new__``,
#: then the saved state given to the class's restoration
_PROTOCOL = 1


def _saved(cls, fields) -> bytes:
    return pickle.dumps(_Saved(cls, fields), protocol=_PROTOCOL)


def _r7_carrier(name, bundle, anchor="ρ") -> bytes:
    return _saved(AlgebroidCarrier, {"_name": name, "_bundle": bundle, "_anchor_name": anchor})


def _r7_algebroid(name, bundle, anchor="ρ") -> bytes:
    carrier = _Saved(AlgebroidCarrier, {"_name": name, "_bundle": bundle, "_anchor_name": anchor})
    return pickle.dumps(_Saved(Algebroid, {"_carrier": carrier, "_declarations": frozenset()}), protocol=_PROTOCOL)


def _closed(lhs, rhs, eng, reg):
    out = []
    for p in PATHS:
        try:
            if p == "prove":
                res = prove(lhs, rhs, engine=eng, registry=reg)
            elif p == "search":
                res = prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
            elif p == "eas":
                res = prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
            elif p == "certify":
                chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
                res = certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
            else:
                res = show_equal(lhs, rhs, engine=eng, registry=reg)
        except jacopy.errors.JacoPyError:
            continue
        if getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


def test_a_legitimate_algebroid_saved_by_round_7_comes_back_whole():
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine

    E = pickle.loads(_r7_algebroid("E", Bundle("E")))
    fresh = algebroid("E")
    assert E == fresh and hash(E) == hash(fresh) and repr(E) == repr(fresh)
    assert E.carrier.base is None and E.carrier.derivation is None and E.carrier.projector is None
    assert pickle.loads(_r7_carrier("E", Bundle("E"))) == fresh.carrier
    reg = PropertyRegistry()
    x, y = E.sections("x y")
    b = E.bracket(x, y)
    assert _closed(b, b, algebroid_engine(E, registry=reg), reg) == list(PATHS)


def test_a_refused_carrier_saved_by_round_7_is_refused_on_load_with_the_same_message():
    with pytest.raises(ValueError) as fresh:
        algebroid("T", TM, anchor_name="sigma")
    for data in (_r7_carrier("T", TM, "sigma"), _r7_algebroid("T", TM, "sigma")):
        with pytest.raises(ValueError) as loaded:
            pickle.loads(data)
        assert str(loaded.value) == str(fresh.value)


def test_a_derived_carrier_saved_without_its_connection_is_refused():
    # the round-7 HEAD derived context recorded the label "∇", not the connection
    base = _Saved(AlgebroidCarrier, {"_name": "A", "_bundle": Bundle("A"), "_anchor_name": "ρ"})
    data = pickle.dumps(_Saved(AlgebroidCarrier, {"_name": "A^∇", "_bundle": Bundle("A"), "_anchor_name": "ρ",
                                                  "_base": base, "_derivation": "∇"}), protocol=_PROTOCOL)
    with pytest.raises(TypeError, match=r"derived_algebroid\(base, connection\)"):
        pickle.loads(data)


def test_an_anchor_node_saved_on_the_tangent_algebroid_is_refused_on_load():
    (X,) = vector_fields("X")
    node = AnchoredVF(algebroid("A", Bundle("A")), X)
    state = node.__getstate__()
    fields = dict(state[1] if isinstance(state, tuple) else state)
    fields["_carrier"] = algebroid("A", TM).carrier
    with pytest.raises(ValueError, match="identity"):
        pickle.loads(_saved(AnchoredVF, fields))


def test_copies_and_pickles_of_todays_objects_are_unchanged():
    from jacopy.packages.metric_affine.derived import derived_algebroid
    from jacopy.packages.metric_affine.e_connection import e_connection

    A = algebroid("A")
    D = derived_algebroid(A, e_connection(A, "C"))
    for obj in (A, A.carrier, D, D.carrier, algebroid("T", TM)):
        for back in (pickle.loads(pickle.dumps(obj)), copy.copy(obj), copy.deepcopy(obj)):
            assert back == obj and hash(back) == hash(obj)
    (u,) = A.sections("u")
    node = A.anchor(u)
    assert pickle.loads(pickle.dumps(node)) == node and copy.deepcopy(node) == node
