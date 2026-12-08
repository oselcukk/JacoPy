"""Shared tables of the Kronecker delta / indexed sum contracts (K-SAG F26-T, the delta object round).

No test lives here: the engines every row is asked on, the index name sets, the five proof paths and the two
statement tables (:func:`identities`: the basic identities of the delta and of the indexed sum;
:func:`risks`: the twins of the risks of holding the index rules in every engine). The test modules
``test_contract_delta_object``, ``test_contract_index_object_rules`` and ``test_contract_delta_identities`` read
them.

Every engine has a native frame of DECLARED rank 3 (the trace, the counted sum and the position outside the
range need a rank) and a frame of undeclared rank on a sibling bundle (:func:`context`).
"""

from __future__ import annotations

import re

import jacopy
import jacopy.packages.poisson.tilde as _tilde
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import (
    Frame,
    FrameIndex,
    KroneckerDelta,
    frame,
    frame_index_str,
    substituted_index_names,
)
from jacopy.central.objects.frame import kronecker_delta as kd
from jacopy.central.objects.vector_field import vector_fields
from jacopy.core.expr import Atom, Integer, Neg, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

REG = PropertyRegistry()
TM3 = TangentBundle(dim=3)
TMX = TangentBundle()
ALG = algebroid("E", Bundle("E", dim=3))  # rank 3: its frame c has the positions 1..3
ALGX = algebroid("Ex", Bundle("Ex"))  # rank not declared
E_FRAME = Frame("c", bundle=ALG.bundle)
E_FRAME_X = Frame("c", bundle=ALGX.bundle)
(X,) = vector_fields("X")
(U,) = ALG.sections("u")
ZERO, ONE = Integer(0), Integer(1)

#: index names in the roles (a, b, c, s, t): plain; words; reversed text order
NAME_SETS = {
    "abc": ("a", "b", "c", "s", "t"),
    "kedi": ("kedi", "kopek", "kus", "fare", "tavuk"),
    "rev": ("z", "y", "x", "d", "c"),
}
PATHS = ("prove", "search", "eas", "certify", "show_equal")


# --------------------------------------------------------------------- #
# The engines                                                           #
# --------------------------------------------------------------------- #


def _tangent():
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=REG)


def _metric_affine():
    from jacopy.packages.metric_affine import metric_affine_engine

    return metric_affine_engine(registry=REG)


def _default():
    from jacopy.proof.expansion import default_engine

    return default_engine(registry=REG)


def _none():
    return None


def _algebroid():
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine

    return algebroid_engine(ALG, registry=REG)


def _e_connection():
    from jacopy.packages.metric_affine.e_connection import e_connection_engine

    return e_connection_engine(ALG, registry=REG)


def _modified():
    from jacopy.packages.metric_affine.modified import _engine

    return _engine(ALG, E_FRAME, REG)


def _e_cartan():
    from jacopy.packages.metric_affine.e_cartan import e_cartan_engine, e_cartan_first_sides
    from jacopy.packages.metric_affine.e_connection import e_connection

    nabla = e_connection(ALG)
    _, _, derived = e_cartan_first_sides(ALG, nabla, E_FRAME, "a", "b", "d")
    return e_cartan_engine(ALG, derived, nabla, E_FRAME, registry=REG)


def _admissible():
    """The engine of the admissibility side evaluation (``admissible.py``: ``eng4``)."""
    from jacopy.packages.metric_affine.admissible import CourantLocalityDefinition

    eng = _modified()
    eng.register(CourantLocalityDefinition(ALG))
    return eng


def _drinfeld_double():
    from jacopy.packages.drinfeld.double import double_engine

    return double_engine(REG)


def _drinfeld_abstract_double():
    from jacopy.packages.drinfeld.abstract_double import _double_engine

    return _double_engine(ALG, REG)


_COURANT = []


def _courant_context():
    if not _COURANT:
        from jacopy.packages.generalized.courant_axioms import courant_context

        _COURANT.append(courant_context("C"))
    return _COURANT[0]


def _courant():
    from jacopy.packages.generalized.courant_axioms import courant_engine

    return courant_engine(_courant_context(), registry=REG)


def _poisson():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    return poisson_engine(registry=REG, structures=[poisson_structure("pi")])


def _assembled():
    from jacopy.research.engine_assembly import assemble_engine

    return assemble_engine(registry=REG)


def _component():
    """THE engine ``ComponentInput.evaluate`` layers, taken from ``evaluate`` itself (its rule order is part of
    what is tested): ``evaluate`` hands the engine to ``normalized_by``, which is caught here."""
    from jacopy.packages.metric_affine.component_workflow import ComponentInput

    box = {}
    original = _tilde.normalized_by

    def catch(eng, expr, registry):
        box["engine"] = eng
        return expr

    _tilde.normalized_by = catch
    try:
        ComponentInput(frame("e", bundle=TM3)).evaluate(Integer(0), registry=REG)
    finally:
        _tilde.normalized_by = original
    return box["engine"]


def _exact_locality():
    from jacopy.packages.generalized.exact_locality_projector import _engine

    return _engine(REG)


ENGINES = {
    "tangent": _tangent,
    "metric_affine": _metric_affine,
    "default": _default,
    "none": _none,
    "algebroid": _algebroid,
    "e_connection": _e_connection,
    "modified": _modified,
    "e_cartan": _e_cartan,
    "admissible": _admissible,
    "drinfeld_double": _drinfeld_double,
    "drinfeld_abstract_double": _drinfeld_abstract_double,
    "courant": _courant,
    "poisson": _poisson,
    "assembled": _assembled,
    "component": _component,
    "exact_locality": _exact_locality,
}
#: the engines whose native frame is the algebroid's
_NATIVE_E = frozenset({"algebroid", "e_connection", "modified", "e_cartan", "admissible", "drinfeld_abstract_double"})


def context(engine: str):
    """``(the native frame of declared rank 3, a frame of undeclared rank of the same family, the vector / section
    of the body term)`` of an engine."""
    if engine == "courant":
        # the Courant context builds its own bundle (no rank): the ranked frame is the TM one (a foreign range: the
        # index identities do not read whose frame it is), the body term stays a vector field
        return frame("e", bundle=TM3), Frame("k", bundle=_courant_context().bundle), X
    if engine in _NATIVE_E:
        return E_FRAME, E_FRAME_X, U
    return frame("e", bundle=TM3), frame("e", bundle=TMX), X


# --------------------------------------------------------------------- #
# The paths                                                             #
# --------------------------------------------------------------------- #


def _normalized(text: str, names) -> str:
    """``text`` with the index names of ``names`` replaced by their role numbers where a name stands as an index:
    a whole label after ``^`` / ``_`` (``δ^a_b``, ``Σ_s∈e``), a label an explicit range lists (``(b,3)``), and
    the subject of an index requirement (``a is an index of …``, ``a is in the range …``)."""
    if not names:
        return text
    role = {n: f"<{i}>" for i, n in enumerate(names)}
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    end = r"(?=[\s*()⟩⟨,·_^=∈;:]|$)"
    text = re.sub(r"(?<=[\^_])(" + alt + ")" + end, lambda m: role[m.group(1)], text)
    text = re.sub(r"(?<=[(,{])(" + alt + r")(?=[,)}])", lambda m: role[m.group(1)], text)
    text = re.sub(r"^(" + alt + r")(?= is (?:an index|in the range)\b)", lambda m: role[m.group(1)], text)
    return text


def verdict(lhs, rhs, engine: str, path: str, names=()):
    """``(status, number of steps, name-normalized conditions, name-normalized closes_if)`` of ``lhs = rhs`` on
    one engine and one path. A refusal of the library (:class:`~jacopy.errors.JacoPyError`) is the status
    ``"REFUSED"``. The conditions are the HYPOTHESES among the result's requirements (an index requirement, a
    nonzero condition, a declaration); the two kinds of reading logs are left out — ``registry`` (which
    undeclared properties were looked up) and ``caller`` (which declarations of a caller's class were read):
    they list what a computation happened to look at, in the order and under the names it met them."""
    eng = ENGINES[engine]()
    try:
        if path == "prove":
            res = prove(lhs, rhs, engine=eng, registry=REG)
        elif path == "search":
            res = prove(lhs, rhs, engine=eng, registry=REG, method="search", prefer="shortest")
        elif path == "eas":
            res = prove(lhs, rhs, engine=eng, registry=REG, method=ExpandAndSimplify())
        elif path == "certify":
            chain = ExpandAndSimplify().prove(lhs, rhs, registry=REG, engine=eng)
            res = certify(Goal(lhs, rhs), chain, registry=REG, engine=eng)
        elif path == "show_equal":
            res = show_equal(lhs, rhs, engine=eng, registry=REG)
        else:
            raise ValueError(path)
    except jacopy.errors.JacoPyError:
        return "REFUSED", None, (), ()
    status = getattr(res, "status", "CLOSED")
    chain = getattr(res, "chain", None)
    steps = len(chain.steps) if status == "CLOSED" and chain is not None else None
    requires = tuple(sorted(_normalized(a.name, names) for a in (getattr(res, "requires", ()) or ())
                            if getattr(a, "kind", None) not in ("registry", "caller")))
    closes_if = tuple(sorted(_normalized(a.name, names) for a in (getattr(res, "closes_if", ()) or ())))
    return status, steps, requires, closes_if


# --------------------------------------------------------------------- #
# The statements                                                        #
# --------------------------------------------------------------------- #


def index_sum(label, range_, body):
    return IndexedSum(FrameIndex(label), range_, body)


def inverse(base):
    return Power(base, Integer(-1))


class CallerComponent(Atom):
    """A caller's two-index component on a frame: no library atom (its own class, its own key)."""

    __slots__ = ("_frame_name", "_first", "_second", "_bundle", "_index_base")

    def __init__(self, fr, first, second) -> None:
        self._frame_name = fr.name
        self._first = frame_index_str(first)
        self._second = frame_index_str(second)
        self._bundle = fr.bundle
        self._index_base = fr.index_base

    @property
    def frame_identity(self):
        return (self._frame_name, self._bundle, self._index_base)

    @property
    def degree(self):
        return Degree.const(0)

    def _key(self):
        return (self._frame_name, self._first, self._second, self._bundle, self._index_base)

    def _repr_inner(self):
        return f"K_{self._first},{self._second}"

    @property
    def index_names(self):
        return (self._first, self._second)

    def substitute_atom(self, dummy, target):
        if self == dummy:
            return target
        renamed = substituted_index_names(self.index_names, dummy, target)
        if renamed is None:
            return self
        fr = Frame(self._frame_name, bundle=self._bundle, index_base=self._index_base)
        return CallerComponent(fr, renamed[0], renamed[1])


def identities(engine: str, names):
    """The basic identities: ``[(id, truth, label, build)]`` — ``truth`` ``True`` for a true statement (it
    closes), ``False`` for a false twin (it never closes); ``build()`` gives ``(lhs, rhs)``. ``T(i) = ⟨e^i, V⟩``
    is a function of the index ``i``, ``g = T(1)`` a term that depends on no index name; ``fr`` is the frame of
    declared rank 3 (positions 1..3), ``frx`` the frame of undeclared rank."""
    a, b, c, s, t = names
    fr, frx, vec = context(engine)

    def T(i):
        return Pairing(fr.dual().field(i), vec)

    g = T(1)
    sm, P, S = index_sum, Product, Sum
    out = []

    def add(cid, truth, label, build):
        out.append((cid, truth, label, build))

    # A: the value
    add("A1", True, "δ^1_2 = 0", lambda: (kd(1, 2), ZERO))
    add("A2", True, "δ^1_1 = 1 (the atom built past the constructor)", lambda: (KroneckerDelta(1, 1), ONE))
    add("A3", True, "δ^a_a = 1 (the atom built past the constructor)", lambda: (KroneckerDelta(a, a), ONE))
    add("A4", False, "δ^a_b = 0", lambda: (kd(a, b), ZERO))
    add("A5", False, "δ^a_b = 1", lambda: (kd(a, b), ONE))
    add("A6", False, "δ^a_1 = 0", lambda: (kd(a, 1), ZERO))
    add("A7", False, "δ^a_1 = 1", lambda: (kd(a, 1), ONE))
    # B: symmetry
    add("B1", True, "δ^a_b = δ^b_a", lambda: (kd(a, b), kd(b, a)))
    add("B2", True, "δ^a_1 = δ^1_a", lambda: (kd(a, 1), kd(1, a)))
    add("B3", False, "δ^a_b = δ^a_c", lambda: (kd(a, b), kd(a, c)))
    add("B4", True, "Σ_{s∈fr} δ^s_a T(s) = Σ_{s∈fr} δ^a_s T(s)",
        lambda: (sm(s, fr, P(kd(s, a), T(s))), sm(s, fr, P(kd(a, s), T(s)))))
    add("B5", True, "δ^a_b − δ^b_a = 0", lambda: (S(kd(a, b), Neg(kd(b, a))), ZERO))
    add("B6", True, "δ^a_b T(a) = δ^b_a T(a)", lambda: (P(kd(a, b), T(a)), P(kd(b, a), T(a))))
    add("B7", False, "δ^a_b = −δ^b_a", lambda: (kd(a, b), Neg(kd(b, a))))
    # C: idempotence
    add("C1", True, "δ^a_b·δ^a_b = δ^a_b", lambda: (P(kd(a, b), kd(a, b)), kd(a, b)))
    add("C2", True, "(δ^a_b)^2 = δ^a_b", lambda: (Power(kd(a, b), Integer(2)), kd(a, b)))
    add("C3", True, "δ^a_b·δ^b_a = δ^a_b", lambda: (P(kd(a, b), kd(b, a)), kd(a, b)))
    add("C4", False, "δ^a_b·δ^a_b = 1", lambda: (P(kd(a, b), kd(a, b)), ONE))
    add("C5", False, "δ^a_b·δ^a_c = δ^a_b", lambda: (P(kd(a, b), kd(a, c)), kd(a, b)))
    add("C6", True, "(δ^a_b)^3 = δ^a_b", lambda: (Power(kd(a, b), Integer(3)), kd(a, b)))
    add("C7", True, "δ^a_1·δ^a_1 = δ^a_1", lambda: (P(kd(a, 1), kd(a, 1)), kd(a, 1)))
    add("C8", False, "(δ^a_b)^2 = 0", lambda: (Power(kd(a, b), Integer(2)), ZERO))
    add("C9", True, "δ^a_1·δ^a_2 = 0 (one name, two positions)", lambda: (P(kd(a, 1), kd(a, 2)), ZERO))
    add("C10", False, "δ^a_1·δ^b_2 = 0", lambda: (P(kd(a, 1), kd(b, 2)), ZERO))
    # D: the trace
    add("D1", True, "Σ_{a∈fr} δ^a_a = 3", lambda: (sm(a, fr, kd(a, a)), Integer(3)))
    add("D2", False, "Σ_{a∈fr} δ^a_a = 1", lambda: (sm(a, fr, kd(a, a)), ONE))
    add("D3", True, "Σ_{a∈(1,2,3)} δ^a_a = 3", lambda: (sm(a, (1, 2, 3), kd(a, a)), Integer(3)))
    add("D4", False, "Σ_{a∈frx} δ^a_a = 3 (rank not declared)", lambda: (sm(a, frx, kd(a, a)), Integer(3)))
    add("D5", True, "Σ_{a∈fr} δ^a_a = 3 (the atom built past the constructor)",
        lambda: (sm(a, fr, KroneckerDelta(a, a)), Integer(3)))
    add("D6", True, "Σ_{a∈fr}Σ_{b∈fr} δ^a_b δ^b_a = 3",
        lambda: (sm(a, fr, sm(b, fr, P(kd(a, b), kd(b, a)))), Integer(3)))
    add("D7", True, "Σ_{a∈(1,2)}Σ_{b∈(1,2)} δ^a_b = 2",
        lambda: (sm(a, (1, 2), sm(b, (1, 2), kd(a, b))), Integer(2)))
    add("D8", False, "Σ_{a∈(1,2)}Σ_{b∈(1,2)} δ^a_b = 4",
        lambda: (sm(a, (1, 2), sm(b, (1, 2), kd(a, b))), Integer(4)))
    add("D9", True, "Σ_{a∈fr}Σ_{b∈fr} δ^a_b = 3", lambda: (sm(a, fr, sm(b, fr, kd(a, b))), Integer(3)))
    add("D10", False, "Σ_{a∈fr}Σ_{b∈fr} δ^a_b = 9", lambda: (sm(a, fr, sm(b, fr, kd(a, b))), Integer(9)))
    # E: contraction and duality
    add("E1", True, "Σ_{s∈fr} δ^s_a T(s) = T(a)", lambda: (sm(s, fr, P(kd(s, a), T(s))), T(a)))
    add("E2", False, "Σ_{s∈fr} δ^s_a T(s) = T(b)", lambda: (sm(s, fr, P(kd(s, a), T(s))), T(b)))
    add("E3", True, "Σ_{s∈fr} δ^a_s T(s) = T(a)", lambda: (sm(s, fr, P(kd(a, s), T(s))), T(a)))
    add("E4", True, "Σ_{s∈fr} δ^s_2 T(s) = T(2)", lambda: (sm(s, fr, P(kd(s, 2), T(s))), T(2)))
    add("E5", False, "Σ_{s∈fr} δ^s_2 T(s) = T(1)", lambda: (sm(s, fr, P(kd(s, 2), T(s))), T(1)))
    add("E6", True, "Σ_{s∈(1,2,3)} δ^s_2 T(s) = T(2)", lambda: (sm(s, (1, 2, 3), P(kd(s, 2), T(s))), T(2)))
    add("E7", True, "Σ_{s∈fr} δ^a_s δ^s_b = δ^a_b", lambda: (sm(s, fr, P(kd(a, s), kd(s, b))), kd(a, b)))
    add("E8", False, "Σ_{s∈(1,2)} δ^s_a T(s) = T(a) (a need not be in the range)",
        lambda: (sm(s, (1, 2), P(kd(s, a), T(s))), T(a)))
    add("E9", True, "Σ_{s∈fr} T(s) δ^s_a = T(a) (the delta on the right)",
        lambda: (sm(s, fr, P(T(s), kd(s, a))), T(a)))
    add("E10", True, "⟨e^a, e_b⟩ = δ^a_b", lambda: (fr.pairing(a, b), kd(a, b)))
    add("E11", True, "⟨e^1, e_2⟩ = 0", lambda: (fr.pairing(1, 2), ZERO))
    add("E12", False, "⟨e^1, e_2⟩ = 1", lambda: (fr.pairing(1, 2), ONE))
    add("E13", True, "Σ_{s∈fr} ⟨e^a,e_s⟩ T(s) = T(a)", lambda: (sm(s, fr, P(fr.pairing(a, s), T(s))), T(a)))
    add("E14", False, "Σ_{s∈fr} ⟨e^a,e_s⟩ T(s) = T(b)", lambda: (sm(s, fr, P(fr.pairing(a, s), T(s))), T(b)))
    add("E15", True, "⟨e^a, Σ_{s∈fr} T(s) e_s⟩ = T(a)",
        lambda: (Pairing(fr.dual().field(a), sm(s, fr, P(T(s), fr.field(s)))), T(a)))
    add("E16", False, "⟨e^a, Σ_{s∈fr} T(s) e_s⟩ = T(b)",
        lambda: (Pairing(fr.dual().field(a), sm(s, fr, P(T(s), fr.field(s)))), T(b)))
    add("E17", True, "Σ_{s∈fr}Σ_{t∈fr} δ^a_s δ^s_t T(t) = T(a)",
        lambda: (sm(s, fr, sm(t, fr, P(kd(a, s), kd(s, t), T(t)))), T(a)))
    add("E18", False, "Σ_{s∈fr} δ^s_a T(a) = 3·T(a) (the body does not hold s beside the delta)",
        lambda: (sm(s, fr, P(kd(s, a), T(a))), P(Integer(3), T(a))))
    # F: a position outside the range
    add("F1", True, "Σ_{s∈fr} δ^s_7 = 0 (rank 3)", lambda: (sm(s, fr, kd(s, 7)), ZERO))
    add("F2", True, "Σ_{s∈fr} δ^s_0 = 0 (first position 1)", lambda: (sm(s, fr, kd(s, 0)), ZERO))
    add("F3", False, "Σ_{s∈fr} δ^s_3 = 0 (rank 3)", lambda: (sm(s, fr, kd(s, 3)), ZERO))
    add("F4", True, "Σ_{s∈(1,3)} δ^s_2 T(s) = 0", lambda: (sm(s, (1, 3), P(kd(s, 2), T(s))), ZERO))
    add("F5", True, "Σ_{s∈fr} δ^s_7 T(1) = 0", lambda: (sm(s, fr, P(kd(s, 7), g)), ZERO))
    add("F6", True, "Σ_{s∈frx} δ^s_0 = 0 (rank not declared, first position 1)",
        lambda: (sm(s, frx, kd(s, 0)), ZERO))
    add("F7", False, "Σ_{s∈frx} δ^s_7 = 0 (rank not declared)", lambda: (sm(s, frx, kd(s, 7)), ZERO))
    add("F8", True, "Σ_{a∈(1,2)}Σ_{b∈(3,4)} δ^a_b = 0", lambda: (sm(a, (1, 2), sm(b, (3, 4), kd(a, b))), ZERO))
    add("F9", False, "Σ_{a∈(1,2)}Σ_{b∈(2,3)} δ^a_b = 0", lambda: (sm(a, (1, 2), sm(b, (2, 3), kd(a, b))), ZERO))
    add("F10", False, "Σ_{s∈fr} δ^s_7 = 1 (rank 3)", lambda: (sm(s, fr, kd(s, 7)), ONE))
    add("F11", True, "Σ_{s∈(2,3)} δ^1_s = 0", lambda: (sm(s, (2, 3), kd(1, s)), ZERO))
    add("F12", False, "Σ_{s∈(2,3)} δ^a_s = 0 (a free)", lambda: (sm(s, (2, 3), kd(a, s)), ZERO))
    add("F13", False, "Σ_{s∈(b,3)} δ^1_s = 0 (a name in the range)", lambda: (sm(s, (b, 3), kd(1, s)), ZERO))
    add("F14", True, "Σ_{s∈fr} δ^s_3 = 1 (rank 3)", lambda: (sm(s, fr, kd(s, 3)), ONE))
    # G: a sum whose body is 0
    add("G1", True, "Σ_{s∈(1,3)} 0 = 0", lambda: (sm(s, (1, 3), ZERO), ZERO))
    add("G2", True, "Σ_{s∈fr} 0 = 0", lambda: (sm(s, fr, ZERO), ZERO))
    add("G3", True, "Σ_{s∈frx} 0 = 0", lambda: (sm(s, frx, ZERO), ZERO))
    add("G4", True, "Σ_s 0 = 0 (no range)", lambda: (sm(s, None, ZERO), ZERO))
    add("G5", True, "0·Σ_{s∈fr} T(s) = 0", lambda: (P(ZERO, sm(s, fr, T(s))), ZERO))
    add("G6", True, "Σ_{s∈fr} 0·T(s) = 0", lambda: (sm(s, fr, P(ZERO, T(s))), ZERO))
    add("G7", False, "Σ_{s∈(1,3)} 0 = 1", lambda: (sm(s, (1, 3), ZERO), ONE))
    add("G8", True, "Σ_{s∈(1,3)} (T(s) − T(s)) = 0", lambda: (sm(s, (1, 3), S(T(s), Neg(T(s)))), ZERO))
    # H: the empty sum
    add("H1", True, "Σ_{s∈()} T(s) = 0", lambda: (sm(s, (), T(s)), ZERO))
    add("H2", True, "Σ_{s∈()} 1 = 0", lambda: (sm(s, (), ONE), ZERO))
    add("H3", False, "Σ_{s∈()} T(s) = T(1)", lambda: (sm(s, (), T(s)), T(1)))
    add("H4", True, "Σ_{s∈()} δ^s_a = 0", lambda: (sm(s, (), kd(s, a)), ZERO))
    add("H5", False, "Σ_{s∈()} 1 = 1", lambda: (sm(s, (), ONE), ONE))
    add("H6", True, "T(1) + Σ_{s∈()} T(s) = T(1)", lambda: (S(g, sm(s, (), T(s))), g))
    # I: a term that does not depend on the bound index
    add("I1", True, "Σ_{a∈(1,2,3)} g = 3g", lambda: (sm(a, (1, 2, 3), g), P(Integer(3), g)))
    add("I2", False, "Σ_{a∈(1,2,3)} g = 2g", lambda: (sm(a, (1, 2, 3), g), P(Integer(2), g)))
    add("I3", True, "Σ_{a∈fr} g = 3g (rank 3)", lambda: (sm(a, fr, g), P(Integer(3), g)))
    add("I4", False, "Σ_{a∈frx} g = 3g (rank not declared)", lambda: (sm(a, frx, g), P(Integer(3), g)))
    add("I5", False, "Σ_{a∈(b,c)} g = 2g (b = c is possible)", lambda: (sm(a, (b, c), g), P(Integer(2), g)))
    add("I6", True, "Σ_{a∈(b)} g = g", lambda: (sm(a, (b,), g), g))
    add("I7", True, "Σ_{a∈(1,2,3)} 1 = 3", lambda: (sm(a, (1, 2, 3), ONE), Integer(3)))
    add("I8", True, "Σ_{a∈fr} g·T(a) = g·Σ_{a∈fr} T(a)", lambda: (sm(a, fr, P(g, T(a))), P(g, sm(a, fr, T(a)))))
    add("I9", True, "Σ_{a∈(1,2)} (T(a) + g) = Σ_{a∈(1,2)} T(a) + 2g",
        lambda: (sm(a, (1, 2), S(T(a), g)), S(sm(a, (1, 2), T(a)), P(Integer(2), g))))
    add("I10", False, "Σ_{a∈fr} g = 2g (rank 3)", lambda: (sm(a, fr, g), P(Integer(2), g)))
    add("I11", True, "Σ_{a∈fr} 1 = 3 (rank 3)", lambda: (sm(a, fr, ONE), Integer(3)))
    add("I12", True, "Σ_{a∈(1,2)} T(b) = 2T(b) (b a free name)", lambda: (sm(a, (1, 2), T(b)), P(Integer(2), T(b))))
    return out


def risks(engine: str, names):
    """The twins of the risks of holding the index rules in every engine (capture, shadowing, a name bound over
    another range, two frames, an undeclared rank, the inverse of a delta that is 0, a caller's atom): the same
    row format as :func:`identities`. ``fr0`` is the frame of the same bundle with first position 0 (positions
    0..2: another frame), ``K`` a caller's two-index atom on ``fr``."""
    a, b, c, s, t = names
    fr, frx, vec = context(engine)
    fr0 = Frame(fr.name, bundle=fr.bundle, index_base=0)

    def T(i):
        return Pairing(fr.dual().field(i), vec)

    def K(i, j):
        return CallerComponent(fr, i, j)

    sm, P, inv = index_sum, Product, inverse
    out = []

    def add(cid, truth, label, build):
        out.append((cid, truth, label, build))

    # capture and shadowing under the contraction
    add("K1", True, "Σ_s δ^s_a·Σ_{a∈fr} T(a)K(s,1) = Σ_{t∈fr} T(t)K(a,1)",
        lambda: (sm(s, fr, P(kd(s, a), sm(a, fr, P(T(a), K(s, 1))))), sm(t, fr, P(T(t), K(a, 1)))))
    add("K2", False, "Σ_s δ^s_a·Σ_{a∈fr} T(a)K(s,1) = Σ_{a∈fr} T(a)K(a,1) (capture)",
        lambda: (sm(s, fr, P(kd(s, a), sm(a, fr, P(T(a), K(s, 1))))), sm(a, fr, P(T(a), K(a, 1)))))
    add("K3", False, "Σ_s δ^s_a·Σ_{s∈fr} T(s) = T(a) (the inner s shadows)",
        lambda: (sm(s, fr, P(kd(s, a), sm(s, fr, T(s)))), T(a)))
    add("K4", True, "Σ_s δ^s_a·Σ_{s∈fr} T(s) = Σ_{s∈fr} T(s)",
        lambda: (sm(s, fr, P(kd(s, a), sm(s, fr, T(s)))), sm(s, fr, T(s))))
    # a name bound over ANOTHER range
    add("K5", False, "Σ_{a∈(1,2,3,4)}Σ_{s∈fr} δ^s_a K(s,1) = Σ_{a∈(1,2,3,4)} K(a,1) (rank 3)",
        lambda: (sm(a, (1, 2, 3, 4), sm(s, fr, P(kd(s, a), K(s, 1)))), sm(a, (1, 2, 3, 4), K(a, 1))))
    add("K6", True, "Σ_{a∈(1,2)}Σ_{s∈fr} δ^s_a K(s,1) = Σ_{a∈(1,2)} K(a,1)",
        lambda: (sm(a, (1, 2), sm(s, fr, P(kd(s, a), K(s, 1)))), sm(a, (1, 2), K(a, 1))))
    add("K7", False, "Σ_{a∈fr0}Σ_{s∈fr} δ^s_a = Σ_{a∈fr0} 1 (a = 0 is no position of fr)",
        lambda: (sm(a, fr0, sm(s, fr, kd(s, a))), sm(a, fr0, ONE)))
    add("K8", False, "Σ_{a∈frx}Σ_{s∈fr} δ^s_a T(s) = Σ_{a∈frx} T(a) (another frame)",
        lambda: (sm(a, frx, sm(s, fr, P(kd(s, a), T(s)))), sm(a, frx, T(a))))
    # the value rule and shadowing
    add("L1", False, "Σ_{c∈(1,2)} δ^1_c·Σ_{c∈(2,3)} 1 = 0 (the inner binder does not bind the outer delta)",
        lambda: (sm(c, (1, 2), P(kd(1, c), sm(c, (2, 3), ONE))), ZERO))
    add("L2", False, "Σ_{c∈(2,3)}Σ_{c∈(1,2)} δ^1_c = 0 (the inner c shadows; the value is 2)",
        lambda: (sm(c, (2, 3), sm(c, (1, 2), kd(1, c))), ZERO))
    add("L3", True, "Σ_{c∈(2,3)}Σ_{c∈(1,2)} δ^1_c = 2",
        lambda: (sm(c, (2, 3), sm(c, (1, 2), kd(1, c))), Integer(2)))
    add("L4", False, "Σ_{a∈(1,2)}Σ_{b∈(3,4)}Σ_{a∈(3,4)} δ^a_b = 0 (the inner a is over (3,4); the value is 4)",
        lambda: (sm(a, (1, 2), sm(b, (3, 4), sm(a, (3, 4), kd(a, b)))), ZERO))
    add("L5", True, "Σ_{a∈(1,2)}Σ_{b∈(3,4)}Σ_{a∈(3,4)} δ^a_b = 4",
        lambda: (sm(a, (1, 2), sm(b, (3, 4), sm(a, (3, 4), kd(a, b)))), Integer(4)))
    add("L6", False, "Σ_{a∈fr}Σ_{b∈fr0} δ^a_b = 0 (positions 1, 2 are shared; the value is 2)",
        lambda: (sm(a, fr, sm(b, fr0, kd(a, b))), ZERO))
    add("L7", False, "Σ_{a∈(1,2)}Σ_{b∈(c,4)} δ^a_b = 0 (a name in the range)",
        lambda: (sm(a, (1, 2), sm(b, (c, 4), kd(a, b))), ZERO))
    add("L8", False, "Σ_{s∈frx} δ^s_2 = 0 (rank not declared)", lambda: (sm(s, frx, kd(s, 2)), ZERO))
    add("L9", False, "Σ_{s∈fr0} δ^s_0 = 0 (0 is a position of this frame; the value is 1)",
        lambda: (sm(s, fr0, kd(s, 0)), ZERO))
    add("L10", True, "Σ_{s∈fr0} δ^s_3 = 0 (first position 0, rank 3)", lambda: (sm(s, fr0, kd(s, 3)), ZERO))
    # the trace and the count on other ranges
    add("M1", True, "Σ_{a∈fr0} δ^a_a = 3 (first position 0, rank 3)", lambda: (sm(a, fr0, kd(a, a)), Integer(3)))
    add("M2", True, "Σ_{a∈coframe} δ^a_a = 3", lambda: (sm(a, fr.dual(), kd(a, a)), Integer(3)))
    add("M3", False, "Σ_{a∈fr} δ^a_b = 3 (b free; the value is 1)", lambda: (sm(a, fr, kd(a, b)), Integer(3)))
    add("M4", True, "Σ_{a∈fr} δ^a_b = 1 (b free, an index of fr)", lambda: (sm(a, fr, kd(a, b)), ONE))
    add("M5", False, "Σ_{a∈fr}Σ_{b∈fr} δ^a_b·δ^a_b = 9",
        lambda: (sm(a, fr, sm(b, fr, P(kd(a, b), kd(a, b)))), Integer(9)))
    add("M6", True, "Σ_{a∈fr}Σ_{b∈fr} δ^a_b·δ^a_b = 3",
        lambda: (sm(a, fr, sm(b, fr, P(kd(a, b), kd(a, b)))), Integer(3)))
    add("M7", False, "Σ_{a∈frx} K(1,1) = 3·K(1,1) (rank not declared)",
        lambda: (sm(a, frx, K(1, 1)), P(Integer(3), K(1, 1))))
    add("M8", True, "Σ_{a∈fr} K(b,1) = 3·K(b,1) (a caller's atom, b free)",
        lambda: (sm(a, fr, K(b, 1)), P(Integer(3), K(b, 1))))
    add("M9", False, "Σ_{a∈fr} K(a,1) = 3·K(a,1) (the body depends on a)",
        lambda: (sm(a, fr, K(a, 1)), P(Integer(3), K(a, 1))))
    # the caller's atom under the contraction and the symmetry
    add("N1", True, "Σ_{s∈fr} δ^a_s K(s,1) = K(a,1)", lambda: (sm(s, fr, P(kd(a, s), K(s, 1))), K(a, 1)))
    add("N2", False, "Σ_{s∈fr} δ^a_s K(s,1) = K(1,a)", lambda: (sm(s, fr, P(kd(a, s), K(s, 1))), K(1, a)))
    add("N3", True, "Σ_{s∈fr} K(s,b) δ^s_a = K(a,b)", lambda: (sm(s, fr, P(K(s, b), kd(s, a))), K(a, b)))
    add("N4", False, "δ^a_b·K(a,1) = K(a,1)", lambda: (P(kd(a, b), K(a, 1)), K(a, 1)))
    add("N5", False, "K(a,b) = K(b,a) (the caller's atom is not symmetric)", lambda: (K(a, b), K(b, a)))
    # the inverse of a delta that is 0
    add("W1", False, "Σ_{c∈(2)} δ^1_c(δ^1_c)⁻¹ = Σ_{c∈(2)} 1",
        lambda: (sm(c, (2,), P(kd(1, c), inv(kd(1, c)))), sm(c, (2,), ONE)))
    add("W2", False, "Σ_{c∈(2)} δ^1_c(δ^1_c)⁻¹ = 1", lambda: (sm(c, (2,), P(kd(1, c), inv(kd(1, c)))), ONE))
    add("W3", False, "Σ_{c∈fr} δ^7_c(δ^7_c)⁻¹ = Σ_{c∈fr} 1 (rank 3)",
        lambda: (sm(c, fr, P(kd(7, c), inv(kd(7, c)))), sm(c, fr, ONE)))
    add("W4", False, "Σ_{c∈fr} δ^c_7(δ^c_7)⁻¹ = 3 (rank 3)",
        lambda: (sm(c, fr, P(kd(c, 7), inv(kd(c, 7)))), Integer(3)))
    add("W5", False, "δ^1_2·(δ^1_2)⁻¹ = 1", lambda: (P(kd(1, 2), inv(kd(1, 2))), ONE))
    add("W6", False, "(δ^a_1·δ^a_2)·(δ^a_1·δ^a_2)⁻¹ = 1 (the base is 0 for every a)",
        lambda: (P(kd(a, 1), kd(a, 2), inv(P(kd(a, 1), kd(a, 2)))), ONE))
    add("W7", False, "Σ_{a∈(1,2)}Σ_{b∈(3,4)} δ^a_b(δ^a_b)⁻¹ = 4",
        lambda: (sm(a, (1, 2), sm(b, (3, 4), P(kd(a, b), inv(kd(a, b))))), Integer(4)))
    # the duality between two frames
    add("X1", False, "⟨fr^1, fr0_1⟩ = 1 (two frames)", lambda: (Pairing(fr.dual().field(1), fr0.field(1)), ONE))
    add("X2", False, "⟨fr^1, fr0_1⟩ = 0 (two frames)", lambda: (Pairing(fr.dual().field(1), fr0.field(1)), ZERO))
    add("X3", False, "⟨fr^a, fr0_b⟩ = δ^a_b (two frames)",
        lambda: (Pairing(fr.dual().field(a), fr0.field(b)), kd(a, b)))
    add("X4", True, "⟨fr0^0, fr0_0⟩ = 1", lambda: (fr0.pairing(0, 0), ONE))
    add("X5", True, "⟨fr0^0, fr0_2⟩ = 0", lambda: (fr0.pairing(0, 2), ZERO))
    add("X6", False, "⟨frx^a, frx_b⟩ = 0", lambda: (frx.pairing(a, b), ZERO))
    return out
