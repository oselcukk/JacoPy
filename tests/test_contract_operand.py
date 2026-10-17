"""Contract: the operand predicate (jacopy.central.objects.operand, J-004).

A verdict TABLE (operand spelling × requested kind → valid / invalid /
unknown), the default-reject enforcement, structure identity of nodes
by name AND bundle, and the once-per-prover role declaration."""

from __future__ import annotations

import pytest

from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, PVector, forms, functions, vector_fields
from jacopy.central.objects.operand import (
    INVALID,
    UNKNOWN,
    VALID,
    combine,
    operand_roles,
    operand_verdict,
    owner_verdict,
    owns,
    require_operand,
)
from jacopy.core.expr import Atom, Integer, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import ForeignOperandError, NonGenericProbeError

reg = PropertyRegistry()
(f,) = functions("f", registry=reg)
X, Y = vector_fields("X Y")
om, et = forms("ω η", degree=1)
(a2,) = forms("α", degree=2)
BE, BF = Bundle("E"), Bundle("F")
E = algebroid("E", BE)
F = algebroid("F", BF)
u, v = E.sections("u v")
p, q = F.sections("p q")
P2 = PVector("P", degree=2)

SECTION_TABLE = [
    # (label, operand, verdict as a section of E)
    ("own section", u, VALID),
    ("zero", Integer(0), VALID),
    ("own sum", u + v, VALID),
    ("own negation", -u, VALID),
    ("function multiple", f * u, VALID),
    ("section of F", p, INVALID),
    ("TM vector field (E != TM)", X, INVALID),
    ("1-form", om, INVALID),
    ("function", f, INVALID),
    ("bivector", P2, INVALID),
    ("mixed sum u + p", u + p, INVALID),
    ("negated foreign", -p, INVALID),
    ("foreign multiple", f * p, INVALID),
    ("bare symbol", Symbol("s"), UNKNOWN),
    ("untyped coefficient", Symbol("c") * u, UNKNOWN),
]


@pytest.mark.parametrize("label,operand,expected", SECTION_TABLE, ids=[t[0] for t in SECTION_TABLE])
def test_section_verdict_table(label, operand, expected):
    assert operand_verdict(operand, kind="section", bundle=BE, registry=reg) == expected


def test_other_kinds():
    assert operand_verdict(X, kind="vector") == VALID
    assert operand_verdict(u, kind="vector") == INVALID  # an E-section is not a TM vector field
    assert operand_verdict(om, kind="form", degree=1) == VALID
    assert operand_verdict(om, kind="form", degree=2) == INVALID
    assert operand_verdict(a2, kind="form") == VALID
    assert operand_verdict(P2, kind="form", degree=2) == INVALID  # a bivector is not a 2-form
    assert operand_verdict(P2, kind="multivector", degree=2) == VALID
    assert operand_verdict(f, kind="function", registry=reg) == VALID
    assert operand_verdict(Symbol("g"), kind="function") == UNKNOWN
    assert operand_verdict(X, kind="function") == INVALID
    assert operand_verdict(Integer(0), kind="function") == VALID
    with pytest.raises(ValueError):
        operand_verdict(u, kind="section")  # no bundle
    with pytest.raises(ValueError):
        operand_verdict(u, kind="spinor")


def test_combine():
    assert combine(()) == VALID
    assert combine((VALID, UNKNOWN)) == UNKNOWN
    assert combine((UNKNOWN, INVALID, VALID)) == INVALID
    with pytest.raises(ValueError):
        combine(("maybe",))


def test_require_is_default_reject():
    assert require_operand(u, kind="section", bundle=BE) is u
    with pytest.raises(ForeignOperandError) as e:
        require_operand(p, kind="section", bundle=BE, role="u")
    assert e.value.verdict == INVALID and e.value.role == "u" and "not a section" in str(e.value)
    with pytest.raises(ForeignOperandError) as e:
        require_operand(Symbol("s"), kind="section", bundle=BE)
    assert e.value.verdict == UNKNOWN
    assert require_operand(Symbol("s"), kind="section", bundle=BE, unknown="accept") == Symbol("s")
    assert isinstance(e.value, TypeError)


class _Node(Atom):
    """A structure-owned atom carrying name and (optionally) bundle."""

    __slots__ = ("_n", "_b")

    def __init__(self, n, b=None):
        self._n, self._b = n, b

    @property
    def algebroid_name(self):
        return self._n

    @property
    def bundle(self):
        return self._b

    def _key(self):
        return (self._n, self._b)

    def _repr_inner(self):
        return f"node_{self._n}"


def test_structure_identity_is_name_and_bundle():
    assert owner_verdict(E, _Node("E", BE)) == VALID and owns(E, _Node("E", BE))
    assert owner_verdict(E, _Node("E", BF)) == INVALID  # same name, other bundle: another structure
    assert owner_verdict(E, _Node("F", BE)) == INVALID
    assert owner_verdict(E, _Node("E")) == UNKNOWN and not owns(E, _Node("E"))
    assert owner_verdict(E, Symbol("x")) == INVALID  # names no structure
    E2 = algebroid("E", Bundle("G"))  # same name, other bundle
    assert not owns(E2, _Node("E", BE))
    # today's algebroid nodes carry the name only: ownership is unconfirmable
    assert owner_verdict(E, E.bracket(u, v)) == UNKNOWN


@operand_roles(owner="alg", sections=("a", "b"), forms=("mu",), probes=("h",))
def _prover(alg, a, b, mu=None, h=None, registry=None):
    return (a, b, mu, h)


def test_role_declaration_checks_every_call():
    from jacopy.central.objects.probe import ProbeFunction

    assert _prover(E, u, v, om, ProbeFunction("h"), registry=reg)
    assert _prover.__operand_roles__["sections"] == ("a", "b")
    with pytest.raises(ForeignOperandError):
        _prover(E, u, p)  # a section of F
    with pytest.raises(ForeignOperandError):
        _prover(E, u, X)  # a TM vector field
    with pytest.raises(ForeignOperandError):
        _prover(E, u, v, mu=P2)  # not a form
    with pytest.raises(NonGenericProbeError):
        _prover(E, u, v, h=u)  # the probe is an operand
    with pytest.raises(NonGenericProbeError):
        _prover(E, u, v, h=Integer(1))  # a constant probe
    assert _prover(E, u, v) == (u, v, None, None)  # optional operands minted by the prover


def test_role_declaration_names_must_exist():
    with pytest.raises(TypeError):

        @operand_roles(owner="alg", sections=("nope",))
        def bad(alg, a):
            return a

    with pytest.raises(ValueError):
        operand_roles(owner="alg", spinors=("a",))
    with pytest.raises(TypeError):
        operand_roles(sections=("a",))  # sections need their structure


@operand_roles(vectors=("V",), probes=("f",))
def _tangent_prover(V, f=None, registry=None):
    return V


def test_tangent_provers_declare_probes_without_an_owner():
    from jacopy.central.objects.probe import ProbeFunction

    assert _tangent_prover(X, ProbeFunction("h")) == X
    with pytest.raises(NonGenericProbeError):
        _tangent_prover(X, Integer(7))  # the J-005 repro: a constant "generic" f
    with pytest.raises(NonGenericProbeError):
        _tangent_prover(X, Symbol("q"))  # an untyped symbol is not certified generic
    with pytest.raises(ForeignOperandError):
        _tangent_prover(u)  # an E-section is not a TM vector field
