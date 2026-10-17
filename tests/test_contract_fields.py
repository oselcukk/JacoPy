"""Contract: the node field contract (jacopy.core.fields, K1-16).

Two parts:

* the checker itself, on synthetic node classes that break exactly one
  rule each (so a checker that stops seeing a breach fails here);
* the CONFORMANCE GATE over every library node class (the display
  coverage recipes, plus custom-named / payload-carrying variants):
  the set of violations must equal the frozen MIGRATION LIST below —
  a new violation fails, and so does a listed one that has been fixed
  (the entry must then be deleted). The list is the work order of the
  core / package lanes; it must be empty when they close."""

from __future__ import annotations

from typing import Any

import pytest
from test_display_coverage import _recipes

from jacopy.core.expr import Atom, Expr, Integer, Symbol
from jacopy.core.fields import (
    VIOLATION_CODES,
    check_node,
    display_name_is_identity,
    edges,
    iter_edge_nodes,
    key_exprs,
    rebuild,
    references,
    slots_of,
)


# --------------------------------------------------------------------- #
# synthetic nodes, each breaking (or keeping) one rule                   #
# --------------------------------------------------------------------- #


class Good(Atom):
    __slots__ = ("_name", "_x")

    def __init__(self, name, x):
        self._name, self._x = name, x

    @property
    def name(self):
        return self._name

    @property
    def rewritable_slots(self):
        return (self._x,)

    def with_slots(self, x):
        return Good(self._name, x)

    def _key(self) -> Any:
        return (self._name, self._x)

    def _repr_inner(self):
        return f"{self._name}[{self._x._repr_inner()}]"


class Hidden(Atom):
    """An Expr in the identity that is neither an edge nor a reference."""

    __slots__ = ("_x",)

    def __init__(self, x):
        self._x = x

    def _key(self) -> Any:
        return (self._x,)

    def _repr_inner(self):
        return "hidden"


class Referenced(Hidden):
    """The same payload, declared an owner REFERENCE: conforms."""

    __slots__ = ()
    reference_fields = ("_x",)


class NamedOp(Atom):
    """A parametric operator whose display name is NOT identity."""

    __slots__ = ("_name", "_x")
    display_name_is_identity = False

    def __init__(self, x, name=None):
        self._x = x
        self._name = name or f"op_{x._repr_inner()}"

    @property
    def name(self):
        return self._name

    @property
    def rewritable_slots(self):
        return (self._x,)

    def with_slots(self, x):
        return NamedOp(x, self._name)

    def _key(self) -> Any:
        return (self._x,)

    def _repr_inner(self):
        return self._name


class NameInKey(NamedOp):
    __slots__ = ()

    def with_slots(self, x):
        return NameInKey(x, self._name)

    def _key(self) -> Any:
        return (self._name, self._x)


class DropsName(NamedOp):
    __slots__ = ()

    def with_slots(self, x):
        return DropsName(x)  # loses the custom name


class WithRegistry(Atom):
    __slots__ = ("_registry",)

    def __init__(self, registry):
        self._registry = registry

    def _key(self) -> Any:
        return ("r",)

    def _repr_inner(self):
        return "r"


class CompoundWithSlot(Expr):
    """A COMPOUND node that also carries a slot (a Hodge star with its
    metric): edges are children + slots for every node."""

    __slots__ = ("_arg", "_metric")

    def __init__(self, arg, metric):
        self._arg, self._metric = arg, metric

    @property
    def children(self):
        return (self._arg,)

    def _rebuild(self, new_children):
        return CompoundWithSlot(new_children[0], self._metric)

    @property
    def rewritable_slots(self):
        return (self._metric,)

    def with_slots(self, metric):
        return CompoundWithSlot(self._arg, metric)

    def _key(self) -> Any:
        return (self._arg, self._metric)

    def _repr_inner(self):
        return f"⋆_{self._metric._repr_inner()}{self._arg._repr_inner()}"


x, y, g = Symbol("x"), Symbol("y"), Symbol("g")


def codes(node):
    return {v.code for v in check_node(node)}


def test_codes_are_the_documented_ones():
    for node in (Hidden(x), NameInKey(x, "n"), DropsName(x, "n"), WithRegistry(object())):
        assert codes(node) <= set(VIOLATION_CODES)


def test_conforming_nodes_have_no_violation():
    assert codes(Good("a", x)) == set()
    assert codes(Referenced(x)) == set()
    assert codes(NamedOp(x, "custom")) == set()
    assert codes(CompoundWithSlot(x, g)) == set()


def test_each_breach_is_seen():
    assert codes(Hidden(x)) == {"hidden-payload"}
    assert codes(NameInKey(x, "n")) == {"name-in-identity"}
    assert "rebuild-slots" in codes(DropsName(x, "n"))
    assert "registry-field" in codes(WithRegistry(object()))


def test_display_name_role():
    assert display_name_is_identity(Symbol) is True
    assert display_name_is_identity(NamedOp) is False
    # a non-identity name: equal nodes whatever they are called
    assert NamedOp(x, "a") == NamedOp(x, "b")
    assert NameInKey(x, "a") != NameInKey(x, "b")


def test_references_are_not_edges():
    r = Referenced(x)
    assert references(r) == (x,) and edges(r) == ()
    assert key_exprs(r) == [x]


def test_edges_cover_compound_slots_and_rebuild():
    n = CompoundWithSlot(x, g)
    assert edges(n) == (x, g)
    assert list(iter_edge_nodes(n)) == [n, x, g]
    assert rebuild(n, (x, g)) is n
    assert rebuild(n, (y, g)) == CompoundWithSlot(y, g)
    assert rebuild(n, (x, y)) == CompoundWithSlot(x, y)
    with pytest.raises(ValueError):
        rebuild(n, (x,))
    assert slots_of(Integer(1)) == ()


# --------------------------------------------------------------------- #
# the conformance gate over the library                                  #
# --------------------------------------------------------------------- #


def _variants():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.metric import Metric
    from jacopy.core.hodge import HodgeStar

    X, Y = vector_fields("X Y")
    (om,) = forms("ω", degree=1)
    out = dict(_recipes())
    # custom display names (they must survive every rebuild)
    out["Interior[named]"] = Interior(X, name="i")
    out["LieBracketVF[named]"] = LieBracketVF(X, Y, name="B")
    # Expr payload outside children/slots
    out["HodgeStar[metric]"] = HodgeStar(om, 3, metric=Metric("g"))
    # an Expr held inside a NON-Expr payload object (the derived bracket's generator)
    from jacopy.brackets.base import BracketApply
    from jacopy.brackets.derived import DerivedBracket
    from jacopy.central.tangent.schouten import SN
    from jacopy.core.expr import Symbol

    out["BracketApply[DerivedBracket]"] = BracketApply(DerivedBracket(SN, Symbol("Q"), degree_Q=1), X, Y)
    return out


#: THE MIGRATION LIST (2026-10-17, main 903fe08): every known breach of
#: the field contract by a library node. Owners: core lane (K1-7
#: numerals, K1-16 HodgeStar / musical / tilde interior / display
#: names, J-008 the registry inside MultivectorInterior) and the
#: poisson lane (its owner-referencing atoms).
KNOWN_VIOLATIONS = {
    # core lane (B): K1-7 numerals
    "Integer": {"pickle", "copy"},
    "Rational": {"pickle", "copy"},
    "Power": {"pickle", "copy"},  # its recipe holds an Integer exponent
    # core lane (B): K1-16 hidden payload / custom names / names spelled from slots
    "HodgeStar[metric]": {"hidden-payload"},
    "Flat": {"hidden-payload", "derived-name"},
    "Sharp": {"hidden-payload", "derived-name"},
    "TildeInterior": {"hidden-payload", "derived-name"},
    "Interior": {"derived-name"},
    "Interior[named]": {"rebuild-slots"},
    "LieBracketVF": {"derived-name"},
    "LieBracketVF[named]": {"rebuild-slots"},
    "LieDerivative": {"derived-name"},
    "CovariantOp": {"derived-name"},
    "EndoVF": {"derived-name"},
    "BracketApply[DerivedBracket]": {"derived-name"},  # DerivedBracket's identity spells its generator
    "MultivectorInterior": {"registry-field", "derived-name"},  # + J-008
    # algebroid / generalized / metric_affine atoms (D, C; metric_affine with B)
    "AlgebroidBracket": {"derived-name"},
    "AnchoredVF": {"derived-name"},
    "Derivator": {"derived-name"},
    "Jacobiator": {"derived-name"},
    "LocalityOperator": {"derived-name"},
    "MappedSection": {"derived-name"},
    "MetricSharp": {"derived-name"},
    "Predator": {"derived-name"},
    "CourantD": {"derived-name"},
    "Curvature": {"derived-name"},
    "Torsion": {"derived-name"},
    # poisson lane (D): owner-referencing atoms
    "HamiltonianVF": {"hidden-payload", "derived-name"},
    "SharpVF": {"hidden-payload", "derived-name"},
    "NambuSharpVF": {"hidden-payload", "derived-name"},
    "PoissonBracketValue": {"hidden-payload"},
    "KoszulBracket": {"hidden-payload"},
    "SymplecticHamiltonianVF": {"hidden-payload", "derived-name"},
    "TildeAnholonomyCoefficient": {"hidden-payload"},
}


@pytest.mark.parametrize("name", sorted(_variants()))
def test_library_node_conformance(name):
    node = _variants()[name]
    found = codes(node)
    expected = KNOWN_VIOLATIONS.get(name, set())
    new = found - expected
    fixed = expected - found
    assert not new, f"{name}: new field-contract violations {sorted(new)}: {check_node(node)}"
    assert not fixed, f"{name}: {sorted(fixed)} no longer violated — delete it from KNOWN_VIOLATIONS"


def test_migration_list_names_real_recipes():
    assert set(KNOWN_VIOLATIONS) <= set(_variants())
