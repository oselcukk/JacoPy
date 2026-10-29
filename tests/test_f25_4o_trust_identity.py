"""F25-4 lane O: trust, identity and oracle independence.

* K4X-D K-3: the oracle's decision reads (which axiom a proof used, whether
  a structure is a modeled one) never go through an engine predicate. A
  caller's structure the ENGINE accepts through its opt-in registry
  (``DeclaringStructure.register``) is not a modeled structure for the
  oracle, even under a library class's name.
* The record readers test classes nominally (MRO), never by ``isinstance``,
  which an ABC registration or a ``__class__`` property answers.
"""

import pytest

from jacopy.core.trust import (
    key_of,
    library_declarations,
    owner_of,
    record_kind,
    records_owner,
    step_label,
    step_role,
    structure_declarations,
)
from jacopy.proof.declarations import DeclaringStructure
from jacopy.proof.expansion import Definition
from jacopy.proof.result import Assumption
from jacopy.proof.step import ProofStep

pytest.importorskip("sympy")

from jacopy.central.objects.multivector import PVector  # noqa: E402
from jacopy.oracle.check import poisson_requires, unmodeled_assumption  # noqa: E402
from jacopy.packages.poisson.core import poisson_structure  # noqa: E402

PI = PVector("π", degree=2)


def _caller_poisson():
    class PoissonStructure:  # noqa: D401 - deliberately the library class's name
        def __init__(self, pi):
            self.pi = pi
            self.declarations = frozenset({"poisson"})

    DeclaringStructure.register(PoissonStructure)
    return PoissonStructure(PI)


def test_a_caller_structure_the_engine_accepts_is_not_modeled_by_the_oracle():
    mine = _caller_poisson()
    # the engine accepts the opted-in structure's declarations ...
    assert structure_declarations(mine) == frozenset({"poisson"})
    # ... the oracle reads only a library structure's
    assert library_declarations(mine) is None
    used = (Assumption("declared", "Poisson", owner=mine),)
    assert unmodeled_assumption(requires=used) == "assumption[PoissonStructure]"
    assert poisson_requires(requires=used) == set()


def test_the_library_structure_is_modeled():
    P = poisson_structure("π", declare=("poisson",))
    assert library_declarations(P) == structure_declarations(P) == frozenset({"poisson"})
    used = (Assumption("declared", "Poisson", owner=P),)
    assert unmodeled_assumption(requires=used) is None
    assert poisson_requires(requires=used) == {"π"}


def test_record_readers_are_nominal():
    class Virtual:
        owner = "fake"

    Definition.register(Virtual)  # an ABC registration: isinstance would say yes
    v = Virtual()
    assert isinstance(v, Definition)
    assert records_owner(v) is False
    assert owner_of(v) is None and key_of(v) is None

    class Spoof:
        @property
        def __class__(self):  # isinstance(Spoof(), ProofStep) is True
            return ProofStep

    s = Spoof()
    assert isinstance(s, ProofStep)
    assert step_role(s) is None and step_label(s) is None
    assert owner_of(s) is None and key_of(s) is None
    assert record_kind(s) is None


def test_record_readers_read_library_records():
    a = Assumption("declared", "Poisson", owner="O", key=("k",))
    assert record_kind(a) == "declared" and owner_of(a) == "O" and key_of(a) == ("k",)


# --------------------------------------------------------------------- #
# K4X-F K-1: a family rule's identity never falls back to a placeholder  #
# --------------------------------------------------------------------- #


class _Rule:
    def __init__(self, registry=None, k=0):
        self.k = k


class _Builder:
    def __init__(self, k):
        self.k = k

    def __call__(self, registry):
        return _Rule(registry, self.k)

    def build(self, registry):
        return _Rule(registry, self.k)


def _nameless_builds():
    import functools

    return {
        "partial": (functools.partial(_Rule, k=1), functools.partial(_Rule, k=2)),
        "callable instance": (_Builder(1), _Builder(2)),
        "bound method": (_Builder(1).build, _Builder(2).build),
    }


@pytest.mark.parametrize("label", sorted(_nameless_builds()))
def test_a_nameless_build_needs_a_key(label):
    from jacopy.research.structure_kinds import register_family_rule, unregister

    b1, b2 = _nameless_builds()[label]
    with pytest.raises(TypeError, match="needs key="):
        register_family_rule("never-a-tag", b1, "probe", order=99)
    r1 = register_family_rule("never-a-tag", b1, "probe one", order=99, key=f"probe.{label}.1")
    r2 = register_family_rule("never-a-tag", b2, "probe two", order=99, key=f"probe.{label}.2")
    try:
        assert r1.spec != r2.spec and "?" not in repr(r1.spec)
    finally:
        unregister(r1)
        unregister(r2)


def test_a_named_build_keeps_its_qualified_name():
    from jacopy.research.structure_kinds import register_family_rule, unregister

    r = register_family_rule("never-a-tag", _Rule, "probe", order=99)
    try:
        assert r.spec[0] == f"{__name__}._Rule"
        assert register_family_rule("never-a-tag", _Rule, "probe", order=99) is r  # idempotent
    finally:
        unregister(r)


# --------------------------------------------------------------------- #
# The oracle's tangent bundle: one bundle in every dimension flavour     #
# --------------------------------------------------------------------- #


def _tm_dim_cases():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.core.expr import Integer, Neg, Sum
    from jacopy.core.wedge import Wedge

    T3, T2 = TangentBundle(dim=3), TangentBundle(dim=2)
    (X3,) = vector_fields("X", bundle=T3)
    (Y,) = vector_fields("Y")
    (Z2,) = vector_fields("Z", bundle=T2)
    a = forms("a1 a2 a3 a4", degree=1, bundle=T3)
    b = forms("b1 b2 b3 b4", degree=1)
    return {
        "X(dim 3) + Y = Y + X(dim 3)": (Sum(X3, Y), Sum(Y, X3), "AGREE"),
        "[X(dim 3), Y] = -[Y, X(dim 3)]": (LieBracketVF(X3, Y), Neg(LieBracketVF(Y, X3)), "AGREE"),
        "X(dim 3) + Y = Y + Y": (Sum(X3, Y), Sum(Y, Y), "DISAGREE"),
        "four 1-forms in dim 3 wedge to 0": (Wedge(*a), Integer(0), "AGREE"),
        "three 1-forms in dim 3 wedge to 0": (Wedge(*a[:3]), Integer(0), "DISAGREE"),
        "four 1-forms, no fixed dim, wedge to 0": (Wedge(*b), Integer(0), "DISAGREE"),
        "two fixed dims": (Sum(X3, Z2), Sum(Z2, X3), "UNSUPPORTED"),
    }


@pytest.mark.parametrize("label", sorted(_tm_dim_cases()))
def test_the_oracle_models_a_fixed_dim_tm_as_tm(label):
    from jacopy.core.registry import PropertyRegistry
    from jacopy.oracle import check_equal

    lhs, rhs, want = _tm_dim_cases()[label]
    rep = check_equal(lhs, rhs, registry=PropertyRegistry(), owners=[])
    assert rep.verdict == want, (rep.verdict, rep.unsupported_type, rep.detail)
    if want == "UNSUPPORTED":
        assert rep.unsupported_type == "TM[two fixed dimensions]"
