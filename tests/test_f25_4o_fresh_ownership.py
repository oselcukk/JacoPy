"""F25-4 lane O: whose a name is (K4X-B K-1, K-2).

``fresh_unclaimed_name`` asks the registry's raw exact records
(``PropertyRegistry.claimed_names``): a declaration hidden by strict mode
or an ``axioms()`` whitelist still owns its name (K-2), and a class or
predicate declaration, which answers for every symbol alike, owns none, so
the service stays total (K-1)."""

import threading

from jacopy.central.algebroid import algebroid, prove_locality_anchor_annihilation
from jacopy.central.objects import Bundle, functions, vector_fields
from jacopy.core.expr import Symbol
from jacopy.core.fresh import fresh_unclaimed_name
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Closed, Graded, ProofRef, Provenance, Scalar
from jacopy.core.registry import PropertyRegistry


def _returns_within(fn, seconds=10.0):
    out = []
    t = threading.Thread(target=lambda: out.append(fn()), daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), "fresh_unclaimed_name did not return"
    return out[0]


def test_a_hidden_declaration_still_owns_its_name():
    reg = PropertyRegistry()
    reg.declare(Symbol("h"), Scalar())
    assert fresh_unclaimed_name("h", registry=reg) == "h1"
    with reg.axioms([Graded]):
        assert Symbol("h") not in reg  # visibility: hidden from proofs
        assert fresh_unclaimed_name("h", registry=reg) == "h1"  # ownership: still the caller's


def test_a_derived_declaration_owns_its_name_in_strict_mode():
    reg = PropertyRegistry()
    reg.declare(Symbol("h"), Scalar(provenance=Provenance.DERIVED, proof=ProofRef("test", ())))
    reg.set_strict(True)
    assert Symbol("h") not in reg
    assert fresh_unclaimed_name("h", registry=reg) == "h1"


def test_a_name_inside_a_declared_expression_is_claimed():
    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    # an annotation (Scalar on a compound is read by no judge and is refused since K-SAG F26-T T0.0)
    reg.declare(Pairing(Symbol("h"), X), Closed())
    assert fresh_unclaimed_name("h", registry=reg) == "h1"


def test_an_unclaimed_name_is_given():
    reg = PropertyRegistry()
    reg.declare(Symbol("h"), Scalar())
    assert fresh_unclaimed_name("k", registry=reg) == "k"
    reg.retract(Symbol("h"), Scalar)
    assert fresh_unclaimed_name("h", registry=reg) == "h"


def test_class_and_predicate_declarations_claim_no_name():
    reg = PropertyRegistry()
    reg.declare_for_class(Symbol, Scalar())
    assert _returns_within(lambda: fresh_unclaimed_name("h", registry=reg)) == "h"
    reg2 = PropertyRegistry()
    reg2.declare_for_predicate(lambda e: isinstance(e, Symbol), Scalar())
    assert _returns_within(lambda: fresh_unclaimed_name("h", registry=reg2)) == "h"


def test_a_builder_inside_axioms_does_not_alias_a_callers_constant():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    reg.declare(Symbol("h"), Scalar())  # the caller's R-constant h
    E = algebroid("E", Bundle("E"), declare=("local", "anchor-morphism", "regular"))
    u, v = E.sections("u v")
    with reg.axioms([Graded]):
        res = prove_locality_anchor_annihilation(E, u, v, f, registry=reg)
    assert res.status == "UNVERIFIED", res.reason  # the narrative chain, as outside the block
    assert [type(p) for p in reg.all_for(Symbol("h"))] == [Scalar]  # the constant is untouched
    assert not any("on h " in str(a) for a in res.requires)
