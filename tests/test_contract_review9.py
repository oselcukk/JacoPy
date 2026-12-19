"""Round 9: a rule is an immutable value; copying containers that hold
structures and their rules — in every shape and order, by copy, deepcopy
and pickle — keeps every proof closing with the same record."""

from __future__ import annotations

import copy
import pickle

import pytest

from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.declarations import AntisymmetryDeclaration
from jacopy.central.objects import Bundle
from jacopy.central.tangent.schouten import SN
from jacopy.core.expr import Integer, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.trust import key_of, rule_consistent, rule_key, rule_owner, same_structure
from jacopy.errors import AmbiguousOwnerError
from jacopy.packages.poisson.core import poisson_engine, poisson_structure
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremBook, TheoremDefinition

_HOW = {
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda o: pickle.loads(pickle.dumps(o)),
}


def _record(res):
    return sorted((a.kind, a.name) for a in res.requires), [s.licence_label for s in res.chain.steps]


def _algebroid_world():
    A = algebroid("A", Bundle("A"), declare=("lie",))
    u, v = A.sections("u v")
    rules = A.engine_rules(phase="declared")
    goal = (Sum(A.bracket(v, u), A.bracket(u, v)), Integer(0))
    return A, rules, goal


def _poisson_world():
    P = poisson_structure("π", declare=("poisson",))
    rules = P.engine_rules(phase="declared")
    goal = (SN(P.pi, P.pi), Integer(0))
    return P, rules, goal


def _shapes(S, rules):
    eng = ExpansionEngine(list(rules))
    return {
        "list structure first": ([S, list(rules)], lambda c: (c[0], c[1])),
        "list rules first": ([list(rules), S], lambda c: (c[1], c[0])),
        "tuple structure first": ((S, tuple(rules)), lambda c: (c[0], c[1])),
        "tuple rules first": ((tuple(rules), S), lambda c: (c[1], c[0])),
        "dict structure first": ({"structure": S, "rules": list(rules)}, lambda c: (c["structure"], c["rules"])),
        "dict engine": ({"structure": S, "engine": eng}, lambda c: (c["structure"], c["engine"].definitions)),
        "engine then structure": ((eng, S), lambda c: (c[1], c[0].definitions)),
    }


@pytest.mark.parametrize("world", [_algebroid_world, _poisson_world], ids=["algebroid", "poisson"])
@pytest.mark.parametrize("how", sorted(_HOW))
def test_containers_of_structures_and_rules_keep_every_proof(world, how):
    S, rules, (lhs, rhs) = world()
    reg = PropertyRegistry()
    base = _record(prove(lhs, rhs, engine=ExpansionEngine(list(rules)), registry=reg))
    for name, (container, unpack) in _shapes(S, rules).items():
        S2, rules2 = unpack(_HOW[how](container))
        assert same_structure(S, S2) or S2 is S, name
        if how == "deepcopy":
            assert S2 is not S, name  # the structure IS copied, whatever the order (round 9 K-79)
        for r, r2 in zip(rules, rules2):
            assert rule_key(r2) == rule_key(r) and rule_consistent(r2), name  # never another structure's key
        res = prove(lhs, rhs, engine=ExpansionEngine(list(rules2)), registry=reg)
        assert res.closed and _record(res) == base, (name, how)


@pytest.mark.parametrize("how", sorted(_HOW))
def test_theorems_and_books_survive_copies(how):
    A, rules, (lhs, rhs) = _algebroid_world()
    res = prove(lhs, rhs, engine=ExpansionEngine(list(rules)))
    th = Theorem("anti", "[v,u] + [u,v] = 0", lhs, rhs, res.chain).with_structural_requires()
    book = TheoremBook()
    book.add(th)
    th2, book2, A2 = _HOW[how]((th, book, A))
    declared = {a.name for a in th.requires if a.kind == "declared"}
    declared2 = {a.name for a in th2.requires if a.kind == "declared"}
    if how == "copy":
        assert th2 is th  # a theorem record is shared by a shallow copy
    else:
        # deep copies / pickles of a record re-derive it from steps that no
        # producer minted: never stronger than the original (round 4)
        assert declared2 <= declared and (th2.legacy or not th.legacy)
    eng = ExpansionEngine(list(rules))
    eng.register(TheoremDefinition(th2, allow_legacy=True))
    assert prove(lhs, rhs, engine=eng).closed
    assert book2.get("anti") is not None


def test_a_rule_works_with_an_equal_copy_of_its_structure():
    # a rule bound to A works in an engine for a deep copy A2 of A because
    # same_structure(A, A2); a DIFFERENT structure of the same name is refused
    A, rules, (lhs, rhs) = _algebroid_world()
    A2 = copy.deepcopy(A)
    assert A2 is not A and same_structure(A, A2)
    eng = ExpansionEngine(list(rules) + list(A2.engine_rules(phase="coboundary")))
    assert prove(lhs, rhs, engine=eng).closed
    other = algebroid("A", Bundle("Other"), declare=("lie",))
    with pytest.raises(AmbiguousOwnerError):
        ExpansionEngine(list(rules) + list(other.engine_rules(phase="declared")))


def test_a_deep_copy_never_aliases_a_structure_that_follows_a_rule():
    A, rules, _ = _algebroid_world()
    rules2, A2 = copy.deepcopy((list(rules), A))
    assert A2 is not A and same_structure(A, A2)
    assert all(rule_owner(r) is A for r in rules2)  # the rules are the SAME values


def test_record_keys_name_the_licensing_rule():
    A, rules, (lhs, rhs) = _algebroid_world()
    res = prove(lhs, rhs, engine=ExpansionEngine(list(copy.deepcopy(rules))))
    keys = {key_of(a)[0] for a in res.requires if isinstance(key_of(a), tuple)}
    assert "AntisymmetryDeclaration" in keys
    assert AntisymmetryDeclaration  # imported for the key name above


# --------------------------------------------------------------------- #
# Gate 3 round 9: M-1 (function values are not forms), K-1 (Sum bypass) #
# --------------------------------------------------------------------- #


def test_products_of_function_values_built_from_forms_are_members():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import Form, forms, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.expr import Neg, Power, Product, Symbol
    from jacopy.core.pairing import Pairing
    from jacopy.proof.validity import GeneratedSubalgebra

    a, b = forms("α β", degree=1)
    X, Y = vector_fields("X Y")
    h = Form("h", degree=0)
    aX, iXa, iYb = Pairing(a, X), Act(Interior(X), a), Act(Interior(Y), b)
    iXdh = Act(Interior(X), Act(CARTAN_TM.d, h))
    A = GeneratedSubalgebra([aX, iXa, iYb, iXdh, a, b, h, Symbol("x"), Symbol("y")])
    members = [Power(aX, Integer(2)), Product(iXa, iYb), Power(iXdh, Integer(2)), Product(aX, b),
               Product(Sum(aX, Integer(1)), Sum(aX, Integer(-1))), Product(Symbol("x"), Symbol("y"))]
    wedges = [Product(a, b), Product(a, Power(b, Integer(1))), Power(Power(a, Integer(1)), Integer(2)),
              Product(a, Sum(h, b)), Power(a, Integer(2)), Product(a, Neg(b))]
    assert all(A.contains(t) for t in members)
    assert not any(A.contains(t) for t in wedges)


def test_a_sum_cannot_hide_a_non_section_from_the_anchor():
    from jacopy.central.algebroid.context import AlgebroidBracket
    from jacopy.central.objects import functions, vector_fields
    from jacopy.core.expr import Product
    from jacopy.proof.kernel.extensionality import derivation_signature

    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    X, Y = vector_fields("X Y")
    E = algebroid("E", Bundle("E"))
    u, v = E.sections("u v")
    for good in (Sum(u, v), Sum(Product(h, u), Product(g, E.bracket(u, v)))):
        assert derivation_signature(E.anchor(good), reg) == (0, "functions")
    for bad in (Sum(u, AlgebroidBracket("E", f, g)), Sum(u, AlgebroidBracket("E", X, Y)),
                E.bracket(u, Sum(v, AlgebroidBracket("E", X, Y)))):
        assert derivation_signature(E.anchor(bad), reg) is None, bad


def test_a_probe_never_shares_a_model_value_with_a_user_form():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.central.objects import Form
    from jacopy.oracle import check_equal
    from jacopy.proof.kernel import fresh_generic_function

    pf = fresh_generic_function(avoid=()).atom
    for spelled in ("probe:" + pf.name, pf.name):
        assert check_equal(pf, Form(spelled, degree=0)).verdict != "AGREE", spelled
