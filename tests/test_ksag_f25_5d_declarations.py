"""K-SAG F25-5 lane D: declarations, slot symmetries and their conflicts.

* F25G4 K4 M-1: the visibility filters hide a declaration PER TYPE
  (``PropertyRegistry.hides(expr, prop_classes)``): a hidden ``Closed`` hides
  nothing from the typing or the product sort.
"""
from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.central.objects import functions, forms
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Neg, Product, Symbol
from jacopy.core.properties import (
    Antisymmetric,
    Closed,
    Graded,
    GradedAntisymmetric,
    NonDegenerate,
    Poisson,
    Symmetric,
)
from jacopy.core.registry import PropertyRegistry, order_properties, type_properties


# ===================================================================== #
# K4 M-1: hides is asked per property type                               #
# ===================================================================== #


def _graded_closed():
    reg = PropertyRegistry()
    w = Symbol("w")
    reg.declare(w, Graded(2))
    reg.declare(w, Closed())
    (f,) = functions("f", registry=reg)
    return reg, w, f


def test_k4_m1_a_hidden_closed_hides_nothing_from_the_typing():
    reg, w, f = _graded_closed()
    with reg.axioms([Graded]):
        assert reg.hides(w, Closed) and not reg.hides(w, type_properties())
        assert kind_of(w, reg).kind == "form"
        res = prove(Product(f, w), Product(w, f), registry=reg)
        assert res.status == "CLOSED"
        assert any("Graded(degree=2) on w" in r.name for r in res.requires)


def test_k4_m1_false_twin_a_hidden_graded_still_hides_the_type():
    reg, w, f = _graded_closed()
    (a,) = forms("a", degree=1)
    with reg.axioms([Closed]):
        assert reg.hides(w, Graded)
        assert kind_of(w, reg).kind == "unknown"
        assert prove(Product(f, w), Product(w, f), registry=reg).status != "CLOSED"
    with reg.axioms([Graded]):
        # the visible Graded(2) commutes w past a 1-form with sign +1: the sign-flipped twin stays open
        assert prove(Product(a, w), Neg(Product(w, a)), registry=reg).status != "CLOSED"
        assert prove(Product(a, w), Product(w, a), registry=reg).status == "CLOSED"


@pytest.mark.parametrize("other", [Closed(), NonDegenerate(), Poisson(), Symmetric(), Antisymmetric(),
                                   GradedAntisymmetric()], ids=lambda p: type(p).__name__)
def test_k4_m1_ratchet_a_hidden_declaration_of_another_type_leaves_kind_and_sort(other):
    reg = PropertyRegistry()
    w = Symbol("w")
    reg.declare(w, Graded(1))
    reg.declare(w, other)
    (f,) = functions("f", registry=reg)
    plain = kind_of(w, reg)
    with reg.axioms(list(order_properties())):
        assert type(other) not in order_properties()
        assert reg.hides(w, type(other))
        assert kind_of(w, reg) == plain
        assert prove(Product(f, w), Product(w, f), registry=reg).status == "CLOSED"


def test_k4_m1_hides_has_no_any_type_form():
    reg = PropertyRegistry(strict_axioms_only=True)
    with pytest.raises(TypeError):
        reg.hides(Symbol("w"))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        reg.hides(Symbol("w"), ())
    with pytest.raises(TypeError):
        reg.hides(Symbol("w"), (int,))


# ===================================================================== #
# KS-7: one conflict matrix of the slot-symmetry declarations             #
# ===================================================================== #

from jacopy.central.objects import tensors, vector_fields  # noqa: E402
from jacopy.central.objects.multivector import bivector  # noqa: E402
from jacopy.core.expr import Integer, Sum  # noqa: E402
from jacopy.core.multi_eval import MultiEval  # noqa: E402
from jacopy.core.properties import SlotSymmetries  # noqa: E402
from jacopy.errors import ConflictingDeclarationError, ConflictingSlotDeclarationError, MultiEvalSlotError  # noqa: E402

X, Y = vector_fields("X Y")
SLOT_SYM = SlotSymmetries(2, (((1, 0), 1),))
SLOT_ALT = SlotSymmetries(2, (((1, 0), -1),))


def _s02(*decls):
    reg = PropertyRegistry()
    (S,) = tensors("S", upper=0, lower=2)
    for d in decls:
        reg.declare(S, d)
    return reg, S


def _verdicts(reg, head, a, b):
    goals = {"sym": MultiEval(head, b, a), "anti": Neg(MultiEval(head, b, a)), "zero": Integer(0)}
    return {n: prove(MultiEval(head, a, b), rhs, registry=reg) for n, rhs in goals.items()}


def _named(results):
    return all(r.status != "CLOSED" and "the declarations contradict each other" in (r.reason or "")
               for r in results.values())


def test_conflict_errors_are_one_family():
    assert issubclass(ConflictingSlotDeclarationError, ConflictingDeclarationError)
    assert issubclass(ConflictingSlotDeclarationError, MultiEvalSlotError)


def test_symmetric_and_graded_antisymmetric_on_degree_zero_arguments_contradict():
    # MERGE-F25-5 §10 (b): B(a, b) = -(-1)^{|a||b|} B(b, a) with |X| = |Y| = 0 is B(X, Y) = -B(Y, X)
    reg, S = _s02(Symmetric(), GradedAntisymmetric())
    with pytest.raises(ConflictingSlotDeclarationError, match=r"GradedAntisymmetric \(\|a\|\|b\| even"):
        MultiEval(S, X, Y).slot_symmetry(reg)
    assert _named(_verdicts(reg, S, X, Y))


def test_graded_antisymmetric_on_odd_arguments_agrees_with_symmetric():
    # |x| = |y| = 1: -(-1)^1 = +1, the graded antisymmetry IS the symmetry; no contradiction, and the
    # degree reading is a recorded registry read
    reg = PropertyRegistry()
    g, x, y = Symbol("g"), Symbol("x"), Symbol("y")
    for s in (x, y):
        reg.declare(s, Graded(1))
    reg.declare(g, Symmetric())
    reg.declare(g, GradedAntisymmetric())
    view = MultiEval(g, x, y).slot_symmetry(reg)
    assert view is not None and view.symmetry.kind == "symmetric"


def test_graded_antisymmetric_beside_another_declaration_needs_the_parity():
    reg = PropertyRegistry()
    g, x, y = Symbol("g"), Symbol("x"), Symbol("y")
    reg.declare(y, Graded(1))
    reg.declare(g, Symmetric())
    reg.declare(g, GradedAntisymmetric())
    with pytest.raises(ConflictingSlotDeclarationError, match="parity of"):
        MultiEval(g, x, y).slot_symmetry(reg)


def test_graded_antisymmetric_on_a_bivector_of_one_forms_contradicts_its_alternation():
    (a, b) = forms("a b", degree=1)
    P = bivector("P")
    reg = PropertyRegistry()
    reg.declare(P, GradedAntisymmetric())
    assert _named(_verdicts(reg, P, a, b))


@pytest.mark.parametrize("decls", [(Symmetric(), SLOT_ALT), (Antisymmetric(), SLOT_SYM)],
                         ids=["Sym+Slot(alt)", "Anti+Slot(sym)"])
def test_a_binary_declaration_against_a_slot_group_is_diagnosed(decls):
    reg, S = _s02(*decls)
    assert _named(_verdicts(reg, S, X, Y))


def test_a_form_with_a_symmetric_slot_group_is_diagnosed():
    (w,) = forms("w", degree=2)
    reg = PropertyRegistry()
    reg.declare(w, SLOT_SYM)
    assert _named(_verdicts(reg, w, X, Y))


def test_agreeing_declarations_are_no_contradiction():
    reg, S = _s02(Symmetric(), SLOT_SYM)
    r = _verdicts(reg, S, X, Y)
    assert r["sym"].status == "CLOSED" and r["anti"].status != "CLOSED" and r["zero"].status != "CLOSED"
    (w,) = forms("w", degree=2)
    reg = PropertyRegistry()
    reg.declare(w, GradedAntisymmetric())
    r = _verdicts(reg, w, X, Y)
    assert r["anti"].status == "CLOSED" and r["sym"].status != "CLOSED" and r["zero"].status != "CLOSED"


def test_one_declaration_saying_the_map_is_zero_is_the_callers_statement():
    # a single source generating (id, -1) is no contradiction between declarations: Q = -Q says Q = 0
    reg, S = _s02(SlotSymmetries(2, (((0, 1), -1),)))
    assert MultiEval(S, X, Y).slot_symmetry(reg) is not None
    assert prove(MultiEval(S, X, Y), Integer(0), registry=reg).status == "CLOSED"


def test_wrong_fix_without_the_degree_parity_reading_symmetry_closes(monkeypatch):
    import sys

    me = sys.modules["jacopy.core.multi_eval"]
    monkeypatch.setattr(me, "_degree_product_parity", lambda args, registry: 1)
    reg, S = _s02(Symmetric(), GradedAntisymmetric())
    assert prove(MultiEval(S, X, Y), MultiEval(S, Y, X), registry=reg).status == "CLOSED"


def test_metric_and_antisymmetric_are_no_contradiction_and_close_nothing_false():
    # lead decision (F25-5): together they constrain (rho(v) g(u, u) = 0), they do not contradict
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.objects import Bundle

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("metric", "antisymmetric"))
    u, v = E.sections("u v")
    eng = algebroid_engine(E, registry=reg)
    swap = Sum(E.bracket(u, v), E.bracket(v, u))
    assert prove(swap, Integer(0), engine=eng, registry=reg).status == "CLOSED"
    for false in ((E.bracket(u, v), E.bracket(v, u)), (swap, E.bracket(u, v)), (E.metric(u, v), Integer(0))):
        assert prove(*false, engine=eng, registry=reg).status != "CLOSED", false


# ===================================================================== #
# Z-7: a compound node's own Graded declaration against its typing        #
# ===================================================================== #


def _scalars_ck():
    from jacopy.core.properties import Scalar

    reg = PropertyRegistry()
    c, k = Symbol("c"), Symbol("k")
    reg.declare(c, Scalar())
    reg.declare(k, Scalar())
    return reg, Product(c, k)


def _odd_then_scalar_ck():
    """``c·k`` declared ``Graded(1)`` while ``c`` is odd (agreeing with the typing then), then ``c`` made a
    constant: the node's own declaration now contradicts its operands' typing. Declared against the
    typing directly, it is refused when made (K-SAG lane E, E-FIX-3); the declaration order still reaches
    the use-time comparison."""
    from jacopy.core.properties import Scalar

    reg, ck = _scalars_ck()
    c = ck.children[0]
    with pytest.raises(ConflictingDeclarationError, match="degree 0"):
        reg.declare(ck, Graded(1))
    reg.retract(c, Scalar)
    reg.declare(c, Graded(1))
    reg.declare(ck, Graded(1))
    reg.retract(c, Graded)
    reg.declare(c, Scalar())
    return reg, ck


def test_z7_a_compound_declared_graded_against_its_typing_is_a_named_contradiction():
    from jacopy.algebra.derivation import Act
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg, ck = _odd_then_scalar_ck()
    with pytest.raises(ConflictingDeclarationError, match=r"declared Graded\(1\) but its operands type it a function"):
        kind_of(ck, reg)
    for lhs, rhs in ((Act(X, ck), Integer(0)), (ck, ck), (Sum(ck, ck), Product(Integer(2), ck))):
        res = prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)
        assert res.status == "RESIDUAL" and "ConflictingDeclarationError" in res.reason, (lhs, res.reason)
    # a form compound's type is its operands' alone: Graded(3) on a + b (a 1-form) is refused when declared
    (a, b) = forms("a b", degree=1)
    reg = PropertyRegistry()
    with pytest.raises(ConflictingDeclarationError, match="degree 1"):
        reg.declare(Sum(a, b), Graded(3))
    assert reg.get(Sum(a, b), Graded) is None


def test_z7_twin_an_agreeing_compound_declaration_is_no_contradiction():
    reg, ck = _scalars_ck()
    reg.declare(ck, Graded(0))
    assert kind_of(ck, reg).kind == "function"
    (a, b) = forms("a b", degree=1)
    reg = PropertyRegistry()
    ab = Product(a, b)
    reg.declare(ab, Graded(2))
    assert prove(Sum(ab, ab), Product(Integer(2), ab), registry=reg).status == "CLOSED"
    # the false twin stays open
    assert prove(Sum(ab, ab), ab, registry=reg).status != "CLOSED"


def test_z7_a_symbolic_degree_gap_is_an_equation_not_a_contradiction():
    """A symbolic ``Graded`` on a library compound is refused on every declaration route (K-SAG lane E fix
    2, KE r2 K-3: it was read as the type's degree; E-FIX-3: a predicate makes no order declaration), so
    the compound keeps the type its operands give it. On a LEAF a symbolic gap with a degree its type reads
    is still an equation, not a contradiction (``Graded(p)`` on a 1-form); an odd gap is refused."""
    from jacopy.core.symbolic_degree import Degree
    from jacopy.errors import ConflictingDeclarationError

    (a,) = forms("a", degree=1)
    reg = PropertyRegistry()
    na = Neg(a)
    with pytest.raises(ConflictingDeclarationError, match="symbolic degree"):
        reg.declare(na, Graded(Degree.var("p")))
    with pytest.raises(ConflictingDeclarationError, match="by a predicate"):
        reg.declare_for_predicate(lambda e: e == na, Graded(Degree.var("p")))
    assert kind_of(na, reg).kind == "form"
    reg.declare(a, Graded(Degree.var("p")))                       # p = 1: an equation on the leaf
    with pytest.raises(ConflictingDeclarationError, match="degree 1"):
        PropertyRegistry().declare(a, Graded(2 * Degree.var("p")))  # an even degree on a 1-form


def test_z7_wrong_fix_without_the_comparison_the_contradiction_closes(monkeypatch):
    import sys

    from jacopy.algebra.derivation import Act
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    kind = sys.modules["jacopy.central.objects.kind"]
    monkeypatch.setattr(kind, "_graded_conflict", lambda expr, registry, typed: None)
    reg, ck = _odd_then_scalar_ck()
    assert prove(Act(X, ck), Integer(0), engine=tangent_engine(registry=reg), registry=reg).status == "CLOSED"


# ===================================================================== #
# merge item with lane P: a factor with no degree never commutes          #
# ===================================================================== #


def test_a_factor_without_a_degree_stops_commutation(monkeypatch):
    import sys

    from jacopy.algorithms.sort_product import sort_product

    (a, b) = forms("a b", degree=1)
    reg = PropertyRegistry()
    assert prove(Product(a, b), Neg(Product(b, a)), registry=reg).status == "CLOSED"  # the twin that is right
    derivation = sys.modules["jacopy.algebra.derivation"]
    real = derivation.degree_of
    monkeypatch.setattr(derivation, "degree_of", lambda e, r=None: None if e == b else real(e, r))
    with pytest.raises(ValueError):
        sort_product(Product(b, a), reg)
    reg2, S = _s02(Symmetric(), GradedAntisymmetric())
    with pytest.raises(ConflictingSlotDeclarationError, match="parity of"):
        MultiEval(S, b, Y).slot_symmetry(reg2)


# ===================================================================== #
# K3b K-2: a Graded declaration against an atom's own degree              #
# ===================================================================== #


def test_k3b_k2_graded_against_an_atoms_own_degree_is_refused():
    from jacopy.central.objects import p_vectors, tensors
    from jacopy.core.symbolic_degree import Degree

    (a,) = forms("a", degree=1)
    (P,) = p_vectors("P", degree=2)
    atom_degree = {a: 1, P: 2, X: 1}
    for atom, wrong in ((a, 2), (a, 0), (P, 1), (X, 0)):
        reg = PropertyRegistry()
        with pytest.raises(ConflictingDeclarationError, match=f"its type gives it degree {atom_degree[atom]}"):
            reg.declare(atom, Graded(wrong))
        assert reg.get(atom, Graded) is None  # nothing was recorded
    # redundant declarations of the atom's own degree are accepted
    for atom, right in ((a, 1), (P, 2), (X, 1)):
        reg = PropertyRegistry()
        reg.declare(atom, Graded(right))
        assert reg.get(atom, Graded).degree == right
    # a symbolic own degree against a number is an equation (p = 2), not a contradiction: accepted;
    # an atom the typing does not grade by itself (a (0,2) tensor) is not compared
    (th,) = forms("th", degree=Degree.var("p"))
    (T,) = tensors("T", upper=0, lower=2)
    reg = PropertyRegistry()
    reg.declare(th, Graded(2))
    # K-SAG F26-T T0.0 (Q-T00-1): a tensor leaf is of degree 0, compared like every graded atom
    with pytest.raises(ConflictingDeclarationError, match="its type gives it degree 0"):
        reg.declare(T, Graded(2))
    reg.declare(T, Graded(0))
    # a symbol's Graded is its type: never refused here
    reg.declare(Symbol("s"), Graded(3))
