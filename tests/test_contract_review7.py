"""Round 7: gate 3 (mathematics of the derivation table, validity and
factor cancellation) and the remaining gate 1 / gate 2 contract items."""

from __future__ import annotations

import copy
import gc

import pytest

from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.declarations import AntisymmetryDeclaration, RightLeibnizDeclaration
from jacopy.central.objects import Bundle, Form, forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.multivector import PVector
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Atom, Integer, Power, Product, Symbol
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.trust import rule_consistent, rule_key
from jacopy.core.wedge import Wedge
from jacopy.oracle import check_equal
from jacopy.proof.kernel import generic_pairing_factor_cancel_conditions as cancel
from jacopy.proof.kernel import require_generic_section
from jacopy.proof.kernel.extensionality import (
    POSITIVE_RANK,
    ZERO_SIGNATURE,
    derivation_signature,
    polynomial_in,
)
from jacopy.proof.validity import GeneratedSubalgebra, generators_validity

X, Y = vector_fields("X Y")
d = CARTAN_TM.d
h = Form("h", degree=0)


# --------------------------------------------------------------------- #
# K-1: ρ(u) is a derivation only for a section u                        #
# --------------------------------------------------------------------- #


def test_the_anchor_of_a_non_section_is_not_a_derivation():
    reg = PropertyRegistry()
    E = algebroid("E", Bundle("X"))
    u, v = E.sections("u v")
    (f,) = functions("f", registry=reg)
    assert derivation_signature(E.anchor(u), reg) == (0, "functions")
    assert derivation_signature(E.anchor(u + v), reg) == (0, "functions")
    assert derivation_signature(E.anchor(E.bracket(u, v)), reg) == (0, "functions")
    for bad in (f, X, E.metric(u, u), Symbol("q")):
        assert derivation_signature(E.anchor(bad), reg) is None, bad


# --------------------------------------------------------------------- #
# K-2: genuine derivations, each checked by the model oracle            #
# --------------------------------------------------------------------- #

_c = Symbol("c")


def _registry():
    reg = PropertyRegistry()
    reg.declare(_c, Scalar())
    return reg


_NEW = {
    "i_{hX}": Interior(Product(h, X)),
    "L_{hX}": CARTAN_TM.lie(Product(h, X)),
    "ι_P with P = hX": MultivectorInterior(Product(h, X)),
    "[c·d, ι_X] (c Scalar)": Commutator(Product(_c, d), Interior(X)),
    "h·X": Product(h, X),
}


@pytest.mark.parametrize("name", sorted(_NEW))
def test_newly_certified_derivations_are_derivations_in_the_model(name):
    op, reg = _NEW[name], _registry()
    sig = derivation_signature(op, reg)
    assert sig is not None and sig != ZERO_SIGNATURE, name
    f0, g0 = Form("f", degree=0), Form("g", degree=0)
    assert check_equal(Act(op, f0 * g0), Act(op, f0) * g0 + f0 * Act(op, g0), registry=reg).verdict == "AGREE", name
    degree, domain = sig
    if domain == "forms":
        a, b = forms("α β", degree=1)
        lhs = Act(op, Wedge(a, b))
        rhs = Wedge(Act(op, a), b) + Integer((-1) ** (degree % 2)) * Wedge(a, Act(op, b))
        assert check_equal(lhs, rhs, registry=reg).verdict == "AGREE", name


def test_a_commutator_with_zero_is_zero_like_a_sum():
    assert derivation_signature(Commutator(d, Integer(0))) == ZERO_SIGNATURE
    assert derivation_signature(Commutator(Integer(0), Interior(X))) == ZERO_SIGNATURE


def test_what_stays_uncertified_at_this_layer():
    # justified in F-karar section 25: a function multiple of a FORMS-domain
    # derivation (k·d, f·ι_X) is certified only for an ℝ-constant (declare
    # the coefficient Scalar); a commutator of composites ([[d, ι_X], ι_Y],
    # K-45) and a composition (d∘d) are not derivations by structure here
    k = Form("k", degree=0)
    reg = _registry()
    assert derivation_signature(Product(k, d), reg) is None
    assert derivation_signature(Product(_c, d), reg) == (1, "forms")
    assert derivation_signature(Commutator(Commutator(d, Interior(X)), Interior(Y)), reg) is None


# --------------------------------------------------------------------- #
# K-3: a forms-domain derivation agrees on FORMS                        #
# --------------------------------------------------------------------- #


class _Gens:
    def __init__(self, *g):
        self.generators = g


def test_forms_domain_generators_must_be_forms_or_functions():
    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    (a,) = forms("α", degree=1)
    for gens in ((X,), (u,)):
        v = generators_validity(_Gens(*gens), d, d)
        assert type(v.domain).__name__ == "EmptyDomain", gens
    v = generators_validity(_Gens(a, h), d, d)
    assert type(v.domain).__name__ == "GeneratedSubalgebra"


# --------------------------------------------------------------------- #
# K-4: a product of two positive-degree forms is a wedge in disguise    #
# --------------------------------------------------------------------- #


def test_products_of_forms_are_not_members_like_wedges():
    a, b = forms("α β", degree=1)
    A = GeneratedSubalgebra([a, b, h])
    for t in (Product(a, b), Power(a, Integer(2)), Wedge(a, b)):
        assert not A.contains(t), t
    for t in (Product(h, a), Power(h, Integer(3)), Product(Integer(2), a), a + Product(h, b)):
        assert A.contains(t), t


# --------------------------------------------------------------------- #
# K-6: Act is ℝ-linear only for a library operator head                 #
# --------------------------------------------------------------------- #


class _Squaring(Atom):
    """A caller's 'operator' that need not be linear."""

    __slots__ = ()

    def _key(self):
        return ()

    def _repr_inner(self):
        return "Sq"


def test_a_callers_operator_head_is_not_assumed_linear():
    E = algebroid("E", Bundle("E"))
    (x,) = E.sections("x")
    f = Form("f", degree=0)
    assert polynomial_in(Act(E.anchor(x), f), (x,))
    assert not polynomial_in(Act(_Squaring(), x), (x,))


# --------------------------------------------------------------------- #
# K-8: an atom spelled like the probe inside Z is a name clash           #
# --------------------------------------------------------------------- #


def test_a_same_named_atom_in_the_claim_is_a_name_clash():
    reg = PropertyRegistry()
    f, hf = functions("f h", registry=reg)
    Er = algebroid("Er", Bundle("Er"), declare=(POSITIVE_RANK,))
    xs, ys, zs = Er.sections("x y z")
    theta = (f, hf, zs)
    certs = (require_generic_section(xs, bundle=Er.bundle, avoid=theta),
             require_generic_section(ys, bundle=Er.bundle, avoid=theta))
    m = Er.metric(xs, ys)
    assert cancel(m, Integer(1), owner=Er, certificates=certs, avoid=theta) == ()
    for twin in (Symbol("x"), Form("x", degree=0)):
        reasons = cancel(m, Product(twin, Integer(2)), owner=Er, certificates=certs, avoid=theta)
        assert any("also used" in r for r in reasons), twin


# --------------------------------------------------------------------- #
# X-1: a copy's key never comes through a caller's deepcopy memo        #
# --------------------------------------------------------------------- #


def test_a_deep_copy_key_is_recomputed_not_taken_from_the_memo():
    A = algebroid("A", Bundle("A"))
    r = AntisymmetryDeclaration(A)
    other = rule_key(RightLeibnizDeclaration(A))
    r2 = copy.deepcopy(r, {id(rule_key(r)): other})
    assert rule_key(r2) == rule_key(r) and rule_key(r2)[0] == "AntisymmetryDeclaration"
    assert rule_consistent(r2)


# --------------------------------------------------------------------- #
# Gate 1 round 7 note 3: caller classes are not kept alive              #
# --------------------------------------------------------------------- #


def test_structural_keys_do_not_keep_caller_classes_alive():
    import weakref

    from jacopy.core.order import structural_key

    refs = []
    for _ in range(3):
        class P(PVector):
            pass

        structural_key(P("s", degree=2))
        refs.append(weakref.ref(P))
    del P
    gc.collect()
    assert all(r() is None for r in refs)


# --------------------------------------------------------------------- #
# Round 8, S-1: in operator position a Product is a COMPOSITION         #
# --------------------------------------------------------------------- #


def _order_pool():
    import itertools

    k = Form("k", degree=0)
    bases = [X, d, Interior(X), CARTAN_TM.lie(X)]
    coefficient_sets = [(h,), (_c,), (h, k), (Integer(2), h), (_c, h)]
    out = []
    for base in bases:
        for coeffs in coefficient_sets:
            for perm in itertools.permutations(coeffs + (base,)):
                out.append(Product(*perm))
    # operands of ι, L, ι_P, [·,·]_VF in every order
    for coeffs in ((h,), (h, k)):
        for perm in itertools.permutations(coeffs + (X,)):
            V = Product(*perm)
            out.extend([Interior(V), CARTAN_TM.lie(V), MultivectorInterior(V)])
    return out


def _function_right_of_operator(op, reg):
    """Mathematically NOT a derivation: a non-constant function factor
    after the operator factor (X∘(h·) has the term X(h)·f)."""
    from jacopy.central.calculus.scalars import is_real_constant

    if type(op) is not Product:
        return False
    seen_op = False
    for c in op.children:
        if is_real_constant(c, reg):
            continue
        if isinstance(c, Form) and c.degree == 0:
            if seen_op:
                return True
            continue
        seen_op = True
    return False


@pytest.mark.parametrize("op", _order_pool(), ids=lambda o: repr(o)[:50])
def test_every_factor_order_is_judged_soundly(op):
    reg = _registry()
    sig = derivation_signature(op, reg)
    if _function_right_of_operator(op, reg):
        assert sig is None, op  # X·h = X∘(h·) is not a derivation
    if sig is None or sig == ZERO_SIGNATURE:
        return
    f0, g0 = Form("f", degree=0), Form("g", degree=0)
    assert check_equal(Act(op, f0 * g0), Act(op, f0) * g0 + f0 * Act(op, g0), registry=reg).verdict == "AGREE", op
    degree, domain = sig
    if domain == "forms":
        a, b = forms("α β", degree=1)
        lhs = Act(op, Wedge(a, b))
        rhs = Wedge(Act(op, a), b) + Integer((-1) ** (degree % 2)) * Wedge(a, Act(op, b))
        assert check_equal(lhs, rhs, registry=reg).verdict == "AGREE", op


def test_the_s1_counterexample_is_refused():
    # ℝ², X = ∂x, Y = ∂y, h = x, k = 2y, f = x: (X·h)(f) = (Y·k)(f) = 2x but
    # on f² 3x² ≠ 2x² — agreement on generators must not extend
    from jacopy.proof.validity import EmptyDomain

    k, f = Form("k", degree=0), Form("f", degree=0)
    assert derivation_signature(Product(X, h)) is None
    assert derivation_signature(Product(h, X, k)) is None

    class G:
        generators = (f,)

    assert isinstance(generators_validity(G(), Product(X, h), Product(Y, k)).domain, EmptyDomain)
    assert derivation_signature(Product(h, X)) == (0, "functions")  # the LEFT coefficient stays a field


def test_the_anchor_of_a_function_multiple_of_a_section_in_either_order():
    # ρ's operand is a VALUE (a section), where h·u = u·h: both orders are
    # sections, and ρ of either is a derivation in the model
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (u,) = E.sections("u")
    f0, g0 = Form("f", degree=0), Form("g", degree=0)
    for s in (Product(h, u), Product(u, h)):
        op = E.anchor(s)
        assert derivation_signature(op) == (0, "functions"), s
        assert check_equal(Act(op, f0 * g0), Act(op, f0) * g0 + f0 * Act(op, g0), owners=[E]).verdict == "AGREE", s


def test_bracket_operands_of_an_anchor_are_checked():
    from jacopy.central.algebroid.context import AlgebroidBracket

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    E = algebroid("E", Bundle("E"))
    u, v = E.sections("u v")
    assert derivation_signature(E.anchor(E.bracket(E.bracket(u, v), u)), reg) == (0, "functions")
    for bad in (AlgebroidBracket("E", f, g), AlgebroidBracket("E", X, Y)):
        assert derivation_signature(E.anchor(bad), reg) is None, bad


def test_wedges_in_disguise_are_refused_however_spelled():
    from jacopy.core.expr import Sum
    from jacopy.proof.validity import EmptyDomain

    a, b = forms("α β", degree=1)
    x, y = Symbol("x"), Symbol("y")
    A = GeneratedSubalgebra([a, b, h, x, y])
    for t in (Product(a, Power(b, Integer(1))), Power(Power(a, Integer(1)), Integer(2)), Product(a, Sum(h, b))):
        assert not A.contains(t), t
    assert A.contains(Product(x, y)) and A.contains(Power(x, Integer(3)))  # abstract generators stay polynomial

    class G:
        generators = (Product(a, b),)

    assert isinstance(generators_validity(G(), d, d).domain, EmptyDomain)  # round 8 K-3


def test_a_deep_copy_seal_is_taken_by_value():
    import copy as _copy

    from jacopy.core.trust import rule_owner
    from jacopy.packages.poisson.core import PoissonSNDeclaration, poisson_structure

    P = poisson_structure("π", declare=("poisson",))
    Q = poisson_structure("σ", declare=("poisson",))
    r = [x for x in P.engine_rules(phase="declared") if isinstance(x, PoissonSNDeclaration)][0]
    # X-3: a memo that redirects the identity cannot give the copy another key
    r2 = _copy.deepcopy(r, {id(r.identity): ("PoissonSNDeclaration", "σ")})
    assert rule_key(r2) == rule_key(r)
    assert not rule_consistent(r2)  # its identity no longer gives its sealed key: refused at the gate
    # E-2: a memo that redirects the OWNER leaves the copy visibly inconsistent
    A, B = algebroid("A", Bundle("A")), algebroid("B", Bundle("B"))
    ra = AntisymmetryDeclaration(A)
    rb = _copy.deepcopy(ra, {id(A): B})
    assert rule_owner(rb) is A and rule_key(rb) == rule_key(ra) and not rule_consistent(rb)
    # a plain deep copy shares the owner and is consistent
    rc = _copy.deepcopy(ra)
    assert rule_owner(rc) is A and rule_consistent(rc)
    assert Q  # a second declaring structure exists; the copy still names P's key


def test_a_lying_metaclass_does_not_merge_caller_families():
    from jacopy.core.trust import same_value

    class Liar(type(PVector)):
        def __eq__(cls, other):
            return True

        def __hash__(cls):
            return 1

    made = []
    for _ in range(2):
        class P(PVector, metaclass=Liar):
            pass

        made.append(P("x", degree=2))
    assert same_value(made[0], made[1]) is False
