"""A calculus carries the identity of its structure (K-SAG phase 2.5, lane I).

The ``d`` / ``L_X`` of a bracket calculus are identified by the calculus'
IDENTITY FIELDS (name, bundle and the identity of the structure it is the
calculus of: an algebroid's carrier, a Poisson bivector), never by the
calculus name alone. Two same-named algebroids with another anchor or bundle
have different ``d``'s and ``L``'s; a structure's calculus rules are owned by
that structure.

Each soundness case below closed falsely on ``1cf68e8`` (input F25-S-ID:
S-1..S-3, M-1, K-1..K-3); next to it the correct twin of the same family
stays CLOSED, and each fix has a wrong-fix check (the fix undone, the case
is seen again).
"""

from __future__ import annotations

import pickle

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.algebroid.calculus import algebroid_calculus, d_E, lie_E, prove_d_on_functions
from jacopy.central.calculus import BracketCalculus, ExteriorDerivative, IntrinsicDDefinition
from jacopy.central.calculus import bracket_calculus as BC
from jacopy.central.objects import Bundle, functions
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.order import structural_key
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import AmbiguousOwnerError
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition


def _setup():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    BE = Bundle("E")
    A = algebroid("E", BE)
    B = algebroid("E", BE, anchor_name="σ")
    (u,) = A.sections("u")
    return reg, f, A, B, u


def _same(a, b):
    return a == b and hash(a) == hash(b) and structural_key(a) == structural_key(b)


def _distinct(a, b):
    return a != b and structural_key(a) != structural_key(b)


# --------------------------------------------------------------------- #
# S-1: the d / L of two same-named algebroids are different operators     #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("variant", ["anchor", "bundle", "dim", "anchor-declared", "copy-vs-other-anchor"])
def test_S1_same_named_structures_have_different_calculus_operators(variant):
    BE = Bundle("E")
    A, B = {
        "anchor": (algebroid("E", BE), algebroid("E", BE, anchor_name="σ")),
        "bundle": (algebroid("E", Bundle("E")), algebroid("E", Bundle("F"))),
        "dim": (algebroid("E", Bundle("E", dim=3)), algebroid("E", Bundle("E"))),
        "anchor-declared": (algebroid("E", BE, declare=("antisymmetric",)), algebroid("E", BE, anchor_name="σ")),
        "copy-vs-other-anchor": (algebroid("E", BE).with_declarations("antisymmetric"),
                                 algebroid("E", BE, anchor_name="σ", declare=("antisymmetric",))),
    }[variant]
    (u,) = A.sections("u")
    assert _distinct(algebroid_calculus(A).d, algebroid_calculus(B).d)
    assert _distinct(lie_E(A, u), lie_E(B, u))
    assert not BC.belongs_to(algebroid_calculus(A).d, algebroid_calculus(B))
    assert not BC.belongs_to(lie_E(A, u), algebroid_calculus(B))


def test_S1_the_false_equalities_no_longer_close():
    reg, f, A, B, u = _setup()
    dA, dB = d_E(A, f), d_E(B, f)
    assert prove(dA, dB, engine=ExpansionEngine([]), registry=reg).status == "RESIDUAL"
    assert prove(dA, dB, engine=algebroid_engine(A, registry=reg), registry=reg).status == "RESIDUAL"
    # <d_σ f, u> = ρ(u) f in A's engine, and its mirror in B's engine
    assert prove(Pairing(dB, u), Act(A.anchor(u), f), engine=algebroid_engine(A, registry=reg),
                 registry=reg).status == "RESIDUAL"
    assert prove(Pairing(dA, u), Act(B.anchor(u), f), engine=algebroid_engine(B, registry=reg),
                 registry=reg).status == "RESIDUAL"
    # L^ρ_u f = σ(u) f and L^ρ_u v = [u, v]_σ in B's engine
    (v,) = A.sections("v")
    assert prove(Act(lie_E(A, u), f), Act(B.anchor(u), f), engine=algebroid_engine(B, registry=reg),
                 registry=reg).status == "RESIDUAL"
    assert prove(Act(lie_E(A, u), v), B.bracket(u, v), engine=algebroid_engine(B, registry=reg),
                 registry=reg).status == "RESIDUAL"
    from jacopy.algorithms.simplify import simplify

    assert simplify(dA - dB, reg) != Integer(0)


def test_S1_correct_twins_stay_closed():
    """The same structure stays the same: a ``with_declarations`` copy and an
    independent algebroid of one carrier have equal operators, and each
    calculus' own definitions close."""
    reg, f, A, B, u = _setup()
    BE = A.bundle
    copy = algebroid("E", BE).with_declarations("antisymmetric")
    indep = algebroid("E", BE, declare=("antisymmetric",))
    assert _same(algebroid_calculus(copy).d, algebroid_calculus(indep).d)
    assert _same(lie_E(copy, u), lie_E(indep, u))
    # one carrier, more declarations (jacobi): same bracket and anchor, same L and d
    more = indep.with_declarations("jacobi")
    assert _same(algebroid_calculus(more).d, algebroid_calculus(indep).d)
    assert prove(d_E(copy, f), d_E(indep, f), engine=ExpansionEngine([]), registry=reg).closed
    for X in (A, B):
        assert prove_d_on_functions(X, u, f, registry=reg).closed
        assert prove(Act(lie_E(X, u), f), Act(X.anchor(u), f), engine=algebroid_engine(X, registry=reg),
                     registry=reg).closed


def test_S1_an_ownerless_d_is_never_a_structure_d():
    reg, f, A, B, u = _setup()
    dA = algebroid_calculus(A).d
    bare = ExteriorDerivative(dA.calculus_name, name=dA.name, skew=dA.skew)
    assert _distinct(bare, dA)


def test_S1_identity_survives_pickle():
    reg, f, A, B, u = _setup()
    for op in (algebroid_calculus(B).d, lie_E(B, u)):
        back = pickle.loads(pickle.dumps(op))
        assert _same(back, op) and back.structure.anchor_name == "σ"
        assert _distinct(back, {ExteriorDerivative: algebroid_calculus(A).d}.get(type(op), lie_E(A, u)))


def test_wrong_fix_S1_a_name_only_identity_is_seen(monkeypatch):
    monkeypatch.setattr(BC, "_calculus_identity", lambda name, calc: (name, None))
    reg, f, A, B, u = _setup()
    assert algebroid_calculus(A).d == algebroid_calculus(B).d  # the conflation the identity forbids


def test_wrong_fix_S1_belongs_to_by_name_is_seen(monkeypatch):
    import jacopy.core.order as order

    monkeypatch.setattr(order, "same_identity", lambda a, b: a[0] == b[0])
    reg, f, A, B, u = _setup()
    assert BC.belongs_to(algebroid_calculus(A).d, algebroid_calculus(B))


# --------------------------------------------------------------------- #
# S-2: a theorem of one structure does not close the other's goal         #
# --------------------------------------------------------------------- #


def _theorem_of_B(reg, f, B, u):
    rB = prove_d_on_functions(B, u, f, registry=reg)
    assert rB.closed
    return Theorem("dB_fn", "<d f,u> = σ(u) f", Pairing(d_E(B, f), u), Act(B.anchor(u), f),
                   rB.chain).with_structural_requires(reg)


def test_S2_a_theorem_of_B_does_not_close_rho_f_equals_sigma_f():
    reg, f, A, B, u = _setup()
    TB = _theorem_of_B(reg, f, B, u)
    eng = algebroid_engine(A, registry=reg)
    eng.register(TheoremDefinition(TB, reverse=True))
    res = prove(Act(A.anchor(u), f), Act(B.anchor(u), f), engine=eng, registry=reg)
    assert res.status == "RESIDUAL"
    # two ownerless theorems, one per structure, in an empty engine
    rA = prove_d_on_functions(A, u, f, registry=reg)
    TA = Theorem("dA_fn", "<d f,u> = ρ(u) f", Pairing(d_E(A, f), u), Act(A.anchor(u), f),
                 rA.chain).with_structural_requires(reg)
    eng2 = ExpansionEngine([TheoremDefinition(TA), TheoremDefinition(TB, reverse=True)])
    assert prove(Act(A.anchor(u), f), Act(B.anchor(u), f), engine=eng2, registry=reg).status == "RESIDUAL"


def test_S2_palais_of_B_does_not_close_palais_of_A():
    from jacopy.central.algebroid.calculus import prove_palais_on_one_forms
    from jacopy.central.objects import forms

    reg, f, A, B, u = _setup()
    (v,) = A.sections("v")
    (al,) = forms("α", degree=1, bundle=A.bundle)

    def rhs(X):
        return Sum(Act(X.anchor(u), Pairing(al, v)), Neg(Act(X.anchor(v), Pairing(al, u))),
                   Neg(Pairing(al, X.bracket(u, v))))

    rB = prove_palais_on_one_forms(B, al, u, v, registry=reg)
    assert rB.closed  # the correct twin
    T = Theorem("palais_B", "Palais", MultiEval(d_E(B, al), u, v, slot_kind="vector"), rhs(B),
                rB.chain).with_structural_requires(reg)
    eng = algebroid_engine(A, registry=reg)
    eng.register(TheoremDefinition(T))
    assert prove(rhs(A), rhs(B), engine=eng, registry=reg).status != "CLOSED"


def test_S2_the_calculus_rules_are_owned_and_their_steps_record_it():
    reg, f, A, B, u = _setup()
    eng = algebroid_engine(B, registry=reg)
    intrinsic = [r for r in eng.definitions if type(r).__name__ in ("IntrinsicDDefinition", "IntrinsicLDefinition")]
    from jacopy.core.trust import owner_of

    assert len(intrinsic) == 2 and all(owner_of(r) is B for r in intrinsic)
    res = prove_d_on_functions(B, u, f, registry=reg)
    owners = {id(owner_of(s)) for s in res.chain if s.rule.startswith("intrinsic d")}
    assert owners == {id(B)}
    # another structure's calculus rule in A's engine is an ambiguous owner
    with pytest.raises(AmbiguousOwnerError):
        algebroid_engine(A, registry=reg).register(IntrinsicDDefinition(algebroid_calculus(B), reg))
    # the rule's citation key names the calculus identity, not its display name
    from jacopy.core.trust import key_of

    kA = key_of(IntrinsicDDefinition(algebroid_calculus(A), reg))
    kB = key_of(IntrinsicDDefinition(algebroid_calculus(B), reg))
    assert kA != kB


def test_wrong_fix_S2_ownerless_calculus_rules_are_seen(monkeypatch):
    monkeypatch.setattr(BC, "_structure_ownership", lambda calc: (None, None))
    reg, f, A, B, u = _setup()
    eng = algebroid_engine(A, registry=reg)
    eng.register(IntrinsicDDefinition(algebroid_calculus(B), reg))  # no longer refused
    from jacopy.core.trust import owner_of

    assert owner_of(IntrinsicDDefinition(algebroid_calculus(B), reg)) is None


# --------------------------------------------------------------------- #
# S-3: THE typing memo never merges two typings                          #
# --------------------------------------------------------------------- #


def test_S3_the_kind_memo_types_each_d_by_its_own_bundle():
    from jacopy.central.objects.kind import kind_cache, kind_of

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    F1, F2 = algebroid("E", Bundle("E")), algebroid("E", Bundle("F"))
    (p,) = F2.sections("p")
    d1, d2 = d_E(F1, f), d_E(F2, f)
    for order in ((d1, d2), (d2, d1)):
        with kind_cache(reg):
            got = {x: kind_of(x, reg).bundle for x in order}
        assert got[d1] == Bundle("E") and got[d2] == Bundle("F")
    for order in ((Pairing(d1, p), Pairing(d2, p)), (Pairing(d2, p), Pairing(d1, p))):
        with kind_cache(reg):
            kinds = [kind_of(x, reg).kind for x in order]
        assert sorted(kinds) == ["function", "mismatch"]
    # the ill-typed goals are INVALID in both term orders
    for lhs in (Sum(Pairing(d1, p), Neg(Pairing(d2, p))), Sum(Pairing(d2, p), Neg(Pairing(d1, p)))):
        assert prove(lhs, Integer(0), engine=ExpansionEngine([]), registry=reg).status == "INVALID"
    assert prove(d1, d2, engine=ExpansionEngine([]), registry=reg).status == "INVALID"
    # correct twin: F2's own definition closes
    assert prove(Pairing(d2, p), Act(F2.anchor(p), f), engine=algebroid_engine(F2, registry=reg),
                 registry=reg).closed


def test_S3_equal_operators_are_typed_alike_over_a_corpus():
    """The memo is keyed by the node: everything THE typing reads off an
    operator's calculus (its bundle, whether it is the TM calculus) is part
    of the operator's identity, so equal operators are typed alike."""
    from jacopy.central.objects.kind import _calculus_bundle, _of_tm_calculus
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.core.trust import same_bundle
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_calculus

    BE = Bundle("E")
    structures = (algebroid("E", BE), algebroid("E", BE, anchor_name="σ"), algebroid("E", Bundle("F")),
                  algebroid("E", BE, declare=("antisymmetric",)), algebroid("E", Bundle("E", dim=2)))
    calcs = [algebroid_calculus(X) for X in structures] + [CARTAN_TM, tilde_calculus(poisson_structure())]
    calcs += [BracketCalculus("U", anchor=lambda x: x, bracket=lie_bracket),
              BracketCalculus("U", anchor=lambda x: x, bracket=lie_bracket, bundle=BE)]
    (u,) = structures[0].sections("u")
    ops = [c.d for c in calcs] + [c.lie(u) for c in calcs]
    for a in ops:
        for b in ops:
            if a == b:
                ba, bb = _calculus_bundle(a), _calculus_bundle(b)
                assert (ba is None) == (bb is None) and (ba is None or same_bundle(ba, bb))
                assert _of_tm_calculus(a) == _of_tm_calculus(b)
                assert all(BC.belongs_to(a, c) == BC.belongs_to(b, c) for c in calcs)


# --------------------------------------------------------------------- #
# M-1, K-3: the oracle                                                    #
# --------------------------------------------------------------------- #


def test_M1_the_oracle_abstains_on_same_named_owners_in_every_order():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.oracle import check_equal

    reg, f, A, B, u = _setup()
    right = (Pairing(d_E(B, f), u), Act(B.anchor(u), f))
    wrong = (Pairing(d_E(A, f), u), Act(B.anchor(u), f))
    for owners in ((A, B), (B, A)):
        assert check_equal(*right, registry=reg, owners=owners).verdict == "UNSUPPORTED"
        assert check_equal(*wrong, registry=reg, owners=owners).verdict == "UNSUPPORTED"
    # one owner, another structure's operator: abstain, never a verdict
    assert check_equal(*right, registry=reg, owners=(A,)).verdict == "UNSUPPORTED"
    assert check_equal(*wrong, registry=reg, owners=(B,)).verdict == "UNSUPPORTED"
    # correct twins: each structure alone is modeled
    assert check_equal(*right, registry=reg, owners=(B,)).verdict == "AGREE"
    assert check_equal(Pairing(d_E(A, f), u), Act(A.anchor(u), f), registry=reg, owners=(A,)).verdict == "AGREE"
    assert check_equal(Pairing(d_E(A, f), u), Act(A.anchor(u) , Sum(f, f)), registry=reg,
                       owners=(A,)).verdict == "DISAGREE"


def test_wrong_fix_M1_first_owner_wins_is_seen(monkeypatch):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import jacopy.oracle.check as CK
    from jacopy.oracle import check_equal

    monkeypatch.setattr(CK, "_same_named_owners", lambda owners: None)
    reg, f, A, B, u = _setup()
    right = (Pairing(d_E(B, f), u), Act(B.anchor(u), f))
    verdicts = {check_equal(*right, registry=reg, owners=o).verdict for o in ((A, B), (B, A))}
    assert verdicts != {"UNSUPPORTED"}


def test_K3_the_oracle_cache_key_tells_same_named_owners_apart():
    from jacopy.oracle.hook import _owners_key

    reg, f, A, B, u = _setup()
    F = algebroid("E", Bundle("F"))
    assert len({_owners_key([A]), _owners_key([B]), _owners_key([F])}) == 3
    assert _owners_key([A]) == _owners_key([algebroid("E", A.bundle)])


# --------------------------------------------------------------------- #
# K-1, K-2: records and diagnostics name the right structure              #
# --------------------------------------------------------------------- #


def test_K1_requires_name_the_structure_whose_d_alternates():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    BE = Bundle("E")
    A2 = algebroid("E", BE, declare=("antisymmetric",))
    B2 = algebroid("E", BE, anchor_name="σ", declare=("antisymmetric",))
    (u,) = A2.sections("u")
    from jacopy.central.objects import forms

    (m,) = forms("m", degree=1, bundle=BE)

    def n(X):
        return MultiEval(d_E(X, m), u, u, slot_kind="vector")

    from jacopy.core.trust import owner_of

    res = prove(n(B2), Integer(0), engine=algebroid_engine(A2, registry=reg), registry=reg)
    assert res.closed
    assert {owner_of(a).anchor_name for a in res.requires if owner_of(a) is not None} == {"σ"}
    for lhs in (Sum(n(A2), n(B2)), Sum(n(B2), n(A2))):
        res = prove(lhs, Integer(0), engine=ExpansionEngine([]), registry=reg)
        assert res.closed
        assert {owner_of(a).anchor_name for a in res.requires if owner_of(a) is not None} == {"ρ", "σ"}


def test_K2_diagnostics_tell_two_same_named_structures_apart():
    reg, f, A, B, u = _setup()
    assert repr(A) != repr(B) and "σ" in repr(B)
    assert repr(A) == "Algebroid('E', bundle=Bundle('E'))"  # the default anchor is not spelled out
    with pytest.raises(AmbiguousOwnerError) as exc:
        eng = algebroid_engine(A, registry=reg)
        for r in B.engine_rules(reg):
            eng.register(r)
    assert "σ" in str(exc.value)
    assert "σ" in repr(algebroid_calculus(B))


# --------------------------------------------------------------------- #
# The tilde calculus: identity, not name                                  #
# --------------------------------------------------------------------- #


def test_the_tilde_degree_reads_the_calculus_identity():
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.tilde import d_tilde, tilde_calculus, tilde_multivector_degree

    reg = PropertyRegistry()
    P = poisson_structure()
    m = PVector("m", degree=2)
    assert tilde_multivector_degree(P, d_tilde(P, m), reg) == 3
    assert tilde_multivector_degree(tilde_calculus(P), d_tilde(P, m), reg) == 3
    with pytest.raises(TypeError):
        tilde_multivector_degree(tilde_calculus(P).name, m, reg)
    # a same-named bivector of another bundle is another structure: its d̃ does not grade here
    from jacopy.packages.poisson.core import PoissonStructure

    Q = PoissonStructure(PVector(P.pi.name, degree=2, bundle=Bundle("N")))
    assert tilde_multivector_degree(P, d_tilde(Q, m), reg) is None
    assert d_tilde(P, m) != d_tilde(Q, m)


# --------------------------------------------------------------------- #
# A calculus WITHOUT structure: identified by what it computes with       #
# (lane I, decision 2026-10-28)                                           #
# --------------------------------------------------------------------- #


def _ident(v):
    return v


def _flip(v):
    return Neg(v)


def _zero_bracket(a, b):
    return Integer(0)


def _user_calculi():
    from jacopy.central.objects.bundle import TM
    from jacopy.central.tangent.lie_bracket import lie_bracket

    C1 = BracketCalculus("U", anchor=_ident, bracket=lie_bracket, bundle=TM)
    C2 = BracketCalculus("U", anchor=_flip, bracket=lie_bracket, bundle=TM)
    C3 = BracketCalculus("U", anchor=_ident, bracket=_zero_bracket, bundle=TM)
    return C1, C2, C3


def test_same_named_user_calculi_with_other_maps_have_different_operators():
    from jacopy.central.objects import vector_fields

    C1, C2, C3 = _user_calculi()
    (X,) = vector_fields("X")
    for other in (C2, C3):
        assert _distinct(C1.d, other.d) and _distinct(C1.lie(X), other.lie(X))
        assert not BC.belongs_to(C1.d, other) and not BC.belongs_to(other.lie(X), C1)
    # identical inputs stay one calculus
    from jacopy.central.objects.bundle import TM
    from jacopy.central.tangent.lie_bracket import lie_bracket

    again = BracketCalculus("U", anchor=_ident, bracket=lie_bracket, bundle=TM)
    assert _same(C1.d, again.d) and _same(C1.lie(X), again.lie(X)) and BC.belongs_to(C1.d, again)
    # two different lambdas are two different maps, even when they read alike
    a = BracketCalculus("V", anchor=lambda v: v, bracket=lie_bracket)
    b = BracketCalculus("V", anchor=lambda v: v, bracket=lie_bracket)
    assert _distinct(a.d, b.d)


def test_a_user_calculus_identity_survives_pickle_with_library_maps():
    from jacopy.central.objects.bundle import TM
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.central.tangent.exterior import identity_anchor

    C = BracketCalculus("W", anchor=identity_anchor, bracket=lie_bracket, bundle=TM)
    assert _same(pickle.loads(pickle.dumps(C.d)), C.d)


def test_user_calculus_false_equalities_do_not_close():
    from jacopy.algorithms.simplify import simplify
    from jacopy.central.objects import vector_fields

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    C1, C2, _ = _user_calculi()
    d1, d2 = Act(C1.d, f), Act(C2.d, f)
    assert prove(d1, d2, engine=ExpansionEngine([]), registry=reg).status == "RESIDUAL"
    assert simplify(d1 - d2, reg) != Integer(0)
    e1 = ExpansionEngine([IntrinsicDDefinition(C1, reg)])
    # <d2 f, X> = −X(f), not X(f): C1's definition does not unroll C2's d
    assert prove(Pairing(d2, X), Act(X, f), engine=e1, registry=reg).status == "RESIDUAL"
    r1 = prove(Pairing(d1, X), Act(X, f), engine=e1, registry=reg)
    assert r1.closed  # the correct twin
    T = Theorem("d1", "<d f,X> = X f", Pairing(d1, X), Act(X, f), r1.chain).with_structural_requires(reg)
    cited = prove(Pairing(d2, X), Act(X, f), engine=ExpansionEngine([TheoremDefinition(T)]), registry=reg)
    assert cited.status == "RESIDUAL"
    assert prove(Pairing(d1, X), Act(X, f), engine=ExpansionEngine([TheoremDefinition(T)]), registry=reg).closed


def test_a_structure_named_calculus_with_foreign_maps_is_not_the_structure_calculus():
    """``structure=`` names whose calculus it is; the maps still decide: a
    calculus claiming A with another anchor is not A's calculus."""
    reg, f, A, B, u = _setup()
    fake = BracketCalculus(algebroid_calculus(A).name, anchor=B.anchor, bracket=A.bracket,
                           d_name=algebroid_calculus(A).d.name, bundle=A.bundle, structure=A)
    assert _distinct(fake.d, algebroid_calculus(A).d)
    own = algebroid_calculus(A)
    assert _same(BracketCalculus(own.name, anchor=A.anchor, bracket=A.bracket, d_name=own.d.name,
                                 bundle=A.bundle, structure=A).d, own.d)


def test_wrong_fix_a_name_and_bundle_identity_is_seen(monkeypatch):
    import jacopy.core.order as order

    monkeypatch.setattr(order, "callable_identity", lambda f: ("any",))
    C1, C2, _ = _user_calculi()
    assert C1.d == C2.d  # the conflation the map identity forbids


# --------------------------------------------------------------------- #
# The oracle realizes atoms and structures by identity                    #
# --------------------------------------------------------------------- #


def _two_bivectors():
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.core import PoissonStructure

    P = poisson_structure()
    Q = PoissonStructure(PVector(P.pi.name, degree=2, bundle=Bundle("N")))
    return P, Q, PVector("m", degree=1)


def test_the_oracle_never_reads_a_tilde_calculus_by_name():
    """Was a false AGREE on ``d73e44d``: the tilde ``d`` of a same-named
    bivector of another bundle was modeled as P's."""
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.oracle import check_equal
    from jacopy.packages.poisson.tilde import d_tilde

    reg = PropertyRegistry()
    P, Q, m = _two_bivectors()
    for owners in ((P,), (P, Q)):
        assert check_equal(d_tilde(P, m), d_tilde(Q, m), registry=reg, owners=owners).verdict == "UNSUPPORTED"
    # a calculus that only borrows the tilde NAME is no tilde calculus
    fake = BracketCalculus(f"tilde-{P.pi.name}", anchor=P.sharp_vf, bracket=lambda a, b: a)
    assert check_equal(d_tilde(P, m), Act(fake.d, m), registry=reg, owners=(P,)).verdict == "UNSUPPORTED"
    # correct twin: P's own d̃ of a sum
    assert check_equal(d_tilde(P, m + m), Sum(d_tilde(P, m), d_tilde(P, m)), registry=reg,
                       owners=(P,)).verdict == "AGREE"


def test_the_oracle_structure_bivectors_are_one_per_name():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.oracle.check import structure_bivector_keys
    from jacopy.oracle.values import Unsupported
    from jacopy.packages.poisson.tilde import d_tilde

    P, Q, m = _two_bivectors()
    assert list(structure_bivector_keys((d_tilde(P, m),), (P,))) == [P.pi.name]
    with pytest.raises(Unsupported):
        structure_bivector_keys((d_tilde(P, m),), (Q,))


def test_wrong_fix_the_tilde_calculus_by_name_is_seen(monkeypatch):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import jacopy.oracle.realize as RZ
    from jacopy.oracle import check_equal
    from jacopy.oracle.check import structure_bivector_keys as keys
    import jacopy.oracle.check as CK
    from jacopy.packages.poisson.tilde import d_tilde

    reg = PropertyRegistry()
    P, Q, m = _two_bivectors()
    # the old reading: the calculus' bivector by its calculus NAME, from the owner
    monkeypatch.setattr(RZ, "structure_bivector_of", lambda e, path: P.pi)
    monkeypatch.setattr(CK, "_calculus_bivector", lambda op: P.pi if RZ.calculus_structure(op.calculus_name) else None)
    assert keys((d_tilde(Q, m),), (P,)) == {P.pi.name: RZ.atom_key(P.pi)}
    assert check_equal(d_tilde(P, m), d_tilde(Q, m), registry=reg, owners=(P,)).verdict == "AGREE"


# --------------------------------------------------------------------- #
# One "library definition" question (K-SAG F25G2 K2 exotic 2)            #
# --------------------------------------------------------------------- #


def test_a_function_planted_under_a_library_module_name_is_no_library_function(monkeypatch):
    """A caller's module placed in ``sys.modules`` under a ``jacopy.`` name
    gives its function no library identity: the module's file must lie in
    the package (the same question as :func:`jacopy.core.trust.is_library_class`)."""
    import sys
    import types

    from jacopy.core.order import callable_identity
    from jacopy.core.trust import is_library_class, is_library_definition
    from jacopy.central.tangent.exterior import identity_anchor

    planted = types.ModuleType("jacopy.planted_by_caller")

    def anchor(X):
        return X

    anchor.__module__ = planted.__name__
    anchor.__qualname__ = "anchor"
    planted.anchor = anchor

    class Cls:
        pass

    Cls.__module__ = planted.__name__
    Cls.__qualname__ = "Cls"
    planted.Cls = Cls
    monkeypatch.setitem(sys.modules, planted.__name__, planted)
    assert not is_library_definition(anchor) and not is_library_class(Cls)
    assert callable_identity(anchor)[0] == "object"
    with pytest.raises(TypeError):
        BC.CalculusHook(anchor, algebroid("E", Bundle("E")))
    # the library's own function keeps its value identity
    assert is_library_definition(identity_anchor)
    assert callable_identity(identity_anchor) == ("function", identity_anchor.__module__, "identity_anchor")
