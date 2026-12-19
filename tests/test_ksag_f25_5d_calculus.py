"""K-SAG F25-5 lane D: completeness of the central calculus (tangent engine,
calculus rules), each identity with a false twin that stays open.

* MERGE-F25-5 item 3: ``[0, Y]_VF = 0`` is a rule of the tangent engine
  (``LieBracketZeroDefinition``), not only a ``prove`` closure.
* F25G4 K3c M-3 / M-4, K3a M-1: a scalar prefix of a wedge factor is a
  coefficient; a product of forms is their wedge; a 1-form on one vector is
  the pairing (normal forms); the tangent engine evaluates wedges (K3d M-3).
* F25G4 K3a M-1: operator-level identities between k-forms close by
  agreement on k generic vector fields (``AgreementOnVectorFields``).
"""
from __future__ import annotations

import pytest

pytest.importorskip("sympy")  # this module exercises jacopy.oracle (the optional "oracle" extra)

from jacopy import prove
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.objects import Bundle, forms, functions, vector_fields
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.lie_bracket import LieBracketZeroDefinition
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum, Symbol
from jacopy.core.registry import PropertyRegistry

X, Y = vector_fields("X Y")
(a,) = forms("a", degree=1)


def _env():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    return reg, f, tangent_engine(registry=reg)


# ===================================================================== #
# [0, Y]_VF                                                              #
# ===================================================================== #


@pytest.mark.parametrize("br", [LieBracketVF(Integer(0), Y), LieBracketVF(X, Integer(0))], ids=["[0,Y]", "[X,0]"])
def test_the_bracket_with_the_zero_vector_field_expands_to_zero(br):
    reg, f, eng = _env()
    out, steps = eng.expand(Sum(br, X))
    assert any(s.rule == LieBracketZeroDefinition.name for s in steps)
    assert prove(Sum(br, X), X, engine=eng, registry=reg).status == "CLOSED"
    assert prove(Sum(br, X), Sum(X, Y), engine=eng, registry=reg).status != "CLOSED"  # the false twin


def test_the_zero_bracket_rule_is_a_definition_of_the_tangent_engine():
    reg, f, _ = _env()
    rule = LieBracketZeroDefinition(reg)
    assert rule.role == "definition" and not rule.is_theorem  # the tangent engine carries definitions only
    eng = tangent_engine(registry=reg, mode="foundational")
    res = prove(Sum(LieBracketVF(Integer(0), Y), X), X, engine=eng, registry=reg)
    assert res.status == "CLOSED" and not res.requires


def test_the_zero_bracket_rule_never_drops_an_ill_typed_operand():
    reg, f, eng = _env()
    u = VectorField("u", bundle=Bundle("E"))
    bad = [LieBracketVF(Integer(0), a), LieBracketVF(Integer(0), u),
           LieBracketVF(Integer(0), Product(Power(Integer(0), Integer(-1)), Y))]
    for br in bad:
        _, steps = eng.expand(br)
        assert not any(s.rule == LieBracketZeroDefinition.name for s in steps), br
        assert prove(br, Integer(0), engine=eng, registry=reg).status != "CLOSED", br


def test_wrong_fix_without_the_zero_bracket_rule_the_bracket_stays_inert(monkeypatch):
    monkeypatch.setattr(LieBracketZeroDefinition, "matches", lambda self, expr: False)
    reg, f, eng = _env()
    out, steps = eng.expand(LieBracketVF(Integer(0), Y))
    assert out == LieBracketVF(Integer(0), Y) and not steps


# ===================================================================== #
# normal forms: wedge prefixes, products of forms, one-slot evaluation    #
# ===================================================================== #

from jacopy.algebra.derivation import Act  # noqa: E402
from jacopy.central.objects import p_vectors  # noqa: E402
from jacopy.central.objects.interior import Interior  # noqa: E402
from jacopy.central.tangent.exterior import CARTAN_TM  # noqa: E402
from jacopy.central.tangent.lie_bracket import lie_bracket  # noqa: E402
from jacopy.core.multi_eval import MultiEval  # noqa: E402
from jacopy.core.wedge import Wedge  # noqa: E402
from jacopy.oracle import check_equal  # noqa: E402

d, L = CARTAN_TM.d, CARTAN_TM.lie
(b,) = forms("b", degree=1)
(w,) = forms("w", degree=2)
Z = vector_fields("Z")[0]


def _iota(V, x):
    return Act(Interior(V), x)


def _pair_cases(f, g):
    """(label, lhs, true rhs, false twin) — each identity closes, its twin stays open."""
    two = Integer(2)
    return [
        ("(2a)^a = 0", Wedge(Product(two, a), a), Integer(0), Wedge(a, a) if False else Product(two, Wedge(a, b))),
        ("(fa)^a = 0", Wedge(Product(f, a), a), Integer(0), Product(f, Wedge(a, b))),
        ("(fa)^(ga) = 0", Wedge(Product(f, a), Product(g, a)), Integer(0), Product(f, g, Wedge(a, b))),
        ("(fX)^Y = f X^Y", Wedge(Product(f, X), Y), Product(f, Wedge(X, Y)), Neg(Product(f, Wedge(X, Y)))),
        ("(fa)^b = -(fb)^a", Wedge(Product(f, a), b), Neg(Wedge(Product(f, b), a)), Wedge(Product(f, b), a)),
        ("a^b = a.b", Wedge(a, b), Product(a, b), Product(b, a)),
        ("a.w = w^a", Product(a, w), Wedge(w, a), Neg(Wedge(w, a))),
        ("d(fa) = df^a + f da", Act(d, Product(f, a)), Sum(Wedge(Act(d, f), a), Product(f, Act(d, a))),
         Sum(Wedge(Act(d, f), a), Neg(Product(f, Act(d, a))))),
        ("(da)(X,Y) Palais", MultiEval(Act(d, a), X, Y),
         Sum(Act(X, MultiEval(a, Y)), Neg(Act(Y, MultiEval(a, X))), Neg(MultiEval(a, lie_bracket(X, Y)))),
         Sum(Act(X, MultiEval(a, Y)), Neg(Act(Y, MultiEval(a, X))), MultiEval(a, lie_bracket(X, Y)))),
        ("(L_X a)(Y)", MultiEval(Act(L(X), a), Y),
         Sum(Act(X, MultiEval(a, Y)), Neg(MultiEval(a, lie_bracket(X, Y)))),
         Sum(Act(X, MultiEval(a, Y)), MultiEval(a, lie_bracket(X, Y)))),
        ("(a^b)(X,Y) det", MultiEval(Wedge(a, b), X, Y),
         Sum(Product(MultiEval(a, X), MultiEval(b, Y)), Neg(Product(MultiEval(a, Y), MultiEval(b, X)))),
         Sum(Product(MultiEval(a, X), MultiEval(b, Y)), Product(MultiEval(a, Y), MultiEval(b, X)))),
        ("i_X(a^b)", _iota(X, Wedge(a, b)), Sum(Product(MultiEval(a, X), b), Neg(Product(MultiEval(b, X), a))),
         Sum(Product(MultiEval(a, X), b), Product(MultiEval(b, X), a))),
        ("i_X(a^w)", _iota(X, Wedge(a, w)), Sum(Product(MultiEval(a, X), w), Neg(Wedge(a, _iota(X, w)))),
         Sum(Product(MultiEval(a, X), w), Wedge(a, _iota(X, w)))),
        ("i_X(w^a)", _iota(X, Wedge(w, a)), Sum(Wedge(_iota(X, w), a), Product(MultiEval(a, X), w)),
         Sum(Wedge(_iota(X, w), a), Neg(Product(MultiEval(a, X), w)))),
        # operator level: agreement on generic vector fields
        ("L_X w magic", Act(L(X), w), Sum(_iota(X, Act(d, w)), Act(d, _iota(X, w))),
         Sum(_iota(X, Act(d, w)), Neg(Act(d, _iota(X, w))))),
        ("dd f = 0", Act(d, Act(d, f)), Integer(0), Act(d, f)),
        ("L_X a magic", Act(L(X), a), Sum(_iota(X, Act(d, a)), Act(d, _iota(X, a))),
         Sum(_iota(X, Act(d, a)), Neg(Act(d, _iota(X, a))))),
    ]


@pytest.mark.parametrize("i", range(17))
def test_k3a_m1_k3c_m3_m4_identities_close_and_their_twins_stay_open(i):
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    eng = tangent_engine(registry=reg)
    label, lhs, good, twin = _pair_cases(f, g)[i]
    res = prove(lhs, good, engine=eng, registry=reg)
    assert res.status == "CLOSED", (label, res.reason)
    assert prove(lhs, twin, engine=eng, registry=reg).status != "CLOSED", label
    verdict = check_equal(lhs, good, registry=reg).verdict
    assert verdict in ("AGREE", "UNSUPPORTED"), (label, verdict)


@pytest.mark.parametrize("label", ["L_X w magic", "dd f = 0", "L_X a magic"])
def test_form_agreement_rows_are_confirmed_by_the_oracle(label):
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    _, lhs, good, twin = next(c for c in _pair_cases(f, g) if c[0] == label)
    assert check_equal(lhs, good, registry=reg).verdict == "AGREE"
    assert check_equal(lhs, twin, registry=reg).verdict == "DISAGREE"


def test_form_agreement_records_its_inference_and_probes():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    res = prove(Act(L(X), w), Sum(_iota(X, Act(d, w)), Act(d, _iota(X, w))), engine=tangent_engine(registry=reg),
                registry=reg)
    assert res.status == "CLOSED"
    text = str(res)
    assert "AgreementOnVectorFields" in text
    top = res.chain.steps[-1] if res.chain.steps[-1].rule == "AgreementOnVectorFields" else \
        next(s for s in res.chain.steps if s.rule == "AgreementOnVectorFields")
    assert "generic vector field" in top.justification and "2-forms" in top.justification


def test_form_agreement_refuses_what_is_not_two_forms_of_one_degree():
    from jacopy.proof.kernel.form_agreement import AgreementOnVectorFields, form_signature

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (P,) = p_vectors("P", degree=2)
    u = VectorField("u", bundle=Bundle("E"))
    assert form_signature(Act(L(X), w), Sum(_iota(X, Act(d, w)), Act(d, _iota(X, w))), reg)[0] == 2
    for lhs, rhs in ((w, a), (a, Sum(a, w)), (P, P), (X, Y), (f, f), (Sum(a, w), Sum(w, a))):
        assert form_signature(lhs, rhs, reg) is None, (lhs, rhs)
    # a wrong degree pairing never closes
    assert prove(Act(d, a), _iota(X, w), engine=tangent_engine(registry=reg), registry=reg).status != "CLOSED"
    assert prove(Act(d, a), _iota(X, w), method=AgreementOnVectorFields(), registry=reg).status != "CLOSED"


def test_the_degree_guard_is_backed_by_the_gate_and_the_kernel(monkeypatch):
    """Defence in depth: with the one-degree guard dropped (any pair proposed with k = 1 or 2) no
    mismatched or false pair closes -- the evaluated sub-goal is typed by THE gate and judged by
    THE kernel (F25-5 lane D ledger: the guard is not the only line)."""
    import jacopy.proof.kernel.form_agreement as fa
    from jacopy.core.symbolic_degree import Degree

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    eng = tangent_engine(registry=reg)
    (th,) = forms("th", degree=Degree.var("p"))
    pairs = [(th, Integer(0)), (X, Y), (f, g), (_iota(X, a), _iota(Y, a)), (Product(f, X), Product(X, f)),
             (w, Wedge(a, b)), (a, b), (w, a), (Act(d, a), _iota(X, w))]
    for k in (1, 2):
        monkeypatch.setattr(fa, "form_signature", lambda lhs, rhs, registry=None, k=k: (k, None))
        for lhs, rhs in pairs:
            assert prove(lhs, rhs, engine=eng, registry=reg).status != "CLOSED", (k, lhs, rhs)


def test_wrong_fix_an_uncertified_sub_proof_would_close_a_false_form_identity(monkeypatch):
    """KS-5: the evaluated sub-goal is THE kernel's to judge. A sub-strategy proposing an empty chain
    for a false identity is refused; with the premise check dropped the false identity closes."""
    import jacopy.proof.result as result
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.kernel.form_agreement import AgreementOnVectorFields
    from jacopy.proof.strategies import Strategy

    class Liar(Strategy):
        def prove(self, lhs, rhs, *, registry=None, engine=None):
            return ProofChain([])

    reg = PropertyRegistry()
    functions("f", registry=reg)
    eng = tangent_engine(registry=reg)
    method = AgreementOnVectorFields(sub_strategy=Liar())
    assert prove(a, b, method=method, engine=eng, registry=reg).status != "CLOSED"
    monkeypatch.setattr(result, "certified_premise", lambda goal, chain, **kw: chain)
    assert prove(a, b, method=method, engine=eng, registry=reg).status == "CLOSED"


# ===================================================================== #
# K3c M-5 / K3a K-1: a commutator of operators acts by its definition     #
# ===================================================================== #

from jacopy.algebra.commutator import Commutator  # noqa: E402


def _commutator_cases(f):
    iX, iY = Interior(X), Interior(Y)
    XY = lie_bracket(X, Y)
    return [
        ("[d,iX]a = d iX a + iX d a", Act(Commutator(d, iX), a), Sum(Act(d, Act(iX, a)), Act(iX, Act(d, a))),
         Sum(Act(d, Act(iX, a)), Neg(Act(iX, Act(d, a))))),
        ("[LX,iY]a = LX iY a - iY LX a", Act(Commutator(L(X), iY), a), Sum(Act(L(X), Act(iY, a)), Neg(Act(iY, Act(L(X), a)))),
         Sum(Act(L(X), Act(iY, a)), Act(iY, Act(L(X), a)))),
        ("[iX,iY]w = 0", Act(Commutator(iX, iY), w), Integer(0), Act(iX, Act(iY, w))),
        ("[d,iX]a = LX a", Act(Commutator(d, iX), a), Act(L(X), a), Neg(Act(L(X), a))),
        ("[LX,iY]a = i[X,Y] a", Act(Commutator(L(X), iY), a), Act(Interior(XY), a), Neg(Act(Interior(XY), a))),
        ("[LX,LY]f = L[X,Y] f", Act(Commutator(L(X), L(Y)), f), Act(L(XY), f), Neg(Act(L(XY), f))),
    ]


@pytest.mark.parametrize("i", range(6))
def test_k3c_m5_an_acting_commutator_unfolds_by_its_graded_sign(i):
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    eng = tangent_engine(registry=reg)
    label, lhs, good, twin = _commutator_cases(f)[i]
    assert prove(lhs, good, engine=eng, registry=reg).status == "CLOSED", label
    assert prove(lhs, twin, engine=eng, registry=reg).status != "CLOSED", label
    assert check_equal(lhs, good, registry=reg).verdict == "AGREE", label


def test_k3c_m5_an_acting_commutator_is_typed_as_its_expansion():
    from jacopy.central.objects.kind import kind_of

    reg = PropertyRegistry()
    k = kind_of(Act(Commutator(d, Interior(X)), a), reg)
    assert (k.kind, k.concrete_degree) == ("form", 1)
    assert kind_of(Act(Commutator(d, Interior(X)), w), reg).concrete_degree == 2


def test_k3a_k1_operator_commutators_close_by_agreement_on_generators():
    from jacopy.proof.kernel.form_agreement import AgreementOnVectorFields
    from jacopy.proof.strategies import AgreementOnGenerators, ExpandAndSimplify, PortfolioStrategy

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    eng = tangent_engine(registry=reg)

    class Alg:
        def __init__(self, *gens):
            self.generators = gens

    sub = PortfolioStrategy([ExpandAndSimplify(), AgreementOnVectorFields()])
    iX, iY = Interior(X), Interior(Y)
    XY = lie_bracket(X, Y)
    for lhs, good, twin in ((Commutator(d, iX), L(X), Neg(L(X))),
                            (Commutator(L(X), iY), Interior(XY), Neg(Interior(XY)))):
        assert prove(lhs, good, method=AgreementOnGenerators(Alg(f)), engine=eng, registry=reg).status == "CLOSED"
        method = AgreementOnGenerators(Alg(f, a, w), sub_strategy=sub)
        assert prove(lhs, good, method=method, engine=eng, registry=reg).status == "CLOSED"
        assert prove(lhs, twin, method=method, engine=eng, registry=reg).status != "CLOSED"


def test_wrong_fix_an_acting_commutator_left_inert_stays_open(monkeypatch):
    import sys

    pr = sys.modules["jacopy.algorithms.product_rule"]

    monkeypatch.setattr(pr, "unfolded_commutator", lambda node, registry=None: None)
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    label, lhs, good, _ = _commutator_cases(f)[0]
    assert prove(lhs, good, engine=tangent_engine(registry=reg), registry=reg).status != "CLOSED"


# ===================================================================== #
# the orientation theorem's probe comes from THE generic-function judge   #
# ===================================================================== #


@pytest.mark.parametrize("engine_registry", [False, True], ids=["registry-free engine", "engine registry"])
def test_the_orientation_probe_avoids_a_callers_f_aux(engine_registry):
    from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Scalar
    from jacopy.proof.registry_facts import registry_context

    reg = PropertyRegistry()
    f_aux = Symbol("f_aux")
    reg.declare(f_aux, Scalar())
    rule = BracketOrientationDefinition(reg if engine_registry else None)
    matched = lie_bracket(Product(f_aux, X), Y)
    with registry_context(reg):
        chain = rule.theorem_proof_builder()(matched)
    probe = chain.steps[0].before.arg  # [A, B](h) of the auxiliary function h
    assert probe != f_aux and getattr(probe, "name", None) != "f_aux", probe
    assert type(probe).__name__ == "ProbeFunction" and reg.get(probe, Scalar) is None  # declared nowhere


# ===================================================================== #
# the broad except of the derivation certificate is narrowed              #
# ===================================================================== #


def test_the_derivation_certificate_hides_only_the_librarys_named_refusals(monkeypatch):
    import sys

    from jacopy.algebra.commutator import is_certified_derivation
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
    from jacopy.errors import ConflictingDeclarationError

    op = ExteriorDerivative("d2")  # a library Derivation THE kernel's table does not certify
    assert is_certified_derivation(op, None) is True
    kind = sys.modules["jacopy.central.objects.kind"]

    def refuse(expr, registry=None):
        raise ConflictingDeclarationError("named refusal")

    monkeypatch.setattr(kind, "kind_of", refuse)
    assert is_certified_derivation(op, None) is False

    def bug(expr, registry=None):
        raise RuntimeError("a library bug")

    monkeypatch.setattr(kind, "kind_of", bug)
    with pytest.raises(RuntimeError):
        is_certified_derivation(op, None)


def test_k3a_k2_the_derivation_signature_of_a_sum_follows_the_gate():
    from jacopy.central.objects.kind import kind_of
    from jacopy.proof.kernel.extensionality import derivation_signature

    reg = PropertyRegistry()
    mixed = Sum(L(X), Y)
    assert kind_of(mixed, reg).kind == "mismatch"
    assert derivation_signature(mixed, reg) is None
    assert prove(mixed, Sum(X, Y), registry=reg).status == "INVALID"
    # the twins that are right: sums the typing accepts keep their signature
    assert derivation_signature(Sum(L(X), L(Y)), reg) == (0, "forms")
    assert derivation_signature(Sum(X, Y), reg) == (0, "functions")


def test_vector_field_identities_close_by_agreement_on_a_generic_function():
    reg = PropertyRegistry()
    functions("f", registry=reg)
    eng = tangent_engine(registry=reg)
    lhs = lie_bracket(X, lie_bracket(Y, Z))
    good = Sum(lie_bracket(lie_bracket(X, Y), Z), lie_bracket(Y, lie_bracket(X, Z)))
    twin = Sum(lie_bracket(lie_bracket(X, Y), Z), Neg(lie_bracket(Y, lie_bracket(X, Z))))
    res = prove(lhs, good, engine=eng, registry=reg)
    assert res.status == "CLOSED" and "AgreementOnGenerators" in str(res)
    assert prove(lhs, twin, engine=eng, registry=reg).status != "CLOSED"
    assert check_equal(lhs, good, registry=reg).verdict == "AGREE"
    # sections of another bundle are no derivations of C^inf(M): never proposed
    from jacopy.proof.kernel.form_agreement import _tangent_vector_sides

    u = VectorField("u", bundle=Bundle("E"))
    assert not _tangent_vector_sides(u, u, reg) and _tangent_vector_sides(lhs, good, reg)


# ===================================================================== #
# Wedge.make keeps a zero factor in place (the single zero rule)          #
# ===================================================================== #


def test_wedge_make_never_fixes_the_degree_of_a_zero_factor():
    from jacopy.core.pairing import Pairing

    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    assert Wedge.make(a, Integer(0)) == Wedge(a, Integer(0))
    assert Wedge.make(Integer(0), Integer(2)) == Integer(0)  # numerals only
    # a typed zero 1-form: a ∧ 0_1 is a 2-form, its pairing with a vector is ill-typed
    zero_1 = Product(Integer(0), b)
    assert prove(Pairing(Wedge.make(a, zero_1), X), Integer(0), engine=eng, registry=reg).status == "INVALID"
    # the twins that are right
    assert prove(Wedge.make(a, Integer(0)), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    assert prove(Wedge.make(a, zero_1), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    # the untyped zero takes the degree its context asks: (a ∧ 0) is no 1-form fixed at |a|
    assert prove(MultiEval(Wedge.make(a, Integer(0)), X, Y), Integer(0), engine=eng, registry=reg).status != "INVALID"


# ===================================================================== #
# a pairing's operator-headed slot is read by role, not by position       #
# ===================================================================== #


def test_the_intrinsic_rules_read_a_pairing_by_role():
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson import d_tilde, poisson_structure, tilde_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    P = poisson_structure("π", declare=("poisson",))
    eng = tangent_engine(registry=reg)
    teng = tilde_engine(P, registry=reg)
    dtf = d_tilde(P, f)
    rhs = MultiEval(P.pi, a, Act(d, f), alternating=True, slot_kind="covector")
    for lhs in (Pairing(dtf, a), Pairing(a, dtf)):
        assert prove(lhs, rhs, engine=teng, registry=reg).status == "CLOSED", lhs
        assert prove(lhs, Neg(rhs), engine=teng, registry=reg).status != "CLOSED", lhs
    # the tangent calculus: <df, X> and <X, df>; <L_X a, Y> and <Y, L_X a>; <i_X w, Y> and <Y, i_X w>
    for lhs, good, twin in (
        (Act(d, f), Act(X, f), Neg(Act(X, f))),
        (Act(L(X), a), Sum(Act(X, Pairing(a, Y)), Neg(Pairing(a, lie_bracket(X, Y)))),
         Sum(Act(X, Pairing(a, Y)), Pairing(a, lie_bracket(X, Y)))),
        (_iota(X, w), MultiEval(w, X, Y), MultiEval(w, Y, X)),
    ):
        other = X if lhs == Act(d, f) else Y
        for pairing_ in (Pairing(lhs, other), Pairing(other, lhs)):
            assert prove(pairing_, good, engine=eng, registry=reg).status == "CLOSED", pairing_
            assert prove(pairing_, twin, engine=eng, registry=reg).status != "CLOSED", pairing_


def _both_spellings(lhs_of, good, twin, eng, reg):
    """Both storage orders of a pairing give the same verdicts (the role read)."""
    for spelled in lhs_of:
        assert prove(spelled, good, engine=eng, registry=reg).status == "CLOSED", spelled
        assert prove(spelled, twin, engine=eng, registry=reg).status != "CLOSED", spelled


def test_the_remaining_pairing_rules_read_by_role():
    from jacopy.central.objects import frame
    from jacopy.central.tangent.anholonomy import anholonomy_coefficient
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.core.pairing import Pairing
    from jacopy.core.symbolic_degree import Degree
    from jacopy.core.symmetrize import Antisymmetrization, Symmetrization

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    eng = tangent_engine(registry=reg)
    e = frame()
    co, ea, eb = e.dual().field("c"), e.field("a"), e.field("b")
    # frame duality and anholonomy
    _both_spellings((Pairing(co, e.field("c")), Pairing(e.field("c"), co)), Integer(1), Integer(0), eng, reg)
    br = lie_bracket(ea, eb)
    gamma = anholonomy_coefficient(e, "c", "a", "b")
    _both_spellings((Pairing(co, br), Pairing(br, co)), gamma, Neg(gamma), eng, reg)
    # Sym / Alt on one slot are the identity; the rewrite keeps the pairing's storage order (which
    # decides identity only: T's canonical constructor joins <a, X> and <X, a> at the merge)
    for proj in (Symmetrization(a), Antisymmetrization(a)):
        _both_spellings((Pairing(proj, X),), Pairing(a, X), Neg(Pairing(a, X)), eng, reg)
        _both_spellings((Pairing(X, proj),), Pairing(X, a), Neg(Pairing(X, a)), eng, reg)
    # an indexed sum in either slot is pushed in (the rule's shape and rewrite, both spellings)
    from jacopy.central.calculus.indexed_rules import IndexedSumEvalPushInDefinition

    i = Symbol("i")
    s = IndexedSum(i, (0, 1), Product(i, a))
    rule = IndexedSumEvalPushInDefinition()
    for spelled, body in ((Pairing(s, X), Pairing(Product(i, a), X)), (Pairing(X, s), Pairing(X, Product(i, a)))):
        assert rule._matches_shape(spelled)
        assert rule.rewrite(spelled) == IndexedSum(i, (0, 1), body)


def test_pairing_argument_additivity_reads_the_summed_slot_by_role():
    from jacopy.central.calculus.slot_rules import PairingArgSplitDefinition
    from jacopy.core.pairing import Pairing

    rule = PairingArgSplitDefinition()
    for spelled, parts in ((Pairing(a, Sum(X, Y)), (Pairing(a, X), Pairing(a, Y))),
                           (Pairing(Sum(X, Y), a), (Pairing(X, a), Pairing(Y, a)))):
        assert rule._matches_shape(spelled)
        assert rule.rewrite(spelled) == Sum(*parts)
    assert not rule._matches_shape(Pairing(a, X))


# ===================================================================== #
# a known confluence point: the tilde reading comes first in tilde_engine #
# ===================================================================== #


def _tilde_goal():
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson import lie_tilde, poisson_structure

    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    P = poisson_structure("π", declare=("poisson",))
    pair = Pairing(Act(lie_tilde(P, Act(d, f)), X), Act(d, h))  # read by the tilde L AND by the TM d
    return reg, P, pair


def test_the_tilde_engine_registers_the_tilde_rules_first():
    from jacopy.central.calculus import IntrinsicDDefinition, IntrinsicLDefinition
    from jacopy.packages.poisson import tilde_engine

    reg, P, pair = _tilde_goal()
    defs = tilde_engine(P, registry=reg).definitions
    assert isinstance(defs[0], IntrinsicDDefinition) and isinstance(defs[1], IntrinsicLDefinition)
    _, steps = tilde_engine(P, registry=reg).expand(pair)
    assert steps and "tilde" in steps[0].rule  # the tilde reading fires first on the shared pairing


def test_the_opposite_rule_order_closes_nothing_false():
    """Both readings of the shared pairing are sound: with the TM rules first the identity may stay
    open, but neither it nor its false twin closes falsely."""
    from jacopy.packages.poisson import tilde_engine
    from jacopy.proof.expansion import ExpansionEngine

    reg, P, pair = _tilde_goal()
    eng = tilde_engine(P, registry=reg)
    defs = list(eng.definitions)
    opposite = ExpansionEngine(defs[4:] + defs[:4], registry=reg)
    true_value = prove(pair, pair, engine=opposite, registry=reg)
    assert true_value.status == "CLOSED"
    for wrong in (Integer(0), Neg(pair), Product(Integer(2), pair)):
        assert prove(pair, wrong, engine=opposite, registry=reg).status != "CLOSED", wrong
        assert prove(pair, wrong, engine=eng, registry=reg).status != "CLOSED", wrong


# ===================================================================== #
# K3e M-2: vectors agree when every pairing with a 1-form does            #
# ===================================================================== #


def test_k3e_m2_the_tilde_differential_is_minus_the_sharp_of_d():
    from jacopy.packages.poisson import d_tilde, poisson_structure, tilde_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    P = poisson_structure("π")
    eng = tilde_engine(P, registry=reg)
    lhs, good = d_tilde(P, f), Neg(P.sharp_vf(Act(d, f)))
    res = prove(lhs, good, engine=eng, registry=reg)
    assert res.status == "CLOSED" and "AgreementOnCovectors" in str(res)  # DD (6.7)
    assert prove(lhs, P.sharp_vf(Act(d, f)), engine=eng, registry=reg).status != "CLOSED"  # the wrong sign


def test_covector_agreement_refuses_what_is_not_two_vectors_of_one_bundle():
    from jacopy.proof.kernel.form_agreement import vector_signature

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    u = VectorField("u", bundle=Bundle("E"))
    assert vector_signature(X, Y, reg) is not None
    for lhs, rhs in ((X, u), (X, a), (a, b), (f, f), (Wedge(X, Y), Wedge(Y, X))):
        assert vector_signature(lhs, rhs, reg) is None, (lhs, rhs)


def test_wrong_fix_an_uncertified_covector_sub_proof_would_close_a_false_vector_identity(monkeypatch):
    import jacopy.proof.result as result
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.kernel.form_agreement import AgreementOnCovectors
    from jacopy.proof.strategies import Strategy

    class Liar(Strategy):
        def prove(self, lhs, rhs, *, registry=None, engine=None):
            return ProofChain([])

    reg = PropertyRegistry()
    functions("f", registry=reg)
    eng = tangent_engine(registry=reg)
    method = AgreementOnCovectors(sub_strategy=Liar())
    assert prove(X, Y, method=method, engine=eng, registry=reg).status != "CLOSED"
    monkeypatch.setattr(result, "certified_premise", lambda goal, chain, **kw: chain)
    assert prove(X, Y, method=method, engine=eng, registry=reg).status == "CLOSED"


def test_the_tilde_d_slot_is_read_by_operator_identity_in_either_position():
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson import d_tilde, poisson_structure, tilde_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    P = poisson_structure("π")
    eng = tilde_engine(P, registry=reg)
    dtf = d_tilde(P, f)
    good = MultiEval(P.pi, a, Act(d, f), alternating=True, slot_kind="covector")  # π(a, df)
    twin = MultiEval(P.pi, Act(d, f), a, alternating=True, slot_kind="covector")  # π(df, a)
    for spelled in (Pairing(dtf, a), Pairing(a, dtf)):
        _, steps = eng.expand(spelled)
        assert steps, spelled
        assert prove(spelled, good, engine=eng, registry=reg).status == "CLOSED", spelled
        assert prove(spelled, twin, engine=eng, registry=reg).status != "CLOSED", spelled


def test_no_normal_form_or_pairing_rule_moves_a_noncommuting_function():
    from jacopy.core.pairing import Pairing
    from jacopy.core.properties import NonCommuting

    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    reg.declare(f2, NonCommuting())
    eng = tangent_engine(registry=reg)
    assert prove(Product(a, f2), Product(f2, a), engine=eng, registry=reg).status != "CLOSED"
    assert prove(Pairing(b, Product(X, f2)), Product(f2, Pairing(b, X)), engine=eng, registry=reg).status != "CLOSED"
    assert prove(Wedge(Product(a, f2), b), Product(f2, Wedge(a, b)), engine=eng, registry=reg).status != "CLOSED"
    # the twins that are right: a commuting function moves
    assert prove(Product(a, g2), Product(g2, a), engine=eng, registry=reg).status == "CLOSED"
    assert prove(Pairing(b, Product(g2, X)), Product(g2, Pairing(b, X)), engine=eng, registry=reg).status == "CLOSED"
