"""K-SAG Faz 2.5 round 5, lane C: caller records, fresh names, oracle.

* F25G4 S-2 (G4-7): a caller's subclass of the library Schouten-Nijenhuis
  bracket is the caller's bracket. The library SN formula never unfolds it
  (one predicate, ``is_library_schouten``, for the rule and the oracle); the
  verifier unfolds it by the caller's own ``expand`` and records that as a
  ``caller`` requirement (one caller-code test with the engine's rule step).
* F25G4 K2 K-4: a plain caller ``GradedBracket`` unfolded by
  ``prove_jacobi`` / ``prove_equivalence`` is recorded the same way.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.brackets.base import BracketApply, GradedBracket
from jacopy.central.objects import functions, p_vectors, vector_fields
from jacopy.central.tangent.schouten import SN, SchoutenBracket, is_library_schouten
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem
from jacopy.proof.verifier import prove_equivalence, prove_jacobi


@pytest.fixture(scope="module")
def env():
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    X, Y = vector_fields("X Y")
    (P2,) = p_vectors("P2", degree=2)
    return dict(reg=reg, f=f, g=g, h=h, X=X, Y=Y, P2=P2, eng=tangent_engine(registry=reg))


class ZeroSN(SchoutenBracket):
    """A caller's bracket: the library's name and flags, zero by its own definition."""

    def expand(self, a, b, registry=None):
        return Integer(0)


class TwinSN(SchoutenBracket):
    """A caller's subclass that defines nothing of its own."""


class ZeroBracket(GradedBracket):
    def __init__(self):
        super().__init__("Bz", degree=0)

    def expand(self, a, b, registry=None):
        return Integer(0)


def _callers(result):
    return [r for r in result.requires if getattr(r, "kind", None) == "caller"]


def test_the_library_sn_predicate_is_the_exact_library_class():
    assert is_library_schouten(SN)
    assert is_library_schouten(SchoutenBracket())
    assert not is_library_schouten(ZeroSN())
    assert not is_library_schouten(TwinSN())


@pytest.mark.parametrize("method", [None, "search"])
def test_a_caller_sn_subclass_is_not_unfolded_by_the_library_formula(env, method):
    M = ZeroSN()
    kw = {} if method is None else {"method": method}
    lhs = BracketApply(M, env["X"], env["Y"])
    r = prove(lhs, LieBracketVF(env["X"], env["Y"]), engine=env["eng"], registry=env["reg"], **kw)
    assert r.status != "CLOSED"
    d = prove(Sum(lhs, Neg(LieBracketVF(env["X"], env["Y"]))), Integer(0), engine=env["eng"],
              registry=env["reg"], **kw)
    assert d.status != "CLOSED"
    # the right twin: the library bracket itself
    t = prove(BracketApply(SN, env["X"], env["Y"]), LieBracketVF(env["X"], env["Y"]), engine=env["eng"],
              registry=env["reg"], **kw)
    assert t.status == "CLOSED" and not _callers(t)


def test_a_caller_sn_subclass_unfolds_by_its_own_definition_as_a_caller_requirement(env):
    M = ZeroSN()
    r = prove_jacobi(M, env["X"], env["P2"], env["Y"], registry=env["reg"])
    assert r.status == "CLOSED"
    rec = _callers(r)
    assert rec and any("ZeroSN" in str(x) for x in rec)
    assert any("caller bracket" in s.justification and "ZeroSN" in s.justification for s in r.chain.steps)
    thm = Theorem("jac_zero_sn", "jacobi", r.goal.lhs, r.goal.rhs, r.chain).with_structural_requires(env["reg"])
    assert any(getattr(x, "kind", None) == "caller" for x in thm.requires)
    # the two caller-defined unfoldings can never be told apart from the library's
    assert prove_equivalence(M, SN, env["X"], env["Y"], registry=env["reg"]).status != "CLOSED"


def test_the_library_sn_jacobi_and_equivalence_carry_no_caller_record(env):
    r = prove_equivalence(SN, SchoutenBracket(), env["X"], env["Y"], registry=env["reg"])
    assert r.status == "CLOSED" and not _callers(r)


def test_a_caller_twin_subclass_is_still_the_callers_bracket(env):
    T = TwinSN()
    r = prove_equivalence(T, T, env["X"], env["Y"], registry=env["reg"])
    assert r.status == "CLOSED"
    assert any("TwinSN" in str(x) for x in _callers(r))


def test_a_plain_caller_bracket_expansion_is_recorded(env):
    B = ZeroBracket()
    for r in (prove_jacobi(B, env["f"], env["g"], env["h"], registry=env["reg"], engine=env["eng"]),
              prove_equivalence(B, B, env["X"], env["Y"], registry=env["reg"], engine=env["eng"])):
        assert r.status == "CLOSED"
        assert any("ZeroBracket" in str(x) for x in _callers(r))



def test_the_oracle_realizes_sn_on_the_same_predicate(env):
    # the oracle may not import library logic (test_oracle_independence): its
    # own exact-type test answers as is_library_schouten does
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.oracle.check import check_equal

    for b in (SN, SchoutenBracket(), ZeroSN(), TwinSN()):
        r = check_equal(BracketApply(b, env["X"], env["Y"]), LieBracketVF(env["X"], env["Y"]), registry=env["reg"])
        assert (r.verdict == "AGREE") == is_library_schouten(b), (type(b).__name__, r.verdict)


# --------------------------------------------------------------------- #
# K4 K-1: a fresh name avoids class / predicate declarations too          #
# --------------------------------------------------------------------- #


def test_a_fresh_unclaimed_name_avoids_a_name_testing_predicate():
    from jacopy.central.objects.probe import ProbeFunction
    from jacopy.core.fresh import fresh_unclaimed_name
    from jacopy.core.properties import Closed

    reg = PropertyRegistry()
    # any declaration claims the name (an order declaration is never made by a predicate, E-FIX-3)
    reg.declare_for_predicate(lambda e: getattr(e, "name", "").startswith("f"), Closed())
    name = fresh_unclaimed_name("f", registry=reg, make=ProbeFunction)
    assert not name.startswith("f")
    with reg.untracked():
        assert not list(reg.all_for(ProbeFunction(name)))
    # without a predicate the caller's own family comes first, unchanged
    assert fresh_unclaimed_name("f", registry=PropertyRegistry(), make=ProbeFunction) == "f"
    assert fresh_unclaimed_name("f", avoid=(ProbeFunction("f"),), registry=PropertyRegistry(),
                                make=ProbeFunction) == "f1"


def test_a_declaration_answering_for_every_candidate_still_terminates():
    from jacopy.central.objects.probe import ProbeFunction
    from jacopy.core.fresh import fresh_unclaimed_name
    from jacopy.core.properties import Closed

    reg = PropertyRegistry()
    reg.declare_for_predicate(lambda e: True, Closed())  # was Graded(1): never by a predicate (E-FIX-3)
    # total: the first name-unclaimed candidate; its certificate refuses it
    assert fresh_unclaimed_name("f", registry=reg, make=ProbeFunction) == "f"


# --------------------------------------------------------------------- #
# KS-8: a rule that stores no registry types its site with THE context    #
# --------------------------------------------------------------------- #


def test_a_rule_without_its_own_registry_types_with_the_proof_context():
    from jacopy.central.tangent.cartan_rules import DSquaredZeroDefinition
    from jacopy.central.tangent.exterior import d
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.registry_facts import registry_context

    regA, regB = PropertyRegistry(), PropertyRegistry()
    h = Symbol("h")
    regA.declare(h, Graded(1))
    site = d(d(h))
    eng = ExpansionEngine([DSquaredZeroDefinition()], registry=regA)
    assert eng.expand(site)[0] == Integer(0)  # no proof context: the engine's registry
    with registry_context(regB):
        assert eng.expand(site)[0] == site  # another scoped registry: h is not typed there
    r = prove(site, Integer(0), engine=eng, registry=regA)
    assert r.status == "CLOSED" and any("Graded(degree=1) on h" in str(x) for x in r.requires)
    assert prove(site, Integer(0), engine=eng, registry=regB).status != "CLOSED"


# --------------------------------------------------------------------- #
# T5-C1 (in-round S, KS-1): the AxiomSuite probe is certified generic     #
# --------------------------------------------------------------------- #


def _broken_dorfman(reg, poison_default=False):
    from jacopy.central.objects import forms
    from jacopy.core.properties import Scalar
    from jacopy.packages.drinfeld.double import dorfman_double
    from jacopy.packages.poisson.nambu import nambu_structure
    from jacopy.research import AlgebroidData, Bracket, SectionType

    f, h = functions("f h", registry=reg)
    U, V = vector_fields("U V")
    om, et = forms("ω η", degree=1)
    N = nambu_structure("θ", p=1)
    T = SectionType.generalized_tangent()
    if poison_default:
        (hb,) = functions("ħ", registry=reg)
        reg.declare(hb, Scalar())
    data = AlgebroidData(bracket=Bracket.from_components(T, dorfman_double),
                         anchor=lambda e: Sum(e[0], N.sharp_vf(e[1])))  # a wrong anchor for Dorfman
    return data, (T.section(U, om), T.section(V, et), f), h, N


def test_a_constant_symbol_named_like_the_default_probe_is_not_the_probe():
    from jacopy.research import AxiomSuite

    reg = PropertyRegistry()
    data, args, _, N = _broken_dorfman(reg, poison_default=True)
    rep = AxiomSuite(data, registry=reg, structures=(N,)).right_leibniz(*args)
    assert all(r.status != "CLOSED" for r in rep.results), [r.status for r in rep.results]


def test_a_given_constant_probe_is_refused_by_the_generic_probe_judge():
    from jacopy.core.properties import Scalar
    from jacopy.errors import NonGenericProbeError
    from jacopy.research import AxiomSuite

    reg = PropertyRegistry()
    data, args, h, N = _broken_dorfman(reg)
    reg.declare(h, Scalar())
    with pytest.raises(NonGenericProbeError, match="constant"):
        AxiomSuite(data, registry=reg, probe=h, structures=(N,)).right_leibniz(*args)


def test_the_suite_twin_closes_the_standard_dorfman_on_a_generic_probe():
    from jacopy.central.objects import forms
    from jacopy.central.tangent.exterior import d
    from jacopy.packages.drinfeld.double import dorfman_double
    from jacopy.packages.poisson.nambu import nambu_structure
    from jacopy.research import AlgebroidData, AxiomSuite, Bracket, SectionType

    reg = PropertyRegistry()
    f, h = functions("f h", registry=reg)
    U, V = vector_fields("U V")
    om, et = forms("ω η", degree=1)
    N = nambu_structure("θ", p=1)
    T = SectionType.generalized_tangent()
    std = AlgebroidData(bracket=Bracket.from_components(T, dorfman_double), anchor=lambda e: e[0],
                        D=lambda p: T.section(Integer(0), d(p)), name="standard")
    e1, e2 = T.section(U, om), T.section(V, et)
    assert AxiomSuite(std, registry=reg, structures=(N,)).right_leibniz(e1, e2, f).all_closed
    assert AxiomSuite(std, registry=reg, probe=h, structures=(N,)).right_leibniz(e1, e2, f).all_closed


# --------------------------------------------------------------------- #
# F25G4 K3c K: the oracle realizes a product of forms (their wedge)       #
# --------------------------------------------------------------------- #


def test_the_oracle_realizes_a_product_of_forms_as_their_wedge():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.central.objects import forms
    from jacopy.central.tangent.exterior import d
    from jacopy.core.expr import Product
    from jacopy.core.wedge import Wedge
    from jacopy.oracle.check import check_equal

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    agree = [(Product(a, b), Neg(Product(b, a))), (Product(a, a), Integer(0)), (Product(a, b), Wedge(a, b)),
             (Product(a, w), Product(w, a)), (d(Product(a, b)), Sum(Product(d(a), b), Neg(Product(a, d(b)))))]
    for lhs, rhs in agree:
        assert check_equal(lhs, rhs, registry=reg).verdict == "AGREE", (lhs, rhs)
    # the false twins are refuted, no longer UNSUPPORTED
    for lhs, rhs in [(Product(a, b), Product(b, a)), (Product(Integer(2), a, b), Product(Integer(2), b, a)),
                     (Product(a, w), Neg(Product(w, a)))]:
        assert check_equal(lhs, rhs, registry=reg).verdict == "DISAGREE", (lhs, rhs)


# --------------------------------------------------------------------- #
# T5-C2 (in-round S, KS-2 + KS-8): kind_of's memo is per thread           #
# --------------------------------------------------------------------- #


def _race_while_another_thread_types(reg, w, in_b):
    """Run ``in_b()`` on thread B while thread A is inside kind_of on ``reg`` (blocked in a caller
    hook, its memo holding ``w``); return what ``in_b`` returned."""
    import threading

    from jacopy.algebra.derivation import Derivation
    from jacopy.central.objects.kind import kind_of

    inside, done = threading.Event(), threading.Event()

    class Blocking(Derivation):
        @property
        def wedge_degree(self):
            inside.set()
            done.wait(10)
            return None

    out = {}

    def a():
        kind_of(Sum(w, Blocking("H")), reg)

    def b():
        inside.wait(10)
        try:
            out["b"] = in_b()
        finally:
            done.set()

    ta, tb = threading.Thread(target=a), threading.Thread(target=b)
    ta.start(), tb.start()
    ta.join(30), tb.join(30)
    return out["b"]


def _the_race_is_harmless():
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded
    from jacopy.core.wedge import Wedge
    from jacopy.proof.result import Goal, certify

    # a declaration made on thread B is seen by B while A's call is in flight
    reg, w = PropertyRegistry(), Symbol("w")

    def declare_then_type():
        reg.declare(w, Graded(1))
        return kind_of(w, reg)

    k = _race_while_another_thread_types(reg, w, declare_then_type)
    assert (k.kind, str(k.degree)) == ("form", "1"), k
    # B's proof records the declaration it rests on, so its chain is refused where w is a 2-form
    reg, w = PropertyRegistry(), Symbol("w")
    reg.declare(w, Graded(1))
    r = _race_while_another_thread_types(reg, w, lambda: prove(Wedge(w, w), Integer(0), registry=reg))
    assert r.status == "CLOSED" and any("Graded(degree=1) on w" in str(x) for x in r.requires), r.requires
    reg2 = PropertyRegistry()
    reg2.declare(w, Graded(2))
    assert certify(Goal(Wedge(w, w), Integer(0)), r.chain, registry=reg2).status != "CLOSED"


def test_another_threads_kind_of_call_never_answers_for_this_thread():
    _the_race_is_harmless()


def test_wrong_fix_one_memo_shared_by_every_thread_is_seen(monkeypatch):
    import types

    from jacopy.central.objects import kind as K

    monkeypatch.setattr(K, "_MEMO_STATE", types.SimpleNamespace())  # the module-wide memo again
    # (and, since K-SAG F26-T T0.2 every call's memo is a kind_cache memo, confined to its thread and dropped
    # when the registry version moves: those layers lifted too, so the control isolates the module-wide state)
    monkeypatch.setattr(K.kind_cache._Memo, "_current", lambda self: True)
    with pytest.raises(AssertionError):
        _the_race_is_harmless()


# --------------------------------------------------------------------- #
# G4-7 generalized: a library rule fires only on the library's objects    #
# --------------------------------------------------------------------- #

#: the library's extension bases and why a caller subclasses them (two-way with
#: jacopy.core.trust.EXTENSION_BASES)
EXTENSION_BASE_REASONS = {
    "jacopy.core.expr.Expr": "the root of every node: a caller's own node class (its typing is its declarations)",
    "jacopy.core.expr.Atom": "a caller's own childless node (documented: user atoms state degree / kind)",
    "jacopy.core.expr.Symbol": "a caller's named symbol class (leibniz, degree as recorded declarations)",
    "jacopy.algebra.derivation.Derivation": "a caller's operator (UserOp): Leibniz and degree as declarations",
    "jacopy.brackets.base.GradedBracket": "a caller's bracket: its expand is the caller's definition (recorded)",
    "jacopy.proof.expansion.Definition": "a caller's rule: an assumption by role, always recorded",
    "jacopy.proof.declarations.DeclaredRule": "a caller's declared rule: licensed by a structure, named in the step",
    "jacopy.proof.strategies.Strategy": "a caller's strategy: proposes only, the kernel judges",
}


def test_the_extension_bases_are_the_reviewed_list():
    import importlib

    from jacopy.core.trust import EXTENSION_BASES, is_library_class

    assert set(EXTENSION_BASES) == set(EXTENSION_BASE_REASONS)
    for q in EXTENSION_BASES:
        mod, _, name = q.rpartition(".")
        cls = getattr(importlib.import_module(mod), name)
        assert is_library_class(cls), q


def _caller_vector_field():
    from jacopy.central.objects.vector_field import VectorField

    class MyVF(VectorField):
        """a caller's subclass of a CONCRETE library node class (decision (c): typed as a vector field)."""

    return MyVF("M")


def _orientation_goals():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    M = _caller_vector_field()
    return reg, (LieBracketVF(M, Y), Neg(LieBracketVF(Y, M))), (LieBracketVF(X, Y), Neg(LieBracketVF(Y, X)))


def _head_goal():
    """A caller's subclass in a HEAD position (its semantics, not only its type, would be read)."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import Metric
    from jacopy.central.objects.musical import Flat

    class MyFlat(Flat):
        pass

    X, _ = vector_fields("X Y")
    g = Metric("g")
    return Act(MyFlat(g), X), Act(Flat(g), X)


def test_a_callers_subclass_is_read_by_its_inherited_type_only_never_in_a_head():
    """K-SAG lane E (chef answer 1; decisions 7, 8, 9): ``[M, Y] = −[Y, M]`` for ``M`` a caller's
    ``VectorField`` subclass rests on the inherited type alone: CLOSED with the library twin's
    requirements (no record for an honest node); the caller's node in a HEAD position
    (``MyFlat(g)(X) = g♭(X)``) is never read by a library rule. Formerly
    ``test_no_library_rule_fires_on_a_callers_subclass_of_a_concrete_node_class`` (F25-5 C), whose
    witness ``[M, Y]`` read only the type."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.trust import library_node

    reg, mine, lib = _orientation_goals()
    eng = tangent_engine(registry=reg)
    assert kind_of(mine[0].X, reg).kind == "vector"  # the typing is inherited (decision (c))
    assert not library_node(mine[0].X) and library_node(lib[0].X)
    r_mine, r_lib = prove(*mine, engine=eng, registry=reg), prove(*lib, engine=eng, registry=reg)
    assert r_mine.status == "CLOSED" and r_lib.status == "CLOSED"

    # the twin's requirements as a SET, up to the subject's name (M for X); its registry facts likewise
    import re

    from jacopy.proof.registry_facts import facts_of

    def records(res, subject):
        return {(str(a.kind), re.sub(rf"\b{subject}\b", "_S_", str(a.name))) for a in res.requires}

    def facts(res, subject):
        return {(re.sub(rf"\b{subject}\b", "_S_", f.describe()), f.declared) for f in facts_of(res.requires)}

    assert records(r_mine, "M") == records(r_lib, "X")
    assert facts(r_mine, "M") == facts(r_lib, "X")
    assert not any(str(getattr(x, "kind", "")) == "caller" for x in r_mine.requires)
    head, twin = _head_goal()
    assert prove(head, twin, engine=eng, registry=reg).status != "CLOSED"


def test_wrong_fix_without_the_library_object_question_the_rule_fires_again(monkeypatch):
    import jacopy.proof.expansion as E

    reg = PropertyRegistry()
    head, twin = _head_goal()
    eng = tangent_engine(registry=reg)
    assert prove(head, twin, engine=eng, registry=reg).status != "CLOSED"
    monkeypatch.setattr(E, "_holds_foreign_node", lambda expr: False)
    assert prove(head, twin, engine=eng, registry=reg).status == "CLOSED"


def test_a_callers_flat_subclass_is_not_the_librarys_flat():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import Metric, forms
    from jacopy.central.objects.musical import Flat

    class MyFlat(Flat):
        pass

    reg = PropertyRegistry()
    X, _ = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    g = Metric("g")
    eng = tangent_engine(registry=reg)
    mine, lib = Act(MyFlat(g), X), Act(Flat(g), X)
    assert prove(mine, lib, engine=eng, registry=reg).status != "CLOSED"
    assert prove(Sum(lib, a), Sum(a, lib), engine=eng, registry=reg).status == "CLOSED"
