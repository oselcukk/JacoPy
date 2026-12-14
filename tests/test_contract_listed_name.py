"""A name listed in an explicit summation range is an occurrence of a variable (K-SAG F26-T fix round 10, item 1;
gate r10 findings SA S1, S2; KT S-1; K1 S-1, S-2; KY S-1).

``Σ_{a∈(c,)} t(a)`` sums over the set ``{c}``: it depends on ``c``. Under an enclosing ``Σ_c`` the listed ``c`` is
the bound variable (the range of a sum is read OUTSIDE its own binder); with none it is a free variable of the
expression. The question "where is this name bound, where is it free" has one answer for the whole library: the
free variables, the α-canonical key (``==`` and hash), the capture-avoiding substitution, the fresh-name service,
the membership judgment and the scope check of a reused step all read a range's names.
"""

from __future__ import annotations

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.binding import BoundVar, free_vars, fresh_var, occurs_free, substitute
from jacopy.core.expr import Integer, Product
from jacopy.core.index import IN, UNKNOWN, Scope, member, scope_under, subset
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremDefinition
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
(_F,) = functions("f", registry=_REG)
_ONE = Integer(1)
_E1 = frame("e", bundle=TangentBundle(dim=1))
_E2 = frame("e", bundle=TangentBundle(dim=2))
_H3 = frame("h", bundle=Bundle("B", dim=3))


def _engine():
    return MA.metric_affine_engine(registry=_REG)


def _closed(lhs, rhs, eng=None):
    eng = _engine() if eng is None else eng
    out = []
    for p in PATHS:
        try:
            if p == "prove":
                res = prove(lhs, rhs, engine=eng, registry=_REG)
            elif p == "search":
                res = prove(lhs, rhs, engine=eng, registry=_REG, method="search", prefer="shortest")
            elif p == "eas":
                res = prove(lhs, rhs, engine=eng, registry=_REG, method=ExpandAndSimplify())
            elif p == "certify":
                chain = ExpandAndSimplify().prove(lhs, rhs, registry=_REG, engine=eng)
                res = certify(Goal(lhs, rhs), chain, registry=_REG, engine=eng)
            else:
                res = show_equal(lhs, rhs, engine=eng, registry=_REG)
        except jacopy.errors.JacoPyError:
            continue
        if getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _index_requirements(result):
    return [a.name for a in result.requires if a.kind == "index"]


def _var(name):
    return BoundVar("index", name)


# ----------------------------------------------------------------- #
# one answer: free variables, the α-key, substitution, fresh names   #
# ----------------------------------------------------------------- #


def test_a_listed_name_is_a_free_variable_of_the_sum_and_bound_by_an_enclosing_sum():
    inner = _sum("a", ("c",), _E2.field("a"))
    assert _var("c") in free_vars(inner)
    assert occurs_free(FrameIndex("c"), inner)
    assert _var("c") not in free_vars(_sum("c", _E2, inner))
    # the range is read outside its own binder: the c listed by Σ_{c∈(c,)} is the outer one
    assert _var("c") in free_vars(_sum("c", ("c",), _E2.field("c")))
    # a position is listed as a constant
    assert [v for v in free_vars(_sum("a", (1, 2), _ONE)) if v.sort == "index"] == []


def test_renaming_a_binder_renames_the_ranges_it_binds():
    a = _sum("c", (1, 2), _sum("a", ("c",), _E2.field("a")))
    b = _sum("d", (1, 2), _sum("a", ("d",), _E2.field("a")))
    wrong = _sum("d", (1, 2), _sum("a", ("c",), _E2.field("a")))
    assert a == b and hash(a) == hash(b)
    assert a != wrong
    assert a.with_dummy(FrameIndex("d")) == b
    assert a.with_dummy(FrameIndex("d")).body.range_ == ("d",)


def test_structural_equality_does_not_capture_a_listed_name():
    """Gate r10, adversary S1: on the left the innermost range lists the MIDDLE binder's i (value 1), on the right
    the outer one's (value 2); the equality states δ(1,1) = δ(2,1)."""

    def closed_sum(middle, listed):
        return _sum("i", (2,), _sum(middle, (1,), _sum("j", (listed,), kronecker_delta("j", 1))))

    shadowed, outer = closed_sum("i", "i"), closed_sum("k", "i")
    assert shadowed != outer
    assert _closed(shadowed, outer) == []
    # the corresponding rename is the same sum
    assert shadowed == closed_sum("k", "k")
    assert _closed(shadowed, closed_sum("k", "k")) == list(PATHS)


def test_substitution_reaches_a_range_and_a_range_is_a_set():
    inner = _sum("a", ("s",), _E2.field("a"))
    assert substitute(inner, FrameIndex("s"), FrameIndex("c")).range_ == ("c",)
    assert substitute(inner, FrameIndex("s"), FrameIndex("1")).range_ == (1,)
    # the binder shadows its body, never its own range
    own = _sum("s", ("s",), _E2.field("s"))
    out = substitute(own, FrameIndex("s"), FrameIndex("c"))
    assert out.range_ == ("c",) and out == _sum("t", ("c",), _E2.field("t"))
    # {s, 1}[s := 1] = {1}
    both = _sum("a", ("s", 1), _E2.field("a"))
    assert substitute(both, FrameIndex("s"), FrameIndex("1")).range_ == (1,)
    assert substitute(_sum("a", frozenset({"s", 1}), _ONE), FrameIndex("s"), FrameIndex("1")).range_ == frozenset({1})


def test_a_fresh_name_avoids_the_names_a_range_lists():
    inner = _sum("a", ("s", "t"), _E2.field("a"))
    assert fresh_var(FrameIndex("s"), avoid=(inner,)).name not in ("s", "t", "a")


def test_the_kronecker_contraction_substitutes_into_the_range():
    """KT a1b K2: the left side is Σ_{a∈(1,)} δ^a_2 = 0, the right side has a free s."""
    tail = _sum("a", ("s",), kronecker_delta("a", 2))
    lhs = _sum("s", _E2, Product(kronecker_delta("s", 1), tail))
    assert _closed(lhs, tail) == []
    assert _closed(lhs, _sum("a", (1,), kronecker_delta("a", 2))) == list(PATHS)


def test_a_factor_whose_range_lists_the_dummy_is_not_pulled_out_of_the_sum():
    """KY r10 L3: Σ_{c∈e2} δ^c_1 · Σ_{a∈(c,)} e_a(f) is e_1(f), not e_c(f) for a free c."""
    from jacopy.algebra.derivation import Act

    def tail(label):
        return _sum("a", (label,), Act(_E2.field("a"), _F))

    lhs = _sum("c", _E2, Product(kronecker_delta("c", 1), tail("c")))
    assert _closed(lhs, tail("c")) == []
    assert _closed(lhs, tail(1)) == list(PATHS)


# ----------------------------------------------------------------- #
# the membership judgment reads a label and a range each in its scope #
# ----------------------------------------------------------------- #


def test_a_listed_name_is_the_label_only_where_both_denote_one_variable():
    outer_a = _sum("a", (1,), _ONE)
    c_over_a = _sum("c", ("a",), _ONE)
    inner_a = _sum("a", (2,), _ONE)
    c = jacopy.core.index.index_label("c")
    # Σ_{a∈(1,)} Σ_{c∈(a,)}: c ranges over {a}, and (a,) read at the site lists that same a
    assert member(c, ("a",), scope_under((outer_a, c_over_a))) == IN
    # … Σ_{a∈(2,)} between them: the (a,) at the site lists the INNER a, c ranges over the outer one
    assert member(c, ("a",), scope_under((outer_a, c_over_a, inner_a))) == UNKNOWN
    assert subset(("a",), ("a",), Scope()) == IN


def test_two_ranges_spelled_alike_under_two_binders_are_not_one_set():
    """KT a1c W1: the left side is δ^2_1 = 0, the right side is 1."""

    def wrap(body):
        return _sum("a", (1,), _sum("c", ("a",), _sum("a", (2,), body)))

    lhs = wrap(_sum("s", ("a",), kronecker_delta("s", "c")))
    assert _closed(lhs, wrap(_ONE)) == []
    # the true twin: no binder between the two ranges
    twin_l = _sum("a", (1,), _sum("c", ("a",), _sum("s", ("a",), kronecker_delta("s", "c"))))
    twin_r = _sum("a", (1,), _sum("c", ("a",), _ONE))
    assert _closed(twin_l, twin_r) == list(PATHS)


def test_a_listed_name_under_a_binder_of_it_fresh_proofs():
    """K1 r10 S-1, row C: a is the free c, the innermost range lists the bound one; and the round 9 rows."""
    lhs = _sum("a", ("c",), _sum("c", (1, 2, 3), _sum("s", ("c",), kronecker_delta("s", "a"))))
    rhs = _sum("a", ("c",), _sum("c", (1, 2, 3), _ONE))
    assert _closed(lhs, rhs) == []

    def inner(body):
        return _sum("a", ("c",), body)

    p_l, p_r = inner(_sum("s", _E2, kronecker_delta("s", "a"))), inner(_ONE)
    # c ranges over the frame the inner sum runs over: closed, nothing assumed
    res = prove(_sum("c", _E2, p_l), _sum("c", _E2, p_r), engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and _index_requirements(res) == []
    assert _closed(_sum("c", _E2, p_l), _sum("c", _E2, p_r)) == list(PATHS)
    # c ranges over another frame: 2 against 3
    assert _closed(_sum("c", _H3, p_l), _sum("c", _H3, p_r)) == []


# ----------------------------------------------------------------- #
# the scope check asks every requirement where the step is used      #
# ----------------------------------------------------------------- #


def test_a_replayed_chain_keeps_the_requirement_of_a_name_only_a_range_lists():
    """KT r10 S-1 / K1 r10 S-2: the lemma holds for the indices c of e2; under Σ_{c∈h3} it states 2 = 3."""
    lhs = _sum("a", ("c",), _sum("s", _E2, kronecker_delta("s", "a")))
    rhs = _sum("a", ("c",), _ONE)
    lemma = prove(lhs, rhs, engine=_engine(), registry=_REG)
    assert lemma.status == "CLOSED" and len(_index_requirements(lemma)) == 1

    def replayed(label, rng):
        goal = Goal(_sum(label, rng, lhs), _sum(label, rng, rhs))
        return certify(goal, lemma.chain, engine=_engine(), registry=_REG)

    for rng in (_H3, (1, 2, 3), (3,), (0,), None):
        assert replayed("c", rng).status != "CLOSED", rng
    for rng in (_E2, (1, 2), (2,)):
        res = replayed("c", rng)
        assert res.status == "CLOSED" and _index_requirements(res) == [], rng
    # a binder of another name leaves c free: the requirement is carried
    res = replayed("q", _H3)
    assert res.status == "CLOSED" and len(_index_requirements(res)) == 1


def test_a_replayed_chain_under_a_binder_that_contradicts_its_requirement():
    """Gate r10, adversary S2: e has rank 1; under Σ_{t∈(2,)} the left side is 0 and the right side is 1."""
    lhs = _sum("c", ("t",), _sum("s", _E1, kronecker_delta("s", "c")))
    rhs = _sum("c", ("t",), _ONE)
    lemma = prove(lhs, rhs, engine=_engine(), registry=_REG)
    assert lemma.status == "CLOSED" and len(_index_requirements(lemma)) == 1
    verdicts = {}
    for k in (0, 1, 2):
        goal = Goal(_sum("t", (k,), lhs), _sum("t", (k,), rhs))
        res = certify(goal, lemma.chain, engine=_engine(), registry=_REG)
        verdicts[k] = (res.status == "CLOSED", _index_requirements(res))
    assert verdicts[1] == (True, [])
    assert not verdicts[0][0] and not verdicts[2][0]
    assert _closed(_sum("t", (2,), lhs), _sum("t", (2,), rhs)) == []
    assert _closed(_sum("t", (1,), lhs), _sum("t", (1,), rhs)) == list(PATHS)


def _steps(chain):
    """Every step of a chain, the local twins under the whole-expression steps included."""
    out, stack = [], list(chain.steps)
    while stack:
        s = stack.pop()
        out.append(s)
        stack.extend(s.children)
    return out


def test_a_step_under_a_binder_records_the_binders_its_range_names():
    """Σ_{c∈e2} Σ_{a∈(c,)} Σ_{s∈e2} δ^s_a: the contraction holds for a ∈ {c} AND c an index of e2; the local step
    says both, so it is not a step for a c of another range."""
    from jacopy.core.index import requirements_among

    lhs = _sum("c", _E2, _sum("a", ("c",), _sum("s", _E2, kronecker_delta("s", "a"))))
    rhs = _sum("c", _E2, _sum("a", ("c",), _ONE))
    res = prove(lhs, rhs, engine=_engine(), registry=_REG, method=ExpandAndSimplify())
    assert res.status == "CLOSED"
    local = [s for s in _steps(res.chain) if "Kronecker" in s.rule and s.after == _ONE]
    assert local
    for s in local:
        about = {r.var.key: r.range_ for r in requirements_among(s.registry_facts)}
        assert about == {"a": ("c",), "c": _E2}
    other = Goal(_sum("c", _H3, lhs.body), _sum("c", _H3, rhs.body))
    from jacopy.proof.chain import ProofChain

    assert certify(other, ProofChain(local), engine=_engine(), registry=_REG).status != "CLOSED"


def test_a_firing_whose_record_would_name_two_variables_alike_is_not_made():
    """Σ_{c∈(t,)} Σ_{t∈(1,)} Σ_{s∈e1} δ^s_c e_s(e_t f) = Σ_{c∈(t,)} Σ_{t∈(1,)} e_c(e_t f) needs the OUTER t to be an
    index of e1 (rank 1); the site is under another t, which its summand mentions. A record names its variables:
    the hypothesis about the outer t would read as one about the inner t, which the inner binder meets. With the
    inner sum over u the statement closes under its requirement.

    (Fix round 10b: the summand now DEPENDS on the inner index. With a summand that does not — the first form of
    this test, ``Σ_{s∈e1} δ^s_c`` — the inner sum is counted away, ``Σ_{t∈(1,)} X = X``, before the contraction,
    which is then under the outer binder alone: that statement closes, under the requirement about the outer
    t, and never without it.)"""
    from jacopy.algebra.derivation import Act

    def both(inner_label, depends=True):
        wrap = lambda body: _sum("c", ("t",), _sum(inner_label, (1,), body))  # noqa: E731
        if not depends:
            return wrap(_sum("s", _E1, kronecker_delta("s", "c"))), wrap(_ONE)
        on = lambda label: Act(_E1.field(label), Act(_E1.field(inner_label), _F))  # noqa: E731
        return wrap(_sum("s", _E1, Product(kronecker_delta("s", "c"), on("s")))), wrap(on("c"))

    assert _closed(*both("t")) == []
    res = prove(*both("u"), engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and len(_index_requirements(res)) == 1
    assert _index_requirements(res)[0].startswith("t is an index of the frame e")
    # the counted form: closed on every path, each time under the one requirement about the outer t
    assert _closed(*both("t", depends=False)) == list(PATHS)
    for inner in ("t", "u"):
        res = prove(*both(inner, depends=False), engine=_engine(), registry=_REG)
        assert res.status == "CLOSED" and len(_index_requirements(res)) == 1
        assert _index_requirements(res)[0].startswith("t is an index of the frame e")


def test_a_theorem_about_a_listed_name_is_not_cited_under_another_range():
    lhs = _sum("a", ("c",), _sum("s", _E2, kronecker_delta("s", "a")))
    rhs = _sum("a", ("c",), _ONE)
    lemma = prove(lhs, rhs, engine=_engine(), registry=_REG)
    record = Theorem("listed", "the listed name", lhs, rhs, lemma.chain).with_structural_requires(registry=_REG)

    def cited(rng):
        eng = ExpansionEngine()
        eng.register(TheoremDefinition(record))
        return _closed(_sum("c", rng, lhs), _sum("c", rng, rhs), eng)

    assert cited(_H3) == []
    assert cited((1, 2, 3)) == []
    assert cited(_E2) == list(PATHS)
