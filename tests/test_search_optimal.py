"""J-015 — one site traversal, every (site, firing) move, an optimal proof.

* ``jacopy.core.traverse.iter_sites`` is THE rewrite-site order: the
  engine's ``expand_once``, the chain replay and the search's move
  generator all see the same sites in the same order;
* the search moves are every matching rule at every site (K2-4);
* the search is a Pareto label-setting search over monotone path costs:
  the returned proof is optimal under the scorer (oracle: an
  independent Dijkstra over the same rewrite system), including the
  non-isotone ``readable`` cost (K2-5);
* ``last_stats`` / ``last_solutions`` are fresh after every call, on
  every exit path.
"""

from __future__ import annotations

import heapq
import random

import pytest

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer, Neg, Sum, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.core.traverse import iter_sites
from jacopy.proof import Definition, ExpansionEngine, ProofFailure
from jacopy.proof.search import SCORERS, SearchStrategy, _definition_moves
from jacopy.proof.strategies import ExpandAndSimplify


def _rule(name, src, dst, theorem=False):
    class R(Definition):
        anchor = None

        def matches(self, e):
            return e == src

        def rewrite(self, e):
            return dst

    R.name = name
    if theorem:
        R.role = "theorem"
        R.theorem_proof_builder = lambda self: (lambda _e: None)
    return R()


# --------------------------------------------------------------------- #
# optimality against an independent oracle                              #
# --------------------------------------------------------------------- #


def _oracle(start, edges, cost_of_edge):
    """Dijkstra over the symbol graph with additive lexicographic costs."""
    best = {start: (0, 0)}
    heap = [((0, 0), 0, start)]
    seq = 1
    while heap:
        c, _, s = heapq.heappop(heap)
        if c != best.get(s):
            continue
        if s == "0":
            return c
        for (a, b, th) in edges:
            if a != s:
                continue
            nc = cost_of_edge(c, th)
            if b not in best or nc < best[b]:
                best[b] = nc
                heapq.heappush(heap, (nc, seq, b))
                seq += 1
    return None


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("prefer", ["shortest", "elementary"])
def test_the_returned_proof_is_optimal(seed, prefer):
    rng = random.Random(seed)
    names = [f"s{i}" for i in range(6)]
    edges = set()
    for _ in range(rng.randint(4, 12)):
        a = rng.choice(names)
        b = rng.choice(names + ["0"])
        if a != b:
            edges.add((a, b, rng.random() < 0.4))
    edges = sorted(edges)
    sym = {n: Symbol(n) for n in names}
    sym["0"] = Integer(0)
    eng = ExpansionEngine([_rule(f"{a}->{b}{'*' if th else ''}", sym[a], sym[b], th) for a, b, th in edges])
    if prefer == "shortest":
        cost = lambda c, th: (c[0] + 1, 0)
    else:
        cost = lambda c, th: (c[0] + (1 if th else 0), c[1] + 1)
    want = _oracle("s0", edges, cost)
    s = SearchStrategy(prefer=prefer, max_depth=10, max_states=5000)
    try:
        chain = s.prove(sym["s0"], Integer(0), engine=eng)
    except ProofFailure:
        assert want is None, (seed, edges)
        return
    assert want is not None
    steps = [st for st in chain.steps if st.rule not in ("simplify", "product-rule")]
    got = SCORERS[prefer].score(steps)
    assert (got[0] if prefer == "shortest" else got) == (want[0] if prefer == "shortest" else want), (seed, edges, [st.rule for st in chain.steps])
    assert s.last_stats["optimal"] is True


def test_readable_needs_pareto_labels():
    """The start ``s − 0`` has 4 nodes. Two routes to m: through a 6-node
    sum (peak 6, 2 steps) or five small steps (peak 4, 5 steps); from m
    the only way on passes an 8-node sum. Optimal: the first route
    (peak 8, 4 rule steps). A single lexicographic label per state keeps
    (4, 5) at m — it is smaller than (6, 2) — and returns the long route.
    Checked by mutation: lexicographic pruning makes this test fail."""
    s_, m, k1, k2, k3, k4 = (Symbol(n) for n in ("s", "m", "k1", "k2", "k3", "k4"))
    big6 = Sum(*(Symbol(f"u{i}") for i in range(5)))     # 6 nodes
    big8 = Sum(*(Symbol(f"w{i}") for i in range(7)))     # 8 nodes
    rules = [
        _rule("s->big6", s_, big6), _rule("big6->m", big6, m),
        _rule("s->k1", s_, k1), _rule("k1->k2", k1, k2), _rule("k2->k3", k2, k3), _rule("k3->k4", k3, k4),
        _rule("k4->m", k4, m),
        _rule("m->big8", m, big8), _rule("big8->0", big8, Integer(0)),
    ]
    st = SearchStrategy(prefer="readable", max_depth=12, max_states=5000)
    chain = st.prove(s_, Integer(0), engine=ExpansionEngine(rules))
    names = [x.rule for x in chain.steps]
    assert "s->big6" in names and "s->k1" not in names, names
    assert st.last_stats["optimal"] is True


def test_k2_4_every_rule_at_a_node_and_every_slot_is_a_move():
    from jacopy import bivector
    from jacopy.packages.poisson import PoissonBracketValue

    a, b, c, f, g = (Symbol(n) for n in "abcfg")
    eng = ExpansionEngine([_rule("a->b (dead end)", a, b), _rule("a->0", a, Integer(0))])
    assert SearchStrategy().prove(a, Integer(0), engine=eng)
    P = bivector("P")
    # {f, c} takes FUNCTIONS: the slot values are declared (K-SAG F25: an
    # undeclared symbol in a typed slot leaves the goal untyped)
    from jacopy.central.objects import functions
    from jacopy.core.registry import PropertyRegistry

    reg = PropertyRegistry()
    f, g, c = functions("f g c", registry=reg)
    eng2 = ExpansionEngine([_rule("f->g (in slot)", f, g)])
    lhs, rhs = PoissonBracketValue(P, f, c), PoissonBracketValue(P, g, c)
    ExpandAndSimplify().prove(lhs, rhs, engine=eng2, registry=reg)
    assert SearchStrategy().prove(lhs, rhs, engine=eng2, registry=reg)


def test_k2_5_elementary_prefers_the_theorem_free_route():
    u, v, w = Symbol("u"), Symbol("v"), Symbol("w")
    eng = ExpansionEngine([_rule("v->w (theorem)", v, w, theorem=True), _rule("-v->-w", Neg(v), Neg(w)),
                           _rule("u->w", u, w)])
    s = SearchStrategy(prefer="elementary")
    chain = s.prove(u, v, engine=eng)
    assert not any(st.provenance_tag == "theorem" for st in chain.steps)


# --------------------------------------------------------------------- #
# the search is never weaker than the deterministic strategy            #
# --------------------------------------------------------------------- #


def _identities():
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.central.tangent.lie_bracket import lie_bracket

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    eng = tangent_engine(registry=reg)
    return reg, eng, [
        (Act(lie_bracket(X, Y), f), Sum(Act(X, Act(Y, f)), Neg(Act(Y, Act(X, f))))),
        (Sum(lie_bracket(X, Y), lie_bracket(Y, X)), Integer(0)),
        (Act(Sum(X, Y), f), Sum(Act(X, f), Act(Y, f))),
    ]


def test_search_closes_what_expand_and_simplify_closes():
    reg, eng, goals = _identities()
    for lhs, rhs in goals:
        ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
        assert SearchStrategy(max_depth=20, max_states=20000).prove(lhs, rhs, registry=reg, engine=eng)


# --------------------------------------------------------------------- #
# one traversal                                                         #
# --------------------------------------------------------------------- #

_SEEN: list = []


class _Spy(Definition):
    anchor = None
    name = "spy"

    def matches(self, e):
        _SEEN.append(e)
        return False

    def rewrite(self, e):  # pragma: no cover
        return e


def _corpus():
    from jacopy import bivector
    from jacopy.packages.poisson import PoissonBracketValue

    a, b, c, f = (Symbol(n) for n in "abcf")
    P = bivector("P")
    return [Sum(a, Neg(b), Sum(c, a)), PoissonBracketValue(P, Sum(f, a), c), Neg(Sum(PoissonBracketValue(P, f, c), b))]


@pytest.mark.parametrize("i", range(3))
def test_engine_replay_and_search_see_the_same_sites(i):
    from jacopy.proof.replay import _replace_first

    e = _corpus()[i]
    sites = [s for s, _ in iter_sites(e)]
    _SEEN.clear()
    ExpansionEngine([_Spy()]).expand_once(e)
    assert _SEEN == sites
    for k, (site, rebuild) in enumerate(iter_sites(e)):
        assert rebuild(site) == e
        marker = Symbol(f"⟦{k}⟧")
        out = rebuild(marker)
        assert sum(1 for s, _ in iter_sites(out) if s == marker) == 1
        # replay applies at the FIRST site equal to `site` in the same order
        first = next(j for j, s in enumerate(sites) if s == site)
        assert _replace_first(e, site, marker) == list(iter_sites(e))[first][1](marker)
    # search: one move per (site, firing), in site order
    t = Symbol("⟦t⟧")
    targets = {s for s in sites}
    rules = [_rule(f"r{k}", s, t) for k, s in enumerate(dict.fromkeys(sites))]
    moves = _definition_moves(ExpansionEngine(rules), e)
    assert len(moves) == len(sites)


def test_each_move_carries_only_its_own_rule_reads():
    from jacopy.core.properties import Scalar

    reg = PropertyRegistry()
    a, x, y = Symbol("a"), Symbol("x"), Symbol("y")

    class Reads(Definition):
        anchor = None
        name = "reads"

        def __init__(self, sym):
            self.sym = sym

        def matches(self, e):
            reg.get(self.sym, Scalar)
            return e == a

        def rewrite(self, e):
            return Integer(0)

    class Quiet(Definition):
        anchor = None
        name = "quiet"

        def matches(self, e):
            return e == a

        def rewrite(self, e):
            return Integer(1)

    moves = _definition_moves(ExpansionEngine([Reads(x), Quiet(), Reads(y)]), a)
    facts = [{f.expr for f in m[1].registry_facts} for m in moves]
    assert facts == [{x}, set(), {y}]


# --------------------------------------------------------------------- #
# observation hooks                                                     #
# --------------------------------------------------------------------- #


def test_last_stats_are_fresh_on_every_exit_path():
    a = Symbol("a")
    s = SearchStrategy(max_depth=3)
    s.prove(a, Integer(0), engine=ExpansionEngine([_rule("a->0", a, Integer(0))]))
    assert s.last_stats["solutions_found"] >= 1 and s.last_solutions
    with pytest.raises(ProofFailure):
        s.prove(a, Integer(0), engine=ExpansionEngine([]))
    assert s.last_stats["solutions_found"] == 0 and s.last_solutions == [] and "error" in s.last_stats

    class Boom(Definition):
        anchor = None
        name = "boom"

        def matches(self, e):
            raise RuntimeError("boom")

        def rewrite(self, e):  # pragma: no cover
            return e

    # a rule that raises is not applied (THE engine boundary, K-SAG F25 round 2): the search finds no proof,
    # its stats say so, and the verdict names the rule
    with pytest.raises(ProofFailure):
        s.prove(a, Integer(0), engine=ExpansionEngine([Boom()]))
    assert "error" in s.last_stats and s.last_solutions == []
    from jacopy.proof.result import prove

    res = prove(a, Integer(0), engine=ExpansionEngine([Boom()]), method=s)
    assert res.status == "RESIDUAL" and "boom" in res.reason and "RuntimeError" in res.reason


def test_scorers_are_monotone_path_costs():
    from jacopy.proof import ProofStep

    a, b = Symbol("a"), Symbol("b")
    steps = [ProofStep(a, b, rule="r"), ProofStep(b, Sum(a, b), rule="r", provenance_tag="theorem")]
    for name, sc in SCORERS.items():
        c = sc.initial
        for st in steps:
            nxt = sc.extend(c, st)
            assert all(x <= y for x, y in zip(c, nxt)), name
            c = nxt
        assert sc.score(steps) == c == sc(steps)
