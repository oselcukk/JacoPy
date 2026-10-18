"""
Proof search over the rewrite state graph.

The deterministic :class:`~jacopy.proof.strategies.ExpandAndSimplify`
commits to one rule order (leftmost-innermost, first match).
:class:`SearchStrategy` instead explores the graph whose **nodes are
expressions** (memoized by structural equality) and whose **edges are
single moves** — one rule firing at one site (EVERY matching rule at
EVERY site of :func:`jacopy.core.traverse.iter_sites`, the engine's own
traversal, slots included), one ``product_rule`` sweep, or one
``simplify`` sweep. Different rule orders that reconverge to the same
expression collapse into one node. Every move of
``ExpandAndSimplify`` is a move here, so the search is never weaker
than the deterministic strategy within its depth / state budget.

The search is a best-first LABEL-SETTING search (multi-criteria
Dijkstra): a :class:`Scorer` is a monotone path cost — a vector of
components, each extended step by step (``extend``) without ever
decreasing — compared lexicographically. A state keeps every label not
dominated component-wise by another (Pareto), so a cost that is not
isotone under the lexicographic order (``readable``: the peak size,
then the length) still finds its optimum. The first goal label taken
from the frontier is OPTIMAL under the scorer among all proofs within
``max_depth`` moves and the ``max_states`` label budget.

* **Label-setting best-first** within the budget; ``last_solutions``
  are the non-dominated proofs reaching the goal (at most
  ``max_solutions``), the first one returned.
* **Beam fallback** — when the label budget is exceeded with no proof
  found, a greedy beam (width ``beam_width``, node-count heuristic)
  over the same moves takes over.

The user-facing knob is ``prefer``:

* ``"shortest"`` — fewest steps;
* ``"readable"`` — smallest peak intermediate expression (proofs that
  never blow up mid-way), then fewest steps;
* ``"elementary"`` — fewest theorem citations (most definitional),
  step count as tie-break.

Soundness is untouched by any of this: search only chooses the *order*
in which sound rules fire (each rule is an equality on its own; the
engine's firing gate is the same), and the returned object is a plain
:class:`ProofChain`.
"""

from __future__ import annotations

import heapq
from typing import Callable, Dict, List, Optional, Tuple

from jacopy.oracle.hook import on_closed
from jacopy.algorithms.product_rule import product_rule
from jacopy.algorithms.simplify import simplify
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.core.traverse import iter_sites
from jacopy.proof.registry_facts import facts_from_log, in_registry_context
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine, default_engine, is_library_engine
from jacopy.proof.result import _whole_step
from jacopy.proof.step import ProofStep, _mint
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure, Strategy


def _node_count(expr: Expr) -> int:
    return sum(1 for _ in expr.walk())


#: Public name of :func:`_node_count` — the number of nodes of an expression tree
#: (used across packages and by the
#: example notebooks). Same function object; the private name stays.
node_count = _node_count


# --------------------------------------------------------------------- #
# Scorers — monotone path costs, lower is better                         #
# --------------------------------------------------------------------- #


class Scorer:
    """A monotone path cost: ``initial`` (the empty proof) and
    ``extend(cost, step)``; every component is non-decreasing along a
    path and isotone in the previous cost, so component-wise dominance
    is sound pruning (module docstring). Costs compare as tuples
    (lexicographically). ``score(steps)`` folds a whole step list (the
    old scorer interface)."""

    __slots__ = ("name", "initial", "_extend")

    def __init__(self, name: str, initial: Tuple, extend: Callable[[Tuple, ProofStep], Tuple]) -> None:
        self.name = name
        self.initial = tuple(initial)
        self._extend = extend

    def extend(self, cost: Tuple, step: ProofStep) -> Tuple:
        return self._extend(cost, step)

    def score(self, steps: List[ProofStep]) -> Tuple:
        cost = self.initial
        for s in steps:
            cost = self.extend(cost, s)
        return cost

    def __call__(self, steps: List[ProofStep]) -> Tuple:
        return self.score(steps)

    def __repr__(self) -> str:
        return f"Scorer({self.name!r})"


def _is_theorem_step(step: ProofStep) -> int:
    return 1 if getattr(step, "provenance_tag", None) == "theorem" else 0


SCORERS: Dict[str, Scorer] = {
    "shortest": Scorer("shortest", (0,), lambda c, s: (c[0] + 1,)),
    "readable": Scorer(
        "readable", (0, 0),
        lambda c, s: (max(c[0], _node_count(s.before), _node_count(s.after)), c[1] + 1),
    ),
    "elementary": Scorer("elementary", (0, 0), lambda c, s: (c[0] + _is_theorem_step(s), c[1] + 1)),
}


def _dominates(a: Tuple, b: Tuple) -> bool:
    """``a`` is component-wise no worse than ``b``."""
    return all(x <= y for x, y in zip(a, b))


def _label_dominates(a: tuple, b: tuple) -> bool:
    """Label ``a`` = (cost, depth, …) makes ``b`` redundant: no worse in
    every cost component and no deeper (the depth budget is a resource)."""
    return _dominates(a[0], b[0]) and a[1] <= b[1]


# --------------------------------------------------------------------- #
# Move generation                                                        #
# --------------------------------------------------------------------- #


def _definition_moves(
    engine: ExpansionEngine, root: Expr
) -> List[Tuple[Expr, ProofStep]]:
    """Every (site, firing) pair available on ``root``: every site of the
    one traversal (:func:`jacopy.core.traverse.iter_sites`, the engine's
    own order, rewritable slots included) × every rule matching there
    (:meth:`ExpansionEngine._firings`, the one firing gate). Unlike
    :meth:`ExpansionEngine.expand_once` (first site, first rule) this
    enumerates all of them — that freedom of order is the whole point
    of searching. Each move's step is the engine's own local step
    (owner, role, citation, key, its OWN registry facts) carried as the
    child of the whole-expression step."""
    at_site = is_library_engine(engine)
    moves: List[Tuple[Expr, ProofStep]] = []
    for site, rebuild, bound in iter_sites(root, scopes=True):
        for d, after_sub, facts, label in engine._firings(site, bound=bound):
            local = engine._build_step(site, after_sub, d, label)
            if facts:
                local._registry_facts = facts
            after_root = rebuild(after_sub)
            moves.append((after_root, _whole_step(root, after_root, local, at_site=at_site)))
    return moves


def _sweep_moves(
    root: Expr, registry: Optional[PropertyRegistry]
) -> List[Tuple[Expr, ProofStep]]:
    """The two composite moves: one Leibniz sweep, one simplify sweep."""
    moves: List[Tuple[Expr, ProofStep]] = []
    with track_reads() as log:
        pr = product_rule(root, registry)
    if pr != root:
        moves.append(
            (
                pr,
                _mint(ProofStep(
                    root,
                    pr,
                    rule="product-rule",
                    justification="graded Leibniz + linearity",
                    key=("pass", "product-rule"),
                    registry_facts=facts_from_log(log),
                )),
            )
        )
    with track_reads() as log:
        sp = simplify(root, registry)
    if sp != root:
        moves.append(
            (
                sp,
                _mint(ProofStep(
                    root,
                    sp,
                    rule="simplify",
                    justification="canonical-form pipeline",
                    key=("pass", "simplify"),
                    registry_facts=facts_from_log(log),
                )),
            )
        )
    return moves


# --------------------------------------------------------------------- #
# The strategy                                                           #
# --------------------------------------------------------------------- #


class SearchStrategy(Strategy):
    """Find an OPTIMAL proof under the scorer by graph search (module
    docstring).

    Parameters
    ----------
    prefer
        Scorer name from :data:`SCORERS` (default ``"shortest"``).
    max_depth
        Maximum number of moves in a proof.
    max_states
        Budget of labels (search states with their path costs) before
        falling back to beam mode.
    beam_width
        Frontier width of the beam fallback.
    max_solutions
        At most this many non-dominated proofs are kept in
        :attr:`last_solutions`.
    """

    name = "Search"

    def __init__(
        self,
        *,
        prefer: str = "shortest",
        max_depth: int = 12,
        max_states: int = 5000,
        beam_width: int = 32,
        max_solutions: int = 16,
    ) -> None:
        if prefer not in SCORERS:
            raise ValueError(
                f"prefer must be one of {tuple(SCORERS)}, got {prefer!r}"
            )
        self._prefer = prefer
        self._max_depth = max_depth
        self._max_states = max_states
        self._beam_width = beam_width
        self._max_solutions = max_solutions
        #: Observation hook: statistics of the most recent prove() call
        #: (labels explored, proofs found, which engine closed, the
        #: candidate proof lengths, the error of a failed call). Reset at
        #: the start of every call and filled on EVERY exit path.
        self.last_stats: Dict[str, object] = {}
        #: Observation hook: the non-dominated proofs found by the most
        #: recent prove() call, as lists of ProofSteps, best first (in
        #: beam mode the single found proof).
        self.last_solutions: List[List[ProofStep]] = []

    # ---- helpers ---------------------------------------------------- #

    def _moves(
        self,
        engine: ExpansionEngine,
        state: Expr,
        registry: Optional[PropertyRegistry],
    ) -> List[Tuple[Expr, ProofStep]]:
        return _definition_moves(engine, state) + _sweep_moves(state, registry)

    # ---- driver ----------------------------------------------------- #

    @in_registry_context
    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine: Optional[ExpansionEngine] = None,
    ) -> ProofChain:
        self.last_stats = {"prefer": self._prefer}
        self.last_solutions = []
        stats = self.last_stats
        try:
            return self._prove(lhs, rhs, registry, engine, stats)
        except BaseException as exc:
            stats["error"] = f"{type(exc).__name__}: {exc}"[:300]
            raise

    def _prove(self, lhs, rhs, registry, engine, stats) -> ProofChain:
        eng = engine if engine is not None else default_engine()
        goal = Integer(0)
        start: Expr = Sum(lhs, Neg(rhs))
        if lhs == rhs:
            chain = ProofChain()
            chain.append(
                ProofStep(
                    lhs,
                    rhs,
                    rule="reflexive",
                    justification="lhs and rhs are syntactically identical",
                )
            )
            stats.update(engine="reflexive", states_explored=0, solutions_found=1, solution_lengths=[1])
            return chain

        scorer = SCORERS[self._prefer]
        # a label: (cost, depth, state, parent label, step); labels[state]
        # holds the non-dominated labels reached so far
        start_label = (scorer.initial, 0, start, None, None)
        labels: Dict[Expr, List[tuple]] = {start: [start_label]}
        heap: List[tuple] = [(scorer.initial, 0, start_label)]
        seq = 1
        created = 1
        solutions: List[tuple] = []
        exhausted = False
        expanded: Dict[Expr, None] = {}

        def admit(state, label) -> bool:
            have = labels.setdefault(state, [])
            if any(_label_dominates(other, label) for other in have):
                return False
            have[:] = [o for o in have if not _label_dominates(label, o)]
            have.append(label)
            return True

        moves_cache: Dict[Expr, List[Tuple[Expr, ProofStep]]] = {}
        while heap:
            cost, _, label = heapq.heappop(heap)
            _, depth, state, _, _ = label
            if not any(other is label for other in labels.get(state, ())):
                continue  # dominated after it was queued
            if state == goal:
                solutions.append(label)
                if len(solutions) >= self._max_solutions:
                    break
                continue
            if solutions:
                # the frontier is past the best proof; keep only labels that
                # tie with it (non-dominated alternatives of equal cost)
                if cost > solutions[0][0]:
                    break
            if depth >= self._max_depth:
                continue
            moves = moves_cache.get(state)
            if moves is None:
                moves = moves_cache[state] = self._moves(eng, state, registry)
                expanded[state] = None
            for nxt, step in moves:
                new = (scorer.extend(cost, step), depth + 1, nxt, label, step)
                if not admit(nxt, new):
                    continue
                created += 1
                heapq.heappush(heap, (new[0], seq, new))
                seq += 1
                if created > self._max_states:
                    exhausted = True
                    break
            if exhausted:
                break
        optimal = not exhausted
        if not solutions and exhausted:
            # the label budget ran out: the best proof among the goal labels
            # already reached (no optimality claim), else the beam fallback
            solutions = sorted(labels.get(goal, ()), key=lambda lb: lb[0])[: self._max_solutions]

        stats.update(
            states_explored=len(expanded),
            labels_created=created,
            solutions_found=len(solutions),
            solution_lengths=sorted(lb[1] for lb in solutions),
            engine="label-setting",
            budget_exhausted=exhausted,
            optimal=bool(solutions) and optimal,
        )
        self.last_solutions = [self._path(lb) for lb in solutions]

        if solutions:
            best = self.last_solutions[0]
            stats["chosen_length"] = len(best)
            stats["chosen_cost"] = solutions[0][0]
            chain = ProofChain()
            chain.extend(best)
            on_closed(lhs, rhs, registry=registry, source="SearchStrategy", engine=eng, chain=chain)
            return chain

        if exhausted:
            beam_chain = self._beam(eng, start, goal, registry)
            if beam_chain is not None:
                stats["engine"] = "beam"
                stats["chosen_length"] = len(beam_chain.steps)
                self.last_solutions = [list(beam_chain.steps)]
                on_closed(lhs, rhs, registry=registry, source="SearchStrategy:beam", engine=eng, chain=beam_chain)
                return beam_chain

        raise ProofFailure(
            f"SearchStrategy found no proof of "
            f"{lhs._repr_inner()} == {rhs._repr_inner()} within "
            f"depth {self._max_depth} / {self._max_states} labels"
            + (" (beam fallback also failed)" if exhausted else "")
        )

    @staticmethod
    def _path(label) -> List[ProofStep]:
        steps: List[ProofStep] = []
        while label is not None and label[4] is not None:
            steps.append(label[4])
            label = label[3]
        steps.reverse()
        return steps

    # ---- beam fallback ---------------------------------------------- #

    def _beam(
        self,
        engine: ExpansionEngine,
        start: Expr,
        goal: Expr,
        registry: Optional[PropertyRegistry],
    ) -> Optional[ProofChain]:
        """Greedy beam search: keep the ``beam_width`` smallest states."""
        frontier: List[Tuple[Expr, List[ProofStep]]] = [(start, [])]
        seen = {start}
        for _ in range(self._max_depth * 2):
            candidates: List[Tuple[Expr, List[ProofStep]]] = []
            for state, steps in frontier:
                for nxt, step in self._moves(engine, state, registry):
                    if nxt == goal:
                        chain = ProofChain()
                        chain.extend(steps + [step])
                        return chain
                    if nxt in seen:
                        continue
                    seen.add(nxt)
                    candidates.append((nxt, steps + [step]))
            if not candidates:
                return None
            candidates.sort(key=lambda pair: _node_count(pair[0]))
            frontier = candidates[: self._beam_width]
        return None


# --------------------------------------------------------------------- #
# User-facing convenience                                                #
# --------------------------------------------------------------------- #


def prove(
    lhs: Expr,
    rhs: Expr,
    *,
    prefer: Optional[str] = None,
    registry: Optional[PropertyRegistry] = None,
    engine: Optional[ExpansionEngine] = None,
    **search_options,
) -> ProofChain:
    """Prove ``lhs == rhs``, optionally choosing among found proofs.

    ``prefer=None`` (default) uses the deterministic
    :class:`ExpandAndSimplify` — fast, single path. Passing
    ``prefer="shortest" | "readable" | "elementary"`` switches to
    :class:`SearchStrategy`, which explores alternative rule orders
    and returns an optimal proof under the chosen scorer within its
    depth / label budget. Extra keyword
    options are forwarded to :class:`SearchStrategy`.
    """
    if prefer is None:
        return ExpandAndSimplify().prove(
            lhs, rhs, registry=registry, engine=engine
        )
    return SearchStrategy(prefer=prefer, **search_options).prove(
        lhs, rhs, registry=registry, engine=engine
    )
