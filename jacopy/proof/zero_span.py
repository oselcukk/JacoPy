"""
THE combination of zero candidates (K-SAG F26-MEK item 4).

A builder that cannot normalize its goal ``node`` to ``0`` is often left
with a residual ``R`` (the engine normal form of ``node``) that IS zero
because of identities the engine does not rewrite by: instances of a
declared axiom, of a theorem, lifted and paired. The builder hands those
instances over as :class:`ZeroCandidate` records (``S_i = 0`` each) and
this module decides, once and for every builder, whether

    ``R + Σ c_i · NF(S_i) = 0``

has a solution with RATIONAL constants ``c_i``, and if so turns it into a
chain the kernel replays. Nothing here is a search heuristic: the system is
linear and is solved exactly (:class:`fractions.Fraction`, no floating
point), so the verdict does not depend on the order in which candidates are
tried, on how large an intermediate residual prints, or on the names the
caller chose. (It replaces three hand-written greedy loops that accepted a
candidate when the residual "got smaller" and stalled when two candidates
were needed together.)

Reading. A term is a summand of the normal form opened along the
multilinear positions (:func:`term_vector`: sums, negation, numeric
factors, both sides of a pairing, the arguments of an evaluation, the
argument of an action) and is keyed by
:func:`jacopy.core.order.structural_key` (α-invariant: binders are keyed
nameless; two terms that print alike are two unknowns).

Choice. When several combinations solve the system, the one supported on
the first independent candidates in the CALLER's order is taken (unique for
a fixed order). The caller builds its list by roles (which form, which
lift), never by names, so the choice does not move with a renaming. Only
candidates connected to the residual through shared terms are considered:
a candidate outside that component cannot contribute.

Trust. The linear algebra is not evidence. :func:`certify_zero_combination`
writes the chain from library producers only and THE kernel
(:func:`jacopy.proof.result.certify`) replays it:

1. ``node → R`` — the engine's recorded normalization;
2. ``R → Σ (−c_i)·S_i`` — a reduction record proved by
   :class:`~jacopy.proof.strategies.ExpandAndSimplify` over the caller's
   engine (this re-checks ``NF(R + Σ c_i S_i) = 0``: a wrong coefficient
   fails HERE, whatever the solver said), cited once at the root;
3. ``Σ (−c_i)·S_i → 0`` — every candidate's ``S_i = 0`` record cited by the
   engine where it occurs (one citation step per candidate), then
   simplification.

A candidate whose record does not replay (a hand-built axiom instance) is
cited with ``allow_legacy``: the verdict is then ``UNVERIFIED`` and the
reason names exactly those records. No solution: ``RESIDUAL`` with the
labels of the candidates that were considered and the terms no combination
of them explains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum, library_numeral

ZERO = Fraction(0)

__all__ = [
    "SpanSolution",
    "ZeroCandidate",
    "certify_zero_combination",
    "prove_zero_by_span",
    "scaled",
    "solve_columns",
    "solve_zero_span",
    "term_vector",
]


# --------------------------------------------------------------------- #
# terms                                                                 #
# --------------------------------------------------------------------- #


def _numeral(x: Expr) -> Optional[Fraction]:
    if type(x) is Integer:
        return Fraction(x.value)
    if type(x) is Rational:
        return Fraction(x.p, x.q)
    return None


def _opened(expr: Expr) -> Optional[List[Tuple[Expr, Fraction]]]:
    """One multilinear opening of ``expr``: ``[(part, factor)]`` with
    ``expr = Σ factor·part``, or ``None`` when ``expr`` is a term."""
    from jacopy.algebra.derivation import Act
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    one = Fraction(1)
    if isinstance(expr, Sum):
        return [(c, one) for c in expr.children]
    if isinstance(expr, Neg):
        return [(expr.arg, -one)]
    if isinstance(expr, Product) and expr.children:
        kids = expr.children
        num = _numeral(kids[0])
        if num is not None and num != 0 and len(kids) > 1:
            rest = kids[1:]
            return [(rest[0] if len(rest) == 1 else Product(*rest), num)]
        if num is not None:
            # a product the engine KEPT with the factor 0 (the typed zero
            # judgment did not drop it: ``0·u`` with ``u`` undefined or
            # ill-typed) is a term of its own, never coefficient 0
            return None
        for k, c in enumerate(kids):
            if isinstance(c, Sum):
                return [(Product(*kids[:k], t, *kids[k + 1:]), one) for t in c.children]
            if isinstance(c, Neg):
                return [(Product(*kids[:k], c.arg, *kids[k + 1:]), -one)]
        return None
    if isinstance(expr, Pairing):
        for side, rebuild in ((expr.X, lambda t: Pairing(expr.alpha, t)), (expr.alpha, lambda t: Pairing(t, expr.X))):
            if isinstance(side, Sum):
                return [(rebuild(t), one) for t in side.children]
            if isinstance(side, Neg):
                return [(rebuild(side.arg), -one)]
        return None
    if isinstance(expr, MultiEval):
        for k, sl in enumerate(expr.args):
            if isinstance(sl, Neg):
                return [(expr.with_args(*(expr.args[:k] + (sl.arg,) + expr.args[k + 1:])), -one)]
            if isinstance(sl, Sum):
                return [(expr.with_args(*(expr.args[:k] + (t,) + expr.args[k + 1:])), one) for t in sl.children]
        return None
    if isinstance(expr, Act):
        if isinstance(expr.arg, Sum):
            return [(Act(expr.op, t), one) for t in expr.arg.children]
        if isinstance(expr.arg, Neg):
            return [(Act(expr.op, expr.arg.arg), -one)]
        return None
    return None


def term_vector(expr: Expr, acc: Optional[Dict] = None, coeff: Fraction = Fraction(1)) -> Dict[tuple, Fraction]:
    """The terms of ``expr`` with their rational coefficients, keyed by
    :func:`~jacopy.core.order.structural_key` (module docstring; adds into
    ``acc`` when given). A term whose coefficients cancel is kept with
    coefficient 0; :func:`solve_zero_span` drops zeros."""
    from jacopy.core.order import structural_key

    if acc is None:
        acc = {}
    work = [(expr, coeff)]
    while work:
        e, c = work.pop()
        # the library's numeral 0 only: a zero of any other kind (a kept
        # ``0·u``, a caller's node) is read as a term
        if library_numeral(e) and e == Integer(0):
            continue
        parts = _opened(e)
        if parts is None:
            k = structural_key(e)
            acc[k] = acc.get(k, ZERO) + c
            continue
        # keep the reading order of the summands (left to right)
        work.extend((p, c * f) for p, f in reversed(parts))
    return acc


def _clean(v: Dict) -> Dict:
    return {k: x for k, x in v.items() if x != 0}


def scaled(c: Fraction, e: Expr) -> Expr:
    """``c·e`` written with library nodes (``e``, ``−e``, ``n·e``, ``(p/q)·e``)."""
    if c == 1:
        return e
    if c == -1:
        return Neg(e)
    n_, d_ = c.numerator, c.denominator
    base = e if n_ > 0 else Neg(e)
    ce = Integer(abs(n_)) if d_ == 1 else Rational(abs(n_), d_)
    return Product(ce, base)


# --------------------------------------------------------------------- #
# the exact solve                                                       #
# --------------------------------------------------------------------- #


def _axpy(v: Dict, a: Fraction, w: Dict) -> None:
    """``v += a·w`` in place, dropping zeros."""
    for k, x in w.items():
        y = v.get(k, ZERO) + a * x
        if y == 0:
            v.pop(k, None)
        else:
            v[k] = y


class _Echelon:
    """Incremental echelon basis of the column space; every basis vector
    remembers its combination of the original columns."""

    def __init__(self) -> None:
        self.vecs: List[Dict] = []
        self.piv: Dict = {}
        self.comb: List[Dict[int, Fraction]] = []

    def reduce(self, v: Dict) -> Tuple[Dict, Dict[int, Fraction]]:
        """``(remainder, combination of original columns)`` with
        ``v = remainder + Σ comb[j]·column_j``."""
        v = dict(v)
        comb: Dict[int, Fraction] = {}
        while True:
            hit = next((k for k in v if k in self.piv), None)
            if hit is None:
                return v, comb
            i = self.piv[hit]
            a = v[hit]
            _axpy(v, -a, self.vecs[i])
            _axpy(comb, a, self.comb[i])

    def add(self, j: int, col: Dict) -> bool:
        rem, comb = self.reduce(col)
        if not rem:
            return False
        pk = min(rem)  # any pivot will do; the solution does not depend on it (module docstring)
        a = rem[pk]
        self.vecs.append({k: x / a for k, x in rem.items()})
        c = {m: -x / a for m, x in comb.items()}
        c[j] = c.get(j, ZERO) + 1 / a
        self.comb.append(_clean(c))
        self.piv[pk] = len(self.vecs) - 1
        return True


def _component(cols: Sequence[Dict], target: Dict) -> List[int]:
    """The columns connected to ``target``'s terms through shared terms."""
    by_key: Dict = {}
    for j, col in enumerate(cols):
        for k in col:
            by_key.setdefault(k, []).append(j)
    seen_k, seen_j, stack = set(target), set(), list(target)
    while stack:
        k = stack.pop()
        for j in by_key.get(k, ()):
            if j not in seen_j:
                seen_j.add(j)
                for k2 in cols[j]:
                    if k2 not in seen_k:
                        seen_k.add(k2)
                        stack.append(k2)
    return sorted(seen_j)


def solve_columns(cols: Sequence[Dict], target: Dict) -> Tuple[Optional[Dict[int, Fraction]], Dict, int, List[int]]:
    """Exact solve of ``Σ x_j·cols[j] = target`` over ℚ (term vectors):
    ``(x or None, remainder, rank, considered)``. ``x`` is supported on the
    first independent columns, in the given order, of the component of
    ``target``; ``remainder`` is what no combination explains (empty when
    solved)."""
    cols = [_clean(c) for c in cols]
    target = _clean(target)
    comp = _component(cols, target)
    basis = _Echelon()
    for j in comp:
        basis.add(j, cols[j])
    rem, comb = basis.reduce(target)
    if rem:
        return None, rem, len(basis.vecs), comp
    return _clean(comb), {}, len(basis.vecs), comp


# --------------------------------------------------------------------- #
# candidates and the solution                                           #
# --------------------------------------------------------------------- #


@dataclass(frozen=True, eq=False)
class ZeroCandidate:
    """One zero the caller offers: ``expr = 0``.

    * ``label`` — the caller's name for it, built from ROLES (family, lift,
      which operands), shown in reports;
    * ``expr`` — the instance ``S`` (its record's ``lhs``; cited where it
      occurs in the combination);
    * ``normal_form`` — ``NF(S)`` under the caller's engine (the column);
    * ``record`` — the ``S = 0`` :class:`~jacopy.proof.theorems.Theorem`, or
      a callable building it on first use;
    * ``legacy`` — the record does not replay (a hand-built instance): it is
      cited with ``allow_legacy`` and makes the verdict ``UNVERIFIED``.
    """

    label: str
    expr: Expr
    normal_form: Expr
    record: Union[object, Callable[[], object]]
    legacy: bool = False
    _cache: dict = field(init=False, default_factory=dict, repr=False)

    @property
    def theorem(self):
        if "t" not in self._cache:
            rec = self.record
            self._cache["t"] = rec() if callable(rec) else rec
        return self._cache["t"]


@dataclass(frozen=True)
class SpanSolution:
    """The solve of ``R + Σ c_i·NF(S_i) = 0``.

    ``closes`` — a solution exists; ``coefficients`` — ``(c_i, candidate)``
    in the caller's order, nonzero only; ``remainder`` — the terms of ``R``
    no combination explains, reduced (empty when it closes; a report: which
    terms are left depends on the elimination, not a canonical object);
    ``rank`` — rank of the considered columns; ``considered`` — the
    candidates connected to ``R``."""

    closes: bool
    coefficients: Tuple[Tuple[Fraction, ZeroCandidate], ...]
    remainder: Dict
    rank: int
    considered: Tuple[ZeroCandidate, ...]

    def combination(self) -> Expr:
        """``Σ (−c_i)·S_i`` — what ``R`` equals (the instances unnormalized,
        so each record is cited where it occurs)."""
        if not self.coefficients:
            return Integer(0)
        parts = [scaled(-c, cand.expr) for c, cand in self.coefficients]
        return parts[0] if len(parts) == 1 else Sum(*parts)

    def describe(self) -> str:
        if self.closes:
            return "; ".join(f"{c}·[{cand.label}]" for c, cand in self.coefficients) or "(the residual is 0)"
        shown = ", ".join(cand.label for cand in self.considered[:8])
        more = f", … ({len(self.considered)} in all)" if len(self.considered) > 8 else ""
        return (f"no rational combination of the {len(self.considered)} candidate(s) connected to the residual "
                f"explains it (rank {self.rank}; {len(self.remainder)} term(s) left); considered: "
                f"{shown or 'none'}{more}")


def solve_zero_span(residual: Expr, candidates: Sequence[ZeroCandidate]) -> SpanSolution:
    """Solve ``residual + Σ c_i·NF(S_i) = 0`` exactly (module docstring).
    Pure: no engine, never raises on an unsolvable system."""
    target = _clean(term_vector(residual))
    cols = [term_vector(c.normal_form) for c in candidates]
    x, rem, rank, comp = solve_columns(cols, target)
    considered = tuple(candidates[j] for j in comp)
    if x is None:
        return SpanSolution(False, (), rem, rank, considered)
    coeffs = tuple((-x[j], candidates[j]) for j in sorted(x))
    return SpanSolution(True, coeffs, {}, rank, considered)


# --------------------------------------------------------------------- #
# the chain                                                             #
# --------------------------------------------------------------------- #


def _default_citing_rules(engine) -> list:
    """The declarations of the caller's engine (rules of role
    ``assumption``): a cited record that rests on a declaration is citable
    only where the declaration is present."""
    from jacopy.proof.expansion import effective_role

    return [r for r in getattr(engine, "definitions", ()) if effective_role(r) == "assumption"]


def _slot_zero_rules() -> list:
    from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition

    return [SlotZeroDefinition()]


def certify_zero_combination(
    node: Expr,
    terms: Sequence[Tuple[Fraction, ZeroCandidate]],
    *,
    engine,
    registry=None,
    citing_rules: Optional[Sequence] = None,
    max_steps: int = 20000,
    normal_form=None,
    normalize_first: bool = True,
    oracle_kw=None,
    theorem=None,
):
    """THE kernel's verdict on ``node = 0`` from the claim
    ``NF(node) + Σ c_i·NF(S_i) = 0`` (``terms`` = ``(c_i, candidate)``), as a
    chain of library steps (module docstring, Trust). Nothing in ``terms``
    is trusted: a combination the engine does not verify is a ``RESIDUAL``
    whose reason says so. ``normal_form``: the engine's recorded
    :class:`~jacopy.proof.normalize.NormalForm` of ``node`` when the caller
    already has it (its chain is replayed like any other).
    ``normalize_first=False``: no recorded normalization; the reduction
    record proves ``node = Σ (−c_i)·S_i`` itself (one engine run on the
    difference instead of two; the first step of the chain rewrites
    ``node``)."""
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.legs import leg_failed
    from jacopy.proof.normalize import normalize
    from jacopy.proof.registry_facts import registry_context
    from jacopy.proof.result import Goal, ProofResult, certified_chain, certify, prove
    from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure
    from jacopy.proof.theorems import Theorem, TheoremDefinition

    goal = Goal(node, Integer(0))
    for c, cand in terms:
        if not isinstance(c, Fraction) or c == 0:
            raise ProofFailure(f"zero combination: coefficient {c!r} is not a nonzero rational")
        if not isinstance(cand, ZeroCandidate):
            raise ProofFailure("zero combination: a term is not a ZeroCandidate")
    if not normalize_first:
        residual, steps = node, []
    else:
        if normal_form is None:
            normal_form = normalize(engine, node, registry, rounds=10, max_steps=1024, record=True, whole_steps=True)
        if not normal_form.converged:
            return ProofResult(goal=goal, status="BUDGET", residual=normal_form.expr,
                               chain=ProofChain(list(normal_form.chain)),
                               reason="zero combination: the normalization of the goal did not reach a fixpoint")
        residual = normal_form.expr
        steps = list(normal_form.chain)
    if not terms:
        if residual == Integer(0):
            return certify(goal, ProofChain(steps), registry=registry, theorem=theorem)
        return ProofResult(goal=goal, status="RESIDUAL", residual=residual, chain=ProofChain(steps),
                           reason="zero combination: no candidate term, and the normal form is not 0")
    combination = Sum(*(scaled(-c, cand.expr) for c, cand in terms)) if len(terms) > 1 \
        else scaled(-terms[0][0], terms[0][1].expr)
    declared = list(_default_citing_rules(engine) if citing_rules is None else citing_rules)
    labels = "; ".join(f"{c}·[{cand.label}]" for c, cand in terms)
    try:
        chain = certified_chain(ExpandAndSimplify(), residual, combination, registry=registry, engine=engine,
                                max_steps=max_steps, what="the zero-combination reduction")
    except ProofFailure as exc:
        return ProofResult(goal=goal, status="RESIDUAL", residual=residual, chain=ProofChain(steps),
                           reason=("zero combination: the engine does not verify NF(goal) = Σ (−c_i)·S_i for "
                                   f"{labels[:400]} ({' '.join(str(exc).split())[:200]})"))
    reduction = Theorem(
        name="zero combination: the residual as the combination of the candidates",
        statement=f"{residual._repr_inner()[:160]} = {combination._repr_inner()[:160]}",
        lhs=residual, rhs=combination, proof=chain,
    ).with_structural_requires(registry)
    if residual != combination:
        once = ExpansionEngine([TheoremDefinition(reduction, allow_legacy=reduction.legacy)] + declared
                               + _slot_zero_rules(), registry=registry)
        with registry_context(registry):
            after, step = once.expand_once(residual)
        if step is None or after != combination or step.before != residual:
            raise ProofFailure(
                "zero combination: the reduction is not citable at the root"
                + ("; " + "; ".join(once.assembly_report[:3]) if once.assembly_report else ""))
        steps.append(step)
    records, seen = [], set()
    for _, cand in terms:
        if id(cand) in seen:
            continue
        seen.add(id(cand))
        records.append(TheoremDefinition(cand.theorem, allow_legacy=cand.legacy, unverified=cand.legacy))
    final = ExpansionEngine(records + declared + _slot_zero_rules(), registry=registry)
    result = prove(combination, Integer(0), engine=final, registry=registry, max_steps=max_steps)
    if result.status not in ("CLOSED", "UNVERIFIED"):
        leg = ("zero combination (" + labels[:300] + ": the cited candidate records"
               + ("; " + "; ".join(final.assembly_report[:3]) if final.assembly_report else "") + ")")
        return leg_failed(goal, leg, result)
    return certify(goal, ProofChain(steps + list(result.chain.steps)), registry=registry, max_steps=max_steps,
                   engine=final, oracle_kw=oracle_kw, theorem=theorem)


def prove_zero_by_span(
    node: Expr,
    candidates: Sequence[ZeroCandidate],
    *,
    engine,
    registry=None,
    citing_rules: Optional[Sequence] = None,
    max_steps: int = 20000,
    oracle_kw=None,
):
    """``node = 0`` from the caller's zero candidates: normalize ``node``
    (recorded), solve ``R + Σ c_i·NF(S_i) = 0`` exactly
    (:func:`solve_zero_span`) and hand the solution to
    :func:`certify_zero_combination`. Returns ``(result, solution)``:
    ``result`` is THE kernel's :class:`~jacopy.proof.result.ProofResult`
    (``RESIDUAL`` when no combination exists, the reason naming the
    candidates considered); ``solution`` the :class:`SpanSolution` (the
    coefficients a builder records, or the report)."""
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.normalize import normalize
    from jacopy.proof.result import Goal, ProofResult

    nf = normalize(engine, node, registry, rounds=10, max_steps=1024, record=True, whole_steps=True)
    goal = Goal(node, Integer(0))
    if not nf.converged:
        return (ProofResult(goal=goal, status="BUDGET", residual=nf.expr, chain=ProofChain(list(nf.chain)),
                            reason="zero combination: the normalization of the goal did not reach a fixpoint"),
                SpanSolution(False, (), {}, 0, ()))
    from jacopy.proof.strategies import ProofFailure

    candidates, dropped = list(candidates), []
    while True:
        solution = solve_zero_span(nf.expr, candidates)
        if not solution.closes:
            break
        # a record built on first use (a derived instance) that the derivation
        # does not reach is DROPPED and the system solved again without it —
        # never replaced by a hand-built record (K-SAG F26 MEK-instance)
        failed = []
        for _c, cand in solution.coefficients:
            try:
                cand.theorem
            except ProofFailure as exc:
                failed.append((cand, " ".join(str(exc).split())[:160]))
        if not failed:
            break
        dropped.extend(failed)
        gone = {id(c) for c, _ in failed}
        candidates = [c for c in candidates if id(c) not in gone]
    lost = ("; candidate(s) whose record could not be derived, dropped: "
            + "; ".join(f"[{c.label}] {why}" for c, why in dropped[:4])
            + (f" … ({len(dropped)} in all)" if len(dropped) > 4 else "")) if dropped else ""
    if not solution.closes:
        return (ProofResult(goal=goal, status="RESIDUAL", residual=nf.expr, chain=ProofChain(list(nf.chain)),
                            reason="zero combination: " + solution.describe() + lost), solution)
    result = certify_zero_combination(node, solution.coefficients, engine=engine, registry=registry,
                                      citing_rules=citing_rules, max_steps=max_steps, normal_form=nf,
                                      oracle_kw=oracle_kw)
    return result, solution
