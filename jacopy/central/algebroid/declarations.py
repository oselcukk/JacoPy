"""
Declared-axiom rules of the algebroid hierarchy.

Each atomic declaration of :data:`~jacopy.central.algebroid.context.DECLARATIONS`
maps to one engine rule, registered **per algebroid instance and only
when declared** — the mechanized form of "I am working in an
almost-Leibniz / local / pre-Leibniz / Leibniz algebroid". Undeclared
axioms simply have no rule: the shapes they govern stay inert and
proofs that need them fail with an honest residual.

The rules (papers: B = Çatal-Özer, Dereli & Doğan, arXiv:2210.00548;
MC = Dereli & Doğan, arXiv:2006.05957; each rule's ``source``
attribute carries the structured citation):

* ``right-leibniz`` [B (4.4) / MC (3.10)]:
  ``[u, fv]_E → ρ(u)(f)·v + f·[u, v]_E``.
* ``left-leibniz`` [MC (3.11)]:
  ``[fu, v]_E → −ρ(v)(f)·u + f·[u, v]_E + L(Df, u, v)`` — introduces
  the (still opaque) locality term; the locality structure itself is
  provided by :mod:`jacopy.central.algebroid.locality`.
* ``anchor-morphism`` [B (4.5) / MC (3.19)]:
  ``ρ([u, v]_E) → [ρ(u), ρ(v)]_Lie``.
* ``jacobi`` (Leibniz-Jacobi, [B (4.6)]): carried by the
  **Jacobiator node** — ``J^E(u,v,w) → 0``. A naive bracket-level
  rewrite ``[u,[v,w]] → [[u,v],w] + [v,[u,w]]`` would not terminate
  (it reproduces its own shape), so the declaration rewrites the
  defect operator instead; the node's definitional expansion
  (:class:`~jacopy.central.algebroid.operators.JacobiatorExpansionDefinition`)
  is registered at LOWER precedence, so with the declaration on, the
  vanishing wins.

Every declared-rule ``ProofStep`` carries the rule name including the
algebroid and the axiom (``"right-Leibniz (E): …"``) — a closed
proof's step list is therefore also its exact assumption record.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.bibliography import cite
from jacopy.core.order import precedes
from jacopy.core.expr import Expr, FactorContext, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidBracket,
    AnchoredVF,
    EMetric,
    locality_term,
    owned_by,
)
from jacopy.central.algebroid.operators import Jacobiator


def _scalar_split(expr: Expr, registry, *, passes) -> Optional[tuple]:
    """``(f, rest)`` when ``expr = f · rest`` with a pullable leading
    factor (THE scalar_split: a zero stays in the slot), else ``None``;
    ``passes``: what the pulled factor passes outside ``expr``."""
    from jacopy.central.calculus.scalars import scalar_split

    return scalar_split(expr, registry, passes=passes)


def _typed_site(expr, registry=None) -> bool:
    """THE positive-typing question (:func:`jacopy.proof.kernel.extensionality.typed_site`)
    in the rule's registry, else the proof context's."""
    from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

    return typed_site(expr, registry)


class RightLeibnizDeclaration(Definition):
    """``[u, fv]_E → ρ(u)(f)·v + f·[u, v]_E`` (declared axiom)."""

    role = "assumption"  # a declared axiom, not a definition
    source = (
        cite("DereliDogan2020", "Definition 3.4, Eq. (3.10)"),
        cite("CatalOzerDereliDogan2022", "Definition 4.1, Eq. (4.4)"),
    )

    anchor = AlgebroidBracket

    def __init__(
        self, alg: Algebroid, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._alg = alg
        self.owner = alg
        self._registry = registry
        self.name = f"right-Leibniz ({alg.name}): [u, fv] = ρ(u)(f)v + f[u,v]"

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, AlgebroidBracket)
            and owned_by(self._alg, expr)  # THE ownership test (carrier, not name)
            and _typed_site(expr, self._registry)  # its operands SHOWN to be sections of the structure (F25G T2a K1)
            and self._split(expr.v) is not None
        )

    def _split(self, slot: Expr):
        """THE pull-out of the leading function, which then passes ``u`` and
        the bracket (``f·[u, v]``): THE order judgment's question for a passed
        factor (:func:`~jacopy.central.calculus.scalars.order_passable`; K-SAG
        F26-KO r5 item 1). The declared axiom speaks of commuting functions:
        a factor the judgment does not pass is outside its hypothesis."""
        from jacopy.central.calculus.scalars import order_passable

        # the slot's pull (the passes of ``f·[u, v]`` are THE order judgment's order_passable here: a
        # Leibniz rule; nothing else outside the slot is passed by the split)
        split = _scalar_split(slot, self._registry, passes=())
        return split if split is not None and order_passable(split[0], self._registry).admits else None

    def rewrite(self, expr: Expr) -> Expr:
        f, v = self._split(expr.v)
        u = expr.u
        return Sum(
            Product(Act(self._alg.anchor(u), f), v),
            Product(f, expr.with_slots(u, v)),
        )


class LeftLeibnizDeclaration(Definition):
    """``[fu, v]_E → −ρ(v)(f)·u + f·[u, v]_E + L(Df, u, v)``
    (declared axiom; the locality term stays opaque here)."""

    role = "assumption"  # a declared axiom, not a definition
    source = cite("DereliDogan2020", "Definition 3.5, Eq. (3.11)")

    anchor = AlgebroidBracket

    def __init__(
        self, alg: Algebroid, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._alg = alg
        self.owner = alg
        self._registry = registry
        self.name = (
            f"left-Leibniz ({alg.name}): "
            "[fu, v] = −ρ(v)(f)u + f[u,v] + L(Df,u,v)"
        )

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, AlgebroidBracket)
            and owned_by(self._alg, expr)  # THE ownership test (carrier, not name)
            and _typed_site(expr, self._registry)  # positive typing (F25G T2a K1)
            and self._split(expr.u) is not None
        )

    def _split(self, slot: Expr):
        """THE pull-out of the leading function, which then passes the
        bracket (``f·[u, v]``, ``ρ(v)(f)``): THE order judgment's question for
        a passed factor (:func:`~jacopy.central.calculus.scalars.order_passable`;
        K-SAG F26-KO r5 item 1). The declared axiom speaks of commuting
        functions: a factor the judgment does not pass is outside its
        hypothesis."""
        from jacopy.central.calculus.scalars import order_passable

        split = _scalar_split(slot, self._registry, passes=())  # the pass: order_passable (a Leibniz rule)
        return split if split is not None and order_passable(split[0], self._registry).admits else None

    def rewrite(self, expr: Expr) -> Expr:
        f, u = self._split(expr.u)
        v = expr.v
        return Sum(
            Neg(Product(Act(self._alg.anchor(v), f), u)),
            Product(f, expr.with_slots(u, v)),
            locality_term(self._alg, f, u, v),
        )


class AnchorMorphismDeclaration(Definition):
    """``ρ([u, v]_E) → [ρ(u), ρ(v)]_Lie`` (declared axiom — the
    "pre" property; PROVABLE from right-Leibniz + Jacobi, which is the
    anchor-morphism theorem)."""

    role = "assumption"  # a declared axiom, not a definition
    source = (
        cite("DereliDogan2020", "Eq. (3.19), Definition 3.8"),
        cite("CatalOzerDereliDogan2022", "Definition 4.1, Eq. (4.5)"),
    )

    anchor = AnchoredVF

    def __init__(self, alg: Algebroid, registry: Optional[PropertyRegistry] = None) -> None:
        self._alg = alg
        self._registry = registry  # THE typing's registry for the positive site check (F25G)
        self.owner = alg
        self.name = f"anchor morphism ({alg.name}): ρ([u,v]) = [ρ(u), ρ(v)]"

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, AnchoredVF)
            and owned_by(self._alg, expr)  # carrier AND anchor (A-1 gate 2 round 10)
            and isinstance(expr.section, AlgebroidBracket)
            and owned_by(self._alg, expr.section)
            and _typed_site(expr, self._registry) and _typed_site(expr.section, self._registry)  # positive typing (F25G T2a K1)
        )


    def rewrite(self, expr: Expr) -> Expr:
        br = expr.section
        return LieBracketVF(
            self._alg.anchor(br.u), self._alg.anchor(br.v)
        )


class JacobiDeclaration(Definition):
    """``J^E(u, v, w) → 0`` (declared Leibniz-Jacobi identity, carried
    by the Jacobiator node)."""

    role = "assumption"  # a declared axiom, not a definition
    source = (
        cite("CatalOzerDereliDogan2022", "Definition 4.1, Eq. (4.6)"),
        cite("DereliDogan2020", "Eq. (3.20)"),
    )

    anchor = Jacobiator

    def __init__(self, alg: Algebroid, registry: Optional[PropertyRegistry] = None) -> None:
        self._alg = alg
        self._registry = registry  # THE typing's registry for the positive site check (F25G)
        self.owner = alg
        self.name = f"Leibniz-Jacobi ({alg.name}): J(u,v,w) = 0"

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Jacobiator)
            and owned_by(self._alg, expr)  # THE ownership test (carrier, not name)
            and _typed_site(expr, self._registry)  # J(u, v, w) of SECTIONS (positive typing, F25G T2a K1)
        )


    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Integer

        return Integer(0)


class AntisymmetryDeclaration(Definition):
    """``[v, u]_E → −[u, v]_E`` (canonical slot order) and
    ``[u, u]_E → 0`` — the declared antisymmetry axiom that turns a
    Leibniz bracket into a Lie(-algebroid) bracket. The algebroid
    counterpart of the tangent layer's bracket-orientation rule;
    unlike the metric symmetric-part axiom the swap carries no
    correction term, so the plain orientation rewrite terminates.
    Fires on plain section slots only — linearity/Leibniz splits keep
    precedence via registration order."""

    role = "assumption"  # a declared axiom, not a definition
    source = cite("DereliDogan2020", "Definition 3.15")

    anchor = AlgebroidBracket

    def __init__(self, alg: Algebroid, registry: Optional[PropertyRegistry] = None) -> None:
        self._alg = alg
        self._registry = registry  # THE typing's registry for the positive site check (F25G)
        self.owner = alg
        self.name = (
            f"antisymmetry ({alg.name}): [v,u] = −[u,v], [u,u] = 0"
        )

    def _plain(self, slot: Expr) -> bool:
        return not (
            isinstance(slot, (Sum, Neg, Product)) or slot == Integer(0)
        )

    def matches(self, expr: Expr) -> bool:
        if not (
            isinstance(expr, AlgebroidBracket)
            and owned_by(self._alg, expr)  # THE ownership test (carrier, not name)
            and _typed_site(expr, self._registry)  # positive typing (F25G T2a K1)
        ):
            return False
        if self._composite_left(expr):
            return True
        if not (self._plain(expr.u) and self._plain(expr.v)):
            return False
        if expr.u != expr.v:
            # two different slots: the canonical order is the structural order
            return precedes(expr.v, expr.u)
        return self._canonical(expr) is not None

    def _composite_left(self, expr: Expr) -> bool:
        """The same axiom at a COMPOSITE left slot: ``[f·u, v] → −[v, f·u]``
        (a function multiple left, a plain right) — so the right-Leibniz
        rule opens the swapped bracket and the left Leibniz
        ``[f·u, v] = f[u,v] − ρ(v)(f)·u`` of a Lie algebroid follows
        (K-SAG F25G4 K3d M-1; the courant layer's skew swap at a composite
        slot is the same site). Terminating: the swapped bracket has a
        plain left slot and a composite right one, where the swap never
        fires."""
        from jacopy.central.calculus.scalars import scalar_split

        return (
            isinstance(expr.u, Product)
            and self._plain(expr.v)
            # a shape test: the swap moves no factor (the declared alternation), nothing is pulled
            and scalar_split(expr.u, self._registry, passes=()) is not None
        )

    def _canonical(self, expr: Expr):
        """THE canonical slot order of the declared alternating symmetry
        (:func:`jacopy.algorithms.symmetry_canon.canonical_slots`): ``None``
        when already canonical (or the zero is not admitted), else the
        rewrite. ``[u, u]_E = 0`` only for ``u`` a defined section of this
        algebroid's bundle (K-SAG F25, T1-S2)."""
        from jacopy.algorithms.symmetry_canon import ZERO, canonical_slots
        from jacopy.core.symmetry import SlotSymmetry

        r = canonical_slots((expr.u, expr.v), SlotSymmetry("alternating", 2),
                            item_slot=("section", self._alg.bundle), registry=self._registry)
        if r is None:
            return None
        if r == ZERO:
            return Integer(0)
        sign, (u, v) = r
        if sign == 1:
            return None
        # the node's own identity (K-SAG F25 lane K: never rebuilt from the name)
        return Neg(expr.with_slots(u, v))

    def rewrite(self, expr: Expr) -> Expr:
        if self._composite_left(expr):
            return Neg(expr.with_slots(expr.v, expr.u))
        out = self._canonical(expr)
        return expr if out is None else out


class MetricInvarianceDeclaration(Definition):
    """``ρ(u)(g(v, w)) → g([u,v], w) + g(v, [u,w])`` (declared axiom
    C1 [B (4.10)] — the metric-compatibility of the bracket)."""

    role = "assumption"  # a declared axiom, not a definition
    source = cite("CatalOzerDereliDogan2022", "Definition 4.3, Eq. (4.10)")

    anchor = Act

    def __init__(self, alg: Algebroid, registry: Optional[PropertyRegistry] = None) -> None:
        self._alg = alg
        self._registry = registry  # THE typing's registry for the positive site check (F25G)
        self.owner = alg
        self.name = (
            f"metric invariance ({alg.name}): "
            "ρ(u)(g(v,w)) = g([u,v],w) + g(v,[u,w])"
        )

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, AnchoredVF)
            and owned_by(self._alg, expr.op)  # the structure's own anchor (carrier + anchor)
            and isinstance(expr.arg, EMetric)
            and owned_by(self._alg, expr.arg)  # its own metric g (carrier, metric name, structure; T2a-S2)
            and _typed_site(expr, self._registry) and _typed_site(expr.arg, self._registry)  # positive typing (F25G T2a K1)
        )


    def rewrite(self, expr: Expr) -> Expr:
        u = expr.op.section
        v, w = expr.arg.u, expr.arg.v
        g = self._alg.metric
        br = self._alg.bracket
        return Sum(g(br(u, v), w), g(v, br(u, w)))


class SymmetricPartDeclaration(Definition):
    """The symmetric-part axiom C2 [B Definitions 4.2–4.3, Eqs. (4.7)/(4.9)]:
    ``[u,v]_E + [v,u]_E = g⁻¹D g(u,v)``, applied in the COLLECTION
    direction: a same-signed pair ``±([u,v] … [v,u])`` inside a sum is
    replaced by ``±g⁻¹D g(u,v)``.

    The single-bracket swap orientation ``[v,u] → −[u,v] + g⁻¹Dg(u,v)``
    is deliberately NOT used: together with metric invariance (C1),
    the sharp evaluation and the coboundary pairing it forms a genuine
    rewrite cycle (``ρ(w)(g(u,v)) → … → ρ(v)(g(u,w)) → … →
    ρ(w)(g(u,v))``), so the system would not terminate. Collection is
    strictly decreasing and closes every equation-form use of C2.

    Two collection shapes, both up to a common cofactor tuple
    (ℝ-bilinearity of the axiom instance):

    * pair: ``c·[a,b] + c·[b,a] → c·g⁻¹D g(a,b)``,
    * equal-slot summand: ``c·[u,u] → ½c·g⁻¹D g(u,u)`` — safe as a
      SUM-TERM rule where the bracket-anchored version would cycle
      with C1: C1's output puts ``[u,u]`` inside EMetric slots, never
      as a section-level summand, so the loop path cannot re-fire it.
    """

    role = "assumption"  # a declared axiom, not a definition
    source = (
        cite("CatalOzerDereliDogan2022", "Definition 4.2, Eq. (4.7)"),
        cite("CatalOzerDereliDogan2022", "Definition 4.3, Eq. (4.9)"),
        cite("DereliDogan2020", "Definition 4.1, Eq. (4.1)"),
    )

    anchor = Sum

    def __init__(self, alg: Algebroid, registry: Optional[PropertyRegistry] = None) -> None:
        self._alg = alg
        self._registry = registry  # THE typing's registry for the positive site check (F25G)
        self.owner = alg
        self.name = (
            f"symmetric part ({alg.name}): [u,v] + [v,u] = g⁻¹D g(u,v)"
        )

    def _signed_bracket(self, term: Expr):
        """``(sign, context, bracket)`` for ``±(c₁·…·[a,b]_E·…)``
        terms carrying exactly one bracket of this algebroid as a
        factor, else ``None``; ``context`` is the ORDERED rest of the
        product around the bracket (:class:`~jacopy.core.expr.FactorContext`,
        empty for a bare bracket). Pairs with the same context collect by
        ℝ-bilinearity: ``c·[a,b]·d + c·[b,a]·d = c·g⁻¹D g(a,b)·d`` — never
        up to a reordering of the cofactors, which may carry Koszul signs
        (K-SAG F25-R, T2a S3: ``h·k·[a,b] + k·h·[b,a]`` for odd ``h, k``
        is ``h·k·([a,b] − [b,a])``)."""
        sign = 1
        core = term
        if isinstance(core, Neg):
            sign = -1
            core = core.arg
        if (
            isinstance(core, AlgebroidBracket)
            and owned_by(self._alg, core)  # THE ownership test (carrier, not name)
        ):
            return sign, FactorContext(), core
        if isinstance(core, Product):
            brackets = [
                (k, c)
                for k, c in enumerate(core.children)
                if isinstance(c, AlgebroidBracket)
                and owned_by(self._alg, c)
            ]
            if len(brackets) == 1:
                k, br = brackets[0]
                return sign, FactorContext.around(core.children, k), br
        return None

    def _find_collection(self, expr: Sum):
        """``(indices, sign, context, bracket, half)`` for the first
        collectable shape: a transposed same-sign same-context pair,
        else an equal-slot summand (``half=True``)."""
        terms = expr.children
        singleton = None
        for i, ti in enumerate(terms):
            si = self._signed_bracket(ti)
            if si is None:
                continue
            sign_i, co_i, br_i = si
            for j in range(i + 1, len(terms)):
                sj = self._signed_bracket(terms[j])
                if sj is None:
                    continue
                sign_j, co_j, br_j = sj
                if (
                    sign_i == sign_j
                    and br_i.u == br_j.v
                    and br_i.v == br_j.u
                    and co_i == co_j  # the same ORDERED context
                ):
                    return (i, j), sign_i, co_i, br_i, False
            if singleton is None and br_i.u == br_i.v:
                singleton = (i,), sign_i, co_i, br_i, True
        return singleton

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Sum)
            and self._find_collection(expr) is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Rational

        indices, sign, context, br, half = self._find_collection(expr)
        alg = self._alg
        a, b = br.u, br.v
        if precedes(b, a):  # THE structural order (jacopy.core.order)
            a, b = b, a
        correction: Expr = alg.sharp(alg.D(alg.metric(a, b)))
        if half:
            correction = Product(Rational(1, 2), correction)
        correction = context.fill(correction)  # at the bracket's position
        if sign < 0:
            correction = Neg(correction)
        rest = [
            t for k, t in enumerate(expr.children) if k not in indices
        ]
        if not rest:
            return correction
        return Sum(*rest, correction)


def declaration_rules(
    alg: Algebroid, registry: Optional[PropertyRegistry] = None
):
    """The engine rules licensed by ``alg.declarations``, in a fixed
    order (registered BEFORE the definitional base so e.g. the
    declared ``J → 0`` outranks the Jacobiator expansion; the
    symmetric-part swap comes LAST so Leibniz/linearity splits win on
    composite slots)."""
    rules = []
    if alg.declares("right-leibniz"):
        rules.append(RightLeibnizDeclaration(alg, registry))
    if alg.declares("left-leibniz"):
        rules.append(LeftLeibnizDeclaration(alg, registry))
    if alg.declares("anchor-morphism"):
        rules.append(AnchorMorphismDeclaration(alg, registry))
    if alg.declares("jacobi"):
        rules.append(JacobiDeclaration(alg, registry))
    if alg.declares("antisymmetric"):
        rules.append(AntisymmetryDeclaration(alg, registry))
    if alg.declares("metric-invariance"):
        rules.append(MetricInvarianceDeclaration(alg, registry))
    if alg.declares("symmetric-part"):
        rules.append(SymmetricPartDeclaration(alg, registry))
    return rules
