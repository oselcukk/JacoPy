"""
Definitional rules of the algebroid layer.

Exactly the structure that holds *by definition* on any anchored
vector bundle with an ℝ-bilinear bracket — nothing from the declared
hierarchy (right-Leibniz etc.) appears here:

* :class:`AnchorLinearityDefinition` — ``ρ`` is a bundle morphism,
  hence ``C^∞``-linear: ``ρ(u + v) = ρ(u) + ρ(v)``,
  ``ρ(fu) = f·ρ(u)``, ``ρ(−u) = −ρ(u)``, ``ρ(0) = 0``.
* :class:`BracketBilinearityDefinition` — ``[·,·]_E`` is ℝ-bilinear
  [B Definition 4.1]: sums, negations and *numeric* scalars pull out of both
  slots. ``C^∞`` factors do **not** — ``[u, fv]`` and ``[fu, v]``
  stay inert until right-/left-Leibniz is declared. This
  distinction is the whole point of the layer split.
* :class:`CoboundaryPairingDefinition` — ``⟨Df, u⟩ = ρ(u)(f)``
  [MC Def 3.5], the defining evaluation of ``D = ρ* ∘ d``.
* :class:`LocalityMultilinearityDefinition` — the locality operator
  is ``C^∞``-multilinear in all three slots BY DEFINITION
  [MC Def 3.5].
* :class:`CoboundaryLinearityDefinition` — ``D(f·g) = f·Dg + g·Df``,
  ``D(f+g) = Df + Dg``, ``D(c) = 0``. These are THEOREMS: the
  coboundary is defined only through its pairing ``⟨Df,u⟩ = ρ(u)(f)``,
  and each rule follows by evaluating against a generic section
  (agreement on generators). The rule is theorem-classified and its
  proof builder derives exactly that argument — from an engine that
  does NOT contain this rule, so the derivation is non-circular.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.derivation import Act
from jacopy.bibliography import cite
from jacopy.core.order import precedes as _precedes
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.kernel.extensionality import typed_site, zero_by_linearity, zero_node  # THE multilinear zero
from jacopy.proof.result import certified_chain
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.step import ProofStep
from jacopy.central.calculus.scalars import is_pullable_scalar, is_scalar_function
from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidBracket,
    AnchoredVF,
    CoboundaryForm,
    EMetric,
    LocalityOperator,
    MetricSharp,
    node_carrier,
    owned_by,
    resolve_bare_name,
)


def _inverts(sharp: MetricSharp, metric: EMetric) -> bool:
    """``sharp`` is the inverse of ``metric``'s own metric: one carrier (or
    one bare name when neither has an identity), one metric name, and —
    a referenced structure, one structure (J-512). An identity (or a
    structure) on one side and none on the other is not the same metric."""
    if sharp.algebroid_name != metric.algebroid_name or sharp.metric_name != metric.metric_name:
        return False
    cs, cm = node_carrier(sharp), node_carrier(metric)
    if (cs is None) != (cm is None) or (cs is not None and cs != cm):
        return False
    ss, sm = sharp.algebroid, metric.algebroid
    if (ss is None) != (sm is None):
        return False  # a structure on one side only: not shown to be one metric
    if ss is not None:
        from jacopy.core.trust import same_structure

        return same_structure(ss, sm)
    return True


def _split_real_linear(expr: Expr, passes):
    """Decompose ``expr`` for ℝ-linear pull-out: returns
    ``(kind, payload)`` where kind is one of ``"sum"``, ``"neg"``,
    ``"num"`` (numeric coefficient × rest), or ``None``; ``passes``: the
    slots written before ``expr`` (the pulled numeral passes them)."""
    if isinstance(expr, Sum):
        return "sum", expr.children
    if isinstance(expr, Neg):
        return "neg", expr.arg
    if isinstance(expr, Product) and len(expr.children) >= 2 and isinstance(expr.children[0], (Integer, Rational)):
        # a numeral 0 is NOT pulled out: 0·x stays in its slot, where THE
        # multilinear zero (zero_node) types x for the slot (K-SAG F25,
        # K3 S-2: [0·0^(−1), u]_E → 0·[0^(−1), u]_E hid the slot typing);
        # THE pull-out judgment decides (scalar_split, numerals: no registry)
        from jacopy.central.calculus.scalars import scalar_split

        split = scalar_split(expr, None, passes=passes, constants_only=True)
        if split is not None:
            return "num", split
    return None, None


def _identified_typed(expr, registry=None) -> bool:
    """Positive typing of an algebroid node a rule rewrites (K-SAG F25G T2a
    S1 / K1): the node carries a structure's IDENTITY (a bare-name node is
    resolved first, :class:`OwnerResolutionDefinition`, or not at all) and is
    a typed site (:func:`~jacopy.proof.kernel.extensionality.typed_site`:
    its operands fit that structure's bundle)."""
    return node_carrier(expr) is not None and typed_site(expr, registry)


class OwnerResolutionDefinition(Definition):
    """Bare-name identity resolution (K-SAG phase 2.5, root 3): a node
    built from the algebroid's NAME only (``AlgebroidBracket("E", u, v)``,
    ``LocalityOperator("R", μ, u, v)`` — the documented short spelling)
    is rebuilt with THIS algebroid's identity (carrier: name, bundle,
    anchor; for the metric family the structure itself), when every
    identity field the node does record agrees
    (:func:`~jacopy.central.algebroid.context.owner_resolution`).

    Sound only inside an engine: an engine binds ONE structure per
    tree-visible name (:func:`jacopy.proof.ownership.check_owners` raises
    on two), and this rule is owned by that structure. Outside an engine
    (the zero judgment, ``derivation_signature``) a bare-name node has no
    identity and nothing is decided about it (default reject). The
    resolution is a step of the proof: the chain records "the bare name
    'E' resolved to the engine's owner"."""

    role = "definition"
    # every library algebroid node class is an Atom (Derivation included)
    anchor = Atom

    def __init__(self, alg: Algebroid, registry: Optional[PropertyRegistry] = None) -> None:
        if not isinstance(alg, Algebroid):
            raise TypeError("OwnerResolutionDefinition expects an Algebroid")
        self._alg = alg
        self._registry = registry  # the resolved node is typed in it (F25G T2a S1)
        self.owner = alg
        self.name = (
            f"owner resolution: the bare name {alg.name!r} resolved to the engine's owner "
            f"{alg!r} (bundle {alg.bundle!r}, anchor {alg.anchor_name!r})"
        )

    def matches(self, expr: Expr) -> bool:
        return resolve_bare_name(self._alg, expr, self._registry) is not None

    def rewrite(self, expr: Expr) -> Expr:
        return resolve_bare_name(self._alg, expr, self._registry)


class SectionCoefficientOrderDefinition(Definition):
    """``u·f → f·u`` for a SECTION ``u`` of an algebroid's bundle and a
    function ``f`` written behind it: Γ(E) is a C∞(M)-module, so a function
    coefficient commutes past a section VALUE (it never passes an operator —
    THE order test, :func:`~jacopy.central.calculus.scalars.scalar_split`).
    The canonical order puts the coefficients first, so ``[b,a]·f`` and
    ``f·[b,a]`` are one term (K-SAG F25G T2a M-1: ``f[a,b] + [b,a]f =
    f([a,b] + [b,a])`` closes; the symmetric-part rule's ordered context is
    untouched)."""

    name = "section coefficients: u·f = f·u (Γ(E) is a C∞(M)-module)"
    source = cite("DereliDogan2020", "Definition 3.1")
    anchor = Product

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _split(self, expr: Expr):
        from jacopy.central.calculus.scalars import scalar_split
        from jacopy.central.objects.kind import kind_of

        # the product itself is reordered: nothing outside it is passed
        split = scalar_split(expr, self._registry, passes=(), anywhere=True, single_core=True)
        if split is None:
            return None
        scalar, core = split
        if expr.children and expr.children[-1] == core:
            return None  # already in the canonical order (the coefficients first)
        from jacopy.core.trust import is_tangent_bundle

        k = kind_of(core, self._registry)
        if not (k.kind == "vector" and k.bundle is not None and not is_tangent_bundle(k.bundle)):
            return None  # a section of a bundle other than TM, SHOWN (positive typing)
        return scalar, core

    def requirements(self, expr: Expr):
        """The coefficients moved in front of the section: each may move and commutes with the
        factors written before it (THE order judgment, in the module); nothing outside the product is
        passed (MERGE-F26-OC fix round 2, item 1)."""
        from jacopy.central.calculus.scalars import pull_requirements

        split = self._split(expr) if isinstance(expr, Product) else None
        return () if split is None else pull_requirements(expr, [split[0]], registry=self._registry, module=True)

    def matches(self, expr: Expr) -> bool:
        return isinstance(expr, Product) and self._split(expr) is not None and typed_site(expr, self._registry)

    def rewrite(self, expr: Expr) -> Expr:
        scalar, core = self._split(expr)
        factors = list(scalar.children) if isinstance(scalar, Product) else [scalar]
        return Product(*factors, core)


class AnchorLinearityDefinition(Definition):
    """``C^∞``-linearity of the anchor (definitional: ρ is a bundle
    morphism). Fires on :class:`AnchoredVF` atoms whose section slot
    is a sum, negation, zero, or a scalar multiple — including smooth
    (``C^∞``) coefficients."""

    name = "anchor linearity: ρ(fu + v) = f·ρ(u) + ρ(v)"
    source = (
        cite("CatalOzerDereliDogan2022", "Definition 3.1"),
        cite("DereliDogan2020", "Section 3, paragraph before Definition 3.2"),
    )
    anchor = AnchoredVF

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr):
        """``(scalar, rest)`` when ``expr`` is a Product with a
        pullable leading factor (THE slot pull-out: the anchor's one slot leads), else ``None``."""
        from jacopy.central.calculus.scalars import slot_split

        return slot_split(expr, self._registry, passes=())

    def requirements(self, expr: Expr):
        """THE slot pull's declaration (MERGE-F26-OC fix round 2, items 1 and 3)."""
        from jacopy.central.calculus.scalars import slot_pull_requirements

        if not isinstance(expr, AnchoredVF):
            return ()
        split = self._scalar_split(expr.section)
        return () if split is None else slot_pull_requirements(expr.section, [split[0]], passes=(),
                                                               registry=self._registry)

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, AnchoredVF) or not _identified_typed(expr, self._registry):
            return False
        sec = expr.section
        if isinstance(sec, (Sum, Neg)) or sec == Integer(0):
            return True
        return self._scalar_split(sec) is not None

    def rewrite(self, expr: Expr) -> Expr:
        sec = expr.section

        def rho(s: Expr) -> Expr:
            # the SAME anchor of the same structure (with_slots keeps the
            # node's identity: carrier, anchor; T2a-S5)
            return expr.with_slots(s)

        if sec == Integer(0):
            return Integer(0)
        if isinstance(sec, Sum):
            return Sum(*(rho(c) for c in sec.children))
        if isinstance(sec, Neg):
            return Neg(rho(sec.arg))
        scalar, rest = self._scalar_split(sec)
        return Product(scalar, rho(rest))


class BracketBilinearityDefinition(Definition):
    """ℝ-bilinearity of ``[·,·]_E`` (definitional [B Def 4.1]).

    Sums, negations, zeros and **numeric** coefficients pull out of
    both slots. Smooth-function coefficients deliberately do NOT —
    ``[u, fv]`` is right-Leibniz territory (a declared axiom)."""

    name = "bracket ℝ-bilinearity: [u + cv, w] = [u,w] + c[v,w] (c ∈ ℝ)"
    source = cite("CatalOzerDereliDogan2022", "Definition 4.1")
    anchor = AlgebroidBracket

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, AlgebroidBracket) or not _identified_typed(expr, self._registry):
            return False
        for slot, passes in ((expr.u, ()), (expr.v, (expr.u,))):
            kind, _ = _split_real_linear(slot, passes)
            if kind is not None:
                return True
        # a zero slot: THE multilinear zero (the other slot a section; K-SAG MERGE2)
        return (expr.u == Integer(0) or expr.v == Integer(0)) and zero_node(expr, self._registry)

    def requirements(self, expr: Expr):
        """The numeral pulled out of a slot passes the slots written before it (THE slot pull's
        declaration; MERGE-F26-OC fix round 2, item 1). A sum, a negation and the zero move nothing."""
        from jacopy.central.calculus.scalars import slot_pull_requirements

        if not isinstance(expr, AlgebroidBracket):
            return ()
        u, v = expr.u, expr.v
        if (u == Integer(0) or v == Integer(0)) and zero_node(expr, self._registry):
            return ()
        for slot, passes in ((u, ()), (v, (u,))):
            kind, payload = _split_real_linear(slot, passes)
            if kind == "num":
                return slot_pull_requirements(slot, [payload[0]], passes=passes, registry=self._registry)
            if kind is not None:
                return ()
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        def br(a: Expr, b: Expr) -> Expr:
            # the same structure's bracket (identity kept by with_slots)
            return expr.with_slots(a, b)

        u, v = expr.u, expr.v
        if (u == Integer(0) or v == Integer(0)) and zero_node(expr, self._registry):
            return Integer(0)
        kind, payload = _split_real_linear(u, ())
        if kind == "sum":
            return Sum(*(br(c, v) for c in payload))
        if kind == "neg":
            return Neg(br(payload, v))
        if kind == "num":
            coeff, rest = payload
            return Product(coeff, br(rest, v))
        kind, payload = _split_real_linear(v, (u,))
        if kind == "sum":
            return Sum(*(br(u, c) for c in payload))
        if kind == "neg":
            return Neg(br(u, payload))
        coeff, rest = payload
        return Product(coeff, br(u, rest))


class CoboundaryPairingDefinition(Definition):
    """``⟨Df, u⟩ → ρ(u)(f)`` — the defining evaluation of the
    coboundary [MC Def 3.5]. Constructed per algebroid (the rewrite
    needs the context to build the anchor)."""

    anchor = Pairing
    source = (
        cite("DereliDogan2020", "Definition 3.5"),
        cite("CatalOzerDereliDogan2022", "Section 3, remark after Definition 3.1"),
    )

    def __init__(self, alg: Algebroid, registry: Optional[PropertyRegistry] = None) -> None:
        if not isinstance(alg, Algebroid):
            raise TypeError("CoboundaryPairingDefinition expects an Algebroid")
        self._alg = alg
        self._registry = registry
        self.owner = alg
        self.name = f"coboundary ({alg.name}): ⟨Df, u⟩ = ρ(u)(f)"

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Pairing)
            and isinstance(expr.alpha, CoboundaryForm)
            and owned_by(self._alg, expr.alpha)  # THE ownership test (carrier, not name)
            and typed_site(expr, self._registry)  # ⟨Df, u⟩ with u a section of the algebroid (positive typing, F25G T2a K1)
        )

    def rewrite(self, expr: Expr) -> Expr:
        f = expr.alpha.function
        return Act(self._alg.anchor(expr.X), f)



class LocalityMultilinearityDefinition(Definition):
    """``C^∞``-multilinearity of the locality operator (definitional
    [MC Def 3.5]): sums, negations, zeros and smooth-function factors
    pull out of ALL THREE slots —
    ``L(fω + Υ, u, v) = f·L(ω,u,v) + L(Υ,u,v)`` and likewise in the
    two section slots."""

    name = "locality multilinearity: L(fω+Υ, u, v) = f·L(ω,u,v) + L(Υ,u,v) (all slots)"
    source = cite("DereliDogan2020", "Definition 3.5")
    anchor = LocalityOperator

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr, passes):
        from jacopy.central.calculus.scalars import slot_split

        # THE slot pull-out (a zero factor stays in the slot): the factor pulled out of a slot passes
        # the slots written before it; the first slot leads (MERGE-F26-OC fix round 2, items 1 and 3)
        return slot_split(expr, self._registry, passes=passes)

    def _splittable(self, slot: Expr, passes) -> bool:
        if isinstance(slot, (Sum, Neg)):
            return True
        return self._scalar_split(slot, passes) is not None

    def matches(self, expr: Expr) -> bool:
        if not (isinstance(expr, LocalityOperator) and _identified_typed(expr, self._registry)):
            return False
        slots = tuple(expr.rewritable_slots)
        return any(self._splittable(s, slots[:i]) for i, s in enumerate(slots)) or (
            any(s == Integer(0) for s in slots) and zero_node(expr, self._registry))

    def requirements(self, expr: Expr):
        """THE slot pull's declaration of the slot the rewrite splits (a sum, a negation and the
        multilinear zero move nothing)."""
        from jacopy.central.calculus.scalars import slot_pull_requirements

        if not isinstance(expr, LocalityOperator):
            return ()
        slots = tuple(expr.rewritable_slots)
        if any(s == Integer(0) for s in slots) and zero_node(expr, self._registry):
            return ()
        for i, slot in enumerate(slots):
            if isinstance(slot, (Sum, Neg)):
                return ()
            split = self._scalar_split(slot, slots[:i])
            if split is not None:
                return slot_pull_requirements(slot, [split[0]], passes=slots[:i], registry=self._registry)
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        slots = tuple(expr.rewritable_slots)
        if any(s == Integer(0) for s in slots) and zero_node(expr, self._registry):
            return Integer(0)  # THE multilinear zero (K-SAG MERGE2)
        for i, slot in enumerate(slots):
            if not self._splittable(slot, slots[:i]):
                continue

            def rebuild(sub: Expr) -> Expr:
                new = slots[:i] + (sub,) + slots[i + 1 :]
                return expr.with_slots(*new)

            if isinstance(slot, Sum):
                return Sum(*(rebuild(c) for c in slot.children))
            if isinstance(slot, Neg):
                return Neg(rebuild(slot.arg))
            scalar, rest = self._scalar_split(slot, slots[:i])
            return Product(scalar, rebuild(rest))
        raise AssertionError("rewrite called without a splittable slot")


class MetricBilinearityDefinition(Definition):
    """``C^∞``-bilinearity of the E-metric (definitional: g is a
    (0,2)-tensor [MC Def 3.1]): sums, negations, zeros and
    smooth-function factors pull out of both slots."""

    name = "metric bilinearity: g(fu + w, v) = f·g(u,v) + g(w,v) (both slots)"
    source = cite("DereliDogan2020", "Definition 3.1")
    anchor = EMetric

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr, first: bool):
        from jacopy.central.calculus.scalars import scalar_split, slot_split

        # THE slot pull-out (a zero factor stays in the slot). The metric is symmetric BY DEFINITION
        # (MetricSymmetryDefinition): the earlier slot trades places by the symmetry, which moves no
        # factor (lead decision a), and the node is the structure's metric, no operand: nothing is
        # passed. The FIRST slot leads (THE slot pull, MERGE-F26-OC fix round 2, item 3:
        # ``g(f_2·u, v) = f_2·g(u, v)``); the second keeps the pull of a moved factor (a function
        # declared NonCommuting is not pulled out of it)
        if first:
            return slot_split(expr, self._registry, passes=())
        return scalar_split(expr, self._registry, passes=())

    def requirements(self, expr: Expr):
        """THE slot pull's declaration of the slot the rewrite splits (a sum, a negation, an indexed
        sum and the multilinear zero move no factor): nothing is passed (the symmetric metric); the
        first slot leads."""
        from jacopy.central.calculus.scalars import pull_requirements, slot_pull_requirements

        if not isinstance(expr, EMetric):
            return ()
        slots = tuple(expr.rewritable_slots)
        if any(s == Integer(0) for s in slots) and zero_node(expr, self._registry):
            return ()
        for i, slot in enumerate(slots):
            if self._is_pushable_indexed_sum(slot, slots[1 - i]) or isinstance(slot, (Sum, Neg)):
                return ()
            split = self._scalar_split(slot, i == 0)
            if split is not None:
                if i == 0:
                    return slot_pull_requirements(slot, [split[0]], passes=(), registry=self._registry)
                return pull_requirements(slot, [split[0]], registry=self._registry, passes=(), module=True)
        return ()

    @staticmethod
    def _is_pushable_indexed_sum(slot: Expr, other: Expr) -> bool:
        # g(x, Σ_s b) = Σ_s g(x, b) — additivity over an indexed sum;
        # a bound index occurring free in the OTHER slot is α-renamed by
        # the push (jacopy.core.binding.push_into_binder), never captured
        from jacopy.core.indexed_sum import IndexedSum

        return isinstance(slot, IndexedSum)

    def _splittable(self, slot: Expr, first: bool) -> bool:
        if isinstance(slot, (Sum, Neg)):
            return True
        return self._scalar_split(slot, first) is not None

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, EMetric) or not _identified_typed(expr, self._registry):
            return False
        slots = tuple(expr.rewritable_slots)
        if any(self._splittable(s, i == 0) for i, s in enumerate(slots)):
            return True
        if any(s == Integer(0) for s in slots) and zero_node(expr, self._registry):
            return True
        return self._is_pushable_indexed_sum(
            slots[0], slots[1]
        ) or self._is_pushable_indexed_sum(slots[1], slots[0])

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.indexed_sum import IndexedSum

        slots = tuple(expr.rewritable_slots)
        if any(s == Integer(0) for s in slots) and zero_node(expr, self._registry):
            return Integer(0)  # THE multilinear zero: g(u, 0) with u a section (K-SAG MERGE2)
        for i, slot in enumerate(slots):
            other = slots[1 - i]

            def rebuild(sub: Expr) -> Expr:
                new = slots[:i] + (sub,) + slots[i + 1 :]
                return expr.with_slots(*new)

            if self._is_pushable_indexed_sum(slot, other):
                from jacopy.core.binding import push_into_binder

                return push_into_binder(slot, (other,), rebuild)
            if not self._splittable(slot, i == 0):
                continue
            if isinstance(slot, Sum):
                return Sum(*(rebuild(c) for c in slot.children))
            if isinstance(slot, Neg):
                return Neg(rebuild(slot.arg))
            scalar, rest = self._scalar_split(slot, i == 0)
            return Product(scalar, rebuild(rest))
        raise AssertionError("rewrite called without a splittable slot")


class MetricSymmetryDefinition(Definition):
    """``g(v, u) → g(u, v)`` — canonical slot order (the metric is
    symmetric BY DEFINITION [MC Def 3.1]; part of the canonical-form
    family, so proofs never stall on slot order)."""

    name = "metric symmetry: g(v, u) = g(u, v) (canonical order)"
    source = cite("DereliDogan2020", "Definition 3.1")
    anchor = EMetric

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, EMetric)
            and _identified_typed(expr, self._registry)
            and _precedes(expr.v, expr.u)  # THE structural order (jacopy.core.order)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return expr.with_slots(expr.v, expr.u)


class MetricSharpEvaluationDefinition(Definition):
    """``g(g⁻¹(ω), w) → ⟨ω, w⟩`` — the defining evaluation of the
    inverse metric (either slot; well-defined by non-degeneracy)."""

    name = "inverse metric: g(g⁻¹(ω), w) = ⟨ω, w⟩"
    source = cite("DereliDogan2020", "Section 3, remark after Definition 3.1")
    anchor = EMetric

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, EMetric) or not _identified_typed(expr, self._registry):
            return False
        return any(isinstance(s, MetricSharp) and _inverts(s, expr) for s in expr.rewritable_slots)

    def rewrite(self, expr: Expr) -> Expr:
        for a, b in ((expr.u, expr.v), (expr.v, expr.u)):
            if isinstance(a, MetricSharp) and _inverts(a, expr):
                return Pairing(a.form, b)
        raise AssertionError("rewrite called without a sharp slot")


class MetricSharpLinearityDefinition(Definition):
    """``C^∞``-linearity of the inverse metric (definitional):
    ``g⁻¹(fω + Υ) = f·g⁻¹(ω) + g⁻¹(Υ)``, ``g⁻¹(0) = 0``."""

    name = "inverse-metric linearity: g⁻¹(fω + Υ) = f·g⁻¹(ω) + g⁻¹(Υ)"
    anchor = MetricSharp

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr):
        from jacopy.central.calculus.scalars import slot_split

        # THE slot pull-out (a zero factor stays in the slot): the one slot leads
        return slot_split(expr, self._registry, passes=())

    def requirements(self, expr: Expr):
        """THE slot pull's declaration (MERGE-F26-OC fix round 2, items 1 and 3)."""
        from jacopy.central.calculus.scalars import slot_pull_requirements

        if not isinstance(expr, MetricSharp):
            return ()
        split = self._scalar_split(expr.form)
        return () if split is None else slot_pull_requirements(expr.form, [split[0]], passes=(),
                                                               registry=self._registry)

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, MetricSharp) or not _identified_typed(expr, self._registry):
            return False
        form = expr.form
        if isinstance(form, (Sum, Neg)) or form == Integer(0):
            return True
        return self._scalar_split(form) is not None

    def rewrite(self, expr: Expr) -> Expr:
        form = expr.form
        if form == Integer(0):
            return Integer(0)
        if isinstance(form, Sum):
            return Sum(*(expr.with_slots(c) for c in form.children))
        if isinstance(form, Neg):
            return Neg(expr.with_slots(form.arg))
        scalar, rest = self._scalar_split(form)
        return Product(scalar, expr.with_slots(rest))


class CoboundaryLinearityDefinition(Definition):
    """Linearity + Leibniz of the coboundary — THEOREMS from the
    defining pairing ``⟨Df, u⟩ = ρ(u)(f)``:

    * ``D(f + g) = Df + Dg``, ``D(−f) = −Df``,
    * ``D(c) = 0`` for numeric ``c`` (also ``D(c·f) = c·Df``),
    * ``D(f·g) = f·Dg + g·Df`` (both factors certainly scalar).

    Each follows by pairing both sides against a generic section and
    using ``ρ(u)``'s derivation properties; the proof builder derives
    exactly that, from an engine WITHOUT this rule (non-circular)."""

    anchor = CoboundaryForm

    def __init__(
        self, alg: Algebroid, registry: Optional[PropertyRegistry] = None
    ) -> None:
        if not isinstance(alg, Algebroid):
            raise TypeError(
                "CoboundaryLinearityDefinition expects an Algebroid"
            )
        self._alg = alg
        self.owner = alg
        self._registry = registry
        self.name = (
            f"coboundary linearity + Leibniz ({alg.name}): "
            "D(f·g) = f·Dg + g·Df, D(f+g) = Df + Dg, D(c) = 0"
        )

    def _scalar_leibniz_split(self, expr: Expr):
        """``(x, rest)`` for the Leibniz case — both certainly scalar. Each
        factor passes ``D`` (``x·D(rest)``, ``rest·D(x)``: THE order
        judgment's question for a passed factor,
        :func:`~jacopy.central.calculus.scalars.order_passable`) and ``rest``
        moves in front of ``x`` (:func:`~jacopy.central.calculus.scalars.order_movable`;
        K-SAG F26-KO r5 item 1)."""
        from jacopy.central.calculus.scalars import order_movable, order_passable

        if isinstance(expr, Product) and len(expr.children) >= 2:
            head = expr.children[0]
            rest = expr.children[1:]
            rest_expr = rest[0] if len(rest) == 1 else Product(*rest)
            # the passes of the Leibniz split are order_passable's (below); none outside the product
            if is_pullable_scalar(head, self._registry, passes=()) and is_scalar_function(
                rest_expr, self._registry
            ) and all(order_passable(c, self._registry).admits for c in (head, rest_expr)) \
                    and order_movable(rest_expr, self._registry).admits:
                return head, rest_expr
        return None

    def matches(self, expr: Expr) -> bool:
        if not (
            isinstance(expr, CoboundaryForm)
            and owned_by(self._alg, expr)  # THE ownership test (carrier, not name)
            and typed_site(expr, self._registry)  # D of a FUNCTION (positive typing, F25G T2a K1)
        ):
            return False
        f = expr.function
        if isinstance(f, (Sum, Neg, Integer, Rational)):
            return True
        if isinstance(f, Product) and isinstance(
            f.children[0], (Integer, Rational)
        ):
            return True
        return self._scalar_leibniz_split(f) is not None


    def rewrite(self, expr: Expr) -> Expr:
        D = self._alg.D
        f = expr.function
        if isinstance(f, (Integer, Rational)):
            return Integer(0)
        if isinstance(f, Sum):
            return Sum(*(D(c) for c in f.children))
        if isinstance(f, Neg):
            return Neg(D(f.arg))
        if isinstance(f, Product) and isinstance(
            f.children[0], (Integer, Rational)
        ):
            rest = f.children[1:]
            rest_expr = rest[0] if len(rest) == 1 else Product(*rest)
            return Product(f.children[0], D(rest_expr))
        head, rest = self._scalar_leibniz_split(f)
        return Sum(Product(head, D(rest)), Product(rest, D(head)))

    # -- theorem classification ------------------------------------- #

    def _bare_engine(self):
        """An engine with the defining rules only — crucially WITHOUT
        this linearity rule, so the derivation is non-circular."""
        from jacopy.proof.expansion import (
            ActOverSumOpDefinition,
            ExpansionEngine,
        )
        from jacopy.central.calculus import (
            HeadScalarDefinition,
            HeadSumDefinition,
            SlotNegDefinition,
            SlotZeroDefinition,
        )
        from jacopy.central.tangent.lie_bracket import (
            ScalarActAsMultiplicationDefinition,
        )

        return ExpansionEngine(
            [
                ActOverSumOpDefinition(),
                ScalarActAsMultiplicationDefinition(self._registry),
                HeadSumDefinition(self._registry),
                HeadScalarDefinition(self._registry),
                SlotNegDefinition(self._registry),
                SlotZeroDefinition(),
                AnchorLinearityDefinition(self._registry),
                CoboundaryPairingDefinition(self._alg, self._registry),
            ],
            registry=self._registry,
        )

    def theorem_proof_builder(self):
        alg = self._alg
        registry = self._registry

        def _builder(matched: Expr) -> ProofChain:
            from jacopy.proof.strategies import ExpandAndSimplify

            after = self.rewrite(matched)
            # the one fresh-name service (jacopy.core.fresh): a name taken
            # by nothing reachable from the matched node or its rewrite
            # (fresh_unclaimed_name: also no name the registry declares anything about, nor one a
            # class / predicate declaration answers for as the section it becomes; K-SAG F26 C,
            # T1 K-3, R-23)
            from jacopy.core.fresh import fresh_unclaimed_name

            name = fresh_unclaimed_name("s", avoid=(matched, after), registry=registry, pool=("r", "q", "z", "w"),
                                        make=lambda n: alg.sections(n)[0])
            (s,) = alg.sections(name)
            sub = certified_chain(ExpandAndSimplify(), 
                Pairing(matched, s),
                Pairing(after, s),
                registry=registry,
                engine=self._bare_engine(),
            )
            step = ProofStep(
                matched,
                after,
                rule="agreement on generators (pairing section)",
                justification=(
                    "both sides pair equally against the generic "
                    f"section {name}; E-1-forms agreeing on all "
                    "sections are equal"
                ),
            )
            for st in sub:
                step.add_child(st)
            return ProofChain([step])

        return _builder
