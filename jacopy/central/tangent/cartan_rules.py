"""
Structure-free TM Cartan-calculus rewrite rules (operator / slot level).

These rules state relations of the TM Cartan calculus ``CARTAN_TM``
alone — no Poisson, Nambu or Drinfeld structure enters them — but they
were first written where a package proof needed them. They live here
so that every engine builder (the packages, the research
interface's :func:`~jacopy.research.engine_assembly.assemble_engine`)
can reach them from the central layer:

* :class:`MagicFormulaDefinition` — ``L_X ω = ι_X(dω) + d(ι_X ω)``
  (theorem-tagged; previously ``jacopy.packages.drinfeld.twist``);
* :class:`LieIotaCommutatorDefinition` — ``ι_{[X,Y]} = ℒ_X ι_Y −
  ι_Y ℒ_X`` (theorem-tagged; previously
  ``jacopy.packages.drinfeld.tilde_calculus``);
* :class:`DSquaredZeroDefinition` — ``d(d(x)) = 0`` (theorem-tagged;
  previously ``jacopy.packages.poisson.nambu``);
* :class:`DWedgeLeibnizDefinition` — graded Leibniz of ``d`` over the
  wedge (previously ``jacopy.packages.poisson.nambu``).

:class:`ClosedFormDefinition` (``d(ω) = 0`` for ``ω`` declared
``Closed``, role ``definition``) is written here: the caller's
declaration it reads is recorded in the result's ``requires``. The three
root engines register it.

Role vs. tag: all four have the logical ROLE ``definition`` (they
assume nothing beyond ``CARTAN_TM``; the recorded role in
``tests/rule_roles_inventory.json``), so no result lists them among
its assumptions. The first three also carry a sub-proof builder
(:attr:`~jacopy.proof.expansion.Definition.is_theorem`): their steps
are TAGGED ``theorem`` — a relation proven elsewhere in the library,
cited, and unfolded in foundational mode — and are displayed as
``(theorem)``; the fourth has no builder, is tagged ``axiom`` and
is displayed as ``(definition)``.

The class bodies are moved verbatim (their docstrings still name the
engine that first registered them); the old module paths re-export the
SAME class objects, so every existing import keeps working and the
engines that register them are unchanged.

Naming: ``*_rules`` modules hold ``Definition`` classes (the
convention of :mod:`jacopy.central.calculus.slot_rules` and its
siblings); the proved Cartan theorems (``prove_*``) and the operator
``L`` are in :mod:`jacopy.central.tangent.cartan`.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.derivation import Act, degree_of
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.core.expr import Expr, Integer, Neg, Power, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.expansion import Definition
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM, d


class MagicFormulaDefinition(Definition):
    """Cartan magic as a form-level rewrite (role ``definition``;
    theorem-tagged — it carries a sub-proof builder):
    ``L_X ω → ι_X(dω) + d(ι_X ω)`` for a TM Cartan Lie derivative on
    a determinable form of degree ≥ 1.

    The magic formula is a proven theorem (mechanically checked up
    to p = 5); the always-on engines apply it at
    EVAL sites via the Palais route. The twist proofs need it at the
    OPERATOR level: TW (7.25) writes the twisted family through
    ``𝒦_V = −ℒ_V + dι_V`` and the equivalence with the tilde
    calculus is mediated by magic on forms sitting INSIDE sharp
    slots, where no evaluation ever happens. Guarded away from
    vectors/multivectors (``wedge_degree`` protocol) — ``L_X Y`` is a
    bracket, not a magic candidate."""

    anchor = Act

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry
        self.name = (
            "theorem Cartan magic: L_X ω = ι_X(dω) + d(ι_X ω)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.calculus.bracket_calculus import (
            LieDerivative,
            belongs_to,
        )
        from jacopy.central.objects.kind import kind_of
        from jacopy.core.trust import is_tangent_bundle
        from jacopy.proof.registry_facts import current_context

        if not (
            isinstance(expr, Act)
            and isinstance(expr.op, LieDerivative)
            and belongs_to(expr.op, CARTAN_TM)
        ):
            return False
        reg = self._registry
        if reg is None:
            ctx = current_context()
            reg = ctx[0] if ctx is not None else None
        # THE typing, not a degree: a p-VECTOR (a wedge of vector fields, a
        # PVector) has a positive degree too, and the magic formula is a
        # statement about FORMS (T2a M1: L_X(Y∧Z) is a Schouten bracket).
        # The node itself is typed by kind_of, which checks the DIRECTION
        # (a vector, a section of TM — never an E-section) as it does ι_X's:
        # one judgment, no second one here
        if kind_of(expr, reg).kind != "form":
            return False
        k = kind_of(expr.arg, reg)
        if k.kind != "form" or (k.bundle is not None and not is_tangent_bundle(k.bundle)):
            return False
        p = k.concrete_degree
        return p is not None and p >= 1

    def rewrite(self, expr: Expr) -> Expr:
        X = expr.op.vector
        arg = expr.arg
        return Sum(
            Act(Interior(X), d(arg)),
            d(Act(Interior(X), arg)),
        )

    #: a theorem CITED without a derivation (K-SAG F25-4, C M-2): the library
    #: proves special cases only (functions and 1-forms at evaluation level,
    #: prove_cartan_magic_*); the general p-form derivation is open work
    cited_theorem = True

    @classmethod
    def accepted_case(cls, site):
        """The rule fires on forms of degree ≥ 1: the library proves the 1-form case separately (the
        accepted theorem's record names it; K-SAG F26 labelling round)."""
        from jacopy.central.objects.kind import kind_of

        if kind_of(site.arg, None).concrete_degree == 1:
            return "jacopy.central.tangent.cartan.prove_cartan_magic_on_one_forms"
        return None


class LieIotaCommutatorDefinition(Definition):
    """Cartan relation (role ``definition``; theorem-tagged) ``ι_{[X,Y]} = ℒ_X ι_Y −
    ι_Y ℒ_X`` as an operator-level rewrite (proved as the
    ``lie_iota`` relation; the always-on engines apply it at eval
    sites). Terminating: removes a bracket from an interior
    subscript; magic then converts the ``ℒ``'s to ``ι``/``d``."""

    anchor = Act

    def __init__(self) -> None:
        self.name = (
            "theorem lie-iota: ι_{[X,Y]} x = ℒ_X(ι_Y x) − ι_Y(ℒ_X x)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, Interior)
            and isinstance(expr.op.vector, LieBracketVF)
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.central.tangent.exterior import CARTAN_TM

        br = expr.op.vector
        x = expr.arg
        return Sum(
            Act(
                CARTAN_TM.lie(br.X),
                Act(Interior(br.Y), x),
            ),
            Neg(
                Act(
                    Interior(br.Y),
                    Act(CARTAN_TM.lie(br.X), x),
                )
            ),
        )

    #: a theorem CITED without a derivation (K-SAG F25-4, C M-2): the library
    #: proves the 1-form case only (prove_L_iota_commutator); the general
    #: derivation is open work
    cited_theorem = True

    @classmethod
    def accepted_case(cls, site):
        """The library proves the 1-form case separately (named in the accepted theorem's record; K-SAG F26
        labelling round)."""
        from jacopy.central.objects.kind import kind_of

        if kind_of(site.arg, None).concrete_degree == 1:
            return "jacopy.central.tangent.cartan.prove_L_iota_commutator"
        return None


class DSquaredZeroDefinition(Definition):
    """``d(d(x)) → 0`` — role ``definition``, theorem-tagged (never in the always-on
    engines; ``d² = 0`` is proven on TM up to p = 5 via cited Jacobi
    instances). Registered opt-in by the
    Nambu engine, where ``d(dF∧…)`` shapes must die inside interior
    slots.

    ONE fact, every spelling (K-SAG F26-T fix round 4, no two verdicts for
    one statement): the operator spelling of the same theorem — two
    ADJACENT de Rham ``d`` factors of a composition (``d·d``, ``ι_X·d·d``,
    ``2·d·d``) and a power ``d**k`` (``k ≥ 2``) — is this rule too, so
    ``d·d = 0`` closes exactly where ``d(d(ω)) = 0`` closes: with the cited
    theorem registered, its step tagged ``theorem`` and cited
    (``theorems_cited``). Without it the always-on engines prove ``d² = 0``
    on functions only (:class:`DSquaredZeroTypedDefinition`, reached by
    ``(d·d)(f)`` through the composition's unfolding ``d(d(f))``), and the
    operator identity, a statement for every degree, stays open."""

    anchor = (Act, Product, Power)

    def __init__(self) -> None:
        self.name = "theorem d² = 0: d(d(x)) → 0 (proven, Phase 2/audit)"

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    @staticmethod
    def _tm_d(x) -> bool:
        from jacopy.central.calculus.bracket_calculus import (
            ExteriorDerivative,
            belongs_to,
        )

        return isinstance(x, ExteriorDerivative) and belongs_to(x, CARTAN_TM)

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Act):
            return self._tm_d(expr.op) and isinstance(expr.arg, Act) and self._tm_d(expr.arg.op)
        if isinstance(expr, Product):
            kids = expr.children
            return any(self._tm_d(x) and self._tm_d(y) for x, y in zip(kids, kids[1:]))
        if isinstance(expr, Power):
            k = expr.exponent_value()  # THE numeral reading of the exponent
            return self._tm_d(expr.base) and k is not None and k.denominator == 1 and k >= 2
        return False

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)

    #: a theorem CITED without a derivation (K-SAG F25-4, C M-2): the library
    #: proves functions and 1-forms (prove_d_squared_zero_on_*); the general
    #: (symbolic degree) derivation is open work
    cited_theorem = True

    @classmethod
    def accepted_case(cls, site):
        """The library proves ``d(d(x)) = 0`` for a function and a 1-form ``x`` separately (named in the
        accepted theorem's record; K-SAG F26 labelling round). The operator spelling (``d·d``, ``d**k``) is a
        statement for every degree: no case named."""
        from jacopy.central.objects.kind import kind_of

        if not (isinstance(site, Act) and isinstance(site.arg, Act)):
            return None
        return {0: "jacopy.central.tangent.exterior.prove_d_squared_zero_on_functions",
                1: "jacopy.central.tangent.cartan.prove_d_squared_zero_on_one_forms"}.get(
                    kind_of(site.arg.arg, None).concrete_degree)


class DSquaredZeroTypedDefinition(Definition):
    """``d(d(f)) → 0`` for ``f`` TYPED a function of TM, the de Rham ``d``
    of ``CARTAN_TM`` both times — role ``definition``, a definitional
    unfolding: its derivation is
    :func:`~jacopy.central.tangent.exterior.prove_d_squared_zero_on_functions`
    (``(d(df))(X, Y) = 0`` from the intrinsic ``d`` (Palais) and the Lie
    bracket definition alone). Registered in the tangent engine (K-SAG
    F26-O r3 M-3: ``d(d(f)) = 0`` with ``f`` declared ``NonCommuting`` holds
    componentwise and moves no factor, so it needs no second reading of the
    order declarations; no order is read here). The derivation is
    non-circular: the prover (and the repair loop
    :func:`~jacopy.central.tangent.cartan.prove_with_bracket_identities` by
    default) build their engine WITHOUT this rule
    (``tangent_engine(d_squared=False)``). Forms are not covered: ``d² = 0``
    of a form stays the cited, opt-in :class:`DSquaredZeroDefinition`."""

    anchor = Act

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry
        self.name = "d² = 0 on functions: d(d(f)) → 0 (prove_d_squared_zero_on_functions)"

    def matches(self, expr) -> bool:
        # positive typing (ratchet R-7): only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, belongs_to
        from jacopy.central.objects.kind import kind_of
        from jacopy.proof.kernel.extensionality import is_defined  # noqa: WPS433

        if not (isinstance(expr, Act) and isinstance(expr.op, ExteriorDerivative) and belongs_to(expr.op, CARTAN_TM)
                and isinstance(expr.arg, Act) and isinstance(expr.arg.op, ExteriorDerivative)
                and belongs_to(expr.arg.op, CARTAN_TM)):
            return False
        x = expr.arg.arg
        k = kind_of(x, self._registry)
        if k.kind != "function":
            return False
        # the zero drops x: only a defined x (the operand drop of x − x = 0)
        return is_defined(x, self._registry)

    def requirements(self, expr: Expr):
        """Nothing beyond the typed, defined operand the shape test reads (no order)."""
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


class DWedgeLeibnizDefinition(Definition):
    """``d(α₁∧…∧α_n) → Σ_i (−1)^{|α₁|+…+|α_{i−1}|} α₁∧…∧dα_i∧…∧α_n``
    — the graded Leibniz of ``d`` over the wedge, as an ENGINE rule
    (the algorithm-level twin in ``product_rule`` cannot reach
    operator-atom SLOTS; the engine's slot protocol can — e.g.
    the ``ι_Π(d(dF∧dG))`` shapes)."""

    #: a theorem written as a rule, accepted without a derivation (K-SAG F26 labelling round)
    accepted_theorem = True

    anchor = Act

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry
        self.name = (
            "d wedge Leibniz: d(α∧β) = dα∧β + (−1)^{|α|} α∧dβ"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.calculus.bracket_calculus import (
            ExteriorDerivative,
            belongs_to,
        )

        if not (
            isinstance(expr, Act)
            and isinstance(expr.op, ExteriorDerivative)
            and belongs_to(expr.op, CARTAN_TM)
            and isinstance(expr.arg, Wedge)
        ):
            return False
        from jacopy.central.objects.kind import not_a_form_factor

        kids = expr.arg.children
        for i, c in enumerate(kids):
            if not_a_form_factor(c, self._registry):
                return False  # d of a multivector wedge is no form Leibniz
            try:
                deg = degree_of(c, self._registry)
            except ValueError:
                return False
            # the sign of every later term needs the PARITY of this degree:
            # a symbolic one leaves the rule inert (T2a K6: d(σ_p∧α) raised a
            # TypeError out of prove)
            if i < len(kids) - 1 and deg.parity() is None:
                return False
        # every factor but the last is PASSED by d: THE order judgment reads it first (a conflicting factor
        # has no one degree, so no sign), and what d writes before its operand (the product rule's Leibniz
        # split, one question; MERGE-F26-OC fix round 1, item 9)
        from jacopy.central.calculus.scalars import order_passable, passes_written_content

        if not all(order_passable(c, self._registry).admits for c in kids[:-1]):
            return False
        return passes_written_content(expr.op, kids[:-1], self._registry)

    def requirements(self, expr: Expr):
        """Nothing beyond the site's own question: the factors ``d`` passes are
        THE order judgment's (:func:`~jacopy.central.calculus.scalars.order_passable`,
        asked where the split is decided), which records what it rests on."""
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        factors = tuple(expr.arg.children)
        running = 0
        terms = []
        for i, fac in enumerate(factors):
            new_factors = list(factors)
            new_factors[i] = Act(expr.op, fac)
            term: Expr = (
                Wedge(*new_factors)
                if len(new_factors) > 1
                else new_factors[0]
            )
            if running % 2 == 1:
                term = Neg(term)
            terms.append(term)
            if i < len(factors) - 1:
                running += degree_of(fac, self._registry).parity()
        return Sum(*terms)


class ClosedFormDefinition(Definition):
    """``d(ω) → 0`` for ``ω`` declared :class:`~jacopy.core.properties.Closed`,
    ``d`` the de Rham ``d`` of ``CARTAN_TM`` — role ``definition``: the
    rewrite is the definition of a closed form, and the declaration it rests
    on is the CALLER's. The rule reads it through the registry
    (``registry.get(ω, Closed)``), so every step it produces records
    ``Closed`` on ``ω`` and every result whose chain fires it lists that
    declaration in its ``requires``; a citation of such a result needs the
    same declaration in the citing registry.

    The declaration is read on the declared object itself (the registry's
    identity key: a same-named object of another type, degree or bundle is
    another object), on a form of ``TM`` (or a node typed a form with no
    bundle named) and on a function (a closed 0-form: ``df = 0``). A form
    of another bundle ``E`` is closed with respect to the differential of
    an algebroid structure on ``E``, which the bundle alone does not fix:
    such a declaration is accepted but not yet read, and never zeroes the
    de Rham ``d``. Nothing else is derived from ``Closed`` (no Lie-derivative
    shortcut: ``ℒ_X ω = d ι_X ω`` follows from Cartan's formula and this
    rule). Registered by the three root engines."""

    anchor = Act

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry
        self.name = "closed form: d(ω) → 0 (ω declared Closed)"

    def matches(self, expr) -> bool:
        # positive typing (ratchet R-7): only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, belongs_to
        from jacopy.central.objects.kind import kind_of
        from jacopy.core.properties import Closed
        from jacopy.core.trust import is_tangent_bundle

        if not (isinstance(expr, Act) and isinstance(expr.op, ExteriorDerivative)
                and belongs_to(expr.op, CARTAN_TM)):
            return False
        reg = self._registry
        if not isinstance(reg, PropertyRegistry):
            return False
        x = expr.arg
        k = kind_of(x, reg)
        if k.kind == "form":
            if k.bundle is not None and not is_tangent_bundle(k.bundle):
                return False  # closed for an algebroid differential of its own bundle, not for the de Rham d
        elif k.kind != "function":
            return False
        return reg.get(x, Closed) is not None

    def requirements(self, expr: Expr):
        """Nothing beyond the declaration the shape test reads (recorded by the registry)."""
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


__all__ = [
    "ClosedFormDefinition",
    "MagicFormulaDefinition",
    "LieIotaCommutatorDefinition",
    "DSquaredZeroDefinition",
    "DSquaredZeroTypedDefinition",
    "DWedgeLeibnizDefinition",
]
