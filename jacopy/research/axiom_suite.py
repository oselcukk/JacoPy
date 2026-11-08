"""
The generic axiom-suite façade (research interface):
hand it a bracket, an anchor, a pairing and a coboundary ``D`` on a
:class:`~jacopy.research.sections.SectionType`, and it runs the
Courant-type conditions — right-Leibniz, symmetric part, anchor
morphism, Leibniz–Jacobi — *component by component*, choosing for each
slot how to evaluate it (a vector on a probe function, a ``k``-form on
``k`` fresh vector slots), and reports what closed, what left a
residual and what that residual is.

The Ψ-transport of [2409.11973 §7] is one method:
:meth:`AlgebroidData.transport` builds the primed data

    [·,·]' = Ψ⁻¹[Ψ·,Ψ·],   ρ' = ρ∘Ψ,   ⟨·,·⟩' = ⟨Ψ·,Ψ·⟩,   D' = Ψ⁻¹∘D,

so the same suite runs on the twisted structure unchanged.

Nothing is assumed silently: the engine is assembled from the
expressions actually checked (:func:`~jacopy.research.engine_assembly.
assemble_engine`), a Poisson/fundamental-identity declaration is an
explicit flag, and a residual is reported as a residual.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.research.block_matrix import BlockMatrix
from jacopy.research.sections import (
    GeneralizedSection,
    SectionType,
    Slot,
    sum_components,
)


def _slot_degree(slot: Slot) -> int:
    """The form degree a section type's SLOT states (a record of the type, no expression)."""
    if not isinstance(slot, Slot):
        raise TypeError(f"not a section-type slot: {type(slot).__name__}")
    return slot.degree


# ------------------------------------------------------------------ #
# Brackets and algebroid data                                         #
# ------------------------------------------------------------------ #


class Bracket:
    """A bracket on sections of one :class:`SectionType`."""

    def __init__(
        self,
        type_: SectionType,
        fn: Callable[[GeneralizedSection, GeneralizedSection], GeneralizedSection],
        *,
        name: str = "[·,·]",
    ) -> None:
        self._type = type_
        self._fn = fn
        self.name = name

    @property
    def type(self) -> SectionType:
        return self._type

    def __call__(
        self, e1: GeneralizedSection, e2: GeneralizedSection
    ) -> GeneralizedSection:
        for e in (e1, e2):
            if e.type != self._type:
                raise TypeError(
                    f"{self.name} lives on {self._type}, got {e.type}"
                )
        out = self._fn(e1, e2)
        if not isinstance(out, GeneralizedSection):
            out = GeneralizedSection(self._type, *out)
        elif out.type != self._type:
            # the user's function returned a section of another bundle
            raise TypeError(
                f"{self.name} must return a section of {self._type}, got {out.type}"
            )
        return out

    @classmethod
    def from_components(
        cls, type_: SectionType, fn, *, name: str = "[·,·]"
    ) -> "Bracket":
        """Wrap a component-level function ``fn(*e1, *e2) -> tuple``
        (the shape of the library's bracket formulas)."""
        return cls(
            type_,
            lambda e1, e2: GeneralizedSection(type_, *fn(*e1, *e2)),
            name=name,
        )

    def twist(
        self,
        psi: BlockMatrix,
        psi_inverse: Optional[BlockMatrix] = None,
        *,
        name: Optional[str] = None,
    ) -> "Bracket":
        """[TW (7.3), arXiv:2409.11973]: ``[e₁,e₂]_Ψ = Ψ⁻¹[Ψe₁, Ψe₂]``."""
        inv = psi_inverse if psi_inverse is not None else psi.inverse()
        return Bracket(
            self._type,
            lambda e1, e2: inv(self(psi(e1), psi(e2))),
            name=name or f"{self.name}_{psi.name}",
        )


@dataclass
class AlgebroidData:
    """A bracket with its anchor, pairing and coboundary.

    * ``anchor(e) -> Expr`` — the vector field ``ρ(e)``;
    * ``pairing(e1, e2) -> tuple[Expr, ...]`` — the pairing's
      components (one scalar for ``TM ⊕ T*M``; a 1-form and a 4-form
      for the exceptional bundle);
    * ``D(pairing_components) -> GeneralizedSection`` — the coboundary
      applied to the pairing, as a section (``D⟨e₁,e₂⟩``);
    * ``lie_R(e, pairing_components) -> tuple[Expr, ...]`` — the
      R-VALUED Lie action ``ℒ^R_e`` on the pairing's components, for
      the metric-invariance condition ``ℒ^R_x g(y,z) = g([x,y],z) +
      g(y,[x,z])``. For a scalar pairing this
      is the anchor's action; for the exceptional bundle the paper's
      ``ℒ^R_{(U,ω₂,ω₅)}(r₁, r₄) = (ℒ_U r₁, ℒ_U r₄ − r₁ ∧ dω₂)`` —
      NOT the plain ``ℒ_U`` on both components.
    """

    bracket: Bracket
    anchor: Callable[[GeneralizedSection], Expr]
    pairing: Optional[Callable[..., Tuple[Expr, ...]]] = None
    D: Optional[Callable[..., GeneralizedSection]] = None
    lie_R: Optional[Callable[..., Tuple[Expr, ...]]] = None
    name: str = "E"

    @property
    def type(self) -> SectionType:
        return self.bracket.type

    def transport(
        self,
        psi: BlockMatrix,
        psi_inverse: Optional[BlockMatrix] = None,
        *,
        name: Optional[str] = None,
    ) -> "AlgebroidData":
        """The primed data of the Ψ-twist (13j): ``ρ' = ρ∘Ψ``,
        ``⟨·,·⟩' = ⟨Ψ·,Ψ·⟩``, ``D' = Ψ⁻¹∘D`` and the twisted bracket."""
        inv = psi_inverse if psi_inverse is not None else psi.inverse()
        pairing = None
        if self.pairing is not None:
            pairing = lambda e1, e2: self.pairing(psi(e1), psi(e2))
        D = None
        if self.D is not None:
            D = lambda *parts: inv(self.D(*parts))
        lie_R = None
        if self.lie_R is not None:
            # ℒ'^R_x = ℒ^R_{Ψx}: the R-representation is unchanged
            lie_R = lambda e, *parts: self.lie_R(psi(e), *parts)
        return AlgebroidData(
            bracket=self.bracket.twist(psi, inv),
            anchor=lambda e: self.anchor(psi(e)),
            pairing=pairing,
            D=D,
            lie_R=lie_R,
            name=name or f"{self.name}_{psi.name}",
        )


# ------------------------------------------------------------------ #
# Reports                                                             #
# ------------------------------------------------------------------ #


#: the statuses only THE proof kernel seals (jacopy.proof.result.certify)
_SEALED = ("CLOSED", "UNVERIFIED")


@dataclass
class CheckResult:
    """One component check. ``status`` is THE proof kernel's verdict on
    the component (``result``, a :class:`~jacopy.proof.result.ProofResult`
    built by :func:`~jacopy.proof.result.certify`): ``CLOSED``,
    ``UNVERIFIED``, ``RESIDUAL``, ``BUDGET`` or ``INVALID``; ``FAILED`` is a
    check that raised before a verdict. A sealed status (``CLOSED`` /
    ``UNVERIFIED``) is only ever the kernel's: it needs the ``result`` that
    carries it, and ``result.requires`` are the assumptions the component
    rests on. ``goal`` is the component's own goal (``node = 0``): a
    verdict is carried only when it is the kernel's verdict on THAT goal
    (K-SAG F25-4, T2b K-N3) — a source speaks only for what it is the
    source of."""

    axiom: str
    component: str
    status: str
    seconds: float
    steps: Optional[int] = None
    residual: Optional[Expr] = None
    note: str = ""
    result: object = None
    goal: object = None

    def __post_init__(self) -> None:
        from jacopy.proof.result import Goal, ProofResult

        if self.result is not None and not isinstance(self.result, ProofResult):
            raise TypeError("CheckResult.result is the kernel's ProofResult")
        if self.result is not None:
            if not isinstance(self.goal, Goal):
                raise ValueError("a check carrying the kernel's verdict names the component's goal (goal=)")
            if self.result.goal != self.goal:
                raise ValueError(f"CheckResult.result is the kernel's verdict on {self.result.goal}, "
                                 f"not on this component's goal {self.goal}")
        if self.result is not None and self.status != self.result.status:
            raise ValueError(f"CheckResult.status {self.status!r} is not the kernel's verdict {self.result.status!r}")
        if self.result is None and self.status in _SEALED:
            raise ValueError(f"a {self.status} check needs the kernel's ProofResult (result=)")

    @property
    def closed(self) -> bool:
        return self.result is not None and self.result.closed

    @property
    def requires(self):
        """The assumptions of the kernel's verdict (``()`` without one)."""
        return self.result.requires if self.result is not None else ()


@dataclass
class SuiteReport:
    title: str
    results: List[CheckResult] = field(default_factory=list)

    @property
    def all_closed(self) -> bool:
        return all(r.closed for r in self.results)

    def extend(self, other: "SuiteReport") -> "SuiteReport":
        self.results.extend(other.results)
        return self

    def __repr__(self) -> str:
        lines = [f"{self.title}"]
        for r in self.results:
            extra = f" {r.steps} steps" if r.steps is not None else ""
            lines.append(
                f"  {r.status:<8} {r.axiom:<22} {r.component:<14}"
                f" ({r.seconds:5.2f}s{extra})"
            )
            if r.residual is not None:
                lines.append(
                    f"           residual: {r.residual._repr_inner()[:140]}"
                )
            if r.note:
                lines.append(f"           note: {r.note}")
        verdict = "ALL CLOSED" if self.all_closed else "NOT ALL CLOSED"
        lines.append(f"  → {verdict}")
        return "\n".join(lines)


# ------------------------------------------------------------------ #
# The suite                                                           #
# ------------------------------------------------------------------ #


class AxiomSuite:
    """Run the Courant-type conditions of an :class:`AlgebroidData`.

    ``probe`` is the scalar function vector-valued identities act on;
    form-valued identities are evaluated on fresh vector fields named
    ``X₁, X₂, …``. The engine is assembled per check from the
    expressions involved unless one is supplied.
    """

    def __init__(
        self,
        data: AlgebroidData,
        *,
        registry: Optional[PropertyRegistry] = None,
        probe: Optional[Expr] = None,
        engine=None,
        structures: Sequence = (),
        declare_fi: bool = False,
        extra_rules: Sequence = (),
        expand_max_steps: int = 20000,
    ) -> None:
        from jacopy.central.objects import functions, vector_fields

        self.expand_max_steps = expand_max_steps
        self.data = data
        self.registry = registry if registry is not None else PropertyRegistry()
        self._probe_given = probe is not None
        self.probe = probe
        self._engine = engine
        self.structures = tuple(structures)
        self.declare_fi = declare_fi
        self.extra_rules = tuple(extra_rules)
        slots: "Tuple[Slot, ...]" = tuple(data.type)  # the section type's slots (no expression)
        self._top = max(
            (_slot_degree(s) for s in slots if s.kind == "form"), default=0
        )
        self.last_engine = None

    def _normalize(self, engine, node: Expr):
        """THE proof kernel's verdict (:func:`~jacopy.proof.result.certify`)
        on ``node = 0`` from the engine normal form with this suite's
        expansion budget (the library default of 1024 rewrites is too
        small for the rotated exceptional 4-form checks; a true cycle
        still trips the bound, just later): the recorded normalization
        (:func:`jacopy.proof.normalize.normalize`, 12 rounds) is the
        proposed chain; the kernel types the goal, replays the chain and
        derives its requirements (the model oracle runs on a sealed
        verdict, default off). A normalization that is not a fixpoint
        raises :class:`~jacopy.proof.normalize.NormalizationBudgetExceeded`."""
        from jacopy.proof.chain import ProofChain
        from jacopy.proof.normalize import normalize
        from jacopy.proof.result import Goal, certify

        nf = normalize(engine, node, self.registry, rounds=12, max_steps=self.expand_max_steps,
                       record=True, whole_steps=True)
        nf.require("axiom suite normal form")
        return certify(Goal(node, Integer(0)), ProofChain(list(nf.chain)), registry=self.registry,
                       max_steps=self.expand_max_steps, engine=engine, oracle_kw={"source": "axiom_suite"},
                       residual=None if nf.expr == Integer(0) else nf.expr)

    @staticmethod
    def _check(axiom: str, component: str, node: Expr, res, seconds: float) -> CheckResult:
        """A :class:`CheckResult` carrying the kernel's verdict ``res`` on the
        component's goal ``node = 0``."""
        from jacopy.proof.result import Goal

        return CheckResult(axiom, component, res.status, seconds, steps=len(res.chain),
                           residual=res.residual, note="" if res.closed else res.reason[:160], result=res,
                           goal=Goal(node, Integer(0)))

    # ---- fresh evaluation symbols ---------------------------------- #

    @staticmethod
    def _names_in(*exprs: Expr) -> set:
        """Every atom display name occurring in ``exprs`` (operator
        slots included) — the set the evaluation symbols must avoid
        (a user vector named ``X₁`` colliding with the evaluation slot
        ``X₁`` could make a non-zero symmetric defect evaluate to 0 by
        repeated contraction). Every name reachable through the IDENTITY
        of the expressions (THE fresh-name service's view,
        :func:`jacopy.core.fresh.names_in`), not their printed form."""
        from jacopy.core.fresh import names_in

        return set(names_in(*exprs))

    def _fresh_vectors(self, k: int, avoid: set):
        """``k`` fresh evaluation vector fields: names outside ``avoid`` and
        nobody's in the registry (no declaration involves them, no class or
        predicate declaration answers for them; K-SAG F25G4 T1 K-2)."""
        from jacopy.central.objects import vector_fields
        from jacopy.central.objects.vector_field import VectorField
        from jacopy.core.fresh import fresh_unclaimed_name

        if not k:
            return ()
        taken = set(avoid)
        names = []
        for i in range(1, k + 1):
            n = fresh_unclaimed_name(f"ξ{_sub(i)}", avoid_names=taken, registry=self.registry, make=VectorField)
            taken.add(n)
            names.append(n)
        return vector_fields(" ".join(names))

    def _fresh_probe(self, avoid: set, exprs=()) -> Expr:
        """THE probe of a vector-valued component: a generic function
        certified by THE judge (:func:`jacopy.proof.kernel.extensionality.
        require_generic_function` for a given probe,
        :func:`~jacopy.proof.kernel.extensionality.fresh_generic_function`
        for the default). A probe carrying any property besides being a
        function (a constant, a declared ``Scalar``) is not a faithful test
        of a vector identity: a vector field acting on it may vanish
        (K-SAG F25-5 T5-C1). ``exprs`` are the expressions checked (the
        certificate's claim); ``avoid`` the names they hold."""
        from jacopy.core.expr import Symbol
        from jacopy.proof.kernel.extensionality import fresh_generic_function, require_generic_function

        if self._probe_given:
            if not isinstance(self.probe, Symbol):
                # a COMPOSITE probe is not a faithful test even when
                # its atoms are fresh: h = f·g is annihilated by the
                # non-zero vector field X(h)Y − Y(h)X
                raise ValueError(
                    f"the probe {self.probe._repr_inner()!r} is not a "
                    "function SYMBOL — a vector-valued identity is a "
                    "faithful test only on an independent scalar "
                    "symbol (a composite such as f·g can be killed by "
                    "a non-zero vector field); pass an atomic probe"
                )
            from jacopy.core.fresh import atom_name

            if atom_name(self.probe) in avoid:
                raise ValueError(
                    f"the probe function {self.probe._repr_inner()!r} "
                    "occurs in the expression being checked — a "
                    "vector-valued identity evaluated on a symbol it "
                    "contains is not a faithful test; pass an "
                    "independent probe"
                )
            if self._scalar_degree(self.probe) != 0:
                # a symbol declared as a p-form generator (or not
                # declared at all) is not a C∞ function: a vector
                # field acting on it is not the probe of a vector
                # identity
                raise ValueError(
                    f"the probe {self.probe._repr_inner()!r} is not a "
                    "declared degree-0 scalar function on this registry"
                )
            # THE judge: a generic function (no other property, its name
            # nobody else's); its refusal says why
            require_generic_function(self.probe, avoid=tuple(exprs), registry=self.registry)
            return self.probe
        return fresh_generic_function(avoid=tuple(exprs), hint="ħ", registry=self.registry).atom

    def _scalar_degree(self, sym) -> Optional[int]:
        """The registry's declared degree of ``sym`` as an int, or
        ``None`` when undeclared / symbolic."""
        from jacopy.central.objects.kind import declared_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0)

        if self.registry is None:
            return None
        degree = declared_degree(sym, self.registry)
        if degree is None:
            return None
        try:
            return degree.as_int()
        except ValueError:
            return None

    @property
    def last_report(self) -> List[str]:
        """Assembly report of the most recently built engine."""
        from jacopy.research.engine_assembly import assembly_report

        return assembly_report(self.last_engine) if self.last_engine is not None else []

    # ---- machinery ------------------------------------------------ #

    def engine_for(self, *exprs: Expr):
        if self._engine is not None:
            return self._engine
        from jacopy.research.engine_assembly import assemble_engine

        eng = assemble_engine(
            *exprs,
            registry=self.registry,
            structures=self.structures,
            declare_fi=self.declare_fi,
            extra=self.extra_rules,
        )
        self.last_engine = eng
        return eng

    def _evaluate(self, comp: Expr, slot: Slot, *, avoid: Optional[set] = None) -> Expr:
        """The scalar/evaluated face of one component, on evaluation
        symbols FRESH with respect to ``comp`` (names not occurring in
        it)."""
        avoid = self._names_in(comp) if avoid is None else avoid
        if slot.kind == "vector":
            return Act(comp, self._fresh_probe(avoid, (comp,)))
        if slot.kind == "function":
            return comp
        k = _slot_degree(slot)
        if k == 0:
            return comp
        slots = self._fresh_vectors(k, avoid)
        if k == 1:
            return Pairing(comp, slots[0])
        return MultiEval(
            comp, *slots, alternating=True, slot_kind="vector"
        )

    def _zero_by_components(
        self, axiom: str, diff: GeneralizedSection
    ) -> SuiteReport:
        from jacopy.packages.poisson.tilde import normalized_by  # noqa: F401 - loads the tilde rules

        rep = SuiteReport(axiom)
        for comp, slot in zip(diff, diff.type):
            node = self._evaluate(comp, slot)
            eng = self.engine_for(node)
            t = time.time()
            res = self._normalize(eng, node)
            rep.results.append(self._check(axiom, slot.label, node, res, time.time() - t))
        return rep

    # ---- the axioms ----------------------------------------------- #

    def right_leibniz(
        self, e1: GeneralizedSection, e2: GeneralizedSection, f: Expr
    ) -> SuiteReport:
        """``[e₁, f·e₂] = f·[e₁,e₂] + (ρ(e₁)f)·e₂``."""
        br, rho = self.data.bracket, self.data.anchor
        diff = (
            br(e1, e2.scale(f))
            - br(e1, e2).scale(f)
            - e2.scale(Act(rho(e1), f))
        )
        return self._zero_by_components("right-Leibniz", diff)

    def symmetric_part(
        self, e1: GeneralizedSection, e2: GeneralizedSection
    ) -> SuiteReport:
        """``[e₁,e₂] + [e₂,e₁] = D⟨e₁,e₂⟩``."""
        if self.data.pairing is None or self.data.D is None:
            raise ValueError("symmetric part needs a pairing and D")
        br = self.data.bracket
        diff = br(e1, e2) + br(e2, e1) - self.data.D(
            *self.data.pairing(e1, e2)
        )
        return self._zero_by_components("symmetric part", diff)

    def metric_invariance(
        self,
        e1: GeneralizedSection,
        e2: GeneralizedSection,
        e3: GeneralizedSection,
    ) -> SuiteReport:
        """``ℒ^R_{e₁} g(e₂,e₃) = g([e₁,e₂], e₃) + g(e₂, [e₁,e₃])`` —
        the metric-invariance condition with the R-VALUED action
        ``lie_R`` of the data, checked per pairing component (a
        scalar component directly, a ``k``-form component on ``k``
        fresh vector slots)."""
        from jacopy.packages.poisson.tilde import normalized_by  # noqa: F401 - loads the tilde rules
        from jacopy.research.sections import Slot

        if self.data.pairing is None or self.data.lie_R is None:
            raise ValueError("metric invariance needs a pairing and lie_R")
        br, g, LR = self.data.bracket, self.data.pairing, self.data.lie_R
        g23 = tuple(g(e2, e3))
        lhs = tuple(LR(e1, *g23))
        r1 = tuple(g(br(e1, e2), e3))
        r2 = tuple(g(e2, br(e1, e3)))
        n = len(g23)
        if n == 0:
            raise ValueError("the pairing returned no components")
        if not (len(lhs) == len(r1) == len(r2) == n):
            raise ValueError(
                "metric invariance: the pairing has "
                f"{n} component(s) but lie_R returned {len(lhs)} "
                f"(and the bracket-side pairings {len(r1)}/{len(r2)}) "
                "— the R-valued action must map the pairing's value "
                "space to itself"
            )
        rep = SuiteReport("metric invariance")
        for i, (l, a, b) in enumerate(zip(lhs, r1, r2)):
            comp = Sum(l, Neg(a), Neg(b))
            k = _form_degree(comp, self.registry)
            slot = Slot("function") if not k else Slot("form", k, f"pairing component {i + 1} ({k}-form)")
            node = self._evaluate(comp, slot)
            eng = self.engine_for(node)
            t = time.time()
            res = self._normalize(eng, node)
            rep.results.append(self._check("metric invariance",
                                           slot.label if k else f"pairing component {i + 1} (scalar)",
                                           node, res, time.time() - t))
        return rep

    def anchor_morphism(
        self, e1: GeneralizedSection, e2: GeneralizedSection
    ) -> SuiteReport:
        """``ρ([e₁,e₂]) = [ρe₁, ρe₂]_Lie`` (probed); a residual here
        is the *obstruction* (the Poisson condition's analogue)."""
        from jacopy.central.tangent.lie_bracket import lie_bracket
        from jacopy.packages.poisson.tilde import normalized_by  # noqa: F401 - loads the tilde rules

        br, rho = self.data.bracket, self.data.anchor
        body = Sum(rho(br(e1, e2)), Neg(lie_bracket(rho(e1), rho(e2))))
        node = Act(body, self._fresh_probe(self._names_in(body), (body,)))
        eng = self.engine_for(node)
        t = time.time()
        res = self._normalize(eng, node)
        rep = SuiteReport("anchor morphism")
        rep.results.append(self._check("anchor morphism", "ρ on probe", node, res, time.time() - t))
        return rep

    def jacobi(
        self,
        e1: GeneralizedSection,
        e2: GeneralizedSection,
        e3: GeneralizedSection,
        *,
        max_steps: int = 20000,
        components: Optional[Sequence[int]] = None,
    ) -> SuiteReport:
        """Leibniz–Jacobi ``[e₁,[e₂,e₃]] = [[e₁,e₂],e₃] + [e₂,[e₁,e₃]]``
        through the bracket-identity repair loop (bounded by
        ``max_steps``; FAILED is reported honestly)."""
        from jacopy.central.tangent.cartan import (
            prove_with_bracket_identities,
        )
        from jacopy.proof.strategies import ProofFailure

        br = self.data.bracket
        diff = br(e1, br(e2, e3)) - br(br(e1, e2), e3) - br(e2, br(e1, e3))
        rep = SuiteReport("Leibniz-Jacobi")
        for i, (comp, slot) in enumerate(zip(diff, diff.type)):
            if components is not None and i not in components:
                continue
            avoid = self._names_in(comp)
            node = self._evaluate(comp, slot, avoid=avoid)
            eng = self.engine_for(node)
            t = time.time()
            try:
                res = prove_with_bracket_identities(
                    node,
                    Integer(0),
                    self._fresh_probe(avoid, (comp,)),
                    registry=self.registry,
                    engine=eng,
                    max_steps=max_steps,
                )
                rep.results.append(self._check("Leibniz-Jacobi", slot.label, node, res, time.time() - t))
            except ProofFailure as exc:
                rep.results.append(
                    CheckResult(
                        "Leibniz-Jacobi", slot.label, "FAILED",
                        time.time() - t, note=str(exc)[:160],
                    )
                )
        return rep

    def run(
        self,
        e1: GeneralizedSection,
        e2: GeneralizedSection,
        f: Expr,
        *,
        e3: Optional[GeneralizedSection] = None,
        jacobi_max_steps: int = 20000,
    ) -> SuiteReport:
        """The Courant-type conditions this suite knows: right-Leibniz,
        symmetric part (if pairing/D given), anchor morphism, and —
        when ``e3`` is given — metric invariance (if ``lie_R`` given)
        and Leibniz–Jacobi. It is NOT every calculus/compatibility
        condition of a Drinfel'd double (the Appendix-D families are
        separate provers); the report title says what ran."""
        rep = SuiteReport(f"axiom suite for {self.data.name} on {self.data.type}")
        rep.extend(self.right_leibniz(e1, e2, f))
        if self.data.pairing is not None and self.data.D is not None:
            rep.extend(self.symmetric_part(e1, e2))
        rep.extend(self.anchor_morphism(e1, e2))
        if e3 is not None:
            if self.data.pairing is not None and self.data.lie_R is not None:
                rep.extend(self.metric_invariance(e1, e2, e3))
            rep.extend(self.jacobi(e1, e2, e3, max_steps=jacobi_max_steps))
        return rep


def _form_degree(expr: Expr, registry) -> int:
    """Concrete form degree of ``expr`` (0 for scalars); raises when
    undeterminable — a pairing component must have a known degree."""
    from jacopy.algebra.derivation import degree_of

    try:
        k = degree_of(expr, registry).as_int()
    except ValueError as exc:
        raise ValueError(
            "pairing component of undeterminable degree: "
            + expr._repr_inner()[:80]
        ) from exc
    return k or 0


def _sub(n: int) -> str:
    return "".join("₀₁₂₃₄₅₆₇₈₉"[int(c)] for c in str(n))
