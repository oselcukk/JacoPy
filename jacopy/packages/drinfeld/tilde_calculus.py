"""
The Nambu tilde calculus IS a calculus — App D instantiation of the
drinfeld paper [DD = arXiv:2312.06584], eqs DD (D.5)-(D.13)
(JHEP numbering; arXiv v1 (9.17)-(9.25)).

The double and twist modules built the tilde elements ``ℒ̃`` (:func:`~jacopy.
packages.drinfeld.double.lie_tilde_nambu`), ``ι̃_ω V = ι_V ω`` and
``d̃ = −Πd`` from a ``(p+1)``-vector Π. Here they are shown to
satisfy the CALCULUS conditions DD (C.1)-(C.3)/(4.34) in their tilde
instantiation:

    DD (D.5)  ℒ̃_ω ℒ̃_η W − ℒ̃_η ℒ̃_ω W − ℒ̃_{[ω,η]_Kos} W = 0,
    DD (D.6)  ℒ̃_ω 𝒦̃_η W − 𝒦̃_η ℒ̃_ω W − 𝒦̃_{[ω,η]_Kos} W = 0,
    DD (D.7)  ℒ̃_ω 𝒦̃_η W + 𝒦̃_η 𝒦̃_ω W − 𝒦̃_{[ω,η]_Kos} W = 0,

with ``𝒦̃_η = −ℒ̃_η + d̃ ι̃_η``. THE assumption is the fundamental
identity in its bracket-morphism face (the paper: "Π is a morphism
of brackets"), consumed as the opt-in declaration
:class:`NambuMorphismDeclaration`:

    [Πω, Πη]_Lie → Π [ω, η]_Kos

— exactly ``R′ = 0`` (the R-twist). Without the declaration the
conditions honestly FAIL with the R-twist as the residual; the Lie
side enters through cited vector-field Jacobi instances (the repair
loop). The simple Jacobi compatibility conditions DD (D.9), (D.12),
(D.13) — the ones the paper closes by ``d² = 0`` / Cartan relations
alone — are declaration-free.
"""

from __future__ import annotations
import contextvars

from jacopy.core.order import precedes
from jacopy.core.trust import owner_of as _t_owner_of
from jacopy.core.trust import same_value as _same_value

from typing import List, Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ProofFailure
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.packages.drinfeld.double import lie_tilde_nambu
from jacopy.packages.poisson.nambu import (
    NambuSharpVF,
    nambu_koszul_bracket,
)

# Structure-free Cartan rule, moved to the central layer; re-exported
# here (the SAME class object).
from jacopy.central.tangent.cartan_rules import (  # noqa: F401  (re-export)
    LieIotaCommutatorDefinition,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def iota_tilde(U: Expr, eta: Expr) -> Expr:
    """``ι̃_η U := ι_U η`` — the tilde interior [DD (6.7)]."""
    return Act(Interior(U), eta)


def d_tilde(N, x: Expr) -> Expr:
    """``d̃ x := −Π d x`` — the tilde differential [DD (6.7)]."""
    return Neg(N.sharp_vf(d(x)))


def kappa_tilde_nambu(N, eta: Expr, W: Expr) -> Expr:
    """``𝒦̃_η W := −ℒ̃_η W + d̃ ι̃_η W`` [DD (4.16), the tilde-side
    counterpart of DD (4.14)]."""
    return Sum(
        Neg(lie_tilde_nambu(N, eta, W)),
        d_tilde(N, iota_tilde(W, eta)),
    )


class NambuMorphismDeclaration(Definition):
    """DECLARED fundamental identity, bracket-morphism face
    [DD (6.9) / the vanishing of the R-twist]:

        [Πω, Πη]_Lie → Π [ω, η]_Kos.

    Opt-in — Π must be Nambu-Poisson for this to hold; without the
    declaration the calculus conditions fail with the R-twist as the
    honest residual. Terminating direction: a bracket of two sharps
    becomes a single sharp."""

    role = "assumption"  # a declared axiom, not a definition
    source = cite("CatalOzerDoganYetismisoglu2024", "Eq. (6.9)")

    anchor = LieBracketVF

    def __init__(self, structure) -> None:
        self._N = structure
        self.owner = structure  # the licence owner IS the structure the rule operates on (sealed)
        self.name = (
            "declared FI (bracket morphism): "
            "[Πω, Πη] = Π[ω,η]_Kos"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, LieBracketVF):
            return False
        X, Y = expr.X, expr.Y
        return (
            isinstance(X, NambuSharpVF)
            and isinstance(Y, NambuSharpVF)
            and _same_value(X.pi, self._N.pi)
            and _same_value(Y.pi, self._N.pi)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return self._N.sharp_vf(
            nambu_koszul_bracket(self._N, expr.X.omega, expr.Y.omega)
        )


def _typed_vector(v: Expr) -> bool:
    """``v`` is a vector by THE typing (:func:`~jacopy.central.objects.kind.kind_of`,
    in the proof context's registry)."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.proof.registry_facts import current_context

    ctx = current_context()
    return kind_of(v, ctx[0] if ctx is not None else None).kind == "vector"


class InteriorAnticommuteDefinition(Definition):
    """``ι_X ι_Y x → −ι_Y ι_X x`` when ``(X, Y)`` violates the
    canonical order — alternation of forms, applied as a sorting
    rewrite so composed interiors reach one normal form (strictly
    order-reducing, hence terminating)."""

    #: a theorem written as a rule, accepted without a derivation (K-SAG F26 labelling round)
    accepted_theorem = True

    name = "interior anticommutation: ι_X ι_Y = −ι_Y ι_X (canonical order)"
    anchor = Act

    def _parts(self, expr: Expr):
        if not (
            isinstance(expr, Act)
            and isinstance(expr.op, Interior)
        ):
            return None
        inner = expr.arg
        sign = False
        if isinstance(inner, Neg):
            sign = True
            inner = inner.arg
        if not (
            isinstance(inner, Act)
            and isinstance(inner.op, Interior)
        ):
            return None
        X = expr.op.vector
        Y = inner.op.vector
        # ι_X ι_Y = −ι_Y ι_X is the graded commutation of two DEGREE −1
        # operators: both subscripts must be vectors by THE typing (a
        # bivector subscript is even and would commute — T2b L1-1 —, an
        # undeclared or undefined one has no degree at all)
        if not (_typed_vector(X) and _typed_vector(Y)):
            return None
        # Canonical order: SHARP-subscripted interiors outermost
        # (so ι_W ι_{Πω} → −ι_{Πω} ι_W and the FI pairing-swap rule
        # can see the sharp directly under d), then THE structural order
        # (jacopy.core.order.precedes), never the printed text: a display
        # name is no part of the identity, and two equal terms get one
        # chain (K-SAG F26 ADSIRA)
        x_sharp, y_sharp = isinstance(X, NambuSharpVF), isinstance(Y, NambuSharpVF)
        if x_sharp != y_sharp:
            if x_sharp:
                return None
        elif not precedes(Y, X):
            return None
        return sign, X, Y, inner.arg

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return self._parts(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        sign, X, Y, x = self._parts(expr)
        core = Act(Interior(Y), Act(Interior(X), x))
        return core if sign else Neg(core)


def _is_cartan_tm_d(op) -> bool:
    """Is ``op`` the ``d`` of the TM Cartan calculus? The fundamental
    identity is a statement about that calculus only; the shared
    default-reject scope guard ``belongs_to`` (calculus OBJECT identity,
    reserved ``Cartan-TM`` name) decides."""
    from jacopy.central.calculus.bracket_calculus import belongs_to
    from jacopy.central.tangent.exterior import CARTAN_TM

    return belongs_to(op, CARTAN_TM)


def pairing_swap_site(N, expr: Expr):
    """``(a, b)`` when ``expr`` is ``Π(d(ι_{Πa} b))`` of ``N`` under the
    TM Cartan ``d`` (:func:`_is_cartan_tm_d`) with ``b`` before ``a`` in
    THE structural order (:func:`jacopy.core.order.precedes`): a site the
    FI pairing-swap consequence (:func:`fi_pairing_swap`) orients to
    ``−Π(d(ι_{Πb} a))``. ``None`` otherwise (under the ``d`` of any other
    calculus the swap is no consequence of the FI)."""
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative

    if not (isinstance(expr, NambuSharpVF) and _same_value(expr.pi, N.pi)):
        return None
    slot = expr.omega
    if not (isinstance(slot, Act) and isinstance(slot.op, ExteriorDerivative) and _is_cartan_tm_d(slot.op)):
        return None
    inner = slot.arg
    if not (
        isinstance(inner, Act)
        and isinstance(inner.op, Interior)
        and isinstance(inner.op.vector, NambuSharpVF)
        and _same_value(inner.op.vector.pi, N.pi)
    ):
        return None
    a = inner.op.vector.omega
    b = inner.arg
    if not precedes(b, a):  # THE structural order (jacopy.core.order)
        return None
    return a, b


def pairing_swap_record(declaration, N, a: Expr, b: Expr, registry, *, engine, name: Optional[str] = None,
                        source=None):
    """``Π(dι_{Πa}b) = −Π(dι_{Πb}a)`` DERIVED from ``declaration`` (a
    declared rule of ``N`` rewriting a bracket of two sharps ``[Πa,Πb]``:
    the fundamental identity, or a twisted one whose twist is
    antisymmetric) by THE engine (:mod:`jacopy.proof.instances`):

    * ``[Πa,Πb] + [Πb,Πa] = NF`` — the recorded normalization by
      ``declaration`` and the DEFINITIONS of ``engine`` (Koszul bracket,
      Cartan magic, sharp linearity), the bracket orientation left out;
    * ``[Πa,Πb] + [Πb,Πa] = 0`` — Lie antisymmetry (the bracket orientation
      theorem);
    * ``NF = 0`` — the first read backwards, then the second
      (:func:`jacopy.proof.instances.zero_in_face`); ``NF`` is the
      Koszul symmetric part ``Π(dι_{Πa}b) + Π(dι_{Πb}a)`` in normal form;
    * ``Π(dι_{Πa}b) = −Π(dι_{Πb}a)`` — that record cited.

    Every record replays; the requirements name ``declaration`` by its own
    name (no other declaration). A pair the derivation does not reach
    raises :class:`~jacopy.proof.strategies.ProofFailure` (never a
    hand-built record)."""
    from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition
    from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition
    from jacopy.core.traverse import iter_nodes
    from jacopy.proof.expansion import ExpansionEngine, effective_role
    from jacopy.proof.instances import normal_form_record, proved, zero_in_face
    from jacopy.proof.theorems import TheoremDefinition

    Pa, Pb = N.sharp_vf(a), N.sharp_vf(b)
    lhs = N.sharp_vf(d(Act(Interior(Pa), b)))
    rhs = Neg(N.sharp_vf(d(Act(Interior(Pb), a))))
    name = name or f"FI pairing swap at ({a._repr_inner()}, {b._repr_inner()})"
    defs = [
        r for r in engine.definitions
        if effective_role(r) == "definition" and not isinstance(r, BracketOrientationDefinition)
    ]
    seed = Sum(LieBracketVF(Pa, Pb), LieBracketVF(Pb, Pa))
    both = normal_form_record(ExpansionEngine([declaration] + defs, registry=registry), seed, registry,
                              name=f"{name}: both orientations")
    if both.rhs == Integer(0):
        # the symmetric part vanishes by the definitions alone (p = 1: the
        # pairing evaluation's alternation): the swap is definitional
        return proved(name, lhs, rhs, defs + [SlotZeroDefinition()], registry=registry,
                      statement="Π(dι_{Πa}b) = −Π(dι_{Πb}a) (definitional here)", source=source)
    if any(isinstance(n, LieBracketVF) for n in iter_nodes(both.rhs)):
        raise ProofFailure(f"{name}: the declaration does not reduce [Πa,Πb] + [Πb,Πa] to its Koszul face")
    antisym = proved(f"{name}: Lie antisymmetry", seed, Integer(0), [BracketOrientationDefinition(registry)],
                     registry=registry)
    zero = zero_in_face(f"{name}: Koszul symmetric part", seed, [antisym],
                        engine=ExpansionEngine([declaration], registry=registry), registry=registry, face=both,
                        source=source)
    return proved(name, lhs, rhs, [TheoremDefinition(zero), declaration] + defs + [SlotZeroDefinition()],
                  registry=registry, statement="FI consequence: Π(dι_{Πa}b) = −Π(dι_{Πb}a)", source=source)


def fi_pairing_swap(engine, N, a: Expr, b: Expr, registry):
    """THE consequence of the declared fundamental identity at ``(a, b)``:
    ``Π(dι_{Πa}b) = −Π(dι_{Πb}a)`` (FI at both orderings, Lie
    antisymmetry, the Koszul symmetric part ``[a,b] + [b,a] = dι_{Πa}b +
    dι_{Πb}a``) — the g_Z family of the DD (D.5)-(D.7) diagnosis. A
    DERIVED record (:func:`pairing_swap_record`) resting on the FI
    declaration alone; ``None`` when ``N`` does not declare the FI on
    ``engine`` (then there is no consequence)."""
    fi = _fi_rule(engine, N)
    if fi is None:
        return None
    return pairing_swap_record(fi, N, a, b, registry, engine=engine, source=NambuMorphismDeclaration.source)


def cite_pairing_swaps(engine, N, exprs, registry, *, derive, seen=None) -> list:
    """Register on ``engine`` a derived pairing-swap record
    (``derive(a, b)``: :func:`fi_pairing_swap` or another
    :func:`pairing_swap_record`) for every site
    (:func:`pairing_swap_site`) of ``N`` in ``exprs`` not in ``seen``.
    A site the derivation does not reach is left alone (its terms stay in
    the residual). Returns the records registered."""
    from jacopy.core.traverse import iter_nodes
    from jacopy.proof.theorems import TheoremDefinition

    seen = set() if seen is None else seen
    out = []
    for expr in exprs:
        for node in iter_nodes(expr):
            site = pairing_swap_site(N, node)
            if site is None or site in seen:
                continue
            seen.add(site)
            try:
                record = derive(*site)
            except ProofFailure:
                continue
            if record is None:
                return out
            engine.register(TheoremDefinition(record))
            out.append(record)
    return out


#: at most this many proof attempts, each with the pairing-swap records its
#: predecessor's residual called for (:func:`retry_with_pairing_swaps`)
_SWAP_ROUNDS = 4


def retry_with_pairing_swaps(N, attempt, *, make_engine, registry, declaration=None, source=None):
    """``attempt(engine)`` (a :class:`~jacopy.proof.result.ProofResult`) on
    ``make_engine()``; while its RESIDUAL shows pairing-swap sites of
    ``N`` (:func:`pairing_swap_site`), a fresh engine holding the records
    derived so far (registered BEFORE ``attempt`` adds anything of its
    own) is tried again. The records come from the declared FI of ``N``
    on the engine (:func:`fi_pairing_swap`) or, with
    ``declaration(engine)`` given, from the rule it returns
    (:func:`pairing_swap_record`; e.g. a twisted FI). No declaration on
    the engine: no record, the first verdict stands."""
    from jacopy.proof.theorems import TheoremDefinition

    seen: set = set()
    swaps: list = []
    res = None
    for _round in range(_SWAP_ROUNDS):
        engine = make_engine()
        for record in swaps:
            engine.register(TheoremDefinition(record))
        res = attempt(engine)
        if res.status != "RESIDUAL" or res.residual is None:
            return res
        if declaration is None:
            def derive(a, b, _e=engine):
                return fi_pairing_swap(_e, N, a, b, registry)
        else:
            rule = declaration(engine)

            def derive(a, b, _e=engine, _r=rule):
                return pairing_swap_record(_r, N, a, b, registry, engine=_e, source=source)
        new = cite_pairing_swaps(engine, N, [res.residual], registry, seen=seen, derive=derive)
        if not new:
            return res
        swaps.extend(new)
    return res


#: the record cited by the swap rule's rewrite just made (per caller context,
#: never on the rule: a rule is an immutable value shared by every thread and
#: task); read by the engine when it builds that rewrite's step
_SWAP_CITED = contextvars.ContextVar("jacopy_fi_pairing_swap_cited", default=None)

_SITE_CITATION = []  # the site-citation class, built once on first use (see _site_citation)


def _site_citation(derive):
    """The derived pairing-swap record at ONE site, proved lazily by
    ``derive()`` (:func:`fi_pairing_swap`) in the evidence scope of
    :class:`~jacopy.packages.generalized._cited_rule.CitedTheoremMixin`
    (a site the derivation does not reach stays inert). Not a rule. The
    class is built on first use: the mixin's package imports this module."""
    if not _SITE_CITATION:
        from jacopy.packages.generalized._cited_rule import CitedTheoremMixin

        class _SwapSiteCitation(CitedTheoremMixin):
            def __init__(self, derive) -> None:
                self._derive = derive

            def _prove_cited(self):
                record = self._derive()
                if record is None:
                    raise ProofFailure("no declared fundamental identity: no pairing-swap consequence")
                return record

        _SITE_CITATION.append(_SwapSiteCitation)
    return _SITE_CITATION[0](derive)


class FIPairingSwapConsequence(Definition):
    """The pairing swap ``Π(dι_{Πa}b) → −Π(dι_{Πb}a)`` at the sites of
    :func:`pairing_swap_site` (the TM Cartan ``d``; ``b`` before ``a`` in
    THE structural order), CITED at each site from the record
    :func:`pairing_swap_record` DERIVES there from the structure's declared
    fundamental identity (:func:`fi_pairing_swap`) — never a hand-stamped
    rule.

    The tilde engine of a structure that declares the FI carries it
    (:func:`nambu_tilde_engine`): the recipe is the structure's declaration
    and this engine assembly; the record at each site is derived. Every
    firing's step cites the site's record (``cites``; foundational mode
    inlines its chain), so a result resting on it lists the FI declaration
    in its requirements (no other declaration) and the record's chain
    replays. The derivation runs on the structure's own tilde engine
    without this rule (``_tilde_engine(..., swap=False)``)."""

    role = "theorem"  # each firing cites a derived theorem (the site's record)
    source = NambuMorphismDeclaration.source

    anchor = NambuSharpVF

    def __init__(self, structure, registry=None) -> None:
        self._N = structure
        self._registry = registry
        self.owner = structure  # the records are derived on this structure (sealed)
        self.name = "theorem (derived from the declared FI): Π(dι_{Πa}b) = −Π(dι_{Πb}a)"
        # private caches: the derivation engine, one lazy citation per site
        self._engine = None
        self._sites = {}

    def requirements(self, expr: Expr):
        # no precondition of its own: each firing cites a record whose
        # requirements (the declared FI) flow through ``cites``
        return ()

    def _derivation_engine(self):
        if self._engine is None:
            self._engine = _tilde_engine(self._N, self._registry, swap=False)
        return self._engine

    def _record(self, expr: Expr):
        site = pairing_swap_site(self._N, expr)
        if site is None:
            return None
        cited = self._sites.get(site)
        if cited is None:
            a, b = site

            def derive(_a=a, _b=b):
                return fi_pairing_swap(self._derivation_engine(), self._N, _a, _b, self._registry)

            cited = self._sites.setdefault(site, _site_citation(derive))
        if not cited._licensed():
            return None
        record = cited.theorem
        # the record states exactly this site (default reject)
        return record if _same_value(record.lhs, expr) else None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry) and self._record(expr) is not None

    def _matches_shape(self, expr: Expr) -> bool:
        return pairing_swap_site(self._N, expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        record = self._record(expr)
        if record is None:
            raise ProofFailure(f"{self.name}: no derived record at {expr._repr_inner()[:100]}")
        _SWAP_CITED.set((id(self), record))
        return record.rhs

    @property
    def theorem(self):
        """The record cited by the rewrite this rule just made in this context
        (the engine reads it when it builds that step); ``None`` before."""
        held = _SWAP_CITED.get()
        return held[1] if held is not None and held[0] == id(self) else None

    def theorem_proof_builder(self):
        def build(expr) -> ProofChain:
            record = self._record(expr)
            return record.proof if record is not None else ProofChain([])

        return build


def fi_consequence_rules(N, registry=None) -> List[Definition]:
    """The rules ``N``'s declared fundamental identity licenses BEYOND its
    own ``engine_rules``: :class:`FIPairingSwapConsequence` when ``N`` is a
    Nambu structure that declares the FI, else nothing.

    ONE source for every engine that carries ``N``: the tilde engine ``N``
    hosts (:func:`_tilde_engine`) and an assembled engine where ``N`` is a
    member (:func:`~jacopy.research.engine_assembly.assemble_engine`), so
    the order of structures never decides whether the swap is available.
    Each rule is bound to ``N`` (owner sealed; key ``(class, N's name)``):
    two FI-declaring structures carry two rules, never one deduplicated.

    The declaration is read through the structure's own provider: the
    swap rides exactly where ``N`` contributes its declared FI rule
    (:class:`NambuMorphismDeclaration`, ``engine_rules(phase="declared")``)."""
    from jacopy.core.trust import _bind_structure
    from jacopy.packages.poisson.nambu import NambuPoissonStructure

    if not isinstance(N, NambuPoissonStructure):
        return []
    if not any(type(r) is NambuMorphismDeclaration for r in N.engine_rules(registry, phase="declared")):
        return []
    rule = FIPairingSwapConsequence(N, registry)
    _bind_structure(rule, N, identity=(type(rule).__name__, N.name))
    return [rule]


def tilde_zero_result(N, node: Expr, *, registry, declare_fi: bool, max_steps: int) -> ProofResult:
    """``node = 0`` by :class:`~jacopy.proof.strategies.ExpandAndSimplify`
    on :func:`nambu_tilde_engine`, the FI pairing swap cited as derived
    records where the residual shows it
    (:func:`retry_with_pairing_swaps`)."""
    from jacopy.proof.strategies import ExpandAndSimplify

    return retry_with_pairing_swaps(
        N,
        lambda engine: _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine,
                                     max_steps=max_steps),
        make_engine=lambda: _tilde_engine(N, registry, declare_fi=declare_fi), registry=registry,
    )


from jacopy.packages.poisson.core import pairing_roles  # noqa: E402  (THE role read of a pairing)


class NambuSharpPairingEvalDefinition(Definition):
    """Evaluation view of the sharp: ``⟨β, Πω⟩ → Π(α₁,…,α_p, β)``
    when ``ω = α₁∧…∧α_p`` decomposes into 1-forms (a single 1-form
    at p = 1) — definitional, the Pairing face of the sharp's
    contraction (the action face is
    :class:`~jacopy.packages.poisson.nambu.NambuSharpActionDefinition`).
    At p = 1 it lets the canonical alternating sort merge ``⟨η,Πω⟩``
    with ``−⟨ω,Πη⟩`` (the g_Z degeneration); at p ≥ 2 on a
    decomposable coframe wedge it produces the multivector's frame
    components (the manuscript Eq. (4.13) ↔ ⊛ bridge of an unpublished
    manuscript (in preparation); the label is unverified — NOT DD (4.13), which
    is the symmetric-part decomposition). Opaque p-forms
    stay inert (honest)."""

    anchor = None  # Pairing (set in __init__)

    def __init__(self, structure, registry=None) -> None:
        from jacopy.core.pairing import Pairing

        self._N = structure
        self._registry = registry
        self.anchor = Pairing
        self.name = (
            "Nambu sharp pairing evaluation: ⟨β, Πω⟩ = Π(α₁,…,α_p, β) "
            "on decomposable ω"
        )

    def _legs(self, omega: Expr):
        from jacopy.algebra.derivation import degree_of
        from jacopy.core.symbolic_degree import Degree
        from jacopy.core.wedge import Wedge

        from jacopy.central.objects.kind import is_one_form_leg

        p = self._N.p
        legs = [omega] if p == 1 else (list(omega.children) if isinstance(omega, Wedge) and len(omega.children) == p else None)
        # every leg a 1-form by THE typing, the p = 1 leg included (T2b L1-3,
        # L1-4: ⟨w, Π(w)⟩ = 0 closed for a 2-form w)
        if legs is None or not all(is_one_form_leg(leg, self._registry) for leg in legs):
            return None
        return legs

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.core.pairing import Pairing

        return isinstance(expr, Pairing) and pairing_roles(expr, self._sharp) is not None

    def _sharp(self, x) -> bool:
        # the Nambu sharp read by ROLE, either slot (pairing_roles)
        return isinstance(x, NambuSharpVF) and _same_value(x.pi, self._N.pi) and self._legs(x.omega) is not None

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.multi_eval import MultiEval

        sharp, beta, _ = pairing_roles(expr, self._sharp)
        return MultiEval(
            self._N.pi,
            *self._legs(sharp.omega),
            beta,
            alternating=True,
            slot_kind="covector",
        )


def _tilde_engine(N, registry, *, declare_fi: bool = False, swap: bool = True):
    """The tilde-calculus engine of ``N``: the twist stack plus the
    structure's own pairing and declared rules
    (:meth:`~jacopy.packages.poisson.nambu.NambuPoissonStructure.engine_rules`).
    When ``N`` declares the fundamental identity the engine also carries
    :class:`FIPairingSwapConsequence`, which cites at each pairing-swap
    site the record it derives there from that declaration (``swap=False``:
    not carried; the engine that derivation runs on).

    ``declare_fi=True`` is the historical spelling of "N declares the
    fundamental identity": it is applied to ``N`` itself
    (``N.with_declarations("fundamental-identity")``) — the flag is
    never distributed to other structures. Prefer declaring on the
    structure."""
    from jacopy.packages.drinfeld.twist import twist_engine

    if declare_fi and not N.declares("fundamental-identity"):
        N = N.with_declarations("fundamental-identity")
    eng = twist_engine(N, registry)
    eng.register(LieIotaCommutatorDefinition())
    eng.register(InteriorAnticommuteDefinition())
    for rule in N.engine_rules(registry, phase="pairing"):
        eng.register(rule)
    for rule in N.engine_rules(registry, phase="declared"):
        eng.register(rule)
    if swap:
        for rule in fi_consequence_rules(N, registry):
            eng.register(rule)
    return eng


#: Public name of :func:`_tilde_engine` — the tilde-calculus engine of a Nambu structure (not :func:`jacopy.packages.poisson.tilde.tilde_engine`)
#: (used across packages and by the
#: example notebooks). Same function object; the private name stays.
nambu_tilde_engine = _tilde_engine


def _fi_rule(engine, N):
    """The declared FI rule registered on ``engine`` for ``N``, or ``None``
    when ``N`` does not declare the fundamental identity there (then no FI
    instance exists: none is built)."""
    for r in engine.definitions:
        owner = _t_owner_of(r)
        if isinstance(r, NambuMorphismDeclaration) and _same_value(getattr(owner, "pi", None), N.pi):
            return r
    return None


def fi_composed_face(engine, N, omega, eta, s, registry):
    """The DECLARED fundamental identity at ``(ω, η)`` in its
    composed-action face on the scalar ``s``,

        S = Π(ω)(Π(η)(s)) − Π(η)(Π(ω)(s)) − Π([ω,η]_Kos)(s),

    DERIVED by the engine (:mod:`jacopy.proof.instances`): the Lie
    bracket action ``[Πω,Πη](s) = Πω(Πη s) − Πη(Πω s)`` (the definition,
    fired at that one node) read backwards, then the declared rule fired at
    the one bracket ``[Πω,Πη]``. Returns ``(S, theorem S = 0)``, or ``None``
    when ``N`` does not declare the FI on ``engine``."""
    from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition
    from jacopy.central.tangent.lie_bracket import LieBracketActionDefinition
    from jacopy.packages.poisson.koszul_jacobi import _InstanceOf
    from jacopy.proof.instances import citing_rules, proved
    from jacopy.proof.theorems import TheoremDefinition

    fi = _fi_rule(engine, N)
    if fi is None:
        return None
    source = NambuMorphismDeclaration.source
    Pw, Pe = N.sharp_vf(omega), N.sharp_vf(eta)
    kos = N.sharp_vf(nambu_koszul_bracket(N, omega, eta))
    br = LieBracketVF(Pw, Pe)
    at_bracket = proved("declared FI at [Πω,Πη] (bracket face)", Sum(Act(br, s), Neg(Act(kos, s))), Integer(0),
                        [_InstanceOf(fi, br)], registry=registry, source=source)
    action = proved("Lie bracket action at [Πω,Πη](s)", Act(br, s),
                    Sum(Act(Pw, Act(Pe, s)), Neg(Act(Pe, Act(Pw, s)))),
                    [_InstanceOf(LieBracketActionDefinition(registry), Act(br, s))], registry=registry)
    S = Sum(Act(Pw, Act(Pe, s)), Neg(Act(Pe, Act(Pw, s))), Neg(Act(kos, s)))
    zero = proved("declared FI instance (composed-action face)", S, Integer(0),
                  [TheoremDefinition(action, reverse=True), TheoremDefinition(at_bracket)]
                  + citing_rules(engine) + [SlotZeroDefinition()], registry=registry, source=source)
    return S, zero


def _cite_fi_instances(engine, N, omega, eta, W, h, registry):
    """Register DECLARED-FI instances in their composed-action face: the
    defect ``S`` of :func:`fi_composed_face` for the probe scalars
    ``s ∈ {h, W(h)}``, each also W-lifted and in both signs, normalized BY
    THE CITING ENGINE and registered as Sum-subset citations with rhs 0.
    Every record is DERIVED (:func:`jacopy.proof.instances.zero_in_face`:
    the normalization cited backwards, then the derived ``S = 0``) and
    replays; its requirements name the declaration. ``N`` not declaring the
    FI on ``engine``: nothing is registered. A lift the derivation does not
    reach is not registered (never a hand-built record)."""
    from jacopy.proof.instances import normal_form_record, zero_in_face
    from jacopy.proof.theorems import TheoremDefinition

    for s_expr, stag in ((h, "h"), (Act(W, h), "Wh")):
        face = fi_composed_face(engine, N, omega, eta, s_expr, registry)
        if face is None:
            return
        S, zero = face
        for lift, ltag in ((None, "flat"), (W, "Wlift")):
            for sgn, gtag in (((lambda x: x), "p"), (Neg, "n")):
                seed = S if lift is None else Act(lift, S)
                seed = sgn(seed)
                nm = f"fi_inst_{stag}_{ltag}_{gtag}"
                recorded = normal_form_record(engine, seed, registry, name=f"{nm}: recorded normal form")
                lifted = recorded.rhs
                if lifted == Integer(0):
                    continue
                try:
                    record = zero_in_face(nm, seed, [zero], engine=engine, registry=registry, face=recorded,
                                          statement="declared FI instance (composed-action face)",
                                          source=NambuMorphismDeclaration.source)
                except ProofFailure:
                    continue  # not derivable in this face: not cited
                engine.register(TheoremDefinition(record))


def _prove_condition(
    N,
    node: Expr,
    f: Expr,
    *,
    registry,
    declare_fi: bool,
    max_steps: int,
    instance_args=None,
) -> ProofResult:
    from jacopy.central.tangent.cartan import (
        prove_with_bracket_identities,
    )

    # The FI pairing-swap consequence enters as DERIVED records
    # (fi_pairing_swap) at the sites the residual shows; a retry
    # normalizes the FI instances under them too (they are registered
    # first). Without the declared FI there is no record and no retry.
    last = {}

    def attempt(engine):
        last["engine"] = engine
        if declare_fi and instance_args is not None:
            omega, eta, W, h = instance_args
            _cite_fi_instances(engine, N, omega, eta, W, h, registry)
        return prove_with_bracket_identities(
            node,
            Integer(0),
            f,
            registry=registry,
            engine=engine,
            max_steps=max_steps,
        )

    res = retry_with_pairing_swaps(
        N, attempt, make_engine=lambda: _tilde_engine(N, registry, declare_fi=declare_fi), registry=registry)
    # ERROR (the library's own exception while the attempt ran) is the verdict, never "did not close": the
    # fallback below does not run in its place, and the exception stays in ``error`` (K-SAG F26 package follow-up
    # round 2, item 3; cd1-tilde-547)
    if res.status in ("CLOSED", "UNVERIFIED", "INVALID", "ERROR"):
        return res
    engine = last["engine"]
    # Fallback (the p = 1 face): THE zero combination
    # (jacopy.proof.zero_span) of the deep-instance families — the exact
    # ℚ-linear solve, then a chain the kernel replays; the instance
    # records are DERIVED (jacopy.proof.instances) and replay too. No
    # combination: the combiner's RESIDUAL (it names the candidates it
    # considered, and any whose record could not be derived).
    if not (declare_fi and instance_args is not None and N.p == 1):
        return res
    from jacopy.proof.zero_span import prove_zero_by_span

    omega, eta, W, h = instance_args
    deep = _p1_deep_instances(
        engine, N, omega, eta, W, h, registry, seen=set()
    )
    result, _solution = prove_zero_by_span(
        node, deep, engine=engine, registry=registry,
        oracle_kw={"source": "tilde_calculus._prove_condition"})
    return result


@prover()
def prove_tilde_calculus_condition_one(
    N,
    omega: Expr,
    eta: Expr,
    W: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_fi: bool = True,
    max_steps: int = 30000,
) -> ProofResult:
    """DD (D.5): ``ℒ̃_ω ℒ̃_η W − ℒ̃_η ℒ̃_ω W = ℒ̃_{[ω,η]_Kos} W`` —
    the tilde Lie derivatives represent the Koszul bracket. Needs
    the declared FI (``declare_fi=False`` fails honestly with the
    R-twist residual); the Lie side enters as cited VF-Jacobi
    instances. Acting on the probe ``h``."""
    node = Act(
        Sum(
            lie_tilde_nambu(N, omega, lie_tilde_nambu(N, eta, W)),
            Neg(
                lie_tilde_nambu(
                    N, eta, lie_tilde_nambu(N, omega, W)
                )
            ),
            Neg(
                lie_tilde_nambu(
                    N, nambu_koszul_bracket(N, omega, eta), W
                )
            ),
        ),
        h,
    )
    return _prove_condition(
        N,
        node,
        f,
        registry=registry,
        declare_fi=declare_fi,
        max_steps=max_steps,
        instance_args=(omega, eta, W, h),
    )


@prover()
def prove_tilde_calculus_condition_two(
    N,
    omega: Expr,
    eta: Expr,
    W: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_fi: bool = True,
    max_steps: int = 30000,
) -> ProofResult:
    """DD (D.6): ``ℒ̃_ω 𝒦̃_η W − 𝒦̃_η ℒ̃_ω W = 𝒦̃_{[ω,η]_Kos} W``.
    Same assumption structure as DD (D.5)."""
    node = Act(
        Sum(
            lie_tilde_nambu(
                N, omega, kappa_tilde_nambu(N, eta, W)
            ),
            Neg(
                kappa_tilde_nambu(
                    N, eta, lie_tilde_nambu(N, omega, W)
                )
            ),
            Neg(
                kappa_tilde_nambu(
                    N, nambu_koszul_bracket(N, omega, eta), W
                )
            ),
        ),
        h,
    )
    return _prove_condition(
        N,
        node,
        f,
        registry=registry,
        declare_fi=declare_fi,
        max_steps=max_steps,
        instance_args=(omega, eta, W, h),
    )


@prover()
def prove_tilde_calculus_condition_three(
    N,
    omega: Expr,
    eta: Expr,
    W: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_fi: bool = True,
    max_steps: int = 30000,
) -> ProofResult:
    """DD (D.7): ``ℒ̃_ω 𝒦̃_η W + 𝒦̃_η 𝒦̃_ω W = 𝒦̃_{[ω,η]_Kos} W``.
    Same assumption structure as DD (D.5)."""
    node = Act(
        Sum(
            lie_tilde_nambu(
                N, omega, kappa_tilde_nambu(N, eta, W)
            ),
            kappa_tilde_nambu(
                N, eta, kappa_tilde_nambu(N, omega, W)
            ),
            Neg(
                kappa_tilde_nambu(
                    N, nambu_koszul_bracket(N, omega, eta), W
                )
            ),
        ),
        h,
    )
    return _prove_condition(
        N,
        node,
        f,
        registry=registry,
        declare_fi=declare_fi,
        max_steps=max_steps,
        instance_args=(omega, eta, W, h),
    )


# ------------------------------------------------------------------- #
# Jacobi compatibility — the declaration-free ones (D.9, D.11-D.13)    #
# ------------------------------------------------------------------- #


@prover()
def prove_jacobi_compat_d9(
    N,
    U: Expr,
    eta: Expr,
    mu: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """DD (D.9) [the second Jacobi compatibility DD (4.37) in tilde
    instantiation]:

        ℒ_{d̃ι̃_η U} μ + [dι_U η, μ]_Kos + 𝒦_{Πμ}(dι_U η) = 0

    — follows from ``d² = 0`` (``𝒦_V = −ι_V d`` on the exact form
    ``dι_Uη``). DECLARATION-FREE. Evaluated on the given slots."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.packages.drinfeld.calculus_conditions import kappa
    from jacopy.packages.drinfeld.double import evaluate_on_slots

    theta = d(iota_tilde(U, eta))
    node = evaluate_on_slots(
        Sum(
            Act(CARTAN_TM.lie(d_tilde(N, iota_tilde(U, eta))), mu),
            nambu_koszul_bracket(N, theta, mu),
            kappa(N.sharp_vf(mu), theta),
        ),
        slots,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_tilde_engine(N, registry, declare_fi=False), max_steps=max_steps)


@prover()
def prove_jacobi_compat_d12(
    N,
    omega: Expr,
    V: Expr,
    W: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """DD (D.12) [the second dual condition in DD (4.40)]:

        ℒ̃_{dι_V ω} W + [d̃ι̃_ω V, W]_Lie = 0

    — ``ℒ̃`` on the exact form ``dι_Vω`` degenerates to the bracket
    with its sharp (``d² = 0`` kills the ``ι dω`` leg), which is
    minus the second term. DECLARATION-FREE; probe ``h``."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.tangent.lie_bracket import lie_bracket

    theta = d(iota_tilde(V, omega))
    node = Act(
        Sum(
            lie_tilde_nambu(N, theta, W),
            lie_bracket(d_tilde(N, iota_tilde(V, omega)), W),
        ),
        h,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_tilde_engine(N, registry, declare_fi=False), max_steps=max_steps)


@prover()
def prove_jacobi_compat_d13(
    N,
    mu: Expr,
    U: Expr,
    V: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """DD (D.13) [the third dual condition in DD (4.40), ``g_A = 0``]:

        d̃ι̃_{ℒ_U μ} V − d̃ι̃_{dι_V μ} U + d̃ι̃_μ [U,V]_Lie = 0

    — the combination inside ``−Πd(…)`` collapses to ``d(ι_Uι_Vμ)``
    by the lie-iota relation, then dies by ``d² = 0``.
    DECLARATION-FREE; probe ``h``."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.lie_bracket import lie_bracket

    node = Act(
        Sum(
            d_tilde(N, iota_tilde(V, Act(CARTAN_TM.lie(U), mu))),
            Neg(
                d_tilde(
                    N, iota_tilde(U, d(iota_tilde(V, mu)))
                )
            ),
            d_tilde(
                N,
                Act(Interior(lie_bracket(U, V)), mu),
            ),
        ),
        h,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_tilde_engine(N, registry, declare_fi=False), max_steps=max_steps)


@prover()
def prove_jacobi_compat_d11(
    N,
    omega: Expr,
    V: Expr,
    W: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """DD (D.11) [the first dual Jacobi compatibility in DD (4.40)]: the
    derivator of ``ℒ̃_ω`` over the Lie bracket is measured by the
    ``𝒦``-twisted tilde operators,

        ℒ̃_ω[V,W] − [ℒ̃_ωV, W] − [V, ℒ̃_ωW]
          − ℒ̃_{𝒦_V ω} W − 𝒦̃_{𝒦_W ω} V = 0

    — Lie Jacobi (cited instances) + Cartan relations.
    DECLARATION-FREE; probe ``h``."""
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.packages.drinfeld.calculus_conditions import kappa

    node = Act(
        Sum(
            lie_tilde_nambu(N, omega, lie_bracket(V, W)),
            Neg(
                lie_bracket(lie_tilde_nambu(N, omega, V), W)
            ),
            Neg(
                lie_bracket(V, lie_tilde_nambu(N, omega, W))
            ),
            Neg(lie_tilde_nambu(N, kappa(V, omega), W)),
            Neg(kappa_tilde_nambu(N, kappa(W, omega), V)),
        ),
        h,
    )
    from jacopy.central.tangent.cartan import (
        prove_with_bracket_identities,
    )

    return prove_with_bracket_identities(
        node,
        Integer(0),
        f,
        registry=registry,
        engine=_tilde_engine(N, registry, declare_fi=False),
        max_steps=max_steps,
    )


def g_z_pairing(N, a: Expr, b: Expr) -> Expr:
    """``g_Z(a, b) := ι_{Πa} b + ι_{Πb} a`` — the symmetric Z-metric,
    HALF of DD (6.17)'s ``g_Z = 2(ι_{Πω}η + ι_{Πη}ω)``: the code pairs it
    with ``D_Z = d`` instead of the paper's ``D_Z = ½ d`` (DD (6.17)),
    so every ``D_Z g_Z`` product agrees with the paper while a bare
    ``g_Z`` is ½ of it. :mod:`.poisson_bialgebroid` uses the paper's
    factor 2 (in-repo inconsistency, harmless at p = 1 where both
    vanish)."""
    return Sum(
        Act(Interior(N.sharp_vf(a)), b),
        Act(Interior(N.sharp_vf(b)), a),
    )


@prover()
def prove_jacobi_compat_d8(
    N,
    U: Expr,
    eta: Expr,
    mu: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 60000,
) -> ProofResult:
    """DD (D.8) [the first Jacobi compatibility DD (4.36) in tilde
    instantiation]: the Z-derivator of ``ℒ_U`` over the higher
    Koszul bracket is measured by the ``𝒦̃``-twisted operators,

        ℒ_U[η,μ]_Kos − [ℒ_Uη, μ]_Kos − [η, ℒ_Uμ]_Kos
          = ℒ_{𝒦̃_η U} μ + 𝒦_{𝒦̃_μ U} η.

    Paper route: two usual-Cartan commutator blocks — and indeed it
    closes DECLARATION-FREE at the raw expression level (no FI: the
    morphism property is never invoked)."""
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.packages.drinfeld.calculus_conditions import kappa

    def L(X, x):
        return Act(CARTAN_TM.lie(X), x)

    node = Sum(
        L(U, nambu_koszul_bracket(N, eta, mu)),
        Neg(nambu_koszul_bracket(N, L(U, eta), mu)),
        Neg(nambu_koszul_bracket(N, eta, L(U, mu))),
        Neg(L(kappa_tilde_nambu(N, eta, U), mu)),
        Neg(kappa(kappa_tilde_nambu(N, mu, U), eta)),
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_tilde_engine(N, registry, declare_fi=False), max_steps=max_steps)


@prover()
def prove_jacobi_compat_d10(
    N,
    omega: Expr,
    eta: Expr,
    W: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 60000,
) -> ProofResult:
    """DD (D.10) [the third Jacobi compatibility DD (4.38) in tilde
    instantiation, with the ``g_Z`` metric and ``𝔻_Z = d`` — the code's
    normalisation; the product ``𝔻_Z g_Z`` equals the paper's
    ``D_Z g_Z`` with DD (6.17) ``D_Z = ½ d``, ``g_Z = 2(…)``]:

        dι_{ℒ̃_ω W} η − dι_{d̃ι̃_η W} ω + dι_W [ω,η]_Kos
          + d g_Z(𝒦_W ω, η) − d g_Z(dι_W η, ω) = 0.

    Closes DECLARATION-FREE at the raw expression level via the
    usual Cartan relations."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.packages.drinfeld.calculus_conditions import kappa
    from jacopy.packages.drinfeld.double import lie_tilde_nambu

    node = Sum(
        d(
            Act(
                Interior(lie_tilde_nambu(N, omega, W)), eta
            )
        ),
        Neg(
            d(
                Act(
                    Interior(
                        d_tilde(N, iota_tilde(W, eta))
                    ),
                    omega,
                )
            )
        ),
        d(
            Act(
                Interior(W),
                nambu_koszul_bracket(N, omega, eta),
            )
        ),
        d(g_z_pairing(N, kappa(W, omega), eta)),
        Neg(
            d(
                g_z_pairing(
                    N, d(iota_tilde(W, eta)), omega
                )
            )
        ),
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_tilde_engine(N, registry, declare_fi=False), max_steps=max_steps)


# ------------------------------------------------------------------- #
# Zero candidates of the p = 1 face (combined by jacopy.proof.zero_span) #
# ------------------------------------------------------------------- #


def instance_candidate(engine, registry, label: str, seed: Expr, zeros, *, extra=(), source=None, seen=None):
    """ONE zero candidate for :mod:`jacopy.proof.zero_span` from DERIVED
    zero records: ``seed`` is an instance (possibly lifted: ``d``, a vector
    field, a pairing, a sign) of the identities ``zeros`` (theorems
    ``Z_i = 0`` whose chains replay). The candidate's expression is
    ``NF(seed)`` under the citing ``engine``; its record ``NF(seed) = 0`` is
    derived on first use (:func:`jacopy.proof.instances.zero_in_face`; a
    seed the zeros do not reach raises there and the combiner drops it).
    ``None`` when the instance normalizes to 0, or when ``seen`` (a set of
    structural keys) already holds ``seed``. One sign per seed: the
    combiner finds the sign."""
    from jacopy.core.order import structural_key
    from jacopy.proof.instances import normal_form_record, zero_in_face
    from jacopy.proof.zero_span import ZeroCandidate

    if seen is not None:
        k = structural_key(seed)
        if k in seen:
            return None
        seen.add(k)
    face = normal_form_record(engine, seed, registry, name=f"instance {label}: recorded normal form")
    nf = face.rhs
    if nf == Integer(0):
        return None
    zeros = tuple(zeros)

    def record():
        return zero_in_face(f"instance {label}", seed, zeros, engine=engine, registry=registry, face=face,
                            extra=extra, source=source, statement=f"instance {label} = 0 (derived, normalized)")

    return ZeroCandidate(label=label, expr=nf, normal_form=nf, record=record)


def s_bridge(engine, N, a, b, W, registry):
    """The p = 1 s-BRIDGE at ``(a, b, W)`` — NOT a declaration: the node
    ``Q = ⟨L_W b, Πa⟩`` read two ways by DEFINITIONS (the intrinsic ``L``
    on a pairing: ``Q = W⟨b,Πa⟩ − ⟨b,[W,Πa]⟩``; Cartan magic then the sharp
    pairing evaluation: ``Q = Π(a, dι_W b) + Π(a, ι_W db)``). Returns
    ``(D, theorem D = 0)`` with ``D`` the difference of the two faces (its
    normal form is the hand-written bridge
    ``Π(d⟨b,W⟩, a) + Π(ι_W db, a) − ⟨b,[W,Πa]⟩ + W(Π(a,b))`` up to sign);
    every record replays (:mod:`jacopy.proof.instances`). ``None`` when the
    engine lacks one of the definitions."""
    from jacopy.core.pairing import Pairing
    from jacopy.central.calculus.bracket_calculus import HeadSumDefinition, IntrinsicLDefinition, SlotZeroDefinition
    from jacopy.central.calculus.interior_rules import InteriorActDefinition
    from jacopy.central.calculus.slot_rules import PairingArgSplitDefinition
    from jacopy.central.calculus.tensor_calculus import TensorLieEvalDefinition
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.packages.poisson.koszul_jacobi import _InstanceOf
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.instances import normal_form_record, proved
    from jacopy.proof.theorems import TheoremDefinition

    rules = list(engine.definitions)

    def one(cls):
        return next((r for r in rules if isinstance(r, cls)), None)

    magic, interior, head, split = (one(MagicFormulaDefinition), one(InteriorActDefinition),
                                    one(HeadSumDefinition), one(PairingArgSplitDefinition))
    sharp = next((r for r in rules if isinstance(r, NambuSharpPairingEvalDefinition)
                  and _same_value(getattr(_t_owner_of(r), "pi", None), N.pi)), None)
    if None in (magic, interior, head, split, sharp) or one(IntrinsicLDefinition) is None:
        return None
    LWb = Act(CARTAN_TM.lie(W), b)
    Q = Pairing(LWb, N.sharp_vf(a))
    intrinsic = normal_form_record(
        ExpansionEngine([r for r in rules if not isinstance(r, (MagicFormulaDefinition, TensorLieEvalDefinition))],
                        registry=registry), Q, registry, name="s-bridge: intrinsic-L face of <L_W b, Πa>")
    magic_face = normal_form_record(
        ExpansionEngine([_InstanceOf(magic, LWb), interior, SlotZeroDefinition()], registry=registry), Q, registry,
        name="s-bridge: Cartan-magic face of <L_W b, Πa>")
    q2 = magic_face.rhs
    x1, x2 = d(Pairing(b, W)), Act(Interior(W), d(b))
    sharp_face = normal_form_record(
        ExpansionEngine([head, split, _InstanceOf(sharp, Pairing(x1, N.sharp_vf(a))),
                         _InstanceOf(sharp, Pairing(x2, N.sharp_vf(a))), SlotZeroDefinition()], registry=registry),
        q2, registry, name="s-bridge: sharp-evaluation face")
    D = Sum(sharp_face.rhs, Neg(intrinsic.rhs))
    zero = proved("s-bridge (two faces of <L_W b, Πa>)", D, Integer(0),
                  [TheoremDefinition(sharp_face, reverse=True), TheoremDefinition(magic_face, reverse=True),
                   TheoremDefinition(intrinsic, reverse=True), SlotZeroDefinition()], registry=registry)
    return D, zero


def _p1_deep_instances(engine, N, omega, eta, W, h, registry, *, role: str = "", seen=None):
    """The p = 1 deep-instance zero candidates: the s-BRIDGE
    (:func:`s_bridge`: two definitional faces of ``⟨L_W b, Πa⟩``, no
    declaration) and the declared FI on the scalar ``W(h)``
    (:func:`fi_composed_face`; the FI-on-exacts face ``θ = d(Wh)``), each in
    its d-, W- and Π-PAIRED lifts, normalized by the CITING engine
    (:func:`instance_candidate`; the records are derived and replay). The FI
    family is absent when ``N`` does not declare the FI on ``engine``.
    Labels are built from ROLES (``role`` prefix, family, lift, which
    orientation of the two forms), never from names. Returns
    ``[ZeroCandidate]``."""
    from jacopy.core.multi_eval import MultiEval

    def ME(*a):
        return MultiEval(
            N.pi, *a, alternating=True, slot_kind="covector"
        )

    book = []
    for orient, (a, b) in (("ab", (omega, eta)), ("ba", (eta, omega))):
        bridge = s_bridge(engine, N, a, b, W, registry)
        if bridge is not None:
            book.append((f"sbridge[{orient}]",) + bridge)
        face = fi_composed_face(engine, N, a, b, Act(W, h), registry)
        if face is not None:
            book.append((f"fiexact[{orient}]",) + face)
    out = []
    for tag, S, zero in book:
        lifts = (
            ("", S),
            ("_d", d(S)),
            ("_W", Act(W, S)),
            ("_pdh", ME(d(S), d(h))),
            ("_pdWh", ME(d(S), d(Act(W, h)))),
        )
        for ltag, base_seed in lifts:
            cand = instance_candidate(engine, registry, f"{role}{tag}{ltag}", base_seed, (zero,), seen=seen)
            if cand is not None:
                out.append(cand)
    return out
