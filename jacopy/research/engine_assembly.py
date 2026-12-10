"""
Engine auto-assembly (research interface): look at the
expressions a user wants normalised, detect which node families occur
(Cartan operators, Nambu sharps of which structures, multivector
interiors, wedges, evaluations, …) and build the rewrite engine that
knows about exactly those — with a human-readable *assembly report*
saying what was detected and which rules were added, so the engine
explains itself.

Honest by construction: a sharp map of a structure the caller did not
hand over is an error (the engine cannot guess that structure's
rules), and the Poisson/fundamental-identity declaration is an explicit
``declare_fi=True`` — never inferred.

Also home of the two slot-reachable wedge rules first written by hand
in ``examples/bracket_twist_walkthrough.ipynb`` (now library rules):

* :class:`WedgeGradedOrderDefinition` — ``α ∧ β = (−1)^{|α||β|} β ∧ α``
  as a canonical ordering, ONLY when every factor has a concrete
  degree (so the sign is exact);
* :class:`WedgeScalarFactorDefinition` — ``(f·α) ∧ β → f·(α ∧ β)``.
"""

from __future__ import annotations
from jacopy.core.trust import key_of as _t_key_of

from typing import Iterable, List, Optional, Sequence, Set

from jacopy.core.expr import Expr, Neg, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.expansion import Definition, ExpansionEngine


def _wedge_degree(c: Expr, registry) -> Optional[int]:
    """The EXTERIOR-algebra degree of a wedge factor as a concrete
    int, or ``None`` when it is not certain — the concrete view of the
    single contract :func:`jacopy.algebra.grading.exterior_degree`
    Kept under its old name because the tests query it; it no longer
    computes anything itself (a separate grading here risks sorting an
    odd factor — a vector field, a vector sum, a nested wedge — as
    even)."""
    from jacopy.algebra.grading import concrete_exterior_degree

    return concrete_exterior_degree(c, registry)


class ZeroProductDefinition(Definition):
    """``0 · x → 0`` for a TYPED zero (the simplifier's judgment) — slot-reachable: the simplifier does not enter
    operator argument slots, so ``Π(0·0)`` would otherwise survive
    there."""

    name = "zero product: 0·x = 0 (slot-reachable)"
    anchor = Product

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.core.expr import Integer

        if not (isinstance(expr, Product) and any(c == Integer(0) for c in expr.children)):
            return False
        # 0·x is 0 only by THE typed zero judgment (x defined and typed; K-SAG MERGE2)
        from jacopy.algorithms.simplify import is_zero_product
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        return is_zero_product(expr, ctx[0] if ctx is not None else None)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Integer

        return Integer(0)


# ------------------------------------------------------------------ #
# The two promoted wedge rules                                        #
# ------------------------------------------------------------------ #


class WedgeGradedOrderDefinition(Definition):
    """Canonical graded order of wedge factors (sound only with
    concrete degrees — the rule stays inert otherwise)."""

    name = "wedge graded commutativity: canonical order (concrete degrees)"
    anchor = Wedge

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._r = registry

    def _sorted(self, e: Wedge):
        """``(sign, factors)`` of the canonical order, or ``None``. THE order
        of the wedge's factors is THE order judgment's
        (:func:`jacopy.central.calculus.scalars.order_sorted_factors`, the
        tangent wedge normal form's sort; one canonical order with the
        simplifier, so the two never rewrite each other): a pair it refuses
        (a NonCommuting factor, a conflicting declaration) is never swapped,
        and the sign is its exponent, never a degree law of this rule's own
        (MERGE-F26-OC fix round 1, item 9; KS-1). A factor of no concrete
        degree leaves the rule inert; a zero is not this rule's business."""
        from jacopy.algorithms.symmetry_canon import ZERO
        from jacopy.central.calculus.scalars import order_sorted_factors
        from jacopy.core.symmetry import symmetry_of

        if any(_wedge_degree(c, self._r) is None for c in e.children):
            return None
        view = symmetry_of(e, self._r)
        r = order_sorted_factors(view.items, view.symmetry, view.parities, self._r, admit_zero=False)
        if r is None or r == ZERO:
            return None
        s, kids = r
        if s == 1 and all(a is b for a, b in zip(kids, e.children)):
            return None
        return (1 if s == -1 else 0), list(kids)

    def requirements(self, expr: Expr):
        """Nothing beyond the site's own question: every swap and its sign are
        THE order judgment's, asked where the order is computed
        (:func:`_sorted`), which records what an accepted move rests on."""
        return ()

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Wedge) and self._sorted(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        sign, kids = self._sorted(expr)
        out = Wedge(*kids)
        return Neg(out) if sign else out


class WedgeScalarFactorDefinition(Definition):
    """``(f·α) ∧ β → f·(α ∧ β)`` — scalar factors of a wedge factor
    pull out in front (scalars are central)."""

    name = "wedge factor scalar pull-out: (f·α) ∧ β = f·(α ∧ β)"
    anchor = Wedge

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._r = registry

    def _split(self, e: Wedge, i: int):
        """THE pull-out of the wedge factor ``i``. The FIRST factor leads the
        wedge (nothing is written before it): its leading functions are pulled in
        place, a NonCommuting one included (THE order-preserving pull, lead
        decision A; the tangent wedge normal form's pull, one class of rules for
        both engines: MERGE-F26-OC fix round 1, KO M-2)."""
        from jacopy.central.calculus.scalars import slot_split

        # THE slot pull-out: the factor passes the wedge factors written before its own; the first
        # factor leads (MERGE-F26-OC fix round 2, items 3 and 4: the lead is derived from what is
        # written before, not from the position)
        return slot_split(e.children[i], self._r, passes=tuple(e.children[:i]), anywhere=True)

    def _site(self, e: Wedge):
        for i in range(len(e.children)):
            # THE pull-out: a zero stays, and an all-scalar factor has no
            # core to keep in the wedge (T2b L1-8: it left an empty Product)
            if self._split(e, i) is not None:
                return i
        return None

    def requirements(self, expr: Expr):
        """Each pulled factor may move (or leads, in the first factor), commutes
        with the factors of its wedge factor written before it, and PASSES the
        wedge factors written before its own (``α_n ∧ (f·β) = f·(α_n ∧ β)`` is a
        move past ``α_n``; THE order judgment, KO M-1)."""
        from jacopy.central.calculus.scalars import pull_requirements

        i = self._site(expr) if isinstance(expr, Wedge) else None
        if i is None:
            return ()
        scalar, _ = self._split(expr, i)
        passes = tuple(expr.children[:i])
        return pull_requirements(expr.children[i], [scalar], leads=not passes, registry=self._r, passes=passes)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Wedge) and self._site(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        i = self._site(expr)
        scalar, core = self._split(expr, i)
        kids = list(expr.children)
        kids[i] = core
        return Product(scalar, Wedge(*kids))


# ------------------------------------------------------------------ #
# Scanning                                                            #
# ------------------------------------------------------------------ #


def _walk(expr: Expr, seen: Set[int], out: List[Expr]) -> None:
    if id(expr) in seen:
        return
    seen.add(id(expr))
    out.append(expr)
    for c in expr.children:
        _walk(c, seen, out)
    for s in getattr(expr, "rewritable_slots", ()) or ():
        if isinstance(s, Expr):
            _walk(s, seen, out)


class Scan:
    """What occurs in a set of expressions — the node families
    registered in :mod:`jacopy.research.structure_kinds` (central
    families and those of every registered structure kind)."""

    def __init__(self, exprs: Iterable[Expr]) -> None:
        from jacopy.central.objects.multivector_interior import (
            MultivectorInterior,
        )
        from jacopy.research.structure_kinds import (
            ensure_builtin_kinds,
            families,
        )

        ensure_builtin_kinds()
        nodes: List[Expr] = []
        seen: Set[int] = set()
        for e in exprs:
            _walk(e, seen, nodes)
        self.families: Set[str] = set()
        #: keys of the structures owning scanned nodes (e.g. the ``Π``
        #: of each Nambu sharp), in first-occurrence order
        self.structure_keys = []
        self.interior_multivectors = []
        table = families()
        for n in nodes:
            for fam in table:
                if isinstance(n, fam.cls):
                    self.families.add(fam.tag)
                    if fam.owner_key is not None:
                        k = fam.owner_key(n)
                        if k not in self.structure_keys:
                            self.structure_keys.append(k)
            if isinstance(n, MultivectorInterior):
                mv = n.multivector
                if mv not in self.interior_multivectors:
                    self.interior_multivectors.append(mv)

    @property
    def sharp_pis(self):
        """Legacy name of :attr:`structure_keys` (the Nambu sharps'
        multivectors were the only structure-owned nodes)."""
        return self.structure_keys

    def __repr__(self) -> str:
        return (
            f"Scan(families={sorted(self.families)}, "
            f"sharps={[_key_repr(p) for p in self.structure_keys]})"
        )


def _key_repr(key) -> str:
    inner = getattr(key, "_repr_inner", None)
    return inner() if callable(inner) else repr(key)


# ------------------------------------------------------------------ #
# Central families and family rules (registered lazily by             #
# structure_kinds.ensure_builtin_kinds)                               #
# ------------------------------------------------------------------ #


def _register_central_builtins() -> None:
    """The structure-free node families and family rules. ``order``
    reproduces the pre-registry ``assemble_engine`` sequence; the
    Nambu-Poisson kind slots its sharp-slot alternation rule in at 40
    (:mod:`jacopy.research.nambu_kind`)."""
    from jacopy.algebra.derivation import Act
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.core.multi_eval import MultiEval
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        MultiEvalArgLinearityDefinition,
        OperatorSlotAdditivityDefinition,
    )
    from jacopy.central.calculus.bracket_calculus import (
        ExteriorDerivative,
        LieDerivative,
    )
    from jacopy.central.calculus.slot_rules import (
        FormProductToWedgeDefinition,
        WedgeSumScalarDefinition,
    )
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import (
        MultivectorInterior,
        MultivectorInteriorDecomposableDefinition,
        MultivectorInteriorDecomposableFormDefinition,
        MultivectorInteriorLinearityDefinition,
    )
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )
    from jacopy.research.structure_kinds import (
        additive_slot_tags,
        register_family,
        register_family_rule,
    )

    register_family(Act, "act")
    register_family(MultiEval, "multi_eval")
    register_family(Wedge, "wedge")
    register_family(IndexedSum, "indexed_sum")
    register_family(LieDerivative, "lie_derivative", additive_slots=True)
    register_family(ExteriorDerivative, "exterior_derivative")
    register_family(Interior, "interior", additive_slots=True)
    register_family(LieBracketVF, "lie_bracket")
    register_family(MultivectorInterior, "multivector_interior")

    rule = register_family_rule
    rule(lambda fam: True, lambda r: ZeroProductDefinition(), "always: zero products inside operator slots", order=10,
         key="central.zero-products")
    mi = "multivector interiors present"
    rule("multivector_interior", MultivectorInteriorLinearityDefinition, mi, order=20)
    rule("multivector_interior", lambda r: MultivectorInteriorDecomposableDefinition(), mi, order=21,
         key="central.multivector-interior-decomposable")
    rule("multivector_interior", MultivectorInteriorDecomposableFormDefinition, mi, order=22)
    rule("wedge", WedgeSumScalarDefinition, "wedges present", order=30)
    rule("wedge", FormProductToWedgeDefinition, "wedges present", order=31)
    rule("wedge", WedgeGradedOrderDefinition, "wedges present", order=32)
    rule("wedge", WedgeScalarFactorDefinition, "wedges present", order=33)
    rule("act", ActExpansionDefinition, "operator actions present", order=50)
    rule("multi_eval", MultiEvalArgLinearityDefinition, "multi-slot evaluations present", order=60)
    rule(
        lambda fam: bool(fam & additive_slot_tags()),
        lambda r: OperatorSlotAdditivityDefinition(r),
        "operators with additive direction slots",
        order=70,
        key="central.operator-slot-additivity",
    )
    rule("lie_bracket", LieBracketLeibnizDefinition, "Lie brackets of vector fields present", order=80)


# ------------------------------------------------------------------ #
# Assembly                                                            #
# ------------------------------------------------------------------ #


def _has(engine: ExpansionEngine, cls, key=None) -> bool:
    for d in engine.definitions:
        if type(d) is cls:
            if key is None:
                return True
            if getattr(d, "_N", None) is not None and getattr(d._N, "pi", None) == key:
                return True
    return False


def _declared_consequences(structure, registry) -> List[Definition]:
    """The rules a MEMBER structure's declarations license beyond its
    ``engine_rules`` — the same ones its hosted engine carries
    (:func:`~jacopy.packages.drinfeld.tilde_calculus.fi_consequence_rules`;
    empty for any structure that is not an FI-declaring Nambu structure)."""
    from jacopy.packages.drinfeld.tilde_calculus import fi_consequence_rules

    return fi_consequence_rules(structure, registry)


def assemble_engine(
    *exprs: Expr,
    registry: Optional[PropertyRegistry] = None,
    structures: Sequence = (),
    declare_fi: bool = False,
    extra: Sequence[Definition] = (),
) -> ExpansionEngine:
    """Build an engine for ``exprs``; :func:`assembly_report` returns
    its one-line explanations of what was detected and added.

    ``structures`` are the structures whose nodes may occur, each
    handled by its registered kind
    (:mod:`jacopy.research.structure_kinds`; built in: Nambu-Poisson,
    :mod:`jacopy.research.nambu_kind`). The first one hosts the base
    engine (``kind.host_engine``), the others contribute their own
    rules (``engine_rules``); without structures the base is the
    tangent (Cartan) engine. The scanned node families decide the
    family rules. ``declare_fi=True`` DECLARES the fundamental identity
    of the first structure — an explicit assumption, recorded in the
    report."""
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.proof.ownership import check_owners
    from jacopy.research.structure_kinds import family_rules, structure_kind_of

    # two structures under one bivector name are ambiguous in the tree
    check_owners(structures)
    scan = Scan(exprs)
    report: List[str] = [f"scanned {len(exprs)} expression(s): {scan}"]
    kinds = [structure_kind_of(s) for s in structures]
    known = {k.key(s): s for k, s in zip(kinds, structures)}
    if len(known) != len(structures):
        raise ValueError("assemble_engine: two structures share one multivector — pass each structure once")
    unknown = [p for p in scan.structure_keys if p not in known]
    if unknown:
        raise ValueError(
            "sharp maps of undeclared structure(s) "
            f"{[_key_repr(p) for p in unknown]}: pass them via "
            "structures=(...) — the engine will not guess their rules"
        )

    structures = list(structures)
    if declare_fi and structures:
        # legacy spelling: the flag means "the FIRST structure declares
        # the fundamental identity"; it is applied to that structure
        # only and reported — never distributed
        if not structures[0].declares("fundamental-identity"):
            structures[0] = structures[0].with_declarations("fundamental-identity")
        report.append(
            "declare_fi=True is the pre-4a spelling: applied to the first structure "
            f"{structures[0].name} only — declare on the structure instead"
        )
    if structures:
        host, host_kind = structures[0], kinds[0]
        eng = host_kind.host_engine(host, registry)
        report.append(host_kind.host_report(host))
        registered = {_t_key_of(r) for r in eng.definitions}
        first = 1 if host_kind.host_includes_rules else 0
        for s, kind in zip(structures[first:], kinds[first:]):
            # every structure contributes ITS OWN rule set — definitional
            # capabilities are symmetric, declared axioms are each
            # structure's own (N₁ with the FI, N₂ without)
            for rule in s.engine_rules(registry):
                if _t_key_of(rule) in registered:
                    continue
                eng.register(rule)
                registered.add(_t_key_of(rule))
                report.append(f"+ {rule.name}  [rules of {s.name}]")
            # ... and the consequences ITS declarations license, exactly as
            # when it hosts the engine (K-SAG F26 B03 fix: the FI pairing
            # swap of an FI-declaring member; the order of structures never
            # decides what is available)
            for rule in _declared_consequences(s, registry):
                if _t_key_of(rule) in registered:
                    continue
                eng.register(rule)
                registered.add(_t_key_of(rule))
                report.append(f"+ {rule.name}  [consequence of {s.name}'s declarations]")
            report.append(kind.member_report(s))
    else:
        eng = tangent_engine(registry=registry)
        report.append("base: tangent (Cartan) engine")

    def add(rule: Definition, why: str) -> None:
        # deduplicated by the rule's structural KEY (identity or
        # class + name), not by class alone
        if any(_t_key_of(r) == _t_key_of(rule) for r in eng.definitions):
            return
        eng.register(rule)
        report.append(f"+ {rule.name}  [{why}]")

    fam = frozenset(scan.families)
    for entry in family_rules():
        if entry.when(fam):
            add(entry.build(registry), entry.why)
    for rule in extra:
        # caller-supplied rules are NEVER deduplicated: two instances
        # of one Definition class with different parameters are two
        # rules (a class-keyed `add` would silently drop the
        # second); the display name is not an
        # identity
        eng.register(rule)
        report.append(f"+ {rule.name}  [requested by the caller]")
    eng.assembly_report = report
    return eng


#: Legacy name — the report now lives on the engine itself
#: (``ExpansionEngine.assembly_report``), so nothing is registered here
#: and no engine is kept alive by this module.
_REPORTS: dict = {}


def assembly_report(engine: ExpansionEngine) -> List[str]:
    """The assembly report of an engine built by
    :func:`assemble_engine` (empty for other engines)."""
    return list(getattr(engine, "assembly_report", None) or [])
