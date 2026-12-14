"""Model selection for algebroid equations.

* D-models: every algebroid of the equation gets a family satisfying its
  DECLARED axioms (``Algebroid.declarations``, levels already expanded by
  the library), chosen to VIOLATE as many other axioms as possible; when
  several families are needed to cover the violations (e.g. a skew Lie
  model and a non-skew Courant model for ``leibniz``) all are used.
* ASSUMPTION_LEAK: an axiom declared but not used by the proof record
  (and not :data:`DERIVABLE` from the used ones) is checked in a
  counter-model that satisfies only the closure of the used axioms and
  violates the unused one.
* Declarations without a model (``bourbaki-invariance``,
  ``courant-invariance``, ``exact``) make the check UNSUPPORTED when the
  proof uses them (or the record is unknown); unused, they are skipped
  and reported as unchecked.

The proof record names a declared axiom by its RULE name
(``central/algebroid/declarations.py``: ``"right-Leibniz (E): …"``);
:data:`RULE_PREFIXES` maps it back. An unrecognised declared rule of an
algebroid owner makes the usage of that algebroid unknown.

This module reads owners and records through the engine-free trust
readers (:mod:`jacopy.core.trust`; ratchet tests/test_oracle_independence.py).
"""

from __future__ import annotations
from jacopy.core.interrupt import caller_interrupt  # the caller's interrupt (no engine import)
from jacopy.core.trust import BundleMap, BundleSet
from jacopy.core.trust import record_kind as _t_record_kind
from jacopy.core.trust import key_of as _t_key_of
from jacopy.core.trust import owner_of as _t_owner_of, step_label as _t_step_label, step_role as _t_step_role, library_declarations as _t_library_declarations
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import is_tangent_bundle

import itertools
from typing import Dict, List, Optional, Tuple

from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidBracket,
    AnchoredVF,
    CoboundaryForm,
    EMetric,
    LocalityOperator,
    MetricSharp,
)
from jacopy.central.algebroid.operators import Derivator, Jacobiator, Predator
from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative
from jacopy.central.objects.form import Form
from jacopy.central.objects.frame import CoframeField, FrameField, FrameIndex, KroneckerDelta
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.anholonomy import AnholonomyCoefficient
from jacopy.core.expr import Expr
from jacopy.core.indexed_sum import IndexedSum

from jacopy.oracle.models.algebroid import (
    AM, AS, CI, FAMILIES, J, LL, MI, MODELED, REG, RL, SP, build_structure, family_rank,
)
from jacopy.oracle.values import Unsupported, position_of

#: licensing rule CLASS (the first entry of its sealed key) → the
#: declared axiom it states. Never the rule's display name (review M-4:
#: a name is reassignable and decides nothing).
RULE_CLASSES = {
    "RightLeibnizDeclaration": RL,
    "LeftLeibnizDeclaration": LL,
    "AnchorMorphismDeclaration": AM,
    "JacobiDeclaration": J,
    "AntisymmetryDeclaration": AS,
    "MetricInvarianceDeclaration": MI,
    "SymmetricPartDeclaration": SP,
    "CourantInvarianceDeclaration": CI,
}

#: (premises, conclusion): theorems of the library's hierarchy
#: (context.py LEVELS comments): leibniz ⇒ anchor-morphism;
#: metric invariance + symmetric part ⇒ right Leibniz [B 4.11, g
#: non-degenerate by definition]; antisymmetry (resp. symmetric part)
#: + right Leibniz ⇒ left Leibniz (L = 0, resp. L = g(u,v) g⁻¹Df).
DERIVABLE = (
    (frozenset({RL, J}), AM),
    # metric invariance ALONE gives right Leibniz: expanding
    # ρ(u)g(v, f w) with C1 twice leaves g(v, [u,fw] − ρ(u)(f)w − f[u,w]) = 0
    # for every v, and g is non-degenerate by definition [MC Def 3.1]
    (frozenset({MI}), RL),
    (frozenset({SP, MI}), RL),
    (frozenset({AS, RL}), LL),
    (frozenset({SP, RL}), LL),
    # LWX: [C5] at (y, f z) with the Leibniz rule of D gives
    # [x, fz] = ρ(x)(f)z + f[x,z] − (x,z)·Df; with skewness this is left
    # Leibniz with L(Df,z,x) = (z,x)·Df, C∞-linear in Df since
    # D = ½g⁻¹ρ*d (Uchino Prop 2.2, courant_axioms.py)
    (frozenset({AS, CI}), LL),
)

#: violation weights for the greedy family cover (structural axioms first)
WEIGHTS = {RL: 3, AS: 3, J: 3, AM: 3, LL: 2, SP: 1, MI: 1, CI: 1, REG: 1}

#: free frame-index assignments are enumerated EXHAUSTIVELY up to this
#: many; beyond it the check is UNSUPPORTED(index-sampling)
MAX_INDEX_ASSIGNMENTS = 81

#: axioms a D-model must VIOLATE unless declared or derivable. ``regular``
#: is exempt: it carries no rewrite rule (context.py DECLARATIONS), so the
#: engine can only use it through a recorded projector rule — and an
#: unrecognised algebroid-owned rule is already UNSUPPORTED.
FALSIFIABLE = tuple(a for a in MODELED if a != REG)


def axiom_of_key(key) -> Optional[str]:
    """The axiom a requirement / step states, from its SEALED key
    (``(rule class name, …)`` for a library rule; a caller's rule's key
    starts with ``"caller-rule"`` and states no library axiom)."""
    if isinstance(key, tuple) and key and isinstance(key[0], str):
        return RULE_CLASSES.get(key[0])
    return None


def closure(axioms) -> frozenset:
    out = set(axioms)
    changed = True
    while changed:
        changed = False
        for prem, concl in DERIVABLE:
            if prem <= out and concl not in out:
                out.add(concl)
                changed = True
    return frozenset(out)


def is_algebroid(o) -> bool:
    # the LIBRARY Algebroid class itself (by object, never by its name),
    # with a library declaration set (no engine predicate: jacopy.core.trust)
    return type(o) is Algebroid and _t_library_declarations(o) is not None


def algebroid_owners(owners) -> Optional[Dict[str, dict]]:
    """``{name: {bundle, anchor, declared, tangent}}`` (declarations of
    same-named owners united), ``None`` when the owners are unknown."""
    if owners is None:
        return None
    if isinstance(owners, dict):
        owners = list(owners.values())
    out: Dict[str, dict] = {}
    for o in owners:
        if not is_algebroid(o):
            continue
        info = out.setdefault(o.name, {"bundle": o.bundle, "anchor": getattr(o, "anchor_name", "ρ"),
                                       "declared": set(), "tangent": bool(is_tangent_bundle(getattr(o, "bundle", None)))})
        if (not _same_bundle_id(info["bundle"], o.bundle)):
            info["conflict"] = True
        info["declared"] |= set(_t_library_declarations(o))
    return out


def algebroid_usage(requires=None, chain=None):
    """``{algebroid name: used axioms or None (unknown)}`` from the proof
    record; ``None`` overall when the record cannot tell (legacy /
    textual entries, unknown citations)."""
    used: Dict[str, Optional[set]] = {}

    def note(owner, key):
        if not is_algebroid(owner):
            return
        ax = axiom_of_key(key)
        cur = used.setdefault(owner.name, set())
        if ax is None or cur is None:
            used[owner.name] = None
        else:
            cur.add(ax)

    if requires is not None:
        for a in requires:
            k = _t_record_kind(a)
            if k is None or k in ("legacy", "textual", "unreplayed", "caller"):
                return None  # not a library record / unverified: the record cannot tell
            if k in ("declared", "hypothesis"):
                note(_t_owner_of(a), _t_key_of(a))
        return used
    if chain is None:
        return None

    def visit(steps):
        for s in steps:
            role = _t_step_role(s)
            tag = getattr(s, "provenance_tag", None)
            if role == "assumption":
                if _t_key_of(s) is None or _t_step_label(s) not in ("declared", "hypothesis"):
                    return False  # a caller's / unlicensed assumption: unmodeled (same as the requires path)
                note(_t_owner_of(s), _t_key_of(s))
            elif role == "unverified-citation":
                return False
            elif tag == "theorem":
                cited = getattr(s, "cites", None)
                if cited is not None:
                    if getattr(cited, "legacy", True):
                        return False
                    for a in getattr(cited, "requires", ()):
                        if _t_record_kind(a) in ("legacy", "textual", "unreplayed", "caller"):
                            return False
                        if _t_record_kind(a) in ("declared", "hypothesis"):
                            note(_t_owner_of(a), _t_key_of(a))
                elif _t_key_of(s) is None and not getattr(s, "children", ()):
                    return False
            elif tag == "axiom" and role != "definition":
                return False
            if visit(getattr(s, "children", ())) is False:
                return False
        return True

    return used if visit(getattr(chain, "steps", chain)) else None


def algebroid_hypotheses(requires=None, chain=None) -> Dict[str, set]:
    """``{algebroid name: axioms}`` the proof used as HYPOTHESES (library
    premises its structure does not declare). A hypothesis is an explicit
    precondition of the claim: the D-models must satisfy it, exactly as
    a declared axiom (an unmodeled one is UNSUPPORTED upstream)."""
    out: Dict[str, set] = {}

    def note(owner, key):
        ax = axiom_of_key(key)
        if is_algebroid(owner) and ax is not None:
            out.setdefault(owner.name, set()).add(ax)

    if requires is not None:
        for a in requires:
            if _t_record_kind(a) == "hypothesis":
                note(_t_owner_of(a), _t_key_of(a))
        return out
    stack = list(getattr(chain, "steps", chain) or ()) if chain is not None else []
    while stack:
        s = stack.pop()
        if _t_step_role(s) == "assumption" and _t_step_label(s) == "hypothesis":
            note(_t_owner_of(s), _t_key_of(s))
        cited = getattr(s, "cites", None)
        for a in getattr(cited, "requires", ()) if cited is not None else ():
            if _t_record_kind(a) == "hypothesis":
                note(_t_owner_of(a), _t_key_of(a))
        stack.extend(getattr(s, "children", ()))
    return out


# --------------------------------------------------------------------- #
# Equation scan                                                          #
# --------------------------------------------------------------------- #

_NAMED = (AlgebroidBracket, AnchoredVF, CoboundaryForm, EMetric, LocalityOperator, MetricSharp, Derivator,
          Predator, Jacobiator)
_INDEXED = (FrameField, CoframeField, KroneckerDelta, AnholonomyCoefficient)


def _children(e):
    yield from e.children
    for s in getattr(e, "rewritable_slots", None) or ():
        if isinstance(s, Expr):
            yield s
    for attr in ("pi", "form", "vector", "multivector", "section", "function"):
        try:
            s = getattr(e, attr, None)
        except Exception as exc:  # noqa: BLE001
            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (jacopy.core.interrupt: no engine import in the oracle)
            s = None
        if isinstance(s, Expr):
            yield s


def _node_index_base(e):
    """The declared first position of the frame an indexed node belongs to
    (a frame or coframe field, an anholonomy coefficient); ``None`` for a
    Kronecker delta, which belongs to no frame."""
    if isinstance(e, (FrameField, CoframeField)):
        return e.index_base
    if isinstance(e, AnholonomyCoefficient):
        return e.frame_identity[2]
    return None


def scan_algebroid(*exprs, max_nodes: int = 20_000):
    """``(algebroid names, non-TM bundles, free index labels → bundle,
    needs, free index labels → index base)`` where ``needs[name]`` ⊆
    {"metric", "locality"} lists what the equation's nodes require of the
    structure. Free labels are the NAMES not bound by an enclosing
    IndexedSum (a position label is a constant, never assigned); a name's
    index base is that of the first frame it is seen on (the frame's own
    declaration, read from the node), and ``bases[None]`` that of the first
    frame a sum runs over (what a name seen on no frame is given)."""
    names, bundles = set(), BundleSet()  # bundles by library identity, never by a bundle's __eq__/__hash__
    needs: Dict[str, set] = {}
    free: Dict[str, object] = {}
    bases: Dict[str, int] = {}
    count = 0
    stack = [(e, frozenset()) for e in exprs]
    seen = set()
    while stack:
        e, bound = stack.pop()
        count += 1
        if count > max_nodes:
            break
        key = (id(e), bound)
        if key in seen:
            continue
        seen.add(key)
        if isinstance(e, _NAMED):
            if not (isinstance(e, (Jacobiator, Derivator)) and e.tangent):
                names.add(e.algebroid_name)
            if isinstance(e, (EMetric, MetricSharp)):
                needs.setdefault(e.algebroid_name, set()).add("metric")
            if isinstance(e, LocalityOperator):
                needs.setdefault(e.algebroid_name, set()).add("locality")
        if isinstance(e, (ExteriorDerivative, LieDerivative)):
            c = e.calculus_name
            if c != "Cartan-TM" and c.startswith("Cartan-"):
                names.add(c[len("Cartan-"):])
        if isinstance(e, (VectorField, Form)):
            b = getattr(e, "bundle", None)
            if b is not None and not is_tangent_bundle(b):
                bundles.add(b)
        if isinstance(e, CoboundaryForm):
            bundles.add(e.bundle)
        if isinstance(e, _INDEXED):
            b = getattr(e, "bundle", None) if isinstance(e, (FrameField, CoframeField)) else None
            if isinstance(e, AnholonomyCoefficient) or (
                    isinstance(e, (FrameField, CoframeField)) and is_tangent_bundle(b)):
                needs.setdefault(None, set()).add("tm-frame")
            base = _node_index_base(e)
            for lab in e.index_names:
                if position_of(lab) is not None:
                    continue
                if lab not in bound and free.get(lab) is None:
                    # a label seen on an E-frame ranges over rank(E)
                    free[lab] = b
                if lab not in bound and base is not None:
                    bases.setdefault(lab, base)
        if isinstance(e, IndexedSum):
            nb = bound | ({e.dummy.name} if type(e.dummy) is FrameIndex else set())
            rb = getattr(e.range_, "bundle", None)
            sum_base = getattr(e.range_, "index_base", None)
            if type(sum_base) is int:
                bases.setdefault(None, sum_base)
            if rb is not None and not is_tangent_bundle(rb):
                bundles.add(rb)
            stack.append((e.body, nb))
            continue
        for c in _children(e):
            stack.append((c, bound))
    return names, bundles, free, needs, bases


# --------------------------------------------------------------------- #
# Family choice                                                          #
# --------------------------------------------------------------------- #


def _violations(cand) -> frozenset:
    """The CERTIFIED violations of a candidate ``(family, n, r)``: read
    from the self-checked structure (build_structure verifies every
    non-claimed axiom, regularity by an anchor-rank jump)."""
    fam, nf, r = cand
    return build_structure(fam, nf, r, 0).violated


def candidates(target, n: int, need: int, dim=None, metric: bool = False) -> List[Tuple[str, int, int]]:
    """``(family, n_family, r)`` satisfying ``target`` (sorted by name)."""
    out = []
    for fam, (claims, n_min, _rule, has_g) in sorted(FAMILIES.items()):
        if not set(target) <= claims:
            continue
        if metric and not has_g:
            continue
        nf = max(n, n_min)
        r = family_rank(fam, nf, need)
        if r is None or r < need:
            continue
        if dim is not None and r != dim:
            if FAMILIES[fam][2] == "free" and dim >= need:
                r = dim
            else:
                continue
        out.append((fam, nf, r))
    return out


def cover(cands, wanted) -> List[Tuple[str, int, int]]:
    """Greedy weighted cover of the axioms in ``wanted`` by family
    violations; ties → fewer extra satisfied axioms, then smaller n·r.
    Always at least one family when ``cands`` is non-empty."""
    left = set(wanted)
    chosen: List = []
    pool = list(cands)
    while pool:
        def score(c):
            v = _violations(c) & left
            return (sum(WEIGHTS.get(a, 1) for a in v), -len(FAMILIES[c[0]][0]), -(c[1] * c[2]), c[0])

        best = max(pool, key=score)
        gain = _violations(best) & left
        if chosen and not gain:
            break
        chosen.append(best)
        pool.remove(best)
        left -= gain
        if not left:
            break
    return chosen


class AlgebroidPlan:
    """What the models of one check must contain."""

    def __init__(self) -> None:
        self.algebroids: Dict[str, dict] = {}  # name → info + target + plans
        self.bundles = BundleMap()  # non-TM bundle → algebroid name or None (keyed by bundle identity)
        self.free_labels: Dict[str, object] = {}
        self.label_bases: Dict[str, int] = {}  # free label → the index base of the frame it was seen on
        self.notes: List[str] = []

    @property
    def active(self) -> bool:
        return bool(self.algebroids or self.bundles or self.free_labels)

    def model_specs(self, n: int, need: int, samples: int, override: Optional[Dict[str, Tuple]] = None):
        """One spec per model: ``(n_model, {alg: (family, r)})``."""
        per_alg = {}
        for name, info in sorted(self.algebroids.items()):
            if override is not None and name in override:
                per_alg[name] = override[name]
                continue
            per_alg[name] = info["order"]
        count = max([samples] + [len(info["cover"]) for info in self.algebroids.values()]) if per_alg else samples
        specs = []
        for i in range(count):
            fams = {name: lst[i % len(lst)] for name, lst in per_alg.items()}
            nm = max([n] + [f[1] for f in fams.values()])
            # a family's rank may depend on n (n+1, 2n): recompute at nm
            fixed = {}
            for name, (fam, _nf, r) in fams.items():
                rr = family_rank(fam, nm, need)
                if FAMILIES[fam][2] == "free":
                    rr = r
                fixed[name] = (fam, rr)
            specs.append((nm, fixed))
        return specs


def plan_algebroids(lhs, rhs, owners, requires, chain, need: int):
    """Build the :class:`AlgebroidPlan` or raise :class:`Unsupported`."""
    names, bundles, free, needs, bases = scan_algebroid(lhs, rhs)
    plan = AlgebroidPlan()
    plan.free_labels = free
    plan.label_bases = bases
    if "tm-frame" in needs.get(None, ()) and algebroid_usage(requires, chain) is None:
        # the holonomic-frame rule ([e_a, e_b] → 0, anholonomy.py) is an
        # OWNERLESS assumption: with an unknown record it may have been
        # used, and the random (anholonomic) frame would refute falsely
        raise Unsupported("frame[proof record unknown]", (), "a TM frame with no readable proof record")
    if not names and not bundles:
        return plan
    infos = algebroid_owners(owners)
    if infos is None:
        raise Unsupported("owners-unknown", (), f"algebroid structure(s) {sorted(names) or sorted(map(repr, bundles))}")
    usage = algebroid_usage(requires, chain)
    hypotheses = algebroid_hypotheses(requires, chain)
    # algebroids whose bundle carries sections of the equation
    for name, info in infos.items():
        if info["bundle"] in bundles and not info["tangent"]:
            names.add(name)
    by_bundle = BundleMap()
    for name in sorted(names):
        info = infos.get(name)
        if info is None:
            raise Unsupported("algebroid[unknown structure]", (), name)
        if info.get("conflict"):
            raise Unsupported("algebroid[same name, different bundles]", (), name)
        if info["tangent"]:
            continue
        b = info["bundle"]
        if b in by_bundle:
            raise Unsupported("algebroid[two structures on one bundle]", (), f"{by_bundle[b]}, {name}")
        by_bundle[b] = name
        # the structure's declarations AND the hypotheses the proof used:
        # both are preconditions of the claim the models must satisfy
        declared = set(info["declared"]) | hypotheses.get(name, set())
        unmodeled = sorted(declared - set(MODELED))
        used = None if usage is None else usage.get(name, set())
        if unmodeled:
            if used is None or set(unmodeled) & (used or set()):
                raise Unsupported(f"algebroid-model[{','.join(unmodeled)}]", (), name)
            plan.notes.append(f"{name}: declared {unmodeled} not modeled (unused by the proof)")
        target = frozenset(declared & set(MODELED))
        dim = getattr(b, "dim", None)
        need_metric = "metric" in needs.get(name, ())
        # L(ω,u,v) has a model value only where left Leibniz holds
        req = target | ({LL} if "locality" in needs.get(name, ()) else set())
        cands = candidates(req, 3, need, dim, metric=need_metric)
        if not cands:
            extra = "+metric" if need_metric else ""
            raise Unsupported(f"algebroid-model[{','.join(sorted(req)) or 'none'}{extra}]", (), name)
        wanted = set(FALSIFIABLE) - closure(req)
        chosen = cover(cands, wanted)
        left = wanted - set().union(*(_violations(c) for c in chosen))
        if left:
            # every D-model would satisfy an undeclared, underivable axiom:
            # an AGREE could hide its silent use (never a plain AGREE)
            raise Unsupported(f"no-model-violating[{','.join(sorted(left))}]", (), name)
        # samples beyond the cover cycle through the other candidates
        order = chosen + [c for c in cands if c not in chosen]
        plan.algebroids[name] = dict(info, target=target, used=used, cover=chosen, order=order, bundle=b, dim=dim,
                                     metric=need_metric, extra=frozenset(req - target))
    for b in bundles:
        if b not in by_bundle:
            plan.bundles[b] = None
    for b, name in by_bundle.items():
        plan.bundles[b] = name
    return plan


def leak_counter_plans(plan: AlgebroidPlan, need: int):
    """``[(algebroid, family tuple, violated unused axioms)]`` counter-
    models, and the unused axioms no family can isolate (unchecked)."""
    out, unchecked = [], []
    for name, info in sorted(plan.algebroids.items()):
        used = info["used"]
        if used is None:
            if info["target"]:
                unchecked.append(f"{name}: proof record unknown")
            continue
        base = closure(used)
        unused = set(info["target"]) - base
        if not unused:
            continue
        cands = candidates(base | info["extra"], 3, need, info["dim"], metric=info["metric"])
        left = set(unused)
        for fam in cover(cands, unused):
            hit = _violations(fam) & left
            if not hit:
                continue
            out.append((name, fam, sorted(hit)))
            left -= hit
        if left:
            unchecked.append(f"{name}: no counter-model violating {sorted(left)} under {sorted(base)}")
    return out, unchecked


# --------------------------------------------------------------------- #
# Free frame-index assignments                                           #
# --------------------------------------------------------------------- #


def index_assignments(free: Dict[str, object], dims: Dict[str, int], seed: int,
                      bases: Optional[Dict[str, int]] = None) -> List[Dict[str, int]]:
    """EVERY assignment of values to the free index labels (distinct
    labels may name the same index — ``kronecker_delta`` keeps ``δ^a_b``
    symbolic, so equal and unequal values must all hold). A label takes the
    index values of its frame: ``base … base+dim−1`` (``bases``: the index
    base of the frame the label was seen on; for a label seen on no frame
    — on Kronecker deltas only — that of the first frame a sum of the
    equation runs over, ``bases[None]``, and 0 when there is none: nothing
    then fixes a first position). More than :data:`MAX_INDEX_ASSIGNMENTS`
    is UNSUPPORTED(index-sampling): a sample could miss the one refuting
    assignment."""
    labels = sorted(free)
    if not labels:
        return [{}]
    bases = bases or {}
    fallback = bases.get(None, 0)
    ranges = [range(bases.get(lab, fallback), bases.get(lab, fallback) + dims[lab]) for lab in labels]
    total = 1
    for r in ranges:
        total *= len(r)
    if total > MAX_INDEX_ASSIGNMENTS:
        raise Unsupported("index-sampling", (), f"{len(labels)} free index labels: {total} > {MAX_INDEX_ASSIGNMENTS} assignments")
    return [dict(zip(labels, c)) for c in itertools.product(*ranges)]
