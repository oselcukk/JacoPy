"""Placeholder abstraction of a rule site holding a caller's node (K-SAG lane E).

A library rule fires only over the library's own objects
(:func:`jacopy.core.trust.library_rewrite_allowed`, ``deep``). A site that holds
an HONEST caller's node below it (a caller's subclass of a concrete library
class: ``MySum(a, b)``, a ``MyVF`` atom) is not given to the rule as it is:
:func:`abstract_site` replaces every MAXIMAL caller node outside a head position
with a fresh :class:`~jacopy.core.opaque_operand.OpaqueOperand` that carries the
node's inherited type and its order profile, the rule matches, is judged and
rewrites the abstract site, and :func:`restore` maps the result back. The rule
never holds the caller's node: it reads its type (``kind_of``) and its order
profile (``order_profile``), never its class, its children or its code
(Phase 2.6 decisions 7, 8 and 9; ``docs/explanation/trust-model.md``).

The abstraction REFUSES (``None``: the site stays inert, the behaviour before
lane E) when a caller node

* sits on a head edge (:data:`jacopy.core.trust.HEAD_EDGES`: the rewrite reads
  the head's semantics, ``MyFlat(g)(X)``), or is the site itself;
* does not compare and hash by the library's code
  (:func:`jacopy.core.trust.honest_identity`);
* mentions a dummy of an enclosing binder (the abstraction would hide a
  capture), or is of an opaque identity under a binder (its content is not
  walked);
* holds a caller's numeral (phase 2);
* is typed outside phase 1 (:data:`ABSTRACTED_KINDS`: a function, a form or a
  multivector of a concrete degree, a vector; never a zero, never a value
  claim);
* or the walk exceeds :data:`ABSTRACTION_BUDGET` / cannot read an edge.

The same caller node (:func:`jacopy.core.trust.identity_key`) is one
placeholder; two distinct objects of an opaque identity are two. Otherwise the
placeholder stands as the node's library twin would: a registry read of it is
restated of the node and must get the same answer (:func:`translate_reads`),
whatever the registry holds or filters; a domain condition above it (an
inverse, a root) is judged on the mapped-back chain, of the node itself."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

from jacopy.core.expr import Expr, Integer, Rational
from jacopy.core.opaque_operand import OpaqueOperand, abstraction_open, abstraction_scope

__all__ = ["ABSTRACTION_BUDGET", "ABSTRACTED_KINDS", "Abstraction", "abstract_site", "abstraction_open",
           "abstraction_scope",
           "holds_placeholder", "restore", "translate_reads"]

#: the node budget of one abstraction walk (site and the identity graphs of its caller nodes)
ABSTRACTION_BUDGET = 4096

#: the phase-1 kinds a caller node is abstracted at (decision 8; chef answer 4: tensors, caller
#: numerals, operators and symbolic degrees are phase 2)
ABSTRACTED_KINDS = frozenset({"function", "form", "multivector", "vector"})


class Abstraction:
    """The abstract site ``expr``, its placeholders ``table`` (serial ->
    source node) and the registry ``reads`` its typing made (each firing on
    the abstract site rests on them too)."""

    __slots__ = ("expr", "table", "reads", "registry", "_memo")

    def __init__(self, expr, table, reads, registry) -> None:
        self.expr = expr
        self.table = table
        self.reads = tuple(reads)
        self.registry = registry
        self._memo = None


def _refused():
    """The abstraction is refused (an internal signal, caught by
    :func:`abstract_site`)."""
    from jacopy.errors import JacoPyValueError

    return JacoPyValueError("the site is not abstracted")


def made_any() -> bool:
    """Did this process ever make a placeholder (the step builder's leak check runs only then)?"""
    from jacopy.core.opaque_operand import made_any as _made_any

    return _made_any()


def _phase1_kind(k) -> bool:
    """Is ``k`` a type a caller node is abstracted at (:data:`ABSTRACTED_KINDS`;
    a concrete form / multivector degree; never a zero, an any-degree zero or
    a degree equation: no value claim is inherited)?"""
    from jacopy.core.symbolic_degree import Degree

    if k.kind not in ABSTRACTED_KINDS or k.zero or k.any_degree or k.equation is not None:
        return False
    if k.kind in ("form", "multivector"):
        return isinstance(k.degree, Degree) and k.degree.as_int() is not None  # a symbolic degree: phase 2
    return True


def _source_profile(node, registry):
    """THE order reading of the source, copied as read (``hidden`` included)."""
    from jacopy.central.calculus.scalars import order_profile

    return order_profile(node, registry)


def _mentions_bound(node, bound) -> bool:
    """Does ``node`` mention a dummy of an enclosing binder (abstracting it
    would hide the capture from the firing's α-invariance check)?"""
    from jacopy.core.binding import binder_var, free_vars

    inside = free_vars(node)
    return any(binder_var(dummy) in inside for dummy in bound)


def _placeholder_for(node, registry, bound, count):
    """THE placeholder of the caller node ``node`` (raises on a refusal).

    The placeholder behaves as the source's library twin: its type and its
    order reading are copied, and every registry read a firing makes of it
    is restated of the source and must get the same answer
    (:func:`translate_reads`), so no refusal is made on the registry's
    content or mode; a domain condition (an inverse, a root above the node)
    is judged on the mapped-back chain, of the source itself. Refused: a
    node whose ``==`` / ``hash`` is the caller's code (no library identity:
    "the same node is one placeholder" and its ``caller-opaque`` record
    would rest on the caller's code)."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.trust import honest_identity, identity_key, is_nominal_class, library_node, opaque_identity

    if not honest_identity(node):
        raise _refused()
    opaque = opaque_identity(node) is not None
    if bound and opaque:
        raise _refused()
    for n in iter_identity_nodes(node):
        count[0] += 1
        if count[0] > ABSTRACTION_BUDGET:
            raise _refused()
        if type(n) is OpaqueOperand:
            raise _refused()
        if (is_nominal_class(type(n), Integer) or is_nominal_class(type(n), Rational)) and not library_node(n):
            raise _refused()  # a caller's numeral (phase 2)
    if bound and _mentions_bound(node, bound):
        raise _refused()
    k = kind_of(node, registry)
    if not _phase1_kind(k):
        raise _refused()
    return OpaqueOperand(k, _source_profile(node, registry), identity_key(node))


def abstract_site(expr: Expr, registry, *, bound=()) -> Optional[Abstraction]:
    """The abstraction of the rule site ``expr`` (module docstring), or
    ``None`` (the site stays inert). Asked only by the engine's firing gate
    (``ExpansionEngine._firings``) of a site holding a caller's node."""
    from jacopy.core.registry import begin_reads, end_reads
    from jacopy.core.trust import library_node, library_rewrite_allowed

    if not isinstance(expr, Expr) or not library_node(expr):
        return None
    with abstraction_scope():  # placeholder trees are built here: no long-lived memo keeps one
        log = begin_reads()
        abstraction = None
        try:
            try:
                site, table = _abstract(expr, registry, tuple(bound))
            except Exception:  # noqa: BLE001 - a refusal, a budget, a caller's accessor that fails: inert
                return None
            if not table or not library_rewrite_allowed(site, deep=True):
                return None
            abstraction = Abstraction(site, table, (), registry)
            # the typing and declaration reads the abstraction rests on, stated of the caller's nodes
            facts = translate_reads(log, abstraction)
            if facts is None:
                return None
            abstraction.reads = facts
            return abstraction
        finally:
            try:
                scrub_log(log, 0, abstraction)  # the enclosing log never receives a placeholder
            finally:
                end_reads(log)


def _abstract(expr, registry, bound):
    from jacopy.core.fields import rebuild
    from jacopy.core.trust import _edges_or_none, _head_edge, identity_key, library_node

    table: dict = {}
    by_key: dict = {}
    count = [0]
    # iterative post-order over library nodes; a caller node is maximal (never entered)
    stack = [(expr, False)]
    done: dict = {}
    keep = []
    while stack:
        node, expanded = stack.pop()
        if expanded:
            kids = _edges_or_none(node)
            new = tuple(done[id(k)] if isinstance(k, Expr) else k for k in kids)
            done[id(node)] = node if all(a is b for a, b in zip(new, kids)) else rebuild(node, new)
            continue
        if id(node) in done:
            continue
        count[0] += 1
        if count[0] > ABSTRACTION_BUDGET:
            raise _refused()
        keep.append(node)
        kids = _edges_or_none(node)
        if kids is None:
            raise _refused()
        head = _head_edge(type(node))
        stack.append((node, True))
        for i, k in enumerate(kids):
            if not isinstance(k, Expr) or id(k) in done:
                continue
            if library_node(k):
                stack.append((k, False))
                continue
            if i == head:
                raise _refused()  # a head's semantics is read on this edge
            key = identity_key(k)
            ph = by_key.get(key)
            if ph is None:
                ph = _placeholder_for(k, registry, bound, count)
                by_key[key] = ph
                table[ph.serial] = k
            keep.append(k)
            done[id(k)] = ph
    return done[id(expr)], table


def restore(after, abstraction: Abstraction):
    """``after`` (a rewrite of the abstract site) with every placeholder mapped
    back to its source node, edge by edge; ``None`` when a placeholder is left
    anywhere in the result's identity (it went into a payload, not an edge)."""
    from jacopy.core.fields import rebuild
    from jacopy.core.trust import _edges_or_none

    table = abstraction.table
    if not isinstance(after, Expr):
        return None
    try:
        done: dict = {}
        keep = []
        stack = [(after, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                kids = _edges_or_none(node)
                new = tuple(done[id(k)] if isinstance(k, Expr) else k for k in kids)
                done[id(node)] = node if all(a is b for a, b in zip(new, kids)) else rebuild(node, new)
                continue
            if id(node) in done:
                continue
            keep.append(node)
            if type(node) is OpaqueOperand:
                src = table.get(node.serial)
                if src is None:
                    return None
                done[id(node)] = src
                continue
            kids = _edges_or_none(node)
            if kids is None:
                return None
            stack.append((node, True))
            stack.extend((k, False) for k in kids if isinstance(k, Expr) and id(k) not in done)
        out = done[id(after)]
        if _identity_holds_placeholder(out):
            return None
        return out
    except Exception:  # noqa: BLE001 - a result the library cannot map back is no firing
        return None


#: ``id(result) -> result`` of the latest firings on an abstract site (bounded; the step builder walks
#: these). ``(id(rule), id(site), id(result)) -> (rule, site, result, side derivation)``: the mapped-back
#: side derivation of such a firing (bounded). Neither holds a placeholder
_ABSTRACT_RESULTS: dict = {}
_ABSTRACT_SIDES: dict = {}
_ABSTRACT_RESULTS_MAX = 512


def note_result(out, rule=None, site=None, side=()) -> None:
    """Keep ``out``, the result of ``rule``'s firing on the abstract
    site of the caller's ``site``, for the step builder's whole walk
    (:func:`leaks_into_step`), and its mapped-back side derivation ``side``
    (:func:`restore_steps`) for the step built for that firing
    (:func:`side_of`)."""
    if len(_ABSTRACT_RESULTS) >= _ABSTRACT_RESULTS_MAX:
        _ABSTRACT_RESULTS.clear()
    _ABSTRACT_RESULTS[id(out)] = out
    if side:
        if len(_ABSTRACT_SIDES) >= _ABSTRACT_RESULTS_MAX:
            _ABSTRACT_SIDES.clear()
        _ABSTRACT_SIDES[(id(rule), id(site), id(out))] = (rule, site, out, tuple(side))


def side_of(rule, site, out):
    """The mapped-back side derivation of ``rule``'s firing on the abstract
    site of ``site`` whose result is ``out`` (the very objects), or
    ``None`` (the rule's own ``side_steps`` answers then)."""
    hit = _ABSTRACT_SIDES.get((id(rule), id(site), id(out)))
    return hit[3] if hit is not None and hit[0] is rule and hit[1] is site and hit[2] is out else None


def leaks_into_step(x) -> bool:
    """THE step builder's leak check: ``x`` (a step's ``before`` / ``after``)
    holds a placeholder. A result of a firing on an abstract site
    (:func:`note_result`) is walked whole; any other expression is checked at
    its own edges only (a placeholder enters a tree in no other way)."""
    from jacopy.core.fields import edges

    if not isinstance(x, Expr):
        return False
    if _ABSTRACT_RESULTS.get(id(x)) is x:
        return _identity_holds_placeholder(x)
    try:
        return type(x) is OpaqueOperand or any(type(e) is OpaqueOperand for e in edges(x))
    except Exception:  # noqa: BLE001 - a caller's accessor that fails: no placeholder is read there
        return False


def holds_placeholder(x) -> bool:
    """Does the value ``x`` (an Expr, or any payload holding Exprs) hold an
    :class:`OpaqueOperand` anywhere in its identity?"""
    from jacopy.core.fields import iter_payload

    try:
        roots = [x] if isinstance(x, Expr) else [v for v in iter_payload(x, strict=False) if isinstance(v, Expr)]
        return any(_identity_holds_placeholder(r) for r in roots)
    except Exception:  # noqa: BLE001 - an unreadable value is treated as holding one (no firing)
        return True


def _identity_holds_placeholder(root) -> bool:
    """:func:`jacopy.core.opaque_operand.holds_placeholder` (THE walk; a
    node that cannot be read raises, and the callers here treat that as
    holding one)."""
    from jacopy.core.opaque_operand import holds_placeholder as _holds

    return _holds(root)


def translate_reads(entries, abstraction: Abstraction):
    """The registry reads a firing on the abstract site made, as reads of the
    caller's nodes (the step's hypotheses), or ``None`` when one cannot be
    stated so: the source answers the query differently from its placeholder
    (the abstraction is not faithful there), or a non-registry record holds a
    placeholder. An order read (``NonCommuting`` / ``AntiCommuting``) of a
    placeholder stands for the same read of every node of its source's
    identity graph: the placeholder's order profile summarises them all."""
    from jacopy.proof.registry_facts import facts_from_log

    out, faithful = _translated_entries(entries, abstraction)
    return facts_from_log(out) if faithful else None


def _translated_entries(entries, abstraction: Optional[Abstraction]):
    """``(the read-log entries stated of the caller's nodes, every one
    could be)``: an entry holding no placeholder as it is; a placeholder
    read as the same read of the source (:func:`_translate_fact`), in the
    log's own entry shape; one that cannot be stated so is left out."""
    from jacopy.core.registry import RAW_READ
    from jacopy.core.trust import STRUCTURE_READ, USER_READ
    from jacopy.proof.registry_facts import property_content

    out, faithful = [], True
    for entry in tuple(entries):  # a live log grows with the re-reads below
        if len(entry) > 3 and entry[3] in (USER_READ, STRUCTURE_READ):
            if holds_placeholder(entry[2]):
                faithful = False
                continue
            out.append(entry)
            continue
        expr = entry[0]
        if not holds_placeholder(expr):
            out.append(entry)
            continue
        raw = len(entry) > 3 and entry[3] == RAW_READ
        facts: list = []
        if abstraction is None or not _translate_fact(expr, entry[1], property_content(entry[2]), raw, abstraction,
                                                      facts):
            faithful = False
            continue
        registry = abstraction.registry
        for f in facts:  # re-read, recorded: the answers ARE the hypotheses (the same content, checked)
            if f.raw:
                out.append((f.expr, f.prop_cls, registry.lookup(f.expr, f.prop_cls, record=True).prop, RAW_READ))
            else:
                out.append((f.expr, f.prop_cls, registry.get(f.expr, f.prop_cls)))
    return out, faithful


def scrub_log(log: list, start: int, abstraction: Optional[Abstraction]) -> None:
    """THE read log from ``start`` on, every placeholder read stated of the
    caller's nodes (or left out when it cannot be): a log handed to an
    enclosing scope, or kept by a memo, never holds a placeholder. Asked
    before the abstraction scope closes."""
    log[start:] = _translated_entries(log[start:], abstraction)[0]


def _translate_fact(expr, prop_cls, value, raw, abstraction: Abstraction, out: list) -> bool:
    """The read ``(expr, prop_cls) -> value`` of a placeholder tree, stated
    of the caller's nodes into ``out`` (:func:`translate_reads`); ``False``
    when it cannot be (the source answers otherwise, or no registry)."""
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.properties import AntiCommuting, NonCommuting
    from jacopy.proof.registry_facts import RegistryFact, answer, same_content

    registry = abstraction.registry
    if registry is None:
        return False
    restored = restore(expr, abstraction)
    if restored is None:
        return False
    fact = RegistryFact(restored, prop_cls, value, raw=raw)
    if not same_content(fact.value, answer(registry, fact)):
        return False  # the source answers otherwise: the placeholder does not stand for it here
    order = prop_cls in (NonCommuting, AntiCommuting)
    if type(expr) is OpaqueOperand and (order or fact.value is None):
        # the placeholder's order reading / an absence it answered stands for that reading of EVERY node of
        # its source's identity graph (the library twin's rule reads the nodes it sees there): each is
        # recorded of its node (an order read raw: the order judgment reads raw)
        raw = raw or order
        for count, n in enumerate(iter_identity_nodes(restored)):
            if count >= ABSTRACTION_BUDGET:
                return False
            probe = RegistryFact(n, prop_cls, None, raw=raw)
            out.append(RegistryFact(n, prop_cls, answer(registry, probe), raw=raw))
        return True
    out.append(fact)
    return True


def drop_call_state(rule, site) -> None:
    """Drop what a citation (a rule with ``side_steps``) left in its
    per-call state for the abstract ``site`` (a modulo match never rewritten,
    a side derivation never taken): keyed by the placeholder tree, it is
    never asked again and would keep the placeholder alive."""
    if getattr(rule, "side_steps", None) is None:
        return
    from jacopy.proof.theorems import _pending_take  # noqa: WPS433 - the citation's own per-call state

    for tag in ("modulo", "side"):
        _pending_take((tag, id(rule), site))


def restore_steps(steps, abstraction: Abstraction):
    """The side derivation ``steps`` of a firing on the abstract site (a
    citation's recorded modulo normalization), every step mapped back to the
    caller's nodes: ``before`` / ``after`` by :func:`restore`, its registry
    facts by :func:`translate_reads`' rule, its children likewise, a minted
    step minted again (the library's own derivation, the placeholder
    substituted back exactly as in the firing's result). ``None`` when one
    cannot be (a placeholder in a payload, a text, a validity, or a fact the
    source answers otherwise): the firing is dropped."""
    out = []
    for s in steps:
        r = _restore_step(s, abstraction)
        if r is None:
            return None
        out.append(r)
    return tuple(out)


def _restore_step(s, abstraction: Abstraction):
    """One step of :func:`restore_steps`. Its owner, role, key and citation
    are copied through THE trust readers; the firing gate's licence label is
    not carried (a gate seals it into its own step only): an ASSUMPTION
    step of the side derivation is then recorded as not licensed by a
    declaration (the result is UNVERIFIED there, never more)."""
    from jacopy.core.trust import key_of, step_owner, step_role
    from jacopy.proof.step import ProofStep, _mint, is_minted

    if type(s) is not ProofStep:
        return None
    before, after = restore(s.before, abstraction), restore(s.after, abstraction)
    kids = restore_steps(s.children, abstraction)
    if before is None or after is None or kids is None:
        return None
    key, validity = key_of(s), s.validity
    if holds_placeholder(key) or holds_placeholder(validity):
        return None  # a placeholder in a payload: not mapped back
    facts: list = []
    for f in s.registry_facts:
        if not holds_placeholder(f.expr):
            facts.append(f)
        elif not _translate_fact(f.expr, f.prop_cls, f.value, f.raw, abstraction, facts):
            return None
    new = ProofStep(before, after, rule=s.rule, justification=s.justification, children=list(kids),
                    provenance_tag=s.provenance_tag, owner=step_owner(s), role=step_role(s),
                    cites=getattr(s, "cites", None), key=key, registry_facts=tuple(dict.fromkeys(facts)),
                    source=getattr(s, "source", None), validity=validity)
    return _mint(new) if is_minted(s) else new


@contextmanager
def abstract_typing(abstraction: Optional[Abstraction]):
    """The typing memo of a firing on the abstract site: one memo of the
    abstraction's own (dropped with it), so no longer-lived ``kind_of`` memo
    keeps a placeholder (R2). ``None``: the enclosing memo, unchanged."""
    if abstraction is None:
        yield
        return
    from jacopy.central.objects import kind as _kind

    prev = _kind._active_memo()
    if abstraction._memo is None:
        abstraction._memo = _kind.kind_cache._Memo(abstraction.registry)
    _kind._MEMO_STATE.active = (abstraction.registry, abstraction._memo)
    try:
        yield
    finally:
        _kind._MEMO_STATE.active = prev
