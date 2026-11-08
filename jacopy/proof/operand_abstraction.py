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
* holds a caller's numeral, or is not shown defined
  (:func:`jacopy.proof.kernel.extensionality._defined`), or stands under a
  non-natural power (its domain condition is read on the base);
* answers a registry declaration other than an order one, or its placeholder
  would answer one (class- or predicate-level declarations), or the registry
  filters visibility (strict mode, ``axioms()``);
* is typed outside phase 1 (:data:`ABSTRACTED_KINDS`: a function, a form or a
  multivector of a concrete degree, a vector; never a zero, never a value
  claim);
* or the walk exceeds :data:`ABSTRACTION_BUDGET` / cannot read an edge.

The same caller node (:func:`jacopy.core.trust.identity_key`) is one
placeholder; two distinct objects of an opaque identity are two."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

from jacopy.core.expr import Expr, Integer, Power, Rational
from jacopy.core.opaque_operand import OpaqueOperand

__all__ = ["ABSTRACTION_BUDGET", "ABSTRACTED_KINDS", "Abstraction", "abstract_site", "holds_placeholder",
           "restore", "translate_reads"]

#: the node budget of one abstraction walk (site and the identity graphs of its caller nodes)
ABSTRACTION_BUDGET = 4096

#: the phase-1 kinds a caller node is abstracted at (decision 8; chef answer 4: tensors, caller
#: numerals, operators and symbolic degrees are phase 2)
ABSTRACTED_KINDS = frozenset({"function", "form", "multivector", "vector"})

#: did this process ever make a placeholder (the step builder's leak check runs only then)
_MADE = [False]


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
    return _MADE[0]


def _registry_silent(node, registry) -> bool:
    """Does ``node`` answer no visible declaration but an order one? Read
    through :meth:`~jacopy.core.registry.PropertyRegistry.all_for` (recorded:
    the abstraction rests on the answers; a placeholder's are translated to
    its source's by :func:`translate_reads`, or the abstraction is refused)."""
    from jacopy.core.properties import AntiCommuting, NonCommuting

    return all(isinstance(p, (NonCommuting, AntiCommuting)) for p in registry.all_for(node))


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
    """THE placeholder of the caller node ``node`` (raises on a refusal)."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.trust import honest_identity, identity_key, is_nominal_class, library_node, opaque_identity
    from jacopy.proof.kernel.extensionality import _defined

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
    if not _defined(node, registry):
        raise _refused()
    if registry is not None:
        if registry.strict_axioms_only or registry.axiom_whitelist is not None:
            raise _refused()
        if not _registry_silent(node, registry):
            raise _refused()
    k = kind_of(node, registry)
    if not _phase1_kind(k):
        raise _refused()
    ph = OpaqueOperand(k, _source_profile(node, registry), identity_key(node))
    if registry is not None and not _registry_silent(ph, registry):
        raise _refused()  # the placeholder would answer a class / predicate declaration its source does not
    _MADE[0] = True
    return ph


def abstract_site(expr: Expr, registry, *, bound=()) -> Optional[Abstraction]:
    """The abstraction of the rule site ``expr`` (module docstring), or
    ``None`` (the site stays inert). Asked only by the engine's firing gate
    (``ExpansionEngine._firings``) of a site holding a caller's node."""
    from jacopy.core.registry import begin_reads, end_reads
    from jacopy.core.trust import library_node, library_rewrite_allowed

    if not isinstance(expr, Expr) or not library_node(expr):
        return None
    log = begin_reads()
    try:
        out = _abstract(expr, registry, tuple(bound))
    except Exception:  # noqa: BLE001 - a refusal, a budget, a caller's accessor that fails: the site stays inert
        return None
    finally:
        end_reads(log)
    site, table = out
    if not table or not library_rewrite_allowed(site, deep=True):
        return None
    abstraction = Abstraction(site, table, (), registry)
    # the typing and declaration reads the abstraction rests on, stated of the caller's nodes
    facts = translate_reads(log, abstraction)
    if facts is None:
        return None
    abstraction.reads = facts
    return abstraction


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
        power = type(node) is Power and node.exponent_class() not in ("natural", "zero")
        stack.append((node, True))
        for i, k in enumerate(kids):
            if not isinstance(k, Expr) or id(k) in done:
                continue
            if library_node(k):
                stack.append((k, False))
                continue
            if i == head or power:
                raise _refused()  # a head's semantics / a power's domain is read on this edge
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


#: ``id(result) -> result`` of the latest firings on an abstract site (bounded; the step builder walks these)
_ABSTRACT_RESULTS: dict = {}
_ABSTRACT_RESULTS_MAX = 512


def note_result(out) -> None:
    """Keep ``out``, the result of a firing on an abstract site, for the step
    builder's whole walk (:func:`leaks_into_step`)."""
    if len(_ABSTRACT_RESULTS) >= _ABSTRACT_RESULTS_MAX:
        _ABSTRACT_RESULTS.clear()
    _ABSTRACT_RESULTS[id(out)] = out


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
    """Does any node reachable from ``root`` through its edges, references
    and whole identity key (a binder's dummy included, which the identity
    graph does not walk) hold an :class:`OpaqueOperand`? Unreadable: yes."""
    from jacopy.core.binding import is_binder
    from jacopy.core.fields import identity_neighbours, key_exprs
    from jacopy.core.trust import is_library_class

    stack, seen, keep = [root], set(), []
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        keep.append(n)
        if type(n) is OpaqueOperand:
            return True
        stack.extend(identity_neighbours(n))
        stack.extend(key_exprs(n))
        if is_binder(n) and is_library_class(type(n)):
            stack.append(n.dummy)  # a binder's key is its body's canonical image: its dummy is read here
    return False


def translate_reads(entries, abstraction: Abstraction):
    """The registry reads a firing on the abstract site made, as reads of the
    caller's nodes (the step's hypotheses), or ``None`` when one cannot be
    stated so: the source answers the query differently from its placeholder
    (the abstraction is not faithful there), or a non-registry record holds a
    placeholder. An order read (``NonCommuting`` / ``AntiCommuting``) of a
    placeholder stands for the same read of every node of its source's
    identity graph: the placeholder's order profile summarises them all."""
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.properties import AntiCommuting, NonCommuting
    from jacopy.core.registry import RAW_READ
    from jacopy.core.trust import STRUCTURE_READ, USER_READ
    from jacopy.proof.registry_facts import RegistryFact, answer, facts_from_log, property_content, same_content

    registry = abstraction.registry
    out = []
    for entry in entries:
        if len(entry) > 3 and entry[3] in (USER_READ, STRUCTURE_READ):
            if holds_placeholder(entry[2]):
                return None
            out.extend(facts_from_log((entry,)))
            continue
        expr, prop_cls = entry[0], entry[1]
        if not holds_placeholder(expr):
            out.extend(facts_from_log((entry,)))
            continue
        if registry is None:
            return None
        restored = restore(expr, abstraction)
        if restored is None:
            return None
        raw = len(entry) > 3 and entry[3] == RAW_READ
        fact = RegistryFact(restored, prop_cls, property_content(entry[2]), raw=raw)
        if not same_content(fact.value, answer(registry, fact)):
            return None  # the source answers otherwise: the placeholder does not stand for it here
        if type(expr) is OpaqueOperand and prop_cls in (NonCommuting, AntiCommuting):
            for count, n in enumerate(iter_identity_nodes(restored)):
                if count >= ABSTRACTION_BUDGET:
                    return None
                probe = RegistryFact(n, prop_cls, None, raw=True)
                out.append(RegistryFact(n, prop_cls, answer(registry, probe), raw=True))
            continue
        out.append(fact)
    return tuple(dict.fromkeys(out))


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
