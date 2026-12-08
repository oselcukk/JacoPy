"""
THE binding contract: bound variables, free variables, capture-avoiding
substitution, α-renaming and the nameless (de Bruijn) binder key.

One definition of binding for the whole library; rules, equality,
matching, ordering, the oracle and the display ask this module instead
of re-deciding "which occurrence is bound" by name.

Variable SORTS. A binder (today: :class:`~jacopy.core.indexed_sum.IndexedSum`)
binds a :class:`BoundVar` of one of two sorts:

* ``"atom"`` — the bound thing is an atom, matched by structural
  equality (a ``Symbol`` dummy binds exactly that Symbol).
* ``"index"`` — the bound thing is a string INDEX LABEL: the dummy is
  an atom whose class sets ``binds_index_label = True`` (a frame
  index), and it binds the label in every indexed atom's
  ``index_names`` (``e_a``, ``δ^a_b``, ``Γ^a_bc`` …).

So a ``Symbol("s")`` dummy does NOT bind the label ``s`` of ``e_s``:
the two sorts never alias.

Edges. Every walk here goes through the node field contract
(:func:`jacopy.core.fields.edges`): children AND slots of every node.

Fresh names come from the one service, :mod:`jacopy.core.fresh`.

Reserved labels. Index labels starting with :data:`RESERVED_PREFIX`
are the nameless markers of :func:`canonical_binder_key`; an input
that already carries one is refused (:class:`~jacopy.errors.BinderCaptureError`)
instead of risking an alias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple

from jacopy.core.expr import Atom, Expr, Symbol
from jacopy.core.fields import edges, identity_neighbours, rebuild, slots_of
from jacopy.core.fresh import fresh_name, names_in
from jacopy.errors import BinderCaptureError, PayloadSubstitutionError, JacoPyTypeError, JacoPyValueError

#: Prefix of the nameless index labels used by :func:`canonical_binder_key`.
RESERVED_PREFIX = "\x00"

#: The default name pool for fresh bound INDEX labels.
INDEX_POOL = ("s", "t", "u", "v", "w", "x", "y", "z")

SORTS = ("atom", "index")


@dataclass(frozen=True)
class BoundVar:
    """A variable a binder can bind: ``sort`` is ``"atom"`` (``key`` is
    the atom) or ``"index"`` (``key`` is the label string)."""

    sort: str
    key: Any

    def __post_init__(self) -> None:
        if self.sort not in SORTS:
            raise JacoPyValueError(f"BoundVar.sort must be one of {SORTS}, got {self.sort!r}")
        if self.sort == "index" and not isinstance(self.key, str):
            raise JacoPyTypeError("an index-sort BoundVar's key is its label string")
        if self.sort == "atom" and not (isinstance(self.key, Expr) and self.key.is_atom):
            raise JacoPyTypeError("an atom-sort BoundVar's key is a leaf expression (an atom)")


# --------------------------------------------------------------------- #
# Binders and their variables                                           #
# --------------------------------------------------------------------- #


def is_binder(node: Expr) -> bool:
    """Is ``node`` a binder? (Today: an IndexedSum.)"""
    from jacopy.core.indexed_sum import IndexedSum

    return isinstance(node, IndexedSum)


def _make_binder(node: Expr, dummy: Atom, body: Expr, range_=None) -> Expr:
    """The binder ``node`` with another dummy and body (and, when given, another range)."""
    from jacopy.core.indexed_sum import IndexedSum

    if not isinstance(node, IndexedSum):  # pragma: no cover - guarded by is_binder
        raise JacoPyTypeError("not a binder")
    return IndexedSum(dummy, node.range_ if range_ is None else range_, body)


def _listed_vars(range_) -> FrozenSet["BoundVar"]:
    """The variables that occur in a binder's explicit range: the names it lists
    (:func:`jacopy.core.index.listed_names` — ``Σ_{a∈(c,)}`` sums over ``{c}``). They occur OUTSIDE the
    binder: its own dummy does not bind them."""
    from jacopy.core.index import listed_names  # noqa: WPS433 - THE reading of a range's names

    return frozenset(BoundVar("index", name) for name in listed_names(range_))


def binds_index_label(atom: Expr) -> bool:
    """Does ``atom`` bind (and stand for) a string index label?"""
    from jacopy.core.trust import declared_attr  # noqa: WPS433

    return isinstance(atom, Atom) and declared_attr(
        atom, "binds_index_label", False, from_class=True, statement="binds its index label"
    ) is True


def _label(atom: Expr) -> str:
    name = getattr(atom, "name", None)
    if not isinstance(name, str) or not name:
        raise JacoPyTypeError(f"{type(atom).__name__} binds index labels but has no string name")
    return name


def binder_var(dummy: Expr) -> BoundVar:
    """The variable a binder with dummy ``dummy`` binds."""
    if not isinstance(dummy, Atom):
        raise JacoPyTypeError("a binder dummy must be an Atom")
    if binds_index_label(dummy):
        return BoundVar("index", _label(dummy))
    return BoundVar("atom", dummy)


def _index_labels(node: Expr) -> Tuple[str, ...]:
    labels = getattr(node, "index_names", None)
    if not labels:
        return ()
    return tuple(x for x in labels if isinstance(x, str))


def _index_vars(labels) -> FrozenSet["BoundVar"]:
    """The index VARIABLES among the label texts ``labels``: the names. A position (``e_2``, ``δ^s_1``) is a
    constant — no binder binds it, nothing is substituted for it, and it is no free variable of an expression
    (:func:`jacopy.core.index.name_texts`, the reading of the stored texts)."""
    from jacopy.core.index import name_texts  # noqa: WPS433

    return frozenset(BoundVar("index", x) for x in name_texts(labels))


# --------------------------------------------------------------------- #
# Free variables                                                        #
# --------------------------------------------------------------------- #


def free_vars(expr: Expr) -> FrozenSet[BoundVar]:
    """Every variable occurring FREE in ``expr``: atom-sort for every
    atom leaf, index-sort for every index NAME an indexed atom carries
    (and an index-binding atom itself) and for every name the explicit
    range of a binder lists, minus what an enclosing binder binds
    (shadowing respected; a binder's range stands outside it). A POSITION
    (``e_2``, ``δ^s_1``) is a constant, not a variable: it is not counted.
    Walks children and slots of every node."""
    if not isinstance(expr, Expr):
        raise JacoPyTypeError("free_vars expects an Expr")
    memo: Dict[int, FrozenSet[BoundVar]] = {}
    try:
        return _free(expr, memo)
    except RecursionError:
        raise JacoPyValueError("free_vars: expression nested too deeply for the recursion limit") from None


_IN_PROGRESS = frozenset({None})  # sentinel: a node whose free variables are being computed


def _free(node: Expr, memo: Dict[int, FrozenSet[BoundVar]]) -> FrozenSet[BoundVar]:
    hit = memo.get(id(node))
    if hit is _IN_PROGRESS:
        raise JacoPyValueError(f"cyclic identity graph through {type(node).__name__}")
    if hit is not None:
        return hit
    memo[id(node)] = _IN_PROGRESS
    if is_binder(node):
        bv = binder_var(node.dummy)
        inner = frozenset(x for x in _free(node.body, memo) if not _bound_by(x, bv))
        rng = node.range_
        out = inner | (_free(rng, memo) if isinstance(rng, Expr) else _listed_vars(rng))
    else:
        acc = set()
        if node.is_atom:
            if binds_index_label(node):
                acc |= _index_vars((_label(node),))
            else:
                acc.add(BoundVar("atom", node))
        acc |= _index_vars(_index_labels(node))
        # the whole IDENTITY: edges, and Exprs held by references / payload
        for e in identity_neighbours(node):
            acc |= _free(e, memo)
        out = frozenset(acc)
    memo[id(node)] = out
    return out


def _bound_by(x: BoundVar, bv: BoundVar) -> bool:
    """Does a binder of ``bv`` bind the occurrence ``x``? Its own
    variable, and — for an INDEX binder — every atom that carries the
    bound label (``e_a`` inside ``Σ_a`` is a function of the bound
    index, not a free atom: a fact about the one atom ``e_a`` outside
    says nothing about it; review S-1)."""
    if x == bv:
        return True
    return bv.sort == "index" and x.sort == "atom" and bv.key in _index_labels(x.key)


def bound_by(node: Expr, binders: Sequence[Expr]) -> bool:
    """THE binder query for a rewrite site: does any of ``binders`` (the
    binders enclosing a site, outermost first) bind a variable that
    occurs free in ``node`` — i.e. is ``node``, at that site, a BOUND
    occurrence that a rule stated for the free ``node`` must not
    rewrite? (``e_a`` under ``Σ_a``, ``i`` under ``Σ_i``; an inner binder
    of the same variable shadows nothing outward.) For an engine that
    descends into binder bodies (review S-1, lane A)."""
    if not isinstance(node, Expr):
        raise JacoPyTypeError("bound_by expects an Expr")
    fv = free_vars(node)
    for b in binders:
        if not is_binder(b):
            raise JacoPyTypeError("bound_by expects binders (IndexedSum nodes)")
        bv = binder_var(b.dummy)
        if any(_bound_by(x, bv) for x in fv):
            return True
    return False


def occurs_free(var: Expr, expr: Expr) -> bool:
    """Does the variable ``var`` (an atom; an index-binding atom stands
    for its label) occur free in ``expr``?"""
    return binder_var(var) in free_vars(expr)


# --------------------------------------------------------------------- #
# Fresh variables                                                       #
# --------------------------------------------------------------------- #


def renamed_atom(proto: Atom, name: str) -> Atom:
    """An atom of ``proto``'s class (and metadata) carrying ``name``:
    a Symbol, an index-binding atom, or any atom offering
    ``with_name``. Anything else is refused (no guessing at a
    constructor signature)."""
    if type(proto) is Symbol:
        return Symbol(name)
    with_name = getattr(proto, "with_name", None)
    if callable(with_name):
        out = with_name(name)
        if type(out) is not type(proto):
            raise JacoPyTypeError(f"{type(proto).__name__}.with_name returned {type(out).__name__}")
        return out
    if binds_index_label(proto):
        return type(proto)(name)
    raise JacoPyTypeError(
        f"cannot mint a fresh {type(proto).__name__}: give the class a with_name(name) "
        "method or use a Symbol / index dummy"
    )


def fresh_var(proto: Atom, *, avoid: Iterable[Expr] = (), avoid_names: Iterable[str] = (), hint: Optional[str] = None) -> Atom:
    """A fresh dummy of ``proto``'s sort and class, named by the one
    fresh-name service: not occurring (as a name or label) in
    ``avoid``. Index sort draws from :data:`INDEX_POOL` after the hint."""
    avoid = tuple(avoid) + (proto,)
    pool = INDEX_POOL if binds_index_label(proto) else ()
    base = hint or _label_or_name(proto)
    name = fresh_name(base, avoid=avoid, avoid_names=avoid_names, pool=pool)
    return renamed_atom(proto, name)


def fresh_vars_in_order(protos: Iterable[Atom], *, avoid: Iterable[Expr] = (), avoid_names: Iterable[str] = ()) -> Dict[Atom, Atom]:
    """An ORDER-PRESERVING fresh renaming of the dummies ``protos``:
    ``{proto: fresh atom}``, each fresh atom of its proto's class, the
    fresh names pairwise distinct and occurring in none of ``avoid``,
    ``avoid_names`` and ``protos``, and handed out so that two protos of
    one class and their two fresh atoms stand in the same order. The order
    is THE order where the renaming is asked for (:mod:`jacopy.core.order`,
    the one judgment the orientation rules ask): a dummy a binder of the
    current site binds is read by its binding position, a free one by its
    name; the fresh atoms are free there, and are handed out in the order of
    their names. The result does not depend on the order ``protos`` come in.

    A rule may orient by the ORDER of the names it meets (a canonical
    direction: ``[e_u, e_s] → −[e_s, e_u]``) and still hold for every
    value of them; what it may not do is depend on the name itself. A
    renaming that asks "does the rule fire alike on other names" therefore
    keeps the order (THE trial match of the firing gate): among free names
    the order of the names; a bound variable keeps its binder, so it stands
    where it stood whatever fresh name it takes."""
    from jacopy.core.order import sorted_structurally  # noqa: WPS433

    ordered = sorted_structurally(dict.fromkeys(protos))
    avoid = tuple(avoid) + tuple(ordered)
    avoid_names = tuple(avoid_names)
    made: list = []
    classes: Dict[type, Tuple[list, list]] = {}
    for proto in ordered:
        fresh = fresh_var(proto, avoid=(*avoid, *made), avoid_names=avoid_names)
        made.append(fresh)
        mine, theirs = classes.setdefault(type(proto), ([], []))
        mine.append(proto)
        theirs.append(fresh)
    out: Dict[Atom, Atom] = {}
    for mine, theirs in classes.values():
        # the protos of one class come in their structural order; the fresh atoms made for them are put in
        # that order too, and the k-th proto takes the k-th
        out.update(zip(mine, sorted_structurally(theirs)))
    return out


def _label_or_name(atom: Atom) -> str:
    name = getattr(atom, "name", None)
    if isinstance(name, str) and name:
        return name.lstrip(RESERVED_PREFIX) or "v"
    return "v"


# --------------------------------------------------------------------- #
# Capture-avoiding substitution                                         #
# --------------------------------------------------------------------- #


def _hidden_neighbours(node: Expr) -> list:
    own = edges(node)
    return [e for e in identity_neighbours(node) if not any(e is x for x in own)]


def _default_occurs(var: Expr) -> Callable[[Expr], bool]:
    if isinstance(var, Atom):
        return lambda e: occurs_free(var, e)
    from jacopy.core.fields import iter_identity_nodes  # noqa: WPS433

    return lambda e: any(n == var for n in iter_identity_nodes(e))


def occurs_unreachable(expr: Expr, var: Expr) -> bool:
    """Does ``var`` occur somewhere in ``expr`` where a substitution cannot
    reach it — in the non-edge identity (a structure reference, hidden
    payload) of a node met along the edges? The question a caller asks
    BEFORE substituting, instead of catching the refusal of
    :func:`refuse_unreachable`."""
    occurs = _default_occurs(var)
    stack, seen = [expr], set()
    while stack:
        node = stack.pop()
        if not isinstance(node, Expr) or id(node) in seen:
            continue
        seen.add(id(node))
        if node == var:
            continue
        if not is_binder(node) and any(occurs(e) for e in _hidden_neighbours(node)):
            return True
        stack.extend(edges(node))
    return False


def refuse_unreachable(node: Expr, var: Expr, occurs: Optional[Callable[[Expr], bool]] = None) -> None:
    """THE policy for a substitution target hidden from the edges (K-SAG
    F25G3 K4X-B K-4; one rule for :func:`substitute` and
    :meth:`~jacopy.core.expr.Expr.substitute_atom`, under a binder or
    not): when ``var`` occurs in ``node``'s identity OUTSIDE its edges (a
    structure reference, hidden payload),
    :class:`~jacopy.errors.PayloadSubstitutionError` — the substitution
    cannot reach it, and a silent no-op would claim a change it did not
    make. ``occurs(e)`` decides an occurrence (default: ``var`` free in
    ``e`` for an atom, a structurally equal node in ``e``'s identity for
    a compound pattern)."""
    hidden = _hidden_neighbours(node)
    if not hidden:
        return
    if occurs is None:
        occurs = _default_occurs(var)
    for e in hidden:
        if occurs(e):
            raise PayloadSubstitutionError(
                f"{var!r} occurs in the non-edge identity of {node!r} (a structure reference or "
                "hidden payload): substitution cannot reach it, and a silent no-op would change "
                "nothing while claiming to"
            )


def substitute(expr: Expr, var: Atom, value: Expr) -> Expr:
    """``expr[var := value]``, capture-avoiding.

    ``var`` is an atom: atom sort replaces its occurrences; an
    index-binding atom renames its label — in the indexed atoms and in
    the explicit ranges that list it — and then ``value`` must be an
    index-binding atom too. A binder that binds ``var`` shadows it in its
    body (its range stands outside it and is substituted); a binder whose
    dummy occurs free in ``value`` (while ``var`` occurs free in its body)
    is α-renamed first with a fresh dummy. Returns ``expr`` itself when
    nothing changes — in particular when ``var`` carries a POSITION: a
    position is a constant, it is no variable of any expression
    (:func:`free_vars`), so nothing is substituted for it (the indexed
    atoms' own renaming reads it the same way).

    A label put for a name may turn an indexed atom into its signed
    canonical form (``γ^1_{2c}[c := 1]`` is ``−γ^1_12``). Under a sign the
    caller wrote, the two signs are the atom itself: ``(−γ^1_{2c})[c := 1]``
    is ``γ^1_12``, not ``−(−γ^1_12)`` (:func:`_signed_under_a_sign`)."""
    if not isinstance(expr, Expr) or not isinstance(value, Expr):
        raise JacoPyTypeError("substitute expects Exprs")
    bv = binder_var(var)
    if bv.sort == "index" and not binds_index_label(value):
        raise JacoPyTypeError(
            f"an index label ({bv.key!r}) can only be renamed to another index "
            f"(an index-binding atom), not to {type(value).__name__}"
        )
    value_free = free_vars(value)
    memo: Dict[int, FrozenSet[BoundVar]] = {}
    try:
        return _subst(expr, var, bv, value, value_free, memo)
    except RecursionError:
        raise JacoPyValueError("substitute: expression nested too deeply for the recursion limit") from None


def _subst(node, var, bv, value, value_free, memo):
    if bv not in _free(node, memo):
        return node
    if not is_binder(node):
        refuse_unreachable(node, var, lambda e: bv in _free(e, memo))
    if bv.sort == "atom" and node == var:
        return value
    if bv.sort == "index" and binds_index_label(node) and _label(node) == bv.key:
        return value
    if is_binder(node):
        dummy, body = node.dummy, node.body
        dv = binder_var(dummy)
        rng = node.range_
        if isinstance(rng, Expr):  # pragma: no cover - no library range is an expression today
            raise JacoPyTypeError("an Expr-valued binder range is not supported by substitution")
        new_range = rng
        if bv.sort == "index":
            # the range stands OUTSIDE the binder: a name it lists is substituted whatever the dummy is
            from jacopy.core.index import index_label, substituted_range  # noqa: WPS433

            new_range = substituted_range(rng, bv.key, index_label(value))
        if dv == bv:
            new_body = body  # the body is shadowed
        else:
            if dv in value_free and bv in _free(body, memo):
                # α-rename the binder away from the value's free variables
                new_dummy = fresh_var(dummy, avoid=(body, value, var))
                body = substitute(body, dummy, new_dummy)
                dummy = new_dummy
            new_body = _subst(body, var, bv, value, value_free, {})
        if dummy is node.dummy and new_body is node.body and new_range is rng:
            return node
        return _make_binder(node, dummy, new_body, new_range)
    if node.is_atom:
        out = node
        slots = slots_of(node)
        if slots:
            new_slots = tuple(_subst(s, var, bv, value, value_free, memo) for s in slots)
            if any(a is not b for a, b in zip(new_slots, slots)):
                from jacopy.core.fields import library_with_slots

                out = library_with_slots(node, *new_slots)
        if bv.sort == "index" and bv.key in _index_labels(out):
            # the atom's own label renaming (an index -> index rename is
            # idempotent, so its slot walk repeating the rename is harmless)
            out = out.substitute_atom(var, value)
        return out
    old_edges = edges(node)
    new_edges = tuple(_subst(e, var, bv, value, value_free, memo) for e in old_edges)
    if bv.sort == "index" and len(old_edges) == 1:
        folded = _signed_under_a_sign(node, old_edges[0], new_edges[0])
        if folded is not None:
            return folded
    return rebuild(node, new_edges)


def _signed_under_a_sign(node: Expr, old: Expr, new: Expr) -> Optional[Expr]:
    """``x`` for ``node = −old`` when the renaming of a label turned ``old`` into ``new = −x``: the sign the
    substitution made (an indexed atom's canonical sign: ``γ^1_{2c}[c := 1]`` is ``−γ^1_12``) under the sign
    that stood over it is the atom itself. ``None`` for anything else — in particular for a sign over a sign the
    CALLER wrote (``old`` is a sign already: the substitution made none, and ``−(−f)`` and ``f`` stay the two
    nodes they are, for the identity of a sum too) and for a caller's own sign class."""
    from jacopy.core.expr import Neg  # noqa: WPS433

    if type(node) is Neg and type(new) is Neg and type(old) is not Neg:
        return new.arg
    return None


def substitute_pattern(node: Expr, pattern: Expr, value: Expr) -> Expr:
    """``node[pattern := value]`` for a COMPOUND ``pattern`` at a binder
    ``node``, capture-avoiding (K-SAG F25G3 K4X-B K-3). The pattern's free
    variables are free variables: when the bound dummy occurs free in
    ``pattern``, no occurrence inside the body is the pattern (there the
    dummy is the bound one) and ``node`` is returned; when it occurs free
    in ``value``, the binder is α-renamed first; otherwise the body is
    substituted (an inner binder applies the same rule)."""
    if not is_binder(node):
        raise JacoPyTypeError("substitute_pattern expects a binder")
    if node == pattern:
        return value
    dummy, body = node.dummy, node.body
    if occurs_free(dummy, pattern):
        return node  # inside, the dummy is bound: the free pattern does not occur
    if occurs_free(dummy, value):
        new_dummy = fresh_var(dummy, avoid=(body, value, pattern))
        body = substitute(body, dummy, new_dummy)
        dummy = new_dummy
    new_body = body.substitute_atom(pattern, value)
    if dummy is node.dummy and new_body is node.body:
        return node
    return _make_binder(node, dummy, new_body)


def substitute_many(expr: Expr, mapping: Mapping[Atom, Expr]) -> Expr:
    """Simultaneous capture-avoiding substitution (``a ↔ b`` swaps
    work): each variable first goes to a fresh placeholder of its
    class, then each placeholder to its value."""
    items = list(mapping.items())
    if not items:
        return expr
    keys = [binder_var(v) for v, _ in items]
    if len(set(keys)) != len(keys):
        raise JacoPyValueError("substitute_many: a variable appears twice")
    everything = (expr,) + tuple(v for v, _ in items) + tuple(t for _, t in items)
    placeholders = []
    taken: set = set()
    for v, _ in items:
        p = fresh_var(v, avoid=everything, avoid_names=taken)
        taken.add(getattr(p, "name"))
        placeholders.append(p)
    cur = expr
    for (v, _), p in zip(items, placeholders):
        cur = substitute(cur, v, p)
    for (_, t), p in zip(items, placeholders):
        cur = substitute(cur, p, t)
    return cur


# --------------------------------------------------------------------- #
# Binder operations                                                     #
# --------------------------------------------------------------------- #


def rename_binder(node: Expr, new_dummy: Atom) -> Expr:
    """The α-equivalent binder using ``new_dummy`` (the contract of
    ``IndexedSum.with_dummy``): refused with
    :class:`~jacopy.errors.BinderCaptureError` when ``new_dummy``
    occurs free in the body (renaming would capture it) or is of
    another sort."""
    if not is_binder(node):
        raise JacoPyTypeError("rename_binder expects a binder")
    old = binder_var(node.dummy)
    new = binder_var(new_dummy)
    if new == old:
        return node
    if new.sort != old.sort:
        raise BinderCaptureError(
            f"cannot rename a {old.sort}-sort dummy {node.dummy!r} to the {new.sort}-sort {new_dummy!r}"
        )
    if new in free_vars(node.body):
        raise BinderCaptureError(
            f"renaming the dummy of {node!r} to {new_dummy!r} would capture the free "
            f"occurrence of {new_dummy!r} in the body; pick a fresh dummy (jacopy.core.binding.fresh_var)"
        )
    return _make_binder(node, new_dummy, substitute(node.body, node.dummy, new_dummy))


def instantiate_binder(node: Expr, value: Expr) -> Expr:
    """The body with the bound variable replaced by ``value``
    (capture-avoiding) — ``IndexedSum.substitute_dummy_with``."""
    if not is_binder(node):
        raise JacoPyTypeError("instantiate_binder expects a binder")
    return substitute(node.body, node.dummy, value)


def instances(node: Expr, depth: int, limit: int):
    """THE instances of what stands under the ``depth`` outermost binders of ``node`` (``node`` is a binder whose
    body is a binder, ``depth`` deep): ``(instances, complete)``. An instance is ``(assignment, expr)`` — the
    body with every one of those bound variables replaced by a label its range is known to hold
    (:func:`jacopy.core.index.members`), and ``assignment`` the ``(dummy, label)`` pairs that give it, outermost
    first (the dummies as ``node`` writes them). The binders are instantiated from the outermost in
    (:func:`instantiate_binder`, capture-avoiding), so a range that lists the name of an enclosing binder is read
    with that name's label (``Σ_{a∈(1,2)} Σ_{c∈(a)}``: ``c`` is 1 under ``a = 1`` and 2 under ``a = 2``); a name
    no binder binds stays the free name it is. ``complete``: every range was enumerated whole, so the instances
    are ALL of them. A binder of atom sort has no label to put, and a family of more than ``limit`` instances is
    not enumerated: then no instance is returned and the answer is not complete."""
    if depth < 0 or limit < 0:
        raise JacoPyValueError("instances: depth and limit are not negative")
    dummies = []
    cur = node
    for _ in range(depth):
        if not is_binder(cur):
            raise JacoPyTypeError("instances expects a binder nested as deep as asked")
        dummies.append(cur.dummy)
        cur = cur.body
    out: list = []
    complete = _instances(node, tuple(dummies), (), limit, out)
    if complete is None:
        return (), False
    return tuple(out), complete


def _instances(node: Expr, dummies: tuple, assignment: tuple, limit: int, out: list) -> Optional[bool]:
    """Fill ``out`` with the instances below ``assignment``; were they all of them? ``None``: more than
    ``limit`` (:func:`instances` then returns none)."""
    if len(dummies) == len(assignment):
        if len(out) >= limit:
            return None
        out.append((assignment, node))
        return True
    from jacopy.core.index import members  # noqa: WPS433 - THE enumeration of a range

    if binder_var(node.dummy).sort != "index":
        return False
    labels, complete = members(node.range_, limit + 1)
    for label in labels:
        inner = instantiate_binder(node, renamed_atom(node.dummy, label.text))
        deeper = _instances(inner, dummies, assignment + ((dummies[len(assignment)], label),), limit, out)
        if deeper is None:
            return None
        complete = complete and deeper
    return complete


def push_into_binder(node: Expr, outer: Sequence[Expr], build: Callable[[Expr], Expr]) -> Expr:
    """Move context INTO a binder: ``C[Σ_d body] → Σ_d C[body]`` where
    ``build(body)`` produces ``C[body]`` and ``outer`` are the operands
    of ``C`` outside the binder. When the bound variable occurs free in
    any outer operand the binder is first α-renamed to a fresh dummy,
    so the move never captures."""
    if not is_binder(node):
        raise JacoPyTypeError("push_into_binder expects a binder")
    outer = tuple(outer)
    dv = binder_var(node.dummy)
    dummy, body = node.dummy, node.body
    if any(dv in free_vars(o) for o in outer):
        new_dummy = fresh_var(dummy, avoid=(body,) + outer)
        body = substitute(body, dummy, new_dummy)
        dummy = new_dummy
    new_body = build(body)
    if not isinstance(new_body, Expr):
        raise JacoPyTypeError("push_into_binder: build must return an Expr")
    return _make_binder(node, dummy, new_body)


# --------------------------------------------------------------------- #
# Nameless (de Bruijn) markers and the α-canonical key                  #
# --------------------------------------------------------------------- #


import contextvars as _contextvars  # noqa: E402

#: set while the binding service itself mints nameless markers
_MINTING = _contextvars.ContextVar("jacopy_binding_minting_markers", default=False)

#: set while the key encoder works on nodes that carry this module's markers (:class:`keying_marked`)
_KEYING_MARKED = _contextvars.ContextVar("jacopy_binding_keying_marked", default=False)


class keying_marked:
    """``with keying_marked():`` — the key encoder (:mod:`jacopy.core.order`) is working on nodes this service
    marked: the body of a binder it keys, a sub-expression it reads under the binders it stands under. A node
    met there may hold the markers of those binders (:func:`marker_base`). It lets no label be made: only the
    service's own minting does (:func:`check_label`)."""

    __slots__ = ("_token",)

    def __enter__(self) -> "keying_marked":
        self._token = _KEYING_MARKED.set(True)
        return self

    def __exit__(self, *exc) -> bool:
        _KEYING_MARKED.reset(self._token)
        return False


def check_label(label: str) -> str:
    """``label`` unchanged, or :class:`~jacopy.errors.BinderCaptureError`
    when a CALLER's index label uses :data:`RESERVED_PREFIX` — the
    prefix of the nameless binder markers, which only this module
    mints (:func:`index_marker`, :func:`canonical_body`). Every
    index-label constructor (``FrameIndex``, ``frame_index_str``) asks
    here, so a user label can never alias a marker."""
    if isinstance(label, str) and label.startswith(RESERVED_PREFIX) and not _MINTING.get():
        raise BinderCaptureError(
            f"index label {label!r} uses the reserved binder-marker prefix {RESERVED_PREFIX!r}"
        )
    return label


def binder_label(
    label: Optional[str],
    outer: Iterable = (),
    *,
    hint: str = "s",
    on_capture: str = "raise",
) -> str:
    """THE label of a NEW index binder whose body will hold ``outer``
    (Exprs, or free index labels given as strings).

    * ``label is None`` — a fresh label: free in none of ``outer`` and
      used by none of them (the fresh-name service, pool :data:`INDEX_POOL`);
    * an explicit ``label`` that occurs FREE in ``outer`` would capture it
      (``Σ_s L(e^s, ∇_{e_s} u, v)`` with ``u = e_s``): refused with
      :class:`~jacopy.errors.BinderCaptureError` (``on_capture="raise"``,
      a caller's explicit choice), or replaced by a fresh label
      (``on_capture="fresh"``, a rule's preferred label: the binder is the
      same up to α-renaming, so the choice is never semantic).

    Every library builder of an index sum over caller operands asks here
    (K-SAG phase 2.5, T2b L4-1); a fixed literal bound label is never
    used unchecked."""
    if on_capture not in ("raise", "fresh"):
        raise JacoPyValueError("on_capture must be 'raise' or 'fresh'")
    exprs, labels = [], set()
    for o in outer:
        if isinstance(o, Expr):
            exprs.append(o)
        elif isinstance(o, str):
            labels.add(o)
        elif o is not None:
            raise JacoPyTypeError(f"binder_label: outer items are Exprs or index labels, got {type(o).__name__}")
    if label is not None:
        if not isinstance(label, str) or not label:
            raise JacoPyTypeError("a bound index label is a non-empty str")
        check_label(label)
        var = BoundVar("index", label)
        captured = label in labels or any(var in free_vars(e) for e in exprs)
        if not captured:
            return label
        if on_capture == "raise":
            raise BinderCaptureError(
                f"bound index {label!r} occurs free in an operand of the sum; it would capture it "
                "(pass another label, or none for a fresh one)"
            )
        hint = label
    return fresh_name(hint, avoid=exprs, avoid_names=labels, pool=INDEX_POOL)


def index_marker(dummy: Atom, level: int) -> Atom:
    """The nameless stand-in for an INDEX-sort dummy bound at depth
    ``level``: an atom of the dummy's class carrying the reserved label
    ``"\\x00b<level>"`` (an atom-sort dummy needs no stand-in: the key
    encoder maps its occurrences to their depth directly)."""
    if not binds_index_label(dummy):
        raise JacoPyTypeError("index_marker expects an index-binding dummy")
    token = _MINTING.set(True)
    try:
        return type(dummy)(f"{RESERVED_PREFIX}b{level}")
    finally:
        _MINTING.reset(token)


def reserved_labels(expr: Expr) -> FrozenSet[str]:
    """Free index labels of ``expr`` that use the reserved prefix."""
    return frozenset(
        v.key for v in free_vars(expr) if v.sort == "index" and v.key.startswith(RESERVED_PREFIX)
    )


def marker_level(label) -> Optional[int]:
    """The binder depth of the nameless marker ``label`` (what :func:`index_marker` made it for); ``None`` for
    any other label."""
    head = RESERVED_PREFIX + "b"
    if isinstance(label, str) and label.startswith(head):
        digits = label[len(head):]
        if digits.isascii() and digits.isdigit():
            return int(digits)
    return None


def marker_base(labels: Iterable[str]) -> Optional[int]:
    """THE binder depth the key of a node starts at when the node holds the reserved labels ``labels`` free and
    is one this service made: the first depth above every marker among them, so the binders inside the node
    are numbered after the binders it stands under and no two markers alias. Such a node is asked for its key
    on its own while the service works: the free variables of a marked body are a set, and an operator atom
    that carries a binder is hashed into it (``∇_{Σ_t γ^t_su e_t}`` below ``Σ_s Σ_u``: the binder ``Σ_t`` holds
    the markers of ``s`` and ``u``). ``None`` when the service is not at work (neither minting nor
    :class:`keying_marked`), or when a label is not one of its markers: a CALLER's label with the reserved
    prefix, which the key refuses."""
    if not (_MINTING.get() or _KEYING_MARKED.get()):
        return None
    levels = [marker_level(label) for label in labels]
    if not levels or any(level is None for level in levels):
        return None
    return max(levels) + 1


def canonical_body(node: Expr, level: int) -> Expr:
    """The body of binder ``node`` keyed at depth ``level``: an
    index-sort dummy's label is replaced by its nameless marker; an
    atom-sort body is returned as is (its occurrences are keyed by
    depth during encoding)."""
    if not is_binder(node):
        raise JacoPyTypeError("canonical_body expects a binder")
    if binds_index_label(node.dummy):
        marker = index_marker(node.dummy, level)
        token = _MINTING.set(True)  # the labelled atoms of the body are rebuilt with the marker
        try:
            return substitute(node.body, node.dummy, marker)
        finally:
            _MINTING.reset(token)
    return node.body


def out_of_order(first: Atom, second: Atom) -> bool:
    """Do two index labels that an atom's slot symmetry lets exchange stand OUT of their order where the atom
    is built: must its constructor write them the other way round (K-SAG F26 round 10f)? ``first`` and
    ``second`` are the two labels as index atoms, in the order the caller gave them.

    Only an order that is a fact of the STRUCTURE is read, and it is THE order judgment's
    (:func:`jacopy.core.order.precedes`):

    * two positions are constants;
    * a name a binder of the current scope binds (:func:`jacopy.core.order.bound_scope`: the binders of the
      engine's rewrite site, those a tree pass has descended through) is read by its binding position, never by
      its text, and stands before a position and before a name no binder binds.

    A name no binder binds is a variable whose text the caller chose. Compared with another such name, or with
    a position, its TEXT would decide — and two writings of one statement that differ only in the names they
    use would be two objects (``γ^1_{ca}`` built as ``−γ^1_{ac}``, ``γ^1_{ac}`` as itself), with two verdicts.
    Such a pair is never out of order: it stands as the caller wrote it, whatever the texts are. Its order
    normal form is the slot-order pass's, where the atom stands
    (:func:`jacopy.algorithms.normalize_alternating.normalize_alternating`: the same judgment, asked by the
    simplifier of both sides of a statement alike)."""
    from jacopy.core.index import is_position_text  # noqa: WPS433 - THE reading of a stored label text
    from jacopy.core.order import bound_scope, precedes  # noqa: WPS433

    labels = (_label(first), _label(second))
    bound = {_label(d) for d in bound_scope() if binds_index_label(d)}
    if not any(text in bound for text in labels) and not all(is_position_text(text) for text in labels):
        return False  # a name no binder binds, and no bound label to stand before it: as written
    return precedes(second, first)


def range_key(range_: Any) -> Any:
    """The identity of a binder range: the object itself (hashable,
    with its own ``==``); ``None`` for an unbounded range. An
    unhashable range is refused — two ranges are never identified by
    their repr text."""
    if range_ is None:
        return None
    try:
        hash(range_)
    except TypeError:
        raise JacoPyTypeError(f"a binder range must be hashable, got {type(range_).__name__}") from None
    return range_


def canonical_binder_key(expr: Expr) -> Any:
    """The α-canonical identity key of ``expr``: equal for α-equivalent
    expressions whatever names their dummies carry, different whenever
    the expressions differ otherwise. Bound variables are replaced by
    nameless depth markers (de Bruijn levels); the walk covers children
    and slots, so a binder hidden in an operator slot is keyed in scope.
    This is :func:`jacopy.core.order.structural_key` (one key for
    identity and order)."""
    from jacopy.core.order import structural_key

    return structural_key(expr)


__all__ = [
    "BoundVar",
    "INDEX_POOL",
    "RESERVED_PREFIX",
    "SORTS",
    "binder_label",
    "binder_var",
    "binds_index_label",
    "bound_by",
    "canonical_binder_key",
    "check_label",
    "canonical_body",
    "free_vars",
    "fresh_var",
    "fresh_vars_in_order",
    "index_marker",
    "instances",
    "instantiate_binder",
    "is_binder",
    "keying_marked",
    "marker_base",
    "marker_level",
    "occurs_free",
    "out_of_order",
    "push_into_binder",
    "range_key",
    "rename_binder",
    "renamed_atom",
    "reserved_labels",
    "substitute",
    "substitute_many",
]
