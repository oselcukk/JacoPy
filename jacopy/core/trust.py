"""
THE trust helper: is a class one of the package's own?

One question, one answer, used by every place that grants something to
library code and not to a caller's code — kernel facts carried by class
attributes, declaring structures, rule roles (``expansion.is_library_rule``),
derivation tables, deep-freeze of inference parameters.
"""

from __future__ import annotations

#: ``id(class) -> class`` verified as library classes (only positive answers are cached: a class
#: asked about before its module finished binding it is re-checked later). Keyed by IDENTITY, the
#: class kept alive so its id is never reused: a class object is never a dict / set key nor the
#: operand of an ``in`` test in this module (its metaclass's ``__eq__`` / ``__hash__`` would answer;
#: K-SAG F26 C, KC r2 S-2 / M-1; ratchet tests/test_contract_caller_identity_reads.py)
_VERIFIED: dict = {}


def is_library_class(cls: type) -> bool:
    """(see :func:`_verified`)"""
    if not isinstance(cls, type):
        return False
    if _VERIFIED.get(id(cls)) is cls:
        return True
    if _class_get(_NOT_LIBRARY, cls) is True:
        return False
    ok = _verified(cls)
    if ok:
        _VERIFIED[id(cls)] = cls
    elif not _spells_library_module(cls):
        # a class whose module is no ``jacopy`` module is never one (a caller's class: the check is
        # not repeated); a ``jacopy`` spelling is re-checked (a class asked before its module bound it)
        _class_put(_NOT_LIBRARY, cls, True)
    return ok


#: ``id(class) -> (class, True)``: classes outside every ``jacopy`` module (bounded)
_NOT_LIBRARY: dict = {}


def _spells_library_module(cls) -> bool:
    mod = _class_dict(cls).get("__module__", "")
    return not isinstance(mod, str) or mod == "jacopy" or mod.startswith("jacopy.")


def _class_get(table: dict, cls):
    """THE read of a class-keyed table (``id(cls) -> (cls, value)``): the
    stored value for this very class object, else ``_ABSENT``. No class's
    (or metaclass's) ``__eq__`` / ``__hash__`` is asked."""
    hit = table.get(id(cls))
    if hit is not None and hit[0]() is cls:
        return hit[1]
    return _ABSENT


def _class_put(table: dict, cls, value, cap: int = 4_096) -> None:
    """THE write of a class-keyed table: the class is held WEAKLY (a caller's
    class is never kept alive by the library) and its entry leaves with it, so
    a dead class's id never answers for a new one. Bounded: cleared when it
    grows large."""
    import weakref

    if len(table) >= cap:
        table.clear()
    k = id(cls)

    def _forget(ref, k=k, table=table):
        cur = table.get(k)
        if cur is not None and cur[0] is ref:
            del table[k]

    table[k] = (weakref.ref(cls, _forget), value)


_ABSENT = object()


def _mro(cls) -> tuple:
    """``cls.__mro__`` read through ``type``'s own descriptor (a metaclass
    cannot answer instead)."""
    return _MRO_OF(cls)


def _class_dict(k):
    """``k.__dict__`` read through ``type``'s own descriptor."""
    return _DICT_OF(k)


_MRO_OF = type.__dict__["__mro__"].__get__
_DICT_OF = type.__dict__["__dict__"].__get__

#: ``id(class) -> class``: verified LIBRARY classes with ``Expr`` (resp. ``Atom``) in their MRO, by
#: identity (K-SAG PERF O3). For such a class ``isinstance(x, Expr)`` never changes (an ABC
#: registration is never undone); any other class is asked by ``isinstance`` as before.
_EXPR_CLASSES: dict = {}
_ATOM_CLASSES: dict = {}
#: ``[Expr, Atom]`` once :mod:`jacopy.core.expr` is loaded (bound at first use: core.expr imports this
#: module)
_EXPR_ATOM: list = [None, None]


def _expr_atom():
    if _EXPR_ATOM[0] is None:
        from jacopy.core.expr import Atom, Expr

        _EXPR_ATOM[0], _EXPR_ATOM[1] = Expr, Atom
    return _EXPR_ATOM


def _is_expr(x) -> bool:
    """``isinstance(x, Expr)``, answered from a table for a library class."""
    t = type(x)
    if _EXPR_CLASSES.get(id(t)) is t:
        return True
    Expr = _expr_atom()[0]
    ok = isinstance(x, Expr)
    if ok and is_library_class(t) and any(k is Expr for k in _MRO_OF(t)):
        _EXPR_CLASSES[id(t)] = t
    return ok


def _is_atom(x) -> bool:
    """``isinstance(x, Atom)``, answered from a table for a library class."""
    t = type(x)
    if _ATOM_CLASSES.get(id(t)) is t:
        return True
    Atom = _expr_atom()[1]
    ok = isinstance(x, Atom)
    if ok and is_library_class(t) and any(k is Atom for k in _MRO_OF(t)):
        _ATOM_CLASSES[id(t)] = t
    return ok


def is_nominal_class(sub, cls) -> bool:
    """Is ``cls`` (a class, or a tuple of classes) in the MRO of the class
    ``sub``, by IDENTITY? THE nominal class test (K-SAG F26 C, KC r2 S-4):
    never ``isinstance`` / ``issubclass`` (an ABC ``register``, a
    ``__subclasshook__``, a metaclass ``__instancecheck__`` would answer)
    and never ``in`` (a metaclass ``__eq__`` would).

    For a VERIFIED library class ``sub`` the ids of its MRO classes are kept
    as a set of ints (K-SAG PERF O7; merge MERGE-F26-OC kept per-pair
    answers): the MRO classes live as long as ``sub`` (held here), and
    ``cls`` is alive while asked, so ``id(cls)`` is among those ids exactly
    when ``cls`` IS one of them — an identity test, no class's ``__eq__`` /
    ``__hash__`` asked. A caller's class is walked as it is now (nothing
    kept)."""
    hit = _MRO_IDS.get(id(sub))
    if hit is not None and hit[0] is sub:
        ids = hit[1]
    else:
        mro = _mro(sub)
        if _VERIFIED.get(id(sub)) is not sub:
            if type(cls) is tuple:
                return any(k is c for k in mro for c in cls)
            return any(k is cls for k in mro)
        ids = frozenset(id(k) for k in mro)
        if len(_MRO_IDS) >= 8192:
            _MRO_IDS.clear()
        _MRO_IDS[id(sub)] = (sub, ids)  # the class held: its id (and its MRO's) are not reused
    if type(cls) is tuple:
        return any(id(c) in ids for c in cls)
    return id(cls) in ids


#: ``id(library class) -> (class, frozenset of the ids of its MRO classes)`` of
#: :func:`is_nominal_class` (bounded)
_MRO_IDS: dict = {}


def _verified(cls: type) -> bool:
    """Is ``cls`` one of the package's own classes? Only those may grant
    a kernel fact by a class attribute (``acts_as_tangent_vector_field``,
    ``definitionally_nondegenerate``, ``real_linear_edges``) or own
    declarations without an explicit opt-in: a caller's class asserting
    such a property is an ASSUMPTION (J-501 kind 3) and must enter
    through a recorded channel — a registry declaration
    (``NonDegenerate``) or an explicit assumption — never silently.

    The module identity is verified by the IMPORT PATH, not by the
    ``__module__`` string alone: the class must be reachable under its
    ``__qualname__`` from a loaded ``jacopy`` module whose file lies in
    the installed package. A class that merely claims
    ``__module__ = "jacopy…"`` is not one (review K-24); injecting a
    class into a library module's namespace is patching the library
    (outside the threat model, as everywhere in :mod:`jacopy.proof`)."""
    if not isinstance(cls, type):
        return False
    return is_library_definition(cls)


def is_library_definition(obj) -> bool:
    """Is ``obj`` (a class or a function) DEFINED in the installed package
    and reachable at its qualified name? THE one "library definition"
    question of :func:`is_library_class` and of library functions
    (:func:`jacopy.core.order.callable_identity`): its spelled module must be
    a loaded ``jacopy`` module whose FILE lies in the installed package, and
    resolving ``__qualname__`` in it must yield ``obj`` itself. A spelled
    ``__module__`` alone, a module a caller placed in ``sys.modules`` under a
    ``jacopy.`` name, or a ``<locals>`` definition is not one."""
    if _LIBRARY_DEFINITIONS.get(id(obj)) is obj:
        return True  # this very object was verified (by identity: no caller dunder is asked)
    ok = _library_definition(obj)
    if ok:
        _LIBRARY_DEFINITIONS[id(obj)] = obj  # kept alive here, so its id is never reused
    return ok


#: the definitions :func:`is_library_definition` has verified, by ``id`` (positive answers only:
#: the check walks the module path, and a proof asks it for the same library functions very
#: often; MERGE-F25-6, the slow-tier time of the merged tree)
_LIBRARY_DEFINITIONS: dict = {}


def _library_definition(obj) -> bool:
    import os
    import sys

    import jacopy

    mod = getattr(obj, "__module__", "") or ""
    qual = getattr(obj, "__qualname__", "") or ""
    if not isinstance(mod, str) or not (mod == "jacopy" or mod.startswith("jacopy.")):
        return False
    if not isinstance(qual, str) or not qual or "<" in qual:
        return False
    module = sys.modules.get(mod)
    path = getattr(module, "__file__", None)
    root = os.path.dirname(os.path.abspath(jacopy.__file__))
    if not isinstance(path, str) or not os.path.abspath(path).startswith(root + os.sep):
        return False
    found = module
    for part in qual.split("."):
        found = getattr(found, part, None)
        if found is None:
            return False
    return found is obj





# --------------------------------------------------------------------- #
# The single derivation points of trust-relevant facts                  #
# --------------------------------------------------------------------- #
#
# INVARIANT. Every trust-relevant fact (a rule's role, a step's licence
# label, tangency, bundle / structure identity, declared-ness,
# library-ness) is derived ONLY from (a) the library-verified type,
# (b) the owner's declarations, (c) kernel-minted sealed records — never
# from a mutable instance attribute, never from a dunder a caller's class
# can override (``__eq__`` / ``__ne__`` / ``__hash__`` / ``__getattr__``),
# and never by default-accept: an absent or unknown fact is "unknown" /
# a rejection, never "declared" / "definition". An AST guard
# (tests/test_contract_trust_invariant.py) keeps every read routed here.


def rule_role(rule):
    """THE role of a rule: a caller's rule class is always the caller's
    ``"assumption"``; a library rule's role is its CLASS attribute (an
    instance cannot reassign it), and a library wrapper declaring
    ``wraps_rule = "<field>"`` has the role of the rule it wraps."""
    cls = type(rule)
    if not is_library_class(cls):
        return "assumption"
    field = cls.__dict__.get("wraps_rule") or next(
        (k.__dict__["wraps_rule"] for k in cls.__mro__ if "wraps_rule" in k.__dict__), None
    )
    if isinstance(field, str):
        return rule_role(object.__getattribute__(rule, field))
    role = None
    for k in cls.__mro__:
        if "role" in k.__dict__:
            role = k.__dict__["role"]
            break
    return role if isinstance(role, str) else None


#: library classes MADE for a caller to subclass (the documented extension route): a caller's class
#: whose nearest library ancestor is one of these is the caller's own node / bracket / rule, judged
#: through its recorded protocol. Every other library class is CONCRETE: a caller's subclass of it
#: inherits its typing but is not the library's object (K-SAG F25-5 C, F25G4 S-2 / G4-14). Two-way
#: reviewed list: tests/test_ksag_f25_5c.py.
EXTENSION_BASES = frozenset({
    "jacopy.core.expr.Expr",
    "jacopy.core.expr.Atom",
    "jacopy.core.expr.Symbol",
    "jacopy.algebra.derivation.Derivation",
    "jacopy.brackets.base.GradedBracket",
    "jacopy.proof.expansion.Definition",
    "jacopy.proof.declarations.DeclaredRule",
    "jacopy.proof.strategies.Strategy",
})


def library_node(x) -> bool:
    """THE "is this the library's own object" question a library rule asks
    of what it rewrites (K-SAG F25-5 C): ``x``'s class is a library class,
    or a caller's class built on an extension base (:data:`EXTENSION_BASES`,
    the caller's own object). A caller's subclass of a CONCRETE library class
    (``class MyFlat(Flat): pass``, a ``SchoutenBracket`` subclass with its own
    ``expand``) is not: it may override the semantics the library's rule
    rests on, and nothing the caller declared says it does not. Such an object
    keeps the library class's typing; library rules do not fire on it.
    The answer is a property of the class: cached per class (bounded).

    Membership is NOMINAL (K-SAG F26 C, KC r2 S-4): a caller's class on an
    extension base that a concrete library class claims as a virtual
    subclass (``Sum.register(ForeignSum)``: ``isinstance`` answers yes, and a
    library rule reading by ``isinstance`` would take it for a ``Sum``) is
    not the library's object either. The answer for a caller's class is
    re-derived when any ABC registration happened since
    (:func:`abc.get_cache_token`)."""
    return _library_node_class_cached(type(x))


#: ``id(class) -> (class, (answer, ABC cache token or None))`` of :func:`library_node`
_LIBRARY_NODE_CLASS: dict = {}


import abc as _abc  # noqa: E402

_abc_token = _abc.get_cache_token


def _library_node_class(cls) -> bool:
    if is_library_class(cls):
        return True
    for k in _mro(cls)[1:]:
        if is_library_class(k):
            if f"{k.__module__}.{k.__qualname__}" not in EXTENSION_BASES:
                return False
            return not _virtual_library_member(cls)
    return True  # no library ancestor: no library class to stand in for


def _virtual_library_member(cls) -> bool:
    """Does a CONCRETE library node class answer ``issubclass(cls, C)``
    without being in ``cls``'s MRO (an ABC registration of the caller's
    class)? The library node classes are read off the loaded subclass tree
    of ``Expr`` (the library part of it only)."""
    for c in _concrete_library_nodes():
        if is_nominal_class(cls, c):
            continue
        try:
            if issubclass(cls, c):
                return True
        except Exception as exc:  # noqa: BLE001 - an unanswerable check is a refusal (never a membership)
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (the model oracle reads this module: no engine import here)
            return True
    return False


#: ``(len(sys.modules), [concrete library node classes])``: re-read when a module was loaded since
_CONCRETE_NODES: list = [None, ()]


def _concrete_library_nodes() -> tuple:
    import sys

    from jacopy.core.expr import Expr

    if _CONCRETE_NODES[0] == len(sys.modules):
        return _CONCRETE_NODES[1]
    out, stack, seen = [], [Expr], {}
    while stack:
        c = stack.pop()
        if seen.get(id(c)) is c or not is_library_class(c):
            continue  # a caller's class: neither a library node class nor the base of one
        seen[id(c)] = c
        stack.extend(type.__subclasses__(c))
        if f"{c.__module__}.{c.__qualname__}" not in EXTENSION_BASES:
            out.append(c)
    _CONCRETE_NODES[0], _CONCRETE_NODES[1] = len(sys.modules), tuple(out)
    return _CONCRETE_NODES[1]


def library_instance(x, cls) -> bool:
    """THE class test a library rewrite reads an operand by (K-SAG F26 C, KC
    S-2 / M-2; KS-1: one spelling): ``x``'s class has ``cls`` (a class or a
    tuple) in its MRO — nominally (:func:`is_nominal_class`; an ABC
    registration is no membership, KC r2 S-4) — AND ``x`` is the library's
    own node (:func:`library_node`). A caller's subclass (``class
    MySum(Sum)``) is not read as the library class it subclasses — it is an
    opaque operand of the rewrite above it (never flattened, distributed,
    peeled or merged as a ``Sum`` / ``Neg`` / ``Product`` / ``Power`` /
    ``Wedge``)."""
    t = type(x)
    if t is cls:
        return library_node(x)
    return is_nominal_class(t, cls) and library_node(x)


def library_twin(x, *, deep: bool = True):
    """THE library node a caller's COMPOUND of an arithmetic family stands
    over (K-SAG F26 C, KC r3 K-2): for ``x`` of a caller's subclass of
    ``Neg`` / ``Sum`` / ``Product`` / ``Power`` (``MySum(f, −f)``), the
    library class's node over the same edges — ``deep``: each edge's twin in
    turn (``MyNeg(MySum(f, −f))``) — else ``None`` (a library node, an atom,
    another family, an opaque identity, unreadable edges). Asked where the
    library reads what its OWN arithmetic says of the content (a type, a
    zero), never to rewrite ``x``: the twin's value is no claim about the
    caller's node (a zero seen there refuses a recorded "nonzero", it never
    makes ``x`` a zero).

    A VALUE / zero question only. The typing (``kind._kind_of_impl``) builds
    its own twin on purpose (lead decision, MERGE-F26-OC): it must type an
    opaque identity's content too (an undefined child keeps the node
    undefined), which this twin refuses."""
    from jacopy.core.expr import Neg, Power, Product, Sum

    if library_node(x) or opaque_identity(x) is not None:
        return None
    for cls in (Sum, Product, Neg, Power):
        if is_nominal_class(type(x), cls):
            break
    else:
        return None
    kids = _edges_or_none(x)
    if kids is None:
        return None
    if deep:
        kids = tuple(t if t is not None else k for k, t in ((k, library_twin(k)) for k in kids))
    try:
        return cls(*kids)
    except Exception as exc:  # noqa: BLE001 - edges the library class does not take: no twin
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise  # the caller's interrupt passes (the model oracle reads this module: no engine import here)
        return None


#: the library node classes whose EDGES a library rewrite reads in turn when it rewrites the node
#: above them: the canonical form's arithmetic (like terms split ``2·(−x)`` into a coefficient and
#: a core, ``(x^a)^b`` and ``x^a·x^b`` read the base and the exponent), the product sort's sign and
#: factor peeling (``Product(a, Neg(Product(b, c)))``), the wedge normal form's flattening of nested
#: wedges. Any other library node is an OPAQUE operand
#: of the rewrite above it (its class and edges are not read there; its typing is): ``MyFlat(g)(X)
#: + a`` is ordered as a sum, the caller's ``MyFlat`` itself untouched.
REWRITE_READS = frozenset({
    "jacopy.core.expr.Neg",
    "jacopy.core.expr.Sum",
    "jacopy.core.expr.Product",
    "jacopy.core.expr.Power",
    "jacopy.core.wedge.Wedge",
})


def library_rewrite_allowed(node, edges_of=None, *, deep: bool = False, pipeline: bool = False,
                            declared_head: bool = False) -> bool:
    """THE gate of a library rewrite AT ``node`` (K-SAG F26 C; THE predicate
    :func:`library_node`, asked of everything the rewrite reads): a library
    rewrite (an engine rule, a normalizer of :mod:`jacopy.algorithms`) runs at
    ``node`` only when ``node`` is the library's own object and so is every node
    the rewrite reads there — each edge of ``node`` and, through an edge that is
    a library node of a class in :data:`REWRITE_READS`, that edge's edges in
    turn. ``deep=True`` reads every edge all the way down, a caller's atom
    included (the engine's question of a rule site: a rule may rewrite anything
    below it, and its matching reads what it likes). ``pipeline=True`` reads
    every edge all the way down too, a caller's atom outside a head position an
    opaque operand, in a head position too (a whole normalizer pipeline run on
    a subtree, :func:`jacopy.algorithms.simplify.simplify`: each of its passes
    that reads a head's semantics asks its own gate).

    A caller's subclass of a concrete library class is never rewritten, nor
    read as the library class it subclasses; its library edges may be rewritten
    by a pass that walks through it (the caller's node is rebuilt with them, in
    its own class), and the node it sits in may treat it as an opaque operand
    when that node's class is not in :data:`REWRITE_READS`. ``edges_of``: the
    edges the rewrite will read when they are not yet ``node``'s own (a
    bottom-up pass asks before it rebuilds). A node whose edges cannot be read
    (a caller's accessor raises) is not seen through: nothing is rewritten over
    it.

    A caller's ATOM in an operand position (``w(V, V)`` with ``class MyVF(VectorField)``,
    ``0·P + w``) is an opaque operand too: an atom has no structure a rewrite
    reads, only its identity and its inherited typing. Not so in a HEAD
    position (:data:`HEAD_EDGES`: the operator of an ``Act``, the head of a
    ``MultiEval`` — the rewrite reads its semantics: ``ma(X) = ⟨ma, X⟩``,
    ``MyFlat(g)(X) = g♭(X)``). A caller's numeral is an opaque operand too:
    no rewrite reads its value (:func:`jacopy.core.expr.library_numeral`).
    ``declared_head=True``: the rewrite reads the head's RECORDED declarations
    only (a registry symmetry, never the class's semantics: the slot order of
    ``T(X, X)`` with ``T`` declared ``Antisymmetric``), so a caller's atom
    there is an opaque operand too.

    A tree holding a node whose class defines its own identity
    (:func:`honest_identity`: ``__eq__`` / ``__ne__`` / ``__hash__``, or an
    attribute hook) is not rewritten at all: every rewrite compares and
    collects its operands by ``==`` / ``hash``, which would run the caller's
    code (K-SAG F26 C, KC S-1). A node of OPAQUE identity is honest: ``==``
    and ``hash`` read its object identity (KC r3 M-1).

    A PURE library tree (K-SAG PERF O6; :func:`_known_pure`, read off the
    honesty walk just asked: every node of a library class, honest, edges
    readable) is clear in every mode, edge by edge — answered without the
    edge walk. Never for a tree holding a caller's node (its classes are
    re-asked edge by edge, as before)."""
    if not library_node(node) or not _honest_read(node):
        return False
    if edges_of is None:
        if _known_pure(node):
            return True
        edges_of = _edges_or_none(node)
        if edges_of is None:
            return False
    elif all(_known_pure(e) or not _is_expr(e) for e in edges_of):
        return True
    return _edges_clear(node, edges_of, "deep" if deep else "pipeline" if pipeline else "shallow",
                        head=None if declared_head else _head_edge(type(node)))


def _edges_clear(node, edges_of, mode: str, head="node") -> bool:
    if mode == "pipeline":
        # a whole pipeline: each pass that reads a head's semantics asks its own (shallow) gate, so
        # a caller's ATOM there is an operand too; a caller's compound head is simplified around
        head = _head_edge(type(node))
    elif head == "node":
        head = _head_edge(type(node))
    for i, e in enumerate(edges_of):
        if not _is_expr(e):
            continue
        if not library_node(e):
            at_head = i == head and not (mode == "pipeline" and _is_atom(e))
            if mode == "deep" or at_head or not _opaque_caller_operand(e, mode):
                return False
            continue
        if not _read_clear(e, mode):
            return False
    return True


#: library node class -> the index of its HEAD edge (the edge whose semantics a rewrite of the node
#: reads, not only its typing): a caller's atom there is not an opaque operand
HEAD_EDGES = {
    "jacopy.algebra.derivation.Act": 0,
    "jacopy.core.multi_eval.MultiEval": 0,
}
_HEAD_CLASS: dict = {}


def _head_edge(cls):
    hit = _class_get(_HEAD_CLASS, cls)
    if hit is _ABSENT:
        hit = HEAD_EDGES.get(f"{cls.__module__}.{cls.__qualname__}") if is_library_class(cls) else None
        _class_put(_HEAD_CLASS, cls, hit)
    return hit


def _opaque_caller_operand(x, mode: str) -> bool:
    """Is the caller's node ``x`` (not the library's: :func:`library_node`),
    outside a head position, an OPAQUE operand of the rewrite above it (K-SAG
    F26 C, KC S-2 / M-2)? Its class, not its number of children, decides:

    * a caller's numeral (``class MyInt(Integer)``) is one like any caller
      atom: no rewrite reads its value (THE numeral question
      :func:`jacopy.core.expr.library_numeral` answers no; KC r3 M-2), its
      structure is its identity (``MyInt(2) − MyInt(2) = 0``);
    * a caller's ATOM (``class MyForm(Form)``) is, in every mode but
      ``deep``: no structure, its identity and inherited typing only;
    * a caller's COMPOUND (``MyPairing(a, X)``, ``MySum(f, X)``, ``MySum()``)
      is in ``shallow`` and ``pipeline`` mode: every normalizer reads its
      operands by :func:`library_instance` only (a two-way ratchet,
      tests/test_contract_judgment_identity.py), so it is one term / factor,
      its inherited type read, its class never; a pass that walks through it
      rebuilds it in its own class with its rewritten library edges. Never in
      ``deep`` mode: an engine rule's matching may read its operand's class
      (``X(⟨a, Y⟩)`` at the ``Act`` site)."""
    return mode != "deep"


#: ``(id(node), mode) -> (node, answer)`` of :func:`_read_clear` (the node is kept alive so its id
#: is not reused; an answer depends only on the immutable node). Bounded: cleared when it grows
#: large.
_READ_MEMO: dict = {}
_READ_MEMO_MAX = 20_000
#: ``id(class) -> (class, is it a library class named in`` :data:`REWRITE_READS` ``)``
_READS_CLASS: dict = {}
#: ``[the module jacopy.core.fields]`` once bound
_FIELDS: list = [None]


def _edges_or_none(node):
    if not _is_expr(node):
        return ()
    fields = _FIELDS[0]
    if fields is None:  # the module bound once (fields imports this module lazily; K-SAG PERF O4)
        from jacopy.core import fields

        _FIELDS[0] = fields
    try:
        return fields.edges(node)  # read off the module at each call, as the per-call import did
    except Exception as exc:  # noqa: BLE001 - a caller node whose accessor fails: its edges are not seen
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if is_library_class(type(node)) or caller_interrupt(exc):
            raise  # a library node's accessor that fails is a bug, never hidden; the caller's interrupt passes
        return None


def _honest_read(x) -> bool:
    """:func:`honest_identity`. A COMPOUND node's walk is memoized in
    :data:`_READ_MEMO` (the gate's own bounded memo) as its STRUCTURAL part
    (every edge readable) and the caller's nodes of its tree; every read
    re-asks those caller nodes' honesty against their classes as they are
    NOW (:func:`_honest_node`), so a method assigned onto a caller's class
    after the first read is seen (K-SAG F26 C, KC r2 S-5 / K1 r2 S-1). A
    library class's methods are the library's code (assigning onto a library
    class is patching the library). An atom (its slots walked) is asked
    afresh, never kept. Iterative (a tree of any depth)."""
    t = type(x)
    if _HONEST_PLAIN_LEAF.get(id(t)) is t:
        return True  # a library atom class without slots: honest, no edges (identity_key's fast path)
    if _marked_pure(x, t):
        return True  # a pure library tree: no caller node to re-ask (K-SAG PERF-2)
    hit = _READ_MEMO.get((id(x), "honest"))
    if hit is not None and hit[0] is x:
        # the compound's memoized walk (the same answer _honest_walk reads first), without the walk's set-up;
        # its caller nodes re-asked as their classes are now
        ok, callers = hit[1]
        # no generator for a tree without caller nodes (K-SAG PERF O5); callers re-asked as before
        return ok and (not callers or all(_honest_node(c) for c in callers))
    if _is_atom(x):  # the common case: a leaf without slots, no walk
        if not _honest_node(x):
            return False
        kids = _edges_or_none(x)
        if kids is None:
            return False
        if not kids:
            if is_library_class(t) and not getattr(t, "rewritable_slots", ()):
                _HONEST_PLAIN_LEAF[id(t)] = t  # identity_key's own condition (one fast path for both)
            return True
    Expr, Atom = _expr_atom()
    ok, callers = _honest_walk(x, Atom, Expr)
    return ok and (not callers or all(_honest_node(c) for c in callers))


def _honest_walk(x, Atom, Expr):
    """``(every node honest when walked and its edges readable, the
    caller-class nodes of the tree)`` of ``x``, memoized per compound node.
    ``Atom`` / ``Expr``: the core classes (their membership asked through
    :func:`_is_atom` / :func:`_is_expr`, K-SAG PERF O3)."""

    def store(n, answer):
        results[id(n)] = answer
        if not _is_atom(n):
            if _keeps_pure(n, answer):
                _mark_pure(n)  # the node's own slot, not the bounded memo (K-SAG PERF-2)
                return
            from jacopy.core.opaque_operand import abstraction_open  # noqa: WPS433 - K-SAG lane E

            if abstraction_open():
                return  # a tree holding the engine's placeholder is never kept
            if len(_READ_MEMO) >= _READ_MEMO_MAX:
                _READ_MEMO.clear()
            _READ_MEMO[(id(n), "honest")] = (n, answer)

    results: dict = {}  # id -> (ok, callers), for the nodes of this walk (held alive by ``pending``)
    pending: dict = {}
    stack = [(x, False)]
    while stack:
        n, expanded = stack.pop()
        if expanded:
            ok, callers, seen = True, [], {}
            if not is_library_class(type(n)):
                callers.append(n)
                seen[id(n)] = n
            for k in pending.pop(id(n)):
                k_ok, k_callers = results[id(k)]
                ok = ok and k_ok
                for c in k_callers:
                    if seen.get(id(c)) is not c:
                        seen[id(c)] = c
                        callers.append(c)
            store(n, (ok, tuple(callers)))
            continue
        if id(n) in results:
            continue
        if not _is_atom(n):
            if _marked_pure(n, type(n)):
                results[id(n)] = _PURE_ANSWER
                continue
            hit = _READ_MEMO.get((id(n), "honest"))
            if hit is not None and hit[0] is n:
                results[id(n)] = hit[1]
                continue
        if not _honest_node(n):
            store(n, (False, ()))
            continue
        kids = _edges_or_none(n)
        if kids is None:
            store(n, (False, ()))
            continue
        kids = [k for k in kids if _is_expr(k)]
        pending[id(n)] = kids
        stack.append((n, True))
        stack.extend((k, False) for k in kids)
    return results[id(x)]


def _honest_node(n) -> bool:
    """Does the node ``n`` compare, hash and state its identity by the
    library's code? Its class (:func:`_honest_class`, asked as the class is
    now). A node of OPAQUE identity (:func:`opaque_identity`: a caller's
    class, or an instance field, answers an identity read) is honest too:
    the library's ``==`` / ``hash`` / structural key read its object
    identity alone, never its code, so the SAME object cancels (``x − x =
    0``) while two such objects are never identified (K-SAG F26 C, KC r3
    M-1). Its edges are never read (:func:`jacopy.core.fields.edges`): an
    opaque operand of every rewrite above it."""
    return _honest_class(type(n))


def _read_through(cls) -> bool:
    hit = _class_get(_READS_CLASS, cls)
    if hit is _ABSENT:
        hit = is_library_class(cls) and f"{cls.__module__}.{cls.__qualname__}" in REWRITE_READS
        _class_put(_READS_CLASS, cls, hit)
    return hit


def _read_clear(x, mode: str) -> bool:
    """Is the library edge ``x``, as a rewrite above it reads it, free of a
    caller's subclass of a concrete library class (``"shallow"``: through
    :data:`REWRITE_READS`; ``"pipeline"`` / ``"deep"``: every edge)? Memoized
    per node object."""
    hit = _READ_MEMO.get((id(x), mode))
    if hit is not None and hit[0] is x:
        return hit[1]
    if mode == "shallow" and not _read_through(type(x)):
        answer = True  # an opaque operand of the rewrite above it
    else:
        kids = _edges_or_none(x)
        answer = kids is not None and _edges_clear(x, kids, mode)
    from jacopy.core.opaque_operand import abstraction_open  # noqa: WPS433 - K-SAG lane E

    if abstraction_open():
        return answer  # a tree holding the engine's placeholder is never kept
    if len(_READ_MEMO) >= _READ_MEMO_MAX:
        _READ_MEMO.clear()
    _READ_MEMO[(id(x), mode)] = (x, answer)
    return answer


def is_tangent_bundle(b) -> bool:
    """THE tangent-bundle test: the library ``TangentBundle`` class
    exactly (never a caller's ``is_tangent`` attribute or subclass)."""
    from jacopy.central.objects.bundle import TangentBundle

    return type(b) is TangentBundle


def bundle_identity(b):
    """THE identity of a bundle: the LIBRARY ``Bundle._key`` (type,
    name, dimension) — called as the library function, so a caller's
    subclass overriding ``_key`` / ``__eq__`` cannot change it. A value
    that is not a ``Bundle`` is identified by object identity only."""
    from jacopy.central.objects.bundle import Bundle

    if isinstance(b, Bundle):
        return ("bundle",) + Bundle._key(b)
    return ("object", id(b))


def same_bundle(a, b) -> bool:
    """Bundle identity by :func:`bundle_identity` (never ``==``)."""
    if a is b:
        return True
    return bundle_identity(a) == bundle_identity(b)


def same_structure(a, b) -> bool:
    """Structure (owner) identity: the same object; or two instances of
    the same LIBRARY structure class equal under that library class's
    own ``__eq__`` (a caller's class is identified by object identity
    only — its ``__eq__`` grants nothing)."""
    if a is b:
        return True
    if a is None or b is None or type(a) is not type(b) or not is_library_class(type(a)):
        return False
    owner = _owner_class(type(a), "__eq__")
    if owner is object or not is_library_class(owner):
        return False
    return _class_dict(owner)["__eq__"](a, b) is True


def _owner_class(cls, name):
    """The first class of ``cls``'s MRO whose body defines ``name``
    (``object`` when none does), read through ``type``'s own descriptors."""
    for k in _mro(cls):
        if name in _class_dict(k):
            return k
    return object


def same_value(a, b) -> bool:
    """THE identity of two Expr values a judgment asks (K-SAG F26 C, KC S-1):
    their STRUCTURAL KEY (the library's encoding of type + identity payload)
    — never a caller-overridden ``__eq__`` / ``__ne__`` / ``__hash__``. When
    every node of both trees compares by the library's own methods
    (:func:`honest_identity`), the library's ``==`` is that key's equality
    (:mod:`jacopy.core.order`, "consistent with equality") and is asked
    instead, as the cheaper spelling. Non-Expr values: object identity.

    Two values of different classes are never the same (asked first, before
    any honesty walk; K-SAG PERF O1): on the honest path ``Expr.__eq__``
    compares the classes first; on the structural path the key's root
    carries the class's family (:func:`jacopy.core.order._family`: the
    library class's qualified name, a caller's class its own serial), and a
    numeral key ``(_NUMERAL, value)`` belongs to an exact ``Integer`` /
    ``Rational`` atom only, which is always honest (the ``==`` path)."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if _is_expr(a) and _is_expr(b):
        if honest_identity(a) and honest_identity(b):
            return a == b
        from jacopy.core.order import structural_key

        return structural_key(a) == structural_key(b)
    return False


def identity_key(x):
    """THE key under which a judgment's cache or a registry files ``x``
    (K-SAG F26 C, KC S-1): ``x`` itself when its tree compares and hashes by
    the library's own methods (:func:`honest_identity`), else the tagged
    structural key — library data, so a caller's ``__eq__`` / ``__hash__``
    never decides which entry an expression reads. The two forms never
    compare equal (an Expr is never equal to a tuple). A non-Expr is its own
    key."""
    t = type(x)
    if _HONEST_PLAIN_LEAF.get(id(t)) is t:
        return x  # the common case: a library atom class without slots (no walk)
    if _marked_pure(x, t):
        return x  # a pure library tree already walked: its own slot (K-SAG PERF O8, PERF-2)
    if not _is_expr(x):
        return x
    if honest_identity(x):
        if _is_atom(x) and is_library_class(t) and not getattr(t, "rewritable_slots", ()):
            _HONEST_PLAIN_LEAF[id(t)] = t
        return x
    from jacopy.core.order import structural_key

    return ("caller-identity", structural_key(x))


#: ``id(class) -> class``: library atom classes with no slot protocol at class level, once found honest
_HONEST_PLAIN_LEAF: dict = {}


def pure_library_tree(x) -> bool:
    """Is EVERY node of ``x``'s tree (its edges, all the way down) a node of a
    LIBRARY class, of honest identity, with readable edges? Read off the
    honesty walk (:func:`honest_identity`): a compound whose walk found no
    caller-class node at all carries the mark in its own ``_meta`` slot
    (:func:`_mark_pure`, K-SAG PERF-2); a library atom class without slots. Only
    such a tree may be kept by a performance cache keyed by the node (K-SAG
    PERF, invariant D1): its ``==`` / ``hash`` and every answer the library
    derives from it are the library's code alone. A tree holding a caller's
    node is never pure, whatever its classes say now (their honesty is
    re-asked at every read, never kept). ``False`` when not known (an atom
    with slots, a memo cleared meanwhile): no shortcut, the slow path."""
    return _known_pure(x) or (honest_identity(x) and _known_pure(x))


def _known_pure(x) -> bool:
    """:func:`pure_library_tree` as already KNOWN (no walk is run): a
    library atom class without slots, or a compound whose memoized honesty
    walk found every node honest, readable and of a library class."""
    t = type(x)
    if _HONEST_PLAIN_LEAF.get(id(t)) is t:
        return True
    return _marked_pure(x, t)  # the memo holds no pure tree: its walk marks the node itself (PERF-2)


#: the walk's answer for a pure tree: honest, no caller-class node
_PURE_ANSWER = (True, ())


def _keeps_pure(n, answer) -> bool:
    """May the honesty walk's ``answer`` for the compound ``n`` be kept in
    ``n``'s own ``_meta`` slot (K-SAG PERF-2)? Only for a PURE library tree:
    every node honest with readable edges, and no node of a caller's class —
    ``n``'s included (a caller-class node is always among the walk's
    callers). A tree holding a caller's node is never kept as honest there
    (invariant D1): its walk goes to the bounded memo, whose caller nodes
    are re-asked at every read."""
    return answer[0] and not answer[1]


def _mark_pure(n) -> None:
    """THE write of the pure-tree fact into ``n``'s ``_meta`` slot (a
    :class:`~jacopy.core.expr.NodeMeta`; a node already marked keeps its
    own, with the hash it may carry). ``n`` is of a library class
    (:func:`_keeps_pure`); the node is immutable, so the fact never goes
    stale, and it dies with the node."""
    t = type(n)
    if not _marked_pure(n, t):
        object.__setattr__(n, "_meta", _NODE_META[0]())
        if _MARKED_CLASSES.get(id(t)) is not t:
            _MARKED_CLASSES[id(t)] = t  # a library class (held: library classes live as long)


#: ``id(class) -> class``: the library classes a node of which was marked pure (``Expr.__hash__``
#: reads the slot only on these: an atom's hash never pays a slot miss)
_MARKED_CLASSES: dict = {}

#: the exact builtin types whose hash is their value's (a key leaf the hash cache keeps)
_PLAIN_HASH_TYPES = frozenset(id(t) for t in (str, int, bool, float, type(None), bytes))


def hash_keepable(node, key) -> bool:
    """May the library hash of the MARKED node ``node`` (a pure library
    tree), computed from ``key`` (its ``_key()``), be kept in its mark
    (K-SAG PERF-2)? Only when EVERY value the key reads, all the way down,
    is library-plain (:func:`_plain_value`); then the hash is the library's
    code over immutable library values alone, and it can never go stale.

    The rule is one and recursive; no value is trusted for its class alone.
    A value of a library class is plain only when everything the library
    reads of it is plain in turn: an atom's fields; a calculus' identity
    fields (what the operators' keys read of it); a structure's identity
    fields where a callable's identity reads them; any other library value
    object's whole stored state. A caller's node or object anywhere on that
    path — a caller's multivector behind a library Poisson structure behind a
    library calculus behind ``d̃`` (K1 PERF2 finding 1), a caller-made
    calculus (KC r3 K-5), a caller's bracket object in a ``BracketApply`` —
    makes the key not plain: it is hashed afresh at every call, as before,
    and a caller's code is re-asked (invariant D1). The pure-tree mark reads
    EDGES only, so it never vouches for a payload: this scan does."""
    return _plain_value(key)


class _IdentityOf:
    """A value whose IDENTITY (not its whole state) is what the key reads:
    the object a method is bound to (:func:`jacopy.core.order.callable_identity`
    reads it through ``_object_identity``)."""

    __slots__ = ("obj",)

    def __init__(self, obj) -> None:
        self.obj = obj


def _plain_value(root) -> bool:
    """:func:`hash_keepable`'s test of one value (iterative; a value met
    twice — shared, or on a cycle — is scanned once: a tuple or frozenset
    too, so a key sharing its sub-tuples is scanned in time linear in its
    distinct values, never once per path)."""
    stack = [root]
    seen = {}  # id -> the composite value scanned (held here: an id is never reused during the scan)
    while stack:
        v = stack.pop()
        t = type(v)
        if id(t) in _PLAIN_HASH_TYPES:
            continue
        if seen.get(id(v)) is v:
            continue
        seen[id(v)] = v
        if t is tuple or t is frozenset:
            stack.extend(v)
            continue
        if t is _IdentityOf:
            if not _identity_reads(v.obj, stack):
                return False
            continue
        if _HONEST_LIBRARY.get(id(t)) is t and _is_expr(v):
            if not _is_atom(v):
                meta = getattr(v, "_meta", None)
                if type(meta) is _NODE_META[0]:
                    if type(meta.hash) is int:
                        continue  # a marked compound whose own key passed this test
                    if meta.hash is not None:
                        return False  # a marked compound whose key did not: hashed afresh
            # a node of an honest library class: its key reads its fields (edges and payload)
            stack.extend(_stored_values(v))
            continue
        if not _library_value(v, t, stack):
            return False
    return True


def _stored_values(a) -> list:
    """Every stored value of the library object ``a`` (its slots along the
    MRO and its instance dictionary, :func:`jacopy.core.fields.field_values`;
    the pure-tree mark is no field)."""
    fields = _FIELDS[0]
    if fields is None:
        from jacopy.core import fields

        _FIELDS[0] = fields
    return [v for _name, v in fields.field_values(a)]


def _identity_reads(obj, stack) -> bool:
    """``obj``'s identity as :func:`jacopy.core.order.callable_identity`
    reads it: a LIBRARY class stating ``identity_fields`` is read through
    them (pushed onto ``stack``: each is scanned in turn); anything else is
    identified by a process-local serial, the identity of an object the
    library does not know — not plain."""
    t = type(obj)
    own = getattr(t, "identity_fields", None)
    if isinstance(obj, type) or not is_library_class(t) or not callable(own):
        return False
    stack.extend(own(obj))
    return True


def _library_value(v, t, stack) -> bool:
    """Is the non-expression value ``v`` (of class ``t``) plain, given that
    what it reads is pushed onto ``stack`` to be scanned in turn?

    * an exact library ``Degree`` (immutable integer terms);
    * a LIBRARY function (:func:`jacopy.core.order.callable_identity` keys
      it by module and qualified name); a method: its function, and the
      identity of the object it is bound to (:class:`_IdentityOf`);
    * a bundle of a library class whose name is an exact ``str`` and whose
      dimension an exact ``int`` or ``None`` (``Bundle._key``);
    * a calculus of a LIBRARY calculus class: its identity fields (the
      snapshot its constructor took — name, bundle, anchor, bracket, grading
      hooks, structure), all of which the operators' keys read of it besides
      the claim source kinds it decides once and keeps (``source_kind_of``)
      and its fixed flags;
    * a callable object of a library class stating ``identity_fields`` (a
      library hook): those fields (``callable_identity``);
    * any other value of a library class: its whole stored state.

    A value of a library class built on a builtin container
    (:func:`_native_contents`) holds what its key reads in that container's
    native storage, which no stored-state read sees: on an immutable one
    (``tuple``, ``frozenset``: a ``NamedTuple`` such as the registry's
    ``Declaration``) its items are scanned too, besides its stored state;
    on any other (a mutable ``list`` / ``dict`` / ``set`` / ``deque`` ...)
    it is not plain.

    Anything else — a caller's class (a subclass of a library class
    included: it may answer with code of its own, KC r3 K-5), a caller's
    function or callable, a mutable container — is not plain."""
    import types

    from jacopy.central.calculus.bracket_calculus import BracketCalculus  # noqa: WPS433 - above core
    from jacopy.central.objects.bundle import Bundle  # noqa: WPS433 - the bundle sits above core
    from jacopy.core.order import _library_function  # noqa: WPS433
    from jacopy.core.symbolic_degree import Degree  # noqa: WPS433

    if t is Degree:
        return True
    if t is types.FunctionType:
        return _library_function(v)
    if t is types.MethodType:
        stack.append(v.__func__)
        stack.append(_IdentityOf(v.__self__))
        return True
    if not is_library_class(t) or _is_expr(v):
        return False  # a caller's class; a node of a class not verified honest (:data:`_HONEST_LIBRARY`)
    native = _native_contents(t)
    if native is None:
        return False  # native storage the scan cannot read as immutable
    if native:
        stack.extend(v)  # the items of a library tuple / frozenset (its stored state below, as for any value)
    if is_nominal_class(t, Bundle):
        name, dim = Bundle.name.fget(v), Bundle.dim.fget(v)
        return type(name) is str and (dim is None or type(dim) is int)
    if is_nominal_class(t, BracketCalculus):
        stack.extend(BracketCalculus.identity_fields(v))
        return True
    if callable(v) and callable(getattr(t, "identity_fields", None)):
        return _identity_reads(v, stack)
    stack.extend(_stored_values(v))
    return True


#: the builtin immutable containers whose items a library subclass's value is scanned for
_IMMUTABLE_CONTAINERS = (tuple, frozenset)

#: the builtin immutable scalars: a library subclass's native content is its hashed value itself
_IMMUTABLE_SCALARS = (str, bytes, int, float, complex)

def _stateless_mixins():
    """the standard-library Python mixins a library class is built on that keep no state of their own
    (``abc.ABC``, ``enum.Enum``, ``typing.Generic``, ``typing.Protocol``)"""
    import enum
    import typing

    return (_abc.ABC, enum.Enum, typing.Generic, typing.Protocol)


#: ``[bases]``: the ONLY non-library bases a library class may have and still be read as plain —
#: ``object``, the immutable containers, the immutable scalars and :func:`_stateless_mixins` (filled at
#: first use). Any other base is refused, however it is built: on CPython 3.12+ an extension type
#: (``functools.partial``, ``collections.deque``, ``array.array``, ``decimal.Decimal``) is a HEAP type
#: like a ``class`` statement's, and its module name says nothing of its storage either
_PLAIN_BASES: list = []

#: ``id(class) -> (class, answer)`` of :func:`_native_contents` (library classes only: they live as long)
_NATIVE_CONTENTS: dict = {}


def plain_bases() -> tuple:
    """:data:`_PLAIN_BASES`, filled at first use"""
    if not _PLAIN_BASES:
        _PLAIN_BASES.extend((object, *_IMMUTABLE_CONTAINERS, *_IMMUTABLE_SCALARS, *_stateless_mixins()))
    return tuple(_PLAIN_BASES)


def _native_contents(t):
    """What the LIBRARY class ``t`` adds to a value's stored state by a
    non-library base (K-SAG PERF-2 K1 tour 2; short K1 K-1): ``True`` when a
    base is an immutable builtin container (``tuple``, ``frozenset``; its
    items are what a key reads of the value); ``None`` when a base is
    anything outside :func:`plain_bases` — a mutable container, an
    exception, ``type``, ``functools.partial`` or any base a later library
    class is built on: its native storage is not read, so the value is not
    plain; ``False`` otherwise (a builtin immutable scalar, a stateless
    mixin such as ``Generic`` / ``ABC`` / ``Enum``, or no such base but
    ``object``: the stored state is the whole value). The test is a closed
    allow list, never the base's module name nor its type flags. Library
    bases are read through their stored state."""
    hit = _NATIVE_CONTENTS.get(id(t))
    if hit is not None and hit[0] is t:
        return hit[1]
    answer = False
    allowed = plain_bases()
    for base in t.__mro__:
        if base is object or is_library_class(base):
            continue
        if any(base is c for c in _IMMUTABLE_CONTAINERS):
            answer = True
        elif not any(base is p for p in allowed):
            answer = None
            break
    _NATIVE_CONTENTS[id(t)] = (t, answer)
    return answer


def _marked_pure(x, t) -> bool:
    """Does ``x`` (of class ``t``) carry the pure-tree mark? Read only on a
    node of a library class known honest (a caller's class never answers:
    its own ``_meta``, if any, is its data); the library class's attribute
    is Expr's slot."""
    return _HONEST_LIBRARY.get(id(t)) is t and type(getattr(x, "_meta", None)) is _NODE_META[0]


#: ``[NodeMeta]`` of :mod:`jacopy.core.expr` (bound by that module when it imports this one: a node
#: exists only once it is loaded)
_NODE_META: list = [None]


#: the identity methods a library ``==`` / ``hash`` dispatches to: a caller's class (on any base)
#: that defines one compares by its own code
_IDENTITY_METHODS = ("__eq__", "__ne__", "__hash__")

#: THE node attributes the library's identity path reads by dynamic dispatch — ``Expr.__eq__`` /
#: ``Expr.__hash__``, the structural key (``order._Encoder._expr`` / ``degree``, ``order._lazy_order``)
#: and the edge reader (``fields.children_of`` / ``slots_of``). One set, derived from the code: the
#: ratchet tests/test_contract_caller_identity_reads.py re-reads those functions and requires the
#: attributes they read on the node to be exactly these (K-SAG F26 C, KC r2 S-1). On an EXTENSION
#: base they are the caller's own identity protocol (``_key`` states its payload); a caller's
#: subclass of a CONCRETE library class that provides one of its own (``class KeyForm(Form): def
#: _key(self): return ("same",)``) does not state the library node's identity: such a node has an
#: OPAQUE identity (:func:`opaque_identity`, its object identity), never a value read off its code.
IDENTITY_READS = frozenset({
    "_key",
    "children",
    "rewritable_slots",
    "is_atom",
    "degree",
    "dummy",
    "range_",
    "body",
})

#: THE CLASS-SPECIFIC identity reads: a name a library class's own ``_key`` reads on the node through
#: code the class resolves (a method it calls, a property it reads; transitively), beyond
#: :data:`IDENTITY_READS`, mapped to the library classes (qualified names) whose ``_key`` reads it.
#: Read on a node of such a class (or a subclass) only (:func:`_read_on`): a caller's field
#: ``self._alternation_kind = "graded"`` on a subclass of ``ExteriorDerivative`` shadows the method
#: its ``_key`` calls, so the node's identity is OPAQUE (K-SAG F26 C, KC r4 M-2). Derived from the
#: code: the ratchet tests/test_contract_caller_subclass_round4.py walks every library ``_key``
#: and requires exactly these (two-way). A slot member read there is no entry: an instance field
#: never shadows it.
KEY_READS = {
    "_alternation_kind": ("jacopy.central.calculus.bracket_calculus.ExteriorDerivative",),
    "calculus_identity": ("jacopy.central.calculus.bracket_calculus.ExteriorDerivative",
                          "jacopy.central.calculus.bracket_calculus.LieDerivative"),
}


def _identity_read_names():
    """Every name the identity path may read on some node: :data:`IDENTITY_READS` and the keys of
    :data:`KEY_READS` (read as they are now)."""
    return IDENTITY_READS.union(KEY_READS)


#: ``id(class) -> class``: library classes whose identity methods are the library's (the library's
#: own code is not re-read; assigning onto a library class is patching the library)
_HONEST_LIBRARY: dict = {}


def _honest_class(cls) -> bool:
    """Does ``cls``, AS IT IS NOW (its MRO bodies read through ``type``'s
    own descriptors; nothing cached for a caller's class, so a method
    assigned onto it later is seen), compare, hash and state identity by
    library code? No ``__eq__`` / ``__ne__`` / ``__hash__`` of a caller's
    class on the way; for a caller's subclass of a concrete library class,
    no attribute hook (``__getattr__`` / ``__getattribute__``: it answers
    every read, not only the identity's) of a caller's class either. A
    caller's class that answers an :data:`IDENTITY_READS` read with code of
    its own is honest: its nodes have an OPAQUE identity
    (:func:`opaque_identity`), which the library's ``==`` / ``hash`` read
    (K-SAG F26 C, KC r3 M-1)."""
    if _HONEST_LIBRARY.get(id(cls)) is cls:
        return True
    if is_library_class(cls):
        if _class_profile(cls)[0]:
            _HONEST_LIBRARY[id(cls)] = cls
            return True
        return False
    dunders_ok, _overrides, hook = _class_profile(cls)
    return dunders_ok and (_library_node_class_cached(cls) or not hook)


#: the attribute hooks that answer EVERY read, an identity read included (``__getattr__`` answers a
#: read no class body defines — ``rewritable_slots`` of a node without slots)
_ATTRIBUTE_HOOKS = ("__getattr__", "__getattribute__")

#: the :data:`IDENTITY_READS` the identity path reads on a BINDER node only (``binding.canonical_body``
#: and the binder branch of ``order._Encoder._expr``, after ``is_binder``): on any other node they are
#: no identity read, and a caller's field or attribute of that name is just its own data (KC r3 M-1:
#: ``class Lagr(Form)`` with ``self.body = …`` is an honest node). Derived from the code: the ratchet
#: tests/test_contract_caller_identity_reads.py requires these to be exactly the reads made only there.
BINDER_READS = frozenset({"dummy", "range_", "body"})


def _read_on(cls, name) -> bool:
    """Does the identity path read ``name`` on a node of class ``cls``? A :data:`BINDER_READS` name
    on a binder only; a :data:`KEY_READS` name on a node of a library class whose ``_key`` reads it."""
    owners = KEY_READS.get(name)
    if owners is not None and name not in IDENTITY_READS:
        return any(is_library_class(k) and f"{k.__module__}.{k.__qualname__}" in owners for k in _mro(cls))
    if name not in BINDER_READS:
        return True
    from jacopy.core.indexed_sum import IndexedSum

    return is_nominal_class(cls, IndexedSum)


def _data_descriptor(cls, name) -> bool:
    """Does ``cls`` resolve ``name`` (through ``type``'s own descriptors) to a DATA descriptor (a
    ``property``, a slot member)? Then an instance-dictionary entry of that name is never read."""
    owner = _owner_class(cls, name)
    if owner is object:
        return False
    kind = type(_class_dict(owner)[name])
    return any("__set__" in _class_dict(k) or "__delete__" in _class_dict(k) for k in _mro(kind))


def _instance_shadows(node, cls) -> bool:
    """Does an entry of ``node``'s own instance dictionary answer an identity read on it — a name the
    identity path reads on ``cls`` (:func:`_read_on`) that ``cls`` does not protect with a data
    descriptor (``n.__dict__["_key"]`` shadows the method; ``n.__dict__["degree"]`` is never read,
    ``Form.degree`` is a property; ``self.body`` on a ``Form`` is no identity read at all)?"""
    try:
        d = object.__getattribute__(node, "__dict__")
    except AttributeError:
        return False
    if not d or (IDENTITY_READS.isdisjoint(d) and KEY_READS.keys().isdisjoint(d)):
        return False
    return any(_read_on(cls, n) and not _data_descriptor(cls, n) for n in _identity_read_names().intersection(d))


def _overrides_identity_reads(cls) -> bool:
    profile = _class_profile(cls)
    return profile[1] or profile[2]


#: ``id(class) -> (class, (its MRO, the sizes of its caller classes' bodies, the read set), answer)``
#: of :func:`_class_profile`
_CLASS_PROFILE: dict = {}


def _class_profile(cls):
    """``(no caller dunder among __eq__ / __ne__ / __hash__, a caller's class provides an
    IDENTITY_READS attribute the identity path reads on ``cls`` (:func:`_read_on`), a caller's class
    provides an attribute hook)`` of ``cls`` AS IT IS NOW. Memoized per class
    against a snapshot of its state: its MRO object (``__bases__`` reassigned: a new MRO) and the size
    of every caller class body in it (a method assigned onto or deleted from such a class changes it;
    one replaced in place was the caller's already). A library class body is the library's code."""
    import weakref

    mro = _MRO_OF(cls)
    hit = _class_get(_CLASS_PROFILE, cls)
    if hit is not _ABSENT:
        (old_mro, callers, sizes, reads), answer = hit
        if reads[0] is IDENTITY_READS and reads[1] is KEY_READS and len(old_mro) == len(mro) and all(r() is k for r, k in zip(old_mro, mro)):
            for r, n in zip(callers, sizes):
                k = r()
                if k is None or len(_DICT_OF(k)) != n:
                    break
            else:
                return answer
    callers = tuple(k for k in mro if k is not object and not is_library_class(k))
    # every class of the snapshot held weakly (the table never keeps a caller's class alive)
    state = (tuple(weakref.ref(k) for k in mro), tuple(weakref.ref(k) for k in callers),
             tuple(len(_DICT_OF(k)) for k in callers), (IDENTITY_READS, KEY_READS))

    def caller_owned(m):
        owner = _owner_class(cls, m)
        return owner is not object and not is_library_class(owner)

    # ``object``'s own method (the default ``__ne__``, which inverts ``__eq__``) is no caller's code
    answer = (not any(caller_owned(m) for m in _IDENTITY_METHODS),
              any(caller_owned(m) for m in _identity_read_names() if _read_on(cls, m)),
              any(caller_owned(m) for m in _ATTRIBUTE_HOOKS))
    _class_put(_CLASS_PROFILE, cls, (state, answer))
    return answer


def _library_node_class_cached(cls) -> bool:
    """:func:`library_node`'s answer for the instances of ``cls``."""
    hit = _class_get(_LIBRARY_NODE_CLASS, cls)
    if hit is not _ABSENT and (hit[1] is None or hit[1] == _abc_token()):
        return hit[0]
    answer = _library_node_class(cls)
    _class_put(_LIBRARY_NODE_CLASS, cls, (answer, None if is_library_class(cls) else _abc_token()))
    return answer


def opaque_identity(node):
    """``None`` when ``node`` states its identity by library code (or by its
    own extension-base protocol); else THE serial of its OPAQUE identity
    (K-SAG F26 C, KC r2 S-1): a caller's subclass of a concrete library class
    that provides an :data:`IDENTITY_READS` attribute of its own (or carries
    one in its instance dictionary) is identified by the object alone — the
    structural key, ``==`` and ``hash`` never run its ``_key`` / ``children``
    / … An instance field counts only where it answers a read the identity
    path makes on that class (:func:`_instance_shadows`; KC r3 M-1).

    A serial is never reused, and a LIVE node's serial never changes (KC r3
    K-1 / K1 r3 K-2: its hash, its registry entries and every set holding it
    stay valid for its whole life). Its entry goes when the node dies (a
    weak reference's callback; it runs before the id can be reused); a node
    of a class without ``__weakref__`` (a caller's ``__slots__``) is held by
    its entry, as long as the process runs — the caller's own objects of
    such a class, never more."""
    cls = type(node)
    if _HONEST_LIBRARY.get(id(cls)) is cls:
        return None
    if is_library_class(cls):
        _honest_class(cls)  # a library class: its methods are the library's (the fast path of ``==``)
        return None
    if _library_node_class_cached(cls):
        return None
    if not _overrides_identity_reads(cls) and not _instance_shadows(node, cls):
        return None
    key = id(node)
    hit = _OPAQUE_IDS.get(key)
    if hit is not None and hit[0]() is node:
        return hit[1]
    serial = next(_OPAQUE_SERIAL)
    try:
        ref = _weakref.ref(node, _forget_opaque(key))
    except TypeError:  # no ``__weakref__``: held for good (a live node keeps its serial)
        ref = _Held(node)
    _OPAQUE_IDS[key] = (ref, serial)
    return serial


def _forget_opaque(key):
    def forget(ref):
        hit = _OPAQUE_IDS.get(key)
        if hit is not None and hit[0] is ref:
            del _OPAQUE_IDS[key]

    return forget


class _Held:
    """A strong reference with the call shape of a weak one."""

    __slots__ = ("node",)

    def __init__(self, node):
        self.node = node

    def __call__(self):
        return self.node


#: ``id(node) -> (reference to the node, serial)`` of :func:`opaque_identity`: an entry per LIVE
#: opaque node, never cleared while it lives
_OPAQUE_IDS: dict = {}
import itertools as _itertools  # noqa: E402
import weakref as _weakref  # noqa: E402

_OPAQUE_SERIAL = _itertools.count(1)


def opaque_identity_reads(node) -> tuple:
    """What makes ``node``'s identity OPAQUE (:func:`opaque_identity`), for
    the record a result states (MERGE-F26-OC, lead decision: the node a
    caller's class makes opaque is visible in ``requires``): the sorted names
    of the identity protocol its caller's classes provide
    (:data:`IDENTITY_READS` / :data:`KEY_READS` read on its class), and
    ``"an instance field"`` when an entry of its own instance dictionary
    answers such a read. ``()`` for a node of a library identity."""
    if opaque_identity(node) is None:
        return ()
    cls = type(node)
    names = sorted(m for m in _identity_read_names() if _read_on(cls, m)
                   and _owner_class(cls, m) is not object and not is_library_class(_owner_class(cls, m)))
    if _instance_shadows(node, cls):
        names.append("an instance field")
    return tuple(names)


def honest_identity(x) -> bool:
    """Does every node of ``x``'s tree (its edges, all the way down) compare
    and hash by the LIBRARY's methods — no caller class on the way defines
    its own ``__eq__`` / ``__ne__`` / ``__hash__``? Then Python's ``==`` and
    ``hash`` on ``x`` run library code only (the payload a caller's
    ``_key`` states is its identity in both readings). A node whose edges
    cannot be read is not honest. Per-class answers are cached; a compound
    node's answer is memoized (:func:`_honest_read`, bounded), an atom's is
    asked afresh (an atom is never kept alive by the memo)."""
    if not _is_expr(x):
        return False
    return _honest_read(x)


# --------------------------------------------------------------------- #
# Sealed rule facts: owner, key, unverified                              #
# --------------------------------------------------------------------- #
#
# A rule's licence OWNER, its citation KEY and its "unverified" marker are
# snapshotted ONCE, when construction ends (``Definition``'s metaclass
# calls :func:`_seal_rule`); the rule's public attributes cannot be
# reassigned afterwards (``Definition.__setattr__``), and every trust
# decision reads the snapshot — never the live attribute.

_RULE_SEALS: dict = {}


class _RuleSeal:
    __slots__ = ("ref", "owner", "key", "unverified", "bound", "ctor", "bind")


def _rule_key_of(cls, identity, name):
    key = identity if identity is not None else (cls.__name__, name)
    if not is_library_class(cls):
        # a caller's rule cannot carry a library rule's key (review K-61):
        # its key always names its own class
        key = ("caller-rule", f"{cls.__module__}.{cls.__qualname__}", key)
    return key


#: the field each migration-list rule operates on: its licence owner IS
#: that structure (ONE source: the seal's owner is read from it at
#: construction, and both are fixed from then on)
_OPERAND_FIELDS = ("_alg", "_structure", "_N")


def _operand_structure(rule):
    from jacopy.proof.declarations import LEGACY_LICENCES, _qualname

    if _qualname(type(rule)) not in LEGACY_LICENCES:
        return None, False
    d = object.__getattribute__(rule, "__dict__")
    for f in _OPERAND_FIELDS:
        if f in d:
            return d[f], True
    return None, False


def _seal_rule(rule, args=(), kwargs=None) -> None:
    """Seal ``rule`` at the end of its (one-shot) construction: its owner
    (for a migration-list rule: the structure it OPERATES on), its key,
    its marker, and the constructor arguments it was built from (the
    only way a rule is ever rebuilt — by its public constructor)."""
    from jacopy.errors import JacoPyValueError

    owner = getattr(rule, "owner", None)
    operand, has_operand = _operand_structure(rule)
    if has_operand:
        if owner is not None and owner is not operand:
            raise JacoPyValueError(
                f"{type(rule).__name__}: its owner must be the structure it operates on"
            )
        owner = operand
    seal = _install_seal(
        rule,
        owner,
        _rule_key_of(type(rule), getattr(rule, "identity", None), getattr(rule, "name", None)),
        getattr(rule, "unverified", False) is True,
    )
    seal.ctor = (tuple(args), dict(kwargs or {}))


def _seal_of(rule):
    seal = _RULE_SEALS.get(id(rule))
    if seal is not None and seal.ref() is rule:
        return seal
    return None


def _install_seal(rule, owner, key, unverified):
    import weakref

    seal = _RuleSeal()
    seal.owner, seal.key, seal.unverified, seal.bound = owner, key, unverified, False
    seal.ctor, seal.bind = None, None
    k = id(rule)

    def _forget(_ref, k=k):
        cur = _RULE_SEALS.get(k)
        if cur is not None and cur.ref is _ref:
            del _RULE_SEALS[k]

    seal.ref = weakref.ref(rule, _forget)
    _RULE_SEALS[k] = seal
    return seal


def _rule_recipe(rule):
    """``(class, args, kwargs, binding)`` a sealed rule was built from, or
    ``None`` for an unsealed one. Pickling a rule REBUILDS it through its
    public constructor (and its structure's one-shot binding): the seal is
    minted again, never transported."""
    seal = _seal_of(rule)
    if seal is None or seal.ctor is None:
        return None
    return type(rule), seal.ctor[0], seal.ctor[1], seal.bind


def _rebuild_from_recipe(cls, args, kwargs, bind):
    rule = cls(*args, **kwargs)
    if bind is not None:
        _bind_structure(rule, *bind)
    return rule


def _bind_structure(rule, owner, identity=None) -> None:
    """LIBRARY-ONLY: give a constructed rule the structure it belongs to
    (a structure's ``engine_rules`` builds its rules and then binds them
    to itself). Allowed once, and only while the rule has no owner yet or
    the same one: an owner is never REPLACED."""
    from jacopy.errors import JacoPyAttributeError

    seal = _seal_of(rule)
    if seal is None:
        raise JacoPyAttributeError(f"{type(rule).__name__}: only a constructed rule can be bound to a structure")
    if seal.bound:
        # binding is one-shot like construction: neither the owner nor the
        # identity / citation key moves afterwards (gate 1 round 6, note 2)
        raise JacoPyAttributeError(f"{type(rule).__name__}: a rule is bound to its structure once")
    if seal.owner is not None and seal.owner is not owner:
        raise JacoPyAttributeError(f"{type(rule).__name__}: a rule's owner is fixed once it is set")
    seal.bound = True
    seal.bind = (owner, identity)
    seal.owner = owner
    object.__setattr__(rule, "owner", owner)
    if identity is not None:
        object.__setattr__(rule, "identity", identity)
        seal.key = _rule_key_of(type(rule), identity, getattr(rule, "name", None))


def rule_is_sealed(rule) -> bool:
    """Did ``rule`` complete construction through its class (so that its
    owner, key and marker are sealed)?"""
    return _seal_of(rule) is not None


def rule_consistent(rule) -> bool:
    """An internal ASSERTION: ``rule`` rewrites exactly what its sealed
    record says. True by construction — the seal is taken from the
    operand structure when construction ends, construction is one-shot,
    a copy is the rule itself and a pickle rebuilds it through its
    constructor — so only tampering with private fields can make it fail
    (the firing gate then refuses the rule)."""
    seal = _seal_of(rule)
    if seal is None:
        return True  # unsealed: owns nothing, licenses nothing (checked by the gate)
    ident = getattr(rule, "identity", None)
    if ident is not None and _rule_key_of(type(rule), ident, None) != seal.key:
        return False
    from jacopy.proof.declarations import LEGACY_LICENCES, _qualname

    if _qualname(type(rule)) in LEGACY_LICENCES:
        d = object.__getattribute__(rule, "__dict__")
        for f in _OPERAND_FIELDS:
            if f in d and d[f] is not seal.owner:
                return False
    return True


def rule_owner(rule):
    """THE licence owner of a rule: the structure sealed at construction
    (``None`` for a rule that never completed construction)."""
    seal = _seal_of(rule)
    return seal.owner if seal is not None else None


def rule_key(rule):
    """THE citation key of a rule, sealed at construction (a later
    ``name`` change does not move it; a caller's rule's key names its
    class)."""
    seal = _seal_of(rule)
    if seal is not None:
        return seal.key
    return _rule_key_of(type(rule), None, getattr(rule, "name", None))


def rule_unverified(rule) -> bool:
    """The rule's sealed "unverified citation" marker."""
    seal = _seal_of(rule)
    return seal.unverified if seal is not None else False


# --------------------------------------------------------------------- #
# Record facts: steps, requirement records, theorems, structures         #
# --------------------------------------------------------------------- #


def _library_field(obj, name):
    """A field of a LIBRARY record AS STORED (instance dict or slot); a
    caller's class gets nothing. A library property is the library's own
    code and is read normally."""
    import types

    cls = type(obj)
    if not is_library_class(cls):
        return None
    try:
        d = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        d = None
    if d is not None and name in d:
        return d[name]
    for k in cls.__mro__:
        if name in k.__dict__:
            attr = k.__dict__[name]
            if isinstance(attr, types.MemberDescriptorType):
                try:
                    return attr.__get__(obj, cls)
                except AttributeError:
                    return None
            if isinstance(attr, property):
                return attr.__get__(obj, cls)
            return attr
    return None


def class_grant(obj, name):
    """A kernel fact a node's CLASS grants by a class attribute or
    property (``alternating_values``, ``slot_symmetry`` …): read only from
    a LIBRARY class (verified by import path, :func:`is_library_class`);
    a caller's class gets ``None`` — its claimed symmetry is not a fact,
    it enters only as a recorded assumption (a registry declaration such
    as ``Antisymmetric``; review S-2, trust-model "class attributes")."""
    return _library_field(obj, name)


def is_nominal(obj, cls) -> bool:
    """Is ``cls`` in the MRO of ``obj``'s TYPE? The nominal class test of
    the record readers: never ``isinstance``, which an ABC registration
    (``Definition.register``), a ``__subclasshook__`` or a ``__class__``
    property of a caller's object could answer (review K-57)."""
    return is_nominal_class(type(obj), cls)


def _step_slot(step, slot):
    from jacopy.proof.step import ProofStep

    if not is_nominal(step, ProofStep):
        return None
    try:
        return ProofStep.__dict__[slot].__get__(step, ProofStep)
    except AttributeError:
        return None


def step_owner(step):
    """A step's recorded owner (the library slot; a subclass property
    cannot answer instead)."""
    return _step_slot(step, "_owner")


def step_role(step):
    """A step's recorded role (the library slot)."""
    return _step_slot(step, "_role")


def step_label(step):
    """The licence label the firing gate sealed into ``step`` (``None``
    for a hand-built step)."""
    return _step_slot(step, "_licence")


def owner_of(obj):
    """THE owner of a rule (sealed), a step (its slot) or a library
    record (requirement, theorem, licence: the stored field); ``None``
    for anything else."""
    from jacopy.proof.expansion import Definition
    from jacopy.proof.step import ProofStep

    if is_nominal(obj, Definition):
        return rule_owner(obj)
    if is_nominal(obj, ProofStep):
        return step_owner(obj)
    return _library_field(obj, "owner")


def key_of(obj):
    """THE structural key of a rule (sealed), a step (its slot) or a
    library record (its stored field)."""
    from jacopy.proof.expansion import Definition
    from jacopy.proof.step import ProofStep

    if is_nominal(obj, Definition):
        return rule_key(obj)
    if is_nominal(obj, ProofStep):
        return _step_slot(obj, "_key")
    return _library_field(obj, "key")


def record_kind(obj):
    """The kind of a library requirement record (``Assumption.kind``);
    ``None`` for anything else (a duck-typed record states nothing)."""
    from jacopy.proof.result import Assumption

    if type(obj) is not Assumption:
        return None
    return _library_field(obj, "kind")


def records_owner(obj) -> bool:
    """Is ``obj`` something that RECORDS an owner (a rule, a step, a
    library record with an ``owner`` field) rather than a structure?"""
    from jacopy.proof.expansion import Definition
    from jacopy.proof.step import ProofStep

    if is_nominal(obj, Definition) or is_nominal(obj, ProofStep):
        return True
    return is_library_class(type(obj)) and any("owner" in k.__dict__ or "owner" in getattr(k, "__dataclass_fields__", {}) for k in type(obj).__mro__)


def record_unverified(obj) -> bool:
    """The stored ``unverified`` marker of a library record (a theorem)."""
    return _library_field(obj, "unverified") is True


def _raw_declarations(structure):
    """THE read of a structure's ``declarations`` attribute (callers have
    checked that it is a declaring structure)."""
    return getattr(structure, "declarations", None)


def _class_has_declarations(cls) -> bool:
    return any("declarations" in k.__dict__ for k in cls.__mro__)


def library_declarations(structure):
    """The declaration set of a LIBRARY structure (a library class with a
    ``declarations`` attribute): a ``frozenset``; ``None`` for anything
    else, a caller's opted-in structure included. Decided on the library
    type alone, with no engine predicate on the way: the model oracle's
    reading of "which axioms does this structure declare" (its models
    satisfy only what a library structure declares; a caller's structure
    is unmodeled), and the library half of :func:`structure_declarations`
    (ONE read for both)."""
    if structure is None:
        return None
    t = type(structure)
    if not (is_library_class(t) and _class_has_declarations(t)):
        return None
    decl = _raw_declarations(structure)
    return decl if type(decl) is frozenset else None


def structure_declarations(structure):
    """THE declaration set of a structure: a ``frozenset`` read from a
    declaring structure (a library structure class, or a class opted in
    through ``DeclaringStructure``); ``None`` for anything else."""
    decl = library_declarations(structure)
    if decl is not None or structure is None:
        return decl
    from jacopy.proof.declarations import is_declaring_structure

    if not is_declaring_structure(structure):
        return None
    decl = _raw_declarations(structure)
    return decl if type(decl) is frozenset else None


def claimed_declarations(obj):
    """What an object SAYS it declares (its ``declarations`` attribute,
    whatever the object): for reports, cache keys and assembly displays
    only — never a licence. A licence reads :func:`structure_declarations`."""
    return _raw_declarations(obj)


def structure_declares(structure, flag) -> bool:
    """Does the declaring ``structure`` declare ``flag``? ``False`` for
    anything that is not a declaring structure (never an exception)."""
    from jacopy.errors import JacoPyError
    from jacopy.proof.declarations import declares

    if structure_declarations(structure) is None:
        return False
    try:
        return declares(structure, flag)
    except (JacoPyError, TypeError):
        return False


# --------------------------------------------------------------------- #
# Identity-keyed containers (never a caller's __eq__ / __hash__)         #
# --------------------------------------------------------------------- #


class BundleMap:
    """A mapping keyed by :func:`bundle_identity`: membership, lookup and
    insertion never call a bundle's ``__eq__`` / ``__hash__``. Iteration
    yields the bundle objects as first inserted."""

    __slots__ = ("_d",)

    def __init__(self, items=()):
        self._d = {}
        if isinstance(items, BundleMap):
            items = items.items()
        elif isinstance(items, dict):
            items = items.items()
        for b, v in items:
            self[b] = v

    def __setitem__(self, b, v):
        k = bundle_identity(b)
        cur = self._d.get(k)
        self._d[k] = (cur[0] if cur is not None else b, v)

    def __getitem__(self, b):
        return self._d[bundle_identity(b)][1]

    def get(self, b, default=None):
        cur = self._d.get(bundle_identity(b))
        return default if cur is None else cur[1]

    def __contains__(self, b):
        return bundle_identity(b) in self._d

    def __iter__(self):
        return iter([b for b, _ in self._d.values()])

    def __len__(self):
        return len(self._d)

    def __bool__(self):
        return bool(self._d)

    def items(self):
        return [(b, v) for b, v in self._d.values()]

    def keys(self):
        return [b for b, _ in self._d.values()]

    def values(self):
        return [v for _, v in self._d.values()]

    def __repr__(self):
        return f"BundleMap({dict((repr(b), v) for b, v in self._d.values())!r})"


class BundleSet:
    """A set of bundles by :func:`bundle_identity` (see :class:`BundleMap`)."""

    __slots__ = ("_m",)

    def __init__(self, items=()):
        self._m = BundleMap()
        for b in items:
            self.add(b)

    def add(self, b):
        if b not in self._m:
            self._m[b] = None

    def __contains__(self, b):
        return b in self._m

    def __iter__(self):
        return iter(self._m.keys())

    def __len__(self):
        return len(self._m)

    def __bool__(self):
        return bool(self._m)

    def __repr__(self):
        return f"BundleSet({[repr(b) for b in self._m.keys()]!r})"



# --------------------------------------------------------------------- #
# Caller declarations: protocol attributes of a caller's class          #
# --------------------------------------------------------------------- #
#
# The operator / atom PROTOCOL (``leibniz``, ``splits_over_product``,
# ``is_constant``, ``degree``, ``wedge_degree``, ``apply_degree``,
# ``function_valued``, ``additive_slots``, ``binds_index_label``,
# ``section_value`` read as a grant …) is a documented extension point.
# A LIBRARY class (:func:`is_library_class`) carrying such an attribute
# states a reviewed fact. A caller's class may use the protocol too, but
# what its attribute says is the CALLER'S DECLARATION: the fact is used
# (never silently, never refused) and recorded as a ``caller``
# requirement of every proof step whose decision read it
# ("user declaration: D is Leibniz"). The record travels on the same
# read log as the registry answers (:func:`jacopy.core.registry.track_reads`),
# so every producer that records a step's registry hypotheses records
# these too. Every read of a protocol attribute that GRANTS a fact goes
# through :func:`declared_attr` (or :func:`note_user_declaration` for a
# fact granted by the caller's class itself, :func:`note_user_assumption`
# for a property the caller's input fixes without declaring it); a
# ratchet (tests/test_contract_trust_invariant.py) keeps it so.

#: the tag of a caller-declaration entry on a registry read log
USER_READ = "user-declaration"

_MISSING = object()


def _value_key(v):
    from jacopy.core.expr import Expr
    from jacopy.core.order import _family, structural_key

    if isinstance(v, Expr):
        return ("expr", structural_key(v))
    if isinstance(v, tuple):
        return ("tuple",) + tuple(_value_key(x) for x in v)
    # the value's class by its family (library data), never the class object (its metaclass's
    # ``__hash__`` / ``__eq__`` would answer; KC r2 S-2)
    try:
        hash(v)
        return ("value", _family(type(v)), v)
    except TypeError:
        return ("repr", _family(type(v)), repr(v))


def _show(v) -> str:
    from jacopy.core.expr import Expr

    if isinstance(v, Expr):
        return v._repr_inner()
    if isinstance(v, tuple):
        return ", ".join(_show(x) for x in v)
    return repr(v) if not hasattr(v, "as_int") else str(v)


class UserDeclaration:
    """One fact a proof step took from the CALLER (not a library fact):

    * ``attr`` given: the protocol attribute ``attr`` of ``subject``'s
      caller class had ``value`` (for a hook, ``attr(*args)`` returned
      ``value``) — re-checkable: :meth:`holds`;
    * ``attr`` ``None``: an assumption fixed by the caller's input
      (``statement``), e.g. an evaluation slot whose calculus form degree
      is not declared, read as a section of the calculus.

    Immutable and compared by content (the subject by its structural
    key, never by a caller ``__eq__``)."""

    __slots__ = ("subject", "cls", "attr", "value", "args", "statement", "_k")

    def __init__(self, subject, attr=None, value=None, args=None, statement=None, cls=None):
        from jacopy.core.expr import Expr

        cls = type(subject) if cls is None else cls
        if args is not None:
            # a hook's EXPRESSION arguments name the fact (the registry it
            # was handed is the context, recorded by its own answers)
            args = tuple(a for a in args if isinstance(a, Expr))
        for k, v in (("subject", subject), ("cls", cls), ("attr", attr), ("value", value),
                     ("args", args), ("statement", statement)):
            object.__setattr__(self, k, v)
        object.__setattr__(self, "_k", (
            _value_key(subject), f"{cls.__module__}.{cls.__qualname__}", attr, _value_key(value),
            None if args is None else _value_key(tuple(args)), statement if attr is None else None,
        ))

    def __setattr__(self, name, value):
        raise AttributeError("a UserDeclaration is immutable")

    def __eq__(self, other):
        return type(other) is UserDeclaration and self._k == other._k

    def __hash__(self):
        return hash(self._k)

    def __reduce__(self):
        return (UserDeclaration, (self.subject, self.attr, self.value, self.args, self.statement, self.cls))

    @property
    def is_assumption(self) -> bool:
        return self.attr is None

    def holds(self) -> bool:
        """Does the caller's class still state this fact? (An assumption
        holds wherever it is carried: it is inherited, not re-checked.)"""
        if self.attr is None:
            return True
        if type(self.subject) is not self.cls:
            return False
        if self.attr.startswith("<class: "):
            return True  # the class itself is the declaration
        from jacopy.central.objects.kind import DEGREE_ATTRIBUTES, own_degree  # noqa: WPS433 - the type source

        if self.attr in DEGREE_ATTRIBUTES:
            # a recorded DEGREE statement is re-read by THE degree judge (K-SAG F26-T T0.0 gate r1, K1 K-1)
            return self.args is None and _value_key(own_degree(self.subject, mode="value", attr=self.attr)) \
                == _value_key(self.value)
        else:  # noqa: RET505 - the else branch states that the judge took the degree statements
            if self.args is not None:
                # a hook: the class still provides it (its answer is the
                # recorded one wherever the same class is asked the same thing)
                return callable(declared_value(self.subject, self.attr))
            return _value_key(declared_value(self.subject, self.attr)) == _value_key(self.value)

    def describe(self) -> str:
        """The record's text. ``caller assumption: …`` means one thing wherever it stands: a condition
        the CALLER has to guarantee for the result to hold — the library made it visible (it found
        the condition, e.g. a power's base nonzero, and did not prove it), whether the node is the
        library's own or the caller's. It is never recorded where the library's own reading
        contradicts it (a base whose library content is a zero: no record, the goal stays open)."""
        who = _show(self.subject)
        if self.attr is None:
            return f"caller assumption: {who} {self.statement}"
        call = "" if self.args is None else f"({_show(tuple(self.args))})"
        what = f" — {self.statement}" if self.statement else ""
        return (f"user declaration: {who}{what} "
                f"[class {self.cls.__qualname__}.{self.attr}{call} = {_show(self.value)}]")

    __str__ = describe

    def __repr__(self) -> str:
        return f"UserDeclaration({self.describe()!r})"


def _note(fact: UserDeclaration) -> None:
    from jacopy.core import registry as _registry

    stack = getattr(_registry._READS, "stack", None)
    if stack:
        stack[-1].append((fact.subject, UserDeclaration, fact, USER_READ))


def declared_value(obj, name, args=None, *, from_class=False, default=None):
    """The protocol attribute ``name`` of ``obj`` (of its class with
    ``from_class``), called with ``args`` when it is callable and
    ``args`` is given. NOT recorded — :func:`declared_attr` is the
    reading that grants a fact."""
    value = getattr(type(obj) if from_class else obj, name, default)
    if args is not None and callable(value):
        value = value(*args)
    return value


def _provider(obj, name, from_class=False):
    """Where ``obj``'s attribute ``name`` comes from: ``"instance"`` (the
    instance's own ``__dict__``; not with ``from_class``), the first class of
    ``type(obj).__mro__`` whose body defines it, or ``None`` (not defined)."""
    inst = None if from_class else getattr(obj, "__dict__", None)
    if isinstance(inst, dict) and name in inst:
        return "instance"
    for cls in type(obj).__mro__:
        if name in vars(cls):
            return cls
    return None


def user_stated(obj, name, *, from_class=False) -> bool:
    """Does the CALLER state ``name`` for ``obj`` — is the attribute
    provided by the caller's own code (its class body, or the instance of a
    caller's class), not inherited from a library class? A caller's
    subclass of a library class that says nothing of its own inherits the
    library's attribute: that is the library's reviewed fact, NOT the
    caller's declaration (K-SAG F25G K2 K-2 / K3 S-2: ``class MyX(VectorField):
    pass`` does not "declare" ``wedge_degree = 1`` — it is a vector field)."""
    if is_library_class(type(obj)):
        return False
    where = _provider(obj, name, from_class)
    if where is None:
        return False
    if where == "instance":
        return True
    return not is_library_class(where)


def library_value(obj, name, default=None):
    """The value of ``name`` that a LIBRARY class provides for ``obj`` (the
    first defining class of its MRO is a library class): a reviewed library
    fact, read without a record — ``default`` when the caller's own code
    provides it (that is :func:`declared_attr`'s, recorded) or nothing
    does."""
    where = _provider(obj, name)
    if where is None or where == "instance" or not is_library_class(where):
        if where == "instance" and is_library_class(type(obj)):
            return getattr(obj, name, default)  # a library instance's own field
        return default
    return getattr(obj, name, default)


def declared_attr(obj, name, default=None, *, call=None, from_class=False, statement=None):
    """THE read of a protocol attribute that GRANTS a fact.

    ``obj``'s class is a library class: the value as read (a reviewed
    library fact). A caller's class: the same value, and — when it says
    something (not ``None``, not ``default``) — a :class:`UserDeclaration`
    on the open read log, so the step that relied on it records it as a
    ``caller`` requirement. ``call=(args…)``: a callable attribute (a
    hook) is called with them and its RESULT is the value (exceptions
    propagate to the site). ``statement`` names the fact in plain words
    for the record ("is Leibniz")."""
    value = declared_value(obj, name, call, from_class=from_class, default=_MISSING)
    if value is _MISSING:
        return default
    if value is None or value is default or (type(value) is bool and type(default) is bool and value == default):
        return value
    if user_stated(obj, name, from_class=from_class):
        # only what the CALLER's own code states is the caller's declaration;
        # an attribute a caller's subclass inherits from a library class is the
        # library's reviewed fact, never recorded as a "user declaration"
        # (K-SAG F25G K2 K-2 / K3 S-2)
        _note(UserDeclaration(obj, name, value, None if call is None else tuple(call), statement))
    return value


def note_user_declaration(obj, what: str, value=True) -> None:
    """Record that a decision used a fact the CALLER'S CLASS of ``obj``
    states by being what it is (a caller subclass of ``Derivation`` is
    a derivation): nothing for a library class."""
    if not is_library_class(type(obj)):
        _note(UserDeclaration(obj, f"<class: {what}>", value, None, what))


def note_user_assumption(subject, statement: str) -> None:
    """Record an assumption the caller's input fixes without a
    declaration (an evaluation slot whose form degree is not declared,
    read as a section): a ``caller`` requirement, inherited by every
    citation. No DEGREE is ever read from an evaluation's arity (K-SAG
    F25-T4)."""
    _note(UserDeclaration(subject, None, None, None, statement, cls=type(subject)))


# --------------------------------------------------------------------- #
# Facts a library object carries: by construction or by a declaration    #
# --------------------------------------------------------------------- #
#
# A library object can carry a fact it was BUILT with (a calculus whose
# bracket is skew-symmetric, or right-Leibniz). It also carries WHY the
# fact holds, as a typed source, and a decision that uses the fact hands
# the source to ONE channel, :func:`rely_on`, together with WHAT it claims
# (``claim``: the declaration flag naming the property, ``"antisymmetric"``,
# ``"right-leibniz"`` …) and the object ``of`` the claim is about:
#
# * a :class:`ConstructionFact` (the Lie bracket of vector fields is skew by
#   construction): a reviewed library fact, read without a record. Minted
#   by library code only (:func:`_by_construction`) for ONE claim and bound
#   to EVERY map the claim rests on (skewness: the bracket; right Leibniz
#   ``[X, fY] = ρ(X)(f)Y + f[X, Y]``: the anchor AND the bracket). It holds
#   for ``of`` only when ``of`` states, for that claim, the same maps by
#   their identity (:func:`jacopy.core.order.callable_identity`); for another
#   claim, another map or a missing one, it states nothing;
# * a :class:`~jacopy.proof.declarations.Licence` ``(structure, flag)``: the
#   structure's DECLARATION of ``flag``, recorded as exactly the requirement
#   the structure's own declared rule records when it fires (the same
#   ``declared`` record: name, owner, key; the structure record follows) —
#   when the structure declares the flag, the flag IS the claim, and the
#   declaration is about ``of``: ``of`` is the structure itself, or ``of``
#   states that it is the structure's own object (a calculus: it IS the
#   structure's calculus, every identity field equal). A declaration of
#   another structure says nothing about ``of`` (K-SAG F25G2 S-2);
# * anything else (no source, a caller's text, a fact or licence for another
#   object or another claim, a licence the structure does not declare): the
#   CALLER's claim, recorded as a caller assumption.
#
# Never silent, never refused: the fact is used on every path, and its
# record is the same on every path (``simplify`` is never stronger than
# ``prove``, records included). A wrong source is not refused either: it is
# the caller's claim, exactly like a bare flag (one rule for every unproven
# source).
#
# The object protocol (asked of LIBRARY classes only):
# ``of.fact_subjects(claim)`` — the maps ``claim`` rests on, as a tuple
# (``None``: the object makes no such claim); ``of.is_object_of(structure)``
# — is ``of`` the structure's own object.

#: the tag of a structure-declaration entry on a registry read log
STRUCTURE_READ = "structure-declaration"

_CONSTRUCTION_TOKEN = object()


class ConstructionFact:
    """A reviewed fact ``claim`` that holds by the CONSTRUCTION of the maps
    ``subjects`` (every map the claim rests on, e.g. the anchor and the
    bracket of a right-Leibniz bracket); ``statement`` says what. Built by
    library code only (:func:`_by_construction`); immutable."""

    __slots__ = ("statement", "claim", "subjects")

    def __init__(self, statement: str, claim: str, subjects, *, _token=None) -> None:
        from jacopy.errors import JacoPyTypeError

        if _token is not _CONSTRUCTION_TOKEN:
            raise JacoPyTypeError(
                "a ConstructionFact is minted by the library only; a fact of your own object is a "
                "declaration or an explicit assumption"
            )
        if not isinstance(statement, str) or not statement:
            raise JacoPyTypeError("a ConstructionFact needs its statement")
        if not isinstance(claim, str) or not claim:
            raise JacoPyTypeError("a ConstructionFact needs its claim (the property it states)")
        subjects = tuple(subjects)
        if not subjects:
            raise JacoPyTypeError("a ConstructionFact is bound to the maps it rests on")
        object.__setattr__(self, "statement", statement)
        object.__setattr__(self, "claim", claim)
        object.__setattr__(self, "subjects", subjects)

    def __setattr__(self, name, value):
        from jacopy.errors import JacoPyAttributeError

        raise JacoPyAttributeError("a ConstructionFact is immutable")

    def __reduce__(self):
        return (_mint_construction_fact, (self.statement, self.claim, self.subjects))

    def holds_for(self, subjects, claim) -> bool:
        """Is this the fact ``claim`` OF exactly the maps ``subjects`` (in
        order, each by its identity, :func:`jacopy.core.order.callable_identity`)?"""
        if claim != self.claim or not isinstance(subjects, tuple) or len(subjects) != len(self.subjects):
            return False
        from jacopy.core.order import callable_identity

        for mine, theirs in zip(self.subjects, subjects):
            if mine is theirs:
                continue
            if not (callable(mine) and callable(theirs)) or callable_identity(mine) != callable_identity(theirs):
                return False
        return True

    def __repr__(self) -> str:
        return f"ConstructionFact({self.claim!r}: {self.statement!r})"


def _by_construction(statement: str, *subjects, claim: str) -> ConstructionFact:
    """LIBRARY-ONLY: the fact ``claim`` (``statement``) that the maps
    ``subjects`` satisfy by construction — EVERY map the claim rests on."""
    return ConstructionFact(statement, claim, subjects, _token=_CONSTRUCTION_TOKEN)


def _mint_construction_fact(statement: str, claim: str, subjects) -> ConstructionFact:
    """Unpickling (see :func:`_by_construction`)."""
    return ConstructionFact(statement, claim, subjects, _token=_CONSTRUCTION_TOKEN)


class StructureDeclaration:
    """One declaration ``flag`` of ``structure`` a decision used, with the
    record of the structure's own declared rule for it: that rule's
    ``name`` and sealed ``key`` (both ``None`` when no rule of the
    structure is licensed by the flag; the record is then the structure
    record alone). Immutable; compared by the structure's identity
    (:func:`same_structure`) and the flag."""

    __slots__ = ("structure", "flag", "name", "key")

    def __init__(self, structure, flag, name=None, key=None) -> None:
        for k, v in (("structure", structure), ("flag", flag), ("name", name), ("key", key)):
            object.__setattr__(self, k, v)

    def __setattr__(self, name, value):
        from jacopy.errors import JacoPyAttributeError

        raise JacoPyAttributeError("a StructureDeclaration is immutable")

    def __eq__(self, other):
        return (type(other) is StructureDeclaration and _value_key(self.flag) == _value_key(other.flag)
                and same_structure(self.structure, other.structure))

    def __hash__(self):
        from jacopy.proof.ownership import owner_name

        return hash(("StructureDeclaration", owner_name(self.structure), _value_key(self.flag)))

    def __reduce__(self):
        return (StructureDeclaration, (self.structure, self.flag, self.name, self.key))

    def describe(self) -> str:
        from jacopy.proof.ownership import owner_name

        return self.name if self.name is not None else f"declared {self.flag!r} of {owner_name(self.structure)}"

    def __repr__(self) -> str:
        return f"StructureDeclaration({self.describe()!r})"


#: id(structure) -> (weak reference (or the structure), {flag key: (name, key)})
_DECLARATION_RECORDS: dict = {}


def _declared_rule_record(structure, flag):
    """``(name, key)`` of THE rule ``structure`` registers for its
    declaration ``flag`` (its ``engine_rules(phase="declared")``: the rules
    its own engine fires), i.e. the record that rule makes; ``(None, None)``
    when the structure has no such rule."""
    import weakref

    k, fk = id(structure), _value_key(flag)
    hit = _DECLARATION_RECORDS.get(k)
    if hit is not None:
        ref, table = hit
        if (ref() if isinstance(ref, weakref.ref) else ref) is not structure:
            hit = None
        elif fk in table:
            return table[fk]
    if hit is None:
        try:
            ref = weakref.ref(structure, lambda _r, k=k: _DECLARATION_RECORDS.pop(k, None))
        except TypeError:
            ref = structure
        hit = (ref, {})
        _DECLARATION_RECORDS[k] = hit
    from jacopy.proof.declarations import declaration_flag_of

    out = (None, None)
    rules_of = getattr(type(structure), "engine_rules", None)
    if is_library_class(type(structure)) and callable(rules_of):
        try:
            rules = rules_of(structure, None, phase="declared")
        except (TypeError, ValueError):
            rules = ()
        for r in rules:
            if _value_key(declaration_flag_of(r)) == fk and rule_owner(r) is structure:
                out = (getattr(r, "name", None), rule_key(r))
                break
    hit[1][fk] = out
    return out


def note_structure_declaration(structure, flag) -> None:
    """Record that a decision used the declaration ``flag`` of the
    declaring ``structure``: the requirement its own declared rule records
    (``declared``, that rule's name and key, owner ``structure``; the
    structure record follows). Nothing when ``structure`` does not declare
    ``flag``: :func:`rely_on` routes that case to the caller."""
    if not structure_declares(structure, flag):
        return
    from jacopy.core import registry as _registry

    name, key = _declared_rule_record(structure, flag)
    stack = getattr(_registry._READS, "stack", None)
    if stack:
        stack[-1].append((structure, StructureDeclaration, StructureDeclaration(structure, flag, name, key),
                          STRUCTURE_READ))


def rely_on(source, of, subject, statement: str, *, claim=None) -> None:
    """THE channel of a fact ``claim`` a decision takes from a library object
    built with it (section above). ``source`` is the reason the object
    carries, ``of`` the object the claim is about: a :class:`ConstructionFact`
    of ``of``'s maps for ``claim`` (a library fact: no record); a
    :class:`~jacopy.proof.declarations.Licence` for ``claim`` that its
    structure declares about ``of`` (:func:`note_structure_declaration`);
    anything else is the caller's claim about ``subject`` (``statement``, a
    caller assumption). ``of=None`` with no ``claim`` is a licence the
    library builds in the call itself from the subject's own structure (the
    declaration is about the structure; the ratchet
    ``test_contract_structure_declaration`` lists every such call)."""
    kind = source_kind(source, of, claim)
    if kind == SOURCE_CONSTRUCTION:
        return
    if kind == SOURCE_DECLARATION:
        note_structure_declaration(source.owner, source.flag)
        return
    note_user_assumption(subject, statement)


#: the three kinds of a source (:func:`source_kind`)
SOURCE_CONSTRUCTION = "construction"
SOURCE_DECLARATION = "declaration"
SOURCE_CALLER = "caller"


def _object_protocol(of, name):
    """The bound protocol method ``name`` of a LIBRARY object ``of`` (``None``
    for a caller's object: its own answer grants nothing)."""
    if of is None or not is_library_class(type(of)):
        return None
    fn = getattr(type(of), name, None)
    return None if not callable(fn) else getattr(of, name)


def source_kind(source, of, claim=None) -> str:
    """THE split of a source (one place, never by text), for the claim
    ``claim`` about the object ``of`` (section above): ``"construction"`` for
    a :class:`ConstructionFact` of ``claim`` bound to the very maps ``of``
    states for it; ``"declaration"`` for a
    :class:`~jacopy.proof.declarations.Licence` whose flag is ``claim``,
    whose structure declares it and is (the owner of) ``of``; ``"caller"``
    for anything else. :func:`rely_on` records by it, and an operator whose
    meaning rests on a flag carries it in its identity (a bare-flag ``d`` is
    never equal to a structure-declared ``d``)."""
    if type(source) is ConstructionFact:
        if claim is None:
            return SOURCE_CALLER
        maps = _object_protocol(of, "fact_subjects")
        subjects = None if maps is None else maps(claim)
        return SOURCE_CONSTRUCTION if subjects is not None and source.holds_for(subjects, claim) else SOURCE_CALLER
    from jacopy.proof.declarations import Licence

    if type(source) is not Licence or not structure_declares(source.owner, source.flag):
        return SOURCE_CALLER
    if of is None:
        # a licence the library builds in the call from the subject's own
        # structure (its flag is the claim)
        return SOURCE_DECLARATION if claim is None else SOURCE_CALLER
    if claim is None or _value_key(source.flag) != _value_key(claim):
        return SOURCE_CALLER
    if same_structure(of, source.owner):
        return SOURCE_DECLARATION
    owned = _object_protocol(of, "is_object_of")
    return SOURCE_DECLARATION if owned is not None and owned(source.owner) is True else SOURCE_CALLER


__all__ = [
    "EXTENSION_BASES",
    "REWRITE_READS",
    "library_node",
    "library_rewrite_allowed",
    "USER_READ",
    "UserDeclaration",
    "declared_attr",
    "declared_value",
    "library_value",
    "user_stated",
    "note_user_assumption",
    "note_user_declaration",
    "ConstructionFact",
    "is_library_definition",
    "STRUCTURE_READ",
    "StructureDeclaration",
    "note_structure_declaration",
    "rely_on",
    "source_kind",
    "SOURCE_CALLER",
    "SOURCE_CONSTRUCTION",
    "SOURCE_DECLARATION",
    "BundleMap",
    "BundleSet",
    "bundle_identity",
    "claimed_declarations",
    "is_library_class",
    "is_tangent_bundle",
    "key_of",
    "owner_of",
    "record_kind",
    "record_unverified",
    "records_owner",
    "rule_consistent",
    "rule_is_sealed",
    "rule_key",
    "rule_owner",
    "rule_role",
    "rule_unverified",
    "same_bundle",
    "same_structure",
    "same_value",
    "step_label",
    "step_owner",
    "step_role",
    "structure_declarations",
    "structure_declares",
]
