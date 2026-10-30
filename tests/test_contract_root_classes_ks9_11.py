"""The root classes KS-9, KS-10 and KS-11 as permanent scans (K-SAG F25-5 lane C).

``audit/2026-10-17-ksag/KAPI-KOK-SINIFLARI.md`` grew three classes from the F25G4 gate round:

* KS-9 a compatibility relation used as an equality (a transitivity assumption): a
  multi-operand typing compares every operand with a FIXED reference (``bundles[0]``, a
  ``first`` / ``next(...)`` pick) or carries one operand's bundle as the result's, so
  TM ~ TM(dim=3), TM ~ TM(dim=2) lets TM(dim=3) and TM(dim=2) meet. Static scan of the library.
  The runtime sweep over the TM dimension flavours is lane B's R-17 sweep
  (``tests/test_ksag_f25_5b_bundle_unification.py``, one source; imported here at the merge);
* KS-10 the domain of a partial operation is not asked, only its known singular case: every
  partial operation (inverse, fractional and symbolic power, evaluation, pairing, interior
  product) applied to a value OUTSIDE its domain must not be typed and must close nothing;
  the in-domain twin is typed;
* KS-11 a fix opens an accepting branch that does not carry the main path's checks (and the
  K1 zero rule of KS-3): a TYPED zero ``0·x`` carries ``x``'s type, so wherever ``x`` in a slot is
  refused, ``0·x`` is refused too; an untyped numeral ``0`` in one slot of a node is the zero of
  the slot's space and never drops the bundle the node's other operands carry.

Also the F25G4 T1 ratchet draft R-18 (KS-1): one refusal text is stated after one predicate.

Same conventions as ``tests/test_contract_root_classes.py``: two-way lists, ``ALLOWED_*``
(safe, with a reason) and ``PENDING_*`` (real violations another lane of the round fixes,
``"pending: lane <X>, <finding>"``; empty after the merge), and a wrong-fix test per scan."""

from __future__ import annotations

import ast

import pytest

import _root_classes as rc
from test_contract_root_classes import _two_way


# ===================================================================== #
# KS-9: a compatibility relation used as an equality                      #
# ===================================================================== #

#: the bundle compatibility / identity predicates a typing asks
BUNDLE_PREDICATES = frozenset({"same_bundle", "_same_bundle", "_same_bundle_id", "_same_bundle_typing",
                               "_finer_bundle", "_in_node_bundle", "_of_bundle"})


def _name(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _is_fixed_index(node):
    return isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value in (0, -1)


def fixed_reference_sites(trees=None):
    """``{(file, function, form)}``: a bundle predicate asked, inside a loop or a comprehension, of
    a FIXED reference (``xs[0]``, a name bound to ``xs[0]`` or ``next(...)``), and a bundle PICKED
    from one operand (``next(...)``, ``xs[0]``, ``first.bundle``) passed on as ``bundle=``. The
    oracle (an independent restatement) is not library typing."""
    trees = rc.parsed() if trees is None else trees
    out = set()
    for rel, tree in trees.items():
        if rel.startswith("oracle/"):
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            refs, picked = set(), set()
            for st in ast.walk(fn):
                if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                    continue
                v, tgt = st.value, st.targets[0].id
                pick = _is_fixed_index(v) or (isinstance(v, ast.Call) and _name(v.func) == "next")
                if pick:
                    refs.add(tgt)
                    if "bundle" in ast.unparse(v):
                        picked.add(tgt)
                elif isinstance(v, ast.Attribute) and v.attr == "bundle" and isinstance(v.value, ast.Name) \
                        and v.value.id in refs:
                    picked.add(tgt)
            looped = set()
            for node in ast.walk(fn):
                if isinstance(node, (ast.For, ast.While)):
                    looped |= {id(x) for b in node.body for x in ast.walk(b)}
                elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                    looped |= {id(x) for x in ast.walk(node)}

            def fixed(a):
                return _is_fixed_index(a) or (isinstance(a, ast.Name) and a.id in refs)

            for c in ast.walk(fn):
                if not isinstance(c, ast.Call):
                    continue
                if _name(c.func) in BUNDLE_PREDICATES and id(c) in looped and any(fixed(a) for a in c.args):
                    out.add((rel, fn.name, _name(c.func)))
                for kw in c.keywords:
                    if kw.arg == "bundle" and isinstance(kw.value, ast.Name) and kw.value.id in picked:
                        out.add((rel, fn.name, "picked bundle=" + kw.value.id))
    return out


ALLOWED_FIXED_REFERENCE: dict = {}

PENDING_FIXED_REFERENCE = {
    ("central/objects/kind.py", "_one_bundle", "_same_bundle_id"):
        "pending: lane B, G4-2 (F25G4 T1 S-1: every operand against the first bundle; unify_bundles)",
    ("central/objects/kind.py", "_kind_of_lie_bracket_vf", "picked bundle=tm"):
        "pending: lane B, G4-5 (F25G4 T1 S-2: [X3, Y2]_VF carries the first vector's bundle)",
}


def test_ks9_no_typing_compares_bundles_against_a_fixed_reference():
    _two_way(fixed_reference_sites(), ALLOWED_FIXED_REFERENCE, PENDING_FIXED_REFERENCE, "fixed-reference bundles")


def test_ks9_wrong_fix_a_first_operand_reference_is_seen():
    src = (
        "def one(kinds):\n"
        "    bundles = [k.bundle for k in kinds]\n"
        "    first = bundles[0]\n"
        "    for b in bundles[1:]:\n"
        "        if not same_bundle(first, b):\n"
        "            return None\n"
        "    return first\n"
        "def carried(kx, ky):\n"
        "    tm = next(k.bundle for k in (kx, ky) if k.bundle is not None)\n"
        "    return Kind('vector', bundle=tm)\n"
        "def unified(kinds):\n"
        "    out = None\n"
        "    for k in kinds:\n"
        "        out = unify(out, k.bundle)\n"
        "    return Kind('vector', bundle=out)\n"
    )
    found = fixed_reference_sites({"central/objects/m.py": ast.parse(src)})
    assert found == {("central/objects/m.py", "one", "same_bundle"),
                     ("central/objects/m.py", "carried", "picked bundle=tm")}


# ===================================================================== #
# KS-10: the domain of a partial operation                                #
# ===================================================================== #


def partial_operations(W):
    """``{operation: (build(x) or None, the in-domain operand)}``; ``build`` makes the operation's
    node on one operand."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.core.expr import Integer, Power, Rational, Symbol
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    k = Symbol("k_exp")
    return {
        "inverse": (lambda b: Power(b, Integer(-1)), W["f"]),
        "square root": (lambda b: Power(b, Rational(1, 2)), W["f"]),
        "symbolic power": (lambda b: Power(b, k), W["f"]),
        "evaluation on two vectors": (lambda b: MultiEval(b, W["X"], W["Y"]), W["a2"]),
        "pairing with a vector": (lambda b: Pairing(b, W["X"]), W["om"]),
        "interior product by": (lambda b: Act(Interior(b), W["a2"]), W["X"]),
    }


def _outside(W):
    """values outside every listed operation's domain (each operation lists which apply)."""
    return {"1-form": W["om"], "vector": W["X"], "bivector": W["P2"], "E-section": W["u"], "2-form": W["a2"]}


#: (operation, operand) pairs that are IN the operation's domain (not judged as outside)
IN_DOMAIN = {
    ("evaluation on two vectors", "2-form"), ("pairing with a vector", "1-form"),
    ("interior product by", "vector"), ("interior product by", "bivector"),
}


def domain_hits():
    """``{(operation, operand): what}``: an operation applied outside its domain that is typed
    (``kind_of`` known) or closes ``x - x = 0`` / ``x + f = f + x``; and an in-domain twin that is
    not typed (``twin: <kind>``)."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Integer, Neg, Sum
    from jacopy.proof.result import prove

    W = rc.world()
    reg = W["reg"]
    eng = tangent_engine(registry=reg)
    out = {}
    for op, (build, inside) in sorted(partial_operations(W).items()):
        for name, b in sorted(_outside(W).items()):
            if (op, name) in IN_DOMAIN:
                continue
            x = build(b)
            k = kind_of(x, reg)
            closed = [g for g, (lhs, rhs) in (("x - x = 0", (Sum(x, Neg(x)), Integer(0))),
                                              ("x + f = f + x", (Sum(x, W["f"]), Sum(W["f"], x))))
                      if prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED"]
            if k.known or closed:
                out[(op, name)] = f"kind {k.kind}" + (f", CLOSED {closed}" if closed else "")
        tk = kind_of(build(inside), reg)
        if not tk.known:
            out[(op, "twin")] = f"twin: {tk.kind}"
    return out


ALLOWED_DOMAIN: dict = {}

_G4_6 = "pending: lane P, G4-6 (F25G4 K3a S-1: Power's typing contract and domain, only a scalar base)"
PENDING_DOMAIN = {
    **{(op, name): _G4_6 for op in ("inverse", "square root", "symbolic power")
       for name in ("1-form", "2-form", "E-section", "bivector", "vector")},
    **{(op, "twin"): "pending: lane P, T2a M-2 (f^(-1), f^(1/2), f^k of a function is a function)"
       for op in ("inverse", "square root", "symbolic power")},
}


def test_ks10_no_partial_operation_is_typed_outside_its_domain():
    _two_way(domain_hits(), ALLOWED_DOMAIN, PENDING_DOMAIN, "partial operations outside their domain")


def test_ks10_wrong_fix_a_pairing_of_two_vectors_typed_as_a_function_is_seen(monkeypatch):
    from jacopy.central.objects import kind as K

    original = K._kind_of_pairing

    def lax(expr, registry):
        a, b = K.kind_of(expr.alpha, registry), K.kind_of(expr.X, registry)
        if a.kind == b.kind == "vector":
            return K.FUNCTION  # the domain (a 1-form and a vector) not asked
        return original(expr, registry)

    monkeypatch.setattr(K, "_kind_of_pairing", lax)
    K.clear_kind_cache() if hasattr(K, "clear_kind_cache") else None
    hits = domain_hits()
    assert ("pairing with a vector", "vector") in hits, hits


# ===================================================================== #
# KS-11 / KS-3: a zero branch carries the main path's checks              #
# ===================================================================== #

_REFUSED = ("mismatch", "unknown")


def zero_twin_hits():
    """``{(class, edge, variant): outcome}`` over every typed catalogue node:

    * ``typed-zero (foreign|wrong)``: edge ``i`` holding a foreign-bundle / wrong-kind value is
      refused, but ``0·value`` there is typed (outcome: the kind);
    * ``numeral-0``: the numeral ``0`` in edge ``j`` gives a known kind whose bundle is not the
      node's, although another edge carries a bundle (outcome: ``"<node kind> -> <kind>"``)."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.expr import Integer, Product
    from jacopy.core.fields import edges, rebuild
    from jacopy.core.trust import same_bundle

    W = rc.world()
    reg = W["reg"]
    out = {}

    def typed(n, new):
        try:
            k = kind_of(rebuild(n, new), reg)
        except Exception:  # noqa: BLE001 - a constructor refusing the value is a refusal
            return None
        return None if k.kind in _REFUSED else k

    for name, n in sorted(rc.catalogue(W).items()):
        k0 = kind_of(n, reg)
        es = tuple(edges(n))
        if not es or not k0.known:
            continue
        kinds = [kind_of(e, reg) for e in es]
        for i, ke in enumerate(kinds):
            for variant, val in (("foreign", rc._foreign(ke, W)), ("wrong", rc._wrong(ke, W))):
                if val is None or typed(n, tuple(val if j == i else x for j, x in enumerate(es))) is not None:
                    continue
                kz = typed(n, tuple(Product(Integer(0), val) if j == i else x for j, x in enumerate(es)))
                if kz is not None:
                    out[(name, i, f"typed-zero {variant}")] = rc.show(kz)
        for j in range(len(es)):
            if k0.bundle is None or not any(ke.bundle is not None for m, ke in enumerate(kinds) if m != j):
                continue
            kz = typed(n, tuple(Integer(0) if m == j else x for m, x in enumerate(es)))
            if kz is not None and (kz.bundle is None or not same_bundle(kz.bundle, k0.bundle)):
                out[(name, j, "numeral-0")] = f"{rc.show(k0)} -> {rc.show(kz)}"
    return out


ALLOWED_ZERO_TWIN = {
    ("BracketApply", 0, "numeral-0"):
        "[0, X]_SN reads the numeral as the zero FUNCTION (a 0-vector, a slot of the multivector algebra): "
        "[f, X]_SN = -X(f) is a function; the zero function is a well-defined value",
    ("BracketApply", 1, "numeral-0"):
        "[X, 0]_SN reads the numeral as the zero FUNCTION (a 0-vector): [X, f]_SN = X(f) is a function",
}

_G4_17 = "pending: lane R, G4-17 (F25G4 K3e S-3: the Bourbaki quintet slots take every typed zero)"
_G4_12 = "pending: lane Z, G4-12 (F25G4 K3b S-4: a zero child before the type; ZERO is the computed kind's zero)"
PENDING_ZERO_TWIN = {
    ("SharpVF", 0, "typed-zero foreign"): "pending: lane Z, G4-3 (F25G4 K1 S-1: the zero branch of SharpVF.value_kind)",
    **{(c, e, f"typed-zero {v}"): _G4_17 for c, e in (("BD", 0), ("BIota", 1), ("BLieR", 1), ("BLieZ", 1))
       for v in ("foreign", "wrong")},
    **{("PhiSec", 0, f"typed-zero {v}"): _G4_17 for v in ("foreign", "wrong")},
    **{(c, e, "numeral-0"): _G4_17 for c, e in (("BIota", 1), ("BLieR", 1), ("BLieZ", 1))},
    **{(c, e, "numeral-0"): _G4_12 for c in ("Wedge", "TensorProduct", "Commutator") for e in (0, 1)},
    ("KoszulBracket", 0, "numeral-0"):
        "pending: lane Z, the zero rule (an untyped 0 is the zero of the slot's space: the bundle stays)",
    ("PartialEval", 0, "numeral-0"):
        "pending: lane Z, the zero rule (a zero head of a partial evaluation keeps the node's bundle; T's branch)",
}


def test_ks11_a_zero_carries_the_type_its_slot_refuses_or_keeps():
    _two_way(zero_twin_hits(), ALLOWED_ZERO_TWIN, PENDING_ZERO_TWIN, "zero twins")


def test_ks11_wrong_fix_a_zero_shortcut_before_the_pairing_type_is_seen(monkeypatch):
    # a zero branch that answers before the main path's checks: <0·b, X> is a function for any b
    from jacopy.central.objects import kind as K
    from jacopy.core.expr import Product

    original = K._kind_of_pairing

    def shortcut(expr, registry):
        for side in (expr.alpha, expr.X):
            if isinstance(side, Product) and side.children and getattr(side.children[0], "value", None) == 0:
                return K.FUNCTION
        return original(expr, registry)

    monkeypatch.setattr(K, "_kind_of_pairing", shortcut)
    hits = zero_twin_hits()
    assert any(k[0] == "Pairing" and k[2].startswith("typed-zero") for k in hits), hits


# ===================================================================== #
# R-17 / R-18 (F25G4 T1 drafts): one precondition, one predicate          #
# ===================================================================== #
#
# R-17 (the KS-9 sweep over the TM dimension flavours of every multi-operand node) is lane B's
# tests/test_ksag_f25_5b_bundle_unification.py::test_R17_sweep_* (one source; merge item: this module
# imports it once the branches meet). R-19 (the KS-7 conflict matrix) is lane D's, in
# tests/test_contract_root_classes.py::conflicting_declarations.

_NOT_A_PREDICATE = frozenset({None, "isinstance", "issubclass", "len", "getattr", "hasattr", "type", "str", "repr",
                              "any", "all", "tuple", "list", "set", "sorted", "bool", "int"})


def _raise_text(node):
    c = node.exc
    if isinstance(c, ast.Call) and c.args:
        a = c.args[0]
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            return a.value.strip()
        if isinstance(a, ast.JoinedStr):
            return "".join(v.value for v in a.values if isinstance(v, ast.Constant)).strip()
    return None


def precondition_predicates(trees=None):
    """``{error text: {(predicates the guarding test calls, file)}}`` for every ``if <test>: raise X("<text>")``
    whose text (its constant part) is at least 25 characters -- the same refusal stated by its words. A
    guard that calls no predicate (a comparison) counts as the empty predicate tuple."""
    trees = rc.parsed() if trees is None else trees
    out = {}
    for rel, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            preds = tuple(sorted({_name(c.func) for c in ast.walk(node.test) if isinstance(c, ast.Call)}
                                 - _NOT_A_PREDICATE))
            for st in node.body:
                text = _raise_text(st) if isinstance(st, ast.Raise) else None
                if text and len(text) >= 25:
                    out.setdefault(text, set()).add((preds, rel))
    return out


def split_preconditions(trees=None):
    """``{(error text, predicate tuple)}``: an error text stated after DIFFERENT predicates."""
    return {(text[:80], p) for text, sites in precondition_predicates(trees).items()
            if len({p for p, _ in sites}) > 1 for p, _ in sites}


_TWO_STEPS = ("one validation in two steps of one constructor (perm_canon DummyPairs): the TYPE check (_is_int, "
              "a JacoPyTypeError) then the VALUE check (in (None, 1, -1), a JacoPyValueError), one message")
ALLOWED_SPLIT_PRECONDITION = {
    ("metric must be None, +1 or -1, got", ()): _TWO_STEPS,
    ("metric must be None, +1 or -1, got", ("_is_int",)): _TWO_STEPS,
    ("was not constructed through its class: it has no sealed licence owner", ("rule_is_sealed",)):
        "licence_of judges a DeclaredRule only (its docstring: the firing gate handles every rule); the gate "
        "asks the same rule_is_sealed and widens it to library assumption rules -- one predicate, two scopes",
    ("was not constructed through its class: it has no sealed licence owner",
     ("effective_role", "is_library_rule", "rule_is_sealed")):
        "the firing gate's scope of the same rule_is_sealed question (see its twin entry)",
}
_T1_M1 = "pending: lane B, T1 M-1 (modified.py asks the trust identity, admissible.py the typing compatibility)"
PENDING_SPLIT_PRECONDITION = {
    ("the frame must live on the algebroid's bundle", ("_same_bundle_id",)): _T1_M1,
    ("the frame must live on the algebroid's bundle", ("_typing_same_bundle",)): _T1_M1,
}


def test_r18_one_refusal_text_is_one_predicate():
    _two_way(split_preconditions(), ALLOWED_SPLIT_PRECONDITION, PENDING_SPLIT_PRECONDITION, "split preconditions")


def test_r18_wrong_fix_a_second_predicate_for_one_refusal_is_seen():
    src = (
        "def a(x, y):\n    if not same_bundle(x, y):\n        raise ValueError('the frame must live on the bundle E')\n"
        "def b(x, y):\n    if x.name != y.name:\n        raise ValueError('the frame must live on the bundle E')\n"
    )
    found = split_preconditions({"m.py": ast.parse(src)})
    assert ("the frame must live on the bundle E", ("same_bundle",)) in found
