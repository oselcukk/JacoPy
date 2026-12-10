"""A rule's decision never reads a display name (K-SAG F26 ADSIRA; I3 attack, finding K1).

The owner's binding rule: a verdict may not depend on a symbol's name; a result that
depends on a name is a defect and is fixed at the root. A display name is in several
nodes no part of the identity (``lie_bracket_vf(X, Y, name="A") == lie_bracket_vf(X, Y,
name="Z")``), so a rule that orders by the printed text (``_repr_inner()``) gives two
EQUAL expressions two different chains, and the name the caller picked changes the proof.

Two parts:

1. contracts: ``InteriorAnticommuteDefinition`` orders by THE structural order
   (``jacopy.core.order.precedes``), so equal terms get the same chain, and three name
   sets of one proof (one reversing the alphabetical order, one of meaningless names)
   give the same verdict, the same number of steps and the same chain read by role;
2. a ratchet (source scan): no decision path of a rule class (``matches``,
   ``_matches_shape``, ``_parts``, ``rewrite``, ``apply`` and what they call: methods
   through ``self``, module functions by name, transitively) reads a printed text
   (``_repr_inner()``, ``repr()``, ``str()``) or a display name (``custom_name``,
   ``_custom_name``), or sorts by one, outside a message (an f-string, a ``raise``, an
   exception or ``Verdict`` argument, a value bound to a message-like name). The
   remaining reads are listed in :data:`ALLOWED` with their reason (two-way). Like the
   other ratchets this guards against accidental regressions, not obfuscated spellings.
"""

from __future__ import annotations

import ast
import collections
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import lie_bracket_vf
from jacopy.central.objects import forms, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry

ROOT = pathlib.Path(jacopy.__file__).parent


def _i(v, x):
    return Act(Interior(v), x)


def _normalize(eng, expr, reg):
    from jacopy.central.objects.kind import typing_run
    from jacopy.proof.normalize import normalize

    with typing_run():
        return normalize(eng, expr, reg, record=True, rounds=6)


def _anticommute_engine(reg):
    from jacopy.packages.drinfeld.tilde_calculus import InteriorAnticommuteDefinition
    from jacopy.proof.expansion import ExpansionEngine

    return ExpansionEngine([InteriorAnticommuteDefinition()], registry=reg)


# --------------------------------------------------------------------------------------------------------- #
# 1. contracts                                                                                                #
# --------------------------------------------------------------------------------------------------------- #

@pytest.mark.parametrize("names", [("A", "Z"), (None, "A")])
def test_equal_terms_get_the_same_chain_whatever_their_display_names(names):
    # the I3 attack scenarios ic_takas (A / Z) and ic_takas_ham (default name / A)
    reg = PropertyRegistry()
    X, Y, W = vector_fields("X Y Q")
    (om,) = forms("ω", degree=2)
    V1, V2 = (lie_bracket_vf(X, Y, name=n) for n in names)
    a, b = _i(V1, _i(W, om)), _i(V2, _i(W, om))
    assert V1 == V2 and a == b and V1._repr_inner() != V2._repr_inner()
    eng = _anticommute_engine(reg)
    fired = [bool(_normalize(eng, t, reg).chain) for t in (a, b)]
    assert fired[0] == fired[1]
    nf = _normalize(eng, Sum(a, b), reg)
    swaps = [st for st in nf.chain if st.rule == eng.definitions[0].name]
    assert len(swaps) in (0, 2)  # both terms or neither: never one of two equal terms


#: one proof, three name sets that change DISPLAY names only (the identity is the same)
NAME_SETS = {"alpha": ("A", "B"), "reversed": ("B", "A"), "meaningless": ("qz7", "k_k")}


def _role(e, V, W, t):
    if e == V:
        return "V"
    if e == W:
        return "W"
    if e == t:
        return "t"
    if isinstance(e, Act) and isinstance(e.op, Interior):
        return f"i[{_role(e.op.vector, V, W, t)}]({_role(e.arg, V, W, t)})"
    if isinstance(e, Neg):
        return f"-({_role(e.arg, V, W, t)})"
    if e == Integer(0):
        return "0"
    kids = getattr(e, "children", ())
    return f"{type(e).__name__}(" + ", ".join(_role(k, V, W, t) for k in kids) + ")"


def _steps(chain, V, W, t):
    out = []
    for st in chain:
        out.append((st.rule, _role(st.before, V, W, t), _role(st.after, V, W, t)))
        out.extend(_steps(st.children, V, W, t))
    return out


def _natural(names):
    from jacopy.proof.result import prove

    nv, nw = names
    reg = PropertyRegistry()
    X, Y, Z = vector_fields("X Y Z")
    (t,) = forms("t", degree=3)
    V, W = lie_bracket_vf(X, Y, name=nv), lie_bracket_vf(X, Z, name=nw)
    eng = _anticommute_engine(reg)
    res = prove(_i(V, _i(W, t)), Neg(_i(W, _i(V, t))), engine=eng, registry=reg)
    chain = list(res.chain)
    nf = _normalize(eng, _i(V, _i(W, t)), reg)
    return res.status, len(chain), _steps(chain, V, W, t), _role(nf.expr, V, W, t), len(nf.chain)


def test_three_display_name_sets_give_one_verdict_one_step_count_one_chain():
    runs = {k: _natural(v) for k, v in NAME_SETS.items()}
    assert {r[0] for r in runs.values()} == {"CLOSED"}
    assert len({r[1] for r in runs.values()}) == 1  # one number of steps
    assert len({repr(r[2]) for r in runs.values()}) == 1  # one chain, read by role
    assert len({(r[3], r[4]) for r in runs.values()}) == 1  # one normal form of the single term


def test_the_sharp_subscript_still_goes_outermost():
    # the structural priority of the rule stays: a NambuSharpVF subscript is moved outside
    from jacopy.packages.drinfeld.tilde_calculus import InteriorAnticommuteDefinition
    from jacopy.packages.poisson.nambu import nambu_structure

    N = nambu_structure("Π", p=1)
    (W,) = vector_fields("W")
    (a,) = forms("a", degree=1)
    (t,) = forms("t", degree=3)
    S = N.sharp_vf(a)
    rule = InteriorAnticommuteDefinition()
    parts = rule._parts(_i(W, _i(S, t)))
    assert parts is not None and parts[1] is W and parts[2] == S
    assert rule._parts(_i(S, _i(W, t))) is None


# --------------------------------------------------------------------------------------------------------- #
# 2. ratchet                                                                                                  #
# --------------------------------------------------------------------------------------------------------- #

ENTRIES = frozenset({"matches", "_matches_shape", "_parts", "rewrite", "apply"})
TEXT_CALLS = frozenset({"_repr_inner", "repr", "str"})
DISPLAY_ATTRS = frozenset({"custom_name", "_custom_name"})
MESSAGE_WORDS = ("message", "msg", "reason", "why", "text", "statement", "label", "detail", "note", "explain",
                 "desc", "title", "show", "display", "hint")
MESSAGE_CALLS = frozenset({"Verdict", "warn", "print", "join", "format"})

#: (file, function, source of the read) -> reason. Each read is a name / text, never an order or a choice
#: between equal expressions.
ALLOWED = {
    ("core/fresh.py", "atom_name", "node._repr_inner()"):
        "THE fresh-name service: a new bound label avoids every name the reader sees (display names included); "
        "the output differs only by a bound label (alpha-equal, ==)",
    ("algorithms/symmetry_canon.py", "_general", "str(exc)"):
        "the library's own budget error is recognized by its message (no expression text)",
    ("central/objects/kind.py", "slot_fit", "str(_fits(k, want, degree))"):
        "the value of THE slot judgment (an enum) as its string, no expression text",
    ("central/objects/signature.py", "_describe", "repr(_kinds().kind_degree(k))"):
        "the signature shadow's log and statistics only (the typing returns the legacy kind either way)",
    ("central/objects/signature.py", "_describe", "repr(bundle)"):
        "the signature shadow's log and statistics only",
    ("central/objects/signature.py", "_describe", "repr(k.signature or k.sym_signature)"):
        "the signature shadow's log and statistics only",
    ("central/objects/signature.py", "_describe", "repr(sorted(map(repr, k.parts)))"):
        "the signature shadow's log and statistics only",
    ("central/objects/signature.py", "_describe", "map(repr, k.parts)"):
        "the signature shadow's log and statistics only",
    ("central/objects/signature.py", "shadow_act", "repr(expr)"):
        "the signature shadow's log entry only",
    ("packages/generalized/courant_axioms.py", "prove_d_pairing_formula", "f._repr_inner()"):
        "the cited theorem's name and statement text",
    ("packages/generalized/courant_axioms.py", "prove_d_pairing_formula", "y._repr_inner()"):
        "the cited theorem's name and statement text",
    ("proof/kernel/power_domain.py", "power_domain", "b._repr_inner()"):
        "the text of the recorded condition (``b > 0: …``), paired with its subject power",
    ("proof/kernel/power_domain.py", "power_domain", "p._repr_inner()"):
        "the text of the recorded condition, paired with its subject power",
    ("proof/kernel/power_domain.py", "power_domain", "e._repr_inner()"):
        "the text of the recorded condition, paired with its subject power",
}


def _modules(root=ROOT):
    mods = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root.parent).with_suffix("")
        name = ".".join(rel.parts)
        if name.endswith(".__init__"):
            name = name[: -len(".__init__")]
        mods[name] = (p.relative_to(root).as_posix(), ast.parse(p.read_text(encoding="utf-8")))
    return mods


def _index(mods):
    funcs, classes, imports = {}, {}, {}
    for m, (_f, tree) in mods.items():
        imp = imports.setdefault(m, {})
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 and n.module.startswith("jacopy"):
                for a in n.names:
                    imp[a.asname or a.name] = (n.module, a.name)
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs[(m, n.name)] = n
            elif isinstance(n, ast.ClassDef):
                classes[(m, n.name)] = n
    return funcs, classes, imports


def _methods(m, cls, classes, imports, seen=None):
    seen = seen if seen is not None else set()
    if (m, cls.name) in seen:
        return {}
    seen.add((m, cls.name))
    out = {}
    for b in cls.bases:
        bn = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else None)
        key = (m, bn) if (m, bn) in classes else imports.get(m, {}).get(bn)
        if key in classes:
            out.update(_methods(key[0], classes[key], classes, imports, seen))
    for n in cls.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[n.name] = (m, n)
    return out


def _in_message(node, fnode):
    par = {}
    for n in ast.walk(fnode):
        for c in ast.iter_child_nodes(n):
            par[c] = n
    cur = node
    while cur is not None and cur is not fnode:
        if isinstance(cur, (ast.JoinedStr, ast.Raise)):
            return True
        if isinstance(cur, ast.Call):
            fn = cur.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name.endswith(("Error", "Exception", "Warning")) or name in MESSAGE_CALLS:
                return True
        if isinstance(cur, ast.keyword) and cur.arg and any(w in cur.arg.lower() for w in MESSAGE_WORDS):
            return True
        if isinstance(cur, (ast.Assign, ast.AnnAssign)):
            for t in (cur.targets if isinstance(cur, ast.Assign) else [cur.target]):
                for x in ast.walk(t):
                    ident = x.id if isinstance(x, ast.Name) else (x.attr if isinstance(x, ast.Attribute) else "")
                    if ident and any(w in ident.lower() for w in MESSAGE_WORDS):
                        return True
            return False
        if isinstance(cur, (ast.Return, ast.If, ast.Compare, ast.BoolOp, ast.While, ast.Assert)):
            return False
        cur = par.get(cur)
    return False


def _reads(fnode):
    """Name / text reads of ``fnode`` outside a message: (node, source)."""
    for n in ast.walk(fnode):
        hit = False
        if isinstance(n, ast.Call):
            fn = n.func
            if isinstance(fn, ast.Attribute) and fn.attr == "_repr_inner":
                hit = True
            elif isinstance(fn, ast.Name) and fn.id in TEXT_CALLS and n.args:
                hit = True
            elif isinstance(fn, ast.Name) and fn.id == "map" and n.args and isinstance(n.args[0], ast.Name) \
                    and n.args[0].id in TEXT_CALLS:
                hit = True
            elif (isinstance(fn, ast.Name) and fn.id in ("sorted", "min", "max")) or \
                    (isinstance(fn, ast.Attribute) and fn.attr == "sort"):
                for kw in n.keywords:
                    if kw.arg == "key" and isinstance(kw.value, ast.Name) and kw.value.id in TEXT_CALLS:
                        hit = True
        elif isinstance(n, ast.Attribute) and n.attr in DISPLAY_ATTRS:
            hit = not (isinstance(n.value, ast.Name) and n.value.id == "self")
        if hit and not _in_message(n, fnode):
            yield n, ast.unparse(n)


def scan(root=ROOT):
    """Every (file, function, source) of a name / text read on a rule's decision path."""
    mods = _modules(root)
    funcs, classes, imports = _index(mods)
    found = {}
    for (m, cn), cls in sorted(classes.items()):
        own = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if not own & ENTRIES:
            continue
        meths = _methods(m, cls, classes, imports)
        # breadth first: every function is read at its least depth (a deterministic walk)
        todo = collections.deque(("method", name, 0) for name in sorted(own & ENTRIES))
        seen = set()
        while todo:
            kind, ref, depth = todo.popleft()
            if kind == "method":
                if ref not in meths:
                    continue
                fm, fnode = meths[ref]
                ident = (fm, cn, ref)
            else:
                fm, fnode = ref[0], funcs[ref]
                ident = ref
            if ident in seen:
                continue
            seen.add(ident)
            for _n, src in _reads(fnode):
                found.setdefault((mods[fm][0], fnode.name, src), f"{m}.{cn}")
            if depth >= 4:
                continue
            for n in ast.walk(fnode):
                if not isinstance(n, ast.Call):
                    continue
                fn = n.func
                if kind == "method" and isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) \
                        and fn.value.id == "self":
                    todo.append(("method", fn.attr, depth + 1))
                elif isinstance(fn, ast.Name):
                    target = (fm, fn.id) if (fm, fn.id) in funcs else imports.get(fm, {}).get(fn.id)
                    if target in funcs:
                        todo.append(("function", target, depth + 1))
    return found


def test_no_rule_decision_reads_a_display_name_or_a_printed_text():
    found = scan()
    unlisted = {k: v for k, v in found.items() if k not in ALLOWED}
    assert not unlisted, "name / text read on a rule's decision path (use jacopy.core.order): " + repr(unlisted)


def test_every_allowance_is_still_used():
    found = scan()
    stale = sorted(k for k in ALLOWED if k not in found)
    assert not stale, f"allowances no longer found (remove them): {stale}"


WRONG = '''
from jacopy.proof.expansion import Definition


def _order(v):
    return v._repr_inner()


class R(Definition):
    def _parts(self, expr):
        if _order(expr.a) > _order(expr.b):
            return expr
        return None

    def matches(self, expr):
        return self._parts(expr) is not None and expr.op.custom_name is None

    def rewrite(self, expr):
        if not self.matches(expr):
            raise ValueError(f"no match at {expr._repr_inner()}")
        return sorted(expr.args, key=repr)
'''


def test_wrong_fix_the_scan_sees_an_order_by_the_printed_text(tmp_path):
    pkg = tmp_path / "jacopy"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "wrong.py").write_text(WRONG)
    found = scan(pkg)
    srcs = {k[2] for k in found}
    assert "v._repr_inner()" in srcs  # through a module helper
    assert "expr.op.custom_name" in srcs
    assert "sorted(expr.args, key=repr)" in srcs
    assert "expr._repr_inner()" not in srcs  # the message is not a decision
