"""The definedness invariant (K-SAG F25, root 2), as an AST ratchet.

Folding a power to 1 (``x^0 = 1``, ``1^e = 1``, the natural expansion
``b^0``), cancelling ``x - x`` and the repeated-item zero of a slot symmetry
(``T(x, x) = 0``) DROP an operand: they are sound only for a DEFINED operand
(``0^(-1) - 0^(-1)``, ``(0^(-1))^0``, ``w(0^(-1)X, 0^(-1)X)`` are not 0 / 1).
The library decides definedness in ONE place,
``jacopy.proof.kernel.extensionality.is_defined`` (over every edge of a
node: ``core.fields.edges``), and the repeated-item zero in ONE place,
``jacopy.algorithms.symmetry_canon.canonical_slots`` (which asks
``zero_admitted``: defined and typed items).

The scan finds

* every branch that RETURNS ONE (the numeral 1 / ``One``) — a power fold —
  and requires it to ask ``is_defined`` in the branch or its test, or to be
  listed with its reason (an empty product, a numeral);
* every branch on THE symmetry zero sentinel (``r == ZERO``) that returns
  0, and requires its function to take ``r`` from ``canonical_slots`` /
  ``apply_view`` / ``canonicalize_by_symmetry`` (never from the purely
  combinatorial ``canonical_order``).

Two-way, like ``test_contract_zero_drop.py``. The property test over every
library node class and every edge is ``tests/test_definedness_judgment.py``.
"""

from __future__ import annotations

import ast
import pathlib

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent
EXEMPT_DIRS = ("display/", "oracle/")

#: ``is_value`` (canonicalize) asks THE prove gate, whose first question is is_defined (K-SAG F25G)
DEFINEDNESS = frozenset({"is_defined", "_is_defined", "_defined", "is_value"})
SYMMETRY_JUDGED = frozenset({"canonical_slots", "apply_view", "canonicalize_by_symmetry"})


def _name(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _is_one(n):
    if isinstance(n, ast.Name) and n.id in ("One", "_One"):
        return True
    return isinstance(n, ast.Call) and _name(n.func) in ("Integer", "_Int") and len(n.args) == 1 and \
        isinstance(n.args[0], ast.Constant) and n.args[0].value == 1


def _is_zero(n):
    if isinstance(n, ast.Name) and n.id in ("Zero",):
        return True
    return isinstance(n, ast.Call) and _name(n.func) in ("Integer", "_Int") and len(n.args) == 1 and \
        isinstance(n.args[0], ast.Constant) and n.args[0].value == 0


def _calls(node):
    return {_name(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}


def _returns(body):
    out, stack = [], list(body)
    while stack:
        st = stack.pop()
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(st, ast.Return):
            out.append(st)
        stack.extend(ast.iter_child_nodes(st))
    return out


def _sentinel_test(t):
    return any(isinstance(n, ast.Compare) and any(isinstance(x, ast.Name) and x.id == "ZERO"
                                                     for x in [n.left, *n.comparators]) for n in ast.walk(t))


def definedness_sites(source, rel):
    """(key, judged) for every power-fold and symmetry-zero site."""
    tree = ast.parse(source)
    out, counts = [], {}

    def add(scope, kind, judged):
        base = (rel, scope, kind)
        n = counts.get(base, 0)
        counts[base] = n + 1
        out.append(((rel, scope, kind if n == 0 else f"{kind} #{n + 1}"), judged))

    def visit(node, scope, fn, guards=frozenset()):
        for ch in ast.iter_child_nodes(node):
            sc, f, g = scope, fn, guards
            if isinstance(ch, ast.ClassDef):
                sc, g = scope + [ch.name], frozenset()
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sc, f, g = scope + [ch.name], ch, frozenset()
            if isinstance(ch, ast.If):
                rets = _returns(ch.body)
                if any(r.value is not None and _is_one(r.value) for r in rets):
                    # judged: asked in the branch's own test, in the branch itself, or in the test of an If
                    # enclosing it; never in its ELSE branch, which a fold in the body does not pass through
                    # (F25G3 K4X-G A-7)
                    asked = _calls(ch.test) | set().union(*(_calls(s) for s in ch.body)) | guards
                    add(".".join(scope), "fold to 1: " + ast.unparse(ch.test)[:90], bool(asked & DEFINEDNESS))
                if _sentinel_test(ch.test) and any(r.value is not None and _is_zero(r.value) for r in rets):
                    used = _calls(f) if f is not None else set()
                    add(".".join(scope), "symmetry zero: " + ast.unparse(ch.test)[:90],
                        bool(used & SYMMETRY_JUDGED) and "canonical_order" not in used)
            visit(ch, sc, f, (g | _calls(ch.test)) if isinstance(ch, ast.If) else g)

    visit(tree, [], None)
    return out


_EMPTY = "the EMPTY product is 1: no operand is folded"
_NUMERAL = "a numeral only: no expression operand is folded"

#: power-fold / symmetry-zero sites that do not ask the judgment, with their reason
ALLOWED = {
    ("algorithms/distribute.py", "_distribute_product", "fold to 1: not factors"): _EMPTY,
    ("algorithms/flatten.py", "_flatten_product", "fold to 1: not flat"): _EMPTY,
    ("core/expr.py", "Product.make", "fold to 1: not flat"): _EMPTY,
    ("core/wedge.py", "Wedge.make", "fold to 1: not flat"): _EMPTY + " (the wedge unit)",
    ("central/objects/frame.py", "kronecker_delta", "fold to 1: a == b"):
        "δ^a_a = 1 for two equal concrete frame LABELS (labels, not values: nothing undefined is folded)",
}


def _library_sites():
    out = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        if rel.startswith(EXEMPT_DIRS):
            continue
        out.extend(definedness_sites(path.read_text(encoding="utf-8"), rel))
    return out


def test_every_fold_and_symmetry_zero_asks_the_judgment_or_is_listed():
    unjudged = {key for key, judged in _library_sites() if not judged}
    assert unjudged == set(ALLOWED), (sorted(unjudged - set(ALLOWED)), sorted(set(ALLOWED) - unjudged))


def test_every_listed_site_has_a_reason():
    assert all(isinstance(r, str) and len(r) > 20 for r in ALLOWED.values())


def test_the_judged_sites_exist():
    judged = {key for key, j in _library_sites() if j}
    for site in (("algorithms/canonicalize.py", "_canon_power",
                  "fold to 1: n == 0 and is_value(base) and _power_defined_or_unknown(Power(base, exp))"),
                 ("algorithms/symmetry_canon.py", "apply_view", "symmetry zero: r == ZERO")):
        assert site in judged, (site, sorted(judged))


def test_canonical_slots_asks_zero_admitted():
    """THE repeated-item zero asks the definedness / typing judgment."""
    import inspect

    from jacopy.algorithms import symmetry_canon

    tree = ast.parse(inspect.getsource(symmetry_canon.canonical_slots))
    assert "zero_admitted" in _calls(tree)
    tree = ast.parse(inspect.getsource(symmetry_canon.zero_admitted))
    assert {"is_defined", "typed_value"} <= _calls(tree)


_SYNTHETIC = """
from jacopy.core.expr import One, Integer
from jacopy.algorithms.symmetry_canon import ZERO, canonical_order


def fold(base, exp):
    if exp.value == 0:
        return One
    return base


def repeated(items, sym):
    r = canonical_order(items, sym)
    if r == ZERO:
        return Integer(0)
    return r
"""


def test_wrong_fix_an_unjudged_fold_or_symmetry_zero_is_red():
    sites = dict(definedness_sites(_SYNTHETIC, "synthetic.py"))
    assert {k[1] for k, j in sites.items() if not j} == {"fold", "repeated"}, sites
    judged = _SYNTHETIC.replace("if exp.value == 0:", "if exp.value == 0 and is_defined(base):").replace(
        "canonical_order", "canonical_slots")
    sites = dict(definedness_sites(judged, "synthetic.py"))
    assert all(sites.values()), sites


def test_wrong_fix_a_judgment_in_the_else_branch_does_not_judge_the_fold():
    """A-7: the fold in the body is unjudged when only its ELSE branch asks; an enclosing test judges it."""
    src = (
        "def fold(base, exp):\n    if exp.value == 0:\n        return One\n    else:\n"
        "        return is_defined(base)\n\n"
        "def guarded(base, exp):\n    if is_defined(base):\n        if exp.value == 0:\n            return One\n"
        "    return base\n")
    sites = {k[1]: j for k, j in definedness_sites(src, "s.py")}
    assert sites == {"fold": False, "guarded": True}, sites
