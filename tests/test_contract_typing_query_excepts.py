"""A typing query's failure is seen, not swallowed (K-SAG F25-4 T5, F25G3 T1 K-5 / R-16).

``test_contract_kind_hooks`` checks the ``except`` clauses of the typing itself and of the hooks; a
CONSUMER that calls a typing query (``kind_of``, ``typed_site``, ``goal_gate`` ...) inside a ``try``
whose handler catches every exception (``except Exception``, ``BaseException``, bare) turns a raising
library hook into a verdict or a default — the hook's error never turns a test red. Such a site must
be listed here with its reason (a documented engine boundary, a refusal that is the cautious side); a
new one is red, and so is a stale entry. Catching the documented signal only (``ValueError``,
``JacoPyError``) is not listed."""

from __future__ import annotations

import ast
import pathlib

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent

#: the typing queries a consumer asks
QUERIES = frozenset({
    "kind_of", "typed_site", "goal_gate", "entry_gate", "typed_node", "slot_fit", "is_ill_typed",
    "has_typing_contract", "typed_value", "zero_by_linearity", "undefined_goal", "check_goal", "untyped_goal",
    "value_kind",
})

BROAD = frozenset({"Exception", "BaseException", "<bare>"})

ALLOWED = {
    ("proof/result.py", "goal_gate"):
        "THE engine boundary of the prove gate (F25G2 K2 K-1), NARROWED (K-SAG F25-5 P): RecursionError and a "
        "documented JacoPyError are RESIDUAL naming them; the broad handler answers only an exception a CALLER's "
        "code took part in (result.raised_in_callers_code) and re-raises one raised by library code alone, so a "
        "library typing bug turns a test red (test_f25_5p_definedness)",
    ("algebra/commutator.py", "is_certified_derivation"):
        "refusal: an operator whose typing raises is not certified a derivation (the cautious side)",
    ("core/multi_eval.py", "_is_form"): "refusal: an untypable value is not certified a form (the cautious side)",
    ("core/multi_eval.py", "_kind_of_args"):
        "the constructor's DEFAULT slot kind when the arguments cannot be typed (the node's own typing then decides)",
    ("core/multi_eval.py", "head_signature"): "no signature for an untypable head: the caller's slot kind stands",
}


def _name(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def broad_sites(source: str, rel: str):
    """``{(rel, scope)}`` of every ``try`` whose body asks a typing query and whose handler is broad."""
    tree = ast.parse(source)
    out = set()

    def visit(node, scope):
        for ch in ast.iter_child_nodes(node):
            sc = scope + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else scope
            if isinstance(ch, ast.Try):
                calls = {_name(c.func) for b in ch.body for c in ast.walk(b) if isinstance(c, ast.Call)}
                if calls & QUERIES:
                    for h in ch.handlers:
                        if h.type is None:
                            names = {"<bare>"}
                        else:
                            names = {_name(x) for x in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type])}
                        if names & BROAD:
                            out.add((rel, ".".join(scope)))
            visit(ch, sc)

    visit(tree, [])
    return out


def _library_sites():
    out = set()
    for path in sorted(ROOT.rglob("*.py")):
        out |= broad_sites(path.read_text(encoding="utf-8"), str(path.relative_to(ROOT)))
    return out


def test_every_broad_except_around_a_typing_query_is_listed():
    sites = _library_sites()
    assert sites == set(ALLOWED), (sorted(sites - set(ALLOWED)), sorted(set(ALLOWED) - sites))


def test_wrong_fix_a_new_broad_except_is_seen():
    src = (
        "def consumer(x):\n"
        "    try:\n"
        "        return kind_of(x).known\n"
        "    except Exception:\n"
        "        return True\n"
        "def narrow(x):\n"
        "    try:\n"
        "        return kind_of(x).known\n"
        "    except ValueError:\n"
        "        return False\n"
    )
    assert broad_sites(src, "m.py") == {("m.py", "consumer")}
