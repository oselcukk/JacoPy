"""Kind hooks never hide a bug (K-SAG F25-T4, lead rule of 2026-10-29).

A library typing hook (``value_kind``, a calculus' ``form_degree`` / section test, the bracket's
``apply_degree``) that raises on typed operands is a bug: it must turn a test red, never become an
``unknown`` kind. Every ``except`` in THE type query (:mod:`jacopy.central.objects.kind`) and in the
library's typing hooks is listed here with the reason it is no such hiding (a documented protocol
signal, or a CALLER's code); the list is two-way. The anchor predator's typing raised on every call
and was silently untyped until this ratchet."""

from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent
KIND = ROOT / "central" / "objects" / "kind.py"
HOOKS = ("value_kind", "form_degree", "is_section_valued", "is_section", "apply_degree", "section_test")

#: (file, function, caught) -> reason
ALLOWED = {
    ("central/objects/kind.py", "_caller_safe_edges", "Exception"):
        "only a CALLER's class: a library node's edges are read without a guard (a raise propagates)",
    ("central/objects/kind.py", "_calc_form_degree", "ValueError"):
        "the calculus hook's documented 'undetermined' answer (BracketCalculus.form_degree raises ValueError)",
    ("central/objects/kind.py", "_calc_section", "ValueError"):
        "the section hook's documented 'cannot tell' answer; any other exception propagates",
    ("central/objects/kind.py", "_declared_function_valued", "Exception"):
        "a CALLER's function_valued callable (a declaration): a broken declaration certifies nothing",
    ("central/objects/kind.py", "_kind_of_bracket", "ValueError"):
        "the bracket's apply_degree protocol: ValueError = a symbolic degree, typed by Degree arithmetic below",
    ("central/objects/kind.py", "product_factor_class", "ValueError"):
        "wedge_factor_degree's documented refusal (no certified exterior degree): the factor is read as an "
        "operator, never a value (sort_product._swap_class moved into THE type judge, gate r3 ruling 1b)",
    ("central/objects/kind.py", "is_one_form_leg", "ValueError"):
        "degree_of's documented 'undetermined' answer (the leg is then no 1-form)",
    ("central/objects/kind.py", "_context_key", "(TypeError, AttributeError)"):
        "speed phase 2 item A: a registry that takes no weak reference or has no version gives no cache "
        "key (None), so the typing is computed afresh, never answered unknown",
    ("central/calculus/bracket_calculus.py", "form_degree", "ValueError"):
        "degree_of's documented 'undetermined' answer, then the caller's stated wedge_degree is read",
}


def _sites(source: str, rel: str, only_hooks: bool):
    out = set()
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if only_hooks and fn.name not in HOOKS:
            continue
        for h in ast.walk(fn):
            if isinstance(h, ast.ExceptHandler):
                out.add((rel, fn.name, ast.unparse(h.type) if h.type is not None else "bare"))
    return out


def scan():
    found = _sites(KIND.read_text(encoding="utf-8"), "central/objects/kind.py", only_hooks=False)
    for f in ROOT.rglob("*.py"):
        rel = str(f.relative_to(ROOT))
        if rel == "central/objects/kind.py":
            continue
        found |= _sites(f.read_text(encoding="utf-8"), rel, only_hooks=True)
    return found


def test_every_except_in_the_kind_hooks_is_listed_and_no_entry_is_stale():
    found = scan()
    assert found == set(ALLOWED), (sorted(found - set(ALLOWED)), sorted(set(ALLOWED) - found))


def test_every_entry_has_a_reason():
    assert all(isinstance(r, str) and len(r) > 30 for r in ALLOWED.values())


def test_the_scanner_sees_a_silent_except_in_a_hook():
    src = (
        "class N:\n"
        "    def value_kind(self, registry=None):\n"
        "        try:\n"
        "            return 1 / 0\n"
        "        except Exception:\n"
        "            return None\n"
    )
    assert _sites(src, "synthetic.py", only_hooks=True) == {("synthetic.py", "value_kind", "Exception")}


def _predator():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.operators import anchor_predator
    from jacopy.central.objects import Bundle

    E = algebroid("Eh", Bundle("Eh"), declare=("antisymmetric",))
    u, v = E.sections("u v")
    return anchor_predator(E, u, v)


def test_a_raising_library_typing_hook_is_red_not_unknown(monkeypatch):
    from jacopy.central.algebroid.operators import Predator
    from jacopy.central.objects.kind import kind_of

    P = _predator()
    assert kind_of(P).kind == "vector"  # the real hook types it

    def broken(self, registry=None):
        raise AttributeError("a bug in the hook")

    monkeypatch.setattr(Predator, "value_kind", broken)
    with pytest.raises(AttributeError):
        kind_of(_predator())


def test_a_hook_returning_no_kind_is_red(monkeypatch):
    from jacopy.central.algebroid.operators import Predator
    from jacopy.central.objects.kind import kind_of

    monkeypatch.setattr(Predator, "value_kind", lambda self, registry=None: "vector")
    with pytest.raises(TypeError):
        kind_of(_predator())
