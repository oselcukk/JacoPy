"""K-SAG F26 C (K4 K-2, T1 K-3; R-23): a library helper that mints an auxiliary object in a caller's
registry names it with ``fresh_unclaimed_name(..., make=...)`` — the atom the name becomes is tested
against the registry's class and predicate declarations too (a predicate can answer for a NAME:
``name.startswith("h")``). A ``fresh_name`` / ``fresh_unclaimed_name`` call without ``make=`` is listed
here with its reason, or the ratchet is red (two-way)."""

import ast
import os

import jacopy
from jacopy.core.expr import Symbol
from jacopy.core.properties import Closed
from jacopy.core.registry import PropertyRegistry

ROOT = os.path.dirname(os.path.abspath(jacopy.__file__))

_BOUND = "a bound / dummy variable's name: no object is declared in a registry under it"
#: (file, enclosing function, callee) -> reason
ALLOWED_WITHOUT_MAKE = {
    ("core/binding.py", "fresh_var", "fresh_name"): _BOUND,
    ("core/binding.py", "binder_label", "fresh_name"): _BOUND,
    ("core/fresh.py", "fresh_names", "fresh_name"): "the plural form of fresh_name itself",
    ("packages/metric_affine/decomposition.py", "_fresh_label", "fresh_name"): _BOUND,
}


def _calls_without_make():
    found = set()
    for dirpath, _, files in os.walk(ROOT):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            tree = ast.parse(open(path, encoding="utf-8").read())
            for scope in ast.walk(tree):
                if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for node in ast.walk(scope):
                    if not isinstance(node, ast.Call):
                        continue
                    f = node.func
                    name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                    if name not in ("fresh_name", "fresh_unclaimed_name"):
                        continue
                    if any(k.arg == "make" for k in node.keywords):
                        continue
                    found.add((rel, scope.name, name))
    return found


def test_ratchet_every_minted_name_is_made_or_listed():
    found = _calls_without_make()
    assert found == set(ALLOWED_WITHOUT_MAKE), (sorted(found - set(ALLOWED_WITHOUT_MAKE)),
                                                sorted(set(ALLOWED_WITHOUT_MAKE) - found))


def test_the_drinfeld_probe_avoids_a_predicate_declared_name():
    from jacopy.packages.drinfeld.examples import _probe

    reg = PropertyRegistry()
    # a name-claiming predicate declaration (an order declaration is never made by a predicate, E-FIX-3)
    reg.declare_for_predicate(lambda e: isinstance(e, Symbol) and getattr(e, "name", "").startswith("f"),
                              Closed())
    f = _probe(reg)
    assert not any(isinstance(p, Closed) for p in reg.all_for(f)), f


def test_wrong_fix_without_make_the_probe_is_claimed(monkeypatch):
    import jacopy.core.fresh as fresh

    real = fresh.fresh_unclaimed_name

    def no_make(*a, **kw):
        kw.pop("make", None)
        return real(*a, **kw)

    monkeypatch.setattr(fresh, "fresh_unclaimed_name", no_make)
    from jacopy.packages.drinfeld.examples import _probe

    reg = PropertyRegistry()
    reg.declare_for_predicate(lambda e: isinstance(e, Symbol) and getattr(e, "name", "").startswith("f"),
                              Closed())
    assert any(isinstance(p, Closed) for p in reg.all_for(_probe(reg)))
