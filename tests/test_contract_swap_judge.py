"""ONE judge of a factor swap (K-SAG F26-T T0 gate r3, ruling 1b).

Every code path that trades two factors of a product takes the product's reading from THE type judge
(:func:`jacopy.central.objects.kind.signed_swap_reading`, through THE order judgment
:func:`jacopy.central.calculus.scalars.order_judgment`); none decides by a look at the factors of its own.

Two-way ratchet, no allow list:

* **Statically.** A verdict that admits a SIGNED swap (the codes ``anticommute``, ``koszul``) is built only after
  the function building it asked THE type judge's reading (an earlier call of ``signed_swap_reading`` in the same
  function); there is at least one such site, and each is THE order judgment or its typing step. The factor
  classes of a product are THE type judge's (``kind.product_factor_class``): no library module but ``kind.py``
  defines a function of that role.
* **At runtime.** Over a corpus of factor pairs (operators the library knows, abstract derivation atoms, forms
  of each parity, functions, vector fields) under each declaration (``AntiCommuting``, ``GradedCommutative``,
  none), the entries that reorder a product (the product sort, the simplifier) are run; a result that trades two
  non-constant factors holding an operator must rest on THE type judge's reading of that pair, asked during the
  run and not ``composition`` (two values traded by the wedge's own graded symmetry are the graded reading
  itself). A swap path that does not ask is red (the mutant below); a reading that admits a composition is red.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Derivation
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Neg, Product
from jacopy.core.properties import AntiCommuting, GradedCommutative
from jacopy.core.registry import PropertyRegistry

ROOT = pathlib.Path(jacopy.__file__).parent
SIGNED_CODES = {"anticommute", "koszul"}


# ---------------------------------------------------------------- the reading's truth table


def _atoms():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    (X,) = vector_fields("X")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    return reg, dict(d=CARTAN_TM.d, iX=Interior(X), lie=CARTAN_TM.lie(X), X=X, D1=Derivation("D1", 1),
                     E1=Derivation("E1", 1), a=a, b=b, w=w, f2=f2)


_OPERATORS = {"d", "iX", "lie", "X"}
_ABSTRACT = {"D1", "E1"}


def _expected(x, y):
    """Ruling 1: two non-operators — graded; two abstract derivation atoms — derivations; else composition."""
    ops = _OPERATORS | _ABSTRACT
    if x not in ops and y not in ops:
        return "graded"
    if x in _ABSTRACT and y in _ABSTRACT:
        return "derivations"
    return "composition"


def test_the_type_judges_reading_follows_ruling_1():
    from jacopy.central.objects.kind import signed_swap_reading

    reg, at = _atoms()
    for x, y in itertools.product(at, repeat=2):
        assert signed_swap_reading(at[x], at[y], reg) == _expected(x, y), (x, y)


# ---------------------------------------------------------------- statically


def _functions():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield rel, fn


def _signed_verdict_sites(fn):
    """Lines of ``fn`` building a ``Verdict(<status>, "<signed code>")``."""
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "Verdict":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value in SIGNED_CODES:
                out.append(node.lineno)
    return out


def _reading_calls(fn):
    return [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", None)) == "signed_swap_reading"]


def _unread_signed_sites(functions):
    bad, sites = [], []
    for rel, fn in functions:
        lines = _signed_verdict_sites(fn)
        if not lines:
            continue
        sites.append((rel, fn.name))
        asked = _reading_calls(fn)
        for line in lines:
            if not any(a < line for a in asked):
                bad.append((rel, fn.name, line))
    return bad, sites


def test_every_signed_swap_verdict_rests_on_the_type_judges_reading():
    bad, sites = _unread_signed_sites(_functions())
    assert bad == [], bad
    # non-vacuous, and only THE order judgment builds one
    assert {s for s in sites} == {("central/calculus/scalars.py", "order_judgment"),
                                  ("central/calculus/scalars.py", "_order_by_typing")}, sites


@pytest.mark.parametrize("name", ["order_judgment", "_order_by_typing"])
def test_wrong_fix_a_signed_verdict_without_the_reading_is_red(name):
    """WRONG-FIX: the judgment's source with its reading removed (the r2 code) is red."""
    from jacopy.central.calculus import scalars

    src = inspect.getsource(getattr(scalars, name))
    mutant = src.replace("signed_swap_reading(a, b, registry)", "'graded'")
    assert mutant != src
    fn = ast.parse(mutant).body[0]
    bad, _ = _unread_signed_sites([("central/calculus/scalars.py", fn)])
    assert bad, name


def test_wrong_fix_a_new_signed_swap_source_elsewhere_is_red():
    src = ("def sort_my_way(a, b, registry):\n"
           "    if registry.has(a, AntiCommuting) and registry.has(b, AntiCommuting):\n"
           "        return Verdict(Status.DEFINED, 'anticommute'), -1\n")
    bad, _ = _unread_signed_sites([("algorithms/sort_product.py", ast.parse(src).body[0])])
    assert bad


def test_the_factor_classes_are_the_type_judges_only():
    """No library module but kind.py defines a product-factor classifier (the retired ``sort_product._swap_class``
    looked at the factors itself): a function returning the class literals ``"op"`` and ``"value"`` both."""
    owners = []
    for rel, fn in _functions():
        literals = {n.value.value for n in ast.walk(fn) if isinstance(n, ast.Return)
                    and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)}
        if {"op", "value"} <= literals:
            owners.append((rel, fn.name))
    assert owners == [("central/objects/kind.py", "product_factor_class")], owners


# ---------------------------------------------------------------- at runtime


def _entries(reg):
    """The entries that reorder a PRODUCT (a composition where an operator stands). A ``Wedge`` is graded by its
    own class (``Wedge.slot_symmetry``: no composition reading) and its declared factors go to the same order
    judgment (``order_sorted_factors``)."""
    import sys

    from jacopy.algorithms.simplify import simplify

    sort_product = sys.modules["jacopy.algorithms.sort_product"].sort_product

    def via_sort(x, y):
        out, sign = sort_product(Product(x, y), reg)
        return out

    def via_simplify(x, y):
        return simplify(Product(x, y), registry=reg)

    return {"sort_product": via_sort, "simplify": via_simplify}


def _traded(out, x, y) -> bool:
    """Does ``out`` hold ``y`` before ``x`` (the two factors traded places)?"""
    while isinstance(out, Neg):
        out = out.arg
    kids = getattr(out, "children", ())
    return len(kids) == 2 and kids[0] == y and kids[1] == x and x != y


def _run_corpus(monkeypatch):
    import jacopy.central.objects.kind as K_

    asked = []
    real = K_.signed_swap_reading

    def spy(a, b, registry=None):
        r = real(a, b, registry)
        asked.append((a, b, r))
        return r

    monkeypatch.setattr(K_, "signed_swap_reading", spy)
    bad = []
    for prop in (AntiCommuting, GradedCommutative, None):
        reg, at = _atoms()
        if prop is not None:
            for name, e in at.items():
                try:
                    reg.declare(e, prop())
                except Exception:  # noqa: BLE001 - a declaration the guards refuse (an even form AC) is not made
                    pass
        for (nx, x), (ny, y) in itertools.product(at.items(), repeat=2):
            for label, entry in _entries(reg).items():
                del asked[:]
                try:
                    out = entry(x, y)
                except Exception:  # noqa: BLE001 - an entry that refuses the pair moves nothing
                    continue
                if not _traded(out, x, y) or nx == "f2" or ny == "f2":
                    continue
                readings = [r for a, b, r in asked if {id(a), id(b)} == {id(x), id(y)}]
                # a pair of two VALUES traded without the question (the wedge's own graded symmetry, the
                # typing's fast path of order_permits_permutation) is the graded reading itself; a pair holding
                # an operator must have been asked, and never read a composition
                if "composition" in readings or (not readings and real(x, y, reg) != "graded"):
                    bad.append((label, getattr(prop, "__name__", None), nx, ny, readings))
    return bad


def test_every_swap_entry_rests_on_the_type_judges_reading(monkeypatch):
    assert _run_corpus(monkeypatch) == []


def test_wrong_fix_a_swap_path_that_does_not_ask_is_red(monkeypatch):
    """WRONG-FIX: the product sort's swap decided by the declarations alone (no order judgment, no reading)."""
    import sys

    from jacopy.core.symbolic_degree import Degree

    SP = sys.modules["jacopy.algorithms.sort_product"]

    def judgeless(a, b, registry, constants=None):
        if registry.has(a, AntiCommuting) and registry.has(b, AntiCommuting):
            return True, Degree.const(1)
        return False, Degree.const(0)

    monkeypatch.setattr(SP, "_swap_behavior", judgeless)
    assert _run_corpus(monkeypatch) != []
