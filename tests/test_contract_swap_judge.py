"""ONE judge of a factor swap (K-SAG F26-T T0 gate r3, ruling 1b; the AC step: order relations of operators).

Every code path that trades two factors of a product takes the product's reading from THE type judge
(:func:`jacopy.central.objects.kind.signed_swap_reading`, through THE order judgment
:func:`jacopy.central.calculus.scalars.order_judgment`); none decides by a look at the factors of its own. Two
operators (a composition) trade places only by an order RELATION of the two, read by ONE function
(:func:`jacopy.central.objects.kind.operator_relation`), asked by THE order judgment only.

Two-way ratchet, no allow list:

* **Statically.** A verdict that admits a SIGNED swap (the codes ``anticommute``, ``koszul``) is built only after
  the function building it asked THE type judge's reading (an earlier call of ``signed_swap_reading`` in the same
  function); there is at least one such site, and each is THE order judgment or its typing step. A verdict of an
  order relation (``anticommute``, ``commute`` in the function that asks the relation) is built only after the
  relation was asked. The relation store is read (a registry query naming ``OrderRelation``, the store's key
  ``_relation_key``) by ``kind.operator_relation`` alone, and ``operator_relation`` is called by THE order
  judgment alone. The factor classes of a product are THE type judge's (``kind.product_factor_class``): no library
  module but ``kind.py`` defines a function of that role.
* **At runtime.** Over a corpus of factor pairs (operators the library knows, abstract derivation atoms, forms
  of each parity, functions, vector fields) under each declaration (order relations of operators, none; the
  per-object ``GradedCommutative`` is removed, fix round 5), the entries that reorder a product (the product
  sort, the simplifier) are run; a result that trades two non-constant factors holding an operator must rest on THE type judge's reading of that
  pair, asked during the run; where the reading is ``composition`` the trade must rest on the relation of the
  pair, asked during the run and found (two values traded by the wedge's own graded symmetry are the graded
  reading itself). A swap path that does not ask is red (the mutant below); a relation read outside the judge is
  red.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import pathlib
import sys

import pytest

import jacopy
from jacopy.algebra.derivation import Derivation
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Neg, Product
from jacopy.core.order import structural_key
from jacopy.core.properties import AntiCommute, Commute
from jacopy.core.registry import PropertyRegistry

ROOT = pathlib.Path(jacopy.__file__).parent
SIGNED_CODES = {"anticommute", "koszul"}
RELATION_CODES = {"anticommute", "commute"}
#: the registry queries (a read of the store by property class)
QUERIES = {"get", "peek", "lookup", "lookup_all", "has", "hides", "_raw", "_cascade", "of", "holds"}


# ---------------------------------------------------------------- the reading's truth table


def _atoms():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    (X,) = vector_fields("X")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    return reg, dict(d=CARTAN_TM.d, iX=Interior(X), lie=CARTAN_TM.lie(X), X=X, D1=Derivation("D1", 1),
                     E1=Derivation("E1", 1), a=a, b=b, w=w, f2=f2)


_OPERATORS = {"d", "iX", "lie", "X", "D1", "E1"}


def _expected(x, y):
    """Two non-operators — graded; else composition (no declaration on one factor gives a composition a sign)."""
    if x not in _OPERATORS and y not in _OPERATORS:
        return "graded"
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
        owners = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for fn in node.body:
                    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        owners[id(fn)] = node.name
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield rel, fn, owners.get(id(fn))


def _name(fn, owner) -> str:
    return f"{owner}.{fn.name}" if owner else fn.name


def _verdict_sites(fn, codes):
    """Lines of ``fn`` building a ``Verdict(<status>, "<code>")`` with a code of ``codes``."""
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "Verdict":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value in codes:
                out.append(node.lineno)
    return out


def _signed_verdict_sites(fn):
    return _verdict_sites(fn, SIGNED_CODES)


def _calls(fn, name):
    return [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", None)) == name]


def _reading_calls(fn):
    return _calls(fn, "signed_swap_reading")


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
    bad, sites = _unread_signed_sites((rel, fn) for rel, fn, _ in _functions())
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


def test_wrong_fix_the_typing_step_without_the_reading_signs_a_composition(monkeypatch):
    """WRONG-FIX, by behaviour (gate r6 KY K-1, r7 KY K-1): the typing step tells a composition from a product
    of elements by the type judge's reading, and gives the Koszul sign to two graded VALUES only (named, not by
    exclusion). With a reading that calls every product graded, the reading's verdict for an abstract operator
    of degree 1 beside a 1-form changes (the reading is read), but no sign is given to the operator:
    ``D·a = −(a·D)`` stays open either way (no relation of D and a is stated); a sign given by exclusion would
    close it under that reading."""
    from jacopy.central.calculus import scalars
    from jacopy.central.objects import kind
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.proof.result import prove

    D, (a,) = Derivation("D", 1), forms("a", degree=1)

    def status():
        reg = PropertyRegistry()
        return prove(Product(D, a), Neg(Product(a, D)), engine=tangent_engine(registry=reg), registry=reg).status

    def code():
        return scalars._order_by_typing(D, a, PropertyRegistry())[0].code

    assert status() != "CLOSED" and code() == "order_operator"
    monkeypatch.setattr(kind, "signed_swap_reading", lambda x, y, registry=None: "graded")
    assert code() != "order_operator"
    assert status() != "CLOSED"


def test_wrong_fix_a_new_signed_swap_source_elsewhere_is_red():
    src = ("def sort_my_way(a, b, registry):\n"
           "    if registry.has(a, Graded) and registry.has(b, Graded):\n"
           "        return Verdict(Status.DEFINED, 'anticommute'), -1\n")
    bad, _ = _unread_signed_sites([("algorithms/sort_product.py", ast.parse(src).body[0])])
    assert bad


def _relation_reads(functions):
    """``(file, function)`` of every library function that reads the order-relation store: a registry query
    naming ``OrderRelation``, or the store's key ``_relation_key``, outside the registry itself (the store keeps
    its own entries: a declaration of the same pair is compared with the stored one there)."""
    out = set()
    for rel, fn, owner in functions:
        if rel == "core/registry.py":
            continue
        for n in ast.walk(fn):
            if not isinstance(n, ast.Call):
                continue
            called = getattr(n.func, "id", getattr(n.func, "attr", None))
            if called in QUERIES and any(isinstance(a, ast.Name) and a.id == "OrderRelation" for a in n.args):
                out.add((rel, _name(fn, owner)))
            if called == "_relation_key":
                out.add((rel, _name(fn, owner)))
    return out


def _relation_callers(functions):
    return {(rel, _name(fn, owner)) for rel, fn, owner in functions if _calls(fn, "operator_relation")}


_READER = {("central/objects/kind.py", "operator_relation")}
_CALLER = {("central/calculus/scalars.py", "order_judgment")}


def test_the_relation_store_has_one_reader_and_the_reader_one_caller():
    fns = list(_functions())
    assert _relation_reads(fns) == _READER
    assert _relation_callers(fns) == _CALLER


def test_every_relation_verdict_rests_on_the_relation():
    """In THE order judgment, a relation's verdict (``anticommute`` / ``commute``) is built after the relation was
    asked, and the relation only after the type judge's reading (a composition only: two values never ask it)."""
    from jacopy.central.calculus import scalars

    fn = ast.parse(inspect.getsource(scalars.order_judgment)).body[0]
    asked, read = _calls(fn, "operator_relation"), _reading_calls(fn)
    lines = _verdict_sites(fn, RELATION_CODES)
    assert lines and asked and read
    assert all(min(read) < min(asked) < line for line in lines), (read, asked, lines)


@pytest.mark.parametrize("src", [
    # a sort that reads the relation store itself (the design's rejected shape)
    "def swap_my_way(a, b, registry):\n"
    "    rel = registry.peek(registry._relation_key(a, b), OrderRelation)\n"
    "    return rel is not None\n",
    # a second caller of the one reader
    "def swap_my_way(a, b, registry):\n"
    "    return operator_relation(a, b, registry) is not None\n",
], ids=["store read outside the judge", "second caller of the reader"])
def test_wrong_fix_a_relation_read_outside_the_judge_is_red(src):
    fns = list(_functions()) + [("algorithms/sort_product.py", ast.parse(src).body[0], None)]
    assert _relation_reads(fns) != _READER or _relation_callers(fns) != _CALLER


def test_the_factor_classes_are_the_type_judges_only():
    """No library module but kind.py defines a product-factor classifier (the retired ``sort_product._swap_class``
    looked at the factors itself): a function returning the class literals ``"op"`` and ``"value"`` both."""
    owners = []
    for rel, fn, _ in _functions():
        literals = {n.value.value for n in ast.walk(fn) if isinstance(n, ast.Return)
                    and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)}
        if {"op", "value"} <= literals:
            owners.append((rel, fn.name))
    assert owners == [("central/objects/kind.py", "product_factor_class")], owners


# ---------------------------------------------------------------- at runtime


def _sort_product():
    return sys.modules["jacopy.algorithms.sort_product"].sort_product


def _entries(reg):
    """The entries that reorder a PRODUCT (a composition where an operator stands). A ``Wedge`` is graded by its
    own class (``Wedge.slot_symmetry``: no composition reading) and its declared factors go to the same order
    judgment (``order_sorted_factors``)."""
    from jacopy.algorithms.simplify import simplify

    sort_product = _sort_product()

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


def _declare_scenario(scenario, reg, at):
    """The caller's order relations of the operators the table accepts; or nothing."""
    if scenario == "relations":
        reg.declare(AntiCommute(at["D1"], at["E1"]))
        reg.declare(AntiCommute(at["D1"], at["D1"]))
        reg.declare(Commute(at["D1"], at["d"]))
        reg.declare(Commute(at["E1"], at["iX"]))


def _run_corpus(monkeypatch):
    import jacopy.central.objects.kind as K_

    asked, related = [], []
    real, real_relation = K_.signed_swap_reading, K_.operator_relation

    def spy(a, b, registry=None):
        r = real(a, b, registry)
        asked.append((a, b, r))
        return r

    def relation_spy(a, b, registry=None):
        r = real_relation(a, b, registry)
        related.append((a, b, r))
        return r

    monkeypatch.setattr(K_, "signed_swap_reading", spy)
    monkeypatch.setattr(K_, "operator_relation", relation_spy)
    bad = []
    for scenario in ("relations", None):
        reg, at = _atoms()
        _declare_scenario(scenario, reg, at)
        for (nx, x), (ny, y) in itertools.product(at.items(), repeat=2):
            for label, entry in _entries(reg).items():
                del asked[:]
                del related[:]
                try:
                    out = entry(x, y)
                except Exception:  # noqa: BLE001 - an entry that refuses the pair moves nothing
                    continue
                if not _traded(out, x, y) or nx == "f2" or ny == "f2":
                    continue
                pair = {id(x), id(y)}
                readings = [r for a, b, r in asked if {id(a), id(b)} == pair]
                relations = [r for a, b, r in related if {id(a), id(b)} == pair]
                # a pair of two VALUES traded without the question (the wedge's own graded symmetry, the
                # typing's fast path of order_permits_permutation) is the graded reading itself; a pair holding
                # an operator must have been asked, and a composition is traded only on the relation found for it
                if not readings and real(x, y, reg) != "graded":
                    bad.append((label, scenario, nx, ny, "unasked"))
                elif "composition" in readings and not any(r is not None for r in relations):
                    bad.append((label, scenario, nx, ny, "composition without its relation"))
    return bad


def test_every_swap_entry_rests_on_the_type_judges_reading(monkeypatch):
    assert _run_corpus(monkeypatch) == []


def test_the_corpus_trades_operators_by_their_relation():
    """Non-vacuous: under the relations the sort trades two abstract derivations (``E1·D1 → −D1·E1`` in THE
    structural order), and the same pair stays in place without them."""
    reg, at = _atoms()
    first, second = sorted((at["D1"], at["E1"]), key=structural_key)
    out, _ = _sort_product()(Product(second, first), reg)
    assert out == Product(second, first)
    _declare_scenario("relations", reg, at)
    out, sign = _sort_product()(Product(second, first), reg)
    assert out == Product(first, second) and sign.parity() == 1


def test_wrong_fix_a_swap_path_that_does_not_ask_is_red(monkeypatch):
    """WRONG-FIX: the product sort's swap decided by the relation store read directly (no order judgment, no
    reading, no relation judge) — the design's rejected shape (a swap that reads the relation itself)."""
    from jacopy.core.properties import OrderRelation
    from jacopy.core.symbolic_degree import Degree

    SP = sys.modules["jacopy.algorithms.sort_product"]

    def judgeless(a, b, registry, constants=None):
        rel = registry.peek(registry._relation_key(a, b), OrderRelation)  # noqa: SLF001 - the mutant
        if rel is not None:
            return True, Degree.const(0 if rel.sign > 0 else 1)
        return False, Degree.const(0)

    monkeypatch.setattr(SP, "_swap_behavior", judgeless)
    assert _run_corpus(monkeypatch) != []
