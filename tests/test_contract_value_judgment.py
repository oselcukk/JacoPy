"""Ratchet: simplify is never stronger than prove (F25G T1 R-2, R-3; K2 S-2, T1 K-1, K3 S-4).

The canonical form treats a node as an element of a group — ``x − x → 0``,
``x^0 → 1`` — only through ONE judgment,
:func:`jacopy.algorithms.canonicalize.is_value`: the prove gate would let
``x = x`` run (:func:`jacopy.proof.result.goal_gate`). So a mismatch anywhere
below ``x`` (carried up by ``kind_of``), an undefined value, or a typed
library node that is untyped because an operand has no type, blocks the
cancellation exactly where the gate refuses the goal; a bare undeclared
symbol cancels (``T − T = 0``, the free algebra — lead decision).

* property: for a corpus of values (ill-typed, untyped, undefined, typed
  controls) inside the wrappers that carry a mismatch (``g·x``, ``x·g``,
  ``−x``, ``x + X``, ``x ∧ a``), ``simplify(x − x) == 0`` and
  ``simplify(x^0) == 1`` exactly when the gate admits ``x = x``;
* AST: the cancellation and the ``x^0`` fold ask ``is_value``; ``is_ill_typed``
  is ``kind_of(x).kind == "mismatch"`` (one mismatch predicate, R-3); outside
  ``kind.py`` a mismatch is read only to REFUSE, at listed sites;
* lead (b): ``⟨T, X⟩`` with ``T`` undeclared is no value — neither ``x − x``
  nor ``x^0`` closes on it (the gate keeps ``⟨T,X⟩ = ⟨T,X⟩`` RESIDUAL).
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.algorithms.simplify import simplify
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.kind import is_ill_typed, kind_of
from jacopy.central.objects.multivector import p_vectors
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum, Symbol
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.result import goal_gate, prove

ROOT = pathlib.Path(jacopy.__file__).parent


def _cast():
    from jacopy.packages.poisson.core import SharpVF

    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    (P,) = p_vectors("P", degree=2)
    (P3,) = p_vectors("P3", degree=3)
    T = Symbol("T")
    values = {
        "P#w (bivector on a 2-form)": SharpVF(P, w),
        "P3#a (3-vector on a 1-form)": SharpVF(P3, a),
        "<T,X> (T undeclared)": Pairing(T, X),
        "[T,X]_VF (T undeclared)": LieBracketVF(T, X),
        "0^(-1) (undefined)": Power(Integer(0), Integer(-1)),
        "X (control)": X,
        "P#a (control)": SharpVF(P, a),
        "T (bare undeclared symbol)": T,
        "X(g) (control)": Act(X, g),
    }
    return reg, g, X, a, values


def _wrappers(x, g, X, a, reg):
    out = {"x": x, "g*x": Product(g, x), "x*g": Product(x, g), "-x": Neg(x)}
    k = kind_of(x, reg)
    if k.kind == "vector":
        out["x+X"] = Sum(x, X)
    if k.kind in ("form", "vector", "multivector", "mismatch"):
        out["x^a"] = Wedge(x, a)
    return out


def _cases():
    reg, g, X, a, values = _cast()
    out = []
    for name, v in values.items():
        for wname, x in _wrappers(v, g, X, a, reg).items():
            out.append((f"{name} / {wname}", x))
    return out


@pytest.mark.parametrize("name,x", _cases(), ids=[c[0] for c in _cases()])
def test_simplify_cancels_exactly_what_the_gate_admits(name, x):
    reg = PropertyRegistry()
    functions("g", registry=reg)  # the same declarations as the cast
    admitted = goal_gate(x, x, reg) is None
    assert (simplify(Sum(x, Neg(x)), reg) == Integer(0)) == admitted, name
    assert (simplify(Power(x, Integer(0)), reg) == Integer(1)) == admitted, name


def test_the_corpus_has_both_answers():
    reg = PropertyRegistry()
    functions("g", registry=reg)
    answers = {goal_gate(x, x, reg) is None for _, x in _cases()}
    assert answers == {True, False}


def test_lead_b_an_untyped_pairing_never_closes():
    reg = PropertyRegistry()
    X, = vector_fields("X")
    T = Symbol("T")
    x = Pairing(T, X)
    eng = tangent_engine(registry=reg)
    assert prove(x, x, engine=eng, registry=reg).status == "RESIDUAL"  # reflexivity: the gate
    assert prove(Sum(x, Neg(x)), Integer(0), engine=eng, registry=reg).status != "CLOSED"
    assert simplify(Sum(x, Neg(x)), reg) != Integer(0)
    assert simplify(Power(x, Integer(0)), reg) != Integer(1)
    # the free algebra: a bare undeclared symbol cancels
    assert simplify(Sum(T, Neg(T)), reg) == Integer(0)


def test_one_mismatch_predicate():
    reg, g, X, a, values = _cast()
    for name, v in values.items():
        for wname, x in _wrappers(v, g, X, a, reg).items():
            assert is_ill_typed(x, reg) == (kind_of(x, reg).kind == "mismatch"), (name, wname)


def test_wrong_fix_cancelling_on_definedness_alone(monkeypatch):
    # the reading before F25G: a defined core cancels unless the node itself is a known mismatch
    import importlib

    from jacopy.proof.kernel.extensionality import is_defined

    C = importlib.import_module("jacopy.algorithms.canonicalize")

    monkeypatch.setattr(C, "_cancels", lambda core: is_defined(core))
    reg, g, X, a, values = _cast()
    x = Product(g, values["P#w (bivector on a 2-form)"])
    assert simplify(Sum(x, Neg(x)), reg) == Integer(0)  # the property above would fail


# --------------------------------------------------------------------- #
# AST                                                                    #
# --------------------------------------------------------------------- #


def _calls_in(func_name, rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
                    for n in ast.walk(node) if isinstance(n, ast.Call)}
    raise AssertionError(f"{func_name} not found in {rel}")


def test_the_cancellation_and_the_zero_power_ask_the_value_judgment():
    assert "_cancels" in _calls_in("like_terms_sum", "algorithms/canonicalize.py")
    assert "is_value" in _calls_in("_cancels", "algorithms/canonicalize.py")
    assert "is_value" in _calls_in("_canon_power", "algorithms/canonicalize.py")
    assert "goal_gate" in _calls_in("is_value", "algorithms/canonicalize.py")


_REFUSE = "reads a mismatch only to REFUSE (an error or an inert answer), never to accept"
#: (file, function) -> reason: a mismatch read outside kind.py
ALLOWED_MISMATCH_READS = {
    ("proof/result.py", "check_goal"): "THE goal typing: refuses the goal (INVALID)",
    ("algebra/derivation.py", "_degree_law"):
        "refuses: an ill-typed value has no degree (ValueError), one source with the type (K-SAG F25-5 P, K2 K-2)",
    ("proof/kernel/extensionality.py", "_zero_kind"):
        "refuses: a structural typed zero THE typing finds ill-typed is no zero (the single zero rule, K-SAG F25-5 P)",
    ("proof/kernel/power_domain.py", "power_domain"):
        "refuses: THE power definedness judgment leaves an ill-typed base to check_goal (UNRECOGNIZED, never "
        "DEFINED) and calls a non-scalar base or exponent no object (K-SAG F25-5 P, K3a S-1; F25-6 pilot P1 "
        "moved it here from extensionality._defined)",
    ("proof/judgment.py", "_judge_positive"):
        "refuses: an ill-typed or non-scalar value is not positive (the precondition of 0^e = 0 fails: no fold)",
    ("proof/validity.py", "_generators_fit"): _REFUSE,
    ("proof/kernel/extensionality.py", "derivation_signature"):
        "one judgment with the prove gate: a sum of nonzero operators THE typing refuses has no signature (refuses)",
    ("proof/validity.py", "_is_positive_form"): _REFUSE,
    ("central/objects/operand.py", "operand_verdict"): _REFUSE,
    ("research/sections.py", "accepts"): _REFUSE,
    # through THE mismatch predicate (F25G3 K4X-G A-5: the first scanner saw only the literal)
    ("algorithms/simplify.py", "_ill_typed"):
        "THE predicate, asked by _absorb to UNDO an absorption on an ill-typed node (the node stays as it is)",
    ("packages/generalized/bourbaki_precalculus.py", "value_part"):
        "an ill-typed value is the part 'other', which no Bourbaki slot takes (its verdict is _BAD): refuses",
}


#: kind.py's mismatch predicates and its MISMATCH value: reading any of them reads a mismatch
_PREDICATES = {"is_ill_typed", "_edge_mismatch"}


def _mismatch_reads(sources=None):
    """(file, function) of every READ of a mismatch outside kind.py: a comparison with the literal
    ``"mismatch"`` or with ``MISMATCH``, or a call / reference of THE predicate (``is_ill_typed``,
    ``_edge_mismatch``), through any import alias or attribute (F25G3 K4X-G A-5). Producing one
    (``return MISMATCH`` in a typing hook) is no read."""
    if sources is None:
        sources = [(str(p.relative_to(ROOT)), p.read_text(encoding="utf-8")) for p in sorted(ROOT.rglob("*.py"))]
    found = set()
    for rel, text in sources:
        if rel == "central/objects/kind.py":
            continue
        tree = ast.parse(text)
        preds, values = set(_PREDICATES), {"MISMATCH"}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                for a in n.names:
                    if a.asname and a.name in _PREDICATES:
                        preds.add(a.asname)
                    if a.asname and a.name == "MISMATCH":
                        values.add(a.asname)

        def named(n, names):
            return (isinstance(n, ast.Name) and n.id in names) or (isinstance(n, ast.Attribute) and n.attr in names)

        def visit(node, stack):
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) else stack
                hit = False
                if isinstance(ch, ast.Compare):
                    hit = any((isinstance(c, ast.Constant) and c.value == "mismatch") or named(c, values)
                              for c in ast.walk(ch))
                elif named(ch, preds) and isinstance(getattr(ch, "ctx", None), ast.Load):
                    hit = True
                if hit:
                    found.add((rel, st[-1] if st else "<module>"))
                visit(ch, st)

        visit(tree, [])
    return found


def test_wrong_fix_every_spelling_of_a_mismatch_read_is_seen():
    """A-5: the predicate (aliased or not, called or passed), the MISMATCH value in a comparison; a typing
    hook RETURNING MISMATCH is no read."""
    src = '''
from jacopy.central.objects import kind as K
from jacopy.central.objects.kind import MISMATCH, is_ill_typed as bad, kind_of

def a(x, r):
    return bad(x, r)

def b(x, r):
    return K.is_ill_typed(x, r)

def c(x, r):
    return kind_of(x, r) is MISMATCH

def d(xs, r):
    return [x for x in xs if K.kind_of(x, r) == K.MISMATCH]

def e(xs):
    return filter(bad, xs)

def hook(x, r):
    return MISMATCH
'''
    assert _mismatch_reads([("s.py", src)]) == {("s.py", n) for n in "abcde"}


def test_a_mismatch_is_read_outside_kind_only_to_refuse():
    found = _mismatch_reads()
    assert found == set(ALLOWED_MISMATCH_READS), (sorted(found - set(ALLOWED_MISMATCH_READS)),
                                                  sorted(set(ALLOWED_MISMATCH_READS) - found))
