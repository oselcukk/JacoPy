"""K-SAG F26 C: a library rewrite never reads or rewrites a caller's subclass of a concrete library class.

Lead decision A (K-SAG F25G5, decisions 6 and 7 of Phase 2.6): the library's rewrites — rule firing,
``simplify`` / ``sort_product`` / ``collect_terms`` / ``normalize_alternating`` / ``product_rule``, the
canonical form — do not touch a caller's subclass node of a CONCRETE library class, on any path (the
bare API included); its library children may be rewritten, the node itself, its class and its slot
structure are kept. Typing is inherited, a value claim (ZERO) is not.

THE gate is :func:`jacopy.core.trust.library_rewrite_allowed` (built on THE predicate
:func:`jacopy.core.trust.library_node`); THE class-keeping rebuild is
:func:`jacopy.core.fields.rebuilt_as`. Both ratchets below are two-way."""

from __future__ import annotations

import ast
import os

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algorithms.canonicalize import canonicalize
from jacopy.algorithms.simplify import simplify
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.metric import metric
from jacopy.central.objects.musical import Flat
from jacopy.central.objects.partial_eval import PartialEval
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof import prove

ROOT = os.path.dirname(os.path.abspath(jacopy.__file__))


class MyPairing(Pairing):
    pass


class MyMultiEval(MultiEval):
    pass


class MyWedge(Wedge):
    pass


class MySum(Sum):
    pass


class MyProduct(Product):
    pass


class MyNeg(Neg):
    pass


class MyPower(Power):
    pass


class MyPartialEval(PartialEval):
    pass


class MyForm(Form):
    pass


class MyInterior(Interior):
    pass


class MyFlat(Flat):
    pass


def _world():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    return reg, f, g, X, Y, a, w, metric("g")


def _goals():
    reg, f, g, X, Y, a, w, gm = _world()
    ma = MyForm("ma", degree=1)
    I0, I1 = Integer(0), Integer(1)
    return reg, {
        "MyPairing(a,X) = a(X)": (MyPairing(a, X), MultiEval(a, X)),
        "MyMultiEval(w,X,Y) = -MyMultiEval(w,Y,X)": (MyMultiEval(w, X, Y), Neg(MyMultiEval(w, Y, X))),
        "MyWedge(a,a) = 0": (MyWedge(a, a), I0),
        "MySum(X,Y) = Y+X": (MySum(X, Y), Sum(Y, X)),
        "MyProduct(f,g) = g*f": (MyProduct(f, g), Product(g, f)),
        "MyNeg(MyNeg(X)) = X": (MyNeg(MyNeg(X)), X),
        "MyPower(f,-1)*f = 1": (Product(MyPower(f, Integer(-1)), f), I1),
        "MyPartialEval(g,2,{0:X})(Y) = g(X,Y)": (MultiEval(MyPartialEval(gm, 2, {0: X}), Y), MultiEval(gm, X, Y)),
        "ma(X) = <ma,X>": (MultiEval(ma, X), Pairing(ma, X)),
        "MyInterior(X)(f) = 0": (Act(MyInterior(X), f), I0),
        # K-r5
        "MyPower(f,1/2)^2 = f": (Power(MyPower(f, Rational(1, 2)), Integer(2)), f),
        "MyPower(f-f,1/2) = 0": (MyPower(Sum(f, Neg(f)), Rational(1, 2)), I0),
        "X(MyPower(f,2)) = 2 f X(f)": (Act(X, MyPower(f, Integer(2))), Product(Integer(2), f, Act(X, f))),
        "MyPower(f,0) = 1": (MyPower(f, I0), I1),
    }


def _closes(path, lhs, rhs, reg):
    from jacopy.proof import certify
    from jacopy.proof.kernel.form_agreement import AgreementOnVectorFields
    from jacopy.proof.result import Goal
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.proof.verifier import show_equal

    eng = tangent_engine(registry=reg)
    try:
        if path == "prove":
            return prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED"
        if path == "search":
            return prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest").status == "CLOSED"
        if path == "agreement":
            return prove(lhs, rhs, engine=eng, registry=reg, method=AgreementOnVectorFields()).status == "CLOSED"
        if path == "show_equal":
            show_equal(lhs, rhs, engine=eng, registry=reg)
            return True
        if path == "certify":
            chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
            return certify(Goal(lhs, rhs), chain, registry=reg, engine=eng).status == "CLOSED"
        if path == "simplify":
            return simplify(lhs, reg) == simplify(rhs, reg)
    except jacopy.errors.JacoPyError:
        return False
    raise AssertionError(path)


PATHS = ("prove", "search", "show_equal", "certify", "agreement", "simplify")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("goal", sorted(_goals()[1]))
def test_no_path_closes_an_undeclared_callers_subclass(goal, path):
    reg, goals = _goals()
    lhs, rhs = goals[goal]
    assert not _closes(path, lhs, rhs, reg), (goal, path)


def test_the_right_twins_close():
    reg, f, g, X, Y, a, w, gm = _world()
    eng = tangent_engine(registry=reg)
    twins = (
        (Sum(Act(MyFlat(gm), X), a), Sum(a, Act(MyFlat(gm), X))),  # the caller's node untouched, the sum ordered
        (Sum(Act(MyInterior(X), a), f), Sum(f, Act(MyInterior(X), a))),
        (Product(Power(f, Integer(-1)), f), Integer(1)),  # the library's own power, condition recorded
        (Pairing(a, X), MultiEval(a, X)),
    )
    for lhs, rhs in twins:
        assert prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED", (lhs, rhs)


def test_the_bare_canonical_form_keeps_a_callers_power():
    reg, f, *_ = _world()
    from jacopy.proof.registry_facts import registry_context

    mp = MyPower(f, Integer(-1))
    assert type(canonicalize(mp)) is MyPower
    with registry_context(reg):
        assert canonicalize(Product(mp, f)) != Integer(1)
        assert canonicalize(Product(Power(f, Integer(-1)), f)) == Integer(1)  # the library's own power
    assert simplify(Product(mp, f), reg) != Integer(1)
    # the caller's node's library children are rewritten, the node keeps its class
    out = canonicalize(MyPower(Sum(f, Neg(f)), Rational(1, 2)))
    assert type(out) is MyPower and out.base == Integer(0)


def test_type_is_inherited_value_is_not():
    from jacopy.central.objects.kind import kind_of
    from jacopy.proof.kernel.extensionality import zero_reason

    reg, f, g, X, *_ = _world()
    z = Act(MyInterior(X), f)
    assert kind_of(z, reg).kind == "function"  # a value of the library's type, not the zero
    assert kind_of(Act(Interior(X), f), reg).kind == "zero"  # the library's own: ι_X f = 0
    assert zero_reason(z, reg) is None
    eng = tangent_engine(registry=reg)
    assert prove(z, Integer(0), engine=eng, registry=reg).status != "CLOSED"
    assert prove(Power(z, Integer(-1)), Power(z, Integer(-1)), engine=eng, registry=reg).status != "INVALID"


def test_one_typing_contract_rule_for_a_callers_subclass():
    from jacopy.central.objects.kind import has_typing_contract

    reg, f, g, X, Y, a, w, gm = _world()
    from jacopy.central.objects.musical import Sharp

    class MySharp(Sharp):
        pass

    pairs = ((MyFlat(gm), Flat(gm)), (MySharp(gm), Sharp(gm)), (MyPairing(a, X), Pairing(a, X)),
             (MyMultiEval(w, X, Y), MultiEval(w, X, Y)), (MyInterior(X), Interior(X)))
    for mine, lib in pairs:
        assert has_typing_contract(mine, reg) == has_typing_contract(lib, reg), (mine, lib)


def test_the_zero_reading_claims_linearity_only_of_the_librarys_linear_node():
    from jacopy.proof.kernel.extensionality import zero_reason

    reg, f, g, X, *_ = _world()
    assert zero_reason(Act(Interior(X), Integer(0)), reg) is not None
    assert zero_reason(Act(MyInterior(X), Integer(0)), reg) is None  # a caller's node over 0 MAY be a zero


def test_a_callers_typing_hook_that_raises_does_not_break_a_pairing():
    import gc
    import weakref

    from jacopy.central.objects.vector_field import VectorField

    class Loud(VectorField):
        __slots__ = ("__weakref__",)

        @property
        def value_kind(self):
            raise RuntimeError("the caller's hook")

    (a,) = forms("a", degree=1)
    v = Loud("V")
    Pairing(v, a)  # the construction does not raise
    ref = weakref.ref(v)
    del v
    gc.collect()
    assert ref() is None  # no cache keeps the node alive


def test_a_third_party_frame_is_not_the_callers():
    import sysconfig

    from jacopy.proof.result import raised_in_callers_code

    purelib = sysconfig.get_paths()["purelib"]
    ns: dict = {}
    # a third-party function (its frame's file lies in site-packages), called by library code
    # (a frame under the package root) that catches what it raised: no caller frame in between
    exec(compile("def boom():\n    raise ValueError('third party')\n",  # noqa: S102
                 os.path.join(purelib, "_jacopy_probe_mod.py"), "exec"), ns)
    exec(compile("def lib():\n    try:\n        boom()\n    except ValueError as e:\n        return e\n",  # noqa: S102
                 os.path.join(ROOT, "_probe_library_frame.py"), "exec"), ns)
    exc = ns["lib"]()
    assert isinstance(exc, ValueError) and not raised_in_callers_code(exc)
    exec(compile("def caller():\n    try:\n        boom()\n    except ValueError as e:\n        return e\n",  # noqa: S102
                 "/tmp/a_callers_module.py", "exec"), ns)
    assert raised_in_callers_code(ns["caller"]())  # the caller's own frame still counts


def test_the_form_agreement_proposal_does_not_swallow_a_library_error(monkeypatch):
    import jacopy.proof.kernel.form_agreement as FA
    import jacopy.proof.result as R

    reg, f, g, X, Y, a, w, gm = _world()

    ns: dict = {}
    # a library bug: raised in a frame under the package root (not the caller's code)
    exec(compile("def library_bug(*args, **kwargs):\n    raise KeyError('a library bug')\n",  # noqa: S102
                 os.path.join(ROOT, "_probe_library_bug.py"), "exec"), ns)
    library_bug = ns["library_bug"]

    monkeypatch.setattr(R, "_prove_by", library_bug)
    (b,) = forms("b", degree=1)

    class _Open:
        status = "RESIDUAL"

    from jacopy.proof.result import Goal

    with pytest.raises(KeyError):
        FA.with_form_agreement(_Open(), Goal(a, b), tangent_engine(registry=reg), reg, 100,
                               None, None, None)


# --------------------------------------------------------------------- #
# Wrong fixes are red                                                   #
# --------------------------------------------------------------------- #


def test_wrong_fix_without_the_gate_the_canonical_form_rewrites_the_callers_power(monkeypatch):
    import jacopy.core.trust as T

    reg, f, *_ = _world()
    from jacopy.proof.registry_facts import registry_context

    import importlib

    C = importlib.import_module("jacopy.algorithms.canonicalize")
    monkeypatch.setattr(T, "library_rewrite_allowed", lambda *a, **k: True)
    # the operand class test is the second guard (K-SAG F26 C, KC S-2 / M-2): the wrong fix removes both
    monkeypatch.setattr(C, "library_instance", isinstance)
    with registry_context(reg):
        assert canonicalize(Product(MyPower(f, Integer(-1)), f)) == Integer(1)


def test_wrong_fix_inheriting_the_zero_value(monkeypatch):
    import jacopy.core.trust as T
    from jacopy.central.objects.kind import kind_of

    reg, f, g, X, *_ = _world()
    monkeypatch.setattr(T, "library_node", lambda x: True)
    assert kind_of(Act(MyInterior(X), f), reg).kind == "zero"


def test_wrong_fix_a_class_losing_rebuild(monkeypatch):
    import jacopy.core.fields as F

    reg, f, g, X, Y, a, w, gm = _world()
    monkeypatch.setattr(F, "rebuilt_as", lambda node, out: out)
    assert type(MyMultiEval(w, X, Y)._rebuild((w, X, Y))) is MultiEval


# --------------------------------------------------------------------- #
# Ratchets                                                              #
# --------------------------------------------------------------------- #

#: (file, function) of every library rewrite site that asks THE gate (two-way)
GATED_SITES = {
    ("algorithms/canonicalize.py", "canonicalize"),
    ("algorithms/collect_terms.py", "collect_terms"),
    ("algorithms/sort_product.py", "sort_product"),
    ("algorithms/normalize_alternating.py", "normalize_alternating"),
    ("algorithms/normalize_alternating.py", "product_wedge_split"),
    ("algorithms/normalize_alternating.py", "_one_slot_pairing"),
    ("algorithms/simplify.py", "_simplify"),
    ("algorithms/simplify.py", "_absorb_inside"),
    ("algorithms/simplify.py", "_zero_linear_node"),
    ("algorithms/simplify.py", "_sort_all_products"),
    ("algorithms/simplify.py", "_open_slots"),  # the expanded comparison's opening (K-SAG F26 name dependence)
    ("algorithms/product_rule.py", "_expand_act"),
    ("proof/expansion.py", "_holds_foreign_node"),
    # K-SAG F26 C, correction round 5 (KC r5 M-1): the 1^e fold's drop test reads the gate's answer
    # below an UNRECOGNIZED power (foreign content blocks the drop; a generic condition does not)
    ("proof/kernel/extensionality.py", "_foreign_content"),
    # K-SAG lane E: the abstract site must pass THE deep gate (every caller node replaced by a library
    # placeholder) before a library rule is given it; a site that does not stays inert
    ("proof/operand_abstraction.py", "abstract_site"),
    # K-SAG F26-MEK item 5 (K5-a): THE scalar polynomial judge reads an atom only when it is a library object all
    # the way down (a caller's node is no indeterminate of the polynomial: no answer)
    ("proof/kernel/scalar_polynomial.py", "_atom_class"),
}
#: (file, function) asking THE predicate library_node itself for a rewrite decision (two-way)
NODE_SITES = {
    ("algorithms/product_rule.py", "product_rule"),
    # THE operator question of _expand_act and _product_mode (one call where there were two spellings;
    # MERGE-F26-OC, lane C step 10)
    ("algorithms/product_rule.py", "_operator_rule"),
    ("algorithms/simplify.py", "_simplify_around"),
    ("central/objects/kind.py", "_act_value"),
    ("central/tangent/schouten.py", "is_library_schouten"),
    ("proof/kernel/extensionality.py", "_zero_why"),
    ("core/trust.py", "library_rewrite_allowed"),
    ("core/trust.py", "_edges_clear"),
    # K-SAG F26 C, correction round 1: THE operand class test (KC S-2 / M-2), THE rebuild of a
    # caller's node (KC S-3 / K-1), the inherited type of a caller's evaluation (KC M-1), the
    # rewrite's smart-constructor choice (a caller's node is rebuilt in its own class)
    ("core/trust.py", "library_instance"),
    ("core/fields.py", "library_rebuild"),
    ("core/fields.py", "library_with_slots"),
    ("central/objects/kind.py", "_inherited_type"),
    ("central/objects/kind.py", "_act_value_of"),  # the branch typing of _act_value (its ``own``)
    ("central/objects/kind.py", "_kind_of_impl"),  # a caller's Neg/Sum/Product/Power: the type, not the zero
    ("algorithms/rewrite.py", "_rebuild"),
    # (K-SAG F26 C, correction round 2, KC r2 S-3: the product sort's own entry gate for a factor holding
    # a caller's compound was retired at MERGE-F26-OC fix round 1: THE order judgment gave the same verdict
    # and keeps the record, one judge)
    # K-SAG F26 C, correction round 3 (KC r3 K-2): THE library twin of a caller's arithmetic compound
    # (a library node is its own content, it has no twin) — read for a zero, never rewritten
    ("core/trust.py", "library_twin"),
    # K-SAG lane E: the abstraction walks library nodes and stops at THE caller node it replaces
    # (abstract_site: the site itself; _abstract: each edge; _placeholder_for: a caller's numeral inside
    # the replaced node refuses the abstraction, phase 2)
    ("proof/operand_abstraction.py", "abstract_site"),
    ("proof/operand_abstraction.py", "_abstract"),
    ("proof/operand_abstraction.py", "_placeholder_for"),
}
#: methods that rebuild a node (THE class-keeping rebuild applies to each library one)
REBUILD_METHODS = ("_rebuild", "with_slots", "with_carrier", "with_name", "with_args", "with_dummy", "with_fixed")


def _functions_calling(names):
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
                    if isinstance(node, ast.Call):
                        f = node.func
                        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                        if name in names:
                            found.add((rel, scope.name))
    return found


def test_ratchet_every_rewrite_site_asks_the_gate():
    found = _functions_calling({"library_rewrite_allowed"})
    assert found == GATED_SITES, (sorted(found - GATED_SITES), sorted(GATED_SITES - found))


def test_ratchet_the_library_node_predicate_sites():
    found = _functions_calling({"library_node"})
    assert found == NODE_SITES, (sorted(found - NODE_SITES), sorted(NODE_SITES - found))


def test_ratchet_every_library_rebuild_keeps_the_class():
    missing = []
    for dirpath, _, files in os.walk(ROOT):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            tree = ast.parse(open(path, encoding="utf-8").read())
            for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
                if (rel, cls.name) == ("core/expr.py", "Expr"):
                    continue  # the default: type(self)(*children)
                for fd in cls.body:
                    if not isinstance(fd, ast.FunctionDef) or fd.name not in REBUILD_METHODS:
                        continue
                    rets = [r for r in ast.walk(fd) if isinstance(r, ast.Return) and r.value is not None
                            and not (isinstance(r.value, ast.Name) and r.value.id == "self")]
                    bad = [r for r in rets if not (isinstance(r.value, ast.Call) and isinstance(r.value.func, ast.Name)
                                                    and r.value.func.id == "rebuilt_as")]
                    if bad:
                        missing.append(f"{rel}:{cls.name}.{fd.name}")
    assert not missing, missing


def _subclass_twin(node):
    from jacopy.core.fields import rebuilt_as

    sub = type("Caller" + type(node).__name__, (type(node),), {"__module__": __name__})
    return rebuilt_as(object.__new__(sub), node), sub


def test_ratchet_a_callers_subclass_survives_every_rebuild_of_every_library_node():
    from test_display_coverage import _recipes

    from jacopy.core.fields import children_of, slots_of

    lost = []
    for name, node in sorted(_recipes().items()):
        twin, sub = _subclass_twin(node)
        assert type(twin) is sub, name
        kids = children_of(twin)
        if kids and not twin.is_atom:
            if type(twin._rebuild(tuple(kids))) is not sub:
                lost.append(f"{name}._rebuild")
        slots = slots_of(twin)
        if slots:
            if type(twin.with_slots(*slots)) is not sub:
                lost.append(f"{name}.with_slots")
    assert not lost, lost


def test_the_oracle_never_agrees_on_a_callers_node():
    """Rule soundness (Phase 2.6 §0.3): a caller's node lies outside the pointwise model — UNSUPPORTED,
    never AGREE (its meaning is the caller's); the library twin agrees."""
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import jacopy.oracle.pointwise as PW

    reg, f, g, X, *_ = _world()
    m = PW.random_model([f, g], [X])
    for lhs, rhs in ((Product(MyPower(f, Integer(-1)), f), Integer(1)), (MyNeg(MyNeg(f)), f),
                     (MySum(f, g), Sum(g, f)), (MyProduct(f, g), Product(g, f))):
        assert PW.compare(lhs, rhs, m)[0] == PW.UNSUPPORTED, lhs
    assert PW.compare(Product(Power(f, Integer(-1)), f), Integer(1), m)[0] != PW.UNSUPPORTED
