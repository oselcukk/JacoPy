"""Ratchet: a caller's class has ONE type (F25G T1 R-4; K2 K-2, K3 S-2, T1 K-2).

The type of a value of a caller's class (outside the library) comes from one
source, :func:`jacopy.central.objects.kind.user_declared_kind`, which reads
only what the caller's OWN code states (its class body or instance) through
:func:`jacopy.core.trust.declared_attr`. A caller's subclass of a library
class that states nothing is typed by its library class, like any instance of
it — an attribute it INHERITS (``VectorField.wedge_degree = 1``,
``Derivation.degree``, ``PVector.degree``) is the library's fact, never the
caller's "declaration", and never makes a vector a form.

* property: for subclasses of ``Symbol``, ``Derivation``, ``VectorField``,
  ``PVector`` and ``Form``, with and without their own statements, ``kind_of``,
  ``user_declared_kind`` and the typed zero judgment give one answer, and a
  proof records a "user declaration" only for what the caller stated;
* AST: a type-giving attribute (``is_constant``, ``degree``,
  ``wedge_degree``) is read for a TYPE only in ``kind.py`` (the one reading);
  every other read is a listed degree / grading site.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act, Derivation
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.kind import kind_of, user_declared_kind
from jacopy.central.objects.multivector import PVector
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Product, Sum, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.trust import user_stated
from jacopy.proof.kernel.extensionality import typed_value
from jacopy.proof.result import prove

ROOT = pathlib.Path(jacopy.__file__).parent


# --------------------------------------------------------------------- #
# caller classes                                                         #
# --------------------------------------------------------------------- #


class MyVF(VectorField):
    pass


class MyPV(PVector):
    pass


class MyForm(Form):
    pass


class MyD(Derivation):
    pass


class MyVecD(Derivation):
    wedge_degree = Degree.const(1)  # the caller states: a vector field


class MyConst(Symbol):
    is_constant = True


class MyOneForm(Symbol):
    wedge_degree = Degree.const(1)


def _values():
    return [
        ("vector field subclass", MyVF("V"), ("vector", 1), False),
        ("bivector subclass", MyPV("P", degree=2), ("multivector", 2), False),
        ("2-form subclass", MyForm("w", degree=2), ("form", 2), False),
        ("derivation subclass", MyD("D", degree=Degree.const(1)), ("operator", None), False),
        ("stated vector derivation", MyVecD("E", degree=Degree.const(0)), ("vector", 1), True),
        ("stated constant", MyConst("c"), ("function", 0), True),
        ("stated 1-form", MyOneForm("h"), ("form", 1), True),
    ]


@pytest.mark.parametrize("name,value,want,stated", _values(), ids=[v[0] for v in _values()])
def test_one_type_for_a_caller_class(name, value, want, stated):
    reg = PropertyRegistry()
    k = kind_of(value, reg)
    assert (k.kind, k.concrete_degree) == want
    declared = user_declared_kind(value)
    assert (declared is not None) == stated
    if declared is not None:
        assert declared.kind == k.kind and declared.degree == k.degree
    # the typed zero judgment reads the same type
    slot = {"vector": "vector", "multivector": "multivector", "form": "form", "function": "function"}.get(want[0])
    if slot is not None:
        assert typed_value(value, slot, reg)
    for other in ("form", "multivector", "vector"):
        if other != slot and not (slot == "vector" and other == "vector"):
            assert not typed_value(value, other, reg) or other == slot


def test_an_inherited_library_attribute_is_not_a_declaration():
    assert not user_stated(MyVF("V"), "wedge_degree")
    assert not user_stated(MyPV("P", degree=2), "degree")
    assert not user_stated(MyD("D", degree=Degree.const(1)), "degree")
    assert user_stated(MyVecD("E", degree=Degree.const(0)), "wedge_degree")
    assert user_stated(MyConst("c"), "is_constant")
    assert not user_stated(VectorField("X"), "wedge_degree")  # a library class states library facts


def _caller_records(res):
    return [a.name for a in res.requires if "user declaration" in a.name]


def test_no_made_up_declaration_reaches_requires():
    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    (k,) = forms("k", degree=1)
    eng = tangent_engine(registry=reg)
    V = MyVF("V")
    # a vector field is no form: 0·V is not the zero of a 1-form slot
    res = prove(Sum(Product(Integer(0), V), a), a, engine=eng, registry=reg)
    assert res.status != "CLOSED"
    assert not _caller_records(res)
    D = MyD("D", degree=Degree.const(1))
    res = prove(Sum(Product(Integer(0), D), k), k, engine=eng, registry=reg)
    assert res.status != "CLOSED" and not _caller_records(res)
    P = MyPV("P", degree=2)
    (w,) = forms("w", degree=2)
    res = prove(Sum(Product(Integer(0), P), w), w, engine=eng, registry=reg)
    # a bivector beside a 2-form is an element of T(M) (Oguzhan's decision of 2026-10-29, K-SAG F25-4 T5):
    # 0·P + w = w holds there; it closes on the caller class's own stated degree, no made-up record
    assert res.status == "CLOSED" and not _caller_records(res)


def test_a_proof_about_a_caller_subclass_records_no_inherited_attribute():
    from jacopy.core.multi_eval import MultiEval

    reg = PropertyRegistry()
    (w,) = forms("w", degree=2)
    f, g = functions("f g", registry=reg)
    V = MyVF("V")
    res = prove(MultiEval(w, V, V), Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "CLOSED" and not _caller_records(res)
    # V(f·g): V is a caller's subclass of the CONCRETE library class VectorField that states nothing of
    # its own -- it keeps the typing, but the library product rule (Leibniz) does not fire on it (THE
    # library_node predicate outside the engine; lead decision at MERGE-F25-6, as lane C's decision (A)
    # for library rules: "V is a Derivation subclass" is no statement of the caller's). Never closed on
    # an inherited attribute, and VectorField's own degree is never recorded as the caller's declaration
    res = prove(Act(V, Product(f, g)), Sum(Product(Act(V, f), g), Product(f, Act(V, g))), engine=tangent_engine(registry=reg), registry=reg)
    assert res.status != "CLOSED"
    records = _caller_records(res)
    assert not any("has this degree" in n or "form degree" in n for n in records), records


def test_a_stated_type_is_recorded_and_used():
    reg = PropertyRegistry()
    X, = vector_fields("X")
    c = MyConst("c")
    res = prove(Act(X, c), Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "CLOSED"
    assert any("is constant" in n for n in _caller_records(res))


# --------------------------------------------------------------------- #
# AST: type-giving attributes are read for a TYPE in kind.py only        #
# --------------------------------------------------------------------- #

TYPE_ATTRS = ("is_constant", "degree", "wedge_degree")
_ACCESSORS = ("declared_attr", "declared_value", "library_value", "user_stated")

_DEGREE = "a DEGREE read (operator / exterior grading), not a type: recorded through declared_attr"
#: (file, scope, attribute) -> reason
ALLOWED_TYPE_ATTR_READS = {
    ("algebra/derivation.py", "_degree_law", "degree"): _DEGREE,
    ("algebra/derivation.py", "_degree_law", "degree#2"): _DEGREE,
    ("algorithms/product_rule.py", "_classify", "wedge_degree"): _DEGREE + " (the product rule's factor grading)",
    ("algorithms/product_rule.py", "_expand_act", "is_constant"):
        "D(c) = 0 for a constant the caller's class states (recorded): the Scalar contract, not a type",
    ("central/calculus/bracket_calculus.py", "BracketCalculus.form_degree", "wedge_degree"): _DEGREE,
    ("central/calculus/indexed_rules.py", "WedgeEvalDefinition._factor_degree", "degree"): _DEGREE,
    ("core/multi_eval.py", "_maybe_scalar", "degree"): _DEGREE + " (a degree-0 operator on a scalar)",
    # direct reads (getattr / hasattr / attribute; F25G3 K4X-G A-6: the first scanner saw accessors only)
    ("central/calculus/slot_rules.py", "WedgeSumScalarDefinition._site", "wedge_degree"):
        "a PRESENCE test that passes over a wedge factor while it looks for the site; no type is read",
    ("core/order.py", "_Encoder.degree", "degree"): "an ORDERING key of the canonical sort, no type judgment",
    ("oracle/check.py", "_structure_info", "degree"):
        "the oracle's own reading of a structure's bivector for its models (independent of the engine)",
    ("oracle/check.py", "_poisson_bivector_owner", "degree"):
        "the oracle's own reading of a structure's bivector for its models (independent of the engine)",
    ("oracle/realize.py", "atom_key", "degree"): "the oracle's model cache key (class, degree, bundle), no type",
    ("oracle/realize.py", "_declared_constant", "degree"):
        "the oracle refuses a constant of non-zero degree in its own model (independent of the engine)",
}


#: read by name: getattr / hasattr / inspect.getattr_static with a literal type attribute
_BY_NAME = ("getattr", "hasattr", "getattr_static")
#: read as an attribute: ``n.is_constant``, ``n.wedge_degree``. ``.degree`` is not one of them: it is also the
#: degree field of a Kind and of every Degree-carrying record, so an attribute read cannot be told apart from
#: those statically; by-name reads of it are seen above
_AS_ATTRIBUTE = ("is_constant", "wedge_degree")


def _reads(sources=None):
    if sources is None:
        sources = [(str(p.relative_to(ROOT)), p.read_text(encoding="utf-8")) for p in sorted(ROOT.rglob("*.py"))]
    out = []
    for rel, text in sources:
        if rel in ("core/trust.py", "central/objects/kind.py"):
            continue
        tree = ast.parse(text)

        def visit(node, stack):
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stack
                if isinstance(ch, ast.Call):
                    f = ch.func
                    name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
                    if (name.lstrip("_") in _ACCESSORS or name in _BY_NAME) and len(ch.args) >= 2 \
                            and isinstance(ch.args[1], ast.Constant) and ch.args[1].value in TYPE_ATTRS:
                        out.append((rel, ".".join(stack), ch.args[1].value))
                elif isinstance(ch, ast.Attribute) and ch.attr in _AS_ATTRIBUTE and isinstance(ch.ctx, ast.Load):
                    out.append((rel, ".".join(stack), ch.attr))
                visit(ch, st)

        visit(tree, [])
    seen, keys = {}, set()
    for r in out:
        n = seen.get(r, 0) + 1
        seen[r] = n
        keys.add(r if n == 1 else (r[0], r[1], f"{r[2]}#{n}"))
    return keys


def test_type_attributes_are_read_for_a_type_only_in_kind():
    found = _reads()
    assert found - set(ALLOWED_TYPE_ATTR_READS) == set(), "new type-attribute read outside kind.py"
    assert set(ALLOWED_TYPE_ATTR_READS) - found == set(), "stale allowance"


def test_wrong_fix_direct_reads_are_seen():
    """A-6: getattr / hasattr with a literal type attribute and an ``.is_constant`` / ``.wedge_degree``
    attribute are reads too; an assignment is not."""
    src = '''
class R:
    def a(self, n):
        return getattr(n, "is_constant", False)

    def b(self, n):
        return n.wedge_degree

    def c(self, n):
        return hasattr(n, "degree")

    def d(self, n):
        n.is_constant = True
'''
    assert _reads([("s.py", src)]) == {("s.py", "R.a", "is_constant"), ("s.py", "R.b", "wedge_degree"),
                                       ("s.py", "R.c", "degree")}


def test_every_listed_read_has_a_reason():
    assert all(isinstance(r, str) and len(r) > 10 for r in ALLOWED_TYPE_ATTR_READS.values())


def test_wrong_fix_reading_an_inherited_attribute_as_the_caller_s_type(monkeypatch):
    # the reading before F25G: every attribute of a caller's class counts as its statement
    import jacopy.central.objects.kind as K

    from jacopy.core.trust import is_library_class

    monkeypatch.setattr(K, "_user_stated", lambda n, name, **kw: not is_library_class(type(n)) and hasattr(n, name))
    assert user_declared_kind(MyVF("V")) is not None  # the vector field would be "declared" a 1-form
