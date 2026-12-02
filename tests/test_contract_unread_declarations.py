"""Every declaration is read or refused (K-SAG F26-T T0.0, Q-T00-4; KE r3 K-3 / K-4).

``declaration_readers()`` is THE table: a library property is accepted only on a subject shape some judge
reads, as an order declaration (its own guard), or as an ANNOTATION (grants only, read by no judge, refused
only where the library's type contradicts it). An ignored RESTRICTION yields a false CLOSED; the wrong-fix
test shows one.
"""
from __future__ import annotations

import ast
import os

import pytest

import jacopy
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.metric import InverseMetric, Metric, metric
from jacopy.central.objects.tensor import Tensor
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Neg, Product, Sum, Symbol
from jacopy.core.properties import (
    Antisymmetric, Closed, GradedAntisymmetric, NonDegenerate, Poisson, Scalar, SlotSymmetries, Symmetric,
)
from jacopy.core.registry import PropertyRegistry, declaration_readers
from jacopy.core.wedge import Wedge
from jacopy.errors import ConflictingDeclarationError
from jacopy.proof.result import prove

ROOT = os.path.dirname(os.path.abspath(jacopy.__file__))
SLOT_FAMILY = (Symmetric, Antisymmetric, GradedAntisymmetric)


def _world():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    return reg, f, g, X, Y, a, b


def test_every_library_property_has_a_row():
    import inspect

    import jacopy.core.properties as P

    library = {c for _, c in inspect.getmembers(P, inspect.isclass)
               if issubclass(c, P.Property) and c is not P.Property and c.__module__ == P.__name__}
    assert library == set(declaration_readers())


def test_scalar_is_read_on_atoms_and_refused_on_compounds():
    """KE r3 K-3: ``Scalar`` on ``f + g`` was accepted and read by nobody."""
    reg, f, g, X, Y, a, b = _world()
    for compound in (Sum(f, g), Product(f, g), Neg(f)):
        with pytest.raises(ConflictingDeclarationError, match="by its leaves"):
            reg.declare(compound, Scalar())
    with pytest.raises(ConflictingDeclarationError, match="by its leaves"):
        reg.declare_for_class(Sum, Scalar())
    reg.declare(Symbol("c"), Scalar())  # an atom: read by the constant judgment
    from jacopy.packages.metric_affine.metric import MetricValue

    reg.declare(MetricValue("g", X, Y), Scalar())  # a slot atom: read (KE r3 table)
    with pytest.raises(ConflictingDeclarationError, match="by its leaves"):
        reg.declare(metric("g")(X, Y), Scalar())  # an evaluation node: a compound
    reg.declare_for_class(Symbol, Scalar())


@pytest.mark.parametrize("prop", [Symmetric(), Antisymmetric(), GradedAntisymmetric(), SlotSymmetries(2, (((1, 0), -1),))])
def test_a_slot_symmetry_is_refused_where_no_evaluation_reads_it(prop):
    """KE r3 K-3 / K-4: ``Symmetric`` on a wedge, ``Antisymmetric`` on ``T + U`` (compound heads) were accepted
    and never read. An atom head is read: as its slot symmetry, or compared with the symmetry its class grants
    (a metric, a form: an agreeing declaration closes what it entitles, a contradicting one is diagnosed)."""
    reg, f, g, X, Y, a, b = _world()
    for subject in (Wedge(a, b), Sum(Tensor("T", upper=0, lower=2), Tensor("U", upper=0, lower=2)), Neg(a)):
        with pytest.raises(ConflictingDeclarationError, match="atom head only"):
            reg.declare(subject, prop)
    for cls in (Sum, Wedge):
        with pytest.raises(ConflictingDeclarationError, match="atom head only"):
            reg.declare_for_class(cls, prop)
    for subject in (Tensor("T", upper=0, lower=2), Symbol("h"), metric("g"), a):
        PropertyRegistry().declare(subject, prop)
    for cls in (Tensor, Metric, InverseMetric, Form, VectorField):
        PropertyRegistry().declare_for_class(cls, prop)


def test_annotations_are_accepted_unless_the_type_contradicts_them():
    reg, f, g, X, Y, a, b = _world()
    (w,) = forms("w", degree=2)
    (P2,) = p_vectors("P2", degree=2)
    for subject in (a, w, f, Symbol("q"), Sum(a, b)):
        reg.declare(subject, Closed())
    for subject in (X, P2, Tensor("T", upper=0, lower=2)):
        with pytest.raises(ConflictingDeclarationError, match="only a form can be closed"):
            PropertyRegistry().declare(subject, Closed())
    PropertyRegistry().declare(P2, Poisson())
    PropertyRegistry().declare(Symbol("pi"), Poisson())
    for subject in (X, a):
        with pytest.raises(ConflictingDeclarationError, match="bivector"):
            reg.declare(subject, Poisson())
    reg.declare(f, Poisson())  # a symbol typed only by its registry Graded(0): its own type contradicts nothing
    with pytest.raises(ConflictingDeclarationError):
        PropertyRegistry().declare_for_class(VectorField, Closed())
    PropertyRegistry().declare(Symbol("pairing"), NonDegenerate())  # read wherever it is asked


def _library_sources():
    for dp, _, fs in os.walk(ROOT):
        for fn in fs:
            if fn.endswith(".py"):
                path = os.path.join(dp, fn)
                yield os.path.relpath(path, ROOT), open(path, encoding="utf-8").read()


@pytest.mark.parametrize("annotation", [k.__name__ for k, row in declaration_readers().items() if row[0] == "annotation"])
def test_an_annotation_is_read_by_no_judge(annotation):
    """Two-way: an annotation row names no reader, and no library code outside the registry's table and the
    property's own definition mentions the property class in code (a reader appearing moves the row out of the
    annotation class)."""
    row = next(r for k, r in declaration_readers().items() if k.__name__ == annotation)
    assert row[1] == ()
    users = []
    for rel, src in _library_sources():
        if rel in ("core/properties.py", "core/registry.py") or rel.startswith("oracle/"):
            continue
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Name) and node.id == annotation:
                users.append(f"{rel}:{node.lineno}")
    assert users == []


def test_every_read_row_names_a_reader_that_exists():
    import importlib

    for prop, (role, readers, _) in declaration_readers().items():
        if role in ("annotation", "removed"):
            continue  # an annotation has no reader by definition; a removed property is refused everywhere (below)
        assert readers, prop
        for reader in readers:
            parts = reader.split(".")
            for cut in range(len(parts) - 1, 0, -1):
                if _importable(importlib, "jacopy." + ".".join(parts[:cut])):
                    obj = importlib.import_module("jacopy." + ".".join(parts[:cut]))
                    for name in parts[cut:]:
                        obj = getattr(obj, name)
                    break
            else:
                raise AssertionError(reader)


def test_a_removed_row_refuses_every_subject():
    """K-SAG F26-T: the "removed" rows are the per-object ``AntiCommuting`` (AC step) and ``GradedCommutative``
    (fix round 5); each shape refuses every subject kind with a reason naming what to declare instead (two-way:
    no other row is "removed", and no subject is accepted)."""
    from jacopy.algebra.derivation import Derivation
    from jacopy.core.properties import AntiCommuting, GradedCommutative

    removed = {k for k, (role, _, _) in declaration_readers().items() if role == "removed"}
    assert removed == {AntiCommuting, GradedCommutative}
    reg, f, g, X, Y, a, b = _world()
    (q,) = p_vectors("q", degree=1)
    subjects = [dict(expr=Derivation("D", 1)), dict(expr=X), dict(expr=a), dict(expr=q), dict(expr=f),
                dict(expr=Symbol("s")), dict(cls=Derivation), dict(cls=VectorField), dict(cls=Form),
                dict(cls=Symbol), dict()]
    for klass in (AntiCommuting, GradedCommutative):
        role, readers, shape = declaration_readers()[klass]
        assert readers == ()
        for subject in subjects:
            why = shape(registry=reg, **subject)
            assert isinstance(why, str) and why, (klass, subject)
    shape = declaration_readers()[AntiCommuting][2]
    assert "AntiCommute(D, E)" in shape(expr=Derivation("D", 1))
    assert "Graded(2*j + 1)" in shape(expr=a)
    # fix round 4 (KT r4 K-4): a plain symbol is told its odd Graded degree (which types it a graded-commutative
    # form) and NonCommuting for an algebra that is not graded commutative
    assert "declare an odd Graded degree" in shape(expr=Symbol("s"))
    assert "NonCommuting" in shape(expr=Symbol("s"))
    # fix round 5: the sign of two values is their degrees', two operators trade places by a declared relation,
    # the mixed multivector-form product has no sign law
    shape = declaration_readers()[GradedCommutative][2]
    for guide in ("Graded(k)", "AntiCommute(D, E)", "a multivector and a form has no sign law"):
        assert guide in shape(expr=a), guide


def _importable(importlib, name):
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


def test_wrong_fix_an_ignored_restriction_closes_a_false_row(monkeypatch):
    """``Symmetric`` on a wedge (KE r3 K-4) is a restriction no judge reads (a compound head; the wedge is
    alternating by construction): accepted, ``a ∧ b = −b ∧ a`` closes against it."""
    monkeypatch.setattr(PropertyRegistry, "_unread_declaration_conflict",
                        lambda self, prop, expr=None, cls=None: None)  # WRONG-FIX: every declaration accepted
    reg, f, g, X, Y, a, b = _world()
    reg.declare(Wedge(a, b), Symmetric())
    res = prove(Wedge(a, b), Neg(Wedge(b, a)), engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "CLOSED"
