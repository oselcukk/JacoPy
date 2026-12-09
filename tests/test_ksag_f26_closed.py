"""K-SAG F26 Closed round: a ``Closed`` declaration is READ.

``registry.declare(ω, Closed())`` makes the de Rham ``d(ω) = 0`` usable in a proof
(:class:`~jacopy.central.tangent.cartan_rules.ClosedFormDefinition`, registered by the three root engines), and
every result that uses it lists the declaration in its ``requires`` as the caller's registry declaration. Without
the declaration ``d(ω)`` is not zeroed. The declaration belongs to the declared object, not to its name; a form
of another bundle is closed for an algebroid differential the bundle does not fix: accepted, not yet read, and it
never zeroes the de Rham ``d``.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
from jacopy.central.algebroid.calculus import algebroid_calculus
from jacopy.central.algebroid.context import algebroid
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import contract
from jacopy.central.tangent.cartan import L
from jacopy.central.tangent.cartan_rules import ClosedFormDefinition, MagicFormulaDefinition
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Product, Sum, Symbol
from jacopy.core.properties import Closed, Graded
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import ConflictingDeclarationError
from jacopy.proof.expansion import default_engine
from jacopy.proof.result import prove

#: three name sets: (closed form, other form, function, vector field, algebroid); the last is meaningless
NAMES = (("w", "e", "f", "X", "A"), ("omega", "eta", "h", "Y", "B"), ("kedi", "zork", "blip", "quux", "C"))

ENGINES = ("default", "tangent", "algebroid")


def _world(names):
    w_name, e_name, f_name, x_name, a_name = names
    reg = PropertyRegistry()
    (w,) = forms(w_name, degree=2)
    (e,) = forms(e_name, degree=2)
    (f,) = functions(f_name, registry=reg)
    (X,) = vector_fields(x_name)
    alg = algebroid(a_name)
    return reg, w, e, f, X, alg


def _engine(kind, reg, alg):
    if kind == "default":
        return default_engine(registry=reg)
    if kind == "tangent":
        return tangent_engine(registry=reg)
    return algebroid_engine(alg, registry=reg)  # a generic (non-TM) algebroid: its own engine


def _declared(res, subject):
    return any("Closed()" in str(a) and str(a).endswith(f"on {subject!r}") for a in res.requires)


# --------------------------------------------------------------------- #
# the contract: declared d(ω) = 0 closes, undeclared does not            #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
@pytest.mark.parametrize("kind", ENGINES)
def test_a_declared_closed_form_has_zero_d(names, kind):
    reg, w, e, f, X, alg = _world(names)
    reg.declare(w, Closed())
    res = prove(d(w), Integer(0), engine=_engine(kind, reg, alg), registry=reg)
    assert res.status == "CLOSED", (kind, res.status, res.reason)
    assert _declared(res, w), [str(a) for a in res.requires]


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
@pytest.mark.parametrize("kind", ENGINES)
def test_an_undeclared_form_keeps_its_d(names, kind):
    reg, w, e, f, X, alg = _world(names)
    res = prove(d(w), Integer(0), engine=_engine(kind, reg, alg), registry=reg)
    assert res.status == "RESIDUAL", (kind, res.status)


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
@pytest.mark.parametrize("kind", ENGINES)
def test_a_closed_function_has_zero_d(names, kind):
    """A function declared Closed is a closed 0-form: ``df = 0``; its undeclared twin stays open."""
    reg, w, e, f, X, alg = _world(names)
    eng = _engine(kind, reg, alg)
    assert prove(d(f), Integer(0), engine=eng, registry=reg).status == "RESIDUAL"
    reg.declare(f, Closed())
    res = prove(d(f), Integer(0), engine=_engine(kind, reg, alg), registry=reg)
    assert res.status == "CLOSED" and _declared(res, f)


def test_the_rule_is_one_rule_of_every_root_engine():
    reg, w, e, f, X, alg = _world(NAMES[0])
    for kind in ENGINES:
        eng = _engine(kind, reg, alg)
        assert sum(type(r) is ClosedFormDefinition for r in eng.definitions) == 1, kind


# --------------------------------------------------------------------- #
# real uses                                                              #
# --------------------------------------------------------------------- #


def _cartan(reg):
    eng = tangent_engine(registry=reg)
    eng.register(MagicFormulaDefinition(reg))
    return eng


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
@pytest.mark.parametrize("declared", (True, False))
def test_d_of_f_times_a_closed_form(names, declared):
    """``d(f ω) = df ∧ ω`` for ``ω`` closed; the undeclared twin does not close."""
    reg, w, e, f, X, alg = _world(names)
    if declared:
        reg.declare(w, Closed())
    res = prove(d(Product(f, w)), Wedge(d(f), w), engine=tangent_engine(registry=reg), registry=reg)
    assert (res.status == "CLOSED") is declared, res.status
    assert _declared(res, w) is declared


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
@pytest.mark.parametrize("declared", (True, False))
def test_lie_derivative_of_a_closed_form(names, declared):
    """``ℒ_X ω = d ι_X ω`` for ``ω`` closed (Cartan's formula registered); the undeclared twin does not close."""
    reg, w, e, f, X, alg = _world(names)
    if declared:
        reg.declare(w, Closed())
    res = prove(L(X, w), d(contract(X, w)), engine=_cartan(reg), registry=reg)
    assert (res.status == "CLOSED") is declared, res.status
    assert _declared(res, w) is declared


# --------------------------------------------------------------------- #
# false twins: none closes                                               #
# --------------------------------------------------------------------- #

def _twins(names):
    """``[(label, registry, engine, lhs, rhs)]``: each closes only by a wrong reading of a declaration."""
    out = []

    def mk(label, declare, goal, engine="tangent"):
        reg, w, e, f, X, alg = _world(names)
        declare(reg, w, e, f, X, alg)
        lhs, rhs = goal(reg, w, e, f, X, alg)
        out.append((label, reg, _engine(engine, reg, alg), lhs, rhs))

    zero = Integer(0)
    for kind in ENGINES:
        mk(f"another form declared [{kind}]", lambda r, w, e, f, X, A: r.declare(e, Closed()),
           lambda r, w, e, f, X, A: (d(w), zero), kind)
        mk(f"d(ω∧η) with η not closed [{kind}]", lambda r, w, e, f, X, A: r.declare(w, Closed()),
           lambda r, w, e, f, X, A: (d(Wedge(w, e)), zero), kind)
        mk(f"partial: d(ω + η) [{kind}]", lambda r, w, e, f, X, A: r.declare(w, Closed()),
           lambda r, w, e, f, X, A: (d(Sum(w, e)), zero), kind)
        mk(f"same name, other degree [{kind}]", lambda r, w, e, f, X, A: r.declare(w, Closed()),
           lambda r, w, e, f, X, A: (d(forms(w.name, degree=1)[0]), zero), kind)
        mk(f"same name, a symbol [{kind}]", lambda r, w, e, f, X, A: r.declare(w, Closed()),
           lambda r, w, e, f, X, A: (d(_graded_symbol(r, w.name)), zero), kind)
        mk(f"same name, another bundle [{kind}]", lambda r, w, e, f, X, A: r.declare(w, Closed()),
           lambda r, w, e, f, X, A: (d(forms(w.name, degree=2, bundle=A.bundle)[0]), zero), kind)
        mk(f"a form of another bundle declared, the de Rham d [{kind}]",
           lambda r, w, e, f, X, A: r.declare(forms(w.name, degree=2, bundle=A.bundle)[0], Closed()),
           lambda r, w, e, f, X, A: (d(forms(w.name, degree=2, bundle=A.bundle)[0]), zero), kind)
        mk(f"a form of another bundle declared, its algebroid d (not yet read) [{kind}]",
           lambda r, w, e, f, X, A: r.declare(forms(w.name, degree=2, bundle=A.bundle)[0], Closed()),
           lambda r, w, e, f, X, A: (Act(algebroid_calculus(A).d, forms(w.name, degree=2, bundle=A.bundle)[0]), zero),
           kind)
        mk(f"a function declared, d of another function [{kind}]", lambda r, w, e, f, X, A: r.declare(f, Closed()),
           lambda r, w, e, f, X, A: (d(functions(f.name + "2", registry=r)[0]), zero), kind)
    mk("d(f ω) = df∧ω, the closed form is another", lambda r, w, e, f, X, A: r.declare(e, Closed()),
       lambda r, w, e, f, X, A: (d(Product(f, w)), Wedge(d(f), w)))
    mk("ℒ_X ω = d ι_X ω without Cartan's formula", lambda r, w, e, f, X, A: r.declare(w, Closed()),
       lambda r, w, e, f, X, A: (L(X, w), d(contract(X, w))))
    mk("ℒ_X ω = 0 (no shortcut from Closed)", lambda r, w, e, f, X, A: r.declare(w, Closed()),
       lambda r, w, e, f, X, A: (L(X, w), zero))
    return out


def _graded_symbol(reg, name):
    s = Symbol(name)
    reg.declare(s, Graded(2))
    return s


@pytest.mark.parametrize("names", NAMES[:2], ids=lambda n: n[0])
def test_false_twins_do_not_close(names):
    twins = _twins(names)
    assert len(twins) >= 12
    opened = []
    for label, reg, eng, lhs, rhs in twins:
        res = prove(lhs, rhs, engine=eng, registry=reg)
        if res.status == "CLOSED":
            opened.append(label)
    assert opened == []


@pytest.mark.parametrize("names", NAMES[:2], ids=lambda n: n[0])
def test_a_declaration_on_no_form_is_still_refused(names):
    reg, w, e, f, X, alg = _world(names)
    with pytest.raises(ConflictingDeclarationError, match="only a form can be closed"):
        reg.declare(X, Closed())
    with pytest.raises(ConflictingDeclarationError, match="only a form can be closed"):
        reg.declare(alg.sections("u")[0], Closed())


def test_wrong_fix_a_rule_that_ignores_the_object_is_seen(monkeypatch):
    """Control: a rule that zeroes every de Rham ``d`` once ANY form is declared closed opens a false twin."""
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative

    def by_any(self, expr):
        return isinstance(expr, Act) and isinstance(expr.op, ExteriorDerivative) and self._registry is not None

    monkeypatch.setattr(ClosedFormDefinition, "_matches_shape", by_any)
    reg, w, e, f, X, alg = _world(NAMES[0])
    reg.declare(e, Closed())
    assert prove(d(w), Integer(0), engine=tangent_engine(registry=reg), registry=reg).status == "CLOSED"
