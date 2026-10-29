"""K-SAG Faz 2.5 round 4, lane R: packages and registry threading.

Every rule, hook and builder asks its questions with THE registry of the
question (the rule's own, the proof's, the caller's); a registry is never part
of an object's identity, and a builder never leaks its auxiliary declarations
into the caller's registry. Each block pins one finding of the F25G3 K4X gate
(source reports F25G3-K4X-{C,D,E,F}.md) with its correct twin.
"""
import pickle

import pytest

from jacopy.core.expr import Integer
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove


# --------------------------------------------------------------------- #
# E M-1: the Lichnerowicz calculus is one calculus per N                 #
# --------------------------------------------------------------------- #


def _lichnerowicz_setup():
    from jacopy.central.objects import PVector, forms, functions
    from jacopy.packages.poisson.nambu import NambuPoissonStructure

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    a, b, c = forms("a b c", degree=1)
    N = NambuPoissonStructure(PVector("θ", degree=2))
    R = PVector("R", degree=3)
    return reg, h, (a, b, c), N, R


def test_lichnerowicz_d_is_one_operator_with_or_without_a_registry():
    from jacopy.packages.generalized.r_twisted import lichnerowicz_d

    _reg, _h, _forms, N, R = _lichnerowicz_setup()
    d = lichnerowicz_d(N, R)
    assert d == lichnerowicz_d(N, R)
    assert pickle.loads(pickle.dumps(d)) == d


def test_declared_closure_fires_on_the_users_d_theta_r():
    from jacopy.packages.generalized.r_twisted import RFluxClosureDeclaration, lichnerowicz_d

    reg, _h, (a, b, c), N, R = _lichnerowicz_setup()
    target = MultiEval(lichnerowicz_d(N, R), a, b, c, alternating=True, slot_kind="covector")
    engine = ExpansionEngine([RFluxClosureDeclaration(N, R, reg)])
    assert prove(target, Integer(0), engine=engine, registry=reg).status == "CLOSED"
    # wrong twin: the declaration of another R does not close it
    from jacopy.central.objects import PVector

    other = ExpansionEngine([RFluxClosureDeclaration(N, PVector("S", degree=3), reg)])
    assert prove(target, Integer(0), engine=other, registry=reg).status != "CLOSED"


def test_a_calculus_hook_refuses_a_registry_as_context():
    from jacopy.central.calculus.bracket_calculus import CalculusHook
    from jacopy.packages.generalized.r_twisted import _lichnerowicz_section_test

    _reg, _h, _forms, N, _R = _lichnerowicz_setup()
    with pytest.raises(TypeError, match="no registry"):
        CalculusHook(_lichnerowicz_section_test, N, PropertyRegistry())


def test_the_section_test_types_with_the_question_registry():
    # is_section(expr, registry): the registry the caller asks with types d(h)
    # of a registry-declared h, outside any proof context
    from jacopy.central.tangent.exterior import d
    from jacopy.packages.generalized.r_twisted import lichnerowicz_calculus

    reg, h, (a, _b, _c), N, _R = _lichnerowicz_setup()
    L = lichnerowicz_calculus(N)
    assert L.is_section(d(h), reg)
    assert L.is_section(a, reg)
    assert L.is_section_valued(d(h), reg)
    # twin: without the declaration h is no typed function, d(h) no section
    assert not L.is_section(d(h), PropertyRegistry())


# --------------------------------------------------------------------- #
# E K-3: a symbolic degree is an undetermined degree, never a TypeError #
# --------------------------------------------------------------------- #


def test_tilde_form_degree_of_a_symbolic_form_is_undetermined():
    from jacopy.central.objects import forms
    from jacopy.core.symbolic_degree import Degree
    from jacopy.packages.poisson import tilde
    from jacopy.packages.poisson.core import poisson_structure

    P = poisson_structure(declare=("poisson",))
    calc = tilde.tilde_calculus(P)
    (w,) = forms("ω", degree=Degree.var("p"))
    (a1,) = forms("α", degree=1)
    reg = PropertyRegistry()
    with pytest.raises(ValueError):
        calc.form_degree(w, reg)
    assert calc.form_degree(a1, reg) == Degree.const(-1)  # twin: an ordinary 1-form is no tilde-form


def test_nambu_structure_of_a_symbolic_multivector_is_refused_honestly():
    from jacopy.central.objects import PVector
    from jacopy.core.symbolic_degree import Degree
    from jacopy.packages.poisson.nambu import NambuPoissonStructure

    with pytest.raises(ValueError, match="concrete"):
        NambuPoissonStructure(PVector("θ", degree=Degree.var("p")))
    assert NambuPoissonStructure(PVector("θ", degree=3)).p == 2
