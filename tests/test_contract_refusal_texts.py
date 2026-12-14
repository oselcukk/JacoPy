"""A refusal says what is refused and names a path that works (K-SAG F26-T fix round 9, item 4; chef's decision 8
after gate r9; gate r9 MK K-5, K-6; KY K-4, K-7; KT K-1).

``algebroid(name, TM, anchor_name="N")`` is refused. The message said "the library cannot express" such a
structure, which is false: the calculus of a bracket with another anchor on TM is expressible
(``BracketCalculus(name, anchor=…, bracket=…, bundle=TM)``; measured in ``ATLAS/kullanici-ilkelleri``, row 2, and
again here). The constructor is what does not build it, and the message now says that and names the path. The
other messages of this file named an audit round, called a call that binds "the old call", or ended a
contradiction with the sentence of an unread declaration.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy import Act, Neg, Sum
from jacopy.central.algebroid import algebroid, section_map
from jacopy.central.calculus import BracketCalculus, IntrinsicDDefinition
from jacopy.central.objects.frame import frame
from jacopy.central.objects.metric import metric as central_metric
from jacopy.central.tangent import tangent_engine
from jacopy.core.properties import Antisymmetric, Closed
from jacopy.errors import ConflictingDeclarationError
from jacopy.packages.metric_affine.derived import derived_algebroid
from jacopy.packages.metric_affine.e_connection import e_connection
from jacopy.packages.metric_affine.metric import inverse_metric_component, metric
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify


@pytest.mark.parametrize("bundle", [jacopy.TM, jacopy.tangent_bundle(dim=2)], ids=["TM", "TM(dim=2)"])
def test_the_refusal_on_a_tangent_bundle_names_the_calculus_that_works(bundle):
    with pytest.raises(ValueError) as err:
        algebroid("N", bundle, anchor_name="N")
    text = str(err.value)
    assert "cannot express" not in text
    assert "BracketCalculus('N', anchor=" in text and "bundle=" in text and "IntrinsicDDefinition" in text
    assert "algebroid() does not build" in text


def test_the_calculus_the_refusal_names_proves_the_true_statements_and_not_their_twins():
    reg = jacopy.PropertyRegistry()
    (f,) = jacopy.functions("f", registry=reg)
    X, Y = jacopy.vector_fields("X Y")
    (al,) = jacopy.forms("alpha", degree=1)
    N = section_map("N", jacopy.TM, jacopy.TM)

    def bracket(a, b):  # [a, b]_N = [Na, b] + [a, Nb] − N[a, b]
        return Sum(jacopy.lie_bracket(N(a), b), jacopy.lie_bracket(a, N(b)), Neg(N(jacopy.lie_bracket(a, b))))

    cal = BracketCalculus("TM_N", anchor=lambda x: N(x), bracket=bracket, bundle=jacopy.TM)
    eng = tangent_engine(registry=reg)
    eng.register(IntrinsicDDefinition(cal, reg))
    kw = dict(engine=eng, registry=reg)
    df = jacopy.pairing(Act(cal.d, f), X)
    assert prove(df, Act(N(X), f), **kw).status == "CLOSED"
    assert prove(df, Act(X, f), **kw).status != "CLOSED"  # the identity anchor's formula is not this anchor's
    dal = jacopy.multi_eval(Act(cal.d, al), X, Y)
    two = (Act(N(X), jacopy.pairing(al, Y)), Neg(Act(N(Y), jacopy.pairing(al, X))))
    assert prove(dal, Sum(*two, Neg(jacopy.pairing(al, bracket(X, Y)))), method=ExpandAndSimplify(), **kw).status == "CLOSED"
    assert prove(dal, Sum(*two), method=ExpandAndSimplify(), **kw).status != "CLOSED"


def test_the_derived_refusals_name_no_audit_round_and_a_name_that_resolves():
    A = algebroid("A")
    for call in (lambda: derived_algebroid(A), lambda: derived_algebroid(A, projected=True),
                 lambda: derived_algebroid(A, "C")):
        with pytest.raises(TypeError) as err:
            call()
        text = str(err.value)
        assert "fix round" not in text and "jacopy.packages.metric_affine.e_connection" in text
    with pytest.raises(TypeError) as bound:
        derived_algebroid(A, "C")  # the call binds: 'C' is no connection
    assert "must be a Connection" in str(bound.value) and "'C'" in str(bound.value)


def test_the_name_of_a_derived_context_is_part_of_its_identity():
    A = algebroid("A")
    C = e_connection(A, "C")
    u, v = A.sections("u v")
    plain, named = derived_algebroid(A, C), derived_algebroid(A, C, name="custom")
    assert plain != named and plain.bracket(u, v) != named.bracket(u, v)
    assert "identity" in derived_algebroid.__doc__ and "display name" not in derived_algebroid.__doc__


def test_a_call_that_binds_is_not_called_the_old_call():
    g = metric("g")
    with pytest.raises(TypeError) as err:
        inverse_metric_component(g, "e", "a", "b")  # four arguments, a frame's NAME where the frame goes
    text = str(err.value)
    assert "old call" not in text and "must be the Frame" in text and "'e'" in text
    with pytest.raises(TypeError, match="old call"):
        inverse_metric_component(g, "a", "b")  # the old call itself keeps its diagnosis
    assert inverse_metric_component(g, frame("e"), "a", "b") is not None


def test_a_contradicted_declaration_is_not_called_unread():
    reg = jacopy.PropertyRegistry()
    with pytest.raises(ConflictingDeclarationError) as err:
        reg.declare(central_metric("g"), Antisymmetric())
    assert "symmetric by definition" in str(err.value) and "no judge reads" not in str(err.value)
    (X,) = jacopy.vector_fields("X")
    with pytest.raises(ConflictingDeclarationError) as err:
        reg.declare(X, Closed())
    assert "only a form can be closed" in str(err.value) and "no judge reads" not in str(err.value)
    (a,) = jacopy.forms("a", degree=1)
    (b,) = jacopy.forms("b", degree=1)
    with pytest.raises(ConflictingDeclarationError, match="no judge reads would be lost"):
        reg.declare(jacopy.Wedge(a, b), Antisymmetric())  # a compound head: unread, and said so
