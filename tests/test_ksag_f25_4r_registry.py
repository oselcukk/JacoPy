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


# --------------------------------------------------------------------- #
# E M-2 / F K-2 / E K-1: a builder's verdict is on ITS goal              #
# --------------------------------------------------------------------- #


def _exact_bourbaki():
    from jacopy.central.objects import functions, vector_fields
    from jacopy.packages.generalized.bourbaki_exact import exact_bourbaki_context
    from jacopy.packages.generalized.bourbaki_precalculus import BourbakiPreCalculus

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = exact_bourbaki_context()
    U, V = vector_fields("U V")
    (z,) = BourbakiPreCalculus().z_sections("z")
    return reg, f, E, U, V, z


def test_prop_911_cites_the_declared_invariance_with_the_proof_registry():
    from jacopy.core.expr import Product
    from jacopy.packages.generalized.bourbaki_exact import prove_911

    reg, f, E, U, V, z = _exact_bourbaki()
    # f·z is typed only with the registry: the (7.8) declaration must ask it
    assert prove_911(E, U, V, Product(f, z), registry=reg).status == "CLOSED"
    assert prove_911(E, U, V, z, registry=reg).status == "CLOSED"  # twin


def test_a_declared_rule_that_does_not_fire_is_the_builders_residual(monkeypatch):
    import jacopy.packages.generalized._cited_rule as cr
    from jacopy.packages.generalized.bourbaki_exact import prove_911

    reg, _f, E, U, V, z = _exact_bourbaki()
    monkeypatch.setattr(cr, "try_fire_declared", lambda rule, start: None)
    res = prove_911(E, U, V, z, registry=reg)
    assert res.status == "RESIDUAL"
    assert "did not apply" in res.reason
    assert res.goal.rhs == Integer(0) and res.residual is not None


def test_leg_failed_is_the_verdict_on_the_builders_goal():
    from jacopy.core.expr import Symbol
    from jacopy.proof.legs import leg_failed
    from jacopy.proof.result import Goal, ProofResult

    a, b, c = Symbol("a"), Symbol("b"), Symbol("c")
    goal, leg_goal = Goal(a, b), Goal(c, Integer(0))
    out = leg_failed(goal, "x", ProofResult(goal=leg_goal, status="RESIDUAL", residual=c, reason="r"))
    assert out.goal == goal and out.status == "RESIDUAL" and out.residual == c and "x leg" in out.reason
    assert leg_failed(goal, "x", ProofResult.invalid(leg_goal, "bad")).status == "INVALID"
    assert leg_failed(goal, "x", ProofResult.invalid(leg_goal, "bad")).goal == goal
    with pytest.raises(ValueError):
        leg_failed(goal, "x", ProofResult(goal=leg_goal, status="CLOSED"))


def test_admissible_metric_compatibility_fails_on_its_own_goal():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle
    from jacopy.central.objects.frame import Frame
    from jacopy.packages.metric_affine.admissible import prove_admissible_implies_metric_compatible
    from jacopy.packages.metric_affine.e_connection import e_connection

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("local", "regular"))
    F = algebroid("F", Bundle("F"), declare=("local", "regular"))
    u, v = E.sections("u v")
    (y,) = F.sections("y")
    nabla, fr = e_connection(E), Frame("e", bundle=E.bundle)
    good = prove_admissible_implies_metric_compatible(E, nabla, fr, u, v, registry=reg)
    bad = prove_admissible_implies_metric_compatible(E, nabla, fr, u, y, registry=reg)
    assert good.status == "UNVERIFIED"
    assert bad.status == "INVALID"
    # the builder's claim ρ(e_a)(g(u,y)) = …, not the leg's [u,y] + [y,u] = g⁻¹Dg(u,y)
    assert str(bad.goal).startswith("ρ(e_a)(g(u,y))")
    assert "leg did not close" in bad.reason


def test_cited_jacobi_instance_that_does_not_close_is_the_consumers_residual():
    from jacopy.core.expr import Symbol
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.showcase import prove_hamiltonian_morphism
    from jacopy.packages.poisson.tilde import prove_d_tilde_squared_on_exacts

    P = poisson_structure(declare=("poisson",))
    a, b, c = Symbol("a"), Symbol("b"), Symbol("c")  # undeclared: the instance cannot type
    for res in (prove_hamiltonian_morphism(P, a, b, c), prove_d_tilde_squared_on_exacts(P, a, b, c)):
        assert res.status == "RESIDUAL"
        assert "Poisson-Jacobi" in res.reason


# --------------------------------------------------------------------- #
# E K-4: the rule's own registry, outside a proof context                #
# --------------------------------------------------------------------- #


def test_symplectic_hamiltonian_rule_types_with_its_own_registry():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.packages.poisson.symplectic import symplectic_engine, symplectic_structure

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (Y,) = vector_fields("Y")
    S = symplectic_structure()
    eng = symplectic_engine(S, registry=reg)
    out, steps = eng.expand(MultiEval(S.omega, S.hamiltonian(f), Y))
    assert steps and str(out) == "Y(f)"
    out2, _ = eng.expand(Act(Interior(S.hamiltonian(f)), S.omega))  # twin: the operator shape
    assert out2 != Act(Interior(S.hamiltonian(f)), S.omega)


# --------------------------------------------------------------------- #
# The engine's registry (one source): prove() and a bare expand agree    #
# --------------------------------------------------------------------- #


def test_bracket_bilinearity_zero_is_typed_with_the_engines_registry():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.objects import Bundle, functions
    from jacopy.core.expr import Product

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E", Bundle("E"), declare=("metric",))
    (u,) = E.sections("u")
    eng = algebroid_engine(E, registry=reg)
    node = E.bracket(Integer(0), Product(f, u))
    out, _ = eng.expand(node)  # no proof context: the engine's registry is the context
    assert out == Integer(0)
    assert prove(node, Integer(0), engine=eng, registry=reg).status == "CLOSED"
    # twin: an engine built without the registry cannot type f·u outside a proof
    bare, _ = algebroid_engine(E).expand(node)
    assert bare == node


def test_a_rules_own_registry_comes_before_the_context():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.objects import Bundle, functions
    from jacopy.core.expr import Product
    from jacopy.proof.registry_facts import registry_context

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E", Bundle("E"), declare=("metric",))
    (u,) = E.sections("u")
    node = E.bracket(Integer(0), Product(f, u))
    eng = algebroid_engine(E, registry=reg)
    with registry_context(PropertyRegistry()):  # the proof's registry declares no f
        out, _ = eng.expand(node)
    # the rule's own registry still types it (its own registry is first)
    assert out == Integer(0)


def test_the_engines_registry_survives_copies_and_is_shared():
    import copy

    eng = ExpansionEngine([], registry=PropertyRegistry())
    reg = eng.registry
    assert copy.copy(eng).registry is reg
    assert copy.deepcopy(eng).registry is reg
    assert eng.with_mode("foundational").registry is reg
    assert isinstance(pickle.loads(pickle.dumps(eng)).registry, PropertyRegistry)
    with pytest.raises(TypeError):
        ExpansionEngine([], registry=object())
    assert ExpansionEngine([]).registry is None


def test_a_rule_without_its_own_registry_asks_the_engines():
    # SharpEvaluation stores no registry: it asks the context, which outside a
    # proof is the engine's registry — the same verdict as in prove()
    from jacopy.central.objects import functions
    from jacopy.central.tangent.exterior import d
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson.core import SharpEvaluationDefinition, poisson_structure

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    P = poisson_structure()
    node = Pairing(d(g), P.sharp_vf(d(f)))
    rule = SharpEvaluationDefinition(P)
    with_reg, steps = ExpansionEngine([rule], registry=reg).expand(node)
    assert steps and with_reg != node
    eng = ExpansionEngine([rule])
    assert prove(node, with_reg, engine=eng, registry=reg).status == "CLOSED"
    # twin: no registry anywhere, f and g untyped, the rule stays inert
    assert eng.expand(node) == (node, [])


# --------------------------------------------------------------------- #
# SubstituteComponents: Γ data belongs to one connection, and is recorded #
# --------------------------------------------------------------------- #


def _components():
    from jacopy.central.objects import connection, functions
    from jacopy.central.objects import frame as mkframe
    from jacopy.packages.metric_affine import frame_components as FC

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    fr = mkframe(index_base=0)  # the positions "0", "1" of the data sets below
    c1, c2 = connection(), connection("∇'")
    G = lambda cn: FC.ConnectionCoefficient(cn.name, fr.name, "0", "0", "1",  # noqa: E731
                                            index_base=fr.index_base)
    return reg, f, fr, c1, c2, G


def test_gamma_components_without_a_connection_are_refused():
    from jacopy.packages.metric_affine.component_workflow import ComponentInput, SubstituteComponentsDefinition

    reg, f, fr, c1, c2, G = _components()
    data = ComponentInput(fr, dim=2, total=True)
    with pytest.raises(ValueError, match="belong to a connection"):
        data.set_gamma("0", "0", "1", f)
    # a total data set without a connection fills no Γ (not even its zeros)
    eng = ExpansionEngine([SubstituteComponentsDefinition(data)], registry=reg)
    assert prove(G(c1), G(c2), engine=eng, registry=reg).status != "CLOSED"


def test_substituted_components_are_a_recorded_caller_assumption():
    from jacopy.packages.metric_affine.component_workflow import ComponentInput, SubstituteComponentsDefinition

    reg, f, fr, c1, c2, G = _components()
    data = ComponentInput(fr, dim=2, connection=c1, total=True)
    data.set_gamma("0", "0", "1", f)
    eng = ExpansionEngine([SubstituteComponentsDefinition(data)], registry=reg)
    res = prove(G(c1), f, engine=eng, registry=reg)
    assert res.status == "CLOSED"
    recorded = [str(q) for q in res.requires if "user-supplied component data" in str(q)]
    assert len(recorded) == 1 and "connection ∇" in recorded[0]
    # the other connection's coefficient is not this data set's
    assert prove(G(c1), G(c2), engine=eng, registry=reg).status != "CLOSED"
    assert prove(G(c2), f, engine=eng, registry=reg).status != "CLOSED"


# --------------------------------------------------------------------- #
# math M-3: the declared Nambu FI at p = 1 reads its evaluated face      #
# --------------------------------------------------------------------- #


def test_nambu_leibniz_jacobi_at_p1_closes_under_the_declared_fi():
    from jacopy.central.objects import functions, vector_fields
    from jacopy.packages.poisson import nambu as nb

    reg = PropertyRegistry()
    F, G, H = functions("F G H", registry=reg)
    (Y,) = vector_fields("Y")
    N = nb.nambu_structure(p=1)
    res = nb.prove_nambu_leibniz_jacobi_on_exacts(N, (F,), (G,), (H,), (Y,), registry=reg)
    assert res.status == "CLOSED"
    assert any("declared Nambu FI" in str(q) for q in res.requires)
    # twin: without the declaration the identity stays open (honest)
    assert nb.prove_nambu_leibniz_jacobi_on_exacts(N, (F,), (G,), (H,), (Y,), registry=reg,
                                                   declare_fi=False).status == "RESIDUAL"


def test_nambu_fi_at_p1_does_not_close_a_wrong_sign():
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent.exterior import d
    from jacopy.core.expr import Neg, Sum
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson import nambu as nb

    reg = PropertyRegistry()
    F, G, H = functions("F G H", registry=reg)
    (Y,) = vector_fields("Y")
    N = nb.nambu_structure(p=1)
    kb = lambda o, e: nb.nambu_koszul_bracket(N, o, e)  # noqa: E731
    lhs = Pairing(kb(d(F), kb(d(G), d(H))), Y)
    wrong = Pairing(Sum(kb(kb(d(F), d(G)), d(H)), Neg(kb(d(G), kb(d(F), d(H))))), Y)
    eng = nb.nambu_engine(N, registry=reg)
    eng.register(nb.NambuFIDeclaration(N, reg))
    assert prove(lhs, wrong, engine=eng, registry=reg).status != "CLOSED"


# --------------------------------------------------------------------- #
# The non-metricity definition writes only well-typed steps              #
# --------------------------------------------------------------------- #


def test_nonmetricity_definition_steps_are_well_typed():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, connection, metric, vector_fields
    from jacopy.central.objects.kind import kind_of
    from jacopy.packages.metric_affine.e_connection import e_connection
    from jacopy.packages.metric_affine.metric import NonMetricityExpansionDefinition, nonmetricity

    def well_typed(out):
        terms = out.children if hasattr(out, "children") else (out,)
        return all(kind_of(t, None).known and kind_of(t, None).kind != "mismatch" for t in terms)

    X, Y, Z = vector_fields("X Y Z")
    q_tm = nonmetricity(connection(), metric("g"), X, Y, Z)
    rule = NonMetricityExpansionDefinition()
    assert rule.matches(q_tm) and well_typed(rule.rewrite(q_tm))
    E = algebroid("E", Bundle("E"), declare=("metric",))
    u, v, w = E.sections("u v w")
    q_e = nonmetricity(e_connection(E), metric("g", bundle=E.bundle), u, v, w)
    # an E-section acts on nothing without its anchor: inert, never u(g(v,w))
    assert not rule.matches(q_e)
    anchored = NonMetricityExpansionDefinition(E)
    assert anchored.matches(q_e) and well_typed(anchored.rewrite(q_e))
    with pytest.raises(ValueError):
        nonmetricity(e_connection(E), metric("g"), u, v, w)  # g on TM, ∇ on E



def test_twisted_fi_constructor_types_h_with_the_given_registry():
    from jacopy.central.objects import functions
    from jacopy.errors import JacoPyValueError
    from jacopy.packages.drinfeld.roytenberg import TwistedFIDeclaration
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)  # a function, known only to the registry
    N = nambu_structure(p=1)
    with pytest.raises(JacoPyValueError):
        TwistedFIDeclaration(N, h, reg)  # a known function is no 3-form
    # a declared rule of its structure (J-001, K-SAG F25-5 lane R): the structure
    # declares the twisted FI for THIS twist
    TwistedFIDeclaration(N.with_declarations(("twisted-fundamental-identity", h)), h)  # registry-free: not shown wrong, inert


# --------------------------------------------------------------------- #
# A caller's free index `s` never collides with a library bound index    #
# --------------------------------------------------------------------- #


def test_a_users_free_s_is_no_reason_to_refuse_an_indexed_formula():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, connection, metric
    from jacopy.central.objects import frame as mkframe
    from jacopy.packages.metric_affine.e_cartan import e_cartan_first_sides
    from jacopy.packages.metric_affine.e_connection import e_connection
    from jacopy.packages.metric_affine.frame_components import prove_cartan_first_structure
    from jacopy.packages.metric_affine.nonmetricity_forms import nonmetricity_form_component_formula
    from jacopy.central.objects.frame import Frame

    reg = PropertyRegistry()
    fr = mkframe()
    nabla = connection()
    res = prove_cartan_first_structure(nabla, fr, "s", "b", "c", registry=reg)
    twin = prove_cartan_first_structure(nabla, fr, "a", "b", "c", registry=reg)
    assert res.status == twin.status == "CLOSED"
    E = algebroid("E", Bundle("E"))
    e_cartan_first_sides(E, e_connection(E), Frame("e", bundle=E.bundle), "s", "b", "c")  # no ValueError
    nonmetricity_form_component_formula(nabla, metric("g"), fr, "a", "s", "c")
    with pytest.raises(ValueError):  # an explicit capturing label is still refused
        prove_cartan_first_structure(nabla, fr, "s", "b", "c", bound="s", registry=reg)
