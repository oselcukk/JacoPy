"""MERGE-F26-OC fix round 2 (K-SAG; the merged tree of lanes O and C).

* Item 1 (KO r2 M-1, lead decision "passes= is required in the API"): ``scalar_split`` /
  ``is_pullable_scalar`` / ``slot_split`` take a REQUIRED keyword ``passes`` (no default): the caller
  states what the pulled factor passes OUTSIDE its product (``()``: nothing; a slot rule: the head and
  the earlier slots), and the split judges those passes by THE order judgment it already asks inside the
  product. Every library call states it (an AST ratchet, scope from the code). The pulling rules of the
  algebroid / bourbaki / general-twist / metric-affine families declare it and leave ``UNDECLARED_RULES``.
* Item 3 (KO r2 M-3): THE slot pull (``slot_split``): a slot nothing is written before LEADS, its leading
  functions are pulled in place (lead decision A): ``ι_P(f_2·w)``, ``ι(f_2·X, z)``, ``L(f_2·Df, u, v)``,
  ``g_E(f_2·u, v)`` close; the passes of a NonCommuting operand stay refused.
* Item 4 (K1 r2 K-2): the research wedge pull's lead is derived from what is written before the factor,
  not from its position (``slot_split``); a witness.
* Item 5 (KC r2 K-2): a caller's code raising inside the engine reaches ``prove``, ``certify`` and
  ``show_equal`` through ONE named boundary (``caller_code_failure``)."""
from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.objects import Bundle, forms, functions, vector_fields
from jacopy.core.expr import Neg, Product, Sum
from jacopy.core.properties import NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove

ROOT = pathlib.Path(jacopy.__file__).resolve().parent  # the package that runs (an installed wheel too)
PULL_NAMES = ("scalar_split", "is_pullable_scalar", "slot_split")
METHODS = [None, "search"]


def _status(lhs, rhs, reg, engine, method):
    kw = {} if method is None else {"method": method}
    return prove(lhs, rhs, registry=reg, engine=engine, **kw).status


# -------------------------------------------------------------------------------------- item 1: the API
def test_the_pull_states_what_its_factor_passes():
    from jacopy.central.calculus.scalars import is_pullable_scalar, scalar_split, slot_split

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    (Xn,) = vector_fields("Xn")
    reg.declare(Xn, NonCommuting())
    with pytest.raises(TypeError):
        scalar_split(Product(f, Y), reg)  # noqa - the keyword is required
    with pytest.raises(TypeError):
        is_pullable_scalar(f, reg)
    with pytest.raises(TypeError):
        slot_split(Product(f, Y), reg)
    with pytest.raises(ValueError, match="leading slot passes nothing"):
        scalar_split(Product(f, Y), reg, passes=(X,), leads=True)
    # the passes are THE order judgment's: past a plain vector field, not past a NonCommuting one
    assert scalar_split(Product(f, Y), reg, passes=(X,)) == (f, Y)
    assert scalar_split(Product(f, Y), reg, passes=(Xn,)) is None
    assert scalar_split(Product(f, Y), reg, passes=(Xn,), anywhere=True) is None
    assert is_pullable_scalar(f, reg, passes=(X,)) and not is_pullable_scalar(f, reg, passes=(Xn,))


def test_the_slot_pull_leads_where_nothing_is_written_before():
    from jacopy.central.calculus.scalars import slot_pull_requirements, slot_split
    from jacopy.proof.judgment import Leads, admit

    reg = PropertyRegistry()
    f2, g = functions("f2 g", registry=reg)
    reg.declare(f2, NonCommuting())
    X, Y = vector_fields("X Y")
    assert slot_split(Product(f2, Y), reg, passes=()) == (f2, Y)  # leads: in place
    assert slot_split(Product(f2, Y), reg, passes=(X,)) is None  # passes X: a move
    reqs = slot_pull_requirements(Product(f2, Y), [f2], passes=(), registry=reg)
    assert Leads(f2) in reqs and admit(reqs, reg)


def _pull_calls_without_passes(tree):
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
            and (n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", None)) in PULL_NAMES
            and not any(k.arg == "passes" for k in n.keywords)]


def _pull_names_as_values(tree):
    """A pull handed on as a value (``_pull_out(op, arg, reg, is_pullable_scalar)``): its calls state nothing."""
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in PULL_NAMES
            and isinstance(n.ctx, ast.Load) and id(n) not in called]


def test_every_library_pull_states_its_passes():
    """No allow list: every call of a pull in the library states ``passes=`` explicitly, and no pull is
    handed on as a value (the scope is every module of ``jacopy``)."""
    missing, values = [], []
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT.parent).as_posix()
        missing += [f"{rel}:{ln}" for ln in _pull_calls_without_passes(tree)]
        values += [f"{rel}:{ln}" for ln in _pull_names_as_values(tree)]
    assert not missing, missing
    assert not values, values


_UNSTATED = '''
from jacopy.central.calculus.scalars import is_pullable_scalar, scalar_split


def _split(v, reg):
    return scalar_split(v, reg, anywhere=True)


def _classify(v, reg):
    return [c for c in v.children if is_pullable_scalar(c, reg, passes=())]


def _out(op, v, reg):
    return _pull_out(op, v, reg, is_pullable_scalar)
'''


def test_wrong_fix_a_pull_that_states_nothing_is_seen():
    tree = ast.parse(_UNSTATED)
    assert _pull_calls_without_passes(tree) == [6]
    assert _pull_names_as_values(tree) == [14]


# -------------------------------------------------------------------------------------- item 1 + 3: the rows
def _algebroid():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
    from jacopy.central.algebroid.context import LocalityOperator

    reg = PropertyRegistry()
    f, g, f2 = functions("f g f2", registry=reg)
    reg.declare(f2, NonCommuting())
    E = algebroid("E", Bundle("E"), declare=("lie",))
    u, v = E.sections("u v")
    (un,) = E.sections("un")
    reg.declare(un, NonCommuting())
    eng = algebroid_engine(E, registry=reg)

    def L(o, x, y):
        return LocalityOperator(E, o, x, y)

    return reg, eng, E, L, f, g, f2, u, v, un


def _locality_rows():
    reg, eng, E, L, f, g, f2, u, v, un = _algebroid()
    Df, Df2 = E.D(f), E.D(f2)
    refused = [  # KO r2 M-1: the pulled g passes a NonCommuting slot / a form holding f2
        ("L(Df, un, g v)", L(Df, un, Product(g, v)), Product(g, L(Df, un, v))),
        ("L(D f2, u, g v)", L(Df2, u, Product(g, v)), Product(g, L(Df2, u, v))),
        ("L(D f2, g u, v)", L(Df2, Product(g, u), v), Product(g, L(Df2, u, v))),
        ("L(Df, u, f2 v)", L(Df, u, Product(f2, v)), Product(f2, L(Df, u, v))),
        ("gE(u, f2 v)", E.metric(u, Product(f2, v)), Product(f2, E.metric(u, v))),
    ]
    closed = [  # the twins, and the leading pulls of item 3 (lead decision A)
        ("L(Df, u, g v)", L(Df, u, Product(g, v)), Product(g, L(Df, u, v))),
        ("L(Df, g un, v)", L(Df, Product(g, un), v), Product(g, L(Df, un, v))),
        ("L(f2 Df, u, v)", L(Product(f2, Df), u, v), Product(f2, L(Df, u, v))),
        ("L(f2 Df, u, g v)", L(Product(f2, Df), u, Product(g, v)), Product(f2, g, L(Df, u, v))),
        ("gE(f2 u, v)", E.metric(Product(f2, u), v), Product(f2, E.metric(u, v))),
        ("gE(un, f v)", E.metric(un, Product(f, v)), Product(f, E.metric(un, v))),
        ("rho(f2 u)", E.anchor(Product(f2, u)), Product(f2, E.anchor(u))),
    ]
    return reg, eng, refused, closed


@pytest.mark.parametrize("method", METHODS, ids=["expand", "search"])
def test_the_algebroid_pulls_judge_what_they_pass(method):
    reg, eng, refused, closed = _locality_rows()
    for label, lhs, rhs in refused:
        assert _status(lhs, rhs, reg, eng, method) == "RESIDUAL", label
    for label, lhs, rhs in closed:
        assert _status(lhs, rhs, reg, eng, method) == "CLOSED", label


def test_wrong_fix_the_locality_pull_without_its_passes_is_seen(monkeypatch):
    from jacopy.central.algebroid import rules as R
    from jacopy.central.calculus.scalars import scalar_split

    monkeypatch.setattr(R.LocalityMultilinearityDefinition, "_scalar_split",
                        lambda self, e, passes: scalar_split(e, self._registry, passes=()))
    monkeypatch.setattr(R.LocalityMultilinearityDefinition, "requirements", lambda self, e: ())
    reg, eng, refused, _ = _locality_rows()
    label, lhs, rhs = refused[0]
    assert _status(lhs, rhs, reg, eng, None) == "CLOSED", label


def _tangent():
    from jacopy.central.objects.multivector import bivector
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    f, g, f2 = functions("f g f2", registry=reg)
    reg.declare(f2, NonCommuting())
    (w,) = forms("w", degree=2)
    Pb = bivector("Pb")

    def iP(P, x, **kw):
        return Act(MultivectorInterior(P, **kw), x)

    return reg, tangent_engine(registry=reg), f, g, f2, w, Pb, iP


@pytest.mark.parametrize("method", METHODS, ids=["expand", "search"])
def test_the_bivector_interior_pulls_its_leading_functions(method):
    """KO r2 M-3: ``ι_P w = ⟨w, P⟩`` (the operand first): ``f_2`` leads ``f_2·w`` and is pulled in place;
    pulled out of the bivector slot it passes ``w`` and stays."""
    reg, eng, f, g, f2, w, Pb, iP = _tangent()
    assert _status(iP(Pb, Product(f2, w)), Product(f2, iP(Pb, w)), reg, eng, method) == "CLOSED"
    assert _status(iP(Pb, Product(g, f2, w)), Product(g, f2, iP(Pb, w)), reg, eng, method) == "CLOSED"
    assert _status(iP(Pb, Product(f, w)), Product(f, iP(Pb, w)), reg, eng, method) == "CLOSED"
    assert _status(iP(Product(f2, Pb), w, multivector_degree=2), Product(f2, iP(Pb, w)), reg, eng,
                   method) == "RESIDUAL"


def _bourbaki():
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.generalized import bourbaki_precalculus as BP

    reg = PropertyRegistry()
    f, f2 = functions("f f2", registry=reg)
    reg.declare(f2, NonCommuting())
    X, = vector_fields("X")
    (Xn,) = vector_fields("Xn")
    reg.declare(Xn, NonCommuting())
    Bq = BP.BourbakiPreCalculus()
    (z,) = Bq.z_sections("z")
    XE = Xe.exact_bourbaki_context("XE", quintet=Bq)
    return reg, Xe.exact_bourbaki_engine(XE, registry=reg), BP.BIota, f, f2, X, Xn, z


@pytest.mark.parametrize("method", METHODS, ids=["expand", "search"])
def test_the_bourbaki_interior_pulls_its_leading_functions(method):
    reg, eng, BIota, f, f2, X, Xn, z = _bourbaki()
    assert _status(BIota(Product(f2, X), z), Product(f2, BIota(X, z)), reg, eng, method) == "CLOSED"
    assert _status(BIota(X, Product(f, z)), Product(f, BIota(X, z)), reg, eng, method) == "CLOSED"
    assert _status(BIota(Xn, Product(f, z)), Product(f, BIota(Xn, z)), reg, eng, method) == "RESIDUAL"
    assert _status(BIota(X, Product(f2, z)), Product(f2, BIota(X, z)), reg, eng, method) == "RESIDUAL"


def _metrics():
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.packages.generalized import bourbaki_structure as BS
    from jacopy.packages.metric_affine.metric import MetricValue
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    reg = PropertyRegistry()
    f, f2 = functions("f f2", registry=reg)
    reg.declare(f2, NonCommuting())
    X, Y = vector_fields("X Y")
    Bq = BP.BourbakiPreCalculus()
    z, y = Bq.z_sections("z y")
    XE = Xe.exact_bourbaki_context("XE", quintet=Bq)
    chi = lambda s: Xe.ChiSec(XE, s)  # noqa: E731
    gm = lambda p, q: BS.BMetric(XE, p, q)  # noqa: E731
    gv = lambda p, q: MetricValue("g", p, q)  # noqa: E731
    return (reg, metric_affine_engine(registry=reg), BS.bourbaki_structure_engine(XE, registry=reg),
            f, f2, X, Y, chi, z, y, gm, gv)


def test_the_metric_values_pull_their_leading_function():
    """Item 3 (lead decision on fix round 2, question b): the metric-affine metric value and the Bourbaki
    R-valued metric lead in their first slot as the algebroid metric does (THE slot pull). On the
    metric-affine engine the search finds ``g(f_2·X, Y) = f_2·g(X, Y)``; the expansion's symmetric normal
    order moves the factor to the second slot first (a completeness note, K). The second slot keeps a moved
    factor's pull: ``g(X, f_2·Y)`` is RESIDUAL (derivable through the symmetry: a completeness note, K)."""
    reg, me, bs, f, f2, X, Y, chi, z, y, gm, gv = _metrics()
    assert _status(gv(Product(f2, X), Y), Product(f2, gv(X, Y)), reg, me, "search") == "CLOSED"
    assert _status(gv(X, Product(f, Y)), Product(f, gv(X, Y)), reg, me, None) == "CLOSED"
    for method in METHODS:
        assert _status(gm(Product(f2, chi(z)), chi(y)), Product(f2, gm(chi(z), chi(y))), reg, bs, method) == "CLOSED"
        assert _status(gv(X, Product(f2, Y)), Product(f2, gv(X, Y)), reg, me, method) == "RESIDUAL"
        assert _status(gm(chi(z), Product(f2, chi(y))), Product(f2, gm(chi(z), chi(y))), reg, bs, method) == \
            "RESIDUAL"


def test_wrong_fix_the_metric_values_without_the_lead_are_seen(monkeypatch):
    from jacopy.central.calculus import scalars as S

    real = S.scalar_split
    monkeypatch.setattr(S, "slot_split", lambda slot, registry=None, *, passes, anywhere=False, single_core=False,
                        constants_only=False: real(slot, registry, passes=tuple(passes), anywhere=anywhere,
                                                   single_core=single_core, constants_only=constants_only))
    reg, me, bs, f, f2, X, Y, chi, z, y, gm, gv = _metrics()
    assert _status(gv(Product(f2, X), Y), Product(f2, gv(X, Y)), reg, me, "search") == "RESIDUAL"
    assert _status(gm(Product(f2, chi(z)), chi(y)), Product(f2, gm(chi(z), chi(y))), reg, bs, None) == "RESIDUAL"


def _research():
    from jacopy.core.wedge import Wedge
    from jacopy.research.engine_assembly import assemble_engine

    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(f2, NonCommuting())
    a, b = forms("a b", degree=1)

    def run(lhs, rhs, method=None):
        kw = {} if method is None else {"method": method}
        return prove(lhs, rhs, engine=assemble_engine(lhs, rhs, registry=reg), registry=reg, **kw).status

    return run, Wedge, f2, a, b


def test_wrong_fix_the_slot_pull_without_its_lead_is_seen(monkeypatch):
    """Items 3 and 4 (K1 r2 K-2): the lead of THE slot pull is a behaviour, not a position test: without it
    the leading pulls of the bivector interior, the bourbaki interior, the algebroid metric and the research
    wedge are refused."""
    from jacopy.central.calculus import scalars as S

    real = S.scalar_split

    def no_lead(slot, registry=None, *, passes, anywhere=False, single_core=False, constants_only=False):
        return real(slot, registry, passes=tuple(passes), anywhere=anywhere, single_core=single_core,
                    constants_only=constants_only)

    monkeypatch.setattr(S, "slot_split", no_lead)
    reg, eng, _, _, f2, w, Pb, iP = _tangent()
    assert _status(iP(Pb, Product(f2, w)), Product(f2, iP(Pb, w)), reg, eng, None) == "RESIDUAL"
    reg, eng, BIota, _, f2, X, _, z = _bourbaki()
    assert _status(BIota(Product(f2, X), z), Product(f2, BIota(X, z)), reg, eng, None) == "RESIDUAL"
    reg, eng, refused, closed = _locality_rows()
    label, lhs, rhs = closed[4]
    assert _status(lhs, rhs, reg, eng, None) == "RESIDUAL", label


def test_the_research_wedge_pull_leads_by_what_is_written_before(monkeypatch):
    """K1 r2 K-2: the research wedge factor rule's lead is THE slot pull's (nothing is written before the
    first factor), a behaviour: the rule fires on ``(f_2·a) ∧ b`` and its step is the proof's; not on
    ``a ∧ (f_2·b)`` (``f_2`` passes ``a``). Without the lead the rule does not fire there (the verdict stays
    CLOSED through the wedge normal form's own leading pull: one class of pulls for both engines)."""
    from jacopy.central.calculus import scalars as S
    from jacopy.research.engine_assembly import WedgeScalarFactorDefinition, assemble_engine

    _, Wedge, _, a, b = _research()
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(f2, NonCommuting())
    rule = WedgeScalarFactorDefinition(reg)
    lead, behind = Wedge(Product(f2, a), b), Wedge(a, Product(f2, b))
    assert rule.matches(lead) and not rule.matches(behind)
    rhs = Product(f2, Wedge(a, b))
    r = prove(lead, rhs, engine=assemble_engine(lead, rhs, registry=reg), registry=reg)
    assert r.status == "CLOSED" and r.chain.steps[0].rule == rule.name
    real = S.scalar_split
    monkeypatch.setattr(S, "slot_split", lambda slot, registry=None, *, passes, anywhere=False, single_core=False,
                        constants_only=False: real(slot, registry, passes=tuple(passes), anywhere=anywhere))
    assert not rule.matches(lead)


def test_the_round_two_classes_left_undeclared_rules():
    from tests.test_contract_rule_requirements import UNDECLARED_RULES

    for q in ("jacopy.central.algebroid.rules.LocalityMultilinearityDefinition",
              "jacopy.central.algebroid.rules.MetricBilinearityDefinition",
              "jacopy.central.algebroid.rules.AnchorLinearityDefinition",
              "jacopy.central.objects.endomorphism.EndoLinearityDefinition",
              "jacopy.packages.generalized.bourbaki_structure.BLieREDerivationDefinition",
              "jacopy.packages.generalized.general_twist.PsiLinearityDefinition",
              "jacopy.packages.metric_affine.rules.ConnectionDirectionLinearityDefinition"):
        assert q not in UNDECLARED_RULES, q
    # 159: item 6b of F26-MEK removed two listed package rules (SharpSlotWedgeNormalizeDefinition,
    # PoissonSharpSlotAlternatingNormalizeDefinition) with their classes
    # 158: MEK-instance fix 1 (579cad9) removed FISharpPairingSwapDefinition from the list
    assert len(UNDECLARED_RULES) == 158


# -------------------------------------------------------------------------------------- item 4: K-5
def test_no_content_holding_value_node_enters_a_leibniz_split():
    """K1 r2 K-5: ``written_before_operand`` is stated by the OPERATOR classes (``Derivation``); the library
    nodes that hold content but are no derivation (a metric value, a bracket value, ``♯``, ``♭``, ``⋆`` …)
    never enter the product rule's Leibniz split: none defines ``splits_over_product`` or ``leibniz``, and a
    non-derivation is certified only as a commutator of derivations. Derived from the code, no list."""
    pytest.importorskip("sympy")  # walks every module, jacopy.oracle included (sympy extra)
    import importlib
    import pkgutil

    import jacopy
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Derivation
    from jacopy.core.expr import Expr

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)
    stack, seen, holding = list(Expr.__subclasses__()), set(), []
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        stack.extend(c.__subclasses__())
        if c.__module__.startswith("jacopy.") and "rewritable_slots" in vars(c) and not issubclass(c, Derivation):
            holding.append(c)
    assert len(holding) >= 10
    for c in holding:
        assert not issubclass(c, Commutator), c
        for name in ("splits_over_product", "leibniz"):
            assert not any(name in vars(k) for k in c.__mro__ if k is not object), (c, name)


# -------------------------------------------------------------------------------------- item 5: KC r2 K-2
def _raising_world():
    from jacopy.central.objects.form import Form
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.wedge import Wedge

    class _BadForm(Form):
        def __init__(self, name):
            super().__init__(name, degree=1)
            self._key = "k"

        def _repr_inner(self):
            raise RuntimeError("caller repr")

    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    K = _BadForm("Kb")
    return reg, tangent_engine(registry=reg), Wedge(K, a), Neg(Wedge(a, K))


def test_a_callers_error_reaches_every_entry_through_one_boundary():
    from jacopy.errors import ProofFailure
    from jacopy.proof.result import Goal, certify
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.proof.verifier import show_equal

    reg, eng, lhs, rhs = _raising_world()
    text = "the engine raised RuntimeError: caller repr"
    r = prove(lhs, rhs, registry=reg, engine=eng)
    assert r.status == "RESIDUAL" and text in r.reason
    chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
    c = certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
    assert c.status == "RESIDUAL" and text in c.reason
    assert any(isinstance(getattr(q, "key", None), tuple) and q.key[:1] == ("caller-opaque",) for q in c.requires)
    with pytest.raises(ProofFailure, match="the engine raised RuntimeError"):
        show_equal(lhs, rhs, registry=reg, engine=eng)


def test_wrong_fix_certify_without_the_boundary_is_seen(monkeypatch):
    from jacopy.proof import result as RES
    from jacopy.proof.result import Goal
    from jacopy.proof.strategies import ExpandAndSimplify

    reg, eng, lhs, rhs = _raising_world()
    chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
    monkeypatch.setattr(RES, "raised_in_callers_code", lambda exc: False)
    with pytest.raises(RuntimeError, match="caller repr"):
        RES.certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)


def test_a_library_error_in_certify_is_not_swallowed(monkeypatch):
    from jacopy.proof import result as RES
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import Goal

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    # a builtin that raises (no frame outside the library and the standard library): a library error
    monkeypatch.setattr(RES, "goal_gate", {}.__getitem__)
    with pytest.raises(TypeError):
        RES.certify(Goal(f, f), ProofChain([]), registry=reg)


# -------------------------------------------------------------------------------------- item 2: KO r2 M-2 (K)
def test_the_sharp_leibniz_search_closure_passes_nothing_the_judgment_refuses():
    """KO r2 M-2, traced (fix round 2): the search closes ``♯α_n(f·g) = ♯α_n(f)·g + f·♯α_n(g)`` by the
    vector field's Leibniz rule: ``g`` stays behind ``♯α_n(f)`` and ``f`` passes the vector field (lead
    decision A: nothing is written before a vector field's operand), no move the order judgment refuses.
    The expansion's residual comes from the slot pull writing ``g`` in front of ``Π(α_n, df)``
    (``Π(α_n, df·g) = g·Π(α_n, df)``), which the sort then may not reorder: the right pull
    (``Π(α_n, df)·g``) is a completeness note, not this round."""
    from jacopy.packages.poisson.core import SharpVF, poisson_engine, poisson_structure

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (an,) = forms("an", degree=1)
    reg.declare(an, NonCommuting())
    P = poisson_structure("Pi")
    eng = poisson_engine(registry=reg, structures=(P,))
    sh = SharpVF(P.pi, an)
    lhs, rhs = Act(sh, Product(f, g)), Sum(Product(Act(sh, f), g), Product(f, Act(sh, g)))
    r = prove(lhs, rhs, registry=reg, engine=eng, method="search")
    assert r.status == "CLOSED"
    rules = [s.rule for s in r.chain.steps]
    assert "product-rule" in rules
