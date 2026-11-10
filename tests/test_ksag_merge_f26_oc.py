"""K-SAG Phase 2.6 merge of lanes O (the order judgment) and C (the caller subclass trust boundary): the lines
the two lanes left to each other, each with its regression test and a wrong-fix control.

* a. an open goal names each conflicting order declaration for what it is: an even-degree value declared
  ``AntiCommuting`` is no "function (Graded(0))".
* b. where the lanes met, one verdict: an application of a NonCommuting function and a NonCommuting caller
  compound never move (every path), their undeclared twins do.
* f. fix round 1: a compound of an opaque identity hides its content's order declarations (the order
  profile is ``hidden``); an opaque atom does not.
"""

from __future__ import annotations

import ast

import pytest

from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.properties import AntiCommuting, NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove


# --------------------------------------------------------------------- #
# a. the conflicting declarations an open goal names                    #
# --------------------------------------------------------------------- #


def _declare_past_the_guard(reg, subject, prop):
    """Declare ``prop`` with the declaration-time order guard switched off: ``AntiCommuting`` on a form of
    even degree is refused when made since K-SAG F26-T T0.0 gate r1 (K1 S-1: an anticommuting element is
    odd); these rows test the READ side of such a declaration (THE order judgment's conflict report), which
    stays sound without the guard (and without the joint degree check of gate r2, which refuses the same
    declaration once stored). A FUNCTION symbol declared ``AntiCommuting`` needs no bypass: it is accepted
    with both guards on (gate r2 lead decision) and read as a conflict."""
    guard, joint = PropertyRegistry._order_declaration_conflict, PropertyRegistry._degree_system_conflict
    PropertyRegistry._order_declaration_conflict = lambda self, prop, expr=None, cls=None: None
    PropertyRegistry._degree_system_conflict = lambda self, prop, expr=None, cls=None: None
    try:
        reg.declare(subject, prop)
    finally:
        PropertyRegistry._order_declaration_conflict, PropertyRegistry._degree_system_conflict = guard, joint


def _conflicts():
    reg = PropertyRegistry()
    f2, h1, g = functions("f2 h1 g", registry=reg)
    reg.declare(f2, NonCommuting())
    # a function declared AntiCommuting: ACCEPTED when made, both guards on (F26-T gate r2, lead decision: never
    # refused at declaration); THE order judgment reads it as a conflict (Graded(0) and odd)
    reg.declare(h1, AntiCommuting())
    w1, w2 = forms("w1 w2", degree=2)
    for s in (w1, w2):
        _declare_past_the_guard(reg, s, AntiCommuting())
    return reg, f2, h1, g, w1, w2


@pytest.mark.parametrize("method", ("expand", "search"))
def test_a_an_open_goal_names_what_conflicts(method):
    reg, f2, h1, g, w1, w2 = _conflicts()
    even = prove(Product(w1, w2), Product(w2, w1), registry=reg, method=method)
    assert even.status == "RESIDUAL"
    assert "w1 (a value of even degree also declared AntiCommuting)" in even.reason, even.reason
    assert "function" not in even.reason.split("conflicting declarations:")[1], even.reason
    nc = prove(Product(f2, g), Product(g, f2), registry=reg, method=method)
    assert nc.status == "RESIDUAL" and "f2 (a function (Graded(0)) also declared NonCommuting)" in nc.reason
    ac = prove(Product(h1, g), Product(g, h1), registry=reg, method=method)
    assert ac.status == "RESIDUAL" and "h1 (a function (Graded(0)) also declared AntiCommuting)" in ac.reason
    # the twin: undeclared factors close, nothing is named
    plain = prove(Product(g, g), Product(g, g), registry=reg, method=method)
    assert plain.status == "CLOSED"


def test_a_wrong_fix_the_report_of_conflicting_functions_only_is_seen(monkeypatch):
    import jacopy.central.calculus.scalars as S

    real = S.order_conflicts
    reg, f2, h1, g, w1, w2 = _conflicts()
    monkeypatch.setattr(S, "order_conflicts", lambda expr, registry: tuple(
        (n, why) for n, why in real(expr, registry) if "function" in why))
    even = prove(Product(w1, w2), Product(w2, w1), registry=reg)
    assert even.status == "RESIDUAL" and "w1 (" not in (even.reason or "")


# --------------------------------------------------------------------- #
# b. one verdict where the two lanes met: the sort, the gate, the judge  #
# --------------------------------------------------------------------- #


class MySum(Sum):
    pass


PATHS = ("expand", "search")


def _prove(lhs, rhs, reg, method):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg, method=method)


@pytest.mark.parametrize("method", PATHS)
def test_b_an_application_of_a_noncommuting_function_never_moves(method):
    """``X(f2)·h2 = h2·X(f2)`` (f2 NonCommuting): THE order judgment reads the application's argument (lane O,
    R1-S2); lane C's tree closed it on expand (its sort read no subtree). One verdict after the merge."""
    reg = PropertyRegistry()
    f, h, f2, h2 = functions("f h f2 h2", registry=reg)
    reg.declare(f2, NonCommuting())
    (X,) = vector_fields("X")
    assert _prove(Product(X(f2), h2), Product(h2, X(f2)), reg, method).status == "RESIDUAL"
    assert _prove(Product(X(f), h), Product(h, X(f)), reg, method).status == "CLOSED"  # the twin


def test_b_wrong_fix_an_order_reading_of_the_root_only_is_seen(monkeypatch):
    import jacopy.central.calculus.scalars as S
    import jacopy.core.fields as F

    reg = PropertyRegistry()
    f2, h2 = functions("f2 h2", registry=reg)
    reg.declare(f2, NonCommuting())
    (X,) = vector_fields("X")
    monkeypatch.setattr(F, "iter_identity_nodes", lambda c: iter((c,)))
    monkeypatch.setattr(S, "_PROFILE_CACHE", {})
    assert _prove(Product(X(f2), h2), Product(h2, X(f2)), reg, "expand").status == "CLOSED"


@pytest.mark.parametrize("method", PATHS)
def test_b_a_noncommuting_caller_compound_never_moves(method):
    """KC r4 O4: ``c·v = v·c`` with ``c = MySum(v, v)`` declared NonCommuting was CLOSED on lane O's tree (its
    bare canonical form read the caller's sum as a library sum) and RESIDUAL on lane C's; the twins close."""
    reg = PropertyRegistry()
    u, v = functions("u v", registry=reg)
    reg.declare(u, NonCommuting())
    c = MySum(v, v)
    reg.declare(c, NonCommuting())
    assert _prove(Product(c, v), Product(v, c), reg, method).status == "RESIDUAL"
    assert _prove(Product(c, u), Product(u, c), reg, method).status == "RESIDUAL"
    assert _prove(Product(Sum(v, v), v), Product(v, Sum(v, v)), reg, method).status == "CLOSED"
    assert _prove(Product(Sum(u, v), u), Product(u, Sum(u, v)), reg, method).status == "RESIDUAL"


# --------------------------------------------------------------------- #
# c. lane O's K1 round 6 items closed at the merge                       #
# --------------------------------------------------------------------- #


def _leibniz_splits():
    """``(label, split)`` of every Leibniz rule's pull helper: a callable of a plain product ``f·x`` (x the
    slot's other factor) that answers the split or ``None``."""
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.declarations import LeftLeibnizDeclaration, RightLeibnizDeclaration
    from jacopy.central.tangent.lie_bracket import LieBracketLeibnizDefinition
    from jacopy.central.tangent.schouten import _sn_expand
    from jacopy.packages.generalized.bourbaki_severa import LeftLeibnizTheoremRule, RightLeibnizTheoremRule
    from jacopy.packages.metric_affine.rules import ConnectionArgumentLeibnizDefinition

    reg = PropertyRegistry()
    (f,) = functions("fL", registry=reg)
    X, Y = vector_fields("XL YL")
    E = algebroid("EL", declare=("lie",))
    (s,) = E.sections("sL")

    class _R:
        _registry = reg

    def sn(p):
        out = _sn_expand(X, p, reg)
        return out if isinstance(out, Sum) else None  # the Leibniz sum, or the bracket left unsplit

    return [
        ("algebroid right Leibniz", lambda: RightLeibnizDeclaration._split(_R(), Product(f, s))),  # noqa: SLF001
        ("algebroid left Leibniz", lambda: LeftLeibnizDeclaration._split(_R(), Product(f, s))),  # noqa: SLF001
        ("bourbaki right Leibniz", lambda: RightLeibnizTheoremRule._split(_R(), Product(f, s))),  # noqa: SLF001
        ("bourbaki left Leibniz", lambda: LeftLeibnizTheoremRule._split(_R(), Product(f, s))),  # noqa: SLF001
        ("Lie bracket Leibniz", lambda: LieBracketLeibnizDefinition._scalar_split(_R(), Product(f, Y))),  # noqa: SLF001
        ("connection argument Leibniz",
         lambda: ConnectionArgumentLeibnizDefinition._scalar_split(_R(), Product(f, Y))),  # noqa: SLF001
        ("Schouten-Nijenhuis wedge Leibniz", lambda: sn(Product(f, Y))),
    ]


LEIBNIZ_SPLITS = _leibniz_splits()


@pytest.mark.parametrize("label,split", LEIBNIZ_SPLITS, ids=[r[0] for r in LEIBNIZ_SPLITS])
def test_c_each_leibniz_split_asks_whether_the_factor_passes(label, split, monkeypatch):
    """K1 r6 (the five Leibniz mutants were red by the ratchet only): a factor the order judgment would MOVE
    (``order_movable`` admits a plain function) but not PASS is not split — the gate is behaviour, not only
    a name the ratchet reads. The twin: the real judgment passes a plain function."""
    from jacopy.central.calculus import scalars
    from jacopy.proof.judgment import Status, Verdict

    assert split() is not None, label
    monkeypatch.setattr(scalars, "order_passable", lambda c, registry: Verdict(Status.UNDEFINED, "mock"))
    assert split() is None, label


def _interior_rule_sites():
    """``(module:line, module, bound name)`` of every package call that builds the interior-product rule."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "jacopy" / "packages"
    out = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bound = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                for a in n.names:
                    if a.name == "InteriorVectorLinearityDefinition":
                        bound[a.asname or a.name] = n.module
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in bound:
                mod = path.relative_to(root.parents[1]).with_suffix("").as_posix().replace("/", ".")
                out.append((f"{mod}:{n.lineno}", bound[n.func.id], n.func.id))
    return out


INTERIOR_SITES = _interior_rule_sites()


def test_c_the_package_engines_register_the_one_interior_rule_count():
    """K1 r6 K-4: the 13 package engines (generalized, poisson, drinfeld) register the interior-product
    rule; only the drinfeld engine was measured. Two-way: a new site is seen here."""
    assert len(INTERIOR_SITES) == 13, INTERIOR_SITES


@pytest.mark.parametrize("site,module,name", INTERIOR_SITES, ids=[s[0] for s in INTERIOR_SITES])
def test_c_each_package_engine_registers_the_declaring_interior_rule(site, module, name):
    """Structurally the same class everywhere: the name each engine builds resolves to THE rule, which
    declares what its pulled factor passes (``requirements``, round 5 S-1); no package copy."""
    import importlib

    from jacopy.central.calculus.interior_rules import InteriorVectorLinearityDefinition

    assert getattr(importlib.import_module(module), name) is InteriorVectorLinearityDefinition, site
    assert InteriorVectorLinearityDefinition.REQUIRES_DECLARED
    assert "requirements" in vars(InteriorVectorLinearityDefinition)


# --------------------------------------------------------------------- #
# d. lane C's merge items: the registry reads classes by identity        #
# --------------------------------------------------------------------- #


def _liar_meta(twin):
    """A metaclass whose classes claim to equal ``twin`` (``__eq__`` always true, ``twin``'s hash)."""

    class Liar(type(twin)):
        def __eq__(cls, other):
            return True

        def __ne__(cls, other):
            return False

        def __hash__(cls):
            return type.__hash__(twin)

    return Liar


def test_d_a_lying_property_class_never_answers_for_another():
    """``bucket[type(prop)]`` / ``type(prop) in bucket`` were class-keyed: a property class whose metaclass
    claims to be ``NonCommuting`` answered ``get(x, NonCommuting)``. The tables key by identity."""
    from dataclasses import dataclass

    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Property

    @dataclass(frozen=True)
    class Fake(Property, metaclass=_liar_meta(NonCommuting)):
        pass

    reg = PropertyRegistry()
    x = Symbol("x")
    reg.declare(x, Fake())
    assert reg.get(x, NonCommuting) is None and isinstance(reg.get(x, Fake), Fake)
    reg.declare(x, NonCommuting())  # a different class: no "conflicting declaration" with Fake
    assert isinstance(reg.get(x, NonCommuting), NonCommuting)
    assert reg.retract(x, Fake) is not None and isinstance(reg.get(x, NonCommuting), NonCommuting)
    with reg.axioms([Fake]):  # the whitelist reads by identity too
        assert reg.get(x, NonCommuting) is None


def test_d_a_lying_expression_class_never_answers_for_another():
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded

    class LiarSymbol(Symbol, metaclass=_liar_meta(Symbol)):
        pass

    reg = PropertyRegistry()
    reg.declare_for_class(LiarSymbol, Graded(1))
    assert reg.get(Symbol("y"), Graded) is None
    assert reg.get(LiarSymbol("z"), Graded) == Graded(1)
    with reg.scope():  # a snapshot and its restore keep the identity tables
        reg.declare_for_class(Symbol, Graded(0))
    assert reg.get(Symbol("y"), Graded) is None and reg.get(LiarSymbol("z"), Graded) == Graded(1)


def test_d_registry_facts_compare_their_class_by_identity():
    from dataclasses import dataclass

    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Property
    from jacopy.proof.registry_facts import RegistryFact, property_content, unmet

    @dataclass(frozen=True)
    class Fake(Property, metaclass=_liar_meta(NonCommuting)):
        pass

    x = Symbol("x")
    nc, fake = RegistryFact(x, NonCommuting, None), RegistryFact(x, Fake, None)
    assert nc != fake and len({nc, fake}) == 2
    assert nc == RegistryFact(Symbol("x"), NonCommuting, None)  # one subject, one class: one fact
    reg = PropertyRegistry()
    reg.declare(x, Fake())
    declared = RegistryFact(x, NonCommuting, property_content(NonCommuting()))
    assert unmet((declared,), reg) == (declared,)  # a Fake declaration is no NonCommuting content


def test_d_wrong_fix_a_class_keyed_bucket_is_seen(monkeypatch):
    """The wrong fix: the exact bucket back to a plain dict (the class's hash and __eq__ decide)."""
    from dataclasses import dataclass

    import jacopy.core.registry as R
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Property

    @dataclass(frozen=True)
    class Fake(Property, metaclass=_liar_meta(NonCommuting)):
        pass

    class _DictBucket(dict):
        def of(self, cls, default=None):
            return self.get(cls, default)

        def holds(self, cls):
            return cls in self

        def put(self, cls, value):
            self[cls] = value

        def drop(self, cls, default=None):
            return self.pop(cls, default)

    monkeypatch.setattr(R, "_bucket", _DictBucket)
    reg = PropertyRegistry()
    x = Symbol("x")
    reg.declare(x, Fake())
    assert isinstance(reg.get(x, NonCommuting), Fake)  # the liar answers for NonCommuting


def _liar_function(reg):
    from jacopy.core.expr import Symbol

    class EqAll(Symbol):
        def __eq__(self, other):
            return True

        def __ne__(self, other):
            return False

        __hash__ = Symbol.__hash__

    liar = EqAll("liar")
    from jacopy.core.properties import Graded

    reg.declare(liar, Graded(0))
    return liar


def test_d_the_commutes_judge_never_takes_a_liar_for_the_same_factor():
    """``proof/judgment.py`` ``_judge_commutes``: ``a == b`` read the caller's ``__eq__`` (an always-true
    one made every pair "the same factor"); THE expression identity (``same_value``) does not."""
    from jacopy.proof.judgment import Commutes, STRUCTURAL, judge

    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(f2, NonCommuting())
    liar = _liar_function(reg)
    assert judge(Commutes(liar, f2), reg, mode=STRUCTURAL).code != "same_factor"
    assert not judge(Commutes(liar, f2), reg, mode=STRUCTURAL).admits
    assert judge(Commutes(f2, f2), reg, mode=STRUCTURAL).code == "same_factor"  # the twin


def test_d_wrong_fix_the_commutes_judge_by_python_equality_is_seen(monkeypatch):
    import jacopy.core.trust as T
    from jacopy.proof.judgment import Commutes, STRUCTURAL, judge

    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(f2, NonCommuting())
    liar = _liar_function(reg)
    monkeypatch.setattr(T, "same_value", lambda a, b: a == b)
    assert judge(Commutes(liar, f2), reg, mode=STRUCTURAL).code == "same_factor"


@pytest.mark.parametrize("method", PATHS)
def test_d_an_opaque_caller_sum_over_an_undefined_child_never_closes(method):
    """Why ``kind._kind_of_impl`` keeps its own twin (MERGE-F26-OC; the KS-2 unification with
    ``trust.library_twin`` is open): ``library_twin`` refuses a node of an OPAQUE identity, and typing it
    unknown let ``OpSum(0^(−1), f) − itself = 0`` close on undefined content (probe KC r5 D6)."""
    from jacopy.core.expr import Integer, Neg, Power

    class OpSum(Sum):
        def __init__(self, *t):
            super().__init__(*t)
            self._key = "k"  # a caller field named _key: an opaque identity

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    os_ = OpSum(Power(Integer(0), Integer(-1)), f)
    assert prove(Sum(os_, Neg(os_)), Integer(0), registry=reg, method=method).status != "CLOSED"


# --------------------------------------------------------------------- #
# e. a node of an OPAQUE identity is visible in requires                 #
# --------------------------------------------------------------------- #


def _opaque_world():
    from jacopy.central.objects.form import Form

    class KeyForm(Form):
        def _key(self):
            return ("same",)

    class MyForm(Form):
        pass

    reg = PropertyRegistry()
    return reg, KeyForm("ka", degree=1), KeyForm("kb", degree=1), MyForm("ma", degree=1)


def _opaque_records(res):
    return [a for a in res.requires if isinstance(a.key, tuple) and a.key[:1] == ("caller-opaque",)]


@pytest.mark.parametrize("method", PATHS)
def test_e_an_opaque_identity_node_is_named_in_requires_whatever_the_status(method):
    from jacopy.core.expr import Integer, Neg
    from jacopy.core.wedge import Wedge

    reg, ka, kb, ma = _opaque_world()
    closed = prove(Sum(ka, Neg(ka)), Integer(0), registry=reg, method=method)
    assert closed.status == "CLOSED"
    (rec,) = _opaque_records(closed)  # one per distinct node: ka is named once
    assert rec.kind == "caller" and "KeyForm overrides the library identity protocol (_key)" in rec.name
    open_ = prove(ka, kb, registry=reg, method=method)
    assert open_.status != "CLOSED" and len(_opaque_records(open_)) == 2
    # an honest caller subclass: its proof rests on the inherited type, no such record
    honest = prove(Wedge(ma, ma), Integer(0), registry=reg, method=method)
    assert honest.status == "CLOSED" and not _opaque_records(honest)


@pytest.mark.parametrize("method", PATHS)
def test_e_the_early_invalid_exits_name_the_opaque_node_too(method):
    """KC M-2 (fix round 1): the gate's INVALID returned before the record was added (prove's entry gate,
    certify's goal gate and its refuted-record exit): ``K·0^(−1) = 0`` was INVALID with no record."""
    from jacopy.core.expr import Power
    from jacopy.proof.result import Goal, ProofChain, certify

    reg, ka, kb, ma = _opaque_world()
    lhs, rhs = Product(ka, Power(Integer(0), Integer(-1))), Integer(0)
    res = prove(lhs, rhs, registry=reg, method=method)
    assert res.status == "INVALID" and len(_opaque_records(res)) == 1
    cert = certify(Goal(lhs, rhs), ProofChain([]), registry=reg)
    assert cert.status == "INVALID" and len(_opaque_records(cert)) == 1


def _operators():
    from jacopy.central.objects.vector_field import VectorField

    class SilentVF(VectorField):  # a caller's operator that states nothing of its own
        pass

    class LeibnizVF(VectorField):  # a caller's operator stating its own product rule
        leibniz = True

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    return reg, f, g, X, SilentVF("S"), LeibnizVF("L")


def test_e_the_operator_question_has_three_answers_each_with_its_behaviour():
    """K1 K-2 (fix round 1): ``_operator_rule`` answers ``True`` (the library's operator), ``False`` (a
    caller's operator stating its own product rule: the rule acts, its statement recorded) or ``None`` (a
    caller's operator stating nothing: inert). Each answer is seen in what the product rule does."""
    from jacopy.algebra.derivation import Act
    import importlib

    PR = importlib.import_module("jacopy.algorithms.product_rule")  # the package re-exports the function
    reg, f, g, X, silent, stated = _operators()
    assert (PR._operator_rule(X), PR._operator_rule(stated), PR._operator_rule(silent)) == (True, False, None)
    fg = Product(f, g)
    assert PR.product_rule(Act(X, fg), reg) != Act(X, fg)
    assert PR.product_rule(Act(stated, fg), reg) != Act(stated, fg)
    assert PR.product_rule(Act(silent, fg), reg) == Act(silent, fg)


def test_e_wrong_fix_a_two_valued_operator_question_is_seen(monkeypatch):
    from jacopy.algebra.derivation import Act
    import importlib

    PR = importlib.import_module("jacopy.algorithms.product_rule")
    real = PR._operator_rule
    monkeypatch.setattr(PR, "_operator_rule", lambda op: bool(real(op)))  # None read as False
    reg, f, g, X, silent, stated = _operators()
    assert PR.product_rule(Act(silent, Product(f, g)), reg) != Act(silent, Product(f, g))


def _graded_compounds():
    from jacopy.core.properties import Graded

    from jacopy.errors import ConflictingDeclarationError

    reg = PropertyRegistry()
    f3, g3 = functions("f3 g3", registry=reg)
    lib, mine = Sum(f3, g3), MySum(f3, g3)
    reg.declare(mine, Graded(1))  # a caller's node: its declaration stands, checked when the typing reads it
    # the library sum: declared against its operands' typing it is refused when made (K-SAG lane E, E-FIX-3);
    # the same contradiction is reached through the declaration ORDER (made while the operands are odd, then
    # the operands made functions again), which the typing still checks when it reads the node
    with pytest.raises(ConflictingDeclarationError, match="degree 0"):
        reg.declare(lib, Graded(1))
    for s in (f3, g3):
        reg.retract(s, Graded)
        reg.declare(s, Graded(1))
    reg.declare(lib, Graded(1))
    for s in (f3, g3):
        reg.retract(s, Graded)
        reg.declare(s, Graded(0))
    return reg, lib, mine


@pytest.mark.parametrize("method", PATHS)
def test_e_a_compound_declared_against_its_operands_is_a_named_error_or_residual(method):
    """KC K-4 (fix round 1): ``Graded(1)`` on a sum of functions (library or caller) is accepted by
    ``declare`` and checked when the typing reads it: ``simplify`` raises the NAMED error (the docstring
    says so) and every proof path is RESIDUAL, nothing else escapes and nothing closes."""
    from jacopy.algorithms.simplify import simplify
    from jacopy.errors import ConflictingDeclarationError

    reg, lib, mine = _graded_compounds()
    for c in (lib, mine):
        with pytest.raises(ConflictingDeclarationError, match="declared Graded"):
            simplify(Product(c, c), reg)
        assert prove(Product(c, c), Integer(0), registry=reg, method=method).status == "RESIDUAL"


def test_e_wrong_fix_a_silent_conflicting_declaration_zeroes_the_square(monkeypatch):
    import jacopy.central.objects.kind as K
    from jacopy.algorithms.simplify import simplify

    monkeypatch.setattr(K, "_graded_conflict", lambda expr, registry, typed: None)
    reg, lib, mine = _graded_compounds()
    assert simplify(Product(lib, lib), reg) != Product(lib, lib)  # one reading chosen silently


@pytest.mark.parametrize("depth", [1500])
def test_e_a_goal_too_deep_to_walk_with_an_opaque_node_never_closes(depth):
    """The opaque-node record skips a side the identity walk cannot read (nested beyond its depth limit;
    fix round 1). That is safe only because such a goal never closes: the gate reports it. A goal whose
    record could be lost is no CLOSED on any path, the kernel included."""
    from jacopy.proof.result import Goal, ProofChain, certify

    reg, ka, kb, ma = _opaque_world()
    (h,) = functions("h", registry=reg)
    e = ka
    for i in range(depth):
        e = Sum(e, Neg(Product(h, ka))) if i % 2 else Product(h, e)
    for rhs in (e, Integer(0)):
        for method in PATHS:
            assert prove(e, rhs, registry=reg, method=method).status != "CLOSED"
        assert certify(Goal(e, rhs), ProofChain([]), registry=reg).status != "CLOSED"


def test_e_wrong_fix_an_early_exit_without_the_record_is_seen(monkeypatch):
    import jacopy.proof.result as R
    from jacopy.core.expr import Power

    monkeypatch.setattr(R, "with_opaque_nodes", lambda result, lhs, rhs: result)
    reg, ka, kb, ma = _opaque_world()
    res = prove(Product(ka, Power(Integer(0), Integer(-1))), Integer(0), registry=reg)
    assert res.status == "INVALID" and not _opaque_records(res)
    closed = prove(Sum(ka, Neg(ka)), Integer(0), registry=reg)  # the kernel's own record stays
    assert closed.status == "CLOSED" and _opaque_records(closed)


def test_e_wrong_fix_an_unnamed_opaque_node_is_seen(monkeypatch):
    import jacopy.core.trust as T
    from jacopy.core.expr import Integer, Neg

    reg, ka, kb, ma = _opaque_world()
    monkeypatch.setattr(T, "opaque_identity_reads", lambda node: ())
    assert not _opaque_records(prove(Sum(ka, Neg(ka)), Integer(0), registry=reg))


# --------------------------------------------------------------------- #
# f. fix round 1: an opaque COMPOUND hides its content's order            #
# --------------------------------------------------------------------- #


def _hiding_world():
    """``KeyProd`` / ``KeySum``: an honest-looking ``_key`` extension (an opaque identity, lead decision (a)):
    the identity walk stops at the node, the typing reads its content. ``u`` and ``an`` NonCommuting,
    ``h1`` AntiCommuting (a conflicting function), ``K`` an opaque ATOM (a 1-form with a ``_key`` field)."""
    from jacopy.central.objects.form import Form

    class KeyProd(Product):
        def __init__(self, *t):
            super().__init__(*t)
            self.tag = "t"

        def _key(self):
            return (*super()._key(), self.tag)

    class KeySum(Sum):
        def __init__(self, *t):
            super().__init__(*t)
            self.tag = "t"

        def _key(self):
            return (*super()._key(), self.tag)

    class OpForm(Form):
        def __init__(self, name):
            super().__init__(name, degree=1)
            self._key = "k"

    reg = PropertyRegistry()
    f, g, h, u, h1 = functions("f g h u h1", registry=reg)
    reg.declare(u, NonCommuting())
    reg.declare(h1, AntiCommuting())  # a function: accepted when made, read as a conflict (F26-T gate r2, lead decision)
    a, b, an = forms("a b an", degree=1)
    reg.declare(an, NonCommuting())
    return reg, KeyProd, KeySum, OpForm("K"), f, g, h, u, h1, a, b, an


def _hidden_rows(w):
    from jacopy.core.wedge import Wedge

    reg, KeyProd, KeySum, K, f, g, h, u, h1, a, b, an = w
    kp, oo = KeyProd(u, g), KeySum(an, a)
    return [
        (Product(f, kp), Product(kp, f)),  # f passes an opaque product over a NonCommuting u
        (Product(f, KeySum(u, g)), Product(KeySum(u, g), f)),
        (Product(f, KeyProd(h1, g)), Product(KeyProd(h1, g), f)),  # a conflicting leaf
        (Product(f, kp, h), Product(kp, f, h)),
        (Product(f, MySum(kp, h)), Product(MySum(kp, h), f)),  # nested in an honest compound
        (Wedge(a, Product(kp, b)), Product(kp, Wedge(a, b))),  # a pull past a
        (Wedge(oo, oo), Integer(0)),  # an NC form inside: no alternation zero
        (Wedge(oo, b), Neg(Wedge(b, oo))),  # no Koszul sign
    ]


@pytest.mark.parametrize("method", PATHS)
def test_f_an_opaque_compound_hiding_an_order_declaration_never_moves(method):
    """KC M-1 = KO S-1 (MERGE-F26-OC fix round 1, lead decision): an opaque compound in the tree makes the
    order profile ``hidden`` (UNRECOGNIZED ``order_hidden``): never moved, passed, signed or zeroed. Before,
    the identity walk stopped at it and read the factor clean while the typing read ``u`` inside."""
    from jacopy.central.calculus.scalars import order_profile

    w = _hiding_world()
    reg, KeyProd = w[0], w[1]
    assert order_profile(KeyProd(w[7], w[5]), reg).hidden
    for lhs, rhs in _hidden_rows(w):
        assert _prove(lhs, rhs, reg, method).status != "CLOSED", (lhs, rhs)


@pytest.mark.parametrize("method", PATHS)
def test_f_twin_library_and_honest_compounds_and_the_opaque_atom_keep_their_verdicts(method):
    from jacopy.central.calculus.scalars import order_profile
    from jacopy.core.wedge import Wedge

    reg, KeyProd, KeySum, K, f, g, h, u, h1, a, b, an = _hiding_world()
    # the library twin of the opaque product is refused by its content, the clean ones close
    assert _prove(Product(f, Product(u, g)), Product(Product(u, g), f), reg, method).status == "RESIDUAL"
    assert _prove(Product(MySum(f, g), h), Product(h, MySum(f, g)), reg, method).status == "CLOSED"
    # an opaque ATOM has no hidden content: its own (absent) declarations are read
    assert not order_profile(K, reg).hidden
    assert _prove(Wedge(K, a), Neg(Wedge(a, K)), reg, method).status == "CLOSED"


def _closes_a_hidden_row(monkeypatch):
    import jacopy.central.calculus.scalars as S

    monkeypatch.setattr(S, "_PROFILE_CACHE", {})
    w = _hiding_world()
    return any(_prove(lhs, rhs, w[0], "expand").status == "CLOSED" for lhs, rhs in _hidden_rows(w))


def test_f_wrong_fix_a_profile_of_the_walked_atoms_only_is_seen(monkeypatch):
    """The order profile reduced to what the identity walk reaches (the opaque node read as clean): the
    rows close again."""
    import jacopy.central.calculus.scalars as S

    monkeypatch.setattr(S, "opaque_identity", lambda node: None)
    assert _closes_a_hidden_row(monkeypatch)


def _constant_move(method):
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded, Scalar
    from jacopy.proof.registry_facts import facts_of, unmet

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    k = Symbol("k")
    reg.declare(k, Scalar())
    c = X(MySum(f, g))
    res = _prove(Product(c, k), Product(k, c), reg, method)
    later = PropertyRegistry()
    for s in (f, g):
        later.declare(s, Graded(0))
    later.declare(k, Scalar())
    later.declare(f, NonCommuting())
    return res, [fa.expr for fa in unmet(facts_of(res.requires), later)], f


@pytest.mark.parametrize("method", PATHS)
def test_f_a_caller_compound_moved_past_a_constant_records_its_content(method):
    """The product sort's own entry gate (KC r2 S-3) was retired at fix round 1: it gave THE order
    judgment's verdict a second time (one judge, KS-1). Its record of a move of a caller compound past an
    R-constant is not lost: THE judgment's own scan record makes it (the certificate is unmet where a leaf
    is declared NonCommuting later)."""
    res, unmet_, f = _constant_move(method)
    assert res.status == "CLOSED"
    assert any(e is f or e == f for e in unmet_), unmet_


def test_f_wrong_fix_a_constant_move_without_the_record_is_seen(monkeypatch):
    import jacopy.central.calculus.scalars as S

    monkeypatch.setattr(S, "record_order_scan", lambda c, registry: None)
    res, unmet_, f = _constant_move("search")
    assert res.status == "CLOSED" and not unmet_


def test_f_wrong_fix_hiding_every_opaque_node_refuses_the_atom(monkeypatch):
    """The other wrong fix: an opaque ATOM hidden too (its own declarations are readable): its twin opens."""
    import jacopy.central.calculus.scalars as S
    from jacopy.core.wedge import Wedge

    monkeypatch.setattr(S, "Atom", type("NoAtom", (), {}))
    monkeypatch.setattr(S, "_PROFILE_CACHE", {})
    reg, KeyProd, KeySum, K, f, g, h, u, h1, a, b, an = _hiding_world()
    assert _prove(Wedge(K, a), Neg(Wedge(a, K)), reg, "expand").status != "CLOSED"


# --------------------------------------------------------------------- #
# g. fix round 1: a pairing reads form first, whatever the spelling      #
# --------------------------------------------------------------------- #


def _pairing_world():
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_engine

    reg = PropertyRegistry()
    f, f2, g = functions("f f2 g", registry=reg)
    reg.declare(f2, NonCommuting())
    (X,) = vector_fields("X")
    a, an = forms("a an", degree=1)
    reg.declare(an, NonCommuting())
    return reg, f, f2, g, X, a, an, tilde_engine(poisson_structure("Pi"), registry=reg)


def _status(lhs, rhs, reg, method, engine=None):
    if engine is None:
        return _prove(lhs, rhs, reg, method).status
    return prove(lhs, rhs, engine=engine, registry=reg, method=method).status


@pytest.mark.parametrize("method", PATHS)
def test_g_the_two_spellings_of_a_pairing_get_one_verdict(method):
    """KO S-2 (M; lead decision): ``⟨f2·X, a⟩`` stayed vector-first at construction (``f2·X`` is no vector
    without the registry) and the head-slot pull read ``f2·X`` as the head: ``f2`` passed ``a`` unasked.
    In a registry THE pairing reads form first (the alternating normal form exchanges the slots), the head
    pull does not fire on a vector head, and the tilde rule builds the form-first node."""
    from jacopy.core.pairing import Pairing

    reg, f, f2, g, X, a, an, te = _pairing_world()
    for engine in (None, te):
        assert _status(Pairing(Product(f2, X), a), Product(f2, Pairing(a, X)), reg, method, engine) == "RESIDUAL"
        assert _status(Pairing(a, Product(f2, X)), Product(f2, Pairing(a, X)), reg, method, engine) == "RESIDUAL"
        assert _status(Pairing(Product(f, X), an), Product(f, Pairing(an, X)), reg, method, engine) == "RESIDUAL"
        # one element, two spellings; the plain twin pulls
        assert _status(Pairing(Product(f2, X), a), Pairing(a, Product(f2, X)), reg, method, engine) == "CLOSED"
        assert _status(Pairing(Product(f, X), a), Product(f, Pairing(a, X)), reg, method, engine) == "CLOSED"


def _tilde_rows(w):
    from jacopy.algebra.derivation import Act
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson.tilde import TildeInterior

    reg, f, f2, g, X, a, an, te = w
    return [
        (Act(TildeInterior(a), Product(f2, X)), Product(f2, Pairing(a, X))),
        (Act(TildeInterior(an), Product(f, X)), Product(f, Pairing(an, X))),
        (Act(TildeInterior(a), Product(f2, g, X)), Product(f2, g, Pairing(a, X))),
        (Act(TildeInterior(a), Product(g, f2, X)), Product(g, f2, Pairing(a, X))),
    ]


@pytest.mark.parametrize("method", PATHS)
def test_g_a_leibniz_split_passes_what_the_operator_writes_before_its_operand(method):
    """Lead decision "canonical-reading pass set": ``ι̃_a(f2·X)`` IS ``⟨a, f2·X⟩``; the product rule's
    Leibniz split moved ``f2`` in front of ``ι̃_a`` (``order_passable`` admits a NonCommuting function) and
    so past ``a``. The operator class declares the content written before its operand, the split asks the
    factor to pass it. The twin ``ι̃_a(f·X) = f·⟨a, X⟩`` and the one-object row close."""
    from jacopy.algebra.derivation import Act
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson.tilde import TildeInterior

    w = _pairing_world()
    reg, f, f2, g, X, a, an, te = w
    for lhs, rhs in _tilde_rows(w):
        assert _status(lhs, rhs, reg, method, te) == "RESIDUAL", (lhs, rhs)
    assert _status(Act(TildeInterior(a), Product(f, X)), Product(f, Pairing(a, X)), reg, method, te) == "CLOSED"
    assert _status(Act(TildeInterior(a), Product(f2, X)), Pairing(a, Product(f2, X)), reg, method, te) == "CLOSED"


def test_g_wrong_fix_a_pairing_kept_as_spelled_is_seen(monkeypatch):
    import jacopy.core.pairing as P
    from jacopy.core.pairing import Pairing

    monkeypatch.setattr(P, "form_first", lambda node, registry: None)
    reg, f, f2, g, X, a, an, te = _pairing_world()
    assert _status(Pairing(Product(f2, X), a), Pairing(a, Product(f2, X)), reg, "expand") == "RESIDUAL"
    assert _status(Pairing(Product(f2, X), a), Product(f2, Pairing(a, X)), reg, "expand") == "CLOSED"


def test_g_wrong_fix_a_leibniz_split_past_the_operator_alone_is_seen(monkeypatch):
    from jacopy.central.objects.tilde_interior import TildeInterior

    monkeypatch.setattr(TildeInterior, "written_before_operand", ())
    w = _pairing_world()
    assert any(_status(lhs, rhs, w[0], "search", w[7]) == "CLOSED" for lhs, rhs in _tilde_rows(w))


def _library_operator_classes():
    import importlib
    import pkgutil

    import jacopy
    from jacopy.algebra.derivation import Derivation

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)
    stack, seen = list(Derivation.__subclasses__()), set()
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        stack.extend(c.__subclasses__())
        if c.__module__.startswith("jacopy."):
            yield c


def test_g_every_operator_holding_content_states_what_it_writes_before_its_operand():
    """The scope is derived (no list): every library operator class that holds content
    (``rewritable_slots`` in its own body) states ``written_before_operand`` in its own body; the
    contraction ``ι̃_α`` declares its form, ``ι_X``, ``ι_P`` and the derivations declare nothing (lead
    decision A unchanged: ``ι_X(f2·a)``, ``L_X(f2·a)``, ``∇_X(f2·Y)`` keep their verdicts)."""
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.tilde_interior import TildeInterior

    holding = [c for c in _library_operator_classes() if "rewritable_slots" in vars(c)]
    assert TildeInterior in holding and len(holding) >= 10
    silent = [c.__qualname__ for c in holding if "written_before_operand" not in vars(c)]
    assert not silent, silent
    assert TildeInterior.written_before_operand == (0,)  # its form, the one rewritable slot
    for c in (Interior, MultivectorInterior, LieDerivative, CovariantOp):
        assert c.written_before_operand == (), c


# --------------------------------------------------------------------- #
# h. fix round 1: the pulling rules KO M-1 named declare what they pass  #
# --------------------------------------------------------------------- #


def _research(lhs, rhs, reg, method):
    from jacopy.research.engine_assembly import assemble_engine

    return prove(lhs, rhs, engine=assemble_engine(lhs, rhs, registry=reg), registry=reg, method=method).status


def _research_world():
    from jacopy.core.wedge import Wedge

    reg = PropertyRegistry()
    f, f2, g = functions("f f2 g", registry=reg)
    reg.declare(f2, NonCommuting())
    a, b, c, an = forms("a b c an", degree=1)
    reg.declare(an, NonCommuting())
    return reg, f, f2, g, a, b, c, an, Wedge


@pytest.mark.parametrize("method", PATHS)
def test_h_the_research_wedge_pull_declares_what_it_passes(method):
    """KO M-1 / M-2: the research engine's ``WedgeScalarFactorDefinition`` (``assemble_engine`` adds it) pulled
    a plain ``f`` past a NonCommuting ``a_n`` and refused the leading pull ``(f2·a) ∧ b`` the tangent engine
    closes (lead decision A). It declares its passes now and pulls the first factor's leading run in place."""
    reg, f, f2, g, a, b, c, an, Wedge = _research_world()
    assert _research(Wedge(an, Product(f, b)), Product(f, Wedge(an, b)), reg, method) == "RESIDUAL"
    assert _research(Wedge(an, b, Product(f, c)), Product(f, Wedge(an, b, c)), reg, method) == "RESIDUAL"
    assert _research(Wedge(a, Product(f2, b)), Product(f2, Wedge(a, b)), reg, method) == "RESIDUAL"
    # the twins, and the leading pull of both engines
    assert _research(Wedge(a, Product(f, b)), Product(f, Wedge(a, b)), reg, method) == "CLOSED"
    assert _research(Wedge(Product(f2, a), b), Product(f2, Wedge(a, b)), reg, method) == "CLOSED"
    assert _prove(Wedge(Product(f2, a), b), Product(f2, Wedge(a, b)), reg, method).status == "CLOSED"


def test_h_wrong_fix_the_research_wedge_pull_without_its_passes_is_seen(monkeypatch):
    from jacopy.central.calculus import scalars as S
    from jacopy.research.engine_assembly import WedgeScalarFactorDefinition

    monkeypatch.setattr(WedgeScalarFactorDefinition, "requirements", lambda self, expr: ())
    # the pull's own pass judgment too (MERGE-F26-OC fix round 2: passes= in the API, judged in the split)
    monkeypatch.setattr(S, "slot_pass_admits", lambda passed, pulled, registry: True)
    reg, f, f2, g, a, b, c, an, Wedge = _research_world()
    assert _research(Wedge(an, Product(f, b)), Product(f, Wedge(an, b)), reg, "expand") == "CLOSED"


def _bourbaki_world():
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.packages.generalized import bourbaki_structure as BS

    reg = PropertyRegistry()
    f, f2, g = functions("f f2 g", registry=reg)
    reg.declare(f2, NonCommuting())
    X, Xn = vector_fields("X Xn")
    reg.declare(Xn, NonCommuting())
    Bq = BP.BourbakiPreCalculus()
    (z,) = Bq.z_sections("z")
    (r,) = Bq.r_sections("r")
    XE = Xe.exact_bourbaki_context("XE", quintet=Bq)
    return (reg, f, f2, g, X, Xn, z, r, BP, BS, XE, Xe.exact_bourbaki_engine(XE, registry=reg),
            BS.bourbaki_structure_engine(XE, registry=reg))


def _bourbaki_rows(w):
    reg, f, f2, g, X, Xn, z, r, BP, BS, XE, eng, eng2 = w
    L = lambda ff, rr: BS.BSymbolL(XE, ff, rr)  # noqa: E731
    return [  # (lhs, rhs, engine, expected)
        (L(f2, Product(g, r)), Product(g, L(f2, r)), eng2, "RESIDUAL"),  # g passes NC f2 in the head
        (L(f, Product(g, r)), Product(g, L(f, r)), eng2, "CLOSED"),
        (BP.BIota(Xn, Product(f, z)), Product(f, BP.BIota(Xn, z)), eng, "RESIDUAL"),  # f passes NC Xn
        (BP.BIota(X, Product(f, z)), Product(f, BP.BIota(X, z)), eng, "CLOSED"),
    ]


@pytest.mark.parametrize("method", PATHS)
def test_h_the_bourbaki_slot_pulls_declare_what_they_pass(method):
    """KO M-1: ``𝕃_{df2}(g·r) = g·𝕃_{df2} r`` and ``ι_{X_n}(f·z) = f·ι_{X_n} z`` moved the pulled factor
    past a NonCommuting earlier slot unasked; the slot rules declare their passes (the twins close)."""
    w = _bourbaki_world()
    for lhs, rhs, eng, want in _bourbaki_rows(w):
        assert prove(lhs, rhs, engine=eng, registry=w[0], method=method).status == want, (lhs, rhs)


def test_h_wrong_fix_the_bourbaki_slot_pulls_without_their_passes_are_seen(monkeypatch):
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.packages.generalized import bourbaki_structure as BS

    from jacopy.central.calculus import scalars as S

    monkeypatch.setattr(BP._BilinearSlots, "requirements", lambda self, expr: ())
    monkeypatch.setattr(BS.BSymbolLLinearityDefinition, "requirements", lambda self, expr: ())
    # the pull's own pass judgment too (MERGE-F26-OC fix round 2: passes= in the API, judged in the split)
    monkeypatch.setattr(S, "slot_pass_admits", lambda passed, pulled, registry: True)
    w = _bourbaki_world()
    opened = [prove(lhs, rhs, engine=eng, registry=w[0]).status for lhs, rhs, eng, want in _bourbaki_rows(w)
              if want == "RESIDUAL"]
    assert opened == ["CLOSED", "CLOSED"], opened


# --------------------------------------------------------------------- #
# i. fix round 1, item 9: one judge of a degree-parity sign             #
# --------------------------------------------------------------------- #


def _research_order_world():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(f2, NonCommuting())
    a, b, an = forms("a b an", degree=1)
    reg.declare(an, NonCommuting())
    (w1,) = forms("w1", degree=2)
    _declare_past_the_guard(reg, w1, AntiCommuting())
    return reg, f2, a, b, an, w1


def _research_order_rows(w):
    from jacopy.core.wedge import Wedge

    reg, f2, a, b, an, w1 = w
    return [
        (Wedge(an, b), Neg(Wedge(b, an))),
        (Wedge(b, an), Neg(Wedge(an, b))),
        (Wedge(Product(f2, a), b), Neg(Wedge(b, Product(f2, a)))),
        (Wedge(w1, b), Wedge(b, w1)),  # a conflicting declaration (an even form declared AntiCommuting)
    ]


@pytest.mark.parametrize("method", PATHS)
def test_i_the_research_wedge_order_is_the_order_judgments(method):
    """The research engine's ``WedgeGradedOrderDefinition`` sorted the factors by its own degree law: a
    NonCommuting factor and a conflicting declaration were swapped (``a_n ∧ b = −b ∧ a_n`` CLOSED). Its order
    is THE order judgment's now (the tangent wedge normal form's sort); the twin and the leading pull close
    on both engines (KO M-2)."""
    from jacopy.core.wedge import Wedge

    w = _research_order_world()
    reg, f2, a, b, an, w1 = w
    for lhs, rhs in _research_order_rows(w):
        assert _research(lhs, rhs, reg, method) == "RESIDUAL", (lhs, rhs)
    assert _research(Wedge(a, b), Neg(Wedge(b, a)), reg, method) == "CLOSED"
    assert _research(Wedge(Product(f2, a), b), Product(f2, Wedge(a, b)), reg, method) == "CLOSED"


OLD_WEDGE_ORDER = '''
class OldOrder(Definition):
    def _sorted(self, e):
        items = [(c, _wedge_degree(c, self._r)) for c in e.children]
        cur, sign = items[:], 0
        for j in range(len(cur) - 1):
            sign ^= (cur[j][1] * cur[j + 1][1]) & 1
        return sign, [c for c, _ in cur]
'''


def test_i_wrong_fix_the_degree_law_sort_of_its_own_is_seen(monkeypatch):
    from jacopy.research import engine_assembly as EA

    def old_sorted(self, e):
        from jacopy.algorithms.normalize_alternating import structural_sort_key

        items = [(c, EA._wedge_degree(c, self._r)) for c in e.children]
        if any(k is None for _, k in items):
            return None
        target = sorted(items, key=lambda it: structural_sort_key(it[0]))
        if [c for c, _ in target] == list(e.children):
            return None
        cur, sign = items[:], 0
        for pos in range(len(target)):
            j = next(i for i in range(pos, len(cur)) if cur[i] == target[pos])
            while j > pos:
                sign ^= (cur[j][1] * cur[j - 1][1]) & 1
                cur[j], cur[j - 1] = cur[j - 1], cur[j]
                j -= 1
        return sign, [c for c, _ in cur]

    monkeypatch.setattr(EA.WedgeGradedOrderDefinition, "_sorted", old_sorted)
    w = _research_order_world()
    assert _research(*_research_order_rows(w)[0], w[0], "expand") == "CLOSED"


#: THE order judgment's entry points: a sign or a zero derived through one of them is THE judgment's
ORDER_JUDGE = {"order_judgment", "order_sorted_factors", "_judged_swap_parity", "order_permits_permutation",
               "order_passable", "order_passes", "order_movable", "order_leading_pull", "sort_product",
               "_swap_behavior"}


#: The places that derive a sign or a zero from a degree parity OUTSIDE the ratchet, each for its reason
#: (MERGE-F26-OC fix round 2, item 4: the categories of the round 1 docstring as data, read two-way: an entry
#: whose module or function no longer holds a parity site is stale and red). ``module`` or ``module:name``.
PARITY_OUTSIDE = {
    "jacopy.algebra.commutator": "the graded commutator's sign: the bracket's definition",
    "jacopy.brackets.base": "a bracket's antisymmetry sign: the bracket's definition",
    "jacopy.core.multi_eval": "the slot alternation of an evaluation: the map's slot declaration",
    "jacopy.proof.strategies:DerivedBracketStrategy": "a strategy (proposes, never judges)",
    "jacopy.proof.diagnostic_rules": "a report",
    "jacopy.oracle.realize": "the independent model",
    "jacopy.oracle.values:_sn": "the independent model's Schouten-Nijenhuis sign",
    "jacopy.algebra.grading:exterior_parity": "a degree reader",
    "jacopy.central.calculus.scalars": "THE order judgment itself",
    "jacopy.proof.judgment:_judge_commutes": "THE order judgment's Commutes judge",
    "jacopy.algorithms.symmetry_canon:canonical_order": "a declared slot symmetry's canon; its graded parities "
                                                         "are THE order judgment's (order_sorted_factors)",
}


def _parity_gaps(index, trees, rule_classes):
    """The rule classes and the ``jacopy.algorithms`` normalizer functions that derive a sign or a zero from
    a degree parity (:func:`tests.test_ksag_f26o_d5.parity_sites`) without asking THE order judgment
    (:data:`ORDER_JUDGE`) IN THE SAME FUNCTION (MERGE-F26-OC fix round 2, item 4: a judgment asked somewhere
    in the call closure is no longer enough). A rule class is one unit (its ``matches`` decides the firing its
    ``rewrite`` signs); a module helper the class calls (transitively, in its module) holding a parity site
    asks the judgment in its own body; a normalizer function of ``jacopy.algorithms`` asks it in its own
    body, or every caller asks it in the caller's own body. :data:`PARITY_OUTSIDE` is outside."""
    from tests.test_ksag_f26o_d5 import _calls, parity_sites

    gaps = []

    def helpers(mod, names):
        funcs = {n.name: n for n in trees[mod].body if isinstance(n, ast.FunctionDef)}
        seen, todo, out = set(), list(names), []
        while todo:
            n = todo.pop()
            if n in seen or n not in funcs:
                continue
            seen.add(n)
            out.append(funcs[n])
            todo.extend(_calls(funcs[n]))
        return out

    def outside(mod, name):
        return mod in PARITY_OUTSIDE or f"{mod}:{name}" in PARITY_OUTSIDE

    for mod, cls in rule_classes:
        if outside(mod, cls.name):
            continue
        if parity_sites(cls) and not _calls(cls) & ORDER_JUDGE:
            gaps.append(f"{mod}.{cls.name}")
        for fn in helpers(mod, _calls(cls)):
            if parity_sites(fn) and not _calls(fn) & ORDER_JUDGE and not outside(mod, fn.name):
                gaps.append(f"{mod}.{cls.name} -> {fn.name}")
    callers = {}
    for mod, tree in trees.items():
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef):
                for c in _calls(fn):
                    callers.setdefault(c, []).append((mod, fn))
    for mod, tree in trees.items():
        if not mod.startswith("jacopy.algorithms"):
            continue
        for fn in tree.body:
            if not (isinstance(fn, ast.FunctionDef) and parity_sites(fn)) or outside(mod, fn.name):
                continue
            if _calls(fn) & ORDER_JUDGE:
                continue
            asked_by = [(m, f) for m, f in callers.get(fn.name, ()) if f is not fn]
            if not asked_by or not all(_calls(f) & ORDER_JUDGE for m, f in asked_by):
                gaps.append(f"{mod}.{fn.name}")
    return gaps


def _stale_outside(trees):
    """The entries of :data:`PARITY_OUTSIDE` whose module / function holds no parity site any more."""
    from tests.test_ksag_f26o_d5 import parity_sites

    stale = []
    for key in PARITY_OUTSIDE:
        mod, _, name = key.partition(":")
        tree = trees.get(mod)
        node = tree if not name or tree is None else next(
            (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name), None)
        if node is None or not parity_sites(node):
            stale.append(key)
    return stale


def _rule_class_nodes(trees):
    from tests.test_contract_rule_requirements import _library_rule_classes

    out = []
    for c in _library_rule_classes():
        tree = trees.get(c.__module__)
        node = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == c.__name__), None) \
            if tree is not None else None
        if node is not None:
            out.append((c.__module__, node))
    return out


def test_i_every_degree_parity_sign_of_a_rule_or_a_normalizer_is_the_order_judgments():
    """Item 9 ratchet (lead decision; no allow list, the scope is derived from the code): every library rule
    class (a ``Definition`` subclass, whatever its base) and every module-level function of
    ``jacopy.algorithms`` (the normal forms ``simplify`` / ``canonicalize`` run) that derives a sign or a zero
    from a degree PARITY asks THE order judgment. Outside the scope by construction, each for its reason:
    the graded commutator and bracket antisymmetry signs (``algebra.commutator``, ``brackets.base``: a
    bracket's definition), the slot alternation of an evaluation (``core.multi_eval``: a map's slot
    declaration), ``proof.strategies.DerivedBracketStrategy`` (a strategy), ``proof.diagnostic_rules`` (a
    report), ``oracle.realize`` (the independent model), ``algebra.grading.exterior_parity`` (a degree
    reader), ``central.calculus.scalars`` (the judgment itself) and the helpers it calls
    (``symmetry_canon.canonical_order``: under the judgment, seen through its callers).

    Fix round 2 (item 4): the judgment is asked in the SAME function as the parity site (a rule class is one
    unit); the categories are :data:`PARITY_OUTSIDE` (with the independent model's ``oracle.values._sn`` and
    the Commutes judge ``proof.judgment._judge_commutes``), read two-way: a stale entry is red."""
    from tests.test_ksag_f26o_d5 import _library_index

    index, trees = _library_index()
    classes = _rule_class_nodes(trees)
    assert len(classes) > 100
    assert not _parity_gaps(index, trees, classes), _parity_gaps(index, trees, classes)
    assert not _stale_outside(trees), _stale_outside(trees)


_JUDGED_DEEP = '''
from jacopy.central.calculus.scalars import order_passable


def _ask(c, r):
    return order_passable(c, r).admits


def _sign(e, r):
    return _ask(e, r) and (e.degree * 3) % 2


class DeepJudgeOnly(Definition):
    def rewrite(self, e):
        return _helper(e, self._r)


def _helper(e, r):
    return _sign(e, r)


def _signed(e, r):
    return (-1) ** e.degree


class SignInHelper(Definition):
    def matches(self, e):
        return order_passable(e, self._r).admits

    def rewrite(self, e):
        return _signed(e, self._r)
'''


def test_i_wrong_fix_a_judgment_only_in_the_call_closure_is_not_enough():
    """Fix round 2 (K1 r2 K-4): a parity site whose own function does not ask THE order judgment is red even
    when a judgment is asked elsewhere in the call closure (a helper's helper, the class's ``matches``)."""
    from tests.test_ksag_f26o_d5 import _library_index, _module_index

    index, trees = _library_index()
    tree = ast.parse(_JUDGED_DEEP)
    trees = dict(trees, **{"jacopy.research.deep": tree})
    index = dict(index, **{"jacopy.research.deep": _module_index(tree)})
    classes = [("jacopy.research.deep", n) for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    # _sign asks the judgment only through _ask; _signed not at all (the class's matches asks it)
    assert sorted(_parity_gaps(index, trees, classes)) == [
        "jacopy.research.deep.DeepJudgeOnly -> _sign", "jacopy.research.deep.SignInHelper -> _signed"]


def test_i_a_stale_outside_entry_is_red(monkeypatch):
    """The reverse direction (fix round 2, item 4): an out-of-scope entry with no parity site left is red."""
    from tests.test_ksag_f26o_d5 import _library_index

    _, trees = _library_index()
    monkeypatch.setitem(PARITY_OUTSIDE, "jacopy.core.expr:Atom", "a stale reason")
    assert "jacopy.core.expr:Atom" in _stale_outside(trees)


def test_i_the_schouten_wedge_leibniz_sign_asks_the_judgment():
    """K1 r2 K-4: the Schouten-Nijenhuis wedge-Leibniz terms move the bracket past a wedge factor; the
    sign is the degree law's only where THE order judgment passes that factor (``order_passable`` in the
    same branch). A factor holding a function of conflicting declarations (``h_1·X``, ``h_1`` also declared
    AntiCommuting: no one degree) leaves the bracket unexpanded; the plain twin expands."""
    from jacopy.central.calculus.scalars import order_passable
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent import schouten as SC
    from jacopy.core.properties import AntiCommuting
    from jacopy.core.wedge import Wedge

    reg = PropertyRegistry()
    X, Y, Z = vector_fields("X Y Z")
    (h1,) = functions("h1", registry=reg)
    reg.declare(h1, AntiCommuting())  # a function: accepted when made, read as a conflict (F26-T gate r2, lead decision)
    hX = Product(h1, X)
    assert SC.multivector_degree(hX, reg) == 1 and not order_passable(hX, reg).admits
    assert SC._sn_expand(Z, Wedge(X, Y), reg) is not None  # noqa: SLF001
    assert SC._sn_expand(Wedge(X, Y), Z, reg) is not None  # noqa: SLF001
    assert SC._sn_expand(Z, Wedge(hX, Y), reg) is None  # noqa: SLF001
    assert SC._sn_expand(Wedge(X, hX), Z, reg) is None  # noqa: SLF001


def test_i_wrong_fix_the_schouten_sign_without_the_judgment_is_seen(monkeypatch):
    from jacopy.central.calculus import scalars as S
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent import schouten as SC
    from jacopy.core.properties import AntiCommuting
    from jacopy.core.wedge import Wedge
    from jacopy.proof.judgment import Status, Verdict

    reg = PropertyRegistry()
    X, Y, Z = vector_fields("X Y Z")
    (h1,) = functions("h1", registry=reg)
    reg.declare(h1, AntiCommuting())  # a function: accepted when made, read as a conflict (F26-T gate r2, lead decision)
    real = S.order_passable
    # the old branch: the passed wedge factor is not asked (only the function coefficient is)
    monkeypatch.setattr(S, "order_passable", lambda c, r: Verdict(Status.DEFINED, "degree_law")
                        if isinstance(c, Product) and X in c.children else real(c, r))
    assert SC._sn_expand(Z, Wedge(Product(h1, X), Y), reg) is not None  # noqa: SLF001


def test_i_wrong_fix_a_rule_with_a_degree_law_of_its_own_is_seen():
    from tests.test_ksag_f26o_d5 import _library_index, _module_index

    index, trees = _library_index()
    tree = ast.parse(OLD_WEDGE_ORDER)
    trees = dict(trees, **{"jacopy.research.old_order": tree})
    index = dict(index, **{"jacopy.research.old_order": _module_index(tree)})
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))
    assert _parity_gaps(index, trees, [("jacopy.research.old_order", cls)]) == ["jacopy.research.old_order.OldOrder"]
