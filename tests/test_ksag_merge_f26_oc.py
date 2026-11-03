"""K-SAG Faz 2.6 merge of lanes O (the order judgment) and C (the caller subclass trust boundary): the lines
the two lanes left to each other, each with its regression test and a wrong-fix control.

* a. an open goal names each conflicting order declaration for what it is: an even-degree value declared
  ``AntiCommuting`` is no "function (Graded(0))".
* b. where the lanes met, one verdict: an application of a NonCommuting function and a NonCommuting caller
  compound never move (every path), their undeclared twins do.
* f. fix round 1: a compound of an opaque identity hides its content's order declarations (the order
  profile is ``hidden``); an opaque atom does not.
"""

from __future__ import annotations

import pytest

from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.properties import AntiCommuting, NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove


# --------------------------------------------------------------------- #
# a. the conflicting declarations an open goal names                    #
# --------------------------------------------------------------------- #


def _conflicts():
    reg = PropertyRegistry()
    f2, h1, g = functions("f2 h1 g", registry=reg)
    reg.declare(f2, NonCommuting())
    reg.declare(h1, AntiCommuting())
    w1, w2 = forms("w1 w2", degree=2)
    for s in (w1, w2):
        reg.declare(s, AntiCommuting())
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
    reg.declare(h1, AntiCommuting())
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
