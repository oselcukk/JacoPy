"""K-SAG lane E: the engine's opaque operand (placeholder abstraction of a rule site).

A library rule fires at a site holding an HONEST caller's node below it by reading only the node's
inherited type and its order profile (Phase 2.6 decisions 7, 8, 9; chef answers to the lane E design):
:func:`jacopy.proof.operand_abstraction.abstract_site` replaces every maximal caller node outside a head
position with a fresh :class:`jacopy.core.opaque_operand.OpaqueOperand`, the rule matches, is judged and
rewrites the abstract site, the result is mapped back. Ratchets R1-R8 are two-way; every wrong fix below
turns at least one test red."""

from __future__ import annotations

import ast
import copy
import itertools
import os
import pickle

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.algorithms.simplify import simplify
from jacopy.central.calculus.scalars import order_profile
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.metric import metric
from jacopy.central.objects.musical import Flat, flat
from jacopy.central.objects.tensor import Tensor
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.opaque_operand import OpaqueOperand
from jacopy.core.pairing import Pairing
from jacopy.core.properties import NonCommuting, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.errors import JacoPyAttributeError, JacoPyTypeError, JacoPyValueError
from jacopy.proof import certify
from jacopy.proof import operand_abstraction as OA
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

ROOT = os.path.dirname(os.path.abspath(jacopy.__file__))
PLACEHOLDER_MARK = "⟦#"


class MySum(Sum):
    pass


class MyNeg(Neg):
    pass


class MyInt(Integer):
    pass


class MyForm(Form):
    pass


class MyFlat(Flat):
    pass


class MyInterior(Interior):
    pass


class MyTensor(Tensor):
    pass


class TagForm(Form):
    def __init__(self, name):
        super().__init__(name, degree=1)
        self.tag = "t"


class MyVF(VectorField):
    def __init__(self, name):
        super().__init__(name)
        self.extra = 1


class KeyProd(Product):
    def _key(self):
        return ("kp",) + tuple(super()._key())


class KeySum(Sum):
    def _key(self):
        return ("ks",) + tuple(super()._key())


def _world():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (u,) = functions("u", registry=reg)
    reg.declare(u, NonCommuting())
    X, Y = vector_fields("X Y")
    a, b, b2 = forms("a b b2", degree=1)
    (w,) = forms("w", degree=2)
    return dict(reg=reg, f=f, g=g, u=u, X=X, Y=Y, a=a, b=b, b2=b2, w=w, eng=tangent_engine(registry=reg))


W = _world()


def _ii(x, o):
    return Act(Interior(x), Act(Interior(x), o))


def _acceptance():
    """``{name: (caller goal, library twin goal)}``: every proof path CLOSED, the twin too."""
    f, g, u, X, Y, a, b, w = (W[k] for k in "f g u X Y a b w".split())
    c, cf, cu = MySum(a, b), MySum(f, g), MySum(u, g)
    T, M, ma, ksab = TagForm("T"), MyVF("M"), MyForm("ma", degree=1), KeySum(a, b)
    lc, lcf, lcu = Sum(a, b), Sum(f, g), Sum(u, g)
    (Tl,) = forms("Tl", degree=1)
    (Ml,) = vector_fields("Ml")
    Z = Integer(0)
    return {
        "iX iX c = 0": ((_ii(X, c), Z), (_ii(X, lc), Z)),
        "iX iX T = 0": ((_ii(X, T), Z), (_ii(X, Tl), Z)),
        "iX iX ma = 0": ((_ii(X, ma), Z), (_ii(X, Tl), Z)),
        "iM iM a = 0": ((_ii(M, a), Z), (_ii(Ml, a), Z)),
        "<cf a, X> = cf <a,X>": ((Pairing(Product(cf, a), X), Product(cf, Pairing(a, X))),
                                 (Pairing(Product(lcf, a), X), Product(lcf, Pairing(a, X)))),
        "<cu a, X> = cu <a,X>": ((Pairing(Product(cu, a), X), Product(cu, Pairing(a, X))),
                                 (Pairing(Product(lcu, a), X), Product(lcu, Pairing(a, X)))),
        "<f X, T> = f <T,X>": ((Pairing(Product(f, X), T), Product(f, Pairing(T, X))),
                               (Pairing(Product(f, X), Tl), Product(f, Pairing(Tl, X)))),
        "<T, f X> = f <T,X>": ((Pairing(T, Product(f, X)), Product(f, Pairing(T, X))),
                               (Pairing(Tl, Product(f, X)), Product(f, Pairing(Tl, X)))),
        "<c, X+Y> = <c,X>+<c,Y>": ((Pairing(c, Sum(X, Y)), Sum(Pairing(c, X), Pairing(c, Y))),
                                   (Pairing(lc, Sum(X, Y)), Sum(Pairing(lc, X), Pairing(lc, Y)))),
        "[M,Y] = -[Y,M]": ((LieBracketVF(M, Y), Neg(LieBracketVF(Y, M))),
                           (LieBracketVF(Ml, Y), Neg(LieBracketVF(Y, Ml)))),
        "w(X, cf Y) = cf w(X,Y)": ((MultiEval(w, X, Product(cf, Y)), Product(cf, MultiEval(w, X, Y))),
                                   (MultiEval(w, X, Product(lcf, Y)), Product(lcf, MultiEval(w, X, Y)))),
        "iX iX ksab = 0": ((_ii(X, ksab), Z), (_ii(X, lc), Z)),
    }


def _s_risk():
    """``{name: goal}``: RESIDUAL (never CLOSED) on every path."""
    f, g, u, X, Y, a, b, b2, w = (W[k] for k in "f g u X Y a b b2 w".split())
    kp, kpu, ksab, cf, cu, c = KeyProd(f, g), KeyProd(u, g), KeySum(a, b), MySum(f, g), MySum(u, g), MySum(a, b)
    Z = Integer(0)
    gm = metric("g")
    return {
        "S1 MySum() + f = f": (Sum(MySum(), f), f),
        "S1 MyNeg(0) + f = f": (Sum(MyNeg(Z), f), f),
        "S1 MySum(f,-f) = 0": (MySum(f, Neg(f)), Z),
        "S1 KeySum(f,-f) = 0": (KeySum(f, Neg(f)), Z),
        "S1 MyInt(0) f = 0": (Product(MyInt(0), f), Z),
        "S2 f kp = kp f": (Product(f, kp), Product(kp, f)),
        "S2 <kp a,X> = kp <a,X>": (Pairing(Product(kp, a), X), Product(kp, Pairing(a, X))),
        "S2 <kpu a,X> = kpu <a,X>": (Pairing(Product(kpu, a), X), Product(kpu, Pairing(a, X))),
        "S2 ksab^b2 = -b2^ksab": (Wedge(ksab, b2), Neg(Wedge(b2, ksab))),
        "S2 ksab^ksab = 0": (Wedge(ksab, ksab), Z),
        "S2 kp - kp' = 0": (Sum(kp, Neg(KeyProd(f, g))), Z),
        "S3 u cf = cf u": (Product(u, cf), Product(cf, u)),
        "S3 <a, cu X> = cu <a,X>": (Pairing(a, Product(cu, X)), Product(cu, Pairing(a, X))),
        "S3 X(cu) f = f X(cu)": (Product(Act(X, cu), f), Product(f, Act(X, cu))),
        "S4 MyFlat(g)(X) = g_flat(X)": (Act(MyFlat(gm), X), Act(flat(gm), X)),
        "S4 MyInterior(X)(a) = <a,X>": (Act(MyInterior(X), a), Pairing(a, X)),
        "S5 iX c = 0": (Act(Interior(X), c), Z),
        "S5 iX iX MySum(f,a) = 0": (_ii(X, MySum(f, a)), Z),
        "S5 iX iX mp = 0 (symbolic degree)": (_ii(X, MyForm("mp", degree=Degree.var("p"))), Z),
        "S5 tensor caller node": (Sum(MultiEval(MyTensor("mt", upper=0, lower=2), X, Y), Z),
                                  MultiEval(MyTensor("mt", upper=0, lower=2), Y, X)),
        "S5 <MyInt(2) a, X> = MyInt(2) <a,X>": (Pairing(Product(MyInt(2), a), X), Product(MyInt(2), Pairing(a, X))),
        "S6 bound dummy inside the caller node": (IndexedSum(b2, (0, 1), _ii(X, MySum(b2, a))), Z),
    }


ACCEPTANCE = _acceptance()
S_RISK = _s_risk()
PATHS = ("prove", "search", "eas", "certify", "show_equal")


def _run(path, lhs, rhs):
    reg, eng = W["reg"], W["eng"]
    try:
        if path == "prove":
            return prove(lhs, rhs, engine=eng, registry=reg)
        if path == "search":
            return prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
        if path == "eas":
            return prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
        if path == "certify":
            chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
            return certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
        if path == "show_equal":
            return show_equal(lhs, rhs, engine=eng, registry=reg)
    except jacopy.errors.JacoPyError:
        return None
    raise AssertionError(path)


def _closed(res) -> bool:
    if res is None:
        return False
    status = getattr(res, "status", None)
    return status == "CLOSED" if status is not None else True  # show_equal returns a chain


def _opaque_records(res) -> int:
    return sum(1 for x in getattr(res, "requires", ()) or ()
               if isinstance(getattr(x, "key", None), tuple) and x.key[:1] == ("caller-opaque",))


def _record_set(res, goal):
    """The requirements as ``(kind, statement)``, the raw/visible reading of one declaration identified
    (a twin's rule may read a visible copy of the raw declaration the order judgment already records)
    and the aggregate of absent declarations reduced to its presence (the twin's rule walks its
    operand's content and reads more absences; the placeholder's absences are its source's whole
    identity graph, recorded on the source); the caller-opaque record left out (counted apart)."""
    out = set()
    for x in res.requires:
        if isinstance(getattr(x, "key", None), tuple) and x.key[:1] == ("caller-opaque",):
            continue
        name = str(x.name).replace(" (raw declaration)", "")
        if name.startswith("registry: relies on undeclared properties"):
            name = "registry: relies on undeclared properties"
        out.add((str(x.kind), name))
    return out


def _result_text(res) -> str:
    """Every text a result shows: steps (before / after), requires (name, example, reason), reason,
    certificate; for a show_equal chain its steps."""
    parts = [repr(res), str(getattr(res, "reason", ""))]
    for x in getattr(res, "requires", ()) or ():
        parts.extend((repr(x), str(getattr(x, "name", "")), str(getattr(x, "example", "")),
                      str(getattr(x, "reason", ""))))
    chain = getattr(res, "chain", None)
    steps = chain if chain is not None else (res if isinstance(res, (list, tuple)) else ())
    for s in steps or ():
        parts.extend((repr(getattr(s, "before", "")), repr(getattr(s, "after", "")), str(getattr(s, "rule", "")),
                      str(getattr(s, "justification", ""))))
        for k in getattr(s, "children", ()) or ():
            parts.extend((repr(getattr(k, "before", "")), repr(getattr(k, "after", ""))))
    for name in ("certificate", "transcript", "explanation"):
        v = getattr(res, name, None)
        if v is not None:
            parts.append(str(v) if not callable(v) else "")
    return "\n".join(parts)


def _has_placeholder(res) -> bool:
    if res is None:
        return False
    if PLACEHOLDER_MARK in _result_text(res):
        return True
    chain = getattr(res, "chain", None)
    steps = chain if chain is not None else (res if isinstance(res, (list, tuple)) else ())
    for s in steps or ():
        for e in (getattr(s, "before", None), getattr(s, "after", None)):
            if e is not None and OA.holds_placeholder(e):
                return True
    return any(OA.holds_placeholder(getattr(x, "example", None) or ()) for x in getattr(res, "requires", ()) or ())


# --------------------------------------------------------------------- #
# The OpaqueOperand contract                                            #
# --------------------------------------------------------------------- #


def _ph(src=None):
    src = src if src is not None else W["a"]
    return OpaqueOperand(kind_of(src, W["reg"]), order_profile(src, W["reg"]), src)


def test_the_placeholder_is_a_library_atom_without_edges():
    from jacopy.core.fields import edges
    from jacopy.core.trust import library_node, library_rewrite_allowed

    p = _ph()
    assert library_node(p) and p.is_atom and p.children == () and edges(p) == ()
    assert library_rewrite_allowed(Act(Interior(W["X"]), p), deep=True)


def test_its_identity_is_a_fresh_serial_alone():
    p, q = _ph(), _ph()
    assert p != q and p.serial != q.serial and p._key() == ("opaque-operand", p.serial)
    assert p == p and hash(p) == hash(p)
    assert p.kind == q.kind and p.source_key is q.source_key  # same source, still two placeholders


def test_a_serial_is_never_reused():
    serials = {_ph().serial for _ in range(50)}
    assert len(serials) == 50


def test_kind_and_profile_are_the_sources_readings_and_no_value_claim():
    reg = W["reg"]
    for src in (W["a"], W["f"], W["X"], W["w"], p_vectors("P", degree=2)[0], MySum(W["u"], W["g"])):
        p = _ph(src)
        assert kind_of(p, reg) == kind_of(src, reg) and kind_of(p, None) == kind_of(src, reg)
        assert not p.kind.zero and not p.kind.any_degree
    zero_kind = kind_of(Product(Integer(0), W["a"]), reg)
    assert zero_kind.zero
    with pytest.raises(JacoPyValueError):
        OpaqueOperand(zero_kind, order_profile(W["a"], reg), W["a"])


def test_the_placeholder_is_immutable_never_pickled_and_copied_as_itself():
    p = _ph()
    with pytest.raises(JacoPyAttributeError):
        p._serial = 1
    with pytest.raises(JacoPyAttributeError):
        del p._kind
    with pytest.raises(JacoPyTypeError):
        pickle.dumps(p)
    assert copy.copy(p) is p and copy.deepcopy(p) is p


def test_the_repr_names_the_kind_only():
    assert repr(_ph()).startswith(PLACEHOLDER_MARK) and repr(_ph()).endswith(":form⟧")


# R2: the registry never holds a placeholder


def test_ratchet_r2_registry_never_holds_a_placeholder():
    reg = PropertyRegistry()
    p = _ph()
    v = reg.version
    with pytest.raises(JacoPyValueError):
        reg.declare(p, Scalar())
    with pytest.raises(JacoPyValueError):
        reg.declare_for_class(OpaqueOperand, Scalar())
    assert reg.version == v and not list(reg.all_for(p))


def test_ratchet_r2_no_kind_memo_keeps_a_placeholder_after_a_firing():
    from jacopy.central.objects import kind as K

    goal = ACCEPTANCE["iX iX c = 0"][0]
    with K.kind_cache(W["reg"]):
        assert prove(*goal, engine=W["eng"], registry=W["reg"]).status == "CLOSED"
        memo = K._active_memo()[1]
        assert not any(OA.holds_placeholder(k) for k in list(memo.keys()) if not isinstance(k, tuple))


def test_wrong_fix_r2_a_registry_that_accepts_a_placeholder(monkeypatch):
    import jacopy.core.opaque_operand as O

    monkeypatch.setattr(O, "refuse_registry_subject", lambda expr=None, cls=None: None)
    reg = PropertyRegistry()
    reg.declare(_ph(), Scalar())  # WRONG-FIX shape: the guard is gone, the declaration lands
    assert len(list(reg._props)) == 1


# R3: the order profile of a placeholder is its source's


def test_ratchet_r3_order_profile_of_a_placeholder_is_its_sources():
    reg = W["reg"]
    sources = [W["a"], W["f"], W["u"], MySum(W["u"], W["g"]), MySum(W["f"], W["g"]), KeyProd(W["u"], W["g"]),
               KeyProd(W["f"], W["g"]), TagForm("T"), MyVF("M")]
    for src in sources:
        p = OA._source_profile(src, reg)
        ph = OpaqueOperand(kind_of(src, reg), p, src)
        assert order_profile(ph, reg) is p and order_profile(ph, None) is p
    hidden = OA._source_profile(KeyProd(W["u"], W["g"]), reg)
    assert hidden.hidden  # an opaque compound stays hidden (never moved, passed, signed or zeroed)
    nc = OA._source_profile(MySum(W["u"], W["g"]), reg)
    assert W["u"] in nc.conflicting  # a function also declared NonCommuting: never moved


def test_ratchet_r3_a_tree_holding_a_placeholder_reads_its_profile_and_is_not_cached():
    from jacopy.central.calculus import scalars as S

    reg = W["reg"]
    src = MySum(W["u"], W["g"])
    ph = OpaqueOperand(kind_of(src, reg), order_profile(src, reg), src)
    tree = Product(W["f"], ph)
    prof = order_profile(tree, reg)
    assert W["u"] in prof.conflicting
    assert not any(v[0] is tree for v in S._PROFILE_CACHE.values())


def test_wrong_fix_r3_a_profile_not_copied_lets_an_opaque_compound_move(monkeypatch):
    from jacopy.central.calculus.scalars import _CLEAN

    rows = [k for k in S_RISK if k.startswith(("S2", "S3"))]
    assert not any(_closed(_run("prove", *S_RISK[k])) for k in rows)
    monkeypatch.setattr(OA, "_source_profile", lambda node, registry: _CLEAN)  # WRONG-FIX
    src = MySum(W["u"], W["g"])
    ph = OpaqueOperand(kind_of(src, W["reg"]), OA._source_profile(src, W["reg"]), src)
    assert not order_profile(ph, W["reg"]).conflicting  # the NC leaf is lost: R3 red
    assert any(_closed(_run("prove", *S_RISK[k])) for k in rows)


# --------------------------------------------------------------------- #
# Acceptance, twin parity (R5), path parity (R6), records (R7), R1      #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(ACCEPTANCE))
def test_acceptance_closes_on_every_path_like_its_library_twin(name):
    mine, twin = ACCEPTANCE[name]
    for path in PATHS:
        res = _run(path, *mine)
        assert _closed(res), (name, path)
        assert not _has_placeholder(res), (name, path)  # R1
    r_mine, r_twin = _run("prove", *mine), _run("prove", *twin)
    assert _closed(r_twin), name  # R5: the twin closes too
    # R7: an honest node adds no record (the twin's requirements, up to the subject's name); an opaque
    # identity keeps exactly its one caller-opaque record
    opaque = name == "iX iX ksab = 0"
    assert _opaque_records(r_mine) == (1 if opaque else 0), name
    assert _record_set(r_mine, mine) == _record_set(r_twin, twin), name
    assert not any(str(getattr(x, "kind", "")) == "caller" for x in r_mine.requires
                   if not (isinstance(getattr(x, "key", None), tuple) and x.key[:1] == ("caller-opaque",))), name


@pytest.mark.parametrize("name", sorted(S_RISK))
def test_s_risk_rows_stay_residual_on_every_path(name):
    goal = S_RISK[name]
    for path in PATHS:
        res = _run(path, *goal)
        assert not _closed(res), (name, path)
        assert not _has_placeholder(res), (name, path)
    if "S1" not in name and "S4" not in name:
        assert simplify(goal[0], W["reg"]) != simplify(goal[1], W["reg"]) or not _closed(_run("prove", *goal))


def test_ratchet_r5_twin_parity_on_the_d_squared_rows():
    """``d d c = 0``: the library twin's status (RESIDUAL in prove's default today), never better."""
    from jacopy.central.tangent.exterior import CARTAN_TM

    d = CARTAN_TM.d
    a, b = W["a"], W["b"]
    for mine, twin in ((MySum(a, b), Sum(a, b)), (MyForm("ma", degree=1), forms("mal", degree=1)[0]),
                       (KeySum(a, b), Sum(a, b))):
        r_mine = _run("prove", Act(d, Act(d, mine)), Integer(0))
        r_twin = _run("prove", Act(d, Act(d, twin)), Integer(0))
        assert r_mine.status == r_twin.status


def test_ratchet_r6_simplify_equal_implies_prove_closed():
    for (lhs, rhs), _ in ACCEPTANCE.values():
        if simplify(lhs, W["reg"]) == simplify(rhs, W["reg"]):
            assert _closed(_run("prove", lhs, rhs))


def test_wrong_fix_hook_off_the_acceptance_rows_fall_back(monkeypatch):
    monkeypatch.setattr(OA, "abstract_site", lambda expr, registry, bound=(): None)  # WRONG-FIX
    for name in ("iX iX c = 0", "[M,Y] = -[Y,M]", "<cf a, X> = cf <a,X>"):
        assert not _closed(_run("prove", *ACCEPTANCE[name][0])), name


def test_wrong_fix_r7_the_opaque_record_dropped(monkeypatch):
    import jacopy.proof.result as R

    goal = ACCEPTANCE["iX iX ksab = 0"][0]
    assert _opaque_records(_run("prove", *goal)) == 1
    monkeypatch.setattr(R, "opaque_node_records", lambda *a, **k: ())  # WRONG-FIX
    assert _opaque_records(_run("prove", *goal)) == 0


# R1: no placeholder in any result


def test_ratchet_r1_the_step_builder_refuses_a_placeholder():
    eng = W["eng"]
    from jacopy.central.calculus.interior_rules import InteriorActDefinition

    rule = next(d for _, d in eng._candidates(Act(Interior(W["X"]), W["a"])) if isinstance(d, InteriorActDefinition))
    ph = _ph()
    with pytest.raises(JacoPyValueError):
        eng._build_step(Act(Interior(W["X"]), ph), Pairing(ph, W["X"]), rule)
    deep = Sum(W["f"], Product(W["g"], Pairing(ph, W["X"])))  # a placeholder below the top edges
    OA.note_result(deep)  # a result of a firing on an abstract site is walked whole
    with pytest.raises(JacoPyValueError):
        eng._build_step(Act(Interior(W["X"]), W["a"]), deep, rule)


def test_wrong_fix_r1_restore_skipped_leaks_or_is_refused(monkeypatch):
    monkeypatch.setattr(OA, "restore", lambda after, abstraction: after)  # WRONG-FIX
    goal = ACCEPTANCE["iX iX T = 0"][0]
    leaked = False
    for path in PATHS:
        res = _run(path, *goal)
        leaked = leaked or res is None or _has_placeholder(res) or not _closed(res)
    assert leaked


def test_restore_refuses_a_placeholder_left_in_a_payload():
    site = Act(Interior(W["X"]), MySum(W["a"], W["b"]))
    abs_ = OA.abstract_site(site, W["reg"])
    ph = next(iter(abs_.table))
    placeholder = [n for n in abs_.expr.children if isinstance(n, OpaqueOperand)]
    assert placeholder and placeholder[0].serial == ph
    assert OA.restore(abs_.expr, abs_) == site
    # a binder's dummy is no edge: a placeholder there cannot be mapped back, the firing is dropped
    assert OA.restore(IndexedSum(placeholder[0], (0, 1), W["f"]), abs_) is None
    assert OA.holds_placeholder(IndexedSum(placeholder[0], (0, 1), W["f"]))


# --------------------------------------------------------------------- #
# Refusals: head edge, bound dummy, kinds, numerals, the site itself    #
# --------------------------------------------------------------------- #


def test_the_abstraction_refuses_a_head_edge_the_site_itself_and_out_of_phase_kinds():
    reg, X, a = W["reg"], W["X"], W["a"]
    assert OA.abstract_site(Act(MyFlat(metric("g")), X), reg) is None  # head edge
    assert OA.abstract_site(MySum(a, W["b"]), reg) is None  # the site is the caller's node
    assert OA.abstract_site(Act(Interior(X), MyForm("mp", degree=Degree.var("p"))), reg) is None
    assert OA.abstract_site(Sum(MultiEval(MyTensor("mt", upper=0, lower=2), X, X), W["f"]), reg) is None
    assert OA.abstract_site(Product(MyInt(2), a), reg) is None
    assert OA.abstract_site(Sum(MySum(), W["f"]), reg) is None  # a zero type: no value claim inherited
    assert OA.abstract_site(Act(Interior(X), MySum(W["f"], a)), reg) is None  # mismatch


def test_the_same_node_is_one_placeholder_two_opaque_objects_are_two():
    reg, X = W["reg"], W["X"]
    c = MySum(W["a"], W["b"])
    abs_ = OA.abstract_site(Sum(Act(Interior(X), c), Neg(Act(Interior(X), c))), reg)
    assert len(abs_.table) == 1
    kp, kp2 = KeyProd(W["f"], W["g"]), KeyProd(W["f"], W["g"])
    abs2 = OA.abstract_site(Sum(Product(kp, W["a"]), Neg(Product(kp2, W["a"]))), reg)
    assert abs2 is None or len(abs2.table) == 2


def test_wrong_fix_head_edge_abstracted_reads_the_callers_head(monkeypatch):
    """``ma(X) = ⟨ma, X⟩`` with ``ma`` a caller's 1-form in the HEAD of a ``MultiEval``: the head's
    semantics would be read (a 1-form's type alone does not say how the caller evaluates it)."""
    import jacopy.core.trust as T

    ma = MyForm("ma", degree=1)
    goal = (MultiEval(ma, W["X"]), Pairing(ma, W["X"]))
    assert OA.abstract_site(goal[0], W["reg"]) is None
    assert not _closed(_run("prove", *goal))
    monkeypatch.setattr(T, "_head_edge", lambda cls: None)  # WRONG-FIX
    assert OA.abstract_site(goal[0], W["reg"]) is not None
    assert _closed(_run("prove", *goal))


def test_wrong_fix_the_deep_gate_answered_false_reads_a_callers_head(monkeypatch):
    import jacopy.proof.expansion as E

    goal = S_RISK["S4 MyFlat(g)(X) = g_flat(X)"]
    assert not _closed(_run("prove", *goal))
    monkeypatch.setattr(E, "_holds_foreign_node", lambda expr: False)  # WRONG-FIX
    assert _closed(_run("prove", *goal))


def test_wrong_fix_bound_dummy_not_checked(monkeypatch):
    site = _ii(W["X"], MySum(W["b2"], W["a"]))
    assert OA.abstract_site(site, W["reg"], bound=(W["b2"],)) is None
    monkeypatch.setattr(OA, "_mentions_bound", lambda node, bound: False)  # WRONG-FIX
    assert OA.abstract_site(site, W["reg"], bound=(W["b2"],)) is not None


def test_wrong_fix_out_of_phase_kinds_abstracted(monkeypatch):
    site = Act(Interior(W["X"]), MyForm("mp", degree=Degree.var("p")))
    assert OA.abstract_site(site, W["reg"]) is None
    monkeypatch.setattr(OA, "_phase1_kind", lambda k: True)  # WRONG-FIX
    assert OA.abstract_site(site, W["reg"]) is not None


def test_wrong_fix_reused_serials_make_two_sources_equal(monkeypatch):
    import jacopy.core.opaque_operand as O

    monkeypatch.setattr(O, "_SERIALS", itertools.repeat(7))  # WRONG-FIX
    p, q = _ph(W["a"]), _ph(W["b"])
    assert p == q and hash(p) == hash(q)  # R8 red: two sources share one identity


# --------------------------------------------------------------------- #
# R8: PERF2 hygiene                                                     #
# --------------------------------------------------------------------- #


def test_ratchet_r8_restored_tree_carries_no_pure_mark_and_the_hash_reads_the_serial_only():
    from jacopy.core.expr import NodeMeta
    from jacopy.core.trust import hash_keepable, pure_library_tree

    site = Act(Interior(W["X"]), MySum(W["a"], W["b"]))
    abs_ = OA.abstract_site(site, W["reg"])
    assert pure_library_tree(abs_.expr)  # the abstract site is a pure library tree (it may be marked)
    back = OA.restore(abs_.expr, abs_)
    assert back == site and not pure_library_tree(back)
    for n in (back,) + tuple(back.children):
        meta = getattr(n, "_meta", None)
        assert type(meta) is not NodeMeta or pure_library_tree(n)
    p = _ph(MySum(W["a"], W["b"]))
    assert hash_keepable(p, p._key())
    assert hash(p) == hash(("OpaqueOperand", ("opaque-operand", p.serial)))
    q = OpaqueOperand(p.kind, p.profile, p.source_key)
    assert p != q and hash(p) != hash(q)


def test_ratchet_r8_the_slot_memo_never_identifies_two_placeholders():
    from jacopy.core.pairing import _slot_class

    p, q = _ph(W["a"]), _ph(W["a"])
    _slot_class(p)
    assert _slot_class(q) == _slot_class(p)  # an answer per placeholder, never borrowed by equality
    assert p != q


# --------------------------------------------------------------------- #
# R4: the abstraction is the only deep bypass                           #
# --------------------------------------------------------------------- #


def _calls(name):
    found = set()
    for dirpath, _, files in os.walk(ROOT):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            tree = ast.parse(open(path, encoding="utf-8").read())
            for scope in ast.walk(tree):
                if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for node in ast.walk(scope):
                        if isinstance(node, ast.Call):
                            f = node.func
                            if (f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute)
                                    else None) == name:
                                found.add((rel, scope.name))
    return found


def test_ratchet_r4_abstract_site_is_called_by_the_firing_gate_only():
    assert _calls("abstract_site") == {("proof/expansion.py", "_firings")}


def test_ratchet_r4_the_foreign_node_question_is_asked_where_it_was():
    assert _calls("_holds_foreign_node") == {("proof/expansion.py", "_firings")}


def test_ratchet_r4_the_placeholder_is_made_by_the_abstraction_only():
    assert _calls("OpaqueOperand") == {("proof/operand_abstraction.py", "_placeholder_for")}


def test_wrong_fix_a_zero_typed_source_is_refused_twice():
    """No value claim is inherited: the phase-1 kind test refuses a zero type, and the placeholder
    itself refuses one (a second, independent layer)."""
    zero_kind = kind_of(Product(Integer(0), W["a"]), W["reg"])
    assert not OA._phase1_kind(zero_kind)
    assert not OA._phase1_kind(kind_of(MySum(), W["reg"]))
    with pytest.raises(JacoPyValueError):
        OpaqueOperand(zero_kind, order_profile(W["a"], W["reg"]), W["a"])
