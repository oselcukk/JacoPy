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
from jacopy.core.properties import Closed, NonCommuting, Scalar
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


class MyPairing(Pairing):
    pass


class MyMultiEval(MultiEval):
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
    w, w2 = forms("w w2", degree=2)
    return dict(reg=reg, f=f, g=g, u=u, X=X, Y=Y, a=a, b=b, b2=b2, w=w, w2=w2, eng=tangent_engine(registry=reg))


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
        # E-FIX-1 (K1 K): the brief's remaining S-risk rows
        "S2 iX(kp a) = kp iX a": (Act(Interior(X), Product(kp, a)), Product(kp, Act(Interior(X), a))),
        "S2 (kp a)^b = kp (a^b)": (Wedge(Product(kp, a), b), Product(kp, Wedge(a, b))),
        "S2 ksab^b2 + b2^ksab = 0": (Sum(Wedge(ksab, b2), Wedge(b2, ksab)), Z),
        "S4 MyPairing(a,X) = a(X)": (MyPairing(a, X), MultiEval(a, X)),
        "S4 MyMultiEval(w,X,Y) = w(X,Y)": (MyMultiEval(w, X, Y), MultiEval(w, X, Y)),
        "S5 <c2, X> = 0 (c2 a 2-form)": (Pairing(MySum(w, W["w2"]), X), Z),
        "S2 research D2: ksab^c = -c^ksab": (Wedge(ksab, b2), Neg(Wedge(b2, ksab)), _research_engine()),
        "S2 tilde D5: ti_ksab(f X) = f <ksab,X>": (Act(_tilde_interior(ksab), Product(f, X)),
                                                   Product(f, Pairing(ksab, X)), _tilde_engine()),
    }


def _research_engine():
    from jacopy.research.engine_assembly import WedgeScalarFactorDefinition, assemble_engine

    a, b = W["a"], W["b"]
    return assemble_engine(Wedge(a, Product(KeyProd(W["f"], W["g"]), b)), registry=W["reg"],
                           extra=(WedgeScalarFactorDefinition(W["reg"]),))


def _tilde_interior(x):
    from jacopy.packages.poisson.tilde import TildeInterior

    return TildeInterior(x)


def _tilde_engine():
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_engine

    return tilde_engine(poisson_structure("P"), registry=W["reg"])


ACCEPTANCE = _acceptance()
S_RISK = _s_risk()
PATHS = ("prove", "search", "eas", "certify", "show_equal")


def _run(path, lhs, rhs, eng=None, reg=None):
    reg = W["reg"] if reg is None else reg
    eng = W["eng"] if eng is None else eng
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


#: the library twins' atom names, read as their caller row's (R7 compares up to the subject's name)
_TWIN_NAMES = {"Tl": "T", "Ml": "M"}

#: R7 (1): the rows whose chain is the twin's: the requirements are EQUAL as sets (up to the name). On the
#: other rows the twin's chain has more steps (a normalizer splits and re-collects the library compound,
#: which karar 6 forbids on the caller's node), and the twin reads the content atoms visibly where the
#: placeholder's reads are recorded of every node of its source's graph: R7 (2) and (4) there
R7_EXACT = frozenset({"iX iX c = 0", "iX iX T = 0", "iX iX ma = 0", "iX iX ksab = 0", "iM iM a = 0",
                      "[M,Y] = -[Y,M]", "<c, X+Y> = <c,X>+<c,Y>"})


def _rename(text: str) -> str:
    import re

    for twin, mine in _TWIN_NAMES.items():
        text = re.sub(rf"\b{twin}\b", mine, text)
    return text


def _fact_set(res, *, twin=False, by_node=False):
    """The registry facts of ``res.requires``: ``(statement, declared)`` (exact), or ``(node, property,
    declared)`` with the raw / visible reading of one declaration identified (``by_node``); the twin's
    names read as the caller row's."""
    from jacopy.proof.registry_facts import facts_of

    name = _rename if twin else (lambda s: s)
    out = set()
    for f in facts_of(res.requires):
        if by_node:
            out.add((name(f.expr._repr_inner()), f.prop_cls.__name__, f.declared))
        else:
            out.add((name(f.describe()), f.declared))
    return out


def _subject_nodes(goal):
    """The displays of every node of the identity graph of every caller node in ``goal``."""
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.trust import library_node

    out = set()
    for side in goal:
        for n in iter_identity_nodes(side):
            if not library_node(n):
                out.update(m._repr_inner() for m in iter_identity_nodes(n))
    return out


def _r7_holds(name, r_mine, r_twin, goal) -> bool:
    """R7 (1) on :data:`R7_EXACT`, (2) everywhere: no fact the caller adds outside its subject's graph,
    and every twin fact on the subject's graph covered by the caller's (node, property, declared)."""
    if name in R7_EXACT and _fact_set(r_mine) != _fact_set(r_twin, twin=True):
        return False
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.trust import library_node

    mine, twin = _fact_set(r_mine, by_node=True), _fact_set(r_twin, twin=True, by_node=True)
    subject = _subject_nodes(goal)
    roots = {n._repr_inner() for side in goal for n in iter_identity_nodes(side) if not library_node(n)}
    outside_ok = {x for x in mine if x[0] not in subject} <= twin
    # a twin fact on the subject's graph: the caller's on the same node, or on the caller's node itself (a
    # pipeline pass reads the caller's node as one leaf where the twin's reads its content)
    inside_ok = all(x in mine or any((r,) + x[1:] in mine for r in roots)
                    for x in twin if x[0] in subject)
    return outside_ok and inside_ok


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
    from jacopy.core.properties import NonDegenerate

    reg = PropertyRegistry()
    # (a neutral property every subject shape accepts: Scalar on a placeholder of a form is refused since
    # K-SAG F26-T T0.0 gate r1, K1 K-5 — its type is no function)
    reg.declare(_ph(), NonDegenerate())  # WRONG-FIX shape: the guard is gone, the declaration lands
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
    assert _r7_holds(name, r_mine, r_twin, mine), name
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


# --------------------------------------------------------------------- #
# E-FIX-1 A: no long-lived table keeps a placeholder (contract 5)       #
# --------------------------------------------------------------------- #


def test_the_abstraction_scope_is_reentrant_and_exception_safe():
    from jacopy.core.opaque_operand import abstraction_open, abstraction_scope

    assert not abstraction_open()
    with abstraction_scope():
        assert abstraction_open()
        with abstraction_scope():
            assert abstraction_open()
        assert abstraction_open()
    assert not abstraction_open()
    with pytest.raises(RuntimeError):
        with abstraction_scope():
            with abstraction_scope():
                raise RuntimeError("inside")
    assert not abstraction_open()


def _live_placeholders_in_jacopy_tables():
    """``{module.global: count}`` of the placeholders reachable from a ``jacopy`` module's globals (a
    table, a memo, a context), functions, classes and other modules not entered."""
    import gc
    import sys
    import types

    gc.collect()
    module_dicts = {id(vars(m)) for m in list(sys.modules.values()) if m is not None}
    skip = (types.ModuleType, type, types.FunctionType, types.MethodType, types.CodeType, types.FrameType)
    found: dict = {}
    for modname, mod in list(sys.modules.items()):
        if mod is None or not modname.startswith("jacopy"):
            continue
        for key, value in list(vars(mod).items()):
            if isinstance(value, skip):
                continue
            stack, seen = [value], set()
            while stack:
                o = stack.pop()
                if id(o) in seen or isinstance(o, skip) or id(o) in module_dicts:
                    continue
                seen.add(id(o))
                if type(o) is OpaqueOperand:
                    found[f"{modname}.{key}"] = found.get(f"{modname}.{key}", 0) + 1
                    continue
                stack.extend(gc.get_referents(o))
    return found


def _run_the_lane_rows():
    for mine, _ in ACCEPTANCE.values():
        for path in PATHS:
            _run(path, *mine)
    for goal in S_RISK.values():
        for path in PATHS:
            _run(path, *goal)


def test_ratchet_r2_no_module_level_table_keeps_a_placeholder():
    """After the lane's rows on every path no ``jacopy`` table keeps a placeholder. The tables are
    emptied first: the unit tests above make placeholders by hand, outside any abstraction (the
    engine never does: R4), and hand them to a table directly."""
    _clear_the_guarded_tables()
    _run_the_lane_rows()
    assert _live_placeholders_in_jacopy_tables() == {}


@pytest.mark.parametrize("guarded", ["_slot_class", "record_order_scan", "_read_clear", "store"])
def test_wrong_fix_a_table_written_while_the_abstraction_is_open(monkeypatch, guarded):
    """Each long-lived table's write asks THE scope question; with one guard answering "closed" (the
    write made), the gc ratchet finds the placeholders that table keeps."""
    import sys

    import jacopy.core.opaque_operand as O

    real = O.abstraction_open

    def answer():
        if sys._getframe(1).f_code.co_name == guarded:
            return False  # WRONG-FIX: this table's write is made while the abstraction is open
        return real()

    monkeypatch.setattr(O, "abstraction_open", answer)
    _clear_the_guarded_tables()
    try:
        _run_the_lane_rows()
        if guarded == "store":
            # the honesty walk keeps only a tree holding a caller's node (a pure tree is marked in its own
            # slot): an abstract site holds none, so the case is built directly, inside the scope
            from jacopy.core.opaque_operand import abstraction_scope
            from jacopy.core.trust import honest_identity

            with abstraction_scope():
                assert honest_identity(Sum(MySum(W["a"], W["b"]), Product(W["f"], _ph())))
        assert _live_placeholders_in_jacopy_tables()
    finally:
        _clear_the_guarded_tables()


def test_the_honesty_walk_keeps_no_placeholder_tree_while_the_abstraction_is_open():
    from jacopy.core.opaque_operand import abstraction_scope
    from jacopy.core.trust import honest_identity

    _clear_the_guarded_tables()
    with abstraction_scope():
        assert honest_identity(Sum(MySum(W["a"], W["b"]), Product(W["f"], _ph())))
    assert _live_placeholders_in_jacopy_tables() == {}


def _clear_the_guarded_tables():
    """Empty the four guarded memos (a performance cache each: clearing changes no answer)."""
    from jacopy.central.calculus import scalars
    from jacopy.core import pairing, trust

    pairing._SLOT_MEMO.clear()
    scalars._SCAN_RECORDED.clear()
    trust._READ_MEMO.clear()
    OA._ABSTRACT_RESULTS.clear()


# --------------------------------------------------------------------- #
# E-FIX-1 B: no declaration's subject holds a placeholder               #
# --------------------------------------------------------------------- #


def test_ratchet_r2_a_subject_holding_a_placeholder_is_refused():
    reg = PropertyRegistry()
    p = _ph()
    v = reg.version
    for subject in (Product(W["f"], p), Pairing(Product(W["g"], p), W["X"]), IndexedSum(p, (0, 1), W["f"])):
        with pytest.raises(JacoPyValueError):
            reg.declare(subject, Scalar())
    assert reg.version == v and not list(reg._props)
    # a subject without one: declared as before (an annotation: Scalar on a compound is no longer read, F26-T)
    reg.declare(Product(W["f"], W["g"]), Closed())


def test_wrong_fix_r2_the_subject_walk_reads_the_top_node_only(monkeypatch):
    import jacopy.core.opaque_operand as O

    monkeypatch.setattr(O, "holds_placeholder", lambda root: type(root) is OpaqueOperand)  # WRONG-FIX
    reg = PropertyRegistry()
    reg.declare(Product(W["f"], _ph()), Closed())
    assert len(list(reg._props)) == 1


# --------------------------------------------------------------------- #
# E-FIX-1 C: contract 7, dependency completeness by sensitivity (R7 (4)) #
# --------------------------------------------------------------------- #


def _sensitivity_misses(goal, base, subject):
    """``[(node, property)]``: a declaration on a node of ``goal`` -- an atom, or a node whose display is
    in ``subject`` (the caller's node and its identity graph; the twin's node of the same display) -- in
    a fresh registry like ``W``'s, that takes the verdict out of CLOSED while ``base.requires`` holds no
    fact on that node and property (raw or visible): a dependency the certificate does not state."""
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.properties import Graded
    from jacopy.proof.registry_facts import facts_of

    stated = {(f.expr._repr_inner(), f.prop_cls) for f in facts_of(base.requires)}
    nodes: dict = {}
    for side in goal:
        for n in iter_identity_nodes(side):
            shown = n._repr_inner()
            if n.is_atom or _rename(shown) in subject:
                nodes.setdefault(shown, n)
    misses = []
    for shown, n in nodes.items():
        # (AntiCommuting left the list: the per-object declaration is refused, K-SAG F26-T AC step)
        for prop in (NonCommuting(), Graded(1)):
            if isinstance(prop, Graded) and not n.is_atom:
                # a compound's Graded is judged by THE goal gate in every context the verdict is used in
                # (kind.py _compound_graded_conflict, a negative pre-filter: no absence recorded by design,
                # KS-8 allowlist); library twin and caller alike
                continue
            fresh = _world()
            try:
                fresh["reg"].declare(n, prop)
            except Exception:  # noqa: BLE001 - a declaration the registry refuses is no question
                continue
            res = _run("prove", *goal, eng=tangent_engine(registry=fresh["reg"]), reg=fresh["reg"])
            if not _closed(res) and (shown, type(prop)) not in stated:
                misses.append((shown, type(prop).__name__))
    return misses


@pytest.mark.parametrize("name", sorted(ACCEPTANCE))
def test_ratchet_r7_every_dependency_the_verdict_has_is_stated(name):
    mine, twin = ACCEPTANCE[name]
    subject = _subject_nodes(mine)
    assert _sensitivity_misses(mine, _run("prove", *mine), subject) == [], name
    assert _sensitivity_misses(twin, _run("prove", *twin), subject) == [], name  # the library twin's too


def test_wrong_fix_r7_a_placeholder_absence_read_not_translated(monkeypatch):
    real = OA._translate_fact

    def dropped(expr, prop_cls, value, raw, abstraction, out):
        if type(expr) is OpaqueOperand and value is None:
            return True  # WRONG-FIX: the absence the placeholder answered is not stated of its source
        return real(expr, prop_cls, value, raw, abstraction, out)

    monkeypatch.setattr(OA, "_translate_fact", dropped)
    assert any(_sensitivity_misses(mine, _run("prove", *mine), _subject_nodes(mine))
               for mine, _ in ACCEPTANCE.values())


# --------------------------------------------------------------------- #
# E-FIX-1 E: an order restriction on a LIBRARY compound (KE K-5a)       #
# --------------------------------------------------------------------- #


def _k5a_world():
    reg = PropertyRegistry()
    f2, g2, h2 = functions("f2 g2 h2", registry=reg)
    k, m = jacopy.Symbol("k"), jacopy.Symbol("m")
    reg.declare(k, Scalar())
    reg.declare(m, Scalar())
    (X,) = vector_fields("X")
    (a2,) = forms("a2", degree=1)
    return reg, f2, g2, h2, k, m, X, a2


def _k5a_rows(s, h2, X, a2):
    """KE's three rows (and the odd-subject swap): true for the library's reading of ``s`` from its parts,
    false under an order restriction stated of ``s`` itself."""
    return [(Product(s, a2), Product(a2, s)), (Product(s, h2), Product(h2, s)),
            (Pairing(a2, Product(s, X)), Product(s, Pairing(a2, X)))]


def test_an_order_restriction_on_a_library_compound_is_refused():
    from jacopy.core.properties import Graded
    from jacopy.errors import ConflictingDeclarationError

    reg, f2, g2, h2, k, m, X, a2 = _k5a_world()
    v = reg.version
    for subject in (Sum(f2, g2), Product(k, m), Act(X, f2)):
        for prop in (NonCommuting(),):
            with pytest.raises(ConflictingDeclarationError, match="a node with Expr edges"):
                reg.declare(subject, prop)
    from jacopy.core.expr import Expr

    for cls in (Sum, Product, Expr):
        with pytest.raises(ConflictingDeclarationError, match="its nodes carry Expr edges"):
            reg.declare_for_class(cls, NonCommuting())
    assert not any(reg.has(s, NonCommuting) for s in (Sum(f2, g2), Product(k, m), Act(X, f2), f2, h2))
    assert reg.version >= v
    reg.declare(Sum(f2, g2), Graded(0))  # the degree its operands type it (a function): accepted
    reg.declare(MySum(f2, g2), NonCommuting())  # a caller's compound node is a leaf for the library
    assert reg.has(MySum(f2, g2), NonCommuting)
    reg.declare(f2, NonCommuting())  # on the atoms
    PropertyRegistry().declare_for_class(jacopy.Symbol, NonCommuting())  # an atom class


def test_a_graded_declaration_against_a_compounds_type_is_refused():
    """``Graded(k != 0)`` on a compound its operands type a function was accepted in E-FIX-1 and left to the
    use-time comparison of the typing; since E-FIX-3 a Graded the type reads otherwise is refused when made
    (KE r3 S-1: on a vector or slot node no judge compared it), the agreeing ``Graded(0)`` is accepted."""
    from jacopy.core.properties import Graded
    from jacopy.errors import ConflictingDeclarationError

    for subject_of in (lambda e: Sum(e[1], e[2]), lambda e: Product(e[4], e[5])):
        env = _k5a_world()
        reg = env[0]
        s = subject_of(env)
        for deg in (1, 2, -1):
            with pytest.raises(ConflictingDeclarationError, match="its type gives it degree 0"):
                reg.declare(s, Graded(deg))
        assert not reg.has(s, Graded)
        reg.declare(s, Graded(0))


def test_wrong_fix_the_compound_guard_removed_the_ke_rows_close(monkeypatch):
    from jacopy.core.registry import PropertyRegistry as R

    monkeypatch.setattr(R, "_order_declaration_conflict", lambda self, prop, expr=None, cls=None: None)  # WRONG-FIX
    reg, f2, g2, h2, k, m, X, a2 = _k5a_world()
    s = Sum(f2, g2)
    reg.declare(s, NonCommuting())  # the restriction lands, then a normalizer rewrites s away
    eng = tangent_engine(registry=reg)
    assert all(_closed(_run("prove", *row, eng=eng, reg=reg)) for row in _k5a_rows(s, h2, X, a2))


# --------------------------------------------------------------------- #
# E-FIX-3 (K1 r3, KE r3 rule 2): no order declaration by a predicate     #
# --------------------------------------------------------------------- #


def _order_declarations():
    from jacopy.core.properties import Graded

    # (AntiCommuting left the table: the per-object declaration is refused on every route, K-SAG F26-T AC step)
    return {"NC": NonCommuting(), "G0": Graded(0), "G1": Graded(1),
            "Gn": Graded(Degree.var("n")), "G2n+1": Graded(Degree.var("n") * 2 + 1)}


@pytest.mark.parametrize("prop", sorted(_order_declarations()))
@pytest.mark.parametrize("which", ["sum", "product", "atom", "slot atom", "everything"])
def test_an_order_declaration_by_a_predicate_is_refused(which, prop):
    """The predicate route carries no order declaration (NonCommuting, Graded of any
    degree), whatever it matches: refused before anything changes; the exact and class routes remain
    (E-FIX-3, replacing the verdict-boundary conflict check of E-FIX-1/2)."""
    from jacopy.errors import ConflictingDeclarationError

    reg, f2, g2, h2, k, m, X, a2 = _k5a_world()
    subject = {"sum": Sum(f2, g2), "product": Product(k, m), "atom": h2,
               "slot atom": _metric_value(X, X), "everything": None}[which]
    pred = (lambda e: True) if subject is None else (lambda e, s=subject: e == s)
    v, n = reg.version, len(reg._by_predicate)
    with pytest.raises(ConflictingDeclarationError, match="by a predicate"):
        reg.declare_for_predicate(pred, _order_declarations()[prop])
    assert reg.version == v and len(reg._by_predicate) == n


def test_a_permission_by_a_predicate_is_unchanged():
    from jacopy.core.properties import Closed

    reg, f2, g2, h2, k, m, X, a2 = _k5a_world()
    reg.declare_for_predicate(lambda e: e == Sum(f2, g2), Scalar())
    reg.declare_for_predicate(lambda e: e == h2, Closed())
    assert reg.has(Sum(f2, g2), Scalar) and reg.has(h2, Closed)


def test_an_atom_order_restriction_is_declared_on_the_exact_route():
    """The former atom-predicate row (``e == h2`` NonCommuting) on the exact route: read as before."""
    reg, f2, g2, h2, k, m, X, a2 = _k5a_world()
    reg.declare(h2, NonCommuting())
    eng = tangent_engine(registry=reg)
    assert _closed(_run("prove", Product(f2, a2), Product(a2, f2), eng=eng, reg=reg))
    assert not _closed(_run("prove", Product(h2, a2), Product(a2, h2), eng=eng, reg=reg))


def _subgrouping_rows():
    """K1 r3's rows: a NonCommuting predicate naming a SUB-GROUPING of a flattened node (``k·m`` inside
    ``k·m·a2``, ``f2 + g2`` inside ``f2 + g2 + h2``); the restriction forbids each swap, the verdict
    boundary's node walk never met the named node."""
    reg, f2, g2, h2, k, m, X, a2 = _k5a_world()
    km, fg, fgh = Product(k, m), Sum(f2, g2), Sum(f2, g2, h2)
    return reg, [(km, (Product(k, m, a2), Product(a2, k, m))),
                 (fg, (Product(fgh, a2), Product(a2, fgh)))]


def test_a_sub_grouping_predicate_restriction_is_refused_on_every_route():
    from jacopy.errors import ConflictingDeclarationError

    reg, rows = _subgrouping_rows()
    eng = tangent_engine(registry=reg)
    for named, goal in rows:
        with pytest.raises(ConflictingDeclarationError, match="by a predicate"):
            reg.declare_for_predicate(lambda e, s=named: e == s, NonCommuting())
        with pytest.raises(ConflictingDeclarationError, match="a node with Expr edges"):
            reg.declare(named, NonCommuting())
        assert _closed(_run("prove", *goal, eng=eng, reg=reg))  # true: nothing restricts the parts


def test_wrong_fix_a_predicate_order_declaration_accepted_closes_the_sub_grouping_rows(monkeypatch):
    monkeypatch.setattr(PropertyRegistry, "_predicate_order_refusal", staticmethod(lambda prop: None))  # WRONG-FIX
    reg, rows = _subgrouping_rows()
    for named, _ in rows:
        reg.declare_for_predicate(lambda e, s=named: e == s, NonCommuting())
    eng = tangent_engine(registry=reg)
    assert all(_closed(_run("prove", *goal, eng=eng, reg=reg)) for _, goal in rows)


# --------------------------------------------------------------------- #
# E-FIX-1 F: the placeholder behaves like the twin (KE M-1...M-3)       #
# --------------------------------------------------------------------- #


def _f_rows():
    """``(label, registry maker, (caller goal), (twin goal))``: rows the lane's extra refusals (a
    non-natural power edge, strict / axioms() mode, a declaration on the node) refused while the twin
    closes; the placeholder now stands as the twin."""
    from jacopy.core.expr import Power, Rational
    from jacopy.core.properties import Graded

    f, g, X, a = W["f"], W["g"], W["X"], W["a"]
    cf, lcf, c, lc = MySum(f, g), Sum(f, g), MySum(a, W["b"]), Sum(a, W["b"])

    def plain(reg):
        return reg

    def strict(reg):
        reg.set_strict(True)
        return reg

    def graded0(node):
        def make(reg):
            reg.declare(node, Graded(0))
            return reg
        return make

    inv, root = Integer(-1), Rational(1, 2)
    return [
        ("M-1 iX(cf^-1 a)", plain, (Act(Interior(X), Product(Power(cf, inv), a)),
                                    Product(Power(cf, inv), Act(Interior(X), a))),
         (Act(Interior(X), Product(Power(lcf, inv), a)), Product(Power(lcf, inv), Act(Interior(X), a)))),
        ("M-1 <cf^-1 a, X>", plain, (Pairing(Product(Power(cf, inv), a), X), Product(Power(cf, inv), Pairing(a, X))),
         (Pairing(Product(Power(lcf, inv), a), X), Product(Power(lcf, inv), Pairing(a, X)))),
        ("M-1 iX(cf^(1/2) a)", plain, (Act(Interior(X), Product(Power(cf, root), a)),
                                       Product(Power(cf, root), Act(Interior(X), a))),
         (Act(Interior(X), Product(Power(lcf, root), a)), Product(Power(lcf, root), Act(Interior(X), a)))),
        ("M-2 strict iX iX c", strict, (_ii(X, c), Integer(0)), (_ii(X, lc), Integer(0))),
        ("M-2 strict <cf a, X>", strict, (Pairing(Product(cf, a), X), Product(cf, Pairing(a, X))),
         (Pairing(Product(lcf, a), X), Product(lcf, Pairing(a, X)))),
        ("M-3 Graded(0) <cf a, X>", None, (Pairing(Product(cf, a), X), Product(cf, Pairing(a, X))),
         (Pairing(Product(lcf, a), X), Product(lcf, Pairing(a, X)))),
    ]


@pytest.mark.parametrize("row", _f_rows(), ids=lambda r: r[0])
def test_the_placeholder_stands_as_the_twin_where_the_extra_refusals_stood(row):
    from jacopy.core.properties import Graded

    label, make, mine, twin = row
    for goal, node in ((mine, MySum(W["f"], W["g"])), (twin, Sum(W["f"], W["g"]))):
        reg = _world()["reg"]
        if make is None:
            reg.declare(node, Graded(0))
        else:
            reg = make(reg)
        eng = tangent_engine(registry=reg)
        res = _run("prove", *goal, eng=eng, reg=reg)
        if "^-1" in label:
            # the inverse of the compound f + g closes only under its recorded condition, for the caller's node and
            # its twin alike: a RESIDUAL naming it (K-SAG F26-MEK item 5d)
            assert res.status == "RESIDUAL" and res.closes_if, (label, goal, res.status)
        else:
            assert _closed(res), (label, goal)
        assert not _has_placeholder(res)


# --------------------------------------------------------------------- #
# E-FIX-1 G: a citation's side derivation on the abstract site          #
# --------------------------------------------------------------------- #


def _modulo_citation():
    from jacopy.core.expr import Symbol
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.theorems import Theorem, TheoremDefinition

    y = Symbol("y")
    r = prove(Sum(y, Neg(y)), Integer(0), engine=ExpansionEngine())
    t = Theorem("ysub", "y - y = 0", Sum(y, Neg(y)), Integer(0), r.chain).with_structural_requires()
    return y, ExpansionEngine([TheoremDefinition(t, modulo=tangent_engine(registry=W["reg"]))])


def test_a_rule_with_a_side_derivation_does_not_fire_on_an_abstract_site():
    """``ι_X ι_X c + y = y`` by the theorem ``y − y = 0`` cited modulo the tangent engine: the twin closes
    (its modulo normalization is a child of the citing step); at the caller's site the citation's side
    derivation would run over the placeholder tree and its steps would need a new minting site to be
    stated of the caller's node, so the citation does not fire there (E-FIX-1 section 8: a completeness
    gap, never a lost record); nothing leaks and no citation state keeps the placeholder."""
    from jacopy.proof import theorems

    y, outer = _modulo_citation()
    X = W["X"]
    twin = _run("prove", Sum(_ii(X, Sum(W["a"], W["b"])), y), y, eng=outer)
    assert _closed(twin)
    mine = _run("prove", Sum(_ii(X, MySum(W["a"], W["b"])), y), y, eng=outer)
    assert not _closed(mine) and not _has_placeholder(mine)
    assert not any(OA.holds_placeholder(k[2]) for k in (theorems._PENDING.get() or {}))


# --------------------------------------------------------------------- #
# E-FIX-2 (KE r2 S-1): an order restriction on a library node with      #
# Expr edges -- slot-carrying atoms included                            #
# --------------------------------------------------------------------- #

#: KE r2's subjects: library atoms that carry Expr slots and are rewritten by their own rules (metric
#: symmetry and slot linearity, Poisson bracket unfolding); each with the rows its restriction forbids
_SLOT_SUBJECTS = {
    "g(Y,X)": ("metric", lambda e: _metric_value(e["Y"], e["X"])),
    "g(X, f2 Y)": ("metric", lambda e: _metric_value(e["X"], Product(e["f2"], e["Y"]))),
    "g(X+V, Y)": ("metric", lambda e: _metric_value(Sum(e["X"], e["V"]), e["Y"])),
    "{g2, f2}": ("poisson", lambda e: e["P"].bracket(e["g2"], e["f2"])),
    "{f2 g2, h2}": ("poisson", lambda e: e["P"].bracket(Product(e["f2"], e["g2"]), e["h2"])),
    "{f2, g2}": ("poisson", lambda e: e["P"].bracket(e["f2"], e["g2"])),
}


def _metric_value(x, y):
    from jacopy.packages.metric_affine.metric import MetricValue

    return MetricValue("g", x, y)


def _slot_world():
    from jacopy.packages.poisson.core import poisson_structure

    reg = PropertyRegistry()
    f2, g2, h2 = functions("f2 g2 h2", registry=reg)
    X, Y, V = vector_fields("X Y V")
    (a2,) = forms("a2", degree=1)
    return dict(reg=reg, f2=f2, g2=g2, h2=h2, X=X, Y=Y, V=V, a2=a2, P=poisson_structure("Pi"))


def _slot_engine(which, env):
    if which == "metric":
        from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

        return metric_affine_engine(registry=env["reg"])
    from jacopy.packages.poisson.core import poisson_engine

    return poisson_engine(registry=env["reg"], structures=(env["P"],))


def _slot_rows(which, s, env):
    """KE r2's ACCEPTS rows of the subject ``s``: false under the restriction stated of ``s``."""
    h2, X, a2 = env["h2"], env["X"], env["a2"]
    rows = [(Product(s, h2), Product(h2, s))]
    if which == "metric":
        rows.append((Product(h2, s), Product(s, h2)))
    rows.append((Pairing(a2, Product(s, X)), Product(s, Pairing(a2, X))))
    if which == "metric":
        rows.append((Product(s, a2), Product(a2, s)))
    return rows


def _order_props():
    # (KE r2 read NC and AC; the per-object AntiCommuting is refused on every route since the K-SAG F26-T AC
    # step — test_contract_order_relations — so the NC half of KE r2's 36 rows remains)
    return (NonCommuting(),)


def test_ke_r2_slot_atom_rows_are_eighteen():
    env = _slot_world()
    assert sum(len(_slot_rows(w, mk(env), env)) * len(_order_props()) for w, mk in _SLOT_SUBJECTS.values()) == 18


def test_an_order_restriction_on_a_library_node_with_expr_edges_is_refused():
    """NC on a library atom that carries Expr slots (``g(Y, X)``, ``{f, g}``, ``Flat(g)``, the canonical
    ``g(X, Y)`` too: the guard reads the node's edges, not its slot order) is refused at declare, exact and
    class routes; a leaf (an atom with no Expr edge) and a leaf class are unchanged."""
    from jacopy.errors import ConflictingDeclarationError
    from jacopy.packages.metric_affine.metric import MetricValue
    from jacopy.packages.poisson.core import PoissonBracketValue

    env = _slot_world()
    reg = env["reg"]
    subjects = [mk(env) for _, mk in _SLOT_SUBJECTS.values()]
    subjects += [_metric_value(env["X"], env["Y"]), Flat(metric("g")), Interior(env["X"])]
    for subject in subjects:
        for prop in _order_props():
            with pytest.raises(ConflictingDeclarationError, match="a node with Expr edges"):
                reg.declare(subject, prop)
    for cls in (MetricValue, PoissonBracketValue, Flat, Interior):
        with pytest.raises(ConflictingDeclarationError, match="its nodes carry Expr edges"):
            reg.declare_for_class(cls, NonCommuting())
    assert not any(reg.has(s, NonCommuting) for s in subjects)
    reg.declare(env["f2"], NonCommuting())  # leaves: unchanged
    reg.declare(metric("g"), NonCommuting())
    # (the AntiCommuting leaf rows — metric, vector field refused, odd 1-form accepted — left with the per-object
    # AntiCommuting: refused on every subject, K-SAG F26-T AC step, test_contract_order_relations)
    reg.declare(env["X"], NonCommuting())
    PropertyRegistry().declare_for_class(VectorField, NonCommuting())
    from jacopy.core.expr import Atom

    PropertyRegistry().declare_for_class(Atom, NonCommuting())  # every atom: leaves read it too


@pytest.mark.parametrize("subject", sorted(_SLOT_SUBJECTS))
def test_a_predicate_restriction_on_a_slot_atom_is_refused(subject):
    """KE r2's ACCEPTS rows (the NC half of its 36: 18) by the predicate route (``e == s``): the declaration is refused when made
    (E-FIX-3; E-FIX-2 left it to a conflict at the verdict boundary); the registry stays as it was and the
    true rows' undeclared twins are what a proof sees."""
    from jacopy.errors import ConflictingDeclarationError

    which, mk = _SLOT_SUBJECTS[subject]
    env = _slot_world()
    s = mk(env)
    for prop in _order_props():
        with pytest.raises(ConflictingDeclarationError, match="by a predicate"):
            env["reg"].declare_for_predicate(lambda e, s=s: e == s, prop)
    assert not env["reg"]._by_predicate


def _atom_criterion(self, prop, *, expr=None, cls=None):
    """E-FIX-1's guard: a compound is a node that is no Atom (slot atoms pass)."""
    from jacopy.core.expr import Atom
    from jacopy.core.trust import is_library_class
    from jacopy.errors import ConflictingDeclarationError

    if not isinstance(prop, NonCommuting):
        return
    if cls is not None:
        if is_library_class(cls) and not issubclass(cls, Atom):
            raise ConflictingDeclarationError("library compound class")
    elif not isinstance(expr, Atom) and is_library_class(type(expr)):
        raise ConflictingDeclarationError("library compound")


def test_wrong_fix_an_atom_based_criterion_lets_the_slot_atom_rows_close(monkeypatch):
    monkeypatch.setattr(PropertyRegistry, "_order_declaration_conflict", _atom_criterion)  # WRONG-FIX
    env = _slot_world()
    s = _SLOT_SUBJECTS["g(Y,X)"][1](env)
    env["reg"].declare(s, NonCommuting())  # accepted: the restriction lands on a node its rules rewrite
    eng = _slot_engine("metric", env)
    assert all(_closed(_run("prove", *row, eng=eng, reg=env["reg"])) for row in _slot_rows("metric", s, env))


# --------------------------------------------------------------------- #
# E-FIX-2 (KE r2 K-3): a symbolic Graded on a library node with edges   #
# --------------------------------------------------------------------- #


def _odd_world():
    from jacopy.core.properties import Graded

    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    a2, b2, c2 = forms("a2 b2 c2", degree=1)
    s = jacopy.Symbol("s")
    reg.declare(s, Graded(1))
    return reg, f2, g2, a2, b2, c2, s


def test_a_symbolic_graded_on_a_library_node_with_edges_is_refused():
    """``Graded(2n + 1)`` on ``f2 + g2`` (a function) was accepted and read as the type's degree 0:
    ``(f2 + g2)·s = s·(f2 + g2)`` CLOSED for an odd ``s`` against the declared odd degree. Refused at declare
    (exact and class routes, any symbolic degree); a concrete Graded on a compound and a symbolic one on a leaf
    are unchanged."""
    from jacopy.core.properties import Graded
    from jacopy.errors import ConflictingDeclarationError

    reg, f2, g2, a2, b2, c2, s = _odd_world()
    n = Degree.var("n")
    subjects = (Sum(f2, g2), Wedge(a2, b2), _metric_value(W["X"], W["Y"]))
    for deg in (n, n * 2 + 1, n * 2):
        for subject in subjects:
            with pytest.raises(ConflictingDeclarationError, match="a symbolic degree on a node with Expr edges"):
                reg.declare(subject, Graded(deg))
        with pytest.raises(ConflictingDeclarationError, match="its nodes carry Expr edges"):
            reg.declare_for_class(Sum, Graded(deg))
    assert not any(reg.has(x, Graded) for x in subjects)
    reg.declare(Wedge(a2, b2), Graded(2))  # concrete, the degree its type gives it
    sn = jacopy.Symbol("sn")
    reg.declare(sn, Graded(n))  # a leaf: its symbolic parity is read
    PropertyRegistry().declare_for_class(jacopy.Symbol, Graded(n))


def test_wrong_fix_a_symbolic_graded_accepted_closes_against_the_declared_odd_degree(monkeypatch):
    from jacopy.core.properties import Graded

    real = PropertyRegistry._order_declaration_conflict

    def graded_passes(self, prop, *, expr=None, cls=None):
        if isinstance(prop, Graded):
            return  # WRONG-FIX: a symbolic degree on a compound is accepted (read as the type's degree)
        real(self, prop, expr=expr, cls=cls)

    monkeypatch.setattr(PropertyRegistry, "_order_declaration_conflict", graded_passes)
    import jacopy.central.objects.kind as K

    # since K-SAG F26-T T0.0 the reading refuses the same declaration (the degree judge): both layers off
    monkeypatch.setattr(K, "_graded_conflict", lambda expr, registry, typed: None)  # WRONG-FIX
    reg, f2, g2, a2, b2, c2, s = _odd_world()
    S, Wd = Sum(f2, g2), Wedge(a2, b2)
    odd = Graded(Degree.var("n") * 2 + 1)
    reg.declare(S, odd)
    reg.declare(Wd, odd)
    eng = tangent_engine(registry=reg)
    assert _closed(_run("prove", Product(S, s), Product(s, S), eng=eng, reg=reg))
    assert _closed(_run("prove", Wedge(Wd, c2), Wedge(c2, Wd), eng=eng, reg=reg))


# --------------------------------------------------------------------- #
# E-FIX-3 (KE r3 S-1): a Graded must agree with the degree read from     #
# the node's type; where none is read, a leaf only                       #
# --------------------------------------------------------------------- #


def _graded_world():
    """KE r3's world: functions f2, g2, h2; vector fields X, Y, V; 1-forms a2, b2; an odd symbol s."""
    from jacopy.core.properties import Graded
    from jacopy.packages.poisson.core import poisson_structure

    reg = PropertyRegistry()
    f2, g2, h2 = functions("f2 g2 h2", registry=reg)
    X, Y, V = vector_fields("X Y V")
    a2, b2 = forms("a2 b2", degree=1)
    s = jacopy.Symbol("s")
    reg.declare(s, Graded(1))
    return dict(reg=reg, f2=f2, g2=g2, h2=h2, X=X, Y=Y, V=V, a2=a2, b2=b2, s=s, P=poisson_structure("Pi"))


def _ke_r3_rows():
    """``(label, subject, declared degree, engine kind, (lhs, rhs))``: KE r3 S-1 rows. Each row is TRUE by
    the node's type and FALSE under the declared degree (the declaration flips the sign or forbids the
    swap); at ``28bda97`` the declaration was accepted, read by no judge, and the row CLOSED on every path."""
    from jacopy.central.tangent.exterior import CARTAN_TM

    e = _graded_world()
    lie = CARTAN_TM.lie
    X, Y, V, a2, b2, s = e["X"], e["Y"], e["V"], e["a2"], e["b2"], e["s"]
    om = Wedge(a2, b2)
    gxy, bra = _metric_value(X, Y), e["P"].bracket(e["f2"], e["g2"])
    rows = [("g(X,Y) G1", gxy, 1, "metric", (Product(gxy, s), Product(s, gxy))),
            ("{f2,g2} G1", bra, 1, "poisson", (Product(bra, s), Product(s, bra)))]
    for lab, vec in (("X+Y", Sum(X, Y)), ("f2 X", Product(e["f2"], X)), ("-X", Neg(X))):
        for deg in (0, 2):
            rows.append((f"{lab} G{deg}", vec, deg, "tangent", (Wedge(vec, V), Neg(Wedge(V, vec)))))
    for deg in (1, 3):
        rows.append((f"X^Y G{deg}", Wedge(X, Y), deg, "tangent", (Wedge(Wedge(X, Y), V), Wedge(V, Wedge(X, Y)))))
    ix = lambda v, x: Act(Interior(v), x)  # noqa: E731
    rows.append(("Interior(X) G0", Interior(X), 0, "tangent", (ix(X, ix(V, om)), Neg(ix(V, ix(X, om))))))
    rows.append(("Lie(Y) G1", lie(Y), 1, "tangent",
                 (Act(lie(Y), om), Sum(Wedge(Act(lie(Y), a2), b2), Wedge(a2, Act(lie(Y), b2))))))
    rows.append(("a2 G2n (leaf)", a2, Degree.var("n") * 2, "tangent", (Wedge(a2, a2), Integer(0))))
    return e, rows


def _graded_engine(which, e):
    if which == "tangent":
        return tangent_engine(registry=e["reg"])
    return _slot_engine(which, e)


def test_ke_r3_graded_rows_are_refused_when_declared():
    from jacopy.core.properties import Graded
    from jacopy.errors import ConflictingDeclarationError

    e, rows = _ke_r3_rows()
    reg = e["reg"]
    for lab, subject, deg, _, _ in rows:
        with pytest.raises(ConflictingDeclarationError, match="degree"):
            reg.declare(subject, Graded(deg))
        assert not reg.has(subject, Graded), lab
    assert len(rows) == 13


def test_a_graded_on_a_node_its_type_grades_is_accepted_when_it_agrees():
    """The redundant declaration of the type's own degree stays (harmless): a vector compound 1, ``X ∧ Y`` 2,
    a function-typed slot atom 0, a 1-form leaf 1, a leaf whose symbolic gap is an equation (``Graded(n)``
    on ``a2``); a node whose type reads no degree is a leaf only (``Interior(X)`` refused, a metric accepted)."""
    from jacopy.core.properties import Graded
    from jacopy.errors import ConflictingDeclarationError

    e = _graded_world()
    reg, X, Y = e["reg"], e["X"], e["Y"]
    for subject, deg in ((Sum(X, Y), 1), (Product(e["f2"], X), 1), (Neg(X), 1), (Wedge(X, Y), 2),
                         (_metric_value(X, Y), 0), (e["P"].bracket(e["f2"], e["g2"]), 0), (e["a2"], 1),
                         (e["b2"], Degree.var("n"))):
        reg.declare(subject, Graded(deg))
        assert reg.get(subject, Graded).degree == Graded(deg).degree
    # K-SAG F26-T T0.0 (the degree judge): an operator atom has its own degree, a tensor leaf degree 0
    with pytest.raises(ConflictingDeclarationError, match="its type gives it degree -1"):
        reg.declare(Interior(X), Graded(1))
    reg.declare(Flat(metric("g")), Graded(1))  # ♭ raises the degree by 1: agrees
    with pytest.raises(ConflictingDeclarationError, match="its type gives it degree 0"):
        reg.declare(metric("g"), Graded(1))
    reg.declare(metric("g"), Graded(0))
    (h0,) = forms("h0", degree=0)
    with pytest.raises(ConflictingDeclarationError, match="degree 0"):
        reg.declare(h0, Graded(1))  # a 0-form is a function (E-FIX-3: compared too)


def test_a_graded_on_a_library_class_is_compared_with_the_degree_its_instances_carry():
    from jacopy.central.objects.multivector import PVector
    from jacopy.core.expr import Atom
    from jacopy.core.properties import Graded
    from jacopy.errors import ConflictingDeclarationError

    for cls in (Form, PVector, Atom):  # instances of several own degrees
        for deg in (0, 1, Degree.var("n")):
            with pytest.raises(ConflictingDeclarationError, match="degrees of their own"):
                PropertyRegistry().declare_for_class(cls, Graded(deg))
    with pytest.raises(ConflictingDeclarationError, match="degree 1"):
        PropertyRegistry().declare_for_class(VectorField, Graded(0))
    PropertyRegistry().declare_for_class(VectorField, Graded(1))
    PropertyRegistry().declare_for_class(Integer, Graded(0))
    with pytest.raises(ConflictingDeclarationError, match="degree 0"):
        PropertyRegistry().declare_for_class(Integer, Graded(Degree.var("n") * 2 + 1))
    PropertyRegistry().declare_for_class(jacopy.Symbol, Graded(1))  # degree-free leaves
    # K-SAG F26-T T0.0 (Q-T00-1): a tensor class is of degree 0
    with pytest.raises(ConflictingDeclarationError, match="degree 0"):
        PropertyRegistry().declare_for_class(type(metric("g")), Graded(2))
    PropertyRegistry().declare_for_class(type(metric("g")), Graded(0))
    PropertyRegistry().declare_for_class(Form, NonCommuting())  # NC / AC on a leaf class: unchanged


def test_wrong_fix_a_graded_accepted_against_the_type_closes_the_ke_r3_rows(monkeypatch):
    monkeypatch.setattr(PropertyRegistry, "_graded_disagreement",
                        staticmethod(lambda prop, own, *, leaf: None))  # WRONG-FIX: every Graded passes
    import jacopy.central.objects.kind as K

    # since K-SAG F26-T T0.0 the reading refuses the same declaration (the degree judge): both layers off
    monkeypatch.setattr(K, "_graded_conflict", lambda expr, registry, typed: None)  # WRONG-FIX
    # (and the guard's joint-solvability check of symbolic degrees, F26-T T0.0 gate r1 KT K-2: 2n = 1)
    monkeypatch.setattr(K, "inconsistent_degree_equations", lambda registry, extra=(), affected=None: None)  # WRONG-FIX
    from jacopy.core.properties import Graded

    closed, labels = [], []
    for i in range(len(_ke_r3_rows()[1])):
        e, rows = _ke_r3_rows()  # one world per row: two rows declare the same subject differently
        lab, subject, deg, which, goal = rows[i]
        labels.append(lab)
        e["reg"].declare(subject, Graded(deg))
        assert e["reg"].has(subject, Graded), lab
        if _closed(_run("prove", *goal, eng=_graded_engine(which, e), reg=e["reg"])):
            closed.append(lab)
    assert closed == labels, closed


# --------------------------------------------------------------------- #
# E-FIX-2 (K1 r2 K-1): an absence read of a placeholder                   #
# --------------------------------------------------------------------- #


def _absence_goal():
    f, X, a, b = W["f"], W["X"], W["a"], W["b"]
    c, lc = MySum(a, b), Sum(a, b)
    return ((Pairing(c, Product(f, X)), Product(f, Pairing(c, X))),
            (Pairing(lc, Product(f, X)), Product(f, Pairing(lc, X))))


def _absences_of(res, names=("a", "b")):
    """The ``(property class, node)`` absences ("not declared") the verdict records of the named nodes."""
    from jacopy.proof.registry_facts import facts_of

    return {(f.prop_cls.__name__, f.expr._repr_inner()) for f in facts_of(res.requires)
            if f.value is None and f.expr._repr_inner() in names}


def test_an_absence_the_placeholder_answered_is_stated_of_its_source_graph():
    """``⟨c, f·X⟩ = f·⟨c, X⟩`` (``c = MySum(a, b)``): every absence the rule reads of the placeholder, the twin
    ``⟨a + b, f·X⟩`` states of ``a`` and ``b``, and the caller's certificate states of every node of ``c``'s
    identity graph alike (K-SAG F26-T fix round 5: the lock read ``GradedCommutative``, which is no longer read;
    the absences read here are ``NonCommuting``'s, measured: no rule reads a non-order absence of this
    placeholder any more)."""
    mine, twin = _absence_goal()
    r_mine, r_twin = _run("prove", *mine), _run("prove", *twin)
    assert _closed(r_mine) and _closed(r_twin)
    expected = _absences_of(r_twin)
    assert {name for _, name in expected} == {"a", "b"}, expected
    assert expected <= _absences_of(r_mine), (expected, _absences_of(r_mine))


def test_wrong_fix_an_absence_of_a_placeholder_stated_of_its_source_node_only(monkeypatch):
    from jacopy.proof.registry_facts import RegistryFact

    real = OA._translate_fact

    def source_only(expr, prop_cls, value, raw, abstraction, out):
        if type(expr) is OpaqueOperand and value is None:
            src = OA.restore(expr, abstraction)  # WRONG-FIX: the absence stated of the source node only
            if src is None:
                return False
            out.append(RegistryFact(src, prop_cls, None, raw=raw))
            return True
        return real(expr, prop_cls, value, raw, abstraction, out)

    monkeypatch.setattr(OA, "_translate_fact", source_only)
    mine, twin = _absence_goal()
    res = _run("prove", *mine)
    assert _closed(res) and not _absences_of(_run("prove", *twin)) <= _absences_of(res)




# --------------------------------------------------------------------- #
# E-FIX-2 (K1 r2 K-3): the placeholder walk is default-deny             #
# --------------------------------------------------------------------- #


def test_an_unreadable_node_counts_as_holding_a_placeholder_in_either_order(monkeypatch):
    import jacopy.core.fields as F
    from jacopy.core import opaque_operand as O

    p = _ph()  # the process has made a placeholder: the registry guard walks
    bad = Sum(W["f"], W["g"])
    real = F.identity_neighbours

    def unreadable(n):
        if n is bad:
            raise RuntimeError("an accessor that fails")
        return real(n)

    monkeypatch.setattr(F, "identity_neighbours", unreadable)
    for tree in (Sum(bad, p), Sum(p, bad), Product(W["g"], bad)):
        assert O.holds_placeholder(tree), tree
    reg = PropertyRegistry()
    with pytest.raises(JacoPyValueError):
        reg.declare(Product(W["f"], bad), Scalar())
    assert not list(reg._props)


# --------------------------------------------------------------------- #
# E-FIX-2 (K1 r2 F): the honest-identity refusal keeps the paths alike   #
# --------------------------------------------------------------------- #


class LiarSum(Sum):
    """A caller's sum whose ``==`` / ``hash`` are its own code (the library's, re-entered)."""

    def __eq__(self, other):
        return Sum.__eq__(self, other)

    def __hash__(self):
        return Sum.__hash__(self)


def _liar_rows():
    f, g, u, X, a = W["f"], W["g"], W["u"], W["X"], W["a"]
    return {name: (Pairing(Product(p, a), X), Product(p, Pairing(a, X)))
            for name, p in (("<pf a, X>", LiarSum(f, g)), ("<pu a, X>", LiarSum(u, g)))}


def _path_verdicts(goal):
    return tuple(_closed(_run(path, *goal)) for path in PATHS)


def test_r6_path_parity_a_node_of_the_callers_identity_is_inert_on_every_path():
    for name, goal in _liar_rows().items():
        assert _path_verdicts(goal) == (False,) * len(PATHS), name


def test_wrong_fix_the_honest_identity_refusal_removed_parts_the_paths(monkeypatch):
    from jacopy.core import trust

    monkeypatch.setattr(trust, "honest_identity", lambda x: True)  # WRONG-FIX
    for name, goal in _liar_rows().items():
        verdicts = _path_verdicts(goal)
        assert verdicts[PATHS.index("prove")] and not verdicts[PATHS.index("search")], (name, verdicts)
        assert not verdicts[PATHS.index("eas")], (name, verdicts)
