"""THE order judgment, correction round 5 (K-SAG F26-KO r5 S-1, S-2, M-1; K1 r5 M-a, M-b; KC r4 M-3).

* Item 1 (KO r5 S-1, S-2): every rule that pulls a factor out of a slot of an evaluation (a
  :class:`MultiEval`, a pairing, an interior product, a p-vector / sharp / metric evaluation) declares what the
  pulled factor passes, through ONE helper (:func:`~jacopy.central.calculus.scalars.pull_requirements` with
  ``passes=`` / :func:`~jacopy.central.calculus.scalars.slot_pass_requirements`): ``ι_{f·X} α_n = f·ι_X α_n``
  and ``π_n(f·α, β) = f·π_n(α, β)`` are refused on every engine; the passed head is recorded. A two-way AST
  ratchet keeps the family and the helper's callers one set. Every Leibniz rule that passes a factor asks
  :func:`~jacopy.central.calculus.scalars.order_passable` (a second two-way ratchet).
* Item 2 (KO r5 M-1, K1 r5 M-a, lead decision a): a head whose slots are declared symmetric / alternating is
  passed alone; the verdict never depends on a symbol's name.
* Item 3 (KC r4 M-3): an order declaration on a numeral contradicts its type: the registry refuses it loudly;
  the order judgment reads declarations before the type (defence in depth)."""
from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.calculus.interior_rules import InteriorVectorLinearityDefinition
from jacopy.central.calculus import MultiEvalArgLinearityDefinition
from jacopy.central.objects import forms, functions, tensors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Product, Rational, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Graded, NonCommuting, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import ConflictingDeclarationError
from jacopy.proof.judgment import admit
from jacopy.proof.registry_facts import facts_of, unmet
from jacopy.proof.result import prove

ROOT = pathlib.Path(jacopy.__file__).resolve().parent  # the package that runs (an installed wheel too)

REG = PropertyRegistry()
f, g, h, f2 = functions("f g h f2", registry=REG)
REG.declare(f2, NonCommuting())
X, Y, V = vector_fields("X Y V")
(Xn,) = vector_fields("Xn")
REG.declare(Xn, NonCommuting())
a, b = forms("a b", degree=1)
(an,) = forms("an", degree=1)
REG.declare(an, NonCommuting())
(w,) = forms("w", degree=2)
(wn,) = forms("wn", degree=2)
REG.declare(wn, NonCommuting())
(t,) = tensors("t", upper=0, lower=2)
METHODS = {"expand": None, "search": "search"}

ENG_I = tangent_engine(registry=REG)
ENG_I.register(InteriorVectorLinearityDefinition(REG))
ENG_M = tangent_engine(registry=REG)
ENG_M.register(MultiEvalArgLinearityDefinition(REG))


def ME(head, *args):  # noqa: N802 - the probe's spelling
    return MultiEval(head, *args, slot_kind="vector")


def MC(head, *args):  # noqa: N802
    return MultiEval(head, *args, slot_kind="covector")


def iota(v, form):
    return Act(Interior(v), form)


def _status(lhs, rhs, method=None, registry=REG, engine=ENG_I):
    kw = {} if method is None else {"method": method}
    return prove(lhs, rhs, registry=registry, engine=engine, **kw).status


def _engines():
    """The interior rule's engines: the tangent engine with the rule and a package engine carrying it."""
    from jacopy.packages.drinfeld.examples import _bn_engine

    eng = _bn_engine(REG)
    assert any(isinstance(r, InteriorVectorLinearityDefinition) for r in eng.definitions)
    return {"tangent+interior": ENG_I, "drinfeld": eng}


ENGINES = _engines()

# -------------------------------------------------------------------------------------- item 1: interior
INTERIOR_OPEN = [
    ("T1 i_{fX} an = f i_X an", iota(Product(f, X), an), Product(f, iota(X, an))),
    ("T2 i_{fX} an = f an(X)", iota(Product(f, X), an), Product(f, Pairing(an, X))),
    ("T5 i_{fX}(f2 a) = f f2 a(X)", iota(Product(f, X), Product(f2, a)), Product(f, f2, Pairing(a, X))),
    ("T7 i_{fX}(f2 a) = f i_X(f2 a)", iota(Product(f, X), Product(f2, a)), Product(f, iota(X, Product(f2, a)))),
    ("T8 i_{fX} wn = f i_X wn", iota(Product(f, X), wn), Product(f, iota(X, wn))),
    ("T9 i_{fX}(an^b) = f i_X(an^b)", iota(Product(f, X), Wedge(an, b)),
     Product(f, iota(X, Wedge(an, b)))),
    ("T15 i_{fX+Y} an = f i_X an + i_Y an", iota(Sum(Product(f, X), Y), an),
     Sum(Product(f, iota(X, an)), iota(Y, an))),
    ("T18 i_{fgX} an = f g i_X an", iota(Product(f, g, X), an), Product(f, g, iota(X, an))),
]
INTERIOR_CLOSED = [
    ("i_{fX} a = f i_X a", iota(Product(f, X), a), Product(f, iota(X, a))),
    ("i_{fX} w = f i_X w", iota(Product(f, X), w), Product(f, iota(X, w))),
    ("i_{fX+Y} a = f i_X a + i_Y a", iota(Sum(Product(f, X), Y), a), Sum(Product(f, iota(X, a)), iota(Y, a))),
    ("i_{fXn} a = f i_{Xn} a", iota(Product(f, Xn), a), Product(f, iota(Xn, a))),
    ("i_{fX}(f2 a) = f2 f a(X) [f2 leads]", iota(Product(f, X), Product(f2, a)), Product(f2, f, Pairing(a, X))),
]


@pytest.mark.parametrize("engine", sorted(ENGINES))
@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", INTERIOR_OPEN, ids=[r[0] for r in INTERIOR_OPEN])
def test_the_interior_rule_passes_the_form(label, lhs, rhs, method, engine):
    assert _status(lhs, rhs, METHODS[method], engine=ENGINES[engine]) == "RESIDUAL", label


@pytest.mark.parametrize("engine", sorted(ENGINES))
@pytest.mark.parametrize("label,lhs,rhs", INTERIOR_CLOSED, ids=[r[0] for r in INTERIOR_CLOSED])
def test_the_interior_rule_twins_close(label, lhs, rhs, engine):
    assert _status(lhs, rhs, "search", engine=ENGINES[engine]) == "CLOSED", label


def test_the_interior_and_the_pairing_spelling_have_one_verdict_on_a_package_engine():
    eng = ENGINES["drinfeld"]
    for form, expected in ((an, "RESIDUAL"), (a, "CLOSED")):
        by_interior = _status(iota(Product(f, X), form), Product(f, Pairing(form, X)), "search", engine=eng)
        by_pairing = _status(Pairing(form, Product(f, X)), Product(f, Pairing(form, X)), "search", engine=eng)
        assert by_interior == by_pairing == expected, form


def test_the_interior_rule_records_the_passed_form(monkeypatch):
    rule = InteriorVectorLinearityDefinition(REG)
    assert type(rule).REQUIRES_DECLARED
    assert not rule._matches_shape(iota(Product(f, X), an))  # noqa: SLF001 - the pull judges its pass (fix round 2)
    from jacopy.central.calculus import scalars as S

    with monkeypatch.context() as m:  # the declaration refuses the same pass
        m.setattr(S, "slot_pass_admits", lambda passed, pulled, registry: True)
        assert not admit(rule.requirements(iota(Product(f, X), an)), REG)
    assert admit(rule.requirements(iota(Product(f, X), w)), REG)
    assert tuple(rule.requirements(iota(Sum(X, Y), an))) == ()
    res = prove(iota(Product(f, X), w), Product(f, iota(X, w)), registry=REG, engine=ENG_I)
    assert res.status == "CLOSED"
    later = PropertyRegistry()
    later.declare(w, NonCommuting())
    assert any(fa.expr == w for fa in unmet(facts_of(res.requires), later))


# -------------------------------------------------------------------------------------- item 1: p-vector
def _poisson():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    reg = PropertyRegistry()
    ff, gg = functions("ff gg", registry=reg)
    p, pn = poisson_structure("Pi"), poisson_structure("Pin")
    reg.declare(pn.pi, NonCommuting())
    (bn,) = forms("bn", degree=1)
    reg.declare(bn, NonCommuting())
    return reg, ff, gg, p.pi, pn.pi, bn, poisson_engine(registry=reg, structures=(p, pn))


P_REG, PF, PG, PI, PIN, BN, P_ENG = _poisson()
PVECTOR_OPEN = [
    ("P3 Pin(f a, b) = f Pin(a,b)", MC(PIN, Product(PF, a), b), Product(PF, MC(PIN, a, b))),
    ("P4 Pin(a, f b) = f Pin(a,b)", MC(PIN, a, Product(PF, b)), Product(PF, MC(PIN, a, b))),
    ("P10 f Pin(a,b) = Pin(a, f b) [collect]", Product(PF, MC(PIN, a, b)), MC(PIN, a, Product(PF, b))),
]
PVECTOR_CLOSED = [
    ("P1 Pi(a, f b) = f Pi(a,b)", MC(PI, a, Product(PF, b)), Product(PF, MC(PI, a, b))),
    ("Pi(f a, b) = f Pi(a,b)", MC(PI, Product(PF, a), b), Product(PF, MC(PI, a, b))),
    # r5 M-1 (lead decision a): the p-vector is alternating, its head is passed alone
    ("P2 Pi(bn, f b) = f Pi(bn,b)", MC(PI, BN, Product(PF, b)), Product(PF, MC(PI, BN, b))),
]


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", PVECTOR_OPEN, ids=[r[0] for r in PVECTOR_OPEN])
def test_the_pvector_rule_passes_the_head(label, lhs, rhs, method):
    assert _status(lhs, rhs, METHODS[method], registry=P_REG, engine=P_ENG) == "RESIDUAL", label


@pytest.mark.parametrize("label,lhs,rhs", PVECTOR_CLOSED, ids=[r[0] for r in PVECTOR_CLOSED])
def test_the_pvector_rule_twins_close(label, lhs, rhs):
    assert _status(lhs, rhs, "search", registry=P_REG, engine=P_ENG) == "CLOSED", label


def test_the_pvector_rule_records_the_passed_head():
    res = prove(MC(PI, Product(PF, a), b), Product(PF, MC(PI, a, b)), registry=P_REG, engine=P_ENG)
    assert res.status == "CLOSED"
    later = PropertyRegistry()
    later.declare(PI, NonCommuting())
    assert any(fa.expr == PI for fa in unmet(facts_of(res.requires), later))


# -------------------------------------------------------------------------------------- item 1: each rule
def _pass_cases():
    """(rule, site whose passed operand is plain, site whose passed operand is NonCommuting) per rule of the
    slot-pull family: a plain ``f`` is pulled in both."""
    from jacopy.central.calculus.bracket_calculus import PairingVectorScalarDefinition
    from jacopy.central.objects import p_vectors
    from jacopy.central.objects.multivector_interior import (
        MultivectorInterior, MultivectorInteriorLinearityDefinition)
    from jacopy.packages.generalized.r_twisted import TildeInteriorFormLinearityDefinition
    from jacopy.packages.poisson.core import PoissonStructure, PVectorEvalLinearityDefinition
    from jacopy.packages.poisson.koszul_forms import SharpVFLinearityDefinition
    from jacopy.packages.poisson.nambu import NambuPoissonStructure, NambuSharpLinearityDefinition
    from jacopy.packages.poisson.showcase import SharpPairingLinearityDefinition
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.generalized.r_twisted import TildeInterior

    reg = REG
    P2, P2n = p_vectors("P2d5 P2nd5", degree=2)
    reg.declare(P2n, NonCommuting())
    pois, poisn = PoissonStructure(PVector("pid5", degree=2)), PoissonStructure(PVector("pind5", degree=2))
    reg.declare(poisn.pi, NonCommuting())
    nam, namn = NambuPoissonStructure(PVector("thd5", degree=2)), NambuPoissonStructure(PVector("thnd5", degree=2))
    reg.declare(namn.pi, NonCommuting())
    fX = Product(f, X)
    return [
        ("MultiEvalArg", MultiEvalArgLinearityDefinition(reg), ME(t, X, Product(f, Y)), ME(t, Xn, Product(f, Y))),
        ("PairingVectorScalar", PairingVectorScalarDefinition(reg), Pairing(a, fX), Pairing(an, fX)),
        ("InteriorVector", InteriorVectorLinearityDefinition(reg), iota(fX, a), iota(fX, an)),
        ("PVectorEval", PVectorEvalLinearityDefinition(reg), MC(pois.pi, Product(f, a), b),
         MC(poisn.pi, Product(f, a), b)),
        # a sharp rule is bound to ONE structure: the NonCommuting bivector's own rule judges its site
        ("SharpVF", (SharpVFLinearityDefinition(pois, reg), SharpVFLinearityDefinition(poisn, reg)),
         pois.sharp_vf(Product(f, a)), poisn.sharp_vf(Product(f, a))),
        ("NambuSharp", (NambuSharpLinearityDefinition(nam, reg), NambuSharpLinearityDefinition(namn, reg)),
         nam.sharp_vf(Product(f, a)), namn.sharp_vf(Product(f, a))),
        ("SharpPairing", SharpPairingLinearityDefinition(pois, reg), Pairing(b, Product(f, pois.sharp_vf(a))),
         Pairing(an, Product(f, pois.sharp_vf(a)))),
        ("MultivectorInterior", MultivectorInteriorLinearityDefinition(reg),
         Act(MultivectorInterior(Product(f, P2), multivector_degree=2), w),
         Act(MultivectorInterior(Product(f, P2), multivector_degree=2), wn)),
        ("TildeInteriorForm", TildeInteriorFormLinearityDefinition(reg), Act(TildeInterior(Product(f, a)), P2),
         Act(TildeInterior(Product(f, a)), P2n)),
    ]


PASS_CASES = _pass_cases()


@pytest.mark.parametrize("label,rule,plain,passed_nc", PASS_CASES, ids=[c[0] for c in PASS_CASES])
def test_each_slot_rule_refuses_to_pass_a_noncommuting_operand(label, rule, plain, passed_nc, monkeypatch):
    rule_plain, rule_nc = rule if isinstance(rule, tuple) else (rule, rule)
    assert type(rule_plain).REQUIRES_DECLARED, label
    assert rule_plain._matches_shape(plain), (label, plain)  # noqa: SLF001 - the shape the rule fires on
    assert admit(rule_plain.requirements(plain), REG), label
    # MERGE-F26-OC fix round 2 (item 1): the pull itself judges what its factor passes (``passes=``,
    # THE order judgment): the rule does not fire past the NonCommuting operand ...
    assert not rule_nc._matches_shape(passed_nc), (label, passed_nc)  # noqa: SLF001
    # ... and the declaration of the same pull refuses it too (the pull's own pass judgment switched off)
    from jacopy.central.calculus import scalars as S

    monkeypatch.setattr(S, "slot_pass_admits", lambda passed, pulled, registry: True)
    assert rule_nc._matches_shape(passed_nc), (label, passed_nc)  # noqa: SLF001
    assert not admit(rule_nc.requirements(passed_nc), REG), label


def test_the_metric_slot_pull_declares_its_factor():
    from jacopy.packages.metric_affine.metric import MetricValue, MetricValueBilinearityDefinition

    rule = MetricValueBilinearityDefinition(REG)
    assert type(rule).REQUIRES_DECLARED
    reqs = rule.requirements(MetricValue("g", Product(f, X), Y))
    assert any(getattr(r, "factor", None) == f for r in reqs) and admit(reqs, REG)
    assert tuple(rule.requirements(MetricValue("g", Sum(X, V), Y))) == ()


# -------------------------------------------------------------------------------------- item 2
@pytest.mark.parametrize("method", sorted(METHODS))
def test_the_verdict_does_not_depend_on_a_name(method):
    """KO r5 R1 / R2: renaming the pulled functions never changes the verdict."""
    r1 = _status(ME(w, Product(g, Xn), Product(f, Y)), Product(g, f, ME(w, Xn, Y)), METHODS[method], engine=ENG_M)
    r2 = _status(ME(w, Product(f, Xn), Product(g, Y)), Product(f, g, ME(w, Xn, Y)), METHODS[method], engine=ENG_M)
    r9 = _status(ME(w, Product(h, Xn), Product(f, Y)), Product(h, f, ME(w, Xn, Y)), METHODS[method], engine=ENG_M)
    assert r1 == r2 == r9 == "CLOSED"
    t1 = _status(ME(t, Product(g, Xn), Product(f, Y)), Product(g, f, ME(t, Xn, Y)), METHODS[method], engine=ENG_M)
    t2 = _status(ME(t, Product(f, Xn), Product(g, Y)), Product(f, g, ME(t, Xn, Y)), METHODS[method], engine=ENG_M)
    assert t1 == t2 == "RESIDUAL"


@pytest.mark.parametrize("method", sorted(METHODS))
def test_an_alternating_head_is_passed_alone(method):
    m = METHODS[method]
    assert _status(ME(w, Xn, Product(f, Y)), Product(f, ME(w, Xn, Y)), m, engine=ENG_M) == "CLOSED"
    assert _status(ME(w, Xn, Product(f, Xn)), Integer(0), m, engine=ENG_M) == "CLOSED"  # D6
    assert _status(ME(t, Xn, Product(f, Y)), Product(f, ME(t, Xn, Y)), m, engine=ENG_M) == "RESIDUAL"
    # the head itself is still passed: an NC head, an NC pulled factor stay refused
    assert _status(ME(wn, X, Product(f, Y)), Product(f, ME(wn, X, Y)), m, engine=ENG_M) == "RESIDUAL"
    assert _status(ME(w, Xn, Product(f2, Y)), Product(f2, ME(w, Xn, Y)), m, engine=ENG_M) == "RESIDUAL"


def test_a_declared_antisymmetric_head_is_passed_alone_and_recorded():
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Antisymmetric
    from jacopy.central.calculus.scalars import written_before_slot

    reg = PropertyRegistry()
    B, C = Symbol("B"), Symbol("C")
    reg.declare(B, Antisymmetric())
    assert written_before_slot(ME(B, Xn, Y), 1, reg) == (B,)
    assert written_before_slot(ME(C, Xn, Y), 1, reg) == (C, Xn)
    assert written_before_slot(ME(t, Xn, Y), 1, reg) == (t, Xn)
    assert written_before_slot(ME(w, Xn, Y), 0, reg) == (w,)


# -------------------------------------------------------------------------------------- item 3
@pytest.mark.parametrize("prop", [NonCommuting(), Graded(1), Graded(-2)], ids=repr)
@pytest.mark.parametrize("numeral", [Integer(2), Integer(0), Rational(1, 2), Integer(-3)], ids=repr)
def test_an_order_declaration_on_a_numeral_is_refused(numeral, prop):
    class MyInt(Integer):
        pass

    reg = PropertyRegistry()
    with pytest.raises(ConflictingDeclarationError, match="contradicts the numeral's type"):
        reg.declare(numeral, prop)
    with pytest.raises(ConflictingDeclarationError):
        reg.declare(MyInt(7), prop)
    with pytest.raises(ConflictingDeclarationError):
        reg.declare(Product(Integer(2), Integer(3)), prop)  # a closed numeral THE numeral reading reads
    assert not reg.has(numeral, type(prop))


def test_a_declaration_the_numeral_type_allows_is_accepted():
    reg = PropertyRegistry()
    reg.declare(Integer(2), Graded(0))
    reg.declare(Integer(3), Scalar())
    assert reg.has(Integer(2), Graded) and reg.has(Integer(3), Scalar)
    (u,) = functions("u", registry=reg)
    reg.declare(u, NonCommuting())  # a function, not a numeral: unchanged
    assert reg.has(u, NonCommuting)


def test_the_order_judgment_reads_a_numeral_declaration_before_its_type():
    """Defence in depth: a registry that holds such a declaration (written past ``declare``) never gets the
    free swap of a constant."""
    from jacopy.central.calculus.scalars import order_constant, order_judgment, order_movable

    reg = PropertyRegistry()
    (u,) = functions("u", registry=reg)
    reg.declare(u, NonCommuting())
    k = Integer(5)
    reg._props[k][NonCommuting] = NonCommuting()  # noqa: SLF001 - bypass the declare-time guard on purpose
    reg._version += 1  # noqa: SLF001
    assert not order_constant(k, reg)
    assert not order_judgment(k, u, reg)[0].admits
    assert not order_movable(k, reg).admits
    assert order_constant(Integer(2), reg) and order_judgment(Integer(2), u, reg)[0].admits


# -------------------------------------------------------------------------------------- the ratchets
def _module_name(path):
    mod = path.relative_to(ROOT.parent).with_suffix('').as_posix().replace('/', '.')
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


def _module_index(tree):
    """``({top-level function -> the names it calls}, {local name -> (module, name)})`` of one module: its
    helpers and its ``from jacopy… import`` bindings (at any depth: function-local imports included)."""
    funcs = {n.name: _calls(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    imports = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").startswith("jacopy"):
            for alias in n.names:
                imports[alias.asname or alias.name] = (n.module, alias.name)
    return funcs, imports


def _closure(mod, calls, index):
    """``calls`` with every name a called HELPER calls, transitively and across modules (K-SAG F26-O K1 r6
    K-2, MERGE-F26-OC): a name resolves to a top-level function of its module or, through the module's
    ``from jacopy… import``, to the function of the module that defines it (re-exports followed). A pull or
    an order question asked several helpers down is the class's own."""
    out, todo, seen = set(calls), [(mod, c) for c in calls], set()
    while todo:
        m, name = todo.pop()
        if (m, name) in seen:
            continue
        seen.add((m, name))
        funcs, imports = index.get(m, ({}, {}))
        if name in funcs:
            body = funcs[name]
            out |= body
            todo.extend((m, c) for c in body)
        elif name in imports:
            todo.append(imports[name])
    return out


def _library_index():
    index, trees = {}, {}
    for path in sorted(ROOT.rglob("*.py")):
        mod = _module_name(path)
        trees[mod] = ast.parse(path.read_text(encoding="utf-8"))
        index[mod] = _module_index(trees[mod])
    return index, trees


def _definition_classes(tree, mod, index):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(_name(bs) == "Definition" for bs in node.bases):
            yield f"{mod}.{node.name}", node, _closure(mod, _calls(node), index)


def _classes():
    index, trees = _library_index()
    for mod, tree in trees.items():
        yield from _definition_classes(tree, mod, index)


def _name(n):
    return n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else None


def _calls(node):
    return {_name(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)} - {None}


PULLS = {"scalar_split", "is_pullable_scalar", "slot_split"}


def _def_index(tree):
    """``({top-level function -> its FunctionDef}, {local name -> (module, name)})`` of one module (the
    :func:`_module_index` reading with the function bodies kept, for the passes reading below)."""
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    return funcs, _module_index(tree)[1]


def _library_def_index():
    return {_module_name(p): _def_index(ast.parse(p.read_text(encoding="utf-8"))) for p in sorted(ROOT.rglob("*.py"))}


def _empty_tuple(n):
    return isinstance(n, (ast.Tuple, ast.List)) and not n.elts


def _passes_arg(call, fn=None):
    """The ``passes`` argument of ``call`` (a keyword, or the positional argument of ``fn``'s parameter
    ``passes``), else ``None``."""
    for k in call.keywords:
        if k.arg == "passes":
            return k.value
    if fn is not None:
        names = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        if "passes" in names and names.index("passes") < len(call.args):
            return call.args[names.index("passes")]
    return None


def _resolve(mod, name, defs):
    """The ``(module, FunctionDef)`` a bare name of ``mod`` calls (a top-level helper of the module or one
    it imports from ``jacopy…``, re-exports followed), else ``None``."""
    seen = set()
    while (mod, name) not in seen:
        seen.add((mod, name))
        funcs, imports = defs.get(mod, ({}, {}))
        if name in funcs:
            return mod, funcs[name]
        if name not in imports:
            return None
        mod, name = imports[name]
    return None


def slot_pulls(mod, node, defs, *, empty=False, _seen=None):
    """The pull calls (``scalar_split`` / ``is_pullable_scalar`` / ``slot_split``) reachable from ``node``
    (a rule class or a helper of ``mod``; helpers followed transitively and across modules) whose pulled
    factor passes something OUTSIDE its product: every call that does not state ``passes=()``
    (MERGE-F26-OC fix round 2, item 1, lead decision "passes= is required in the API": the caller states
    what the factor passes outside its product). A helper's ``passes`` parameter handed on as is carries
    the caller's statement (``empty``: the caller stated ``()``). Line numbers of the calls."""
    seen = set() if _seen is None else _seen
    out = []
    for c in ast.walk(node):
        if not isinstance(c, ast.Call):
            continue
        name = _name(c.func)
        arg = _passes_arg(c)
        stated_empty = arg is not None and (_empty_tuple(arg) or (empty and isinstance(arg, ast.Name)
                                                                  and arg.id == "passes"))
        if name in PULLS:
            if not stated_empty:
                out.append(f"{mod}:{c.lineno}")
            continue
        if not isinstance(c.func, ast.Name):
            continue  # a method: its body is the class's own (walked with the class)
        target = _resolve(mod, name, defs)
        if target is None:
            continue
        m2, fn = target
        arg = _passes_arg(c, fn)
        child_empty = arg is not None and (_empty_tuple(arg) or (empty and isinstance(arg, ast.Name)
                                                                 and arg.id == "passes"))
        key = (m2, fn.name, child_empty)
        if key in seen:
            continue
        seen.add(key)
        out.extend(slot_pulls(m2, fn, defs, empty=child_empty, _seen=seen))
    return out


#: the evaluation families whose slots a pull leaves (KO r5 item 1, lead decision: MultiEval / Interior /
#: PVector / Pairing, and the sharp / metric evaluations of the same shape)
SLOT_NODES = {"MultiEval", "Pairing", "Interior", "MultivectorInterior", "TildeInterior", "PVector", "SharpVF",
              "NambuSharpVF", "MetricValue"}


def _site_names(cls):
    """The node types a rule fires on: its ``anchor`` and the ``isinstance`` tests of its matching methods."""
    names = set()
    for b in cls.body:
        if isinstance(b, ast.Assign) and any(isinstance(tg, ast.Name) and tg.id == "anchor" for tg in b.targets):
            names |= {_name(n) for n in ast.walk(b.value)}
        if isinstance(b, ast.FunctionDef) and b.name in ("matches", "_matches_shape"):
            for c in ast.walk(b):
                if isinstance(c, ast.Call) and _name(c.func) == "isinstance" and len(c.args) == 2:
                    names |= {_name(n) for n in ast.walk(c.args[1])}
    return names - {None}


def _declared_passes(cls):
    """What the class's ``requirements`` declare its pulled factor passes: ``"empty"`` for a stated
    ``passes=()`` (a leading slot: nothing is passed), ``"value"`` for anything else (MERGE-F26-OC fix
    round 2: the declaration is read against the value the pull states)."""
    kinds = set()
    for b in cls.body:
        if isinstance(b, ast.FunctionDef) and b.name == "requirements":
            for c in ast.walk(b):
                if not isinstance(c, ast.Call):
                    continue
                if _name(c.func) == "slot_pass_requirements":
                    kinds.add("value")
                elif _name(c.func) in ("pull_requirements", "slot_pull_requirements"):
                    arg = _passes_arg(c)
                    if arg is not None:
                        kinds.add("empty" if _empty_tuple(arg) else "value")
    return kinds


def _declares_passes(cls):
    return bool(_declared_passes(cls))


def test_every_slot_pull_declares_what_it_passes_two_way():
    """Two-way, no allow list: a rule that pulls a factor out of a slot of an evaluation declares what the
    factor passes through THE helper; a rule that calls the helper so is such a rule. Not in the family:
    ``proof.expansion.ActOverSumOpDefinition`` (it distributes an operator over a SUM of operators and pulls
    no factor out of an evaluation slot), the ``∇`` direction slot (``ConnectionDirectionLinearity``: the
    slot leads, KO r5 K-6) and the Leibniz rules (the next ratchet).

    Round 6 (lead decision a): the family is derived from the pull calls, not from a list of node types:
    every declared rule (outside the pilot's shrink-only ``UNDECLARED_RULES``) that pulls and is not a
    Leibniz rule declares what the factor passes; the node list stays only as a floor (a pull on one of
    those nodes is never undeclared). The partial evaluation is in the family.

    Merge MERGE-F26-OC (K1 r6 K-2): the family reads the helpers transitively and across modules; the
    floor keeps its round 5 reading (the class's own pull calls and one level of a module helper): a rule
    whose slot node only reaches a pull through a typing or normal-form helper (``multivector_degree``,
    ``normalize_alternating``, a split asked to classify a summand) is no slot pull of that node."""
    from tests.test_contract_rule_requirements import UNDECLARED_RULES

    index, _ = _library_index()
    defs = _library_def_index()
    floor, family, callers, leading = set(), set(), set(), set()
    for qual, cls, calls in _classes():
        mod = qual.rsplit(".", 1)[0]
        direct = _calls(cls)
        for name in list(direct):  # one level of a module helper (round 5)
            direct |= index[mod][0].get(name, set())
        if direct & PULLS and _site_names(cls) & SLOT_NODES:
            floor.add(qual)
        # MERGE-F26-OC fix round 2, item 1: no escape for UNDECLARED_RULES; the family is every rule with a
        # pull whose factor passes something outside its product (slot_pulls: the call does not state
        # ``passes=()``), a Leibniz rule (order_passable) aside
        if slot_pulls(mod, cls, defs) and "order_passable" not in calls:
            family.add(qual)
        if "value" in _declared_passes(cls):
            callers.add(qual)
        elif _declares_passes(cls):
            leading.add(qual)  # a stated ``passes=()``: the slot leads, nothing is passed
    assert family == callers, (sorted(family - callers), sorted(callers - family))
    assert floor <= callers | leading, sorted(floor - callers - leading)
    assert not floor & UNDECLARED_RULES, sorted(floor & UNDECLARED_RULES)
    assert "jacopy.central.calculus.interior_rules.InteriorVectorLinearityDefinition" in family
    assert "jacopy.packages.poisson.core.PVectorEvalLinearityDefinition" in family
    assert "jacopy.central.calculus.partial_eval_rules.PartialEvalLinearityDefinition" in family


def _leibniz(cls):
    if "Leibniz" in cls.name:
        return True
    for n in ast.walk(cls):  # the rule's ``name`` (a class attribute or ``self.name``)
        if isinstance(n, ast.Assign) and any(_name(tg) == "name" for tg in n.targets):
            if any(isinstance(c, ast.Constant) and isinstance(c.value, str) and "Leibniz" in c.value
                   for c in ast.walk(n.value)):
                return True
    return False


def _minus_one(n):
    if isinstance(n, ast.Constant) and n.value == -1:
        return True
    return (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant)
            and n.operand.value == 1)


def parity_sites(node):
    """The places in ``node``'s body that derive a sign or a zero from a degree PARITY: a ``.parity()``
    call, ``(-1) ** …``, or ``… % 2`` / ``… & 1`` over a degree name or a product (``(|a|·|b|) & 1``;
    MERGE-F26-OC fix round 1, item 9)."""
    out = []
    for x in ast.walk(node):
        if isinstance(x, ast.Call) and _name(x.func) == "parity":
            out.append(x.lineno)
        elif isinstance(x, ast.BinOp) and isinstance(x.op, ast.Pow) and _minus_one(x.left):
            out.append(x.lineno)
        elif (isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Mod, ast.BitAnd))
              and isinstance(x.right, ast.Constant) and x.right.value in (1, 2)
              and any((_name(y) or "").lower().find("deg") >= 0 or (isinstance(y, ast.BinOp)
                      and isinstance(y.op, ast.Mult)) for y in ast.walk(x.left))):
            out.append(x.lineno)
    return out


LEIBNIZ = {
    "jacopy.central.algebroid.declarations.RightLeibnizDeclaration",
    "jacopy.central.algebroid.declarations.LeftLeibnizDeclaration",
    "jacopy.central.algebroid.rules.CoboundaryLinearityDefinition",
    "jacopy.packages.generalized.courant_axioms.DLeibnizDefinition",
    "jacopy.central.tangent.lie_bracket.LieBracketLeibnizDefinition",
    "jacopy.packages.metric_affine.rules.ConnectionArgumentLeibnizDefinition",
    # the wedge-Leibniz recursion asks in its module helper ``_sn_expand`` (one level of a module helper is
    # read as the class's own: the recursion is the right place of the question)
    "jacopy.central.tangent.schouten.SNExpansionDefinition",
    # the cited Leibniz theorems of the Bourbaki algebroid: their split is a helper of ANOTHER module
    # (bourbaki_precalculus._split_scalar); seen by the transitive ratchet (MERGE-F26-OC, K1 r6 K-2)
    "jacopy.packages.generalized.bourbaki_severa.RightLeibnizTheoremRule",
    "jacopy.packages.generalized.bourbaki_severa.LeftLeibnizTheoremRule",
    # the slot-reachable product rule: it delegates to product_rule._expand_act, which asks order_passable
    # in its Leibniz branches (seen transitively at MERGE-F26-OC)
    "jacopy.central.calculus.bracket_calculus.ActExpansionDefinition",
    # a Leibniz split that pulls nothing but SIGNS the factors it passes by their degree parity: the family
    # read only pulling rules and missed it (MERGE-F26-OC fix round 1, item 9)
    "jacopy.central.tangent.cartan_rules.DWedgeLeibnizDefinition",
}


def test_every_leibniz_rule_that_passes_a_factor_asks_the_order_judgment_two_way():
    """Two-way, no allow list: a Leibniz rule that pulls a factor (which then passes the operator), or that
    signs the factors it passes by their degree parity, asks
    :func:`~jacopy.central.calculus.scalars.order_passable`; a rule class that asks it is such a rule."""
    family, askers = set(), set()
    for qual, cls, calls in _classes():
        if (calls & PULLS or parity_sites(cls)) and _leibniz(cls):
            family.add(qual)
        if "order_passable" in calls:
            askers.add(qual)
    assert family == askers, (sorted(family - askers), sorted(askers - family))
    assert family == LEIBNIZ, sorted(family ^ LEIBNIZ)


# -------------------------------------------------------------------------------------- Leibniz behaviour
def test_a_leibniz_rule_never_passes_a_conflicting_factor():
    from jacopy.central.tangent.lie_bracket import LieBracketLeibnizDefinition

    rule = LieBracketLeibnizDefinition(REG)
    assert rule._scalar_split(Product(f, Y)) is not None  # noqa: SLF001
    assert rule._scalar_split(Product(f2, Y)) is None  # noqa: SLF001


def test_the_schouten_wedge_leibniz_never_passes_a_conflicting_factor():
    from jacopy.central.tangent.schouten import _sn_expand

    # plain f: the Leibniz expansion [X, f·Y] = X(f)·Y + f·[X, Y]; f2 (a function also declared NonCommuting:
    # conflicting) is never pulled out and passed: no Leibniz sum (the bracket stays a bracket of the unsplit
    # operand). (Its former subject, a function also declared AntiCommuting, is refused since the per-object
    # AntiCommuting was removed, K-SAG F26-T AC step.)
    assert isinstance(_sn_expand(X, Product(f, Y), REG), Sum)
    assert not isinstance(_sn_expand(X, Product(f2, Y), REG), Sum)
    assert not isinstance(_sn_expand(Product(f2, Y), X, REG), Sum)


def test_the_frame_pairing_rule_passes_the_coframe(monkeypatch):
    from jacopy.central.calculus import scalars as S
    from jacopy.packages.metric_affine.frame_components import _scalar_core_split, FramePairingScalarDefinition

    rule = FramePairingScalarDefinition(REG)
    assert type(rule).REQUIRES_DECLARED
    # the pull judges its pass (fix round 2): no factor leaves the slot past the NonCommuting form ...
    assert _scalar_core_split(Product(f, X), REG, passes=(an,))[1] == []
    with monkeypatch.context() as m:  # ... and the declaration of the same pull refuses it
        m.setattr(S, "slot_pass_admits", lambda passed, pulled, registry: True)
        reqs = rule.requirements(Pairing(an, Product(f, X)))
        assert reqs and not admit(reqs, REG)  # the passed form is NonCommuting
    assert admit(rule.requirements(Pairing(a, Product(f, X))), REG)


def test_the_d_leibniz_splits_refuse_a_trailing_factor_that_may_not_move():
    from jacopy.central.algebroid.rules import CoboundaryLinearityDefinition
    from jacopy.packages.generalized.courant_axioms import DLeibnizDefinition

    split_c = CoboundaryLinearityDefinition._scalar_leibniz_split  # noqa: SLF001
    split_d = DLeibnizDefinition._split  # noqa: SLF001

    class _R:
        _registry = REG

    for split in (split_c, split_d):
        assert split(_R(), Product(f, g)) == (f, g)
        assert split(_R(), Product(f, f2)) is None  # f2 moved in front of f
