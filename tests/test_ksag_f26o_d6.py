"""THE order judgment, correction round 6 (K-SAG F26-O round 5 lead decisions).

* Item 1: :meth:`~jacopy.core.registry.PropertyRegistry.declare_for_class` refuses an order declaration on a
  numeral class exactly as :meth:`~jacopy.core.registry.PropertyRegistry.declare` refuses it on a numeral:
  one guard, both paths.
* Item 2: the slot-pull ratchet's scope is derived from the code (every ``Definition`` that pulls a factor
  through ``scalar_split`` / ``is_pullable_scalar``, directly or by a module helper), not from a list of node
  types; the partial-evaluation rule declares what its pulled factor passes."""
from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.central.calculus.partial_eval_rules import PartialEvalLinearityDefinition
from jacopy.central.calculus.scalars import order_constant, order_judgment, written_before_fixed_slot
from jacopy.central.objects import Tensor, forms, functions, partial_eval, vector_fields
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Atom, Integer, Product, Rational, Sum, Symbol
from jacopy.core.properties import Graded, NonCommuting, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import ConflictingDeclarationError
from jacopy.proof.judgment import admit
from jacopy.proof.result import prove
from tests.test_contract_rule_requirements import UNDECLARED_RULES
from tests.test_ksag_f26o_d5 import (  # noqa: F401 - _calls, _name kept for the ratchet helpers below
    PULLS, _calls, _classes, _declared_passes, _declares_passes, _def_index, _definition_classes, _library_def_index,
    _module_index, _name, slot_pulls)
ROOT = pathlib.Path(jacopy.__file__).resolve().parent  # the package that runs (an installed wheel too)


# -------------------------------------------------------------------------------------- item 1
class _MyInt(Integer):
    pass


class _MyRational(Rational):
    pass


#: (AntiCommuting left the list: the per-object declaration is refused on every subject, K-SAG F26-T AC step)
ORDER_PROPS = [NonCommuting(), Graded(1), Graded(-2)]


@pytest.mark.parametrize("prop", ORDER_PROPS, ids=repr)
@pytest.mark.parametrize("cls", [Integer, Rational, _MyInt, _MyRational], ids=lambda c: c.__name__)
def test_an_order_declaration_on_a_numeral_class_is_refused(cls, prop):
    reg = PropertyRegistry()
    with pytest.raises(ConflictingDeclarationError, match="contradicts the numeral's type"):
        reg.declare_for_class(cls, prop)
    assert not reg.has(Integer(2), type(prop)) and not reg.has(_MyInt(7), type(prop))
    assert order_constant(Integer(2), reg) and order_constant(_MyInt(7), reg)


def test_a_class_declaration_the_numeral_type_allows_is_accepted():
    reg = PropertyRegistry()
    reg.declare_for_class(Integer, Graded(0))
    reg.declare_for_class(_MyInt, Scalar())
    assert reg.has(Integer(2), Graded) and reg.has(_MyInt(3), Scalar)
    reg.declare_for_class(Symbol, NonCommuting())  # not a numeral class: unchanged
    assert reg.has(Symbol("s"), NonCommuting)


def test_a_class_above_the_numerals_is_read_before_the_type():
    """``Atom`` is not a numeral class (its declaration answers for every atom): accepted, and the order
    judgment reads it on a numeral before the numeral's type: no free swap, never a sign."""
    reg = PropertyRegistry()
    (u,) = functions("u", registry=reg)
    reg.declare_for_class(Atom, NonCommuting())
    assert reg.has(Integer(2), NonCommuting)
    assert not order_constant(Integer(2), reg)
    assert not order_judgment(Integer(2), u, reg)[0].admits


class _MySum(Sum):
    pass


def test_the_exact_guard_reads_closedness_not_a_value():
    """A caller's compound node and a node with a symbol anywhere are not numerals (the round 5 guard read the
    numeral reading's kind, which ranks a foreign node and an undefined sub-numeral before a symbol, and refused
    ``MySum(v, v)``, the KC r4 O3 / O4 site). A closed library arithmetic is still refused.

    K-SAG lane E (KE K-5a): a LIBRARY compound with a symbol is no numeral either (the numeral guard passes
    it), but an order restriction on a library compound is refused by the compound guard (its own message);
    the caller's compound nodes keep their declaration."""
    from jacopy.core.expr import Power

    reg = PropertyRegistry()
    (v,) = functions("v", registry=reg)
    for site in (_MySum(v, v), _MySum(Integer(1), Integer(1))):
        reg.declare(site, NonCommuting())
        assert reg.has(site, NonCommuting), site
    for site in (Sum(v, Power(Integer(0), Integer(-1))), Product(Integer(2), v)):
        assert PropertyRegistry._numeral_order_conflict(NonCommuting(), expr=site) is None  # not a numeral
        with pytest.raises(ConflictingDeclarationError, match="a node with Expr edges"):
            reg.declare(site, NonCommuting())
        assert not reg.has(site, NonCommuting), site
    for closed in (Sum(Integer(1), Rational(1, 2)), Power(Integer(2), Rational(1, 2)),
                   Product(_MyInt(2), Integer(3)), Sum(Integer(1), Power(Integer(0), Integer(-1)))):
        with pytest.raises(ConflictingDeclarationError, match="contradicts the numeral's type"):
            reg.declare(closed, NonCommuting())
    # the caller's compound declared NonCommuting is never moved as a constant (KC r4 O4)
    c = _MySum(v, v)
    assert not order_constant(c, reg) and not order_judgment(c, v, reg)[0].admits


def test_both_declaration_paths_ask_one_guard():
    tree = ast.parse((ROOT / "core" / "registry.py").read_text(encoding="utf-8"))
    (registry,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PropertyRegistry"]
    askers = {m.name for m in registry.body if isinstance(m, ast.FunctionDef)
              and "_numeral_order_conflict" in _calls(m)}
    assert askers == {"declare", "declare_for_class"}, askers


# -------------------------------------------------------------------------------------- item 2: partial evaluation
REG = PropertyRegistry()
f, f2 = functions("f f2", registry=REG)
REG.declare(f2, NonCommuting())
X, Y = vector_fields("X Y")
(Xn,) = vector_fields("Xn")
REG.declare(Xn, NonCommuting())
T = Tensor("T", upper=0, lower=3)
Tn = Tensor("Tn", upper=0, lower=3)
REG.declare(Tn, NonCommuting())
(s3,) = forms("s3", degree=3)
ENG = tangent_engine(registry=REG)
RULE = PartialEvalLinearityDefinition(REG)

PE_OPEN = [
    ("T(f2 X, .) pulled NC passes T", partial_eval(T, Product(f2, X), None, None),
     Product(f2, partial_eval(T, X, None, None))),
    ("Tn(f X, .) passes the NC head", partial_eval(Tn, Product(f, X), None, None),
     Product(f, partial_eval(Tn, X, None, None))),
    ("T(Xn, f Y, .) passes the NC earlier slot", partial_eval(T, Xn, Product(f, Y), None),
     Product(f, partial_eval(T, Xn, Y, None))),
]
PE_CLOSED = [
    ("T(f X, .)", partial_eval(T, Product(f, X), None, None), Product(f, partial_eval(T, X, None, None))),
    ("T(X, f Y, .)", partial_eval(T, X, Product(f, Y), None), Product(f, partial_eval(T, X, Y, None))),
    ("T(f Xn, .) [Xn is not passed]", partial_eval(T, Product(f, Xn), None, None),
     Product(f, partial_eval(T, Xn, None, None))),
]


@pytest.mark.parametrize("method", [None, "search"], ids=["expand", "search"])
@pytest.mark.parametrize("label,lhs,rhs", PE_OPEN, ids=[r[0] for r in PE_OPEN])
def test_the_partial_evaluation_rule_never_passes_a_noncommuting_operand(label, lhs, rhs, method):
    kw = {} if method is None else {"method": method}
    assert prove(lhs, rhs, registry=REG, engine=ENG, **kw).status == "RESIDUAL", label
    # the pull is refused by the split (a NonCommuting pulled factor) or by the declared requirements
    assert not (RULE._matches_shape(lhs) and admit(RULE.requirements(lhs), REG)), label  # noqa: SLF001


@pytest.mark.parametrize("label,lhs,rhs", PE_CLOSED, ids=[r[0] for r in PE_CLOSED])
def test_the_partial_evaluation_twins_close(label, lhs, rhs):
    assert prove(lhs, rhs, registry=REG, engine=ENG, method="search").status == "CLOSED", label
    assert admit(RULE.requirements(lhs), REG), label


def test_the_partial_evaluation_rule_declares_and_passes_like_the_full_evaluation(monkeypatch):
    assert PartialEvalLinearityDefinition.REQUIRES_DECLARED
    site = partial_eval(T, Xn, Product(f, Y), None)
    assert written_before_fixed_slot(site, 1, REG) == (T, Xn)
    assert written_before_fixed_slot(partial_eval(T, None, Product(f, Y), None), 1, REG) == (T,)
    # an alternating head is passed alone (round 5 item 2, decision a)
    assert written_before_fixed_slot(partial_eval(s3, Xn, Product(f, Y), None), 1, REG) == (s3,)
    assert tuple(RULE.requirements(partial_eval(T, Sum(X, Y), None, None))) == ()
    from jacopy.central.calculus import scalars as S

    for label, lhs, _ in PE_OPEN[1:]:  # a passed operand: the split judges the pass (fix round 2) ...
        assert not RULE._matches_shape(lhs), label  # noqa: SLF001
    monkeypatch.setattr(S, "slot_pass_admits", lambda passed, pulled, registry: True)
    for label, lhs, _ in PE_OPEN[1:]:  # ... and the declaration of the same pull refuses it
        assert RULE._matches_shape(lhs) and not admit(RULE.requirements(lhs), REG), label  # noqa: SLF001


# -------------------------------------------------------------------------------------- item 2: the ratchet
def _pull_classes(tree, prefix, index=None):
    """``(qualified name, class node, calls, slot pulls)`` of every ``Definition`` subclass of ``tree``: the
    helpers it calls are read as the class's own, transitively and across modules (``index``: the other
    modules' source; K-SAG F26-O K1 r6 K-2, MERGE-F26-OC), as the library ratchets read them."""
    index = {m: ast.parse(src) for m, src in (index or {}).items()}
    index[prefix] = tree
    calls_index = {m: _module_index(t) for m, t in index.items()}
    defs = {m: _def_index(t) for m, t in index.items()}
    for qual, cls, calls in _definition_classes(tree, prefix, calls_index):
        yield qual, cls, calls, slot_pulls(prefix, cls, defs)


def _library_pull_classes():
    defs = _library_def_index()
    for qual, cls, calls in _classes():
        yield qual, cls, calls, slot_pulls(qual.rsplit(".", 1)[0], cls, defs)


def _gaps(classes):
    """The pull ratchet (MERGE-F26-OC fix round 2, item 1: no escape for ``UNDECLARED_RULES``): every class
    with a pull whose factor passes something outside its product (:func:`slot_pulls`: a call that does not
    state ``passes=()``) declares what the factor passes (``slot_pass_requirements`` /
    ``slot_pull_requirements`` / ``pull_requirements(passes=...)``) or asks ``order_passable`` (a Leibniz
    rule); and a class that declares a pass has such a pull. A declared ``passes=()`` (a leading slot)
    matches a pull stating ``passes=()`` and answers no pull past something (the declaration is read
    against the value the pull states)."""
    gaps = []
    for qual, cls, calls, pulls in classes:
        passes = "value" in _declared_passes(cls)
        if pulls and not passes and "order_passable" not in calls:
            gaps.append(("pulls, declares nothing", qual))
        if passes and not pulls:
            gaps.append(("declares passes, pulls nothing", qual))
    return gaps


def test_every_pulling_rule_declares_what_its_factor_passes():
    """The scope is derived from the pull calls, not from a list of node types (no allow list), and no
    rule escapes it by being in ``UNDECLARED_RULES`` (MERGE-F26-OC fix round 2, item 1): every pull states
    what its factor passes outside its product (``passes=``, required by the API), and a rule whose pull
    passes something declares it. A pull stating ``passes=()`` (a product read as a wedge, a degree reading,
    a shape test, the reordering of one product) passes nothing and asks no declaration."""
    classes = list(_library_pull_classes())
    assert not _gaps(classes), _gaps(classes)
    pulling = {q for q, _, _, pulls in classes if pulls}
    assert "jacopy.central.calculus.partial_eval_rules.PartialEvalLinearityDefinition" in pulling
    # the round 2 classes (KO r2 M-1): each pulls past something and declares it
    for q in ("jacopy.central.algebroid.rules.LocalityMultilinearityDefinition",
              "jacopy.packages.generalized.bourbaki_precalculus._BilinearSlots",
              "jacopy.packages.generalized.bourbaki_structure.BLieREDerivationDefinition",
              "jacopy.packages.generalized.courant_axioms.C3IdentityDeclaration"):
        assert q in pulling and q not in UNDECLARED_RULES, q
    # the normal-form and typing readers state that they pass nothing (group ii of the decision)
    for q in ("jacopy.central.calculus.slot_rules.FormProductToWedgeDefinition",
              "jacopy.central.tangent.schouten.LieOnMultivectorDefinition",
              "jacopy.packages.metric_affine.frame_components.FramePairingSplitDefinition"):
        assert q not in pulling, q


_WITNESS = '''
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.scalars import pull_requirements, scalar_split


def _split(v, reg):
    return scalar_split(v, reg, anywhere=True, single_core=True)


class NewNodeLinearityDefinition(Definition):
    anchor = BrandNewNode

    def rewrite(self, expr):
        return _split(expr.arg, None)


class NewNodeDeclaredDefinition(Definition):
    anchor = BrandNewNode

    def requirements(self, expr):
        return pull_requirements(expr.arg, [expr.arg], passes=(expr.head,), module=True)

    def rewrite(self, expr):
        return scalar_split(expr.arg, None)


class NewNodeClaimDefinition(Definition):
    def requirements(self, expr):
        return pull_requirements(expr.arg, [expr.arg], passes=(expr.head,))
'''


def test_the_ratchet_sees_a_new_slot_pull_on_a_node_no_list_names():
    classes = list(_pull_classes(ast.parse(_WITNESS), "witness"))
    assert sorted(_gaps(classes)) == [
        ("declares passes, pulls nothing", "witness.NewNodeClaimDefinition"),
        ("pulls, declares nothing", "witness.NewNodeLinearityDefinition"),
    ]


_PASSES_WITNESS = '''
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.scalars import pull_requirements, scalar_split


def _helper(v, reg, *, passes):
    return scalar_split(v, reg, passes=passes, anywhere=True)


def _reader(v, reg):
    return scalar_split(v, reg, passes=(), anywhere=True)


class ProductReaderDefinition(Definition):
    def rewrite(self, expr):
        return _reader(expr.arg, None), _helper(expr.arg, None, passes=())


class SlotPullDefinition(Definition):
    def rewrite(self, expr):
        return _helper(expr.arg, None, passes=(expr.head,))


class SlotPullDeclaredDefinition(Definition):
    def requirements(self, expr):
        return pull_requirements(expr.arg, [expr.arg], passes=(expr.head,), module=True)

    def rewrite(self, expr):
        return _helper(expr.arg, None, passes=(expr.head,))


class EmptyClaimDefinition(Definition):
    def requirements(self, expr):
        return pull_requirements(expr.arg, [expr.arg], passes=(expr.head,), module=True)

    def rewrite(self, expr):
        return _reader(expr.arg, None)


class LeadingDefinition(Definition):
    def requirements(self, expr):
        return pull_requirements(expr.arg, [expr.arg], passes=(), module=True)

    def rewrite(self, expr):
        return _helper(expr.arg, None, passes=())
'''


def test_the_ratchet_reads_what_each_pull_states_it_passes():
    """MERGE-F26-OC fix round 2, item 1 (lead decision "passes= required in the API"): a pull through a
    helper that hands on the caller's ``passes`` carries the caller's statement; ``passes=()`` passes
    nothing outside the product (no declaration asked, a declared ``passes=()`` matches it, claiming a pass
    is a gap); any other value is a slot pull that declares. A product reader whose ``passes=()`` turns
    into a real pass is red."""
    classes = list(_pull_classes(ast.parse(_PASSES_WITNESS), "witness"))
    assert sorted(_gaps(classes)) == [
        ("declares passes, pulls nothing", "witness.EmptyClaimDefinition"),
        ("pulls, declares nothing", "witness.SlotPullDefinition"),
    ]
    # the wrong fix: the product reader starts passing an operand outside its product
    turned = _PASSES_WITNESS.replace("_helper(expr.arg, None, passes=())", "_helper(expr.arg, None, passes=(x,))")
    assert ("pulls, declares nothing", "witness.ProductReaderDefinition") in _gaps(
        list(_pull_classes(ast.parse(turned), "witness")))


_HELPERS = '''
from jacopy.central.calculus.scalars import scalar_split


def _core(v, reg):
    return scalar_split(v, reg, anywhere=True)


def split_twice(v, reg):
    return _core(v, reg)
'''

_DEEP_WITNESS = '''
from jacopy.proof.expansion import Definition
from witness_helpers import split_twice as _split


def _eligible(v, reg):
    return _local(v, reg) is not None


def _local(v, reg):
    return _split(v, reg)


class TwoLevelsDefinition(Definition):
    def rewrite(self, expr):
        return _eligible(expr.arg, None)


class OtherModuleDefinition(Definition):
    def rewrite(self, expr):
        return _split(expr.arg, None)
'''


def test_the_ratchet_follows_helpers_transitively_and_across_modules():
    """K1 r6 K-2: a pull asked two helpers down (``FramePairingSplitDefinition``'s ``_eligible`` →
    ``_scalar_core_split`` → ``is_pullable_scalar``) or in another module's helper is the class's own."""
    index = {"jacopy_witness_helpers": _HELPERS}
    deep = _DEEP_WITNESS.replace("from witness_helpers", "from jacopy_witness_helpers")
    classes = list(_pull_classes(ast.parse(deep), "witness", index))
    assert sorted(_gaps(classes)) == [
        ("pulls, declares nothing", "witness.OtherModuleDefinition"),
        ("pulls, declares nothing", "witness.TwoLevelsDefinition"),
    ]
    # the library: the frame pairing split asks the pull two helpers down, stating it passes nothing
    # (a shape read of the summand; MERGE-F26-OC fix round 2)
    found = {q: (calls, pulls) for q, _, calls, pulls in _library_pull_classes()}
    calls, pulls = found["jacopy.packages.metric_affine.frame_components.FramePairingSplitDefinition"]
    assert "is_pullable_scalar" in calls and not pulls
