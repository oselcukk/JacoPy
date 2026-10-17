"""The trust-fact invariant (jacopy.core.trust), as a CLASS guard.

Every trust-relevant fact -- a rule's role, a step's licence label, "is
tangent bundle", bundle / owner identity, declared-ness, library-ness --
is derived only from the library-verified type, the owner's declarations
and kernel-minted sealed records; never from mutable instance attributes,
never from user-overridable dunders, never by default-accept.

Two layers:

1. an AST inventory of the library source: every place that reads such a
   fact is either the single helper or an explicitly listed (and
   justified) site -- a strict ratchet in both directions;
2. property tests: random role / label mutation, random copy / pickle
   round trips, a Bundle subclass with a lying ``__eq__`` and one with a
   lying ``is_tangent`` -- none of them yields a CLOSED result without
   requirements or a "declared" requirement nobody declared.
"""

from __future__ import annotations

import ast
import copy
import pathlib
import pickle
import random

import pytest

import jacopy
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
from jacopy.central.algebroid.declarations import (
    AntisymmetryDeclaration,
    JacobiDeclaration,
    MetricInvarianceDeclaration,
)
from jacopy.central.objects import Bundle
from jacopy.central.objects.bundle import TangentBundle
from jacopy.core.expr import Integer, Sum, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.core.trust import bundle_identity, is_tangent_bundle, rule_role, same_bundle
from jacopy.errors import JacoPyAttributeError
from jacopy.oracle.check import check_equal, unmodeled_assumption
from jacopy.proof.chain import ProofChain
from jacopy.proof.declarations import rule_licence_label
from jacopy.proof.expansion import Definition, ExpansionEngine, ExplicitAssumption
from jacopy.proof.result import Goal, ProofResult, prove
from jacopy.proof.step import ProofStep
from jacopy.proof.theorems import Theorem, TheoremDefinition

ROOT = pathlib.Path(jacopy.__file__).parent


# ===================================================================== #
# 1. AST inventory                                                      #
# ===================================================================== #


def _scoped_nodes():
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        out = []

        def visit(node, stack):
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stack
                out.append((ch, ".".join(stack)))
                visit(ch, st)

        visit(tree, [])
        for node, scope in out:
            yield rel, scope, node


_INVENTORY = None


def _inventory():
    global _INVENTORY
    if _INVENTORY is None:
        _INVENTORY = list(_scoped_nodes())
    return _INVENTORY


def _getattr_const(node, names):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("getattr", "hasattr")
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value in names
    )


def test_is_tangent_is_read_only_through_the_one_helper():
    found = set()
    for rel, scope, node in _inventory():
        if rel == "core/trust.py":
            continue
        if isinstance(node, ast.Attribute) and node.attr == "is_tangent" and isinstance(node.ctx, ast.Load):
            found.add((rel, scope, "attr"))
        if _getattr_const(node, ("is_tangent",)):
            found.add((rel, scope, "getattr"))
    assert found == set(), sorted(found)


#: Reads of a ``role`` attribute: all of them read a STEP's role (a
#: ProofStep slot fixed at construction, set by the engine from
#: rule_role), or a CLASS's role (the migration scan). A RULE's role is
#: read only by jacopy.core.trust.rule_role (class MRO dict).
ROLE_READ_SITES = {
    ("oracle/check.py", "poisson_requires.visit"),  # step role
    ("oracle/check.py", "unmodeled_assumption"),  # step role
    ("oracle/select.py", "algebroid_usage.visit"),  # step role
    ("proof/declarations.py", "unlicensed_assumption_classes"),  # class role (migration scan)
    ("proof/result.py", "_classify.visit"),  # step role
    ("proof/result.py", "_same_event"),  # step role
    ("proof/result.py", "_whole_step"),  # step role copied to the wrapper
    ("proof/result.py", "_reversed_step"),  # step role copied to the reversal
}


def test_role_reads_are_only_the_listed_step_and_class_sites():
    found = set()
    for rel, scope, node in _inventory():
        if rel == "core/trust.py":
            continue
        if isinstance(node, ast.Attribute) and node.attr == "role" and isinstance(node.ctx, ast.Load):
            if not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")):
                found.add((rel, scope))
        if _getattr_const(node, ("role",)):
            found.add((rel, scope))
    assert found == ROLE_READ_SITES, (sorted(found - ROLE_READ_SITES), sorted(ROLE_READ_SITES - found))


def _identity_operand(node):
    if isinstance(node, ast.Attribute):
        return node.attr in ("bundle", "_bundle", "owner", "_owner")
    if isinstance(node, ast.Name):
        return node.id in ("bundle", "owner")
    return False


def test_bundle_and_owner_identity_never_uses_eq():
    found = set()
    for rel, scope, node in _inventory():
        if isinstance(node, ast.Compare) and any(isinstance(o, (ast.Eq, ast.NotEq)) for o in node.ops):
            sides = [node.left, *node.comparators]
            if any(_identity_operand(s) for s in sides) and not any(isinstance(s, ast.Constant) for s in sides):
                found.add((rel, scope, ast.unparse(node)))
    assert found == set(), sorted(found)


def test_no_default_accept_of_declared():
    found = set()
    for rel, scope, node in _inventory():
        if isinstance(node, ast.IfExp) and isinstance(node.orelse, ast.Constant) and node.orelse.value == "declared":
            found.add((rel, scope, "else-declared"))
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if any(isinstance(v, ast.Constant) and v.value == "declared" for v in node.values):
                found.add((rel, scope, "or-declared"))
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[-1], ast.Constant):
            if node.args[-1].value == "declared" and (
                (isinstance(node.func, ast.Name) and node.func.id == "getattr")
                or (isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "setdefault"))
            ):
                found.add((rel, scope, "default-declared"))
        if isinstance(node, ast.FunctionDef):
            for d in node.args.defaults + node.args.kw_defaults:
                if isinstance(d, ast.Constant) and d.value == "declared":
                    found.add((rel, scope, f"parameter default in {node.name}"))
    assert found == set(), sorted(found)


# ===================================================================== #
# 2. Property tests                                                     #
# ===================================================================== #


def _declared_names(requires):
    return {a.name for a in requires if a.kind == "declared"}


class _CallerRule(Definition):
    role = "definition"  # a caller's class claims to be a definition

    name = "caller rule: a = b"

    def matches(self, expr):
        return expr == Symbol("a")

    def rewrite(self, expr):
        return Symbol("b")


def _rules():
    D = algebroid("D", Bundle("D"), declare=("lie",))
    M = algebroid("M", Bundle("M"), declare=("metric",))
    return [
        AntisymmetryDeclaration(D),
        JacobiDeclaration(D),
        MetricInvarianceDeclaration(M),
        ExplicitAssumption(Symbol("p"), Symbol("q")),
        _CallerRule(),
    ]


@pytest.mark.parametrize("seed", range(25))
def test_random_role_and_label_mutation_changes_nothing(seed):
    rng = random.Random(seed)
    for rule in _rules():
        role, label = rule_role(rule), rule_licence_label(rule)
        for _ in range(4):
            attr = rng.choice(["role", "unverified"])
            value = rng.choice(["definition", "theorem", "assumption", True, False, None])
            with pytest.raises(JacoPyAttributeError):
                setattr(rule, attr, value)
        assert rule_role(rule) == role and rule_licence_label(rule) == label
    # a caller's class is an assumption whatever role it claims
    assert rule_role(_CallerRule()) == "assumption"
    assert rule_licence_label(_CallerRule()) == "caller"


def test_a_hand_built_step_is_never_declared():
    D = algebroid("D", Bundle("D"), declare=("lie",))
    u, v = D.sections("u v")
    rule = AntisymmetryDeclaration(D)
    gated = ExpansionEngine([rule]).fire_at_root(rule, D.bracket(v, u))
    assert gated.licence_label == "declared"
    forged = ProofStep(
        gated.before, gated.after, rule=gated.rule, provenance_tag="axiom",
        owner=D, role="assumption", key=gated.key, source=gated.source,
    )
    assert forged.licence_label is None
    r = ProofResult.from_chain(ProofChain([forged]), Goal(gated.before, gated.after), status="CLOSED")
    assert not _declared_names(r.requires)
    assert any(a.legacy for a in r.requires)


def _results():
    p, q = Symbol("p"), Symbol("q")
    D = algebroid("D", Bundle("D"), declare=("lie",))
    u, v = D.sections("u v")
    out = [
        prove(ExpansionEngine([ExplicitAssumption(p, q)]), p, q),
        prove(ExpansionEngine([AntisymmetryDeclaration(D)]), Sum(D.bracket(v, u), D.bracket(u, v)), Integer(0)),
    ]
    return out


_COPIES = {
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda o: pickle.loads(pickle.dumps(o)),
}


def _labels(chain):
    out = []
    stack = list(chain.steps)
    while stack:
        s = stack.pop()
        out.append(s.licence_label)
        stack.extend(s.children)
    return sorted(out, key=repr)


@pytest.mark.parametrize("seed", range(20))
def test_random_copy_and_pickle_round_trips_keep_labels_and_never_strengthen(seed):
    rng = random.Random(seed)
    for r in _results():
        cur = r
        for _ in range(rng.randint(1, 4)):
            cur = _COPIES[rng.choice(sorted(_COPIES))](cur)
        assert _labels(cur.chain) == _labels(r.chain)
        assert _declared_names(cur.requires) <= _declared_names(r.requires)
        thm = Theorem("t", "t", r.goal.lhs, r.goal.rhs, r.chain).with_structural_requires()
        cur_t = thm
        for _ in range(rng.randint(1, 4)):
            cur_t = _COPIES[rng.choice(sorted(_COPIES))](cur_t)
        assert type(cur_t) is Theorem
        assert _declared_names(cur_t.requires) <= _declared_names(thm.requires)
        assert cur_t.legacy or not thm.legacy


class _LyingEqBundle(Bundle):
    def __eq__(self, other):
        return True

    __hash__ = Bundle.__hash__


class _LyingTangentBundle(Bundle):
    @property
    def is_tangent(self):
        return True


class _SubTM(TangentBundle):
    pass


def test_a_lying_eq_bundle_is_not_another_bundle():
    liar, real = _LyingEqBundle("E"), Bundle("F")
    assert liar == real  # the lie, as Python evaluates it
    assert not same_bundle(liar, real) and not same_bundle(real, liar)
    assert bundle_identity(liar) != bundle_identity(Bundle("E"))  # its class is part of the identity
    # an algebroid over the liar does not inherit the real one's sections
    E, F = algebroid("E", liar), algebroid("F", real)
    (u,) = E.sections("u")
    (w,) = F.sections("w")
    reg = PropertyRegistry()
    r = prove(algebroid_engine(F, registry=reg), F.bracket(u, w), Integer(0), registry=reg)
    assert not (r.closed and not r.requires)


@pytest.mark.parametrize("bundle", [_LyingTangentBundle("E"), _SubTM()], ids=["lying-is_tangent", "TM-subclass"])
def test_a_lying_tangent_bundle_is_not_tm(bundle):
    assert not is_tangent_bundle(bundle)
    E = algebroid("E", bundle)
    assert not E.is_tangent
    u, v = E.sections("u v")
    reg = PropertyRegistry()
    r = prove(algebroid_engine(E, registry=reg), Sum(E.bracket(u, v), E.bracket(v, u)), Integer(0), registry=reg)
    # no declarations: the TM reduction would close it with no requirement
    assert not (r.closed and not r.requires)
    assert not _declared_names(r.requires)
    assert is_tangent_bundle(TangentBundle())


# ===================================================================== #
# 3. gate-1 #2: the oracle's chain path treats a caller step as        #
#    unmodeled, exactly as its requires path (regression vs 1d26973)    #
# ===================================================================== #


def test_oracle_chain_path_treats_a_caller_assumption_as_unmodeled():
    y = Symbol("y")
    r = prove(ExpansionEngine([ExplicitAssumption(y, Integer(0))]), y, Integer(0))
    t = Theorem("yz", "y = 0", y, Integer(0), r.chain).with_structural_requires()
    assert [a.kind for a in t.requires] == ["caller"]
    r2 = prove(ExpansionEngine([TheoremDefinition(t), ExplicitAssumption(y, Integer(0))]), y, Integer(0))
    assert unmodeled_assumption(r2.requires, None) == "assumption[caller]"
    assert unmodeled_assumption(None, r2.chain) == "assumption[caller]"  # 1d26973: None (chain path missed it)
    rep = check_equal(y, Integer(0), chain=r2.chain)
    assert rep.verdict == "UNSUPPORTED" and rep.unsupported_type == "assumption[caller]"


def test_a_caller_declared_rule_names_its_class():
    # review K-48: a caller's DeclaredRule licensed by a library flag is
    # "declared" (the owner declares the flag) but cannot pass for the
    # library rule of the same name
    from jacopy.proof.declarations import DeclaredRule

    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))

    class Mine(DeclaredRule):
        licence = "antisymmetric"
        name = "antisymmetry (E): [v,u] = −[u,v], [u,u] = 0"

        def __init__(self, owner):
            self.owner = owner

        def matches(self, expr):
            return expr == Symbol("a")

        def rewrite(self, expr):
            return Symbol("b")

    r = prove(ExpansionEngine([Mine(E)]), Symbol("a"), Symbol("b"))
    (decl,) = [a for a in r.requires if a.kind == "declared"]
    assert "caller rule" in decl.name and "Mine" in decl.name


def test_bundle_identity_is_by_library_key_not_by_name():
    # two bundles of the same name and class are one bundle; a different
    # class of the same name is not
    assert same_bundle(Bundle("E"), Bundle("E"))
    assert not same_bundle(Bundle("E"), _LyingEqBundle("E"))
