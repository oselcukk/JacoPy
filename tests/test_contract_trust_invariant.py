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
# 1. AST inventory: trust facts come only from jacopy.core.trust        #
# ===================================================================== #
#
# Positive design. A trust fact is obtainable only through a
# jacopy.core.trust accessor (rule_role / rule_owner / rule_key /
# rule_unverified, step_role / step_owner / step_label, owner_of /
# key_of / record_kind, structure_declarations / claimed_declarations,
# is_tangent_bundle, bundle_identity / same_bundle / same_structure /
# same_value, BundleMap / BundleSet). The scan below asserts that no other
# module touches the underlying attributes at all, except at the listed
# sites, each with its reason (a two-way ratchet: a new site fails, and a
# listed site that disappears must be removed from the list).


#: The attributes that CARRY a trust fact (public and storage names).
TRUST_ATTRS = frozenset({
    "owner", "role", "unverified", "identity", "licence_label", "declarations", "is_tangent", "wraps_rule",
    "_owner", "_role", "_licence", "_declarations",
})
#: Generic names that carry a trust fact on rules / steps / records; only
#: their reflective spelling (getattr with the literal) is scanned.
TRUST_LITERALS = TRUST_ATTRS | {"key", "kind"}

_DEFINES_OWN_STORAGE = "the defining library class reading its own field / slot"

#: (file, scope, attribute) -> reason
ALLOWED_ATTR_READS = {
    **{("central/algebroid/context.py", f"Algebroid.{m}", "_declarations"): _DEFINES_OWN_STORAGE
       for m in ("__eq__", "__hash__", "declarations", "declares", "with_declarations")},
    **{("packages/poisson/core.py", f"PoissonStructure.{m}", "_declarations"): _DEFINES_OWN_STORAGE
       for m in ("__eq__", "__hash__", "__repr__", "declarations", "declares", "with_declarations")},
    **{("packages/poisson/nambu.py", f"NambuPoissonStructure.{m}", "_declarations"): _DEFINES_OWN_STORAGE
       for m in ("__eq__", "__hash__", "__repr__", "declarations", "declares", "with_declarations")},
    **{("proof/declarations.py", f"Licence.{m}", "owner"): _DEFINES_OWN_STORAGE
       for m in ("__eq__", "__hash__", "__repr__", "describe", "holds")},
    ("proof/expansion.py", "ExplicitAssumption.identity", "owner"):
        "computes the identity from the rule's own owner; the identity is sealed at construction (trust.rule_key)",
    ("proof/result.py", "Assumption.__str__", "owner"): _DEFINES_OWN_STORAGE + " (display)",
    ("proof/step.py", "ProofStep.classification", "_role"): _DEFINES_OWN_STORAGE,
    ("proof/step.py", "ProofStep.licence_label", "_licence"): _DEFINES_OWN_STORAGE,
    ("proof/step.py", "ProofStep.owner", "_owner"): _DEFINES_OWN_STORAGE,
    ("proof/step.py", "ProofStep.role", "_role"): _DEFINES_OWN_STORAGE,
    ("research/block_matrix.py", "BlockMatrix.inverse", "identity"):
        "a block matrix's identity matrix: not a rule identity (same word, no trust fact)",
}

#: (file, scope, "<function>:<literal>") -> reason
ALLOWED_LITERAL_READS = {
    ("bibliography.py", "Citation.__post_init__", "__setattr__:key"): "a citation's bibliography key (frozen dataclass init)",
    ("oracle/check.py", "check_equal", "getattr:kind"): "the kind of an Unsupported exception (display), not a record",
    ("proof/declarations.py", "Licence.__init__", "__setattr__:owner"): _DEFINES_OWN_STORAGE + " (frozen slots init)",
    ("proof/declarations.py", "unlicensed_assumption_classes", "getattr:role"):
        "a CLASS's role in the migration scan (classes, not instances)",
}

#: (file, scope, form) -> reason: reflective access with a computed name
#: (or a dict view) can read anything, so every such site is listed.
_FIELDS = "reads the node's DECLARED field names (identity payload scan), never a trust attribute"
_SLOT_SCAN = "scans an Expr's named sub-expression slots for the model (pi / form / vector ...)"
ALLOWED_DYNAMIC = {
    ("__init__.py", "__getattr__", "getattr"): "lazy re-export of a public name",
    ("oracle/__init__.py", "__getattr__", "getattr"): "lazy re-export of a public name",
    ("central/calculus/bracket_calculus.py", "_canonical", "getattr"): "looks up a reserved calculus by module path",
    ("central/calculus/bracket_calculus.py", "_guard_reserved_name", "getattr"): "looks up a reserved calculus by module path",
    ("core/fields.py", "_stored_field", ".__dict__"): "a dataclass field as stored (payload scan, K-53/C4)",
    ("core/fields.py", "_stored_field", "getattr"): "a dataclass field without storage (payload scan)",
    ("core/fields.py", "_stores_registry", ".__dict__"): "registry-field detection on the node's own storage",
    ("core/fields.py", "context_field_names", "getattr"): _FIELDS,
    ("core/fields.py", "display_name_is_identity", "getattr"): "a class flag of the field contract",
    ("core/fields.py", "field_values", ".__dict__"): _FIELDS,
    ("core/fields.py", "field_values", "object.__getattribute__"): _FIELDS,
    ("core/fields.py", "reference_field_names", "getattr"): _FIELDS,
    ("core/fields.py", "references", "getattr"): _FIELDS,
    ("core/order.py", "_Encoder._expr", ".__dict__"): "the library numerals' own slot descriptors (K-66)",
    ("core/order.py", "_Encoder._expr", "__dict__[]"): "the library numerals' own slot descriptors (K-66)",
    ("errors.py", "ReconstructibleError.__reduce__", ".__dict__"): "pickling an exception's own state",
    ("errors.py", "ReconstructibleError.__reduce__", "getattr"): "pickling an exception's own slots",
    ("errors.py", "ReconstructibleError.__reduce__", "object.__getattribute__"): "pickling an exception's own slots",
    ("errors.py", "_restore", ".__dict__"): "unpickling an exception's own state",
    ("errors.py", "_slot_names", ".__dict__"): "an exception class's slot names",
    ("oracle/check.py", "_owner_obstruction", "getattr"): _SLOT_SCAN + " (display ids of an owner)",
    ("oracle/check.py", "_subexprs", "getattr"): _SLOT_SCAN,
    ("oracle/realize.py", "_e", "getattr"): _SLOT_SCAN,
    ("oracle/realize_e.py", "free_index_labels", "getattr"): _SLOT_SCAN,
    ("oracle/select.py", "_children", "getattr"): _SLOT_SCAN,
    ("proof/declarations.py", "DeclaredRule.__init_subclass__", ".__dict__"): "class-level licence attributes (MRO dicts)",
    ("proof/declarations.py", "_LicensedMeta.__new__", ".__dict__"): "class-level __getattribute__ refusal (MRO dicts)",
    ("proof/declarations.py", "_class_rewrite", ".__dict__"): "the class's resolved rewrite (MRO dicts, K-56)",
    ("proof/declarations.py", "_class_rewrite", "__dict__[]"): "the class's resolved rewrite (MRO dicts, K-56)",
    ("proof/declarations.py", "contained_rules", ".__dict__"): "walks a rule's fields to find the rules it holds (K-36)",
    ("proof/declarations.py", "contained_rules", "object.__getattribute__"): "walks a rule's slots to find the rules it holds",
    ("proof/declarations.py", "licence_key_of", ".__dict__"): "class-level licence attributes (MRO dicts)",
    ("proof/declarations.py", "licence_key_of", "__dict__[]"): "class-level licence attributes (MRO dicts)",
    ("proof/declarations.py", "vocabulary_of", "getattr"): "a structure class's declaration vocabulary constant",
    ("proof/expansion.py", "is_library_engine", "getattr"): "compares the engine's methods with the library's",
    ("proof/kernel/extensionality.py", "_granted", "getattr"): "a kernel-fact class flag, granted to library classes only",
    ("proof/registry_facts.py", "property_content", "getattr"): "a registry property's declared fields",
    ("proof/theorems.py", "Theorem.__reduce__", "getattr"): "pickling a theorem's own dataclass fields",
    ("research/providers.py", "is_provider", "hasattr"): "the provider protocol's method names",
    ("research/providers.py", "require_provider", "hasattr"): "the provider protocol's method names",
}

#: Tangency still decided outside the one helper: pinned to the migration
#: register (tests/test_ksag_migration_register.py, K-60, lane D).
ALLOWED_TANGENT_ISINSTANCE = {
    ("central/algebroid/operators.py", "SectionMap.targets_tangent"),
    ("central/objects/vector_field.py", "VectorField.section_value"),
    ("packages/metric_affine/torsion_curvature.py", "Curvature.section_value"),
    ("packages/metric_affine/torsion_curvature.py", "CurvatureExpansionDefinition.matches"),
    ("packages/metric_affine/torsion_curvature.py", "Torsion.section_value"),
    ("packages/metric_affine/torsion_curvature.py", "TorsionExpansionDefinition.matches"),
}

#: Identity-keyed containers / parameters that look like bundles/owners.
ALLOWED_IDENTITY_KEYED = {
    ("central/objects/operand.py", "operand_roles.deco", "set-display"): "`owner` is a PARAMETER NAME string here",
    ("central/objects/operand.py", "operand_roles.deco.wrapper", "subscript"): "`owner` is a PARAMETER NAME string here",
    ("oracle/models/algebroid.py", "AlgebroidModel.bundle_structure", "call:get"): "self.bundles is a trust.BundleMap",
    ("oracle/models/algebroid.py", "AlgebroidModel.rank", "call:get"): "self.bundles is a trust.BundleMap",
    ("oracle/select.py", "scan_algebroid", "call:add"): "bundles is a trust.BundleSet",
    ("oracle/check.py", "_make_model", "compare"): "bundles is a trust.BundleMap (gate 1 round 5: was a dict)",
    ("oracle/check.py", "_make_model", "subscript"): "bundles is a trust.BundleMap",
    ("oracle/select.py", "plan_algebroids", "compare"): "by_bundle / plan.bundles are trust.BundleMaps (gate 1 round 5)",
    ("oracle/select.py", "plan_algebroids", "subscript"): "by_bundle / plan.bundles are trust.BundleMaps",
}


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
        _INVENTORY = [x for x in _scoped_nodes() if x[0] != "core/trust.py"]
    return _INVENTORY


def _callee(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else ""
        return f"{base}.{func.attr}"
    return ""


_REFLECT = {"getattr", "hasattr", "setattr", "delattr", "builtins.getattr", "builtins.hasattr",
            "object.__getattribute__", "object.__setattr__", "type.__getattribute__"}
_DYNAMIC_ONLY = {"vars", "operator.attrgetter", ".attrgetter", "attrgetter", "inspect.getattr_static",
                 ".getattr_static", "getattr_static", "operator.methodcaller"}


def test_trust_attributes_are_read_only_through_core_trust():
    found = {}
    for rel, scope, node in _inventory():
        if isinstance(node, ast.Attribute) and node.attr in TRUST_ATTRS and isinstance(node.ctx, ast.Load):
            found[(rel, scope, node.attr)] = node.lineno
    allowed = set(ALLOWED_ATTR_READS)
    assert set(found) == allowed, (sorted(set(found) - allowed), sorted(allowed - set(found)))


def test_reflective_reads_of_trust_attributes_are_listed():
    found = set()
    for rel, scope, node in _inventory():
        if isinstance(node, ast.Call) and _callee(node.func) in _REFLECT and len(node.args) >= 2:
            a = node.args[1]
            if isinstance(a, ast.Constant) and a.value in TRUST_LITERALS:
                found.add((rel, scope, f"{_callee(node.func).split('.')[-1]}:{a.value}"))
    allowed = set(ALLOWED_LITERAL_READS)
    assert found == allowed, (sorted(found - allowed), sorted(allowed - found))


def test_reflective_access_with_computed_names_is_listed():
    found = set()
    for rel, scope, node in _inventory():
        if isinstance(node, ast.Call):
            fn = _callee(node.func)
            if fn in _REFLECT and fn not in ("setattr", "object.__setattr__", "delattr") and len(node.args) >= 2:
                if not isinstance(node.args[1], ast.Constant):
                    found.add((rel, scope, fn.replace("builtins.", "")))
            if fn in _DYNAMIC_ONLY:
                found.add((rel, scope, fn))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "__dict__":
            found.add((rel, scope, "__dict__[]"))
        if isinstance(node, ast.Attribute) and node.attr == "__dict__" and isinstance(node.ctx, ast.Load):
            found.add((rel, scope, ".__dict__"))
    allowed = set(ALLOWED_DYNAMIC)
    assert found == allowed, (sorted(found - allowed), sorted(allowed - found))


def _identity_operand(node, rel=""):
    if isinstance(node, ast.Attribute):
        return node.attr in ("bundle", "_bundle", "owner", "_owner")
    if isinstance(node, ast.Name):
        # in the oracle's model planner a bare ``b`` is a bundle
        return node.id in ("bundle", "owner") or (rel in ("oracle/check.py", "oracle/select.py") and node.id == "b")
    return False


def test_bundles_and_owners_are_never_compared_hashed_or_used_as_keys_natively():
    # ==, !=, in, not in, hash(), dict keys, set elements, .get/.add/... —
    # all call a caller's __eq__ / __hash__: identity goes through
    # same_bundle / same_structure / bundle_identity / BundleMap
    found = set()
    for rel, scope, node in _inventory():
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(isinstance(o, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for o in node.ops):
                if any(_identity_operand(x, rel) for x in sides) and not any(isinstance(x, ast.Constant) for x in sides):
                    found.add((rel, scope, "compare"))
        if isinstance(node, ast.Call) and node.args and _identity_operand(node.args[0], rel):
            fn = _callee(node.func)
            if fn == "hash" or fn.split(".")[-1] in ("get", "add", "setdefault", "pop", "discard", "remove", "count", "index"):
                found.add((rel, scope, "call:" + fn.split(".")[-1]))
        if isinstance(node, ast.Subscript) and _identity_operand(node.slice, rel):
            found.add((rel, scope, "subscript"))
        if isinstance(node, ast.Dict) and any(k is not None and _identity_operand(k, rel) for k in node.keys):
            found.add((rel, scope, "dict-display"))
        if isinstance(node, ast.Set) and any(_identity_operand(k, rel) for k in node.elts):
            found.add((rel, scope, "set-display"))
    allowed = set(ALLOWED_IDENTITY_KEYED)
    assert found == allowed, (sorted(found - allowed), sorted(allowed - found))


def test_tangency_is_decided_only_by_the_one_helper():
    found = set()
    for rel, scope, node in _inventory():
        if isinstance(node, ast.Call) and _callee(node.func) == "isinstance" and len(node.args) == 2:
            if "TangentBundle" in ast.unparse(node.args[1]):
                found.add((rel, scope))
        if isinstance(node, ast.Call) and _callee(node.func) == "issubclass" and len(node.args) == 2:
            if "TangentBundle" in ast.unparse(node.args[1]):
                found.add((rel, scope))
    assert found == ALLOWED_TANGENT_ISINSTANCE, (sorted(found - ALLOWED_TANGENT_ISINSTANCE),
                                                sorted(ALLOWED_TANGENT_ISINSTANCE - found))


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
            for dflt in node.args.defaults + node.args.kw_defaults:
                if isinstance(dflt, ast.Constant) and dflt.value == "declared":
                    found.add((rel, scope, f"parameter default in {node.name}"))
    assert found == set(), sorted(found)


def test_every_allowed_site_has_a_reason():
    for table in (ALLOWED_ATTR_READS, ALLOWED_LITERAL_READS, ALLOWED_DYNAMIC, ALLOWED_IDENTITY_KEYED):
        assert all(isinstance(r, str) and len(r) > 10 for r in table.values())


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
