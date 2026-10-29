"""The trust-fact invariant (jacopy.core.trust), as a CLASS guard.

Every trust-relevant fact -- a rule's role, a step's licence label, "is
tangent bundle", bundle / owner identity, declared-ness, library-ness --
is derived only from the library-verified type, the owner's declarations
and kernel-minted sealed records; never from mutable instance attributes,
never from user-overridable dunders, never by default-accept.

PURPOSE (and its limit). The AST inventory guards LIBRARY code against
accidental regressions by its maintainers: a new read of a trust fact
outside jacopy.core.trust, a new name-based decision, a new default. It is
not, and cannot be, a complete defence against deliberately obfuscated
code — Python offers unboundedly many spellings, and modifying the
library is outside the threat model (docs/explanation/trust-model.md).
New spellings found by review are minor unless the library uses them.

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
    # class-granted symmetry facts (review S-2 / E-2): read only through core.trust.class_grant
    "alternating_values", "slot_symmetry",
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
       for m in ("__eq__", "__hash__", "__repr__", "__reduce_ex__", "describe", "holds")},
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
    ("oracle/check.py", "check_equal", "getattr:kind"): "the kind of an Unsupported exception (display), not a record",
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
    ("central/calculus/bracket_calculus.py", "_own_calculus", "getattr"):
        "looks up the library builder of a structure's own calculus by module path (lane F25-3S)",
    ("core/fields.py", "_stored_field", ".__dict__"): "a dataclass field as stored (payload scan, K-53/C4)",
    ("core/fields.py", "_stored_field", "getattr"): "a dataclass field without storage (payload scan)",
    ("core/fields.py", "_stores_registry", ".__dict__"): "registry-field detection on the node's own storage",
    ("core/fields.py", "context_field_names", "getattr"): _FIELDS,
    ("core/fields.py", "display_name_is_identity", "getattr"): "a class flag of the field contract",
    ("core/fields.py", "field_values", ".__dict__"): _FIELDS,
    ("core/fields.py", "field_values", "__getattribute__"): _FIELDS,
    ("core/fields.py", "reference_field_names", "getattr"): _FIELDS,
    ("core/fields.py", "references", "getattr"): _FIELDS,
    ("core/order.py", "_Encoder._expr", ".__dict__"): "the library numerals' own slot descriptors (K-66)",
    ("core/order.py", "_Encoder._expr", "__dict__[]"): "the library numerals' own slot descriptors (K-66)",
    ("errors.py", "ReconstructibleError.__reduce__", ".__dict__"): "pickling an exception's own state",
    ("errors.py", "ReconstructibleError.__reduce__", "getattr"): "pickling an exception's own slots",
    ("errors.py", "ReconstructibleError.__reduce__", "__getattribute__"): "pickling an exception's own slots",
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
    ("proof/declarations.py", "contained_rules", "__getattribute__"): "walks a rule's slots to find the rules it holds",
    ("proof/declarations.py", "licence_key_of", ".__dict__"): "class-level licence attributes (MRO dicts)",
    ("proof/declarations.py", "licence_key_of", "__dict__[]"): "class-level licence attributes (MRO dicts)",
    ("proof/declarations.py", "vocabulary_of", "getattr"): "a structure class's declaration vocabulary constant",
    ("proof/kernel/extensionality.py", "_granted", "getattr"): "a kernel-fact class flag, granted to library classes only",
    ("proof/registry_facts.py", "property_content", "getattr"): "a registry property's declared fields",
    ("proof/theorems.py", "Theorem.__reduce__", "getattr"): "pickling a theorem's own dataclass fields",
    ("research/providers.py", "is_provider", "hasattr"): "the provider protocol's method names",
    ("research/providers.py", "require_provider", "hasattr"): "the provider protocol's method names",
    ("oracle/report.py", "OracleReport.to_dict", "asdict"): "serialises the oracle's own report dataclass",
    ("proof/expansion.py", "_RuleMeta.__new__", ".__dict__"): "resolves a rule class's __init__ to guard it (MRO dicts)",
    ("proof/expansion.py", "_RuleMeta.__new__", "__dict__[]"): "resolves a rule class's __init__ to guard it (MRO dicts)",
    ("proof/expansion.py", "_one_shot", "getattr"): "copies the guarded constructor's __doc__ / __name__ metadata",
    ("proof/strategies.py", "Strategy.__init_subclass__", ".__dict__"):
        "the subclass's OWN prove (not an inherited one) is wrapped by THE goal gate (K-SAG F25 round 2)",
    ("__init__.py", "__getattr__", "import:?"): "lazy import of a jacopy submodule for a public name",
    **{(f, "", "sys.modules"): "a deprecated module path aliases its new module (module-level, jacopy only)"
       for f in ("central/algebroid/engine.py", "central/tangent/engine.py", "packages/metric_affine/engine.py",
                 "packages/metric_affine/koszul.py", "packages/poisson/koszul.py")},
    ("proof/declarations.py", "_module_origin", "sys.modules"):
        "where a class's module was LOADED from (the stdlib refusal of DeclaringStructure.register)",
    ("proof/expansion.py", "ExpansionEngine.__getstate__", "__getattribute__"):
        "an engine's own state (every slot / __dict__ entry) for its ONE copy / pickle path",
    ("proof/expansion.py", "_engine_defaults", "__getattribute__"):
        "an engine's own rule tables, filled when missing (round 11: copy / unpickle protocol)",
    ("proof/expansion.py", "_freeze_public_state", "__getattribute__"):
        "freezes a constructed rule's own public containers (round 11: a rule is an immutable value)",
    ("central/calculus/bracket_calculus.py", "_canonical", "import:?"): "imports the jacopy module of a reserved calculus",
    ("central/calculus/bracket_calculus.py", "_guard_reserved_name", "import:?"): "imports the jacopy module of a reserved calculus",
    ("central/calculus/bracket_calculus.py", "_own_calculus", "import:?"):
        "imports the jacopy module of a structure's own calculus builder (a fixed table)",
}

#: Tangency still decided outside the one helper: pinned to the migration
#: register (tests/test_ksag_migration_register.py, K-60, lane D).
ALLOWED_TANGENT_ISINSTANCE = set()  # the last site (VectorField.section_value) asks is_tangent_bundle (F25G)

#: (file, scope, form) -> reason: a trust field WRITTEN outside a constructor
ALLOWED_WRITES = {
    ("bibliography.py", "Citation.__post_init__", "__setattr__:key"): "a citation's bibliography key (frozen dataclass init)",
    ("proof/declarations.py", "Licence.__init__", "__setattr__:owner"): _DEFINES_OWN_STORAGE + " (frozen slots init)",
    ("proof/expansion.py", "ExpansionEngine._build_step", "_licence"):
        "THE firing gate seals its label into the step it builds, before minting",
    ("proof/result.py", "_whole_step", "_licence"): "a minted wrapper of a minted step carries that step's gate label",
    ("proof/result.py", "_reversed_step", "_licence"): "the reversal of a minted step carries that step's gate label",
    ("proof/ownership.py", "OwnerScope.transfer", "replace:owner"):
        "moves a theorem record to a SUPER-structure after checking its declarations include the old owner's",
}

#: (file, scope, use) -> reason: a record / rule NAME reaching a decision
ALLOWED_NAME_USES = {
    ("proof/result.py", "_classify.visit", "method:lower"):
        "the provenance CATEGORY of a non-assumption step (canonicalization / engine step): display, no requirement",
    ("proof/result.py", "_classify", "compare"): "dedupes the library's own structure record by its generated text",
    ("proof/result.py", "_same_event", "compare"): "one more equality for twin detection (the sealed key is compared too)",
    ("proof/result.py", "_theorem_requirements", "SetComp"):
        "a prose from_axioms entry is not repeated when a recorded requirement already carries its text",
    ("proof/theorems.py", "Theorem.unreplayed_reasons", "GeneratorExp"): "collects record names for display",
    ("proof/result.py", "certify", "ListComp"): "the UNVERIFIED verdict's reason names the unverified records (display)",
    ("proof/expansion.py", "_rule_raised", "compare"): "the engine boundary's incident log names the rule that raised (display)",
    ("proof/theorems.py", "Theorem.unverified_reasons", "GeneratorExp"): "collects record names for display",
    ("proof/theorems.py", "TheoremBook.add", "compare"): "a theorem book is a catalogue keyed by the theorem's own name",
    ("proof/theorems.py", "TheoremBook.add", "subscript"): "a theorem book is a catalogue keyed by the theorem's own name",
    ("proof/theorems.py", "TheoremBook.replace", "call:discard"): "a theorem book is a catalogue keyed by the theorem's own name",
    ("proof/theorems.py", "TheoremBook.replace", "call:pop"): "a theorem book is a catalogue keyed by the theorem's own name",
    # structure / atom / field names (not a rule's or a record's name)
    ("oracle/hook.py", "_owners_key", "call:isinstance"): "a STRUCTURE name in the oracle's dedup cache key",
    ("oracle/hook.py", "_owners_key", "compare"): "a STRUCTURE name in the oracle's dedup cache key",
    ("oracle/realize.py", "_declared_constant", "compare"): "an ATOM's name selects its model value (a model, not a verdict)",
    ("oracle/select.py", "algebroid_hypotheses.note", "call:setdefault"): "a STRUCTURE name: the tree identity of an algebroid",
    ("oracle/select.py", "algebroid_owners", "call:setdefault"): "a STRUCTURE name: the tree identity of an algebroid",
    ("oracle/select.py", "algebroid_usage.note", "call:setdefault"): "a STRUCTURE name: the tree identity of an algebroid",
    ("oracle/select.py", "algebroid_usage.note", "subscript"): "a STRUCTURE name: the tree identity of an algebroid",
    ("proof/registry_facts.py", "property_content", "call:getattr"): "a dataclass FIELD's name",
    ("proof/registry_facts.py", "property_content", "compare"): "a dataclass FIELD's name",
    ("proof/theorems.py", "Theorem.__post_init__", "UnaryOp"): "validates the theorem's own name field (type check)",
    ("proof/theorems.py", "Theorem.__post_init__", "call:isinstance"): "validates the theorem's own name field (type check)",
    ("proof/theorems.py", "Theorem.__reduce__", "DictComp"): "a dataclass FIELD's name (pickling)",
    ("proof/theorems.py", "Theorem.__reduce__", "call:getattr"): "a dataclass FIELD's name (pickling)",
    # round 8 (K-78): names carried into locals / containers, followed by hand
    ("oracle/check.py", "_owner_obstruction", "carried:assign"): "a STRUCTURE name: the ids of the owner's atoms",
    ("oracle/check.py", "_owner_identity", "carried:assign"):
        "a STRUCTURE name: the name under which two owners must agree on every identity field (lane I, M-1)",
    ("oracle/check.py", "check_chain", "carried:assign"): "the first refuted step's rule, kept for the REPORT",
    ("oracle/hook.py", "_requires_key", "GeneratorExp"): "record names in the oracle's dedup CACHE key (stricter only)",
    ("oracle/realize_e.py", "_calculus_structure", "compare"):
        "the ORACLE's own reading of a calculus operator's structure fields (name, anchor) against its model (lane I)",
    ("oracle/realize.py", "atom_key", "carried:return"):
        "an ATOM's name is ONE field of its model key (with class, degree, bundle; lane I): every atom accessor uses it",
    ("oracle/realize.py", "atom_key", "compare"):
        "an ATOM's model key: a missing degree / bundle field is spelled None (lane I)",
    ("oracle/realize_e.py", "_map_key", "carried:return"):
        "a bundle MAP's identity fields (name, source, target) select its random model matrix (lane K 2.5)",
    ("oracle/realize_e.py", "_indexed_sum", "carried:assign"): "an index LABEL name (the tree identity of an index)",
    ("proof/chain.py", "ProofChain.format", "GeneratorExp"): "display of a chain",
    ("proof/expansion.py", "ExpansionEngine._build_step", "carried:assign"):
        "the rule's name becomes the step's DISPLAY name (the key is the sealed rule_key)",
    ("proof/ownership.py", "owner_name", "carried:assign"): "a STRUCTURE name: the tree identity of a structure",
    ("proof/registry_facts.py", "property_content", "GeneratorExp"): "a dataclass FIELD's name",
    ("proof/replay.py", "unaccountable_steps.walk", "carried:append"): "rule names listed for the unreplayed REPORT",
    ("proof/result.py", "_theorem_requirements", "kw:key"): "a THEOREM's own name in its record key (catalogue identity)",
    ("proof/theorems.py", "TheoremBook.add", "carried:add"): "a theorem book is a catalogue keyed by the theorem's own name",
    ("proof/theorems.py", "TheoremDefinition.rewrite", "kw:key"): "a THEOREM's own name in its side step's key",
    ("oracle/realize_e.py", "free_index_labels", "compare"): "the index LABEL a frame-index dummy binds (labels are the tree identity of an index; phase 2 binding contract)",
    ("oracle/select.py", "scan_algebroid", "compare"): "the index LABEL a frame-index dummy binds, and a STRUCTURE name collected from the equation's nodes",
    ("proof/theorems.py", "_requirement_signature", "GeneratorExp"):
        "record names in the requirement signature: one more equality, never a licence",
}

_S21 = ("a structure's bivector compared with ==: S-21, pinned in tests/test_ksag_migration_register.py "
        "(lanes B/D, J-512)")

#: Identity-keyed containers / parameters that look like bundles/owners.
ALLOWED_IDENTITY_KEYED = {
    ("packages/drinfeld/roytenberg.py", "PsiTwistedFIDeclaration._matches_shape", "compare"): _S21,
    ("packages/drinfeld/roytenberg.py", "TwistedFIDeclaration._matches_shape", "compare"): _S21,
    ("packages/drinfeld/tilde_calculus.py", "FISharpPairingSwapDefinition._parts", "compare"): _S21,
    ("packages/drinfeld/tilde_calculus.py", "NambuMorphismDeclaration._matches_shape", "compare"): _S21,
    ("packages/drinfeld/tilde_calculus.py", "NambuSharpPairingEvalDefinition._matches_shape", "compare"): _S21,
    ("packages/generalized/poisson_generalized.py", "SharpPairingExactFoldDefinition._matches_shape", "compare"): _S21,
    ("packages/generalized/poisson_generalized.py", "SharpPairingSideDefinition._matches_shape", "compare"): _S21,
    ("packages/generalized/poisson_generalized.py", "ThetaUnfoldDefinition._matches_shape", "compare"): _S21,
    ("packages/generalized/r_twisted.py", "ThetaEvalOfContractionInteriorDefinition._site", "compare"): _S21,
    ("packages/metric_affine/component_workflow.py", "SubstituteComponentsDefinition._lookup", "compare"): _S21,
    ("packages/poisson/core.py", "HamiltonianActionDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/core.py", "PoissonBracketDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/core.py", "PoissonSNDeclaration.matches", "compare"): _S21,
    ("packages/poisson/core.py", "SharpActionDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/core.py", "SharpEvaluationDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/koszul_forms.py", "KoszulBracketDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/koszul_forms.py", "SharpVFLinearityDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/nambu.py", "NambuFIDeclaration._split", "compare"): _S21,
    ("packages/poisson/nambu.py", "NambuSharpActionDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/nambu.py", "NambuSharpLinearityDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/nambu.py", "NambuToPoissonSharpDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/showcase.py", "SNBivectorExactEvalDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/showcase.py", "SNBivectorGeneralEvalDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/showcase.py", "_contains_sharp", "compare"): _S21,
    ("packages/poisson/symplectic.py", "PoissonOmegaBridgeDeclaration._matches_shape", "compare"): _S21,
    ("packages/poisson/symplectic.py", "SharpFlatIdentityDeclaration._matches_shape", "compare"): _S21,
    ("packages/poisson/tilde.py", "TildeAnholonomyDefinition._matches_shape", "compare"): _S21,
    ("packages/poisson/core.py", "PoissonStructure.__eq__", "compare"): "the structure's own __eq__ on its own bivector field",
    ("packages/poisson/nambu.py", "NambuPoissonStructure.__eq__", "compare"): "the structure's own __eq__ on its own multivector field",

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


_CANON = {
    ("builtins", "getattr"): "getattr", ("builtins", "hasattr"): "hasattr", ("builtins", "setattr"): "setattr",
    ("builtins", "vars"): "vars", ("operator", "attrgetter"): "attrgetter", ("operator", "methodcaller"): "methodcaller",
    ("inspect", "getattr_static"): "getattr_static", ("inspect", "getmembers"): "getmembers",
    ("dataclasses", "replace"): "replace", ("dataclasses", "asdict"): "asdict", ("dataclasses", "astuple"): "astuple",
    ("copy", "replace"): "replace", ("functools", "partial"): "partial",
    ("importlib", "import_module"): "import_module", ("importlib", "__import__"): "__import__",
    ("builtins", "eval"): "eval", ("builtins", "exec"): "exec", ("builtins", "__import__"): "__import__",
}
_TANGENT_NAMES = {"TangentBundle", "TM"}


_REFLECTIVE_BUILTINS = ("getattr", "hasattr", "setattr", "delattr", "vars")
_MODULE_ALIASES = ("builtins", "operator", "inspect", "dataclasses", "copy", "functools", "importlib", "sys")


def _aliases(tree):
    """Names a module binds to a reflective builtin or to the tangent
    bundle class / instance, however spelled: ``from builtins import
    getattr as ga``, ``import builtins as b`` (``b.getattr``), ``g =
    getattr``, ``g: Any = getattr``, ``(g := getattr)``, ``g, h = getattr,
    hasattr``, ``def f(r, g=getattr)``, ``self.g = getattr``, ``from
    …bundle import TangentBundle as T`` (gate 2 round 7, K-76)."""
    out = {}
    tangent = set(_TANGENT_NAMES)
    modules = {m: m for m in _MODULE_ALIASES}

    def canon_of(value):
        if isinstance(value, ast.Name):
            if value.id in _REFLECTIVE_BUILTINS:
                return value.id
            if value.id in out:
                return out[value.id]
        if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.value.id in modules:
            return _CANON.get((modules[value.value.id], value.attr))
        return None

    def bind(target, value):
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
            for t, v in zip(target.elts, value.elts):
                bind(t, v)
            return
        name = target.id if isinstance(target, ast.Name) else (target.attr if isinstance(target, ast.Attribute) else None)
        if name is None:
            return
        if isinstance(value, ast.Name) and value.id in modules and isinstance(target, ast.Name):
            modules[name] = modules[value.id]  # b = builtins
        c = canon_of(value)
        if c:
            out[name] = c
        if isinstance(value, ast.Name) and value.id in tangent:
            tangent.add(name)

    changed = True
    while changed:  # aliases of aliases
        before = (dict(out), set(tangent))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in _MODULE_ALIASES:
                        modules[a.asname or a.name] = a.name
            if isinstance(node, ast.ImportFrom) and node.module:
                for a in node.names:
                    canon = _CANON.get((node.module.split(".")[-1], a.name))
                    if canon:
                        out[a.asname or a.name] = canon
                    if a.name in _TANGENT_NAMES:
                        tangent.add(a.asname or a.name)
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    bind(t, node.value)
            if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                bind(node.target, node.value)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                args = node.args
                positional = args.posonlyargs + args.args
                for a, d in zip(positional[len(positional) - len(args.defaults):], args.defaults):
                    bind(ast.Name(id=a.arg), d)
                for a, d in zip(args.kwonlyargs, args.kw_defaults):
                    if d is not None:
                        bind(ast.Name(id=a.arg), d)
        changed = (dict(out), set(tangent)) != before
    return out, tangent, modules


def _scoped_nodes():
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases, tangent, modules = _aliases(tree)
        out = []

        def visit(node, stack, parent):
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stack
                ch._ratchet_parent = node
                out.append((ch, ".".join(stack)))
                visit(ch, st, node)

        visit(tree, [], None)
        for node, scope in out:
            yield rel, scope, node, (aliases, tangent, modules)


_INVENTORY = None


def _inventory():
    global _INVENTORY
    if _INVENTORY is None:
        _INVENTORY = [x for x in _scoped_nodes() if x[0] != "core/trust.py"]
    return _INVENTORY


def _callee(func, aliases=None):
    aliases = aliases or ({}, set(), {m: m for m in _MODULE_ALIASES})
    names, modules = aliases[0], aliases[2]
    if isinstance(func, ast.NamedExpr):  # (g := getattr)(r, "owner")
        return _callee(func.value, aliases)
    if isinstance(func, ast.Name):
        return names.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        value = func.value.value if isinstance(func.value, ast.NamedExpr) else func.value  # (b := builtins).getattr
        base = value.id if isinstance(value, ast.Name) else ""
        if base in modules:
            real = modules[base]
            return _CANON.get((real, func.attr), f"{real}.{func.attr}")
        if func.attr in names and func.attr not in _REFLECTIVE_BUILTINS:
            return names[func.attr]  # self.g / h.g / cls.g / C.g bound to a reflective builtin
        return f"{base}.{func.attr}"
    return ""


_REFLECT = {"getattr", "hasattr", "setattr", "delattr", "object.__getattribute__", "object.__setattr__",
            "type.__getattribute__", ".__getattribute__", ".__setattr__"}
_DYNAMIC_ONLY = {"vars", "attrgetter", ".attrgetter", "getattr_static", ".getattr_static", "methodcaller",
                 "getmembers", ".getmembers", "asdict", ".asdict", "astuple", ".astuple"}
_FORMAT_FIELD = None


def _format_reads(node):
    """Trust attributes read through a format string (``"{0.owner}"``)."""
    import re

    global _FORMAT_FIELD
    if _FORMAT_FIELD is None:
        _FORMAT_FIELD = re.compile(r"\{[^{}]*\.(" + "|".join(sorted(TRUST_ATTRS)) + r")\b")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return set(_FORMAT_FIELD.findall(node.value))
    return set()


#: attributes holding a structure identity: a bundle, an owner, a
#: structure's defining value (a Poisson structure's bivector)
_IDENTITY_ATTRS = ("bundle", "_bundle", "owner", "_owner", "pi", "_pi", "_structure")


def _identity_operand(node, rel=""):
    if isinstance(node, ast.Attribute):
        return node.attr in _IDENTITY_ATTRS
    if isinstance(node, ast.Name):
        # in the oracle's model planner a bare ``b`` is a bundle
        return node.id in ("bundle", "owner") or (rel in ("oracle/check.py", "oracle/select.py") and node.id == "b")
    return False


def _literal_args(node):
    return [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]


def _scan():
    """Every touch of a trust fact outside jacopy.core.trust, by kind."""
    out = {k: set() for k in ("attr", "literal", "dynamic", "write", "identity", "tangent", "name")}
    for rel, scope, node, (aliases, tangent, modules) in _inventory():
        parent = getattr(node, "_ratchet_parent", None)
        # -- reads: attribute, match pattern, format field -------------- #
        if isinstance(node, ast.Attribute) and node.attr in TRUST_ATTRS and isinstance(node.ctx, ast.Load):
            out["attr"].add((rel, scope, node.attr))
        if isinstance(node, ast.MatchClass):
            for a in node.kwd_attrs:
                if a in TRUST_ATTRS:
                    out["attr"].add((rel, scope, a))
        for a in _format_reads(node):
            out["attr"].add((rel, scope, a))
        # -- writes ------------------------------------------------------ #
        if isinstance(node, ast.Attribute) and node.attr in TRUST_ATTRS and isinstance(node.ctx, (ast.Store, ast.Del)):
            construction = (
                isinstance(node.value, ast.Name) and node.value.id == "self"
                and scope.split(".")[-1] in ("__init__", "__post_init__")
            )
            if not construction:
                out["write"].add((rel, scope, node.attr))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "__dict__":
            key = node.slice
            if isinstance(key, ast.Constant) and key.value in TRUST_LITERALS:
                kind = "write" if isinstance(node.ctx, (ast.Store, ast.Del)) else "literal"
                out[kind].add((rel, scope, f"__dict__[{key.value}]"))
            else:
                out["dynamic"].add((rel, scope, "__dict__[]"))
        if isinstance(node, ast.Attribute) and node.attr == "__dict__" and isinstance(node.ctx, ast.Load):
            out["dynamic"].add((rel, scope, ".__dict__"))
        # a reflective builtin used as a VALUE (passed to reduce / map /
        # partial, stored, returned) can read anything: listed as dynamic
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(getattr(node, "ctx", None), ast.Load):
            is_func = isinstance(parent, ast.Call) and parent.func is node
            grand = getattr(parent, "_ratchet_parent", None)
            assigned_alias = isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.arguments)) or (
                isinstance(parent, ast.Tuple) and isinstance(grand, ast.Assign)
                and all(isinstance(t, (ast.Tuple, ast.List)) for t in grand.targets)
            )
            resolved = _callee(node, (aliases, tangent, modules))
            if not is_func and not assigned_alias and resolved in _REFLECTIVE_BUILTINS:
                if not (isinstance(node, ast.Attribute) and node.attr not in _REFLECTIVE_BUILTINS and resolved == node.attr):
                    out["dynamic"].add((rel, scope, f"value:{resolved}"))
        if isinstance(node, ast.Name) and node.id == "__builtins__":
            out["dynamic"].add((rel, scope, "__builtins__"))
        if isinstance(node, ast.Attribute) and node.attr == "modules" and isinstance(node.ctx, ast.Load):
            base = node.value
            if isinstance(base, ast.Name) and modules.get(base.id) == "sys":
                out["dynamic"].add((rel, scope, "sys.modules"))
        if isinstance(node, ast.Call) and _callee(node.func, (aliases, tangent, modules)) in ("eval", "exec", "compile"):
            out["dynamic"].add((rel, scope, _callee(node.func, (aliases, tangent, modules))))
        if isinstance(node, ast.Call):
            fn = _callee(node.func, (aliases, tangent, modules))
            if fn in ("__import__", "importlib.import_module", ".import_module", "import_module", "importlib.__import__"):
                arg = node.args[0] if node.args else None
                if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                        and arg.value.split(".")[0] not in _MODULE_ALIASES):
                    out["dynamic"].add((rel, scope, "import:" + (arg.value if isinstance(arg, ast.Constant) else "?")))
            short = fn if not fn.startswith(".") else fn
            lits = _literal_args(node)
            trust_lits = [x for x in lits if x in TRUST_LITERALS]
            is_reflect = fn in _REFLECT or fn.endswith(".__getattribute__") or fn.endswith(".__setattr__")
            if is_reflect:
                writing = fn in ("setattr", "object.__setattr__", ".__setattr__") or fn.endswith(".__setattr__")
                if trust_lits:
                    out["write" if writing else "literal"].add((rel, scope, f"{fn.split('.')[-1]}:{trust_lits[0]}"))
                elif not lits and not writing and len(node.args) >= (1 if fn.endswith("__getattribute__") and fn != "object.__getattribute__" else 2):
                    out["dynamic"].add((rel, scope, fn.split(".")[-1]))
            if fn in _DYNAMIC_ONLY or fn.split(".")[-1] in ("attrgetter", "getattr_static", "getmembers", "asdict", "astuple", "methodcaller"):
                out["dynamic"].add((rel, scope, fn.split(".")[-1]))
            if fn == "partial" and node.args and isinstance(node.args[0], ast.Name) and _callee(node.args[0], (aliases, tangent, modules)) in ("getattr", "setattr", "hasattr"):
                out["dynamic"].add((rel, scope, "partial(getattr)"))
            if fn in ("replace", "dataclasses.replace", "copy.replace") or fn.endswith("._replace"):
                for kw in node.keywords:
                    if kw.arg in TRUST_ATTRS or kw.arg in ("key", "kind"):
                        out["write"].add((rel, scope, f"replace:{kw.arg}"))
            # -- tangency ------------------------------------------------ #
            if fn in ("isinstance", "issubclass") and len(node.args) == 2:
                names = {n.id for n in ast.walk(node.args[1]) if isinstance(n, ast.Name)}
                names |= {n.attr for n in ast.walk(node.args[1]) if isinstance(n, ast.Attribute)}
                if names & tangent:
                    out["tangent"].add((rel, scope))
        # -- identity: bundles, owners and structure values -------------- #
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(isinstance(o, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for o in node.ops):
                if any(_identity_operand(x, rel) for x in sides) and not any(isinstance(x, ast.Constant) for x in sides):
                    out["identity"].add((rel, scope, "compare"))
            if any(isinstance(o, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for o in node.ops):
                names = {n.id for x in sides for n in ast.walk(x) if isinstance(n, ast.Name)}
                if names & tangent and any(isinstance(x, ast.Call) and _callee(x.func) == "type" for x in sides):
                    out["tangent"].add((rel, scope))
        if isinstance(node, ast.Call) and node.args and _identity_operand(node.args[0], rel):
            fn = _callee(node.func)
            if fn == "hash" or fn.split(".")[-1] in ("get", "add", "setdefault", "pop", "discard", "remove", "count", "index"):
                out["identity"].add((rel, scope, "call:" + fn.split(".")[-1]))
        if isinstance(node, ast.Subscript) and _identity_operand(node.slice, rel):
            out["identity"].add((rel, scope, "subscript"))
        if isinstance(node, ast.Dict) and any(k is not None and _identity_operand(k, rel) for k in node.keys):
            out["identity"].add((rel, scope, "dict-display"))
        if isinstance(node, ast.Set) and any(_identity_operand(k, rel) for k in node.elts):
            out["identity"].add((rel, scope, "set-display"))
        # -- a rule's / record's NAME deciding something -------------------- #
        if rel.startswith(("oracle/", "proof/", "synthetic")) and _is_record_name(node) and parent is not None:
            use = _name_use(node, parent)
            if use is not None:
                out["name"].add((rel, scope, use))
    return out


_RECORD_VARS = {"a", "s", "r", "d", "rule", "step", "cited", "thm", "theorem", "local", "child", "parent",
                "definition", "req", "rec"}
_DISPLAY_SINKS = {"bump", "append", "extend", "Assumption", "ProofStep", "Provenance", "repr", "str", "format",
                  "join", "print", "MissingDeclarationError", "JacoPyValueError", "JacoPyTypeError", "ValueError",
                  "TypeError", "KeyError", "LegacyTheoremError", "AmbiguousOwnerError", "ProofFailure",
                  "CitationCheck", "OracleReport", "Unsupported", "require_declarations", "judge", "_short"}


def _is_record_name(node):
    # BY FORM (gate 2 round 7, K-76): every ``.name`` / ``.rule`` load and
    # every ``getattr(x, "name" | "rule")``, whatever the receiver is called;
    # structure / atom / field names are listed with their reasons
    if isinstance(node, ast.Attribute) and node.attr in ("name", "rule") and isinstance(node.ctx, ast.Load):
        return True
    if isinstance(node, ast.Call) and _callee(node.func) == "getattr" and len(node.args) >= 2:
        a1 = node.args[1]
        return isinstance(a1, ast.Constant) and a1.value in ("name", "rule")
    return False


_STRING_DECISIONS = {"startswith", "endswith", "split", "rsplit", "partition", "find", "index", "count", "lower",
                     "upper", "strip", "casefold", "replace", "__contains__", "__eq__"}


def _name_use(node, parent, depth=0):
    """``None`` when a record name is only DISPLAYED; else the kind of
    decision it reaches. A value CARRIED on — through ``str()`` / ``repr()``
    / ``format()``, an f-string, a tuple / list — is followed to where it
    is consumed; one stored in a local or appended to a container cannot be
    followed syntactically and is LISTED (gate 2 round 8, K-78)."""
    grand = getattr(parent, "_ratchet_parent", None)
    if depth > 6:
        return "deep"
    if isinstance(parent, ast.FormattedValue):
        return _name_use(parent, grand, depth + 1)
    if isinstance(parent, ast.JoinedStr):
        # a formatted MESSAGE: displayed, appended to a report, returned —
        # unless the formatted text itself is matched, compared or handed
        # to a non-display call (round 9, K-80)
        use = _name_use(parent, grand, depth + 1)
        return None if use is None or use.startswith("carried") else use
    if isinstance(parent, ast.keyword):
        call = grand
        display = isinstance(call, ast.Call) and _callee(call.func).split(".")[-1] in _DISPLAY_SINKS
        if display and parent.arg in ("name", "rule", "what", "statement", "justification", "detail"):
            return None
        return f"kw:{parent.arg}"
    if isinstance(parent, ast.Call):
        fn = _callee(parent.func).split(".")[-1]
        if node is parent.func:
            return None
        if fn in ("str", "repr", "format", "join"):
            use = _name_use(parent, grand, depth + 1)
            return None if use is None or use.startswith("carried") else use
        if fn in ("append", "extend", "add", "insert"):
            return f"carried:{fn}"
        return None if fn in _DISPLAY_SINKS else f"call:{fn}"
    if isinstance(parent, (ast.Compare, ast.BoolOp, ast.If, ast.IfExp)):
        return "compare"
    if isinstance(parent, ast.Subscript):
        return "subscript"
    if isinstance(parent, ast.Attribute):
        return f"method:{parent.attr}"
    if isinstance(parent, (ast.Tuple, ast.List, ast.Set)):
        return _name_use(parent, grand, depth + 1)
    if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
        return "carried:assign"
    if isinstance(parent, (ast.BinOp, ast.Dict)):
        return _name_use(parent, grand, depth + 1)  # carried: '%s' % n, n + '', {n: …}
    if isinstance(parent, ast.Return):
        return "carried:return"
    if isinstance(parent, ast.Expr):
        return None
    return type(parent).__name__


def _assert_table(found, allowed):
    allowed = set(allowed)
    assert found == allowed, (sorted(found - allowed), sorted(allowed - found))


_SCAN = None


def _scanned():
    global _SCAN
    if _SCAN is None:
        _SCAN = _scan()
    return _SCAN


def test_trust_attributes_are_read_only_through_core_trust():
    _assert_table(_scanned()["attr"], ALLOWED_ATTR_READS)


def test_reflective_reads_of_trust_attributes_are_listed():
    _assert_table(_scanned()["literal"], ALLOWED_LITERAL_READS)


def test_reflective_access_with_computed_names_is_listed():
    _assert_table(_scanned()["dynamic"], ALLOWED_DYNAMIC)


def test_trust_attributes_are_written_only_at_construction_or_listed_sites():
    # a write outside a constructor (``self.<attr> = …`` in ``__init__`` /
    # ``__post_init__``, sealed when construction ends) is listed with its reason
    _assert_table(_scanned()["write"], ALLOWED_WRITES)


def test_bundles_and_owners_are_never_compared_hashed_or_used_as_keys_natively():
    # ==, !=, in, not in, hash(), dict keys, set elements, .get/.add/... —
    # all call a caller's __eq__ / __hash__: identity goes through
    # same_bundle / same_structure / same_value / bundle_identity / BundleMap
    _assert_table(_scanned()["identity"], ALLOWED_IDENTITY_KEYED)


def test_tangency_is_decided_only_by_the_one_helper():
    _assert_table(_scanned()["tangent"], ALLOWED_TANGENT_ISINSTANCE)


def test_a_record_name_decides_nothing():
    # a rule's / record's display name is reassignable: in the proof and
    # oracle layers it is only displayed, never matched, compared or used
    # as a key (review M-4); a decision reads the sealed key
    _assert_table(_scanned()["name"], ALLOWED_NAME_USES)


def test_the_scanner_sees_every_reviewed_spelling():
    # the spellings gate 2 round 6 (K-68) found unseen, in a synthetic module
    src = """
import dataclasses
from builtins import getattr as ga
from operator import attrgetter as ag
import inspect
import functools
from jacopy.central.objects.bundle import TangentBundle as TB, TM
g = getattr
def reads(r, a, b):
    match r:
        case object(owner=o):
            pass
    g(r, "owner"); ga(r, "role"); ag("owner")(r)
    r.__getattribute__("owner"); type(r).__getattribute__(r, "role")
    object.__getattribute__(r, "__dict__")["owner"]; getattr(r, "__dict__")["owner"]
    "{0.owner}".format(r); dataclasses.asdict(a); inspect.getmembers(r)
    functools.partial(getattr, r)
    isinstance(b, TB); issubclass(type(b), TM)
import builtins as bi
import functools as ft
def more_reads(r, rs, g2=getattr):
    bi.getattr(r, "owner"); g2(r, "role")
    ft.reduce(getattr, ("owner",), r); list(map(getattr, rs, ("owner",)))
    g3, h3 = getattr, hasattr
    g3(r, "owner")
    g4: object = getattr
    g4(r, "owner")
    (g5 := getattr)(r, "role")
class Holder:
    def __init__(self):
        self.g = getattr
    def use(self, r):
        self.g(r, "owner")
def more_writes(r, D, s=setattr):
    s(r, "owner", D)
    for s2 in (setattr,):
        s2(r, "owner", D)
import builtins
bmod = builtins
def k78(r, h, rs):
    t = (getattr, 1)
    t[0](r, "owner")
    for g in (getattr,):
        g(r, "owner")
    h.g = getattr
    h.g(r, "role")
    bmod.getattr(r, "owner")
    __import__("builtins").getattr(r, "owner")
    __builtins__
    n = r.name
    n.startswith("antisymmetry")
    str(r.name).startswith("x")
    f"{r.name}".startswith("x")
    "x" in (r.name,)
    rs.append(r.name)
import importlib
import sys
from importlib import import_module as im
def k80(a, pick, re):
    re.match("x", str(a.name))
    pick(f"{a.name}")
    "".join([a.name]).startswith("x")
    ("%s" % a.name).startswith("x")
    (a.name + "").startswith("x")
    "x" in {a.name: 1}
    pick(rule=a.name)
    return a.name
def k80_reads(r):
    im("builtins")
    importlib.__import__("builtins")
    sys.modules["builtins"]
    (b2 := builtins).getattr(r, "owner")
    eval("getattr")
class WithAlias:
    g = getattr
    @classmethod
    def use(cls, r):
        cls.g(r, "owner")
def writes(a, D, r):
    dataclasses.replace(a, owner=D)
    setattr(r, "owner", D)
    r.__dict__["owner"] = D
    r.owner = D
"""
    import types

    tree = ast.parse(src)
    aliases = _aliases(tree)
    global _INVENTORY, _SCAN
    saved = (_INVENTORY, _SCAN)
    try:
        nodes = []

        def visit(node, stack):
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, ast.FunctionDef) else stack
                ch._ratchet_parent = node
                nodes.append(("synthetic.py", ".".join(stack), ch, aliases))
                visit(ch, st)

        visit(tree, [])
        _INVENTORY = nodes
        found = _scan()
    finally:
        _INVENTORY, _SCAN = saved
    reads = {f for (_, sc, f) in found["attr"] | found["literal"] if sc == "reads"}
    dyn = {f for (_, sc, f) in found["dynamic"] if sc == "reads"}
    writes = {f for (_, sc, f) in found["write"] if sc == "writes"}
    assert {"owner", "role"} <= reads | {x.split(":")[-1] for x in reads}
    assert {"attrgetter", "asdict", "getmembers", "partial(getattr)"} <= dyn
    assert any("owner" in f for f in reads if f.startswith(("getattr", "__getattribute__", "__dict__")))
    assert {"replace:owner", "setattr:owner", "__dict__[owner]", "owner"} <= writes
    assert ("synthetic.py", "reads") in found["tangent"]
    more = {f for (_, sc, f) in found["literal"] | found["dynamic"] if sc == "more_reads"}
    assert {"getattr:owner", "getattr:role", "value:getattr"} <= more, more
    k78 = {f for (_, sc, f) in found["dynamic"] | found["literal"] if sc == "k78"}
    assert {"value:getattr", "getattr:role", "getattr:owner", "import:builtins", "__builtins__"} <= k78, k78
    assert ("synthetic.py", "more_writes", "value:setattr") in found["dynamic"]
    assert any(sc.endswith("use") and f == "getattr:owner" for (_, sc, f) in found["literal"])
    k80 = {f for (_, sc, f) in found["name"] if sc == "k80"}
    assert {"call:match", "call:pick", "method:startswith", "compare", "kw:rule", "carried:return"} <= k80, k80
    k80r = {f for (_, sc, f) in found["dynamic"] | found["literal"] if sc == "k80_reads"}
    assert {"import:builtins", "sys.modules", "getattr:owner", "eval"} <= k80r, k80r
    names = {f for (_, sc, f) in found["name"] if sc == "k78"}
    assert {"carried:assign", "method:startswith", "compare", "carried:append"} <= names, names
    walrus = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.NamedExpr)]
    assert walrus and _callee(walrus[0].func, aliases) == "getattr"
    assert any(sc.endswith("use") and f == "getattr:owner" for (_, sc, f) in found["literal"])
    assert ("synthetic.py", "more_writes", "setattr:owner") in found["write"]
    assert types  # the synthetic module is parsed, never imported


def test_every_allowed_site_has_a_reason():
    for table in (ALLOWED_ATTR_READS, ALLOWED_LITERAL_READS, ALLOWED_DYNAMIC, ALLOWED_IDENTITY_KEYED, ALLOWED_WRITES,
                  ALLOWED_NAME_USES):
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
        prove(p, q, engine=ExpansionEngine([ExplicitAssumption(p, q)])),
        prove(Sum(D.bracket(v, u), D.bracket(u, v)), Integer(0), engine=ExpansionEngine([AntisymmetryDeclaration(D)])),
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
    r = prove(F.bracket(u, w), Integer(0), engine=algebroid_engine(F, registry=reg), registry=reg)
    assert not (r.closed and not r.requires)


@pytest.mark.parametrize("bundle", [_LyingTangentBundle("E"), _SubTM()], ids=["lying-is_tangent", "TM-subclass"])
def test_a_lying_tangent_bundle_is_not_tm(bundle):
    assert not is_tangent_bundle(bundle)
    E = algebroid("E", bundle)
    assert not E.is_tangent
    u, v = E.sections("u v")
    reg = PropertyRegistry()
    r = prove(Sum(E.bracket(u, v), E.bracket(v, u)), Integer(0), engine=algebroid_engine(E, registry=reg), registry=reg)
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
    r = prove(y, Integer(0), engine=ExpansionEngine([ExplicitAssumption(y, Integer(0))]))
    t = Theorem("yz", "y = 0", y, Integer(0), r.chain).with_structural_requires()
    assert [a.kind for a in t.requires] == ["caller"]
    r2 = prove(y, Integer(0), engine=ExpansionEngine([TheoremDefinition(t), ExplicitAssumption(y, Integer(0))]))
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

    r = prove(Symbol("a"), Symbol("b"), engine=ExpansionEngine([Mine(E)]))
    (decl,) = [a for a in r.requires if a.kind == "declared"]
    assert "caller rule" in decl.name and "Mine" in decl.name


def test_bundle_identity_is_by_library_key_not_by_name():
    # two bundles of the same name and class are one bundle; a different
    # class of the same name is not
    assert same_bundle(Bundle("E"), Bundle("E"))
    assert not same_bundle(Bundle("E"), _LyingEqBundle("E"))


# ===================================================================== #
# 3. Caller declarations: protocol attributes grant only through        #
#    core.trust.declared_attr (F2.5 lane U, review T1-S1, T2a K5)       #
# ===================================================================== #
#
# A protocol attribute of an expression's class (an operator's
# ``leibniz``, an atom's ``degree`` …) states a FACT the proof uses. A
# library class states it as a reviewed fact; a caller's class states it
# as the caller's declaration, which must reach ``requires`` (kind
# ``caller``, "user declaration: …"). The one reading that does both is
# jacopy.core.trust.declared_attr. The scan below asserts that no module
# outside jacopy.core.trust reads a protocol attribute any other way,
# except at listed sites, each with its reason (a two-way ratchet). It
# also asserts WHAT each accessor call asks: a literal protocol name, and
# an unrecorded ``declared_value`` read only as the presence test of a
# ``declared_attr`` read of the SAME subject and attribute in the same
# scope.
#
# Limit: the attribute spelling ``x.degree`` is not scanned (``.degree``
# is read on Degree / Kind values everywhere); ``getattr(x, "degree")``
# is. The class-level grants of the kernel (``acts_as_tangent_vector_field``
# …) go through ``_granted`` / ``class_grant`` (library classes only).

PROTOCOL_ATTRS = frozenset({
    "leibniz", "splits_over_product", "is_constant", "degree", "wedge_degree", "apply_degree",
    "function_valued", "additive_slots", "binds_index_label", "section_value",
    "acts_as_tangent_vector_field", "definitionally_nondegenerate", "real_linear_edges",
    "alternating_values", "slot_symmetry",
})
#: attributes also scanned in the ``x.<attr>`` spelling
PROTOCOL_ATTR_SPELLED = PROTOCOL_ATTRS - {"degree"}

_RESTRICTING = "restricting direction: the attribute only makes the site DECLINE (a value is not an operator); it grants nothing"
_ORACLE = "the model oracle reads a node's degree to BUILD a model (a falsifier; it certifies nothing)"

#: (file, scope, form) -> reason
ALLOWED_PROTOCOL_READS = {
    ("algebra/commutator.py", "is_certified_derivation", "getattr:section_value"): _RESTRICTING,
    ("algebra/derivation.py", "Derivation.leibniz", "attr:section_value"): "the library class deriving its own marker from its own field",
    ("algorithms/product_rule.py", "_product_mode", "getattr:section_value"): _RESTRICTING,
    ("central/calculus/slot_rules.py", "FormProductToWedgeDefinition._split", "hasattr:wedge_degree"): _RESTRICTING,
    ("central/calculus/slot_rules.py", "WedgeSumScalarDefinition._site", "hasattr:wedge_degree"): _RESTRICTING,
    ("central/objects/kind.py", "is_section_valued", "getattr:section_value"): _RESTRICTING,
    ("core/order.py", "_Encoder.degree", "getattr:degree"): "structural key: a degree only makes keys FINER (distinguishes), never equates",
    ("oracle/check.py", "_structure_info", "getattr:degree"): _ORACLE,
    ("oracle/check.py", "_poisson_bivector_owner", "getattr:degree"): _ORACLE,
    ("oracle/realize.py", "_declared_constant", "getattr:degree"): _ORACLE,
    ("oracle/realize.py", "atom_key", "getattr:degree"):
        "an ATOM's degree is one field of its model key: it only makes keys FINER, never equates (lane I)",
    ("proof/kernel/extensionality.py", "is_tangent_vector_field", "getattr:acts_as_tangent_vector_field"):
        "the kernel's class grant: the same scope asks _granted / is_library_class (library classes only)",
    ("proof/kernel/extensionality.py", "derivation_table", "attr:leibniz"):
        "a table entry for an exact library Derivation type; derivation_signature gates is_library_class",
    ("research/structure_kinds.py", "additive_slot_tags", "attr:additive_slots"): "a library table (_FAMILIES), not an expression node",
}

_ACCESSORS = ("declared_attr", "declared_value", "library_value", "user_stated")


def _accessor(func):
    name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
    name = name.lstrip("_")
    return name if name in _ACCESSORS else None


def _protocol_scan(sources):
    """``(reads, accessor problems)`` over ``sources`` = [(rel, text)]."""
    reads, problems = set(), []
    for rel, text in sources:
        tree = ast.parse(text)
        calls = []

        def visit(node, stack):
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stack
                scope = ".".join(stack)
                if isinstance(ch, ast.Call):
                    fn = _callee(ch.func)
                    lits = _literal_args(ch)
                    if fn in ("getattr", "hasattr", "inspect.getattr_static", "getattr_static") and lits and lits[0] in PROTOCOL_ATTRS:
                        reads.add((rel, scope, f"{fn}:{lits[0]}"))
                    acc = _accessor(ch.func)
                    if acc:
                        calls.append((scope, acc, ch))
                if isinstance(ch, ast.Attribute) and ch.attr in PROTOCOL_ATTR_SPELLED and isinstance(ch.ctx, ast.Load):
                    reads.add((rel, scope, f"attr:{ch.attr}"))
                visit(ch, st)

        visit(tree, [])
        asked = {(scope, ast.dump(c.args[0]), c.args[1].value)
                 for scope, acc, c in calls
                 if acc == "declared_attr" and len(c.args) >= 2 and isinstance(c.args[1], ast.Constant)}
        for scope, acc, c in calls:
            if len(c.args) < 2 or not isinstance(c.args[1], ast.Constant) or c.args[1].value not in PROTOCOL_ATTRS:
                problems.append((rel, scope, acc, "attribute name is not a literal protocol attribute"))
                continue
            if acc == "declared_value" and (scope, ast.dump(c.args[0]), c.args[1].value) not in asked:
                problems.append((rel, scope, acc, f"unrecorded read of {c.args[1].value!r} with no declared_attr "
                                                  "of the same subject and attribute in the scope"))
    return reads, problems


def _library_sources():
    return [(str(p.relative_to(ROOT)), p.read_text(encoding="utf-8"))
            for p in sorted(ROOT.rglob("*.py")) if str(p.relative_to(ROOT)) != "core/trust.py"]


_PROTOCOL = None


def _protocol():
    global _PROTOCOL
    if _PROTOCOL is None:
        _PROTOCOL = _protocol_scan(_library_sources())
    return _PROTOCOL


def test_protocol_attributes_grant_only_through_declared_attr():
    _assert_table(_protocol()[0], ALLOWED_PROTOCOL_READS)


def test_every_accessor_call_asks_about_its_own_operand():
    assert _protocol()[1] == []


def test_every_protocol_site_has_a_reason():
    assert all(isinstance(r, str) and len(r) > 10 for r in ALLOWED_PROTOCOL_READS.values())


_SYNTHETIC = '''
from jacopy.core.trust import declared_attr as _declared_attr, declared_value

def silent(op):
    return getattr(op, "leibniz", None) is True          # a silent grant

def spelled(op):
    return op.splits_over_product                          # attribute spelling

def unpaired(op, x):
    if callable(declared_value(op, "splits_over_product")):
        return _declared_attr(x, "splits_over_product")    # asks about ANOTHER operand

def computed(op, name):
    return _declared_attr(op, name)                        # computed name

def fine(op):
    if callable(declared_value(op, "apply_degree")):
        return _declared_attr(op, "apply_degree", call=())
'''


def test_the_protocol_scanner_flags_a_silent_read():
    # wrong-fix check: the scanner must see each of these
    reads, problems = _protocol_scan([("synthetic.py", _SYNTHETIC)])
    assert ("synthetic.py", "silent", "getattr:leibniz") in reads
    assert ("synthetic.py", "spelled", "attr:splits_over_product") in reads
    assert {p[1] for p in problems} == {"unpaired", "computed"}


# --- property tests: a caller's class declaration reaches requires --- #

from jacopy.algebra.derivation import Act  # noqa: E402
from jacopy.core.properties import Graded  # noqa: E402
from jacopy.core.symbolic_degree import Degree  # noqa: E402
from jacopy.core.expr import Neg, Product  # noqa: E402


class _LeibnizSym(Symbol):
    leibniz = True


class _SplitSym(Symbol):
    def splits_over_product(self, arg, registry):
        return True


class _ConstSym(Symbol):
    is_constant = True


class _OddSym(Symbol):
    degree = Degree.const(1)


def _tangent(reg):
    from jacopy.central.tangent.engine import tangent_engine

    return tangent_engine(registry=reg)


def _user_records(res):
    return [a for a in res.requires if a.kind == "caller" and a.name.startswith("user declaration")]


def _cases():
    from jacopy.central.objects import functions, vector_fields

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    E = _LeibnizSym("E")
    reg.declare(E, Graded(1))
    S = _SplitSym("S")
    reg.declare(S, Graded(1))
    p, q = _OddSym("p"), _OddSym("q")
    return [
        ("leibniz", reg, Act(_LeibnizSym("D"), Integer(5)), Integer(0), Symbol("D")),
        ("is_constant", reg, Act(X, _ConstSym("c")), Integer(0), Symbol("c")),
        ("leibniz-split", reg, Act(E, Product(f, g)), Sum(Product(Act(E, f), g), Product(f, Act(E, g))), None),
        ("splits_over_product", reg, Act(S, Product(f, g)), Sum(Product(Act(S, f), g), Product(f, Act(S, g))), None),
        ("degree", PropertyRegistry(), Product(p, p), Integer(0), None),
        ("degree-swap", PropertyRegistry(), Product(p, q), Neg(Product(q, p)), None),
    ]


@pytest.mark.parametrize("i", range(6))
def test_a_caller_class_declaration_is_a_recorded_caller_requirement(i):
    name, reg, lhs, rhs, plain = _cases()[i]
    res = prove(lhs, rhs, engine=_tangent(reg), registry=reg)
    assert res.status == "CLOSED", name
    recs = _user_records(res)
    assert recs, f"{name}: CLOSED without the caller's declaration in requires"
    assert all(a.key[0] == "user-declaration" for a in recs)


def test_the_same_identities_on_plain_symbols_do_not_close():
    from jacopy.central.objects import vector_fields

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    assert prove(Act(Symbol("D"), Integer(5)), Integer(0), engine=_tangent(reg), registry=reg).status == "RESIDUAL"
    assert prove(Act(X, Symbol("c")), Integer(0), engine=_tangent(reg), registry=reg).status == "RESIDUAL"


def test_a_library_class_states_a_verified_fact_not_a_caller_one():
    from jacopy.central.objects import functions, vector_fields

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    res = prove(Act(X, Product(f, g)), Sum(Product(Act(X, f), g), Product(f, Act(X, g))), engine=_tangent(reg), registry=reg)
    assert res.status == "CLOSED" and not _user_records(res)


def test_a_caller_declaration_is_cited_only_while_the_class_states_it():
    from jacopy.proof.theorems import check_citation

    reg = PropertyRegistry()

    class Odd(Symbol):
        degree = Degree.const(1)

    p = Odd("p")
    res = prove(Product(p, p), Integer(0), engine=_tangent(reg), registry=reg)
    thm = Theorem(name="pp", statement="p p = 0", lhs=res.goal.lhs, rhs=res.goal.rhs, proof=res.chain).with_structural_requires(reg)
    assert any(a.kind == "caller" and a.name.startswith("user declaration") for a in thm.requires)
    assert check_citation(thm, _tangent(reg), registry=reg).ok
    Odd.degree = Degree.const(2)  # the caller changed its declaration
    try:
        chk = check_citation(thm, _tangent(reg), registry=reg)
        assert not chk.ok and any("no longer states" in r for r in chk.reasons)
    finally:
        Odd.degree = Degree.const(1)


def _palais(w, X, Y):
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.core.pairing import Pairing

    return Sum(Act(X, Pairing(w, Y)), Neg(Act(Y, Pairing(w, X))), Neg(Pairing(w, LieBracketVF(X, Y))))


def _caller_assumptions(res):
    return [a.name for a in res.requires if a.kind == "caller" and a.name.startswith("caller assumption")]


def _k5_goals(h):
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import d
    from jacopy.core.multi_eval import MultiEval

    X, Y = vector_fields("X Y")
    return ((MultiEval(d(h), X, Y), _palais(h, X, Y)),
            (MultiEval(Act(Interior(X), h), Y), MultiEval(h, X, Y)))


class _SymbolicFormDegree(Symbol):
    # a caller's class that DECLARES a form degree, symbolic
    wedge_degree = Degree.var("k")


def test_no_degree_is_read_from_the_arity():
    # T2a K5 -> MERGE25 lead decision (c) -> lead decision 2026-10-29 (K-SAG F25-T4): NO degree is read
    # from an evaluation's arity, and no "h is a p-form" assumption is produced. A plain Symbol h stays
    # untyped -- RESIDUAL "cannot be typed", nothing run (lane Y D1). A DECLARED h of symbolic degree k
    # (forms(..., degree=k), a caller class stating wedge_degree = k): the Palais expansion of (dh)(X, Y)
    # holds X(h(Y)), a (k - 1)-form in a function slot -- well typed only when k - 1 = 0, so the goal is
    # INVALID and the reason names the equation and the declaration that would make it typed. Slot
    # insertion (i_X h)(Y) = h(X, Y) holds at every degree: CLOSED, no assumption. A declared 1-form:
    # CLOSED, no record.
    from jacopy.central.objects import forms

    reg = PropertyRegistry()
    plain = Symbol("h")
    for lhs, rhs in _k5_goals(plain):
        res = prove(lhs, rhs, engine=_tangent(reg), registry=reg)
        assert res.status == "RESIDUAL" and "cannot be typed" in res.reason, res.reason
        assert not _caller_assumptions(res)
    for h in (forms("h", degree=Degree.var("k"))[0], _SymbolicFormDegree("h")):
        (dpal, ie) = _k5_goals(h)
        res = prove(*dpal, engine=_tangent(reg), registry=reg)
        assert res.status == "INVALID", (h, res.status, res.reason)
        assert "symbolic" in res.reason and "declare h with degree 1" in res.reason, res.reason
        assert not _caller_assumptions(res)
        res = prove(*ie, engine=_tangent(reg), registry=reg)
        assert res.status == "CLOSED" and not _caller_assumptions(res), (h, res.status, res.reason)
    # the caller class's own declaration typed it at the gate: recorded (the other half of decision (c))
    res = prove(*_k5_goals(_SymbolicFormDegree("h"))[1], engine=_tangent(reg), registry=reg)
    assert any("wedge_degree" in a.name for a in _user_records(res))
    (om,) = forms("omega", degree=1)
    ok = prove(*_k5_goals(om)[0], engine=_tangent(reg), registry=reg)
    assert ok.status == "CLOSED" and not _caller_assumptions(ok)


def test_no_rule_records_a_degree_from_the_arity():
    # the rule layer asks THE one judgment: no note_user_assumption of a degree anywhere in the library
    import pathlib

    import jacopy

    root = pathlib.Path(jacopy.__file__).parent
    hits = [str(f.relative_to(root)) for f in root.rglob("*.py")
            if any(m in f.read_text(encoding="utf-8") for m in ("-form (degree read from", "symbolic_degree=True"))]
    assert not hits, hits


def test_wrong_fix_a_symbolic_fit_read_as_unknown_closes_again(monkeypatch):
    # the decision's judgment lifted (a symbolic slot fit not shown, as before T4) together with the old
    # arity reading of the Palais rule: the symbolic goal is no longer INVALID -- the test above goes red
    from jacopy.central.objects import forms
    from jacopy.central.objects import kind as K

    monkeypatch.setattr(K, "_function_slot_misfit", lambda inner: K.UNKNOWN)
    reg = PropertyRegistry()
    h = forms("h", degree=Degree.var("k"))[0]
    res = prove(*_k5_goals(h)[0], engine=_tangent(reg), registry=reg)
    assert res.status != "INVALID"


def test_wrong_fix_a_degree_from_the_arity_types_a_plain_symbol(monkeypatch):
    # the K5 reading at the gate (a plain symbol counts as typed) together with the rules' positive site
    # typing lifted: the plain-Symbol interior goal closes again -- the RESIDUAL above goes red
    import jacopy.proof.result as result

    monkeypatch.setattr(result, "_untyped_leaf", lambda n, registry: False)
    import jacopy.proof.kernel.extensionality as ext

    monkeypatch.setattr(ext, "typed_site", lambda *a, **k: True)
    import jacopy.central.calculus.interior_rules as ir

    monkeypatch.setattr(ir.InteriorEvalDefinition, "_arg_degree", lambda self, omega: 2)
    # and the retired D5 exemption restored (K-SAG F25-T4: the gate refuses an untyped contract node
    # whatever its leaves look like)
    monkeypatch.setattr(result, "_undeclared_structure", lambda side, node: None)
    reg = PropertyRegistry()
    res = prove(*_k5_goals(Symbol("h"))[1], engine=_tangent(reg), registry=reg)
    assert res.status == "CLOSED"


def test_wrong_fix_a_caller_class_declaration_ignored_at_the_gate(monkeypatch):
    # lead decision (c): without the gate reading the caller class's own declaration, X(c) with
    # c.is_constant = True is untyped again (RESIDUAL) — the declaration would be refused, not recorded
    from jacopy.central.objects import kind as K

    monkeypatch.setattr(K, "user_declared_kind", lambda n: None)  # THE source of the gate and of kind_of
    name, reg, lhs, rhs, _ = _cases()[1]
    assert name == "is_constant"
    assert prove(lhs, rhs, engine=_tangent(reg), registry=reg).status == "RESIDUAL"


# ===================================================================== #
# 4. A class is never identified by its NAME (F25G T1 R-5 / K-3)       #
# ===================================================================== #
#
# ``type(x).__name__ == "PartialEval"`` lets a caller's class of that name
# take the library node's place. A decision compares classes by identity
# (``type(x) is C``, ``isinstance``), never by ``__name__`` /
# ``__qualname__``. Messages and hashes may mention a name; a COMPARISON
# (==, !=, in, not in) with a class name decides. Listed sites only, each
# with its reason (a two-way ratchet).

#: (file, scope) -> reason. Empty: the model oracle, too, compares the
#: library classes it models by object (``type(o) is Algebroid``); it
#: imports them as data markers (tests/test_oracle_independence.py), so a
#: caller's class of the same name is never taken for them (F25-4 O).
ALLOWED_CLASS_NAME_TESTS = {}


def _is_class_name(node) -> bool:
    if not (isinstance(node, ast.Attribute) and node.attr in ("__name__", "__qualname__")):
        return False
    v = node.value
    if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "type":
        return True
    return isinstance(v, ast.Attribute) and v.attr == "__class__"


def _class_name_tests(sources):
    found = set()
    for rel, text in sources:
        tree = ast.parse(text)

        def visit(node, stack, named):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # a class name held in a local first (``cls = type(o).__name__``)
                # decides as much as the attribute itself (the function's own locals)
                named = {
                    t.id for n in ast.walk(node) if isinstance(n, ast.Assign) and _is_class_name(n.value)
                    for t in n.targets if isinstance(t, ast.Name)
                }
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stack
                if isinstance(ch, ast.Compare) and any(
                    _is_class_name(x) or (isinstance(x, ast.Name) and x.id in named) for x in [ch.left, *ch.comparators]
                ):
                    found.add((rel, ".".join(st)))
                visit(ch, st, named)

        visit(tree, [], set())
    return found


def test_no_class_is_identified_by_its_name():
    _assert_table(_class_name_tests(_library_sources()), ALLOWED_CLASS_NAME_TESTS)


def test_wrong_fix_a_class_name_test_is_seen():
    src = ('def f(x):\n    return type(x).__name__ == "PartialEval"\n\ndef g(x):\n    return x.__class__.__qualname__ in ("A",)\n'
           '\ndef h(o):\n    cls = type(o).__name__\n    return cls not in ("Algebroid",)\n')
    assert _class_name_tests([("synthetic.py", src)]) == {("synthetic.py", "f"), ("synthetic.py", "g"), ("synthetic.py", "h")}


def test_a_caller_class_named_like_a_library_node_is_not_that_node():
    from jacopy.algebra.derivation import degree_of
    from jacopy.core.expr import Neg
    from jacopy.core.symbolic_degree import Degree

    class PartialEval(Neg):  # noqa: N801 - deliberately the library node's name
        degree = Degree.const(1)

    reg = PropertyRegistry()
    p = PartialEval(Symbol("s"))
    with pytest.raises(ValueError, match="Degree of s is not determined"):
        degree_of(p, reg)  # graded only by what the library knows about Neg(s): s is undeclared
