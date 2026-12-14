"""The typing invariant (K-SAG F25, roots 1 and 4), as AST ratchets and
behaviour checks: kind, vector field, derivation and slot symmetry are each
decided by ONE source.

* **kind** — :func:`jacopy.central.objects.kind.kind_of` (a composite node
  typed from its operands; a library class extends it only through its
  ``value_kind`` protocol, which must read the operands through
  ``typed_from_operands`` / ``kind_of``);
* **vector field** — :func:`jacopy.proof.kernel.extensionality.is_tangent_vector_field`
  (the zero judgment's ``tangent`` / ``vector_field`` slots read it);
* **derivation** — :func:`~jacopy.proof.kernel.extensionality.derivation_signature`
  (the product rule's Leibniz certificate ``is_certified_derivation`` asks it
  first and then only the typed class contract);
* **slot symmetry** — :func:`jacopy.core.symmetry.symmetry_of` and THE
  canonical slot order (:func:`jacopy.algorithms.symmetry_canon.canonical_slots`).

Every local type predicate of the library (a function named
``is_/certainly_/maybe_/has_ … vector/section/form/function/scalar/tangent/
derivation/alternating/symmetric``) either asks one of the sources or is
listed below with its reason; every orientation / antisymmetry / swap rule
asks THE canonical slot order or the symmetry declaration, or is listed.
Two-way ratchets; synthetic wrong-fix modules.
"""

from __future__ import annotations

import ast
import pathlib
import re

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent
EXEMPT_DIRS = ("display/", "oracle/")

#: the typing sources (and the readings built on them)
TYPING = frozenset({
    "kind_of", "typed_value", "_typed", "typed_node", "typed_from_operands", "has_typing_contract",
    "is_tangent_vector_field", "operand_verdict", "is_scalar_function", "is_nonzero_function", "is_real_constant",
    "exterior_degree", "concrete_exterior_degree", "wedge_factor_degree", "has_vector_content",
    "derivation_signature", "is_certified_derivation", "is_derivation_operator", "degree_of",
    "structurally_zero", "symmetry_of", "alternation", "is_section_valued",
})
SYMMETRY = frozenset({"symmetry_of", "canonical_slots", "canonicalize_by_symmetry", "apply_view", "alternation"})

_PREDICATE = re.compile(
    r"^_*(is|certainly|maybe|has)_.*(vector|section|form|function|scalar|tangent|derivation|alternat|antisym|symmetric)")
_SYMMETRY_RULE = re.compile(r"(Orientation|Antisym|Swap|Symmetr)")


def _name(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _calls(node):
    return {_name(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}


def typing_sites(source, rel):
    """(key, asks) for every local type predicate and symmetry rule."""
    tree = ast.parse(source)
    out = []

    def visit(node, scope):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                sc = scope + [ch.name]
                meths = {f.name: f for f in ch.body if isinstance(f, ast.FunctionDef)}
                if _SYMMETRY_RULE.search(ch.name) and "matches" in meths and "rewrite" in meths:
                    used = set()
                    for f in meths.values():
                        used |= _calls(f)
                    out.append(((rel, ".".join(sc), "symmetry rule"), bool(used & SYMMETRY)))
                visit(ch, sc)
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sc = scope + [ch.name]
                if _PREDICATE.match(ch.name):
                    out.append(((rel, ".".join(sc), "type predicate"), bool(_calls(ch) & TYPING)))
                if ch.name == "value_kind":
                    out.append(((rel, ".".join(sc), "value_kind protocol"),
                                bool(_calls(ch) & {"typed_from_operands", "kind_of", "is_tangent_vector_field"})))
                visit(ch, sc)
            else:
                visit(ch, scope)

    visit(tree, [])
    return out


_BUNDLE = "a BUNDLE identity predicate (core.trust's is_tangent_bundle), not a value type"
_DECL = "a bracket's DECLARED property flag (its contract), not the type of a value"
_SYM = ("a SYMMETRIC slot reorder by definition (no sign, no zero: no operand dropped); the node's slot_symmetry "
        "agrees — F2B T1 CANDIDATE, its owner's file")
_AXIOM = ("a declared AXIOM's swap or symmetric-part identity (recorded as a requirement), not a slot-symmetry "
          "decision — F2B T1 CANDIDATE, its owner's file")

#: local predicates / symmetry rules that do not ask a source, with their reason
ALLOWED = {
    ("brackets/base.py", "GradedBracket.is_graded_antisymmetric", "type predicate"): _DECL,
    ("central/algebroid/context.py", "Algebroid.is_tangent", "type predicate"): _BUNDLE,
    ("central/objects/bundle.py", "Bundle.is_tangent", "type predicate"): _BUNDLE,
    ("central/objects/kind.py", "_is_tangent_bundle", "type predicate"): _BUNDLE,
    ("central/objects/operand.py", "is_tangent_bundle", "type predicate"): _BUNDLE,
    ("core/trust.py", "is_tangent_bundle", "type predicate"): _BUNDLE + " (the source itself)",
    ("central/calculus/bracket_calculus.py", "BracketCalculus.is_section", "type predicate"):
        "a calculus' SECTION test: its own section_test hook (the tilde / Lichnerowicz calculi, opaque to THE "
        "typing, D5), else THE typing (_typed_section: a vector of the calculus' bundle, F25G T1 K-4)",
    ("central/calculus/bracket_calculus.py", "IntrinsicLDefinition._is_section", "type predicate"):
        "delegates to BracketCalculus.is_section",
    ("central/tangent/cartan.py", "_is_section_combination", "type predicate"):
        "T1-M2 (extensionality strip in prove_with_bracket_identities, citation with unreplayed requirements): "
        "not lane Y's file — listed for its owner",
    ("packages/generalized/r_twisted.py", "TildeContractionAsEvalDefinition._is_contraction_vector", "type predicate"):
        "the tilde calculus' own multivector degree (_tilde_multivector_degree): that calculus is opaque to THE typing (D5)",
    ("packages/metric_affine/modified.py", "_is_section_value", "type predicate"):
        "T1-S1 CANDIDATE (a protocol attribute read): lane U's trust ratchet covers it",
    # symmetric reorders and declared swap AXIOMS of the rule families (F2B T1: 4 family rules decide their
    # symmetry themselves, CANDIDATE, forwarded to their owners; none drops an operand)
    ("central/algebroid/rules.py", "MetricSymmetryDefinition", "symmetry rule"): _SYM,
    ("packages/generalized/bourbaki_structure.py", "BMetricSymmetryDefinition", "symmetry rule"): _SYM,
    ("packages/metric_affine/metric.py", "MetricValueSymmetryDefinition", "symmetry rule"): _SYM,
    ("central/algebroid/declarations.py", "SymmetricPartDeclaration", "symmetry rule"): _AXIOM + " (T2a S3, lane R)",
    ("packages/generalized/bourbaki_exact.py", "SymPartChiSwapDeclaration", "symmetry rule"): _AXIOM,
    ("packages/generalized/courant_axioms.py", "SkewSwapCompositeDefinition", "symmetry rule"): _AXIOM,
    ("packages/drinfeld/tilde_calculus.py", "FIPairingSwapConsequence", "symmetry rule"):
        "K-SAG F26 B03: cites the pairing-swap record DERIVED at the site from the declared FI (its chain "
        "replays, the FI declaration is its requirement); fires only on a typed_site; no slot-symmetry decision",
    ("proof/diagnostic_rules.py", "_is_derivation_combination", "type predicate"):
        "a DIAGNOSTIC hint for a failed proof (no rewrite, no verdict)",
}


def _library_sites():
    out = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        if rel.startswith(EXEMPT_DIRS):
            continue
        out.extend(typing_sites(path.read_text(encoding="utf-8"), rel))
    return out


def test_every_type_predicate_and_symmetry_rule_asks_a_source_or_is_listed():
    unasked = {key for key, asks in _library_sites() if not asks}
    assert unasked == set(ALLOWED), (sorted(unasked - set(ALLOWED)), sorted(set(ALLOWED) - unasked))


def test_every_listed_site_has_a_reason():
    assert all(isinstance(r, str) and len(r) > 20 for r in ALLOWED.values())


def test_the_scan_sees_the_sources_users():
    asks = {key for key, a in _library_sites() if a}
    for site in (("central/tangent/lie_bracket.py", "BracketOrientationDefinition", "symmetry rule"),
                 ("central/algebroid/declarations.py", "AntisymmetryDeclaration", "symmetry rule"),
                 ("packages/poisson/core.py", "SharpVF.value_kind", "value_kind protocol")):
        assert site in asks, site


_SYNTHETIC = """
class FooOrientationDefinition:
    def matches(self, expr):
        return expr.a == expr.b

    def rewrite(self, expr):
        return 0


def is_section_like(x):
    return getattr(x, "section", False)


class Node:
    def value_kind(self, registry=None):
        return "vector"
"""


def test_wrong_fix_a_local_judgment_is_red():
    sites = dict(typing_sites(_SYNTHETIC, "synthetic.py"))
    assert {k[1] for k, a in sites.items() if not a} == {"FooOrientationDefinition", "is_section_like", "Node.value_kind"}


# ------------------------------------------------------------------ #
# behaviour: one source each                                         #
# ------------------------------------------------------------------ #


def test_the_vector_field_slot_reads_the_one_judgment(monkeypatch):
    from jacopy.central.objects import vector_fields
    from jacopy.proof.kernel import extensionality as K

    (X,) = vector_fields("X")
    assert K.typed_value(X, "vector_field", None) and K.typed_value(X, "tangent", None)
    monkeypatch.setattr(K, "is_tangent_vector_field", lambda V, registry=None: False)
    assert not K.typed_value(X, "vector_field", None) and not K.typed_value(X, "tangent", None)


def test_the_evaluation_typing_is_kind_of(monkeypatch):
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.objects import kind as KD
    from jacopy.core.multi_eval import MultiEval
    from jacopy.proof.kernel import extensionality as K

    (w,) = forms("w", degree=2)
    X, Y = vector_fields("X Y")
    node = MultiEval(w, X, Y)
    assert K.typed_value(node, "function", None)
    monkeypatch.setattr(KD, "_kind_of_multi_eval", lambda expr, registry: KD.UNKNOWN)
    assert not K.typed_value(node, "function", None)


def test_the_leibniz_certificate_asks_the_derivation_judgment_first(monkeypatch):
    from jacopy.algebra.commutator import is_certified_derivation
    from jacopy.central.objects import vector_fields
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.expr import Integer, Power
    from jacopy.proof.kernel import extensionality as K

    (X,) = vector_fields("X")
    assert is_certified_derivation(CARTAN_TM.lie(X))
    U = Power(Integer(0), Integer(-1))
    assert not is_certified_derivation(CARTAN_TM.lie(U))  # T2a S1: an untyped parameter
    calls = []
    real = K.derivation_signature
    monkeypatch.setattr(K, "derivation_signature", lambda op, reg=None: calls.append(op) or real(op, reg))
    is_certified_derivation(CARTAN_TM.lie(X))
    assert calls, "is_certified_derivation must ask derivation_signature"


def test_the_lie_derivative_direction_is_typed_like_the_interior_vector(monkeypatch):
    # K-SAG F25-R: kind_of types L_u's DIRECTION as it types ι_u's vector (a
    # section of the calculus' bundle); the magic formula asks that one typing
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.objects import kind as K
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition
    from jacopy.central.tangent.exterior import CARTAN_TM

    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    (u,) = algebroid("E").sections("u")
    assert K.kind_of(Act(CARTAN_TM.lie(u), a)).kind == "mismatch"
    assert K.kind_of(Act(Interior(u), a)).kind == "mismatch"
    assert K.kind_of(Act(CARTAN_TM.lie(X), a)).kind == "form"
    magic = MagicFormulaDefinition()
    assert not magic.matches(Act(CARTAN_TM.lie(u), a)) and magic.matches(Act(CARTAN_TM.lie(X), a))
    monkeypatch.setattr(K, "_is_tangent_bundle", lambda b: True)  # wrong fix: the direction's bundle unread
    # ... by both readings of it: the direction test and the unification of the direction with
    # the calculus' bundle (K-SAG F25-5 B, KS-9), which now sees an E-section direction too
    monkeypatch.setattr(K, "_unify_bundles", lambda bundles: (True, None))
    assert K.kind_of(Act(CARTAN_TM.lie(u), a)).kind == "form" and magic.matches(Act(CARTAN_TM.lie(u), a))
