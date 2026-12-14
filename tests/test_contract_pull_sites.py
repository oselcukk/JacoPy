"""Ratchet: the slot table of the scalar pull-out sites (F25G T1 R-6; the K1 K-1 blind spot).

A rule that pulls a factor out of a slot asks THE pull-out judgment
(:func:`jacopy.central.calculus.scalars.is_pullable_scalar` /
:func:`~jacopy.central.calculus.scalars.scalar_split`): a zero factor stays in
the slot, where THE typed zero judgment decides, and a function passes only
behind values. The zero-admitting CLASSIFICATION
:func:`~jacopy.central.calculus.scalars.is_scalar_function` ("is this a
function at all?") is no pull-out: every read of it in the library (a call or
a reference, through any alias, in any function) is listed below with what it
decides. The K1 K-1 site
(``C3IdentityDeclaration._split``: ``while rest and is_scalar_function(rest[0])``,
pulling a numeral 0 out of ``[x, 0·R]``) is the shape this ratchet catches;
its synthetic twin is the wrong-fix test.
"""

from __future__ import annotations

import ast
import pathlib

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent

_TEST = "a function TEST of an operand (the site rewrites the node; no factor leaves a slot as a coefficient)"
#: (file, Class.method) -> what the classification decides there
ALLOWED_CLASSIFICATIONS = {
    ("central/algebroid/rules.py", "CoboundaryLinearityDefinition._scalar_leibniz_split"):
        "the Leibniz case D(f·g): the head is pulled by is_pullable_scalar, the rest is only TESTED to be a function",
    ("central/calculus/bracket_calculus.py", "IntrinsicLDefinition._matches_shape"): "L_X f = ρ(X)(f): " + _TEST,
    ("central/calculus/bracket_calculus.py", "IntrinsicLDefinition.rewrite"): "the same test as its matches: " + _TEST,
    ("central/calculus/indexed_rules.py", "IndexedSumLinearityDefinition._scalar"):
        "linearity of a FINITE SUM Σ_s (c·B_s) = c·Σ_s B_s: true for every factor, a zero included (no slot)",
    ("central/tangent/definitions.py", "CovariantScalarActionDefinition._matches_shape"): "∇_X f = X(f): " + _TEST,
    ("central/tangent/lie_bracket.py", "ScalarActAsMultiplicationDefinition._matches_shape"): "s(x) = s·x: " + _TEST,
    ("packages/generalized/courant_axioms.py", "DLeibnizDefinition._split"):
        "D(f·g): the head is pulled by is_pullable_scalar, the rest is only TESTED to be a function",
    ("packages/generalized/exact_locality_projector.py", "ProjectorAbsorbsExactFormsDefinition._matches_shape"): _TEST,
    ("packages/generalized/r_twisted.py", "TildeContractionAsEvalDefinition._matches_shape"): _TEST,
    ("packages/metric_affine/e_connection.py", "EConnectionScalarActionDefinition._matches_shape"): "∇_u f = ρ(u)(f): " + _TEST,
    ("packages/metric_affine/modified.py", "CoframeRecombinationDefinition._split"): _TEST,
    ("packages/poisson/core.py", "HamiltonianActionDefinition._matches_shape"): "X_f(g): " + _TEST,
    ("packages/poisson/core.py", "SharpActionDefinition._matches_shape"): "π♯(α)(g): " + _TEST,
    ("packages/poisson/nambu.py", "NambuSharpActionDefinition._matches_shape"): _TEST,
    ("packages/poisson/nambu.py", "NambuFIDeclaration._split"): _TEST,
    ("packages/poisson/tilde.py", "LieDCommutationDefinition._matches_shape"): _TEST,
    # outside rule classes (F25G3 K4X-G A-4: the scanner now reads every function of the library)
    ("algorithms/factor_terms.py", "collect_pairings"):
        "folds a coefficient INTO the varying slot (s·⟨α,V⟩ = ⟨α,s·V⟩, C∞-linearity, a zero included): "
        "nothing leaves a slot, the slot's own typed judgment decides",
    ("algorithms/product_rule.py", "_expand_act"):
        "s(x) = s·x for a function in OPERATOR position: the operator becomes the coefficient it already is, "
        "and the Product's typed zero judgment decides a zero; no factor leaves a slot",
    ("central/calculus/bracket_calculus.py", "BracketCalculus.is_section_valued"):
        "a TYPE reading: f·Y is a section when its one non-function factor is; nothing is rewritten",
    ("central/calculus/bracket_calculus.py", "LieDerivative.splits_over_product"):
        "a permission test for the Leibniz split of L_X over a product of functions and forms; no slot",
    ("central/tangent/schouten.py", "multivector_degree"): "a degree READING: a function is a 0-vector",
    ("core/multi_eval.py", "_is_scalar"):
        "a TYPE reading of a composite head's coefficients (head signature / alternation); nothing is rewritten",
    ("core/multi_eval.py", "_maybe_scalar"):
        "the registry-free fallback of the same head reading (could this be a coefficient?); nothing is rewritten",
    ("packages/generalized/dorfman_axioms.py", "prove_dorfman_c2_redundant._unopened"):
        "PROPOSES a [C'3] instance [u, f·w] for the search; the instance is proved by the kernel before use",
    ("packages/generalized/r_twisted.py", "_tilde_multivector_degree"):
        "a degree READING: function factors add degree 0",
    ("packages/metric_affine/modified.py", "_LinearityCertifier._scalar"):
        "a tensoriality certificate (a function is a tensor field); it certifies, it pulls nothing",
}


_NAME = "is_scalar_function"


def _classifications(sources):
    """(file, qualified name of the enclosing function) of every READ of the classification anywhere in the
    library: a call or a reference (passed as a value), through any alias (``import … as``) or attribute
    (``scalars.is_scalar_function``), in any function, method or nested function (F25G3 K4X-G A-4: the
    first version read only direct calls in direct methods of rule-named classes)."""
    found = set()
    for rel, text in sources:
        tree = ast.parse(text)
        aliases = {_NAME} | {a.asname for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                             for a in n.names if a.name == _NAME and a.asname}

        def visit(node, qual):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    visit(ch, qual + [ch.name])
                    continue
                if (isinstance(ch, ast.Name) and ch.id in aliases and isinstance(ch.ctx, ast.Load)) or (
                        isinstance(ch, ast.Attribute) and ch.attr == _NAME):
                    found.add((rel, ".".join(qual) or "<module>"))
                visit(ch, qual)

        visit(tree, [])
    return found


def _library():
    return [(str(p.relative_to(ROOT)), p.read_text(encoding="utf-8")) for p in sorted(ROOT.rglob("*.py"))]


def test_every_function_test_in_a_rule_is_listed():
    found = _classifications(_library())
    assert found - set(ALLOWED_CLASSIFICATIONS) == set(), "a rule asks the zero-admitting classification: list it or pull with is_pullable_scalar"
    assert set(ALLOWED_CLASSIFICATIONS) - found == set(), "stale allowance"


def test_every_listed_site_has_a_reason():
    assert all(isinstance(r, str) and len(r) > 20 for r in ALLOWED_CLASSIFICATIONS.values())


def test_wrong_fix_the_k1_k1_pull_loop_is_seen():
    src = '''
class C3Like(Definition):
    def _split(self, slot):
        rest = list(slot.children)
        while rest and is_scalar_function(rest[0], self._registry):
            rest.pop(0)
'''
    assert _classifications([("synthetic.py", src)]) == {("synthetic.py", "C3Like._split")}


def test_wrong_fix_other_spellings_are_seen():
    """A-4: an alias, an attribute call, a reference passed as a value, a plain helper class, a nested
    function and a module-level read are sites too; an import alone is not."""
    src = '''
from jacopy.central.calculus import scalars
from jacopy.central.calculus.scalars import is_scalar_function as isf

class Certifier:
    def _scalar(self, e):
        return isf(e, self._reg)

def via_attribute(e, reg):
    return scalars.is_scalar_function(e, reg)

def as_a_value(xs, reg):
    return [x for x in filter(lambda x: is_scalar_function(x, reg), xs)]

def outer(xs):
    def inner(x):
        return is_scalar_function(x, None)
    return inner

KEY = is_scalar_function
'''
    assert _classifications([("s.py", src)]) == {
        ("s.py", "Certifier._scalar"), ("s.py", "via_attribute"), ("s.py", "as_a_value"),
        ("s.py", "outer.inner"), ("s.py", "<module>")}
    assert _classifications([("i.py", "from jacopy.central.calculus.scalars import is_scalar_function\n")]) == set()
