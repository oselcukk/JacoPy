"""Ratchet: the slot table of the scalar pull-out sites (F25G T1 R-6; the K1 K-1 blind spot).

A rule that pulls a factor out of a slot asks THE pull-out judgment
(:func:`jacopy.central.calculus.scalars.is_pullable_scalar` /
:func:`~jacopy.central.calculus.scalars.scalar_split`): a zero factor stays in
the slot, where THE typed zero judgment decides, and a function passes only
behind values. The zero-admitting CLASSIFICATION
:func:`~jacopy.central.calculus.scalars.is_scalar_function` ("is this a
function at all?") is no pull-out: every call of it inside a rule class is
listed below with what it decides. The K1 K-1 site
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
}


def _rule_class(c: ast.ClassDef) -> bool:
    names = [getattr(b, "id", getattr(b, "attr", "")) for b in c.bases]
    return any("Definition" in n or "Declaration" in n or n == "_BilinearSlots" for n in names)


def _classifications(sources):
    found = set()
    for rel, text in sources:
        tree = ast.parse(text)
        for c in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and _rule_class(n)]:
            for f in [n for n in c.body if isinstance(n, ast.FunctionDef)]:
                for call in [n for n in ast.walk(f) if isinstance(n, ast.Call)]:
                    name = getattr(call.func, "id", getattr(call.func, "attr", ""))
                    if name == "is_scalar_function":
                        found.add((rel, f"{c.name}.{f.name}"))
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
