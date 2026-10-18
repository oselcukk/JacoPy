"""The typed zero invariant (K-SAG MERGE2), as an AST ratchet.

Dropping a term or an operand because a NUMERIC ZERO stands next to it --
``0·x → 0``, ``[u, 0] → 0``, ``x − x → 0`` -- is a decision about ``x``:
``0·0^(−1)`` is not 0, ``[0^(−1), 0]_E`` is not 0, ``0·⟨α, β⟩`` for two
1-forms is not a typed zero. The library makes that decision in ONE place,
the typed zero judgment of the kernel
(``jacopy.proof.kernel.extensionality``: ``structurally_zero``,
``zero_by_linearity``, ``zero_node``, ``multilinear_zero``,
``typed_value``, and its registry-free definedness test ``is_defined``),
reached from the algorithms through ``algorithms.simplify.is_zero_product``
/ ``absorb_zero_products``.

The scan below finds every zero-drop site of the library -- a branch on a
numeric-zero test that returns 0 or ``continue``s, a comprehension filter
on a numeric-zero test, a rule whose ``matches`` tests an operand against
0 and whose ``rewrite`` returns 0 -- and requires each to ask the judgment
(in the branch itself, or through a method of its class that does, or in
the ``matches`` of the rule whose ``rewrite`` it is) or to be listed below
with its reason: a two-way ratchet (a new unlisted site fails; a listed
site that disappears must leave the list). ``display/`` (rendering, never
a decision) and ``oracle/`` (numeric SymPy model values, not expression
terms) are out of scope.

Like the trust ratchet (``test_contract_trust_invariant.py``) this guards
the library against ACCIDENTAL regressions; it is not a defence against
deliberately obfuscated spellings.
"""

from __future__ import annotations

import ast
import pathlib

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent
EXEMPT_DIRS = {
    "display/": "rendering only: a printed form never decides an identity",
    "oracle/": "numeric model values (SymPy), not expression terms of a proof",
}

JUDGMENT = frozenset({
    "structurally_zero", "is_zero_product", "absorb_zero_products", "zero_by_linearity", "zero_node",
    "multilinear_zero", "typed_value", "is_defined", "_is_defined",
})


def _is_zero(n):
    if isinstance(n, ast.Constant) and n.value == 0 and not isinstance(n.value, bool):
        return True
    if isinstance(n, ast.Name) and n.id in ("Zero", "zero"):
        return True
    if isinstance(n, ast.Call) and _name(n.func) in ("Integer", "_Int", "Fraction") and len(n.args) == 1:
        return _is_zero(n.args[0])
    return False


def _name(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _zero_test(t):
    for n in ast.walk(t):
        if isinstance(n, ast.Compare) and any(isinstance(o, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)) for o in n.ops):
            if any(_is_zero(x) for x in [n.left, *n.comparators]):
                return True
        if isinstance(n, ast.Call) and _name(n.func) == "_is_integer_value" and len(n.args) == 2 and _is_zero(n.args[1]):
            return True
    return False


def _drops(body):
    """the branch drops: one of its top-level statements is ``continue`` or
    returns the numeral zero"""
    return any(isinstance(st, ast.Continue)
               or (isinstance(st, ast.Return) and st.value is not None and _is_zero(st.value)) for st in body)


def _calls(node):
    return {_name(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}


def zero_drop_sites(source, rel):
    """(key, judged) for every zero-drop site of a module's source."""
    tree = ast.parse(source)
    out = []
    counts = {}

    def add(scope, kind, judged):
        base = (rel, scope, kind)
        n = counts.get(base, 0)
        counts[base] = n + 1
        out.append(((rel, scope, kind if n == 0 else f"{kind} #{n + 1}"), judged))

    def judging_methods(cls):
        meths = {f.name: f for f in cls.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}
        judging = {m for m, f in meths.items() if _calls(f) & JUDGMENT}
        changed = True
        while changed:
            changed = False
            for m, f in meths.items():
                if m not in judging and _calls(f) & judging:
                    judging.add(m)
                    changed = True
        return judging

    def visit(node, scope, judging, judged_rule=False):
        for ch in ast.iter_child_nodes(node):
            sc, jd, jr = scope, judging, judged_rule
            if isinstance(ch, ast.ClassDef):
                sc, jd = scope + [ch.name], judging_methods(ch)
                ms = {f.name: f for f in ch.body if isinstance(f, ast.FunctionDef)}
                # a rewrite runs only on a node its matches accepted
                jr = "matches" in ms and bool(_calls(ms["matches"]) & (JUDGMENT | jd))
                meths = {f.name: f for f in ch.body if isinstance(f, ast.FunctionDef)}
                if "matches" in meths and "rewrite" in meths and _zero_test(meths["matches"]):
                    rw = meths["rewrite"]
                    if any(isinstance(r, ast.Return) and r.value is not None and _is_zero(r.value) for r in ast.walk(rw)):
                        add(".".join(sc), "rule: matches a zero operand, rewrites to 0",
                            bool(_calls(meths["matches"]) & (JUDGMENT | jd)))
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sc = scope + [ch.name]
                jr = judged_rule and ch.name == "rewrite"
            j = JUDGMENT | judging
            if judged_rule and isinstance(node, ast.FunctionDef) and node.name == "rewrite":
                pass
            in_rw = judged_rule and scope and scope[-1] == "rewrite"
            if isinstance(ch, ast.If) and _zero_test(ch.test) and _drops(ch.body):
                add(".".join(scope), "drop: " + ast.unparse(ch.test), in_rw or bool(_calls(ch) & j))
            elif isinstance(ch, ast.IfExp) and _zero_test(ch.test) and _is_zero(ch.body):
                add(".".join(scope), "drop: " + ast.unparse(ch.test), in_rw or bool(_calls(ch) & j))
            elif isinstance(ch, ast.comprehension):
                for t in ch.ifs:
                    if _zero_test(t):
                        add(".".join(scope), "filter: " + ast.unparse(t), bool(_calls(t) & j))
            visit(ch, sc, jd, jr)

    visit(tree, [], frozenset())
    return out


_SINGLE = "a map of ONE operand applied to the numeral 0: nothing but the numeral is dropped (linear map of 0)"
_CITE = "skips a citation candidate whose side normalizes to 0: no expression is rewritten"
_DEGREE = "an integer DEGREE test, not a zero operand"
_KEPT = "the zero is KEPT (as the coefficient 0 / a factor 0) for the typed zero judgment, not dropped"
_NUMERAL = "drops numeral zero terms only (the numeral 0 is the zero of every slot)"

#: zero-drop sites that do not ask the judgment, each with its reason
ALLOWED_ZERO_DROPS = {
    ("algebra/derivation.py", "degree_of", "filter: c != Integer(0)"):
        "reads a degree: a numeral 0 term has every degree and is skipped when computing it (no rewrite)",
    ("algorithms/canonicalize.py", "_combine_coeff", "drop: coeff == 0"):
        "called by like_terms_sum with a non-zero coefficient only (the zero case is decided there)",
    ("algorithms/canonicalize.py", "like_terms_sum", "drop: coeff == 0 and core != One"): _KEPT,
    ("algorithms/normalize_alternating.py", "_normalize_wedge", "drop: c == Integer(0)"): _KEPT,
    ("central/algebroid/operators.py", "MappedSectionLinearityDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE,
    ("central/algebroid/operators.py", "MappedSectionLinearityDefinition.rewrite", "drop: sec == Integer(0)"): _SINGLE,
    ("central/algebroid/rules.py", "AnchorLinearityDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (ρ(0))",
    ("central/algebroid/rules.py", "AnchorLinearityDefinition.rewrite", "drop: sec == Integer(0)"): _SINGLE + " (ρ(0))",
    ("central/algebroid/rules.py", "MetricSharpLinearityDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (g⁻¹(0))",
    ("central/algebroid/rules.py", "MetricSharpLinearityDefinition.rewrite", "drop: form == Integer(0)"): _SINGLE + " (g⁻¹(0))",
    ("central/calculus/bracket_calculus.py", "HeadScalarDefinition._split", "drop: c == Integer(0)"): _KEPT,
    ("central/calculus/interior_rules.py", "InteriorVectorLinearityDefinition._split",
     "filter: c != Integer(0) and is_scalar_function(c, self._registry)"):
        _KEPT + " (a numeral 0 is never pulled out of the vector slot as a scalar)",
    ("central/calculus/indexed_rules.py", "IndexedSumLinearityDefinition", "rule: matches a zero operand, rewrites to 0"):
        "Σ_a 0 = 0: the body is the numeral 0, only the binder is dropped",
    ("central/calculus/indexed_rules.py", "IndexedSumLinearityDefinition.rewrite", "drop: body == Integer(0)"):
        "Σ_a 0 = 0: the body is the numeral 0, only the binder is dropped",
    ("central/calculus/slot_rules.py", "TrivialZeroSumDefinition", "rule: matches a zero operand, rewrites to 0"):
        _NUMERAL + ": a sum of numeral zeros (up to Neg)",
    ("central/objects/endomorphism.py", "EndoLinearityDefinition.rewrite", "drop: arg == Integer(0)"): _SINGLE + " (A(0))",
    ("central/tangent/schouten.py", "_sn_expand", "drop: m_a == 0 and m_b == 0"): _DEGREE + " ([f, g]_SN = 0 for 0-vectors)",
    ("core/expr.py", "Sum.make", "filter: not _is_integer_value(x, 0)"): _NUMERAL,
    ("core/expr.py", "Product.make", "filter: not _is_integer_value(x, 0) and (not _is_integer_value(x, 1))"):
        _KEPT + " (the leading 0 of 0·(the other factors))",
    ("core/symbolic_degree.py", "Degree.__init__", "filter: c != 0"): "integer coefficients of a degree polynomial, not expression terms",
    ("core/wedge.py", "Wedge.make", "filter: not _is_integer_value(x, 0) and (not _is_integer_value(x, 1))"):
        _KEPT + " (the leading 0 of 0·(the other factors))",
    ("packages/drinfeld/abstract_double.py", "prove_abstract_double_jacobi_form", "drop: lhs_nf == Integer(0)"): _CITE,
    ("packages/drinfeld/poisson_bialgebroid.py", "_cite_compat_instances", "drop: lifted == Integer(0)"): _CITE,
    ("packages/drinfeld/poisson_bialgebroid.py", "_cite_compat_instances", "drop: lifted == Integer(0) #2"): _CITE,
    ("packages/drinfeld/poisson_bialgebroid.py", "_cite_compat_instances", "drop: lifted == Integer(0) #3"): _CITE,
    ("packages/drinfeld/roytenberg.py", "SharpSlotWedgeNormalizeDefinition.rewrite", "drop: norm == Integer(0)"):
        _SINGLE + " (the sharp of a wedge the alternation judgment found to be 0)",
    ("packages/drinfeld/tilde_calculus.py", "_cite_fi_instances", "drop: lifted == Integer(0)"): _CITE,
    ("packages/generalized/bourbaki_precalculus.py", "BDFirstOrderDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (d(0))",
    ("packages/generalized/bourbaki_precalculus.py", "BDFirstOrderDefinition.rewrite", "drop: r == Integer(0)"): _SINGLE + " (d(0))",
    ("packages/generalized/bourbaki_severa.py", "SplitLinearityDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (φ(0), χ(0))",
    ("packages/generalized/bourbaki_severa.py", "SplitLinearityDefinition.rewrite", "drop: s == Integer(0)"): _SINGLE + " (φ(0), χ(0))",
    ("packages/generalized/bourbaki_structure.py", "BDopFirstOrderDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (𝔻(0))",
    ("packages/generalized/bourbaki_structure.py", "BDopFirstOrderDefinition.rewrite", "drop: r == Integer(0)"): _SINGLE + " (𝔻(0))",
    ("packages/generalized/bourbaki_structure.py", "prove_left_leibniz_bourbaki", "filter: c != 0"):
        "integer coefficients of a certificate (Python numbers), not expression terms",
    ("packages/generalized/general_twist.py", "PsiLinearityDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (Ψ(0))",
    ("packages/generalized/general_twist.py", "PsiLinearityDefinition.rewrite", "drop: s == Integer(0)"): _SINGLE + " (Ψ(0))",
    ("packages/metric_affine/component_workflow.py", "ComponentInput.set_pi", "drop: v == Integer(0)"):
        "a numeric component input: −0 is stored as 0 (no expression is dropped)",
    ("packages/metric_affine/modified.py", "_LinearityCertifier._slots_degree", "drop: sum(degs) == 0"): _DEGREE,
    ("packages/metric_affine/modified.py", "_LinearityCertifier._slots_degree", "filter: d == 0"): _DEGREE,
    ("packages/metric_affine/modified.py", "_LinearityCertifier.product_degree", "drop: sum(degs) == 0"): _DEGREE,
    ("packages/metric_affine/modified.py", "_LinearityCertifier._act_degree", "drop: sum(d_ops) + d_arg == 0"): _DEGREE,
    ("packages/poisson/koszul_forms.py", "koszul_bracket", "drop: leg == Integer(0)"):
        "skips the 1-form degree guard for a numeral 0 leg (kept in the bracket), no drop",
    ("packages/poisson/koszul_forms.py", "SharpVFLinearityDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (π♯(0))",
    ("packages/poisson/koszul_forms.py", "SharpVFLinearityDefinition.rewrite", "drop: a == Integer(0)"): _SINGLE + " (π♯(0))",
    ("packages/poisson/koszul_jacobi.py", "_seed_records", "drop: nf == Integer(0)"): _CITE,
    ("packages/poisson/koszul_jacobi.py", "koszul_jacobi_certificate", "filter: c != 0"):
        "rational coefficients of a linear certificate (Fractions), not expression terms",
    ("packages/poisson/nambu.py", "NambuSharpLinearityDefinition", "rule: matches a zero operand, rewrites to 0"): _SINGLE + " (Π♯(0))",
    ("packages/poisson/nambu.py", "NambuSharpLinearityDefinition.rewrite", "drop: a == Integer(0)"): _SINGLE + " (Π♯(0))",
    ("packages/poisson/symplectic.py", "_cite_closedness_instances", "drop: lhs == Integer(0)"): _CITE,
    ("packages/poisson/tilde.py", "_cite_sn_general_instances", "drop: N == Integer(0)"): _CITE,
    ("packages/poisson/tilde.py", "_cite_sn_general_instances", "drop: lhs == Integer(0) or lhs in seen"): _CITE,
    ("proof/kernel/extensionality.py", "function_probe_conditions", "drop: isinstance(prop, Graded) and prop.degree == 0"): _DEGREE,
    ("proof/kernel/extensionality.py", "_of_bundle", "filter: not _function_value(x, reg) and (not (type(x) is Integer and x.value == 0))"):
        "the judgment itself: a numeral 0 lives in every bundle",
    ("proof/theorems.py", "TheoremDefinition._term_count", "drop: expr == Integer(0)"): "counts terms (no rewrite)",
    ("proof/theorems.py", "TheoremDefinition.rewrite", "drop: piece == Integer(0)"):
        _NUMERAL + ": a numeral 0 side of a modulo citation contributes no summand",
    ("proof/validity.py", "_is_positive_form", "drop: k.kind in ('function', 'zero') and k.concrete_degree == 0"): _DEGREE,
    ("research/block_matrix.py", "Operator.__call__", "drop: x == Integer(0)"):
        _SINGLE + " (a research block operator applied to 0)",
}


def _library_sites():
    out = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        if rel.startswith(tuple(EXEMPT_DIRS)):
            continue
        out.extend(zero_drop_sites(path.read_text(encoding="utf-8"), rel))
    return out


def test_every_zero_drop_asks_the_typed_zero_judgment_or_is_listed():
    unjudged = {key for key, judged in _library_sites() if not judged}
    allowed = set(ALLOWED_ZERO_DROPS)
    assert unjudged == allowed, (sorted(unjudged - allowed), sorted(allowed - unjudged))


def test_every_listed_site_has_a_reason():
    assert all(isinstance(r, str) and len(r) > 20 for r in ALLOWED_ZERO_DROPS.values())


def test_the_judged_sites_exist():
    # the scan sees the judged sites too (a scanner that saw nothing would pass the ratchet)
    judged = {key for key, j in _library_sites() if j}
    for site in (("algorithms/product_rule.py", "_expand_act", "drop: isinstance(arg, Integer) and arg == Integer(0)"),
                 ("central/algebroid/rules.py", "BracketBilinearityDefinition", "rule: matches a zero operand, rewrites to 0"),
                 ("research/engine_assembly.py", "ZeroProductDefinition", "rule: matches a zero operand, rewrites to 0")):
        assert site in judged, site


_SYNTHETIC_DROP = """
from jacopy.core.expr import Integer, Zero


def collect(terms):
    out = []
    for coeff, core in terms:
        if coeff == 0:
            continue
        out.append(core)
    return out


def scale(coeff, x):
    if coeff == 0:
        return Zero
    return x


class ZeroSlot:
    def matches(self, expr):
        return expr.slot == Integer(0)

    def rewrite(self, expr):
        return Integer(0)
"""

_SYNTHETIC_JUDGED = """
from jacopy.core.expr import Integer
from jacopy.proof.kernel.extensionality import zero_by_linearity


def scale(coeff, x):
    if coeff == 0 and zero_by_linearity(coeff, "any", ((x, "any"),)):
        return Integer(0)
    return x


class ZeroSlot:
    def _zero(self, expr):
        return zero_by_linearity(expr.slot, "any", ((expr.other, "any"),))

    def matches(self, expr):
        return expr.slot == Integer(0) and self._zero(expr)

    def rewrite(self, expr):
        return Integer(0)
"""


def test_wrong_fix_a_new_shortcut_outside_the_list_is_red():
    # a module that drops on a zero coefficient without the judgment: every
    # site is reported unjudged, so the ratchet would fail on it
    sites = zero_drop_sites(_SYNTHETIC_DROP, "synthetic.py")
    assert {key for key, judged in sites if not judged} == {
        ("synthetic.py", "collect", "drop: coeff == 0"),
        ("synthetic.py", "scale", "drop: coeff == 0"),
        ("synthetic.py", "ZeroSlot", "rule: matches a zero operand, rewrites to 0"),
    }, sites
    # and the library ratchet would be red with such a module in the package
    unlisted = {key for key, judged in sites if not judged} - set(ALLOWED_ZERO_DROPS)
    assert len(unlisted) == 3


def test_the_same_shortcut_asking_the_judgment_passes():
    sites = zero_drop_sites(_SYNTHETIC_JUDGED, "synthetic.py")
    assert sites and all(judged for _, judged in sites), sites
