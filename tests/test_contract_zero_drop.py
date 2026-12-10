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
    "multilinear_zero", "typed_value", "typed_node", "is_defined", "_is_defined",
    # the repeated-item zero of a slot symmetry asks the judgment inside
    # (symmetry_canon.zero_admitted: defined and typed items; K-SAG F25)
    "zero_admitted", "canonical_slots", "canonicalize_by_symmetry", "apply_view",
})

#: the parameters a "what it asks" check never requires in a judgment call
#: (context, not an operand that is dropped)
_CONTEXT_PARAMS = frozenset({"self", "cls", "registry", "reg", "operator", "record", "sort", "strict"})


def _module_zero_aliases(tree):
    """module-level ``NAME = Integer(0)`` aliases (K2 K-1: ``ZERO = Integer(0)``)."""
    out = set()
    for st in tree.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            v = st.value
            if (isinstance(v, ast.Call) and _name(v.func) in ("Integer",) and len(v.args) == 1
                    and isinstance(v.args[0], ast.Constant) and v.args[0].value == 0):
                out.add(st.targets[0].id)
    return out


_ZERO_NAMES = {"Zero", "zero"}


#: boolean verdict attributes of a ProofResult (K-SAG F25 round 2): ``not res.closed`` drops nothing
_VERDICT_FLAGS = {"closed"}


def _is_zero(n):
    if isinstance(n, ast.Constant) and n.value == 0 and not isinstance(n.value, bool):
        return True
    if isinstance(n, ast.Name) and n.id in _ZERO_NAMES:
        return True
    if isinstance(n, ast.Call) and _name(n.func) in ("Integer", "_Int", "Fraction") and len(n.args) == 1:
        return _is_zero(n.args[0])
    return False


def _name(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _zero_test(t):
    """A numeric-zero test: ``== 0`` / ``is 0`` (a module alias included),
    ``x in (0, …)``, ``_is_integer_value(x, 0)``, a local ``_is_zero(x)`` /
    ``x.is_zero`` helper, or a truthiness test ``not x`` (K2 K-1)."""
    for n in ast.walk(t):
        if isinstance(n, ast.Compare):
            if any(isinstance(o, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)) for o in n.ops):
                if any(_is_zero(x) for x in [n.left, *n.comparators]):
                    return True
            if any(isinstance(o, (ast.In, ast.NotIn)) for o in n.ops):
                for c in n.comparators:
                    if isinstance(c, (ast.Tuple, ast.List, ast.Set)) and any(_is_zero(e) for e in c.elts):
                        return True
        if isinstance(n, ast.Call) and _name(n.func) == "_is_integer_value" and len(n.args) == 2 and _is_zero(n.args[1]):
            return True
        # THE expression identity (K-SAG F26 C, KC S-1): ``same_value(x, Integer(0))`` is ``x == 0``
        if isinstance(n, ast.Call) and _name(n.func) in ("same_value", "_same") and any(_is_zero(x) for x in n.args):
            return True
        if isinstance(n, ast.Call) and _name(n.func) in ("_is_zero", "is_zero"):
            return True
        if isinstance(n, ast.Attribute) and n.attr == "is_zero":
            return True
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not) and isinstance(n.operand, (ast.Name, ast.Attribute)):
            if isinstance(n.operand, ast.Attribute) and n.operand.attr in _VERDICT_FLAGS:
                continue  # a ProofResult's boolean verdict (``not res.closed``), not a numeric zero
            return True
    return False


def _returns(body):
    """every ``return`` in ``body`` at ANY depth (not inside a nested def / class / lambda)."""
    out, stack = [], list(body)
    while stack:
        st = stack.pop()
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(st, ast.Return):
            out.append(st)
        stack.extend(ast.iter_child_nodes(st))
    return out


def _drops(body, tested=frozenset()):
    """the branch drops: a top-level ``continue``, or a ``return`` at any
    depth of the numeral zero or of the very value the test found zero
    (``if _is_zero(a): return a`` drops the other operand)."""
    if any(isinstance(st, ast.Continue) for st in body):
        return True
    for r in _returns(body):
        v = r.value
        if isinstance(v, ast.IfExp):  # return 0 if <judgment> else … (K2 K-1)
            v = v.body
        if v is not None and (_is_zero(v) or (isinstance(v, ast.Name) and v.id in tested)):
            return True
    return False


def _calls(node):
    return {_name(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}


def _asked(node):
    """the names that occur in the ARGUMENTS of a judgment call under ``node``."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and _name(n.func) in JUDGMENT:
            for a in list(n.args) + [k.value for k in n.keywords]:
                out |= {x.id for x in ast.walk(a) if isinstance(x, ast.Name)}
    return out


def zero_drop_sites(source, rel):
    """(key, judged) for every zero-drop site of a module's source. A site
    whose branch asks the judgment itself is judged only when every
    operand of its function (a parameter other than the context ones) that
    the branch drops is an ARGUMENT of a judgment call there ("what it
    asks", K2 K-1: ``is_zero_product(op)`` dropping ``arg`` is not judged)."""
    tree = ast.parse(source)
    global _ZERO_NAMES
    saved = _ZERO_NAMES
    _ZERO_NAMES = {"Zero", "zero"} | _module_zero_aliases(tree)
    try:
        return _zero_drop_sites(tree, rel)
    finally:
        _ZERO_NAMES = saved


def _zero_drop_sites(tree, rel):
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

    def operands(fn):
        if fn is None:
            return set()
        args = fn.args
        names = [a.arg for a in args.posonlyargs + args.args]
        return {n for n in names if n not in _CONTEXT_PARAMS}

    def visit(node, scope, judging, judged_rule=False, fn=None):
        for ch in ast.iter_child_nodes(node):
            sc, jd, jr, f = scope, judging, judged_rule, fn
            if isinstance(ch, ast.ClassDef):
                sc, jd = scope + [ch.name], judging_methods(ch)
                ms = {f2.name: f2 for f2 in ch.body if isinstance(f2, ast.FunctionDef)}
                # the matching code: ``matches`` and the shape test it delegates to
                # (``_matches_shape``: positive typing asks typed_site after it, R-7)
                mfs = [m for n, m in ms.items() if n == "matches" or n.startswith("_matches_")]
                mcalls = set().union(*(_calls(m) for m in mfs)) if mfs else set()
                # a rewrite runs only on a node its matches accepted
                jr = "matches" in ms and bool(mcalls & (JUDGMENT | jd))
                if "matches" in ms and "rewrite" in ms and any(_zero_test(m) for m in mfs):
                    rw = ms["rewrite"]
                    if any(isinstance(r, ast.Return) and r.value is not None and _is_zero(r.value) for r in ast.walk(rw)):
                        add(".".join(sc), "rule: matches a zero operand, rewrites to 0",
                            bool(mcalls & (JUDGMENT | jd)))
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sc = scope + [ch.name]
                jr = judged_rule and ch.name == "rewrite"
                f = ch
            j = JUDGMENT | judging
            in_rw = judged_rule and scope and scope[-1] == "rewrite"
            if isinstance(ch, ast.If) and _zero_test(ch.test):
                tested = {n.id for n in ast.walk(ch.test) if isinstance(n, ast.Name)}
                if _drops(ch.body, tested):
                    here = _calls(ch) & JUDGMENT
                    judged = in_rw or bool(_calls(ch) & j)
                    if judged and here and not in_rw:
                        # "what it asks": the judgment in the branch must be
                        # asked about every operand of the function
                        missing = operands(fn) - _asked(ch)
                        judged = not missing
                    add(".".join(scope), "drop: " + ast.unparse(ch.test), judged)
            elif isinstance(ch, ast.IfExp) and _zero_test(ch.test) and _is_zero(ch.body):
                add(".".join(scope), "drop: " + ast.unparse(ch.test), in_rw or bool(_calls(ch) & j))
            elif isinstance(ch, ast.comprehension):
                for t in ch.ifs:
                    if _zero_test(t):
                        add(".".join(scope), "filter: " + ast.unparse(t), bool(_calls(t) & j))
            visit(ch, sc, jd, jr, f)

    visit(tree, [], frozenset())
    return out


_SINGLE = "a map of ONE operand applied to the numeral 0: nothing but the numeral is dropped (linear map of 0)"
_CITE = "skips a citation candidate whose side normalizes to 0: no expression is rewritten"
_DEGREE = "an integer DEGREE test, not a zero operand"
_KEPT = "the zero is KEPT (as the coefficient 0 / a factor 0) for the typed zero judgment, not dropped"
_NUMERAL = "drops numeral zero terms only (the numeral 0 is the zero of every slot)"

_EMPTY = "an EMPTY collection (no term / factor / candidate left): the empty sum is the numeral 0, no operand is dropped"
_NOT_ZERO = "a truthiness test that is not a numeric-zero test (a flag, a set, a list of offenders): nothing is dropped"
_RESEARCH = "research layer helper (K-SAG F2B K2 K-2: candidate, owner C/D, phase 3 principle scan); no ProofResult closes on it"

#: zero-drop sites that do not ask the judgment, each with its reason
ALLOWED_ZERO_DROPS = {
    # K-SAG F25 round 2 (lane P): the goal gate of an operator equation types the APPLIED sides; the numeral 0
    # (the zero operator) applied to a generator is the numeral 0 — nothing is dropped from a term
    # (K-SAG F26 C, KC S-1: the same test spelled with THE expression identity, never a caller's __eq__)
    ("proof/result.py", "goal_gate", "drop: _same(side, Integer(0))"): _NUMERAL + " (the zero operator's applied value)",
    ("algorithms/canonicalize.py", "_merge_scalar_powers.flush", "drop: e == 0"):
        "an EXPONENT sum of 0 (b^m * b^(-m) = b^0 = 1 for a value b every factor of which is_value admits): "
        "no zero operand is dropped (K-SAG F25-5 P)",
    ("core/numeral.py", "numeral_value", "drop: not expanded"):
        _NOT_ZERO + " (the work list of THE numeral reading: a node seen the first time is expanded)",
    ("core/numeral.py", "exact_root.iroot", "drop: n in (0, 1)"):
        _NUMERAL + " (the integer root of 0 or 1 is itself: the base case of the exact root)",
    ("core/numeral.py", "numeral_bounds", "drop: not expanded"):
        _NOT_ZERO + " (the work list of the interval arithmetic: a node seen the first time is expanded)",
    ("core/numeral.py", "numeral_bounds", "drop: q % 2 == 0 and blo < 0"):
        _NOT_ZERO + " (an even root of an interval reaching below 0 has no bounds: nothing is said, nothing dropped)",
    ("proof/result.py", "with_incidents", "drop: not text or result.status not in ('RESIDUAL', 'BUDGET')"): _NOT_ZERO,
    ("proof/result.py", "_registry_of_requirements", "filter: f.declared and (not f.raw)"): _NOT_ZERO + " (fact flags)",
    # K-SAG F26 ratchet 3: Requirement.hypothesis is a bool property (does the requirement restrict its
    # variable, i.e. is its range not the unrestricted one); a requirement over the unrestricted range is
    # skipped as no hypothesis -- no operand, term or expression is dropped, the scan only answers yes/no
    ("proof/result.py", "_rests_on_an_index_hypothesis", "drop: not requirement.hypothesis"):
        _NOT_ZERO + " (Requirement.hypothesis: a requirement over the unrestricted range is no hypothesis)",
    # K-SAG F25 (lane Y): the scan now sees every depth, IfExp bodies, `not x`,
    # `x in (0, …)`, local `_is_zero` / `.is_zero`, module aliases, a returned
    # zero-tested variable, and asks WHAT the judgment is asked about
    ("algorithms/canonicalize.py", "_canon_power", "drop: base == Zero and n is not None and (n > 0)"):
        _NUMERAL + " (0^n = 0 for a positive rational n read by THE numeral reading)",
    ("algorithms/canonicalize.py", "_canon_power", "drop: base == Zero and n is None and _zero_power_admitted(exp, ev)"):
        _NUMERAL + " (0^e = 0 on the domain THE power judgment records, e > 0: admitted through admit, K2 K-1)",
    ("proof/expansion.py", "ExpansionEngine._firings", "drop: not admitted"):
        _NOT_ZERO + " (a rule whose declared requirements THE judgment refuses does not fire: no operand is "
        "dropped, the site stays as written)",
    ("algorithms/canonicalize.py", "like_terms_sum", "drop: coeff == 0"):
        "a cancelled core (coefficients summing to 0) is dropped only when THE value judgment (_cancels -> "
        "is_value: the prove gate admits x = x — defined, no mismatch anywhere below, no untyped contract node) "
        "says it is an element of a group (F25G T1 K-4); the function's parameter is the term list, not a dropped operand",
    ("algorithms/canonicalize.py", "like_terms_sum", "drop: not terms"): _EMPTY,
    ("algorithms/flatten.py", "_flatten_sum", "drop: not flat"): _EMPTY,
    ("algorithms/product_rule.py", "_expand_leibniz", "drop: not factors"): _EMPTY + " (D(1) of the empty product)",
    ("algorithms/simplify.py", "_absorb_inside", "drop: op == Integer(0)"):
        "asks zero_by_linearity about the zero operator AND its argument -- the two parts of the Act it drops "
        "(the function's parameter is the whole node)",
    ("algorithms/sort_product.py", "sort_product", "drop: not can_swap"): _NOT_ZERO + " (a swap the sign rule refuses)",
    ("proof/judgment.py", "_judge_commutes", "drop: not verdict.admits"):
        _NOT_ZERO + " (THE order judgment refused the swap: its verdict is returned, nothing is dropped)",
    ("central/algebroid/theorems.py", "_solve_identity_for", "drop: not rest"): _EMPTY,
    ("core/expr.py", "Product.make", "drop: any((_is_integer_value(x, 0) for x in flat))"):
        _KEPT + " (the numeral Zero only when every other factor is a numeral)",
    # (K-SAG F26 C, KC r3 M-2: the same site, its numeral test now THE question library_numeral)
    ("core/expr.py", "Product.make", "drop: not rest or all((library_numeral(x) for x in rest))"): _NUMERAL,
    ("core/expr.py", "Sum.make", "drop: not flat"): _EMPTY,
    ("central/objects/kind.py", "_merge", "filter: k.kind != 'zero' and (not k.zero)"):
        "TYPING, not a drop: the kind of a sum ignores its zero terms (their kind is that of the rest)",
    ("central/objects/kind.py", "_merge", "drop: not whole.known"):
        "TYPING, not a drop: a sum whose zero terms, read as terms of their kind, are ill-typed or untyped is "
        "that verdict (K-SAG F25-4 T5, F25G3 K3 S-1)",
    ("central/objects/signature.py", "_join", "drop: r.kind == 'zero' and (not r.zero)"):
        "TYPING: a join of signature cases, not a drop: the type of the bare numeral (a value of every space) "
        "gives way to the other case's type; no term is removed (K-SAG pilot P2, the shadow signature checker)",
    ("central/objects/signature.py", "_join", "drop: out.kind == 'zero' and (not out.zero)"):
        "TYPING: a join of signature cases, not a drop: the joined type so far is the bare numeral's, so the "
        "other case's type replaces it; no term is removed (K-SAG pilot P2, the shadow signature checker)",
    ("packages/generalized/exact_locality_projector.py", "_scale", "drop: x == Integer(0)"):
        "h·0 is the zero of the slot: the numeral zero section is kept as the numeral (nothing typed is dropped)",
    ("central/calculus/scalars.py", "scalar_split", "drop: not ok"):
        "not a drop: the ORDER test of the pull-out visits the pulled factors only (F25G K3 S-1)",
    ("central/objects/kind.py", "_zeroed", "drop: not k.known or k.kind == 'zero' or k.zero"):
        "TYPING, not a drop: THE zero of a computed type is that type marked zero; an unknown, a mismatch "
        "or an already-zero kind is returned as it is (K-SAG F25-5 Z, the single zero rule)",
    ("central/objects/kind.py", "_kind_of_act", "drop: not value.known"):
        "TYPING, not a drop: an unknown or ill-typed application is returned as it is, as _zeroed would "
        "return it (no zero is ever made of it); the early return only skips re-asking the operands",
    # (K-SAG F26 C, KC M-4: the branch typing moved to _act_value_of, _act_value is its one-rule wrapper)
    ("central/objects/kind.py", "_act_value_of", "drop: not ka.known"):
        "TYPING, not a drop: the zero operator 0(x) is THE zero only for a typed value x; an untyped or "
        "ill-typed argument keeps its own kind (MERGE-F25-6, the one zero rule: typing first)",
    ("central/objects/kind.py", "_kind_of_bracket", "drop: not k.known"):
        "TYPING, not a drop: an operand of unknown kind is not judged for the multivector bracket's slots (F25G)",
    ("core/symbolic_degree.py", "Degree.as_int", "drop: not self._terms"): "integer coefficients of a degree polynomial, not expression terms",
    ("core/wedge.py", "Wedge.make", "drop: any((_is_integer_value(x, 0) for x in flat))"):
        _KEPT + " (the numeral Zero only when no other factor, or only numerals, are left -- as Product.make)",
    ("core/wedge.py", "Wedge.make", "drop: not rest or all((library_numeral(x) for x in rest))"): _NUMERAL,
    ("core/wildcards.py", "binder_violation", "drop: not mentioned"): _NOT_ZERO,
    ("packages/generalized/bourbaki_structure.py", "prove_left_leibniz_bourbaki", "drop: not vec"): _NOT_ZERO + " (a certificate vector)",
    ("packages/generalized/courant_axioms.py", "_strip_generic_scalar_factor", "drop: not out"): _EMPTY,
    ("packages/generalized/courant_axioms.py", "prove_d_pairing_formula", "drop: not rest_terms"): _EMPTY,
    ("packages/metric_affine/component_workflow.py", "IndexedSumUnrollDefinition", "rule: matches a zero operand, rewrites to 0"):
        _EMPTY + " (an index range with no label: the unrolled sum is empty)",
    ("packages/metric_affine/component_workflow.py", "IndexedSumUnrollDefinition.rewrite", "drop: not terms"):
        _EMPTY + " (an index range with no label: the unrolled sum is empty)",
    ("packages/metric_affine/modified.py", "CoframeRecombinationDefinition._split", "drop: not rest"): _NOT_ZERO + " (a factor list)",
    ("packages/poisson/koszul_jacobi.py", "KoszulJacobiCertificate.combination", "drop: not self.terms"): _EMPTY,
    ("packages/poisson/tilde.py", "_cite_jacobi_instances", "drop: not d_lift"): _CITE,
    ("proof/diagnostic_rules.py", "symbol_vector_field", "drop: not offenders"): _NOT_ZERO + " (a diagnostic)",
    # K-SAG F26-MEK item 4, THE zero combination (jacopy.proof.zero_span): a reader and a linear solve
    ("proof/zero_span.py", "term_vector", "drop: library_numeral(e) and e == Integer(0)"):
        _NUMERAL + " (the library's numeral 0 contributes no term; a kept 0·u or any other zero node is read as a term)",
    ("proof/zero_span.py", "_clean", "filter: x != 0"):
        "rational coefficients of a term vector (Fractions), not expression terms: no operand is dropped",
    ("proof/zero_span.py", "SpanSolution.combination", "drop: not self.coefficients"): _EMPTY,
    ("proof/registry_facts.py", "requirement_records", "filter: not f.declared"): _NOT_ZERO,
    ("central/calculus/scalars.py", "scalar_split", "filter: not ok"):
        "the factors the pullability judgment refused (a zero among them) STAY in the slot: nothing is dropped",
    ("proof/strategies.py", "AgreementOnGenerators.prove", "filter: not is_zero and (not _is_derivation_expr(side, registry, self._algebra.generators))"):
        _NOT_ZERO + " (selects the side to name in an error message)",
    ("research/block_matrix.py", "BlockMatrix.apply", "filter: not op.is_zero"): _RESEARCH,
    ("research/block_matrix.py", "NegOperator.apply", "drop: out == Integer(0)"): _RESEARCH,
    ("research/block_matrix.py", "Operator.__neg__", "drop: self.is_zero"): _RESEARCH,
    ("research/block_matrix.py", "Operator.__rmul__", "drop: self.is_zero"): _RESEARCH,
    ("research/block_matrix.py", "ScaledOperator.apply", "drop: out == Integer(0)"): _RESEARCH,
    ("research/sections.py", "_neg", "drop: _is_zero(a)"): _RESEARCH,
    ("research/sections.py", "_scale", "drop: _is_zero(a)"): _RESEARCH,
    ("research/sections.py", "sum_components", "drop: not kept"): _RESEARCH,
    ("research/sections.py", "sum_components", "filter: not _is_zero(t)"): _RESEARCH,
    # (moved from algebra/derivation.py _degree_law: THE graded law of a compound, one source for the degree law
    # and the degree judge, K-SAG F26-T T0 gate r2 ruling 7)
    ("central/objects/kind.py", "compound_degree", "filter: c != Integer(0) and (not typed_zero(c))"):
        "reads a degree: a numeral 0 term, and a term THE typing (kind_of) types as a zero, has every degree and "
        "is skipped when computing it (no rewrite; lanes D and T5, MERGE-F25-5)",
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
    ("central/calculus/indexed_rules.py", "IndexedSumLinearityDefinition", "rule: matches a zero operand, rewrites to 0"):
        "Σ_a 0 = 0: the body is the numeral 0, only the binder is dropped",
    ("central/calculus/indexed_rules.py", "IndexedSumLinearityDefinition.rewrite", "drop: body == Integer(0)"):
        "Σ_a 0 = 0: the body is the numeral 0, only the binder is dropped",
    ("central/calculus/indexed_rules.py", "KroneckerDeltaValueDefinition._value",
     "drop: not up.is_position and (not low.is_position) and _bound_apart(up, low)"):
        "δ^a_b = 0 for two names bound over disjoint ranges of positions: the VALUE of the delta, read from its "
        "two labels (the test asks whether a label is a position; no term beside a numeric zero is dropped)",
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
    # K-SAG F26-T T0.0: the probe's own Graded is read through THE degree judge (declared_graded);
    # T0 gate r2 ruling 4: its degree through the judge's graded_degree (the same site, rewritten)
    ("proof/kernel/extensionality.py", "function_probe_conditions",
     "drop: isinstance(prop, Graded) and prop is own_graded and (graded_degree(own_graded) == 0)"): _DEGREE,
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
    for site in (("algorithms/product_rule.py", "_expand_act", "drop: library_numeral(arg) and arg == Integer(0)"),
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


_SYNTHETIC_BLIND_SPOTS = """
from jacopy.core.expr import Integer
from jacopy.algorithms.simplify import is_zero_product

ZERO = Integer(0)


def nested(coeff, x):
    if coeff == 0:
        if x is not None:
            return Integer(0)
    return x


def ifexp(coeff, x):
    return Integer(0) if coeff == 0 else x


def truthy(coeff, x):
    if not coeff:
        return ZERO
    return x


def alias(c, x):
    if c == ZERO:
        return ZERO
    return x


def membership(c, x):
    if c in (0, 1):
        return Integer(0)
    return x


def local_helper(a, f):
    if _is_zero(a):
        return a
    return f


def asks_the_wrong_operand(op, arg, registry):
    if any(c == Integer(0) for c in op.children):
        return Integer(0) if is_zero_product(op, registry, operator=True) else arg
    return arg
"""


def test_wrong_fix_the_blind_spots_are_seen():
    """K2 K-1: every spelling the round-14 scan missed is a site now, and a
    judgment asked about only SOME of the dropped operands (K2 S-1: the
    composition, not its argument) does not count as judged."""
    sites = dict(zero_drop_sites(_SYNTHETIC_BLIND_SPOTS, "synthetic.py"))
    scopes = {key[1] for key, judged in sites.items() if not judged}
    assert scopes == {"nested", "ifexp", "truthy", "alias", "membership", "local_helper", "asks_the_wrong_operand"}, sites


def test_asking_about_every_dropped_operand_is_judged():
    src = _SYNTHETIC_BLIND_SPOTS.replace(
        "is_zero_product(op, registry, operator=True)",
        "zero_by_linearity(op, 'operator', ((arg, 'any'),), registry)").replace(
        "from jacopy.algorithms.simplify import is_zero_product",
        "from jacopy.proof.kernel.extensionality import zero_by_linearity")
    sites = dict(zero_drop_sites(src, "synthetic.py"))
    judged = {key[1] for key, j in sites.items() if j}
    assert "asks_the_wrong_operand" in judged, sites


# ===================================================================== #
# The scalar PULL-OUT (K-SAG F25 lane R, Y §8.4): a zero is never pulled #
# ===================================================================== #
#
# Why the zero-drop scan above did not see the linearity rules that pulled
# a numeral 0 out of a slot (π♯(0·a) → 0·π♯(a), [0·u, v] → 0·[u, v]): they
# contain NO zero test. They classified each factor of the slot's product
# with ``is_scalar_function`` / ``is_real_constant`` — which answer True for
# a zero (the zero function is a function) — so the zero passed as a
# "scalar" and the slot's typed zero judgment was bypassed without any
# ``== 0`` in sight. The decision "may this FACTOR leave its slot as a
# coefficient" has ONE judgment, ``central.calculus.scalars.is_pullable_scalar``
# (a function by kind_of, never a zero), and one pull-out,
# ``scalar_split``. This scan finds every call of a scalar-CLASSIFICATION
# predicate whose argument is a factor of a product (a name bound by a loop
# over ``.children`` / a factor list, or ``….children[k]``) and requires it
# to be a listed classification site (it pulls nothing out of a slot);
# every pull-out asks ``is_pullable_scalar`` / ``scalar_split``.

_CLASSIFIERS = frozenset({"is_scalar_function", "is_real_constant", "_is_real_constant"})
_PULL_OUT_SOURCE = "central/calculus/scalars.py"


def _factor_names(fn):
    names = set()
    for n in ast.walk(fn):
        if isinstance(n, (ast.For, ast.comprehension)):
            src = ast.unparse(n.iter)
            if any(w in src for w in ("children", "factors", "kids")):
                names.update(t.id for t in ast.walk(n.target) if isinstance(t, ast.Name))
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Subscript) and "children" in ast.unparse(n.value.value):
            names.update(t.id for t in n.targets if isinstance(t, ast.Name))
    return names


def factor_classification_sites(source, rel):
    """``(rel, function, "pred(arg)")`` for every classification of a product FACTOR."""
    tree = ast.parse(source)
    out = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = _factor_names(fn)
        for c in ast.walk(fn):
            if isinstance(c, ast.Call) and _name(c.func) in _CLASSIFIERS and c.args:
                a = c.args[0]
                text = ast.unparse(a)
                if (isinstance(a, ast.Name) and a.id in names) or "children[" in text:
                    out.add((rel, fn.name, f"{_name(c.func)}({text})"))
    return out


_CLASSIFY = "a CLASSIFICATION of the factors (nothing leaves a slot as a coefficient)"

#: (file, function, call) -> reason
ALLOWED_FACTOR_CLASSIFICATIONS = {
    ("algorithms/factor_terms.py", "collect_pairings", "is_scalar_function(c)"):
        "coefficients move INTO a slot (Σ sᵢ⟨α,Vᵢ⟩ → ⟨α, Σ sᵢVᵢ⟩), where the slot's typed zero judgment sees a zero",
    ("algorithms/sort_product.py", "sort_product", "_is_real_constant(f)"): "the free swap of the graded sort: " + _CLASSIFY,
    ("central/calculus/bracket_calculus.py", "splits_over_product", "is_scalar_function(c)"): "the Leibniz-applicability test: " + _CLASSIFY,
    ("central/calculus/bracket_calculus.py", "is_section_valued", "is_scalar_function(c)"): "a typing test: " + _CLASSIFY,
    ("central/objects/kind.py", "_kind_of_impl", "is_real_constant(c)"): "THE typing itself: " + _CLASSIFY,
    ("central/objects/kind.py", "_kind_of_ordered_product", "is_real_constant(c)"):
        "THE ordered product typing (an ℝ-constant commutes past an operator, a function does not): " + _CLASSIFY,
    ("packages/generalized/dorfman_axioms.py", "_unopened", "is_scalar_function(c)"): "a prover's diagnostic scan: " + _CLASSIFY,
    ("packages/generalized/dorfman_axioms.py", "prove_dorfman_c2_redundant", "is_scalar_function(c)"):
        "the same diagnostic scan (nested function): " + _CLASSIFY,
    ("packages/generalized/r_twisted.py", "_tilde_multivector_degree", "is_scalar_function(c)"): "a degree reading: " + _CLASSIFY,
    ("proof/expansion.py", "_split", "is_real_constant(c)"):
        "the ℝ-constant half of ActOverSumOp's coefficient test, AND-ed with is_pullable_scalar on the same factor",
    ("proof/kernel/extensionality.py", "derivation_signature", "is_real_constant(c)"): "THE derivation judgment: " + _CLASSIFY,
    ("proof/kernel/extensionality.py", "_plain_operand", "is_real_constant(c)"): "the zero judgment's operand reading: " + _CLASSIFY,
    ("proof/kernel/extensionality.py", "is_tangent_vector_field", "is_real_constant(c)"): "THE vector-field judgment: " + _CLASSIFY,
    ("proof/kernel/extensionality.py", "scaled_operator", "is_real_constant(c)"): "the kernel's operator reading: " + _CLASSIFY,
    ("proof/kernel/extensionality.py", "function_coefficients", "is_real_constant(c)"): "the kernel's coefficient reading: " + _CLASSIFY,
    ("proof/kernel/extensionality.py", "_anchored_section_ok", "is_real_constant(c)"): "a typing test: " + _CLASSIFY,
    ("proof/kernel/extensionality.py", "_zero_kind_structural", "is_real_constant(c)"): "THE zero judgment itself: " + _CLASSIFY,
    ("proof/kernel/extensionality.py", "_typed_operator", "is_real_constant(x)"): "the zero judgment's operator typing: " + _CLASSIFY,
}


def _library_factor_classifications():
    out = set()
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        if rel.startswith(tuple(EXEMPT_DIRS)) or rel == _PULL_OUT_SOURCE:
            continue
        out |= factor_classification_sites(path.read_text(encoding="utf-8"), rel)
    return out


def test_every_scalar_pull_out_asks_the_pullability_judgment():
    found = _library_factor_classifications()
    allowed = set(ALLOWED_FACTOR_CLASSIFICATIONS)
    assert found == allowed, (sorted(found - allowed), sorted(allowed - found))
    assert all(isinstance(r, str) and len(r) > 20 for r in ALLOWED_FACTOR_CLASSIFICATIONS.values())


_SYNTHETIC_PULL = """
from jacopy.central.calculus.scalars import is_scalar_function


def _scalar_split(expr, registry):
    scalars = [c for c in expr.children if is_scalar_function(c, registry)]
    rest = [c for c in expr.children if not is_scalar_function(c, registry)]
    return scalars, rest


def _head_split(expr, registry):
    head = expr.children[0]
    return head if is_scalar_function(head, registry) else None
"""

_SYNTHETIC_PULL_JUDGED = """
from jacopy.central.calculus.scalars import is_pullable_scalar, scalar_split


def _scalar_split(expr, registry):
    scalars = [c for c in expr.children if is_pullable_scalar(c, registry)]
    return scalars


def _head_split(expr, registry):
    return scalar_split(expr, registry)
"""


def test_wrong_fix_a_pull_out_by_the_scalar_classifier_is_red():
    found = factor_classification_sites(_SYNTHETIC_PULL, "synthetic.py")
    assert {f for (_, f, _) in found} == {"_scalar_split", "_head_split"}, found
    assert not factor_classification_sites(_SYNTHETIC_PULL_JUDGED, "synthetic.py")


def test_a_zero_factor_is_never_pulled_out():
    from jacopy.central.calculus.scalars import is_pullable_scalar, scalar_split
    from jacopy.central.objects import forms, functions
    from jacopy.core.expr import Integer, Product
    from jacopy.core.registry import PropertyRegistry

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (a,) = forms("a", degree=1)
    assert not is_pullable_scalar(Integer(0), reg, passes=()) and \
        not is_pullable_scalar(Product(Integer(0), f), reg, passes=())
    assert scalar_split(Product(Integer(0), a), reg, passes=()) is None
    assert scalar_split(Product(Integer(0), a), reg, passes=(), anywhere=True) is None
    assert scalar_split(Product(Integer(2), a), reg, passes=()) == (Integer(2), a)
