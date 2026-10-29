"""Static ratchets of K-SAG Faz 2.5 round 4, lane R (registry threading).

Three copy-scan patterns (the round's "fixed in one place, forgotten in the
copy" findings), each a TWO-WAY list: a new offender is red, and a listed
entry that is no longer an offender is red too (the list may only shrink, and
shrinking it is an edit here).

1. A rule that READS a registry of its own (``self._registry`` / ``self._r``,
   ``getattr(self, "_registry", …)``) but no class of its MRO in the module
   stores one: the read is always ``None``. Since the engine binds its
   registry (``ExpansionEngine(registry=…)``) a rule without its own
   registry asks the proof context, so such a read is dead code that hides
   which registry the rule asks (K4X-D A-5, K4X-E K-4).
2. A call that drops an available registry: the callee (every definition of
   that name in ``jacopy`` takes ``registry``) is called without one where a
   ``registry`` / ``reg`` is in scope or the class stores one (K4X-E M-2,
   K4X-D K-2).
3. A builder that returns a sub-result as its own verdict (``if not
   res.closed: return res``) where the sub-result's goal is another
   equation; the verdict on the builder's goal is
   :func:`jacopy.proof.legs.leg_failed` (K4X-F K-2). Listed entries return a
   sub-result proved on the SAME goal.
"""
import ast
import os
from collections import defaultdict

import jacopy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(jacopy.__file__)))


def _modules():
    out = {}
    for dp, _dn, fs in os.walk(os.path.join(ROOT, "jacopy")):
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(dp, f)
                with open(p, encoding="utf-8") as fh:
                    out[os.path.relpath(p, ROOT).replace(os.sep, "/")] = ast.parse(fh.read())
    return out


MODULES = _modules()
_REG_ATTRS = ("_registry", "_r")


def _self_attr(n, ctx):
    return (isinstance(n, ast.Attribute) and isinstance(n.ctx, ctx) and n.attr in _REG_ATTRS
            and isinstance(n.value, ast.Name) and n.value.id == "self")


def _getattr_reg(n):
    return (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr" and len(n.args) >= 2
            and isinstance(n.args[0], ast.Name) and n.args[0].id == "self"
            and isinstance(n.args[1], ast.Constant) and n.args[1].value in _REG_ATTRS)


# --------------------------------------------------------------------- #
# 1. a registry read that nothing stores                                 #
# --------------------------------------------------------------------- #

#: (module, class) -> owner lane / reason it is still open (may only shrink)
UNSTORED_REGISTRY_READS = {
    ("jacopy/research/engine_assembly.py", "ZeroProductDefinition"): "outside lane R",
    ("jacopy/central/tangent/definitions.py", "FrameDualityDefinition"): "outside lane R",
    ("jacopy/central/tangent/cartan_rules.py", "LieIotaCommutatorDefinition"): "outside lane R",
    ("jacopy/central/tangent/cartan_rules.py", "DSquaredZeroDefinition"): "outside lane R",
    ("jacopy/central/tangent/anholonomy.py", "FrameBracketCoefficientDefinition"): "outside lane R",
    ("jacopy/central/tangent/anholonomy.py", "HolonomicFrameDefinition"): "outside lane R",
    ("jacopy/central/algebroid/operators.py", "JacobiatorExpansionDefinition"): "outside lane R",
    ("jacopy/central/algebroid/operators.py", "DerivatorExpansionDefinition"): "outside lane R",
    ("jacopy/central/algebroid/operators.py", "PredatorExpansionDefinition"): "outside lane R",
    ("jacopy/central/objects/multivector_interior.py", "MultivectorInteriorDecomposableDefinition"): "outside lane R",
    ("jacopy/central/objects/multivector_interior.py", "MultivectorWedgeEvalDefinition"): "outside lane R",
    ("jacopy/central/objects/endomorphism.py", "EndoInverseDefinition"): "outside lane R",
    ("jacopy/central/calculus/indexed_rules.py", "IndexedSumEvalPushInDefinition"): "outside lane R",
    ("jacopy/central/calculus/symmetrize_rules.py", "SymAltEvalDefinition"): "outside lane R",
    ("jacopy/central/calculus/partial_eval_rules.py", "PartialEvalCollapseDefinition"): "outside lane R",
    ("jacopy/central/calculus/partial_eval_rules.py", "AlternatingPartialEvalAsInteriorDefinition"): "outside lane R",
    ("jacopy/central/calculus/partial_eval_rules.py", "MusicalAsPartialEvalDefinition"): "outside lane R",
}


def _unstored_reads():
    found = set()
    for mod, tree in MODULES.items():
        classes = {c.name: c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)}

        def stores(c, seen=()):
            if any(_self_attr(n, ast.Store) for n in ast.walk(c)):
                return True
            for b in c.bases:
                nm = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else None)
                if nm in classes and nm not in seen:
                    if stores(classes[nm], seen + (nm,)):
                        return True
                elif nm is not None and nm not in classes and nm not in ("Definition", "object", "Expr"):
                    return None  # a base outside the module: not judged here
            return False

        for c in classes.values():
            reads = any(_self_attr(n, ast.Load) or _getattr_reg(n) for n in ast.walk(c))
            if reads and stores(c) is False:
                found.add((mod, c.name))
    return found


def test_no_rule_reads_a_registry_it_never_stores():
    found = _unstored_reads()
    new = sorted(found - set(UNSTORED_REGISTRY_READS))
    assert not new, f"rules read a registry nothing stores (store it, or ask typed_site(expr) / the context): {new}"


def test_the_unstored_read_list_only_shrinks():
    stale = sorted(set(UNSTORED_REGISTRY_READS) - _unstored_reads())
    assert not stale, f"no longer offenders, remove them from UNSTORED_REGISTRY_READS: {stale}"


# --------------------------------------------------------------------- #
# 2. a call that drops the registry in scope                             #
# --------------------------------------------------------------------- #

#: (module, enclosing function, callee) -> reason
DROPPED_REGISTRY_PASSES = {
    ("jacopy/algorithms/symmetry_canon.py", "zero_admitted", "is_defined"):
        "the registry-None branch of an explicit two-branch dispatch",
    ("jacopy/algorithms/symmetry_canon.py", "zero_admitted", "typed_value"):
        "the registry-None branch of an explicit two-branch dispatch",
    ("jacopy/proof/kernel/extensionality.py", "nondegeneracy_source", "_granted"):
        "lane P4: a conditional grant reads the registry; to be passed",
    ("jacopy/central/tangent/lie_bracket.py", "_bare_commutator_engine", "ExpansionEngine"): "lane P4 (rewrite)",
    ("jacopy/central/tangent/lie_bracket.py", "_builder", "ExpansionEngine"): "lane P4 (rewrite)",
    ("jacopy/proof/result.py", "simplified", "ExpansionEngine"): "lane P4",
}


def _registry_takers():
    sigs = defaultdict(list)

    def sig(fn, method):
        a = fn.args
        pos = [x.arg for x in a.posonlyargs + a.args]
        if method and pos and pos[0] in ("self", "cls"):
            pos = pos[1:]
        if "registry" in pos:
            return pos.index("registry")
        return -1 if "registry" in [x.arg for x in a.kwonlyargs] else None

    for tree in MODULES.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                init = next((b for b in node.body if isinstance(b, ast.FunctionDef) and b.name == "__init__"), None)
                sigs[node.name].append(sig(init, True) if init else None)
                for b in node.body:
                    if isinstance(b, ast.FunctionDef) and b.name != "__init__":
                        sigs[b.name].append(sig(b, True))
            elif isinstance(node, ast.FunctionDef):
                sigs[node.name].append(sig(node, False))
    return {n: s for n, s in sigs.items() if s and all(x is not None for x in s)}


def _dropped_passes():
    takes = _registry_takers()
    found = set()
    for mod, tree in MODULES.items():
        class V(ast.NodeVisitor):
            def __init__(self):
                self.fns, self.cls = [], []

            def visit_ClassDef(self, n):
                self.cls.append(any(_self_attr(x, ast.Store) for x in ast.walk(n)))
                self.generic_visit(n)
                self.cls.pop()

            def visit_FunctionDef(self, n):
                names = {x.arg for x in n.args.posonlyargs + n.args.args + n.args.kwonlyargs}
                names |= {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
                self.fns.append((n.name, names))
                self.generic_visit(n)
                self.fns.pop()

            def visit_Call(self, c):
                self.generic_visit(c)
                f = c.func
                name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
                if name not in takes or not self.fns:
                    return
                scope = set().union(*(s for _, s in self.fns))
                if not ({"registry", "reg"} & scope or (self.cls and self.cls[-1])):
                    return
                if any(k.arg in ("registry", None) for k in c.keywords) or any(isinstance(a, ast.Starred) for a in c.args):
                    return
                idx = [i for i in takes[name] if i >= 0]
                if idx and len(c.args) > min(idx):
                    return
                found.add((mod, self.fns[-1][0], name))

        V().visit(tree)
    return found


def test_no_call_drops_the_registry_in_scope():
    new = sorted(_dropped_passes() - set(DROPPED_REGISTRY_PASSES))
    assert not new, f"calls drop the registry in scope (pass registry=…): {new}"


def test_the_dropped_pass_list_only_shrinks():
    stale = sorted(set(DROPPED_REGISTRY_PASSES) - _dropped_passes())
    assert not stale, f"no longer offenders, remove them from DROPPED_REGISTRY_PASSES: {stale}"


# --------------------------------------------------------------------- #
# 3. a sub-result returned as the builder's verdict                      #
# --------------------------------------------------------------------- #

#: (module, function) -> why the returned sub-result is on the SAME goal
SAME_GOAL_SUBRESULT_RETURNS = {
    ("jacopy/packages/generalized/_recorded.py", "certify_recorded"): "certify's own result on the goal",
    ("jacopy/packages/generalized/frame_evaluation.py", "prove_boxtimes_components_are_413"):
        "the kernel's result on the builder's (lhs, rhs)",
    ("jacopy/packages/generalized/general_twist.py", "_conditional_transport_theorem"):
        "the structural leg is target = instance, the theorem's own equation",
    ("jacopy/packages/generalized/dorfman_axioms.py", "prove_dorfman_c3_redundant"):
        "the theorem is stated with the sub-theorem's lhs / rhs",
    ("jacopy/packages/drinfeld/tilde_calculus.py", "_prove_condition"): "the same node = 0",
    ("jacopy/proof/result.py", "with_incidents"): "a result wrapper, not a builder",
    ("jacopy/proof/result.py", "with_order_conflicts"): "a result wrapper, not a builder",
}


def _subresult_returns():
    found = set()
    for mod, tree in MODULES.items():
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for n in ast.walk(fn):
                if not isinstance(n, ast.If):
                    continue
                names = {x.value.id for x in ast.walk(n.test)
                         if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.attr in ("closed", "status")}
                if any(isinstance(b, ast.Return) and isinstance(b.value, ast.Name) and b.value.id in names for b in n.body):
                    found.add((mod, fn.name))
    return found


def test_no_builder_returns_a_legs_result_as_its_verdict():
    new = sorted(_subresult_returns() - set(SAME_GOAL_SUBRESULT_RETURNS))
    assert not new, f"a sub-result returned as the builder's verdict (use jacopy.proof.legs.leg_failed): {new}"


def test_the_same_goal_list_only_shrinks():
    stale = sorted(set(SAME_GOAL_SUBRESULT_RETURNS) - _subresult_returns())
    assert not stale, f"no longer offenders, remove them from SAME_GOAL_SUBRESULT_RETURNS: {stale}"
