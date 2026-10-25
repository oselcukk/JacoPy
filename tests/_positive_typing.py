"""The suite-wide positive-typing ratchet (K-SAG F25G, lane T item 8).

A library rule fires only on a TYPED site
(:func:`jacopy.proof.kernel.extensionality.typed_site`: the site and every
edge it reads of a known kind). The recorder below wraps the engine's ONE
firing point (``ExpansionEngine._firings``) for the whole test session; every
test that makes a library rule fire on an untyped site fails (conftest), unless
the rule class is listed here with its reason. The list is the ledger's D5
inventory: rule families whose sites THE typing does not compute (an opaque
calculus, the caller's own stated equation, structural linearity).

A test that monkeypatches the library (a wrong-fix control) is not judged:
it deliberately runs the library outside its contract.
"""

from __future__ import annotations

_D5_TILDE = ("the tilde / Lichnerowicz / twisted calculi: their sections are 1-forms and their forms "
             "multivectors, a grading THE typing does not compute (decision D5); their own section and "
             "degree hooks decide (ledger D5 list)")
_D5_R = ("the Bourbaki quintet's R-values (ι_U z, ℒ^R_U r): R may be the trivial bundle, so THE typing "
         "leaves them opaque by design (D5); their operands are typed (ledger D5 list)")
_CALLER = ("the CALLER's own stated equation (an explicit assumption, a cited theorem): its sites are the "
           "caller's terms, matched structurally; the statement is a recorded requirement")
_STRUCTURAL = ("structural linearity of a node in a slot whose value THE typing may not compute (a sum / "
               "negation / numeral in the slot): true for every value of the slot, rewrites nothing typed; "
               "the typed rules downstream ask the typing")

def _opaque_calculus(rule, site=None) -> bool:
    calc = getattr(rule, "_calc", None)
    return calc is not None and calc.bundle is None


def opaque_site(site) -> bool:
    """Does the site hold a value of a calculus THE typing does not compute
    (decision D5): an operator of a bracket calculus that names no bundle (the
    tilde / Lichnerowicz / twisted calculi: d̃, L̃, d_θ), a tilde contraction
    ι̃, a Koszul / Nambu-Koszul bracket of forms?"""
    from jacopy.algebra.derivation import Act
    from jacopy.core.fields import edges
    from jacopy.core.expr import Expr

    stack, seen = [site], set()
    while stack:
        n = stack.pop()
        if not isinstance(n, Expr) or id(n) in seen:
            continue
        seen.add(id(n))
        name = type(n).__name__
        if name in ("TildeInterior", "KoszulBracket", "NambuKoszulBracket"):
            return True
        if isinstance(n, Act):
            op = n.op
            calc = getattr(op, "_calculus", None)
            if calc is not None and getattr(calc, "bundle", None) is None and op.calculus_name != "Cartan-TM":
                return True
        try:
            stack.extend(edges(n))
        except Exception:  # noqa: BLE001
            pass
    return False


#: library rule class (module.qualname) -> reason it may fire on an untyped site, or
#: (reason, predicate(rule)) when only some instances are exempt
ALLOWED_UNTYPED_SITES = {
    "jacopy.proof.expansion.ExplicitAssumption": _CALLER,
    "jacopy.proof.theorems.TheoremDefinition": _CALLER,
    "jacopy.central.calculus.bracket_calculus.IntrinsicDDefinition": (_D5_TILDE, _opaque_calculus),
    "jacopy.central.calculus.bracket_calculus.IntrinsicLDefinition": (_D5_TILDE, _opaque_calculus),
    "jacopy.proof.expansion.ActOverSumOpDefinition": (
        "the DEFINITION of a sum / multiple of operators, (A + B)(x) = A(x) + B(x), (c·A)(x) = c·A(x): true for "
        "every argument, it types nothing and closes nothing on its own (the gate refuses an untyped goal)"),
    "jacopy.packages.poisson.koszul_jacobi._InstanceOf": (
        "a WRAPPER of another rule (the gate's record around a caller's or a library rule): the wrapped rule's "
        "own typing decides, the wrapper adds no rewrite of its own"),
    "jacopy.proof.expansion.ScalarConstantContract": (
        "asks its own positive judgments — THE derivation certificate of the operator and THE ℝ-constant test of the "
        "argument (both recorded); kind_of does not compute an abstract derivation's value"),
}


def exempt(rule, qualname, site=None) -> bool:
    """Is a firing of ``rule`` exempt from the typed-site check: a listed
    class (possibly for some instances only), or a site inside an opaque
    calculus (D5 — :func:`opaque_site`, for every rule)."""
    if site is not None and opaque_site(site):
        return True
    entry = ALLOWED_UNTYPED_SITES.get(qualname)
    if entry is None:
        return False
    if isinstance(entry, tuple):
        return bool(entry[1](rule, site))
    return True

#: rules that unroll an evaluation of a symbolic-degree form by its arity, recording "h is a p-form"
#: as the caller's assumption (lead decision (c), T2a K5): such a site is typed for them
SYMBOLIC_ARITY_RULES = frozenset({
    "jacopy.central.calculus.bracket_calculus.IntrinsicDDefinition",
    "jacopy.central.calculus.bracket_calculus.IntrinsicLDefinition",
    "jacopy.central.calculus.interior_rules.InteriorEvalDefinition",
})

_STATE = {"violations": [], "on": False}


def install():
    """Wrap the engine's firing point once per session."""
    from jacopy.core.trust import is_library_class
    from jacopy.proof import expansion as X
    from jacopy.proof.kernel.extensionality import typed_site

    if getattr(X.ExpansionEngine._firings, "_positive_typing", False):
        return
    orig = X.ExpansionEngine._firings

    def _firings(self, expr, candidates=None, *, first_only=False, bound=()):
        out = orig(self, expr, candidates, first_only=first_only, bound=bound)
        if not _STATE["on"]:
            return out
        for d, *_ in out:
            t = type(d)
            if not is_library_class(t):
                continue
            q = f"{t.__module__}.{t.__qualname__}"
            if exempt(d, q, expr):
                continue
            try:
                ok = typed_site(expr, getattr(d, "_registry", None), symbolic_degree=q in SYMBOLIC_ARITY_RULES)
            except Exception:  # noqa: BLE001 - a failing typing types nothing
                ok = False
            if not ok:
                _STATE["violations"].append((q, expr._repr_inner()[:160]))
        return out

    _firings._positive_typing = True
    X.ExpansionEngine._firings = _firings


def start():
    _STATE["violations"] = []
    _STATE["on"] = True


def stop():
    _STATE["on"] = False
    out, _STATE["violations"] = _STATE["violations"], []
    return out
