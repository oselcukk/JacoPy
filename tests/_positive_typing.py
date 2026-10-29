"""The suite-wide positive-typing ratchet (K-SAG F25G, lane T item 8).

A library rule fires only on a TYPED site
(:func:`jacopy.proof.kernel.extensionality.typed_site`: the site and every
edge it reads of a known kind). The recorder below wraps the engine's ONE
firing point (``ExpansionEngine._firings``) for the whole test session; every
test that makes a library rule fire on an untyped site fails (conftest), unless
the rule class is listed here with its reason. The list is the ledger's D5
inventory: rule families whose sites carry no slot information THE typing could
check (the caller's own stated equation, a definition true for every operand, a
wrapper). The tilde / Lichnerowicz calculi type their slots and are no longer
exempt (K-SAG F25-3). The static twin of this ratchet is
``tests/test_contract_rule_typing.py`` (R-7).

A test that monkeypatches the library (a wrong-fix control) is not judged:
it deliberately runs the library outside its contract.
"""

from __future__ import annotations

_CALLER = ("the CALLER's own stated equation (an explicit assumption, a cited theorem): its sites are the "
           "caller's terms, matched structurally; the statement is a recorded requirement")


def opaque_site(site) -> bool:
    """Decision D5 (K-SAG F25-3, lead decision 2026-10-28 on F25G2 K2 S-4):
    the exemption covers only nodes that carry NO slot information. The tilde
    / Lichnerowicz calculi (d̃, L̃, d_θ), the tilde contraction ι̃ and the
    Koszul brackets type their slots now (``kind_of``), so no site is exempt
    for holding them: a rule firing there must find a typed site like any
    other (:func:`jacopy.proof.kernel.extensionality.typed_site`, whose D5
    reading still admits an unknown VALUE with typed, defined leaves)."""
    return False


#: library rule class (module.qualname) -> reason it may fire on an untyped site, or
#: (reason, predicate(rule)) when only some instances are exempt
ALLOWED_UNTYPED_SITES = {
    "jacopy.proof.expansion.ExplicitAssumption": _CALLER,
    "jacopy.proof.theorems.TheoremDefinition": _CALLER,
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
