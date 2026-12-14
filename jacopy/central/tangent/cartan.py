"""
Lie derivative ``L`` on TM and the Cartan relations — all theorems.

``L_X`` is instantiated from the generic calculus with the TM pair
``(id, Lie)`` (see :mod:`jacopy.central.calculus.bracket_calculus` for
the canonical definition). Everything in this module is *proved* from
the canonical definitions of ``d``, ``L``, ``ι`` and the Lie bracket:

* Cartan magic ``L_X = d ι_X + ι_X d`` — a THEOREM here (not an
  axiom; the definition policy forbids that),
* ``[L_X, d] = 0``, ``[L_X, ι_Y] = ι_{[X,Y]}``,
  ``[L_X, L_Y] = L_{[X,Y]}``, ``ι_X ι_Y + ι_Y ι_X = 0``,
* ``d² = 0`` on 1-forms (beyond the function case of
  :mod:`jacopy.central.tangent.exterior`).

Some evaluations leave a residual of the shape ``⟨ω, V⟩`` where ``V``
is a combination of nested brackets that vanishes by the (proved)
Jacobi/antisymmetry identities. :func:`prove_with_bracket_identities`
handles this with a small **repair loop**: on such a failure it proves
``V = 0`` on a generic function (agreement on generators), registers
the instance as a theorem, cites it into the engine and retries — the
mechanized form of "the residual is exactly ⟨ω, Jacobi⟩".

Naming: this module holds the operator ``L`` and the PROVED Cartan
theorems (``prove_*``). The structure-free Cartan REWRITE RULES
(``Definition`` classes an engine registers) live next door in
:mod:`jacopy.central.tangent.cartan_rules` — the ``*_rules`` suffix is
the package convention for rule-class modules (as in
:mod:`jacopy.central.calculus.slot_rules`).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure
from jacopy.proof.theorems import Theorem, TheoremBook, cite
from jacopy.central.calculus import LieDerivative
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def lie_derivative(X: Expr) -> LieDerivative:
    """``L_X`` — the TM Lie derivative operator (degree 0)."""
    return CARTAN_TM.lie(X)


def L(X: Expr, T: Expr) -> Act:
    """``L_X T`` — an inert node; expansion is definitional."""
    if not isinstance(X, Expr) or not isinstance(T, Expr):
        raise TypeError("L expects Expr arguments")
    return Act(CARTAN_TM.lie(X), T)


def _engine(registry: Optional[PropertyRegistry]):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=registry)


# --------------------------------------------------------------------- #
# The repair loop                                                        #
# --------------------------------------------------------------------- #


def _peel(expr: Expr) -> Tuple[int, Expr]:
    sign = 0
    while isinstance(expr, Neg):
        sign ^= 1
        expr = expr.arg
    return sign, expr


def _is_section_combination(expr: Expr) -> bool:
    """Soundness guard for the repair loop.

    The agreement-on-generators argument — "``V(f) = 0`` for a generic
    ``f`` implies ``V = 0``" — is only faithful for *sections* (vector
    fields and their bracket/linear combinations). It would be FALSE
    for e.g. an interior product, which kills every function without
    being zero. This predicate enforces the invariant instead of
    trusting the slot-builders: only combinations of vector fields,
    bracket atoms, sums and negations qualify.
    """
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects.vector_field import VectorField
    from jacopy.core.expr import Sum as _Sum

    if isinstance(expr, (VectorField, LieBracketVF)):
        return True
    if isinstance(expr, Neg):
        return _is_section_combination(expr.arg)
    if isinstance(expr, _Sum):
        return all(_is_section_combination(c) for c in expr.children)
    return False


@prover()
def prove_with_bracket_identities(
    lhs: Expr,
    rhs: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_repairs: int = 3,
    engine=None,
    max_steps: int = 1024,
) -> ProofResult:
    """Prove ``lhs == rhs``, repairing pairing-slot bracket residuals.

    Attempts :class:`ExpandAndSimplify` with the tangent engine through
    THE proof entry. When the residual is (a sign times) a single
    ``⟨head, V⟩`` — the shape the pairing-collection phase produces from
    cancelled-out proofs whose only obstruction is a vector-level bracket
    identity — it

    1. proves the OBJECT equality ``V = 0`` by agreement on a certified
       generic function (:class:`~jacopy.proof.validity.GenericFunctions`:
       a vector field killing the generic function kills every function),
       a replayed chain;
    2. registers it as a :class:`~jacopy.proof.theorems.Theorem`,
    3. cites it into the engine and retries.

    Returns THE kernel's :class:`~jacopy.proof.result.ProofResult`; the
    bracket identities it proved and cited are ``result.lemmas`` (also the
    caller's to store in a book). A residual that is not of that shape, or
    a spent repair budget, is the last attempt's ``RESIDUAL`` result. ``f``
    names the generic-function probe (its hint)."""
    from jacopy.proof.result import Goal, certify
    from jacopy.proof.strategies import AgreementOnGenerators
    from jacopy.proof.validity import GenericFunctions

    # the repair loop proves d² = 0 instances (prove_d_squared_zero_on_one_forms): its engine is built
    # without the d² rule that cites them (K-SAG F26-O r3 M-3: a non-circular provenance)
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    engine = engine if engine is not None else tangent_engine(registry=registry, d_squared=False)
    book = TheoremBook()
    used: List[Theorem] = []

    def _slot_candidates(residual: Expr) -> List[Expr]:
        """Bracket-combination slots of the residual's evaluations."""
        _, core = _peel(residual)
        parts = core.children if isinstance(core, Sum) else (core,)
        out: List[Expr] = []
        for part in parts:
            _, node = _peel(part)
            if isinstance(node, Pairing):
                out.append(node.X)
            elif isinstance(node, MultiEval):
                out.extend(node.args)
        return out

    res = None
    for attempt in range(max_repairs + 1):
        res = _kernel_prove(lhs, rhs, engine=engine, registry=registry, method=ExpandAndSimplify(),
                            max_steps=max_steps)
        if res.status != "RESIDUAL" or attempt == max_repairs or res.residual is None:
            break
        repaired = False
        for V in _slot_candidates(res.residual):
            _, V_core = _peel(V)
            if any(V_core == t.lhs for t in used):
                continue
            if V_core.is_atom:
                continue
            if not _is_section_combination(V_core):
                # Not a section: V(f) = 0 would NOT imply V = 0
                # (e.g. an interior product kills all functions).
                continue
            probe = GenericFunctions(avoid=(V_core, lhs, rhs), registry=registry,
                                     hint=getattr(f, "name", "f") or "f")
            sub = _kernel_prove(V_core, Integer(0), engine=_engine(registry), registry=registry,
                                method=AgreementOnGenerators(probe))
            if not sub.closed:
                continue
            thm = Theorem(
                name=f"bracket_identity_{len(used) + 1}",
                statement=(
                    f"{V_core._repr_inner()} = 0 "
                    "(vector-level bracket identity)"
                ),
                lhs=V_core,
                rhs=Integer(0),
                proof=sub.chain,
                generality="generic-function",
                from_axioms=("Lie bracket definition",),
                notes="agreement on a certified generic function: V(f) = 0 for generic f, so V = 0",
            ).with_structural_requires(registry)
            book.add(thm)
            used.append(thm)
            cite(engine, book, thm.name)
            repaired = True
        if not repaired:
            break
    if res.status in ("CLOSED", "UNVERIFIED"):
        return certify(Goal(lhs, rhs), res.chain, registry=registry, lemmas=tuple(used),
                       oracle_kw={"source": "prove_with_bracket_identities"})
    return res


# --------------------------------------------------------------------- #
# d² = 0 beyond functions                                               #
# --------------------------------------------------------------------- #


@prover()
def prove_d_squared_zero_on_one_forms(
    omega: Expr,
    X: Expr,
    Y: Expr,
    Z: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``(d(dω))(X, Y, Z) = 0`` for a 1-form ``ω``.

    The obstruction reduces to ``⟨ω, (rearranged Jacobi)⟩``; the repair
    loop proves that bracket identity on the generic function ``f`` and
    cites it.
    """
    ddw = MultiEval(d(d(omega)), X, Y, Z, alternating=True, slot_kind="vector")
    return prove_with_bracket_identities(
        ddw, Integer(0), f, registry=registry
    )


# --------------------------------------------------------------------- #
# Cartan relations — all THEOREMS                                       #
# --------------------------------------------------------------------- #


@prover()
def prove_cartan_magic_on_functions(
    X: Expr, f: Expr, *, registry: Optional[PropertyRegistry] = None
) -> ProofResult:
    """``L_X f = ι_X(df) + d(ι_X f)`` — Cartan magic on 0-forms."""
    iota = Interior(X)
    rhs = Sum(
        Act(iota, d(f)),
        Act(CARTAN_TM.d, Act(iota, f)),
    )
    return _kernel_prove(L(X, f), rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_cartan_magic_on_one_forms(
    omega: Expr,
    X: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L_X ω, Y⟩ = ⟨ι_X(dω), Y⟩ + ⟨d(ι_X ω), Y⟩`` — Cartan magic on
    1-forms, evaluated on a generic vector field.

    THE theorem of this architecture: rather than being postulated
    as an axiom, it is derived from the
    canonical definitions of ``d``, ``L`` and ``ι``.
    """
    iota = Interior(X)
    lhs = Pairing(L(X, omega), Y)
    rhs = Sum(
        Pairing(Act(iota, d(omega)), Y),
        Pairing(Act(CARTAN_TM.d, Act(iota, omega)), Y),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_L_commutes_with_d_on_functions(
    X: Expr,
    f: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L_X(df), Y⟩ = ⟨d(L_X f), Y⟩`` — ``[L_X, d] = 0`` on 0-forms."""
    lhs = Pairing(L(X, d(f)), Y)
    rhs = Pairing(d(L(X, f)), Y)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_L_iota_commutator(
    omega: Expr,
    X: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``L_X(ι_Y ω) − ι_Y(L_X ω) = ι_{[X,Y]} ω`` on a 1-form ``ω``
    (all three terms are scalars)."""
    lhs = Sum(
        L(X, Act(Interior(Y), omega)),
        Neg(Act(Interior(Y), L(X, omega))),
    )
    rhs = Act(Interior(lie_bracket(X, Y)), omega)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_L_L_commutator_on_functions(
    X: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``L_X(L_Y f) − L_Y(L_X f) = L_{[X,Y]} f`` — the representation
    property on functions."""
    lhs = Sum(L(X, L(Y, f)), Neg(L(Y, L(X, f))))
    rhs = L(lie_bracket(X, Y), f)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_L_L_commutator_on_one_forms(
    omega: Expr,
    X: Expr,
    Y: Expr,
    Z: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L_X L_Y ω − L_Y L_X ω, Z⟩ = ⟨L_{[X,Y]} ω, Z⟩`` on a 1-form —
    may need a vector-level bracket identity (repair loop)."""
    lhs = Sum(
        Pairing(L(X, L(Y, omega)), Z),
        Neg(Pairing(L(Y, L(X, omega)), Z)),
    )
    rhs = Pairing(L(lie_bracket(X, Y), omega), Z)
    return prove_with_bracket_identities(lhs, rhs, f, registry=registry)


@prover()
def prove_iota_anticommute(
    omega: Expr,
    X: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``ι_X(ι_Y ω) + ι_Y(ι_X ω) = 0`` on a 2-form ``ω`` — closes via
    the alternating canonical form (no bracket needed)."""
    lhs = Sum(
        Act(Interior(X), Act(Interior(Y), omega)),
        Act(Interior(Y), Act(Interior(X), omega)),
    )
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


# --------------------------------------------------------------------- #
# The usual-calculus identity suite                                     #
# --------------------------------------------------------------------- #


@prover()
def prove_L_commutes_with_d_on_one_forms(
    omega: Expr,
    X: Expr,
    Y: Expr,
    Z: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``(L_X(dω))(Y, Z) = (d(L_X ω))(Y, Z)`` — ``[L_X, d] = 0`` on
    1-forms (the last missing Cartan relation of the 0/1-form suite).
    May need vector-level bracket identities (repair loop)."""
    lhs = MultiEval(
        L(X, d(omega)), Y, Z, alternating=True, slot_kind="vector"
    )
    rhs = MultiEval(
        d(L(X, omega)), Y, Z, alternating=True, slot_kind="vector"
    )
    return prove_with_bracket_identities(lhs, rhs, f, registry=registry)


@prover()
def prove_L_d_iota_commutation(
    eta: Expr,
    U: Expr,
    W: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Cartan-calculus identity:
    ``L_U dι_W η − dι_{[U,W]} η − dι_W L_U η = 0`` on a 1-form ``η``,
    evaluated on a generic ``Y`` (all three terms are 1-forms)."""
    lhs = Sum(
        Pairing(L(U, d(Act(Interior(W), eta))), Y),
        Neg(Pairing(d(Act(Interior(lie_bracket(U, W)), eta)), Y)),
        Neg(Pairing(d(Act(Interior(W), L(U, eta))), Y)),
    )
    return prove_with_bracket_identities(
        lhs, Integer(0), f, registry=registry
    )


@prover()
def prove_L_d_iota_exact(
    omega: Expr,
    V: Expr,
    W: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Cartan-calculus identity: ``L_W dι_V ω − dι_W dι_V ω = 0`` on a
    1-form ``ω``,
    evaluated on a generic ``Y``.

    The content is Cartan magic on the exact form ``α = dι_V ω``:
    ``L_W α − dι_W α = ι_W dα = ι_W d²(ι_V ω) = 0``.
    """
    alpha = d(Act(Interior(V), omega))
    lhs = Sum(
        Pairing(L(W, alpha), Y),
        Neg(Pairing(d(Act(Interior(W), alpha)), Y)),
    )
    return prove_with_bracket_identities(
        lhs, Integer(0), f, registry=registry
    )


# --------------------------------------------------------------------- #
# Book registration                                                      #
# --------------------------------------------------------------------- #


def register_cartan_theorems(
    book: TheoremBook,
    omega: Expr,
    X: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[Theorem, ...]:
    """Prove the core Cartan relations (magic on 0- and 1-forms,
    ``[L_X, ι_Y]``, ``ιι`` anticommutation) and register them.

    ``omega`` must be a 1-form except for the ``ιι`` entry, which uses
    its own 2-form. Returns the registered theorems.
    """
    from jacopy.central.objects import forms

    (two_form,) = forms("__cartan_2f", degree=2)
    entries = (
        Theorem(
            name="cartan_magic_on_functions",
            statement="L_X f = ι_X(df) + d(ι_X f)",
            lhs=L(X, f),
            rhs=Sum(Act(Interior(X), d(f)), Act(CARTAN_TM.d, Act(Interior(X), f))),
            proof=prove_cartan_magic_on_functions(X, f, registry=registry).require(),
            generality="generic-function",
            from_axioms=("intrinsic d (Cartan-TM)", "interior product"),
        ).with_structural_requires(registry),
        Theorem(
            name="cartan_magic_on_one_forms",
            statement="⟨L_X ω, Y⟩ = ⟨ι_X dω + d ι_X ω, Y⟩",
            lhs=Pairing(L(X, omega), Y),
            rhs=Sum(
                Pairing(Act(Interior(X), d(omega)), Y),
                Pairing(Act(CARTAN_TM.d, Act(Interior(X), omega)), Y),
            ),
            proof=prove_cartan_magic_on_one_forms(
                omega, X, Y, registry=registry
            ).require(),
            generality="generic-function",
            from_axioms=(
                "intrinsic d (Cartan-TM)",
                "intrinsic L (Cartan-TM)",
                "interior product",
            ),
        ).with_structural_requires(registry),
        Theorem(
            name="L_iota_commutator",
            statement="[L_X, ι_Y] ω = ι_{[X,Y]} ω  (1-forms)",
            lhs=Sum(
                L(X, Act(Interior(Y), omega)),
                Neg(Act(Interior(Y), L(X, omega))),
            ),
            rhs=Act(Interior(lie_bracket(X, Y)), omega),
            proof=prove_L_iota_commutator(omega, X, Y, registry=registry).require(),
            generality="generic-function",
            from_axioms=("intrinsic L (Cartan-TM)", "interior product"),
        ).with_structural_requires(registry),
        Theorem(
            name="iota_anticommute",
            statement="ι_X ι_Y + ι_Y ι_X = 0  (2-forms)",
            lhs=Sum(
                Act(Interior(X), Act(Interior(Y), two_form)),
                Act(Interior(Y), Act(Interior(X), two_form)),
            ),
            rhs=Integer(0),
            proof=prove_iota_anticommute(two_form, X, Y, registry=registry).require(),
            generality="generic-function",
            from_axioms=("interior product",),
            notes="closes by the alternating canonical form (a canonicalization, not an axiom)",
        ).with_structural_requires(registry),
    )
    for thm in entries:
        book.add(thm)
    return entries
