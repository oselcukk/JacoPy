"""
The Lie bracket of vector fields ``[·,·]_Lie`` — the TM
case of the central code.

**Canonical definition (definition policy).** The Lie bracket
is the commutator of derivations:

    [U, V] := U∘V − V∘U,   i.e.   [U, V](f) = U(V(f)) − V(U(f)).

Every other characterization is a *theorem* proved from this
definition:

* antisymmetry ``[U, V] = −[V, U]``,
* the Jacobi identity
  ``[U, [V, W]] + [V, [W, U]] + [W, [U, V]] = 0``,
* the Leibniz property in the second slot
  ``[U, fV] = U(f)·V + f·[U, V]``.

Representation: the bracket node is the opaque
:class:`~jacopy.algebra.lie_bracket_vf.LieBracketVF` — itself a
degree-0 :class:`~jacopy.algebra.derivation.Derivation`, so ``[U,V]``
is again a vector field that can act on functions and nest inside
further brackets. Its *definitional expansion* is the engine rule
:class:`LieBracketActionDefinition`, which fires on ``[U,V](f)`` and
produces ``U(V(f)) − V(U(f))``.

The proofs act on a generic scalar function ``f``: two vector fields
are equal iff their actions on all functions agree, so an operator
equation ``A = B`` is witnessed by ``A(f) = B(f)`` for a generic
``f`` (the agreement-on-generators route). Each helper returns the
closing :class:`~jacopy.proof.chain.ProofChain`.
"""

from __future__ import annotations

from typing import Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def _engine(registry: Optional[PropertyRegistry]):
    # Late import: the engine module aggregates definitional rules from
    # this module and from definitions.py, so importing it eagerly at
    # the top would cycle.
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=registry)


def lie_bracket(X: Expr, Y: Expr) -> LieBracketVF:
    """``[X, Y]`` — the Lie bracket of two vector fields.

    Returns the opaque :class:`LieBracketVF` node (a degree-0
    derivation). Its action on functions expands definitionally via
    :class:`LieBracketActionDefinition` in a
    :func:`tangent_engine`-driven proof.
    """
    if not isinstance(X, Expr) or not isinstance(Y, Expr):
        raise TypeError("lie_bracket arguments must be Expr")
    return LieBracketVF(X, Y)


# --------------------------------------------------------------------- #
# Definitional engine rules (TM case)                                    #
# --------------------------------------------------------------------- #


class LieBracketActionDefinition(Definition):
    """``[X, Y](f) → X(Y(f)) − Y(X(f))`` — the canonical definition.

    This is the *definitional* rule of the Lie bracket (commutator of
    derivations); it is always on in the tangent engine. It fires on
    any ``Act`` whose operator is a :class:`LieBracketVF`, including
    nested brackets (``[X, [Y, Z]](f)``), which unfold recursively
    under the engine fix-point.
    """

    name = "Lie bracket definition: [X, Y](f) = X(Y(f)) - Y(X(f))"
    anchor = Act

    def __init__(self, registry=None) -> None:
        # THE typing's registry for the positive site check (K-SAG F25G)
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Act) and isinstance(expr.op, LieBracketVF)

    def rewrite(self, expr: Expr) -> Expr:
        br = expr.op
        f = expr.arg
        return Sum(Act(br.X, Act(br.Y, f)), Neg(Act(br.Y, Act(br.X, f))))


class ScalarActAsMultiplicationDefinition(Definition):
    """``s(x) → s·x`` for a degree-0 scalar ``s`` used in operator
    position.

    The module structure of vector fields (``fV`` as an operator) puts
    scalars into compositions: ``(f·V)(g)`` unfolds to ``f(V(g))``
    under the composition pass, and this rule finishes the job as
    plain multiplication ``f·V(g)``. It only fires when the operator
    is *not* a derivation and is a certified scalar function
    (:func:`~jacopy.central.calculus.scalars.is_scalar_function`, via
    the supplied registry) — a degree-0 operator such as ``Λ♯(dh)`` is
    a vector field, not a multiplier, and is left untouched.
    """

    name = "scalar action: s(x) = s*x  (s a certified C∞ scalar)"
    anchor = Act

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, Act):
            return False
        op = expr.op
        if isinstance(op, Integer):
            # Numeric literals ARE degree-0 scalars: 2(x) = 2·x. The
            # zero operator is short-circuited by product_rule already,
            # and Product(0, x) folds to 0 in canonicalize anyway.
            return True
        if isinstance(op, (Derivation, Sum, Product, Neg)):
            # Derivations act; Sum/Product/Neg operator heads are
            # handled by ActOverSumOp / product_rule composition.
            return False
        # Degree 0 is not enough: Λ♯(dh)
        # from the public Sharp has degree 0 but is a vector field, not
        # a multiplier. Only a certified C∞ scalar acts by
        # multiplication.
        from jacopy.central.calculus.scalars import is_scalar_function

        return is_scalar_function(op, self._registry)

    def rewrite(self, expr: Expr) -> Expr:
        return Product(expr.op, expr.arg)


class BracketOrientationDefinition(Definition):
    """Canonical bracket orientation: ``[B, A] → −[A, B]`` when the
    operands are out of the structural sort order, and ``[A, A] → 0``.

    A **theorem-backed canonical form** (same family as the alternating
    argument sort and the γ index order): antisymmetry is the
    theorem :func:`prove_antisymmetry`, whose proof this rule carries
    as its ``theorem_proof_builder`` — in foundational mode the flip
    step inlines the full derivation. Canonical orientation is what
    lets ``[Z,X] ∧ Y + [X,Z] ∧ Y``-style pairs cancel structurally
    (the Schouten-Nijenhuis antisymmetry proofs live on this).
    """

    anchor = LieBracketVF
    name = "bracket orientation: [B, A] = −[A, B], [A, A] = 0"

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        # the caller's registry: the operands' declarations (a coefficient
        # function f of [fX, Y]) are what types the theorem's goal (K-SAG F25)
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, LieBracketVF):
            return False
        # THE slot symmetry (LieBracketVF.slot_symmetry: alternating) and
        # THE canonical slot order (algorithms.symmetry_canon): the zero
        # [A, A] = 0 only for a defined, typed A (K-SAG F25, T1-S2). Two
        # different slots: the canonical order IS the structural order, so
        # the cheap order test decides (the rewrite builds the same answer)
        if expr.X == expr.Y:
            return self.rewrite(expr) != expr
        from jacopy.core.order import precedes

        return precedes(expr.Y, expr.X)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.algorithms.symmetry_canon import canonicalize_by_symmetry

        return canonicalize_by_symmetry(expr, self._registry)

    def theorem_proof_builder(self):
        registry = self._registry

        def _builder(matched: Expr) -> "ProofChain":
            # Antisymmetry proved on a generic auxiliary function (agreement on
            # generators), for the matched operands, in the caller's registry
            # (the operands' types). The probe comes from THE generic-function
            # judge: a fresh ProbeFunction avoiding the matched operands and
            # every name the registry speaks of, declared NOWHERE (F25-5 lane D,
            # C probe sweep: the registry-free branch built Symbol("f_aux")
            # without any avoid check)
            from jacopy.proof.kernel.extensionality import fresh_generic_function
            from jacopy.proof.registry_facts import current_context

            reg = registry
            if reg is None:
                # an engine built without a registry: the proof's own registry types
                # the operands (as zero_node reads it)
                ctx = current_context()
                reg = ctx[0] if ctx is not None else None
            probe = fresh_generic_function(avoid=(matched,), hint="f_aux", registry=reg)
            return prove_antisymmetry(matched.X, matched.Y, probe.atom, registry=reg).require()

        return _builder


def _zero_bracket(expr: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """``[0, Y]`` / ``[X, 0]`` with the other slot a typed vector field: THE
    multilinear zero of the bracket (:func:`~jacopy.proof.kernel.extensionality.zero_node`,
    the zero table every node shares; ``[0, a]`` of a 1-form ``a`` is no
    zero, it is ill-typed)."""
    from jacopy.proof.kernel.extensionality import zero_node

    return (expr.X == Integer(0) or expr.Y == Integer(0)) and zero_node(expr, registry)


class LieBracketZeroDefinition(Definition):
    """``[0, Y] → 0`` and ``[X, 0] → 0`` for a typed vector field ``X`` / ``Y``.

    The bracket is the commutator of derivations, ``[X, Y](f) = X(Y f) −
    Y(X f)``; with one slot the zero derivation both terms vanish, so the
    bracket is the zero vector field. A theorem of that definition: its
    proof (agreement on a generic function over the bare commutator
    engine, non-circular) is the rule's ``theorem_proof_builder``. Always on
    in the tangent engine (F25-5 lane D, MERGE-F25-5 item: ``[0, Y]_VF`` was
    inert under ``expand`` while ``prove`` closed it).
    """

    anchor = LieBracketVF
    name = "Lie bracket of the zero vector field: [0, Y] = 0, [X, 0] = 0"

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return isinstance(expr, LieBracketVF) and _zero_bracket(expr, self._registry) \
            and typed_site(expr, self._registry)

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)

    def theorem_proof_builder(self):
        registry = self._registry

        def _builder(matched: Expr) -> ProofChain:
            from jacopy.proof.strategies import AgreementOnGenerators
            from jacopy.proof.validity import GenericFunctions

            probe = GenericFunctions(avoid=(matched,), registry=registry, hint="h")
            return _kernel_prove(
                matched, Integer(0), method=AgreementOnGenerators(probe), registry=registry,
                engine=_bare_commutator_engine(registry),
            ).require()

        return _builder


class LieBracketLeibnizDefinition(Definition):
    """The ``C^∞``-module structure of the Lie bracket — THEOREMS from
    the commutator definition, packaged as one derived rule:

    * ``[fX, Y] → f·[X,Y] − Y(f)·X``  (left Leibniz),
    * ``[X, fY] → f·[X,Y] + X(f)·Y``  (right Leibniz),
    * ``[X + X', Y] → [X,Y] + [X',Y]`` (and in the second slot),
    * ``Neg`` pull-out, ``[0, Y] → 0``.

    Each is provable by acting on a generic function and agreeing on
    generators; the proof builder derives exactly that from an engine
    WITHOUT this rule (non-circular). NOT registered in the tangent
    engine (the tangent proofs are pinned to bracket atoms staying
    inert at section level); packages opt in — the metric-affine engine
    needs it for the torsion/curvature tensoriality theorems.
    """

    anchor = LieBracketVF
    name = (
        "Lie bracket module structure (derived): [fX,Y] = f[X,Y] − "
        "Y(f)X, [X,fY] = f[X,Y] + X(f)Y, bilinear over sums"
    )

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr):
        from jacopy.central.calculus.scalars import scalar_split

        return scalar_split(expr, self._registry)  # THE pull-out (a zero factor stays in the slot)

    def _splittable(self, slot: Expr) -> bool:
        if isinstance(slot, (Sum, Neg)):
            return True
        return self._scalar_split(slot) is not None

    def _zero(self, expr: Expr) -> bool:
        # [X, 0] = 0 drops X: THE multilinear zero (X a vector field; K-SAG MERGE2), one
        # predicate with LieBracketZeroDefinition
        return _zero_bracket(expr, self._registry)

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, LieBracketVF) and (
            self._splittable(expr.X) or self._splittable(expr.Y) or self._zero(expr)
        )

    def rewrite(self, expr: Expr) -> Expr:
        X, Y = expr.X, expr.Y
        if self._zero(expr):
            return Integer(0)
        if isinstance(X, Sum):
            return Sum(*(LieBracketVF(c, Y) for c in X.children))
        if isinstance(X, Neg):
            return Neg(LieBracketVF(X.arg, Y))
        split = self._scalar_split(X)
        if split is not None:
            f, core = split
            return Sum(
                Product(f, LieBracketVF(core, Y)),
                Neg(Product(Act(Y, f), core)),
            )
        if isinstance(Y, Sum):
            return Sum(*(LieBracketVF(X, c) for c in Y.children))
        if isinstance(Y, Neg):
            return Neg(LieBracketVF(X, Y.arg))
        f, core = self._scalar_split(Y)
        return Sum(
            Product(f, LieBracketVF(X, core)),
            Product(Act(X, f), core),
        )

    def theorem_proof_builder(self):
        registry = self._registry

        def _builder(matched: Expr) -> ProofChain:
            # THE library proof (K-SAG F25-4, C M-2): agreement on a certified
            # generic function, proposed by AgreementOnGenerators over the bare
            # commutator engine (non-circular: this rule is not in it) and
            # sealed by THE kernel — no hand-built step. The probe is a fresh
            # ProbeFunction declared NOWHERE, so the caller's registry is never
            # written to (C K-1: the h_auxN declarations are gone)
            from jacopy.proof.strategies import AgreementOnGenerators
            from jacopy.proof.validity import GenericFunctions

            after = self.rewrite(matched)
            probe = GenericFunctions(avoid=(matched, after), registry=registry, hint="h")
            return _kernel_prove(
                matched, after, method=AgreementOnGenerators(probe), registry=registry,
                engine=_bare_commutator_engine(registry),
            ).require()

        return _builder


# --------------------------------------------------------------------- #
# Theorems — proved from the canonical definition                       #
# --------------------------------------------------------------------- #


def _bare_commutator_engine(registry: Optional[PropertyRegistry]):
    """The commutator definition and nothing else — used by the proofs
    of theorems that themselves BACK engine rules (antisymmetry backs
    the orientation rule), so their derivations stay non-circular."""
    from jacopy.proof.expansion import (
        ActOverSumOpDefinition,
        ExpansionEngine,
    )

    return ExpansionEngine(
        [
            ActOverSumOpDefinition(),
            LieBracketActionDefinition(registry),
            ScalarActAsMultiplicationDefinition(registry),
        ],
        registry=registry,
    )


@prover()
def prove_antisymmetry(
    X: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``[X, Y](f) = −[Y, X](f)`` (antisymmetry on a generic
    function) — from the commutator definition ONLY: this theorem
    backs the orientation rule, so its derivation must not use the
    full engine (the orientation rule would fire on ``[Y, X]`` and
    the proof would be circular)."""
    lhs = Act(lie_bracket(X, Y), f)
    rhs = Neg(Act(lie_bracket(Y, X), f))
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_bare_commutator_engine(registry))


@prover()
def prove_jacobi(
    X: Expr,
    Y: Expr,
    Z: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove the Jacobi identity on a generic function:

    ``[X, [Y, Z]](f) + [Y, [Z, X]](f) + [Z, [X, Y]](f) = 0``.
    """
    lhs = Sum(
        Act(lie_bracket(X, lie_bracket(Y, Z)), f),
        Act(lie_bracket(Y, lie_bracket(Z, X)), f),
        Act(lie_bracket(Z, lie_bracket(X, Y)), f),
    )
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


#: Unambiguous name of the vector-field Jacobi theorem:
#: ``prove_jacobi`` alone is also
#: :func:`jacopy.proof.verifier.prove_jacobi`, the bracket-generic
#: graded Jacobi prover. Same function object.
prove_lie_jacobi = prove_jacobi


def jacobi_combination_theorems(
    X: Expr,
    Y: Expr,
    Z: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    engine=None,
) -> Tuple["Theorem", "Theorem"]:
    """The SECTION-LEVEL Jacobi instance for ``(X, Y, Z)`` — the
    canonical-form combination
    ``[X,[Y,Z]] + [Y,[Z,X]] + [Z,[X,Y]]`` (engine-normalized) equals
    zero — as a citable :class:`Theorem` pair (both signs, since a
    residual may surface negated).

    Proof: agreement on a certified generic function (THE kernel's
    :class:`~jacopy.proof.strategies.AgreementOnGenerators` over
    :class:`~jacopy.proof.validity.GenericFunctions`: a vector field
    vanishing on all functions is zero) — a replayed chain; the negated
    instance is the same chain inside the negation
    (:func:`jacopy.proof.result.negated_chain`). The tangent analogue of the algebroid
    Jacobiator-instance theorems; torsionful Bianchi
    identities consume it.

    ``engine`` chooses the NORMALIZATION engine (default: the tangent
    engine); pass the engine the citation will run under, so the
    theorem's left-hand side matches that engine's normal form
    structurally. The proof leg is always tangent-pure.
    """
    from jacopy.algorithms.simplify import simplify
    from jacopy.proof.normalize import normalize
    from jacopy.proof.step import ProofStep
    from jacopy.proof.theorems import Theorem

    combination = Sum(
        lie_bracket(X, lie_bracket(Y, Z)),
        lie_bracket(Y, lie_bracket(Z, X)),
        lie_bracket(Z, lie_bracket(X, Y)),
    )
    # Normalize to the engine's canonical form (orientation sort) so
    # the cited rule matches residuals structurally.
    eng = engine if engine is not None else _engine(registry)
    normalized = normalize(eng, combination, registry).require("lie_jacobi theorem lhs").expr

    # V = 0 as an OBJECT equality of vector fields: agreement on a
    # certified generic function (a vector field killing it kills every
    # function), THE kernel's replayed chain (K-SAG F25 round 2; it was a
    # hand "agreement on generators" step over the function-level proof)
    from jacopy.proof.result import negated_chain
    from jacopy.proof.strategies import AgreementOnGenerators
    from jacopy.proof.validity import GenericFunctions

    probe = GenericFunctions(avoid=(normalized, X, Y, Z), registry=registry,
                             hint=getattr(f, "name", "f") or "f")
    sub = _kernel_prove(normalized, Integer(0), engine=_engine(registry), registry=registry,
                        method=AgreementOnGenerators(probe))
    chain = sub.require()
    names = (X._repr_inner(), Y._repr_inner(), Z._repr_inner())
    thm = Theorem(
        name="lie_jacobi_" + "_".join(names),
        statement=(
            f"[{names[0]},[{names[1]},{names[2]}]] + "
            f"[{names[1]},[{names[2]},{names[0]}]] + "
            f"[{names[2]},[{names[0]},{names[1]}]] = 0"
        ),
        lhs=normalized,
        rhs=Integer(0),
        proof=chain,
        generality="instance",
        from_axioms=("Lie bracket definition",),
        notes="section-level Jacobi via agreement on a certified generic function",
    ).with_structural_requires(registry)
    neg_lhs, neg_chain = negated_chain(normalized, chain, registry)
    thm_neg = Theorem(
        name=thm.name + "_neg",
        statement=f"−({thm.statement})",
        lhs=neg_lhs,
        rhs=Integer(0),
        proof=neg_chain,
        generality="instance",
        from_axioms=thm.from_axioms,
    ).with_structural_requires(registry)
    return thm, thm_neg


@prover()
def prove_leibniz_second_slot(
    X: Expr,
    f: Expr,
    Y: Expr,
    g: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``[X, fY](g) = X(f)·Y(g) + f·[X, Y](g)`` (the Leibniz /
    ``C^∞(M)``-module property in the second slot, on a generic
    function ``g``).

    ``fY`` enters as the operator ``Product(f, Y)``; its action
    unfolds through the composition pass and
    :class:`ScalarActAsMultiplicationDefinition`.
    """
    lhs = Act(lie_bracket(X, Product(f, Y)), g)
    rhs = Sum(
        Product(Act(X, f), Act(Y, g)),
        Product(f, Act(lie_bracket(X, Y), g)),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_additivity_second_slot(
    X: Expr,
    Y: Expr,
    Z: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``[X, Y + Z](f) = [X, Y](f) + [X, Z](f)`` (ℝ-linearity,
    additive part)."""
    lhs = Act(lie_bracket(X, Sum(Y, Z)), f)
    rhs = Sum(
        Act(lie_bracket(X, Y), f),
        Act(lie_bracket(X, Z), f),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_scalar_homogeneity(
    c: int,
    X: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``[c·X, Y](f) = c·[X, Y](f)`` for a numeric constant
    ``c`` (ℝ-linearity, homogeneous part).

    Constants pass through the bracket — unlike smooth functions,
    whose first-slot behaviour picks up the extra ``−Y(f)·X`` term
    (see :func:`prove_first_slot_function_linearity`).
    """
    if not isinstance(c, int):
        raise TypeError("prove_scalar_homogeneity expects an int constant")
    coeff = Integer(c)
    lhs = Act(lie_bracket(Product(coeff, X), Y), f)
    rhs = Product(coeff, Act(lie_bracket(X, Y), f))
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_first_slot_function_linearity(
    f: Expr,
    X: Expr,
    Y: Expr,
    g: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``[fX, Y](g) = f·[X, Y](g) − Y(f)·X(g)`` (the mirrored
    first-slot property; equivalent to Leibniz + antisymmetry)."""
    lhs = Act(lie_bracket(Product(f, X), Y), g)
    rhs = Sum(
        Product(f, Act(lie_bracket(X, Y), g)),
        Neg(Product(Act(Y, f), Act(X, g))),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))
