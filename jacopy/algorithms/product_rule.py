"""
Graded Leibniz expansion.

Rewrites every :class:`Act` node ``D(x)`` by pushing the operator
through sums (R-linearity) and products (graded Leibniz):

* ``D(a + b) → D(a) + D(b)``
* ``D(−a) → −D(a)``
* ``D(a*b*c) → D(a)*b*c + (−1)^{|D||a|} a*D(b)*c
               + (−1)^{|D|(|a|+|b|)} a*b*D(c)``

For the Leibniz expansion the degrees of the factors must be
determinable, either because the factor is a :class:`Derivation`
(self-describing), a numeric literal (degree 0), or registered as
:class:`Scalar`/:class:`Graded` in the supplied registry. An
undetermined factor raises :class:`ValueError`: the modelling gap is
something the user needs to fix, not something we should silently paper
over with a zero-degree assumption.

Who is split (default-reject): the graded Leibniz rule is applied only to a
certified
derivation — a :class:`Derivation` not marked ``leibniz = False``, an
operator declaring ``leibniz = True``, or a commutator of two such. An
operator may take the decision itself through the PROTOCOL

    ``op.splits_over_product(arg, registry) -> bool``

(``arg`` the Product/Wedge operand): ``False`` keeps ``Act(op, arg)``
unexpanded (e.g. a Lie-derivative model that is not Leibniz in that
slot), ``True`` splits; a :class:`Derivation` without the method
behaves as ``True``. ``leibniz = False`` operators are C∞-linear
(scalars pull out); ``section_value = True`` (from which a
:class:`Derivation`'s ``leibniz`` is derived) marks a section-valued
atom that is a Derivation only for slot plumbing — its ``Act`` stays
inert. On a class written outside the library these attributes are the
caller's declarations: used, and recorded as ``caller`` requirements
(:func:`jacopy.core.trust.declared_attr`). A certified scalar function in operator position
multiplies; every other operator is only ℝ-linear (sums, signs and
numeric factors pass through). :class:`~jacopy.central.calculus.bracket_calculus.ActExpansionDefinition`
delegates here, so the engine rule follows the same protocol.

The pass is bottom-up and inert on nodes that aren't :class:`Act` at
their head: inner structure inside the argument is expanded first, so
``D(E(a*b))`` first expands the inner ``E`` Leibniz then the outer
``D``. Outer derivation degrees see the *expanded* operand structure.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from jacopy.algebra.commutator import Commutator, is_certified_derivation, unfolded_commutator
from jacopy.algebra.derivation import Act, Derivation, degree_of
from jacopy.algorithms.base import Algorithm, iter_pass_nodes, pass_edges, pass_scope
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum, library_numeral
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.trust import declared_attr as _declared_attr
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)
from jacopy.core.trust import declared_value as _declared_value


# --------------------------------------------------------------------- #
# Public entry                                                           #
# --------------------------------------------------------------------- #


def product_rule(
    expr: Expr, registry: Optional[PropertyRegistry] = None
) -> Expr:
    """Recursively expand every ``Act`` via graded Leibniz and linearity.

    Bottom-up: the edges are expanded first, so inner ``Act`` nodes are
    simplified before their outer enclosing ``Act`` looks at them — every
    edge, the ``rewritable_slots`` as the children (THE descent of the tree
    passes, :func:`jacopy.algorithms.base.pass_edges`; K-SAG F26-MEK item
    6: ``ι_(X(f·g)·Y)`` is expanded as ``X(f·g)·Y`` is). A node without
    edges passes through untouched.

    Outside a proof, a rewrite may use generic conditions (e.g. k > 0) that
    are not recorded; only prove/certify results carry recorded requirements.
    """
    old = pass_edges(expr)
    if not old:
        return expr

    with pass_scope(expr):
        new_edges = tuple(product_rule(e, registry) if isinstance(e, Expr) else e for e in old)

    from jacopy.core.trust import library_node  # noqa: WPS433

    if isinstance(expr, Act) and library_node(expr):
        op, arg = new_edges
        return _expand_act(op, arg, registry)

    from jacopy.core.fields import rebuild  # noqa: WPS433

    return rebuild(expr, new_edges)


# --------------------------------------------------------------------- #
# Act-specific expansion                                                 #
# --------------------------------------------------------------------- #


def _expand_act(
    op: Expr, arg: Expr, registry: Optional[PropertyRegistry]
) -> Expr:
    """Apply linearity + graded Leibniz to a single ``Act`` node.

    When ``op`` is itself a :class:`Product` of operators, i.e. an
    explicit composition ``D1 ∘ D2 ∘ … ∘ Dn``, the application is
    unfolded right-to-left into nested ``Act`` nodes and each layer is
    expanded in turn. That is the only place in the algorithm where
    derivation composition actually acts on an operand; at
    :class:`Act` construction it stays inert.

    Scalar-level linearity on the operator side, ``Neg(op)`` and the
    zero operator ``Integer(0)``, is peeled here too. Commutator
    expansion routinely generates ``Act(Neg(compose(D1, D2)), x)``
    shapes; pulling the sign out and recursing lets the composition
    unfold through the negation instead of stalling.

    A caller's subclass of a concrete library class is never read or
    expanded as the library class (K-SAG F26 C, THE gate
    :func:`jacopy.core.trust.library_rewrite_allowed`, asked of the node this
    rewrites, ``Act(op, arg)``, KC M-3): the argument is an operand — a
    caller's node there, or among the factors of a product argument, is
    opaque (``[X, Y](MyInterior(X)(a))`` unfolds, ``X(TP·g)`` splits) and
    never read as the library class (``X(MyPower(f, 2))`` and ``X(MySum(f,
    g))`` stay inert; :func:`jacopy.core.trust.library_instance`). An
    operator that is a caller's node stays inert — unless the caller's class
    states its own product rule (``leibniz`` / ``splits_over_product``, read
    as the caller's recorded statement by :func:`_product_mode`).
    """
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    site = Act(op, arg)
    own = _operator_rule(op)
    if own is None:
        return site
    caller_head = not own  # a caller's operator stating its own product rule: its head is its record
    if not library_rewrite_allowed(site, (op, arg), declared_head=caller_head):
        return site
    if library_instance(op, Neg):
        return Neg(_expand_act(op.arg, arg, registry))
    if library_instance(op, Sum):
        # Operator-side additivity: a sum of operators acts pointwise,
        # (D1 + D2)(x) = D1(x) + D2(x). Slot rewrites routinely leave
        # Sum-headed operators inside Act nodes (e.g. a sharp whose
        # 1-form slot expanded into a sum).
        return Sum.make(
            *(_expand_act(o, arg, registry) for o in op.children)
        )
    if library_numeral(op) and op == Integer(0):
        from jacopy.proof.kernel.extensionality import zero_by_linearity  # noqa: WPS433

        # the zero operator: 0(x) = 0 by THE multilinear zero (x typed:
        # 0(0^(−1)) is not 0; K-SAG MERGE2)
        return Integer(0) if zero_by_linearity(op, "operator", ((arg, "any"),), registry) else Act(op, arg)
    if library_numeral(arg) and arg == Integer(0):
        from jacopy.proof.kernel.extensionality import zero_by_linearity  # noqa: WPS433

        if not zero_by_linearity(arg, "any", ((op, "operator"),), registry):
            return Act(op, arg)  # D(0) drops D: only for a typed operator (K-SAG MERGE2)
        # Every graded derivation is linear, so D(0) = 0 regardless of
        # the specific operator. Dropping this eagerly keeps axiom
        # residues like Act(d, Act(d², x))=Act(d, 0) from surviving into
        # later passes that would otherwise stall waiting for an engine
        # rewrite that never fires on this surviving shape.
        return Integer(0)
    if library_numeral(arg) and _is_certified_derivation(op, registry):
        # Derivations annihilate numeric constants: D(1) = D(1·1) =
        # 2·D(1) forces D(1) = 0, and linearity gives D(c) = 0. This is
        # what makes ℝ-homogeneity [c·X, Y] = c·[X, Y] close — the
        # Leibniz split of Y(c·g) leaves a Y(c)·g term that must die.
        return Integer(0)
    if registry is not None and (arg.is_atom or library_instance(arg, (Neg, Sum, Product))) and _annihilates(op, arg, registry):
        # The Scalar CONTRACT (core.properties.Scalar): a Scalar-declared atom
        # (scalars.is_real_constant) is an ℝ-constant,
        # so a derivation kills it exactly like a numeral — the same
        # contract under which sort_product lets it commute past a
        # derivation (D∘c = c∘D + D(c) = c∘D). Declaring Scalar on a
        # symbol with a non-zero derivative is a contradiction (use
        # Graded(0) for a function).
        return Integer(0)
    if _declared_attr(arg, "is_constant", False, statement="is constant") and _is_certified_derivation(op, registry):
        # The is_constant protocol: atoms marking themselves constant
        # (e.g. the Kronecker delta) are likewise annihilated. This is
        # what closes frame identities like de^c(e_a, e_b) = -γ^c_ab,
        # whose Palais unroll produces e_a(δ^c_b) terms.
        return Integer(0)
    if library_instance(op, Product) and any(c == Integer(0) for c in op.children):
        # a composition with a zero factor applied to ``arg`` drops BOTH the
        # composition and ``arg``: THE multilinear zero asks for the zero
        # operator AND the argument typed (K-SAG F25, K2 S-1: (0·X)(0^(−1))
        # and (X·0)(T(g)) are not 0); otherwise it stays inert
        from jacopy.proof.kernel.extensionality import zero_by_linearity  # noqa: WPS433

        return Integer(0) if zero_by_linearity(op, "operator", ((arg, "any"),), registry) else Act(op, arg)
    if library_instance(op, Product) and op.children:
        result = arg
        for d in reversed(op.children):
            result = _expand_act(d, result, registry)
        return result
    if type(op) is Commutator:
        # the graded commutator acting is its definition, [A, B](x) =
        # A(B(x)) − (−1)^{|A||B|} B(A(x)) (expand_commutator, THE sign);
        # a symbolic parity or a caller's operand keeps it inert (K-SAG F25G4
        # K3c M-5, K3a K-1; THE predicate unfolded_commutator)
        unfolded = unfolded_commutator(op, registry)
        if unfolded is None:
            return Act(op, arg)
        return _expand_act(unfolded, arg, registry)
    from jacopy.central.calculus.scalars import is_pullable_scalar, is_scalar_function

    if not isinstance(op, Derivation) and is_scalar_function(op, registry):
        # A CERTIFIED scalar function in operator position is a
        # coefficient (compositions like f·X put scalars there): it
        # acts by multiplication, NEVER by Leibniz — splitting s(ab)
        # into s(a)b + a·s(b) double-counts to 2s·ab. "Degree 0" alone
        # is NOT that certificate: Λ♯(dh)
        # from the public Sharp has degree −1+1 = 0 but is a vector
        # field.
        return Product(op, arg)
    # Every operator in Act position is additive (ℝ-linear).
    if library_instance(arg, Sum):
        return Sum.make(
            *(_expand_act(op, c, registry) for c in arg.children)
        )
    if library_instance(arg, Neg):
        inner = _expand_act(op, arg.arg, registry)
        return Neg(inner)
    from jacopy.core.expr import Power as _Power

    if library_instance(arg, _Power):
        # a natural power IS its n-fold product (Power.natural_expansion,
        # K1-8): D(f**n) is D of that product (Leibniz then applies
        # exactly as to f·…·f); any other exponent stays inert
        expansion = arg.natural_expansion()
        if expansion is not None:
            return _expand_act(op, expansion, registry)
        return _power_rule(op, arg, registry)
    from jacopy.core.wedge import Wedge as _Wedge

    if library_instance(arg, Product):
        from jacopy.central.objects.kind import is_function_composition  # noqa: WPS433

        if is_function_composition(arg, registry):
            # X·u is the COMPOSITION X∘u by THE product typing, an operator: no
            # graded Leibniz of a value applies (K-SAG F25-T4; the module
            # product is spelled u·X or X∧u)
            return Act(op, arg)
        valued = _valued_form_split(op, arg, registry)
        if valued is not None:
            return valued
    if library_instance(arg, (Product, _Wedge)):
        mode = _product_mode(op, arg, registry)
        if mode == "leibniz":
            try:
                if library_instance(arg, Product):
                    return _expand_leibniz(op, arg, registry)
                # Graded Leibniz over the WEDGE product (the wedge is
                # the graded product of forms):
                # D(α∧β) = D(α)∧β + (−1)^{|D||α|} α∧D(β) + …
                # — every child but the last is passed by D: THE order judgment reads it first (K-SAG
                # F25-6 lane O; a conflicting child has no one degree, so no sign)
                from jacopy.central.calculus.scalars import order_passable, passes_written_content  # noqa: WPS433

                # whatever D's degree: a degree-0 D passes them too (K-SAG F26-O r3 item 7); and what
                # D writes before its operand (MERGE-F26-OC fix round 1, canonical-reading pass set)
                if not all(order_passable(c, registry).admits for c in arg.children[:-1]) \
                        or not passes_written_content(op, arg.children[:-1], registry):
                    return Act(op, arg)
                return _expand_wedge_leibniz(op, arg, registry)
            except ValueError:
                # a factor whose degree is undeclared, or a symbolic sign
                # parity: the split cannot be signed — the application
                # stays inert (never a wrong sign, never an exception out of
                # a normalizer: K-SAG F25-R, T2a K6 d(σ_p ∧ α), d(u·h))
                return Act(op, arg)
        if mode == "cinf-linear" and library_instance(arg, Product):
            # LINEAR-ONLY C∞-linear operator (e.g. the multivector
            # interior ι_P for p ≥ 2 — a COMPOSITION of derivations,
            # not a derivation): scalar factors pull out, no Leibniz
            # split. Over a Wedge it stays inert. THE pull-out (a zero stays): in THE canonical
            # reading the operand is written first (ι_P w = ⟨w, P⟩), so its leading factors are
            # pulled in place and nothing but the content the operator writes before its operand
            # is passed (MERGE-F26-OC fix round 2, item 3; lead decision A)
            from jacopy.central.calculus.scalars import slot_split, written_before_operand  # noqa: WPS433

            split = slot_split(arg, registry, passes=written_before_operand(op), anywhere=True)
            if split is None:
                return Act(op, arg)
            scalar, core = split
            coeffs = list(scalar.children) if library_instance(scalar, Product) else [scalar]
            return Product(*coeffs, _expand_act(op, core, registry))
        if mode == "linear" and library_instance(arg, Product):
            # uncertified operator: ℝ-linearity only — NUMERIC factors
            # pull out (X_h(2·a) = 2·X_h(a)), functions do not; a numeral passes the operator
            return _pull_out(
                op, arg, registry,
                lambda c, _r: library_numeral(c) and is_pullable_scalar(c, _r, passes=(op,)),
            )
        # "blocked" (the operator declined via splits_over_product),
        # or a Wedge under a non-Leibniz operator: inert.
        return Act(op, arg)
    # Atom or other compound (Act, Commutator, ...): leave inert.
    return Act(op, arg)


def _valued_form_split(op: Expr, prod: Product, registry):
    """``ι_X`` on an E-valued form ``α_1·…·α_k·u`` (K-SAG F25-T4): the interior
    product of Ω(M; E) acts on the FORM part only, ι_X(α ⊗ u) = ι_X α ⊗ u — the
    value ``u`` (a vector, a section, a multivector) is no form and is never
    contracted (the generic Leibniz split produced the ill-typed ι_X u). The
    value has degree 0 in the form grading, so it moves to the right freely.
    ``None`` when ``prod`` is no valued form or ``op`` no TM interior."""
    from jacopy.central.objects.interior import Interior  # noqa: WPS433
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433

    if type(op) is not Interior or kind_of(prod, registry).kind != "valued_form":
        return None
    kinds = [kind_of(c, registry).kind for c in prod.children]
    forms = [c for c, k in zip(prod.children, kinds) if k in ("function", "form", "zero")]
    values = [c for c, k in zip(prod.children, kinds) if k not in ("function", "form", "zero")]
    if len(values) != 1 or not forms or "valued_form" in kinds:
        # a valued form among the factors (α·(β·u)) is no value: ι_X contracts its form part too, by the graded
        # Leibniz split over the factors (K-SAG F26-T fix round 5: ι_X(α·(β·u)) gave ι_X α·(β·u), the term
        # −α·ι_X(β·u) dropped)
        return None
    form_part = forms[0] if len(forms) == 1 else Product(*forms)
    return Product(_expand_act(op, form_part, registry), values[0])


def _pull_out(op: Expr, prod: Product, registry, is_coefficient) -> Expr:
    """``op(c₁⋯c_k·r) → c₁⋯c_k·op(r)`` for the factors accepted by
    ``is_coefficient`` (requires at least one coefficient and one
    remaining factor; otherwise inert). One classification pass."""
    coeffs: List[Expr] = []
    rest: List[Expr] = []
    for c in prod.children:
        (coeffs if is_coefficient(c, registry) else rest).append(c)
    if coeffs and rest:
        core = rest[0] if len(rest) == 1 else Product(*rest)
        return Product(*coeffs, _expand_act(op, core, registry))
    return Act(op, prod)


_ANNIHILATES = None


def _annihilates(op: Expr, arg: Expr, registry: PropertyRegistry) -> bool:
    """:func:`jacopy.central.calculus.scalars.annihilates`, resolved
    once (the calculus layer sits above the algorithms, so the import
    is late — but cached: no import machinery on the hot path)."""
    global _ANNIHILATES
    if _ANNIHILATES is None:
        from jacopy.central.calculus.scalars import annihilates  # noqa: WPS433

        _ANNIHILATES = annihilates
    return _ANNIHILATES(op, arg, registry)


#: the Leibniz certificate (one definition, in the algebra layer)
_is_certified_derivation = is_certified_derivation


def _power_rule(op: Expr, arg, registry) -> Expr:
    """``D(b^e) = e·b^(e−1)·D(b)`` for a numeral, non-natural ``e`` (``b^(−1)``,
    ``b^(1/2)``) of a FUNCTION ``b`` and an operator that is Leibniz on the
    products of ``b`` (:func:`_product_mode`): the Leibniz rule on
    ``b^e·b^(−e) = 1`` (``D(1) = 0``) and on ``(b^(1/q))^q = b`` gives exactly
    this on the domain the gate records the power's condition on (K-SAG F25-5
    P, F25G4 T2a M-2: ``X(f^(−1)) = −f^(−2)·X(f)``). Anything else stays
    inert (a symbolic exponent, a non-scalar base, a non-Leibniz operator).

    The rewrite DECLARES what it needs (K-SAG F25-6 pilot P1; lead decisions
    Q2 and Q3): ``b^e`` and ``b^(e−1)`` are defined — judged in FULL mode
    (THE library normal form of the base: ``X((f − f)^(1/2))`` is the
    derivative of ``0^(1/2) = 0``, no ``0^(−1/2)`` is produced; the
    conditions ``b > 0`` / ``b ≠ 0`` of ``b^(e−1)`` for ``e < 1`` are recorded
    as this pass's hypotheses: G5-3) — and ``b`` commutes with ``D(b)`` (a
    ``NonCommuting`` base keeps the Act inert: ``d(f2^(−1)) ≠ −f2^(−2)·df2``,
    G5-1). Note (KP K-9): on ``b ≥ 0`` a power ``b^e`` with ``e > 1`` and an
    even denominator (``f^(3/2)``) is C¹ but not C^∞ (``|x|³`` for ``f = x²``);
    the rule is the C¹ chain rule, exact on the recorded domain."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433
    from jacopy.core.expr import Integer as _Int, Power as _Power, Rational as _Rat
    from jacopy.proof.judgment import FULL, Commutes, PowerDefined, admit  # noqa: WPS433 - above algorithms

    frac = arg.exponent_value()  # THE numeral reading of the exponent (Neg(1) is −1)
    if frac is None:
        return Act(op, arg)
    base = arg.base
    if kind_of(base, registry).kind != "function" or kind_of(arg, registry).kind != "function":
        return Act(op, arg)
    if _product_mode(op, Product(base, base), registry) != "leibniz":
        return Act(op, arg)
    low = frac - 1
    coeff = _Int(frac.numerator) if frac.denominator == 1 else _Rat(frac.numerator, frac.denominator)
    lowered = _Power(base, _Int(low.numerator) if low.denominator == 1 else _Rat(low.numerator, low.denominator))
    derivative = _expand_act(op, base, registry)
    if not admit([PowerDefined(arg), PowerDefined(lowered), Commutes(base, derivative)], registry, mode=FULL,
                 site="product_rule._power_rule", record=True):
        return Act(op, arg)
    return Product(coeff, lowered, derivative)


def _operator_rule(op: Expr) -> Optional[bool]:
    """THE one question :func:`_expand_act` and :func:`_product_mode` ask of an
    operator before the library's product rule may act through it (K-SAG F26
    C, step 10, MERGE-F26-OC: one call where there were two spellings):
    ``True`` — the library's own operator (THE predicate
    :func:`jacopy.core.trust.library_node`); ``False`` — a caller's subclass
    of a concrete library operator class that states its own product rule
    (``leibniz`` / ``splits_over_product``, the caller's recorded statement);
    ``None`` — a caller's operator that states nothing: the library's rule
    does not fire on it (inert)."""
    from jacopy.core.trust import library_node, user_stated  # noqa: WPS433

    if library_node(op):
        return True
    if user_stated(op, "leibniz") or user_stated(op, "splits_over_product"):
        return False
    return None


def _product_mode(op: Expr, arg: Expr, registry) -> str:
    """How ``op`` acts on the product ``arg`` (a Product or Wedge):

    * ``"blocked"`` — ``op.section_value`` (a value, not an operator:
      ``Act`` on it is undefined);
    * ``"cinf-linear"`` — ``op.leibniz is False`` (C∞-linear, not a
      derivation: scalars pull out, no split);
    * the operator PROTOCOL ``op.splits_over_product(arg, registry)``
      when the operator defines it: ``True`` → ``"leibniz"``,
      ``False`` → ``"blocked"`` (the Act stays inert — e.g. a
      Lie-derivative model that is not Leibniz in that slot);
    * ``"leibniz"`` for a certified derivation
      (:func:`_is_certified_derivation`; the protocol's default for a
      :class:`Derivation` is ``True``, the pre-protocol behaviour);
    * ``"linear"`` otherwise (numeric factors pull out only).
    """
    if getattr(op, "section_value", False):
        # a section-VALUED atom (bracket, Jacobiator, g⁻¹ω, …) that
        # subclasses Derivation only for slot plumbing: Act(value, ·)
        # has no meaning, so neither Leibniz nor a C∞ pull-out applies
        # — inert (default reject). The marker alone suffices.
        return "blocked"
    if _operator_rule(op) is None:
        # a caller's subclass of a CONCRETE library operator class that states nothing of its
        # own: it keeps the library typing, but the library's product rule (its Leibniz or
        # C∞-linearity) is a library rule and does not fire on it (lane C's G4-7 pattern outside
        # the engine; lead decision at MERGE-F25-6). Inert.
        return "blocked"
    if _declared_attr(op, "leibniz", statement="is C∞-linear") is False:
        return "cinf-linear"
    if callable(_declared_value(op, "splits_over_product")):
        split = _declared_attr(op, "splits_over_product", call=(arg, registry), statement="splits over this product")
        return "leibniz" if split else "blocked"
    if _is_certified_derivation(op, registry):
        if not isinstance(op, Derivation):
            # a certified composite (commutator of derivations) splits
            # only when its degree is determinable and when NEITHER
            # component vetoes the split through the protocol —
            # otherwise stay linear instead of raising from inside an
            # engine match
            from jacopy.algebra.commutator import Commutator

            if isinstance(op, Commutator):
                for comp in (op.a, op.b):
                    if _product_mode(comp, arg, registry) != "leibniz":
                        return "linear"
            try:
                degree_of(op, registry)
            except ValueError:
                return "linear"
        return "leibniz"
    return "linear"


def _expand_wedge_leibniz(op: Expr, wedge: Expr, registry) -> Expr:
    """``D(a₁∧…∧a_n) → Σ_i sign_i · a₁∧…∧D(a_i)∧…∧a_n`` with
    ``sign_i = (−1)^{|D|·(|a₁|+…+|a_{i−1}|)}`` — the Wedge twin of
    :func:`_expand_leibniz`.

    WHICH degree ``|a_j|``: the Wedge is the graded product of the
    exterior algebra (forms, or multivectors), so the sign is computed
    in the EXTERIOR grading — the one :func:`degree_of` already uses
    for the Wedge node itself (the ``wedge_degree`` lift). A vector
    field is a 1-vector there (``|X| = 1``) even though its OPERATOR
    degree (as a derivation of functions) is 0; reading the operator
    degree made ``d̃(X∧Y)`` expand to ``d̃X∧Y + X∧d̃Y`` instead of the
    correct ``d̃X∧Y − X∧d̃Y``. See
    :func:`_wedge_factor_degree`. ``|D|`` is the operator's own degree
    (``degree_of(op)``): for the operators that act on a wedge algebra
    that IS their shift in the exterior grading (``d``, ``d̃``: +1;
    ``ι``, ``ι̃_ω``: −1; ``ℒ``: 0).

    A factor whose exterior degree is not determinable (a mixed sum
    ``X + u``, a composition ``X∘Y``, an unknown operator) has no
    well-defined sign: the node is left INERT — never graded by the
    operator degree (default-reject)."""
    from jacopy.core.wedge import Wedge as _Wedge

    factors = tuple(wedge.children)
    deg_op = degree_of(op, registry)
    deg_op_is_zero = deg_op == Degree.const(0)
    degrees: List[Degree] = []
    if not deg_op_is_zero:
        try:
            degrees = [
                _wedge_factor_degree(f, registry) for f in factors[:-1]
            ]
        except ValueError:
            return Act(op, wedge)
    running = Degree.const(0)
    terms: List[Expr] = []
    for i, fac in enumerate(factors):
        if deg_op_is_zero:
            parity = 0
        else:
            sign_exp = deg_op * running
            parity = sign_exp.parity()
            if parity is None:
                raise ValueError(
                    f"Cannot expand wedge Leibniz at factor {i} of "
                    f"{wedge!r}: sign parity is symbolic."
                )
        new_factors = list(factors)
        new_factors[i] = _expand_act(op, fac, registry)
        if _zero_leibniz_term(new_factors, i, registry):
            if not deg_op_is_zero and i + 1 < len(factors):
                running = running + degrees[i]
            continue
        term: Expr = (
            _Wedge(*new_factors)
            if len(new_factors) > 1
            else new_factors[0]
        )
        if parity == 1:
            term = Neg(term)
        terms.append(term)
        if not deg_op_is_zero and i + 1 < len(factors):
            running = running + degrees[i]
    return Sum.make(*terms) if terms else Integer(0)


def _wedge_factor_degree(fac: Expr, registry) -> Degree:
    """Exterior degree of a wedge factor / the sole non-scalar factor
    of a scalar product — the shared rule
    :func:`jacopy.central.objects.kind.wedge_factor_degree` (also used
    by ``degree_of`` of a Wedge). Raises :class:`ValueError` when not
    determinable; never falls back to the operator degree of a
    vector-carrying factor."""
    from jacopy.central.objects.kind import wedge_factor_degree  # noqa: WPS433

    return wedge_factor_degree(fac, registry)


# --- factor classification (one pass per product) --------------------- #

_SCALAR, _FORM, _MULTI, _OTHER = "scalar", "form", "multi", "other"


def _classify(c: Expr, registry) -> Tuple[str, Optional[Degree]]:
    """``(class, exterior degree or None)`` of a product factor, from
    the one type source :func:`~jacopy.central.objects.kind.kind_of`:
    ``scalar`` (function / zero), ``form``, ``multi`` (vector /
    multivector — where a Product would read as a composition), or
    ``other`` (unknown, operator, tensor, mismatch)."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433

    k = kind_of(c, registry)
    if k.kind in ("function", "zero"):
        return _SCALAR, Degree.const(0)
    deg = k.degree if isinstance(k.degree, Degree) else None
    if k.kind == "form" and deg is not None:
        return _FORM, deg
    if k.kind in ("vector", "multivector") and deg is not None:
        return _MULTI, deg
    from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1 K-2)

    lift = own_degree(c, attr="wedge_degree", statement="has this exterior degree")
    if isinstance(lift, Degree):
        return _MULTI, lift
    return _OTHER, None


def _has_multivector_content(c: Expr, registry) -> bool:
    from jacopy.central.objects.kind import has_vector_content  # noqa: WPS433

    return has_vector_content(c, registry)


def _product_degrees(
    factors: Tuple[Expr, ...], classes, registry
) -> Optional[List[Degree]]:
    """Leibniz degrees ``|a_1|, …, |a_{n−1}|`` of a Product, from ONE
    source, or ``None`` when no sound grading exists (the caller then
    distributes a Sum factor or leaves the node inert):

    * scalars count 0; forms their degree (their Product is their
      wedge); a vector / multivector its exterior degree — but only as
      the SOLE non-scalar factor (``s·X`` is the module product ``X∧s``;
      ``X·Y`` is a composition: ``None``);
    * an untyped factor: without vector/multivector content both
      gradings agree and :func:`degree_of` is used (abstract graded
      algebras, operator products — raises when undetermined, as
      before); with such content, the structural exterior degree
      (:func:`_wedge_factor_degree`, e.g. ``d̃X``) when it is the sole
      non-scalar factor, else ``None`` — never the operator degree.
    """
    geometric = sum(1 for cls, _ in classes if cls != _SCALAR)
    out: List[Degree] = []
    for fac, (cls, deg) in zip(factors[:-1], classes[:-1]):
        if cls in (_SCALAR, _FORM):
            out.append(deg)
        elif cls == _MULTI:
            if geometric > 1:
                return None
            out.append(deg)
        elif not _has_multivector_content(fac, registry):
            out.append(_factor_degree(fac, registry))
        elif geometric == 1:
            try:
                out.append(_wedge_factor_degree(fac, registry))
            except ValueError:
                return None
        else:
            return None
    return out


def _distribute_sum_factor(
    op: Expr, prod: Product, registry
) -> Optional[Expr]:
    """ℝ-bilinearity fallback: ``D(a·(b+c)·e) = D(a·b·e) + D(a·c·e)``
    for the first Sum factor (every Act operator is additive and the
    product is multilinear), so a sum of pieces with different
    gradings expands piecewise instead of stalling — consistently with
    the already-split right-hand side."""
    for i, c in enumerate(prod.children):
        if library_instance(c, Sum):
            pieces = []
            for t in c.children:
                kids = list(prod.children)
                kids[i] = t
                pieces.append(_expand_act(op, Product(*kids), registry))
            return Sum.make(*pieces)
    return None


def _expand_leibniz(
    op: Expr, prod: Product, registry: Optional[PropertyRegistry]
) -> Expr:
    """``D(a1*...*an) → Σ_i sign_i * a1*...*D(a_i)*...*an``.

    ``sign_i = (−1)^{|D| * (|a1|+...+|a_{i−1}|)}``, the degrees from
    :func:`_product_degrees` (one source with the Wedge path: the
    exterior grading wherever a vector/multivector is involved).
    Without a sound grading a Sum factor is distributed
    (:func:`_distribute_sum_factor`), otherwise the node stays inert.
    Undecidable sign parity raises. When ``D`` turns a scalar into a
    second (multi)vector next to the existing one, that term is
    rebuilt as their wedge (``d̃(X·u) = d̃X·u − X∧d̃u``).
    """
    factors: Tuple[Expr, ...] = prod.children
    if not factors:
        # Empty product, D(1) = 0. Shouldn't normally arise but
        # handle defensively; Sum.make([]) returns Zero.
        return Integer(0)

    deg_op = degree_of(op, registry)
    # When the derivation has degree 0 the sign vanishes identically,
    # so we don't need factor degrees at all. This is the common case
    # for ordinary (ungraded) derivations and spares the caller from
    # declaring a grading for operand factors that don't have one.
    deg_op_is_zero = deg_op == Degree.const(0)

    from jacopy.central.objects.kind import kind_cache  # noqa: WPS433

    with kind_cache(registry):
        classes = [_classify(c, registry) for c in factors]
        found = (
            None
            if deg_op_is_zero
            else _product_degrees(factors, classes, registry)
        )
    degrees: List[Degree] = []
    # THE order judgment of every factor the operator passes (all but the last; K-SAG F25-6
    # lane O, lead decision 3 of F25G5), whatever its degree (F26-O r3 item 7: a degree-0 D
    # passes them too): a factor whose declarations conflict (a numeral declared of a
    # non-zero degree) is passed by no rule — the node stays inert
    from jacopy.central.calculus.scalars import order_passable, passes_written_content  # noqa: WPS433

    # and the content the operator writes BEFORE its operand (``ι̃_a(f·X)`` IS ``⟨a, f·X⟩``: f passes a;
    # MERGE-F26-OC fix round 1, lead decision "canonical-reading pass set")
    if not all(order_passable(c, registry).admits for c in factors[:-1]) \
            or not passes_written_content(op, factors[:-1], registry):
        return Act(op, prod)
    if not deg_op_is_zero:
        if found is None:
            distributed = _distribute_sum_factor(op, prod, registry)
            return distributed if distributed is not None else Act(op, prod)
        degrees = found

    running = Degree.const(0)  # |a_1| + ... + |a_{i-1}|
    terms: List[Expr] = []
    for i, fac in enumerate(factors):
        if deg_op_is_zero:
            parity = 0
        else:
            sign_exp = deg_op * running
            parity = sign_exp.parity()
            if parity is None:
                raise ValueError(
                    f"Cannot expand Leibniz at factor index {i} of "
                    f"{prod!r}: sign parity is symbolic. Narrow the "
                    "degrees of the left-of-split factors."
                )
        new_factors = list(factors)
        # Recurse on the freshly created Act (the composition branch
        # already does): numeric factors annihilate and Sum factors
        # distribute in the same pass instead of stranding
        # ``D(2)``/``D(a+b)`` nodes into the simplify pipeline.
        new_factors[i] = _expand_act(op, fac, registry)
        if _zero_leibniz_term(new_factors, i, registry):
            # D(a_i) = 0: the whole Leibniz term is the zero OF ITS DEGREE
            # (|D| + Σ|a_j|), not ``0·(the other factors)`` — that product
            # would carry the degree of the others alone (K-SAG F25: Π(0·dη)
            # from ι_U(f)·dη with a 3-form dη in a 2-form slot)
            if not deg_op_is_zero and i + 1 < len(factors):
                running = running + degrees[i]
            continue
        term = _leibniz_term(new_factors, i, classes, registry)
        if parity == 1:
            term = Neg(term)
        terms.append(term)
        if not deg_op_is_zero and i + 1 < len(factors):
            running = running + degrees[i]

    return Sum.make(*terms) if terms else Integer(0)


def _zero_leibniz_term(new_factors: List[Expr], i: int, registry) -> bool:
    """Is the Leibniz term ``a_1⋯D(a_i)⋯a_n`` the zero? THE typing
    (:func:`~jacopy.central.objects.kind.kind_of`) answers about the TERM
    itself: the zero's type is read where it stands (K-SAG F26-MEK, MEK-1:
    one judge; the slot typing of the zero judgment answered this before and
    disagreed with it, ``dt∧ds + t·0`` a 2-form to one and untyped to the
    other). The term is the zero when THE typing reads it as a typed zero: a
    zero factor (``D(a_i) = 0``, a factor ``0`` of the product itself, or the
    zero of a trivial space, ``ι_U(f)`` of a function) beside factors of a
    known type. An ill-typed, undefined or unknown neighbour makes the term a
    mismatch or unknown (``D(1)·0^(−1)``, ``0·(X + u)``): it is kept and
    stays visible. A dropped term is the zero OF ITS DEGREE; written as
    ``0·(the others)`` it would carry the degree of the others alone
    (``ι_U(f)·dη``, K-SAG F25-5 Z)."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - layering: the typing lives in central

    term = Product(*new_factors) if len(new_factors) > 1 else new_factors[0]
    k = kind_of(term, registry)
    return k.known and (k.zero or k.kind == "zero")


def _leibniz_term(
    new_factors: List[Expr], i: int, classes, registry
) -> Expr:
    """Rebuild one Leibniz term. When the product had at most one
    non-scalar factor and ``D(a_i)`` created a second one next to a
    vector/multivector (``X·d̃u``), the product of the two is their
    WEDGE (``X∧d̃u``, order kept, scalars in front) — a Product there
    would read as a composition. A Product of forms stays a Product
    (the library's accepted transient wedge spelling). Only the new
    factor is reclassified."""
    from jacopy.core.wedge import Wedge as _Wedge

    if len(new_factors) == 1:
        return new_factors[0]
    cls = list(classes)
    cls[i] = _classify(new_factors[i], registry)
    geometric = [j for j, (c, _) in enumerate(cls) if c != _SCALAR]
    if len(geometric) <= 1 or not any(
        cls[j][0] == _MULTI for j in geometric
    ):
        return Product(*new_factors)
    if sum(1 for c, _ in classes if c != _SCALAR) > 1:
        return Product(*new_factors)  # was already a multi-factor product
    scalars = [new_factors[j] for j, (c, _) in enumerate(cls) if c == _SCALAR]
    w = _Wedge(*(new_factors[j] for j in geometric))
    return Product(*scalars, w) if scalars else w


def _factor_degree(fac: Expr, registry) -> Degree:
    """``degree_of`` plus the homogeneous-Sum policy the sign
    bookkeeping needs (degree_of deliberately leaves Sums to the
    caller): a Sum whose children all share one determinable degree
    has that degree."""
    try:
        return degree_of(fac, registry)
    except ValueError:
        if library_instance(fac, Sum) and fac.children:
            degs = []
            for c in fac.children:
                degs.append(_factor_degree(c, registry))
            first = degs[0]
            if all(d == first for d in degs[1:]):
                return first
        raise


# --------------------------------------------------------------------- #
# Algorithm wrapper                                                      #
# --------------------------------------------------------------------- #


class ProductRule(Algorithm):
    """:class:`Algorithm` wrapper around :func:`product_rule`.

    ``registry`` is stored on the instance so the generic
    :meth:`Algorithm.run` plumbing stays registry-free.
    """

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def can_apply(self, expr: Expr) -> bool:
        for node in iter_pass_nodes(expr):
            if isinstance(node, Act):
                return True
        return False

    def apply(self, expr: Expr) -> Expr:
        return product_rule(expr, self._registry)
