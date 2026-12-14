r"""
Multilinear evaluation node ``MultiEval(head, *args)``.

Represents the textbook expression ``ω(Y_1, …, Y_p)``, a ``p``-form
``ω`` evaluated against ``p`` vector fields, and its dual
``π(α, β)``, a bivector evaluated against two covectors. Both share
the same algebraic shape: a graded multilinear contract that swallows
``len(args)`` slots. A full evaluation is a function (degree ``0``); a
partial one (fewer arguments than the head takes) is the
``(p − k)``-form THE typing says it is (``kind_of``; the degree law
:func:`~jacopy.algebra.derivation.degree_of` reads it there).

The node intentionally mirrors :class:`~jacopy.calculus.pairing.Pairing`
in spirit: it's an inert structural container. Antisymmetry, slot
linearity, and intrinsic-formula rewrites live in
:mod:`jacopy.calculus.multi_eval_axioms` as engine
:class:`~jacopy.proof.expansion.Definition`'s.

Slot semantics
--------------

* ``slot_kind="vector"``, args are vector fields; ``head`` is a form.
  Plain "form-on-vectors" evaluation, the rank-``p`` generalisation of
  :class:`Pairing`.
* ``slot_kind="covector"``, args are 1-forms; ``head`` is a
  bivector / multivector. Same antisymmetry, dual contract.
* ``slot_kind="mixed"``, args are ``q`` covectors followed by ``r``
  vector fields; ``head`` is a (q, r)-type tensor. Used with
  ``alternating=False`` for plain multilinear tensor evaluation.

The slot kind is CHECKED against the head: when it is omitted it is
read from the head's signature (a form takes vectors, a p-vector
covectors, a (q, r)-tensor mixed slots); an explicit value
contradicting a determinable signature raises
:class:`~jacopy.errors.MultiEvalSlotError`.

Antisymmetry
------------

The ``alternating`` keyword is accepted for compatibility but is
neither identity data nor a certificate: ``MultiEval(w, X, Y)`` and
``MultiEval(w, X, Y, alternating=False)`` are the same node. Whether
the node is antisymmetric in its slots — swapping two args picks up
``-1``, two identical args give ``0`` — is decided by ONE judgment,
:func:`alternation` ``(node, registry)``, from the head alone: a head
certified alternating (its class protocol, or an
``Antisymmetric`` declaration of an opaque head in the registry — an
assumption the step then requires), AND scalar coefficients certified
by the registry (a plain ``Symbol`` is never assumed scalar), AND slot
kinds and arity agreeing with the head's signature when it is known.
Over mixed slots alternation is undefined: ``alternating=True`` with
``slot_kind="mixed"`` raises :class:`~jacopy.errors.MultiEvalSlotError`.

Arity
-----

Arity validation is *not* enforced at construction. A user assembling
``MultiEval(omega, X, Y, Z)`` must themselves know whether ``omega`` is
a 3-form. The reason: ``head`` may be a compound expression like
``Act(d, omega)`` whose degree depends on a registry lookup, and we
don't want the structural Expr layer to take a registry dependency.
A separate helper :func:`validate_arity` exposes the check on demand.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from jacopy.core.expr import Expr, Integer, Neg, Product, Sum, Zero
from jacopy.core.registry import PropertyRegistry


_ALLOWED_SLOT_KINDS = ("vector", "covector", "mixed")


class MultiEval(Expr):
    """Multilinear evaluation ``head(arg_1, …, arg_p)``.

    Parameters
    ----------
    head:
        The form or multivector being evaluated.
    *args:
        Vector fields (for ``slot_kind="vector"``) or 1-forms (for
        ``slot_kind="covector"``). At least one arg is required,
        a zero-arg "evaluation" is just ``head`` itself; constructing
        a :class:`MultiEval` with no args is a category error.
    alternating:
        Compatibility keyword, not identity data: ignored except that
        ``True`` over mixed slots is rejected. Alternation is decided
        by :func:`alternation` from the head.
    slot_kind:
        ``"vector"`` / ``"covector"`` / ``"mixed"``; omitted, it is read
        from the head's signature, or, when that is not known without a
        registry, from the arguments (all 1-forms: ``"covector"``;
        otherwise ``"vector"``). Checked against a typed atom's
        signature.
    """

    __slots__ = ("_head", "_args", "_slot_kind")
    linear_edges = ((0, "any"), ("*", "any"))

    def __init__(
        self,
        head: Expr,
        *args: Expr,
        alternating: Optional[bool] = None,
        slot_kind: Optional[str] = None,
    ) -> None:
        if not isinstance(head, Expr):
            raise TypeError("MultiEval head must be an Expr")
        if not args:
            raise ValueError(
                "MultiEval requires at least one argument; a zero-arg "
                "evaluation is just the head itself"
            )
        for a in args:
            if not isinstance(a, Expr):
                raise TypeError("MultiEval arguments must be Expr")
        from jacopy.errors import MultiEvalSlotError

        if alternating is not None and not isinstance(alternating, bool):
            raise TypeError("alternating must be a bool")
        # THE signature source (head_signature) for every head: an omitted
        # slot kind is read from it, for a compound head too ((X∧Y)(α, β)
        # takes covectors; K-SAG gate 3 M-1). A CONTRADICTING explicit
        # kind is an error for a typed atom (its class says what it
        # takes); for a compound head the caller's kind stands and THE
        # judgment (alternation) refuses the misfit at use time
        sig = head_signature(head) if (head.is_atom or slot_kind is None) else None
        if slot_kind is None:
            slot_kind = sig[0] if sig is not None else _kind_of_args(args)
        if sig is not None and sig[0] == "mixed" and slot_kind == "mixed":
            # ONE spelling per signature: a (0, r)-tensor takes vector
            # slots, a (q, 0)-tensor covector slots
            q, r = sig[2], sig[3]
            slot_kind = "vector" if q == 0 else "covector" if r == 0 else "mixed"
        if slot_kind not in _ALLOWED_SLOT_KINDS:
            raise ValueError(
                f"slot_kind must be one of {_ALLOWED_SLOT_KINDS}, "
                f"got {slot_kind!r}"
            )
        if sig is not None and head.is_atom and not _slot_kind_fits(sig, slot_kind):
            raise MultiEvalSlotError(
                f"{head!r} takes {sig[0]} slots, not {slot_kind!r} ones"
            )
        if alternating is True and slot_kind == "mixed" and len(args) >= 2:
            raise MultiEvalSlotError(
                "alternation over mixed (covector and vector) slots is undefined; "
                "pass alternating=False"
            )
        # ``alternating`` is NOT identity data (review M-1): whether the node
        # is alternating is a property of its head's declared symmetry,
        # decided by THE judgment :func:`alternation` — two spellings of
        # one value are one node
        self._head = head
        self._args = tuple(args)
        self._slot_kind = slot_kind

    # ---- accessors -------------------------------------------------- #

    @property
    def head(self) -> Expr:
        return self._head

    @property
    def args(self) -> Tuple[Expr, ...]:
        return self._args

    @property
    def arity(self) -> int:
        return len(self._args)

    @property
    def alternating(self) -> bool:
        """The registry-free answer of THE judgment :func:`alternation`
        (a consumer holding a registry calls ``alternation(node, registry)``)."""
        return alternation(self, None)

    @property
    def slot_kind(self) -> str:
        return self._slot_kind

    # ---- Expr protocol ---------------------------------------------- #

    @property
    def children(self) -> Tuple[Expr, ...]:
        return (self._head,) + self._args

    def _rebuild(self, new_children: Tuple[Expr, ...]) -> "MultiEval":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        if len(new_children) < 2:
            raise ValueError(
                "MultiEval._rebuild needs head plus at least one arg"
            )
        head, *args = new_children
        return rebuilt_as(self, MultiEval(head, *args, slot_kind=self._slot_kind))

    def _key(self) -> Any:
        return (self._head, self._args, self._slot_kind)

    def _repr_inner(self) -> str:
        head = self._head._repr_inner()
        arglist = ", ".join(a._repr_inner() for a in self._args)
        return f"{head}({arglist})"

    # ---- ergonomic constructors ------------------------------------- #

    def with_args(self, *new_args: Expr) -> "MultiEval":
        """Return a copy with the same head/flags but new argument tuple."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, MultiEval(self._head, *new_args, slot_kind=self._slot_kind))

    def slot_symmetry(self, registry: Optional[PropertyRegistry] = None):
        """THE slot-symmetry declaration of an evaluation
        (:mod:`jacopy.core.symmetry`): alternating in all arguments when
        :func:`alternation` certifies it; else, for an opaque head, the
        registry's ``Symmetric`` / ``SlotSymmetries`` declaration (an
        assumption the step requires); else none."""
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        n = len(self._args)
        if n < 2:
            return None

        def rebuild(items):
            return self.with_args(*items)

        if registry is not None and self._head.is_atom:
            _symmetric_conflict(self._head, registry, self._args)
        if alternation(self, registry):
            return SymmetryView(SlotSymmetry("alternating", n), self._args, rebuild)
        if n == 2 and self._head.is_atom:
            from jacopy.core.trust import class_grant

            if class_grant(self._head, "symmetric_values") is True:
                # a LIBRARY symmetric bilinear form (a metric, its inverse): the
                # symmetry is intrinsic, not an assumption (K-SAG F25-5, K2 K-5:
                # g(X, Y) − g(Y, X) stayed open)
                return SymmetryView(SlotSymmetry("symmetric", n), self._args, rebuild)
        if registry is not None and self._head.is_atom:
            from jacopy.core.properties import SlotSymmetries, Symmetric

            _mixed_slot_conflict(self._head, registry)
            # THE scope of a binary declaration (one predicate with
            # Antisymmetric): Symmetric says B(a, b) = B(b, a) of a binary
            # map — nothing about three slots (K-SAG F25G3 K4X-B S-1)
            if _binary_declared(self._head, registry, Symmetric, n):
                return SymmetryView(SlotSymmetry("symmetric", n), self._args, rebuild)
            graded = _graded_swap(self._head, registry, self._args)
            if graded is not None:
                return SymmetryView(SlotSymmetry(graded, n), self._args, rebuild)
            decl = registry.get(self._head, SlotSymmetries)
            if decl is not None and decl.n == n:
                return SymmetryView(SlotSymmetry("group", n, generators=decl.generators), self._args, rebuild)
        return None

    def swapped(self, i: int, j: int) -> Tuple["MultiEval", int]:
        """Return ``(new_node, sign)`` for a swap of args ``i`` and ``j``.

        For ``alternating=True`` the sign is ``-1`` when ``i != j`` and
        ``+1`` when ``i == j``. For ``alternating=False`` the sign is
        always ``+1`` (slot-linear with no symmetry).

        Out-of-range indices raise :class:`IndexError`.
        """
        n = len(self._args)
        if not (0 <= i < n and 0 <= j < n):
            raise IndexError(
                f"MultiEval.swapped: indices ({i}, {j}) out of range for "
                f"arity {n}"
            )
        new_args = list(self._args)
        new_args[i], new_args[j] = new_args[j], new_args[i]
        sign = -1 if (self.alternating and i != j) else 1
        return self.with_args(*new_args), sign


# --------------------------------------------------------------------- #
# Helpers                                                                #
# --------------------------------------------------------------------- #


def admits_alternation(
    head: Expr,
    registry: Optional[PropertyRegistry] = None,
    *,
    optimistic: bool = False,
    arity: Optional[int] = None,
) -> bool:
    """May ``head`` be evaluated as an ALTERNATING multilinear map?

    DEFAULT REJECT: only an explicitly certified head is alternating —

    * an atom whose CLASS declares ``alternating_values = True``
      (forms, multivectors, vector fields as 1-vectors) — never by
      degree alone (``g♭`` has degree 1 but two slots);
    * an untyped ``Symbol`` head DECLARED ``Antisymmetric`` in
      ``registry`` (an assumption: the read is recorded, the step
      requires it) and evaluated on exactly TWO slots: the declaration
      says ``B(a, b) = −B(b, a)`` of a binary map and nothing about more
      slots. ``arity`` is the number of slots the head is evaluated on
      (passed down through ``Sum`` / ``Neg`` / ``Product`` and, shifted
      by the operator's constant degree, through ``Act``); unknown
      (``None``), the declaration certifies nothing; known and not 2, a
      :class:`~jacopy.errors.MultiEvalSlotError` asks for an explicit
      :class:`~jacopy.core.properties.SlotSymmetries` declaration;
    * an opaque head whose ``SlotSymmetries`` declaration on exactly
      ``arity`` slots is the full alternating action (an assumption,
      recorded like ``Antisymmetric``);
    * ``Integer(0)`` (the zero map);
    * ``Act(op, arg)`` whose operator declares ``"inherit"`` (interior
      products, Lie derivatives, the ``d`` of a SKEW calculus) with a
      certified or SCALAR ``arg``; the ``d`` of a non-skew calculus
      declares ``False`` (``dα(u,u) = −α([u,u])``). An operator
      combination ``Σ cᵢ·opᵢ`` (``Sum``/``Neg``/``Product`` with scalar
      coefficients, or ``0``) inherits when every operator does;
    * ``Sum``/``Neg``/``Wedge`` when every child is certified and the
      children take one slot kind (no form beside a multivector);
      ``Product`` when exactly one factor is not a scalar coefficient
      and that factor is certified, or when every such factor is a
      certified FORM (the graded-commutative product of forms; of
      vectors and multivectors ``Product`` is a composition).

    A SCALAR coefficient is certified by the one type source
    (:func:`~jacopy.central.calculus.scalars.is_scalar_function` with
    ``registry``): numerals, evaluations, declared functions — a plain
    ``Symbol`` is never assumed scalar (it may stand for any tensor).

    ``optimistic=True`` answers "could a registry certify it?" — the
    constructor's test for keeping the caller's claim (a plain Symbol
    may be a declared function, an opaque head may be declared
    Antisymmetric)."""
    from jacopy.core.wedge import Wedge

    if isinstance(head, Integer):
        return head == Integer(0)
    if isinstance(head, (Sum, Neg, Wedge)):
        sub = None if isinstance(head, Wedge) else arity  # a wedge factor's own arity is not known here
        return _one_kind(head.children, registry) and all(
            admits_alternation(c, registry, optimistic=optimistic, arity=sub) for c in head.children
        )
    if isinstance(head, Product):
        # ``Product`` of FORMS is their graded-commutative (wedge)
        # product (the Koszul reading of algorithms.sort_product); of
        # vectors / multivectors it is a composition, not a wedge. So: a
        # scalar-coefficient multiple of ONE certified head, or of
        # certified FORMS only; ``X·α``, ``X·Y``, ``P·α`` are untyped
        # heads, rejected by default (K-SAG gate 2 K-4, gate 3 K-1).
        rest = [c for c in head.children if not _is_scalar(c, registry, optimistic)]
        if len(rest) == 1:
            return admits_alternation(rest[0], registry, optimistic=optimistic, arity=arity)
        return bool(rest) and all(
            _is_form(c, registry) and admits_alternation(c, registry, optimistic=optimistic) for c in rest
        )
    if isinstance(head, MultiEval):
        # ``t(X)(Y, Z)``: the remaining slots of a partial evaluation of an
        # alternating head alternate — the head evaluated on ITS arguments and
        # these ones together, one judgment with ``(ι_X t)(Y, Z)`` (K-SAG F25-5,
        # F25G4 K3c M-2: a MultiEval head was never certified)
        inner = None if arity is None else arity + len(head.args)
        if not admits_alternation(head.head, registry, optimistic=optimistic, arity=inner):
            return False
        if optimistic:
            return True
        sig = head_signature(head.head, registry)
        return sig is not None and sig[0] != "mixed" and _slot_kind_fits(sig, head.slot_kind) and (
            sig[1] is None or inner is None or sig[1] == inner)
    op = getattr(head, "op", None)
    arg = getattr(head, "arg", None)
    if op is not None and isinstance(arg, Expr):
        if _op_inherits(op, registry, optimistic):
            return _is_scalar(arg, registry, optimistic) or admits_alternation(
                arg, registry, optimistic=optimistic, arity=_arg_arity(op, arity, registry)
            )
        return False
    if not head.is_atom:
        from jacopy.core.trust import is_library_class

        if is_library_class(type(head)):
            # any other LIBRARY node THE typing reads as a form / multivector of a
            # degree (a Schouten bracket [P, Q]_SN, a Hodge dual, an alternating
            # partial evaluation): an element of Ω^• / Λ^•, alternating by its type
            # — one source with kind_of, never a class list (K-SAG F25-5, F25G4
            # K3e M-1: [π, π](a, b, c) did not alternate). An operator application
            # was judged above (the d of a non-skew calculus does not alternate).
            from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core
            from jacopy.core.symbolic_degree import Degree

            k = kind_of(head, registry)
            return k.kind in ("form", "multivector") and isinstance(k.degree, Degree) and not k.zero
        return False
    if head.is_atom:
        from jacopy.core.trust import class_grant

        if class_grant(head, "alternating_values") is True:  # a LIBRARY class's grant only
            return True
        if optimistic:
            return _opaque(head)
        if registry is not None and (_opaque(head) or _pure_tensor(head, registry)):
            # an opaque head, or a typed tensor whose slots are all of one kind (a
            # (0, r) / (q, 0) tensor: the declaration reads as Symmetric does on it;
            # K-SAG F25-5, F25G4 T2a M-3 / K3c M-1)
            from jacopy.core.properties import Antisymmetric

            _mixed_slot_conflict(head, registry)
            if registry.get(head, Antisymmetric) is None:
                return _declared_total_alternation(head, registry, arity)
            _symmetric_conflict(head, registry)
            # unknown arity: the binary declaration's scope cannot be checked
            return _binary_declared(head, registry, Antisymmetric, arity)
    return False


_BINARY_LAWS = {"Symmetric": "B(a, b) = B(b, a)", "Antisymmetric": "B(a, b) = -B(b, a)"}


def _binary_declared(head: Expr, registry: PropertyRegistry, prop, arity: Optional[int]) -> bool:
    """THE scope of a BINARY slot declaration (:class:`~jacopy.core.properties.Symmetric`,
    :class:`~jacopy.core.properties.Antisymmetric`) of ``head`` evaluated on
    ``arity`` slots: the declaration speaks of a binary map only. Not
    declared, or ``arity`` unknown (``None``): False. Declared and
    ``arity == 2``: True (an assumption the step requires). Declared and
    any other arity: :class:`~jacopy.errors.MultiEvalSlotError` — an
    ``n``-slot symmetry is declared explicitly with ``SlotSymmetries``."""
    if registry.get(head, prop) is None or arity is None:
        return False
    if arity != 2:
        from jacopy.errors import MultiEvalSlotError  # noqa: WPS433

        name = prop.__name__
        raise MultiEvalSlotError(
            f"{head!r} is declared {name} (a binary map, {_BINARY_LAWS[name]}) "
            f"but evaluated on {arity} slots; declare its symmetry on {arity} slots "
            "explicitly with SlotSymmetries"
        )
    return True


def _symmetric_conflict(head: Expr, registry: PropertyRegistry, args: Optional[Tuple[Expr, ...]] = None) -> None:
    """THE conflict judgment of the slot-symmetry declarations of ``head``
    (KS-7, one matrix): the declared ``Symmetric`` (``B(a, b) = B(b, a)``),
    ``Antisymmetric`` (``B(a, b) = −B(b, a)``), ``GradedAntisymmetric``
    (``B(a, b) = −(−1)^{|a||b|} B(b, a)``), ``SlotSymmetries`` and the
    head's alternation by its library class or by THE typing (a form /
    multivector) each generate a signed permutation group of the slots.
    When the group they generate TOGETHER contains the identity with sign
    −1 — the map is zero — while none of them does alone, the declarations
    contradict each other: :class:`~jacopy.errors.ConflictingSlotDeclarationError`
    (a :class:`~jacopy.errors.MultiEvalSlotError`), never one of them
    silently. A single declaration saying the map is zero (``SlotSymmetries``
    with ``(id, −1)``) is the caller's statement, not a contradiction.

    ``GradedAntisymmetric`` is a symmetry or an antisymmetry depending on
    the parity of ``|a||b|`` (MERGE-F25-5 §10 (b)): it is read with the
    evaluation's arguments ``args`` by THE degree source
    (:func:`~jacopy.algebra.derivation.degree_of`; the registry reads are
    the step's hypotheses). Beside another declaration and with the parity
    unknown, whether they contradict cannot be decided: the same error,
    naming the undecided parity. Without ``args`` (a head judged apart from
    an evaluation) it is not read."""
    from jacopy.core.properties import Antisymmetric, GradedAntisymmetric, SlotSymmetries, Symmetric

    sym = registry.get(head, Symmetric)
    anti = registry.get(head, Antisymmetric)
    slots = registry.get(head, SlotSymmetries)
    graded = registry.get(head, GradedAntisymmetric) if args is not None and len(args) == 2 else None
    declared = [d for d in (sym, anti, slots, graded) if d is not None]
    if not declared:
        return
    alt_why = _alternating_by_type(head, registry)
    from jacopy.core.trust import class_grant

    # a LIBRARY symmetric bilinear form (a metric, its inverse) is symmetric by its class (lane T's
    # intrinsic symmetry, ``symmetric_values``): one more source of the matrix, never overridden by a
    # declaration (MERGE-F25-6 of lanes T and D)
    sym_why = "symmetric by its class (a symmetric bilinear form)" \
        if class_grant(head, "symmetric_values") is True else None
    if len(declared) + (alt_why is not None) + (sym_why is not None) < 2:
        return
    swap = (1, 0)
    sources = []  # (description, n, generators)
    if sym_why is not None:
        sources.append((sym_why, 2, ((swap, 1),)))
    if sym is not None:
        sources.append(("declared Symmetric", 2, ((swap, 1),)))
    if anti is not None:
        sources.append(("declared Antisymmetric", 2, ((swap, -1),)))
    if graded is not None:
        parity = _degree_product_parity(args, registry)
        if parity is None:
            from jacopy.errors import ConflictingSlotDeclarationError  # noqa: WPS433

            others = ", ".join(d for d, _n, _g in sources) or alt_why
            raise ConflictingSlotDeclarationError(
                f"{head!r} is declared GradedAntisymmetric beside ({others}): whether the declarations "
                f"contradict each other depends on the parity of |a||b| for the arguments "
                f"{', '.join(repr(x) for x in args)}, which is not known; declare their degrees"
            )
        sources.append((f"declared GradedAntisymmetric (|a||b| {'odd' if parity else 'even'}: "
                        f"{'symmetric' if parity else 'antisymmetric'})", 2, ((swap, 1 if parity else -1),)))
    if slots is not None:
        gens = ", ".join(f"{perm}->{'+' if sign > 0 else '-'}" for perm, sign in slots.generators)
        sources.append((f"declared SlotSymmetries({slots.n}: {gens})", slots.n, slots.generators))
    arities = sorted({n for _d, n, _g in sources} | ({len(args)} if args is not None else set()))
    for n in arities:
        here = [(d, g) for d, nn, g in sources if nn == n]
        if alt_why is not None and n >= 2:
            here.append((alt_why, tuple(((tuple(range(i)) + (i + 1, i) + tuple(range(i + 2, n))), -1)
                                         for i in range(n - 1))))
        if len(here) < 2 or any(_signed_group_is_zero(g, n) for _d, g in here):
            continue
        if _signed_group_is_zero(tuple(x for _d, g in here for x in g), n):
            from jacopy.errors import ConflictingSlotDeclarationError  # noqa: WPS433

            raise ConflictingSlotDeclarationError(
                f"{head!r} is {here[0][0]} but is also {' and '.join(d for d, _g in here[1:])} on {n} slots: "
                "the declarations contradict each other (together they make the map zero)"
            )


def _alternating_by_type(head: Expr, registry: PropertyRegistry) -> Optional[str]:
    """Why ``head`` is alternating apart from any slot declaration: its
    LIBRARY class grants alternating values, or THE typing types it a form
    / multivector. ``None`` when neither."""
    from jacopy.core.trust import class_grant

    if class_grant(head, "alternating_values") is True:
        return "alternating by its class"
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core

    k = kind_of(head, registry).kind
    if k in ("form", "multivector"):
        return f"typed a {k} (alternating)"
    return None


def _degree_product_parity(args, registry: PropertyRegistry) -> Optional[int]:
    """Parity (0 even, 1 odd) of ``|a|·|b|`` for the two arguments by THE
    degree source, ``None`` when a degree or the parity is not known."""
    from jacopy.algebra.derivation import degree_of  # noqa: WPS433 - the degree source sits above core

    try:
        da, db = degree_of(args[0], registry), degree_of(args[1], registry)
    except (TypeError, ValueError):
        return None
    if da is None or db is None:
        return None  # an ill-typed argument has no degree: the parity is not known
    return (da * db).parity()  # THE Koszul parity (Degree.parity: 2pq even, pq undecided)


def _signed_group_is_zero(generators, n: int) -> bool:
    """Does the group of signed slot permutations generated by
    ``generators`` (``(perm, sign)`` over ``n`` slots) contain the
    identity with sign −1 (one permutation reached with both signs)?"""
    start = tuple(range(n))
    seen = {start: 1}
    todo = [start]
    while todo:
        p = todo.pop()
        sp = seen[p]
        for perm, sign in generators:
            q = tuple(p[perm[i]] for i in range(n))
            sq = sp * sign
            if q in seen:
                if seen[q] != sq:
                    return True
            else:
                seen[q] = sq
                todo.append(q)
    return False


def _pure_tensor(head: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """A typed LIBRARY tensor head whose slots are all of ONE kind: a ``(0, r)``
    tensor (vector slots) or a ``(q, 0)`` tensor (covector slots)."""
    sig = head_signature(head, registry)
    return sig is not None and sig[0] == "mixed" and (sig[2] == 0 or sig[3] == 0)


def _mixed_slot_conflict(head: Expr, registry: PropertyRegistry) -> None:
    """A slot symmetry of a MIXED ``(q, r)`` tensor head (``q, r ≥ 1``) that maps
    a covector slot to a vector slot is no symmetry at all: without a metric a
    1-form and a vector do not trade places (``M(a, X) = M(X, a)`` relates a
    value to an ill-typed one). Such a declaration — ``Symmetric`` /
    ``Antisymmetric`` (a binary map: on a (1, 1) tensor it swaps the covector
    and the vector slot) or a ``SlotSymmetries`` generator that does not keep
    the covector slots ``0 … q−1`` among themselves — contradicts the head's
    type: :class:`~jacopy.errors.ConflictingSlotDeclarationError` (the one
    conflict family: a :class:`~jacopy.errors.MultiEvalSlotError` and a
    :class:`~jacopy.errors.ConflictingDeclarationError`), never read (K-SAG F25-5,
    F25G4 K3c S-1; the slot order is the evaluation node's: covectors first)."""
    from jacopy.core.properties import Antisymmetric, GradedAntisymmetric, SlotSymmetries, Symmetric

    sig = head_signature(head, registry)
    if sig is None or sig[0] != "mixed" or not sig[2] or not sig[3]:
        return
    q = sig[2]
    why = None
    for prop in (Symmetric, Antisymmetric, GradedAntisymmetric):
        if registry.get(head, prop) is not None:
            why = f"declared {prop.__name__}, a swap of two slots"
    decl = registry.get(head, SlotSymmetries)
    if decl is not None and any((perm[i] < q) != (i < q) for perm, _ in decl.generators for i in range(len(perm))):
        why = "declared a SlotSymmetries generator that moves a covector slot to a vector slot"
    if why is not None:
        from jacopy.errors import ConflictingSlotDeclarationError  # noqa: WPS433

        raise ConflictingSlotDeclarationError(
            f"{head!r} is a ({q}, {sig[3]})-tensor (covector slots first, then vector slots) "
            f"{why}: a 1-form slot and a vector slot do not trade places"
        )


def _graded_swap(head: Expr, registry: PropertyRegistry, args) -> Optional[str]:
    """A :class:`~jacopy.core.properties.GradedAntisymmetric` declaration of a
    typed tensor head whose slots are all of one kind, evaluated on TWO
    arguments: ``B(a, b) = −(−1)^{|a||b|} B(b, a)`` is the antisymmetry
    (``"alternating"``) when ``|a||b|`` is even — vector arguments, of degree
    0 — and the symmetry (``"symmetric"``) when it is odd; ``None`` when not
    declared, not two arguments, or the parity is not known (not read). Read
    as ``Antisymmetric`` is on the same heads (K-SAG F25-5, lead decision on
    the KS-7 matrix row ``(tensor02, GAnti, 2)``)."""
    from jacopy.core.properties import GradedAntisymmetric

    if len(args) != 2 or not _pure_tensor(head, registry) or registry.get(head, GradedAntisymmetric) is None:
        return None
    parity = _degree_product_parity(args, registry)
    if parity is None:
        return None
    return "alternating" if parity == 0 else "symmetric"


def _declared_total_alternation(head: Expr, registry: PropertyRegistry, arity: Optional[int]) -> bool:
    """``head`` carries a :class:`~jacopy.core.properties.SlotSymmetries`
    declaration on exactly ``arity`` slots whose group is the FULL
    alternating action: every generator's sign is its permutation's
    parity and the generators reach all ``arity!`` permutations."""
    import math

    from jacopy.algorithms.perm_canon import SlotGroup, SlotSymmetry as _Gen  # noqa: WPS433
    from jacopy.core.properties import SlotSymmetries

    sym = registry.get(head, SlotSymmetries)
    if sym is None or arity is None or sym.n != arity:
        return False

    def parity(perm) -> int:
        seen, odd = set(), 0
        for i in range(len(perm)):
            j, length = i, 0
            while j not in seen:
                seen.add(j)
                j = perm[j]
                length += 1
            odd ^= (length > 0 and (length - 1) % 2 == 1)
        return -1 if odd else 1

    if any(sign != parity(perm) for perm, sign in sym.generators):
        return False
    return SlotGroup(arity, [_Gen(p, sg) for p, sg in sym.generators]).order() == math.factorial(arity)


def _arg_arity(op, arity: Optional[int], registry=None) -> Optional[int]:
    """The number of slots of ``arg`` when ``Act(op, arg)`` is evaluated
    on ``arity`` slots: an operator of constant degree ``k`` maps
    ``(arity − k)``-slot maps to ``arity``-slot maps (``ι_X``: −1,
    ``L_X``: 0, ``d``: +1); ``None`` when unknown."""
    if arity is None:
        return None
    from jacopy.algebra.derivation import degree_of  # noqa: WPS433 - the degree law sits above core

    try:
        k = degree_of(op, registry).as_int()
    except ValueError:  # the degree law's documented signal (an ungradable operator): arity unknown
        return None
    return None if k is None else arity - k


def _is_form(e: Expr, registry=None) -> bool:
    """``e`` is typed a differential form (THE type source, kind_of)."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core

    from jacopy.errors import JacoPyError  # noqa: WPS433

    try:
        return kind_of(e, registry).kind == "form"
    except JacoPyError:  # the typing's documented signal (a declaration conflict): not certified a form
        return False


def _kind_of_args(args) -> str:
    """The slot kind the ARGUMENTS show when the head's signature is not
    known without a registry (``(f·P)(α, β)``: 1-forms, covector slots):
    all 1-forms give ``"covector"``; otherwise the default ``"vector"``."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core

    from jacopy.errors import JacoPyError  # noqa: WPS433

    try:
        kinds = [kind_of(x) for x in args]
    except JacoPyError:  # the typing's documented signal: the default (the node's own typing then decides)
        return "vector"
    if all(k.kind == "form" and k.concrete_degree == 1 for k in kinds):
        return "covector"
    return "vector"


def _one_kind(children, registry=None) -> bool:
    """The children of a ``Sum`` / ``Neg`` / ``Wedge`` head take ONE slot
    kind: no form (vector slots) mixed with a multivector (covector
    slots). Children of unknown type, and scalars (degree 0), do not
    decide."""
    kinds = set()
    for c in children:
        sig = head_signature(c, registry)
        if sig is not None and sig[1] != 0:
            kinds.add(sig[0])
    return len(kinds) <= 1


def _opaque(head: Expr) -> bool:
    """A head whose alternation only a registry declaration
    (``Antisymmetric``, an assumption) can certify: a plain ``Symbol``,
    or an atom of a CALLER's class (its own class attributes grant
    nothing, :func:`jacopy.core.trust.class_grant`). A typed LIBRARY
    atom (a tensor, a metric) says by its class what it is."""
    from jacopy.core.expr import Symbol
    from jacopy.core.trust import is_library_class

    return type(head) is Symbol or (head.is_atom and not is_library_class(type(head)))


def _op_inherits(op, registry=None, optimistic: bool = False) -> bool:
    """``op`` declares ``alternating_values = "inherit"``, or is a
    scalar-linear combination of operators that all do (``Sum``,
    ``Neg``, ``Product`` of scalar coefficients and one operator, the
    zero operator) — ``(f·L_X + L_Y)ω`` inherits for a certified
    function ``f``."""
    if isinstance(op, Integer):
        return op == Integer(0)
    if isinstance(op, (Sum, Neg)):
        return all(_op_inherits(c, registry, optimistic) for c in op.children)
    if isinstance(op, Product):
        ops = [c for c in op.children if not _is_scalar(c, registry, optimistic)]
        return len(ops) == 1 and _op_inherits(ops[0], registry, optimistic)
    from jacopy.core.trust import class_grant

    return class_grant(op, "alternating_values") == "inherit"  # a LIBRARY class's grant only


def _is_scalar(h: Expr, registry=None, optimistic: bool = False) -> bool:
    """A scalar COEFFICIENT: THE type source
    (:func:`~jacopy.central.calculus.scalars.is_scalar_function`) in
    ``registry``; optimistically also a plain ``Symbol`` (a registry
    may declare it a function)."""
    if optimistic:
        return _maybe_scalar(h)
    from jacopy.central.calculus.scalars import is_scalar_function  # noqa: WPS433 - the type source sits above core

    return is_scalar_function(h, registry)


def _maybe_scalar(h: Expr) -> bool:
    """Could ``h`` be a scalar coefficient (in some registry)? Numerals,
    evaluations, untyped Symbols (a registry may declare them
    functions), a degree-0 operator applied to such, and sums /
    products / negations of these."""
    from jacopy.core.expr import Rational, Symbol
    from jacopy.core.pairing import Pairing

    if isinstance(h, (Integer, Rational, Pairing, MultiEval)):
        return True
    if type(h) is Symbol:
        return True
    if isinstance(h, Neg):
        return _maybe_scalar(h.arg)
    if isinstance(h, (Sum, Product)):
        return all(_maybe_scalar(c) for c in h.children)
    op = getattr(h, "op", None)
    arg = getattr(h, "arg", None)
    if op is not None and isinstance(arg, Expr):
        from jacopy.core.symbolic_degree import Degree

        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0)

        return own_degree(op) == Degree.const(0) and _maybe_scalar(arg)
    from jacopy.central.calculus.scalars import is_scalar_function  # noqa: WPS433

    return is_scalar_function(h, None)


def head_signature(head: Expr, registry: Optional[PropertyRegistry] = None) -> Optional[tuple]:
    """``(slot kind, number of slots[, q, r])`` of an evaluated head when its type
    is known (:func:`~jacopy.central.objects.kind.kind_of`): a p-form
    takes ``p`` vectors, a p-vector ``p`` covectors, a ``(q, r)``-tensor
    ``q + r`` mixed slots; ``None`` when unknown (the caller's slot kind
    stands). The number is ``None`` for a symbolic degree."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core

    from jacopy.errors import JacoPyError  # noqa: WPS433

    try:
        k = kind_of(head, registry)
    except JacoPyError:  # the typing's documented signal: no signature, the caller's slot kind stands
        return None
    if k.kind == "form":
        return ("vector", k.concrete_degree)
    if k.kind in ("multivector", "vector"):
        return ("covector", k.concrete_degree)
    if k.kind == "tensor" and k.signature is not None:
        q, r = k.signature
        return ("mixed", q + r, q, r)
    return None


def _slot_kind_fits(sig, slot_kind: str) -> bool:
    """Does ``slot_kind`` fit the head signature ``sig``? A (q, r)-tensor
    takes mixed slots, and pure vector (q = 0) / covector (r = 0) slots
    may also be called by their name."""
    if sig[0] != "mixed":
        return sig[0] == slot_kind
    q, r = sig[2], sig[3]
    return slot_kind == "mixed" or (slot_kind == "vector" and q == 0) or (slot_kind == "covector" and r == 0)


def alternation(node: "MultiEval", registry: Optional[PropertyRegistry] = None) -> bool:
    """THE alternation judgment of an evaluation (J-006): is ``node``
    antisymmetric in its slots? A head certified alternating in
    ``registry`` (:func:`admits_alternation`), AND —
    when the head's signature is known — matching slot kind and arity.
    Every consumer (the canonical argument sort, repeated-argument
    zero, the intrinsic ``d``, the partial evaluation, the type of the
    node) asks here."""
    if isinstance(node, MultiEval):
        head, arity, kind = node._head, len(node._args), node._slot_kind
    else:
        # a PARTIAL evaluation (central.objects.partial_eval): the same
        # judgment over the head's full arity
        head = getattr(node, "head", None)
        arity = getattr(node, "arity", None)
        kind = getattr(node, "slot_kind", None)
        if not isinstance(head, Expr) or not isinstance(arity, int):
            raise TypeError("alternation expects a MultiEval or a PartialEval")
    if arity < 2:
        return True
    if not admits_alternation(head, registry, arity=arity):
        return False
    sig = head_signature(head, registry)
    if sig is not None:
        if (sig[0] == "mixed" and sig[2] and sig[3]) or not _slot_kind_fits(sig, kind):
            # a mixed tensor's slots carry no alternation; a misfit slot kind none
            # either (a (0, r) / (q, 0) tensor's may, by declaration: admits_alternation)
            return False
        n = sig[1]
        if n is not None and n != arity:
            return False
    return True


def multi_eval(
    head: Expr,
    *args: Expr,
    alternating: Optional[bool] = None,
    slot_kind: Optional[str] = None,
) -> MultiEval:
    """Functional constructor for :class:`MultiEval`.

    Mirrors :func:`jacopy.calculus.pairing.pairing`, call sites read
    ``multi_eval(omega, X, Y)`` rather than the capitalised class name.
    """
    return MultiEval(
        head,
        *args,
        alternating=alternating,
        slot_kind=slot_kind,
    )


def has_repeated_arg(expr: MultiEval) -> bool:
    """True when ``expr`` has two structurally equal arguments.

    Used by :class:`jacopy.calculus.multi_eval_axioms.MultiEvalRepeatArgZeroDefinition`
    and exposed publicly so user code can spot the same condition
    without re-importing the engine rule.
    """
    if not isinstance(expr, MultiEval):
        raise TypeError("has_repeated_arg: expected a MultiEval")
    seen: list[Expr] = []
    for a in expr.args:
        if any(a == s for s in seen):
            return True
        seen.append(a)
    return False


def validate_arity(
    expr: MultiEval,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Optional[int]:
    """Check that ``expr.arity`` matches the head's degree.

    Returns the head's degree when it can be resolved against
    ``registry`` (or in registry-free dispatch). Raises
    :class:`ValueError` when the head's degree is determinate and does
    not equal ``arity``. Returns ``None`` when the head's degree cannot
    be determined, callers in symbolic-degree contexts may then
    proceed without arity enforcement.
    """
    # Late import: ``degree_of`` lives in :mod:`jacopy.algebra.derivation`,
    # which already late-imports ``MultiEval`` (this module), so resolving
    # eagerly at module import would cycle.
    from jacopy.algebra.derivation import degree_of

    try:
        head_degree = degree_of(expr.head, registry)
    except ValueError:
        return None
    head_const = head_degree.as_int()
    if head_const is None:
        return None
    if head_const != expr.arity:
        raise ValueError(
            f"MultiEval arity mismatch: head {expr.head!r} has degree "
            f"{head_const}, but {expr.arity} arg(s) supplied"
        )
    return head_const
