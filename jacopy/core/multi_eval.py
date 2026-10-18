r"""
Multilinear evaluation node ``MultiEval(head, *args)``.

Represents the textbook expression ``ω(Y_1, …, Y_p)``, a ``p``-form
``ω`` evaluated against ``p`` vector fields, and its dual
``π(α, β)``, a bivector evaluated against two covectors. Both share
the same algebraic shape: a graded multilinear contract that swallows
``len(args)`` slots and produces a scalar (degree ``0``).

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

``alternating`` is a PERMISSION (the caller's claim), never a
certificate. Whether the node is antisymmetric in its slots — swapping
two args picks up ``-1``, two identical args give ``0`` — is decided
by ONE judgment, :func:`alternation` ``(node, registry)``: the claim,
AND a head certified alternating (its class protocol, or an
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
        The caller's PERMISSION to use alternation (omitted: granted
        unless the slots are mixed); the decision is
        :func:`alternation`.
    slot_kind:
        ``"vector"`` / ``"covector"`` / ``"mixed"``; omitted, it is read
        from the head's signature (``"vector"`` when unknown). Checked
        against a known signature.
    """

    __slots__ = ("_head", "_args", "_alternating", "_slot_kind")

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
        # the constructor reads only a TYPED ATOM's signature (a form, a
        # p-vector, a tensor — its class says what it takes); a compound
        # head's slot kind stays the caller's, and THE judgment
        # (alternation) refuses a misfit at use time
        sig = head_signature(head) if head.is_atom else None
        if slot_kind is None:
            slot_kind = sig[0] if sig is not None else "vector"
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
        if sig is not None and not _slot_kind_fits(sig, slot_kind):
            raise MultiEvalSlotError(
                f"{head!r} takes {sig[0]} slots, not {slot_kind!r} ones"
            )
        if alternating is None:
            alternating = slot_kind != "mixed"
        elif alternating and slot_kind == "mixed" and len(args) >= 2:
            raise MultiEvalSlotError(
                "alternation over mixed (covector and vector) slots is undefined; "
                "pass alternating=False"
            )
        if alternating and len(args) >= 2 and not admits_alternation(head, optimistic=True):
            # The flag is a CLAIM about the head; a head that can never be
            # an alternating form (d of a bracket that is not declared
            # skew-symmetric — d_E on a Leibniz/Courant level, where
            # dα(u,u) = −α([u,u]) ≠ 0) cannot honour it, so the claim is
            # dropped (one canonical node). A head a registry may still
            # certify keeps the claim; :func:`alternation` decides.
            alternating = False
        self._head = head
        self._args = tuple(args)
        self._alternating = alternating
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
    def alternation_claim(self) -> bool:
        """The caller's permission as stored (identity data, forwarded by
        every rebuild); not a certificate — see :func:`alternation`."""
        return self._alternating

    @property
    def slot_kind(self) -> str:
        return self._slot_kind

    # ---- Expr protocol ---------------------------------------------- #

    @property
    def children(self) -> Tuple[Expr, ...]:
        return (self._head,) + self._args

    def _rebuild(self, new_children: Tuple[Expr, ...]) -> "MultiEval":
        if len(new_children) < 2:
            raise ValueError(
                "MultiEval._rebuild needs head plus at least one arg"
            )
        head, *args = new_children
        return MultiEval(
            head,
            *args,
            alternating=self._alternating,
            slot_kind=self._slot_kind,
        )

    def _key(self) -> Any:
        return (self._head, self._args, self._alternating, self._slot_kind)

    def _repr_inner(self) -> str:
        head = self._head._repr_inner()
        arglist = ", ".join(a._repr_inner() for a in self._args)
        return f"{head}({arglist})"

    # ---- ergonomic constructors ------------------------------------- #

    def with_args(self, *new_args: Expr) -> "MultiEval":
        """Return a copy with the same head/flags but new argument tuple."""
        return MultiEval(
            self._head,
            *new_args,
            alternating=self._alternating,
            slot_kind=self._slot_kind,
        )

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

        if alternation(self, registry):
            return SymmetryView(SlotSymmetry("alternating", n), self._args, rebuild)
        if registry is not None and self._head.is_atom:
            from jacopy.core.properties import SlotSymmetries, Symmetric

            if registry.get(self._head, Symmetric) is not None:
                return SymmetryView(SlotSymmetry("symmetric", n), self._args, rebuild)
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


def admits_alternation(head: Expr, registry: Optional[PropertyRegistry] = None, *, optimistic: bool = False) -> bool:
    """May ``head`` be evaluated as an ALTERNATING multilinear map?

    DEFAULT REJECT: only an explicitly certified head is alternating —

    * an atom whose CLASS declares ``alternating_values = True``
      (forms, multivectors, vector fields as 1-vectors) — never by
      degree alone (``g♭`` has degree 1 but two slots);
    * an untyped ``Symbol`` head DECLARED ``Antisymmetric`` in
      ``registry`` (an assumption: the read is recorded, the step
      requires it);
    * ``Integer(0)`` (the zero map);
    * ``Act(op, arg)`` whose operator declares ``"inherit"`` (interior
      products, Lie derivatives, the ``d`` of a SKEW calculus) with a
      certified or SCALAR ``arg``; the ``d`` of a non-skew calculus
      declares ``False`` (``dα(u,u) = −α([u,u])``). An operator
      combination ``Σ cᵢ·opᵢ`` (``Sum``/``Neg``/``Product`` with scalar
      coefficients, or ``0``) inherits when every operator does;
    * ``Sum``/``Neg``/``Wedge`` when every child is certified;
      ``Product`` when every factor is certified or a scalar
      coefficient and at least one is certified.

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
        return all(admits_alternation(c, registry, optimistic=optimistic) for c in head.children)
    if isinstance(head, Product):
        certified = [admits_alternation(c, registry, optimistic=optimistic) for c in head.children]
        return any(certified) and all(
            ok or _is_scalar(c, registry, optimistic) for ok, c in zip(certified, head.children)
        )
    op = getattr(head, "op", None)
    arg = getattr(head, "arg", None)
    if op is not None and isinstance(arg, Expr):
        if _op_inherits(op, registry, optimistic):
            return _is_scalar(arg, registry, optimistic) or admits_alternation(arg, registry, optimistic=optimistic)
        return False
    if head.is_atom:
        if getattr(type(head), "alternating_values", False) is True:
            return True
        if optimistic:
            return _opaque(head)
        if registry is not None and _opaque(head):
            from jacopy.core.properties import Antisymmetric

            return registry.get(head, Antisymmetric) is not None
    return False


def _opaque(head: Expr) -> bool:
    """An UNTYPED placeholder head (a plain ``Symbol``): only a registry
    declaration (``Antisymmetric``) can make it alternating. A typed
    atom (a tensor, a metric) says by its class what it is."""
    from jacopy.core.expr import Symbol

    return type(head) is Symbol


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
    return getattr(op, "alternating_values", False) == "inherit"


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

        return getattr(op, "degree", None) == Degree.const(0) and _maybe_scalar(arg)
    from jacopy.central.calculus.scalars import is_scalar_function  # noqa: WPS433

    return is_scalar_function(h, None)


def head_signature(head: Expr, registry: Optional[PropertyRegistry] = None) -> Optional[tuple]:
    """``(slot kind, number of slots[, q, r])`` of an evaluated head when its type
    is known (:func:`~jacopy.central.objects.kind.kind_of`): a p-form
    takes ``p`` vectors, a p-vector ``p`` covectors, a ``(q, r)``-tensor
    ``q + r`` mixed slots; ``None`` when unknown (the caller's slot kind
    stands). The number is ``None`` for a symbolic degree."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core

    try:
        k = kind_of(head, registry)
    except Exception:  # noqa: BLE001 - an untypable head has no signature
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
    antisymmetric in its slots? The caller's claim
    (:attr:`MultiEval.alternation_claim`), AND a head certified
    alternating in ``registry`` (:func:`admits_alternation`), AND —
    when the head's signature is known — matching slot kind and arity.
    Every consumer (the canonical argument sort, repeated-argument
    zero, the intrinsic ``d``, the partial evaluation, the type of the
    node) asks here."""
    if isinstance(node, MultiEval):
        claim, head, arity, kind = node._alternating, node._head, len(node._args), node._slot_kind
    else:
        # a PARTIAL evaluation (central.objects.partial_eval): the same
        # judgment over the head's full arity
        claim = getattr(node, "alternation_claim", None)
        head = getattr(node, "head", None)
        arity = getattr(node, "arity", None)
        kind = getattr(node, "slot_kind", None)
        if not isinstance(claim, bool) or not isinstance(head, Expr) or not isinstance(arity, int):
            raise TypeError("alternation expects a MultiEval or a PartialEval")
    if not claim:
        return False
    if arity < 2:
        return True
    if not admits_alternation(head, registry):
        return False
    sig = head_signature(head, registry)
    if sig is not None:
        if sig[0] == "mixed" or not _slot_kind_fits(sig, kind):
            return False  # a tensor's slots carry no alternation; a misfit slot kind none either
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
