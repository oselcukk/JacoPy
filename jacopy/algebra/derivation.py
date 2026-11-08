"""
Graded derivations as first-class Exprs.

A :class:`Derivation` is a named operator that carries a degree and
participates in the expression tree like any other atom. Derivations
compose as :class:`Product` children (operator composition), appear
inside :class:`Commutator` nodes, and apply to an operand via
:class:`Act`.

:class:`Act` is the *uninterpreted* application node ``D(x)``, keeping
it inert lets the algorithms layer decide when to expand. The
graded-Leibniz expansion lives in :mod:`jacopy.algorithms.product_rule`.

Degree is a full :class:`Degree` polynomial, so generic p-form
derivations like ``d`` (degree 1) and ``ι_X`` (degree −1) coexist with
symbolic-degree derivations that only decide their parity at proof
time.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.properties import Graded, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree, DegreeLike, as_degree


# --------------------------------------------------------------------- #
# Derivation atom                                                        #
# --------------------------------------------------------------------- #


class Derivation(Atom):
    """A named graded derivation operator.

    ``name`` is a display handle; equality is purely structural over
    ``(name, degree)`` so two ``Derivation("d", 1)`` instances compare
    equal. Grading follows the Koszul convention: a derivation of degree
    ``d`` applied to a product satisfies
    ``D(a*b) = D(a)*b + (-1)^{d*|a|} a*D(b)``.
    """

    __slots__ = ("_name", "_degree", "_custom_name")

    #: The positions (in ``rewritable_slots``) of the operator's content written BEFORE its operand in THE canonical reading
    #: (pairing order, form first; :func:`jacopy.central.calculus.scalars.written_before_operand`):
    #: a factor the operator passes in a Leibniz split passes that content too (MERGE-F26-OC fix
    #: round 1, lead decision "canonical-reading pass set"). ``ι̃_α V = ⟨α, V⟩`` declares its form;
    #: ``ι_X α = ⟨α, X⟩`` and a derivation ``L_X`` / ``∇_X`` / ``X`` declare nothing. An operator
    #: class holding content (``rewritable_slots``) states it in its own body (ratchet).
    written_before_operand: tuple = ()

    def __init__(self, name: str, degree: DegreeLike = 0) -> None:
        if not isinstance(name, str):
            raise TypeError("Derivation name must be a str")
        if not name:
            raise ValueError("Derivation name must be non-empty")
        self._name = name
        self._degree = as_degree(degree)
        self._custom_name = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def custom_name(self) -> Optional[str]:
        """The caller-chosen display name of a PARAMETRIC operator
        (``None`` when the default display, spelled from the
        parameters, is used). A parametric operator class sets
        ``display_name_is_identity = False``: its parameters are its
        identity and the name is presentation only. A rebuild with the
        same slots keeps a custom name; a rebuild with other slots
        (substitution, a rule's output) is another node and shows the
        default display of its new parameters
        (:func:`jacopy.core.fields.rebuilt_display_name`; K1-16 narrowed
        by F25-4 O: a chain never reads ``X -> f·X``)."""
        try:
            return self._custom_name
        except AttributeError:
            return None

    def _init_display(self, name: Optional[str], default: str) -> None:
        """Parametric-operator display: ``name`` when given (kept as
        the custom name), else ``default`` (derived from the
        parameters, re-derived on every rebuild)."""
        if name is not None:
            if not isinstance(name, str) or not name:
                raise TypeError("a display name must be a non-empty str")
            self._name = name
        else:
            self._name = default
        self._custom_name = name

    @property
    def degree(self) -> Degree:
        return self._degree

    def _key(self) -> Any:
        return (self._name, self._degree)

    #: Section-VALUE protocol: ``True`` for
    #: an atom that subclasses Derivation only for slot plumbing — a
    #: VALUE in a bundle other than TM ([u,v]_E, J_E, g⁻¹ω, …), not an
    #: operator on functions. ``Act`` on it is undefined: the product
    #: rule leaves it inert and ``kind_of`` does not type it.
    section_value = False

    @property
    def leibniz(self):
        """Leibniz marker DERIVED from :attr:`section_value`: a section
        value is no derivation (``False``); otherwise undecided
        (``None`` — the class contract). Subclasses that are operators
        but not derivations override it (``ι_P``: ``leibniz = False``)."""
        return False if self.section_value else None

    def _repr_inner(self) -> str:
        return self._name

    def __call__(self, arg: Expr) -> "Act":
        """Shortcut for ``Act(self, arg)``."""
        return Act(self, arg)


# --------------------------------------------------------------------- #
# Application node                                                       #
# --------------------------------------------------------------------- #


class Act(Expr):
    """Application of an operator to an argument: ``op(arg)``.

    This is inert, it does not apply Leibniz at construction. The
    :mod:`jacopy.algorithms.product_rule` pass is the one that rewrites
    ``Act(D, Product(...))`` into the expanded Leibniz sum.
    """

    __slots__ = ("_op", "_arg")

    def __init__(self, op: Expr, arg: Expr) -> None:
        if not isinstance(op, Expr):
            raise TypeError("Act operator must be an Expr")
        if not isinstance(arg, Expr):
            raise TypeError("Act argument must be an Expr")
        self._op = op
        self._arg = arg

    @property
    def op(self) -> Expr:
        return self._op

    @property
    def arg(self) -> Expr:
        return self._arg

    @property
    def children(self) -> Tuple[Expr, ...]:
        return (self._op, self._arg)

    def _key(self) -> Any:
        return (self._op, self._arg)

    def _repr_inner(self) -> str:
        return f"{self._op._repr_inner()}({self._arg._repr_inner()})"


# --------------------------------------------------------------------- #
# Degree lookup                                                          #
# --------------------------------------------------------------------- #


def degree_of(
    expr: Expr, registry: Optional[PropertyRegistry] = None
) -> Degree:
    """Return the degree of ``expr``, or raise if undetermined.

    Resolution order:

    * :class:`Derivation`, its own ``degree``.
    * Numeric literal (:class:`Integer`, :class:`Rational`), degree 0.
    * A VALUE the typing grades (:func:`~jacopy.central.objects.kind.kind_of`:
      a function or a zero, degree 0; a form of a determined degree, that
      degree): THE typing's degree — one degree source for the type and
      every sign read from it (K-SAG F25G3 T1 S-1). The rules below walk
      only what the typing does not grade.
    * :class:`Product`, sum of child degrees. This covers two uses:
      a graded tensor product ``|a*b| = |a|+|b|`` and operator
      composition ``|D1∘D2| = |D1|+|D2|`` (the two are represented by
      the same ``Product`` node).
    * :class:`Neg`, same as its argument; negation is a scalar sign.
    * :class:`~jacopy.core.expr.Power`: a natural power ``b**n`` grades
      as its ``n``-fold product (:meth:`~jacopy.core.expr.Power.natural_expansion`);
      another exponent only with a degree-0 base and exponent (degree 0).
    * :class:`Act`, ``|D(x)| = |D| + |x|``.
    * :class:`~jacopy.algebra.commutator.Commutator`,
      ``|[A, B]| = |A| + |B|``.
    * :class:`jacopy.brackets.base.BracketApply`,
      ``|[a, b]| = |a| + |b| + bracket.degree``. Resolved via a late
      import so the algebra layer does not depend on the brackets
      layer at import time.
    * :class:`~jacopy.core.pairing.Pairing` / :class:`~jacopy.core.multi_eval.MultiEval`
      not graded above: a vector value has the operator degree 0; an
      untyped one falls to the registry; any other (a multivector, a
      tensor, ill-typed) raises — an evaluation is not "a scalar
      regardless of its inputs".
    * Registry :class:`Scalar`, degree 0.
    * Registry :class:`Graded`, its own degree.
    * Otherwise, :class:`ValueError`.

    :class:`Sum` is graded only when HOMOGENEOUS: every term must
    share one degree (else :class:`ValueError`), since collected scalar
    Sums appear as Product factors under the sorting pass; a literal
    ``0`` term lies in every degree and is skipped.
    """
    # one kind_of memo for the whole walk (the typing is asked at every
    # level): linear, not quadratic, in the size of the tree
    from jacopy.central.objects.kind import kind_cache  # noqa: WPS433 - layering: the typing lives in central

    with kind_cache(registry):
        return _degree_law(expr, registry)


def _degree_law(expr: Expr, registry: Optional[PropertyRegistry]) -> Degree:
    """The body of :func:`degree_of` (inside one :func:`kind_cache` block)."""
    from jacopy.central.objects.kind import kind_of as _kind_of  # noqa: WPS433 - layering: the typing lives in central

    if _kind_of(expr, registry).kind == "mismatch":
        # a value THE typing knows is ill-typed (``X^(−1)``, ``(X + a)∧c``,
        # ``[X + a, Y]``, ``0·u + a``) is no element of any graded algebra: no
        # degree — one source with the type, never a degree walked past the
        # error (K-SAG F25-5 P, F25G4 K2 K-2 and K3b's ``degree_of(X^(−1)) = 0``)
        raise ValueError(f"{expr!r} is ill-typed (an operand of a wrong kind, degree, bundle or arity): "
                         "it has no degree")
    # Atoms that carry their own degree on the instance: Derivation
    # (and its subclass VectorField), Form, later PVector / Tensor …
    # (core.expr.Atom subclasses may carry a Degree ``degree``
    # attribute; on a class written outside the library it is the
    # caller's declaration, recorded as a ``caller`` requirement by
    # jacopy.core.trust.declared_attr). Those that do not carry a degree
    # on the instance, like Symbol, fall through to the registry path below.
    if isinstance(expr, Atom):
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (K-SAG F26-T T0.0)

        # a caller's Atom subclass grades by ITS declaration: recorded (T1-S1)
        _deg = own_degree(expr)
        if isinstance(_deg, Degree):
            return _deg
    if isinstance(expr, (Integer, Rational)):
        return Degree.const(0)
    # ONE degree source (K-SAG F25G3 T1 S-1): a VALUE the typing grades —
    # a function, a zero, a form of a determined degree — has THE typing's
    # degree (kind_of). The walk below agrees with it by construction on
    # atoms, numerals and the structural nodes that add / keep their
    # children's degrees; the typing is asked where the walk's own rule is
    # not the value's grading: an application (``|D| + |x|`` with a vector
    # x counts the vector's OPERATOR degree: ♭(d̃f) would be 2, it is a
    # 1-form), a Hodge star of such a value, an evaluation (b(Y) of a
    # 2-form is a 1-form, not "a scalar").
    # Partial evaluation of an alternating form:
    # the node computes its own degree from the head and the number of
    # fixed slots; it is not an Atom, so it is consulted explicitly.
    from jacopy.central.objects.partial_eval import PartialEval  # noqa: WPS433 - layering: the node lives in central

    # the library class itself (exact type), never its NAME: a caller's class
    # named "PartialEval" is no partial evaluation (K-SAG F25G T1 K-3)
    _pe_deg = None
    if type(expr) is PartialEval:
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (K-SAG F26-T T0.0)

        try:
            _pe_deg = own_degree(expr, mode="raw")  # the library node's own computed degree
        except AttributeError:
            _pe_deg = None  # not a form (a tensor's partial map): no exterior degree
    if isinstance(_pe_deg, Degree):
        return _pe_deg
    if isinstance(expr, Product):
        total = Degree.const(0)
        for c in expr.children:
            total = total + degree_of(c, registry)
        return total
    # Homogeneous Sum: all terms share one degree (the
    # 5-slot exceptional evaluations leave scalar Sums as collected
    # Product factors, and the sorting pass must grade them).
    # A zero term lies in every degree and does not decide it: a literal 0 and
    # every term THE typing types as a zero (ι_X f, 0·u: the sum's own typing
    # absorbs them, K-SAG F25-4 T5) — one degree source (lanes D and T5).
    if isinstance(expr, Sum) and expr.children:
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - layering: the typing lives in central

        def typed_zero(c) -> bool:
            k = kind_of(c, registry)
            return k.kind == "zero" or k.zero

        terms = [c for c in expr.children if c != Integer(0) and not typed_zero(c)] or [Integer(0)]
        first = degree_of(terms[0], registry)
        for c in terms[1:]:
            if degree_of(c, registry) != first:
                raise ValueError(
                    f"Sum {expr!r} is not degree-homogeneous"
                )
        return first
    # Wedge: degree law ``|α ∧ β| = |α| + |β|``. Late import to avoid
    # forcing the wedge module on every algebra import; the algebra
    # layer otherwise has no wedge dependency.
    from jacopy.core.wedge import Wedge  # noqa: WPS433
    if isinstance(expr, Wedge):
        # Exterior grading: each child by its EXTERIOR degree (the
        # ``wedge_degree`` lift of vector fields, kind_of's degree of
        # forms / multivectors / [X,Y], certified operator shifts),
        # so X ∧ Y is the bivector it is (degree 2, not 0). A child
        # carrying vectors without a certified exterior type raises —
        # its operator degree is the wrong grading here (with it,
        # Wedge([X,Y], Z) would get 0 + 1).
        from jacopy.central.objects.kind import wedge_factor_degree  # noqa: WPS433 - layering: kind_of lives in central

        total = Degree.const(0)
        for c in expr.children:
            total = total + wedge_factor_degree(c, registry)
        return total
    # Indexed sum: a finite sum of same-degree terms — the degree is
    # the body's (the bound index does not grade).
    from jacopy.core.indexed_sum import IndexedSum  # noqa: WPS433
    if isinstance(expr, IndexedSum):
        return degree_of(expr.body, registry)
    # Tensor product: same degree law ``|a ⊗ b| = |a| + |b|``.
    from jacopy.core.tensor_product import TensorProduct  # noqa: WPS433
    if isinstance(expr, TensorProduct):
        total = Degree.const(0)
        for c in expr.children:
            total = total + degree_of(c, registry)
        return total
    # (Anti)symmetrization preserves degree: ``|Sym(T)| = |Alt(T)| = |T|``.
    from jacopy.core.symmetrize import (  # noqa: WPS433
        Antisymmetrization,
        Symmetrization,
    )
    if isinstance(expr, (Symmetrization, Antisymmetrization)):
        return degree_of(expr.arg, registry)
    # Hodge star: ``|⋆ω| = n − |ω|`` (n = bundle dimension).
    from jacopy.core.hodge import HodgeStar  # noqa: WPS433
    if isinstance(expr, HodgeStar):
        _typed = _typed_value_degree(expr, registry)
        if _typed is not None:
            return _typed
        return expr.dim - degree_of(expr.arg, registry)
    if isinstance(expr, Neg):
        return degree_of(expr.arg, registry)
    # Power: a natural power IS its n-fold product (Power.natural_expansion,
    # K1-8); any other exponent grades only a degree-0 base and exponent
    from jacopy.core.expr import Power  # noqa: WPS433
    if isinstance(expr, Power):
        expansion = expr.natural_expansion()
        if expansion is not None:
            return degree_of(expansion, registry)
        if degree_of(expr.base, registry) == 0 and degree_of(expr.exp, registry) == 0:
            return Degree.const(0)
        raise ValueError(
            f"Degree of {expr!r} is not determined: a non-natural power "
            "grades only a degree-0 base and exponent"
        )
    if isinstance(expr, Act):
        _typed = _typed_value_degree(expr, registry)
        if _typed is not None:
            return _typed
        return degree_of(expr.op, registry) + degree_of(
            expr.arg, registry
        )
    # Graded commutator [A, B] = AB − (−1)^{|A||B|} BA: both terms have
    # degree |A| + |B| (the commutator of two
    # derivations is a derivation, and its Leibniz split needs this).
    from jacopy.algebra.commutator import Commutator  # noqa: WPS433
    if isinstance(expr, Commutator):
        return degree_of(expr.a, registry) + degree_of(expr.b, registry)
    # Brackets are a higher layer; resolve via late import to avoid
    # an algebra → brackets cycle.
    from jacopy.brackets.base import BracketApply  # noqa: WPS433
    if isinstance(expr, BracketApply):
        # A bracket living in a different grading (e.g. the
        # Schouten-Nijenhuis multivector grading, where a vector field
        # counts 1, not its operator degree 0) supplies its own
        # apply_degree hook; the |a| + |b| + bracket.degree default is
        # only correct for brackets graded in the operator grading.
        from jacopy.core.trust import declared_attr, declared_value  # noqa: WPS433

        if declared_value(expr.bracket, "apply_degree") is not None:
            return declared_attr(expr.bracket, "apply_degree", call=(expr.a, expr.b, registry),
                                 statement="grades its values")
        return (
            degree_of(expr.a, registry)
            + degree_of(expr.b, registry)
            + declared_attr(expr.bracket, "degree", statement="has this degree shift")
        )
    # An evaluation ⟨h, X⟩ / h(Y_1, …, Y_k) the typing did not grade as a
    # value above: never "a scalar regardless of its inputs" (b(Y) of a
    # 2-form is a 1-form). A vector-valued one (π(α)) has the operator
    # degree 0 of a vector field; an untyped one falls through to the
    # registry's Graded declaration of the node; any other (a multivector,
    # a tensor, an ill-typed evaluation) has no degree. Late imports:
    # ``MultiEval`` late-imports ``degree_of`` for arity validation.
    from jacopy.core.multi_eval import MultiEval  # noqa: WPS433
    from jacopy.core.pairing import Pairing  # noqa: WPS433
    if isinstance(expr, (Pairing, MultiEval)):
        _typed = _typed_value_degree(expr, registry)
        if _typed is not None:
            return _typed
        _ev_deg = _evaluation_degree(expr, registry)
        if _ev_deg is not None:
            return _ev_deg
    if registry is not None:
        # THE constant predicate (Scalar contract): a certified
        # ℝ-constant has degree 0; a shadowed / contradicted Scalar
        # does not make a degree (late import: the calculus layer
        # sits above the algebra)
        from jacopy.central.calculus.scalars import is_real_constant  # noqa: WPS433

        if is_real_constant(expr, registry):
            return Degree.const(0)
        from jacopy.central.objects.kind import declared_degree  # noqa: WPS433 - THE degree judge (K-SAG F26-T T0.0)

        graded = declared_degree(expr, registry)
        if graded is not None:
            return graded
    raise ValueError(
        f"Degree of {expr!r} is not determined; register it as Scalar "
        "or Graded, or wrap it in a Derivation"
    )


def _typed_value_degree(expr: Expr, registry: Optional[PropertyRegistry]) -> Optional[Degree]:
    """THE typing's degree of a VALUE (:func:`~jacopy.central.objects.kind.kind_of`):
    0 for a function or a zero, the (possibly symbolic) degree of a form of a
    determined degree; ``None`` for anything else (the operator walk of
    :func:`degree_of` decides)."""
    from jacopy.algebra.grading import is_unknown  # noqa: WPS433
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - layering: the typing lives in central

    k = kind_of(expr, registry)
    if k.kind in ("function", "zero"):
        return Degree.const(0)
    if k.kind == "form" and not is_unknown(k.degree):
        return k.degree
    return None


def _evaluation_degree(expr: Expr, registry: Optional[PropertyRegistry]) -> Optional[Degree]:
    """The degree of an evaluation node (``Pairing`` / ``MultiEval``) that is
    not a typed value: a vector (``π(α)``) has the operator degree 0 of a
    :class:`VectorField` atom; ``None`` when the typing does not know the
    node (an untyped head: the registry path decides); any other KNOWN
    value (a multivector, a tensor, an ill-typed evaluation, a form of no
    determined degree) has no degree — :class:`ValueError`, never a guess."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - layering: the typing lives in central

    k = kind_of(expr, registry)
    if k.kind == "vector":
        return Degree.const(0)
    if k.kind == "unknown":
        return None
    raise ValueError(
        f"Degree of {expr!r} is not determined: the typing reads it as "
        f"{k.kind!r} without a form degree"
    )


# --------------------------------------------------------------------- #
# Composition                                                            #
# --------------------------------------------------------------------- #


def compose(*ops: Expr) -> Expr:
    """Compose operators left-to-right: ``compose(D1, D2)(x) = D1(D2(x))``.

    Returns a :class:`Product` node whose children are the operators in
    the order given, composition and element-wise product share the
    same non-commutative :class:`Product` representation. Single-operator
    compositions collapse to the operator itself; a zero-argument call
    is rejected because the identity operator has no canonical
    representation here.

    The :mod:`jacopy.algorithms.product_rule` pass is the one that
    unfolds ``Act(compose(D1, D2), x)`` into nested ``Act`` nodes and
    then applies Leibniz to each layer.
    """
    if not ops:
        raise ValueError("compose() requires at least one operator")
    for op in ops:
        if not isinstance(op, Expr):
            raise TypeError("compose() arguments must be Expr")
    if len(ops) == 1:
        return ops[0]
    return Product(*ops)
