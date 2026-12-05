"""
The exterior derivative derived from a bracket — generic machinery
(definition policy §1 and §4).

**Canonical definition (Palais intrinsic formula, no combinatorial
prefactor).** Given an anchor ``ρ`` and a bracket ``[·,·]``, the
exterior derivative of a p-form ``ω`` evaluated on ``p+1`` arguments
is *defined* as

    dω(X_0, …, X_p) = Σ_i (−1)^i ρ(X_i)( ω(X_0, …, X̂_i, …, X_p) )
                    + Σ_{i<j} (−1)^{i+j} ω([X_i, X_j], X_0, …, X̂_i, …, X̂_j, …, X_p)

with the special cases ``df(X) = ρ(X)(f)`` for functions and
``dω(X, Y) = ρ(X)(ω(Y)) − ρ(Y)(ω(X)) − ω([X, Y])`` for 1-forms. This
matches the determinant wedge convention fixed for the wedge product
(``ω∧η(X,Y) = ω(X)η(Y) − ω(Y)η(X)``).

Everything else about ``d`` — ``d² = 0``, the wedge Leibniz rule, the
Cartan relations — is a **theorem** proved from this definition.

**Axiom flags.** The formula above is
an ORDERED ℝ-multilinear expression for any ℝ-bilinear bracket, but
it is an *alternating* form only when the bracket is skew-symmetric:
``dα(u,u) = ρ(u)α(u) − ρ(u)α(u) − α([u,u]) = −α([u,u])``, nonzero for
a Leibniz/Dorfman bracket. Likewise ``L_X`` is a derivation on
``C^∞``-multiples of sections, ``L_X(fY) = ρ(X)(f)Y + f L_X Y``, only
under right Leibniz. Both are therefore explicit calculus flags
(``skew``, ``right_leibniz``), default ``False``:

* ``skew=False`` → ``d`` carries ``alternating_values = False``: its
  evaluations are plain multilinear (``MultiEval(…, alternating=False)``;
  a requested ``alternating=True`` is normalized away at construction);
* ``right_leibniz=False`` → ``L_X`` on a section-valued expression
  (``f·Y``, sums and negations of such) is the bracket ``[X, ·]`` (the
  definition), never the product rule; any Leibniz split must come from
  the bracket's own (declared) rules. ``LieDerivative.
  splits_over_product`` states the same to the generic product-rule
  pass (default reject).

The machinery is *generic in the pair* ``(ρ, [·,·])``
(:class:`BracketCalculus`): the TM case takes the identity anchor and
the Lie bracket (:mod:`jacopy.central.tangent.exterior`), a general
algebroid takes ``(ρ_E, [·,·]_E)``, the Poisson cotangent
case takes ``(π^♯, [·,·]_Kos)`` giving ``d̃``. By the central-code
principle, instantiating with ``(id, Lie)`` *is* the usual exterior
derivative — the TM case is an instantiation, not a separate code
path.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation, degree_of
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval, admits_alternation
from jacopy.core.pairing import Pairing, pairing_roles, with_role_replaced
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.tensor_product import TensorProduct
from jacopy.proof.expansion import Definition

#: The claims a calculus' flags make, named by the declaration flag that
#: states them (THE vocabulary of :func:`jacopy.core.trust.rely_on`): the
#: bracket is skew-symmetric (``d`` alternating) — a property of the bracket
#: alone; the bracket is right-Leibniz, ``[X, fY] = ρ(X)(f)Y + f[X, Y]`` — a
#: property of the anchor AND the bracket.
SKEW_CLAIM = "antisymmetric"
RIGHT_LEIBNIZ_CLAIM = "right-leibniz"


class ExteriorDerivative(Derivation):
    """``d`` — the degree ``+1`` derivation of a bracket calculus.

    Structural identity is ``(name, degree, calculus identity, skew,
    source kind)``: the calculus identity is the calculus' IDENTITY FIELDS
    (:meth:`BracketCalculus.identity_fields`: name, bundle and the identity
    of the structure it is the calculus of — an algebroid's carrier, a
    Poisson bivector), never its name alone. The ``d`` of the TM Cartan
    calculus and the ``d̃`` of a Poisson calculus are distinct operators even
    if displayed similarly, and so are the ``d``'s of two same-named
    algebroids with another anchor or bundle (K-SAG F25-I).
    """

    __slots__ = ("_calculus_name", "_skew", "_calculus")

    #: field contract (jacopy.core.fields): the owning calculus is a CONTEXT
    #: back-pointer; the key carries the calculus' IDENTITY FIELDS read from it
    #: (everything THE typing reads off the calculus — its bundle — is one of
    #: them, so two equal operators are typed alike)
    context_fields = ("_calculus",)

    def __init__(
        self,
        calculus_name: str,
        *,
        name: str = "d",
        skew: bool = False,
        calculus: Optional["BracketCalculus"] = None,
    ) -> None:
        _check_owner(calculus_name, calculus)
        super().__init__(name, degree=1)
        self._calculus_name = calculus_name
        self._skew = bool(skew)
        # the owning calculus — NOT part of the structural identity;
        # carried so scope guards can match the operator by the
        # calculus OBJECT, not by its display/name (see
        # :func:`belongs_to`)
        self._calculus = calculus

    @property
    def calculus_name(self) -> str:
        """The calculus' display name (ONE identity field, never the whole
        identity: :attr:`calculus_identity`)."""
        return self._calculus_name

    @property
    def calculus_identity(self) -> Tuple:
        """The identity fields of the calculus this operator belongs to
        (:func:`_calculus_identity`)."""
        return _calculus_identity(self._calculus_name, self._calculus)

    @property
    def structure(self):
        """The structure whose calculus this is (``None``: none named)."""
        return None if self._calculus is None else self._calculus.structure

    @property
    def alternating_values(self):
        """Evaluation protocol of :func:`~jacopy.core.multi_eval.
        admits_alternation`: ``dω`` is alternating iff ``ω`` is AND the
        bracket is skew-symmetric; for a non-skew bracket the Palais
        formula is only an ordered multilinear map.

        WHY the bracket is skew is the owning calculus' ``skew_source``,
        handed to THE channel :func:`jacopy.core.trust.rely_on`: the Lie
        bracket by construction is a library fact (no record); an
        algebroid's DECLARED antisymmetry is that structure's declaration,
        recorded as the requirement its own antisymmetry rule records (K-SAG
        F25-S); a bare ``skew=True`` flag (no calculus, or a calculus with no
        library source) is the CALLER's claim, recorded as the caller's
        assumption (K-SAG F25G, register S-20). Never used silently."""
        if not self._skew:
            return False
        from jacopy.core.trust import rely_on  # noqa: WPS433

        calc = self._calculus
        rely_on(None if calc is None else calc.skew_source, calc, self,
                f"is alternating: the bracket of {self._calculus_name} is skew-symmetric (the skew=True flag)",
                claim=SKEW_CLAIM)
        return "inherit"

    @property
    def skew(self) -> bool:
        return self._skew

    def _alternation_kind(self):
        """WHY this ``d`` is alternating, as a source kind
        (:func:`jacopy.core.trust.source_kind`): ``None`` when it is not."""
        if not self._skew:
            return None
        from jacopy.core.trust import SOURCE_CALLER  # noqa: WPS433

        calc = self._calculus
        return SOURCE_CALLER if calc is None else calc.source_kind_of(SKEW_CLAIM)

    def _key(self) -> Any:
        # skew is part of the identity: two d's with different
        # alternation semantics must not compare/hash equal — and so is WHY
        # it is skew: a bare skew=True d (the caller's claim) is never the d
        # of a structure-declared or by-construction skew bracket (K-SAG F25-S)
        # and so is WHOSE calculus it is: the calculus' identity fields (K-SAG
        # F25-I: two same-named algebroids with another anchor or bundle)
        return (self._name, self._degree, _identity_key(self.calculus_identity), self._skew,
                self._alternation_kind())


class LieDerivative(Derivation):
    """``L_X`` — the degree-0 Lie derivative of a bracket calculus in
    the direction ``X``.

    Canonical definition (definition policy §1): the core cases

        L_X f = ρ(X)(f),      L_X Y = [X, Y],

    plus the evaluation (Leibniz-extension) formula on covariant slots

        (L_X ω)(Y_1, …, Y_k) = ρ(X)(ω(Y_1, …, Y_k))
                              − Σ_i ω(Y_1, …, [X, Y_i], …, Y_k).

    The Cartan magic formula ``L_X = d ι_X + ι_X d`` is a THEOREM
    proved from this definition, never a definition itself.
    """

    __slots__ = ("_calculus_name", "_vector", "_op_name", "_calculus")

    #: field contract (jacopy.core.fields): the owning calculus is a CONTEXT
    #: back-pointer; the key carries the calculus' IDENTITY FIELDS read from it
    #: (as for :class:`ExteriorDerivative`)
    context_fields = ("_calculus",)

    #: Parametric operator: (calculus, X) is the identity; the display
    #: (``op_name`` / a custom name) is presentation only (K1-16).
    display_name_is_identity = False

    #: ``L_X`` preserves alternation: for an alternating ω,
    #: ``(L_Xω)(Y,Y) = ρ(X)ω(Y,Y) − ω([X,Y],Y) − ω(Y,[X,Y]) = 0`` for
    #: ANY bracket; on a non-alternating argument it stays so.
    alternating_values = "inherit"

    def __init__(
        self,
        calculus_name: str,
        X: Expr,
        *,
        op_name: str = "L",
        name: Optional[str] = None,
        calculus: Optional["BracketCalculus"] = None,
    ) -> None:
        if not isinstance(X, Expr):
            raise TypeError("LieDerivative requires an Expr direction")
        _check_owner(calculus_name, calculus)
        super().__init__(op_name or "L", degree=0)
        self._init_display(name, f"{op_name}_{X._repr_inner()}")
        self._calculus_name = calculus_name
        self._vector = X
        self._op_name = op_name
        # the owning calculus (NOT identity: carried for the product
        # protocol below)
        self._calculus = calculus

    @property
    def calculus_name(self) -> str:
        """The calculus' display name (ONE identity field, never the whole
        identity: :attr:`calculus_identity`)."""
        return self._calculus_name

    @property
    def calculus_identity(self) -> Tuple:
        """The identity fields of the calculus this operator belongs to
        (:func:`_calculus_identity`)."""
        return _calculus_identity(self._calculus_name, self._calculus)

    @property
    def structure(self):
        """The structure whose calculus this is (``None``: none named)."""
        return None if self._calculus is None else self._calculus.structure

    @property
    def vector(self) -> Expr:
        return self._vector

    def splits_over_product(self, arg: Expr, registry=None) -> bool:
        """Product-rule protocol: may the
        generic graded-Leibniz pass split ``L_X(a_1 ⋯ a_n)``?

        DEFAULT REJECT. Yes when the calculus' bracket is right-Leibniz
        by construction. Otherwise only when every factor is a scalar
        function or a determinable calculus-FORM (degree ≥ 1): on
        functions ``L_X = ρ(X)`` is a vector field, and on forms the
        evaluation formula makes ``L_X(fω) = ρ(X)(f)ω + f L_Xω`` hold
        for any bracket. A section factor — ``L_X(fY) = [X, fY]`` — IS
        right Leibniz, so it is refused."""
        calc = self._calculus
        if calc is None:
            return False
        from jacopy.central.calculus.scalars import is_scalar_function

        factors = arg.children if isinstance(arg, Product) else (arg,)
        if all(
            is_scalar_function(c, registry) or _is_certified_form(c, registry)
            for c in factors
        ):
            return True  # holds for any bracket: nothing is used
        if calc.right_leibniz:
            # the split USES the bracket's right Leibniz: through THE channel
            # (a library fact by construction, else the caller's recorded claim)
            from jacopy.core.trust import rely_on  # noqa: WPS433

            rely_on(calc.right_leibniz_source, calc, self,
                    f"splits over products: the bracket of {self._calculus_name} is right-Leibniz "
                    "(the right_leibniz=True flag)", claim=RIGHT_LEIBNIZ_CLAIM)
            return True
        return False

    #: a derivation: nothing of ``L_X`` is written before its operand (lead decision A)
    written_before_operand = ()

    # Slot protocol: the direction is a rewritable slot,
    # and it is ADDITIVE — L_{X+Y} = L_X + L_Y (ℝ-linearity of the
    # bracket/anchor in the direction). NOT C∞-linear: L_{fX} ≠ f·L_X
    # (the df ∧ ι_X anomaly), so only additivity is declared.
    @property
    def rewritable_slots(self):
        return (self._vector,)

    def with_slots(self, X: Expr) -> "LieDerivative":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, LieDerivative(
            self._calculus_name,
            X,
            op_name=self._op_name,
            name=rebuilt_display_name(self, (X,)),
            calculus=self._calculus,
        ))

    @property
    def additive_slots(self):
        return (0,)

    def _key(self) -> Any:
        # the product-rule answer depends on the calculus' right-Leibniz
        # flag, so it is part of the identity
        rl = None if self._calculus is None else self._calculus.right_leibniz
        # and WHY it is right-Leibniz (K-SAG F25-S): a bare flag is not a library fact
        rk = None
        if rl:
            rk = self._calculus.source_kind_of(RIGHT_LEIBNIZ_CLAIM)
        return (self._degree, _identity_key(self.calculus_identity), self._vector, rl, rk)


def _structure_fields(structure) -> Tuple:
    """The identity fields of the STRUCTURE a calculus is the calculus of:
    ``()`` for none; otherwise its library class name followed by the
    structure's own :meth:`identity_fields` (an algebroid: name, bundle,
    anchor — its carrier, declarations excluded; a Poisson / Nambu-Poisson
    structure: its multivector). Only a LIBRARY structure class states an
    identity; anything else is refused (default reject)."""
    if structure is None:
        return ()
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    cls = type(structure)
    own = getattr(cls, "identity_fields", None)
    if not is_library_class(cls) or own is None or not callable(own):
        raise TypeError(
            "a calculus' structure must be a library structure that states its identity fields "
            f"(an Algebroid, a PoissonStructure, a NambuPoissonStructure); got {cls.__name__}"
        )
    return (cls.__name__,) + tuple(own(structure))


def _calculus_identity(name: str, calculus) -> Tuple:
    """THE identity fields of the calculus an operator belongs to: the
    owning calculus' :meth:`BracketCalculus.identity_fields`; an operator
    built without an owner has the fields ``(name, None)`` — never those of
    a calculus (which always carries its anchor and bracket)."""
    if calculus is None:
        return (name, None)
    return calculus.identity_fields()


def _identity_key(fields: Tuple) -> Tuple:
    """The comparison key of calculus identity fields (THE identity-fields
    core, :func:`jacopy.core.order.identity_fields_key`)."""
    from jacopy.core.order import identity_fields_key  # noqa: WPS433

    return identity_fields_key(*fields)


def _is_certified_form(expr: Expr, registry=None) -> bool:
    """A FORM by type (default reject): ``kind_of`` says form with a
    concrete degree ≥ 1 and the node is certified alternating. A
    multivector (``PVector.degree`` also reads as a degree), a tensor,
    or a symbolic-degree form are refused."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.multi_eval import admits_alternation

    try:
        k = kind_of(expr, registry)
        deg = k.degree.as_int() if k.kind == "form" else None
    except (ValueError, TypeError, AttributeError):
        return False
    return isinstance(deg, int) and deg >= 1 and admits_alternation(expr, registry)


#: Calculus names owned by a canonical library instance. A calculus that
#: names no structure is identified by its name and bundle, so a second
#: calculus carrying one of these names would build operators EQUAL to the
#: canonical ones and inherit every rule scoped to them (e.g. a foreign
#: ``d``/``L`` firing ``dω = 0`` or the Nambu FI).
#: Maps the name to the module that defines the canonical instance
#: and the attribute holding it.
_RESERVED_NAMES = {
    "Cartan-TM": ("jacopy.central.tangent.exterior", "CARTAN_TM"),
}


def _guard_reserved_name(name: str) -> None:
    """Refuse a reserved calculus name once its canonical instance
    exists. The canonical module is imported first, so the guard
    holds whichever is constructed first; while that module is being
    initialized (the canonical construction itself) the attribute is
    still unset and the construction is allowed."""
    spec = _RESERVED_NAMES.get(name)
    if spec is None:
        return
    import importlib

    module = importlib.import_module(spec[0])
    if getattr(module, spec[1], None) is not None:
        raise ValueError(
            f"BracketCalculus name {name!r} is reserved for "
            f"{spec[0]}.{spec[1]}; choose a distinct calculus name"
        )


def _canonical(name: str):
    """The canonical instance of a reserved calculus name (``None`` for
    an unreserved name, or while the canonical module is still being
    initialized — the canonical construction itself)."""
    spec = _RESERVED_NAMES.get(name)
    if spec is None:
        return None
    import importlib

    return getattr(importlib.import_module(spec[0]), spec[1], None)


def _rebuild_reserved(name: str) -> "BracketCalculus":
    """Unpickling a reserved calculus yields THE canonical instance."""
    canon = _canonical(name)
    if canon is None:
        raise ValueError(f"no canonical calculus for {name!r}")
    return canon


#: The library structures whose calculus the library builds from the
#: structure alone, and the builder (module, function): a calculus is a
#: structure's OWN calculus exactly when it equals (every identity field) the
#: one the builder makes. A structure absent here (a Poisson / Nambu-Poisson
#: structure: their calculi carry library facts by construction, never a
#: declaration) owns no calculus a declaration could speak for.
_STRUCTURE_CALCULI = {
    ("jacopy.central.algebroid.context", "Algebroid"): ("jacopy.central.algebroid.calculus", "algebroid_calculus"),
}


def _own_calculus(structure):
    """THE calculus of the library ``structure`` (``None``: the library
    builds none from it)."""
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    cls = type(structure)
    if not is_library_class(cls):
        return None
    spec = _STRUCTURE_CALCULI.get((cls.__module__, cls.__qualname__))
    if spec is None:
        return None
    import importlib

    return getattr(importlib.import_module(spec[0]), spec[1])(structure)


class CalculusHook:
    """A LIBRARY callable of a structure's calculus (its bracket or a grading
    hook): ``hook(*args) = function(structure, *context, *args)``.

    Its identity is the library function's, the structure's identity fields
    and the identity of the context objects (by object): a calculus built
    from hooks is identified by value, so two calculi of one structure are the
    same calculus and those of two same-named structures are not (K-SAG
    F25-I). A registry is never context: the hooks receive the registry of
    each question (``form_degree(expr, registry)``, ``section_test(expr,
    registry)``), and a registry in the identity would split one calculus by
    the registry it was built with (K-SAG F25G3 K4X-E M-1). ``function``
    must be a library function; the hook pickles by its constructor."""

    __slots__ = ("_fn", "_structure", "_context")

    def __init__(self, function, structure, *context) -> None:
        from jacopy.core.order import _library_function  # noqa: WPS433

        if not _library_function(function):
            raise TypeError("CalculusHook expects a library function")
        _structure_fields(structure)  # a library structure that states its identity (default reject)
        from jacopy.core.registry import PropertyRegistry  # noqa: WPS433

        if any(isinstance(c, PropertyRegistry) for c in context):
            raise TypeError(
                "a CalculusHook takes no registry as context: the hooks receive the registry of each "
                "question, a registry is no part of a calculus' identity"
            )
        object.__setattr__(self, "_fn", function)
        object.__setattr__(self, "_structure", structure)
        object.__setattr__(self, "_context", tuple(context))

    def __setattr__(self, name, value):
        raise AttributeError("CalculusHook is immutable")

    def __call__(self, *args):
        return self._fn(self._structure, *self._context, *args)

    def identity_fields(self) -> Tuple:
        from jacopy.core.order import _object_serial  # noqa: WPS433

        return (self._fn,) + _structure_fields(self._structure) + tuple(
            None if c is None else _object_serial(c) for c in self._context)

    def __reduce__(self):
        return (CalculusHook, (self._fn, self._structure) + self._context)

    def __repr__(self) -> str:
        return f"CalculusHook({self._fn.__qualname__}, {self._structure!r})"


def _rebuild_calculus(name, anchor, bracket, d_name, lie_name, form_degree,
                      section_test, skew, right_leibniz, bundle=None, skew_source=None,
                      right_leibniz_source=None, structure=None, cotangent_of=None) -> "BracketCalculus":
    return BracketCalculus(
        name, anchor=anchor, bracket=bracket, d_name=d_name,
        lie_name=lie_name, form_degree=form_degree,
        section_test=section_test, skew=skew, right_leibniz=right_leibniz, bundle=bundle,
        skew_source=skew_source, right_leibniz_source=right_leibniz_source, structure=structure,
        cotangent_of=cotangent_of,
    )


def _check_owner(calculus_name: str, calculus) -> None:
    """Operator construction contract:
    an owner, when given, is a :class:`BracketCalculus` carrying the
    operator's calculus name; an operator with a RESERVED calculus name
    is built only by the canonical instance (the name itself is
    reserved for it, :func:`_guard_reserved_name`). An ownerless operator
    is identified by its calculus name, so an ownerless or look-alike-owned
    ``ExteriorDerivative("Cartan-TM")`` would compare equal to the TM
    ``d`` and inherit every rule scoped to it."""
    if calculus is not None and not isinstance(calculus, BracketCalculus):
        raise TypeError("an operator's owner must be a BracketCalculus")
    if calculus is not None and calculus.name != calculus_name:
        raise ValueError(
            f"operator calculus name {calculus_name!r} differs from its "
            f"owning calculus {calculus.name!r}"
        )
    if calculus_name in _RESERVED_NAMES:
        canon = _canonical(calculus_name)
        if calculus is None or (canon is not None and calculus is not canon):
            raise ValueError(
                f"calculus name {calculus_name!r} is reserved: its operators "
                "are built only by the canonical calculus (use CARTAN_TM.d / "
                "CARTAN_TM.lie(X))"
            )


def belongs_to(op: Any, calculus: "BracketCalculus") -> bool:
    """Is ``op`` the ``d`` or an ``L_X`` of ``calculus``? THE shared
    owner test of every calculus-scoped rule (``dω = 0``, the Nambu
    FI, ``d² = 0``, the intrinsic ``d``/``L``, the tensor Lie evaluation,
    the tilde grading, THE typing of the TM calculus …).

    * a RESERVED calculus (``Cartan-TM``): the operator's owner must be
      the canonical instance, by object identity (copies and pickles of
      a calculus resolve to it), and ``calculus`` must be it too;
    * any other calculus: its IDENTITY FIELDS
      (:meth:`BracketCalculus.identity_fields`: name, bundle, and the
      identity of the structure it is the calculus of), compared by THE
      identity-fields core (:func:`jacopy.core.order.same_identity`). A
      same-named calculus of another structure — an algebroid with another
      anchor or bundle, another bivector — is another calculus (K-SAG
      F25-I); a calculus' bare/declared copy of ONE structure is the same.

    For a reserved calculus a ``d`` must moreover BE its ``d``; an
    unreserved calculus matches its ``d`` across bare/declared copies of
    one structure only when they are equally skew."""
    if not isinstance(op, (ExteriorDerivative, LieDerivative)):
        return False
    if not isinstance(calculus, BracketCalculus):
        return False
    if calculus.name in _RESERVED_NAMES:
        canon = _canonical(calculus.name)
        if canon is None or calculus is not canon or op._calculus is not canon:
            return False
        return not isinstance(op, ExteriorDerivative) or op == canon.d
    from jacopy.core.order import same_identity  # noqa: WPS433

    if not same_identity(op.calculus_identity, calculus.identity_fields()):
        return False
    if isinstance(op, ExteriorDerivative) and op.skew != calculus.skew:
        # a d of a same-named calculus with ANOTHER alternation (a declared
        # antisymmetric twin, a bare skew flag) is not this calculus' d: its
        # alternation would be taken as this calculus' (K-SAG F25G, register
        # S-20 / A-1)
        return False
    return True


class BracketCalculus:
    """An ``(anchor, bracket)`` pair with its derived operators.

    Parameters
    ----------
    name
        Display name of the calculus (e.g. ``"Cartan-TM"``); ONE of its
        identity fields (:meth:`identity_fields`), never the whole identity
        when the calculus names a ``structure``.
    anchor
        ``ρ``: maps a section to the vector field that acts on
        functions. The TM case passes the identity.
    bracket
        ``[·,·]``: maps two sections to their bracket (an Expr that can
        occupy an argument slot — e.g. the opaque ``LieBracketVF``).
    d_name
        Display name of the derived exterior derivative (``"d"``;
        Poisson will use ``"d̃"``).
    lie_name
        Display name of the derived Lie derivative (``"L"``; Poisson
        will use ``"L̃"``). Display only — identity is carried by the
        calculus name.
    """

    __slots__ = (
        "_name",
        "_anchor",
        "_bracket",
        "_d",
        "_lie_name",
        "_form_degree",
        "_section_test",
        "_skew",
        "_right_leibniz",
        "_bundle",
        "_skew_source",
        "_right_leibniz_source",
        "_structure",
        "_identity",
        "_kinds",
        "_cotangent_of",
    )

    def __init__(
        self,
        name: str,
        *,
        anchor: Callable[[Expr], Expr],
        bracket: Callable[[Expr, Expr], Expr],
        d_name: str = "d",
        lie_name: str = "L",
        form_degree=None,
        section_test=None,
        skew: bool = False,
        right_leibniz: bool = False,
        bundle=None,
        skew_source=None,
        right_leibniz_source=None,
        structure=None,
        cotangent_of=None,
    ) -> None:
        """``form_degree``/``section_test`` are the calculus' grading
        hooks: the TILDE calculus on ``T*M`` swaps the
        roles — its sections are 1-FORMS and its forms are
        MULTIVECTORS — so the intrinsic d/L rules must ask the
        calculus, not assume the TM grading. ``form_degree(expr,
        registry) -> Degree`` resolves the calculus-form degree
        (default: the ordinary form grading); ``section_test(expr,
        registry) -> bool`` recognizes the calculus' sections (default: the
        wedge-degree-1 derivation protocol). Both hooks receive the registry
        of the question; neither carries one of its own (a registry is no
        part of a calculus' identity).

        ``skew`` — the bracket is skew-symmetric (by construction or by
        declaration); only then is ``d`` an alternating operator.
        ``right_leibniz`` — the bracket satisfies right Leibniz BY
        CONSTRUCTION, so ``L_X`` may split ``C^∞``-multiples of
        sections by the product rule. Both default to ``False`` (no
        silent axioms).

        ``skew_source`` / ``right_leibniz_source`` — WHY the flag holds, as
        a typed source read by :func:`jacopy.core.trust.rely_on` wherever a
        decision uses the flag: a library fact by construction (minted by
        the library for THIS ``bracket``), a structure's declaration (a
        :class:`~jacopy.proof.declarations.Licence` the structure declares;
        recorded as that declaration), or nothing / anything else (the
        flag is the caller's claim, recorded as a caller assumption).

        ``bundle`` — the bundle whose sections the calculus differentiates
        along (TM for the Cartan calculus, E for an algebroid's): with no
        ``section_test``, a section is a value POSITIVELY typed as a vector of
        that bundle (:func:`~jacopy.central.objects.kind.kind_of`; K-SAG F25G
        T2a S2 / K2 S-3: an E-section, a composition ``X·Y``, ``X·f`` are no
        TM directions).

        ``cotangent_of`` — a :class:`~jacopy.central.objects.bundle.Bundle`
        ``B`` when the calculus is that of a COTANGENT algebroid of ``B``
        (the tilde and Lichnerowicz calculi): its sections are 1-forms of
        ``B`` and its ``p``-forms are ``p``-vectors of ``B``, so THE kind
        table types its values (``d̃f`` a vector field, ``L̃_α X`` a vector
        field, ``d̃X`` a bivector; K-SAG F25-T4). ``None``: the calculus
        does not say what its values are, and a value its hooks grade stays
        of unknown kind (an undeclared structure)."""
        if not isinstance(name, str) or not name:
            raise ValueError("BracketCalculus name must be a non-empty str")
        _guard_reserved_name(name)
        if not callable(anchor) or not callable(bracket):
            raise TypeError("anchor and bracket must be callables")
        self._name = name
        self._anchor = anchor
        self._bracket = bracket
        if not isinstance(skew, bool) or not isinstance(right_leibniz, bool):
            raise TypeError("skew and right_leibniz must be bools")
        self._skew = skew
        self._right_leibniz = right_leibniz
        if bundle is not None:
            from jacopy.central.objects.bundle import Bundle  # noqa: WPS433

            if not isinstance(bundle, Bundle):
                raise TypeError("bundle must be a Bundle")
        self._bundle = bundle
        if cotangent_of is not None:
            from jacopy.central.objects.bundle import Bundle  # noqa: WPS433

            if not isinstance(cotangent_of, Bundle):
                raise TypeError("cotangent_of must be a Bundle")
        self._cotangent_of = cotangent_of
        self._structure = structure
        # THE identity of the calculus, fixed at construction (K-SAG F25-I): its
        # name and bundle, WHAT it computes with (anchor, bracket, grading
        # hooks: by their own identity, jacopy.core.order.callable_identity —
        # never by name), and the structure it is the calculus of
        self._identity = (name, bundle, anchor, bracket, form_degree, section_test) + _structure_fields(structure)
        if cotangent_of is not None:
            # what the calculus' values ARE is part of what it computes (two
            # calculi typing their values differently are different calculi)
            self._identity = self._identity + ("cotangent_of", cotangent_of)
        self._d = ExteriorDerivative(
            name, name=d_name, skew=skew, calculus=self
        )
        self._lie_name = lie_name
        self._form_degree = form_degree
        self._section_test = section_test
        # WHY the bracket is skew, when the library knows it ("by construction",
        # an algebroid's declaration); None: a skew=True flag is the caller's claim
        self._skew_source = skew_source if skew else None
        self._right_leibniz_source = right_leibniz_source if right_leibniz else None
        # the source kind of each claim, decided once (the calculus is immutable)
        self._kinds = {}

    @property
    def cotangent_of(self):
        """The bundle ``B`` when this is the calculus of a cotangent algebroid
        of ``B`` (sections 1-forms, ``p``-forms ``p``-vectors), else ``None``."""
        return self._cotangent_of

    def form_degree(self, expr: Expr, registry) -> Degree:
        """The calculus-form degree of ``expr`` (raises
        :class:`ValueError` when undetermined)."""
        if self._form_degree is not None:
            return self._form_degree(expr, registry)
        try:
            return degree_of(expr, registry)
        except ValueError:
            # a caller's class that STATES its form degree (``wedge_degree``):
            # read through THE accessor, so the proof records it as the
            # caller's ``user declaration`` — not as a degree guessed from an
            # evaluation's arity (K-SAG F25-R, MERGE25 §8.2)
            from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1 K-2)

            w = own_degree(expr, attr="wedge_degree", statement="has this form degree")
            if isinstance(w, bool) or not isinstance(w, (int, Degree)):
                raise
            return Degree.const(w) if isinstance(w, int) else w

    def is_section(self, expr: Expr, registry=None) -> bool:
        """Is ``expr`` a section of this calculus' bundle? ``registry`` is the
        question's registry (THE typing types a value only with its
        declarations); ``None`` reads the proof context's."""
        if registry is None:
            from jacopy.proof.registry_facts import current_context  # noqa: WPS433

            ctx = current_context()
            registry = ctx[0] if ctx is not None else None
        if self._section_test is not None:
            return self._section_test(expr, registry)
        return isinstance(expr, Derivation) and self._typed_section(expr, registry)

    def _typed_section(self, expr: Expr, registry=None) -> bool:
        """``expr`` is POSITIVELY a section of the calculus' bundle by THE
        typing (:func:`~jacopy.central.objects.kind.kind_of`, which reads a
        caller's own ``wedge_degree`` statement through core.trust): a vector
        of that bundle; with no bundle named, a vector field of M (a vector
        that acts on functions — never a section of another bundle, never a
        composition)."""
        from jacopy.central.objects.kind import is_operator_factor, kind_of  # noqa: WPS433

        if registry is None:
            from jacopy.proof.registry_facts import current_context  # noqa: WPS433

            ctx = current_context()
            registry = ctx[0] if ctx is not None else None
        k = kind_of(expr, registry)
        if k.kind == "multivector" and k.concrete_degree == 1:
            k = type(k)("vector", bundle=k.bundle)
        if k.kind != "vector":
            return False
        if self._bundle is not None:
            from jacopy.central.objects.operand import same_bundle  # noqa: WPS433 - THE typing bundle identity
            from jacopy.core.trust import is_tangent_bundle  # noqa: WPS433

            if k.bundle is not None:
                return same_bundle(k.bundle, self._bundle)
            if is_tangent_bundle(self._bundle):
                # a vector whose node carries no bundle is a TM direction only by
                # THE vector-field judgment (the closed allowlist with its
                # reviewed grants: π♯α of a bivector, …)
                from jacopy.proof.kernel.extensionality import is_tangent_vector_field  # noqa: WPS433

                return is_tangent_vector_field(expr, registry)
            return False
        return is_operator_factor(k, expr)

    @property
    def name(self) -> str:
        return self._name

    @property
    def structure(self):
        """The structure this is the calculus of (``None``: none named)."""
        return self._structure

    def identity_fields(self) -> Tuple:
        """THE identity fields of the calculus: ``(name, bundle, anchor,
        bracket, form_degree, section_test)`` — the callables by their own
        identity (:func:`jacopy.core.order.callable_identity`: a library
        function or a library structure's method by value, anything else by
        object), so two same-named calculi computing with other maps are
        different — followed, when it is the calculus of a structure, by that
        structure's class name and identity fields (an algebroid's carrier:
        name, bundle, anchor; a Poisson structure's bivector). Compared by THE
        identity-fields core (:func:`jacopy.core.order.same_identity`)."""
        return self._identity

    def fact_subjects(self, claim):
        """The maps the claim ``claim`` of this calculus rests on (the object
        protocol of :func:`jacopy.core.trust.source_kind`): skewness rests on
        the bracket; right Leibniz ``[X, fY] = ρ(X)(f)Y + f[X, Y]`` on the
        anchor AND the bracket. ``None`` for any other claim."""
        if claim == SKEW_CLAIM:
            return (self._bracket,)
        if claim == RIGHT_LEIBNIZ_CLAIM:
            return (self._anchor, self._bracket)
        return None

    def is_object_of(self, structure) -> bool:
        """Is this calculus ``structure``'s OWN calculus (the object protocol
        of :func:`jacopy.core.trust.source_kind`: only then does a
        declaration of ``structure`` speak about it)? It names
        ``structure`` (:func:`jacopy.core.trust.same_structure`) and every
        identity field — name, bundle, anchor, bracket, grading hooks,
        structure — equals that of the calculus the library builds from
        ``structure`` (:data:`_STRUCTURE_CALCULI`). A calculus of another
        bracket or anchor naming ``structure``, and a calculus naming no
        structure, are not (K-SAG F25G2 S-2)."""
        from jacopy.core.order import same_identity  # noqa: WPS433
        from jacopy.core.trust import same_structure  # noqa: WPS433

        if self._structure is None or not same_structure(self._structure, structure):
            return False
        own = _own_calculus(structure)
        return own is self or (isinstance(own, BracketCalculus)
                               and same_identity(self.identity_fields(), own.identity_fields()))

    def source_kind_of(self, claim) -> str:
        """The source kind (:func:`jacopy.core.trust.source_kind`) of this
        calculus' source for ``claim`` (``skew_source`` for skewness,
        ``right_leibniz_source`` for right Leibniz); decided once."""
        hit = self._kinds.get(claim)
        if hit is None:
            from jacopy.core.trust import source_kind  # noqa: WPS433

            hit = source_kind(self._skew_source if claim == SKEW_CLAIM
                              else self._right_leibniz_source if claim == RIGHT_LEIBNIZ_CLAIM else None,
                              self, claim)
            self._kinds[claim] = hit
        return hit

    @property
    def skew(self) -> bool:
        """Is the bracket skew-symmetric (``d`` alternating)?"""
        return self._skew

    @property
    def skew_source(self):
        """Why the bracket is skew-symmetric, when the library knows it; ``None``
        for a bare ``skew=True`` (the caller's claim, recorded where used)."""
        return self._skew_source

    @property
    def bundle(self):
        """The bundle the calculus differentiates along (``None``: not named —
        THE typing then reads the calculus' own hooks, ``form_degree`` /
        ``section_test``, :func:`~jacopy.central.objects.kind._kind_of_hooked_act`;
        nothing is opaque)."""
        return self._bundle

    @property
    def right_leibniz(self) -> bool:
        """Does the bracket satisfy right Leibniz by construction?"""
        return self._right_leibniz

    @property
    def right_leibniz_source(self):
        """Why the bracket is right-Leibniz, when the library knows it;
        ``None`` for a bare ``right_leibniz=True`` (the caller's claim,
        recorded where used)."""
        return self._right_leibniz_source

    def is_section_valued(self, expr: Expr, registry=None) -> bool:
        """Is ``expr`` a section-valued expression: a section, a
        ``C^∞``-multiple ``f_1⋯f_k·Y`` of one, or a sum/negation of
        such?"""
        if self._section_test is None:
            # THE typing (ordered products: ``X·f`` is X∘f, no section;
            # ``f·X``, sums, negations of sections are)
            return self._typed_section(expr, registry)
        if self.is_section(expr, registry):
            return True
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0)
        from jacopy.central.objects.multivector import PVector

        if isinstance(expr, PVector) and own_degree(expr, mode="raw") == Degree.const(1):
            return True  # a 1-vector IS a section
        if isinstance(expr, Neg):
            return self.is_section_valued(expr.arg, registry)
        if isinstance(expr, Sum):
            return bool(expr.children) and all(
                self.is_section_valued(c, registry) for c in expr.children
            )
        if not isinstance(expr, Product):
            return False
        from jacopy.central.calculus.scalars import is_scalar_function

        rest = [
            c for c in expr.children
            if not is_scalar_function(c, registry)
        ]
        return len(rest) == 1 and self.is_section_valued(rest[0], registry)

    @property
    def d(self) -> ExteriorDerivative:
        """The derived exterior derivative of this calculus."""
        return self._d

    def anchor(self, X: Expr) -> Expr:
        """``ρ(X)`` — the acting vector field of the section ``X``."""
        return self._anchor(X)

    def bracket(self, X: Expr, Y: Expr) -> Expr:
        """``[X, Y]`` — the bracket of this calculus."""
        return self._bracket(X, Y)

    def lie(self, X: Expr) -> LieDerivative:
        """``L_X`` — the derived Lie derivative in the direction ``X``."""
        return LieDerivative(
            self._name, X, op_name=self._lie_name, calculus=self
        )

    def __repr__(self) -> str:
        if self._structure is None:
            return f"BracketCalculus({self._name!r})"
        return f"BracketCalculus({self._name!r}, structure={self._structure!r})"

    # A calculus is immutable: copies are the calculus itself, and a
    # reserved calculus unpickles to its canonical instance (its owner
    # identity survives; no lambda is pickled for it).
    def __copy__(self) -> "BracketCalculus":
        return self

    def __deepcopy__(self, memo) -> "BracketCalculus":
        return self

    def __reduce__(self):
        if self._name in _RESERVED_NAMES:
            return (_rebuild_reserved, (self._name,))
        return (_rebuild_calculus, (
            self._name, self._anchor, self._bracket, self._d.name,
            self._lie_name, self._form_degree, self._section_test,
            self._skew, self._right_leibniz, self._bundle, self._skew_source,
            self._right_leibniz_source, self._structure, self._cotangent_of,
        ))


def _structure_ownership(calculus: BracketCalculus):
    """``(owner, identity)`` of a calculus-scoped rule of ``calculus``: a rule
    of the calculus of a STRUCTURE is that structure's rule (K-SAG F25-I) —
    its owner is the structure (sealed at construction; its proof steps record
    it, ``check_owners`` sees it) and its citation key names the calculus'
    identity, not its display name. ``(None, None)`` for a calculus naming no
    structure (the rule stays ownerless). The rule's constructor assigns both."""
    if calculus.structure is None:
        return None, None
    return calculus.structure, _identity_key(calculus.identity_fields())


def _slot_ok(
    calc: BracketCalculus, slot: Expr, registry
) -> bool:
    """Evaluation slots must hold SECTIONS of the calculus' bundle.

    A slot that is determinably a *form* of this calculus (concrete
    calculus-degree ≥ 1) is ill-typed — the intrinsic rules must stay
    inert instead of unrolling it into nonsense like ``[X, γ]_VF``
    with a 1-form ``γ`` in a vector-field bracket. An undeterminable degree is
    not shown to be a section: the rule stays inert (K-SAG F25-T4).

    A calculus that names its bundle asks THE typing (one source with the
    typed-site judgment; K-SAG F25-5, F25G4 K3d: the form-degree reading was
    bundle-blind — an E-section passed a TM slot): a vector field of M for
    the tangent calculus, a section of that bundle otherwise. A calculus
    graded by its own hooks (no bundle named) asks those hooks."""
    bundle = getattr(calc, "bundle", None)
    if bundle is not None:
        from jacopy.central.objects.kind import kind_of, slot_fit  # noqa: WPS433
        from jacopy.core.trust import is_tangent_bundle  # noqa: WPS433

        want = "tangent" if is_tangent_bundle(bundle) else ("section", bundle)
        return slot_fit(kind_of(slot, registry), want) == "ok"
    try:
        k = calc.form_degree(slot, registry).as_int()
        if k is None:
            # a symbolic calculus-degree is no concrete degree (it is not
            # compared with an int): undetermined, as below
            raise ValueError("symbolic calculus-form degree")
        return k < 1
    except ValueError:
        # the form degree is not determined: the slot fits only when the
        # calculus' own section test SHOWS it is a section — the evaluation's
        # position is no declaration, nothing is recorded as an assumption
        # (K-SAG F25-T4, the lead rule of 2026-10-29: no type read from a use)
        return bool(calc.is_section_valued(slot, registry))


def _evaluate(
    omega: Expr,
    args: Tuple[Expr, ...],
    *,
    slot_kind: str = "vector",
) -> Expr:
    """``ω(args)`` in node form: 0 args → ``ω`` itself, 1 arg → the
    canonical pairing, ≥2 args → a MultiEval with the source node's
    ``slot_kind``. Whether it alternates is a property of ``ω``, decided
    by THE judgment (:func:`jacopy.core.multi_eval.alternation`) where it
    is used — never a flag carried along (a general covariant tensor is
    never made alternating: ``(L_X T)(Y,Y) = 0`` stays unprovable)."""
    if not args:
        return omega
    if len(args) == 1:
        return Pairing(omega, args[0])
    return MultiEval(omega, *args, slot_kind=slot_kind)


class IntrinsicDDefinition(Definition):
    """The Palais formula as the definitional expansion of ``dω(…)``.

    Fires on two shapes rooted at this calculus' ``d``:

    * ``⟨dω, X⟩`` (a :class:`Pairing` whose form slot is ``Act(d, ω)``)
      — the arity-1 evaluation. Requires ``ω`` to be determinably a
      0-form; rewrites to ``ρ(X)(ω)``.
    * ``(dω)(X_0, …, X_k)`` (a :class:`MultiEval` with head
      ``Act(d, ω)``) — the general unroll for ``k+1`` slots. When
      ``|ω|`` is a determinable integer it must equal ``k`` (otherwise
      the node is left inert for diagnostics); a symbolic ``|ω|`` is
      unrolled as declared by the caller (same arity policy as
      ``Form.__call__``).

    Nested occurrences (``d(dω)`` inner evaluations) unfold recursively
    under the engine fix-point.
    """

    anchor = (Pairing, MultiEval)

    def __init__(
        self,
        calculus: BracketCalculus,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        if not isinstance(calculus, BracketCalculus):
            raise TypeError("IntrinsicDDefinition expects a BracketCalculus")
        self._calc = calculus
        self._registry = registry
        owner, identity = _structure_ownership(calculus)
        if owner is not None:
            self.owner = owner
            self.identity = (type(self).__name__, identity)
        self.name = (
            f"intrinsic d ({calculus.name}): Palais formula "
            "dω(X_0,…,X_p) = Σ(−1)^i ρ(X_i)(ω(…)) + Σ(−1)^{i+j} ω([X_i,X_j],…)"
        )

    # ---- helpers ----------------------------------------------------- #

    def _is_this_d(self, head: Expr) -> bool:
        return (
            isinstance(head, Act)
            and isinstance(head.op, ExteriorDerivative)
            and belongs_to(head.op, self._calc)
        )

    def _degree_of_arg(self, omega: Expr) -> Optional[int]:
        try:
            return self._calc.form_degree(omega, self._registry).as_int()
        except ValueError:
            return None

    # ---- Definition API ---------------------------------------------- #

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T; F25-3): the rule fires only on a
        # TYPED site, asked after the shape test — for EVERY calculus: one that
        # names its bundle is typed by THE kind table, one that names none (the
        # tilde and Lichnerowicz calculi, a caller's) by its own hooks
        # (kind._kind_of_hooked_act; an untyped site never fires the rule)
        if not self._matches_shape(expr):
            return False
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        # a symbolic form degree is never unrolled by the evaluation's arity
        # (lead decision 2026-10-29, K-SAG F25-T4): the full-evaluation formula
        # fires on a concrete degree only (see _matches_shape)
        return typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Pairing):
            # the d-headed slot by ROLE, never by position (pairing_roles)
            roles = pairing_roles(expr, self._is_this_d)
            if roles is None:
                return False
            head, section = roles
            if not _slot_ok(self._calc, section, self._registry):
                return False
            return self._degree_of_arg(head.arg) == 0
        if isinstance(expr, MultiEval):
            if not self._is_this_d(expr.head):
                return False
            if not all(
                _slot_ok(self._calc, a, self._registry)
                for a in expr.args
            ):
                return False
            # the Palais formula is the FULL evaluation of d of a p-form on
            # p + 1 sections: a concrete degree only — a symbolic one is never
            # read from the arity (K-SAG F25-T4; X(ω(Y)) of a (k − 1)-form is
            # ill-typed unless k = 1, and the prove gate names that equation)
            return self._degree_of_arg(expr.head.arg) == expr.arity - 1
        return False

    def rewrite(self, expr: Expr) -> Expr:
        if isinstance(expr, Pairing):
            head, section = pairing_roles(expr, self._is_this_d)
            return Act(self._calc.anchor(section), head.arg)
        omega = expr.head.arg
        args = expr.args
        # whether ω(args) alternates is a property of ω, decided where it
        # is used by THE judgment (core.multi_eval.alternation): never a
        # flag carried from the node being unrolled (review M-1)
        terms = []
        for i, Xi in enumerate(args):
            rest = args[:i] + args[i + 1:]
            inner = _evaluate(
                omega,
                rest,
                slot_kind=expr.slot_kind,
            )
            term: Expr = Act(self._calc.anchor(Xi), inner)
            terms.append(Neg(term) if i % 2 else term)
        for i in range(len(args)):
            for j in range(i + 1, len(args)):
                br = self._calc.bracket(args[i], args[j])
                rest = tuple(
                    a for idx, a in enumerate(args) if idx not in (i, j)
                )
                inner = _evaluate(
                    omega,
                    (br,) + rest,
                        slot_kind=expr.slot_kind,
                )
                terms.append(Neg(inner) if (i + j) % 2 else inner)
        return Sum(*terms)


class IntrinsicLDefinition(Definition):
    """The canonical definition of ``L_X`` as engine rules.

    Three shapes rooted at this calculus' :class:`LieDerivative`:

    * ``L_X f → ρ(X)(f)`` for a certain scalar function (``Act`` with a
      :class:`LieDerivative` operator);
    * ``L_X Y → [X, Y]`` for a section in the argument slot;
    * evaluation on covariant slots: ``⟨L_X ω, Y⟩`` and
      ``(L_X ω)(Y_1, …, Y_k)`` unroll to
      ``ρ(X)(ω(…)) − Σ_i ω(…, [X, Y_i], …)``, with the same arity
      policy as the intrinsic ``d`` (concrete degree must match the
      slot count; symbolic degree is caller-asserted).
    """

    anchor = (Act, Pairing, MultiEval)

    def __init__(
        self,
        calculus: BracketCalculus,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        if not isinstance(calculus, BracketCalculus):
            raise TypeError("IntrinsicLDefinition expects a BracketCalculus")
        self._calc = calculus
        self._registry = registry
        owner, identity = _structure_ownership(calculus)
        if owner is not None:
            self.owner = owner
            self.identity = (type(self).__name__, identity)
        self.name = (
            f"intrinsic L ({calculus.name}): L_X f = ρ(X)(f), "
            "L_X Y = [X,Y], (L_X ω)(Y…) = ρ(X)(ω(Y…)) − Σ ω(…,[X,Y_i],…)"
        )

    # ---- helpers ----------------------------------------------------- #

    def _is_this_L(self, head: Expr) -> bool:
        return (
            isinstance(head, Act)
            and isinstance(head.op, LieDerivative)
            and belongs_to(head.op, self._calc)
        )

    def _is_section(self, expr: Expr) -> bool:
        # Delegated to the calculus: the TM default is the
        # wedge-degree-1 derivation protocol; the tilde calculus
        # recognizes 1-FORMS as its sections.
        return self._calc.is_section(expr, self._registry)

    def _degree_int(self, omega: Expr) -> Optional[int]:
        try:
            return self._calc.form_degree(omega, self._registry).as_int()
        except ValueError:
            return None

    # ---- Definition API ---------------------------------------------- #

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T; F25-3), as for the intrinsic d:
        # every calculus, a bundle-less one typed by its own hooks
        if not self._matches_shape(expr):
            return False
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        # a symbolic form degree is never unrolled by the evaluation's arity
        # (lead decision 2026-10-29, K-SAG F25-T4): the full-evaluation formula
        # fires on a concrete degree only (see _matches_shape)
        return typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.calculus.scalars import is_scalar_function

        if isinstance(expr, Pairing):
            roles = pairing_roles(expr, self._is_this_L)
            head = roles[0] if roles is not None else None
        else:
            head = expr if isinstance(expr, Act) else (expr.head if isinstance(expr, MultiEval) else None)
        if isinstance(head, Act) and isinstance(head.op, LieDerivative) and belongs_to(head.op, self._calc):
            # positive typing (K-SAG F25G K2 S-3): L_X differentiates along a
            # SECTION of the calculus — never along a composition X·Y, an
            # operator X·f, a section of another bundle or an untyped value
            if not self._calc.is_section_valued(head.op.vector, self._registry):
                return False
        if isinstance(expr, Act) and isinstance(expr.op, LieDerivative):
            if not belongs_to(expr.op, self._calc):
                return False
            if is_scalar_function(expr.arg, self._registry) or (
                self._is_section(expr.arg)
            ):
                return True
            # Without CONSTRUCTIVE right Leibniz, L_X(f·Y) is the
            # bracket [X, f·Y] by definition — the generic product rule
            # (L_X a Derivation) would silently assume right Leibniz.
            return not self._calc.right_leibniz and (
                self._calc.is_section_valued(expr.arg, self._registry)
            )
        if isinstance(expr, Pairing):
            roles = pairing_roles(expr, self._is_this_L)
            if roles is None:
                return False
            lie, section = roles
            if not _slot_ok(self._calc, section, self._registry):
                return False
            return self._degree_int(lie.arg) == 1
        if isinstance(expr, MultiEval):
            if not self._is_this_L(expr.head):
                return False
            if not all(
                _slot_ok(self._calc, a, self._registry)
                for a in expr.args
            ):
                return False
            # the intrinsic formula is the FULL evaluation of L_X of a p-form on
            # p sections: a concrete degree only — a symbolic one is never read
            # from the arity (K-SAG F25-T4)
            return self._degree_int(expr.head.arg) == expr.arity
        return False

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.central.calculus.scalars import is_scalar_function

        if isinstance(expr, Act) and isinstance(expr.op, LieDerivative):
            X = expr.op.vector
            if is_scalar_function(expr.arg, self._registry):
                return Act(self._calc.anchor(X), expr.arg)
            return self._calc.bracket(X, expr.arg)
        if isinstance(expr, Pairing):
            lie, Y = pairing_roles(expr, self._is_this_L)
            X = lie.op.vector
            omega = lie.arg
            return Sum(
                Act(self._calc.anchor(X), Pairing(omega, Y)),
                Neg(Pairing(omega, self._calc.bracket(X, Y))),
            )
        X = expr.head.op.vector
        omega = expr.head.arg
        args = expr.args
        terms = [
            Act(
                self._calc.anchor(X),
                _evaluate(
                    omega,
                    args,
                    slot_kind=expr.slot_kind,
                ),
            )
        ]
        for i in range(len(args)):
            replaced = (
                args[:i] + (self._calc.bracket(X, args[i]),) + args[i + 1:]
            )
            terms.append(
                Neg(
                    _evaluate(
                        omega,
                        replaced,
                        slot_kind=expr.slot_kind,
                    )
                )
            )
        return Sum(*terms)


class HeadSumDefinition(Definition):
    """Linearity in the *head* slot: ``⟨α + β, Y⟩ → ⟨α, Y⟩ + ⟨β, Y⟩``
    and ``(ω + η)(Y…) → ω(Y…) + η(Y…)``.

    Only the head/form slot is split. The argument slots are
    deliberately NOT split here: the collecting pass
    (:func:`~jacopy.algorithms.factor_terms.collect_pairings`) groups
    argument slots, and an engine-side split would ping-pong against
    it. Head sums are never produced by the collector, so this
    direction is safe.
    """

    name = "slot linearity: sums in the head slot distribute"
    anchor = (Pairing, MultiEval)

    def __init__(self, registry=None) -> None:
        # THE typing's registry for the positive site check (K-SAG F25G)
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire;
        # and every evaluation it writes is typed too: a typed head sum is never
        # split into an ill-typed evaluation (a zero summand of another degree,
        # tolerated in the sum, ``⟨α + 0·B, Y⟩``, would stand alone as the
        # mismatch ``⟨0·B, Y⟩`` that no rule may absorb; K-SAG F26-MEK, MEK-1).
        # The node stays until simplify absorbs that summand, then splits.
        from jacopy.proof.kernel.extensionality import typed_node, typed_site  # noqa: WPS433

        reg = getattr(self, "_registry", None)
        return self._matches_shape(expr) and typed_site(expr, reg) \
            and all(typed_node(term, reg) for term in self._split(expr))

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Pairing):
            return isinstance(expr.alpha, Sum)
        if isinstance(expr, MultiEval):
            # every distributed term must be a well-formed evaluation: a head
            # term the evaluation node refuses (a 3-vector of a sum ``P3 + f``
            # evaluated on two vectors) leaves the node as it is — a rewrite
            # never raises on an ill-typed operand (K-SAG F25G K2 K-1)
            return isinstance(expr.head, Sum) and self._terms(expr) is not None
        return False

    def _split(self, expr: Expr):
        """The evaluations the split writes, one per head term."""
        if isinstance(expr, Pairing):
            return tuple(Pairing(term, expr.X) for term in expr.alpha.children)
        return self._terms(expr)

    def _terms(self, expr: Expr):
        from jacopy.errors import JacoPyError  # noqa: WPS433

        try:
            return tuple(MultiEval(term, *expr.args, slot_kind=self._slot_kind_of(term, expr.slot_kind))
                         for term in expr.head.children)
        except JacoPyError:
            return None

    def _slot_kind_of(self, term: Expr, given: str) -> str:
        """The slot kind of ``term``'s OWN evaluation, by THE typing (K-SAG F25-4
        T5, F25G3 K3 M-2): the sum's slot kind is no term's — ``(T + S)(X)`` of a
        (1, 1) and a (0, 2) tensor evaluates T on mixed slots, S on vector ones. A
        term the typing gives no signature keeps the node's slot kind (its
        evaluation node decides whether it is well formed)."""
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        k = kind_of(term, getattr(self, "_registry", None))
        if k.kind == "form":
            return "vector"
        if k.kind == "multivector":
            return "covector"
        if k.kind == "tensor" and k.signature is not None:
            q, r = k.signature
            return "vector" if q == 0 else "covector" if r == 0 else "mixed"
        return given

    def rewrite(self, expr: Expr) -> Expr:
        return Sum(*self._split(expr))


class HeadScalarDefinition(Definition):
    """``C^∞``-linearity in the head slot: ``⟨f·α, Y⟩ → f·⟨α, Y⟩``
    (and the :class:`MultiEval` analogue).

    Definitional — evaluation of a form is ``C^∞``-linear in the form.
    Certainly-scalar factors are pulled out of a Product head wherever
    they sit (canonical sorting may have reordered them); the rule
    only fires when a non-scalar factor remains to stay the head.
    Needed by the coboundary-Leibniz derivation, which pairs
    ``f·Dg`` heads against generic sections; generic, not
    algebroid-specific.
    """

    name = "slot linearity: scalar factors pull out of the head slot"
    anchor = (Pairing, MultiEval)

    def __init__(self, registry=None) -> None:
        self._registry = registry

    def _split(self, head: Expr):
        # THE scalar pull-out (scalars.scalar_split, K-SAG F25-5 lane D: this rule
        # had its own copy): a ZERO multiple stays in the head slot (whether
        # ⟨0·α, Y⟩ is 0 is THE typed zero judgment's — pulled out, 0·⟨α, Y⟩ would
        # hide a typed form behind an evaluation, K-SAG MERGE2), and a function
        # declared NonCommuting, or one behind an operator, never
        # moves
        from jacopy.central.calculus.scalars import scalar_split

        # the head slot LEADS the evaluation (nothing is written before it): its leading
        # functions are pulled in place, a NonCommuting one included (THE order-preserving
        # pull; K-SAG F26-KO r2 M-3, lead decision A)
        split = scalar_split(head, self._registry, passes=(), anywhere=True, leads=True)
        if split is None:
            return None
        scalar, rest = split
        return (list(scalar.children) if isinstance(scalar, Product) else [scalar]), rest

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Pairing):
            from jacopy.core.pairing import form_first  # noqa: WPS433

            # THE pairing reads form first (KO S-2): a stored first slot that THE typing reads a
            # vector beside a 1-form is no head; its factors would pass the form (``⟨f·X, a⟩`` IS
            # ``⟨a, f·X⟩``), a move this rule does not declare — the normal form exchanges the slots
            if form_first(expr, self._registry) is not None:
                return False
        head = expr.alpha if isinstance(expr, Pairing) else expr.head
        return self._split(head) is not None

    def requirements(self, expr: Expr):
        """Each pulled factor may move, and commutes with every factor of the
        head written before it (THE order judgment; K-SAG F25-6 lane O). The
        head slot LEADS the evaluation: nothing is written before it, nothing
        is passed (``passes=()``, the slot-pull ratchet's explicit answer)."""
        from jacopy.central.calculus.scalars import pull_requirements

        head = expr.alpha if isinstance(expr, Pairing) else expr.head
        split = self._split(head)
        return () if split is None else pull_requirements(head, split[0], leads=True, registry=self._registry,
                                                          passes=())

    def rewrite(self, expr: Expr) -> Expr:
        if isinstance(expr, Pairing):
            scalars, core = self._split(expr.alpha)
            return Product(*scalars, Pairing(core, expr.X))
        scalars, core = self._split(expr.head)
        return Product(
            *scalars,
            MultiEval(
                core,
                *expr.args,
                slot_kind=expr.slot_kind,
            ),
        )


class ValuedHeadEvaluationDefinition(Definition):
    """Evaluation of a VALUED form ``α·v`` (form coefficients ``α`` times ONE
    value ``v`` — a vector, a section of E, a multivector or a tensor; an
    element of Ω^p(M; F)): the form slots are the coefficients' slots, the
    value is carried —

    * ``⟨α·v, Y⟩ → ⟨α, Y⟩·v``;
    * ``(α·v)(Y₁, …, Y_k) → α(Y₁, …, Y_k)·v``;
    * ``ι_Y(α·v) → (ι_Y α)·v``.

    Definitional (Ω^p(M; F) = Ω^p(M) ⊗ Γ(F); K-SAG F25-5, F25G4 K3b K-4 /
    F25G3 T2a K-2). Fires only on a TYPED site whose head THE typing reads as
    a valued form (:func:`~jacopy.central.objects.kind.kind_of`)."""

    name = "valued forms: an evaluation acts on the form coefficients and carries the value"
    anchor = (Pairing, MultiEval, Act)

    def __init__(self, registry=None) -> None:
        self._registry = registry

    def _split(self, head: Expr):
        """``(coefficients, value)`` of a valued-form product head, else ``None``."""
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        if not (isinstance(head, Product) and len(head.children) >= 2):
            return None
        if kind_of(head, self._registry).kind != "valued_form":
            return None
        values, coeff = [], []
        for c in head.children:
            k = kind_of(c, self._registry)
            if k.kind in ("form", "function"):
                coeff.append(c)
            elif k.kind in ("vector", "multivector", "tensor") and not k.zero:
                values.append(c)
            else:
                return None
        if len(values) != 1 or not coeff:
            return None
        return (coeff[0] if len(coeff) == 1 else Product(*coeff)), values[0]

    def _head(self, expr: Expr):
        from jacopy.central.objects.interior import Interior  # noqa: WPS433

        if isinstance(expr, Pairing):
            return expr.alpha
        if isinstance(expr, MultiEval):
            return expr.head
        if isinstance(expr, Act) and type(expr.op) is Interior:
            return expr.arg
        return None

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        head = self._head(expr)
        if head is None:
            return False
        split = self._split(head)
        if split is None:
            return False
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        # the coefficients' evaluation must itself be a value (THE typing): a
        # rewrite never produces an ill-typed term
        return kind_of(self._result(expr, *split), self._registry).known

    def _covector_first(self, expr: Expr, head: Expr) -> bool:
        """A TM-valued form evaluated with a 1-form in its first slot: the (1, p)
        tensor reading (``kind._valued_as_tensor``; covector slots first)."""
        from jacopy.central.objects.kind import _valued_as_tensor, kind_of  # noqa: WPS433

        if not (isinstance(expr, MultiEval) and expr.args):
            return False
        k0 = kind_of(expr.args[0], self._registry)
        return k0.kind == "form" and k0.concrete_degree == 1 \
            and _valued_as_tensor(kind_of(head, self._registry)) is not None

    def _result(self, expr: Expr, coeff: Expr, value: Expr) -> Expr:
        if self._covector_first(expr, self._head(expr)):
            # (α·X)(β, Y…) = β(X)·α(Y…) (MERGE-F25-6: the (1, p) tensor reading)
            beta, rest = expr.args[0], expr.args[1:]
            tail = MultiEval(coeff, *rest) if rest else coeff  # the form's slots take vectors
            return Product(Pairing(beta, value), tail)
        return Product(self._evaluate(expr, coeff), value)

    def _evaluate(self, expr: Expr, coeff: Expr) -> Expr:
        """The same evaluation applied to the coefficients: ``⟨α, Y⟩`` of a 1-form
        (``ι_Y α`` of a higher form: the pairing of a p-form with one vector is
        its insertion, as THE typing reads ``⟨w·u, Y⟩``), ``α(Y…)``, ``ι_Y α``."""
        from jacopy.central.objects.interior import Interior  # noqa: WPS433
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        if isinstance(expr, Pairing):
            k = kind_of(coeff, self._registry)
            if k.kind == "form" and k.concrete_degree == 1:
                return Pairing(coeff, expr.X)
            return Act(Interior(expr.X), coeff)
        if isinstance(expr, MultiEval):
            if expr.slot_kind == "mixed":
                # the node was built on a tensor (a ⊗ X rewritten to a·X, MERGE-F25-6): the
                # form coefficients take vector slots
                return MultiEval(coeff, *expr.args)
            return MultiEval(coeff, *expr.args, slot_kind=expr.slot_kind)
        return Act(expr.op, coeff)

    def rewrite(self, expr: Expr) -> Expr:
        coeff, value = self._split(self._head(expr))
        return self._result(expr, coeff, value)


class FormTensorValueDefinition(Definition):
    """A form tensor a value IS the valued form: ``α ⊗ v → α·v`` for ONE
    form ``α`` of a concrete degree ``p ≥ 1`` written FIRST and ONE value ``v``
    (a section of a bundle E, or a vector of TM). Definitional:
    Ω^p(M; E) ≅ Γ(Λ^p T*M ⊗ E), and for E = TM the (1, p) tensor of the
    library's slot convention (covector slots first: ``(α ⊗ X)(β, Y) =
    β(X)·α(Y) = (α·X)(β, Y)``; :func:`jacopy.central.objects.kind._valued_as_tensor`).
    ``v ⊗ α`` is never rewritten: the written order of a tensor product is
    kept (K-SAG F25-5 lane T, F25G4 K3b K-1; lead decision (A) at MERGE-F25-6).
    Fires only on a TYPED site whose product THE typing reads as a valued
    form."""

    name = "a form tensor a value is the valued form (Omega^p(M; E) = Gamma(Lambda^p T*M (x) E))"
    anchor = TensorProduct

    def __init__(self, registry=None) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.objects.kind import _as_vector, kind_of  # noqa: WPS433

        if type(expr) is not TensorProduct or len(expr.children) != 2:
            return False
        form, value = expr.children
        kf, kv = kind_of(form, self._registry), _as_vector(kind_of(value, self._registry))
        if kf.kind != "form" or kf.zero or kf.concrete_degree is None or kf.concrete_degree < 1:
            return False
        if kv.kind != "vector" or kv.zero:
            return False
        return kind_of(Product(form, value), self._registry).kind == "valued_form"

    def rewrite(self, expr: Expr) -> Expr:
        form, value = expr.children
        return Product(form, value)


class SlotNegDefinition(Definition):
    """Multilinearity: a ``Neg`` in an evaluation slot pulls out.

    ``⟨α, −V⟩ → −⟨α, V⟩``, ``⟨−α, X⟩ → −⟨α, X⟩`` and the analogous
    single-Neg pull-out for :class:`MultiEval` slots/heads. Definitional
    (linearity of the evaluation primitives); keeps canonical-form
    rewrites (e.g. bracket orientation) composable with slot rules.
    """

    name = "slot linearity: Neg pulls out of evaluation slots"
    anchor = (Pairing, MultiEval)

    def __init__(self, registry=None) -> None:
        # THE typing's registry for the positive site check (K-SAG F25G)
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Pairing):
            return isinstance(expr.alpha, Neg) or isinstance(expr.X, Neg)
        if isinstance(expr, MultiEval):
            return isinstance(expr.head, Neg) or any(
                isinstance(a, Neg) for a in expr.args
            )
        return False

    def rewrite(self, expr: Expr) -> Expr:
        if isinstance(expr, Pairing):
            sign = 0
            alpha, X = expr.alpha, expr.X
            while isinstance(alpha, Neg):
                sign ^= 1
                alpha = alpha.arg
            while isinstance(X, Neg):
                sign ^= 1
                X = X.arg
            node: Expr = Pairing(alpha, X)
            return Neg(node) if sign else node
        sign = 0
        head = expr.head
        while isinstance(head, Neg):
            sign ^= 1
            head = head.arg
        args = []
        for a in expr.args:
            while isinstance(a, Neg):
                sign ^= 1
                a = a.arg
            args.append(a)
        node = MultiEval(
            head, *args, slot_kind=expr.slot_kind,
        )
        return Neg(node) if sign else node


class SlotZeroDefinition(Definition):
    """Multilinearity in the zero slot: ``⟨α, 0⟩ = 0``, ``⟨0, X⟩ = 0``,
    and a :class:`MultiEval` with any zero slot (or zero head) is 0.

    Definitional (linearity of the pairing / evaluation primitives);
    what lets a cited bracket identity ``V → 0`` finish the job inside
    an evaluation slot.
    """

    name = "slot linearity: evaluation with a zero slot vanishes"
    anchor = (Pairing, MultiEval)

    def matches(self, expr: Expr) -> bool:
        # THE multilinear zero (K-SAG MERGE2): the zero slot and every other
        # operand typed for its slot — ⟨0, X⟩ with X a vector, ⟨α, 0⟩ with α
        # a form, an evaluation with typed head and arguments
        from jacopy.core.expr import Integer as _Int
        from jacopy.proof.kernel.extensionality import typed_node, typed_site, zero_by_linearity

        zero = _Int(0)
        if isinstance(expr, Pairing):
            parts = (expr.alpha, expr.X)
        elif isinstance(expr, MultiEval):
            parts = (expr.head,) + tuple(expr.args)
        else:
            return False
        if not any(p == zero for p in parts):
            return False
        # THE positive-typing question of every rule (ratchet R-7), then the
        # rule's own sharper ones below
        if not typed_site(expr):
            return False
        if not typed_node(expr):
            # the evaluation itself must be typed by THE typing (kind, arity,
            # slot kind of each argument, bundle): ω(0, f), ω(0, X, Y) for a
            # 2-form, ⟨0, ω₂⟩, g(0) are not evaluations (K-SAG F25, T2a S6, K3 K-1)
            return False
        if isinstance(expr, Pairing):
            # the pairing stores its two operands in the caller's order (a
            # 1-form and a vector, either way round): the other operand is
            # typed as one of the two
            for z, other in ((expr.alpha, expr.X), (expr.X, expr.alpha)):
                if z == zero:
                    return any(zero_by_linearity(z, "any", ((other, s),)) for s in ("form", "vector"))
            return False
        if isinstance(expr, MultiEval):
            parts = (expr.head,) + tuple(expr.args)
            for i, p in enumerate(parts):
                if p == zero:
                    others = tuple((q, "any") for j, q in enumerate(parts) if j != i)
                    return zero_by_linearity(p, "any", others)
        return False

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Integer as _Int

        return _Int(0)


class MultiEvalArgLinearityDefinition(Definition):
    """Multilinearity of :class:`MultiEval` ARGUMENT slots
    (definitional — the evaluation is multilinear):

        ω(…, f·X, …) → f·ω(…, X, …),
        ω(…, X + Y, …) → ω(…, X, …) + ω(…, Y, …).

    Motivation: the Nambu sharp produces ``f·Πη`` and sum-shaped
    vectors inside evaluation slots. The PAIRING argument slot is
    deliberately NOT covered (the known collect_pairings ping-pong);
    no rule collects MultiEval arguments, so this direction is
    cycle-free."""

    name = (
        "slot linearity: scalars and sums split out of MultiEval "
        "argument slots"
    )
    anchor = MultiEval

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr, evaluation: Expr, i: int):
        # Scalars in ANY factor position pull out (the
        # Nambu Jacobi residual carries ``d(Y g)·Π(…)`` slots with
        # the scalar SECOND).
        from jacopy.central.calculus.scalars import scalar_split, written_before_slot

        # THE pull-out: a zero factor stays in the slot (THE multilinear zero
        # decides there; K-SAG MERGE2); the pulled factor passes the head and the
        # earlier slots (written_before_slot; MERGE-F26-OC fix round 2, item 1)
        return scalar_split(expr, self._registry, passes=written_before_slot(evaluation, i, self._registry),
                            anywhere=True, single_core=True)

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, MultiEval):
            return False
        return any(
            isinstance(a, Sum) or self._scalar_split(a, expr, i) is not None
            for i, a in enumerate(expr.args)
        )

    def requirements(self, expr: Expr):
        """The slot :meth:`rewrite` splits: a sum splits in place (nothing
        moves); a pulled factor may move, commutes with every factor of its
        slot written before it, and passes every operand written before the
        slot, the head and the earlier argument slots (passing one is a move:
        THE order judgment; K-SAG F26-KO r4 M-1, lead decision A:
        ``ω_n(f·X, Y) = f·ω_n(X, Y)`` and, for a tensor ``t``,
        ``t(X_n, f·Y) = f·t(X_n, Y)`` are no permission). A head declared
        symmetric / alternating is passed alone (r5 M-1:
        :func:`~jacopy.central.calculus.scalars.written_before_slot`)."""
        from jacopy.central.calculus.scalars import pull_requirements, written_before_slot
        from jacopy.core.expr import Product

        if not isinstance(expr, MultiEval):
            return ()
        for i, a in enumerate(expr.args):
            if isinstance(a, Sum):
                return ()
            split = self._scalar_split(a, expr, i)
            if split is not None:
                scalar, _ = split
                return pull_requirements(a, list(scalar.children) if isinstance(scalar, Product) else [scalar],
                                         registry=self._registry,
                                         passes=written_before_slot(expr, i, self._registry), module=True)
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Product

        args = list(expr.args)
        for i, a in enumerate(args):
            if isinstance(a, Sum):
                return Sum(
                    *(
                        expr.with_args(
                            *(args[:i] + [t] + args[i + 1 :])
                        )
                        for t in a.children
                    )
                )
            split = self._scalar_split(a, expr, i)
            if split is not None:
                scalar, rest = split
                return Product(
                    scalar,
                    expr.with_args(
                        *(args[:i] + [rest] + args[i + 1 :])
                    ),
                )
        raise AssertionError("rewrite without splittable arg")


class PairingVectorScalarDefinition(Definition):
    """``⟨α, f·Y⟩ → f·⟨α, Y⟩`` — certainly-scalar factors pull out of
    the pairing's VECTOR slot (definitional C∞-bilinearity).

    Cycle analysis: ``collect_pairings`` collects only
    MULTI-term groups (``Σ sᵢ⟨α,Vᵢ⟩ → ⟨α, Σ sᵢVᵢ⟩``) under a
    strictly-smaller acceptance, so a split singleton is never
    re-collected; a collected slot is a ``Sum``, which this rule does
    not touch. The historical guard on
    ``SharpPairingLinearityDefinition`` concerned the SUM-slot split,
    which stays excluded."""

    name = "pairing slot linearity: ⟨α, f·Y⟩ = f·⟨α, Y⟩"
    anchor = Pairing

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _slot_split(self, v: Expr, expr: Expr):
        # THE scalar pull-out (scalars.scalar_split): a function declared
        # NonCommuting, or one behind an operator, never moves
        # (K-SAG F25-5 lane D: this rule had its own copy of the pull-out); the
        # pulled factor passes what is written before its slot (_passes)
        from jacopy.central.calculus.scalars import scalar_split

        return scalar_split(v, self._registry, passes=self._passes(expr, v), anywhere=True, single_core=True)

    def _passes(self, expr: Expr, slot: Expr) -> tuple:
        # the evaluated FORM is written before the vector it is evaluated on (``α(f·Y)``): a factor
        # pulled out of the vector slot passes it, and passing a head is a move (THE order
        # judgment's Commutes; K-SAG F26-KO r3 M-2, lead decision A); out of the form slot nothing
        from jacopy.central.objects.kind import kind_of

        other = expr.X if slot is expr.alpha else expr.alpha
        return () if kind_of(other, self._registry).kind in ("vector", "multivector") else (other,)

    def _split(self, expr: Expr):
        # the slot holding a scalar multiple, by ROLE (pairing_roles): the pairing
        # is C∞-linear in each slot
        roles = pairing_roles(expr, lambda x: self._slot_split(x, expr) is not None)
        if roles is None:
            return None
        slot, _ = roles
        scalar, core = self._slot_split(slot, expr)
        return slot, scalar, core

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Pairing)
            and self._split(expr) is not None
        )

    def requirements(self, expr: Expr):
        """Each pulled factor may move, and commutes with every factor of the
        slot written before it (THE order judgment; K-SAG F25-6 lane O)."""
        from jacopy.central.calculus.scalars import pull_requirements
        from jacopy.core.expr import Product

        split = self._split(expr)
        if split is None:
            return ()
        slot, scalar, _ = split
        head = self._passes(expr, slot)  # the split's own passes
        return pull_requirements(slot, list(scalar.children) if isinstance(scalar, Product) else [scalar],
                                 registry=self._registry, passes=head)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Product

        slot, scalar, core = self._split(expr)
        return Product(scalar, with_role_replaced(expr, slot, core))


class ActExpansionDefinition(Definition):
    """Slot-reachable graded Leibniz / linearity of a single ``Act``
    node — delegates to the product-rule algorithm's ``_expand_act``
    (single source of truth).

    The engine's slot protocol fires Definitions INSIDE operator
    atoms (a Nambu sharp's form slot, a bracket's sections), but the
    algorithm passes (``product_rule``, ``simplify``) only walk
    ``children`` — so shapes like ``Π(d(ι_U(f·η)))`` stalled with the
    Leibniz expansion out of reach. This rule makes the same
    expansion available as an engine rewrite. Definitional: it IS
    the product rule (ℝ-linearity + graded Leibniz), step-tagged as
    one axiom application."""

    name = "graded Leibniz / Act linearity (slot-reachable product rule)"
    anchor = Act

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _expanded(self, expr: Expr) -> Expr:
        from jacopy.algorithms.product_rule import _expand_act

        return _expand_act(expr.op, expr.arg, self._registry)

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Act) and self._expanded(expr) != expr

    def rewrite(self, expr: Expr) -> Expr:
        return self._expanded(expr)


class HeadFormProductLiftDefinition(Definition):
    """``(α · β)(Y…) → (α ∧ β)(Y…)`` — a bare :class:`Product` of
    form-degree factors in an evaluation head IS their wedge (JacoPy's
    canonical graded product of forms is :class:`Wedge`; raw products
    of forms only arise transiently from Leibniz splits like
    ``d(f·x) = d(f)·x + f·d(x)`` once the scalar prefix is gone).

    Guarded: every factor must have determinable degree ≥ 1 and the
    degrees must sum to the evaluation arity — scalar prefixes are
    left to :class:`HeadScalarDefinition` (which strips them first).
    The slot-reachable product rule produces these shapes
    ahead of the Palais evaluation."""

    name = "head lift: a product of forms in an evaluation head is their wedge"
    anchor = MultiEval

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _form_factors(self, expr: "MultiEval"):
        # THE reading of a product as an exterior product
        # (algorithms.normalize_alternating.product_wedge_split): two or more
        # forms and no scalar prefix (HeadScalarDefinition strips it first),
        # whose degrees fill the evaluation's slots
        from jacopy.algorithms.normalize_alternating import product_wedge_split
        from jacopy.central.objects.kind import kind_of

        split = product_wedge_split(expr.head, self._registry)
        if split is None or split[0] or len(split[1]) < 2:
            return None
        degrees = [kind_of(c, self._registry).concrete_degree for c in split[1]]
        if any(k is None for k in degrees) or sum(degrees) != expr.arity:
            return None
        return split[1]

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, MultiEval)
            and self._form_factors(expr) is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.wedge import Wedge as _Wedge

        factors = self._form_factors(expr)
        return MultiEval(
            _Wedge(*factors),
            *expr.args,
            slot_kind=expr.slot_kind,
        )


class OperatorSlotAdditivityDefinition(Definition):
    """ℝ-additivity of an operator atom in its declared additive
    slots: an operator exposing ``additive_slots``
    (indices into ``rewritable_slots``) splits when such a slot holds
    a ``Sum``/``Neg``/zero —

        L_{X+Y} → L_X + L_Y,   L_{−X} → −L_X,   L_0 → 0.

    Anchored at :class:`~jacopy.algebra.derivation.Derivation` (MRO
    dispatch reaches every operator subclass); fires only on ops that
    opt in via the protocol. Deliberately NOT C∞-linearity — scalar
    factors stay (``L_{fX} ≠ f·L_X``); operators that ARE tensorial
    in a slot keep their own rules (Interior, sharps). The resulting
    operator-level ``Sum``/``Neg``/zero heads are consumed by the Act
    layer (:class:`ActOverSumOpDefinition` / the product rule)."""

    name = "operator slot additivity: op_{a+b} = op_a + op_b in declared slots"
    anchor = Derivation

    def __init__(self, registry=None) -> None:
        # THE typing's registry for the positive site check (K-SAG F25G)
        self._registry = registry

    def _split_site(self, expr: Expr):
        from jacopy.core.trust import declared_attr  # noqa: WPS433

        idxs = declared_attr(expr, "additive_slots", statement="is additive in these slots")
        slots = getattr(expr, "rewritable_slots", None)
        if not idxs or slots is None:
            return None
        slots = tuple(slots)
        for i in idxs:
            s = slots[i]
            if isinstance(s, (Sum, Neg)):
                return i, slots
            if s == Integer(0):
                # op_0 = 0 drops the other slots: THE multilinear zero (K-SAG MERGE2)
                from jacopy.proof.kernel.extensionality import zero_by_linearity

                others = tuple((o, "any") for j, o in enumerate(slots) if j != i)
                if zero_by_linearity(s, "any", others, self._registry):
                    return i, slots
        return None

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return self._split_site(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        i, slots = self._split_site(expr)
        s = slots[i]

        def rebuilt(sub: Expr) -> Expr:
            new = slots[:i] + (sub,) + slots[i + 1 :]
            return expr.with_slots(*new)

        if s == Integer(0):
            return Integer(0)
        if isinstance(s, Neg):
            return Neg(rebuilt(s.arg))
        return Sum(*(rebuilt(c) for c in s.children))
