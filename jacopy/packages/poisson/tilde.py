"""
The tilde calculus.

The generic bracket-calculus instantiation applied to the COTANGENT algebroid: the
generic :class:`BracketCalculus` with the pair ``(π♯, [·,·]_π)``
yields the tilde operators

    d̃ : 𝔛^p(M) → 𝔛^{p+1}(M),   L̃_α,   ι̃_α,

with the ROLE SWAP the grading hooks encode: the tilde calculus'
SECTIONS are 1-forms and its FORMS are multivectors (functions 0,
vector fields 1, wedges additive). No new operator code — the Palais
formula, the intrinsic L and the evaluation machinery are the tangent-calculus
generic rules, re-graded.

Mechanical theorems here:

* ``⟨d̃f, α⟩ = π(α, df)`` (so ``d̃f`` "is" the Hamiltonian field of
  ``f`` in evaluation),
* the Palais unroll of ``d̃X`` on two 1-forms,
* the tilde Cartan magic on functions
  ``L̃_α f = (d̃ ι̃_α + ι̃_α d̃) f``,
* ``(d̃ d̃ f)(dg, dh) = 0`` under the DECLARED Poisson structure —
  the tilde counterpart of the conditional ``d² = 0`` of the abstract calculus
  (closes via the cited Poisson-Jacobi instances; honest without),
* the tilde anholonomy ``γ̃_c^{ab} := ⟨[e^a, e^b]_π, e_c⟩``
  (the frame coefficient-extraction pattern on the coframe).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act, degree_of
from jacopy.core.trust import same_value as _same_value
from jacopy.bibliography import cite as bib_cite
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.result import certified_chain
from jacopy.proof.expansion import Definition
from jacopy.proof.step import ProofStep
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.calculus import BracketCalculus
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.objects.frame import (
    CoframeField,
    Frame,
    FrameField,
    IndexLike,
    frame_index_str,
)
from jacopy.central.objects.tilde_interior import TildeInterior
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.central.tangent.schouten import multivector_degree
from jacopy.packages.poisson.core import PoissonStructure
from jacopy.packages.poisson.koszul_forms import KoszulBracket
from jacopy.packages.poisson.showcase import showcase_engine
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def tilde_multivector_degree(
    calculus, expr: Expr, registry
) -> Optional[int]:
    """The tilde-form (multivector) degree, OPERATOR-AWARE: on top of
    the structural :func:`multivector_degree`, tilde-operator
    applications grade as ``|d̃x| = |x|+1``, ``|L̃x| = |x|``,
    ``|ι̃x| = |x|−1``.

    ``calculus`` is the tilde calculus (:func:`tilde_calculus`) or its
    :class:`PoissonStructure`: only the ``d̃`` / ``L̃`` OF THAT calculus
    grade (THE calculus owner test,
    :func:`~jacopy.central.calculus.bracket_calculus.belongs_to` — its
    identity, never its name: K-SAG F25-I). A calculus name is refused."""
    from jacopy.central.calculus.bracket_calculus import (
        ExteriorDerivative,
        LieDerivative,
        belongs_to,
    )

    if isinstance(calculus, PoissonStructure):
        calculus = tilde_calculus(calculus)
    if not isinstance(calculus, BracketCalculus):
        raise TypeError(
            "tilde_multivector_degree expects the tilde calculus (tilde_calculus(P)) or its "
            f"PoissonStructure, not {type(calculus).__name__} (a calculus is identified by its "
            "structure, never by its name)"
        )
    if isinstance(expr, Act):
        op = expr.op
        if not ((isinstance(op, (ExteriorDerivative, LieDerivative)) and belongs_to(op, calculus))
                or isinstance(op, TildeInterior)):
            # an application of any OTHER operator (a vector field on a function, X(g)) is
            # graded by THE structural reading like any value: X(g) is a function, a tilde
            # 0-form (MERGE-F25-6: lane D's role reading writes <X, dg> as X(g))
            return multivector_degree(expr, registry)
        inner = tilde_multivector_degree(calculus, expr.arg, registry)
        if inner is None:
            return None
        if isinstance(op, ExteriorDerivative) and belongs_to(op, calculus):
            return inner + 1
        if isinstance(op, LieDerivative) and belongs_to(op, calculus):
            return inner
        if isinstance(op, TildeInterior):
            return inner - 1
        return None
    return multivector_degree(expr, registry)


def _tilde_form_degree(P: PoissonStructure, expr: Expr, registry) -> Degree:
    """The tilde calculus' form degree (its multivector degree)."""
    m = tilde_multivector_degree(P, expr, registry)
    if m is None:
        # Distinguish "unknown/symbolic" (caller-asserted, raise →
        # the arity policy allows it) from "determinably an
        # ORDINARY form of degree ≥ 1" — that is a tilde-SECTION,
        # not a tilde-form: d̃α / L̃-evaluation on it is
        # ill-typed. Return the −1 sentinel, which matches no
        # arity, so the rules stay honestly inert (type-hole
        # guard).
        try:
            k = degree_of(expr, registry).as_int()
        except ValueError:
            k = None
        if k is not None and k >= 1:  # a symbolic degree is no concrete one
            return Degree.const(-1)
        raise ValueError(
            f"multivector degree of {expr!r} undetermined"
        )
    return Degree.const(m)


def _tilde_section_test(P: PoissonStructure, expr: Expr, reg) -> bool:
    """Is ``expr`` a section of the tilde calculus (a 1-FORM)?"""
    # tilde-sections are 1-FORMS. Anything with a determinable
    # TILDE-form degree (d̃s, L̃-/ι̃-compounds, vector fields) is
    # a tilde-FORM, not a section — the ordinary ``degree_of``
    # reads a tilde-operator Act as +1 wedge degree and would
    # misclassify ``d̃s`` as an ordinary 1-form, turning
    # ``L̃_β(d̃s)`` into the ill-typed ``[β, d̃s]_π``.
    # ``reg`` is the question's registry (BracketCalculus.is_section passes
    # it, the proof context's when the caller gave none): THE typing types a
    # pairing value only with its arguments declared (K-SAG F25), so a
    # registry-free reading would miss d̃⟨X, df⟩
    if tilde_multivector_degree(P, expr, reg) is not None:
        return False
    try:
        return degree_of(expr, reg) == Degree.const(1)
    except ValueError:
        return False


def _tilde_koszul(P: PoissonStructure, a: Expr, b: Expr) -> Expr:
    """The Koszul bracket ``[a, b]_π`` of the tilde calculus."""
    return KoszulBracket(P.pi, a, b)


def tilde_calculus(P: PoissonStructure) -> BracketCalculus:
    """The tilde calculus of the Poisson structure: the bracket
    calculus of the cotangent algebroid ``(T*M, π♯, [·,·]_π)`` with
    the swapped grading. Its maps are P's (``P.sharp_vf`` and library
    hooks of P): the calculus is identified by P's bivector (K-SAG F25-I)."""
    if not isinstance(P, PoissonStructure):
        raise TypeError("tilde_calculus expects a PoissonStructure")
    from jacopy.central.calculus.bracket_calculus import RIGHT_LEIBNIZ_CLAIM, SKEW_CLAIM, CalculusHook
    from jacopy.core.trust import _by_construction

    koszul = CalculusHook(_tilde_koszul, P)
    anchor = P.sharp_vf
    calc = BracketCalculus(
        f"tilde-{P.pi._repr_inner()}",
        anchor=anchor,
        bracket=koszul,
        d_name="d̃",
        lie_name="L̃",
        form_degree=CalculusHook(_tilde_form_degree, P),
        section_test=CalculusHook(_tilde_section_test, P),
        # The Koszul bracket of ANY bivector is skew and satisfies right
        # Leibniz with anchor π♯ by construction.
        skew=True,
        # (each fact bound to every map it rests on: skewness to the bracket,
        # right Leibniz to the anchor and the bracket; K-SAG F25G2 S-3)
        skew_source=_by_construction("the Koszul bracket of a bivector is skew by construction", koszul,
                                     claim=SKEW_CLAIM),
        right_leibniz=True,
        right_leibniz_source=_by_construction(
            "the Koszul bracket of a bivector is right-Leibniz with anchor the sharp map by construction",
            anchor, koszul, claim=RIGHT_LEIBNIZ_CLAIM),
        # WHOSE calculus: P's bivector enters the identity of d̃ / L̃ and P owns
        # the intrinsic rules (K-SAG F25-I)
        structure=P,
        # the calculus of the cotangent algebroid T*M: its sections are 1-forms,
        # its p-forms p-vectors (THE kind table types its values, K-SAG F25-T4)
        cotangent_of=P.pi.bundle if P.pi.bundle is not None else _tm(),
    )
    return calc


def _tm():
    from jacopy.central.objects.bundle import TM

    return TM


def d_tilde(P: PoissonStructure, V: Expr) -> Act:
    """``d̃V`` — the Lichnerowicz-style tilde differential node."""
    return Act(tilde_calculus(P).d, V)


def lie_tilde(P: PoissonStructure, alpha: Expr):
    """``L̃_α`` — the tilde Lie derivative operator."""
    return tilde_calculus(P).lie(alpha)


class TildeInteriorActDefinition(Definition):
    """``ι̃_α`` on the degenerate tilde degrees: scalars die,
    tilde-1-forms (vector fields) evaluate —
    ``ι̃_α f → 0``, ``ι̃_α X → ⟨X, α⟩``.

    The degree-1 part is the cited place (``ι̃_ω V = ι_V ω``); the
    degree-0 part ``ι̃_α f → 0`` is a library convention (no source
    states it)."""

    anchor = Act
    source = bib_cite("CatalOzerDoganYetismisoglu2024", "Eq. (6.7)")

    def __init__(
        self,
        P: PoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._P = P
        self._calc = tilde_calculus(P)  # THE calculus whose d̃ / L̃ grade (identity, K-SAG F25-I)
        self._registry = registry
        self.name = (
            "tilde interior: ι̃_α f = 0, ι̃_α X = ⟨X, α⟩ "
            "(tilde-degree 0 / 1)"
        )

    def _tilde_degree(self, expr: Expr) -> Optional[int]:
        return tilde_multivector_degree(self._calc, expr, self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not (
            isinstance(expr, Act)
            and isinstance(expr.op, TildeInterior)
        ):
            return False
        p = self._tilde_degree(expr.arg)
        if p == 0:
            # ι_X f = 0 drops f: only for f TYPED a function by THE slot typing
            # of the zero judgment (not 0^(−1), not 0·⟨α,β⟩; K-SAG MERGE2)
            from jacopy.proof.kernel.extensionality import typed_value

            return typed_value(expr.arg, "function", self._registry)
        return p == 1

    def rewrite(self, expr: Expr) -> Expr:
        if self._tilde_degree(expr.arg) == 0:
            return Integer(0)
        # THE canonical reading, form first (KO S-2): ``ι̃_α (f·X) = ⟨α, f·X⟩`` — the vector-first
        # spelling was kept by the registry-free construction and read ``f·X`` as the head
        return Pairing(expr.op.form, expr.arg)


class TildeInteriorEvalDefinition(Definition):
    """Slot insertion under tilde evaluation:
    ``(ι̃_α V)(β…) → V(α, β…)`` (the tilde arguments are 1-forms)."""

    anchor = (Pairing, MultiEval)

    def __init__(
        self,
        P: PoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._P = P
        self._registry = registry
        self.name = (
            "tilde interior evaluation: (ι̃_α V)(β…) = V(α, β…)"
        )

    def _is_tilde_interior_act(self, head: Expr) -> bool:
        from jacopy.central.objects.kind import kind_of

        # ι̃_α contracts a MULTIVECTOR (or a vector): a head KNOWN by THE
        # typing to be anything else (a form, a function) would build an
        # evaluation the slots refuse — MultiEvalSlotError out of prove (T2b
        # L1-6); an opaque value of the tilde calculus (d̃X) is not decided here
        return (
            isinstance(head, Act)
            and isinstance(head.op, TildeInterior)
            and kind_of(head.arg, self._registry).kind in ("multivector", "vector", "unknown")
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.packages.poisson.core import pairing_roles

        if isinstance(expr, Pairing):
            # the tilde-interior head read by ROLE, either slot (pairing_roles)
            return pairing_roles(expr, self._is_tilde_interior_act) is not None
        if isinstance(expr, MultiEval):
            return self._is_tilde_interior_act(expr.head)
        return False

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.core import pairing_roles

        if isinstance(expr, Pairing):
            head, beta, _ = pairing_roles(expr, self._is_tilde_interior_act)
            return MultiEval(
                head.arg,
                head.op.form,
                beta,
                alternating=True,
                slot_kind="covector",
            )
        head = expr.head
        return MultiEval(
            head.arg,
            head.op.form,
            *expr.args,
            alternating=True,
            slot_kind="covector",
        )


class LieDCommutationDefinition(Definition):
    """``L_X(df) → d(X(f))`` — the TM Lie derivative commutes with
    ``d`` on functions. A DERIVED rule (theorem-classified: the
    tangent-calculus theorem ``prove_L_commutes_with_d_on_functions`` is its
    builder); the tangent engine deliberately omits it, the tilde
    layer opts in (Koszul expansions park ``L_{π♯dg}(dh)`` inside
    evaluation slots where only this conversion unblocks them)."""

    anchor = Act

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry
        self.name = (
            "L-d commutation (derived): L_X(df) = d(X(f))"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.calculus.bracket_calculus import (
            ExteriorDerivative,
            LieDerivative,
            belongs_to,
        )
        from jacopy.central.tangent.exterior import CARTAN_TM

        if not (
            isinstance(expr, Act)
            and isinstance(expr.op, LieDerivative)
            and belongs_to(expr.op, CARTAN_TM)
        ):
            return False
        arg = expr.arg
        return (
            isinstance(arg, Act)
            and isinstance(arg.op, ExteriorDerivative)
            and belongs_to(arg.op, CARTAN_TM)
            and is_scalar_function(arg.arg, self._registry)
        )

    def rewrite(self, expr: Expr) -> Expr:
        X = expr.op.vector
        f = expr.arg.arg
        return d(Act(X, f))

    def theorem_proof_builder(self):
        registry = self._registry

        def _builder(matched: Expr) -> ProofChain:
            from jacopy.central.tangent.cartan import (
                prove_L_commutes_with_d_on_functions,
            )

            from jacopy.central.objects.bundle import TM
            from jacopy.proof.kernel.extensionality import fresh_generic_section

            X = matched.op.vector
            f = matched.arg.arg
            # the 1-form identity L_X(df) = d(X f) is proved on a GENERIC
            # direction Y (⟨·, Y⟩, extensionality): a fresh, certified probe
            # vector field, never a fixed name (K-SAG F25-5 lane R: the call
            # lacked Y and raised TypeError in foundational mode)
            Y = fresh_generic_section(bundle=TM, avoid=(matched,), hint="Y", registry=registry).atom
            return prove_L_commutes_with_d_on_functions(
                X, f, Y, registry=registry
            ).require()

        return _builder


def tilde_engine(
    P: PoissonStructure,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_poisson: bool = True,
):
    """The tilde engine: the showcase layer plus the tilde
    calculus' intrinsic d/L rules and the tilde interior."""
    from jacopy.central.calculus import (
        IntrinsicDDefinition,
        IntrinsicLDefinition,
    )

    from jacopy.proof.expansion import ExpansionEngine

    base = showcase_engine(
        P, registry=registry, declare_poisson=declare_poisson
    )
    calc = tilde_calculus(P)
    # the tilde calculus' rules register BEFORE the showcase (TM) rules: on a
    # pairing both read by role (⟨L̃_α Y, dh⟩: the tilde L on one slot, the TM d
    # on the other) both readings are sound, and the tilde world's normal form
    # is the tilde reading (a known confluence point, F25-5 lane D ledger)
    engine = ExpansionEngine(
        [
            IntrinsicDDefinition(calc, registry),
            IntrinsicLDefinition(calc, registry),
            TildeInteriorActDefinition(P, registry),
            TildeInteriorEvalDefinition(P, registry),
            *base.definitions,
        ],
        mode=base.mode,
        registry=registry,
    )
    engine.assembly_report = list(base.assembly_report)
    engine.register(LieDCommutationDefinition(registry))
    return engine


# --------------------------------------------------------------------- #
# Tilde anholonomy                                                       #
# --------------------------------------------------------------------- #


class TildeAnholonomyCoefficient(Atom):
    """``γ̃_c^{ab}`` — a tilde anholonomy coefficient: the Koszul
    bracket of two coframe fields decomposed against the frame
    (a genuine function, degree 0). Two equal upper labels are the value
    ``0``: the class call gives it, as the factory
    :func:`tilde_anholonomy_coefficient` and a substitution do, so no atom
    ``γ̃_1^{22}`` exists; any other pair of labels is the atom the caller
    names."""

    __slots__ = ("_pi", "_frame_name", "_first", "_second", "_lower", "_bundle", "_index_base")

    #: The owner structure's bivector: identity, never walked nor
    #: substituted (field contract, K1-16).
    reference_fields = ("_pi",)

    def __new__(cls, pi=None, frame_name=None, first=None, second=None, lower=None, *, bundle=None,
                index_base=None):
        # THE value of two equal upper labels (:func:`_canonical_tilde`), for the open class too. The restoration
        # of a saved node builds the instance with no argument (``_restored`` then asks the same question)
        if first is not None and second is not None and frame_index_str(first) == frame_index_str(second):
            return Integer(0)
        return super().__new__(cls)

    def __init__(
        self, pi, frame_name: str, first: str, second: str, lower: str, *, bundle=None, index_base=None
    ) -> None:
        from jacopy.central.objects.bundle import TM, Bundle
        from jacopy.central.objects.frame import _index_base, check_frame_indices

        if bundle is not None and not isinstance(bundle, Bundle):
            raise TypeError("bundle must be a Bundle instance")
        self._pi = pi
        self._frame_name = frame_name
        self._first = frame_index_str(first)
        self._second = frame_index_str(second)
        self._lower = frame_index_str(lower)
        # the FRAME is (name, bundle, index base) — T2b L1-5: a same-named
        # frame of another bundle has other coefficients (default TM, as Frame)
        self._bundle = bundle if bundle is not None else TM
        self._index_base = _index_base(index_base)
        check_frame_indices(frame_name, self._bundle, self._index_base, self.index_names,
                            "tilde anholonomy coefficient")

    @property
    def frame_name(self) -> str:
        return self._frame_name

    @property
    def bundle(self):
        return self._bundle

    @property
    def frame_identity(self):
        """``(frame name, bundle, index base)`` — read by :meth:`Frame.owns`."""
        from jacopy.central.objects.frame import stored_index_base

        return (self._frame_name, self._bundle, stored_index_base(self))

    @property
    def degree(self) -> Degree:
        return Degree.const(0)

    @property
    def upper(self) -> Tuple[str, str]:
        return (self._first, self._second)

    @property
    def lower(self) -> str:
        return self._lower

    def _restored(self) -> None:
        from jacopy.central.objects.frame import restored_on_frame
        from jacopy.errors import JacoPyValueError

        restored_on_frame(self)
        if self._first == self._second:
            raise JacoPyValueError(
                f"a tilde anholonomy coefficient with two equal upper labels ({self._first!r}) is the value 0: "
                "no atom is restored with them"
            )

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._first, self._second, self._lower)

    def _key(self) -> Any:
        from jacopy.central.objects.frame import stored_index_base

        return (
            self._pi,
            self._frame_name,
            self._first,
            self._second,
            self._lower,
            self._bundle,
            stored_index_base(self),
        )

    def _repr_inner(self) -> str:
        return f"γ̃_{self._lower}^{self._first}{self._second}"

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration (:mod:`jacopy.core.symmetry`): ``γ̃_c^{ab}`` is alternating in its two
        upper labels (the Koszul antisymmetry). The items are the two labels as index atoms, so the canonical
        slot order is THE order judgment's, read where the atom stands (no view for an atom of the key
        encoder's own, with a nameless marker for a label)."""
        from jacopy.central.objects.frame import FrameIndex, stored_index_base
        from jacopy.core.binding import marker_level
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        if marker_level(self._first) is not None or marker_level(self._second) is not None:
            return None
        return SymmetryView(
            SlotSymmetry("alternating", 2), (FrameIndex(self._first), FrameIndex(self._second)),
            lambda items: TildeAnholonomyCoefficient(self._pi, self._frame_name, items[0].name, items[1].name,
                                                     self._lower, bundle=self._bundle,
                                                     index_base=stored_index_base(self)))

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        """``self[dummy := target]`` for an index dummy: the object :func:`_canonical_tilde` builds from the new
        labels, as the factory does. Two equal upper labels are the value 0. A POSITION put for a name is an
        instance, with the constructor's sign and order. A name (or the key encoder's marker) put for a name
        renames a variable, which stands where it stood: the labels keep their slots, and the slot-order pass
        orders them where the atom stands."""
        from jacopy.central.objects.frame import stored_index_base, substituted_index_names
        from jacopy.core.index import is_position_text

        if self == dummy:
            return target
        renamed = substituted_index_names(self.index_names, dummy, target)
        if renamed is None:
            return self
        first, second, lower = renamed
        return _canonical_tilde(self._pi, self._frame_name, first, second, lower, self._bundle,
                                stored_index_base(self), as_written=not is_position_text(target.name))


def _canonical_tilde(pi, frame_name: str, a: str, b: str, c: str, bundle, index_base, *,
                     as_written: bool = False) -> Expr:
    """THE canonical form of ``γ̃_c^{ab}`` from its labels, the one place the factory, the open class and a
    substitution read it: ``0`` for two equal upper labels; ``−γ̃_c^{ba}`` when the two labels stand out of the
    order the STRUCTURE gives them where the coefficient is built (:func:`jacopy.core.binding.out_of_order`: two
    positions, a label a binder of the site binds — never the text of a name no binder binds); else the atom
    ``γ̃_c^{ab}``. ``as_written``: a variable is being renamed, and stands where it stood (only the value 0 is
    read)."""
    from jacopy.central.objects.frame import FrameIndex
    from jacopy.core.binding import out_of_order

    if a == b:
        return Integer(0)
    if not as_written and out_of_order(FrameIndex(a), FrameIndex(b)):
        return Neg(TildeAnholonomyCoefficient(pi, frame_name, b, a, c, bundle=bundle, index_base=index_base))
    return TildeAnholonomyCoefficient(pi, frame_name, a, b, c, bundle=bundle, index_base=index_base)


def tilde_anholonomy_coefficient(
    P: PoissonStructure,
    fr: Frame,
    first: IndexLike,
    second: IndexLike,
    lower: IndexLike,
) -> Expr:
    """``γ̃_c^{ab}`` in canonical form (``a == b`` gives 0; two labels the
    structure puts the other way round — two positions, a label a sum of the
    site binds, read by its binding position — normalize to ``−γ̃_c^{ba}``:
    the Koszul antisymmetry as a canonical form, theorem-backed by
    :func:`~jacopy.packages.poisson.koszul_forms.prove_koszul_antisymmetry`).
    A pair that holds a name no sum binds is the atom as named: the text of
    a name decides nothing, and the simplifier's slot-order pass gives the
    normal form where the atom stands."""
    return _canonical_tilde(P.pi, fr.name, frame_index_str(first), frame_index_str(second), frame_index_str(lower),
                            fr.bundle, fr.index_base)


class TildeAnholonomyDefinition(Definition):
    """``⟨[e^a, e^b]_π, e_c⟩ → γ̃_c^{ab}`` — the coefficient
    extraction (the frame pattern on the coframe)."""

    anchor = Pairing

    def __init__(self, P: PoissonStructure, fr: Frame) -> None:
        self._P = P
        self._frame = fr
        self.name = (
            f"tilde anholonomy ({P.pi._repr_inner()}, {fr.name}): "
            "⟨[e^a, e^b]_π, e_c⟩ = γ̃_c^{ab}"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _kb(self, x) -> bool:
        return isinstance(x, KoszulBracket) and _same_value(x.pi, self._P.pi)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.packages.poisson.core import pairing_roles

        roles = pairing_roles(expr, self._kb)  # the bracket read by ROLE, either slot
        if roles is None:
            return False
        kb, X, _ = roles
        if not (
            isinstance(kb.alpha, CoframeField)
            and isinstance(kb.beta, CoframeField)
            and isinstance(X, FrameField)
        ):
            return False
        # THE frame identity test (name AND bundle; T2b L1-5): a same-named
        # frame of another bundle is another frame
        coframe = self._frame.dual()
        return coframe.owns(kb.alpha) and coframe.owns(kb.beta) and self._frame.owns(X)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.core import pairing_roles

        kb, X, _ = pairing_roles(expr, self._kb)
        return tilde_anholonomy_coefficient(
            self._P,
            self._frame,
            kb.alpha.index,
            kb.beta.index,
            X.index,
        )


# --------------------------------------------------------------------- #
# Theorems                                                               #
# --------------------------------------------------------------------- #


@prover()
def prove_d_tilde_on_functions(
    P: PoissonStructure,
    f: Expr,
    alpha: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨d̃f, α⟩ = π(α, df)`` — the tilde 0-form case: the tilde
    differential of a function is the Hamiltonian direction."""
    rhs = MultiEval(
        P.pi, alpha, d(f), alternating=True, slot_kind="covector"
    )
    return _kernel_prove(Pairing(d_tilde(P, f), alpha), rhs, method=ExpandAndSimplify(), registry=registry, engine=tilde_engine(P, registry=registry))


@prover()
def prove_d_tilde_palais_on_vectors(
    P: PoissonStructure,
    X: Expr,
    alpha: Expr,
    beta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``(d̃X)(α, β) = (π♯α)⟨X,β⟩ − (π♯β)⟨X,α⟩ − ⟨X, [α,β]_π⟩`` —
    the Palais unroll in the tilde grading."""
    lhs = MultiEval(
        d_tilde(P, X), alpha, beta, alternating=True, slot_kind="covector"
    )
    rhs = Sum(
        Act(P.sharp_vf(alpha), Pairing(X, beta)),
        Neg(Act(P.sharp_vf(beta), Pairing(X, alpha))),
        Neg(Pairing(X, KoszulBracket(P.pi, alpha, beta))),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=tilde_engine(P, registry=registry))


@prover()
def prove_tilde_magic_on_functions(
    P: PoissonStructure,
    alpha: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``L̃_α f = (d̃ ι̃_α + ι̃_α d̃) f`` — the tilde Cartan magic on
    functions, purely definitional."""
    iota = TildeInterior(alpha)
    calc = tilde_calculus(P)
    rhs = Sum(
        Act(calc.d, Act(iota, f)),
        Act(iota, d_tilde(P, f)),
    )
    return _kernel_prove(Act(lie_tilde(P, alpha), f), rhs, method=ExpandAndSimplify(), registry=registry, engine=tilde_engine(P, registry=registry))


@prover(unverified=(
    "cites the Poisson-Jacobi instance records of prove_poisson_jacobi (a two-leg narrative whose 'combine the two legs' step is hand-built)"))
def prove_d_tilde_squared_on_exacts(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``(d̃ d̃ f)(dg, dh) = 0`` — the tilde counterpart of the
    conditional ``d² = 0`` of the abstract calculus: closes under the DECLARED
    Poisson structure via the cited Poisson-Jacobi instances; fails
    honestly without."""
    from jacopy.proof.result import negated_chain
    from jacopy.proof.theorems import TheoremBook, cite
    from jacopy.proof.theorems import Theorem
    from jacopy.packages.poisson.showcase import prove_poisson_jacobi

    lhs = MultiEval(
        d_tilde(P, d_tilde(P, f)),
        d(g),
        d(h),
        alternating=True,
        slot_kind="covector",
    )
    cited = prove_poisson_jacobi(P, f, g, h, registry=registry)
    if cited.status not in ("CLOSED", "UNVERIFIED") or cited.theorem is None:
        # the cited instance does not reach its goal: the verdict on THIS goal
        from jacopy.proof.legs import leg_failed
        from jacopy.proof.result import Goal

        return leg_failed(Goal(lhs, Integer(0)), "cited Poisson-Jacobi instance", cited)
    thm = cited.theorem
    book = TheoremBook()
    book.add(thm)
    neg_lhs, neg_chain = negated_chain(thm.lhs, thm.proof, registry)
    neg = Theorem(
        name=thm.name + "_neg",
        statement=f"−({thm.statement})",
        lhs=neg_lhs,
        rhs=Integer(0),
        proof=neg_chain,
        generality="instance",
        from_axioms=thm.from_axioms,
    ).with_structural_requires(registry)
    book.add(neg)
    engine = tilde_engine(P, registry=registry)
    cite(engine, book, thm.name, neg.name, allow_legacy=True)
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine)


@prover()
def prove_tilde_magic_on_vectors(
    P: PoissonStructure,
    alpha: Expr,
    X: Expr,
    beta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L̃_α X, β⟩ = ⟨(d̃ ι̃_α + ι̃_α d̃) X, β⟩`` — the tilde
    Cartan magic on a VECTOR FIELD (a tilde-1-form), general 1-forms;
    purely definitional, no Jacobi needed."""
    iota = TildeInterior(alpha)
    calc = tilde_calculus(P)
    rhs = Sum(
        Pairing(Act(calc.d, Act(iota, X)), beta),
        Pairing(Act(iota, Act(calc.d, X)), beta),
    )
    return _kernel_prove(Pairing(Act(lie_tilde(P, alpha), X), beta), rhs, method=ExpandAndSimplify(), registry=registry, engine=tilde_engine(P, registry=registry))


@prover()
def prove_lie_tilde_iota_commutator_on_vectors(
    P: PoissonStructure,
    alpha: Expr,
    beta: Expr,
    X: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``L̃_α(ι̃_β X) − ι̃_β(L̃_α X) = ι̃_{[α,β]_π} X`` — the tilde
    ``[L, ι]`` commutator on a vector field, general 1-forms;
    definitional (no Jacobi)."""
    lhs = Sum(
        Act(lie_tilde(P, alpha), Act(TildeInterior(beta), X)),
        Neg(Act(TildeInterior(beta), Act(lie_tilde(P, alpha), X))),
    )
    rhs = Act(TildeInterior(KoszulBracket(P.pi, alpha, beta)), X)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=tilde_engine(P, registry=registry))


def _normalized_by(engine, seed: Expr, registry) -> Expr:
    """Engine normal form: an adapter over
    :func:`jacopy.proof.normalize.normalize` with THIS helper's historical
    defaults (10 rounds, 1024 steps per expansion pass). A result that is
    not a fixpoint (step or round budget) raises
    :class:`~jacopy.proof.normalize.NormalizationBudgetExceeded` (a
    ``ProofFailure`` and a ``RuntimeError``); a caller that wants the
    partial result calls :func:`~jacopy.proof.normalize.normalize`."""
    return _normal_form(engine, seed, registry).expr


#: Public name of :func:`_normalized_by` — engine normal form with this helper's defaults (10 rounds, 1024 steps; a budget overrun raises)
#: (used across packages and by the
#: example notebooks). Same function object; the private name stays.
normalized_by = _normalized_by


def _normal_form(engine, seed: Expr, registry, *, record: bool = False):
    """The :class:`~jacopy.proof.normalize.NormalForm` behind
    :func:`_normalized_by` (same defaults); ``record=True`` keeps the
    minted chain. A budget overrun raises
    :class:`~jacopy.proof.normalize.NormalizationBudgetExceeded`."""
    from jacopy.proof.normalize import normalize

    return normalize(engine, seed, registry, rounds=10, max_steps=1024, record=record).require("normalized_by")


def _cite_jacobi_instances(engine, P, triples, registry) -> None:
    """Register ``±`` Poisson-Jacobi instance theorems for each
    ``(a, b, c)`` scalar triple, plus — for triples tagged with
    ``d_lift=True`` — the d-LIFTED instances ``±d(Jacobiator) = 0``
    (the differential of a proven-zero scalar is zero; the lift is
    recorded as an explicit synthetic step over the cited chain)."""
    from jacopy.proof.result import negated_chain
    from jacopy.proof.theorems import Theorem, TheoremBook, cite
    from jacopy.packages.poisson.showcase import (
        _cyclic_jacobi_sum,
        prove_poisson_jacobi,
    )

    book = TheoremBook()
    names = []
    for (a, b, c), d_lift in triples:
        cited = prove_poisson_jacobi(P, a, b, c, registry=registry)
        if cited.status not in ("CLOSED", "UNVERIFIED") or cited.theorem is None:
            continue  # an instance that does not reach its goal is not cited (the citing rule stays inert)
        thm = cited.theorem
        if thm.name not in book:
            book.add(thm)
            names.append(thm.name)
        neg_name = thm.name + "_neg"
        if neg_name not in book:
            neg_lhs, neg_chain = negated_chain(thm.lhs, thm.proof, registry)
            book.add(
                Theorem(
                    name=neg_name,
                    statement=f"−({thm.statement})",
                    lhs=neg_lhs,
                    rhs=Integer(0),
                    proof=neg_chain,
                    generality="instance",
                    from_axioms=thm.from_axioms,
                ).with_structural_requires(registry)
            )
            names.append(neg_name)
        if not d_lift:
            continue
        jac = _cyclic_jacobi_sum(P, a, b, c)
        lifter = CARTAN_TM.d if d_lift is True else d_lift
        lift = ProofStep(
            Act(lifter, jac),
            Integer(0),
            rule="differential of a proven-zero scalar" if d_lift is True else "a vector field on a proven-zero scalar",
            justification="Jacobiator = 0 (cited), hence d(Jac) = 0" if d_lift is True
            else "Jacobiator = 0 (cited), hence X(Jac) = 0",
        )
        for s in thm.proof:
            lift.add_child(s)
        lift_chain = ProofChain([lift])
        for sign, tag in (((lambda x: x), "pos"), (Neg, "neg")):
            name = f"{thm.name}_d_lift_{tag}"
            if name in book:
                continue
            book.add(
                Theorem(
                    name=name,
                    statement=f"{'-' if tag == 'neg' else ''}"
                    "d(Jacobiator) = 0",
                    lhs=_normalized_by(
                        engine, sign(Act(lifter, jac)), registry
                    ),
                    rhs=Integer(0),
                    proof=lift_chain,
                    generality="instance",
                    from_axioms=thm.from_axioms,
                ).with_structural_requires(registry)
            )
            names.append(name)
    cite(engine, book, *names, allow_legacy=True)


@prover(unverified=(
    "cites the Poisson-Jacobi instance records of prove_poisson_jacobi (a two-leg narrative whose 'combine the two legs' step is hand-built)"))
def prove_lie_tilde_commutator_on_exacts(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    X: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨(L̃_{df} L̃_{dg} − L̃_{dg} L̃_{df} − L̃_{[df,dg]_π}) X, dh⟩
    = 0`` — the first algebroid-calculus identity in the tilde
    world, on exact generators. Requires the DECLARED Poisson
    structure: the residual splits into the scalar Jacobiator on
    ``(f, g, ⟨X, dh⟩)`` and the d-LIFTED Jacobiator on ``(f, g, h)``,
    both entering by citation. The general-form version needs the
    general SN evaluation."""
    engine = tilde_engine(P, registry=registry)
    _cite_jacobi_instances(
        engine,
        P,
        (
            ((f, g, Act(X, h)), False),  # <X, dh> = X(h): the normal form the engine reaches
            ((f, g, h), X),  # <X, d Jac> = X(Jac): the lift the engine reaches
        ),
        registry,
    )
    alpha, beta, gamma = d(f), d(g), d(h)
    lhs = Sum(
        Pairing(
            Act(lie_tilde(P, alpha), Act(lie_tilde(P, beta), X)), gamma
        ),
        Neg(
            Pairing(
                Act(lie_tilde(P, beta), Act(lie_tilde(P, alpha), X)),
                gamma,
            )
        ),
        Neg(
            Pairing(
                Act(lie_tilde(P, KoszulBracket(P.pi, alpha, beta)), X),
                gamma,
            )
        ),
    )
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine)


@prover(unverified=(
    "cites the Poisson-Jacobi instance records of prove_poisson_jacobi (a two-leg narrative whose 'combine the two legs' step is hand-built)"))
def prove_lie_tilde_d_iota_commutation_on_exacts(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    X: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L̃_{df} d̃ι̃_{dg} X − d̃ι̃_{[df,dg]_π} X
    − d̃ι̃_{dg} L̃_{df} X, dh⟩ = 0`` — the second algebroid-calculus identity in the
    tilde world, exact generators; the residual is the scalar
    Jacobiator on ``(f, h, ⟨X, dg⟩)`` (cited)."""
    engine = tilde_engine(P, registry=registry)
    _cite_jacobi_instances(
        engine, P, (((f, h, Act(X, g)), False),), registry  # <X, dg> = X(g)
    )
    calc = tilde_calculus(P)
    alpha, beta, gamma = d(f), d(g), d(h)
    lhs = Sum(
        Pairing(
            Act(
                lie_tilde(P, alpha),
                Act(calc.d, Act(TildeInterior(beta), X)),
            ),
            gamma,
        ),
        Neg(
            Pairing(
                Act(
                    calc.d,
                    Act(
                        TildeInterior(KoszulBracket(P.pi, alpha, beta)),
                        X,
                    ),
                ),
                gamma,
            )
        ),
        Neg(
            Pairing(
                Act(
                    calc.d,
                    Act(
                        TildeInterior(beta),
                        Act(lie_tilde(P, alpha), X),
                    ),
                ),
                gamma,
            )
        ),
    )
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine)


@prover(unverified=(
    "cites the Poisson-Jacobi instance records of prove_poisson_jacobi (a two-leg narrative whose 'combine the two legs' step is hand-built)"))
def prove_lie_tilde_d_iota_exact_on_exacts(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    X: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L̃_{dg} d̃ι̃_{df} X − d̃ι̃_{dg} d̃ι̃_{df} X, dh⟩ = 0`` —
    the third algebroid-calculus identity (tilde magic on the exact tilde-form
    ``d̃ι̃_{df} X``), exact generators; the residual is the scalar
    Jacobiator on ``(g, h, ⟨X, df⟩)`` (cited)."""
    engine = tilde_engine(P, registry=registry)
    _cite_jacobi_instances(
        engine, P, (((g, h, Act(X, f)), False),), registry  # <X, df> = X(f)
    )
    calc = tilde_calculus(P)
    alpha, beta, gamma = d(f), d(g), d(h)
    inner = Act(calc.d, Act(TildeInterior(alpha), X))
    lhs = Sum(
        Pairing(Act(lie_tilde(P, beta), inner), gamma),
        Neg(
            Pairing(
                Act(calc.d, Act(TildeInterior(beta), inner)), gamma
            )
        ),
    )
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine)


def _cite_sn_general_instances(engine, P, triples, registry) -> None:
    """Register ``±`` (and half-scale) evaluated instances of the
    DECLARED ``[π,π]_SN = 0`` on GENERAL 1-form triples, via the
    general evaluation view. Two legs per instance: the bare
    expansion (declaration withheld, the anchor-defect view fires)
    and the declared kill — combined explicitly."""
    from jacopy.core.expr import Rational, Product
    from jacopy.core.multi_eval import MultiEval
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.proof.theorems import Theorem, TheoremBook, cite
    from jacopy.packages.poisson.showcase import showcase_engine

    book = TheoremBook()
    names = []
    seen = set()
    bare = showcase_engine(P, registry=registry, declare_poisson=False)
    declared = showcase_engine(P, registry=registry)
    for i, (a, b, c) in enumerate(triples):
        node = MultiEval(
            sn_bracket(P.pi, P.pi),
            a,
            b,
            c,
            alternating=True,
            slot_kind="covector",
        )
        N = _normalized_by(bare, node, registry)
        if N == Integer(0):
            continue
        leg1 = certified_chain(ExpandAndSimplify(), 
            node, N, registry=registry, engine=bare
        )
        step1 = ProofStep(
            node,
            N,
            rule="general SN evaluation (anchor-defect view)",
            justification="declaration withheld",
        )
        for s in leg1:
            step1.add_child(s)
        leg2 = certified_chain(ExpandAndSimplify(), 
            node, Integer(0), registry=registry, engine=declared
        )
        step2 = ProofStep(
            node,
            Integer(0),
            rule="declared Poisson structure",
            justification="[π,π]_SN = 0, so its evaluation vanishes",
        )
        for s in leg2:
            step2.add_child(s)
        step3 = ProofStep(
            N,
            Integer(0),
            rule="combine the two legs",
            justification="the expanded view equals [π,π](·,·,·) = 0",
        )
        chain = ProofChain([step1, step2, step3])
        for j, seed in enumerate((N, Product(Rational(1, 2), N))):
            for sign, tag in (((lambda x: x), "pos"), (Neg, "neg")):
                lhs = _normalized_by(engine, sign(seed), registry)
                if lhs == Integer(0) or lhs in seen:
                    continue
                seen.add(lhs)
                name = f"sn_general_inst_{i}_{j}_{tag}"
                book.add(
                    Theorem(
                        name=name,
                        statement=(
                            "[π,π](α,β,γ) evaluated instance = 0"
                        ),
                        lhs=lhs,
                        rhs=Integer(0),
                        proof=chain,
                        generality="instance",
                        from_axioms=(
                            f"Poisson ({P.pi._repr_inner()}): "
                            "[π, π]_SN = 0",
                        ),
                    ).with_structural_requires(registry)
                )
                names.append(name)
    if names:
        cite(engine, book, *names, allow_legacy=True)


@prover(unverified=(
    "cites the general SN-evaluation instance records (a two-leg narrative: hand-built 'general SN evaluation' and 'combine the two legs' steps)"))
def prove_lie_tilde_d_iota_commutation_general(
    P: PoissonStructure,
    alpha: Expr,
    beta: Expr,
    X: Expr,
    gamma: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L̃_α d̃ι̃_β X − d̃ι̃_{[α,β]_π} X − d̃ι̃_β L̃_α X, γ⟩ = 0``
    on GENERAL 1-forms — the Jacobi obstruction enters
    through the cited general SN instance on ``(α, γ, d⟨X,β⟩)``."""
    engine = tilde_engine(P, registry=registry)
    _cite_sn_general_instances(
        engine,
        P,
        ((alpha, gamma, d(Pairing(X, beta))),),
        registry,
    )
    calc = tilde_calculus(P)
    lhs = Sum(
        Pairing(
            Act(
                lie_tilde(P, alpha),
                Act(calc.d, Act(TildeInterior(beta), X)),
            ),
            gamma,
        ),
        Neg(
            Pairing(
                Act(
                    calc.d,
                    Act(
                        TildeInterior(
                            KoszulBracket(P.pi, alpha, beta)
                        ),
                        X,
                    ),
                ),
                gamma,
            )
        ),
        Neg(
            Pairing(
                Act(
                    calc.d,
                    Act(
                        TildeInterior(beta),
                        Act(lie_tilde(P, alpha), X),
                    ),
                ),
                gamma,
            )
        ),
    )
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine)


@prover(unverified=(
    "cites the general SN-evaluation instance records (a two-leg narrative: hand-built 'general SN evaluation' and 'combine the two legs' steps)"))
def prove_lie_tilde_d_iota_exact_general(
    P: PoissonStructure,
    alpha: Expr,
    beta: Expr,
    X: Expr,
    gamma: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L̃_β d̃ι̃_α X − d̃ι̃_β d̃ι̃_α X, γ⟩ = 0`` on GENERAL
    1-forms — cited general SN instance on
    ``(β, γ, d⟨X,α⟩)``."""
    engine = tilde_engine(P, registry=registry)
    _cite_sn_general_instances(
        engine,
        P,
        ((beta, gamma, d(Pairing(X, alpha))),),
        registry,
    )
    calc = tilde_calculus(P)
    inner = Act(calc.d, Act(TildeInterior(alpha), X))
    lhs = Sum(
        Pairing(Act(lie_tilde(P, beta), inner), gamma),
        Neg(
            Pairing(
                Act(calc.d, Act(TildeInterior(beta), inner)), gamma
            )
        ),
    )
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine)


@prover()
def prove_tilde_gamma_antisymmetry(
    P: PoissonStructure,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨[e^a, e^b]_π, e_c⟩ = −⟨[e^b, e^a]_π, e_c⟩`` — the tilde
    anholonomy antisymmetry (the canonical index order's mechanical
    backing)."""
    engine = tilde_engine(P, registry=registry)
    engine.register(TildeAnholonomyDefinition(P, fr))
    co = fr.dual()
    lhs = Pairing(
        KoszulBracket(P.pi, co.field(a), co.field(b)), fr.field(c)
    )
    rhs = Neg(
        Pairing(
            KoszulBracket(P.pi, co.field(b), co.field(a)), fr.field(c)
        )
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=engine)
