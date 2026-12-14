"""
IndexedSum and Wedge engine rules.

The core nodes (:class:`~jacopy.core.indexed_sum.IndexedSum`,
:class:`~jacopy.core.wedge.Wedge`) are inert structural containers;
these are their definitional semantics:

* :class:`IndexedSumLinearityDefinition` — ``Σ_s (a + b) → Σ_s a +
  Σ_s b``, ``Neg`` pull-out, ``Σ_s 0 → 0``, the sum over the empty
  range ``→ 0``, pulling out factors free of the bound index, and
  counting a term that does not depend on the bound index over a range
  of known size (``Σ_{a∈(c)} 1 → 1``; a frame of declared rank).
* :class:`IndexedSumEvalPushInDefinition` — evaluation commutes with
  the (finite) sum: ``(Σ_s ω_s)(X…) → Σ_s ω_s(X…)`` (guarded: the
  arguments must not capture the bound index).
* :class:`WedgeEvalDefinition` — the determinant convention on two
  1-forms: ``(α ∧ β)(X, Y) → α(X)β(Y) − α(Y)β(X)`` (matching the
  Palais convention fixed by the definition policy; higher arities
  arrive when a consumer needs them).
* :class:`KroneckerContractionDefinition` — ``Σ_s δ^s_c · t(s) →
  t(c)`` (and ``Σ_s δ^s_c → 1``): the bound index contracts against a
  Kronecker delta via the name-based substitution protocol, when the
  range holds ``c`` (:func:`index_in_range`, THE membership judgment of
  :mod:`jacopy.core.index`).
* :class:`KroneckerDeltaValueDefinition` — ``δ^p_q → [p = q]`` where the
  two labels (and the sums that bind them at the site) fix the value.
* :class:`KroneckerDeltaIdempotenceDefinition` — ``δ^a_b·δ^a_b → δ^a_b``,
  ``(δ^a_b)^n → δ^a_b``, ``δ^a_p·δ^a_q → 0`` for two positions ``p ≠ q``.

Which occurrence is bound is decided ONCE, by
:mod:`jacopy.core.binding` (free variables, capture-avoiding
substitution, α-renaming before a push-in): no rule here re-decides
binding by a dummy's display name.
"""

from __future__ import annotations

from typing import Optional

from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.index import count, empty
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing, pairing_roles, with_role_replaced
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.proof.expansion import Definition


def contains_index(expr: Expr, name: str) -> bool:
    """Does the index LABEL ``name`` occur FREE in ``expr``? The one
    binding definition (:func:`jacopy.core.binding.free_vars`): every
    edge of every node, a binder of that label shadows it. A rule that
    asks about a binder's own dummy uses
    :func:`jacopy.core.binding.occurs_free` instead (a Symbol dummy is
    not an index label)."""
    from jacopy.core.binding import BoundVar, free_vars

    return BoundVar("index", name) in free_vars(expr)


def index_in_range(text: str, range_) -> bool:
    """Is the index an indexed atom stores as ``text`` in the summation
    range ``range_`` at the site the rule is asked about? THE membership
    judgment (:func:`jacopy.core.index.holds`: :func:`~jacopy.core.index.member`
    read from the typed label and range and the site's binders); a rule
    that needs membership fires only on a decided "in", and an "in" that
    rests on the free-index convention (a name no enclosing sum binds is
    an index of the frame) is recorded as a requirement of the firing."""
    from jacopy.core.index import holds, label_of_text

    return holds(label_of_text(text), range_)


def multiplies_between(factors, i: int, j: int, registry: Optional[PropertyRegistry] = None) -> bool:
    """May factors ``i`` and ``j`` of a product be brought together? THE
    judgment of a rule that takes two factors out of a product and puts
    their result elsewhere: every factor written BETWEEN them must act by
    multiplication — a ``C^∞(M)`` function that may be passed
    (:func:`~jacopy.central.calculus.scalars.is_pullable_scalar`). A
    derivative written between them (``g^{as}·X·g_{sb}``) acts on the second
    one, and the product of the two is not what stands there. ``registry``
    ``None``: the proof context's."""
    from jacopy.central.calculus.scalars import is_pullable_scalar

    if registry is None:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        registry = ctx[0] if ctx is not None else None
    lo, hi = sorted((i, j))
    return all(is_pullable_scalar(c, registry, passes=()) for c in factors[lo + 1:hi])


class IndexedSumLinearityDefinition(Definition):
    """``Σ_s (a + b) → Σ_s a + Σ_s b``; ``Neg``/zero; factors free of
    the bound index pull out — ORDER-PRESERVING:
    ``Product`` is not commutative (operator factors such as
    vector fields compose), so only the maximal free PREFIX goes left and
    the maximal free SUFFIX goes right, in their order. A free factor in
    the middle is moved to the front only when it and every factor it
    passes are scalar functions (which commute); e.g.
    ``Σ_s ⟨e^s,v⟩·ρ(w)·B_s`` keeps ``ρ(w)`` inside — pulling it out
    would make it act on ``⟨e^s,v⟩`` too (a spurious Leibniz term).

    A term that does not depend on the bound index at all is counted:
    ``Σ_{s∈S} t → |S|·t`` when the number of labels of the range is known
    (THE counting judgment :func:`jacopy.core.index.count`: an explicit
    range that lists one label, or positions only, and a frame of declared
    rank; ``Σ_{a∈(c)} 1 → 1``, ``Σ_{a∈(1,2,3)} f → 3·f``, ``Σ_{a∈e} f →
    n·f`` for a frame ``e`` of rank ``n``). Over a range whose number of
    labels is not known — a frame of undeclared rank, the unrestricted
    range, an explicit range with a name beside another label (``(c, d)``
    is one label where ``c = d``) — such a sum stays as it is.

    The linearity itself — splitting, the ``Neg`` pull-out, a factor free
    of the bound index, ``Σ_s 0 → 0`` — does not read the range: it holds
    over the UNRESTRICTED range (``range_`` ``None``) as over any other.
    What needs a range is not done there: such a sum is not counted (its
    number of labels is not known)."""

    name = ("indexed sum linearity: Σ_s(a + b) = Σ_s a + Σ_s b, free prefix/suffix factors pull out, "
            "a term free of the bound index is counted over a range of known size, "
            "the empty sum is 0")
    anchor = IndexedSum

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry
        self._memo = None  # (expr, split) of the last matches() call

    @staticmethod
    def _counted(expr: IndexedSum) -> Optional[int]:
        """How many times the sum adds its body, when the body does not
        depend on the bound index and the range's number of labels is known
        and not 0 (the empty sum is 0 whatever the body is); else ``None``."""
        from jacopy.core.binding import occurs_free

        n = count(expr.range_)
        if not n or occurs_free(expr.dummy, expr.body):
            return None
        return n

    def _scalar(self, x: Expr) -> bool:
        from jacopy.central.calculus.scalars import is_scalar_function

        return is_scalar_function(x, self._registry)

    def _split(self, expr: IndexedSum):
        """``(prefix, inner, suffix)`` for a product body, or ``None``
        when nothing can be pulled (or nothing is bound).

        The SUFFIX is pulled only when every inner factor is a scalar
        function: otherwise the remaining ``Σ_s(… B_s)`` would be
        OPERATOR-valued, and a later scalar-action rule could misread
        ``(Σ_s ⟨e^s,v⟩ ρ(e_s))(g)·h`` as a product."""
        if self._memo is not None and self._memo[0] is expr:
            return self._memo[1]
        from jacopy.core.binding import occurs_free

        kids = list(expr.body.children)
        if any(type(c) is Integer and c.value == 0 for c in kids):
            # a zero factor stays beside what it multiplies: Σ_s 0·t(s) is the typed zero judgment's to read
            # (a finite sum of typed zeros); 0·Σ_s t(s) would part the zero from the term it is the zero of
            return None
        free = [not occurs_free(expr.dummy, c) for c in kids]
        if all(free) or not any(free):
            # all-free needs the symbolic dimension (stays inert)
            return None
        lo = 0
        while free[lo]:
            lo += 1
        hi = len(kids)
        while free[hi - 1]:
            hi -= 1
        prefix = kids[:lo]
        inner = []
        for c, fr in zip(kids[lo:hi], free[lo:hi]):
            if fr and self._scalar(c) and all(self._scalar(k) for k in inner):
                prefix.append(c)
            else:
                inner.append(c)
        suffix = kids[hi:]
        if suffix and not all(self._scalar(k) for k in inner):
            inner.extend(suffix)
            suffix = []
        if not prefix and not suffix:
            return None
        return prefix, inner, suffix

    def matches(self, expr: Expr) -> bool:
        # positive typing (ratchet R-7): the rule is registered in every engine and meets every body, so it
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, IndexedSum):
            return False
        body = expr.body
        if isinstance(body, (Sum, Neg)) or body == Integer(0) or empty(expr.range_):
            return True
        if self._counted(expr) is not None:
            return True
        if isinstance(body, Product):
            split = self._split(expr)
            self._memo = (expr, split)
            return split is not None
        return False

    def rewrite(self, expr: Expr) -> Expr:
        body = expr.body

        def rebuilt(new_body: Expr) -> Expr:
            return IndexedSum(expr.dummy, expr.range_, new_body)

        if body == Integer(0):
            return Integer(0)
        if empty(expr.range_):
            return Integer(0)  # the empty sum: no term is evaluated, none is dropped
        if isinstance(body, Sum):
            return Sum(*(rebuilt(c) for c in body.children))
        if isinstance(body, Neg):
            return Neg(rebuilt(body.arg))
        n = self._counted(expr)
        if n is not None:
            # the same term, once per label of the range: n·t (n ≥ 1)
            if n == 1:
                return body
            if body == Integer(1):
                return Integer(n)
            return Product(Integer(n), *(body.children if isinstance(body, Product) else (body,)))
        split = self._split(expr)
        if split is None:
            return expr
        prefix, inner, suffix = split
        core = inner[0] if len(inner) == 1 else Product(*inner)
        return Product(*prefix, rebuilt(core), *suffix)


class IndexedSumEvalPushInDefinition(Definition):
    """``(Σ_s ω_s)(X…) → Σ_s ω_s(X…)`` — evaluation commutes with the
    finite sum (guarded against index capture in the arguments)."""

    name = "indexed sum evaluation: (Σ_s ω_s)(X…) = Σ_s ω_s(X…)"
    anchor = (Pairing, MultiEval)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Pairing):
            # the summed slot by ROLE (pairing_roles)
            return pairing_roles(expr, lambda x: isinstance(x, IndexedSum)) is not None
        if isinstance(expr, MultiEval):
            return isinstance(expr.head, IndexedSum)
        return False

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.binding import push_into_binder

        if isinstance(expr, Pairing):
            head, other = pairing_roles(expr, lambda x: isinstance(x, IndexedSum))
            args = (other,)

            def build(body: Expr) -> Expr:
                return with_role_replaced(expr, head, body)
        else:
            head, args = expr.head, expr.args

            def build(body: Expr) -> Expr:
                return MultiEval(
                    body,
                    *expr.args,
                    slot_kind=expr.slot_kind,
                )

        # the one push-in of the binding contract: a dummy occurring free
        # in an argument is α-renamed first (never captured)
        return push_into_binder(head, args, build)


class WedgeEvalDefinition(Definition):
    """``(α₁ ∧ … ∧ α_n)(X₁, …, X_n) → Σ_σ sgn(σ) Π_i ⟨α_i, X_{σ(i)}⟩``
    — the determinant convention on n 1-form factors (definition
    policy §1). Valid for any number of factors; the 1-form guard is
    ``degree_of``-based so composite factors like ``d(f)`` qualify."""

    name = (
        "wedge evaluation: (α₁∧…∧α_n)(X₁,…,X_n) = det⟨α_i, X_j⟩"
    )
    anchor = MultiEval

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _factor_degree(self, factor: Expr):
        from jacopy.algebra.derivation import degree_of

        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0)

        deg = own_degree(factor)
        if isinstance(deg, Degree):
            k = deg.as_int()
            if k is not None and k >= 1:
                return k
        try:
            k = degree_of(factor, self._registry).as_int()
        except ValueError:
            return None
        return k if (k is not None and k >= 1) else None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, MultiEval):
            return False
        head = expr.head
        if not (
            isinstance(head, Wedge) and len(head.children) >= 2
        ):
            return False
        degs = [self._factor_degree(c) for c in head.children]
        if any(k is None for k in degs):
            return False
        return expr.arity == sum(degs)

    def rewrite(self, expr: Expr) -> Expr:
        # General SHUFFLE expansion (mixed degrees, e.g. the
        # Vinogradov cross-term ``β ∧ dα``):
        #   (α∧β∧…)(v₁..v_n) = Σ_shuffles sgn · α(v_S₁) β(v_S₂) …
        # For all-1-form factors this reduces to the determinant.
        from itertools import combinations

        factors = list(expr.head.children)
        degs = [self._factor_degree(c) for c in factors]
        args = list(expr.args)

        def eval_factor(factor: Expr, slots) -> Expr:
            if len(slots) == 1:
                return Pairing(factor, slots[0])
            # a wedge factor is evaluated with the permission to alternate;
            # THE judgment (core.multi_eval.alternation) certifies it where
            # used, in the caller's registry (J-006)
            return MultiEval(
                factor,
                *slots,
                slot_kind=expr.slot_kind,
            )

        def shuffles(indices, ds):
            # Yields (sign, [slot-groups]) over all (d₁,…,d_m)
            # shuffles of ``indices`` (ascending inside each group).
            if len(ds) == 1:
                yield 0, [list(indices)]
                return
            k = ds[0]
            idx = list(indices)
            for chosen in combinations(range(len(idx)), k):
                group = [idx[i] for i in chosen]
                rest = [
                    idx[i]
                    for i in range(len(idx))
                    if i not in chosen
                ]
                # Parity of moving the chosen block to the front.
                inv = sum(c - j for j, c in enumerate(chosen)) & 1
                for sub_sign, sub_groups in shuffles(rest, ds[1:]):
                    yield inv ^ sub_sign, [group] + sub_groups

        terms = []
        for sign, groups in shuffles(range(len(args)), degs):
            term: Expr = Product(
                *(
                    eval_factor(
                        factors[i], [args[j] for j in groups[i]]
                    )
                    for i in range(len(factors))
                )
            )
            terms.append(Neg(term) if sign else term)
        return Sum(*terms)


def _conditional_on(x: Expr, dummy: Expr) -> bool:
    """Does ``x`` hold, on any edge, a power that is not a natural power (a negative, rational or symbolic
    exponent) and depends on the bound ``dummy``? Such a power is defined only where its base is nonzero, for
    EVERY value the sum gives ``dummy``: a sum over it is a FAMILY with a condition on every member
    (``Σ_c δ^1_c·(δ^1_c)⁻¹``)."""
    from jacopy.core.binding import occurs_free
    from jacopy.core.expr import Power
    from jacopy.core.traverse import iter_nodes

    for node in iter_nodes(x):
        if isinstance(node, Power) and occurs_free(dummy, node):
            # THE numeral reading of the exponent (Power.exponent_class): a natural or zero power needs no
            # nonzero base, whatever the spelling of its numeral
            if node.exponent_class() not in ("natural", "zero"):
                return True
    return False


class KroneckerContractionDefinition(Definition):
    """``Σ_s δ^s_c · t(s) → t(c)`` — the bound index contracts against
    a Kronecker delta (name-based substitution).

    The contraction reads ``t`` at ONE member of the sum. It does not fire
    where ``t`` holds a power that is defined only where its base is
    nonzero and depends on the bound index (:func:`_conditional_on`): there
    every member of the sum carries a condition, and reading one member
    would drop the conditions of the others (``Σ_{c∈(1,n)} δ^1_c·(δ^1_c)⁻¹``
    is ``Σ_{c∈(1,n)} 1`` under "δ^1_c is nonzero for every c", not
    ``(δ^1_1)⁻¹``). The power's own simplification comes first."""

    name = "Kronecker contraction: Σ_s δ^s_c · t(s) = t(c)"
    anchor = IndexedSum

    def _delta_split(self, expr: "IndexedSum"):
        from jacopy.central.objects.frame import KroneckerDelta

        from jacopy.core.binding import binder_var

        bv = binder_var(expr.dummy)
        if bv.sort != "index":
            return None  # a Symbol dummy binds no index label (jacopy.core.binding)
        dummy_name = bv.key
        body = expr.body
        sign = False
        if isinstance(body, Neg):
            sign = True
            body = body.arg
        factors = (
            list(body.children) if isinstance(body, Product) else [body]
        )
        for k, c in enumerate(factors):
            if not isinstance(c, KroneckerDelta):
                continue
            if c.upper == dummy_name and not c.lower == dummy_name:
                other = c.lower
            elif c.lower == dummy_name and not c.upper == dummy_name:
                other = c.upper
            else:
                continue
            rest = factors[:k] + factors[k + 1 :]
            if any(_conditional_on(x, expr.dummy) for x in rest):
                # a family with a condition on every member: left as it is (:func:`_conditional_on`)
                continue
            if not index_in_range(other, expr.range_):
                continue  # Σ_{s∈R} δ^s_b F(s) is F(b) only for b in R (gate r7 adversary S4)
            return sign, rest, other
        return None

    def matches(self, expr: Expr) -> bool:
        # positive typing (ratchet R-7), asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return isinstance(expr, IndexedSum) and self._delta_split(expr) is not None and typed_site(expr)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import One  # singleton instance
        from jacopy.central.objects.frame import FrameIndex

        sign, rest, other = self._delta_split(expr)
        if not rest:
            out: Expr = One
        else:
            inner = rest[0] if len(rest) == 1 else Product(*rest)
            out = inner.substitute_atom(
                expr.dummy, FrameIndex(other)
            )
        return Neg(out) if sign else out


def _bound_outside(name, position) -> bool:
    """Is the index NAME ``name`` bound, at the site the rule is asked about, by a sum over a range that does not
    hold ``position``? THE membership judgment (:func:`jacopy.core.index.member`), asked of the range of the
    innermost binder of ``name`` where that range stands (outside its binder): "out" is decided for an explicit
    range that lists positions alone, and for a frame the position is below the base of or beyond the declared
    rank of (a position from the base on of a frame of undeclared rank is not decided). A free name, the
    unrestricted and an opaque range decide nothing. The firing is about ``name``, which the site's binder
    binds: the gate records that it was made for the values that binder gives it (the range), so the step is
    used nowhere a sum gives ``name`` other values."""
    from jacopy.core.binding import BoundVar
    from jacopy.core.index import OUT, member, site_scope

    scope = site_scope()
    bound = scope.binder_of(BoundVar("index", name.name))
    if bound is None:
        return False
    depth, range_ = bound
    return member(position, range_, scope.below(depth)) == OUT


#: how many labels of a range :func:`_bound_apart` reads (a frame of a larger declared rank is not compared)
_APART_LIMIT = 64


def _bound_apart(up, low) -> bool:
    """Are the two index NAMES ``up`` and ``low`` bound, at the site the rule is asked about, by two sums whose
    ranges are known completely (THE enumeration judgment :func:`jacopy.core.index.members`), hold positions
    only and share none (``δ^a_b`` under ``Σ_{a∈(1,2)} Σ_{b∈(3,4)}``)? Then no value the first sum gives its
    name is a value the second gives its name: the delta is ``0`` there. A free name, a range that lists a
    name, a frame of undeclared rank, the unrestricted and an opaque range decide nothing. As for
    :func:`_bound_outside`, the gate records the firing for the values the two binders give."""
    from jacopy.core.binding import BoundVar
    from jacopy.core.index import members, site_scope

    scope = site_scope()
    positions = []
    for label in (up, low):
        bound = scope.binder_of(BoundVar("index", label.name))
        if bound is None:
            return False
        labels, complete = members(bound[1], _APART_LIMIT)
        if not complete or not all(x.is_position for x in labels):
            return False
        positions.append({x.position for x in labels})
    return positions[0].isdisjoint(positions[1])


class KroneckerDeltaValueDefinition(Definition):
    """``δ^p_q → [p = q]`` — a Kronecker delta whose two labels fix its
    value: ``1`` for one label written twice (``δ^a_a``, ``δ^1_1``), ``0``
    for two DIFFERENT positions (``δ^1_2``). A position is an integer
    constant (:class:`~jacopy.core.index.IndexLabel`: its stored text is
    the canonical decimal), so two position texts that differ are two
    different integers and the delta of two different integers is ``0``,
    whatever frame they are read in: the atom carries no frame and the
    statement needs none (no requirement is recorded). A NAME beside
    another label decides nothing: two names, or a name and a position,
    may denote one index — except where the sums that bind them at the
    site say otherwise: a name a sum binds over a range that does not hold
    the position (``δ^1_c`` under ``Σ_{c∈(2,3)}``; ``δ^s_7`` under a sum
    over a frame of declared rank 3; ``δ^s_0`` under a sum over a frame
    whose first position is 1), and two names two sums bind over ranges of
    positions that share none (``δ^a_b`` under ``Σ_{a∈(1,2)} Σ_{b∈(3,4)}``).
    Every value the sums give differs, so the delta is ``0`` there
    (:func:`_bound_outside`, :func:`_bound_apart`; the step is recorded for
    the values of those ranges, by the firing gate).

    The constructor :func:`~jacopy.central.objects.frame.kronecker_delta`
    already gives ``1`` for one label written twice; this rule also reads
    the atom built past it (``KroneckerDelta(1, 1)``)."""

    name = ("Kronecker delta of fixed labels: δ^p_q = [p = q] (one label twice, two positions, a position "
            "outside the range of a bound name, or two bound names over disjoint ranges of positions)")
    anchor = None  # set in __init__ (late import: the frame module imports the calculus layer)

    def __init__(self) -> None:
        from jacopy.central.objects.frame import KroneckerDelta

        self.anchor = KroneckerDelta

    @staticmethod
    def _value(expr) -> Optional[int]:
        from jacopy.central.objects.frame import KroneckerDelta
        from jacopy.core.index import label_of_text

        if not isinstance(expr, KroneckerDelta):
            return None
        if expr.upper == expr.lower:
            return 1
        up, low = label_of_text(expr.upper), label_of_text(expr.lower)
        if up.is_position and low.is_position:
            return 0
        if up.is_position != low.is_position:
            position, name = (up, low) if up.is_position else (low, up)
            if _bound_outside(name, position):
                return 0
        if not up.is_position and not low.is_position and _bound_apart(up, low):
            return 0
        return None

    def requirements(self, expr):
        return ()  # the value of a delta of fixed labels holds for every frame: nothing to admit

    def matches(self, expr: Expr) -> bool:
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._value(expr) is not None and typed_site(expr)

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(self._value(expr))


class KroneckerDeltaIdempotenceDefinition(Definition):
    """``δ^a_b·δ^a_b → δ^a_b`` and ``(δ^a_b)^n → δ^a_b`` (``n ≥ 2``): the
    delta takes the values 0 and 1 only. Two deltas of one NAME opposite
    two different POSITIONS multiply to ``0`` (``δ^a_1·δ^a_2``: ``a`` is
    not both positions). The two deltas of a product are brought together
    only past factors that act by multiplication
    (:func:`multiplies_between`); the other factors of the product stay as
    they stand (a ``0`` written among them is the typed zero judgment's to
    read, not this rule's).

    ``δ^a_b`` and ``δ^b_a`` are one object
    (:class:`~jacopy.central.objects.frame.KroneckerDelta`), so
    ``δ^a_b·δ^b_a → δ^a_b`` is the same firing."""

    name = ("Kronecker delta idempotence: δ^a_b·δ^a_b = δ^a_b, (δ^a_b)^n = δ^a_b (n ≥ 2), "
            "δ^a_p·δ^a_q = 0 for two positions p ≠ q")
    anchor = None  # set in __init__ (late import, as for the value rule)

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        from jacopy.core.expr import Power

        self._registry = registry
        self.anchor = (Product, Power)

    def requirements(self, expr):
        return ()  # a statement about the integer delta: nothing to admit

    @staticmethod
    def _power(expr) -> bool:
        from jacopy.central.objects.frame import KroneckerDelta
        from jacopy.core.expr import Power

        # THE numeral reading of the exponent (Power.exponent_class / exponent_value): n ≥ 2 by its value
        return (type(expr) is Power and type(expr.base) is KroneckerDelta and expr.exponent_class() == "natural"
                and expr.exponent_value() >= 2)

    def _pair(self, expr):
        """``(i, j, value)``: the factors ``i < j`` of the product are two deltas that multiply to the delta
        itself (``value`` 1: one delta written twice) or to ``0`` (``value`` 0: one name opposite two
        different positions); ``None`` when the product holds no such pair."""
        from jacopy.central.objects.frame import KroneckerDelta
        from jacopy.core.index import label_of_text

        seen = []
        for j, c in enumerate(expr.children):
            if type(c) is not KroneckerDelta:
                continue
            for i, other in seen:
                if other == c:
                    if multiplies_between(expr.children, i, j, self._registry):
                        return i, j, 1
                    continue
                shared = {other.upper, other.lower} & {c.upper, c.lower}
                if len(shared) != 1:
                    continue
                (name,) = shared
                (p,) = {other.upper, other.lower} - shared
                (q,) = {c.upper, c.lower} - shared
                if label_of_text(name).is_position:
                    continue
                if not (label_of_text(p).is_position and label_of_text(q).is_position):
                    continue
                # p ≠ q (two different texts of positions are two different integers)
                if multiplies_between(expr.children, i, j, self._registry):
                    return i, j, 0
            seen.append((j, c))
        return None

    def matches(self, expr: Expr) -> bool:
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        if not (self._power(expr) or (type(expr) is Product and self._pair(expr) is not None)):
            return False
        return typed_site(expr, self._registry)

    def rewrite(self, expr: Expr) -> Expr:
        if self._power(expr):
            return expr.base
        i, j, value = self._pair(expr)
        kids = list(expr.children)
        kids[i] = Integer(value) if value != 1 else kids[i]  # the two deltas' product, where the first stood
        del kids[j]
        return kids[0] if len(kids) == 1 else Product(*kids)


def index_object_rules(registry: Optional[PropertyRegistry] = None) -> list:
    """THE rules of the Kronecker delta and of the indexed sum as OBJECTS — what they are, whatever calculus,
    frame or metric an engine is about: the delta's value and idempotence, the sum's linearity, the contraction
    of a sum against a delta, and the evaluation of a sum. ONE list in ONE order, registered by the three root
    engines (:func:`jacopy.proof.expansion.default_engine`,
    :func:`jacopy.central.tangent.tangent_expansion.tangent_engine`,
    :func:`jacopy.central.algebroid.algebroid_expansion.algebroid_engine`) and so held by every engine built
    from one of them; no package registers one of these rules on its own. (The symmetry of the delta is no
    rule: ``δ^a_b`` and ``δ^b_a`` are one object.) Fresh instances on every call: a rule keeps state of its
    last match."""
    return [
        KroneckerDeltaValueDefinition(),
        KroneckerDeltaIdempotenceDefinition(registry),
        IndexedSumLinearityDefinition(registry),
        KroneckerContractionDefinition(),
        IndexedSumEvalPushInDefinition(),
    ]
