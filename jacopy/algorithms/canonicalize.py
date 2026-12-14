"""
Canonical form for expressions.

``canonicalize`` is the post-processing step that normalizes an
expression to a single representative of its equivalence class under a
small, conservative set of identities:

* Constants fold: ``2 + 3 → 5``, ``2 * 3 → 6``, ``(2/3) + (1/6) → 5/6``.
* Negation normalizes: ``-(-x) → x``, ``Neg(Integer(3)) → Integer(-3)``.
* Like terms in a Sum merge: ``x + x → 2*x``, ``2*x + 3*x → 5*x``.
* Numeric factors in a Product move to the front and merge; a zero
  numeric factor is kept in front (``0·x``): absorbing it needs the
  typed zero judgment (:func:`jacopy.algorithms.simplify.absorb_zero_products`).
* Trivial powers collapse: ``x**0 → 1``, ``x**1 → x``, ``2**3 → 8``.
* Sum children are sorted by THE structural order
  (:func:`jacopy.core.order.structural_key`: total, consistent with
  ``==``, names decide last) — the canonical term order.

Non-commutative reordering of *non-numeric* Product factors is
deliberately not performed here, that lives in
:mod:`jacopy.algorithms.sort_product`, which needs grading information.
The goal of this module is to give proofs a deterministic, readable
pre-form; anything that needs the Koszul sign rule is a separate pass.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    One,
    Power,
    Product,
    Rational,
    Sum,
    Zero,
    library_numeral,
)
from jacopy.algorithms.base import pass_edges, pass_scope  # THE descent of the tree passes (K-SAG F26-MEK item 6)
from jacopy.core.fields import library_rebuild, rebuild  # THE rebuild (K-SAG F26 C, KC S-3)
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)


# --------------------------------------------------------------------- #
# Public entry point                                                    #
# --------------------------------------------------------------------- #


def canonicalize(expr: Expr) -> Expr:
    """Return the canonical form of ``expr``.

    Idempotent: ``canonicalize(canonicalize(x)) == canonicalize(x)``.
    The traversal is bottom-up; each node is normalized against its
    already-canonical children.

    Outside a proof, a rewrite may use generic conditions (e.g. k > 0) that
    are not recorded; only prove/certify results carry recorded requirements.

    A caller's subclass of a concrete library class (``class MyPower(Power)``)
    is not the library's node, here as in a proof: its children are
    canonicalized and it is rebuilt in its own class, never read or rewritten
    as the library class (``MyPower(f, −1)·f`` stays; THE gate
    :func:`jacopy.core.trust.library_rewrite_allowed`, K-SAG F26 C).

    Bottom-up through EVERY edge (THE descent of the tree passes,
    :func:`jacopy.algorithms.base.pass_edges`: the children and the
    ``rewritable_slots`` alike): ``ι_((−(−a))·X)`` is ``ι_(a·X)`` as
    ``(−(−a))·X`` is ``a·X``. A double negation the alternating order
    produced in a slot stayed there, and a statement closed under one
    naming of its symbols and not under the other (K-SAG F26-MEK item 6).
    """
    old = pass_edges(expr)
    if not old:
        return expr

    with pass_scope(expr):
        new_edges = tuple(canonicalize(e) if isinstance(e, Expr) else e for e in old)

    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if library_instance(expr, (Neg, Sum, Product, Power)):
        # the arithmetic nodes have children only: their new edges are their new children
        if not library_rewrite_allowed(expr, new_edges):
            return library_rebuild(expr, new_edges)
        if library_instance(expr, Neg):
            return _canon_neg(new_edges[0])
        if library_instance(expr, Sum):
            return _canon_sum(new_edges)
        if library_instance(expr, Product):
            return _canon_product(new_edges)
        return _canon_power(new_edges[0], new_edges[1])

    # Any other node: rebuilt with its canonical edges, structure preserved.
    return rebuild(expr, new_edges)


# --------------------------------------------------------------------- #
# Numeric helpers                                                       #
# --------------------------------------------------------------------- #


def _as_fraction(x: Expr) -> Optional[Fraction]:
    """Return ``x`` as a :class:`Fraction` if it's a numeric atom. THE numeral
    reading is :func:`jacopy.core.numeral.numeral_value`; this is its atom
    case, enough here because the canonical form works bottom-up on
    canonical children (a numeral sum / product is already folded). The
    library's numerals only (:func:`jacopy.core.expr.library_numeral`): a
    caller's numeral subclass is a core, never a coefficient (KC r3 M-2)."""
    if not library_numeral(x):
        return None
    if type(x) is Integer:
        return Fraction(x.value)
    return Fraction(x.p, x.q)


def _from_fraction(f: Fraction) -> Expr:
    """Materialize a :class:`Fraction` as the tightest numeric Expr."""
    if f.denominator == 1:
        return Integer(f.numerator)
    return Rational(f.numerator, f.denominator)


# --------------------------------------------------------------------- #
# Neg                                                                   #
# --------------------------------------------------------------------- #


def _canon_neg(arg: Expr) -> Expr:
    """Normalize ``Neg(arg)`` given an already-canonical ``arg``."""
    if library_instance(arg, Neg):
        return arg.arg
    if library_numeral(arg):
        f = _as_fraction(arg)
        return _from_fraction(-f)
    if library_instance(arg, Sum):
        # Push Neg through Sum: −(a + b + c) → (−a) + (−b) + (−c).
        # This lets like-term collection cancel across signs (e.g.
        # `X − (X − Y) → Y`). Each child is already canonical, so
        # recurse through _canon_neg for proper Integer/Neg folding,
        # then re-canonicalize the rebuilt Sum so sign-flipped terms
        # merge with their opposites.
        return _canon_sum(
            tuple(_canon_neg(c) for c in arg.children)
        )
    return Neg(arg)


# --------------------------------------------------------------------- #
# Sum: like-term collection                                             #
# --------------------------------------------------------------------- #


def _coeff_and_core(term: Expr) -> Tuple[Fraction, Expr]:
    """Split ``term`` into ``(numeric_coefficient, non-numeric core)``.

    The rule:

    * ``Neg(t)`` contributes a ``-1`` factor to the coefficient.
    * A pure numeric atom yields ``(value, One)``.
    * Numeric factors inside a :class:`Product` are pulled into the
      coefficient; the rest becomes the core.
    * Anything else is considered the core with coefficient ``1``.
    """
    if library_instance(term, Neg):
        c, core = _coeff_and_core(term.arg)
        return (-c, core)
    frac = _as_fraction(term)
    if frac is not None:
        return (frac, One)
    if library_instance(term, Product):
        coeff = Fraction(1)
        rest: List[Expr] = []
        for f in term.children:
            if library_instance(f, Neg):
                inner = f.arg
                ff = _as_fraction(inner)
                if ff is not None:
                    coeff *= -ff
                    continue
                coeff = -coeff
                rest.append(inner)
                continue
            ff = _as_fraction(f)
            if ff is not None:
                coeff *= ff
            else:
                rest.append(f)
        if not rest:
            return (coeff, One)
        if len(rest) == 1:
            return (coeff, rest[0])
        return (coeff, Product(*rest))
    return (Fraction(1), term)


def _combine_coeff(coeff: Fraction, core: Expr) -> Expr:
    """Rebuild ``coeff * core`` with proper sign/zero handling."""
    if coeff == 0:
        return Zero
    if core == One:
        return _from_fraction(coeff)
    if coeff == 1:
        return core
    if coeff == -1:
        return Neg(core)
    c_expr = _from_fraction(coeff)
    if library_instance(core, Product):
        return Product(c_expr, *core.children)
    return Product(c_expr, core)


def _is_defined(e: Expr) -> bool:
    """THE definedness test of the typed zero judgment
    (:func:`jacopy.proof.kernel.extensionality.is_defined`)."""
    from jacopy.proof.kernel.extensionality import is_defined  # noqa: WPS433 - the judgment sits above algorithms

    return is_defined(e)


def _foreign_definedness(e: Expr) -> bool:
    """``e`` holds a power of UNRECOGNIZED definedness because of FOREIGN
    content (THE definedness walk, ``foreign_only``: a caller's numeral,
    compound or power; :func:`jacopy.proof.kernel.extensionality._definedness`).
    A generic library condition (no registry, an undeclared symbol) is not
    foreign: the bare API keeps the pilot's behaviour there."""
    from jacopy.proof.kernel import extensionality as ex  # noqa: WPS433 - the judgment sits above algorithms
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    ctx = current_context()
    reg = ctx[0] if ctx is not None else ex._UNKNOWN_REGISTRY
    return ex._definedness(e, reg, strict=False, foreign_only=True) == ex._UNRECOGNIZED


def is_value(core: Expr) -> bool:
    """THE judgment the canonical form asks before it treats ``core`` as an
    element of a group — before ``x − x → 0`` and ``x^0 → 1``: the prove
    gate would let ``x = x`` run (:func:`jacopy.proof.result.goal_gate`, in
    the proof context's registry). So ``x`` is DEFINED (``0^(−1) − 0^(−1)``
    stays), no node of it is KNOWN ill-typed — a mismatch anywhere below is
    carried up (``g·π♯(w) − g·π♯(w)``, ``(π♯w)^0``) — and no typed library
    node of it is untyped because an operand has no type (``⟨T, X⟩ − ⟨T, X⟩``
    with ``T`` undeclared). A bare undeclared symbol cancels (``T − T = 0``:
    the free algebra), and so does any node the gate lets run — exactly
    ``goal_gate(x, x) is None``, nothing else is asked here (outside a proof
    context the gate is asked without a registry). One judgment: simplify is
    never stronger than prove (K-SAG F25G K2 S-2, T1 K-1, K3 S-4; lead
    decision on the untyped ``x − x``)."""
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433
    from jacopy.proof.result import goal_gate  # noqa: WPS433 - THE gate sits above algorithms

    ctx = current_context()
    reg = ctx[0] if ctx is not None else None
    if reg is None:
        return goal_gate(core, core, None) is None
    # the read can only BLOCK a cancellation: the closure does not rest on it,
    # so it is no requirement
    with reg.untracked():
        return goal_gate(core, core, reg) is None


def _cancels(core: Expr) -> bool:
    """``x − x`` vanishes exactly for a value (:func:`is_value`)."""
    return is_value(core)


def _canon_sum(children: Tuple[Expr, ...]) -> Expr:
    """Collect like terms, fold constants, sort structurally."""
    return like_terms_sum(children, sort=True)


def like_terms_sum(children, *, sort: bool) -> Expr:
    """THE like-term collection of a sum (``canonicalize`` with ``sort``,
    :func:`jacopy.algorithms.collect_terms.collect_terms` without): nested
    sums flattened one level, equal cores merged with their numeric
    coefficients, numerals folded into one constant.

    No term is dropped on a registry-free judgment of its own:

    * a term WRITTEN with the coefficient 0 (``0·x``) is kept as ``0·x``,
      as in a product — whether it is the zero (``x`` defined and typed) is
      THE typed zero judgment's decision, made where the registry is known
      (:func:`jacopy.algorithms.simplify.absorb_zero_products`); a numeral
      0 (core ``1``) is the zero of every slot;
    * terms that CANCEL (``x − x``) vanish for a DEFINED ``x`` (the additive
      inverse; :func:`jacopy.proof.kernel.extensionality.is_defined`) that is
      not known to be ill-typed; an undefined or ill-typed core
      (``0^(−1) − 0^(−1)``, ``π♯(w) − π♯(w)`` for a 2-form ``w``) is left as
      ``0·x``."""
    flat: List[Expr] = []
    for c in children:
        if library_instance(c, Sum):
            flat.extend(c.children)
        else:
            flat.append(c)

    groups: Dict[Expr, Fraction] = {}
    order: List[Expr] = []
    zero_terms: List[Expr] = []  # cores whose zero multiple is the judgment's
    for t in flat:
        coeff, core = _coeff_and_core(t)
        if coeff == 0 and core != One:
            if core not in zero_terms:
                zero_terms.append(core)
            continue
        if core in groups:
            groups[core] = groups[core] + coeff
        else:
            groups[core] = coeff
            order.append(core)

    const = groups.pop(One, Fraction(0))
    non_const = [c for c in order if c != One]
    if sort:
        from jacopy.core.order import sorted_structurally

        non_const = sorted_structurally(non_const)

    terms: List[Expr] = []
    for core in non_const:
        coeff = groups[core]
        if coeff == 0:
            if not _cancels(core) and core not in zero_terms:
                zero_terms.append(core)
            continue
        terms.append(_combine_coeff(coeff, core))
    if sort:
        from jacopy.core.order import sorted_structurally

        zero_terms = sorted_structurally(zero_terms)
    for core in zero_terms:
        terms.append(_canon_product((Zero, core)))
    if const != 0:
        terms.append(_from_fraction(const))

    if not terms:
        return Zero
    if len(terms) == 1:
        return terms[0]
    return Sum(*terms)


# --------------------------------------------------------------------- #
# Product: numeric factor extraction                                    #
# --------------------------------------------------------------------- #


def _canon_product(children: Tuple[Expr, ...]) -> Expr:
    """Fold numeric factors, propagate sign, preserve non-numeric order.

    We deliberately do *not* reorder non-numeric factors, products are
    non-commutative here. The Koszul-signed sort is
    :mod:`jacopy.algorithms.sort_product`.
    """
    # Flatten nested Products (child canonicalization may leave them).
    flat: List[Expr] = []
    for c in children:
        if library_instance(c, Product):
            flat.extend(c.children)
        else:
            flat.append(c)

    coeff = Fraction(1)
    rest: List[Expr] = []
    for c in flat:
        if library_instance(c, Neg):
            coeff = -coeff
            c = c.arg
        ff = _as_fraction(c)
        if ff is not None:
            coeff *= ff
            continue
        rest.append(c)

    rest = _merge_scalar_powers(rest)
    if coeff == 0:
        # ``0·x`` is NOT absorbed here: whether it is the zero depends on
        # x being defined and typed (``0·0^(−1)``, ``0·⟨α,β⟩`` are not
        # zero). The registry-aware absorption lives in
        # :func:`jacopy.algorithms.simplify.absorb_zero_products` (THE
        # structural zero judgment of the kernel).
        return Product(Zero, *rest) if rest else Zero
    if not rest:
        return _from_fraction(coeff)
    if coeff == 1:
        return rest[0] if len(rest) == 1 else Product(*rest)
    if coeff == -1:
        inner = rest[0] if len(rest) == 1 else Product(*rest)
        return Neg(inner)
    return Product(_from_fraction(coeff), *rest)


# --------------------------------------------------------------------- #
# Power                                                                 #
# --------------------------------------------------------------------- #


def _scalar_value(e: Expr) -> bool:
    """``e`` is a VALUE (:func:`is_value`) THE typing reads as a function, in
    the proof context's registry: a scalar, which commutes with every scalar
    factor of a product. Registry-free (no context): ``False`` — nothing is
    merged on a guess."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the typing sits above algorithms
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    ctx = current_context()
    reg = ctx[0] if ctx is not None else None
    if reg is None:
        return False
    return kind_of(e, reg).kind == "function" and is_value(e)


def _power_parts(e: Expr):
    """``(base, exponent as a Fraction)`` of a factor: a power with a numeral
    exponent, else the factor itself to the power 1."""
    if library_instance(e, Power):
        f = e.exponent_value()  # THE numeral reading of the exponent
        if f is not None:
            return e.base, f
    return e, Fraction(1)


def _merge_scalar_powers(factors: List[Expr]) -> List[Expr]:
    """``b^m · b^n = b^(m+n)`` among the SCALAR factors of a product (a run of
    consecutive functions commutes), when a non-natural exponent takes part
    (``f·f^(−1) = 1``, ``f^2·f^(−1) = f``; K-SAG F25-5 P, F25G4 T2a M-2 / K2
    K-5). The merge DECLARES what it needs (K-SAG F25-6 pilot P1, F25G5 K4
    S-1 / G5-1): every written power of the base is defined (THE judgment
    records ``f ≠ 0``, ``f ≥ 0`` as the pass's hypotheses — the INPUTS'
    conditions, not the result's: ``f·f^(−1) = 1`` records ``f ≠ 0``) and
    the base's factors commute with every factor of the run they pass
    (a ``NonCommuting`` factor between them refuses the merge). A base the
    judgment refuses keeps its written form; a product of natural powers
    only keeps its written form."""
    if len(factors) < 2 or not any(library_instance(c, Power) and not _natural_numeral(c.exp) for c in factors):
        return factors
    out: List[Expr] = []
    run: List[Expr] = []

    def flush():
        if len(run) < 2 or not any(library_instance(c, Power) and not _natural_numeral(c.exp) for c in run):
            out.extend(run)
            run.clear()
            return
        exps: Dict[Expr, Fraction] = {}
        order: List[Expr] = []
        nonnatural = set()
        for c in run:
            b, e = _power_parts(c)
            if b not in exps:
                exps[b] = Fraction(0)
                order.append(b)
            exps[b] += e
            if library_instance(c, Power) and not _natural_numeral(c.exp):
                nonnatural.add(b)
        # what the regrouping needs: every base's factors are gathered at the first one, so each passes
        # the factors strictly between them (Commutes; a NonCommuting one refuses — F25G5 K4 S-1, also in
        # the "untouched" regrouping of a natural base); every merged power is defined (PowerDefined).
        # One refusal keeps the WHOLE run as written: a partial regrouping would still move factors.
        reqs = []
        for b in order:
            where = [i for i, c in enumerate(run) if _power_parts(c)[0] == b]
            own = [run[i] for i in where]
            passed = [c for i, c in enumerate(run) if where[0] < i < where[-1] and _power_parts(c)[0] != b]
            reqs += [_Commutes(c, x) for c in own for x in passed]
            if b in nonnatural:
                reqs += [_PowerDefined(c) for c in own if library_instance(c, Power) and not _natural_numeral(c.exp)]
        if not _admit(reqs, "canonicalize._merge_scalar_powers", within=tuple(run)):
            out.extend(run)
            run.clear()
            return
        for b in order:
            if b not in nonnatural:
                # untouched: keep every factor of this base as written
                out.extend(c for c in run if _power_parts(c)[0] == b)
                continue
            e = exps[b]
            if e == 0:
                continue  # b^0 = 1 for the value b
            out.append(b if e == 1 else Power(b, _from_fraction(e)))
        run.clear()

    for c in factors:
        if _scalar_value(c):
            run.append(c)
        else:
            flush()
            out.append(c)
    flush()
    return out


def _natural_numeral(e: Expr) -> bool:
    """``e`` reads as a natural numeral (0 included) by THE numeral reading (K1 K-2: no second reader)."""
    from jacopy.core.numeral import numeral_value  # noqa: WPS433 - THE numeral reading

    r = numeral_value(e)
    return r.kind == "exact" and r.value.denominator == 1 and r.value >= 0


def _canon_power(base: Expr, exp: Expr) -> Expr:
    """Fold trivial powers and concrete numeric powers with small exponents.
    The exponent is read by THE numeral reading (:mod:`jacopy.core.numeral`),
    never by its node class."""
    from jacopy.core.numeral import numeral_value  # noqa: WPS433 - THE numeral reading

    ev = numeral_value(exp)
    n = ev.value if ev.kind == "exact" else None
    if n is None and ev.kind == "symbolic" and _structural_zero(exp):
        n = Fraction(0)  # 0·g, k − k as an exponent: THE zero judgment reads the exponent 0 (x^0 = 1 below)
    if library_instance(base, Power) and n is not None and n != 0 and n.denominator % 2 == 1:
        m = base.exponent_value()
        if m is not None and not (m.denominator == 1 and m >= 0 and n.denominator == 1 and n > 0) \
                and _scalar_value(base):
            # (b^m)^n = b^(m·n) of a scalar power, for an INTEGER n or an n with an ODD denominator
            # (the real odd root; lead decision Q1 / K3c K-2: (f^3)^(1/3) = f, (f^(−1))^(−1) = f,
            # (f^(1/2))^2 = f) — never for an even root of a power, (f^2)^(1/2) = |f| (K-SAG F25-5 P,
            # F25G4 T2a M-2; F25-6 pilot P1). The rewrite DECLARES what it needs: the written power
            # and the result are defined (THE judgment records their conditions: f ≥ 0 for (f^(1/2))^2).
            # The law is domain-preserving (pilot P1 correction round 4, S-r4): the result is defined
            # wherever the written (b^m)^n is (IMPLIED_DEFINEDNESS_LAWS), so THE zero judgment folds
            # ((f^(1/2))^(−2) − f^(−1)) to 0 as the public canonicalize does (KP K-r20: one reading)
            written = Power(base, exp)
            folded = Power(base.base, _from_fraction(m * n))
            if _admit([_PowerDefined(base), _PowerDefined(folded, implied_by=written)],
                      "canonicalize._canon_power", within=(written,)):
                return _canon_power(folded.base, folded.exp)
    if n == 0 and is_value(base) and _power_defined_or_unknown(Power(base, exp)):
        # x^0 = 1 for a VALUE x whose square is typed (THE judgment's zero_exponent row, lead decision
        # Q5; 0^0 = 1 by convention; (0^(−1))^0 and (π♯w)^0 for a 2-form w are not 1: THE judgment of
        # the cancellation)
        return One
    if n == 1:
        return base
    if base == One and _is_defined(exp) and not _foreign_definedness(exp) \
            and _power_defined_or_unknown(Power(base, exp)):
        # 1^e = 1 DROPS the exponent: never one of unrecognized definedness by foreign content (a
        # caller's numeral MyInt(0)^(−1), a caller's power; simplify is never stronger than prove, K-SAG
        # F26 C, KC r5 M-1). 1^(0^(−1)) is not 1; 1^(f^(−1)) is, with or without a registry (a generic
        # condition: the pilot's leniency). 1^X with a vector exponent is no object: THE judgment's
        # nonscalar_exponent row, KP K-5
        return One
    if base == Zero and n is not None and n > 0:
        return Zero  # 0^n = 0; a real root of zero is zero (0^(1/2) = 0; K-SAG F25-5 P, F25G4 K2 M-2)
    if base == Zero and n is None and _zero_power_admitted(exp, ev):
        return Zero  # 0^e = 0 is a VALUE rule with the precondition e > 0 (Positive; K2 K-1: (f − f)^k = 0, k > 0)
    if n is not None and _as_fraction(base) is not None:
        # two numerals: THE numeral reading folds the exact value ((−8)^(1/3) = −2, 2^(−1) = 1/2, K3a
        # K-4); an undefined value (0^(−1)) and an irrational one (2^(1/2)) stay written, and so does a
        # value too large to write as a literal (THE literal budget, by bit length: KP K-r10)
        from jacopy.core.numeral import literal_fits  # noqa: WPS433

        value = numeral_value(Power(base, exp))
        if value.kind == "exact" and literal_fits(value.value):
            return _from_fraction(value.value)
    return Power(base, exp)


def _admit(requirements, site: str, within=None) -> bool:
    """THE judgment of a declared requirement list (:func:`jacopy.proof.judgment.admit`,
    FULL mode, in the proof context's registry): a CONDITIONAL requirement is admitted only
    against THE library's own reading of its subject (correction round 2, S-α) and only when
    it is recorded into the pass's reads log, so it becomes the pass step's hypothesis
    (``record=True``; correction round 3, S-r3). Inside the library zero judgment's own
    normalization, and wherever no reads log is open, there is no record target: the judgment
    admits no condition there (:func:`jacopy.proof.judgment.record_target_open`) and the
    normal form stays conservative (``0^e`` with a symbolic ``e`` is not folded to ``0``) —
    except for the definedness of a power written in ``within`` (the factors the rewrite reads):
    that condition is the object's own (:func:`jacopy.proof.judgment._own_definedness`), so the
    zero judgment still reads ``f·f^(−1) − 1`` as ``0`` on its domain."""
    from jacopy.proof.judgment import FULL, admit  # noqa: WPS433 - the judgment sits above algorithms
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    ctx = current_context()
    return admit(requirements, ctx[0] if ctx is not None else None, mode=FULL, site=site, record=True,
                 within=within)


def _PowerDefined(p, implied_by=None):  # noqa: N802 - the requirement class, imported lazily (above algorithms)
    from jacopy.proof.judgment import PowerDefined  # noqa: WPS433

    return PowerDefined(p, implied_by)


def _Commutes(a, b):  # noqa: N802 - the requirement class, imported lazily
    from jacopy.proof.judgment import Commutes  # noqa: WPS433

    return Commutes(a, b)


def _zero_power_admitted(exp: Expr, reading) -> bool:
    """``0^e → 0`` is a VALUE rule: it DECLARES ``e > 0`` (:class:`~jacopy.proof.judgment.Positive`;
    a symbol: recorded as the pass's hypothesis, the gate's record of the same power; a zero, a
    negative or a non-scalar exponent: refused; an unsigned closed constant or a foreign node:
    refused). It never reads "the power is defined" as "the value is 0" (pilot P1 correction round,
    S-A: ``0^(0·g)`` is ``0^0 = 1``, the ``x^0`` row above)."""
    if reading.kind not in ("symbolic", "unevaluated"):
        return False
    return _admit([_Positive(exp, Power(Zero, exp))], "canonicalize._canon_power")


def _Positive(e, power):  # noqa: N802 - the requirement class, imported lazily
    from jacopy.proof.judgment import Positive  # noqa: WPS433

    return Positive(e, power)


def _structural_zero(e: Expr) -> bool:
    """THE structural zero judgment of ``e`` in the proof context's registry (``0·g`` is one, ``f − f`` is not)."""
    from jacopy.proof.kernel.extensionality import zero_reason  # noqa: WPS433 - the judgment sits above algorithms
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    ctx = current_context()
    return zero_reason(e, ctx[0] if ctx is not None else None) is not None


def _power_defined_or_unknown(p) -> bool:
    """``x^0 = 1`` asks THE judgment's ``zero_exponent`` row: not when the judgment shows the power
    undefined (an ill-typed square, an undefined base). An UNRECOGNIZED base (no registry, an
    undeclared symbol) keeps the earlier behaviour (``is_value`` already admitted it) until the
    differential shows the stricter reading equivalent (design section 8)."""
    from jacopy.proof.judgment import STRUCTURAL, Status  # noqa: WPS433
    from jacopy.proof.kernel.power_domain import power_domain  # noqa: WPS433
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    ctx = current_context()
    return power_domain(p, ctx[0] if ctx is not None else None, mode=STRUCTURAL).status is not Status.UNDEFINED


# --------------------------------------------------------------------- #
# Semantic equality / hashing                                            #
# --------------------------------------------------------------------- #
#
# These helpers live here (not in ``jacopy.core.equality``) because
# canonical form depends on algorithms-layer logic. Putting them in the
# core would reverse the dependency direction.


def semantically_equal(a: Expr, b: Expr) -> bool:
    """Return ``True`` iff ``a`` and ``b`` canonicalize to the same tree.

    Coarser than structural ``==`` (``x + x`` equals ``2 * x``), but
    still conservative: anything requiring grading information, Koszul
    sign rule, symmetric/antisymmetric bracket collapse, is out of
    scope. Use :func:`jacopy.algorithms.sort_product` downstream when
    those are needed.
    """
    return canonicalize(a) == canonicalize(b)


def canonical_hash(expr: Expr) -> int:
    """Hash that agrees with :func:`semantically_equal`.

    ``semantically_equal(a, b)`` implies
    ``canonical_hash(a) == canonical_hash(b)``; the converse is not
    guaranteed (hash collisions are possible, as always).
    """
    return hash(canonicalize(expr))
