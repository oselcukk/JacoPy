"""Contract: the validity context of a theorem (jacopy.proof.validity, J-002).

* the ORACLE property: whenever ``admits`` lets an agreement-on-
  generators identity rewrite ``D(t)``, the two derivations really agree
  on ``t`` (an independent Leibniz evaluator over sympy polynomials),
  and every ``t`` built from the generators is admitted (completeness);
* the membership whitelist and the site table (bare operator,
  pairing, composition, a nested application …);
* the meet laws, the cr8/p02 two-domain case, derivation over a chain
  (wrappers do not hide a restriction; citations discharge it);
* what agreement on generators may conclude: Universal only for a
  certified generic-function algebra and two vector fields."""

from __future__ import annotations

import itertools
import random

import pytest

from jacopy.algebra.derivation import Act, compose
from jacopy.central.objects import vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Graded, Scalar
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.core.wedge import Wedge
from jacopy.proof.validity import (
    UNIVERSAL,
    GeneratedSubalgebra,
    GenericFunctions,
    OnDomain,
    Universal,
    admits,
    anchor_of,
    apply_at,
    derive_validity,
    generators_validity,
    meet,
    meet_all,
)

sp = pytest.importorskip("sympy")

D, Eop = Symbol("D"), Symbol("E")
x, y, z, c = (Symbol(n) for n in ("x", "y", "z", "c"))


# --------------------------------------------------------------------- #
# independent oracle: derivations on polynomials                          #
# --------------------------------------------------------------------- #


def poly(t):
    if isinstance(t, Symbol):
        return sp.Symbol(t.name)
    if isinstance(t, Integer):
        return sp.Integer(t.value)
    if isinstance(t, Rational):
        return sp.Rational(t.p, t.q)
    if isinstance(t, Neg):
        return -poly(t.arg)
    if isinstance(t, Sum):
        return sp.Add(*[poly(a) for a in t.children])
    if isinstance(t, Product):
        return sp.Mul(*[poly(a) for a in t.children])
    if isinstance(t, Power):
        return poly(t.base) ** poly(t.exp)
    raise TypeError(type(t).__name__)


def apply_derivation(table, p):
    """A derivation of ℚ[vars] given on the variables (Leibniz)."""
    return sp.expand(sum(sp.diff(p, s) * table[s.name] for s in p.free_symbols))


def rand_poly(rng, atoms, depth):
    if depth == 0 or rng.random() < 0.3:
        return rng.choice(atoms + [Integer(rng.randint(-2, 2)), Rational(1, rng.choice((2, 3)))])
    r = rng.random()
    if r < 0.35:
        return Sum(rand_poly(rng, atoms, depth - 1), rand_poly(rng, atoms, depth - 1))
    if r < 0.7:
        return Product(rand_poly(rng, atoms, depth - 1), rand_poly(rng, atoms, depth - 1))
    if r < 0.85:
        return Neg(rand_poly(rng, atoms, depth - 1))
    return Power(rand_poly(rng, atoms, depth - 1), Integer(rng.randint(0, 3)))


@pytest.mark.parametrize("seed", range(60))
def test_admitted_rewrites_are_true_and_generator_terms_are_admitted(seed):
    rng = random.Random(seed)
    names = ["x1", "x2", "x3", "x4"]
    gens = [Symbol(n) for n in rng.sample(names, rng.randint(1, 3))]
    outside = [Symbol(n) for n in names if Symbol(n) not in gens] + [Symbol("z1"), Symbol("z2")]
    s = {n: sp.Symbol(n) for n in names + ["z1", "z2"]}
    # D and E agree on the generators, differ (randomly) elsewhere
    dt = {n: sp.Integer(rng.randint(-3, 3)) + s["x1"] for n in s}
    et = {n: (dt[n] if Symbol(n) in gens else dt[n] + rng.randint(1, 4)) for n in s}
    v = OnDomain(GeneratedSubalgebra(gens))
    for _ in range(10):
        t = rand_poly(rng, gens + outside, 3)
        hit = admits(v, D, Act(D, t))
        truth = sp.expand(apply_derivation(dt, poly(t)) - apply_derivation(et, poly(t))) == 0
        if hit is not None:
            assert truth, (gens, t)  # soundness: an admitted rewrite is true
        tg = rand_poly(rng, gens, 3)
        assert admits(v, D, Act(D, tg)) == tg  # completeness on the generated algebra
        assert apply_at(v, D, Eop, Act(D, tg)) == Act(Eop, tg)


def test_membership_whitelist():
    reg = PropertyRegistry()
    reg.declare(c, Scalar())
    A = GeneratedSubalgebra([x, y])
    inside = [x, Integer(2), Rational(1, 2), x * y + Integer(3), Neg(x), Power(x, Integer(2)), Power(Integer(2), Integer(0))]
    # Wedge: an ungraded operator agreeing on α, β need not agree on α∧β (review V9)
    outside = [z, Act(D, x), Power(x, z), Power(x, Integer(-1)), Pairing(x, y), Wedge(x, y), c, Interior(x)]
    for t in inside:
        assert A.contains(t, reg), t
    for t in outside[:-2]:
        assert not A.contains(t, reg), t
    assert not A.contains(c), "an undeclared constant is not a constant"
    with track_reads() as log:
        assert A.contains(c * x, reg)  # a registry-certified ℝ-constant
    assert log, "the Scalar answer is a recorded hypothesis"
    assert not A.contains(Interior(x), reg)


def test_site_table():
    v = OnDomain(GeneratedSubalgebra([x]))
    sites = {
        "applied, member": (Act(D, x * x), x * x),
        "applied, outside": (Act(D, z), None),
        "bare operator": (D, None),
        "pairing slot": (Pairing(c, D), None),
        "composition": (Act(compose(D, Eop), x), None),
        "nested non-member": (Act(D, Act(Eop, x)), None),
        "other operator": (Act(Eop, x), None),
    }
    for label, (site, expected) in sites.items():
        assert admits(v, D, site) == expected, label
    assert admits(UNIVERSAL, D, D) == D
    assert admits(UNIVERSAL, D, Act(D, z)) is None  # Universal matches the lhs itself
    assert apply_at(UNIVERSAL, D, Eop, D) == Eop
    assert anchor_of(v, D) is Act and anchor_of(UNIVERSAL, x) is Symbol


def test_generator_renaming_does_not_change_decisions():
    a, b = Symbol("a"), Symbol("b")
    v1 = OnDomain(GeneratedSubalgebra([x, y]))
    v2 = OnDomain(GeneratedSubalgebra([b, a]))  # renamed and reordered
    ren = {x: a, y: b}
    rng = random.Random(7)
    for _ in range(30):
        t = rand_poly(rng, [x, y, z], 3)
        t2 = t
        from jacopy.core.binding import substitute_many

        t2 = substitute_many(t, ren)
        assert (admits(v1, D, Act(D, t)) is None) == (admits(v2, D, Act(D, t2)) is None)


@pytest.mark.parametrize("seed", range(20))
def test_meet_laws(seed):
    rng = random.Random(100 + seed)
    pool = [Symbol(n) for n in "pqrs"]
    doms = [OnDomain(GeneratedSubalgebra(rng.sample(pool, rng.randint(0, 4)))) for _ in range(3)] + [UNIVERSAL]
    for a, b in itertools.product(doms, doms):
        assert meet(a, b) == meet(b, a)
        assert meet(a, a) == a
    for a, b, d in itertools.product(doms, doms, doms):
        assert meet(meet(a, b), d) == meet(a, meet(b, d))
    for a in doms:
        assert meet(UNIVERSAL, a) == a
    assert meet_all(rng.sample(doms, len(doms))) == meet_all(doms)


def test_two_agreements_on_different_algebras_meet_to_the_constants():
    # cr8/p02: D = E on ℝ[x] and E = G on ℝ[y] do not give D = G anywhere
    m = meet(OnDomain(GeneratedSubalgebra([x])), OnDomain(GeneratedSubalgebra([y])))
    assert m == OnDomain(GeneratedSubalgebra([]))
    assert admits(m, D, Act(D, x)) is None and admits(m, D, Act(D, Integer(3))) == Integer(3)


class _Step:
    def __init__(self, validity=None, children=(), cites=None):
        if validity is not None:
            self.validity = validity
        self.children = tuple(children)
        self.cites = cites


def test_derivation_over_a_chain():
    rx, ry = OnDomain(GeneratedSubalgebra([x])), OnDomain(GeneratedSubalgebra([x, y]))
    assert derive_validity([]) == UNIVERSAL
    assert derive_validity([_Step(), _Step()]) == UNIVERSAL
    # a restricted step under a wrapper still restricts the claim
    assert derive_validity([_Step(children=[_Step(children=[_Step(rx)])])]) == rx
    assert derive_validity([_Step(rx), _Step(ry)]) == rx
    # a HAND-BUILT step's `cites` discharges nothing (review V7): the child still restricts
    assert derive_validity([_Step(cites=object(), children=[_Step(rx)])]) == rx
    # only a minted citation step is a boundary (its children are not visited)
    from jacopy.proof.step import ProofStep, _mint

    cited = _mint(ProofStep(x, y, "cite", cites=object()))
    assert derive_validity([cited]) == UNIVERSAL
    with pytest.raises(TypeError):
        derive_validity([_Step(validity="everywhere")])


def test_what_agreement_on_generators_may_conclude():
    X, Y = vector_fields("X Y")
    gf = GenericFunctions(avoid=(X, Y))
    assert generators_validity(gf, X, Y) == UNIVERSAL  # vector fields, certified generic function
    assert isinstance(generators_validity(gf, Interior(X), Interior(Y)), OnDomain)  # not vector fields
    # a user algebra with the same generators is NOT a certificate (duck type)

    class Functions:
        generators = gf.generators

    assert generators_validity(Functions(), X, Y) == OnDomain(GeneratedSubalgebra(gf.generators))

    class Sub(GenericFunctions):
        pass

    assert isinstance(generators_validity(Sub(avoid=(X, Y)), X, Y), OnDomain)  # exact type only
    # the probe occurs in the claim: not generic for it
    h = gf.generators[0]
    assert isinstance(generators_validity(gf, X + Act(X, h) * Y, Y), OnDomain)
    # a citing registry that later declares the probe Scalar breaks the certificate
    reg = PropertyRegistry()
    reg.declare(h, Scalar())
    assert isinstance(generators_validity(gf, X, Y, registry=reg), OnDomain)
    reg2 = PropertyRegistry()
    reg2.declare(h, Graded(0))
    assert generators_validity(gf, X, Y, registry=reg2) == UNIVERSAL


def test_validity_values():
    assert Universal() == UNIVERSAL and hash(Universal()) == hash(UNIVERSAL)
    assert OnDomain(GeneratedSubalgebra([x, y])) == OnDomain(GeneratedSubalgebra([y, x]))
    assert OnDomain(GeneratedSubalgebra([x])) != UNIVERSAL
    assert "ℝ[x, y]" in OnDomain(GeneratedSubalgebra([y, x])).describe()
    with pytest.raises(TypeError):
        OnDomain("ℝ[x]")
