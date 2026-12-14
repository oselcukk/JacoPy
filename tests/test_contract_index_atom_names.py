"""An index atom's object and a verdict about it never follow a name (K-SAG F26 round 10f).

``γ^c_ab`` (the anholonomy coefficient) and ``γ̃_c^{ab}`` (its tilde) are alternating in two labels. Round 10e
closed the substitution path; the acceptance review of that round left findings of one root:

* THE VALUE (10e-B3). Two equal alternating labels are the value 0, whoever builds the atom. The open class built
  the atom ``γ^1_11`` all the same, and ``γ^1_11·(γ^1_11)⁻¹ = 1`` closed under the record "γ^1_11 is nonzero".
  The class call is the constructor's: it gives 0.
* THE NAME (10e-B1, 10e-B2). The constructor ordered two NAMES, and a name against a position, by their texts
  and wrote the sign of the exchange: ``γ^1_{ca}`` was ``−γ^1_{ac}``. Two writings of one statement that differ
  only in the names they use were two different objects, and their verdicts differed
  (``Σ_A Σ_C γ^1_{AC}·(γ^1_{AC})⁻¹ = ΣΣ 1``: CLOSED with the dummies named ``a, c``, RESIDUAL with ``c, a``;
  ``γ^1_{ab}·(γ^1_{ab})⁻¹ = 1`` against ``γ^1_{ba}·(γ^1_{ba})⁻¹ = 1``). A name's text decides nothing: the
  constructor reads only an order that is a fact of the structure — two positions, a name a sum of the site
  binds (its binding position) — and a pair that holds a name no sum binds stands as written
  (:func:`jacopy.core.binding.out_of_order`). Two writings that differ only in names are then one object up to
  the renaming, and get one verdict. The order normal form of a free name is the simplifier's slot-order pass,
  as for every other node.
* THE SIGN. A sign a label substitution makes under a sign the caller wrote is folded, so a member that is a
  plain atom is judged as one; and a sign over an alternating atom that is the base of an INTEGER power leaves
  the power in the simplifier's normal form (``(−x)^n = (−1)^n·x^n``, declared to the central judgment as a
  domain-preserving law), so the pass's order of two free names does not turn a plain base into a compound one
  for one of two name sets, and a base that is zero through an exchange is shown zero under every name.

Three name sets (one swaps the order of the texts, one is ``kedi``, ``kopek``); three engines.
"""

from __future__ import annotations

import pickle

import pytest

import jacopy.packages.metric_affine as MA
from jacopy import prove
from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.algorithms.simplify import simplify
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.central.tangent.anholonomy import AnholonomyCoefficient, anholonomy_coefficient
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.binding import substitute
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.order import in_binder, structural_key
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import JacoPyValueError
from jacopy.packages.poisson.core import poisson_structure
from jacopy.packages.poisson.tilde import TildeAnholonomyCoefficient, tilde_anholonomy_coefficient
from jacopy.proof.expansion import default_engine

_REG = PropertyRegistry()
_F, _H = functions("f h", registry=_REG)
_ZERO, _ONE = Integer(0), Integer(1)
_TB2, _TB3 = TangentBundle(dim=2), TangentBundle(dim=3)
_E2, _E3 = frame("e", bundle=_TB2), frame("e", bundle=_TB3)
_P = poisson_structure()
ENGINES = {
    "tangent": lambda: tangent_engine(registry=_REG),
    "metric_affine": lambda: MA.metric_affine_engine(registry=_REG),
    "default": lambda: default_engine(registry=_REG),
}
#: the roles (outer dummy, inner dummy, a third name, a free name) under three name sets: the second swaps the
#: order of the texts of the first, the third is words
NAMES = (("a", "c", "b", "n"), ("c", "a", "z", "k"), ("kopek", "kedi", "j7", "pf"))
#: the two alternating coefficients as ``x(first, second)`` on a frame: the factory, and the open class
ATOMS = {
    "γ": (lambda a, b, fr=_E2: anholonomy_coefficient(fr, 1, a, b),
          lambda a, b: AnholonomyCoefficient("e", "1", str(a), str(b), bundle=_TB2)),
    "γ̃": (lambda a, b, fr=_E2: tilde_anholonomy_coefficient(_P, fr, a, b, 1),
          lambda a, b: TildeAnholonomyCoefficient(_P.pi, "e", str(a), str(b), "1", bundle=_TB2)),
}
_names = pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n[:2]))
_atoms = pytest.mark.parametrize("kind", tuple(ATOMS))


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(str(label)), rng, body)


def _sums(outer, r_outer, inner, r_inner, body):
    return _sum(outer, r_outer, _sum(inner, r_inner, body))


def _inv(b, n=-1):
    return Power(b, Integer(n))


def _bb(b):
    return Product(b, _inv(b))


def _prove(lhs, rhs):
    return {name: prove(lhs, rhs, engine=build(), registry=_REG) for name, build in ENGINES.items()}


def _nonzero(res):
    return [a.name for a in res.requires if "is nonzero" in a.name]


# ------------------------------------------------------------------ #
# the value: two equal alternating labels                             #
# ------------------------------------------------------------------ #


@_atoms
def test_the_open_class_gives_zero_for_two_equal_alternating_labels(kind):
    build, cls = ATOMS[kind]
    for label in (1, 2, "n", "kedi"):
        assert cls(label, label) == _ZERO and build(label, label) == _ZERO
    # two different labels are an atom of the class, as before, and it is restored as it was saved
    atom = cls("a", "b")
    assert type(atom) in (AnholonomyCoefficient, TildeAnholonomyCoefficient) and cls("a", "b") == atom
    assert pickle.loads(pickle.dumps(atom)) == atom


def test_a_callers_subclass_of_the_class_holds_no_atom_of_two_equal_labels_either():
    class MyGamma(AnholonomyCoefficient):
        pass

    assert MyGamma("e", "t", "a", "a") == _ZERO
    assert type(MyGamma("e", "t", "b", "a")) is MyGamma


@_atoms
def test_a_saved_atom_with_two_equal_alternating_labels_is_not_restored(kind):
    # a node written before the class gave 0 (its fields set past the constructor): the restoration asks what
    # the constructor asks
    _, cls = ATOMS[kind]
    atom = cls("a", "b")
    forged = object.__new__(type(atom))
    forged.__setstate__(atom.__getstate__())
    assert forged == atom
    object.__setattr__(forged, "_second", "a")
    with pytest.raises(JacoPyValueError, match="two equal"):
        pickle.loads(pickle.dumps(forged))


@_names
@_atoms
def test_the_inverse_of_a_class_atom_with_two_equal_labels_closes_nothing(kind, names):
    _, cls = ATOMS[kind]
    outer, _inner, _third, free = names
    twins = (
        (_bb(cls(1, 1)), _ONE),
        (_bb(cls(free, free)), _ONE),
        (_sum(outer, (1, 2), Product(_F, cls(2, 2), _inv(cls(2, 2)))), _sum(outer, (1, 2), _F)),
        (Product(_H, _inv(cls(1, 1))), Product(_H, _inv(cls(1, 1)))),
        (Product(_H, _inv(cls(free, free))), Product(_H, _inv(cls(free, free)))),
        (Product(_H, _inv(Neg(Neg(cls(2, 2))))), Product(_H, _inv(Neg(Neg(cls(2, 2)))))),
        (_sum(outer, (1, 2), _bb(cls(outer, 1))), _sum(outer, (1, 2), _ONE)),
    )
    for lhs, rhs in twins:
        for engine, res in _prove(lhs, rhs).items():
            assert res.status == "INVALID", (kind, engine, lhs, res.status, res.reason)
    for engine, res in _prove(cls(free, free), _ZERO).items():
        assert res.status == "CLOSED" and _nonzero(res) == [], (engine, res.status)


# ------------------------------------------------------------------ #
# the name: a free name's text decides nothing                        #
# ------------------------------------------------------------------ #


def test_the_order_of_two_labels_is_read_from_the_structure_only():
    from jacopy.core.binding import out_of_order

    idx = FrameIndex
    # two positions: the order judgment's
    assert out_of_order(idx("2"), idx("1")) and not out_of_order(idx("1"), idx("2"))
    # a name no sum binds, against a name or a position: never out of order, whatever the texts
    for first, second in (("a", "b"), ("b", "a"), ("kopek", "kedi"), ("kedi", "kopek"), ("1", "a"), ("a", "1"),
                          ("2", "kedi"), ("kedi", "2")):
        assert not out_of_order(idx(first), idx(second)), (first, second)
    # a name a sum of the scope binds stands first, whatever its text
    for dummy in ("a", "z", "kedi"):
        with in_binder(_sum(dummy, None, idx(dummy))):
            assert out_of_order(idx("m"), idx(dummy)) and not out_of_order(idx(dummy), idx("m"))
            assert out_of_order(idx("2"), idx(dummy)) and not out_of_order(idx(dummy), idx("2"))
            assert not out_of_order(idx("q"), idx("p")) and not out_of_order(idx("p"), idx("q"))


@_atoms
def test_the_constructor_never_compares_a_free_name_by_its_text(kind):
    build, cls = ATOMS[kind]
    pair = slice(1, 3) if kind == "γ" else slice(0, 2)
    # two names no sum binds, a name and a position: the atom the caller names, in every order of the texts
    for first, second in (("a", "b"), ("b", "a"), ("kopek", "kedi"), ("kedi", "kopek"), (1, "a"), ("a", 1),
                          (2, "a"), ("a", 2)):
        atom = build(first, second)
        assert atom == cls(first, second), (first, second, atom)
        assert atom.index_names[pair] == (str(first), str(second))
    # two positions are constants: their order is the order judgment's, with the sign of the exchange
    assert build(1, 2) == cls(1, 2) and build(2, 1) == Neg(cls(1, 2))
    assert build(3, 2, _E3) == Neg(build(2, 3, _E3))
    # the normal form of two free names is the slot-order pass's (the order judgment, where the atom stands)
    assert simplify(build("b", "a"), _REG) == Neg(build("a", "b"))
    assert normalize_alternating(build("a", "b"), _REG) == build("a", "b")


@_atoms
def test_a_name_a_sum_of_the_site_binds_is_read_by_its_binding_position(kind):
    build, cls = ATOMS[kind]
    for dummy in ("a", "z", "kedi"):
        with in_binder(_sum(dummy, None, FrameIndex(dummy))):
            # the bound name stands first whatever its text, with the sign of the exchange
            assert build(dummy, "m") == cls(dummy, "m")
            assert build("m", dummy) == Neg(cls(dummy, "m"))
            assert build(dummy, 2) == cls(dummy, 2) and build(2, dummy) == Neg(cls(dummy, 2))
            # two names it does not bind stand as written there too
            assert build("q", "p") == cls("q", "p")


@_atoms
def test_a_position_put_for_a_name_stands_where_the_name_stood_unless_the_structure_orders_it(kind):
    build, cls = ATOMS[kind]
    x = FrameIndex("x")
    # the other label is a name no sum binds: as written
    assert substitute(build("b", "x"), x, FrameIndex("2")) == cls("b", 2)
    assert substitute(build("x", "b"), x, FrameIndex("2")) == cls(2, "b")
    # the other label is a position: the constructor's order and sign, and its 0
    assert substitute(build(2, "x"), x, FrameIndex("1")) == Neg(cls(1, 2))
    assert substitute(build("x", 2), x, FrameIndex("1")) == cls(1, 2)
    assert substitute(build("x", 2), x, FrameIndex("2")) == _ZERO
    assert substitute(build("x", "b"), x, FrameIndex("b")) == _ZERO


@_atoms
def test_two_writings_that_differ_only_in_names_are_one_object(kind):
    build, _ = ATOMS[kind]

    def written(outer, inner, free):
        # the statement  Σ_A Σ_C x_{AC}·(x_{CA})⁻¹·x_{AN}·x_{NC}  with its atoms built OUTSIDE the sums
        body = Product(build(outer, inner), _inv(build(inner, outer)), build(outer, free), build(free, inner))
        return _sums(outer, (1,), inner, (2,), body)

    first = written("a", "c", "n")
    for outer, inner in (("c", "a"), ("kopek", "kedi"), ("kedi", "kopek")):
        other = written(outer, inner, "n")
        assert other == first and structural_key(other) == structural_key(first), (outer, inner)
    # the free name too: renaming it is a renaming of the whole object
    renamed = substitute(written("a", "c", "n"), FrameIndex("n"), FrameIndex("pf"))
    assert renamed == written("a", "c", "pf") == written("kedi", "kopek", "pf")


@_names
@_atoms
def test_a_verdict_does_not_follow_the_names(kind, names):
    build, _ = ATOMS[kind]
    outer, inner, third, free = names
    member = repr(build(1, 2))
    # the goal of 10e-B1: one member, x_12; CLOSED under the record about that member
    for lhs, rhs in ((_sums(outer, (1,), inner, (2,), _bb(build(outer, inner))), _sums(outer, (1,), inner, (2,), _ONE)),
                     (_sums(inner, (2,), outer, (1,), _bb(build(outer, inner))), _sums(inner, (2,), outer, (1,), _ONE))):
        for engine, res in _prove(lhs, rhs).items():
            assert res.status == "CLOSED" and res.closes_if == (), (kind, names, engine, res.status, res.reason)
            assert len(_nonzero(res)) == 1 and f"{member} is nonzero" in _nonzero(res)[0], _nonzero(res)
    # names the goal leaves free: a condition on the caller's parameter, in every order of the texts
    conditional = (
        (_bb(build(outer, inner)), _ONE),
        (_bb(build(inner, outer)), _ONE),
        (Product(build(inner, outer), _H, _inv(build(inner, outer))), _H),
        (_sum(inner, (free,), _bb(build(third, inner))), _sum(inner, (free,), _ONE)),
        (_sum(inner, (free,), _bb(build(inner, third))), _sum(inner, (free,), _ONE)),
    )
    for lhs, rhs in conditional:
        for engine, res in _prove(lhs, rhs).items():
            assert res.status == "CLOSED" and res.closes_if == () and _nonzero(res), \
                (kind, names, engine, lhs, res.status, res.reason)
    # the antisymmetry, with free names and under sums: closed with no condition
    for lhs, rhs in ((Sum(build(outer, inner), build(inner, outer)), _ZERO),
                     (_sums(outer, (1,), inner, (2,), Sum(build(outer, inner), build(inner, outer))),
                      _sums(outer, (1,), inner, (2,), _ZERO))):
        for engine, res in _prove(lhs, rhs).items():
            assert res.status == "CLOSED" and _nonzero(res) == [], (kind, names, engine, res.status, res.reason)


def _enumeration(build):
    """The 18 one-sum targets of one coefficient on a rank-3 frame: ``Σ_{c∈R} x·x⁻¹ = Σ 1`` with ``x`` holding the
    position ``k`` and the dummy, ``R`` the positions other than ``k`` — ``(members all plain atoms, lhs, rhs)``."""
    out = []
    for dummy_first in (False, True):
        for k in (1, 2, 3):
            others = [p for p in (1, 2, 3) if p != k]
            for rng in ((others[0],), (others[1],), tuple(others)):
                atom = build("c", k, _E3) if dummy_first else build(k, "c", _E3)
                plain = all((r < k) if dummy_first else (k < r) for r in rng)
                out.append((plain, _sum("c", rng, _bb(atom)), _sum("c", rng, _ONE)))
    return out


@_atoms
def test_a_member_that_is_a_plain_atom_closes_under_its_condition(kind):
    build, _ = ATOMS[kind]
    targets = _enumeration(build)
    assert [plain for plain, _, _ in targets].count(True) == 8
    engine = tangent_engine(registry=_REG)
    for plain, lhs, rhs in targets:
        res = prove(lhs, rhs, engine=engine, registry=_REG)
        if plain:
            assert res.status == "CLOSED" and res.closes_if == () and _nonzero(res), (lhs, res.status, res.reason)
        else:
            # a member with the sign of an exchange (x_21 = −x_12) is a compound base: closes if it is nonzero
            assert res.status == "RESIDUAL" and res.closes_if, (lhs, res.status, res.reason)


# ------------------------------------------------------------------ #
# the sign                                                            #
# ------------------------------------------------------------------ #
#
# The sign of an exchange is the constructor's and the slot-order pass's own writing. Where it lands decides
# whether the base of an inverse is a plain atom or a compound node (``−x`` has an edge), so it must not land
# by accident: a sign a substitution makes over a sign the caller wrote is folded (10e-B2: the member
# ``(−γ^1_{2c})[c := 1]`` is ``γ^1_12``, not ``−(−γ^1_12)``), and a sign over an alternating atom that is the
# base of an integer power leaves the power in the normal form (``(γ^1_{ba})⁻¹`` is ``−(γ^1_{ab})⁻¹``).


@_atoms
def test_a_sign_a_substitution_makes_over_a_sign_is_folded(kind):
    from jacopy.core.binding import instances

    build, cls = ATOMS[kind]
    x = FrameIndex("x")
    assert substitute(Neg(build(2, "x")), x, FrameIndex("1")) == build(1, 2)       # −(−x_12) is x_12
    assert substitute(Neg(build("x", 2)), x, FrameIndex("1")) == Neg(build(1, 2))  # a sign the caller wrote stays
    assert substitute(Product(_F, Neg(build(2, "x"))), x, FrameIndex("1")) == Product(_F, build(1, 2))
    # a sign over a sign the CALLER wrote is the caller's: a substitution that passes through it folds nothing
    twice = Neg(Neg(Product(_F, build("x", 2))))
    assert substitute(twice, x, FrameIndex("1")) == Neg(Neg(Product(_F, build(1, 2))))
    # so does the substitution of an atom for an atom (no label is renamed, no atom's own sign is made)
    assert substitute(Neg(_F), _F, Neg(_H)) == Neg(Neg(_H))
    # the identity of a sum does not see it: the key encoder renames a name by a name, which makes no sign
    assert _sum("c", (1,), Neg(Neg(build("c", 2)))) != _sum("c", (1,), build("c", 2))
    # the members of a sum are read through the substitution
    body = _inv(Neg(build(2, "c")))
    found, complete = instances(_sum("c", (1,), body), 1, 8)
    assert complete and [member for _assignment, member in found] == [_inv(build(1, 2))]


@_names
@_atoms
def test_a_written_sign_over_a_member_is_read_at_the_member(kind, names):
    # Σ_{c∈(2)} (−x_{c1})·(−x_{c1})⁻¹: the member is −(x_21) = −(−x_12) = x_12, a plain atom. The gate records
    # the condition about x_12 (it was "(−(−x_12)) is nonzero", a compound base)
    from jacopy.proof.result import undefined_goal

    build, _ = ATOMS[kind]
    inner = names[1]
    lhs, rhs = _sum(inner, (2,), _bb(Neg(build(inner, 1)))), _sum(inner, (2,), _ONE)
    assert undefined_goal(lhs, rhs, _REG) is None
    for engine, res in _prove(lhs, rhs).items():
        assert res.status != "INVALID" and not any("(-(-" in text for text in _nonzero(res)), (engine, _nonzero(res))
        assert any(f"{build(1, 2)!r} is nonzero" in text for text in _nonzero(res)), (engine, _nonzero(res))


@_atoms
def test_the_sign_of_a_slot_exchange_leaves_an_integer_power(kind):
    from jacopy.core.expr import Rational

    build, _ = ATOMS[kind]
    low, high = build("a", "b"), build("b", "a")
    assert normalize_alternating(_inv(high), _REG) == Neg(_inv(low))
    assert normalize_alternating(_inv(high, -2), _REG) == _inv(low, -2)
    assert normalize_alternating(Power(high, Integer(3)), _REG) == Neg(Power(low, Integer(3)))
    assert normalize_alternating(_inv(low), _REG) == _inv(low)
    # under a sum the bound label stands first: the same rule, read where the power stands
    assert normalize_alternating(_sum("z", None, _inv(build("m", "z"))), _REG) == \
        _sum("z", None, Neg(_inv(build("z", "m"))))
    # the sign over the alternating atom is the exchange whoever wrote it: the constructor's order of two
    # positions (x_21 is −x_12), a caller's own sign
    assert normalize_alternating(_inv(build(2, 1)), _REG) == Neg(_inv(build(1, 2)))
    assert normalize_alternating(_inv(Neg(low)), _REG) == Neg(_inv(low))
    assert normalize_alternating(_inv(Neg(low), -2), _REG) == _inv(low, -2)
    # the law is the INTEGER one: a fractional or a symbolic exponent leaves the power as it is
    assert normalize_alternating(Power(high, Rational(1, 2)), _REG) == Power(Neg(low), Rational(1, 2))
    assert normalize_alternating(Power(high, Rational(-1, 3)), _REG) == Power(Neg(low), Rational(-1, 3))
    assert normalize_alternating(Power(high, _F), _REG) == Power(Neg(low), _F)
    # a sign over anything else is not an exchange: the inverse of the compound base it is written as
    assert normalize_alternating(_inv(Neg(_F)), _REG) == _inv(Neg(_F))
    assert normalize_alternating(_inv(Neg(Product(_F, low))), _REG) == _inv(Neg(Product(_F, low)))


@_names
@_atoms
def test_a_verdict_about_an_exchanged_inverse_does_not_follow_the_names(kind, names):
    build, _ = ATOMS[kind]
    outer, inner, _third, _free = names
    # x_AC·(x_CA)⁻¹ = −1 and its even twin: one of the two writings is out of the pass's order under every
    # name set, and the goal closes under the caller's condition all the same
    for lhs, rhs in ((Product(build(outer, inner), _inv(build(inner, outer))), Neg(_ONE)),
                     (Product(build(inner, outer), _inv(build(outer, inner))), Neg(_ONE)),
                     (Product(_inv(build(outer, inner), -2), Power(build(inner, outer), Integer(2))), _ONE),
                     (Product(_inv(build(inner, outer), -2), Power(build(outer, inner), Integer(2))), _ONE)):
        for engine, res in _prove(lhs, rhs).items():
            assert res.status == "CLOSED" and res.closes_if == () and _nonzero(res), \
                (kind, names, engine, lhs, res.status, res.reason)
    # the false twins: the sign, the value
    for lhs, rhs in ((Product(build(outer, inner), _inv(build(inner, outer))), _ONE),
                     (Product(build(inner, outer), _inv(build(outer, inner))), _ONE),
                     (Product(_inv(build(outer, inner), -2), Power(build(inner, outer), Integer(2))), Neg(_ONE))):
        for engine, res in _prove(lhs, rhs).items():
            assert res.status == "RESIDUAL" and res.closes_if == (), (kind, names, engine, lhs, res.status)


@_names
@_atoms
def test_a_base_that_is_zero_through_an_exchanged_inverse_is_invalid_under_every_name_set(kind, names):
    # (x_CA)⁻¹·x_AC + 1 is 0: the zero judgment's own normal form reads through the exchange (the law is declared
    # domain-preserving), so the inverse of that base is INVALID whichever of the two writings is out of the
    # order under the names at hand — not INVALID under one name set and RESIDUAL under another
    build, _ = ATOMS[kind]
    outer, inner, _third, _free = names
    for first, second in ((outer, inner), (inner, outer)):
        base = Sum(Product(_inv(build(second, first)), build(first, second)), _ONE)
        for lhs, rhs in ((Product(_H, _inv(base)), Product(_H, _inv(base))), (_bb(base), _ONE)):
            for engine, res in _prove(lhs, rhs).items():
                assert res.status == "INVALID", (kind, names, engine, lhs, res.status, res.reason)
    # under two sums the member is ((−x_12)⁻¹·x_12 + 1): there the sign is the constructor's order of two
    # positions, and it leaves the power as the pass's own does — the member is shown zero, the goal is INVALID
    # (not a RESIDUAL whose body the engine then reads as 0·0⁻¹)
    base = Sum(Product(_inv(build(inner, outer)), build(outer, inner)), _ONE)
    lhs, rhs = _sums(outer, (1,), inner, (2,), _bb(base)), _sums(outer, (1,), inner, (2,), _ONE)
    for engine, res in _prove(lhs, rhs).items():
        assert res.status == "INVALID" and "the member " in res.reason, (kind, names, engine, res.status, res.reason)
    closed = Sum(Product(_inv(build(2, 1)), build(1, 2)), _ONE)
    for engine, res in _prove(Product(_H, _inv(closed)), Product(_H, _inv(closed))).items():
        assert res.status == "INVALID", (kind, engine, res.status, res.reason)


# ------------------------------------------------------------------ #
# false twins                                                         #
# ------------------------------------------------------------------ #


def _false_twins(x, cls, names):
    outer, inner, third, free = names
    one, zero = _ONE, _ZERO
    ren = lambda atom, old, new: substitute(atom, FrameIndex(old), FrameIndex(str(new)))  # noqa: E731
    return {
        "the value of the sum": (_sums(outer, (1,), inner, (2,), _bb(x(outer, inner))), _sums(outer, (1,), inner, (2,), zero)),
        "the sign under two sums": (_sums(outer, (1,), inner, (2,), Product(x(outer, inner), _inv(x(inner, outer)))),
                                    _sums(outer, (1,), inner, (2,), one)),
        "the sign, free names": (Product(x(outer, inner), _inv(x(inner, outer))), one),
        "the members on the diagonal": (_sums(outer, (1, 2), inner, (1, 2), _bb(x(outer, inner))),
                                        _sums(outer, (1, 2), inner, (1, 2), one)),
        "the member c = 2, dummy first": (_sum(inner, (1, 2), _bb(x(inner, 2))), _sum(inner, (1, 2), one)),
        "the member c = 2, dummy second": (_sum(inner, (1, 2), _bb(x(2, inner))), _sum(inner, (1, 2), one)),
        "a range that lists the free name, first": (_sum(inner, (free,), _bb(x(free, inner))), _sum(inner, (free,), one)),
        "a range that lists the free name, second": (_sum(inner, (free,), _bb(x(inner, free))), _sum(inner, (free,), one)),
        "a zero base, free names": (Product(_H, _inv(Sum(x(outer, inner), x(inner, outer)))),
                                    Product(_H, _inv(Sum(x(outer, inner), x(inner, outer))))),
        "a zero base under two sums": (_sums(outer, (1,), inner, (2,), _bb(Sum(x(outer, inner), x(inner, outer)))),
                                       _sums(outer, (1,), inner, (2,), one)),
        "a written sign over the member 0": (_sum(inner, (2,), _bb(Neg(x(inner, 2)))), _sum(inner, (2,), one)),
        "the sign of a member, dummy second": (_sum(inner, (1,), x(2, inner)), _sum(inner, (1,), x(1, 2))),
        "the sign of a member, dummy first": (_sum(inner, (1,), x(inner, 2)), _sum(inner, (1,), Neg(x(1, 2)))),
        "a frame of declared rank": (_sums(outer, _E2, inner, _E2, _bb(x(outer, inner))), _sums(outer, _E2, inner, _E2, one)),
        "a renamed atom, first := second": (_bb(ren(x(outer, third), outer, third)), one),
        "a renamed atom, second := first": (Product(_H, _inv(ren(x(outer, third), third, outer))),
                                            Product(_H, _inv(ren(x(outer, third), third, outer)))),
        "a position put for a name": (_sum(inner, (1,), _bb(ren(x(third, inner), third, 1))), _sum(inner, (1,), one)),
        "the exchange, free names": (x(outer, inner), x(inner, outer)),
        "the exchange under two sums": (_sums(outer, (1,), inner, (2,), x(outer, inner)),
                                        _sums(outer, (1,), inner, (2,), x(inner, outer))),
        "the exchange of two positions": (Product(x(1, 2), _inv(x(2, 1))), one),
        "two equal free names": (_bb(x(free, free)), one),
        "two equal free names as a denominator": (Product(_H, _inv(x(free, free))), Product(_H, _inv(x(free, free)))),
        "the class, two equal names": (_bb(cls(outer, outer)), one),
        "the class out of order plus the factory": (_bb(Sum(cls(2, 1), x(1, 2))), one),
        "the class, the member on the diagonal": (_sum(outer, (1, 2), _bb(cls(outer, 1))), _sum(outer, (1, 2), one)),
        "the class, the exchange": (cls(outer, inner), cls(inner, outer)),
    }


_TWIN_TAGS = tuple(_false_twins(ATOMS["γ"][0], ATOMS["γ"][1], NAMES[0]))


@_names
@_atoms
@pytest.mark.parametrize("tag", _TWIN_TAGS)
def test_a_false_twin_closes_in_no_engine_under_no_names(tag, kind, names):
    build, cls = ATOMS[kind]
    lhs, rhs = _false_twins(build, cls, names)[tag]
    for engine, res in _prove(lhs, rhs).items():
        assert res.status != "CLOSED", (tag, kind, names, engine, res.status, _nonzero(res))


@_atoms
@pytest.mark.parametrize("tag", _TWIN_TAGS)
def test_a_false_twin_gets_one_verdict_under_every_name_set(tag, kind):
    build, cls = ATOMS[kind]
    for engine in ENGINES:
        seen = set()
        for names in NAMES:
            lhs, rhs = _false_twins(build, cls, names)[tag]
            res = prove(lhs, rhs, engine=ENGINES[engine](), registry=_REG)
            seen.add((res.status, bool(res.closes_if)))
        assert len(seen) == 1, (tag, kind, engine, sorted(seen))


@_names
@_atoms
def test_two_equal_free_names_are_zero_and_no_denominator(kind, names):
    build, _ = ATOMS[kind]
    free = names[3]
    assert build(free, free) == _ZERO
    for engine, res in _prove(Product(_H, _inv(build(free, free))), Product(_H, _inv(build(free, free)))).items():
        assert res.status == "INVALID", (kind, names, engine, res.status, res.reason)
