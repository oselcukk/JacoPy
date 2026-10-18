"""Index canonicalization under slot and dummy symmetries (Butler-Portugal).

Pure Python, standard library only: no SymPy or other third-party import
at runtime (``tests/test_perm_canon.py`` checks this).  The JacoPy
expression layer is not referenced here either; binding ``Expr`` nodes to
this kernel is the job of the canonicalizer (J-512 (a)-(c)); this module
is J-512 (d).

Contract
========

A tensor-like object has ``n`` index *slots* holding index *labels*
(any hashable objects, for example strings or JacoPy index symbols).
Two kinds of symmetry are declared:

* **slot symmetries** -- a group ``S`` of signed permutations of the slots,
  given by generators :class:`SlotSymmetry` (``perm``, ``sign``) meaning
  ``T(i_0, ..., i_{n-1}) == sign * T(i_{perm[0]}, ..., i_{perm[n-1]})``
  (``perm`` and its inverse generate the same group, so the direction
  does not matter; the sign does);

* **dummy symmetries** -- contracted pairs of labels ``(up, down)``,
  grouped by index type in :class:`DummySet` objects.  A contraction may
  be renamed (the pair ``(a, a')`` exchanged with another pair ``(b, b')``
  of the same set, simultaneously in both slots) and, when the set has a
  ``metric``, its two members may be exchanged: ``metric=+1`` for a
  symmetric metric (no sign), ``metric=-1`` for an antisymmetric one
  (sign ``-1``), ``metric=None`` when no such exchange exists (an upper
  label stays upper).

:func:`canonicalize_indices` returns the canonical representative of the
index sequence: the lexicographically least sequence of label *ranks*
reachable by the two symmetries, together with the sign relating the two,
or the zero result when a symmetry maps the tensor to minus itself.

Label order.  Ranks are assigned to labels as: free labels first, in the
order of the ``free`` argument (or, when it is ``None``, their sorted
order -- labels must then be mutually comparable); then the dummy sets in
the order given, each pair in the order given, ``up`` before ``down``.
Consequently the canonical form moves free labels to the earliest slots
the slot symmetry allows, and names the contractions with the first pairs
of each set in order of appearance.  The caller fixes the naming policy
through the order of ``free`` and of the pairs; the result does not depend
on how the input happened to be named within that policy
(``canonicalize_indices`` of two inputs that differ by a dummy renaming
or by a declared symmetry agree in indices, and their signs differ by the
sign of the symmetry).

Sign convention.  With ``r = canonicalize_indices(indices, ...)``:
``T(indices) == r.sign * T(r.indices)``; ``r.sign == 0`` (and
``r.indices is None``) means ``T(indices) == 0`` by symmetry.
Canonical input is a fixed point: ``canonicalize_indices(r.indices, ...)``
returns ``r.indices`` with sign ``+1``.

Validation.  Every label must occur exactly once in ``indices``; both
members of every dummy pair must occur; a label may not be both free and
dummy, nor in two pairs; ``len(indices)`` must equal the slot count of
the slot group.  Violations raise :class:`jacopy.errors.JacoPyValueError`
(or :class:`~jacopy.errors.JacoPyTypeError` for wrong types: unhashable
labels, non-iterable ``dummies``, ``bool`` where an int sign or metric is
expected).

Resource budget.  The double-coset search keeps a table of partial
solutions.  Entries that differ only by a symmetry of the not yet fixed
slots are merged (least element of the right coset; see
``_perm/double_coset.py``), which keeps products of large fully
(anti)symmetric blocks with many contractions small: measured peaks at
20 slots with 10 contractions are at most the slot count (``eps eps``
fully contracted with any metric, symmetric/antisymmetric 20-tensors,
``R^5``, commuting 4-forms and symmetric 2-tensors, random pairs of
signed generators: 4-52 candidate entries per step).  No family is known
to grow beyond that, but the table is in general the set of reduced
double-coset elements sharing the fixed prefix, so ``table_budget``
(default :data:`DEFAULT_TABLE_BUDGET` candidate entries per slot step)
remains as a safety net: exceeding it raises
:class:`~jacopy.errors.JacoPyValueError` naming the limit instead of
running away.  Pass a larger int to raise it, or ``None`` to disable.

Sources
=======

* G. Butler, *Fundamental Algorithms for Permutation Groups*, Lecture
  Notes in Computer Science 559, Springer, 1991 (Schreier-Sims; base and
  strong generating set).
* L. R. U. Manssur, R. Portugal and B. F. Svaiter, "Group-theoretic
  approach for symbolic tensor manipulation", *Int. J. Mod. Phys. C* 13
  (2002) 859-879, doi:10.1142/S0129183102004571 (double coset ``D g S``,
  dummy-index group, the canonicalization algorithm).
* J. M. Martin-Garcia, "xPerm: fast index canonicalization for tensor
  computer algebra", *Comput. Phys. Commun.* 179 (2008) 597-603,
  doi:10.1016/j.cpc.2008.05.009 (the two extra points carrying the sign).
* SymPy (BSD), ``sympy/combinatorics/tensor_can.py`` (read for the
  conventions and the variant of the algorithm; see
  ``jacopy/algorithms/_perm/double_coset.py``).  SymPy is used only by
  the tests, as an independent oracle.  Two differences to keep in mind
  when comparing: SymPy's ``double_coset_can_rep`` never stabilises the
  sign points, so it does not notice a slot group containing
  ``-identity`` (every such tensor is zero; this kernel reports it, and
  the tests check those cases by brute force instead); and SymPy's
  ``canonicalize`` front door orders free indices by their slot positions
  (``canonical_free``), which is not the lexicographic order on the slot
  sequence used here and by ``double_coset_can_rep``.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

from jacopy.algorithms._perm.arrays import sign_of, signed
from jacopy.algorithms._perm.bsgs import StabilizerChain
from jacopy.algorithms._perm.double_coset import (
    DummyRanks,
    double_coset_min_rep,
    dummy_generators,
)
from jacopy.errors import JacoPyTypeError, JacoPyValueError

__all__ = [
    "DEFAULT_TABLE_BUDGET",
    "CanonicalForm",
    "DummySet",
    "SlotGroup",
    "SlotSymmetry",
    "antisymmetric_slots",
    "block_exchange",
    "canonicalize_indices",
    "symmetric_slots",
]


#: default bound on the candidate table of one slot step (see module docstring)
DEFAULT_TABLE_BUDGET = 100_000


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _hashable(label: object, what: str) -> None:
    try:
        hash(label)
    except TypeError:
        raise JacoPyTypeError(f"{what} must be hashable, got {label!r}") from None


@dataclass(frozen=True)
class SlotSymmetry:
    """A generator of the slot symmetry group: ``T(i) == sign * T(i o perm)``."""

    perm: tuple[int, ...]
    sign: int = 1

    def __post_init__(self) -> None:
        perm = _items(self.perm, "perm")
        object.__setattr__(self, "perm", perm)
        if not all(_is_int(x) for x in perm):
            raise JacoPyTypeError(f"perm entries must be ints, got {perm!r}")
        if sorted(perm) != list(range(len(perm))):
            raise JacoPyValueError(f"not a permutation of the slots: {perm!r}")
        if not _is_int(self.sign):
            raise JacoPyTypeError(f"sign must be an int (+1 or -1), got {self.sign!r}")
        if self.sign not in (1, -1):
            raise JacoPyValueError(f"sign must be +1 or -1, got {self.sign!r}")

    @property
    def slots(self) -> int:
        return len(self.perm)


def _slot_count(n: object) -> int:
    if not _is_int(n) or n < 0:
        raise JacoPyTypeError(f"slot count must be a non-negative int, got {n!r}")
    return n


def _items(value: object, what: str) -> tuple:
    """``tuple(value)`` for a non-string iterable, else a JacoPy type error."""
    if isinstance(value, (str, bytes)):
        raise JacoPyTypeError(f"{what} must be an iterable (not a string), got {value!r}")
    try:
        return tuple(value)
    except TypeError:
        raise JacoPyTypeError(f"{what} must be an iterable, got {value!r}") from None


def _slot_list(n: int, slots: object, what: str) -> list[int]:
    """Distinct slot indices in ``range(n)``."""
    items = _items(slots, what)
    for x in items:
        if not _is_int(x):
            raise JacoPyTypeError(f"{what} must contain ints, got {x!r}")
        if not 0 <= x < n:
            raise JacoPyValueError(f"{what} must be slots in range({n}), got {x!r}")
    if len(set(items)) != len(items):
        raise JacoPyValueError(f"{what} must be distinct, got {items!r}")
    return list(items)


def symmetric_slots(n: int, slots: Sequence[int]) -> list[SlotSymmetry]:
    """Generators making the given ``slots`` (of ``n``) fully symmetric."""
    return _adjacent_transpositions(n, slots, 1)


def antisymmetric_slots(n: int, slots: Sequence[int]) -> list[SlotSymmetry]:
    """Generators making the given ``slots`` (of ``n``) fully antisymmetric."""
    return _adjacent_transpositions(n, slots, -1)


def block_exchange(n: int, block_a: Sequence[int], block_b: Sequence[int], sign: int = 1) -> SlotSymmetry:
    """The generator exchanging two equally long slot blocks position-wise.

    ``T(..., a_0, ..., a_k, ..., b_0, ..., b_k, ...) == sign * T(..., b_0, ...)``:
    pair symmetry of the Riemann tensor (``block_exchange(4, (0, 1), (2, 3))``),
    (anti)commuting identical factors of a product.
    """
    n = _slot_count(n)
    block_a = _slot_list(n, block_a, "block_a")
    block_b = _slot_list(n, block_b, "block_b")
    if len(block_a) != len(block_b):
        raise JacoPyValueError("blocks must have the same length")
    if set(block_a) & set(block_b):
        raise JacoPyValueError("blocks must be disjoint")
    perm = list(range(n))
    for a, b in zip(block_a, block_b):
        perm[a], perm[b] = b, a
    return SlotSymmetry(tuple(perm), sign)


def _adjacent_transpositions(n: int, slots: Sequence[int], sign: int) -> list[SlotSymmetry]:
    n = _slot_count(n)
    slots = _slot_list(n, slots, "slots")
    gens = []
    for a, b in zip(slots, slots[1:]):
        perm = list(range(n))
        perm[a], perm[b] = b, a
        gens.append(SlotSymmetry(tuple(perm), sign))
    return gens


class SlotGroup:
    """The slot symmetry group of an ``n``-slot object, with its stabilizer chain.

    Build once per node family and reuse: the Schreier-Sims chain is the
    expensive part and is cached on the instance.
    """

    def __init__(self, n: int, generators: Iterable[SlotSymmetry] = ()):
        n = _slot_count(n)
        gens = _items(generators, "slot generators")
        for g in gens:
            if not isinstance(g, SlotSymmetry):
                raise JacoPyTypeError(f"slot generators must be SlotSymmetry, got {type(g).__name__}")
            if g.slots != n:
                raise JacoPyValueError(f"generator on {g.slots} slots given for a {n}-slot group")
        self.n = n
        self.generators = gens

    @cached_property
    def chain(self) -> StabilizerChain:
        arrays = [signed(g.perm, g.sign) for g in self.generators]
        return StabilizerChain(self.n + 2, arrays, range(self.n + 1))

    def order(self) -> int:
        """Number of signed slot permutations (``2 * |S|`` when ``-1`` is in the group)."""
        return self.chain.order()

    def contains(self, symmetry: SlotSymmetry) -> bool:
        """Whether the signed slot permutation lies in the generated group."""
        if symmetry.slots != self.n:
            return False
        return signed(symmetry.perm, symmetry.sign) in self.chain

    @property
    def is_zero(self) -> bool:
        """``-identity`` is in the group: every object with this symmetry vanishes."""
        return self.n >= 0 and len(self.chain.levels[self.n].transversal) == 2

    def __repr__(self) -> str:
        return f"SlotGroup(n={self.n}, generators={len(self.generators)})"


@dataclass(frozen=True)
class DummySet:
    """Contracted label pairs ``(up, down)`` of one index type.

    ``metric``: ``None`` (no member exchange), ``+1`` (symmetric metric)
    or ``-1`` (antisymmetric metric).
    """

    pairs: tuple[tuple[Hashable, Hashable], ...]
    metric: int | None = None

    def __post_init__(self) -> None:
        raw = tuple(_items(pair, "a dummy pair") for pair in _items(self.pairs, "pairs"))
        for pair in raw:
            if len(pair) != 2:
                raise JacoPyValueError(f"a dummy pair has exactly two labels (up, down), got {pair!r}")
            for label in pair:
                _hashable(label, "dummy labels")
        pairs = tuple((up, down) for up, down in raw)
        object.__setattr__(self, "pairs", pairs)
        if self.metric is not None and not _is_int(self.metric):
            raise JacoPyTypeError(f"metric must be None, +1 or -1, got {self.metric!r}")
        if self.metric not in (None, 1, -1):
            raise JacoPyValueError(f"metric must be None, +1 or -1, got {self.metric!r}")
        for up, down in pairs:
            if up == down:
                raise JacoPyValueError(f"a dummy pair needs two distinct labels, got {up!r} twice")


@dataclass(frozen=True)
class CanonicalForm:
    """Result of :func:`canonicalize_indices`: ``T(input) == sign * T(indices)``.

    ``sign == 0`` and ``indices is None`` when the tensor vanishes by
    symmetry.
    """

    indices: tuple[Hashable, ...] | None
    sign: int

    @property
    def is_zero(self) -> bool:
        return self.sign == 0


ZERO = CanonicalForm(None, 0)


def canonicalize_indices(
    indices: Sequence[Hashable],
    slot_group: SlotGroup | Iterable[SlotSymmetry],
    dummies: Iterable[DummySet] = (),
    free: Sequence[Hashable] | None = None,
    table_budget: int | None = DEFAULT_TABLE_BUDGET,
) -> CanonicalForm:
    """Canonical index sequence under slot and dummy symmetries.

    See the module docstring for the contract.  ``slot_group`` may be a
    prebuilt :class:`SlotGroup` (preferred: it caches the stabilizer chain)
    or an iterable of :class:`SlotSymmetry` generators.  ``table_budget``
    bounds the search (module docstring, "Resource budget").
    """
    labels = _items(indices, "indices")
    n = len(labels)
    if not isinstance(slot_group, SlotGroup):
        slot_group = SlotGroup(n, slot_group)
    if slot_group.n != n:
        raise JacoPyValueError(f"{n} indices given for a {slot_group.n}-slot symmetry group")
    sets = _items(dummies, "dummies")
    for ds in sets:
        if not isinstance(ds, DummySet):
            raise JacoPyTypeError(f"dummies must be DummySet objects, got {type(ds).__name__}")
    if table_budget is not None:
        if not _is_int(table_budget):
            raise JacoPyTypeError(f"table_budget must be an int or None, got {table_budget!r}")
        if table_budget < 1:
            raise JacoPyValueError(f"table_budget must be positive, got {table_budget!r}")

    position = {}
    for slot, label in enumerate(labels):
        _hashable(label, "index labels")
        if label in position:
            raise JacoPyValueError(f"index label {label!r} occurs more than once")
        position[label] = slot

    dummy_labels: set = set()
    for ds in sets:
        for pair in ds.pairs:
            for label in pair:
                if label not in position:
                    raise JacoPyValueError(f"dummy label {label!r} does not occur in the indices")
                if label in dummy_labels:
                    raise JacoPyValueError(f"dummy label {label!r} occurs in two pairs")
                dummy_labels.add(label)

    free_labels = [label for label in labels if label not in dummy_labels]
    if free is None:
        try:
            free_order = sorted(free_labels)
        except TypeError:
            raise JacoPyTypeError(
                "free labels are not mutually comparable; pass their order as `free`"
            ) from None
    else:
        free_order = list(_items(free, "`free`"))
        for label in free_order:
            _hashable(label, "`free` labels")
        if len(set(free_order)) != len(free_order):
            raise JacoPyValueError("`free` lists a label twice")
        if set(free_order) != set(free_labels):
            missing = sorted(map(repr, set(free_labels) - set(free_order)))
            extra = sorted(map(repr, set(free_order) - set(free_labels)))
            raise JacoPyValueError(
                f"`free` must list exactly the non-dummy labels; missing {missing}, extra {extra}"
            )

    # ranks: free labels, then every dummy set pair by pair (up, down)
    order: list[Hashable] = list(free_order)
    rank_groups: list[DummyRanks] = []
    for ds in sets:
        pairs = []
        for up, down in ds.pairs:
            pairs.append((len(order), len(order) + 1))
            order.extend((up, down))
        rank_groups.append(DummyRanks(tuple(pairs), ds.metric))
    rank = {label: r for r, label in enumerate(order)}
    g = signed([rank[label] for label in labels], 1)

    h = double_coset_min_rep(n, slot_group.chain, rank_groups, g, table_budget=table_budget)
    if h is None:
        return ZERO
    return CanonicalForm(tuple(order[r] for r in h[:n]), sign_of(h))


def dummy_group_generators(n: int, dummies: Sequence[DummyRanks]) -> list[list[int]]:
    """Generators of the dummy group on ranks (exposed for tests and tools)."""
    return dummy_generators(n, dummies)
