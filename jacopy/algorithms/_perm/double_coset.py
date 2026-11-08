"""Butler-Portugal double-coset minimal representative with dummy symmetry.

Setting (Manssur, Portugal and Svaiter, 2002).  A tensor with ``n`` index
slots and a fixed ordering of its index names is a signed permutation
``g`` on ``n + 2`` points: ``g[slot]`` is the rank of the name in that
slot and the last two points carry the sign.  Slot symmetries form a
group ``S`` acting on the right (``g -> g * s``), dummy-index symmetries
(renaming a contracted pair, exchanging its two members when a metric
allows it) form a group ``D`` acting on the left (``g -> d * g``).  The
tensors equal to the given one up to sign are exactly the double coset
``D g S``; the canonical form is its lexicographically least element (on
the ``n`` slot entries), and the tensor is zero iff ``D g S`` contains
some ``h`` together with ``-h``.

Algorithm.  Slot by slot, the least rank ``p_i`` that any element of the
double coset can carry in slot ``i`` is found, and the table of partial
solutions ``(s, d, h = d g s)`` with ``h[j] == p_j`` for ``j < i`` is
extended by one slot using a transversal of the orbit of slot ``i`` in the
slot stabiliser ``S_{0..i-1}`` and a transversal of the orbit of ``p_i`` in
the dummy stabiliser ``D_{p_0..p_{i-1}}``.  Entries with equal ``h`` are
merged; entries equal up to sign prove the tensor zero.  This is the
variant described in the docstring of SymPy's
``sympy.combinatorics.tensor_can.double_coset_can_rep`` (least element
instead of the paper's representative, equal ``h`` merged); the code here
was written from that description and from the paper, not copied, with the
dummy stabiliser and its orbits computed from explicit generators instead
of by case analysis.  SymPy is BSD licensed (Copyright (c) 2006-2023 SymPy
Development Team).

The slot chain must be stabilised in slot order with every slot a base
point (``StabilizerChain`` with base ``0, 1, ..., n``): at step ``i`` the
generators of level ``i`` must generate the full pointwise stabiliser of
slots ``0..i-1``, otherwise the orbit of slot ``i`` is too small and a
smaller ``p_i`` can be missed (SymPy's "minimal base" requirement).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from jacopy.algorithms._perm.arrays import (
    Array,
    compose,
    identity,
    invert,
    orbit_minima,
    orbit_transversal,
    signed,
)
from jacopy.algorithms._perm.bsgs import StabilizerChain
from jacopy.errors import JacoPyValueError


@dataclass(frozen=True)
class DummyRanks:
    """Contracted pairs of ranks ``(up, down)`` sharing one metric symmetry.

    ``metric`` is ``None`` (no exchange of the two members of a pair),
    ``+1`` (exchange allowed, no sign) or ``-1`` (exchange with a sign).
    """

    pairs: tuple[tuple[int, int], ...]
    metric: int | None


def dummy_generators(n: int, groups: Sequence[DummyRanks]) -> list[Array]:
    """Generators of the dummy group ``D`` on ``n + 2`` points.

    For each group: the member exchange of every pair (when the metric
    allows it, with its sign) and the renaming of consecutive pairs.
    """
    gens: list[Array] = []
    base = list(range(n))
    for group in groups:
        pairs = group.pairs
        if group.metric is not None:
            for up, down in pairs:
                a = base[:]
                a[up], a[down] = down, up
                gens.append(signed(a, group.metric))
        for (u1, d1), (u2, d2) in zip(pairs, pairs[1:]):
            a = base[:]
            a[u1], a[d1], a[u2], a[d2] = u2, d2, u1, d1
            gens.append(signed(a, 1))
    return gens


def _without_rank(groups: Sequence[DummyRanks], rank: int) -> list[DummyRanks]:
    """The dummy groups with the pair containing ``rank`` removed.

    The pointwise stabiliser of ``rank`` in ``D`` is the dummy group of the
    remaining pairs: a pair whose member is fixed can neither be renamed
    nor have its members exchanged, so its partner is fixed too.
    """
    out = []
    for group in groups:
        pairs = tuple(p for p in group.pairs if rank not in p)
        out.append(DummyRanks(pairs, group.metric))
    return out


def right_coset_min(
    h: Sequence[int], s: Sequence[int], slot_chain: StabilizerChain, start: int, n: int
) -> tuple[Array, Array]:
    """Least element of the right coset ``h * S_start`` and the matching ``s``.

    ``S_start`` is the pointwise stabiliser of slots ``0 .. start-1``
    (level ``start`` of the chain).  Returns ``(s * t, h * t)`` for the
    ``t`` in ``S_start`` that makes the slot sequence of ``h * t``
    lexicographically least.  Greedy slot by slot: at slot ``j`` the
    reachable values are ``(h * t)[x]`` for ``x`` in the basic orbit of
    ``j`` under ``S_{0..j-1}`` (one transversal element per ``x``), and the
    choice at ``j`` cannot change slots before ``j``, so the slot-wise
    minimum is the lexicographic minimum.  Distinct ``x`` give distinct
    values, so the minimum is unique on the slot part; its sign is that of
    the product (``-identity`` in ``S`` is excluded by the caller).
    """
    hs = list(h)
    ss = list(s)
    for j in range(start, n):
        transversal = slot_chain.levels[j].transversal
        if len(transversal) == 1:
            continue
        best = min(transversal, key=hs.__getitem__)
        if best != j:
            u = transversal[best]
            hs = compose(hs, u)
            ss = compose(ss, u)
    return ss, hs


def double_coset_min_rep(
    n: int,
    slot_chain: StabilizerChain,
    dummies: Sequence[DummyRanks],
    g: Sequence[int],
    table_budget: int | None = None,
    stats: dict | None = None,
    reduce_cosets: bool = True,
) -> Array | None:
    """Least element of ``D g S`` on the slot entries, or ``None`` if zero.

    ``slot_chain`` must be built on base ``(0, 1, ..., n)`` over ``n + 2``
    points; ``g`` is a signed permutation of ``n + 2`` points.

    Table reduction.  After slot ``i`` an entry ``(s, d, h)`` stands for
    the set ``D_i h S_i`` of double-coset elements it can still produce
    (``D_i``, ``S_i`` the stabilisers of the fixed ranks and slots), and
    that set depends only on the right coset ``h S_i``.  With
    ``reduce_cosets`` (the default) every entry is replaced by the least
    element of its coset (:func:`right_coset_min`) before equal entries
    are merged, so entries that differ only by a symmetry of the remaining
    slots collapse to one.  This is what keeps products of large fully
    (anti)symmetric blocks with many contractions polynomial: without it
    the table holds every ordering of the not yet fixed slots of such a
    block (``k!`` entries for a ``k``-slot block; ``2 * 9!`` for
    ``eps_{a1..a9} eps^{a1..a9}``).  Two entries with equal reduced slot
    sequences and opposite signs put ``h`` and ``-h`` in the same double
    coset, so the tensor is zero.  ``reduce_cosets=False`` is the plain
    variant (equal ``h`` merged only), kept for the differential test; the
    two give identical results.

    ``table_budget`` bounds the number of candidate entries produced in one
    slot step (before reduction); exceeding it raises
    :class:`jacopy.errors.JacoPyValueError` naming the limit.  Reduction
    removes the block-symmetry blow-up, but the table is still the set of
    (reduced) double-coset elements sharing the fixed prefix, and for
    irregular slot groups (arbitrary signed generators) it can grow
    combinatorially; the budget turns such a runaway into an error.
    ``stats`` (when given) receives ``peak_candidates`` and ``peak_table``.
    """
    m = n + 2
    peak_candidates = peak_table = 1
    if not isinstance(slot_chain, StabilizerChain):  # a permutation group's chain (its point count, no grading)
        raise TypeError(f"slot_chain must be a StabilizerChain, not {type(slot_chain).__name__}")
    if slot_chain.degree != m or tuple(slot_chain.base) != tuple(range(n + 1)):
        raise ValueError("slot chain must have base 0..n on n + 2 points")
    g = list(g)
    ident = identity(m)
    if stats is not None:
        stats["peak_candidates"] = stats["peak_table"] = 1
    # the slot group contains -identity: every tensor with this symmetry is zero
    if len(slot_chain.levels[n].transversal) == 2:
        return None
    # table of partial solutions (s, d, h) with h = d * g * s
    table: list[tuple[Array, Array, Array]] = [(ident, ident, g)]
    groups = list(dummies)
    for i in range(n):
        level = slot_chain.levels[i]
        slot_orbit = level.orbit
        slot_trans = level.transversal
        dgens = dummy_generators(n, groups)
        minima = orbit_minima(m, dgens)
        # least rank reachable in slot i
        p_i = min(minima[h[x]] for _, _, h in table for x in slot_orbit)
        # elements v of the current D with v[y] == p_i, for every y in the orbit of p_i
        to_p = {y: invert(u) for y, u in orbit_transversal(m, dgens, p_i).items()}
        new_table: list[tuple[Array, Array, Array]] = []
        for s, d, h in table:
            dg = compose(d, g)
            for x in slot_orbit:
                if minima[h[x]] != p_i:
                    continue
                # s1 = s * u with u[i] == x, so s1[i] == s[x] == j
                j = s[x]
                v = to_p.get(dg[j])
                if v is None:
                    continue
                s1 = compose(s, slot_trans[x])
                d1 = compose(v, d)
                h1 = compose(d1, compose(g, s1))
                new_table.append((s1, d1, h1))
                if table_budget is not None and len(new_table) > table_budget:
                    pairs = sum(len(group.pairs) for group in dummies)
                    raise JacoPyValueError(
                        f"index canonicalization exceeded table_budget={table_budget} candidate "
                        f"entries at slot {i} of {n} ({pairs} dummy pairs): the slot symmetry is "
                        f"too irregular for this budget; pass a larger table_budget (or None to "
                        f"disable the bound)"
                    )
        peak_candidates = max(peak_candidates, len(new_table))
        if reduce_cosets:
            # least element of each right coset h * S_{i+1}; d is unchanged
            reduced = []
            for s1, d1, h1 in new_table:
                s2, h2 = right_coset_min(h1, s1, slot_chain, i + 1, n)
                reduced.append((s2, d1, h2))
            new_table = reduced
        # merge equal h; equal up to sign means the tensor vanishes
        new_table.sort(key=lambda entry: entry[2])
        table = []
        previous: Array | None = None
        for entry in new_table:
            h = entry[2]
            if previous is not None and previous[:n] == h[:n]:
                if previous[n] != h[n]:
                    if stats is not None:
                        stats["peak_candidates"] = peak_candidates
                        stats["peak_table"] = peak_table
                    return None
                continue
            table.append(entry)
            previous = h
        peak_table = max(peak_table, len(table))
        groups = _without_rank(groups, p_i)
    if stats is not None:
        stats["peak_candidates"] = peak_candidates
        stats["peak_table"] = peak_table
    if len(table) != 1:  # pragma: no cover - every slot is fixed by now
        raise AssertionError("double coset table did not collapse")
    return table[0][2]
