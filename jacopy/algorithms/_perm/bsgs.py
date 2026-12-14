"""Stabilizer chains: base, strong generating set, transversals (Schreier-Sims).

Written from the textbook description of the deterministic Schreier-Sims
algorithm (Butler, *Fundamental Algorithms for Permutation Groups*, LNCS
559, 1991): for the base points from the bottom of the chain upward, form
every Schreier generator of the basic orbit, sift it through the levels
below, and whenever a sift leaves a non-identity residue add it to the
strong generating set and restart at the level where it was caught.

The base is PRESCRIBED, not chosen: for the Butler-Portugal double-coset
algorithm the slot group must be stabilised slot by slot in slot order,
so the chain is built on the base ``(0, 1, ..., n)`` of a signed
permutation group on ``n + 2`` points (slots first, then the first sign
point; a group containing ``-identity`` moves the sign points).  Points
with a trivial basic orbit simply have a one-element transversal; nothing
is pruned.  With every point in the base, every non-identity residue is
caught at some level, so no base extension is ever needed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from jacopy.algorithms._perm.arrays import (
    Array,
    compose,
    identity,
    invert,
    is_identity,
    orbit_transversal,
)


@dataclass(frozen=True)
class Level:
    """One level ``G^{(i)}`` of the chain.

    ``point`` is the base point; ``generators`` are the strong generators
    lying in ``G^{(i)}`` (those fixing the earlier base points); and
    ``transversal`` maps every point ``x`` of the basic orbit to an element
    ``u`` of ``G^{(i)}`` with ``u[point] == x``.
    """

    point: int
    generators: tuple[tuple[int, ...], ...]
    transversal: dict[int, Array]

    @property
    def orbit(self) -> tuple[int, ...]:
        return tuple(sorted(self.transversal))


class StabilizerChain:
    """Base and strong generating set of a permutation group on ``m`` points.

    ``base`` is the prescribed base (a sequence of distinct points); the
    chain ``G = G^{(0)} >= G^{(1)} >= ...`` has ``G^{(i)}`` the pointwise
    stabiliser of ``base[:i]``.  If the base does not contain every point
    the group moves, the construction raises ``ValueError`` (this module is
    used only with full bases).
    """

    def __init__(self, m: int, generators: Iterable[Sequence[int]], base: Sequence[int]):
        self.m = m
        self.base = tuple(base)
        if len(set(self.base)) != len(self.base):
            raise ValueError("base points must be distinct")
        gens = []
        for g in generators:
            g = list(g)
            if len(g) != m or sorted(g) != list(range(m)):
                raise ValueError(f"not a permutation of {m} points: {g!r}")
            if not is_identity(g):
                gens.append(g)
        self.levels: list[Level] = _schreier_sims(m, gens, self.base)

    @property
    def degree(self) -> int:
        return self.m

    def strong_generators(self) -> list[Array]:
        """The strong generating set (generators of level 0)."""
        return [list(g) for g in self.levels[0].generators] if self.levels else []

    def order(self) -> int:
        n = 1
        for level in self.levels:
            n *= len(level.transversal)
        return n

    def sift(self, g: Sequence[int], start: int = 0) -> tuple[Array, int]:
        """Sift ``g`` through levels ``start, start + 1, ...``.

        Returns ``(residue, level)``: the residue after stripping and the
        index of the level at which the sift stopped (``len(levels)`` when
        it went all the way through).  ``g`` is in the group iff it goes
        all the way through with the identity residue.
        """
        h = list(g)
        for i in range(start, len(self.levels)):
            level = self.levels[i]
            x = h[level.point]
            u = level.transversal.get(x)
            if u is None:
                return h, i
            h = compose(invert(u), h)
        return h, len(self.levels)

    def __contains__(self, g: Sequence[int]) -> bool:
        if len(g) != self.m:
            return False
        h, i = self.sift(g)
        return i == len(self.levels) and is_identity(h)

    def elements(self) -> Iterable[Array]:
        """Every group element (product of one transversal element per level)."""
        result = [identity(self.m)]
        for level in reversed(self.levels):
            result = [compose(u, r) for u in level.transversal.values() for r in result]
        return result


def _fixes_prefix(g: Sequence[int], base: Sequence[int], k: int) -> bool:
    return all(g[b] == b for b in base[:k])


def _schreier_sims(m: int, gens: list[Array], base: Sequence[int]) -> list[Level]:
    k = len(base)
    sgs: list[Array] = list(gens)
    for g in sgs:
        if all(g[b] == b for b in base):
            raise ValueError("base does not contain a point moved by every generator")
    transversals: list[dict[int, Array] | None] = [None] * k
    level_gens: list[list[Array]] = [[] for _ in range(k)]

    def sift_from(h: Array, start: int) -> tuple[Array, int]:
        for i in range(start, k):
            trans = transversals[i]
            assert trans is not None
            x = h[base[i]]
            u = trans.get(x)
            if u is None:
                return h, i
            h = compose(invert(u), h)
        return h, k

    i = k - 1
    while i >= 0:
        gens_i = [g for g in sgs if _fixes_prefix(g, base, i)]
        level_gens[i] = gens_i
        trans = orbit_transversal(m, gens_i, base[i])
        transversals[i] = trans
        caught = None
        for x, u_x in list(trans.items()):
            for s in gens_i:
                # Schreier generator u_{s(x)}^{-1} * s * u_x fixes base[i]
                sg = compose(invert(trans[s[x]]), compose(s, u_x))
                if is_identity(sg):
                    continue
                h, j = sift_from(sg, i + 1)
                if j < k and not is_identity(h):
                    sgs.append(h)
                    caught = j
                    break
                if j == k and not is_identity(h):
                    # cannot happen with a full base: h would fix every point
                    raise ValueError("sift residue fixes the whole base")
            if caught is not None:
                break
        if caught is not None:
            i = caught
            continue
        i -= 1

    levels = []
    for i in range(k):
        trans = transversals[i]
        assert trans is not None
        levels.append(Level(base[i], tuple(tuple(g) for g in level_gens[i]), trans))
    return levels
