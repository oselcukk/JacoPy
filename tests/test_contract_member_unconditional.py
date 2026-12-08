"""The public membership answer never drops its requirement (K-SAG F26 core round, finding mk-36).

``jacopy.core.index.member`` answered ``"in"`` for a position beyond the base of a frame whose rank is not
declared (``member(5, e)``) and for a free name (``member('a', e)``): ``_member`` returns that "in" together
with the requirement it rests on ("the rank is at least 5", the free-index convention), and the public answer
dropped it. No caller read ``== IN`` (they ask ``== OUT``, or go through ``holds``, which records the requirement),
so nothing closed on it; a future caller reading ``== IN`` would have closed on a condition it never saw.

* ``member`` is ``"in"`` only when the membership rests on no requirement; an "in" under a requirement is
  ``"unknown"``. ``"out"`` is unchanged. ``holds`` still answers the conditional question and records it.
* Every caller of ``member`` in the library keeps its answer (they read ``== OUT``).
"""

from __future__ import annotations

import pytest

from jacopy.central.objects import Bundle
from jacopy.central.objects.frame import frame
from jacopy.core.index import EMPTY_SCOPE, IN, OUT, UNKNOWN, _member, index_label, member


@pytest.fixture()
def frames():
    return frame("e"), frame("f", bundle=Bundle("B", dim=3))


@pytest.mark.parametrize("lab", [5, 2, "a"])
def test_an_in_under_a_requirement_is_not_in(frames, lab):
    e, _ = frames
    L = index_label(lab)
    verdict, rests_on = _member(L, EMPTY_SCOPE, e, EMPTY_SCOPE)
    assert verdict == IN and rests_on  # the judgment's own answer: in, under a requirement
    assert member(L, e, EMPTY_SCOPE) == UNKNOWN


def test_an_unconditional_in_stays_in(frames):
    e, f3 = frames
    assert member(index_label(1), e, EMPTY_SCOPE) == IN  # the base: every frame has it (rank ≥ 1)
    assert member(index_label(2), f3, EMPTY_SCOPE) == IN  # declared rank 3
    assert member(index_label(2), (1, 2, 7), EMPTY_SCOPE) == IN  # an explicit range that lists it


def test_out_is_unchanged(frames):
    e, f3 = frames
    assert member(index_label(5), f3, EMPTY_SCOPE) == OUT
    assert member(index_label(0), e, EMPTY_SCOPE) == OUT  # below the base
    assert member(index_label(5), (1, 2, 7), EMPTY_SCOPE) == OUT


def test_no_caller_closes_on_a_dropped_requirement(frames):
    # a caller that reads ``== IN`` for a position the frame of undeclared rank may not have gets no "yes"
    e, _ = frames
    for k in range(2, 12):
        assert member(index_label(k), e, EMPTY_SCOPE) != IN
