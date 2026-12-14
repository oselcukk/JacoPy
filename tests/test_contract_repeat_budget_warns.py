"""The copy-permutation limit of the slot canonicalization is not silent (K-SAG F26 core round, mk-A6).

The general path of ``jacopy.algorithms.symmetry_canon`` tries every permutation of the copies of a repeated item
(at most ``REPEAT_BUDGET`` = 5040). Beyond it the node is left as it is — and the call returned ``None`` without a
word, while the table budget's overflow (the same "no canonical form, no equality concluded" outcome) is reported
with a ``RuntimeWarning`` ("slot canonicalization skipped: …"). Eight copies of one item (8! = 40320) were left
uncanonicalized silently.

* Beyond ``REPEAT_BUDGET`` the node is still left as it is (``None``), and a ``RuntimeWarning`` of the table
  budget's form names the number of copy permutations and the limit.
* At or below the limit nothing changes: no warning, a canonical form.
"""

from __future__ import annotations

import warnings

import pytest

import jacopy as j
from jacopy.algorithms import symmetry_canon as SC
from jacopy.core.symmetry import SlotSymmetry


def _no_generators(n):
    return SlotSymmetry("group", n, generators=())


@pytest.fixture()
def f():
    reg = j.PropertyRegistry()
    (f,) = j.functions("f", registry=reg)
    return f


def test_eight_copies_warn_and_stay(f):
    assert SC.REPEAT_BUDGET == 5040
    with pytest.warns(RuntimeWarning, match=r"^slot canonicalization skipped: .*40320.*REPEAT_BUDGET = 5040"):
        out = SC._general([f] * 8, _no_generators(8))
    assert out is None


def test_two_repeated_items_over_the_limit_warn(f):
    reg = j.PropertyRegistry()
    (h,) = j.functions("h", registry=reg)
    # 6! · 4! = 17280 > 5040
    with pytest.warns(RuntimeWarning, match="17280"):
        assert SC._general([f] * 6 + [h] * 4, _no_generators(10)) is None


@pytest.mark.parametrize("n", [2, 6, 7])
def test_within_the_limit_no_warning(f, n):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = SC._general([f] * n, _no_generators(n))
    assert out is not None and out[0] == 1 and len(out[1]) == n
