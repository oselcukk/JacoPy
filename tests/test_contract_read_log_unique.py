"""K-SAG F26 speed phase 1, item 2: the read log is de-duplicated where it is
kept and where it is handed on, SLICE BY SLICE.

* A :func:`kind_of` computation keeps the reads of its own slice
  (``log[start:]``) with each entry object once, first-seen order; the live
  log's slice is the same sequence, so a memo hit replays exactly what the
  computation recorded.
* A closing decision log hands its entries to the enclosing log with each
  entry object once WITHIN the handed block; an entry the enclosing log
  already held before the block is handed again (a later slice of the
  enclosing log rests on it too).

The key is the entry's OBJECT identity (``id``; the log holds the entry
meanwhile), never value equality: a caller's ``__eq__`` / ``__hash__`` is
not asked. The slice-boundary contract itself is
``tests/test_contract_read_log_slices.py``; the wrong-fix tests below drop
the boundary from the key and see it fail.
"""

from __future__ import annotations

import pytest

import jacopy.central.objects.kind as K
import jacopy.core.registry as R
from jacopy.central.objects import forms, functions
from jacopy.central.objects.kind import kind_cache, kind_of, typing_run
from jacopy.core.expr import Product, Sum
from jacopy.core.registry import PropertyRegistry, begin_reads, end_reads, track_reads
from jacopy.core.wedge import Wedge


def _compound():
    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    (a,) = forms("a", degree=1)
    return reg, Wedge(Product(f2, a), Sum(a, Product(g2, a)))


def _ids(log):
    return [id(e) for e in log]


def test_a_kind_of_computation_keeps_each_read_once():
    reg, e = _compound()
    with kind_cache(reg):
        with track_reads() as first:
            kind_of(e, reg)
        with track_reads() as second:
            kind_of(e, reg)  # the memo's answer: its reads replayed
    assert first and len(set(_ids(first))) == len(first), len(first)
    assert _ids(second) == _ids(first)


def test_a_node_cache_hit_replays_each_read_once():
    reg, e = _compound()
    with typing_run():
        with track_reads() as first:
            kind_of(e, reg)
        with track_reads() as second:
            kind_of(e, reg)  # answered by the node's own cache
    assert len(set(_ids(second))) == len(second) and _ids(second) == _ids(first)


class _Entry:
    """A log entry whose ``__eq__`` / ``__hash__`` must never be asked."""

    def __eq__(self, other):  # pragma: no cover - the test fails if it runs
        raise AssertionError("an entry's __eq__ was asked")

    def __hash__(self):  # pragma: no cover
        raise AssertionError("an entry's __hash__ was asked")


def test_a_handed_block_holds_each_entry_once_and_an_earlier_one_again():
    e, f = _Entry(), _Entry()
    outer = begin_reads()
    outer.append(e)
    start = len(outer)  # a later slice of the enclosing log
    inner = begin_reads()
    inner.extend([e, f, e, f, e])
    end_reads(inner)
    end_reads(outer)
    assert _ids(inner) == _ids([e, f, e, f, e])  # the closed log itself as it was
    assert len(outer) == 3 and outer[0] is e and outer[1] is e and outer[2] is f
    assert outer[start:][0] is e  # the later slice keeps its own read


def _whole_log_slice(log, start):
    # WRONG-FIX: the slice boundary dropped from the key (an entry seen anywhere earlier in the log is not kept)
    seen = {id(x) for x in log[:start]}
    out = [x for i, x in enumerate(log[start:]) if id(x) not in seen and id(x) not in {id(y) for y in log[start:start + i]}]
    log[start:] = out
    return tuple(out)


def test_wrong_fix_a_whole_log_key_in_the_memo_loses_a_sibling_read(monkeypatch):
    monkeypatch.setattr(K, "_unique_slice", _whole_log_slice)
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    with kind_cache(reg):
        with track_reads():
            kind_of(Product(f, g), reg)
            kind_of(Product(f, h), reg)
        with track_reads() as warm:
            kind_of(Product(f, h), reg)
    assert not any(type(x) is tuple and x[0] is f for x in warm)


def test_wrong_fix_a_whole_log_key_in_the_hand_over_loses_the_later_slice(monkeypatch):
    def whole_log_close(log, hand_over):
        # WRONG-FIX: the handed block keyed against the whole enclosing log
        stack = R._READS.stack
        i = next(j for j in range(len(stack) - 1, -1, -1) if stack[j] is log)
        del stack[i]
        if hand_over and i > 0:
            held = {id(x) for x in stack[i - 1]}
            stack[i - 1].extend(x for x in R.unique_reads(log) if id(x) not in held)

    monkeypatch.setattr(R, "_close", whole_log_close)
    e = _Entry()
    outer = begin_reads()
    outer.append(e)
    start = len(outer)
    inner = begin_reads()
    inner.append(e)
    end_reads(inner)
    end_reads(outer)
    assert outer[start:] == []


@pytest.mark.parametrize("n", [1, 3])
def test_unique_reads_keeps_the_first_of_each_object_in_order(n):
    a, b = (_Entry(), _Entry())
    seq = [a, b, a] * n + [b]
    out = R.unique_reads(seq)
    assert len(out) == 2 and out[0] is a and out[1] is b
