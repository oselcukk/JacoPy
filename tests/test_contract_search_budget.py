"""A search that ran out of its label budget is BUDGET (K-SAG F26 core round, mk-A4).

``prove(…, method=SearchStrategy(max_states=1, max_depth=1))`` on a goal it could not prove returned RESIDUAL
while the search's own record said ``budget_exhausted=True``: a search stopped before it finished read like a
goal the engine had reduced as far as it goes.

* The search gave up and its label budget ran out: ``BUDGET`` (``budget.exhausted``; the reason says so).
* The search gave up without touching the label budget: ``RESIDUAL``, as before.
* A search that found a proof is the kernel's verdict, whatever its budget record.
"""

from __future__ import annotations

import pytest

import jacopy as j
from jacopy.proof.search import SearchStrategy


@pytest.fixture()
def setting():
    reg = j.PropertyRegistry()
    f, h = j.functions("f h", registry=reg)
    return reg, f, h


def test_a_search_out_of_labels_is_budget(setting):
    reg, f, h = setting
    s = SearchStrategy(max_states=1, max_depth=1)
    r = j.prove(j.Sum(j.Zero, f), h, method=s, registry=reg)
    assert s.last_stats["budget_exhausted"] is True
    assert r.status == "BUDGET" and r.budget.exhausted and "label budget" in r.reason, (r.status, r.reason)
    assert r.residual is not None and not r.closed


@pytest.mark.parametrize("kw", [dict(max_states=5000, max_depth=1), {}])
def test_a_search_that_did_not_reach_its_label_budget_stays_residual(setting, kw):
    reg, f, h = setting
    s = SearchStrategy(**kw)
    r = j.prove(j.Sum(j.Zero, f), h, method=s, registry=reg)
    assert s.last_stats["budget_exhausted"] is False
    assert r.status == "RESIDUAL" and not r.budget.exhausted


def test_a_search_that_found_a_proof_is_the_kernels(setting):
    reg, f, _ = setting
    s = SearchStrategy(max_states=1, max_depth=1)
    r = j.prove(j.Sum(j.Zero, f), f, method=s, registry=reg)
    assert r.status == "CLOSED"


def test_the_named_method_search_too(setting):
    reg, f, h = setting
    assert j.prove(f, h, method="search", registry=reg).status == "RESIDUAL"
