"""A computation started inside a firing runs at no site unless it asks for the site (K-SAG F26-T fix round 10,
item 3; gate r10 finding KY S-2).

The firing gate asks its rules at a site: the binders enclosing the site are the site's scope, and a membership
judgment a rule makes there reads them. A proof, a replay or a normalization that a rule STARTS while it is asked
is another computation. By default it is about its own expression: it starts at the empty scope with no open
collector, so a label the asking site happens to bind is a free label in it, and what it assumes is its own
result's requirement. Only a computation about an expression built from the asking site (the normalization a
modulo citation runs) inherits that site, and says so (:class:`jacopy.core.index.inherit_site`).
"""

from __future__ import annotations

import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core import index as IX
from jacopy.core.binding import BoundVar
from jacopy.core.expr import Integer
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import ProofFailure
from jacopy.proof import certify
from jacopy.proof.expansion import Definition
from jacopy.proof.result import Goal, prove

_REG = PropertyRegistry()
(_F,) = functions("f", registry=_REG)
_ONE = Integer(1)
_E = frame("e")  # TM: rank not declared
_H3 = frame("h", bundle=Bundle("B", dim=3))
_CLAIM = IndexedSum(FrameIndex("s"), _E, kronecker_delta("s", "c"))  # Σ_{s∈e} δ^s_c, c free
_C = BoundVar("index", "c")


def _engine():
    return MA.metric_affine_engine(registry=_REG)


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _index_requirements(result):
    return [a.name for a in result.requires if a.kind == "index"]


class _Probe(Definition):
    """A caller's rule that never fires; at its marker site (a sum over the dummy ``t``) it runs ``work`` once
    and writes what it saw into ``seen`` (the caller's dict: an engine keeps its own copy of a rule)."""

    name = "probe: a computation started inside a firing"

    def __init__(self, work, seen):
        self._work = work
        self._seen = seen

    def matches(self, expr):
        if isinstance(expr, IndexedSum) and expr.dummy == FrameIndex("t") and not self._seen:
            self._seen["site"] = IX.site_scope()
            self._seen["out"] = self._work()
        return False

    def rewrite(self, expr):
        return expr


def _run_inside(work, outer_range=(1, 2)):
    """Run ``work()`` inside the firing gate, at a site under ``Σ_{c∈outer_range}``; what the probe saw."""
    seen: dict = {}
    eng = _engine()
    eng.register(_Probe(work, seen))
    # the carrier site: mentions no c, and no rule rewrites it before the probe is asked — its range lists a name
    # beside a position, so the sum is not counted (fix round 10b: Σ_{t∈(9,)} f is counted to f)
    marker = _sum("t", ("q", 9), _F)
    eng.expand(_sum("c", outer_range, marker))
    assert seen and seen["site"].binder_of(_C) is not None
    return seen["out"]


def test_a_proof_started_inside_a_firing_is_the_proof_started_outside_it():
    """Gate r10, KY S-2: the claim is about a free c; the asking site binds a c over (1, 2). The nested proof
    took the binder for its own and returned "rank at least 1, at least 2" in place of "c is an index of e"."""
    top = prove(_CLAIM, _ONE, engine=_engine(), registry=_REG)
    assert top.status == "CLOSED" and len(_index_requirements(top)) == 1
    assert _index_requirements(top)[0].startswith("c is an index of the frame e")
    nested = _run_inside(lambda: prove(_CLAIM, _ONE, engine=_engine(), registry=_REG))
    assert nested.status == "CLOSED"
    assert _index_requirements(nested) == _index_requirements(top)
    # its chain is the top-level chain: certified again outside the firing it closes under the same requirement
    again = certify(Goal(_CLAIM, _ONE), nested.chain, engine=_engine(), registry=_REG)
    assert again.status == "CLOSED" and _index_requirements(again) == _index_requirements(top)


def test_a_certification_started_inside_a_firing_does_not_discharge_against_the_asking_site():
    lemma = prove(_CLAIM, _ONE, engine=_engine(), registry=_REG)
    work = lambda: certify(Goal(_CLAIM, _ONE), lemma.chain, engine=_engine(), registry=_REG)  # noqa: E731
    for outer in ((1, 2), _E, _H3):
        res = _run_inside(work, outer)
        assert res.status == "CLOSED" and _index_requirements(res) == _index_requirements(lemma), outer


def test_a_computation_inherits_the_asking_site_only_where_it_asks():
    seen = {}

    def work():
        seen["default"] = IX.scope_under(())
        with IX.inherit_site():
            seen["inherited"] = IX.scope_under(())
        seen["after"] = IX.scope_under(())
        return True

    _run_inside(work)
    assert not seen["default"] and not seen["after"]
    assert seen["inherited"].binder_of(_C) is not None
    # outside every firing there is nothing to inherit
    with IX.inherit_site():
        assert not IX.scope_under(())


def test_the_normalization_of_a_modulo_citation_is_about_the_asking_site():
    """The one inheritor. ``f + g = h`` is cited modulo normalization at ``(Σ_{s∈e2} δ^s_c f) + g + k``: the
    citation normalizes the site minus its left side, and the contraction inside holds for the indices c of e2.
    Under ``Σ_{c∈e2}`` the site's binder meets that; under a sum over another range it does not, and the citation
    must not fire (with the site forgotten the nested contraction would take c for a free index of e2 and the
    false statement would close); where c is free the requirement is the citing result's."""
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.core.expr import Product, Sum
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.theorems import Theorem, TheoremDefinition

    (g, h, k) = functions("g h k", registry=_REG)
    e2 = frame("e", bundle=TangentBundle(dim=2))

    class _Fact(Definition):
        name = "fact: f + g = h"

        def matches(self, expr):
            return expr == Sum(_F, g)

        def rewrite(self, expr):
            return h

    base = ExpansionEngine()
    base.register(_Fact())
    record = Theorem("fact", "f + g = h", Sum(_F, g), h, prove(Sum(_F, g), h, engine=base, registry=_REG).chain)
    record = record.with_structural_requires(registry=_REG)

    def citing():
        eng = ExpansionEngine()
        eng.register(_Fact())
        eng.register(TheoremDefinition(record, modulo=_engine()))
        return eng

    body = Sum(_sum("s", e2, Product(kronecker_delta("s", "c"), _F)), g, k)
    for rng in (e2, (1, 2)):
        res = prove(_sum("c", rng, body), _sum("c", rng, Sum(k, h)), engine=citing(), registry=_REG)
        assert res.status == "CLOSED" and _index_requirements(res) == [], rng
    for rng in (_H3, (1, 2, 3), None):
        res = prove(_sum("c", rng, body), _sum("c", rng, Sum(k, h)), engine=citing(), registry=_REG)
        assert res.status != "CLOSED", rng
    free = prove(body, Sum(k, h), engine=citing(), registry=_REG)
    assert free.status == "CLOSED" and len(_index_requirements(free)) == 1


def test_the_site_is_left_as_it_was_found():
    class _Boom(ProofFailure):
        pass

    class _Raises(Definition):
        name = "probe: raises"

        def matches(self, expr):
            if isinstance(expr, IndexedSum) and expr.dummy == FrameIndex("t"):
                raise _Boom("leave the gate")
            return False

        def rewrite(self, expr):
            return expr

    eng = _engine()
    eng.register(_Raises())
    try:
        eng.expand(_sum("c", (1, 2), _sum("t", ("q", 9), _F)))  # a carrier no rule rewrites (not counted)
    except _Boom:
        pass
    else:  # pragma: no cover - the probe must raise
        raise AssertionError("the probe did not raise")
    assert not IX.site_scope() and not IX.scope_under(())
    top = prove(_CLAIM, _ONE, engine=_engine(), registry=_REG)
    assert top.status == "CLOSED" and len(_index_requirements(top)) == 1
