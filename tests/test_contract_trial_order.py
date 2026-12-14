"""The firing gate's trial match asks in the order the rule fired in (K-SAG F26-T fix round 10, follow-up to
item 1; the joint branch's one order).

The capture check renames the index names a firing is about and asks the rule again (the trial match). A
canonical-direction rule fires by the ORDER of its operands (``[e_u, e_s] → −[e_s, e_u]`` when ``e_s`` sorts
first), and THE order (:mod:`jacopy.core.order`) reads a name a binder of the site binds by its binding position
and a free name by its name. Below ``Σ_s Σ_t Σ_u`` the rule turns ``[e_u, e_s]``, below ``Σ_u Σ_t Σ_s`` it turns
``[e_s, e_u]``: one firing, α-renamed. It is a schema in both names: asked again in the renamed scope, a bound
variable stands at its binder's position whatever fresh name it took, and free names keep their order because
the renaming keeps it.

Item 1 of the round took the names from a set, so the fresh names were handed out in an order that changed from
process to process, and the Ricci scalar proof (``Σ_s Σ_t Σ_u`` over one frame) closed or was left with a residual
by the run's hash seed. The trial renames by an order-preserving map, and the variables the gate records come
in a fixed order (binder order, then name order).
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition, LieBracketVF
from jacopy.core.binding import BoundVar
from jacopy.core.expr import Integer
from jacopy.core.index import IndexRequirement, enter_site, leave_site, scope_under
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import _alpha_invariant, _schema_requirements

_E = frame("e")

#: one triple sum under two namings of its dummies: the second is the first with ``s`` and ``u`` exchanged
_BINDERS = [("s", "t", "u"), ("u", "t", "s")]


def _var(name):
    return BoundVar("index", name)


def _under(names, body):
    """``Σ_{names[0]∈e} Σ_{names[1]∈e} … body``."""
    for name in reversed(names):
        body = IndexedSum(FrameIndex(name), _E, body)
    return body


def _scope(*names):
    """The scope under ``Σ_{names[0]∈e} Σ_{names[1]∈e} …`` (outermost first)."""
    node = _under(names, Integer(1))
    binders = []
    for _ in names:
        binders.append(node)
        node = node.body
    return scope_under(tuple(binders))


class _asked_at:
    """``with _asked_at(scope):`` — the rules are asked at a site of ``scope``, as the firing gate asks them
    (it enters the site before it asks, and makes its capture check there)."""

    def __init__(self, scope):
        self._scope = scope

    def __enter__(self):
        self._token = enter_site(self._scope)
        return self

    def __exit__(self, *exc):
        leave_site(self._token)
        return False


def _oriented(scope, first, second):
    """``[e_first, e_second]`` at a site of ``scope`` and what the orientation rule makes of it there."""
    rule = BracketOrientationDefinition(PropertyRegistry())
    site = LieBracketVF(_E.field(first), _E.field(second))
    with _asked_at(scope):
        assert rule.matches(site)
        return rule, site, rule.rewrite(site)


@pytest.mark.parametrize("binders", _BINDERS)
def test_below_binders_an_orientation_rule_reads_the_binding_position_not_the_name(binders):
    """The bracket whose first operand is bound later is out of order, whatever the dummies are called."""
    outer, _, inner = binders
    rule = BracketOrientationDefinition(PropertyRegistry())
    with _asked_at(_scope(*binders)):
        assert rule.matches(LieBracketVF(_E.field(inner), _E.field(outer)))
        assert not rule.matches(LieBracketVF(_E.field(outer), _E.field(inner)))


def test_the_firing_under_two_namings_of_the_dummies_is_one_firing():
    stated = []
    for binders in _BINDERS:
        outer, _, inner = binders
        _, site, after = _oriented(_scope(*binders), inner, outer)
        stated.append((_under(binders, site), _under(binders, after)))
    assert stated[0] == stated[1]


@pytest.mark.parametrize("order", [("s", "u"), ("u", "s")])
@pytest.mark.parametrize("binders", _BINDERS)
def test_the_trial_match_of_an_orientation_rule_does_not_depend_on_the_order_the_names_come_in(order, binders):
    outer, _, inner = binders
    scope = _scope(*binders)
    rule, site, after = _oriented(scope, inner, outer)
    variables = {_var(name): FrameIndex(name) for name in order}
    with _asked_at(scope):
        assert _alpha_invariant(rule, site, after, scope, variables)


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_the_trial_match_keeps_the_order_of_free_names_too(order):
    scope = _scope()
    rule, site, after = _oriented(scope, "b", "a")
    variables = {_var(name): FrameIndex(name) for name in order}
    assert _alpha_invariant(rule, site, after, scope, variables)


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("bound, free", [("a", "z"), ("z", "a")])
def test_a_bound_name_sorts_before_a_free_one_whatever_the_two_are_called(bound, free, order):
    scope = _scope(bound)
    rule, site, after = _oriented(scope, free, bound)
    names = (bound, free) if order == 0 else (free, bound)
    variables = {_var(name): FrameIndex(name) for name in names}
    with _asked_at(scope):
        assert not rule.matches(LieBracketVF(_E.field(bound), _E.field(free)))
        assert _alpha_invariant(rule, site, after, scope, variables)


def test_a_match_on_the_literal_name_still_fails_the_trial():
    """The order-preserving renaming is still a renaming: a caller's rule that fires on one name is no schema."""
    from jacopy.proof.expansion import Definition

    target = _E.field("a")

    class _OneName(Definition):
        anchor = type(target)
        name = "e_a is rewritten, no other field"

        def matches(self, expr):
            return expr == target

        def rewrite(self, expr):
            return _E.field("b")

    scope = _scope("a")
    assert not _alpha_invariant(_OneName(), target, _E.field("b"), scope, {_var("a"): FrameIndex("a")})
    with _asked_at(scope):
        assert not _alpha_invariant(_OneName(), target, _E.field("b"), scope, {_var("a"): FrameIndex("a")})


@pytest.mark.parametrize("binders", _BINDERS)
def test_the_gate_records_the_bound_variables_in_binder_order(binders):
    outer, _, inner = binders
    scope = _scope(*binders)
    rule, site, after = _oriented(scope, inner, outer)
    with _asked_at(scope):
        recorded = _schema_requirements(rule, site, after, scope)
    assert recorded is not None
    expected = tuple(IndexRequirement(_var(name), _E) for name in binders if name != "t")
    assert recorded == expected


def test_the_variables_a_site_is_about_come_in_a_fixed_order():
    """``Scope.reach``: the bound variables in binder order, then the free index names by name, whatever order
    the site's variables are given in."""
    scope = _scope("s", "t", "u")
    names = ("u", "b", "s", "a")
    forward = scope.reach([_var(n) for n in names])
    backward = scope.reach([_var(n) for n in reversed(names)])
    assert list(forward) == list(backward) == [_var("s"), _var("u"), _var("a"), _var("b")]


@pytest.mark.parametrize("seed", ["3", "8", "9"])
def test_the_ricci_scalar_proof_closes_whatever_the_hash_seed(seed):
    """The observed failure: with these seeds the proof was left with a residual (always for 8 and 9, mostly for
    3), with others it closed. One fresh process per seed."""
    code = (
        "import jacopy\n"
        "from jacopy.packages.metric_affine import metric\n"
        "from jacopy.packages.metric_affine.frame_components import prove_ricci_scalar_components\n"
        "reg = jacopy.PropertyRegistry()\n"
        "result = prove_ricci_scalar_components(jacopy.connection(), jacopy.frame('e'), metric(), registry=reg)\n"
        "print(result.status)\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=root, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert done.stdout.strip() == "CLOSED", done.stdout + done.stderr
