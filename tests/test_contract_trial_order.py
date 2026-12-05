"""The firing gate's trial match keeps the order of the names it renames (K-SAG F26-T fix round 10, follow-up to
item 1).

The capture check renames the index names a firing is about and asks the rule again (the trial match). A
canonical-direction rule fires by the ORDER of its operands (``[e_u, e_s] → −[e_s, e_u]`` because ``e_s`` sorts
first): it is a schema in both names, and it matches the renamed site exactly when the renaming keeps their order.
Item 1 of the round took the names from a set, so the fresh names were handed out in an order that changed from
process to process, and the Ricci scalar proof (``Σ_s Σ_t Σ_u`` over one frame) closed or was left with a residual
by the run's hash seed. The trial now renames by an order-preserving map, and the variables the gate records come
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
from jacopy.core.index import IndexRequirement, scope_under
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import _alpha_invariant, _schema_requirements

_E = frame("e")


def _var(name):
    return BoundVar("index", name)


def _scope(*names):
    """The scope under ``Σ_{names[0]∈e} Σ_{names[1]∈e} …`` (outermost first)."""
    node = Integer(1)
    for name in reversed(names):
        node = IndexedSum(FrameIndex(name), _E, node)
    binders = []
    for _ in names:
        binders.append(node)
        node = node.body
    return scope_under(tuple(binders))


def _oriented(first, second):
    """``[e_first, e_second]`` and what the orientation rule makes of it."""
    rule = BracketOrientationDefinition(PropertyRegistry())
    site = LieBracketVF(_E.field(first), _E.field(second))
    assert rule.matches(site)
    return rule, site, rule.rewrite(site)


@pytest.mark.parametrize("order", [("s", "u"), ("u", "s")])
@pytest.mark.parametrize("binders", [("s", "t", "u"), ("u", "t", "s")])
def test_the_trial_match_of_an_orientation_rule_does_not_depend_on_the_order_the_names_come_in(order, binders):
    rule, site, after = _oriented("u", "s")
    variables = {_var(name): FrameIndex(name) for name in order}
    assert _alpha_invariant(rule, site, after, _scope(*binders), variables)


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_the_trial_match_keeps_the_order_of_free_names_too(order):
    rule, site, after = _oriented("b", "a")
    variables = {_var(name): FrameIndex(name) for name in order}
    assert _alpha_invariant(rule, site, after, _scope(), variables)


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


@pytest.mark.parametrize("binders", [("s", "t", "u"), ("u", "t", "s")])
def test_the_gate_records_the_bound_variables_in_binder_order(binders):
    rule, site, after = _oriented("u", "s")
    scope = _scope(*binders)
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
