"""One order below a binder (the joint branch of K-SAG F26-T and F26-MEK).

Every order question — an orientation rule's ``precedes``, a sorter's key, the fresh names of the firing gate's
trial match, the order of the variables a step records — asks ONE judgment (:mod:`jacopy.core.order`), and that
judgment reads a name a binder binds by its binding position, never by its name. A verdict and the record of a
proof therefore do not change when the dummies of a goal are renamed, nor from one process to the next.

The two lanes met in the Ricci scalar proof (``Σ_s Σ_t Σ_u`` over one frame). The gate orders the free atoms of a
site for its record; below the three binders the order marks the bound names one after another, and the site
``∇_{−Σ_t γ^t_su e_t}(e_t)`` holds an operator atom that carries a binder mentioning two of them: asked for its
hash while the second name was being marked, that binder was refused as if a caller had written a marker label.
The engine reported the raise, and the proof was left with a residual in every process.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

import jacopy
from jacopy.central.objects.connection import CovariantOp
from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.core import binding
from jacopy.core.binding import free_vars, index_marker
from jacopy.core.expr import Integer, Product
from jacopy.core.index import enter_site, leave_site, scope_under
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.order import precedes, sorted_structurally, structural_key
from jacopy.errors import BinderCaptureError
from jacopy.packages.metric_affine.frame_components import connection_coefficient

_E = frame("e")


def _order_api():
    # imported per test: the file is collected (and its tests fail) on a tree of either lane before they met
    from jacopy.algorithms.base import pass_scope
    from jacopy.core.order import bound_scope, order_key

    return pass_scope, bound_scope, order_key

#: two bound names: in the order of their names, against it, and with other letters
_NAMINGS = [("s", "u"), ("u", "s"), ("a", "z"), ("z", "a")]


def _under(names, body):
    for name in reversed(names):
        body = IndexedSum(FrameIndex(name), _E, body)
    return body


def _binders(names):
    node, out = _under(names, Integer(1)), []
    for _ in names:
        out.append(node)
        node = node.body
    return tuple(out)


def _site(first, second, at=None, inner="t"):
    """``∇_{Σ_inner Γ^inner_{first second} e_inner}(e_at)`` and its operator atom, which carries the binder (``Γ``
    has no index symmetry: its labels stand as written)."""
    conn = jacopy.connection()
    vector = IndexedSum(FrameIndex(inner), _E, Product(connection_coefficient(conn, _E, inner, first, second), _E.field(inner)))
    site = conn(vector, _E.field(first if at is None else at))
    (operator,) = [node for node in site.walk() if isinstance(node, CovariantOp)]
    return site, operator


class _below:
    """``with _below(kind, names):`` — below ``Σ_{names[0]} Σ_{names[1]} …``, as the engine's firing gate stands
    there (``"site"``) or as a tree pass that descended through the binders does (``"pass"``)."""

    def __init__(self, kind, names):
        self._kind, self._nodes = kind, _binders(names)

    def __enter__(self):
        if self._kind == "site":
            self._token = enter_site(scope_under(self._nodes))
        else:
            pass_scope, _, _ = _order_api()
            self._entered = [pass_scope(node) for node in self._nodes]
            for scope in self._entered:
                scope.__enter__()
        return self

    def __exit__(self, *exc):
        if self._kind == "site":
            leave_site(self._token)
        else:
            for scope in reversed(self._entered):
                scope.__exit__(None, None, None)
        return False


# --------------------------------------------------------------------- #
# The judgment answers below two binders                                #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["site", "pass"])
def test_the_order_reads_an_atom_that_carries_a_binder_below_two_binders(kind):
    """One answer for every naming of the two dummies: the key, and where the atom sorts."""
    _, bound_scope, order_key = _order_api()
    answers = set()
    for names in _NAMINGS:
        site, operator = _site(*names)
        field = _E.field(names[0])
        with _below(kind, names):
            assert len(bound_scope()) == 2
            first = sorted_structurally([operator, field])[0]
            answers.add((order_key(operator), order_key(site), precedes(operator, field), first is field))
        assert bound_scope() == ()
    assert len(answers) == 1


def test_the_gate_orders_the_atoms_of_such_a_site_for_its_record():
    for names in _NAMINGS:
        site, operator = _site(*names)
        nodes = _binders(names)
        scope = scope_under(nodes)
        token = enter_site(scope)
        try:
            reach = scope.reach(free_vars(site))
        finally:
            leave_site(token)
        assert [var.key for var in reach][:2] == list(names)  # the bound variables first, in binder order
        assert any(var.sort == "atom" and var.key == operator for var in reach)


def test_the_expression_that_holds_such_a_site_has_one_identity_for_every_naming():
    whole = [_under(names, _site(*names)[0]) for names in _NAMINGS]
    assert len({structural_key(node) for node in whole}) == 1
    assert len({hash(node) for node in whole}) == 1
    assert all(node == whole[0] for node in whole)
    other = _under(("s", "u"), _site("s", "u", at="u")[0])
    assert other != whole[0]


def test_outside_every_binder_the_order_of_such_an_atom_is_its_structural_key():
    _, _, order_key = _order_api()
    site, operator = _site("s", "u")
    assert order_key(operator) == structural_key(operator)
    assert order_key(site) == structural_key(site)


# --------------------------------------------------------------------- #
# A caller's label with the marker prefix is still refused              #
# --------------------------------------------------------------------- #


def test_a_marker_label_is_the_binding_services_own():
    from jacopy.core.binding import keying_marked, marker_base, marker_level

    marker = index_marker(FrameIndex("s"), 3)
    assert marker_level(marker.name) == 3
    assert marker_level("s") is None and marker_level(binding.RESERVED_PREFIX + "x") is None
    assert marker_base([marker.name]) is None  # nobody is keying a marked node here
    with keying_marked():
        assert marker_base([marker.name]) == 4
        assert marker_base([marker.name, binding.RESERVED_PREFIX + "x"]) is None  # not a marker: a caller's label
        with pytest.raises(BinderCaptureError):
            FrameIndex(marker.name)  # keying makes no label


def test_a_binder_that_holds_a_marker_label_is_refused_outside_the_service():
    _, _, order_key = _order_api()
    token = binding._MINTING.set(True)  # the node a caller cannot build: the service's own marked body
    try:
        marked = IndexedSum(FrameIndex("t"), _E, _E.field(index_marker(FrameIndex("s"), 0)))
    finally:
        binding._MINTING.reset(token)
    with pytest.raises(BinderCaptureError):
        structural_key(marked)
    with pytest.raises(BinderCaptureError):
        hash(marked)
    with _below("site", ("a", "b")):
        with pytest.raises(BinderCaptureError):
            order_key(marked)


def test_a_key_made_while_the_service_works_is_the_key_of_no_expression_keyed_from_the_root():
    """``Σ_t e_⟨marker 0⟩``, numbered after the marker it holds, reads like ``Σ_t e_t`` keyed from the root (the
    dummy of the first is its marker 1 and does not occur; the dummy of the second is its marker 0). A binder
    keeps the key it was first asked for: the one made inside the service says where it starts, so the two
    never compare equal, and the identity key of the marked node is refused all the same."""
    from jacopy.core.binding import keying_marked

    token = binding._MINTING.set(True)
    try:
        marked = IndexedSum(FrameIndex("t"), _E, _E.field(index_marker(FrameIndex("s"), 0)))
    finally:
        binding._MINTING.reset(token)
    written = IndexedSum(FrameIndex("t"), _E, _E.field("t"))
    with keying_marked():
        assert marked != written and hash(marked) == hash(marked)
    assert marked != written
    with pytest.raises(BinderCaptureError):
        structural_key(marked)


# --------------------------------------------------------------------- #
# One verdict and one record, whatever the dummies and the hash seed    #
# --------------------------------------------------------------------- #

#: run in a fresh process per hash seed. One line per goal and naming: the verdict and a digest of the record
#: that does not hold the dummies' names (each step's two sides closed under the dummies: a binder is keyed
#: nameless; each requirement by the place of its variable among the dummies)
_PROBE = r"""
import hashlib
import jacopy
from jacopy import prove
from jacopy.central.calculus.indexed_rules import IndexedSumLinearityDefinition
from jacopy.central.objects import functions
from jacopy.central.objects.frame import FrameIndex
from jacopy.central.tangent.lie_bracket import LieBracketVF
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.index import requirements_among
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.order import structural_key
from jacopy.packages.metric_affine import frame_components as fc, metric
from jacopy.packages.metric_affine.metric import as_metric_context, inverse_metric_component
from jacopy.proof.strategies import ExpandAndSimplify


def under(fr, names, body):
    for name in reversed(names):
        body = IndexedSum(FrameIndex(name), fr, body)
    return body


def record(result, fr, names):
    place = {name: i for i, name in enumerate(names)}
    lines = []
    for step in result.chain.steps:
        stated = tuple((place.get(r.var.key, r.var.key), repr(r.range_)) for r in requirements_among(step.registry_facts))
        sides = (structural_key(under(fr, names, step.before)), structural_key(under(fr, names, step.after)))
        lines.append(repr((step.rule, sides, stated)))
    return "%d:%s" % (len(lines), hashlib.sha256("\n".join(lines).encode()).hexdigest())


for x, y in BRACKET:
    reg = jacopy.PropertyRegistry()
    (f,) = functions("f", registry=reg)
    e = jacopy.frame("e")
    lhs = Sum(under(e, (x, y), Product(f, LieBracketVF(e.field(y), e.field(x)))),
              under(e, (x, y), Product(f, LieBracketVF(e.field(x), e.field(y)))))
    engine = tangent_engine(registry=reg)
    engine.register(IndexedSumLinearityDefinition(reg))
    result = prove(lhs, Integer(0), engine=engine, registry=reg)
    print("bracket", x + y, result.status, record(result, e, (x, y)))
for s, t, u, v in RICCI:
    reg = jacopy.PropertyRegistry()
    conn, fr, g = jacopy.connection(), jacopy.frame("e"), metric()
    lhs = fc.ricci_scalar(conn, fr, g, bounds=(s, t, u))
    trace = under(fr, (u,), fc.curvature_component_formula(conn, fr, u, t, u, s, bound=v))
    rhs = under(fr, (s, t), Product(inverse_metric_component(as_metric_context(g), fr, s, t), trace))
    result = fc._kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=reg, engine=fc._decomposed_engine(conn, fr, reg))
    print("ricci", s + t + u + v, result.status, record(result, fr, (s, t, u, v)))
"""

#: ``Σ_x Σ_y f·[e_y, e_x] + Σ_x Σ_y f·[e_x, e_y] = 0``: closed by the orientation rule below the two binders
_BRACKET = [("a", "z"), ("z", "a"), ("k", "c"), ("s", "u")]
#: the Ricci scalar's component form (``prove_ricci_scalar_components`` fixes the first naming)
_RICCI = [("s", "t", "u", "v"), ("u", "t", "s", "v"), ("a", "k", "z", "c"), ("z", "k", "a", "c")]
_SEEDS = ["0", "3", "8"]


@pytest.fixture(scope="module")
def by_seed():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "BRACKET = %r\nRICCI = %r\n%s" % (_BRACKET, _RICCI, _PROBE)
    out = {}
    for seed in _SEEDS:
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=root, PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stdout + done.stderr
        rows = [line.split() for line in done.stdout.splitlines()]
        out[seed] = {(goal, naming): (status, text) for goal, naming, status, text in rows}
    return out


def test_one_verdict_for_every_naming_of_the_dummies_and_every_hash_seed(by_seed):
    for seed, rows in by_seed.items():
        assert len(rows) == len(_BRACKET) + len(_RICCI), seed
        assert {status for status, _ in rows.values()} == {"CLOSED"}, (seed, rows)


def test_one_record_from_one_process_to_the_next(by_seed):
    first = by_seed[_SEEDS[0]]
    for seed in _SEEDS[1:]:
        assert by_seed[seed] == first, seed


def test_one_record_for_every_naming_of_the_dummies(by_seed):
    """The orientation rule's goal: the record does not change with the names, read without them. The Ricci
    scalar's proof has one LENGTH under every naming (K-SAG F26 round 10e): the components ``γ^c_ab`` and
    ``g^{ab}`` are written in THE order judgment's order where they stand, a bound label by its binding position,
    so no naming needs a step another does not (59 or 60 steps by the naming before; the digest of the Ricci
    record is not compared: it still differs between namings)."""
    for seed, rows in by_seed.items():
        texts = {text for (goal, _), (_, text) in rows.items() if goal == "bracket"}
        assert len(texts) == 1, (seed, rows)
        lengths = {text.split(":")[0] for (goal, _), (_, text) in rows.items() if goal == "ricci"}
        assert len(lengths) == 1, (seed, rows)
