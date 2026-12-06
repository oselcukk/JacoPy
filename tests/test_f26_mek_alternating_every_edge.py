"""K-SAG F26-MEK item 3: the alternating canonical order is reached through EVERY edge of a node.

A verdict may not depend on the names a caller gives its symbols. The canonical ordering pass
(:func:`jacopy.algorithms.normalize_alternating.normalize_alternating`) put the arguments of an
alternating evaluation in THE structural order wherever the evaluation was a CHILD, but never below a
SLOT (``rewritable_slots``: the operand of ``ι_X``, ``L_X``, ``ρ``, a sharp, a bracket of vector
fields, ...). There an orientation pair ``Π(a,b)`` / ``Π(b,a)`` only cancelled when the spelling the
proof produced happened to be the canonical one, which the names decide: compat JC1
(``prove_fi_collapses_twisted_compat``) closed with the 1-forms named ``eta mu`` and stopped on a
residual with the same forms named ``b a``.

The pass now walks ONE edge definition (:func:`jacopy.core.fields.edges`, rebuilt with
:func:`jacopy.core.fields.rebuild`): children and slots alike. The contract below:

* every edge of every library node class (one instance per class, the display recipes) is reached:
  ``n[φ(V,U)·e]`` and ``n[(−φ(U,V))·e]`` have one normal form;
* the same proposition gives the same verdict under several name sets, the order-reversing one
  included;
* nothing that is not an alternating evaluation is reordered: the arguments of a symmetric pairing,
  an ordered pair, a non-alternating evaluation and a bracket keep their written order.
"""
from __future__ import annotations

import functools

import pytest

from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.fields import children_of, edges, iter_edge_nodes, rebuild
from jacopy.core.multi_eval import MultiEval


@functools.lru_cache(maxsize=1)
def _probe():
    from jacopy.central.objects import forms, vector_fields

    (phi,) = forms("φ", degree=2)
    U, V = vector_fields("U V")
    return MultiEval(phi, V, U), MultiEval(phi, U, V)


@functools.lru_cache(maxsize=1)
def _recipes():
    from test_display_coverage import _recipes as recipes

    return recipes()


def _edge_cases():
    out = []
    for name, node in sorted(_recipes().items()):
        nk = len(children_of(node))
        for i in range(len(edges(node))):
            out.append(pytest.param(name, i, id=f"{name}-{'child' if i < nk else 'slot'}{i}"))
    return out


def _with_edge(node, i, value):
    es = edges(node)
    return rebuild(node, es[:i] + (value,) + es[i + 1:])


def test_the_probe_pair_is_not_canonical():
    bad, good = _probe()
    assert normalize_alternating(bad) == Neg(good)


@pytest.mark.parametrize("name,i", _edge_cases())
def test_every_edge_is_reached(name, i):
    """An alternating evaluation below edge ``i`` of the class's instance is put in canonical order:
    the edge scaled by ``φ(V,U)`` and by ``−φ(U,V)`` (the same element) have one normal form, and no
    ``φ(V,U)`` is left anywhere."""
    bad, good = _probe()
    node = _recipes()[name]
    e = edges(node)[i]
    n_bad = _with_edge(node, i, Product(bad, e))
    n_neg = _with_edge(node, i, Product(Neg(good), e))
    assert any(x == bad for x in iter_edge_nodes(n_bad))  # the rebuild kept the edge
    out = normalize_alternating(n_bad)
    assert not any(x == bad for x in iter_edge_nodes(out)), out
    assert out == normalize_alternating(n_neg)


def _slot_atoms():
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.poisson.core import HamiltonianVF, PoissonBracketValue, poisson_structure

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    P = poisson_structure("π")
    return {
        "HamiltonianVF": lambda x: HamiltonianVF(P.pi, x),
        "PoissonBracketValue": lambda x: PoissonBracketValue(P.pi, x, g),
    }


@pytest.mark.parametrize("kind", ["HamiltonianVF", "PoissonBracketValue"])
def test_a_bare_evaluation_in_a_function_slot(kind):
    """The evaluation standing alone in a slot: its canonical form there is ``−φ(U,V)`` and a
    repeated argument is ``0`` in the slot (the slot accepts both; the node is rebuilt, not refused)."""
    from jacopy.central.objects import forms, vector_fields

    bad, good = _probe()
    make = _slot_atoms()[kind]
    assert normalize_alternating(make(bad)) == make(Neg(good))
    (phi,) = forms("φ", degree=2)
    (U,) = vector_fields("U")
    assert normalize_alternating(make(MultiEval(phi, U, U))) == make(Integer(0))


# ---------------------------------------------------------------------------------------------- #
# the verdict does not depend on the names                                                        #
# ---------------------------------------------------------------------------------------------- #

#: name sets for compat JC1: the original, the bare swap of the two forms' order, the order-reversing
#: map of the name-invariance harness (R1) and a common prefix (R3)
JC1_NAMES = {
    "original": ("f g h", "U", "eta mu", "H", "Y"),
    "swapped": ("f g h", "U", "b a", "H", "Y"),
    "reversed": ("Ζϟ Εϟ Δϟ", "Σϟ", "ΗrΛϟ yqϟ", "ηϟ", "Ξϟ"),
    "prefixed": ("kedi_f kedi_g kedi_h", "kedi_U", "kedi_eta kedi_mu", "kedi_H", "kedi_Y"),
}


def _jc1(names):
    import jacopy
    import jacopy.packages.drinfeld as dr
    from jacopy.packages.poisson.nambu import nambu_structure

    fn, u, em, hn, y = names
    reg = jacopy.PropertyRegistry()
    jacopy.functions(fn, registry=reg)
    (U,) = jacopy.vector_fields(u)
    eta, mu = jacopy.forms(em, degree=1)
    (H,) = jacopy.forms(hn, degree=3)
    (Y,) = jacopy.vector_fields(y)
    return dr.prove_fi_collapses_twisted_compat(nambu_structure(p=1), H, U, eta, mu, [Y], registry=reg)


def test_jc1_verdict_is_the_same_under_every_name_set():
    statuses = {tag: str(_jc1(names).status) for tag, names in JC1_NAMES.items()}
    assert set(statuses.values()) == {"CLOSED"}, statuses


#: the orientation pairs of the canonical-order scan (MEK-2-kanonik): an alternating evaluation inside
#: the slot of a Nambu sharp, alone, under a function factor, below a bracket of vector fields
SHARP_ROWS = ("sharp", "scaled sharp", "bracket of a sharp", "2-form inside a sharp")


def _sharp_pair(row, names):
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.generalized.poisson_generalized import poisson_base

    reg = PropertyRegistry()
    (f,) = functions(names[0], registry=reg)
    x, y = forms(names[1], degree=1)
    (w2,) = forms(names[2], degree=2)
    U, V = vector_fields(names[3])
    N = poisson_base()

    def th(a, b):
        return MultiEval(N.pi, a, b, alternating=True, slot_kind="covector")

    def om(a, b):
        return MultiEval(w2, a, b, alternating=True, slot_kind="vector")

    sh = N.sharp_vf
    if row == "sharp":
        e = Sum(sh(d(th(x, y))), sh(d(th(y, x))))
    elif row == "scaled sharp":
        e = Sum(Product(f, sh(d(th(x, y)))), Product(f, sh(d(th(y, x)))))
    elif row == "bracket of a sharp":
        e = Sum(lie_bracket(U, sh(d(th(x, y)))), lie_bracket(U, sh(d(th(y, x)))))
    else:
        e = Sum(sh(d(om(U, V))), sh(d(om(V, U))))
    return N, reg, e


SHARP_NAMES = {
    "original": ("f", "omega eta", "w", "U V"),
    "reversed": ("f", "eta omega", "w", "V U"),
    "prefixed": ("kedi_f", "kedi_omega kedi_eta", "kedi_w", "kedi_U kedi_V"),
}


@pytest.mark.parametrize("row", SHARP_ROWS)
@pytest.mark.parametrize("names", sorted(SHARP_NAMES))
def test_an_orientation_pair_in_a_sharp_slot_cancels(row, names):
    from jacopy.packages.drinfeld.tilde_calculus import nambu_tilde_engine
    from jacopy.packages.poisson.tilde import normalized_by

    N, reg, e = _sharp_pair(row, SHARP_NAMES[names])
    eng = nambu_tilde_engine(N, reg, declare_fi=True)
    assert normalized_by(eng, e, reg) == Integer(0)


# ---------------------------------------------------------------------------------------------- #
# nothing but an alternating evaluation is reordered                                              #
# ---------------------------------------------------------------------------------------------- #

#: library nodes whose operands are NOT an alternating evaluation's: a symmetric pairing, ordered
#: pairs / triples, brackets (their antisymmetry is an engine rule's, not this pass's); the recipe's
#: instance is rebuilt with its first two slots swapped
SWAPPED = ("AlgebroidBracket", "BMetric", "Curvature", "Derivator", "EMetric", "Jacobiator", "KoszulBracket",
           "LieBracketVF", "LocalityOperator", "MetricValue", "NonMetricity", "PoissonBracketValue", "Predator",
           "Torsion")


def _not_alternating():
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.tensor import Tensor

    X, Y = vector_fields("X Y")
    ordered = MultiEval(Tensor("T", upper=0, lower=2), Y, X)  # a head with no declared symmetry: an ordered pair
    out = {}
    for name in SWAPPED:
        node = _recipes()[name]
        es = edges(node)
        out[f"{name} with its first two slots swapped"] = rebuild(node, (es[1], es[0]) + es[2:])
    interior = _recipes()["Interior"]
    out["non-alternating evaluation in the slot of an interior product"] = _with_edge(
        interior, 0, Product(ordered, edges(interior)[0]))
    metric = _recipes()["MetricValue"]
    out["non-alternating evaluation in a metric value's slot"] = _with_edge(
        metric, 1, Product(ordered, edges(metric)[1]))
    return out


@pytest.mark.parametrize("label", sorted(_not_alternating()))
def test_no_swap_where_nothing_alternates(label):
    node = _not_alternating()[label]
    assert normalize_alternating(node) is node


@pytest.mark.parametrize("slot", ["Interior", "MetricValue", "NambuSharpVF"])
def test_a_symmetric_evaluation_in_a_slot_gets_no_sign(slot):
    """A declared SYMMETRIC head (a metric) in a slot is put in its canonical order with the sign +1: the
    walk into slots applies the head's own declaration, never the alternating sign."""
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.metric import Metric

    X, Y = vector_fields("X Y")
    g = Metric("g")
    node = _recipes()[slot]
    i = len(children_of(node))  # the first slot
    e = edges(node)[i]
    out = normalize_alternating(_with_edge(node, i, Product(MultiEval(g, Y, X), e)))
    assert out == _with_edge(node, i, Product(MultiEval(g, X, Y), e))
    assert not any(isinstance(x, Neg) for x in iter_edge_nodes(out))
