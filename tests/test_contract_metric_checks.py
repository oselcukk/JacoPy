"""Small checks of the metric-affine nodes (K-SAG F26-T fix round 7, item 5; gate r7 K1 K-1/K-2, KY K-3/K-4/K-5,
KT K-5/K-8, MK K-1).

* The old three-argument ``g^{ab}`` call is refused with a message that names the new signature (no shim: the
  component needs its frame, which the old call cannot give).
* The bundle invariants of a node are checked by the node, not only by its factory: every constructor refuses a
  frame (or a metric) of another bundle.
* ``NonMetricityForm.bundle`` is the bundle the form lives on (the connection's); the metric's bundle is
  ``metric_bundle`` (read by ``Metric.owns``).
* A metric is symmetric by definition: an ``Antisymmetric`` declaration on it is refused.
* Two components of the inverse metric on two frames print apart.
"""

from __future__ import annotations

import pytest

from jacopy.central.objects.bundle import TM, Bundle, TangentBundle
from jacopy.central.objects.connection import connection
from jacopy.central.objects.frame import frame
from jacopy.central.objects.kind import kind_of
from jacopy.core.properties import Antisymmetric, Symmetric
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import ConflictingDeclarationError
from jacopy.packages.metric_affine.metric import (
    InverseMetricComponent,
    inverse_metric_component,
    inverse_metric_component_named,
    metric as pmetric,
)
from jacopy.packages.metric_affine.nonmetricity_forms import NonMetricityForm, nonmetricity_form

_NEW = r"inverse_metric_component\(g, fr, a, b\)"


def test_the_old_inverse_component_call_names_the_new_signature():
    g = pmetric("g")
    with pytest.raises(TypeError, match=_NEW):
        inverse_metric_component(g, "a", "b")
    with pytest.raises(TypeError, match=_NEW):
        inverse_metric_component(g, "e", "a", "b")  # a frame NAME where the frame goes
    with pytest.raises(TypeError, match=r"inverse_metric_component_named\(metric_name, frame_name, a, b"):
        inverse_metric_component_named("g", "a", "b")
    with pytest.raises(TypeError, match=r"InverseMetricComponent\(metric_name, frame_name, first, second"):
        InverseMetricComponent("g", "a", "b")


def test_every_constructor_of_an_inverse_component_refuses_a_frame_of_another_bundle():
    E = Bundle("E")
    with pytest.raises(ValueError):
        inverse_metric_component_named("g", "e", "a", "b", bundle=E, frame_bundle=TM)
    with pytest.raises(ValueError):
        InverseMetricComponent("g", "e", "a", "b", bundle=TM, frame_bundle=E)
    # TM and TM(dim=3) are one bundle for the typing (unchanged)
    assert inverse_metric_component_named("g", "e", "a", "b", frame_bundle=TangentBundle(dim=3)) is not None


def test_an_inverse_metric_lives_on_the_bundle_of_the_metric_it_inverts():
    from jacopy.central.objects.metric import InverseMetric, metric

    E = Bundle("E")
    with pytest.raises(ValueError):
        InverseMetric("k", bundle=E, metric=metric("g"))
    assert InverseMetric("k", metric=metric("g", bundle=E)).bundle == E
    assert InverseMetric("k", metric=metric("g", bundle=E)) == metric("g", bundle=E).inverse("k")


def test_the_nonmetricity_form_checks_its_bundles_itself():
    E, TM3, TM2 = Bundle("E"), TangentBundle(dim=3), TangentBundle(dim=2)
    with pytest.raises(ValueError):
        NonMetricityForm("∇", "g", "e", "a", "b", metric_bundle=E)
    with pytest.raises(ValueError):
        NonMetricityForm("∇", "g", "e", "a", "b", connection_bundle=TM3, frame_bundle=TM2)


def test_the_bundle_of_a_nonmetricity_form_is_the_bundle_it_lives_on():
    # Q_ab(v) := Q(∇, g)(v, e_a, e_b): the form is evaluated on the directions of ∇
    TM3 = TangentBundle(dim=3)
    q = nonmetricity_form(connection(), pmetric("g", bundle=TM3), frame("e"), "a", "b")
    assert q.bundle == TM and q.metric_bundle == TM3
    assert kind_of(q, PropertyRegistry()).bundle == TM
    assert pmetric("g", bundle=TM3).owns(q) and not pmetric("g").owns(q)


def test_a_metric_refuses_an_antisymmetric_declaration():
    from jacopy.central.objects.metric import metric

    reg = PropertyRegistry()
    g = metric("g")
    with pytest.raises(ConflictingDeclarationError, match="symmetric"):
        reg.declare(g, Antisymmetric())
    reg.declare(g, Symmetric())  # agreeing with the definition is accepted (unchanged)


def test_two_inverse_components_on_two_frames_print_apart():
    from jacopy.display.latex import to_latex

    g = pmetric("g")
    ce, cf = inverse_metric_component(g, frame("e"), "a", "b"), inverse_metric_component(g, frame("f"), "a", "b")
    assert repr(ce) != repr(cf) and to_latex(ce) != to_latex(cf)
    assert repr(ce) == "g^ab"  # the default frame e prints as before (as connection_coefficient does)
    assert "f" in repr(cf)
