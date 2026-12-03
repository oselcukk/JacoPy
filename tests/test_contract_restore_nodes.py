"""One restoration for every node: the saved fields, then the constructor's refusals (K-SAG F26-T fix round 9,
item 5; gate r9 KY K-5, K1 K-3; gate r8 M-a).

Round 8 restored the algebroid carrier through its constructor and gave the five opaque algebroid nodes a mixin
of their own; the frame and metric nodes were restored by Python's default, which asks nothing. So

* a node saved by a version that did not record one of today's identity fields loaded, and failed later inside
  ``hash`` or ``repr`` with an ``AttributeError`` that named no cause;
* an inverse metric on another bundle than its metric's, which today's constructor refuses, loaded whole from a
  pickle of a version that built it;
* a subclass of an opaque algebroid node restored on the tangent algebroid got a ``KeyError`` (the refusal's
  message table was read by the subclass's name);
* a frame node saved before frames declared an index base would have been read under today's default base 1,
  although its writer counted positions from 0.

``Expr.__setstate__`` is now the one restoration: it sets the saved fields, refuses a library node that lacks a
declared field (by name), and calls ``_restored``, which a class with constructor refusals overrides with the
judgment its constructor calls. The fixtures are hand-built reductions (``test_contract_restore._saved``).
"""

from __future__ import annotations

import copy
import pickle

import pytest

from jacopy.central.algebroid.context import AnchoredVF, algebroid
from jacopy.central.objects import vector_fields
from jacopy.central.objects.bundle import TM, Bundle, TangentBundle
from jacopy.central.objects.frame import CoframeField, Frame, FrameField, frame
from jacopy.central.objects.metric import InverseMetric, metric
from jacopy.core.expr import Atom
from jacopy.errors import JacoPyValueError
from jacopy.packages.metric_affine.metric import InverseMetricComponent, inverse_metric_component
from jacopy.packages.metric_affine.metric import metric as pmetric
from tests.test_contract_restore import _saved


def _fields(node) -> dict:
    state = node.__getstate__()
    return dict(state[1] if isinstance(state, tuple) else state)


def test_a_node_saved_without_an_identity_field_is_refused_by_name():
    # the family's base saved a frame field without its frame and an inverse-metric component without its frame
    field = _fields(frame("e").field("a"))
    del field["_frame_name"]
    with pytest.raises(JacoPyValueError, match=r"FrameField.*earlier version.*_frame_name"):
        pickle.loads(_saved(FrameField, field))
    comp = _fields(inverse_metric_component(pmetric("g"), frame("e"), "a", "b"))
    del comp["_frame_name"], comp["_frame_bundle"]
    with pytest.raises(JacoPyValueError, match=r"InverseMetricComponent.*_frame_name, _frame_bundle"):
        pickle.loads(_saved(InverseMetricComponent, comp))


def test_an_inverse_metric_its_constructor_refuses_is_refused_on_load():
    g = metric("g")
    with pytest.raises(ValueError, match="lives on"):
        InverseMetric("k", bundle=Bundle("E"), metric=g)
    saved = _saved(InverseMetric, {"_name": "k", "_bundle": Bundle("E"), "_metric": g})
    with pytest.raises(ValueError, match="lives on"):
        pickle.loads(saved)
    ok = InverseMetric("k", metric=g)
    assert pickle.loads(pickle.dumps(ok)) == ok and copy.deepcopy(ok) == ok


def test_a_component_its_constructor_refuses_is_refused_on_load():
    comp = _fields(inverse_metric_component(pmetric("g"), frame("e"), "a", "b"))
    comp["_frame_bundle"] = Bundle("E")  # a frame of another bundle than the metric's
    with pytest.raises(ValueError, match="lives on"):
        pickle.loads(_saved(InverseMetricComponent, comp))


def test_a_position_the_frame_does_not_have_is_refused_on_load():
    e2 = frame("e", bundle=TangentBundle(dim=2))
    for cls, node in ((FrameField, e2.field(1)), (CoframeField, e2.dual().field(2))):
        fields = _fields(node)
        assert pickle.loads(_saved(cls, fields)) == node
        fields["_index"] = "3"
        with pytest.raises(ValueError, match="index_base"):
            pickle.loads(_saved(cls, fields))


def test_a_frame_node_saved_before_frames_declared_a_base_keeps_its_writers_base():
    e2 = Frame("e", bundle=TangentBundle(dim=2))
    fields = _fields(e2.field("a"))
    del fields["_index_base"]
    old = pickle.loads(_saved(FrameField, fields))
    assert old.index_base == 0  # its writer counted positions from 0
    assert old != e2.field("a") and old == Frame("e", bundle=TangentBundle(dim=2), index_base=0).field("a")
    # an integer index keeps its meaning: 0 was the first position, 2 no position of a rank-2 frame
    fields["_index"] = "0"
    assert pickle.loads(_saved(FrameField, fields)) == Frame("e", bundle=TangentBundle(dim=2), index_base=0).field(0)
    fields["_index"] = "2"
    with pytest.raises(ValueError, match="index_base"):
        pickle.loads(_saved(FrameField, fields))


def test_a_subclass_of_an_opaque_node_is_refused_on_the_tangent_algebroid_like_its_class():
    class MyVF(AnchoredVF):
        __slots__ = ()

    (X,) = vector_fields("X")
    fields = _fields(AnchoredVF(algebroid("A", Bundle("A")), X))
    fields["_carrier"] = algebroid("A", TM).carrier
    with pytest.raises(ValueError, match="AnchoredVF: on the tangent algebroid"):
        MyVF.__new__(MyVF).__setstate__((None, fields))


class Mine(Atom):
    """A caller's node with a slot of its own that is never set."""

    __slots__ = ("_label", "_cache")

    def __init__(self, label):
        self._label = label

    def _key(self):
        return self._label

    def _repr_inner(self):
        return self._label


def test_a_callers_node_is_restored_as_before():
    m = Mine("m")
    for back in (pickle.loads(pickle.dumps(m)), copy.copy(m), copy.deepcopy(m)):
        assert back == m and not hasattr(back, "_cache")
