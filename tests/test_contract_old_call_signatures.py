"""The refusal of an old call keeps the real signature (K-SAG F26-T fix round 8, item 6; gate r8 KY K-4).

Round 7 refused the old call ``inverse_metric_component(g, a, b)`` (no frame) with a message, but did so through a
fake default ``second=None``: the three public signatures advertised an optional second index, and the old-call
text also fired on calls that were not the old call (a Frame given and the second index forgotten; a Coframe where
the frame goes). The signatures now require ``second``; the old-call message is given only to the old call, a
coframe gets its own message, and a forgotten index gets Python's own error.
"""

from __future__ import annotations

import inspect

import pytest

from jacopy.central.objects.frame import frame
from jacopy.packages.metric_affine.derived import derived_algebroid
from jacopy.packages.metric_affine.metric import (
    InverseMetricComponent,
    inverse_metric_component,
    inverse_metric_component_named,
    metric as pmetric,
)


def test_the_signatures_require_the_second_index():
    for f in (inverse_metric_component, inverse_metric_component_named, InverseMetricComponent):
        assert inspect.signature(f).parameters["second"].default is inspect.Parameter.empty
    assert inspect.signature(derived_algebroid).parameters["connection"].default is inspect.Parameter.empty


def test_the_old_call_message_fires_on_the_old_call_only():
    g, e = pmetric("g"), frame("e")
    with pytest.raises(TypeError, match=r"inverse_metric_component\(g, fr, a, b\)"):
        inverse_metric_component(g, "a", "b")  # the call before fix round 6b
    with pytest.raises(TypeError) as forgot:
        inverse_metric_component(g, e, "a")  # a Frame given, the second index forgotten
    assert "second" in str(forgot.value) and "old call" not in str(forgot.value)
    for args in ((g, e.dual(), "a", "b"), (g, e.dual(), "a")):
        with pytest.raises(TypeError, match="coframe") as co:
            inverse_metric_component(*args)
        assert "old call" not in str(co.value)
