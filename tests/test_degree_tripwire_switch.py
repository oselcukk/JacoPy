"""The switch of the runtime degree tripwire (K-SAG F26-T, Faz 2.6; tests/_degree_tripwire.py).

The session-wide tripwire is off by default and ``JACOPY_DEGREE_TRIPWIRE=1`` arms it; off, no wrapper is
installed. A test marked ``degree_tripwire`` (the tripwire's own tests) is armed whatever the switch says and
disarmed after it, so the guard is proven in every run. These tests hold in both kinds of session.
"""
from __future__ import annotations

import pytest

import _degree_tripwire as dt
from conftest import degree_tripwire_session_on


def _wrapped_objects():
    from jacopy.central.objects.form import Form
    from jacopy.core import registry as R
    from jacopy.core.properties import Graded

    return {
        "Form.degree": Form.__dict__["degree"],
        "Form._degree": Form.__dict__["_degree"],
        "Graded.degree": Graded.__dict__.get("degree"),
        "PropertyRegistry.lookup": R.PropertyRegistry.__dict__["lookup"],
        "PropertyRegistry.all_for": R.PropertyRegistry.__dict__["all_for"],
        "_ClassTable.of": R._ClassTable.__dict__["of"],
    }


def _is_armed(objs) -> bool:
    flags = {k: isinstance(v, dt._TrippedProperty) or hasattr(v, "__wrapped__") for k, v in objs.items()}
    assert len(set(flags.values())) == 1, flags  # all wrapped or none
    return flags["Form.degree"]


def test_the_switch_reads_the_environment():
    assert dt.enabled({"JACOPY_DEGREE_TRIPWIRE": "1"})
    assert not dt.enabled({})
    assert not dt.enabled({"JACOPY_DEGREE_TRIPWIRE": "0"})
    assert not dt.enabled({"JACOPY_DEGREE_TRIPWIRE": ""})
    assert dt.enabled({"JACOPY_DEGREE_TRIPWIRE_CENSUS": "/tmp/census"})  # the census mode measures armed runs
    assert dt.enabled() == degree_tripwire_session_on()


def test_an_unmarked_test_runs_armed_only_when_the_switch_is_on():
    """Off (the default), no wrapper is installed: the library's own objects are in place."""
    on = degree_tripwire_session_on()
    assert dt.installed() == on
    assert _is_armed(_wrapped_objects()) == on


@pytest.mark.degree_tripwire
def test_a_marked_test_runs_armed_whatever_the_switch_says():
    assert dt.installed()
    assert _is_armed(_wrapped_objects())


def test_arm_and_uninstall_restore_the_same_objects():
    on = degree_tripwire_session_on()
    if on:  # the session's own wrappers (a bare install(): nothing recorded) come off too
        dt.uninstall()
    try:
        before = _wrapped_objects()
        assert not _is_armed(before)
        dt.arm()
        assert _is_armed(_wrapped_objects())
        dt.uninstall()
        after = _wrapped_objects()
        assert all(after[k] is before[k] for k in before), {k for k in before if after[k] is not before[k]}
        assert not dt.installed()
    finally:
        if on:
            dt.install()


def test_a_slot_keeps_its_value_across_arm_and_uninstall():
    from jacopy.central.objects.form import Form

    on = degree_tripwire_session_on()
    if on:
        dt.uninstall()
    try:
        dt.arm()
        x = Form("tw_switch", degree=2)
        dt.uninstall()
        assert x.degree == 2
        dt.arm()
        assert x.degree == 2  # a test (the caller's code) reads freely
        dt.uninstall()
    finally:
        if on:
            dt.install()


def test_a_hand_installed_tripwire_is_installed_now():
    """A test that installs the tripwire by hand (no marker) ..."""
    dt.install()
    assert dt.installed()


def test_a_hand_installed_tripwire_is_off_for_the_next_test():
    """... leaves the next test of a switched-off session without it (``conftest`` takes it off)."""
    on = degree_tripwire_session_on()
    assert dt.installed() == on
    assert _is_armed(_wrapped_objects()) == on


@pytest.mark.degree_tripwire
def test_a_marked_test_still_fails_on_a_library_read():
    """The marked test's tripwire records a library read outside the judge (``conftest`` fails such a test; the
    probe's own violation is cleared here, as the tripwire's other tests do)."""
    import os

    from jacopy.central.objects.form import Form

    filename = os.path.join(dt.ROOT, "central", "calculus", "_tripwire_probe.py")
    space = {"__name__": "jacopy.central.calculus._tripwire_probe"}
    exec(compile("def f(x):\n    return x.degree\n", filename, "exec"), space)  # noqa: S102 - a tripwire probe
    start = dt.mark()
    assert space["f"](Form("tw_switch", degree=1)) == 1
    found = dt.since(start)
    del dt.VIOLATIONS[start:]
    assert found and found[0][0] == "degree-read", found
