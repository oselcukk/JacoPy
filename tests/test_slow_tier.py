"""Ratchets of the slow tier (``tests/slow_tier.txt``, hooks in ``tests/conftest.py``).

The fast suite's slowest tests are listed in ``tests/slow_tier.txt``; they are skipped unless
``JACOPY_RUN_SLOW=1`` (the slow suite) or ``JACOPY_RUN_SLOW_TIER=1`` (CI's per-push jobs) is set.
Every listed test was moved with a loss check (audit lane TQ): no recorded failure it alone caught,
and every source line it runs is run by a test that stays in the fast tier (or by a fast twin).

Here:
* the list names only tests that exist (both directions: a renamed or deleted test is red);
* the CI jobs that run on every push keep running the tier (``JACOPY_RUN_SLOW_TIER``), and the
  weekly slow job runs it through ``JACOPY_RUN_SLOW``;
* the duration ratchet of the conftest fails a session whose fast-tier test, or whose fast suite in
  total, is above its ceiling; wrong-fix controls run the conftest on a throw-away directory.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import conftest as _c

_TESTS = Path(__file__).resolve().parent
_WORKFLOW = _TESTS.parent / ".github" / "workflows" / "tests.yml"


# --------------------------------------------------------------------------- the list


def test_the_list_exists_and_is_not_empty():
    ids = _c.slow_tier_ids()
    assert ids, "tests/slow_tier.txt is missing or empty"


def test_every_listed_id_names_a_test(request):
    st = getattr(request.config, "slow_tier", None)
    assert st is not None, "the slow-tier plugin is not registered (tests/conftest.py)"
    bad = _c.slow_tier_stale(st.ids + list(st.keep), st.rootdir, st.collected, st.whole_files)
    assert not bad, f"tests/slow_tier.txt names tests that do not exist: {bad[:10]}"


def test_a_kept_test_is_not_also_listed():
    ids, keep = _c.slow_tier_entries()
    assert not set(ids) & set(keep)
    assert all(v > _c.SLOW_TIER_FAIL_S for v in keep.values()), keep


def test_stale_ids_are_reported(tmp_path):
    """Wrong-fix control of the check above."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "import pytest\n\nclass TestA:\n    def test_m(self):\n        pass\n\n"
        "@pytest.mark.parametrize('n', [1])\ndef test_p(n):\n    pass\n", encoding="utf-8")
    ok = ["tests/test_x.py::TestA::test_m", "tests/test_x.py::test_p[1]"]
    collected = set(ok)
    assert _c.slow_tier_stale(ok, tmp_path, collected, {"tests/test_x.py"}) == []
    bad = dict(_c.slow_tier_stale(
        ok + ["tests/test_x.py::TestA::test_gone", "tests/test_y.py::test_a", "tests/test_x.py::test_p[2]",
              "tests/test_x.py::TestA::test_m"],
        tmp_path, collected, {"tests/test_x.py"}))
    assert set(bad) == {"tests/test_x.py::TestA::test_gone", "tests/test_y.py::test_a",
                        "tests/test_x.py::test_p[2]", "tests/test_x.py::TestA::test_m"}
    assert bad["tests/test_x.py::TestA::test_m"] == "listed twice"
    # a file not collected whole: the parametrization id is not checked, the function still is
    assert _c.slow_tier_stale(["tests/test_x.py::test_p[2]"], tmp_path, collected, set()) == []


def test_the_slow_suite_and_the_tier_variable_run_the_tier(monkeypatch):
    monkeypatch.delenv("JACOPY_RUN_SLOW", raising=False)
    monkeypatch.delenv("JACOPY_RUN_SLOW_TIER", raising=False)
    assert not _c.slow_tier_runs()
    monkeypatch.setenv("JACOPY_RUN_SLOW", "1")
    assert _c.slow_tier_runs()
    monkeypatch.delenv("JACOPY_RUN_SLOW")
    monkeypatch.setenv("JACOPY_RUN_SLOW_TIER", "1")
    assert _c.slow_tier_runs()


# --------------------------------------------------------------------------- CI


def _pytest_steps(text: str) -> dict:
    """job -> list of the step texts that run pytest."""
    jobs: dict = {}
    m = re.search(r"^jobs:\n", text, re.M)
    body = text[m.end():] if m else ""
    for jm in re.finditer(r"^  ([A-Za-z0-9_-]+):\n((?:(?:    .*)?\n)*)", body, re.M):
        steps = re.split(r"^      - ", jm.group(2), flags=re.M)
        jobs[jm.group(1)] = [s for s in steps if "python -m pytest" in s]
    return jobs


def workflow_problems(text: str) -> list:
    jobs = _pytest_steps(text)
    out = []
    for job, var in (("wheel", "JACOPY_RUN_SLOW_TIER"), ("oracle", "JACOPY_RUN_SLOW_TIER"),
                     ("slow", "JACOPY_RUN_SLOW")):
        steps = jobs.get(job)
        if not steps:
            out.append(f"job {job!r} runs no pytest step")
            continue
        for s in steps:
            if not re.search(rf"^\s+{var}:\s*\"?1\"?", s, re.M):
                out.append(f"job {job!r}: a pytest step without {var}=1")
    return out


def test_ci_jobs_run_the_slow_tier():
    if not _WORKFLOW.exists():
        pytest.skip("no .github/workflows/tests.yml next to tests/ (a copy of tests/, e.g. the wheel job)")
    assert workflow_problems(_WORKFLOW.read_text(encoding="utf-8")) == []


def test_a_workflow_without_the_variable_is_reported():
    """Wrong-fix control: the variable dropped from one job."""
    if not _WORKFLOW.exists():
        pytest.skip("no .github/workflows/tests.yml next to tests/")
    text = _WORKFLOW.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    first = next(i for i, ln in enumerate(lines) if "JACOPY_RUN_SLOW_TIER" in ln)
    dropped = "".join(lines[:first] + lines[first + 1:])
    probs = workflow_problems(dropped)
    assert probs and all("JACOPY_RUN_SLOW_TIER" in p for p in probs), probs
    assert workflow_problems(text.replace('JACOPY_RUN_SLOW: "1"', 'JACOPY_RUN_SLOWX: "1"')) == [
        "job 'slow': a pytest step without JACOPY_RUN_SLOW=1"]


# --------------------------------------------------------------------------- the duration ratchet

_INNER = '''
import time


def test_listed():
    time.sleep(0.3)


def test_slow():
    time.sleep(0.3)


def test_fast():
    pass
'''


_LIST = "# listed\ntests/test_inner.py::test_listed\t# 0.3 s\n"


def _run(tmp_path, *args, patch=(), env_set=None, xdist=False, listing=_LIST):
    d = tmp_path / "tests"
    d.mkdir(exist_ok=True)
    text = (_TESTS / "conftest.py").read_text(encoding="utf-8")
    for old, new in patch:
        assert old in text, old
        text = text.replace(old, new)
    (d / "conftest.py").write_text(text, encoding="utf-8")
    (d / "test_inner.py").write_text(_INNER, encoding="utf-8")
    (d / "slow_tier.txt").write_text(listing, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("JACOPY_RUN_SLOW", "JACOPY_RUN_SLOW_TIER")}
    env.update(env_set or {})
    import jacopy

    pkg_root = str(Path(jacopy.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (pkg_root, env.get("PYTHONPATH")) if p)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rA",
         *(("-n", "2") if xdist else ("-p", "no:xdist")), "--rootdir", str(tmp_path), *(args or ("tests",))],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )


_PER_TEST = (("SLOW_TIER_FAIL_S = 15.0", "SLOW_TIER_FAIL_S = 0.2"),
             ("SLOW_TIER_WARN_S = 10.0", "SLOW_TIER_WARN_S = 0.1"))


def test_a_slow_fast_tier_test_fails_the_session_and_the_listed_one_is_skipped(tmp_path):
    proc = _run(tmp_path, patch=_PER_TEST)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    assert "SKIPPED" in out and "slow tier (tests/slow_tier.txt)" in out, out
    assert "FAILED tests/conftest.py::slow_tier_ratchet" in out, out
    assert "tests/test_inner.py::test_slow:" in out and "test_listed:" not in out.split("slow tier")[-1], out


def test_the_ratchet_holds_under_xdist(tmp_path):
    """The runner's mode: the workers report, the controller judges and writes the red node."""
    pytest.importorskip("xdist")
    junit = tmp_path / "junit.xml"
    proc = _run(tmp_path, "tests", f"--junitxml={junit}", patch=_PER_TEST, xdist=True)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1 and "FAILED tests/conftest.py::slow_tier_ratchet" in out, out
    assert "slow_tier_ratchet" in junit.read_text(encoding="utf-8")
    assert "partial run" not in out, out  # the controller, which collects nothing, sees a full run


def test_the_tier_runs_with_the_variable_and_is_not_judged(tmp_path):
    proc = _run(tmp_path, patch=_PER_TEST, env_set={"JACOPY_RUN_SLOW_TIER": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "3 passed" in proc.stdout, proc.stdout


def test_the_total_ceiling_holds_on_full_runs_only(tmp_path):
    patch = (("FAST_TOTAL_FAIL_S = 1000.0", "FAST_TOTAL_FAIL_S = 0.2"),
             ("FAST_TOTAL_WARN_S = 750.0", "FAST_TOTAL_WARN_S = 0.1"))
    proc = _run(tmp_path, patch=patch)
    assert proc.returncode == 1 and "fast suite total" in proc.stdout, proc.stdout + proc.stderr
    part = _run(tmp_path, "tests/test_inner.py::test_slow", patch=patch)
    assert part.returncode == 0 and "partial run" in part.stdout, part.stdout + part.stderr


def test_the_unpatched_ceilings_pass_this_directory(tmp_path):
    proc = _run(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a_kept_slow_test_has_its_own_ceiling(tmp_path):
    keep_ok = _LIST + "keep\t5.0\ttests/test_inner.py::test_slow\t# loss check failed\n"
    proc = _run(tmp_path, patch=_PER_TEST, listing=keep_ok)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    keep_low = _LIST + "keep\t0.2\ttests/test_inner.py::test_slow\n"
    proc = _run(tmp_path, patch=_PER_TEST, listing=keep_low)
    assert proc.returncode == 1 and "its keep ceiling 0.2 s" in proc.stdout, proc.stdout + proc.stderr
