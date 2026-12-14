"""Ratchets of the slow tier (``tests/slow_tier.txt``, hooks in ``tests/conftest.py``).

The fast suite's slowest tests are listed in ``tests/slow_tier.txt``; they are skipped unless
``JACOPY_RUN_SLOW=1`` (the slow suite) or ``JACOPY_RUN_SLOW_TIER=1`` (CI's per-push jobs) is set.
Every listed test was moved with a loss check (audit lane TQ): no recorded failure it alone caught,
and every source line it runs is run by a test that stays in the fast tier (or by a fast twin).

Here:
* the list names only tests that exist (both directions: a renamed or deleted test is red);
* the list holds no static scanner (a test that reads source; its catch is invisible to the loss check);
* the CI jobs that run on every push keep running the tier (``JACOPY_RUN_SLOW_TIER``), and the
  weekly slow job runs it through ``JACOPY_RUN_SLOW``;
* the duration report of the conftest prints (OVER) a fast-tier test, or a fast suite in total, above
  its ceiling, also with JACOPY_RUN_SLOW_TIER (so in CI's wheel job); the timing ceilings are ADVISORY
  and never fail the run (Oğuzhan's decision, 2026-10-30); the controls run the conftest on a
  throw-away directory.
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


def test_no_static_scanner_is_listed(request):
    """Rule 3 of tests/slow_tier.txt (F25G3 K1 K-1): a test that reads source (an AST ratchet) is not
    moved; the loss check sees the lines a test runs, not the ones it reads."""
    st = getattr(request.config, "slow_tier", None)
    assert st is not None, "the slow-tier plugin is not registered (tests/conftest.py)"
    bad = {i: r for i in st.ids if (r := _c.static_scanner_reason(i, st.rootdir))}
    assert not bad, f"tests/slow_tier.txt lists static scanners: {bad}"


def test_the_kernel_ratchets_are_seen_as_scanners(request):
    """The two AST ratchets K-1 named are what the rule must see (were they listed, the test above is red)."""
    root = request.config.slow_tier.rootdir
    for nid in ("tests/test_contract_one_kernel.py::test_only_the_kernel_seals",
                "tests/test_contract_one_kernel.py::test_every_minting_site_is_an_equality_producer"):
        assert _c.static_scanner_reason(nid, root), nid


_SCANNERS = {
    "tests/_helper.py": "import ast as _a\n\ndef scan(src):\n    return list(_a.walk(_a.parse(src)))\n",
    "tests/test_s.py": (
        "import inspect\nfrom inspect import getsource as gs\nimport pathlib\nimport pytest\n"
        "from _helper import scan\n\n"
        "def _via_helper():\n    return scan('x = 1')\n\n"
        "def test_helper_module():\n    _via_helper()\n\n"
        "def test_inspect():\n    inspect.getsource(pathlib)\n\n"
        "def test_from_import():\n    gs(pathlib)\n\n"
        "def test_glob():\n    list(pathlib.Path('.').rglob('*.py'))\n\n"
        "def test_compile():\n    compile('1', 'f', 'eval')\n\n"
        "@pytest.fixture\ndef sources():\n    return scan('y = 2')\n\n"
        "def test_fixture(sources):\n    pass\n\n"
        "class TestK:\n    def _h(self):\n        return scan('z')\n\n"
        "    @pytest.mark.parametrize('n', [1])\n    def test_method(self, n):\n        self._h()\n\n"
        "    def test_plain(self):\n        assert 1 + 1 == 2\n\n"
        "def test_runs_code():\n    assert sorted([2, 1]) == [1, 2]\n"),
}


def test_a_listed_scanner_is_reported(tmp_path):
    """Wrong-fix control of the rule: each way of reading source is seen; running code is not."""
    for rel, text in _SCANNERS.items():
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    f = "tests/test_s.py::"
    for name in ("test_helper_module", "test_inspect", "test_from_import", "test_glob", "test_compile",
                 "test_fixture", "TestK::test_method[1]"):
        assert _c.static_scanner_reason(f + name, tmp_path), name
    for name in ("test_runs_code", "TestK::test_plain", "test_gone"):
        assert _c.static_scanner_reason(f + name, tmp_path) is None, name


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
    # the duration ratchet runs in the per-push wheel job: no slow suite, no oracle there (F25G3 K4 K-2)
    for s in jobs.get("wheel") or []:
        code = "\n".join(ln.split("#", 1)[0] for ln in s.splitlines())  # YAML comments may name them
        if re.search(r"^\s+JACOPY_RUN_SLOW:", code, re.M) or "--oracle" in code:
            out.append("job 'wheel': the duration ratchet is off (JACOPY_RUN_SLOW or --oracle)")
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
    wheel_off = text.replace("python -m pytest tests -q -p no:cacheprovider\n",
                             "python -m pytest tests -q -p no:cacheprovider --oracle=warn\n", 1)
    assert wheel_off != text
    assert workflow_problems(wheel_off) == ["job 'wheel': the duration ratchet is off (JACOPY_RUN_SLOW or --oracle)"]


# --------------------------------------------------------------------------- the duration ratchet

_INNER = '''
import time


def _spin(s):  # CPU seconds: the ratchet judges CPU time
    t = time.process_time()
    while time.process_time() - t < s:
        pass


def test_listed():
    _spin(0.3)


def test_slow():
    _spin(0.3)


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


# The timing ceilings are ADVISORY (Oğuzhan's decision, 2026-10-30, MERGE-F25-6): a test over its ceiling is
# printed as OVER in the "slow tier" summary and the run passes; the list checks above stay failing checks.
_OVER = "  OVER "
_ADVISORY = "[advisory: timing ceilings never fail the run]"


def test_a_slow_fast_tier_test_is_reported_and_the_listed_one_is_skipped(tmp_path):
    proc = _run(tmp_path, patch=_PER_TEST)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "SKIPPED" in out and "slow tier (tests/slow_tier.txt)" in out, out
    assert "slow_tier_ratchet" not in out, out  # no failing session node
    assert _OVER + "tests/test_inner.py::test_slow:" in out and _ADVISORY in out, out
    assert "test_listed:" not in out.split("slow tier")[-1], out


def test_the_report_holds_under_xdist(tmp_path):
    """The runner's mode: the workers report, the controller judges and prints (no red node)."""
    pytest.importorskip("xdist")
    junit = tmp_path / "junit.xml"
    proc = _run(tmp_path, "tests", f"--junitxml={junit}", patch=_PER_TEST, xdist=True)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and _OVER + "tests/test_inner.py::test_slow:" in out, out
    assert "slow_tier_ratchet" not in junit.read_text(encoding="utf-8")
    assert "partial run" not in out, out  # the controller, which collects nothing, sees a full run


def test_the_tier_variable_runs_the_tier_and_keeps_the_report(tmp_path):
    """F25G3 K4 K-2: CI's per-push jobs set JACOPY_RUN_SLOW_TIER; the report still judges the fast tier
    (the listed test runs and is not judged)."""
    proc = _run(tmp_path, patch=_PER_TEST, env_set={"JACOPY_RUN_SLOW_TIER": "1"})
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and _OVER + "tests/test_inner.py::test_slow:" in out, out
    assert "3 passed" in proc.stdout, proc.stdout
    assert "test_listed:" not in out.split("slow tier")[-1], out


def test_the_slow_suite_and_the_oracle_are_not_judged(tmp_path):
    proc = _run(tmp_path, patch=_PER_TEST, env_set={"JACOPY_RUN_SLOW": "1"})
    assert proc.returncode == 0 and "3 passed" in proc.stdout, proc.stdout + proc.stderr
    proc = _run(tmp_path, "tests", "--oracle=warn", "--oracle-report", str(tmp_path / "o.json"), patch=_PER_TEST)
    assert proc.returncode == 0 and "2 passed" in proc.stdout, proc.stdout + proc.stderr


def test_the_total_ceiling_holds_on_full_runs_only(tmp_path):
    patch = (("FAST_TOTAL_FAIL_S = 1000.0", "FAST_TOTAL_FAIL_S = 0.2"),
             ("FAST_TOTAL_WARN_S = 750.0", "FAST_TOTAL_WARN_S = 0.1"))
    proc = _run(tmp_path, patch=patch)
    assert proc.returncode == 0 and _OVER + "fast suite total" in proc.stdout, proc.stdout + proc.stderr
    part = _run(tmp_path, "tests/test_inner.py::test_slow", patch=patch)
    assert part.returncode == 0 and "partial run" in part.stdout, part.stdout + part.stderr
    assert "fast suite total" not in part.stdout, part.stdout


def test_the_unpatched_ceilings_pass_this_directory(tmp_path):
    proc = _run(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr


_WAITING = '''
import subprocess
import sys
import time


def test_short_wait():
    time.sleep(0.3)  # 0.3 s wall, ~0 s CPU: under the 0.2 s CPU ceiling and the 0.4 s wall backstop


def test_long_wait():
    time.sleep(0.6)  # ~0 s CPU, but above the 0.4 s wall backstop


def test_child_spins():
    code = "import time\\nt = time.process_time()\\nwhile time.process_time() - t < 0.3: pass"
    subprocess.run([sys.executable, "-c", code], check=True)  # the child's CPU counts
'''


@pytest.mark.parametrize("xdist", [False, True])
def test_the_ceilings_are_cpu_time_with_a_wall_backstop(tmp_path, xdist):
    """F25G3 K1 K-2 (load sensitivity): a test is judged on its CPU time, so waiting under load does not
    fail it; a test that mostly waits is still bounded by the wall backstop (2x the ceiling); the CPU
    of a child process the test waited for counts; under xdist the CPU time reaches the controller."""
    if xdist:
        pytest.importorskip("xdist")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_waiting.py").write_text(_WAITING, encoding="utf-8")
    proc = _run(tmp_path, patch=_PER_TEST, xdist=xdist)
    out = proc.stdout + proc.stderr
    tail = out.split(" slow tier =")[-1].split("short test summary")[0]  # the conftest's section
    assert proc.returncode == 0 and "slow_tier_ratchet" not in out, out
    assert _OVER + "tests/test_waiting.py::test_long_wait:" in tail and "wall backstop 0.4 s" in tail, out
    assert _OVER + "tests/test_waiting.py::test_child_spins:" in tail, out
    assert "OVER tests/test_waiting.py::test_short_wait" not in tail, out
    assert _OVER + "tests/test_inner.py::test_slow:" in tail, out


def test_a_kept_slow_test_has_its_own_ceiling(tmp_path):
    keep_ok = _LIST + "keep\t5.0\ttests/test_inner.py::test_slow\t# loss check failed\n"
    proc = _run(tmp_path, patch=_PER_TEST, listing=keep_ok)
    assert proc.returncode == 0 and "OVER tests/test_inner.py::test_slow" not in proc.stdout, (
        proc.stdout + proc.stderr)
    keep_low = _LIST + "keep\t0.2\ttests/test_inner.py::test_slow\n"
    proc = _run(tmp_path, patch=_PER_TEST, listing=keep_low)
    assert proc.returncode == 0 and "its keep ceiling 0.2 s" in proc.stdout, proc.stdout + proc.stderr


def _map_tracer_sides(tmp_path, patch=()):
    """K-SAG F25-5 C: a run traced by the affected-test map tool (its tracer loaded as the plugin
    ``_affected_plugin``) is not judged; the same tests in a plain run are."""
    (tmp_path / "_affected_plugin.py").write_text("# a stand-in for audit/tools/_affected_plugin.py\n",
                                                   encoding="utf-8")
    env = {"PYTHONPATH": str(tmp_path)}
    plain = _run(tmp_path, patch=_PER_TEST + tuple(patch), env_set=env)
    assert plain.returncode == 0 and _OVER + "tests/test_inner.py::test_slow:" in plain.stdout, (
        plain.stdout + plain.stderr)
    traced = _run(tmp_path, "-p", "_affected_plugin", "tests", patch=_PER_TEST + tuple(patch), env_set=env)
    assert traced.returncode == 0 and "OVER " not in traced.stdout, traced.stdout + traced.stderr


def test_a_run_traced_by_the_map_tool_is_not_judged_and_a_plain_run_is(tmp_path):
    _map_tracer_sides(tmp_path)


def test_wrong_fix_a_map_tracer_guard_that_matches_plain_runs_is_seen(tmp_path):
    # the guard widened to every run: the plain side must turn red
    widened = (("    return config.pluginmanager.has_plugin(MAP_TRACER_PLUGIN)", "    return True"),)
    with pytest.raises(AssertionError):
        _map_tracer_sides(tmp_path, widened)
