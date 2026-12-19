"""pytest plugin for the model oracle (SPEC §3).

Without ``--oracle`` nothing changes (the library default ``off``
applies). ``--oracle=warn|strict`` turns the falsifier on at every
CLOSED point of the engine; reports are tagged with the test node id
and summarized in ``--oracle-report`` (JSON).

``@pytest.mark.oracle_exempt(reason="...")`` marks a test that closes a
deliberately false equation (e.g. to test record keeping, not
mathematics). Under ``--oracle=strict`` such a test runs with the oracle
in ``warn`` mode, so its refuting verdicts do not fail it; they are
NOT dropped: the report counts them as ``EXEMPT`` (each record keeps its
original verdict and the reason), and an exemption that refuted nothing
is listed as unused AND fails that test (a dead exemption does not pile
up; K-SAG F26 core round, mk-A7). A test-local ``oracle_mode("strict")``
still wins.
"""

import json
import os
import sys
from collections import Counter

import pytest


def pytest_addoption(parser):
    g = parser.getgroup("oracle", "model oracle (jacopy.oracle)")
    g.addoption("--oracle", choices=("off", "warn", "strict"), default=None,
                help="run the model oracle on every closed equation (default: JACOPY_ORACLE / off)")
    g.addoption("--oracle-samples", type=int, default=2, help="models per closure (default 2)")
    g.addoption("--oracle-seed", type=int, default=0, help="base seed (default 0)")
    g.addoption("--oracle-report", default=".oracle/report.json", help="JSON report path")


_STATE = {"on": False, "records": [], "exempt": {}}

#: verdicts an exempt test may produce without failing under strict
_EXEMPTABLE = ("DISAGREE", "ASSUMPTION_LEAK", "AMBIGUOUS")


def pytest_configure(config):
    _register_slow_tier(config)
    config.addinivalue_line(
        "markers",
        "contract_table: a Scalar-contract differential table (engine predicate vs model oracle) "
        "run as ONE test over every declaration combination",
    )
    config.addinivalue_line(
        "markers",
        "oracle_exempt(reason): the test closes a deliberately false equation; "
        "--oracle=strict reports its refuting verdicts as EXEMPT instead of failing it",
    )
    config.addinivalue_line(
        "markers",
        "degree_tripwire: arm the runtime degree tripwire (tests/_degree_tripwire.py) for this test whatever "
        "JACOPY_DEGREE_TRIPWIRE says (the tripwire's own tests)",
    )
    mode = config.getoption("--oracle")
    if mode is None or mode == "off":
        return
    if config.getoption("--oracle-samples") < 1:
        raise pytest.UsageError("--oracle-samples must be a positive int")
    os.environ["JACOPY_ORACLE"] = mode
    os.environ["JACOPY_ORACLE_SAMPLES"] = str(config.getoption("--oracle-samples"))
    os.environ["JACOPY_ORACLE_SEED"] = str(config.getoption("--oracle-seed"))
    # refuting reports are collected below; keep the warnings out of the
    # tests' own warning assertions
    config.addinivalue_line("filterwarnings", "ignore::jacopy.oracle.hook.OracleWarning")
    _STATE["on"] = True


@pytest.fixture(autouse=True)
def _prover_census():
    """K-SAG F25 round 2: a library prover returns UNVERIFIED exactly when it
    declares why (``@prover(unverified=...)``, the census ratchet)."""
    from jacopy.proof import result as _result

    del _result.CENSUS_MISMATCHES[:]
    yield
    found = list(_result.CENSUS_MISMATCHES)
    del _result.CENSUS_MISMATCHES[:]
    assert not found, f"library prover census mismatches: {found[:3]}"


@pytest.fixture(autouse=True)
def _oracle_context(request):
    exempt = request.node.get_closest_marker("oracle_exempt")
    reason = None
    if exempt is not None:
        reason = exempt.kwargs.get("reason") or (exempt.args[0] if exempt.args else None)
        if not isinstance(reason, str) or not reason.strip():
            pytest.fail("@pytest.mark.oracle_exempt needs a non-empty reason=...", pytrace=False)
    if not _STATE["on"]:
        yield
        return
    from jacopy.oracle import hook

    if exempt is not None:
        _STATE["exempt"][request.node.nodeid] = {"reason": reason, "refuting": 0}
    hook.set_context(nodeid=request.node.nodeid)
    hook.REPORTS.clear()
    saved_mode = os.environ.get("JACOPY_ORACLE")
    if exempt is not None and saved_mode == "strict":
        os.environ["JACOPY_ORACLE"] = "warn"  # refutations recorded, not raised
    yield  # teardown below runs whatever the test outcome
    if saved_mode is not None:
        os.environ["JACOPY_ORACLE"] = saved_mode
    for r in hook.REPORTS:
        rec = {
            "nodeid": r.nodeid, "source": r.source, "verdict": r.verdict,
            "unsupported_type": r.unsupported_type, "elapsed": round(r.elapsed, 4),
        }
        if r.verdict != "AGREE" and r.verdict != "UNSUPPORTED":
            rec.update(r.to_dict())
        elif r.verdict == "UNSUPPORTED":
            rec["unsupported_path"] = [str(x) for x in (r.unsupported_path or ())]
            rec["detail"] = r.detail
        if reason is not None and r.verdict in _EXEMPTABLE:
            rec["exempt"] = True
            rec["exempt_reason"] = reason
            _STATE["exempt"][request.node.nodeid]["refuting"] += 1
        _STATE["records"].append(rec)
    hook.REPORTS.clear()
    hook.set_context(nodeid="")
    if exempt is not None and not _STATE["exempt"][request.node.nodeid]["refuting"]:
        # an exemption that refuted nothing is stale: it fails the run, so dead exemptions do not pile up
        # (K-SAG F26 core round, mk-A7); it is still listed under ``exempt_unused`` in the report
        pytest.fail(f"@pytest.mark.oracle_exempt is unused: under --oracle the test refuted nothing "
                    f"(reason given: {reason!r}); remove the marker or make the test close its false equation",
                    pytrace=False)


def pytest_sessionfinish(session, exitstatus):
    if not _STATE["on"]:
        return
    recs = _STATE["records"]
    # an exempted refutation is counted as EXEMPT, never as DISAGREE / AGREE
    verdicts = Counter("EXEMPT" if r.get("exempt") else r["verdict"] for r in recs)
    exempt_tests = _STATE["exempt"]
    unsupported = Counter(r["unsupported_type"] for r in recs if r["verdict"] == "UNSUPPORTED")
    sources = Counter(r["source"] for r in recs)
    summary = {
        "closed_events": len(recs),
        "verdicts": dict(verdicts),
        "sources": dict(sources),
        "unsupported_histogram": dict(unsupported.most_common()),
        "oracle_seconds": round(sum(r["elapsed"] for r in recs), 2),
        "exempt_tests": {k: dict(v) for k, v in sorted(exempt_tests.items())},
        # an exemption that refuted nothing is stale: listed, not hidden
        "exempt_unused": sorted(k for k, v in exempt_tests.items() if not v["refuting"]),
        "seed": session.config.getoption("--oracle-seed"),
        "samples": session.config.getoption("--oracle-samples"),
    }
    path = session.config.getoption("--oracle-report")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "records": recs}, fh, ensure_ascii=False, indent=1)
    _STATE["summary"] = summary


def pytest_terminal_summary(terminalreporter):
    # read by audit/tools/run_tests.py into the record's meta.json (``degree_tripwire_reported``)
    terminalreporter.write_line(f"degree tripwire: {'on' if degree_tripwire_session_on() else 'off'} "
                                f"(session-wide, {DEGREE_TRIPWIRE_SWITCH})")
    s = _STATE.get("summary")
    if not s:
        return
    tr = terminalreporter
    tr.section("model oracle")
    tr.write_line(f"closed events: {s['closed_events']}  verdicts: {s['verdicts']}")
    for k, v in s["exempt_tests"].items():
        tr.write_line(f"  EXEMPT {v['refuting']:3d}  {k}  ({v['reason']})")
    for k in s["exempt_unused"]:
        tr.write_line(f"  EXEMPT-UNUSED  {k}  (marked oracle_exempt but nothing was refuted)")
    for k, v in list(s["unsupported_histogram"].items())[:10]:
        tr.write_line(f"  UNSUPPORTED {v:6d}  {k}")


# --------------------------------------------------------------------- #
# The positive-typing ratchet (K-SAG F25G, lane T): no library rule fires #
# on an untyped site in ANY test (tests/_positive_typing.py)            #
# --------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _positive_typing(request):
    try:
        import _positive_typing as pt
    except ImportError:  # this conftest copied into a pytester session without the suite's modules
        yield
        return
    pt.install()
    if "monkeypatch" in request.fixturenames:
        # a wrong-fix control runs the library outside its contract on purpose
        yield
        return
    pt.start()
    try:
        yield
    finally:
        violations = pt.stop()
    if violations:
        rules = sorted({q for q, _ in violations})
        sample = "; ".join(f"{q.rsplit('.', 1)[-1]} at {s}" for q, s in violations[:3])
        pytest.fail(f"a library rule fired on an untyped site (positive typing, tests/_positive_typing.py): "
                    f"{rules} — e.g. {sample}", pytrace=False)


# --------------------------------------------------------------------- #
# The one degree reader, at runtime (K-SAG F26-T T0 gate r2, ruling 4): #
# every library read of a node's degree, of a Graded declaration's      #
# degree and every registry query of Graded must come from THE degree   #
# judge (tests/_degree_tripwire.py). OFF by default (Faz 2.6): with     #
# JACOPY_DEGREE_TRIPWIRE=1 it is armed for the whole session (a gate    #
# round and every merge need that run green); a test marked             #
# degree_tripwire (the tripwire's own tests) is armed whatever the      #
# switch says, and disarmed after it. Off, no wrapper is installed.     #
# --------------------------------------------------------------------- #

DEGREE_TRIPWIRE_SWITCH = "JACOPY_DEGREE_TRIPWIRE"


def degree_tripwire_session_on() -> bool:
    """Is the degree tripwire armed for the whole session (``JACOPY_DEGREE_TRIPWIRE=1``; the tripwire's census
    mode, ``JACOPY_DEGREE_TRIPWIRE_CENSUS``, implies it)?"""
    return (os.environ.get(DEGREE_TRIPWIRE_SWITCH, "").strip() == "1"
            or bool(os.environ.get("JACOPY_DEGREE_TRIPWIRE_CENSUS")))


@pytest.fixture(autouse=True)
def _degree_tripwire(request):
    session_on = degree_tripwire_session_on()
    if not session_on and request.node.get_closest_marker("degree_tripwire") is None:
        yield
        dt = sys.modules.get("_degree_tripwire")
        if dt is not None and dt.installed():  # a test installed it by hand: off again for the next test
            dt.uninstall()
        return
    try:
        import _degree_tripwire as dt
    except ImportError:  # this conftest copied into a pytester session without the suite's modules
        yield
        return
    if session_on:
        dt.install()
    else:
        dt.arm()
    start = dt.mark()
    try:
        yield
    finally:
        found = dt.since(start)
        if not session_on:
            dt.uninstall()
            del dt.VIOLATIONS[start:]
    if found:
        sample = "; ".join(f"{k} {f}:{fn}:{line} ({w})" for k, f, fn, line, w in found[:3])
        pytest.fail(f"a library degree read outside THE degree judge (tests/_degree_tripwire.py): {len(found)} — "
                    f"e.g. {sample}", pytrace=False)


# --------------------------------------------------------------------- #
# The slow tier (lane TQ): tests/slow_tier.txt lists the slowest tests  #
# of the fast suite. They run with JACOPY_RUN_SLOW=1 (the slow suite)   #
# or JACOPY_RUN_SLOW_TIER=1 (the fast suite plus the tier; CI's         #
# per-push jobs) and are skipped otherwise. A ``keep`` line names a     #
# slow test that must stay in the fast tier (its loss check failed)     #
# with its own ceiling.                                                 #
# Timing ceilings are ADVISORY (Oğuzhan's decision, 2026-10-30): a     #
# fast-tier test or the whole fast suite above its ceiling is printed   #
# in the "slow tier" summary (OVER / WARN), never a failure; the report #
# is off in the slow suite, under the model oracle and in a run traced  #
# by the affected-test map tool. The list itself stays a failing check: #
# a listed id that names no test, or a listed static scanner, fails     #
# tests/test_slow_tier.py.                                              #
# --------------------------------------------------------------------- #

import ast as _ast  # noqa: E402
import contextlib as _contextlib  # noqa: E402
import pathlib as _pathlib  # noqa: E402
import time as _time  # noqa: E402

try:  # noqa: E402
    import resource as _resource
except ImportError:  # Windows: the process's own CPU time only
    _resource = None

SLOW_TIER_FILE = _pathlib.Path(__file__).with_name("slow_tier.txt")
#: one fast-tier test above WARN seconds is reported, above FAIL seconds the session fails
SLOW_TIER_WARN_S = 10.0
SLOW_TIER_FAIL_S = 15.0
#: the whole fast suite (sum of test durations; full runs only): reported above WARN, fails above FAIL
FAST_TOTAL_WARN_S = 750.0
FAST_TOTAL_FAIL_S = 1000.0
#: the ceilings above are CPU seconds (the test's process, all its threads, and the child processes it
#: waited for): the same tree is judged the same under ordinary machine load (F25G3 K1 K-2) -- not under
#: heavy swapping, whose page faults are system CPU time of the test (K-SAG F25-5 C: on a machine swapping
#: ~7.7 GB the wall time of every test rose ~1.45x and one test's CPU time from 14.2 s to 16.4 s). A test that
#: mostly WAITS (sleep, lock, join) costs no CPU, so wall time has a backstop: this factor x each ceiling
SLOW_TIER_WALL_FACTOR = 2.0
SLOW_TIER_RATCHET_NODE = "tests/conftest.py::slow_tier_ratchet"


#: the plugin name under which the affected-test map tool loads its line tracer
MAP_TRACER_PLUGIN = "_affected_plugin"


def _traced_by_the_map_tool(config) -> bool:
    """Is this session traced by the affected-test map tool (its tracer plugin is loaded)? Its timings
    are the tracer's, not the suite's: the slow-tier ceilings do not judge them."""
    return config.pluginmanager.has_plugin(MAP_TRACER_PLUGIN)


def _cpu_now() -> float:
    if _resource is None:
        return _time.process_time()
    s, c = _resource.getrusage(_resource.RUSAGE_SELF), _resource.getrusage(_resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def slow_tier_entries(path=SLOW_TIER_FILE):
    """``(ids, keep)`` from ``path``: a line is a node id (after a TAB, an annotation), or
    ``keep<TAB><ceiling s><TAB><node id>[<TAB>annotation]`` for a slow test that stays in the fast tier;
    ``#`` starts a comment line. ``None`` when the file does not exist (a copy of this conftest)."""
    if not path.exists():
        return None
    ids, keep = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if parts[0].strip() == "keep":
            keep[parts[2].strip()] = float(parts[1])
        else:
            ids.append(parts[0].strip())
    return ids, keep


def slow_tier_ids(path=SLOW_TIER_FILE):
    """The listed (slow-tier) node ids, or ``None`` when the file does not exist."""
    e = slow_tier_entries(path)
    return None if e is None else e[0]


def slow_tier_runs() -> bool:
    return bool(os.environ.get("JACOPY_RUN_SLOW") or os.environ.get("JACOPY_RUN_SLOW_TIER"))


def slow_tier_stale(ids, rootdir, collected=None, whole_files=()):
    """(id, why) for every listed id that names no test: a duplicate, a missing file, a class / function
    the file does not define (read statically), or, in a file this session collected whole, an id pytest
    did not collect (a parametrization that no longer exists)."""
    bad, seen, defs = [], set(), {}
    for nid in ids:
        if nid in seen:
            bad.append((nid, "listed twice"))
            continue
        seen.add(nid)
        f, _, rest = nid.partition("::")
        path = _pathlib.Path(rootdir) / f
        if not rest or not path.is_file():
            bad.append((nid, "no such test file"))
            continue
        if f not in defs:
            names: set = set()

            def walk(body, prefix):
                for n in body:
                    if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                        names.add(prefix + n.name)
                        if isinstance(n, _ast.ClassDef):
                            walk(n.body, prefix + n.name + "::")

            walk(_ast.parse(path.read_text(encoding="utf-8")).body, "")
            defs[f] = names
        if rest.split("[", 1)[0] not in defs[f]:
            bad.append((nid, "the file defines no such test"))
        elif collected is not None and f in whole_files and nid not in collected:
            bad.append((nid, "not collected"))
    return bad


#: calls that read source instead of running it: a test reaching one of them is a static scanner
_SCANNER_CALLS = {
    "ast": {"parse", "walk", "iter_child_nodes", "iter_fields", "NodeVisitor", "NodeTransformer"},
    "tokenize": {"tokenize", "generate_tokens", "open"},
    "inspect": {"getsource", "getsourcelines", "getsourcefile", "findsource"},
}


def static_scanner_reason(nodeid, rootdir):
    """Why the test ``nodeid`` is a static scanner (it reads source: ``ast``, ``tokenize``,
    ``inspect.getsource*``, the builtin ``compile``, a ``*.py`` glob), or ``None``.

    A static scanner never moves to the slow tier: the tier's loss check (recorded runs and the source
    lines a test RUNS) cannot see what a scanner READS, so listing one hides the only catcher of the
    pattern it scans for (F25G3 K1 K-1). The walk starts at the test function and follows every
    module-level function, class, method and fixture it names, in its own file and in the local test
    modules it imports from (``from test_x import f``, ``from _x import f``)."""
    rootdir = _pathlib.Path(rootdir)
    f, _, rest = nodeid.partition("::")
    parts = rest.split("[", 1)[0].split("::")
    modules: dict = {}

    def load(path):
        if path not in modules:
            tree = _ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else _ast.Module(body=[])
            defs, aliases, local = {}, {}, {}
            for n in tree.body:
                if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                    defs[n.name] = n
                if isinstance(n, _ast.ClassDef):
                    for m in n.body:
                        if isinstance(m, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                            defs[f"{n.name}.{m.name}"] = m
            for n in _ast.walk(tree):
                if isinstance(n, _ast.Import):
                    for a in n.names:
                        if a.name in _SCANNER_CALLS:
                            aliases[a.asname or a.name] = a.name
                elif isinstance(n, _ast.ImportFrom) and n.module and n.level == 0:
                    for a in n.names:
                        if n.module in _SCANNER_CALLS and a.name in _SCANNER_CALLS[n.module]:
                            aliases[a.asname or a.name] = (n.module, a.name)
                        elif "." not in n.module and (path.parent / f"{n.module}.py").is_file():
                            local[a.asname or a.name] = (path.parent / f"{n.module}.py", a.name)
            modules[path] = (defs, aliases, local)
        return modules[path]

    start = rootdir / f
    first = ".".join(parts[-2:]) if len(parts) > 1 else parts[0]
    if first not in load(start)[0]:
        return None
    todo, seen = [(start, first, parts[-2] if len(parts) > 1 else None)], set()
    while todo:
        path, name, cls = todo.pop()
        if (path, name) in seen:
            continue
        seen.add((path, name))
        defs, aliases, local = load(path)
        fn = defs.get(name)
        if fn is None:
            continue
        where = f"{path.name}::{name}"
        if isinstance(fn, _ast.ClassDef):  # a class it names: every method of it
            names = [f"{fn.name}.{m.name}" for m in fn.body if isinstance(m, (_ast.FunctionDef, _ast.AsyncFunctionDef))]
        else:
            names = [a.arg for a in fn.args.args + fn.args.kwonlyargs]  # fixtures by name
        for n in _ast.walk(fn):
            if isinstance(n, _ast.Attribute) and isinstance(n.value, _ast.Name):
                mod = aliases.get(n.value.id)
                if isinstance(mod, str) and n.attr in _SCANNER_CALLS[mod]:
                    return f"{where} calls {mod}.{n.attr}"
                if n.value.id in ("self", "cls") and cls is not None:
                    names.append(f"{cls}.{n.attr}")
            elif isinstance(n, _ast.Name):
                if isinstance(aliases.get(n.id), tuple):
                    return f"{where} calls {'.'.join(aliases[n.id])}"
                names.append(n.id)
            if isinstance(n, _ast.Call):
                if isinstance(n.func, _ast.Name) and n.func.id == "compile":
                    return f"{where} calls compile"
                if getattr(n.func, "attr", None) in ("glob", "rglob") and any(
                        isinstance(a, _ast.Constant) and isinstance(a.value, str) and ".py" in a.value
                        for a in n.args):
                    return f"{where} globs Python sources"
        for nm in names:
            if nm in defs:
                todo.append((path, nm, nm.split(".")[0] if "." in nm else cls))
            elif nm in local:
                todo.append((local[nm][0], local[nm][1], None))
    return None


class _SlowTier:
    """Registered by :func:`pytest_configure` when tests/slow_tier.txt exists."""

    def __init__(self, config, ids, keep=None):
        self.config = config
        self.ids = ids
        self.keep = dict(keep or {})
        self.listed = set(ids)
        self.rootdir = _pathlib.Path(str(config.rootpath)).resolve()
        self.collected = None
        self.whole_files: set = self._whole()
        self.durations: dict = {}  # wall seconds per node id (the reports' durations)
        self.cpu: dict = {}  # CPU seconds per node id (``jacopy_cpu_s``, carried by the reports)
        self._mark = None
        self.summary = None

    def _whole(self) -> set:
        out: set = set()
        for arg in self.config.args:
            if "::" in arg:
                continue
            p = (_pathlib.Path(self.config.invocation_params.dir) / arg).resolve()
            if p.is_dir():
                cands = p.rglob("test_*.py")
            elif p.is_file():
                cands = [p]
            else:
                continue
            for q in cands:
                with _contextlib.suppress(ValueError):
                    out.add(q.relative_to(self.rootdir).as_posix())
        return out

    @pytest.hookimpl(wrapper=True)
    def pytest_collection_modifyitems(self, session, config, items):
        # before -k / -m / --deselect: ``collected`` is what the arguments collect
        skip = pytest.mark.skip(reason="slow tier (tests/slow_tier.txt); set JACOPY_RUN_SLOW=1 to run")
        runs = slow_tier_runs()
        for item in items:
            if item.nodeid in self.listed:
                item.add_marker("slow_tier")
                if not runs:
                    item.add_marker(skip)
        self.collected = {i.nodeid for i in items}
        return (yield)

    def pytest_collectreport(self, report):
        # a test file skipped whole at collection (a module-level ``pytest.importorskip("sympy")`` without the
        # optional ``oracle`` extra: CI's wheel job) is not collected whole: its listed parametrizations cannot be
        # read off the collection; its functions are still checked statically
        if report.skipped and "::" not in report.nodeid:
            self.whole_files.discard(report.nodeid)

    def pytest_runtest_logstart(self, nodeid, location):
        self._mark = _cpu_now()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item, call):
        # where the test runs (a worker under xdist): its phase's CPU time rides on the report, which
        # xdist serializes with its attributes, to the controller that judges
        rep = yield
        now = _cpu_now()
        if self._mark is not None:
            rep.jacopy_cpu_s = now - self._mark
        self._mark = now
        return rep

    def pytest_runtest_logreport(self, report):
        if report.nodeid != SLOW_TIER_RATCHET_NODE:
            wall = float(report.duration or 0.0)
            cpu = getattr(report, "jacopy_cpu_s", None)
            self.durations[report.nodeid] = self.durations.get(report.nodeid, 0.0) + wall
            self.cpu[report.nodeid] = self.cpu.get(report.nodeid, 0.0) + (wall if cpu is None else float(cpu))

    @pytest.hookimpl(tryfirst=True)  # before the junit / outcome writers read the reports
    def pytest_sessionfinish(self, session, exitstatus):
        config = self.config
        # judged with JACOPY_RUN_SLOW_TIER too (CI's per-push wheel job; F25G3 K4 K-2): the listed tests are
        # left out below. Not judged: a worker (the controller judges), the slow suite (its slow tests are
        # not the fast tier) and the model oracle (every closure re-checked in models; other costs).
        # Not judged either: a run traced by the affected-test map tool (audit/tools/affected.py loads its
        # line tracer as the plugin ``_affected_plugin``), which inflates every test's CPU time ~1.6x (K-SAG
        # F25-5 C: the 09fdf2e map build measured 1328 test-s CPU where the plain fast run of the same tree
        # measured 822). The ceilings judge every plain fast run unchanged.
        if (hasattr(config, "workerinput") or os.environ.get("JACOPY_RUN_SLOW") or _STATE["on"]
                or _traced_by_the_map_tool(config)):
            return
        durs = {k: v for k, v in self.durations.items() if k not in self.listed}
        cpus = {k: self.cpu.get(k, v) for k, v in durs.items()}
        wf = SLOW_TIER_WALL_FACTOR

        def over(k, ceiling):
            cpu, wall = cpus[k], durs[k]
            if cpu > ceiling or wall > wf * ceiling:
                return f"{k}: {cpu:.1f} s CPU, {wall:.1f} s wall > {ceiling} s CPU (wall backstop {wf * ceiling:g} s)"
            return None

        problems, notes = [], []
        for k in sorted(durs, key=lambda k: -cpus[k]):
            if k in self.keep:
                if (why := over(k, self.keep[k])):
                    problems.append(f"{why}: its keep ceiling {self.keep[k]} s (tests/slow_tier.txt)")
                continue
            if (why := over(k, SLOW_TIER_FAIL_S)):
                problems.append(f"{why} (list it in tests/slow_tier.txt with its loss check, or make it faster)")
            elif cpus[k] > SLOW_TIER_WARN_S:
                notes.append(f"{k}: {cpus[k]:.1f} s CPU, {durs[k]:.1f} s wall > {SLOW_TIER_WARN_S} s CPU")
        files = {p.relative_to(self.rootdir).as_posix() for p in (self.rootdir / "tests").glob("test_*.py")}
        full = (bool(files) and files <= self.whole_files and not config.getoption("keyword")
                and not config.getoption("markexpr"))
        total, total_wall = sum(cpus.values()), sum(durs.values())
        if full and (total > FAST_TOTAL_FAIL_S or total_wall > wf * FAST_TOTAL_FAIL_S):
            problems.append(f"fast suite total {total:.0f} test-s CPU, {total_wall:.0f} test-s wall > "
                            f"{FAST_TOTAL_FAIL_S} test-s CPU (wall backstop {wf * FAST_TOTAL_FAIL_S:g})")
        elif full and total > FAST_TOTAL_WARN_S:
            notes.append(f"fast suite total {total:.0f} test-s CPU > {FAST_TOTAL_WARN_S} test-s")
        # the timing ceilings are ADVISORY (Oğuzhan's decision, 2026-10-30, MERGE-F25-6): a test or the
        # whole fast suite over its ceiling is reported, never a failing session node
        self.summary = {"total": total, "total_wall": total_wall, "full": full, "problems": problems,
                        "notes": notes}

    def pytest_terminal_summary(self, terminalreporter):
        s = self.summary
        if not s:
            return
        tr = terminalreporter
        tr.section("slow tier")
        tr.write_line(f"listed: {len(self.ids)}  fast-tier total: {s['total']:.0f} test-s CPU, "
                      f"{s['total_wall']:.0f} test-s wall"
                      + ("" if s["full"] else " (partial run: no total ceiling)"))
        for line in s["problems"]:
            tr.write_line("  OVER " + line + " [advisory: timing ceilings never fail the run]")
        for line in s["notes"]:
            tr.write_line("  WARN " + line)


def _register_slow_tier(config):
    config.addinivalue_line("markers", "slow_tier: listed in tests/slow_tier.txt; runs with JACOPY_RUN_SLOW=1")
    e = slow_tier_entries()
    if e is not None and not config.pluginmanager.has_plugin("slow_tier"):
        config.slow_tier = _SlowTier(config, *e)
        config.pluginmanager.register(config.slow_tier, "slow_tier")
