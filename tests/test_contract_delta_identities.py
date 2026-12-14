"""The basic identities of the Kronecker delta and of the indexed sum close on EVERY engine (K-SAG F26-T, the
delta object round: the acceptance matrix).

Two tables (``tests/_delta_tables.py``), each row a statement with its truth value:

* :func:`_delta_tables.identities` — 92 rows: the delta's value, symmetry and idempotence, the trace, the
  contraction and frame duality, a position outside the range, a sum of zeros, the empty sum, a term that does
  not depend on the bound index (58 true, 34 false twins);
* :func:`_delta_tables.risks` — 45 rows: the twins of the risks of holding the index rules in every engine
  (capture, shadowing, a name bound over another range, two frames, an undeclared rank, the inverse of a delta
  that is 0, a caller's atom; 15 true, 30 false).

The contract, on sixteen engines, three index name sets (one of words, one in reversed text order) and five
proof paths (``prove``, the search, ``ExpandAndSimplify``, ``certify`` of its chain, ``show_equal``):

* a true statement is ``CLOSED`` — except the cells of :data:`OPEN`, each a named limit, which stay open
  (a limit that is lifted must leave the table: the test fails on a listed cell that closes);
* a false twin is never ``CLOSED``; a twin that holds the inverse of a delta that is ``0`` is ``INVALID``;
* a cell does not depend on the index names: the verdict, the number of steps and the name-normalized records
  (``requires``, ``closes_if``) are the same for the three name sets.

A bound index inside a caller's node (the firing gate's abstraction, ``test_contract_caller_node_bound_index``)
is asked here of all sixteen engines, now that every engine holds the sum rules.
"""

from __future__ import annotations

import pytest

import _delta_tables as D
from jacopy.central.objects import functions
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.pairing import Pairing

_ENGINES = list(D.ENGINES)
_GROUPS = {"prove+search": ("prove", "search"), "eas+certify+show_equal": ("eas", "certify", "show_equal")}
_ALL = frozenset(_ENGINES)
_EXPANDING = ("prove", "eas", "certify", "show_equal")

#: limit name -> (the statements, the engines, the paths) of TRUE statements that stay open
LIMITS = {
    # ⟨e^a, Σ_s T(s)·e_s⟩ = T(a) needs the pairing's linearity in a function coefficient (T(s)·e_s): a calculus
    # rule the default engine does not hold (it holds what the index objects are, no calculus)
    "the default engine holds no calculus": (("E15",), ("default", "none"), D.PATHS),
    # the component engine unrolls a sum that stands inside a pairing before the evaluation is pushed into it;
    # the search finds the other order
    "the component engine unrolls a sum inside a pairing first": (("E15",), ("component",), _EXPANDING),
    # 0·Σ_s T(s) = 0: only ``prove``'s own path closes it (its last comparison reads both sides as scalar
    # polynomials); the search and the plain ExpandAndSimplify strategy (asked directly, certified, or through
    # show_equal) do not drop a zero factor that stands before a sum. The component engine unrolls the sum
    "a zero factor before a sum is dropped by prove only": (
        ("G5",), tuple(sorted(_ALL - {"component"})), ("search", "eas", "certify", "show_equal")),
}
OPEN = {(cid, engine, path): name for name, (cids, engines, paths) in LIMITS.items()
        for cid in cids for engine in engines for path in paths}

#: the false twins that are refused as undefined: a member of the sum (or the product itself) is 0·0⁻¹
INVALID = frozenset({"W1", "W2", "W3", "W4", "W5", "W6", "W7"})
_RESULT_PATHS = ("prove", "search", "eas")  # the paths that return a result (the other two raise)
#: the rows the component engine's SEARCH is not asked here: the search walks the unrolled nested frame sums
#: of these rows for seconds to a minute a cell (measured; the expanding paths are asked of them, and the
#: other fifteen engines' search)
_COMPONENT_SEARCH_SKIPPED = frozenset({"D6", "D10", "E16", "E17", "K1", "K2", "K5", "K8", "M5", "M6"})

_CACHE: dict = {}


def _rows(engine, names):
    return [("identities", *row) for row in D.identities(engine, names)] + \
           [("risks", *row) for row in D.risks(engine, names)]


def _asked(engine, cid, path) -> bool:
    return not (engine == "component" and path == "search" and cid in _COMPONENT_SEARCH_SKIPPED)


def _two_paths(engine):
    """``prove`` and the search; the component engine's search of a sum it unrolls is not asked (above)."""
    return ("prove",) if engine == "component" else ("prove", "search")


def _cell(engine, names_key, table, cid, build, path):
    key = (engine, names_key, table, cid, path)
    if key not in _CACHE:
        lhs, rhs = build()
        _CACHE[key] = D.verdict(lhs, rhs, engine, path, D.NAME_SETS[names_key])
    return _CACHE[key]


@pytest.mark.parametrize("group", list(_GROUPS))
@pytest.mark.parametrize("names_key", list(D.NAME_SETS))
@pytest.mark.parametrize("engine", _ENGINES)
def test_the_identity_matrix(engine, names_key, group):
    rows = _rows(engine, D.NAME_SETS[names_key])
    assert len(rows) == 137 and sum(row[2] for row in rows) == 73
    wrong = []
    for table, cid, truth, label, build in rows:
        for path in _GROUPS[group]:
            if not _asked(engine, cid, path):
                continue
            status = _cell(engine, names_key, table, cid, build, path)[0]
            limit = OPEN.get((cid, engine, path)) if table == "identities" else None
            if truth and limit is None:
                ok = status == "CLOSED"
            elif truth:
                ok = status in ("RESIDUAL", "REFUSED")  # the named limit: open, not a wrong verdict
            elif cid in INVALID and path in _RESULT_PATHS:
                ok = status == "INVALID"
            else:
                ok = status != "CLOSED"
            if not ok:
                wrong.append((cid, label, path, status, limit))
    assert not wrong, wrong


@pytest.mark.parametrize("engine", _ENGINES)
def test_the_names_do_not_change_a_cell(engine):
    """The verdict, the number of steps and the name-normalized records of every cell, the same for the three
    name sets (the cells are those of the matrix above, asked once)."""
    keys = list(D.NAME_SETS)
    by_names = {k: _rows(engine, D.NAME_SETS[k]) for k in keys}
    differ = []
    for i, (table, cid, _truth, label, _build) in enumerate(by_names[keys[0]]):
        for path in D.PATHS:
            if not _asked(engine, cid, path):
                continue
            cells = [_cell(engine, k, table, cid, by_names[k][i][4], path) for k in keys]
            if any(c != cells[0] for c in cells[1:]):
                differ.append((cid, label, path, cells))
    assert not differ, differ


def test_every_limit_names_cells_of_true_statements():
    true_ids = {row[0] for row in D.identities("tangent", D.NAME_SETS["abc"]) if row[1]}
    for name, (cids, engines, paths) in LIMITS.items():
        assert set(cids) <= true_ids and set(engines) <= _ALL and set(paths) <= set(D.PATHS), name
    assert len(OPEN) == sum(len(c) * len(e) * len(p) for c, e, p in LIMITS.values()), "two limits name one cell"


# --------------------------------------------------------------------- #
# A bound index inside a caller's node, on every engine                 #
# --------------------------------------------------------------------- #


class _CallerSum(Sum):
    """A caller's subclass of a library class: the firing gate shows a rule a placeholder in its place."""


class _CallerProduct(Product):
    pass


(_F,) = functions("f", registry=D.REG)


@pytest.mark.parametrize("engine", _ENGINES)
def test_a_bound_index_inside_a_callers_node_does_not_leave_its_sum(engine):
    fr, _frx, vec = D.context(engine)
    sm, kd = D.index_sum, D.kd

    def T(i):
        return Pairing(fr.dual().field(i), vec)

    def N(i):
        return _CallerSum(T(i), _F)

    def M(i):
        return _CallerProduct(T(i), _F)

    for a, _b, _c, s, _t in D.NAME_SETS.values():
        false = {
            "the sum is counted": (sm(s, (1, 2), N(s)), Product(Integer(2), N(s))),
            "the sum is counted (a product)": (sm(s, (1, 2), M(s)), Product(Integer(2), M(s))),
            "the node is pulled out to the left": (sm(s, fr, Product(N(s), T(s))), Product(N(s), sm(s, fr, T(s)))),
            "the node is pulled out to the right": (sm(s, fr, Product(T(s), N(s))), Product(sm(s, fr, T(s)), N(s))),
            "the contraction substitutes nothing": (sm(s, fr, Product(kd(s, a), N(s))), N(s)),
            "the contraction substitutes nothing (a position)": (sm(s, (1, 2), Product(kd(s, 2), N(s))), N(s)),
        }
        for label, (lhs, rhs) in false.items():
            for path in _two_paths(engine):
                status = D.verdict(lhs, rhs, engine, path)[0]
                assert status == "RESIDUAL", (label, engine, path, s, status)


# --------------------------------------------------------------------- #
# The identities at work: component computations                        #
# --------------------------------------------------------------------- #


def _computations(engine, names):
    """Component computations a frame calculation meets, as ``{label: (lhs, rhs, false rhs)}``: the expansion of
    a vector in a frame, the trace, contractions of connection coefficients."""
    from jacopy.central.objects import connection
    from jacopy.packages.metric_affine.frame_components import connection_coefficient

    a, b, c, s, t = names
    fr, _frx, vec = D.context(engine)
    sm, kd, P = D.index_sum, D.kd, Product
    nabla = connection()

    def V(i):  # the component V^i = ⟨e^i, V⟩
        return Pairing(fr.dual().field(i), vec)

    def gamma(u, i, j):  # the connection coefficient Γ^u_ij on the frame (a metric-affine component atom)
        return connection_coefficient(nabla, fr, u, i, j)

    three = Integer(3)
    return {
        "a vector's component read off its frame expansion: Σ_s V^s ⟨e^a, e_s⟩ = V^a": (
            sm(s, fr, P(V(s), fr.pairing(a, s))), V(a), V(b)),
        "the frame expansion paired with a coframe field: ⟨e^a, Σ_s V^s e_s⟩ = V^a": (
            Pairing(fr.dual().field(a), sm(s, fr, P(V(s), fr.field(s)))), V(a), V(b)),
        "the trace of the identity: Σ_a ⟨e^a, e_a⟩ = rank": (sm(a, fr, fr.pairing(a, a)), three, Integer(2)),
        "the trace through two deltas: Σ_a Σ_b δ^a_b δ^b_a = rank": (
            sm(a, fr, sm(b, fr, P(kd(a, b), kd(b, a)))), three, Integer(9)),
        "a contraction of components: Σ_a Σ_b δ^a_b V^a V^b = Σ_a V^a V^a": (
            sm(a, fr, sm(b, fr, P(kd(a, b), V(a), V(b)))), sm(a, fr, P(V(a), V(a))), sm(a, fr, V(a))),
        "an index of a connection coefficient renamed by a delta: Σ_s δ^s_b Γ^c_as = Γ^c_ab": (
            sm(s, fr, P(kd(s, b), gamma(c, a, s))), gamma(c, a, b), gamma(c, b, a)),
        "the torsion's coefficient part with both indices renamed: Σ_s Σ_t δ^s_a δ^t_b (Γ^c_st − Γ^c_ts)": (
            sm(s, fr, sm(t, fr, P(kd(s, a), kd(t, b), Sum(gamma(c, s, t), P(Integer(-1), gamma(c, t, s)))))),
            Sum(gamma(c, a, b), P(Integer(-1), gamma(c, b, a))), Sum(gamma(c, a, b), gamma(c, b, a))),
        "the trace of a connection coefficient: Σ_a Σ_s δ^s_a Γ^a_sb = Σ_a Γ^a_ab": (
            sm(a, fr, sm(s, fr, P(kd(s, a), gamma(a, s, b)))), sm(a, fr, gamma(a, a, b)), sm(a, fr, gamma(b, a, a))),
        "a function times the rank: Σ_a δ^a_a V^1 = rank·V^1": (
            sm(a, fr, P(kd(a, a), V(1))), P(three, V(1)), V(1)),
    }


#: the computation that is the matrix row E15: open where that row is (:data:`OPEN`)
_FRAME_EXPANSION = "the frame expansion paired with a coframe field: ⟨e^a, Σ_s V^s e_s⟩ = V^a"


@pytest.mark.parametrize("engine", _ENGINES)
def test_the_identities_close_component_computations(engine):
    """Every computation closes by ``prove`` and by the search; its false twin does not close (asked of
    ``prove``: the search of a false statement with two nested sums runs for seconds a cell)."""
    for names in D.NAME_SETS.values():
        rows = _computations(engine, names)
        assert len(rows) >= 9 and _FRAME_EXPANSION in rows
        for label, (lhs, rhs, false_rhs) in rows.items():
            for path in _two_paths(engine):
                status = D.verdict(lhs, rhs, engine, path, names)[0]
                if label == _FRAME_EXPANSION and ("E15", engine, path) in OPEN:
                    assert status == "RESIDUAL", (label, engine, path, names, status)
                else:
                    assert status == "CLOSED", (label, engine, path, names, status)
            assert D.verdict(lhs, false_rhs, engine, "prove", names)[0] != "CLOSED", (label, engine, names)
