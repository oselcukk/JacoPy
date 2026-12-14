"""The single degree / order reading judge (K-SAG F26-T, stage T0.0).

A node's degree is read in ONE place: its intrinsic degree (its type, its ``degree`` attribute, its class,
an operator's degree) and the ``Graded`` declaration the registry gives it (exact, class) are read
together; where both are present and provably different, the declaration contradicts the node and no
proof path closes a goal that holds the node. The declaration-time guard
(``PropertyRegistry._order_declaration_conflict``) is only an early error message: soundness is the
reading's, so every row below is also checked with that guard switched off.

Rows: the open S rows of lane E's gates (K1 r3 leaf, KE r3 ``Lie(Y)``, K1 r4 S-1 / S-2 / S-3,
KE r4 S-1 / S-2). Each goal is TRUE by the node's type and FALSE under the declared degree.
"""
from __future__ import annotations

import pytest

import jacopy
from jacopy.algebra.derivation import Act, Derivation
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.frame import KroneckerDelta, frame
from jacopy.central.objects.metric import metric
from jacopy.central.objects.tensor import Tensor
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.properties import Graded, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

Z = Integer(0)
D_EXT, LIE = CARTAN_TM.d, CARTAN_TM.lie
PATHS = ("prove", "search", "eas", "certify", "show_equal")
N = Degree.var("n")


class MyForm(Form):
    pass


class TagForm(Form):
    def __init__(self, name):
        super().__init__(name, degree=1)
        self.tag = "t"


class MyVF(VectorField):
    def __init__(self, name):
        super().__init__(name)
        self.extra = 1


def _world():
    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    X, Y, V = vector_fields("X Y V")
    a2, b2 = forms("a2 b2", degree=1)
    s = Symbol("s")
    reg.declare(s, Graded(1))
    return dict(reg=reg, f2=f2, g2=g2, X=X, Y=Y, V=V, a2=a2, b2=b2, s=s)


def _run(path, lhs, rhs, eng, reg):
    try:
        if path == "prove":
            return prove(lhs, rhs, engine=eng, registry=reg)
        if path == "search":
            return prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
        if path == "eas":
            return prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
        if path == "certify":
            chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
            return certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
        if path == "show_equal":
            return show_equal(lhs, rhs, engine=eng, registry=reg)
    except jacopy.errors.JacoPyError:
        return None
    raise AssertionError(path)


def _closed(res) -> bool:
    if res is None:
        return False
    status = getattr(res, "status", None)
    return status == "CLOSED" if status is not None else True  # show_equal returns a chain


def _closed_paths(lhs, rhs, eng, reg):
    return [p for p in PATHS if _closed(_run(p, lhs, rhs, eng, reg))]


def _wedge_swap(x, y):
    return Wedge(x, y), Neg(Wedge(y, x))


def _leibniz(op, a, b, sign):
    second = Wedge(a, Act(op, b))
    return Act(op, Wedge(a, b)), Sum(Wedge(Act(op, a), b), Neg(second) if sign < 0 else second)


def _metric_affine(reg):
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    return metric_affine_engine(registry=reg)


def _frame_atoms():
    from jacopy.central.objects.connection import Connection
    from jacopy.packages.metric_affine.frame_components import connection_coefficient, connection_form
    from jacopy.packages.metric_affine.metric import metric as pmetric
    from jacopy.packages.metric_affine.nonmetricity_forms import nonmetricity_form

    fr, conn = frame("e"), Connection("nabla")
    return dict(Gamma=connection_coefficient(conn, fr, "a", "b", "c"), delta=KroneckerDelta("a", "b"),
                omega=connection_form(conn, fr, "a", "b"), Q=nonmetricity_form(conn, pmetric("g"), fr, "a", "b"))


def _declaring(how, subject, degree):
    """A step that declares ``Graded(degree)`` on ``subject`` (exact) or on its class; ``subject`` is a
    node, or a ``("pick", function of the world)`` pair (nodes such as a metric or ``d`` are callable)."""
    def step(w):
        subj = subject[1](w) if isinstance(subject, tuple) and subject[:1] == ("pick",) else subject
        if how == "class":
            w["reg"].declare_for_class(subj if isinstance(subj, type) else type(subj), Graded(degree))
        else:
            w["reg"].declare(subj, Graded(degree))
    return step


def _rows():
    """``{label: (setup, goal, engine)}``: ``setup(w)`` declares, ``goal(w)`` gives ``(lhs, rhs)``."""
    fa = _frame_atoms()
    tan = lambda w: tangent_engine(registry=w["reg"])  # noqa: E731
    ma = lambda w: _metric_affine(w["reg"])  # noqa: E731
    rows = {
        # K1 r3 leaf note: a 1-form declared of an even symbolic degree
        "K1r3 leaf a2 G2n: a2^a2 = 0": (_declaring("exact", ("pick", lambda w: w["a2"]), N * 2),
                                         lambda w: (Wedge(w["a2"], w["a2"]), Z), tan),
        "K1r3 leaf a2 G2n: a2^b2 = -b2^a2": (_declaring("exact", ("pick", lambda w: w["a2"]), N * 2),
                                              lambda w: _wedge_swap(w["a2"], w["b2"]), tan),
        # KE r3: an operator slot atom of degree 0 declared odd
        "KEr3 Lie(Y) G1: even Leibniz": (_declaring("exact", ("pick", lambda w: LIE(w["Y"])), 1),
                                         lambda w: _leibniz(LIE(w["Y"]), w["a2"], w["b2"], +1), tan),
    }
    # K1 r4 S-2 / KE r4 S-1: d (degree 1) declared even, exact and by its class
    for how, deg in (("exact", 0), ("exact", 2), ("class", 0)):
        rows[f"K1r4-S2 d {how} G{deg}: d d f2 = 0"] = (_declaring(how, D_EXT, deg),
                                                         lambda w: (Act(D_EXT, Act(D_EXT, w["f2"])), Z), tan)
        rows[f"K1r4-S2 d {how} G{deg}: odd Leibniz"] = (_declaring(how, D_EXT, deg),
                                                         lambda w: _leibniz(D_EXT, w["a2"], w["b2"], -1), tan)
    for lab, op in (("D(2)", Derivation("D", 2)), ("D(0)", Derivation("Dz", 0))):
        rows[f"KEr4-S1 {lab} G1: even Leibniz"] = (_declaring("exact", op, 1),
                                                    lambda w, op=op: _leibniz(op, w["a2"], w["b2"], +1), tan)
    # KE r4 S-1: a metric / a tensor declared odd
    g, T = metric("g"), Tensor("T", upper=0, lower=2)
    for how in ("exact", "class"):
        rows[f"KEr4-S1 g {how} G1: g(X,Y) s = s g(X,Y)"] = (
            _declaring(how, g, 1), lambda w: (Product(g(w["X"], w["Y"]), w["s"]), Product(w["s"], g(w["X"], w["Y"]))),
            tan)
        rows[f"KEr4-S1 T {how} G1: T(X,Y) s = s T(X,Y)"] = (
            _declaring(how, T, 1), lambda w: (Product(T(w["X"], w["Y"]), w["s"]), Product(w["s"], T(w["X"], w["Y"]))),
            tan)
    # K1 r4 S-1: the class route of function-typed and 1-form leaf classes
    for lab in ("Gamma", "delta"):
        atom = fa[lab]
        rows[f"K1r4-S1 {lab} class G1: {lab} s = s {lab}"] = (
            _declaring("class", atom, 1), lambda w, atom=atom: (Product(atom, w["s"]), Product(w["s"], atom)), ma)
    for lab in ("omega", "Q"):
        atom = fa[lab]
        for deg in (0, 2):
            rows[f"K1r4-S1 {lab} class G{deg}: {lab}^a2 = -a2^{lab}"] = (
                _declaring("class", atom, deg), lambda w, atom=atom: _wedge_swap(atom, w["a2"]), ma)
            rows[f"K1r4-S1 {lab} class G{deg}: {lab} s = -s {lab}"] = (
                _declaring("class", atom, deg), lambda w, atom=atom: (Product(atom, w["s"]), Neg(Product(w["s"], atom))),
                ma)

    # K1 r4 S-3: the declaration order: k.X accepted Graded(2) while k was Graded(2), then k a scalar
    def s3(w):
        k = Symbol("k")
        w["k"] = k
        w["reg"].declare(k, Graded(2))
        w["reg"].declare(Product(k, w["X"]), Graded(2))
        w["reg"].retract(k, Graded)
        w["reg"].declare(k, Scalar())

    rows["K1r4-S3 (k X)^V = -V^(k X)"] = (s3, lambda w: _wedge_swap(Product(w["k"], w["X"]), w["V"]), tan)

    # KE r4 S-2: an honest caller form / vector field with a conflicting Graded
    for deg in (0, 2):
        for lab, mk in (("MyForm", lambda: MyForm("ma", degree=1)), ("TagForm", lambda: TagForm("ma"))):
            def caller_setup(w, mk=mk, deg=deg):
                w["ma"] = mk()
                w["reg"].declare(w["ma"], Graded(deg))
            rows[f"KEr4-S2 {lab} G{deg}: ma^ma = 0"] = (caller_setup, lambda w: (Wedge(w["ma"], w["ma"]), Z), tan)
            rows[f"KEr4-S2 {lab} G{deg}: ma^b2 = -b2^ma"] = (caller_setup, lambda w: _wedge_swap(w["ma"], w["b2"]), tan)
            rows[f"KEr4-S2 {lab} G{deg}: ma s = -s ma"] = (
                caller_setup, lambda w: (Product(w["ma"], w["s"]), Neg(Product(w["s"], w["ma"]))), tan)
        for how in ("exact", "class"):
            def vf_setup(w, how=how, deg=deg):
                w["M"] = MyVF("M")
                if how == "class":
                    w["reg"].declare_for_class(MyVF, Graded(deg))
                else:
                    w["reg"].declare(w["M"], Graded(deg))
            rows[f"KEr4-S2 MyVF {how} G{deg}: M^Y = -Y^M"] = (vf_setup, lambda w: _wedge_swap(w["M"], w["Y"]), tan)
    return rows


ROWS = _rows()
#: rows whose declaration the guard still accepts (a caller's node is a leaf for the guard; the declaration
#: order of K1 r4 S-3): only the reading refuses them
READING_ONLY = tuple(k for k in ROWS if k.startswith(("KEr4-S2", "K1r4-S3")))


@pytest.fixture
def no_declaration_guard(monkeypatch):
    """The declaration-time order guards switched off (the joint degree check of gate r2 too): the reading
    alone must hold."""
    monkeypatch.setattr(PropertyRegistry, "_order_declaration_conflict",
                        lambda self, prop, expr=None, cls=None: None)
    monkeypatch.setattr(PropertyRegistry, "_degree_system_conflict", lambda self, prop, expr=None, cls=None: None)


def _check_row(label, *, early_refusal_allowed):
    """The row's declaration is refused when made (the guard's early message, asking the same judge) or,
    accepted, no path closes the goal (the reading)."""
    from jacopy.errors import ConflictingDeclarationError

    setup, goal, engine = ROWS[label]
    w = _world()
    try:
        setup(w)
    except ConflictingDeclarationError:
        assert early_refusal_allowed, label
        return
    lhs, rhs = goal(w)
    assert _closed_paths(lhs, rhs, engine(w), w["reg"]) == [], label


@pytest.mark.parametrize("label", list(ROWS))
def test_a_declaration_contradicting_the_node_closes_no_path(label):
    _check_row(label, early_refusal_allowed=True)


@pytest.mark.parametrize("label", list(ROWS))
def test_the_reading_holds_without_the_declaration_guard(label, no_declaration_guard):
    _check_row(label, early_refusal_allowed=False)


def test_the_guard_asks_the_same_judge_and_refuses_the_library_rows_early():
    """Every library-node row is refused when declared (the guard reads the judge: an operator's own
    degree, a tensor's 0, a class whose instances carry a degree); the caller rows and the declaration-order
    row are accepted and refused by the reading."""
    from jacopy.errors import ConflictingDeclarationError

    late = []
    for label, (setup, _, _) in ROWS.items():
        w = _world()
        try:
            setup(w)
        except ConflictingDeclarationError:
            continue
        late.append(label)
    assert sorted(late) == sorted(READING_ONLY)


def test_a_symbolic_declaration_closes_only_on_its_stated_equation():
    """``d`` declared ``Graded(n)``: read as degree 1 (an equation n = 1, Q-T00-2); the CLOSED states it in
    ``requires`` as the caller's assumption, on every path that returns a result."""
    w = _world()
    w["reg"].declare(D_EXT, Graded(N))
    eng = tangent_engine(registry=w["reg"])
    for lhs, rhs in ((Act(D_EXT, Act(D_EXT, w["f2"])), Z), _leibniz(D_EXT, w["a2"], w["b2"], -1)):
        assert _closed_paths(lhs, rhs, eng, w["reg"]) == list(PATHS)
        for path in ("prove", "search", "eas", "certify"):
            res = _run(path, lhs, rhs, eng, w["reg"])
            text = " | ".join(str(x) for x in res.requires)
            assert "its declared degree n equals its own degree 1" in text, (path, text)


def _agreeing_rows():
    """The same goals where the declaration AGREES with the node (or there is none): CLOSED on every path."""
    fa = _frame_atoms()
    tan = lambda w: tangent_engine(registry=w["reg"])  # noqa: E731
    ma = lambda w: _metric_affine(w["reg"])  # noqa: E731
    none = lambda w: None  # noqa: E731
    g = metric("g")
    rows = {
        "a2 G1: a2^a2 = 0": (_declaring("exact", ("pick", lambda w: w["a2"]), 1),
                             lambda w: (Wedge(w["a2"], w["a2"]), Z), tan),
        "a2 Gn (equation n = 1): a2^b2 = -b2^a2": (_declaring("exact", ("pick", lambda w: w["a2"]), N),
                                                   lambda w: _wedge_swap(w["a2"], w["b2"]), tan),
        "d G1: d d f2 = 0": (_declaring("exact", D_EXT, 1), lambda w: (Act(D_EXT, Act(D_EXT, w["f2"])), Z), tan),
        "d undeclared: odd Leibniz": (none, lambda w: _leibniz(D_EXT, w["a2"], w["b2"], -1), tan),
        "D(2) G2: even Leibniz": (_declaring("exact", Derivation("D", 2), 2),
                                  lambda w: _leibniz(Derivation("D", 2), w["a2"], w["b2"], +1), tan),
        "g G0: g(X,Y) s = s g(X,Y)": (_declaring("exact", g, 0),
                                      lambda w: (Product(g(w["X"], w["Y"]), w["s"]), Product(w["s"], g(w["X"], w["Y"]))),
                                      tan),
        "Gamma exact G0: Gamma s = s Gamma": (_declaring("exact", fa["Gamma"], 0),
                                              lambda w: (Product(fa["Gamma"], w["s"]), Product(w["s"], fa["Gamma"])), ma),
        "omega undeclared: omega^a2 = -a2^omega": (none, lambda w: _wedge_swap(fa["omega"], w["a2"]), ma),
        "MyForm G1: ma^ma = 0": (lambda w: (w.__setitem__("ma", MyForm("ma", degree=1)),
                                            w["reg"].declare(w["ma"], Graded(1))),
                                 lambda w: (Wedge(w["ma"], w["ma"]), Z), tan),
        "MyVF class G1: M^Y = -Y^M": (lambda w: (w.__setitem__("M", MyVF("M")), w["reg"].declare_for_class(MyVF, Graded(1))),
                                      lambda w: _wedge_swap(w["M"], w["Y"]), tan),
    }
    return rows


AGREEING = _agreeing_rows()


@pytest.mark.parametrize("label", list(AGREEING))
def test_an_agreeing_or_absent_declaration_keeps_the_true_row_closed(label):
    setup, goal, engine = AGREEING[label]
    w = _world()
    setup(w)
    lhs, rhs = goal(w)
    assert _closed_paths(lhs, rhs, engine(w), w["reg"]) == list(PATHS), label


# --------------------------------------------------------------------- #
# Wrong fixes: each takes one part of the judge away and a false row closes
# --------------------------------------------------------------------- #


def _closing_rows(labels):
    """The labels whose goal closes on some path (the declaration guard switched off by the caller)."""
    out = []
    for label in labels:
        setup, goal, engine = ROWS[label]
        w = _world()
        setup(w)
        lhs, rhs = goal(w)
        if _closed_paths(lhs, rhs, engine(w), w["reg"]):
            out.append(label)
    return out


def _no_conflict(expr, reading, kind="unknown"):
    return reading  # WRONG-FIX: a declaration is never compared with the node's own degree


def _skip_atoms(orig):
    def wrapped(expr, registry, typed):
        if expr.is_atom:
            return None  # WRONG-FIX: the judge asks compounds only (the old _compound_graded_conflict scope)
        return orig(expr, registry, typed)
    return wrapped


def _function_and_form_only(orig):
    def wrapped(expr, typed, operator, registry=None):
        if typed.kind not in ("function", "zero", "form", "valued_form"):
            return None  # WRONG-FIX: the old kind scope (no vector, multivector, tensor, operator)
        return orig(expr, typed, operator, registry)
    return wrapped


def _tensor_degree_free(orig):
    def wrapped(expr, typed, operator, registry=None):
        if typed.kind == "tensor":
            return None  # WRONG-FIX: a tensor carries no order degree (Q-T00-1 undone)
        return orig(expr, typed, operator, registry)
    return wrapped


_SAMPLES = ("K1r3 leaf a2 G2n: a2^a2 = 0", "K1r4-S2 d exact G0: d d f2 = 0", "KEr4-S1 g exact G1: g(X,Y) s = s g(X,Y)",
            "K1r4-S1 Gamma class G1: Gamma s = s Gamma", "K1r4-S3 (k X)^V = -V^(k X)", "KEr4-S2 MyForm G0: ma^ma = 0",
            "KEr4-S2 MyVF exact G2: M^Y = -Y^M", "KEr3 Lie(Y) G1: even Leibniz", "KEr4-S1 D(2) G1: even Leibniz")


@pytest.mark.parametrize("mutant, closes", [
    ("no_conflict", _SAMPLES),
    ("compounds_only", ("K1r3 leaf a2 G2n: a2^a2 = 0", "K1r4-S2 d exact G0: d d f2 = 0",
                        "KEr4-S1 g exact G1: g(X,Y) s = s g(X,Y)", "K1r4-S1 Gamma class G1: Gamma s = s Gamma",
                        "KEr4-S2 MyForm G0: ma^ma = 0", "KEr4-S2 MyVF exact G2: M^Y = -Y^M")),
    ("function_and_form_only", ("KEr4-S2 MyVF exact G2: M^Y = -Y^M",
                                "K1r4-S2 d exact G0: d d f2 = 0", "KEr4-S1 g exact G1: g(X,Y) s = s g(X,Y)")),
    # (the declaration-order row k·X is held twice since F26-T T0.0 gate r1: a library node with Expr edges whose
    # type gives no degree refuses any declaration when read, KT K-4)
    ("function_and_form_only+edged_free", ("K1r4-S3 (k X)^V = -V^(k X)",)),
    ("operator_degree_unread", ("K1r4-S2 d exact G0: d d f2 = 0", "KEr4-S1 D(2) G1: even Leibniz")),
    # (L_Y carries the Expr edge Y: held twice since F26-T T0.0 gate r1, KT K-4)
    ("operator_degree_unread+edged_free", ("KEr3 Lie(Y) G1: even Leibniz",)),
    ("tensor_degree_free", ("KEr4-S1 g exact G1: g(X,Y) s = s g(X,Y)", "KEr4-S1 T exact G1: T(X,Y) s = s T(X,Y)")),
])
def test_wrong_fix_each_part_of_the_judge_is_load_bearing(mutant, closes, monkeypatch, no_declaration_guard):
    import jacopy.central.objects.kind as K

    if mutant == "no_conflict":
        monkeypatch.setattr(K, "_judged", _no_conflict)
    elif mutant == "compounds_only":
        monkeypatch.setattr(K, "_graded_conflict", _skip_atoms(K._graded_conflict))
    elif mutant.startswith("function_and_form_only"):
        monkeypatch.setattr(K, "_exterior_degree", _function_and_form_only(K._exterior_degree))
        if mutant.endswith("edged_free"):
            monkeypatch.setattr(K, "_edged_library_node", lambda expr: False)  # WRONG-FIX: KT K-4 undone
    elif mutant.startswith("operator_degree_unread"):
        # WRONG-FIX: an operator's own degree unread
        monkeypatch.setattr(K, "_operator_degree", lambda expr, typed=None, registry=None: None)
        if mutant.endswith("edged_free"):
            monkeypatch.setattr(K, "_edged_library_node", lambda expr: False)  # WRONG-FIX: KT K-4 undone
    elif mutant == "tensor_degree_free":
        monkeypatch.setattr(K, "_exterior_degree", _tensor_degree_free(K._exterior_degree))
    assert sorted(_closing_rows(closes)) == sorted(closes), mutant


def test_wrong_fix_without_the_stated_equation_the_symbolic_closed_is_silent(monkeypatch):
    """The equation of a symbolic declaration is what makes its CLOSED conditional: dropped, ``requires``
    names the declaration but not the equation."""
    import jacopy.core.trust as trust

    monkeypatch.setattr(trust, "note_user_assumption", lambda subject, statement: None)  # WRONG-FIX
    w = _world()
    w["reg"].declare(D_EXT, Graded(N))
    res = _run("prove", Act(D_EXT, Act(D_EXT, w["f2"])), Z, tangent_engine(registry=w["reg"]), w["reg"])
    assert _closed(res)
    assert "equals its own degree" not in " | ".join(str(x) for x in res.requires)
