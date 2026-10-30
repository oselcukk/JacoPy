"""Ratchet: a structure declaration a decision reads off an object is recorded (K-SAG F25-S).

A library object can carry a fact it was built with: a bracket calculus whose
bracket is skew-symmetric (``d`` alternating) or right-Leibniz (``L_X`` splits
products). The object carries WHY the fact holds as a typed source, and every
decision that uses the fact hands it to ONE channel,
:func:`jacopy.core.trust.rely_on`:

* a library fact by construction (the Lie bracket of vector fields): no record;
* a structure's declaration (the ``d`` of ``C.with_declarations("antisymmetric")``):
  the requirement the structure's own declared rule records, so a goal closed
  by ``simplify`` / an empty engine and the same goal closed in the
  structure's own engine carry the SAME requirements (T1 R-2, simplify <= prove,
  in its record direction), and a theorem built from either path is cited
  under the same conditions;
* anything else (a bare flag, a caller's text, a fact minted for another
  bracket, a licence the structure does not declare): the caller's assumption.

AST part: every library read of a calculus source or of a flag such a source
explains is a listed site, and a source read is always handed to ``rely_on``;
a library calculus never states a source as free text.
"""

from __future__ import annotations

import ast
import pathlib
import pickle

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algorithms.simplify import simplify
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.algebroid.calculus import algebroid_calculus
from jacopy.central.calculus import BracketCalculus
from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
from jacopy.central.objects import Bundle, forms, functions, vector_fields
from jacopy.central.objects.bundle import TM
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.core.trust import ConstructionFact, StructureDeclaration, UserDeclaration
from jacopy.errors import JacoPyTypeError
from jacopy.proof.declarations import Licence
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.registry_facts import facts_from_log
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition, check_citation

ROOT = pathlib.Path(jacopy.__file__).parent


def _c():
    reg = PropertyRegistry()
    C = algebroid("C", Bundle("C"), declare=("leibniz",))
    (u,) = C.sections("u")
    (m,) = forms("m", degree=1, bundle=C.bundle)
    return reg, C, u, m


def _record(res):
    """The requirements as comparable content: kind, name, key, owner identity."""
    from jacopy.core.trust import key_of, owner_of

    return {(a.kind, a.name, repr(key_of(a)), id(owner_of(a)) if owner_of(a) is not None else None)
            for a in res.requires}


def _antisymmetry_record(res, structure):
    from jacopy.core.trust import key_of

    return [a for a in res.requires
            if a.kind == "declared" and a.owner is structure
            and isinstance(key_of(a), tuple) and key_of(a)[:1] == ("AntisymmetryDeclaration",)]


def _nodes(C2, u, m):
    d2 = algebroid_calculus(C2).d
    return {
        "(d2 m)(u,u), caller-flagged alternating": MultiEval(Act(d2, m), u, u, slot_kind="vector", alternating=True),
        "(d2 m)(u,u)": MultiEval(Act(d2, m), u, u, slot_kind="vector"),
    }


def _paths_agree() -> bool:
    """For each node: the empty engine, the twin's own engine and the
    simplify path carry the SAME record, and it is the twin's antisymmetry."""
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    for name, node in _nodes(C2, u, m).items():
        r0 = prove(node, Integer(0), engine=ExpansionEngine([]), registry=reg)
        r1 = prove(node, Integer(0), engine=algebroid_engine(C2, registry=reg), registry=reg)
        assert r0.closed and r1.closed, name
        if _record(r0) != _record(r1) or not _antisymmetry_record(r0, C2):
            return False
        with track_reads() as log:
            assert simplify(node, reg) == Integer(0), name
        facts = facts_from_log(log)
        if not any(type(f) is StructureDeclaration and f.structure is C2 and f.flag == "antisymmetric"
                   for f in facts):
            return False
    return True


# --------------------------------------------------------------------- #
# The record is the same on every path                                  #
# --------------------------------------------------------------------- #


def test_the_twin_d_records_its_declaration_on_every_path():
    assert _paths_agree()


def test_wrong_fix_closing_the_channel_is_seen(monkeypatch):
    # the channel switched off (a structure declaration read silently): the paths disagree
    import jacopy.core.trust as trust

    monkeypatch.setattr(trust, "note_structure_declaration", lambda structure, flag: None)
    assert not _paths_agree()


def test_wrong_fix_reading_a_declaration_as_a_library_fact_is_seen(monkeypatch):
    # the old split (a declaration counted as a fact): the empty engine records nothing
    import jacopy.core.trust as trust

    original = trust.rely_on

    def as_fact(source, of, subject, statement, **kw):
        if type(source) is Licence:
            return None
        return original(source, of, subject, statement, **kw)

    monkeypatch.setattr(trust, "rely_on", as_fact)
    assert not _paths_agree()


def test_a_theorem_from_either_path_is_cited_under_the_same_conditions():
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    node = _nodes(C2, u, m)["(d2 m)(u,u)"]
    r0 = prove(node, Integer(0), engine=ExpansionEngine([]), registry=reg)
    r1 = prove(node, Integer(0), engine=algebroid_engine(C2, registry=reg), registry=reg)
    t0 = Theorem("t0", "d2(m)(u,u) = 0 (simplify)", node, Integer(0), r0.chain).with_structural_requires(reg)
    t1 = Theorem("t1", "d2(m)(u,u) = 0 (engine)", node, Integer(0), r1.chain).with_structural_requires(reg)
    assert set(t0.requires) == set(t1.requires)
    for t in (t0, t1):
        assert check_citation(t, algebroid_engine(C2, registry=reg), registry=reg).ok
        # an engine without the twin's antisymmetry rule does not license it
        assert not check_citation(t, ExpansionEngine([]), registry=reg).ok
        assert not check_citation(t, algebroid_engine(C, registry=reg), registry=reg).ok
    # the citation path (MERGE-F25-2 b): an engine offering t0 without the twin's rule
    # cannot cite it, and the goal still closes only with the declaration recorded
    c = prove(node, Integer(0), engine=ExpansionEngine([TheoremDefinition(t0)]), registry=reg)
    assert c.closed and _antisymmetry_record(c, C2)
    # cited where it is citable (the twin's own engine): the record flows in
    eng = algebroid_engine(C2, registry=reg)
    eng.register(TheoremDefinition(t0))
    c = prove(node, Integer(0), engine=eng, registry=reg)
    assert c.closed and _record(c) >= _record(r1)


def test_simplify_is_never_stronger_than_prove_in_its_records():
    # T1 R-2, record direction: whatever simplify closes through a structure
    # declaration, prove closes with that declaration recorded — on the empty
    # engine and on the structure's own engine alike
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    X = C2.sections("x")[0]
    d2 = algebroid_calculus(C2).d
    corpus = list(_nodes(C2, u, m).values()) + [
        MultiEval(Act(d2, m), X, X, slot_kind="vector"),
        Product(Integer(2), MultiEval(Act(d2, m), u, u, slot_kind="vector")),
        Neg(MultiEval(Act(d2, m), u, u, slot_kind="vector")),
    ]
    for node in corpus:
        with track_reads() as log:
            zero = simplify(node, reg) == Integer(0)
        if not zero:
            continue
        assert any(type(f) is StructureDeclaration for f in facts_from_log(log)), node
        r0 = prove(node, Integer(0), engine=ExpansionEngine([]), registry=reg)
        assert r0.closed and _antisymmetry_record(r0, C2), node
        r1 = prove(node, Integer(0), engine=algebroid_engine(C2, registry=reg), registry=reg)
        if r1.closed:
            assert _record(r0) == _record(r1), node


# --------------------------------------------------------------------- #
# Library fact / declaration / caller claim: one split, one channel     #
# --------------------------------------------------------------------- #


def _read(fn):
    """``fn()`` and the declarations it used (registry answers left out)."""
    from jacopy.proof.registry_facts import RegistryFact

    with track_reads() as log:
        out = fn()
    return out, tuple(f for f in facts_from_log(log) if type(f) is not RegistryFact)


def test_the_lie_bracket_is_skew_by_construction_no_record():
    value, facts = _read(lambda: CARTAN_TM.d.alternating_values)
    assert value == "inherit" and facts == ()
    X, Y = vector_fields("X Y")
    (f,) = functions("f", registry=PropertyRegistry())
    _, facts = _read(lambda: CARTAN_TM.lie(X).splits_over_product(Product(f, Y), None))
    assert facts == ()


def test_a_bare_flag_and_a_text_source_are_the_callers_claim():
    for calc in (
        BracketCalculus("Bare", anchor=lambda X: X, bracket=lie_bracket, skew=True),
        BracketCalculus("Text", anchor=lambda X: X, bracket=lie_bracket, skew=True,
                        skew_source="the Lie bracket of vector fields is skew by construction"),
        BracketCalculus("Undeclared", anchor=lambda X: X, bracket=lie_bracket, skew=True,
                        skew_source=Licence(algebroid("A", Bundle("A")), "antisymmetric")),
    ):
        value, facts = _read(lambda: calc.d.alternating_values)
        assert value == "inherit"
        assert [type(f) for f in facts] == [UserDeclaration], calc
        assert "skew=True" in facts[0].describe()
    d = ExteriorDerivative("Cartan-X", skew=True)
    _, facts = _read(lambda: d.alternating_values)
    assert [type(f) for f in facts] == [UserDeclaration]


def test_a_construction_fact_states_nothing_for_another_bracket():
    def other(X, Y):
        return lie_bracket(Y, X)

    stolen = BracketCalculus("Stolen", anchor=lambda X: X, bracket=other, skew=True,
                             skew_source=CARTAN_TM.skew_source, right_leibniz=True,
                             right_leibniz_source=CARTAN_TM.right_leibniz_source, bundle=TM)
    _, facts = _read(lambda: stolen.d.alternating_values)
    assert [type(f) for f in facts] == [UserDeclaration]
    X, Y = vector_fields("X Y")
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    ok, facts = _read(lambda: stolen.lie(X).splits_over_product(Product(f, Y), reg))
    assert ok and [type(fa) for fa in facts] == [UserDeclaration]
    assert "right_leibniz=True" in facts[0].describe()
    # the same bracket: the fact is about it
    same = BracketCalculus("Same", anchor=lambda X: X, bracket=lie_bracket, skew=True,
                           skew_source=CARTAN_TM.skew_source)
    _, facts = _read(lambda: same.d.alternating_values)
    assert facts == ()


def test_a_bare_right_leibniz_flag_is_the_callers_claim_where_it_is_used():
    X, Y = vector_fields("X Y")
    reg = PropertyRegistry()
    (f, g) = functions("f g", registry=reg)
    calc = BracketCalculus("RL", anchor=lambda X: X, bracket=lie_bracket, right_leibniz=True, bundle=TM)
    ok, facts = _read(lambda: calc.lie(X).splits_over_product(Product(f, Y), reg))
    assert ok and [type(fa) for fa in facts] == [UserDeclaration]
    # a split that holds for any bracket uses nothing
    ok, facts = _read(lambda: calc.lie(X).splits_over_product(Product(f, g), reg))
    assert ok and facts == ()


def test_a_construction_fact_is_minted_by_the_library_only():
    with pytest.raises(JacoPyTypeError):
        ConstructionFact("my bracket is skew", "antisymmetric", (lie_bracket,))
    fact = CARTAN_TM.skew_source
    back = pickle.loads(pickle.dumps(fact))
    assert back.holds_for((lie_bracket,), "antisymmetric")
    # the fact of one claim is not the fact of another
    assert not back.holds_for((lie_bracket,), "right-leibniz")


def test_the_record_is_the_structures_own_rule_record():
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    _, facts = _read(lambda: algebroid_calculus(C2).d.alternating_values)
    (fact,) = facts
    rule = next(r for r in algebroid_engine(C2, registry=reg).definitions
                if type(r).__name__ == "AntisymmetryDeclaration")
    from jacopy.core.trust import rule_key

    assert (fact.name, fact.key) == (rule.name, rule_key(rule))
    assert fact == pickle.loads(pickle.dumps(fact))
    # a structure that does not declare the flag is not recorded as declaring it
    _, facts = _read(lambda: algebroid_calculus(C).d.alternating_values)
    assert facts == ()


# --------------------------------------------------------------------- #
# AST: every site that reads a source or the flag it explains is listed  #
# --------------------------------------------------------------------- #

SOURCES = {"skew_source", "right_leibniz_source", "_skew_source", "_right_leibniz_source"}
FLAGS = {"skew", "_skew", "right_leibniz", "_right_leibniz"}

#: (module, function) -> why the read is not a decision that needs the channel
FLAG_SITES = {
    ("central/calculus/bracket_calculus.py", "BracketCalculus.right_leibniz"): "the accessor itself",
    ("central/calculus/bracket_calculus.py", "BracketCalculus.__reduce__"): "pickling: rebuilds the calculus",
    ("central/calculus/bracket_calculus.py", "LieDerivative.splits_over_product"):
        "THE decision: hands the source to rely_on (checked below)",
    ("central/calculus/bracket_calculus.py", "LieDerivative._key"): "identity, not a decision",
    ("central/calculus/bracket_calculus.py", "IntrinsicLDefinition._matches_shape"):
        "a right-Leibniz calculus makes the rule decline: nothing is granted",
    ("research/axiom_suite.py", "AxiomSuite.run"): "a method of the suite named right_leibniz, not the flag",
    ("central/calculus/bracket_calculus.py", "BracketCalculus.skew"): "the accessor itself",
    ("central/calculus/bracket_calculus.py", "ExteriorDerivative.skew"): "the accessor itself",
    ("central/calculus/bracket_calculus.py", "ExteriorDerivative._key"): "identity, not a decision",
    ("central/calculus/bracket_calculus.py", "ExteriorDerivative.alternating_values"):
        "THE decision: hands the source to rely_on (checked below)",
    ("central/calculus/bracket_calculus.py", "ExteriorDerivative._alternation_kind"):
        "identity: the source kind (source_kind) of the d's alternation",
    ("central/calculus/bracket_calculus.py", "belongs_to"):
        "scope guard: a d of another alternation is not the calculus' own (refuses, grants nothing)",
}
SOURCE_SITES = {
    ("central/calculus/bracket_calculus.py", "BracketCalculus.skew_source"): "the accessor itself",
    ("central/calculus/bracket_calculus.py", "BracketCalculus.right_leibniz_source"): "the accessor itself",
    ("central/calculus/bracket_calculus.py", "BracketCalculus.__reduce__"): "pickling: rebuilds the calculus",
}


def _scan_source(src: str, rel: str):
    """(sites reading a flag, sites reading a source outside a rely_on call,
    source keywords stated as anything but a library-minted source)."""
    tree = ast.parse(src)
    flags, loose, texts = [], [], []

    def visit(node, stack, in_rely):
        named = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if named:
            stack = stack + [node.name]
        if isinstance(node, ast.Call):
            f = node.func
            fname = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if fname in ("rely_on", "source_kind"):
                in_rely = True
            for kw in node.keywords:
                if kw.arg in ("skew_source", "right_leibniz_source") and not _minted(kw.value):
                    texts.append((rel, ".".join(stack), node.lineno))
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            site = (rel, ".".join(stack))
            if node.attr in FLAGS:
                flags.append(site)
            elif node.attr in SOURCES and not in_rely:
                loose.append(site)
        for child in ast.iter_child_nodes(node):
            visit(child, stack, in_rely)

    visit(tree, [], False)
    return flags, loose, texts


def _minted(value) -> bool:
    """A source keyword is a library-minted source: ``_by_construction(…)``,
    ``Licence(…)``, a name passed through (a rebuild), or a conditional of these."""
    if isinstance(value, ast.IfExp):
        return _minted(value.body) and _minted(value.orelse)
    if isinstance(value, ast.Constant):
        return value.value is None
    if isinstance(value, ast.Name):
        return True
    if isinstance(value, ast.Call):
        f = value.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        return name in ("_by_construction", "Licence")
    return False


def _scan_library():
    flags, loose, texts = [], [], []
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        a, b, c = _scan_source(p.read_text(), rel)
        flags += a
        loose += b
        texts += c
    return flags, loose, texts


def test_every_flag_read_is_a_listed_site():
    flags, _, _ = _scan_library()
    assert sorted(set(flags) - set(FLAG_SITES)) == []
    assert sorted(set(FLAG_SITES) - set(flags)) == []  # no stale entry


def test_every_source_read_goes_through_the_channel():
    _, loose, _ = _scan_library()
    assert sorted(set(loose) - set(SOURCE_SITES)) == []
    assert sorted(set(SOURCE_SITES) - set(loose)) == []


def test_no_library_calculus_states_its_source_as_text():
    _, _, texts = _scan_library()
    assert texts == []


def test_the_decisions_hand_the_source_to_rely_on():
    # the two decisions are in the scan (a source read inside rely_on(...))
    src = (ROOT / "central/calculus/bracket_calculus.py").read_text()
    tree = ast.parse(src)
    callers = set()
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            for fn in cls.body:
                if isinstance(fn, (ast.FunctionDef,)):
                    if any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == "rely_on" for n in ast.walk(fn)):
                        callers.add(f"{cls.name}.{fn.name}")
    assert callers == {"ExteriorDerivative.alternating_values", "LieDerivative.splits_over_product"}


def test_one_channel_records_a_structure_declaration():
    # note_structure_declaration is called by rely_on only (core.trust), nowhere else
    users = []
    for p in sorted(ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name == "note_structure_declaration":
                    users.append(p.relative_to(ROOT).as_posix())
    assert users == ["core/trust.py"]


def test_wrong_fix_the_scanner_sees_a_silent_source_read():
    synthetic = (
        "def alternating(calc):\n"
        "    if calc.skew_source is not None:\n"
        "        return 'inherit'\n"
        "def build():\n"
        "    return BracketCalculus('X', skew=True, skew_source='skew by construction')\n"
        "def split(calc):\n"
        "    return calc.right_leibniz\n"
    )
    flags, loose, texts = _scan_source(synthetic, "synthetic.py")
    assert ("synthetic.py", "alternating") in loose
    assert texts == [("synthetic.py", "build", 5)]
    assert ("synthetic.py", "split") in flags
    honest = "def alternating(calc, d):\n    rely_on(calc.skew_source, calc, d, 'x', claim='antisymmetric')\n"
    assert _scan_source(honest, "honest.py")[1] == []


# --------------------------------------------------------------------- #
# Lead decisions 2026-10-28: the other declaration-licensed sites        #
# --------------------------------------------------------------------- #


def _skew_swap_result(*, swap_only=False):
    from jacopy.packages.generalized import SkewSwapCompositeDefinition
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    x, y = E.sections("x y")
    # swap_only: the courant layer's composite-slot swap on its own (the
    # algebroid engine's declared antisymmetry takes that site first)
    eng = ExpansionEngine([], registry=reg) if swap_only else algebroid_engine(E, registry=reg)
    eng.register(SkewSwapCompositeDefinition(E, reg))
    res = prove(E.bracket(Product(f, x), y), Neg(E.bracket(y, Product(f, x))), engine=eng, registry=reg)
    return res, E


def _rests_on(res, structure, rule_class):
    from jacopy.core.trust import key_of

    declared = any(a.kind == "declared" and a.owner is structure and isinstance(key_of(a), tuple)
                   and key_of(a)[:1] == (rule_class,) for a in res.requires)
    return declared and any(a.kind == "structure" and a.owner is structure for a in res.requires)


def test_the_composite_slot_skew_swap_is_the_structures_declaration():
    # the swap at a composite left slot is the structure's declared
    # antisymmetry (K-SAG F25-5 lane R, K3d M-1: AntisymmetryDeclaration
    # itself takes that site, ahead of the courant layer's copy of it)
    res, E = _skew_swap_result()
    assert res.closed and _rests_on(res, E, "AntisymmetryDeclaration")
    res, E = _skew_swap_result(swap_only=True)
    assert res.closed and _rests_on(res, E, "SkewSwapCompositeDefinition")


def test_wrong_fix_an_unlicensed_skew_swap_is_seen(monkeypatch):
    # without its licence entry the swap is a bare "hypothesis": no declared + structure record
    import jacopy.proof.declarations as decl

    table = dict(decl.LEGACY_LICENCES)
    table.pop("jacopy.packages.generalized.courant_axioms.SkewSwapCompositeDefinition")
    monkeypatch.setattr(decl, "LEGACY_LICENCES", table)
    res, E = _skew_swap_result(swap_only=True)
    assert res.closed and not _rests_on(res, E, "SkewSwapCompositeDefinition")


def _projector_result():
    from jacopy.central.algebroid import LocalityOperator, locality_projector

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("local", "anchor-morphism", "regular"))
    u, v = E.sections("u v")
    P = locality_projector(E)
    (om,) = forms("om", degree=1, bundle=E.bundle)
    eng = algebroid_engine(E, registry=reg, projectors=(P,))
    return prove(E.anchor(P(LocalityOperator(E, om, u, v))), Integer(0), engine=eng, registry=reg), E


def _records_regular(res, E):
    return any(a.kind == "structure" and a.owner is E and "regular" in a.name for a in res.requires)


def test_a_verdict_that_uses_the_projector_records_the_regular_declaration():
    res, E = _projector_result()
    assert res.closed and _records_regular(res, E)


def test_wrong_fix_a_projector_rule_without_the_channel_is_seen(monkeypatch):
    from jacopy.central.algebroid.locality import LocalityProjector

    monkeypatch.setattr(LocalityProjector, "rely_on_regularity", lambda self: None)
    res, E = _projector_result()
    assert res.closed and not _records_regular(res, E)


def _id_anchor(X):
    """One anchor map shared by the calculi compared below: a calculus is
    identified by its maps (K-SAG F25-I), so equal calculi share them."""
    return X


def test_a_bare_skew_d_is_never_a_structure_declared_d():
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    declared = algebroid_calculus(C2).d
    bare = ExteriorDerivative(declared.calculus_name, name=declared.name, skew=True)
    assert bare != declared and hash(bare) != hash(declared)
    # a bare flag on a calculus of the SAME structure (equal identity fields):
    # only the source kind tells it apart
    assert _bare_skew_d_of(C2) != declared and hash(_bare_skew_d_of(C2)) != hash(declared)
    # the same kind is the same operator (identity is the kind, not the object)
    assert algebroid_calculus(C2).d == declared and hash(algebroid_calculus(C2).d) == hash(declared)
    # a calculus stating a text reason is the caller's claim too: equal to the d of
    # the same calculus (same maps) with a bare flag
    name = declared.calculus_name.replace("Cartan-", "Txt-")
    text = BracketCalculus(name, anchor=_id_anchor, bracket=lie_bracket, skew=True, skew_source="declared antisymmetric")
    bare_txt = BracketCalculus(name, anchor=_id_anchor, bracket=lie_bracket, skew=True).d
    assert text.d == bare_txt


def test_a_bare_right_leibniz_lie_derivative_is_never_a_library_one():
    # the library fact is about the identity anchor AND the Lie bracket
    # (K-SAG F25G2 S-3): a calculus computing with both carries it
    from jacopy.central.tangent.exterior import identity_anchor

    X, Y = vector_fields("X Y")
    fact = BracketCalculus("Kx", anchor=identity_anchor, bracket=lie_bracket, right_leibniz=True,
                           right_leibniz_source=CARTAN_TM.right_leibniz_source)
    bare = BracketCalculus("Kx", anchor=identity_anchor, bracket=lie_bracket, right_leibniz=True)
    assert fact.lie(X) != bare.lie(X) and hash(fact.lie(X)) != hash(bare.lie(X))
    assert fact.lie(X) == BracketCalculus("Kx", anchor=identity_anchor, bracket=lie_bracket, right_leibniz=True,
                                          right_leibniz_source=CARTAN_TM.right_leibniz_source).lie(X)
    # with another anchor map (even one computing the identity) the fact says nothing
    other = BracketCalculus("Kx", anchor=_id_anchor, bracket=lie_bracket, right_leibniz=True,
                            right_leibniz_source=CARTAN_TM.right_leibniz_source)
    assert other.lie(X) == BracketCalculus("Kx", anchor=_id_anchor, bracket=lie_bracket, right_leibniz=True).lie(X)


def _bare_skew_d_of(alg):
    """The ``d`` of a calculus of ``alg`` (same identity fields as its own
    calculus) whose skewness is a bare ``skew=True`` flag."""
    own = algebroid_calculus(alg)
    return BracketCalculus(own.name, anchor=alg.anchor, bracket=alg.bracket, d_name=own.d.name, skew=True,
                           bundle=alg.bundle, structure=alg).d


def test_wrong_fix_identity_without_the_source_kind_is_seen(monkeypatch):
    monkeypatch.setattr(ExteriorDerivative, "_alternation_kind", lambda self: None)
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    declared = algebroid_calculus(C2).d
    assert _bare_skew_d_of(C2) == declared  # the conflation the identity now forbids


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_a_declared_source_survives_pickle(protocol):
    # the calculus carries its Licence: a pickled d keeps its identity and its record
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    d = algebroid_calculus(C2).d
    d2 = pickle.loads(pickle.dumps(d, protocol=protocol))
    assert d2 == d and d2._alternation_kind() == "declaration"
    _, facts = _read(lambda: d2.alternating_values)
    assert [type(f) for f in facts] == [StructureDeclaration]
    lic = Licence(C2, "antisymmetric")
    assert pickle.loads(pickle.dumps(lic, protocol=protocol)) == lic


# --------------------------------------------------------------------- #
# A source speaks only for what it is about (K-SAG F25G2 S-2, S-3)       #
# --------------------------------------------------------------------- #


def _first(A, B):
    """A bracket that is NOT skew: ``[A, A] = A``."""
    return A


def _palais_xx(K):
    """``(d_K m)(X, X)``; by Palais it is ``X(m(X)) - X(m(X)) - m([X, X]_K)``."""
    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    (m,) = forms("m", degree=1)
    return reg, m, X, MultiEval(Act(K.d, m), X, X, slot_kind="vector")


def _caller_only(res):
    kinds = {a.kind for a in res.requires}
    return "caller" in kinds and not kinds & {"declared", "structure"}


def test_a_declaration_of_another_structure_is_the_callers_claim():
    # S-2: the licence of an unrelated antisymmetric algebroid C2 for a calculus
    # whose bracket is not skew: (d_K m)(X,X) = 0 closes only as the caller's claim
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    K = BracketCalculus("K1", anchor=lambda V: V, bracket=_first, skew=True, bundle=TM,
                        skew_source=Licence(C2, "antisymmetric"))
    assert K.d._alternation_kind() == "caller"
    _, facts = _read(lambda: K.d.alternating_values)
    assert [type(f) for f in facts] == [UserDeclaration]
    reg, m, X, node = _palais_xx(K)
    res = prove(node, Integer(0), engine=ExpansionEngine([]), registry=reg)
    assert res.closed and _caller_only(res), [a.name for a in res.requires]
    # the d is the d of the same calculus with a bare flag (same identity)
    bare = BracketCalculus("K1", anchor=K._anchor, bracket=_first, skew=True, bundle=TM)
    assert K.d == bare.d


def test_a_declaration_speaks_for_its_own_calculus_and_its_claim_only():
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    own = algebroid_calculus(C2)
    assert own.source_kind_of("antisymmetric") == "declaration"
    # a calculus rebuilt from C2's own maps IS C2's calculus
    same = BracketCalculus(own.name, anchor=C2.anchor, bracket=C2.bracket, d_name=own.d.name, skew=True,
                           bundle=C2.bundle, structure=C2, skew_source=Licence(C2, "antisymmetric"))
    assert same.source_kind_of("antisymmetric") == "declaration" and same.d == own.d
    # naming C2 with another bracket or another anchor: not C2's calculus
    for kw in (dict(anchor=C2.anchor, bracket=_first), dict(anchor=lambda V: V, bracket=C2.bracket)):
        foreign = BracketCalculus(own.name, d_name=own.d.name, skew=True, bundle=C2.bundle, structure=C2,
                                  skew_source=Licence(C2, "antisymmetric"), **kw)
        assert foreign.source_kind_of("antisymmetric") == "caller", kw
    # C2's own maps but naming no structure: no declaration speaks for it
    nameless = BracketCalculus(own.name, anchor=C2.anchor, bracket=C2.bracket, skew=True, bundle=C2.bundle,
                               skew_source=Licence(C2, "antisymmetric"))
    assert nameless.source_kind_of("antisymmetric") == "caller"
    # another declared flag is no reason for skewness
    C3 = C.with_declarations("antisymmetric", "jacobi")
    wrong_flag = BracketCalculus(f"Cartan-{C3.name}", anchor=C3.anchor, bracket=C3.bracket,
                                 d_name=algebroid_calculus(C3).d.name, skew=True, bundle=C3.bundle,
                                 structure=C3, skew_source=Licence(C3, "jacobi"))
    assert wrong_flag.source_kind_of("antisymmetric") == "caller"
    assert algebroid_calculus(C3).source_kind_of("antisymmetric") == "declaration"
    # a declaration of the bare twin C (same carrier, does not declare): caller
    twin = BracketCalculus(own.name, anchor=C.anchor, bracket=C.bracket, skew=True, bundle=C.bundle,
                           structure=C, skew_source=Licence(C2, "antisymmetric"))
    assert twin.source_kind_of("antisymmetric") == "caller"


def test_wrong_fix_a_licence_asked_only_whether_it_is_declared_is_seen(monkeypatch):
    # the old split (the licence's owner never compared with the calculus): the forgery is a declaration
    monkeypatch.setattr(BracketCalculus, "is_object_of", lambda self, structure: True)
    reg, C, u, m = _c()
    C2 = C.with_declarations("antisymmetric")
    K = BracketCalculus("K1w", anchor=lambda V: V, bracket=_first, skew=True, bundle=TM,
                        skew_source=Licence(C2, "antisymmetric"))
    assert K.d._alternation_kind() == "declaration"


def _two(V):
    return Product(Integer(2), V)


def test_a_right_leibniz_fact_is_about_the_anchor_and_the_bracket():
    # S-3: CARTAN_TM's right-Leibniz fact borrowed with the anchor 2X is the caller's claim
    X, Y = vector_fields("X Y")
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    stolen = BracketCalculus("U2", anchor=_two, bracket=lie_bracket, skew=True, right_leibniz=True, bundle=TM,
                             skew_source=CARTAN_TM.skew_source,
                             right_leibniz_source=CARTAN_TM.right_leibniz_source)
    assert stolen.source_kind_of("right-leibniz") == "caller"
    ok, facts = _read(lambda: stolen.lie(X).splits_over_product(Product(f, Y), reg))
    assert ok and [type(fa) for fa in facts] == [UserDeclaration]
    # skewness rests on the bracket alone: that fact still holds
    assert stolen.source_kind_of("antisymmetric") == "construction"
    # the skew fact is no right-Leibniz fact, and vice versa
    swapped = BracketCalculus("U3", anchor=CARTAN_TM._anchor, bracket=lie_bracket, skew=True, right_leibniz=True,
                              bundle=TM, skew_source=CARTAN_TM.right_leibniz_source,
                              right_leibniz_source=CARTAN_TM.skew_source)
    assert swapped.source_kind_of("antisymmetric") == "caller"
    assert swapped.source_kind_of("right-leibniz") == "caller"


def test_a_stolen_right_leibniz_split_is_recorded_end_to_end():
    from jacopy.algebra.derivation import Act as _Act
    from jacopy.central.calculus.bracket_calculus import IntrinsicLDefinition
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    U = BracketCalculus("U2e", anchor=_two, bracket=lie_bracket, skew=True, right_leibniz=True, bundle=TM,
                        skew_source=CARTAN_TM.skew_source, right_leibniz_source=CARTAN_TM.right_leibniz_source)
    eng = tangent_engine(registry=reg)
    eng.register(IntrinsicLDefinition(U, reg))
    split = Sum(Product(_Act(_two(X), f), Y), Product(f, lie_bracket(X, Y)))
    res = prove(_Act(U.lie(X), Product(f, Y)), split, engine=eng, registry=reg)
    assert res.closed
    assert any(a.kind == "caller" and "right-Leibniz" in a.name for a in res.requires), \
        [a.name for a in res.requires]


@pytest.mark.parametrize("which", ["cartan", "tilde", "lichnerowicz-1", "lichnerowicz-2"])
def test_every_library_fact_is_bound_to_every_map_it_rests_on(which):
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.generalized.r_twisted import lichnerowicz_calculus
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.nambu import NambuPoissonStructure
    from jacopy.packages.poisson.tilde import tilde_calculus

    if which == "cartan":
        calc, other = CARTAN_TM, None
    elif which == "tilde":
        calc, other = tilde_calculus(poisson_structure("π")), tilde_calculus(poisson_structure("σ"))
    else:
        deg = 2 if which.endswith("1") else 3
        calc = lichnerowicz_calculus(NambuPoissonStructure(PVector("θ", degree=deg)))
        other = lichnerowicz_calculus(NambuPoissonStructure(PVector("η", degree=deg)))
    # the library's own calculus: both facts hold (no record)
    if calc.skew:
        assert calc.source_kind_of("antisymmetric") == "construction"
    assert calc.source_kind_of("right-leibniz") == "construction"
    rl = calc.right_leibniz_source
    assert rl.claim == "right-leibniz" and len(rl.subjects) == 2
    # the right-Leibniz fact borrowed with another anchor, or with another
    # structure's anchor, says nothing
    for anchor in [_two] + ([] if other is None else [other._anchor]):
        b = BracketCalculus(f"borrow-{which}", anchor=anchor, bracket=calc._bracket, right_leibniz=True,
                            right_leibniz_source=rl, form_degree=calc._form_degree,
                            section_test=calc._section_test)
        assert b.source_kind_of("right-leibniz") == "caller", (which, anchor)
    if other is not None and calc.skew:
        b = BracketCalculus(f"borrow-skew-{which}", anchor=calc._anchor, bracket=other._bracket, skew=True,
                            skew_source=calc.skew_source)
        assert b.source_kind_of("antisymmetric") == "caller"


def test_wrong_fix_a_right_leibniz_fact_bound_to_the_bracket_only_is_seen(monkeypatch):
    # the old binding (the bracket alone): the borrowed fact holds with anchor 2X
    monkeypatch.setattr(BracketCalculus, "fact_subjects",
                        lambda self, claim: (self._bracket,) if claim in ("antisymmetric", "right-leibniz") else None)
    from jacopy.core.trust import _by_construction

    fact = _by_construction("bracket-only right Leibniz", lie_bracket, claim="right-leibniz")
    stolen = BracketCalculus("U2w", anchor=_two, bracket=lie_bracket, right_leibniz=True, bundle=TM,
                             right_leibniz_source=fact)
    assert stolen.source_kind_of("right-leibniz") == "construction"


def test_every_library_fact_names_its_claim_and_its_maps():
    """AST: every ``_by_construction`` call names its claim; a right-Leibniz
    fact is bound to two maps (the anchor and the bracket)."""
    seen = []
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_by_construction":
                claim = next((k.value for k in node.keywords if k.arg == "claim"), None)
                assert claim is not None, (rel, node.lineno)
                name = ast.unparse(claim)
                maps = len(node.args) - 1
                seen.append((rel, name, maps))
                if "RIGHT_LEIBNIZ" in name or "right-leibniz" in name:
                    assert maps == 2, (rel, node.lineno)
                else:
                    assert maps >= 1, (rel, node.lineno)
    assert len(seen) == 6, seen


def _rely_on_calls(src: str):
    """(line, has a ``claim=``, ``of`` is the literal None, first argument is an inline ``Licence(...)``)."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name != "rely_on" or len(node.args) < 2:
                continue
            claim = any(k.arg == "claim" for k in node.keywords)
            of_none = isinstance(node.args[1], ast.Constant) and node.args[1].value is None
            inline = isinstance(node.args[0], ast.Call) and getattr(node.args[0].func, "id", None) == "Licence"
            out.append((node.lineno, claim, of_none, inline))
    return out


def test_every_decision_names_its_claim_and_its_object():
    """A carried source is handed to ``rely_on`` with its claim and the
    object it is about; ``of=None`` is allowed only for a licence the call
    itself builds (the subject's own structure)."""
    bad = []
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel == "core/trust.py":
            continue
        for line, claim, of_none, inline in _rely_on_calls(p.read_text()):
            if not (claim and not of_none) and not (of_none and inline):
                bad.append((rel, line))
    assert bad == []


def test_wrong_fix_a_decision_without_its_claim_is_seen():
    synthetic = ("def a(calc, d):\n    rely_on(calc.skew_source, calc, d, 'x')\n"
                 "def b(calc, d):\n    rely_on(calc.skew_source, None, d, 'x', claim='antisymmetric')\n"
                 "def c(alg, d):\n    rely_on(Licence(alg, 'regular'), None, d, 'x')\n")
    calls = _rely_on_calls(synthetic)
    flagged = [line for line, claim, of_none, inline in calls
               if not (claim and not of_none) and not (of_none and inline)]
    assert flagged == [2, 4]


# --------------------------------------------------------------------- #
# R-10: every read of a structure's declaration is accounted for         #
# --------------------------------------------------------------------- #

#: the declaration predicates (one flag of one structure)
DECLARATION_READS = frozenset({"declares", "structure_declares"})

_CHANNEL = "THE channel / the declaration machinery itself"
_ASSEMBLY = ("assembles the structure's OWN declared rules or engine from its declaration: the verdict that "
             "uses them records the firing rule (a `declared` requirement owned by the structure)")
_LAW = ("a declared-law rule gated on its structure's declaration: the rule's own firing (declared role, "
        "owner) or the cited theorem's requirements carry the record")
_COPY = "builds another structure CARRYING the declaration: its own rules record it where they fire"
_REPORT = "report text only (no verdict)"

#: (module, scope) -> why the read needs no rely_on. A builder guard that
#: REFUSES (an ``if`` on the read, or on a list built from it, whose branch
#: raises) is recognized by the scan itself and is not listed.
DECLARATION_SITES = {
    ("core/trust.py", "structure_declares"): _CHANNEL,
    ("core/trust.py", "note_structure_declaration"): _CHANNEL,
    ("core/trust.py", "source_kind"): _CHANNEL,
    ("proof/declarations.py", "Licence.holds"): _CHANNEL,
    ("proof/declarations.py", "_one_label"): _CHANNEL + " (a step's licence label)",
    ("proof/kernel/extensionality.py", "generic_pairing_factor_cancel_conditions"):
        "the rule producer's licence: the factor-cancel rule records Licence(owner, POSITIVE_RANK) when it fires",
    ("central/algebroid/calculus.py", "algebroid_calculus"):
        "the calculus carries Licence(alg, 'antisymmetric'): every decision hands it to rely_on",
    ("central/algebroid/declarations.py", "declaration_rules"): _ASSEMBLY,
    ("central/algebroid/defect_formulas.py", "prove_defect_d_squared_on_one_forms_general"): _COPY,
    ("packages/drinfeld/abstract_double.py", "prove_abstract_double_jacobi_form"): _ASSEMBLY,
    ("packages/drinfeld/tilde_calculus.py", "_tilde_engine"): _ASSEMBLY,
    ("packages/generalized/bourbaki_exact.py", "LieZDefinitionRule._prove_cited"): _LAW,
    ("packages/generalized/bourbaki_severa.py", "RightLeibnizTheoremRule._prove_cited"): _LAW,
    ("packages/generalized/bourbaki_severa.py", "LeftLeibnizTheoremRule._prove_cited"): _LAW,
    ("packages/generalized/courant_axioms.py", "SkewSwapCompositeDefinition._matches_shape"): _LAW,
    ("packages/generalized/courant_axioms.py", "DPairingUnfoldDefinition._prove_cited"): _LAW,
    ("packages/generalized/courant_axioms.py", "DDZeroDefinition._prove_cited"): _LAW,
    ("packages/generalized/courant_axioms.py", "courant_engine"): _ASSEMBLY,
    ("packages/generalized/bourbaki_structure.py", "bourbaki_structure_engine"): _ASSEMBLY,
    ("packages/generalized/general_twist.py", "prove_general_twist_jacobi"):
        "picks the theorem's form: with the declaration the proof runs on the structure's declared Jacobi rule "
        "(recorded where it fires); without it a CONDITIONAL theorem whose statement says so",
    ("packages/poisson/core.py", "PoissonStructure.engine_rules"): _ASSEMBLY,
    ("packages/poisson/core.py", "poisson_engine"): _ASSEMBLY,
    ("packages/poisson/nambu.py", "NambuPoissonStructure.engine_rules"): _ASSEMBLY,
    ("research/engine_assembly.py", "assemble_engine"): _COPY + " (the legacy declare_fi spelling, reported)",
    ("research/nambu_kind.py", "NambuPoissonKind.host_report"): _REPORT,
    ("research/nambu_kind.py", "NambuPoissonKind.member_report"): _REPORT,
}


def _raises(stmts) -> bool:
    return any(isinstance(n, ast.Raise) for s in stmts for n in ast.walk(s))


def declaration_reads(src: str, rel: str):
    """``(rel, scope)`` of every declaration read that is not a refusing
    builder guard."""
    tree = ast.parse(src)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    out = []

    def scope_of(node):
        names = []
        p = parents.get(node)
        while p is not None:
            if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(p.name)
            p = parents.get(p)
        return ".".join(reversed(names))

    def guard(node) -> bool:
        # an `if` whose test holds the read and whose branch raises
        p, child = parents.get(node), node
        while p is not None and not isinstance(p, ast.stmt):
            p, child = parents.get(p), p
        if isinstance(p, ast.If) and child is p.test:
            return _raises(p.body) or _raises(p.orelse)
        # `missing = [... if not x.declares(d)]` followed by `if missing: raise`
        if (isinstance(p, ast.Assign) and len(p.targets) == 1 and isinstance(p.targets[0], ast.Name)
                and isinstance(p.value, (ast.ListComp, ast.SetComp, ast.GeneratorExp))
                and any(node is x for g in p.value.generators for c in g.ifs for x in ast.walk(c))):
            name = p.targets[0].id
            block = parents.get(p)
            body = getattr(block, "body", [])
            if p in body:
                for nxt in body[body.index(p) + 1:]:
                    if isinstance(nxt, ast.If) and isinstance(nxt.test, ast.Name) and nxt.test.id == name:
                        return _raises(nxt.body)
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in DECLARATION_READS and not guard(node):
                out.append((rel, scope_of(node)))
    return out


def test_every_declaration_read_is_a_guard_or_listed():
    """R-10 (K-SAG F25G2 T1 K-4): a decision that reads a structure's
    declaration either refuses (a builder guard, recognized by the scan),
    hands it to the channel / the rule machinery that records it, or is
    listed with its reason. A new simplify / typing pass reading
    ``alg.declares(...)`` is unlisted and fails here."""
    found = set()
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        found |= set(declaration_reads(p.read_text(), rel))
    assert sorted(found - set(DECLARATION_SITES)) == [], ("unlisted", sorted(found - set(DECLARATION_SITES)))
    assert sorted(set(DECLARATION_SITES) - found) == [], ("stale", sorted(set(DECLARATION_SITES) - found))


def test_wrong_fix_a_silent_declaration_read_is_seen():
    synthetic = (
        "def simplify_pass(alg, e):\n"
        "    if alg.declares('antisymmetric'):\n"
        "        return 0\n"
        "    return e\n"
        "def guard(alg):\n"
        "    if not alg.declares('jacobi'):\n"
        "        raise ProofFailure('needs jacobi')\n"
        "def guard_list(alg):\n"
        "    missing = [d for d in ('a', 'b') if not alg.declares(d)]\n"
        "    if missing:\n"
        "        raise ProofFailure(missing)\n"
        "def typing(x, alg):\n"
        "    return structure_declares(alg, 'regular') and x\n"
        "def table(alg, k):\n"
        "    t = {'a': (lambda: 1 if alg.declares('a') else 0)}\n"
        "    if k not in t:\n"
        "        raise KeyError(k)\n"
    )
    assert sorted(declaration_reads(synthetic, "s.py")) == [("s.py", "simplify_pass"), ("s.py", "table"),
                                                             ("s.py", "typing")]
