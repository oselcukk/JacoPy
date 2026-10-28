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
from jacopy.core.expr import Integer, Neg, Product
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

    def as_fact(source, of, subject, statement):
        if type(source) is Licence:
            return None
        return original(source, of, subject, statement)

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
        ConstructionFact("my bracket is skew", lie_bracket)
    fact = CARTAN_TM.skew_source
    assert pickle.loads(pickle.dumps(fact)).holds_for(lie_bracket)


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
    honest = "def alternating(calc, d):\n    rely_on(calc.skew_source, calc._bracket, d, 'x')\n"
    assert _scan_source(honest, "honest.py")[1] == []


# --------------------------------------------------------------------- #
# Lead decisions 2026-10-28: the other declaration-licensed sites        #
# --------------------------------------------------------------------- #


def _skew_swap_result():
    from jacopy.packages.generalized import SkewSwapCompositeDefinition

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    x, y = E.sections("x y")
    eng = algebroid_engine(E, registry=reg)
    eng.register(SkewSwapCompositeDefinition(E, reg))
    res = prove(E.bracket(Product(f, x), y), Neg(E.bracket(y, Product(f, x))), engine=eng, registry=reg)
    return res, E


def _rests_on(res, structure, rule_class):
    from jacopy.core.trust import key_of

    declared = any(a.kind == "declared" and a.owner is structure and isinstance(key_of(a), tuple)
                   and key_of(a)[:1] == (rule_class,) for a in res.requires)
    return declared and any(a.kind == "structure" and a.owner is structure for a in res.requires)


def test_the_composite_slot_skew_swap_is_the_structures_declaration():
    res, E = _skew_swap_result()
    assert res.closed and _rests_on(res, E, "SkewSwapCompositeDefinition")


def test_wrong_fix_an_unlicensed_skew_swap_is_seen(monkeypatch):
    # without its licence entry the swap is a bare "hypothesis": no declared + structure record
    import jacopy.proof.declarations as decl

    table = dict(decl.LEGACY_LICENCES)
    table.pop("jacopy.packages.generalized.courant_axioms.SkewSwapCompositeDefinition")
    monkeypatch.setattr(decl, "LEGACY_LICENCES", table)
    res, E = _skew_swap_result()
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
    X, Y = vector_fields("X Y")
    fact = BracketCalculus("Kx", anchor=_id_anchor, bracket=lie_bracket, right_leibniz=True,
                           right_leibniz_source=CARTAN_TM.right_leibniz_source)
    bare = BracketCalculus("Kx", anchor=_id_anchor, bracket=lie_bracket, right_leibniz=True)
    assert fact.lie(X) != bare.lie(X) and hash(fact.lie(X)) != hash(bare.lie(X))
    assert fact.lie(X) == BracketCalculus("Kx", anchor=_id_anchor, bracket=lie_bracket, right_leibniz=True,
                                          right_leibniz_source=CARTAN_TM.right_leibniz_source).lie(X)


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
