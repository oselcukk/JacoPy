"""Identity is never decided by a name (K-SAG phase 2.5, root 3), as a ratchet.

Two objects are the same structure only when their IDENTITY FIELDS agree:
an algebroid's carrier (name, bundle, anchor; ``AlgebroidCarrier``), a
frame (name, bundle), a connection (name, bundle), a metric (name,
bundle), a section map (name, source, target). The display name is ONE
field, never the whole identity (the J-512 (b) principle carried to the
rule layer). The library decides identity in a few SOURCES, all on the one
identity-fields core (``jacopy.core.order.same_identity``):

* ``jacopy.central.algebroid.context.owner_resolution`` / ``owned_by`` /
  ``scope_owns`` / ``resolve_bare_name`` (algebroid nodes; a bare-name
  node is resolved only by the engine's ``OwnerResolutionDefinition``);
* ``Frame.owns`` / ``Coframe.owns``, ``Connection.owns``, ``Metric.owns``.

The scans:

1. every comparison of a name field (``algebroid_name``, ``anchor_name``,
   ``metric_name``, ``map_name``, ``frame_name``, ``base_name``,
   ``connection_name``, ``endo_name``, ``calculus_name`` …, or two
   structures' ``name`` attributes) is inside a source, a display method,
   or listed in :data:`ALLOWED_NAME_COMPARES` with its reason (two-way);
2. the ORACLE never asks the library's identity predicates — it reads the
   node's identity fields itself, so a wrong identity decision of the
   engine is refuted, not mirrored (oracle independence);
3. no library code builds an algebroid node from a NAME (the first
   argument of a node constructor is the structure, its carrier, or the
   matched node's own identity — never ``x.name`` / a string literal);
4. every rule anchored on an algebroid node either asks an ownership test
   in ``matches`` or is listed in :data:`OWNERLESS_RULES` (a definitional
   rule valid for every structure that rebuilds with the matched node's
   own identity, ``with_slots``).
5. a calculus operator is identified by its calculus' IDENTITY FIELDS
   (K-SAG F25-I): every node class with a context back-pointer
   (``context_fields``) computes its ``_key`` from an identity reading of
   that pointer (``calculus_identity``), never from the calculus name;
   ``belongs_to`` asks THE identity-fields core about exactly the
   operator's and the calculus' identity fields; no library code compares
   a calculus name (scan 1 has no allowance for ``calculus_name``);
6. every calculus-scoped rule (a rule built from a ``calculus``) is owned by
   the calculus' structure (``_structure_ownership`` in its constructor).
7. the ORACLE realizes atoms by identity: every atom accessor of a model
   (``vector``, ``form``, ``multivector``, ``function``, ``constant``,
   ``section``, ``eform``) is keyed by ``atom_key(...)`` (class, name,
   degree, bundle), and every other keyed model lookup (``section_map``,
   ``frame``) is listed in :data:`ORACLE_MODEL_KEYS` with the identity its
   key carries (two-way).

A synthetic module checks that each scan flags the wrong spelling. Like
the other ratchets this guards against accidental regressions, not
deliberately obfuscated spellings (a name read into a local variable first
is not followed).
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent

NAME_ATTRS = frozenset({
    "algebroid_name", "anchor_name", "metric_name", "map_name", "frame_name", "base_name",
    "connection_name", "endo_name", "calculus_name",
    "_algebroid_name", "_anchor_name", "_metric_name", "_map_name", "_frame_name",
    "_connection_name", "_endo_name", "_calculus_name",
})
STRUCT_NAME = frozenset({"name", "_name"})
DISPLAY_SCOPES = frozenset({"_repr_inner", "__repr__", "__str__", "_latex", "describe"})

#: the identity SOURCES (file, scope): they compare the fields themselves
SOURCES = {
    ("central/algebroid/context.py", "owner_resolution"),
    ("central/algebroid/context.py", "AnchoredVF.__init__"),
}

#: (file, scope, source text) -> reason
ALLOWED_NAME_COMPARES = {
    ("central/algebroid/rules.py", "_inverts", "sharp.algebroid_name != metric.algebroid_name"):
        "a pre-check: the carriers and the referenced structures are compared next (node_carrier, same_structure)",
    ("central/algebroid/rules.py", "_inverts", "sharp.metric_name != metric.metric_name"):
        "the metric NAME is an identity field of the metric family, compared together with carrier and structure",
    ("central/objects/endomorphism.py", "EndoInverseDefinition._matches_shape", "inner.endo_name == expr.endo_name"):
        "endomorphism identity (name only): outside root 3's fields; reported to the lead (F25-K decision log, open items)",
    ("packages/generalized/exact_locality_projector.py", "ProjectorAbsorbsExactFormsDefinition._matches_shape",
     "expr.endo_name == self._name"):
        "endomorphism identity (name only): outside root 3's fields; reported to the lead (F25-K decision log, open items)",
    ("oracle/realize_e.py", "_node_structure", 'c.anchor_name != env.model.anchors.get(name, "ρ")'):
        "the ORACLE's own reading of a node's anchor field against its model (independence: no library predicate)",
    ("oracle/realize_e.py", "_own_metric", 'e.metric_name != "g"'):
        "the ORACLE's own reading of a metric node's name field (independence)",
    ("oracle/realize_e.py", "_predator", 'm.anchor_name == env.model.anchors.get(e.algebroid_name, "ρ")'):
        "the ORACLE's own reading of a predator's anchor map against its model (independence)",
    # read through getattr (F25G3 K4X-G A-7: the first scanner saw attribute reads only)
    ("central/algebroid/context.py", "scope_owns", 'getattr(node, "_algebroid_name", None) == scope'):
        "the identity core's legacy bare-name STR scope: only a node WITHOUT a carrier (it has nothing but its "
        "name) is owned by name; a carried node is refused (default reject)",
    ("oracle/realize_e.py", "_calculus_structure", 'getattr(owner, "anchor_name", None) != env.model.anchors.get(alg, "ρ")'):
        "the ORACLE's own reading of a calculus owner's anchor field against its model (independence)",
    ("oracle/realize_e.py", "_own_anchor", 'getattr(e, "anchor_name", None) == env.model.anchors.get(e.algebroid_name, "ρ")'):
        "the ORACLE's own reading of an anchor node's field against its model (independence)",
}

#: the library identity predicates the oracle must not call
IDENTITY_PREDICATES = frozenset({
    "owned_by", "owner_resolution", "scope_owns", "resolve_bare_name", "same_identity",
    "identity_fields_key", "check_owners", "is_substructure", "owns", "structure_carrier",
})

#: algebroid node constructors (scan 3)
ALG_NODES = frozenset({
    "AlgebroidBracket", "AnchoredVF", "CoboundaryForm", "LocalityOperator", "EMetric", "MetricSharp",
    "Jacobiator", "Derivator", "Predator", "CourantD",
})

#: rule class -> reason: anchored on an algebroid node, no ownership test
OWNERLESS_RULES = {
    ("central/algebroid/rules.py", "AnchorLinearityDefinition"):
        "definitional C∞-linearity of every anchor; rebuilds with the node's own identity (with_slots)",
    ("central/algebroid/rules.py", "BracketBilinearityDefinition"):
        "definitional ℝ-bilinearity of every bracket; rebuilds with the node's own identity (with_slots)",
    ("central/algebroid/rules.py", "LocalityMultilinearityDefinition"):
        "definitional multilinearity of every locality operator; with_slots",
    ("central/algebroid/rules.py", "MetricBilinearityDefinition"):
        "definitional bilinearity of every fibre metric; with_slots",
    ("central/algebroid/rules.py", "MetricSymmetryDefinition"):
        "definitional symmetry of every fibre metric; with_slots",
    ("central/algebroid/rules.py", "MetricSharpLinearityDefinition"):
        "definitional linearity of every inverse metric; with_slots",
}

OWNERSHIP_CALLS = frozenset({"owned_by", "scope_owns", "owns", "resolve_bare_name", "is_map_of", "_inverts"})


def _attr(n):
    """The field a comparison side reads: ``x.f`` or ``getattr(x, "f"[, default])``."""
    if isinstance(n, ast.Attribute):
        return n.attr
    if isinstance(n, ast.Call) and _callee(n.func) == "getattr" and len(n.args) >= 2 \
            and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
        return n.args[1].value
    return None


def _callee(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def name_compares(src: str):
    """``[(scope, line, text)]`` of the name-field comparisons in ``src``."""
    tree = ast.parse(src)
    out = []

    def visit(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + (node.name,)
        sides = [node.left] + node.comparators if isinstance(node, ast.Compare) else []
        # ``is`` too (interned strings make it a name test, A-7); a test against None reads no name
        if sides and any(isinstance(o, (ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Is, ast.IsNot)) for o in node.ops) \
                and not any(isinstance(s, ast.Constant) and s.value is None for s in sides):
            names = [_attr(s) for s in sides]
            if any(a in NAME_ATTRS for a in names) or sum(1 for a in names if a in STRUCT_NAME) >= 2:
                if not (set(scope) & DISPLAY_SCOPES):
                    out.append((".".join(scope), node.lineno, ast.get_source_segment(src, node)))
        for c in ast.iter_child_nodes(node):
            visit(c, scope)

    visit(tree, ())
    return out


def predicate_calls(src: str):
    tree = ast.parse(src)
    return sorted({_callee(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)} & IDENTITY_PREDICATES)


def bare_name_constructions(src: str):
    """``[(line, text)]``: an algebroid node built from ``x.name`` /
    ``x.algebroid_name`` / a string literal."""
    tree = ast.parse(src)
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _callee(n.func) in ALG_NODES and n.args:
            a = n.args[0]
            if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id == "self":
                continue  # a node rebuilding ITSELF keeps its own (possibly bare) identity
            if (isinstance(a, ast.Constant) and isinstance(a.value, str)) or _attr(a) in (
                "name", "_name", "algebroid_name", "_algebroid_name"
            ):
                out.append((n.lineno, ast.get_source_segment(src, n)[:80]))
    return out


def ownerless_rules(src: str):
    """Rule classes anchored on an algebroid node whose ``matches`` asks no
    ownership test."""
    tree = ast.parse(src)
    out = []
    for c in ast.walk(tree):
        if not isinstance(c, ast.ClassDef):
            continue
        anchors = set()
        for st in c.body:
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "anchor" for t in st.targets):
                anchors |= {_callee(x) or getattr(x, "id", None) for x in ast.walk(st.value) if isinstance(x, (ast.Name, ast.Attribute))}
        if not anchors & ALG_NODES:
            continue
        calls = set()
        for st in c.body:
            if isinstance(st, ast.FunctionDef) and st.name in ("matches", "_matches_shape", "_split", "_find_collection", "_signed_bracket",
                                                                 "_find_pair", "_lookup", "_bracket_metric"):
                calls |= {_callee(n.func) for n in ast.walk(st) if isinstance(n, ast.Call)}
        if not calls & OWNERSHIP_CALLS:
            out.append(c.name)
    return out


def _sources():
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("display/"):
            continue
        yield rel, p.read_text()


def test_every_name_comparison_is_a_source_or_listed():
    found = {}
    for rel, src in _sources():
        for scope, line, text in name_compares(src):
            if (rel, scope) in SOURCES:
                continue
            found[(rel, scope, text)] = line
    unlisted = sorted(set(found) - set(ALLOWED_NAME_COMPARES))
    stale = sorted(set(ALLOWED_NAME_COMPARES) - set(found))
    assert not unlisted and not stale, {"unlisted (identity decided by a name)": unlisted, "stale allowance": stale}


def test_wrong_fix_other_spellings_of_a_name_comparison_are_seen():
    """A-7: ``is`` / ``is not`` and a field read through ``getattr``; a None test is no name comparison."""
    src = (
        "def a(x, y):\n    return x.algebroid_name is y.algebroid_name\n\n"
        "def b(x, s):\n    return getattr(x, 'anchor_name', None) == s\n\n"
        "def c(x, y):\n    return getattr(x, 'name') is not getattr(y, 'name')\n\n"
        "def d(x):\n    return x.algebroid_name is None\n")
    assert {s for s, _, _ in name_compares(src)} == {"a", "b", "c"}


def test_the_oracle_never_asks_the_library_identity_predicates():
    hits = {}
    for p in sorted((ROOT / "oracle").rglob("*.py")):
        calls = predicate_calls(p.read_text())
        if calls:
            hits[p.relative_to(ROOT).as_posix()] = calls
    assert not hits, hits


def test_no_library_code_builds_an_algebroid_node_from_a_name():
    hits = {}
    for rel, src in _sources():
        found = bare_name_constructions(src)
        if found:
            hits[rel] = found
    assert not hits, hits


def test_every_rule_on_an_algebroid_node_asks_ownership_or_is_listed():
    found = set()
    for rel, src in _sources():
        for cls in ownerless_rules(src):
            found.add((rel, cls))
    unlisted = sorted(found - set(OWNERLESS_RULES))
    stale = sorted(set(OWNERLESS_RULES) - found)
    assert not unlisted and not stale, {"unlisted": unlisted, "stale": stale}


def context_keys_without_identity(src: str):
    """Classes with ``context_fields`` whose ``_key`` reads no identity of
    the context (an attribute or call whose name contains ``identity``)."""
    tree = ast.parse(src)
    out = []
    for c in ast.walk(tree):
        if not isinstance(c, ast.ClassDef):
            continue
        has_ctx = any(isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "context_fields"
                                                         for t in st.targets) for st in c.body)
        if not has_ctx:
            continue
        keys = [st for st in c.body if isinstance(st, ast.FunctionDef) and st.name == "_key"]
        reads = {n.attr for k in keys for n in ast.walk(k) if isinstance(n, ast.Attribute)}
        reads |= {n.id for k in keys for n in ast.walk(k) if isinstance(n, ast.Name)}
        if not keys or not any("identity" in r for r in reads) or reads & {"_calculus_name", "calculus_name"}:
            out.append(c.name)
    return out


def unowned_calculus_rules(src: str):
    """Rule classes (``Definition`` subclasses) whose ``__init__`` takes a
    ``calculus`` and does not call ``_structure_ownership``."""
    tree = ast.parse(src)
    out = []
    for c in ast.walk(tree):
        if not isinstance(c, ast.ClassDef) or not any("Definition" in (_callee(b) or "") for b in c.bases):
            continue
        for st in c.body:
            if isinstance(st, ast.FunctionDef) and st.name == "__init__":
                params = {a.arg for a in st.args.args + st.args.kwonlyargs}
                if "calculus" in params and "_structure_ownership" not in {
                        _callee(n.func) for n in ast.walk(st) if isinstance(n, ast.Call)}:
                    out.append(c.name)
    return out


def test_a_calculus_operator_key_reads_the_calculus_identity():
    hits = {}
    for rel, src in _sources():
        found = context_keys_without_identity(src)
        if found:
            hits[rel] = found
    assert not hits, hits
    # the operators are there (the scan sees them)
    src = (ROOT / "central/calculus/bracket_calculus.py").read_text()
    tree = ast.parse(src)
    with_ctx = [c.name for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and any(
        isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "context_fields" for t in st.targets)
        for st in c.body)]
    assert sorted(with_ctx) == ["ExteriorDerivative", "LieDerivative"]


def test_belongs_to_asks_the_identity_core_about_the_identity_fields():
    """"What it asks": the identity-fields core gets exactly the operator's
    and the calculus' identity fields."""
    src = (ROOT / "central/calculus/bracket_calculus.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "belongs_to")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and _callee(n.func) == "same_identity"]
    assert calls, "belongs_to does not ask same_identity"
    args = {ast.get_source_segment(src, a) for c in calls for a in c.args}
    assert args == {"op.calculus_identity", "calculus.identity_fields()"}, args
    assert not any(isinstance(n, ast.Attribute) and n.attr == "calculus_name"
                   for n in ast.walk(fn) if not _in_reserved_branch(fn, n)), "belongs_to compares a calculus name"


def _in_reserved_branch(fn, node) -> bool:
    """``node`` lies inside the reserved-name branch (``... in _RESERVED_NAMES``)."""
    for n in ast.walk(fn):
        if isinstance(n, ast.If) and "_RESERVED_NAMES" in {getattr(x, "id", None) for x in ast.walk(n.test)}:
            if any(node is x for x in ast.walk(n.test)):
                return True
    return False


def test_every_calculus_scoped_rule_is_owned_by_its_structure():
    hits = {}
    for rel, src in _sources():
        found = unowned_calculus_rules(src)
        if found:
            hits[rel] = found
    assert not hits, hits


def test_a_structure_calculus_owns_its_rules_and_its_operators_carry_it():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.calculus import IntrinsicDDefinition, IntrinsicLDefinition
    from jacopy.central.calculus.tensor_calculus import TensorLieEvalDefinition
    from jacopy.central.objects import Bundle
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.trust import owner_of
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_calculus

    E = algebroid("E", Bundle("E"), anchor_name="σ")
    P = poisson_structure()
    for structure, calc in ((E, algebroid_calculus(E)), (P, tilde_calculus(P))):
        assert calc.structure is structure and calc.d.structure is structure
        for cls in (IntrinsicDDefinition, IntrinsicLDefinition):
            assert owner_of(cls(calc)) is structure
        assert owner_of(TensorLieEvalDefinition(calculus=calc)) is structure
    # the TM calculus is the library's own, structure-free
    assert CARTAN_TM.structure is None and owner_of(IntrinsicDDefinition(CARTAN_TM)) is None


#: atom accessors of the oracle models: the key argument index
ATOM_ACCESSORS = {"vector": 0, "form": 0, "multivector": 0, "function": 0, "constant": 0, "section": 1, "eform": 1}

#: (file, scope, key text) -> the identity the key carries: keyed model lookups other than atoms
ORACLE_MODEL_KEYS = {
    ("oracle/realize_e.py", "_mapped_section", "_map_key(e)"):
        "a section map's identity (name, source, target, class); a bare-name map is its name (lane K)",
    ("oracle/realize_e.py", "_phi", "map_name"): "every caller passes a full identity key (_map_key, anchor carrier)",
    ("oracle/realize_e.py", "_emetric", "key"): "a metric's identity: algebroid name, metric name, structure declarations",
    ("oracle/realize_e.py", "_frame_field", "e.base_name"): "a frame's identity (name, bundle): the bundle is the second key",
    ("oracle/realize_e.py", "_coframe_field", "e.base_name"): "a frame's identity (name, bundle): the bundle is the second key",
    ("oracle/realize_e.py", "_anholonomy", "e.frame_name"): "a TM frame's identity (name, symbolic TM; a fixed-dim TM is refused)",
}


def oracle_model_keys(src: str):
    """``(atom accessors not keyed by atom_key, {(scope, key text)} of other
    keyed model lookups)`` in an oracle module."""
    tree = ast.parse(src)
    bad, other = [], set()

    def visit(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + (node.name,)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _attr(node.func.value) == "model":
            acc = node.func.attr
            if acc in ATOM_ACCESSORS:
                i = ATOM_ACCESSORS[acc]
                arg = node.args[i] if len(node.args) > i else None
                if not (isinstance(arg, ast.Call) and _callee(arg.func) == "atom_key"):
                    bad.append((".".join(scope), node.lineno, ast.get_source_segment(src, node)))
            elif acc in ("section_map", "frame") and node.args:
                other.add((".".join(scope), ast.get_source_segment(src, node.args[0])))
        for c in ast.iter_child_nodes(node):
            visit(c, scope)

    visit(tree, ())
    return bad, other


def test_the_oracle_realizes_atoms_by_identity():
    bad, found = {}, set()
    for p in sorted((ROOT / "oracle").rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        b, other = oracle_model_keys(p.read_text())
        if b:
            bad[rel] = b
        found |= {(rel,) + o for o in other}
    assert not bad, {"atom accessor keyed without atom_key": bad}
    unlisted = sorted(found - set(ORACLE_MODEL_KEYS))
    stale = sorted(set(ORACLE_MODEL_KEYS) - found)
    assert not unlisted and not stale, {"unlisted": unlisted, "stale": stale}


def test_the_oracle_atom_key_carries_every_identity_field():
    from jacopy.central.objects import Bundle, forms, vector_fields
    from jacopy.central.objects.multivector import PVector
    from jacopy.oracle.realize import atom_key

    (X,) = vector_fields("X")
    (u,) = vector_fields("X", bundle=Bundle("E"))
    (w1,) = forms("X", degree=1)
    (w2,) = forms("X", degree=2)
    keys = [atom_key(a) for a in (X, u, w1, w2, PVector("X", degree=2), PVector("X", degree=2, bundle=Bundle("N")))]
    assert len(set(keys)) == len(keys)
    assert atom_key(X) == atom_key(vector_fields("X")[0])


_WRONG_CALC = '''
class D(Derivation):
    context_fields = ("_calculus",)
    def _key(self):
        return (self._name, self._calculus_name)

class R(Definition):
    def __init__(self, calculus, registry=None):
        self._calc = calculus

def tilde_degree(op, calc):
    return op.calculus_name == calc.name

def _vector_field(e, env, path):
    return env.model.vector(("VectorField", e.name))
'''


def test_a_wrong_calculus_identity_is_flagged_by_every_new_scan():
    """False-fix check: a name-keyed calculus operator, an unowned calculus
    rule and a calculus-name comparison are seen."""
    assert context_keys_without_identity(_WRONG_CALC) == ["D"]
    assert unowned_calculus_rules(_WRONG_CALC) == ["R"]
    assert [t for _, _, t in name_compares(_WRONG_CALC)] == ["op.calculus_name == calc.name"]
    bad, _ = oracle_model_keys(_WRONG_CALC)
    assert [b[0] for b in bad] == ["_vector_field"]


_WRONG = '''
class R(Definition):
    anchor = AlgebroidBracket
    def matches(self, expr):
        return isinstance(expr, AlgebroidBracket) and expr.algebroid_name == self._alg.name
    def rewrite(self, expr):
        return AlgebroidBracket(self._alg.name, expr.v, expr.u)

def frame_check(leg, fr):
    return leg.base_name == fr.name

def oracle_side(e, alg):
    return owned_by(alg, e)
'''


def test_a_wrong_fix_is_flagged_by_every_scan():
    """False-fix check: the old name-based spellings are seen."""
    texts = [t for _, _, t in name_compares(_WRONG)]
    assert "expr.algebroid_name == self._alg.name" in texts and "leg.base_name == fr.name" in texts
    assert bare_name_constructions(_WRONG)
    assert ownerless_rules(_WRONG) == ["R"]
    assert predicate_calls(_WRONG) == ["owned_by"]


# --------------------------------------------------------------------- #
# Behaviour: the identity fields decide                                  #
# --------------------------------------------------------------------- #


def test_a_same_named_structure_of_another_bundle_or_anchor_is_not_owned():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.context import owned_by
    from jacopy.central.objects import Bundle

    E = algebroid("E", Bundle("E1"))
    others = (algebroid("E", Bundle("E2")), algebroid("E", Bundle("E1"), anchor_name="σ"))
    u, v = E.sections("u v")
    mine = (E.bracket(u, v), E.anchor(u), E.D(u), E.sharp(E.D(u)))
    assert all(owned_by(E, n) for n in mine)
    for F in others:
        assert not any(owned_by(F, n) for n in mine), F
        assert not any(owned_by(E, n) for n in (F.bracket(u, v), F.anchor(u), F.D(u)))


@pytest.mark.parametrize("make", ["frame", "connection", "metric"])
def test_a_bundle_frame_never_owns_a_default_tm_node(make):
    """Lead's condition: an E-frame (connection, metric) never matches a
    node recorded with the default bundle TM, and conversely."""
    from jacopy.central.objects import Bundle
    from jacopy.central.objects.connection import Connection
    from jacopy.central.objects.frame import Frame
    from jacopy.central.tangent.anholonomy import AnholonomyCoefficient
    from jacopy.packages.metric_affine.frame_components import ConnectionCoefficient, ConnectionForm
    from jacopy.packages.metric_affine.metric import Metric, MetricValue
    from jacopy.core.expr import Symbol

    B = Bundle("E")
    if make == "frame":
        frE, frTM = Frame("e", bundle=B), Frame("e")
        default_nodes = (frTM.field("a"), AnholonomyCoefficient("e", "a", "b", "c"),
                         ConnectionCoefficient("∇", "e", "a", "b", "c"), ConnectionForm("∇", "e", "a", "b"))
        assert not any(frE.owns(n) for n in default_nodes)
        assert all(frTM.owns(n) for n in default_nodes)
        assert not frTM.owns(frE.field("a")) and frE.owns(frE.field("a"))
    elif make == "connection":
        cE, cTM = Connection("∇", bundle=B), Connection("∇")
        default_nodes = (cTM.op(Symbol("X")), ConnectionCoefficient("∇", "e", "a", "b", "c"))
        assert not any(cE.owns(n) for n in default_nodes)
        assert all(cTM.owns(n) for n in default_nodes)
        assert not cTM.owns(cE.op(Symbol("X")))
    else:
        gE, gTM = Metric("g", bundle=B), Metric("g")
        v = MetricValue("g", Symbol("X"), Symbol("Y"))
        assert gTM.owns(v) and not gE.owns(v)
        assert gE.owns(gE(Symbol("X"), Symbol("Y"))) and not gTM.owns(gE(Symbol("X"), Symbol("Y")))


def test_a_bare_name_node_is_resolved_only_inside_an_engine_and_the_chain_says_so():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.algebroid.context import AlgebroidBracket, owned_by, section_bundle
    from jacopy.central.objects import Bundle
    from jacopy.core.expr import Integer
    from jacopy.core.registry import PropertyRegistry
    from jacopy.proof.result import prove

    E = algebroid("E", Bundle("E"))
    u, = E.sections("u")
    bare = AlgebroidBracket("E", u, Integer(0))
    # outside an engine: no identity, nothing decided (default reject)
    assert section_bundle(bare) is None and not owned_by(E, bare)
    reg = PropertyRegistry()
    res = prove(bare, Integer(0), engine=algebroid_engine(E, registry=reg), registry=reg)
    assert res.closed
    rules = [s.rule for s in res.chain]
    assert any(r.startswith("owner resolution: the bare name 'E'") for r in rules), rules


# --------------------------------------------------------------------- #
# R-9: a rule matching a calculus operator asks which calculus it is     #
# --------------------------------------------------------------------- #

#: the calculus operator classes a rule may match on
CALCULUS_OPS = frozenset({"ExteriorDerivative", "LieDerivative"})
#: the owner tests (THE ``belongs_to``, and the TM-calculus wrappers around it)
OWNER_TESTS = frozenset({"belongs_to", "_of_tm_calculus", "_is_cartan_tm_d", "_cartan"})

#: (module, top-level class or function) -> why matching a calculus operator
#: there needs no owner test
CALCULUS_BLIND = {
    ("central/calculus/bracket_calculus.py", "belongs_to"): "THE owner test itself",
    ("central/objects/kind.py", "_certified_wedge_shift"):
        "calculus-agnostic degree shift: every calculus' d raises its own form degree by one and L_X keeps it; "
        "the TYPE of the result is decided by _kind_of_act, which asks _of_tm_calculus",
    ("central/objects/kind.py", "_kind_of_hooked_act"):
        "tells d from L_V of the calculus _hooked_calculus already took from the operator itself (it asks "
        "_of_tm_calculus); the slots are typed by THAT calculus' own hooks, so no other calculus is consulted",
    ("proof/kernel/extensionality.py", "_maybe_zero"):
        "an OVER-approximation (MAY be zero, read by is_defined): yes for any calculus' d∘d is the cautious side",
    ("oracle/check.py", "scan"): "oracle: reads the operator's calculus identity itself (oracle independence)",
    ("oracle/check.py", "structure_bivector_keys"): "oracle: reads the operator's own structure (oracle independence)",
    ("oracle/check.py", "_op_raise"): "oracle: reports an unsupported operator (refuses, grants nothing)",
    ("oracle/check.py", "max_exterior_degree"): "oracle: a degree bound for the model (grants nothing)",
    ("oracle/select.py", "scan_algebroid"): "oracle: collects the algebroids an expression uses (selection only)",
}


def _names(node):
    return {x.id if isinstance(x, ast.Name) else x.attr
            for x in ast.walk(node) if isinstance(x, (ast.Name, ast.Attribute))}


def _callees(node):
    out = set()
    for c in ast.walk(node):
        if isinstance(c, ast.Call):
            f = c.func
            out.add(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None)
    return out


def calculus_blind_units(src: str):
    """Top-level classes / functions that test ``isinstance(x, d / L)`` (or
    ``type(x) is d / L``) and never call an owner test."""
    tree = ast.parse(src)
    out = []
    for unit in tree.body:
        if not isinstance(unit, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        matched = False
        for c in ast.walk(unit):
            if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "isinstance" and len(c.args) == 2:
                matched |= bool(_names(c.args[1]) & CALCULUS_OPS)
            if isinstance(c, ast.Compare) and isinstance(c.left, ast.Call) and getattr(c.left.func, "id", None) == "type":
                matched |= any(_names(x) & CALCULUS_OPS for x in c.comparators)
        if matched and not _callees(unit) & OWNER_TESTS:
            out.append(unit.name)
    return out


def test_every_rule_on_a_calculus_operator_asks_whose_it_is():
    """R-9 (K-SAG F25G2 T1 K-3): a library unit matching a ``d`` / ``L_X``
    asks ``belongs_to`` (whatever its constructor takes) or is listed."""
    found = set()
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        for unit in calculus_blind_units(p.read_text()):
            found.add((rel, unit))
    assert sorted(found - set(CALCULUS_BLIND)) == [], ("unlisted", sorted(found - set(CALCULUS_BLIND)))
    assert sorted(set(CALCULUS_BLIND) - found) == [], ("stale", sorted(set(CALCULUS_BLIND) - found))


def test_wrong_fix_a_calculus_rule_without_an_owner_test_is_seen():
    synthetic = (
        "class R(Definition):\n"
        "    def matches(self, e):\n"
        "        return isinstance(e.op, ExteriorDerivative)\n"
        "class S(Definition):\n"
        "    def matches(self, e):\n"
        "        return type(e.op) is LieDerivative\n"
        "class T(Definition):\n"
        "    def matches(self, e):\n"
        "        return isinstance(e.op, (Interior, ExteriorDerivative)) and belongs_to(e.op, CARTAN_TM)\n"
    )
    assert calculus_blind_units(synthetic) == ["R", "S"]


def test_the_projector_absorbs_only_the_tm_differential():
    # T1 K-3: P(dg) = dg is a hypothesis about the TM d; d~ and d_E are not it
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
    from jacopy.central.objects import Bundle, functions
    from jacopy.central.objects.endomorphism import EndoForm
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.generalized.exact_locality_projector import ProjectorAbsorbsExactFormsDefinition
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_calculus

    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    rule = ProjectorAbsorbsExactFormsDefinition("P", reg)
    E = algebroid("E", Bundle("E"))
    assert rule.matches(EndoForm("P", Act(CARTAN_TM.d, g)))
    for d in (tilde_calculus(poisson_structure()).d, algebroid_calculus(E).d,
              ExteriorDerivative("Cartan-X", skew=True)):
        assert not rule.matches(EndoForm("P", Act(d, g))), d
