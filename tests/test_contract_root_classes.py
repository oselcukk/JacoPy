"""The root classes of the false-CLOSED bugs, as permanent scans (K-SAG F25-4 lane KS).

``audit/2026-10-17-ksag/KAPI-KOK-SINIFLARI.md`` lists the logic errors the F25G3 gate round's
false CLOSED verdicts came from. Each class gets a scan over the WHOLE library here (shared
world and AST helpers: ``tests/_root_classes.py``):

* KS-1 a check present in one family member and missing in its copy -- the slot-fidelity table
  (every edge of every node class replaced by a foreign-bundle, a wrong-kind and an undefined
  value), the ``value_kind`` bundle-check table, every ``_common_bundle`` call against ``_CLASH``;
* KS-2 two sources of one answer -- the answerer inventory (one definition per question, copies
  only as pure delegates), the bundle-identity predicates on a bundle sample, the Koszul sign of
  sort_product against THE type query's degrees;
* KS-3 a zero shortcut that skips the type -- a zero-parameter operator applied outside its
  domain, a zero next to an undefined operand;
* KS-4 a node not bound to its structure -- two structures on one bundle, one's rule never
  closes the other's goal;
* KS-5 a sub-proof outside the kernel -- composite strategies fed an empty / foreign chain, and
  the inventory of sub-chains embedded without ``certify``;
* KS-6 a wrong fallback branch -- operators never typed as values (bare, in a sum, a wedge, a
  product), and the census of the classes reaching the two fallback branches of ``kind_of``;
* KS-7 an over-read declaration -- the declaration x arity matrix and conflicting pairs;
* KS-8 an unrecorded user datum -- every unrecorded registry / protocol read, and the census of
  declarations a CLOSED verdict rests on.

Every list is two-way (an unlisted hit fails; a listed entry that no longer occurs fails).
``ALLOWED_*`` entries are safe with their reason; ``PENDING_*`` entries are REAL violations owned
by another lane of the round (``"pending: lane <X>, <finding>"``) -- they must all be gone once
the round is merged. Each scan has a wrong-fix test: a known bug put back (monkeypatched) turns
it red. Like the other ratchets these guard against accidental regressions, not deliberately
obfuscated spellings."""

from __future__ import annotations

import ast
import inspect
import itertools
import sys

import pytest

import _root_classes as rc
from _root_classes_pending import SIGN_PENDING


def _pending(label):
    assert label.startswith("pending: lane ") and "," in label, label
    return label


def _two_way(found, allowed, pending, what):
    listed = set(allowed) | set(pending)
    assert not set(allowed) & set(pending), f"{what}: an entry is both allowed and pending"
    unlisted = sorted(set(found) - listed, key=str)
    stale = sorted(listed - set(found), key=str)
    assert not unlisted, f"{what}: new hits (fix them, or list them with a reason): {unlisted}"
    assert not stale, f"{what}: stale entries (no longer occur -- delete them): {stale}"
    for k, r in allowed.items():
        assert isinstance(r, str) and len(r) > 30, (what, k)
    for k, r in pending.items():
        _pending(r)


# ===================================================================== #
# KS-1: a check present in one copy and missing in its sibling            #
# ===================================================================== #

#: (class, edge, variant) -> reason the outcome is no false typing
ALLOWED_SWAP = {
    ("Antisymmetrization", 0, "wrong"): "Alt of a 1-tensor (a vector) is the vector itself: a well-typed value",
    ("Symmetrization", 0, "wrong"): "Sym of a 1-tensor (a vector) is the vector itself: a well-typed value",
    ("IndexedSum", 0, "wrong"): "a finite sum has the kind of its body: replacing the body re-types the sum",
    ("Neg", 0, "wrong"): "negation has the kind of its operand: a form operand gives a form",
    ("Sum", 0, "wrong"): "f + om is an inhomogeneous element of Omega^*(M) (lead decision (A)): typed",
    ("Sum", 1, "wrong"): "f - om is an inhomogeneous element of Omega^*(M) (lead decision (A)): typed",
    ("Power", 0, "wrong"): "om^2 is the product om.om of a value with itself: a form (typing totality)",
    ("Product", 0, "wrong"): "om.X is a vector-valued 1-form (Omega^1(M;TM), lead rule of 2026-10-29)",
    ("Product", 1, "wrong"): "f.om is a 1-form (a function times a value)",
    ("TensorProduct", 0, "wrong"): "X (x) et is a mixed tensor: every value enters a tensor product",
    ("TensorProduct", 1, "wrong"): "om (x) X is a mixed tensor: every value enters a tensor product",
    ("Interior", 0, "foreign"): "iota_q of a section of ANY bundle is that bundle's interior (bundle-polymorphic "
                                "operator); its application is typed (iota_q of a TM form is a mismatch)",
}

#: (class, edge, variant) -> pending label
PENDING_SWAP = {}  # emptied by the merge of lanes T5 and R (MERGE-F25-5)


@pytest.fixture(scope="module")
def swapped():
    W = rc.world()
    return W, rc.swap_outcomes(W)


def test_ks1_the_catalogue_has_one_instance_of_every_node_class():
    classes = set(rc.library_node_classes())
    cat = set(rc.catalogue())
    assert not classes - cat, f"add a catalogue instance (tests/_root_classes.py) for: {sorted(classes - cat)}"
    assert not cat - classes, f"stale catalogue entries: {sorted(cat - classes)}"


def test_ks1_the_catalogue_is_well_typed():
    from jacopy.central.objects.kind import kind_of

    W = rc.world()
    untyped = {n: rc.show(kind_of(x, W["reg"])) for n, x in rc.catalogue(W).items() if not kind_of(x, W["reg"]).known}
    # leaves of no kind (a bare symbol, an index, pattern wildcards) and the Bourbaki symbol whose
    # catalogue instance mixes the quintet with a TM function slot (a known mismatch, kept as one);
    # BSymbolL of a structure's own R-section is typed since lane R bound it to its structure
    assert set(untyped) == {"Symbol", "FrameIndex", "Wildcard", "SeqWildcard", "BSymbol"}, untyped


def test_ks1_slot_fidelity_every_edge_of_every_node(swapped):
    W, out = swapped
    assert len(out) > 250  # the table really covers the library
    _two_way(rc.suspicious(out), ALLOWED_SWAP, PENDING_SWAP, "slot fidelity")


def test_ks1_wrong_fix_torsion_checking_one_slot_only_is_seen(monkeypatch):
    """put K4X-F S-1 back in the copy that has the check: Torsion typed like Curvature (last slot only)."""
    from jacopy.central.objects.kind import Kind, kind_of, typed_from_operands
    from jacopy.core.trust import same_bundle
    from jacopy.packages.metric_affine.torsion_curvature import Torsion

    def one_slot(self, registry=None):
        b = kind_of(self._Y, registry).bundle
        if b is not None and not same_bundle(b, self._bundle):
            return Kind("mismatch")
        return typed_from_operands(Kind("vector", bundle=self._bundle), ((self._X, "vector"), (self._Y, "vector")),
                                   registry)

    monkeypatch.setattr(Torsion, "value_kind", one_slot)
    bad = rc.suspicious(rc.swap_outcomes(nodes={"Torsion": rc.catalogue()["Torsion"]}))
    assert ("Torsion", 0, "foreign") in bad, bad


_BUNDLE_CHECKS = frozenset({"same_bundle", "one_bundle", "_common_bundle", "part_slot", "_mapped_slots",
                            "_quintet_bundle", "bundle_identity"})

#: (file, class) -> reason a value_kind with a vector / form slot needs no bundle comparison
ALLOWED_VALUE_KIND = {
    ("packages/poisson/symplectic.py", "SymplecticHamiltonianVF"):
        "one bundle-carrying slot (the 2-form); the value lives on THAT form's bundle (propagated, nothing to compare)",
}
PENDING_VALUE_KIND = {}  # emptied by the merge of lanes T5 and R (MERGE-F25-5)


def _value_kind_family():
    out = {}
    for key, fn in rc.classes_defining("value_kind").items():
        wants = {n.elts[1].value for n in ast.walk(fn)
                 if isinstance(n, ast.Tuple) and len(n.elts) >= 2 and isinstance(n.elts[1], ast.Constant)
                 and isinstance(n.elts[1].value, str)}
        out[key] = (wants & {"vector", "form", "multivector", "section", "tangent"},
                    (rc.names_in(fn) & _BUNDLE_CHECKS) | _structure_bundle_typing(fn))
    return out


def _structure_bundle_typing(fn):
    """THE typing's own bundle comparison (lane T5): ``typed_from_operands(..., bundle=<the structure's
    bundle>)`` judges every operand against that bundle."""
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == "typed_from_operands":
            if any(k.arg == "bundle" for k in n.keywords):
                return {"typed_from_operands(bundle=)"}
    return set()


def test_ks1_every_value_kind_with_a_geometric_slot_compares_bundles():
    fam = _value_kind_family()
    assert len(fam) >= 25
    hits = {k for k, (geo, chk) in fam.items() if geo and not chk}
    _two_way(hits, ALLOWED_VALUE_KIND, PENDING_VALUE_KIND, "value_kind bundle checks")


def _common_bundle_calls(tree):
    """``(function, line, checked)`` for every ``_common_bundle`` call: its result is bound to a name
    that the function compares with ``_CLASH``."""
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "_common_bundle":
            continue
        parent = {c: n for n in ast.walk(fn) for c in ast.iter_child_nodes(n)}
        clash_names = set()
        for c in ast.walk(fn):
            if isinstance(c, ast.Compare):
                operands = [c.left, *c.comparators]
                if any(isinstance(x, ast.Name) and x.id == "_CLASH" for x in operands):
                    clash_names |= {x.id for x in operands if isinstance(x, ast.Name)}
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and rc.call_name(n) == "_common_bundle":
                p = parent[n]
                tgt = p.targets[0].id if isinstance(p, ast.Assign) and isinstance(p.targets[0], ast.Name) else None
                out.append((fn.name, tgt is not None and tgt in clash_names))
    return out


def test_ks1_every_common_bundle_result_is_checked_for_a_clash():
    calls = _common_bundle_calls(rc.parsed()["central/objects/kind.py"])
    assert len(calls) >= 4
    unchecked = {(f, i) for i, (f, ok) in enumerate(sorted(calls)) if not ok}
    unchecked = {f for f, _ in unchecked}
    _two_way(unchecked, {}, {}, "_common_bundle callers")


def test_ks1_wrong_fix_an_unchecked_common_bundle_call_is_seen():
    src = ("def g(parts):\n    b = _common_bundle(parts)\n    if b is _CLASH:\n        return 1\n    return b\n"
           "def h(parts):\n    return _common_bundle(parts)\n")
    assert sorted(_common_bundle_calls(ast.parse(src))) == [("g", True), ("h", False)]


def application_fidelity():
    """``{(operator, argument): kind}``: the TM operators of the library (a vector / form / multivector
    parameter on TM) applied to a value of ANOTHER bundle; every member of the family refuses it."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.kind import kind_of

    W = rc.world()
    C = rc.catalogue(W)
    out = {}
    for on in ("Interior", "TildeInterior", "MultivectorInterior", "LieDerivative", "CovariantOp", "Flat", "Sharp",
               "ExteriorDerivative"):
        for an in ("u", "mu", "q", "nu"):
            k = kind_of(Act(C[on], W[an]), W["reg"])
            if k.kind not in ("mismatch", "unknown"):
                out[(on, an)] = rc.show(k)
    return out


def test_ks1_every_tm_operator_refuses_another_bundles_value():
    _two_way(application_fidelity(), {}, {}, "TM operators on foreign values")


def test_ks1_wrong_fix_a_lie_derivative_without_the_value_check_is_seen(monkeypatch):
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects import kind as K

    real = K._kind_of_impl

    def unchecked(expr, registry=None):
        if isinstance(expr, Act) and isinstance(expr.op, LieDerivative):
            return real(expr.arg, registry)
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", unchecked)
    assert ("LieDerivative", "u") in application_fidelity()


# ===================================================================== #
# KS-2: two sources of one answer                                        #
# ===================================================================== #

#: the one source of each fundamental question, and its known spellings
QUESTIONS = {
    "bundle identity": ("core/trust.py", "same_bundle", {"same_bundle", "_same_bundle", "same_bundles"}),
    "tangent bundle": ("core/trust.py", "is_tangent_bundle", {"is_tangent_bundle", "_is_tangent_bundle"}),
    "operator degree": ("algebra/derivation.py", "degree_of", {"degree_of", "_degree_of"}),
    "exterior kind": ("central/objects/kind.py", "kind_of", {"kind_of", "_kind_of"}),
    "definedness": ("proof/kernel/extensionality.py", "is_defined", {"is_defined", "_is_defined"}),
}

#: (file, function) -> reason a second definition is no second source
ALLOWED_ANSWERERS = {
    ("central/objects/operand.py", "same_bundle"):
        "THE TYPING bundle COMPATIBILITY (lane T5, K4X-C M-1): it asks the trust identity first and adds one "
        "rule -- every TM dimension flavour is one bundle; the trust identity (certificates, structure owners) "
        "stays dimension-exact. NOT transitive (TM ~ TM(dim=3), TM ~ TM(dim=2), TM(dim=3) !~ TM(dim=2)): a "
        "multi-operand check asks operand.unify_bundles, never this predicate against a fixed reference "
        "(K-SAG F25-5 B, KS-9). Two questions, one source each",
    ("algorithms/sort_product.py", "_degree_of"): "the sorter's error text around THE degree_of (no own grading)",
}
PENDING_ANSWERERS = {}  # emptied by the merge (MERGE-F25-5)


def _pure_delegate(fn, canonical):
    """the body (after a docstring and imports) is one ``return canonical(...)``."""
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
            and not isinstance(s, (ast.Import, ast.ImportFrom))]
    return (len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Call)
            and rc.call_name(body[0].value) in (canonical, "_" + canonical, "_t", "_identity"))


def answerer_copies():
    out = set()
    for q, (home, canon, spellings) in QUESTIONS.items():
        for name in spellings:
            for (rel, qual), fn in rc.functions_named(name).items():
                if "." in qual:  # a method answers about its own object, not the question
                    continue
                if (rel, qual) == (home, canon) or _pure_delegate(fn, canon):
                    continue
                out.add((rel, qual))
    return out


def test_ks2_one_definition_per_question():
    for q, (home, canon, _) in QUESTIONS.items():
        assert (home, canon) in rc.functions_named(canon), (q, home, canon)
    _two_way(answerer_copies(), ALLOWED_ANSWERERS, PENDING_ANSWERERS, "answerer copies")


def test_ks2_wrong_fix_a_copied_predicate_is_seen():
    good = ast.parse("def same_bundle(a, b):\n    '''d'''\n    from x import same_bundle as _identity\n"
                     "    return _identity(a, b)\n").body[0]
    bad = ast.parse("def same_bundle(a, b):\n    return a == b\n").body[0]
    assert _pure_delegate(good, "same_bundle") and not _pure_delegate(bad, "same_bundle")


def _bundle_samples():
    from jacopy.central.objects import Bundle
    from jacopy.central.objects.bundle import TangentBundle

    return {"TM": TangentBundle(), "TM3": TangentBundle(dim=3), "TM4": TangentBundle(dim=4),
            "E": Bundle("E"), "E'": Bundle("E"), "E3": Bundle("E", dim=3), "F": Bundle("F")}


def bundle_predicate_disagreements():
    from jacopy.central.objects import operand
    from jacopy.core import trust
    from jacopy.research import sections

    preds = {"operand.same_bundle": operand.same_bundle, "research._same_bundle": sections._same_bundle}
    S = _bundle_samples()
    out = set()
    for (na, a), (nb, b) in itertools.product(S.items(), repeat=2):
        ref = trust.same_bundle(a, b)
        for pn, p in preds.items():
            if p(a, b) != ref:
                out.add((pn, na, nb))
    return out


_TM_FLAVOUR = ("the typing compatibility's one rule (ALLOWED_ANSWERERS, operand.same_bundle): a TM of no "
               "declared dimension is compatible with every TM dimension flavour; the trust identity is "
               "dimension-exact. Two flavours of DIFFERENT dimensions agree with the identity (not compatible)")
_DELEGATE = ("research/sections._same_bundle is a pure delegate of operand.same_bundle (KS-NEW-4 closed in "
             "F25-4): it inherits exactly the typing compatibility's TM flavour rule")
#: (predicate, a, b) -> reason the predicate may answer otherwise than the trust identity; judged pair by
#: pair (K-SAG F25G4 K1 K-1: a group-level list let a name-only predicate pass)
ALLOWED_BUNDLE_DISAGREEMENTS = {
    **{("operand.same_bundle", a, b): _TM_FLAVOUR
       for a, b in (("TM", "TM3"), ("TM3", "TM"), ("TM", "TM4"), ("TM4", "TM"))},
    **{("research._same_bundle", a, b): _DELEGATE
       for a, b in (("TM", "TM3"), ("TM3", "TM"), ("TM", "TM4"), ("TM4", "TM"))},
}


def test_ks2_the_bundle_predicates_agree_with_the_one_identity():
    _two_way(bundle_predicate_disagreements(), ALLOWED_BUNDLE_DISAGREEMENTS, {}, "bundle predicates")


def test_ks2_wrong_fix_a_name_only_bundle_predicate_is_seen(monkeypatch):
    from jacopy.central.objects import operand

    monkeypatch.setattr(operand, "same_bundle", lambda a, b: getattr(a, "name", a) == getattr(b, "name", b))
    assert ("operand.same_bundle", "E", "E3") in bundle_predicate_disagreements()


def test_ks2_the_koszul_sign_of_the_sorter_is_the_type_querys():
    found = rc.sign_disagreements()
    assert all(v in ("sign", "refused") for v in found.values())
    _two_way(found, {}, {k: "pending: lane D, T1 S-1 (one degree source)" for k in SIGN_PENDING},
             "sort_product sign vs kind_of degree")
    assert SIGN_PENDING == found  # the outcome kind too


def test_ks2_wrong_fix_a_sorter_that_reads_its_own_degree_is_seen(monkeypatch):
    import importlib

    from jacopy.core.symbolic_degree import Degree

    sort_product = importlib.import_module("jacopy.algorithms.sort_product")

    monkeypatch.setattr(sort_product, "_degree_of", lambda factor, registry: Degree.const(0))
    found = rc.sign_disagreements()
    assert set(found) - set(SIGN_PENDING), "a sign read from a constant degree must disagree somewhere new"


# ===================================================================== #
# KS-3: a zero shortcut that skips the type                               #
# ===================================================================== #


def _operators(W):
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.packages.poisson.tilde import tilde_calculus

    C = rc.catalogue(W)
    ops = {k: C[k] for k in ("Interior", "TildeInterior", "MultivectorInterior", "LieDerivative", "CovariantOp",
                             "Flat", "Sharp")}
    ops["AlgebroidLie"] = algebroid_calculus(W["E"]).lie(W["u"])
    ops["TildeLie"] = tilde_calculus(W["PS"]).lie(W["om"])
    return ops


def zero_parameter_hits():
    """``{(operator, argument): outcome}``: the operator with its parameter replaced by 0, applied to an
    argument the operator with a non-zero parameter refuses (a mismatch) -- typed, or closing ``= 0``
    / ``+ f = f``."""
    from jacopy import prove
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Integer, Sum
    from jacopy.core.fields import edges, rebuild

    W = rc.world()
    reg = W["reg"]
    eng = tangent_engine(registry=reg)
    args = {k: W[k] for k in "f X om a2 P2 u mu q nu".split()}
    hits, probes = {}, 0
    for on, op in _operators(W).items():
        es = tuple(edges(op))
        op0 = rebuild(op, (Integer(0),) + es[1:])
        for an, a in args.items():
            if kind_of(Act(op, a), reg).kind != "mismatch":
                continue
            probes += 1
            z = Act(op0, a)
            k = kind_of(z, reg).kind
            r1 = prove(z, Integer(0), engine=eng, registry=reg).status
            r2 = prove(Sum(z, W["f"]), W["f"], engine=eng, registry=reg).status
            if "CLOSED" in (r1, r2):
                hits[(on, an)] = "closed"
            elif k not in ("mismatch", "unknown"):
                hits[(on, an)] = "typed:" + k
    return hits, probes


_ZERO_OF_ITS_BUNDLE = ("the numeral 0 reads as the zero of the bundle whose interior product with the value IS "
                      "defined: iota_0 mu_E = 0 is a defined zero (lane T5, KS-NEW-3, lead's reading); only a "
                      "value no interior product takes (a vector, a multivector, a section) is a mismatch")
_ZERO_CARRIER = ("the lead's one zero rule (F25-5-GIRDI K1, MERGE-F25-5 section 10 (a); lane Z): the bare "
                 "numeral 0 as a musical carrier is bound to NO bundle, so it is the zero metric of the value's "
                 "own bundle -- 0-flat(u_E) = 0 and 0-sharp(mu_E) = 0 are defined zeros; a carrier bound to a "
                 "bundle (a typed zero 0*g) applied to another bundle's value stays a mismatch "
                 "(test_f25_5z_zero_rule)")
ALLOWED_ZERO_OPERATOR = {
    **{(on, a): _ZERO_OF_ITS_BUNDLE for on in ("Interior", "MultivectorInterior") for a in ("mu", "nu")},
    ("Flat", "u"): _ZERO_CARRIER, ("Flat", "q"): _ZERO_CARRIER,
    ("Sharp", "mu"): _ZERO_CARRIER, ("Sharp", "nu"): _ZERO_CARRIER,
}
#: empty since the F25-5 merge (lane Z decided MERGE-F25-5 section 10 (a) by the one zero rule)
PENDING_ZERO_OPERATOR: dict = {}


def test_ks3_a_zero_parameter_never_widens_an_operators_domain():
    hits, probes = zero_parameter_hits()
    assert probes >= 45
    _two_way(hits, ALLOWED_ZERO_OPERATOR, PENDING_ZERO_OPERATOR, "zero-parameter operators")


def test_ks3_wrong_fix_a_zero_tilde_lie_derivative_is_seen(monkeypatch):
    """put T2a S-1 back in a copy that is right today: L~_0 of a value outside the tilde calculus is ZERO."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects import kind as K

    real = K._kind_of_impl

    def zero_shortcut(expr, registry=None):
        if isinstance(expr, Act) and isinstance(expr.op, LieDerivative) \
                and real(expr.op.vector, registry).kind == "zero":
            return K.ZERO
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", zero_shortcut)
    hits, _ = zero_parameter_hits()
    assert any(on == "TildeLie" for on, _ in hits), hits
    assert not any(on == "TildeLie" for on, _ in PENDING_ZERO_OPERATOR)


def zero_next_to_undefined():
    """``{(class, zero edge, undefined edge): (kind, status)}`` for every catalogue node with two
    edges or more: one edge replaced by 0, another by ``0^(-1)``. Nothing may close; THE type query
    must not grade an undefined value (pending the inverse-definedness rule of lane T5)."""
    from jacopy import prove
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Integer
    from jacopy.core.fields import edges, rebuild

    W = rc.world()
    reg = W["reg"]
    eng = tangent_engine(registry=reg)
    out = {}
    for name, n in sorted(rc.catalogue(W).items()):
        es = tuple(edges(n))
        for i, j in itertools.permutations(range(len(es)), 2):
            new = list(es)
            new[i], new[j] = Integer(0), W["undef"]
            try:
                m = rebuild(n, tuple(new))
            except Exception:  # noqa: BLE001 - a constructor refusing the value is a fine answer
                continue
            out[(name, i, j)] = (kind_of(m, reg).kind, prove(m, Integer(0), engine=eng, registry=reg).status)
    return out


def test_ks3_a_zero_never_absorbs_an_undefined_neighbour():
    out = zero_next_to_undefined()
    assert len(out) >= 20
    closed = {k for k, (_, s) in out.items() if s == "CLOSED"}
    assert not closed, closed
    graded = {k for k, (kd, _) in out.items() if kd not in ("mismatch", "unknown")}
    pend = "pending: lane T5, inverse definedness (Kurallar: a proven zero's inverse is undefined; kind_of grades it)"
    _two_way(graded, {}, {k: pend for k in graded_pending()}, "zero next to an undefined value")


def graded_pending():
    return set()  # emptied by lane T5's inverse-definedness rule (MERGE-F25-5)


# ===================================================================== #
# KS-4: a node not bound to its structure                                 #
# ===================================================================== #


def cross_structure_goals():
    """``[(label, lhs, rhs, engine, registry, should_close)]``: two structures of one kind on ONE
    bundle; a goal that holds by the first structure's declaration (the correct twin, closes) and the
    same goal stated with the second structure's nodes (must not close)."""
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
    from jacopy.central.algebroid.operators import Jacobiator
    from jacopy.central.objects import Bundle, functions, vector_fields
    from jacopy.central.objects.connection import connection
    from jacopy.core.expr import Integer
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.metric_affine.metric import metric
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine
    from jacopy.packages.metric_affine.torsion_curvature import torsion
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    B = Bundle("E")
    E1 = algebroid("E", B, declare=("lie",))
    E2 = algebroid("E2", B)
    E3 = algebroid("E", B, anchor_name="σ")
    u, v, w = E1.sections("u v w")
    ae = algebroid_engine(E1, registry=reg)
    pi1, pi2 = poisson_structure("pi"), poisson_structure("pi2")
    pe = poisson_engine(registry=reg, structures=(pi1,))
    c1, c2 = connection("nabla"), connection("nabla2")
    g1, g2 = metric("g"), metric("g2")
    me = metric_affine_engine(registry=reg, torsion_free=(c1,), compatible=((c1, g1),))
    return [
        ("Jacobi of the declared algebroid", Jacobiator("E", u, v, w), Integer(0), ae, reg, True),
        ("Jacobi of another algebroid on the bundle", Jacobiator("E2", u, v, w), Integer(0), ae, reg, False),
        ("two anchors on one bundle", E1.anchor(u), E2.anchor(u), ae, reg, False),
        ("two brackets on one bundle", E1.bracket(u, v), E2.bracket(u, v), ae, reg, False),
        ("one name, another anchor", E1.anchor(u), E3.anchor(u), ae, reg, False),
        ("one name, another anchor: brackets", E1.bracket(u, v), E3.bracket(u, v), ae, reg, False),
        ("two Poisson brackets", pi1.bracket(f, g), pi2.bracket(f, g), pe, reg, False),
        ("torsion of the declared torsion-free connection", torsion(c1, X, Y), Integer(0), me, reg, True),
        ("torsion of another connection", torsion(c2, X, Y), Integer(0), me, reg, False),
        ("two metrics", g1(X, Y), g2(X, Y), me, reg, False),
    ]


def test_ks4_a_structures_rule_never_closes_another_structures_goal():
    from jacopy import prove

    wrong = []
    for label, lhs, rhs, eng, reg, should in cross_structure_goals():
        st = prove(lhs, rhs, engine=eng, registry=reg).status
        if (st == "CLOSED") != should:
            wrong.append((label, st))
    assert not wrong, wrong


def test_ks4_wrong_fix_a_metric_value_bound_to_no_metric_is_seen(monkeypatch):
    """put the root back: a metric value whose identity forgets its metric (g(X, Y) of ANY metric)."""
    from jacopy.packages.metric_affine.metric import MetricValue

    monkeypatch.setattr(MetricValue, "_key", lambda self: (self._X, self._Y, self._bundle))
    with pytest.raises(AssertionError, match="two metrics"):
        test_ks4_a_structures_rule_never_closes_another_structures_goal()


# ===================================================================== #
# KS-5: a sub-proof outside the kernel                                    #
# ===================================================================== #


def _empty_and_foreign():
    from jacopy.core.expr import Integer, Neg, Sum
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.strategies import ExpandAndSimplify, Strategy

    class EmptyChain(Strategy):
        """a caller's (buggy) sub-strategy: proposes an empty chain."""

        name = "EmptyChain"

        def prove(self, lhs, rhs, *, registry=None, engine=None):
            return ProofChain()

    class OtherGoal(Strategy):
        """a caller's sub-strategy returning the minted chain of ANOTHER true goal."""

        name = "OtherGoal"

        def __init__(self, h):
            self._h = h

        def prove(self, lhs, rhs, *, registry=None, engine=None):
            return ExpandAndSimplify().prove(Sum(self._h, Neg(self._h)), Integer(0), registry=registry, engine=engine)

    return EmptyChain, OtherGoal


def composite_verdicts():
    """``{(sub-strategy, entry): status}``: every library entry that takes a caller's strategy, fed one
    that proposes an empty chain or another goal's chain, on a FALSE goal (X = Y on functions, g = h)."""
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.registry import PropertyRegistry
    from jacopy.errors import ProofFailure
    from jacopy.proof.result import prove
    from jacopy.proof.strategies import AgreementOnGenerators, PortfolioStrategy, UnrollToFoundations
    from jacopy.proof.validity import GenericFunctions
    from jacopy.proof.verifier import prove_operator_equation, show_equal

    EmptyChain, OtherGoal = _empty_and_foreign()
    reg = PropertyRegistry()
    g, h = functions("g h", registry=reg)
    X, Y = vector_fields("X Y")
    eng = tangent_engine(registry=reg)
    gens = GenericFunctions(avoid=(X, Y))
    out = {}
    for sub in (EmptyChain(), OtherGoal(h)):
        sn = type(sub).__name__
        entries = {
            "method": lambda: prove(g, h, engine=eng, registry=reg, method=sub),
            "UnrollToFoundations": lambda: prove(g, h, engine=eng, registry=reg, method=UnrollToFoundations(sub)),
            "PortfolioStrategy": lambda: prove(g, h, engine=eng, registry=reg, method=PortfolioStrategy([sub])),
            "AgreementOnGenerators": lambda: prove(X, Y, engine=eng, registry=reg,
                                                   method=AgreementOnGenerators(gens, sub_strategy=sub)),
            "prove_operator_equation": lambda: prove_operator_equation(X, Y, gens, registry=reg, engine=eng,
                                                                       sub_strategy=sub),
            "Portfolio(Agreement)": lambda: prove(X, Y, engine=eng, registry=reg, method=PortfolioStrategy(
                [AgreementOnGenerators(gens, sub_strategy=sub)])),
            "Unroll(Agreement)": lambda: prove(X, Y, engine=eng, registry=reg, method=UnrollToFoundations(
                AgreementOnGenerators(gens, sub_strategy=sub))),
            "show_equal": lambda: show_equal(g, h, registry=reg, engine=eng, strategy=sub),
        }
        for en, mk in entries.items():
            try:
                r = mk()
                out[(sn, en)] = r.status if hasattr(r, "status") else "chain"
            except ProofFailure:
                out[(sn, en)] = "ProofFailure"
    return out


PENDING_COMPOSITE = {}  # emptied by lane P4's certified_premise (MERGE-F25-5)


@pytest.mark.oracle_exempt(reason="the rows state deliberately false operator equations (K4X-A S-1 family)")
def test_ks5_no_composite_strategy_closes_on_a_sub_chain_the_kernel_never_saw():
    out = composite_verdicts()
    assert len(out) == 16
    closed = {k for k, s in out.items() if s in ("CLOSED", "chain")}
    _two_way(closed, {}, PENDING_COMPOSITE, "composite strategies")


@pytest.mark.oracle_exempt(reason="the rows state deliberately false operator equations (K4X-A S-1 family)")
def test_ks5_wrong_fix_a_premise_taken_without_the_kernel_is_seen(monkeypatch):
    """MERGE-F25-5 section 10.6: put K4X-A S-1 back (a composite premise attached on the proposer's word,
    certified_premise not asking certify) -- the runtime scan sees a CLOSED false operator equation."""
    from jacopy.proof import result

    monkeypatch.setattr(result, "certified_premise", lambda goal, chain, **kw: chain)
    verdicts = composite_verdicts()
    assert any(v == "CLOSED" for v in verdicts.values()), verdicts


#: THE kernel entries a proposed sub-chain may be handed to. ``certified_premise`` / ``certified_chain``
#: are lane P4's; its ratchet
#: ``tests/test_ksag_f25_4p4.py::test_no_library_code_embeds_an_uncertified_sub_chain`` holds THE inventory
#: of direct ``strategy.prove`` calls, and this scan reads that inventory (one list) and checks the property
#: each call must have (its chain is returned or handed to one of these).
_CERTIFY = frozenset({"certify", "certify_recorded", "_kernel_prove", "kernel_prove", "certified_premise",
                      "certified_chain"})


def _own_nodes(fn):
    stack = list(fn.body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        yield n
        stack.extend(ast.iter_child_nodes(n))


def embedded_sub_proofs(trees=None):
    """``{(file, function)}`` of every library function that asks a strategy object for a chain
    (``<strategy>.prove(...)``) and neither returns that chain unchanged (the caller's kernel call
    certifies it) nor certifies it: it EMBEDS a chain the kernel never saw (steps, children, a
    theorem's proof)."""
    trees = rc.parsed() if trees is None else trees
    out = set()
    for rel, tree in trees.items():
        stack = [(tree, "")]
        while stack:
            node, pre = stack.pop()
            for st in ast.iter_child_nodes(node):
                if isinstance(st, ast.ClassDef):
                    stack.append((st, pre + st.name + "."))
                    continue
                if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                q = pre + st.name
                stack.append((st, q + "."))
                nodes = list(_own_nodes(st))
                parent = {c: n for n in nodes for c in ast.iter_child_nodes(n)}
                for s in nodes:
                    if not (isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute) and s.func.attr == "prove"):
                        continue
                    p = parent.get(s)
                    if isinstance(p, ast.Return):
                        continue
                    if isinstance(p, ast.Call) and rc.call_name(p) in _CERTIFY:
                        continue
                    if isinstance(p, ast.Assign) and isinstance(p.targets[0], ast.Name):
                        v = p.targets[0].id
                        uses = [parent.get(n) for n in nodes
                                if isinstance(n, ast.Name) and n.id == v and isinstance(n.ctx, ast.Load)]
                        if any(isinstance(u, ast.Call) and rc.call_name(u) in _CERTIFY for u in uses):
                            continue  # handed to the kernel (a later rebinding of the name is its output)
                        if uses and all(isinstance(u, ast.Return)
                                        or (isinstance(u, ast.Call) and rc.call_name(u) in ("isinstance", "type"))
                                        for u in uses):
                            continue
                    out.add((rel, q))
    return out


PENDING_EMBEDDED = {}  # emptied by lane P4's certified_chain (MERGE-F25-5)


def test_ks5_every_embedded_sub_chain_passes_the_kernel():
    """ONE static KS-5 rule (MERGE-F25-5): lane P4's ratchet holds THE inventory of direct
    ``strategy.prove`` calls; this scan reads the same inventory and adds the property each call must
    have (its chain returned to the caller's kernel, or handed to the kernel) -- no second list."""
    from test_ksag_f25_4p4 import _DIRECT_STRATEGY_PROVE

    sites = {("jacopy/" + rel, fn.name) for rel, tree in rc.parsed().items() for fn in ast.walk(tree)
             if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
             and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "prove"
                     for n in ast.walk(fn))}
    assert sites == _DIRECT_STRATEGY_PROVE, sites ^ _DIRECT_STRATEGY_PROVE
    _two_way(embedded_sub_proofs(), {}, PENDING_EMBEDDED, "embedded sub-proofs")


def test_ks5_wrong_fix_an_embedded_chain_is_seen():
    src = ("def ok(s, a, b):\n    return s.prove(a, b)\n"
           "def ok2(s, a, b):\n    c = s.prove(a, b)\n    return certify(c)\n"
           "def ok3(s, a, b):\n    c = s.prove(a, b)\n    c = certified_premise(G, c)\n    return Step(list(c))\n"
           "def bad(s, a, b):\n    c = s.prove(a, b)\n    return ProofStep(a, b, children=list(c))\n")
    assert embedded_sub_proofs({"m.py": ast.parse(src)}) == {("m.py", "bad")}


# ===================================================================== #
# KS-6: a wrong fallback branch of the type query                         #
# ===================================================================== #

#: the operator classes of the library (an operator acts; it is never a value)
OPERATOR_CLASSES = ("Interior", "TildeInterior", "MultivectorInterior", "LieDerivative", "ExteriorDerivative",
                    "CovariantOp", "Flat", "Sharp")
_VALUE_KINDS = frozenset({"form", "vector", "function", "multivector", "valued_form", "tensor", "zero"})


def operator_value_typings():
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.expr import Product, Sum
    from jacopy.core.wedge import Wedge
    from jacopy.packages.poisson.tilde import tilde_calculus

    W = rc.world()
    reg = W["reg"]
    C = rc.catalogue(W)
    ops = {n: C[n] for n in OPERATOR_CLASSES}
    cE, tl = algebroid_calculus(W["E"]), tilde_calculus(W["PS"])
    ops.update({"dE": cE.d, "LE": cE.lie(W["u"]), "dtilde": tl.d, "Ltilde": tl.lie(W["om"])})
    out = {}
    for n, x in ops.items():
        for ctx, e in (("bare", x), ("sum", Sum(x, x)), ("wedge", Wedge(x, x)), ("f*", Product(W["f"], x)),
                       ("+om", Sum(x, W["om"]))):
            k = kind_of(e, reg).kind
            if k in _VALUE_KINDS:
                out[(n, ctx)] = k
    return out


PENDING_OPERATOR_AS_VALUE = {}  # emptied by lane T5 (bare musical maps are operators; MERGE-F25-5)


def test_ks6_an_operator_is_never_typed_as_a_value():
    from jacopy.central.objects.kind import kind_of

    W = rc.world()
    for n in OPERATOR_CLASSES:
        assert n in rc.library_node_classes(), n
    # every catalogue node the type query calls an operator is in the list (two-way with the library)
    typed_ops = {n for n, x in rc.catalogue(W).items() if kind_of(x, W["reg"]).kind == "operator"}
    assert typed_ops <= set(OPERATOR_CLASSES), typed_ops - set(OPERATOR_CLASSES)
    _two_way(operator_value_typings(), {}, PENDING_OPERATOR_AS_VALUE, "operators typed as values")


def fallback_census(nodes=None):
    """``{branch: {class name}}``: the classes whose typing ends in one of the two fallback branches of
    ``kind._kind_of_impl`` -- the Derivation default ("an operator", or "a vector" with a wedge lift 1)
    and the "other atoms: their own degree" default (0 a function, k a k-form)."""
    from jacopy.central.objects import kind as K

    src, start = inspect.getsourcelines(K._kind_of_impl)

    def line(marker):
        hits = [start + i for i, s in enumerate(src) if marker in s]
        assert len(hits) == 1, marker
        return hits[0]

    a = line("# --- derivation atoms:")
    # the library operator atoms (lane T5: a bare musical map is an operator judged by its carrier) are a
    # TYPED branch between the two defaults, not a fallback: the Derivation default ends where it starts
    a_end = line("# --- library operator atoms")
    b = line("# --- other atoms: their own degree")
    end = start + len(src)
    code = K._kind_of_impl.__code__
    hits = {"derivation": set(), "own-degree": set()}

    def local(frame, event, arg):
        if event == "line":
            cls = type(frame.f_locals.get("expr")).__name__
            if a + 1 < frame.f_lineno < a_end:
                hits["derivation"].add(cls)
            elif b < frame.f_lineno < end:
                hits["own-degree"].add(cls)
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code is code else None

    W = rc.world()
    nodes = rc.catalogue(W) if nodes is None else nodes
    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        for x in nodes.values():
            K.kind_of(x, W["reg"])
    finally:
        sys.settrace(old)
    return hits


ALLOWED_FALLBACK = {
    ("derivation", "ExteriorDerivative"): "d of THE TM calculus: an operator (wedge degree +1 is its shift, not a value)",
    ("own-degree", "AnholonomyCoefficient"): "a frame coefficient: a function (degree 0)",
    ("own-degree", "ConnectionCoefficient"): "a frame coefficient Gamma^a_bc: a function (degree 0)",
    ("own-degree", "InverseMetricComponent"): "a frame component g^ab: a function (degree 0)",
    ("own-degree", "KroneckerDelta"): "delta^a_b: a function (degree 0)",
    ("own-degree", "TildeAnholonomyCoefficient"): "a frame coefficient: a function (degree 0)",
    ("own-degree", "ConnectionForm"): "omega^a_b: a 1-form (its own degree 1)",
    ("own-degree", "NonMetricityForm"): "Q_ab: a 1-form (its own degree 1)",
    ("own-degree", "FrameIndex"): "an index has no degree: unknown (never a value)",
    ("own-degree", "Wildcard"): "a pattern variable has no degree: unknown (never a value)",
    ("own-degree", "SeqWildcard"): "a pattern variable has no degree: unknown (never a value)",
}
PENDING_FALLBACK = {}  # emptied by lane T5 (MERGE-F25-5)


def test_ks6_the_fallback_branches_type_only_listed_classes():
    hits = fallback_census()
    found = {(b, c) for b, cs in hits.items() for c in cs}
    _two_way(found, ALLOWED_FALLBACK, PENDING_FALLBACK, "kind_of fallback branches")


def test_ks6_wrong_fix_a_class_reaching_a_fallback_branch_is_counted(monkeypatch):
    """MERGE-F25-5 section 10.6: put F25G3 K4X-G S-1 back (the bare musical maps lose their typed operator
    branch and fall to "other atoms: their own degree") -- the fallback census sees them."""
    from jacopy.central.objects import kind as K

    monkeypatch.setattr(K, "_typed_operator_classes", lambda: ())
    hits = fallback_census()
    assert {"Flat", "Sharp"} & hits["own-degree"], hits


def test_ks6_wrong_fix_an_operator_falling_to_the_own_degree_branch_is_seen(monkeypatch):
    from jacopy.central.objects import kind as K
    from jacopy.central.objects.interior import Interior

    real = K._kind_of_impl

    def interior_as_atom(expr, registry=None):
        if type(expr) is Interior:
            return K.Kind("form", K.Degree.const(1))
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", interior_as_atom)
    assert ("Interior", "bare") in operator_value_typings()


# ===================================================================== #
# KS-7: a declaration read beyond its scope; conflicts not diagnosed      #
# ===================================================================== #


def declaration_matrix():
    """``{(head, declaration, arity): closing permutations}``: which slot permutations
    ``h(V_0..) = ±h(V_p..)`` close under one declaration, on a bare symbol head, a (0,2) and a (0,3)
    tensor."""
    from jacopy import prove
    from jacopy.central.objects import tensors, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Neg, Symbol
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.properties import Antisymmetric, GradedAntisymmetric, SlotSymmetries, Symmetric
    from jacopy.core.registry import PropertyRegistry

    V = vector_fields("X Y Z")
    decls = {"Sym": Symmetric, "Anti": Antisymmetric, "GAnti": GradedAntisymmetric,
             "Slot2sym": lambda: SlotSymmetries(2, (((1, 0), 1),)),
             "Slot3cyc": lambda: SlotSymmetries(3, (((1, 2, 0), 1),))}
    heads = {"symbol": (lambda: Symbol("g"), (2, 3)),
             "tensor02": (lambda: tensors("S", upper=0, lower=2)[0], (2,)),
             "tensor03": (lambda: tensors("T", upper=0, lower=3)[0], (3,))}
    out = {}
    for hn, (mk, arities) in heads.items():
        for dn, dk in decls.items():
            for n in arities:
                reg = PropertyRegistry()
                g = mk()
                reg.declare(g, dk())
                eng = tangent_engine(registry=reg)
                base = MultiEval(g, *V[:n])
                closes = set()
                for p in itertools.permutations(range(n)):
                    if p == tuple(range(n)):
                        continue
                    o = MultiEval(g, *[V[i] for i in p])
                    for sgn, rhs in (("+", o), ("-", Neg(o))):
                        if prove(base, rhs, engine=eng, registry=reg).status == "CLOSED":
                            closes.add(sgn + "".join(map(str, p)))
                out[(hn, dn, n)] = frozenset(closes)
    return out


#: what each declaration ENTITLES (the group it generates, at the arity it is stated for)
ENTITLED = {
    ("tensor02", "Sym", 2): {"+10"},
    ("tensor02", "Slot2sym", 2): {"+10"},
    ("tensor02", "Anti", 2): {"-10"},
    ("tensor02", "GAnti", 2): {"-10"},
    ("tensor03", "Slot3cyc", 3): {"+120", "+201"},
}
#: (head, declaration, arity) -> reason the matrix may close less than entitled (completeness, not soundness)
ALLOWED_INCOMPLETE = {
}
PENDING_OVERREAD = {}  # emptied by lane D's binary-declaration predicate (MERGE-F25-5)


def test_ks7_a_declaration_applies_at_its_own_arity_only():
    m = declaration_matrix()
    over = {k for k, c in m.items() if not c <= ENTITLED.get(k, set())}
    _two_way(over, {}, PENDING_OVERREAD, "declarations read beyond their scope")
    under = {k for k, c in m.items() if ENTITLED.get(k, set()) - c}
    _two_way(under, ALLOWED_INCOMPLETE, {}, "declarations not applied")


def conflicting_declarations():
    """``{(head, pair): outcome}`` -- two declarations that contradict each other on one head:
    ``diagnosed`` (the registry refuses, every goal of the pair is INVALID, or every goal stays open on the
    engine's NAMED contradiction -- lane D's ``MultiEvalSlotError`` "the declarations contradict each other")
    or ``closes:<goals>``."""
    from jacopy import prove
    from jacopy.central.objects import forms, metric, tensors, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Integer, Neg, Symbol
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.properties import Antisymmetric, Graded, GradedAntisymmetric, SlotSymmetries, Symmetric
    from jacopy.core.registry import PropertyRegistry

    X, Y = vector_fields("X Y")
    s02 = lambda: tensors("S", upper=0, lower=2)[0]  # noqa: E731
    w2 = lambda: forms("w", degree=2)[0]  # noqa: E731
    gm = lambda: metric("g")  # noqa: E731
    slot_sym, slot_alt = SlotSymmetries(2, (((1, 0), 1),)), SlotSymmetries(2, (((1, 0), -1),))
    cases = {
        ("tensor02", "Sym+Anti"): (s02, (Symmetric(), Antisymmetric())),
        # vector arguments have degree 0: B(a, b) = -(-1)^0 B(b, a) is a plain antisymmetry (MERGE-F25-5 §10 (b))
        ("tensor02", "Sym+GAnti"): (s02, (Symmetric(), GradedAntisymmetric())),
        ("tensor02", "Sym+Slot(alt)"): (s02, (Symmetric(), slot_alt)),
        ("tensor02", "Anti+Slot(sym)"): (s02, (Antisymmetric(), slot_sym)),
        ("2-form", "Sym"): (w2, (Symmetric(),)),
        ("2-form", "Slot(sym)"): (w2, (slot_sym,)),
        ("2-form", "GAnti+Sym"): (w2, (GradedAntisymmetric(), Symmetric())),
        ("symbol", "Graded1+Graded2"): (lambda: Symbol("h"), (Graded(1), Graded(2))),
        # the library metric is symmetric by its class (lane T): an antisymmetry declaration on it is a
        # contradiction of the one matrix (MERGE-F25-6 of lanes T and D)
        ("metric", "Anti"): (gm, (Antisymmetric(),)),
        ("metric", "Slot(alt)"): (gm, (slot_alt,)),
        ("metric", "GAnti"): (gm, (GradedAntisymmetric(),)),
        # the twins that are right: declarations that agree are no contradiction
        ("metric", "Sym"): (gm, (Symmetric(),)),
        ("tensor02", "Sym+Slot(sym)"): (s02, (Symmetric(), slot_sym)),
        ("2-form", "Slot(alt)"): (w2, (slot_alt,)),
        ("2-form", "GAnti"): (w2, (GradedAntisymmetric(),)),
    }
    out = {}
    for key, (mk, decl) in cases.items():
        reg = PropertyRegistry()
        g = mk()
        try:
            for d in decl:
                reg.declare(g, d)
        except ValueError:
            out[key] = "diagnosed"
            continue
        eng = tangent_engine(registry=reg)
        a, b = MultiEval(g, X, Y), MultiEval(g, Y, X)
        goals = {"sym": (a, b), "anti": (a, Neg(b)), "zero": (a, Integer(0))}
        results = {n: prove(l, r, engine=eng, registry=reg) for n, (l, r) in goals.items()}
        closed = sorted(n for n, res in results.items() if res.status == "CLOSED")
        named = all(res.status in ("INVALID", "RESIDUAL") and "the declarations contradict each other" in (res.reason or "")
                    for res in results.values())
        out[key] = ("closes:" + ",".join(closed)) if closed else ("diagnosed" if named else "silent")
    out.update(mixed_slot_conflicts())
    return out


def mixed_slot_conflicts():
    """The KS-7 matrix rows of a MIXED (1, 1) tensor (lane T's ``_mixed_slot_conflict``, merged into the one
    conflict family at MERGE-F25-6): a slot symmetry that trades the covector slot for the vector slot
    contradicts the head's type. ``diagnosed`` when the slot reading raises the family's
    ``ConflictingSlotDeclarationError`` and no goal of the pair ``M(a, X)`` / ``M(X, a)`` closes."""
    from jacopy import prove
    from jacopy.central.objects import forms, tensors, vector_fields
    from jacopy.core.expr import Integer, Neg
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.properties import Antisymmetric, GradedAntisymmetric, SlotSymmetries, Symmetric
    from jacopy.core.registry import PropertyRegistry
    from jacopy.errors import ConflictingSlotDeclarationError

    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    cases = {
        ("tensor11", "Sym"): Symmetric(), ("tensor11", "Anti"): Antisymmetric(),
        ("tensor11", "GAnti"): GradedAntisymmetric(), ("tensor11", "Slot(cross)"): SlotSymmetries(2, (((1, 0), 1),)),
    }
    out = {}
    for key, decl in cases.items():
        reg = PropertyRegistry()
        (M,) = tensors("M", upper=1, lower=1)
        reg.declare(M, decl)
        node, swapped = M(a, X), MultiEval(M, X, a, slot_kind="mixed")
        goals = {"sym": (node, swapped), "anti": (node, Neg(swapped)), "zero": (node, Integer(0))}
        closed = sorted(n for n, (l, r) in goals.items() if prove(l, r, registry=reg).status == "CLOSED")
        try:
            node.slot_symmetry(reg)
            named = False
        except ConflictingSlotDeclarationError:
            named = True
        out[key] = ("closes:" + ",".join(closed)) if closed else ("diagnosed" if named else "silent")
    return out


ALLOWED_CONFLICT = {}
PENDING_CONFLICT = {}  # emptied by lane D's one conflict matrix (F25-5: GradedAntisymmetric by degree parity, R-19)
#: agreeing declarations: never diagnosed, they close what they entitle
CONSISTENT = {
    ("metric", "Sym"): "closes:sym",
    ("tensor02", "Sym+Slot(sym)"): "closes:sym",
    ("2-form", "Slot(alt)"): "closes:anti",
    ("2-form", "GAnti"): "closes:anti",
}


def test_ks7_conflicting_declarations_are_diagnosed():
    out = conflicting_declarations()
    assert out[("symbol", "Graded1+Graded2")] == "diagnosed"  # the twin that is right
    for k, expected in CONSISTENT.items():
        assert out.pop(k) == expected, k
    found = {k for k, o in out.items() if o != "diagnosed"}
    _two_way(found, ALLOWED_CONFLICT, PENDING_CONFLICT, "conflicting declarations")
    assert out[("2-form", "Sym")] == "diagnosed"  # never the declared (false) symmetry: a named contradiction


def test_ks7_wrong_fix_a_binary_antisymmetry_read_on_three_slots_is_seen(monkeypatch):
    import importlib

    multi_eval = importlib.import_module("jacopy.core.multi_eval")
    real = multi_eval.MultiEval.slot_symmetry

    def nary(self, registry=None):
        from jacopy.core.properties import Antisymmetric
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        if registry is not None and registry.has(self.head, Antisymmetric) and len(self.args) == 3:
            return SymmetryView(SlotSymmetry("alternating", 3), tuple(self.args),
                                lambda items: multi_eval.MultiEval(self.head, *items))
        return real(self, registry)

    monkeypatch.setattr(multi_eval.MultiEval, "slot_symmetry", nary)
    m = declaration_matrix()
    assert m[("tensor03", "Anti", 3)], "the over-read must show in the matrix"


# ===================================================================== #
# KS-8: a user datum the proof reads but does not record                  #
# ===================================================================== #

_UNRECORDED = frozenset({"peek", "untracked", "lookup_all", "_raw", "_cascade", "declared_value"})


def unrecorded_reads(trees=None):
    """``{(file, function, api)}``: every library call of a registry / protocol read that records
    nothing (``peek``, ``untracked``, ``lookup_all``, ``_raw``, ``_cascade``, ``lookup`` without
    ``record=``, ``trust.declared_value``) outside the registry itself, the oracle (an independent
    restatement) and display."""
    trees = rc.parsed() if trees is None else trees
    out = set()
    for rel, tree in trees.items():
        if rel.startswith(("oracle/", "display/")) or rel == "core/registry.py":
            continue
        stack = [(tree, "")]
        while stack:
            node, pre = stack.pop()
            for st in ast.iter_child_nodes(node):
                if isinstance(st, ast.ClassDef):
                    stack.append((st, pre + st.name + "."))
                elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    q = pre + st.name
                    for n in _own_nodes(st):
                        if isinstance(n, ast.Call):
                            nm = rc.call_name(n)
                            if nm in _UNRECORDED:
                                out.add((rel, q, nm))
                            elif nm == "lookup" and not any(k.arg == "record" for k in n.keywords):
                                out.add((rel, q, "lookup"))
                    stack.append((st, q + "."))
    return out


ALLOWED_UNRECORDED = {
    ("algebra/derivation.py", "_degree_law", "declared_value"):  # degree_of's walk (lane D moved it here)
        "an existence test only; the value is then read with declared_attr (recorded as the caller's statement)",
    ("core/trust.py", "declared_attr", "declared_value"): "THE recorded reading: declared_attr records the fact itself",
    ("core/trust.py", "UserDeclaration.holds", "declared_value"):
        "re-checks a RECORDED fact against the citing context (the record exists already)",
    ("proof/result.py", "library_reading", "untracked"):
        "THE library numeral reading of a non-natural power's base (the motor of inverse_base_zero, inside THE "
        "power judgment on every entry): a zero or a negative number it finds refuses the goal (INVALID); no "
        "number found leaves the base's condition recorded as a caller assumption -- nothing rests on its "
        "normalization reads (K-SAG F25-5 P, granted by the lead; F25-6 pilot P1 generalized it)",
    ("proof/result.py", "engine_zero", "untracked"):
        "the proving engine asked whether a base is zero (K-SAG F26-MEK item 5, K5-m): a zero it proves refuses "
        "the goal (INVALID, the reason lists what the inner proof rests on); no zero leaves the base's condition "
        "recorded as before -- nothing that closes rests on its reads",
    ("algorithms/canonicalize.py", "is_value", "untracked"):
        "can only BLOCK x - x -> 0 (an undeclared symbol cancels too): no verdict rests on the read",
    ("central/calculus/scalars.py", "order_profile", "untracked"):
        "THE order judgment's scan is untracked (K-SAG F25-6 lane O); on acceptance the raw facts of every node "
        "of each factor are recorded with lookup(record=True) (record_order_scan, F26-KO K-3: a later "
        "declaration leaves the certificate unmet; locked by test_ksag_f26o_d1), a FOUND declaration on every "
        "verdict (_record_order_reads)",
    ("central/calculus/scalars.py", "order_profile", "lookup"):
        "the raw reads of that untracked scan; on acceptance every node's raw facts are recorded with "
        "lookup(record=True) per factor (record_order_scan), a found one on every verdict",
    ("central/objects/kind.py", "declared_graded", "_raw"):
        "THE degree judge's raw read (K-SAG F26-T T0.0), asked with read='raw' only: inside order_profile's "
        "untracked scan (a numeral declared of a non-zero degree: its raw facts are recorded on every verdict, "
        "_record_order_reads) and by the registry's own Scalar-contract checks (a declaration-time validation, "
        "no verdict)",
    ("central/calculus/scalars.py", "order_conflicts", "untracked"): "a report on an open verdict, never a licence",
    ("central/objects/kind.py", "operator_relation", "peek"):
        "a POSITIVE-answer pre-filter of THE order relation of two operators; the relation that is there is "
        "re-read with get (recorded: 'caller axiom' in requires), so an absent one adds no hypothesis to every step",
    ("central/calculus/scalars.py", "declared_real_constant", "untracked"):
        "record=False only for the model oracle; the proof path records (default record=True)",
    ("central/calculus/scalars.py", "declared_real_constant", "peek"):
        "a NEGATIVE pre-filter; a positive answer is re-queried with get (recorded)",
    ("central/objects/kind.py", "declared_graded", "peek"):
        "Z-7 / F26-T T0.0 (the degree judge's _graded_conflict): a NEGATIVE pre-filter only; a Graded declaration "
        "that is there is re-read with get (recorded), so a node with no declaration adds no hypothesis to every "
        "step",
    ("central/calculus/scalars.py", "is_real_constant", "untracked"):
        "record=False only for the model oracle; the proof path records (default record=True)",
    ("proof/registry_facts.py", "answer", "lookup"):
        "re-reads an already RECORDED raw fact to compare it with the citing registry (the fact is the record)",
}


def test_ks8_every_unrecorded_read_is_listed():
    _two_way(unrecorded_reads(), ALLOWED_UNRECORDED, {}, "unrecorded reads")


def test_ks8_wrong_fix_a_peeked_licence_is_seen():
    src = "def rule(reg, x):\n    if reg.peek(x, Closed):\n        return 0\n"
    assert unrecorded_reads({"proof/m.py": ast.parse(src)}) == {("proof/m.py", "rule", "peek")}


def declaration_census():
    """``[(label, with_declaration, status, recorded)]``: a goal that closes BECAUSE of one user
    declaration, with and without it; ``recorded``: the declaration is in ``requires``."""
    from jacopy import prove
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import functions, tensors, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Product, Sum, Symbol
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.properties import Graded, Scalar, SlotSymmetries, Symmetric
    from jacopy.core.registry import PropertyRegistry

    X, Y, Z = vector_fields("X Y Z")

    def scalar(reg, f):
        c = Symbol("c")
        return c, Scalar(), (Act(X, Product(c, f)), Product(c, Act(X, f)))

    def symmetric(reg, f):
        (S,) = tensors("S", upper=0, lower=2)
        return S, Symmetric(), (MultiEval(S, X, Y), MultiEval(S, Y, X))

    def slots(reg, f):
        (T,) = tensors("T", upper=0, lower=3)
        return T, SlotSymmetries(3, (((1, 2, 0), 1),)), (MultiEval(T, X, Y, Z), MultiEval(T, Y, Z, X))

    def graded(reg, f):
        h = Symbol("h")
        return h, Graded(0), (Act(X, Product(h, f)), Sum(Product(Act(X, h), f), Product(h, Act(X, f))))

    out = []
    for label, mk in (("Scalar", scalar), ("Symmetric", symmetric), ("SlotSymmetries", slots), ("Graded", graded)):
        for with_decl in (True, False):
            reg = PropertyRegistry()
            (f,) = functions("f", registry=reg)
            obj, decl, (lhs, rhs) = mk(reg, f)
            if with_decl:
                reg.declare(obj, decl)
            res = prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)
            rec = any(type(decl).__name__ in str(a) and str(obj) in str(a) for a in res.requires)
            out.append((label, with_decl, res.status, rec))
    return out


def test_ks8_a_closure_resting_on_a_declaration_records_it():
    rows = declaration_census()
    for label, with_decl, status, rec in rows:
        if with_decl:
            assert status == "CLOSED" and rec, (label, status, rec)
        else:
            assert status != "CLOSED", label


def test_ks8_wrong_fix_an_untracked_registry_is_seen(monkeypatch):
    from jacopy.core.registry import PropertyRegistry

    real = PropertyRegistry.get

    def silent(self, expr, prop_cls):
        with self.untracked():
            return real(self, expr, prop_cls)

    monkeypatch.setattr(PropertyRegistry, "get", silent)
    rows = declaration_census()
    assert any(w and not rec for _, w, _, rec in rows), rows
