"""K-SAG F26-MEK item 6: every tree pass descends through ONE edge definition.

A verdict may not depend on the names a caller gives its symbols. Item 3 made the alternating canonical
order (:func:`jacopy.algorithms.normalize_alternating.normalize_alternating`) walk every edge of a node,
the ``rewritable_slots`` (the operand of ``ι_X``, ``L_X``, ``ρ``, a sharp, a bracket of vector fields, ...)
as the children. The canonical form of :func:`jacopy.algorithms.simplify.simplify` (``canonicalize``)
still stopped at a slot: in a slot the order produced ``−(−ω(U, V))``, nothing folded it, and
``ι_(ω(q,p)·X)(β) = ι_((−ω(p,q))·X)(β)`` closed with the vector fields named ``U V`` and not with
``V U``. The same gap sat in every other tree pass (flatten, distribute, like-term collection, zero
absorption, the graded sort, vanishing commutators, factoring, pairing collection, the product rule,
the rule rewriter, the bracket unfolding).

Every such pass now reads its edges from :func:`jacopy.algorithms.base.pass_edges`
(:func:`jacopy.core.fields.edges`: children, then slots; no reference field, nothing below an opaque
identity) and rebuilds with :func:`jacopy.core.fields.rebuild`. The contract below:

* for every pass and every edge of every library node class (one instance per class, the display
  recipes), under three name sets: what the pass makes of an operand standing alone (as a child), it
  makes of it in that edge — a slot included;
* a scalar simplification in a slot keeps the slot's type (a vector field stays a vector field);
* the family of statements that split on the names (a sign produced in a slot) has one verdict per
  statement under every name set, and no false twin closes;
* no function of the library recurses through ``.children`` alone to rewrite a tree (a third pass
  with its own descent cannot appear unnoticed).
"""
from __future__ import annotations

import ast
import functools
import importlib
import pathlib

import pytest

from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.fields import children_of, edges, iter_edge_nodes, rebuild, slots_of
from jacopy.core.multi_eval import MultiEval

#: three name sets: the witnesses' names, the same names in reversed order, a common prefix
NAMESETS = {
    "original": ("p1 p2 p3", "U V", "W1 W2", "D E", "φ", "α"),
    "reversed": ("p3 p2 p1", "V U", "W2 W1", "E D", "φ", "α"),
    "prefixed": ("kedi_p1 kedi_p2 kedi_p3", "kedi_U kedi_V", "kedi_W1 kedi_W2", "kedi_D kedi_E", "kedi_φ",
                 "kedi_α"),
}


@functools.lru_cache(maxsize=1)
def _recipes():
    from test_display_coverage import _recipes as recipes

    return recipes()


def _simplify_module():
    return importlib.import_module("jacopy.algorithms.simplify")


@functools.lru_cache(maxsize=None)
def _world(nameset):
    """The registry and the witness symbols of one name set."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Derivation
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.core.properties import Vanishes
    from jacopy.core.registry import PropertyRegistry

    pn, uv, wn, de, phin, aln = NAMESETS[nameset]
    reg = PropertyRegistry()
    p1, p2, p3 = functions(pn, registry=reg)
    U, V = vector_fields(uv)
    W1, W2 = vector_fields(wn)
    dn, en = de.split()
    D, E = Derivation(dn, 1), Derivation(en, 1)
    reg.declare(Commutator(D, E), Vanishes())
    (phi,) = forms(phin, degree=2)
    (al,) = forms(aln, degree=1)
    return dict(reg=reg, p1=p1, p2=p2, p3=p3, U=U, V=V, W1=W1, W2=W2, D=D, E=E, phi=phi, al=al)


def _not_canonical(run, a, b):
    """The one of two spellings of one element that the pass rewrites."""
    return a if run(a) != a else b


def _passes(nameset):
    """pass name -> (run, scalar witness the pass rewrites wherever it reaches it)."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Act
    from jacopy.algorithms.canonicalize import canonicalize
    from jacopy.algorithms.collect_terms import collect_terms
    from jacopy.algorithms.distribute import distribute
    from jacopy.algorithms.factor_terms import collect_pairings, factor_common
    from jacopy.algorithms.flatten import flatten
    from jacopy.algorithms.normalize_alternating import normalize_alternating
    from jacopy.algorithms.product_rule import product_rule
    from jacopy.brackets.base import BracketApply
    from jacopy.core.pairing import Pairing
    from jacopy.proof import verifier

    S = _simplify_module()
    rw = importlib.import_module("jacopy.algorithms.rewrite")
    w = _world(nameset)
    reg, p1, p2, p3 = w["reg"], w["p1"], w["p2"], w["p3"]
    sn = _recipes()["BracketApply"]._bracket

    def na(e):
        return normalize_alternating(e, reg)

    def srt(e):
        return S._sort_all_products(e, reg)

    return {
        "canonicalize": (canonicalize, Neg(Neg(p1))),
        "flatten": (flatten, Product(p1, Product(p2, p3))),
        "distribute": (distribute, Sum(p1, p2)),
        "collect_terms": (collect_terms, Sum(p1, p1)),
        "normalize_alternating": (na, _not_canonical(na, MultiEval(w["phi"], w["V"], w["U"]),
                                                     MultiEval(w["phi"], w["U"], w["V"]))),
        "absorb_zero_products": (lambda e: S.absorb_zero_products(e, reg), Product(Integer(0), p1)),
        "vanishing_commutators": (lambda e: S.vanishing_commutators(e, reg), Commutator(w["D"], w["E"])),
        "sort_all_products": (srt, _not_canonical(srt, Product(p2, p1), Product(p1, p2))),
        "factor_common": (factor_common, Sum(Product(p1, p2), Product(p1, p3))),
        "collect_pairings": (lambda e: collect_pairings(e, reg),
                             Sum(Pairing(w["al"], w["W1"]), Pairing(w["al"], w["W2"]))),
        "product_rule": (lambda e: product_rule(e, reg), Act(w["W1"], Product(p1, p2))),
        "rewrite.apply_bottomup": (lambda e: rw.apply_bottomup([rw.Rule(p3, p2)], e, reg), p3),
        "rewrite.apply_topdown": (lambda e: rw.apply_topdown([rw.Rule(p3, p2)], e, reg), p3),
        "verifier._expand_all_brackets": (lambda e: verifier._expand_all_brackets(e, reg, []),
                                          BracketApply(sn, p1, p2)),
        "simplify": (lambda e: S.simplify(e, reg), Neg(Neg(p1))),
    }


PASS_NAMES = ("canonicalize", "flatten", "distribute", "collect_terms", "normalize_alternating",
              "absorb_zero_products", "vanishing_commutators", "sort_all_products", "factor_common",
              "collect_pairings", "product_rule", "rewrite.apply_bottomup", "rewrite.apply_topdown",
              "verifier._expand_all_brackets", "simplify")


def _present(tree, w):
    return any(x == w for x in iter_edge_nodes(tree))


def _with_edge(node, i, value):
    es = edges(node)
    return rebuild(node, es[:i] + (value,) + es[i + 1:])


def test_every_pass_rewrites_its_witness_as_a_child():
    for nameset in NAMESETS:
        for name, (run, w) in _passes(nameset).items():
            W2 = _world(nameset)["W2"]
            assert not _present(run(Product(w, W2)), w), (nameset, name)


@pytest.mark.parametrize("nameset", sorted(NAMESETS))
@pytest.mark.parametrize("pass_name", PASS_NAMES)
def test_what_a_pass_does_in_a_child_it_does_in_every_edge(pass_name, nameset):
    """Every edge of every library node class (children and slots): the edge ``e`` scaled by the pass's
    witness ``w`` is rewritten exactly as ``w·e`` standing alone is — the node holding the pass's own
    result for ``w·e`` has the same normal form — and no ``w`` is left.

    Two documented exceptions, positions not descents: the operator of an application is not where a
    vanishing commutator is rewritten (an applied commutator is the product rule's), and a node the
    typing reads as ILL-TYPED keeps its operands in the zero absorption (absorbing would make it look
    typed)."""
    from jacopy.algebra.derivation import Act
    from jacopy.algorithms.flatten import flatten
    from jacopy.central.objects.kind import is_ill_typed

    run, w = _passes(nameset)[pass_name]
    reg = _world(nameset)["reg"]
    failures = []
    for cname, node in sorted(_recipes().items()):
        es = edges(node)
        nk = len(children_of(node))
        for i, e in enumerate(es):
            where = f"{cname} {'child' if i < nk else 'slot'}{i}"
            n_w = _with_edge(node, i, Product(w, e))
            assert _present(n_w, w), where  # the rebuild kept the edge
            out = run(n_w)
            if pass_name == "vanishing_commutators" and isinstance(node, Act) and i == 0:
                if not _present(out, w):
                    failures.append(f"{where}: rewritten in the operator of an application")
                continue
            if pass_name == "absorb_zero_products" and is_ill_typed(n_w, reg):
                if out != n_w:
                    failures.append(f"{where}: an ill-typed node lost an operand")
                continue
            if _present(out, w):
                failures.append(f"{where}: not reached: {out}")
                continue
            alone = run(Product(w, e))
            expected = run(_with_edge(node, i, alone))
            # up to the associativity a smart constructor applies when a rewrite rebuilds the parent
            # (``rewrite``'s ``Sum.make`` / ``Product.make``): flatten both
            if flatten(out) != flatten(expected):
                failures.append(f"{where}: {out} != {expected}")
    assert not failures, "\n".join(failures)


# ---------------------------------------------------------------------------------------------- #
# a scalar simplification in a slot keeps the slot's type                                         #
# ---------------------------------------------------------------------------------------------- #

SLOT_KINDS = ("ι_(s·X)", "L_(s·X)", "X_(s·f) Hamiltonian", "{s·f, g} Poisson value", "[s·X, Y]_VF",
              "g(s·X, Y) metric value", "π♯(s·β)")
SCALARS = ("−(−p1)", "p1 + p1", "p1 − p1", "p1 + p2", "p1·(p2·p3)")


@functools.lru_cache(maxsize=1)
def _typed_world():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.metric_affine.metric import MetricValue
    from jacopy.packages.poisson.core import HamiltonianVF, PoissonBracketValue, SharpVF, poisson_structure

    reg = PropertyRegistry()
    p1, p2, p3, f, g = functions("p1 p2 p3 f g", registry=reg)
    X, Y = vector_fields("X Y")
    (b,) = forms("β", degree=1)
    P = poisson_structure("π")
    kinds = {
        "ι_(s·X)": lambda s: Interior(Product(s, X)),
        "L_(s·X)": lambda s: CARTAN_TM.lie(Product(s, X)),
        "X_(s·f) Hamiltonian": lambda s: HamiltonianVF(P.pi, Product(s, f)),
        "{s·f, g} Poisson value": lambda s: PoissonBracketValue(P.pi, Product(s, f), g),
        "[s·X, Y]_VF": lambda s: LieBracketVF(Product(s, X), Y),
        "g(s·X, Y) metric value": lambda s: MetricValue("g", Product(s, X), Y),
        "π♯(s·β)": lambda s: SharpVF(P.pi, Product(s, b)),
    }
    scalars = {
        "−(−p1)": Neg(Neg(p1)),
        "p1 + p1": Sum(p1, p1),
        "p1 − p1": Sum(p1, Neg(p1)),
        "p1 + p2": Sum(p1, p2),
        "p1·(p2·p3)": Product(p1, Product(p2, p3)),
    }
    return reg, kinds, scalars


@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("slot_kind", SLOT_KINDS)
def test_a_scalar_simplification_in_a_slot_keeps_the_slot_type(slot_kind, scalar):
    """``simplify`` now rewrites a slot's operand: the node keeps its class and its type, every slot keeps
    its type (a vector-field slot holds a vector field, a function slot a function; the zero where the
    scalar cancels), and nothing becomes ill-typed. A slot whose operand cancels holds the zero, and a
    node linear in it is the zero."""
    from jacopy.central.objects.kind import is_ill_typed, kind_of

    reg, kinds, scalars = _typed_world()
    simplify = _simplify_module().simplify
    node = kinds[slot_kind](scalars[scalar])
    out = simplify(node, reg)
    assert not is_ill_typed(out, reg), out
    if out == Integer(0):
        assert scalar == "p1 − p1", out
        return
    assert type(out) is type(node), out
    assert kind_of(out, reg).kind == kind_of(node, reg).kind, out
    for old, new in zip(slots_of(node), slots_of(out)):
        assert new == simplify(old, reg), (old, new)  # the slot holds the operand's own normal form
        assert kind_of(new, reg).kind in (kind_of(old, reg).kind, "zero"), (old, new)


# ---------------------------------------------------------------------------------------------- #
# the verdict does not depend on the names                                                        #
# ---------------------------------------------------------------------------------------------- #

#: the name sets of the sign family: the second reverses the order of every pair, the third prefixes
SIGN_NAMES = {
    "original": dict(U="U", V="V", Z="Z", a="a", b="b"),
    "reversed": dict(U="V", V="U", Z="A", a="b", b="a"),
    "prefixed": dict(U="kedi_U", V="kedi_V", Z="kedi_Z", a="kedi_a", b="kedi_b"),
}
#: (label, true?) — a sign produced in the slot: the three true statements and their false twins
SIGN_STATEMENTS = (("ω(V,U) = −ω(U,V)", True), ("ω(V,U) = ω(U,V)", False),
                   ("H(V,U,Z) = −H(U,V,Z)", True), ("H(V,U,Z) = H(U,V,Z)", False),
                   ("π(b,a) = −π(a,b)", True), ("π(b,a) = π(a,b)", False))


def _sign_case(names, slot_kind, label):
    from jacopy.algebra.derivation import Act
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.metric_affine.metric import MetricValue
    from jacopy.packages.poisson.core import HamiltonianVF, PoissonBracketValue, SharpVF, poisson_structure

    ns = SIGN_NAMES[names]
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    U, V, Z, X, Y = vector_fields(f"{ns['U']} {ns['V']} {ns['Z']} X Y")
    a, b, b1 = forms(f"{ns['a']} {ns['b']} β", degree=1)
    (om,) = forms("ω", degree=2)
    (H,) = forms("H", degree=3)
    P = poisson_structure("π")
    pi_ = lambda x, y: MultiEval(P.pi, x, y, alternating=True, slot_kind="covector")  # noqa: E731
    sides = {
        "ω(V,U) = −ω(U,V)": (MultiEval(om, V, U), Neg(MultiEval(om, U, V))),
        "ω(V,U) = ω(U,V)": (MultiEval(om, V, U), MultiEval(om, U, V)),
        "H(V,U,Z) = −H(U,V,Z)": (MultiEval(H, V, U, Z), Neg(MultiEval(H, U, V, Z))),
        "H(V,U,Z) = H(U,V,Z)": (MultiEval(H, V, U, Z), MultiEval(H, U, V, Z)),
        "π(b,a) = −π(a,b)": (pi_(b, a), Neg(pi_(a, b))),
        "π(b,a) = π(a,b)": (pi_(b, a), pi_(a, b)),
    }
    place = {
        "ι_(s·X)": lambda s: Act(Interior(Product(s, X)), b1),
        "L_(s·X)": lambda s: Act(CARTAN_TM.lie(Product(s, X)), g),
        "X_(s·f) Hamiltonian": lambda s: Act(HamiltonianVF(P.pi, Product(s, f)), g),
        "{s·f, g} Poisson value": lambda s: PoissonBracketValue(P.pi, Product(s, f), g),
        "[s·X, Y]_VF": lambda s: Act(LieBracketVF(Product(s, X), Y), f),
        "g(s·X, Y) metric value": lambda s: MetricValue("g", Product(s, X), Y),
        "π♯(s·β)": lambda s: Act(SharpVF(P.pi, Product(s, b1)), f),
    }[slot_kind]
    lhs, rhs = sides[label]
    return reg, place(lhs), place(rhs)


@pytest.mark.parametrize("label,truth", SIGN_STATEMENTS)
@pytest.mark.parametrize("slot_kind", SLOT_KINDS)
def test_a_sign_made_in_a_slot_gives_one_verdict_under_every_name_set(slot_kind, label, truth):
    """KABUL-3 K1: the alternating order turns ``−ω(V,U)`` into ``−(−ω(U,V))`` in a slot when the names put
    ``V`` first; the canonical form folds it there now, so the true statement closes under every name set
    and its false twin under none."""
    from jacopy import prove

    statuses = {}
    for names in SIGN_NAMES:
        reg, lhs, rhs = _sign_case(names, slot_kind, label)
        statuses[names] = str(prove(lhs, rhs, registry=reg).status).split(".")[-1]
    if truth:
        assert set(statuses.values()) == {"CLOSED"}, statuses
    else:
        assert "CLOSED" not in statuses.values(), statuses


@pytest.mark.parametrize("names", [("U V", "minimal"), ("V U", "minimal, reversed"), ("kedi_U kedi_V", "prefixed")],
                         ids=lambda n: n[1])
def test_the_minimal_split_closes_under_every_name_set(names):
    """KABUL-3 m8_min: ``ι_(ω(q,p)·X)(β) = ι_((−ω(p,q))·X)(β)`` (a 2-form) — CLOSED with the vector fields
    named ``U V`` and RESIDUAL with ``V U`` before this item."""
    from jacopy import prove
    from jacopy.algebra.derivation import Act
    from jacopy.algorithms.simplify import simplify
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.core.registry import PropertyRegistry

    reg = PropertyRegistry()
    functions("f", registry=reg)
    p, q = vector_fields(names[0])
    (X,) = vector_fields("X")
    (b,) = forms("β", degree=1)
    (w,) = forms("ω", degree=2)
    lhs = Act(Interior(Product(MultiEval(w, q, p), X)), b)
    rhs = Act(Interior(Product(Neg(MultiEval(w, p, q)), X)), b)
    assert simplify(lhs, reg) == simplify(rhs, reg)
    assert not any(isinstance(x, Neg) and isinstance(x.arg, Neg) for x in iter_edge_nodes(simplify(rhs, reg)))
    assert str(prove(lhs, rhs, registry=reg).status).endswith("CLOSED")


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a"), ("kedi_a", "kedi_b")])
def test_a_wedge_sign_in_a_nambu_sharp_slot_gives_one_verdict(names):
    """KABUL-3 m3_kama: ``Π₃♯(b∧a) = Π₃♯(−a∧b)`` closes under every naming; ``Π₃♯(b∧a) = Π₃♯(a∧b)`` under none."""
    from jacopy import prove
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import forms, functions
    from jacopy.core.registry import PropertyRegistry
    from jacopy.core.wedge import Wedge
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    a, b = forms(f"{names[0]} {names[1]}", degree=1)
    N2 = nambu_structure("Π₃", p=2)
    true = prove(Act(N2.sharp_vf(Wedge(b, a)), f), Act(N2.sharp_vf(Neg(Wedge(a, b))), f), registry=reg)
    false = prove(Act(N2.sharp_vf(Wedge(b, a)), f), Act(N2.sharp_vf(Wedge(a, b)), f), registry=reg)
    assert str(true.status).endswith("CLOSED")
    assert not str(false.status).endswith("CLOSED")


# ---------------------------------------------------------------------------------------------- #
# no pass with a descent of its own                                                               #
# ---------------------------------------------------------------------------------------------- #

#: functions that recurse through ``.children`` and build nodes, and are NOT tree passes: each reads or
#: rewrites one operand's own algebra (a node-level step), never "every node below"
LOCAL_RECURSIONS = {
    "jacopy/algorithms/canonicalize.py::_coeff_and_core": "splits one term's numeric coefficient (Neg / Product)",
    "jacopy/algorithms/normalize_alternating.py::_normalize_wedge": "the factors of one wedge",
    "jacopy/algorithms/product_rule.py::_expand_act": "one application's Leibniz / linearity expansion",
    "jacopy/central/tangent/schouten.py::_sn_expand": "the bilinear expansion of one SN bracket's operands",
    "jacopy/core/wildcards.py::_subst": "the rule pattern language (children + payload, with its matcher)",
    "jacopy/packages/generalized/dorfman_axioms.py::_unopened": "collects one bracket shape (a reader)",
    "jacopy/packages/poisson/koszul_jacobi.py::_to_vec": "vectorizes the terms of one sum (a reader)",
    "jacopy/proof/kernel/extensionality.py::_zero_why": "THE zero judgment (a reader)",
}
_BUILDERS = ("_rebuild(", "library_rebuild(", "rebuild(", "with_slots(", ".make(", "Sum(", "Product(")


def _children_recursions():
    import jacopy

    root = pathlib.Path(jacopy.__file__).parent.parent
    found = set()
    comprehensions = (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
    for path in sorted((root / "jacopy").rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        for fn in ast.walk(ast.parse(src)):
            if not isinstance(fn, ast.FunctionDef):
                continue

            def calls_self(tree, name=fn.name):
                return any(
                    isinstance(n, ast.Call) and (
                        (isinstance(n.func, ast.Name) and n.func.id == name)
                        or (isinstance(n.func, ast.Attribute) and n.func.attr == name))
                    for n in ast.walk(tree))

            def over_children(it):
                return ".children" in (ast.get_source_segment(src, it) or "")

            # the function calls itself INSIDE a loop / comprehension over a node's ``.children``
            descends = any(
                (isinstance(n, comprehensions) and any(over_children(g.iter) for g in n.generators) and calls_self(n))
                or (isinstance(n, ast.For) and over_children(n.iter) and any(calls_self(b) for b in n.body))
                for n in ast.walk(fn))
            body = ast.get_source_segment(src, fn) or ""
            if descends and any(b in body for b in _BUILDERS):
                found.add(f"{path.relative_to(root).as_posix()}::{fn.name}")
    return found


def test_no_tree_pass_has_a_descent_of_its_own():
    """A function that rewrites a tree by recursing through ``.children`` misses the slots: the class of
    gap this item closes. Every such function is either on THE descent
    (:func:`jacopy.algorithms.base.pass_edges`) or a node-level step listed with its reason."""
    found = _children_recursions()
    unexpected = sorted(found - set(LOCAL_RECURSIONS))
    assert not unexpected, unexpected


def test_the_descent_is_the_edge_contract():
    """THE descent is :func:`jacopy.core.fields.edges`: children then slots, nothing below an opaque
    identity, a caller's failing accessor leaves the node (``()``) and a library one raises."""
    from jacopy.algorithms.base import map_edges, pass_edges

    for name, node in _recipes().items():
        assert pass_edges(node) == edges(node), name
        assert map_edges(node, lambda e: e) is node, name

    from jacopy.central.objects.interior import Interior

    class Broken(Interior):
        @property
        def rewritable_slots(self):
            raise RuntimeError("caller accessor")

    from jacopy.central.objects import vector_fields

    (X,) = vector_fields("X")
    broken = Broken(X)
    assert pass_edges(broken) == ()
    assert _simplify_module().simplify(broken) is broken
