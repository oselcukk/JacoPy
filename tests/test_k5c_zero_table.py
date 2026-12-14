"""THE zero table reads each library class's linear-edge declaration (K-SAG F26, item K5-c).

A library node LINEAR in an edge is the zero of its slot when that edge is a zero and the other operands are typed:
``g(0, Y) = 0``, ``{0, g} = 0``, ``[0, η]_π = 0``, ``X_0 = 0``, ``Alt(0) = 0``, ``⋆_g(0) = 0``. The zero table
(``extensionality._zero_operands``) knew it for fifteen classes by hand; every other linear class waited for its
family's rule, so the ordinary ``prove`` (no engine) left those plain zeros open and seventeen forms closed on no
path at all. Now a library class DECLARES its linear edges one by one (``linear_edges``: ``(edge, slot)`` pairs, the
slot the operand is typed for where THE typing alone is not enough) and the table reads the declaration; the hand
rows stay as they are. An edge the node is NOT linear in is never declared (the Hodge star's metric: ``⋆_0`` is
undefined) and must be a defined, non-zero value before the node is read as zero. The definedness judgment's
"certain zero" (``_zero_why``) reads the same source, so the Hodge star's metric is no longer counted linear there.

Every declared edge is justified below, one line each (:data:`LINEARITY`). Wrong twins (a zero in a position that
is not linear: a denominator, a power base or exponent, the Hodge star's metric, a zero-headed power whose exponent
is zero or negative; ill-typed zeros, undefined neighbours, foreign bundles, caller subclasses, non-zero
lookalikes) never close. Three name sets.
A zero-headed power with a positive symbolic exponent (``{0, g}^f``) is no twin: it closes under its recorded
condition ``f > 0``, the library's ``0^h`` rule, before and after this change.
"""

from __future__ import annotations

import functools

import pytest

from jacopy import prove
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum

import _root_classes as RC

CLOSED = "CLOSED"
Z = Integer(0)

#: (class, edge) -> (declared slot, why the node is linear in that edge). ``"*"``: every edge no index names
#: (the arguments of an n-ary node). ``"any"``: THE typing decides the operand's slot.
LINEARITY = {
    ("Pairing", 0): ("any", "<α, X> = α(X) is linear in the form α"),
    ("Pairing", 1): ("any", "<α, X> = α(X) is linear in the vector X"),
    ("MultiEval", 0): ("any", "T(X_1, ..., X_p) is linear in the multilinear head T"),
    ("MultiEval", "*"): ("any", "T(X_1, ..., X_p) is linear in each argument X_i (T is multilinear)"),
    ("PartialEval", 0): ("any", "T(a_1, ., a_3) is linear in the head T"),
    ("PartialEval", "*"): ("any", "T(a_1, ., a_3) is linear in each fixed argument a_i"),
    ("HodgeStar", 0): ("any", "*_g w is linear in the form w (its metric edge is NOT linear and is not declared)"),
    ("Symmetrization", 0): ("any", "Sym(T) is an average of permutations of T: linear in T"),
    ("Antisymmetrization", 0): ("any", "Alt(T) is a signed average of permutations of T: linear in T"),
    ("CovariantOp", 0): ("any", "nabla_X is C-infinity-linear in its direction X"),
    ("EndoVF", 0): ("any", "A(X) for an endomorphism A (or its inverse) is linear in X"),
    ("EndoForm", 0): ("any", "the transpose endomorphism A~(w) = w o A is linear in w"),
    ("CoboundaryForm", 0): ("any", "D f = d_E f: the algebroid differential is linear in f"),
    ("MetricSharp", 0): ("any", "g^{-1}(mu): the inverse metric's musical map is linear in mu"),
    ("Derivator", 0): ("any", "D_Phi(u, v) = Phi[u, v] - [Phi u, v] - [u, Phi v] (Phi linear): bilinear, linear in u"),
    ("Derivator", 1): ("any", "D_Phi(u, v) is bilinear: linear in v"),
    ("Jacobiator", 0): ("any", "J(u, v, w), the cyclic sum of [[u, v], w], is trilinear: linear in u"),
    ("Jacobiator", 1): ("any", "J(u, v, w) is trilinear: linear in v"),
    ("Jacobiator", 2): ("any", "J(u, v, w) is trilinear: linear in w"),
    ("MappedSection", 0): ("any", "Phi(u) for a bundle map Phi is linear in u"),
    ("Predator", 0): ("any", "P_Rho(u, v) = [Rho u, Rho v] - Rho[u, v] (Rho linear) is bilinear: linear in u"),
    ("Predator", 1): ("any", "P_Rho(u, v) is bilinear: linear in v"),
    ("HamiltonianVF", 0): ("any", "X_f = pi#(df) is linear in f"),
    ("SymplecticHamiltonianVF", 0): ("any", "X^w_f = w^{-1}(df) is linear in f (w is no edge)"),
    ("PoissonBracketValue", 0): ("function", "{f, g} is bilinear in the FUNCTIONS: linear in f"),
    ("PoissonBracketValue", 1): ("function", "{f, g} is bilinear in the functions: linear in g"),
    ("KoszulBracket", 0): (("form", "TM"), "[a, b]_pi on 1-forms of TM is R-bilinear: linear in a"),
    ("KoszulBracket", 1): (("form", "TM"), "[a, b]_pi on 1-forms of TM is R-bilinear: linear in b"),
    ("NambuSharpVF", 0): ("any", "Pi#(a) = Pi(a, .) is linear in the form a"),
    ("MetricValue", 0): ("any", "g(X, Y) is bilinear: linear in X"),
    ("MetricValue", 1): ("any", "g(X, Y) is bilinear: linear in Y"),
    ("Curvature", 0): ("any", "R(X, Y)Z is a tensor: linear in X"),
    ("Curvature", 1): ("any", "R(X, Y)Z is a tensor: linear in Y"),
    ("Curvature", 2): ("any", "R(X, Y)Z is a tensor: linear in Z"),
    ("Torsion", 0): ("any", "T(X, Y) = nabla_X Y - nabla_Y X - [X, Y] is a tensor: linear in X"),
    ("Torsion", 1): ("any", "T(X, Y) is a tensor (antisymmetric): linear in Y"),
    ("NonMetricity", 0): ("any", "Q(X, Y, Z) = X(g(Y, Z)) - g(nabla_X Y, Z) - g(Y, nabla_X Z) = (nabla_X g)(Y, Z): C-infinity-linear in the direction X"),
    ("NonMetricity", 1): ("any", "Q(X, Y, Z) = (nabla g)(X; Y, Z) is a tensor: linear in Y"),
    ("NonMetricity", 2): ("any", "Q(X, Y, Z) = (nabla g)(X; Y, Z) is a tensor: linear in Z"),
    ("PsiSec", 0): ("any", "Psi(u) for the twist's bundle map Psi is linear in u"),
    ("PsiInvSec", 0): ("any", "Psi^{-1}(u) for the inverse bundle map is linear in u"),
    ("BD", 0): ("any", "d(r): the precalculus differential is linear in r"),
    ("BIota", 0): ("any", "i_X(z) is bilinear: linear in X"),
    ("BIota", 1): ("any", "i_X(z) is bilinear: linear in z"),
    ("BLieR", 0): ("any", "L^R_X(r) is R-bilinear: linear in X"),
    ("BLieR", 1): ("any", "L^R_X(r) is R-bilinear: linear in r"),
    ("BLieZ", 0): ("any", "L^Z_X(z) is R-bilinear: linear in X"),
    ("BLieZ", 1): ("any", "L^Z_X(z) is R-bilinear: linear in z"),
    ("BSymbol", 0): ("any", "l_{df}(r), the symbol leg of d, is C-infinity-bilinear: linear in f (d is linear)"),
    ("BSymbol", 1): ("any", "l_{df}(r) is C-infinity-bilinear: linear in r"),
    ("BDop", 0): ("any", "the exact structure's operator D(r) is linear in r"),
    ("BLieRE", 0): ("any", "L^R_{rho(e)}(r) is R-bilinear: linear in the section e"),
    ("BLieRE", 1): ("any", "L^R_{rho(e)}(r) is R-bilinear: linear in r"),
    ("BMetric", 0): ("any", "the exact structure's pairing g(e_1, e_2) is bilinear: linear in e_1"),
    ("BMetric", 1): ("any", "g(e_1, e_2) is bilinear: linear in e_2"),
    ("BSymbolL", 0): ("any", "L_{df}(r) is linear in f"),
    ("BSymbolL", 1): ("any", "L_{df}(r) is linear in r"),
    ("ChiSec", 0): ("any", "chi(z), the splitting's section map, is linear in z"),
    ("PhiSec", 0): ("any", "phi(X), the splitting's section map, is linear in X"),
}

#: catalogue classes with no row of the zero table, each with its reason (the declaration list is two-way: a
#: class is declared, has a hand row, or is named here)
NOT_IN_TABLE = {
    "Act": "an operator application: product_rule's and the engines' contract (the siblings, not this table)",
    "Wedge": "n-ary product: the canonical form absorbs 0 ^ x; _zero_why counts it linear by the kernel's list",
    "IndexedSum": "a finite frame sum is judged apart (_finite_frame_sum); a tuple range is no frame range",
    "InverseMetric": "not linear in the metric (an inverse)",
    "CourantD": "its module grants only the Leibniz law (L); linearity is a separate declared assumption",
    "Metric": "an atom", "Tensor": "an atom", "VectorField": "an atom", "Form": "an atom", "PVector": "an atom",
    "FrameField": "an atom", "CoframeField": "an atom", "FrameIndex": "an index", "KroneckerDelta": "a constant",
    "AnholonomyCoefficient": "a frame function of labels", "TildeAnholonomyCoefficient": "a frame function of labels",
    "InverseMetricComponent": "a frame function of labels", "ConnectionCoefficient": "a frame function of labels",
    "ConnectionForm": "a frame form of labels", "NonMetricityForm": "a frame form of labels",
    "ExteriorDerivative": "an operator without edges", "ProbeFunction": "an atom", "OpaqueOperand": "a placeholder",
    "Wildcard": "a pattern", "SeqWildcard": "a pattern",
}
ALGEBRA = {"Sum", "Product", "Neg", "Power", "Integer", "Rational", "Symbol"}

#: inventory rows that stay open on the engineless path, with their reason
KNOWN_OPEN = {
    "BSymbol[0]": "the typing reads l_{d0}(z) as a mismatch (a numeral 0 in its function slot): a typing gap",
    "EMetric[0]": "hand row: the algebroid engine identifies the section bundle",
    "EMetric[1]": "hand row: the algebroid engine identifies the section bundle",
    "LocalityOperator[0]": "hand row: the algebroid engine identifies the section bundle",
    "LocalityOperator[1]": "hand row: the algebroid engine identifies the section bundle",
    "LocalityOperator[2]": "hand row: the algebroid engine identifies the section bundle",
    "IndexedSum[0]": "a sum over a tuple range is no finite frame sum",
}

NAMES = {
    "plain": dict(fg="f g", XYZ="X Y Z", oe="om et", a2="a2", P2="P2", uvw="u v w", mu="mu", q="q", nu="nu",
                  pi="pi", Pi3="Pi3", sw="sw", zy="z y", r="r"),
    "alt": dict(fg="zz_h aa_k", XYZ="zz_W aa_V mm_U", oe="zz_b aa_c", a2="mm_s", P2="zz_Q", uvw="zz_s aa_t mm_p",
                mu="zz_m", q="aa_q", nu="aa_n", pi="Λ", Pi3="Ξ", sw="ϖ", zy="zz_y aa_x", r="aa_r"),
    "kedi": dict(fg="kedi kopek", XYZ="Tavuk Balik At", oe="inek koyun", a2="serce", P2="Kartal",
                 uvw="kuzu oglak buzagi", mu="tay", q="civciv", nu="yavru", pi="ari", Pi3="Ari3", sw="ayi",
                 zy="kurt tilki", r="sincap"),
}


@functools.lru_cache(maxsize=None)
def _world(key):
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, functions, p_vectors, vector_fields
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.nambu import nambu_structure
    from jacopy.packages.poisson.symplectic import symplectic_structure

    n = NAMES[key]
    reg = PropertyRegistry()
    f, g = functions(n["fg"], registry=reg)
    X, Y, Zv = vector_fields(n["XYZ"])
    om, et = forms(n["oe"], degree=1)
    (a2,) = forms(n["a2"], degree=2)
    (P2,) = p_vectors(n["P2"], degree=2)
    E = algebroid("E", Bundle("E"), declare=("lie",))
    u, v, w = E.sections(n["uvw"])
    (mu,) = forms(n["mu"], degree=1, bundle=E.bundle)
    F = algebroid("F", Bundle("F"), declare=("lie",))
    (q,) = F.sections(n["q"])
    (nu,) = forms(n["nu"], degree=1, bundle=F.bundle)
    PS = poisson_structure(n["pi"])
    N = nambu_structure(n["Pi3"], p=2)
    SY = symplectic_structure(n["sw"])
    B = BP.BourbakiPreCalculus()
    z, y = B.z_sections(n["zy"])
    (r,) = B.r_sections(n["r"])
    XE = Xe.exact_bourbaki_context("XE", quintet=B)
    return dict(reg=reg, f=f, g=g, X=X, Y=Y, Z=Zv, om=om, et=et, a2=a2, P2=P2, E=E, u=u, v=v, w=w, mu=mu,
                F=F, q=q, nu=nu, PS=PS, N=N, SY=SY, B=B, z=z, y=y, r=r, XE=XE, undef=Power(Z, Integer(-1)))


#: module prefix -> family engine key
FAMILY = (
    ("jacopy.packages.poisson.nambu", "nambu"),
    ("jacopy.packages.poisson.symplectic", "symplectic"),
    ("jacopy.packages.poisson", "poisson"),
    ("jacopy.packages.metric_affine", "metric_affine"),
    ("jacopy.packages.generalized.bourbaki_precalculus", "bourbaki"),
    ("jacopy.packages.generalized.bourbaki_structure", "exact"),
    ("jacopy.packages.generalized.bourbaki_exact", "exact"),
    ("jacopy.packages.generalized.courant_axioms", "courant"),
    ("jacopy.packages.generalized.general_twist", "twist"),
    ("jacopy.central.algebroid", "algebroid"),
)


def _family(cls):
    return next((key for prefix, key in FAMILY if cls.__module__.startswith(prefix)), "tangent")


@functools.lru_cache(maxsize=None)
def _engine(key, names):
    W = _world(names)
    reg = W["reg"]
    if key == "tangent":
        from jacopy.central.tangent.tangent_expansion import tangent_engine

        return tangent_engine(registry=reg)
    if key == "algebroid":
        from jacopy.central.algebroid.algebroid_expansion import algebroid_engine

        return algebroid_engine(W["E"], registry=reg)
    if key == "poisson":
        from jacopy.packages.poisson.core import poisson_engine

        return poisson_engine(registry=reg, structures=(W["PS"],))
    if key == "nambu":
        from jacopy.packages.poisson.nambu import nambu_engine

        return nambu_engine(W["N"], registry=reg)
    if key == "symplectic":
        from jacopy.packages.poisson.symplectic import symplectic_engine

        return symplectic_engine(W["SY"], registry=reg)
    if key == "metric_affine":
        from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

        return metric_affine_engine(registry=reg)
    if key == "bourbaki":
        from jacopy.packages.generalized.bourbaki_precalculus import bourbaki_engine

        return bourbaki_engine(reg, quintet=W["B"])
    if key == "exact":
        from jacopy.packages.generalized.bourbaki_exact import exact_bourbaki_engine

        return exact_bourbaki_engine(W["XE"], reg)
    if key == "courant":
        from jacopy.packages.generalized.courant_axioms import courant_engine

        return courant_engine(W["E"], reg)
    if key == "twist":
        from jacopy.packages.generalized.general_twist import general_twist_engine

        return general_twist_engine(W["E"], reg)
    raise KeyError(key)


def _declarations():
    """``{(class name, edge): slot}`` read from every library class's ``linear_edges`` (own or inherited: a
    library subclass that inherits a declaration is read as declared and must be justified too)."""
    out = {}
    for name, cls in RC.library_node_classes().items():
        decl = getattr(cls, "linear_edges", None)
        if decl is None:
            continue
        for edge, slot in decl:
            out[(name, edge)] = slot
    return out


# --------------------------------------------------------------------- #
# The declarations                                                       #
# --------------------------------------------------------------------- #


def test_every_declared_edge_is_justified_and_every_justified_edge_declared():
    declared = _declarations()
    assert declared == {k: v[0] for k, v in LINEARITY.items()}


def test_the_table_reads_every_declaration_and_keeps_the_hand_rows():
    from jacopy.proof.kernel.extensionality import _zero_operands

    table = _zero_operands()
    classes = RC.library_node_classes()
    for name in {c for c, _ in LINEARITY}:
        entry = table.get(classes[name])
        assert entry is not None, name
    # a declared class never shadows a hand row, and a hand row is never declared
    for cls in table.hand:
        assert getattr(cls, "linear_edges", None) is None, cls.__name__


def test_the_catalogue_is_two_way():
    from jacopy.proof.kernel.extensionality import _zero_operands

    table = _zero_operands()
    catalogue = RC.catalogue(_world("plain"))
    declared = {c for c, _ in LINEARITY}
    hand = {c.__name__ for c in table.hand}
    for name in catalogue:
        if name in ALGEBRA:
            continue
        assert (name in declared) + (name in hand) + (name in NOT_IN_TABLE) == 1, name
    assert not (set(NOT_IN_TABLE) - set(catalogue))


def test_a_caller_subclass_inherits_no_declaration():
    from jacopy.packages.poisson.core import PoissonBracketValue
    from jacopy.proof.kernel.extensionality import _zero_operands

    class MyBracket(PoissonBracketValue):
        pass

    assert _zero_operands().get(MyBracket) is None
    W = _world("plain")
    assert prove(MyBracket(W["PS"].pi, Z, W["g"]), Z, registry=W["reg"]).status != CLOSED


# --------------------------------------------------------------------- #
# The inventory: one zero per edge of every catalogue node               #
# --------------------------------------------------------------------- #


@functools.lru_cache(maxsize=None)
def _rows(names):
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.metric import Metric
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.fields import edges, rebuild
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.wedge import Wedge
    from jacopy.packages.metric_affine.metric import MetricValue

    W = _world(names)
    out = []
    for name, node in sorted(RC.catalogue(W).items()):
        if name in ALGEBRA:
            continue
        try:
            es = tuple(edges(node))
        except Exception:  # noqa: BLE001 - a node without edges has no row
            continue
        for i, e in enumerate(es):
            if e == Z:
                continue
            try:
                zn = rebuild(node, tuple(Z if j == i else x for j, x in enumerate(es)))
            except Exception:  # noqa: BLE001 - the constructor refuses 0 there: no row
                continue
            out.append((f"{name}[{i}]", _family(type(node)), zn))
    f, X, Y, om, a2, P2, PS, N = (W[k] for k in "f X Y om a2 P2 PS N".split())
    gm = Metric("g")
    out += [
        ("Act(ι_X, ·)[arg]", "tangent", Act(Interior(X), Z)),
        ("Act(ι_0, a2)", "tangent", Act(Interior(Z), a2)),
        ("Act(L_0, om)", "tangent", Act(CARTAN_TM.lie(Z), om)),
        ("Act(L_X, 0)", "tangent", Act(CARTAN_TM.lie(X), Z)),
        ("Act(d, 0)", "tangent", Act(CARTAN_TM.d, Z)),
        ("Act(ι_P2(0), ·)", "tangent", Act(MultivectorInterior(Z), a2)),
        ("Act(ι_P2, 0)", "tangent", Act(MultivectorInterior(P2), Z)),
        ("Act(∇_0, Y)", "metric_affine", Act(CovariantOp("∇", Z), Y)),
        ("Act(∇_X, 0)", "metric_affine", Act(CovariantOp("∇", X), Z)),
        ("Act(g♭, 0)", "tangent", Act(Flat(gm), Z)),
        ("Act(π♯, 0)", "poisson", Act(Sharp(PS.pi), Z)),
        ("Act(X_0, f)", "poisson", Act(PS.hamiltonian(Z), f)),
        ("Act(X_f, 0)", "poisson", Act(PS.hamiltonian(f), Z)),
        ("Act(Π₃♯(0), f)", "nambu", Act(N.sharp_vf(Z), f)),
        ("g(0, Y) MultiEval", "tangent", MultiEval(gm, Z, Y)),
        ("g(X, 0) MultiEval", "tangent", MultiEval(gm, X, Z)),
        ("g(0, Y) MetricValue", "metric_affine", MetricValue("g", Z, Y)),
        ("Π₃♯(a∧a)", "nambu", N.sharp_vf(Wedge(om, om))),
        ("Π₃♯(a∧a)(f)", "nambu", Act(N.sharp_vf(Wedge(om, om)), f)),
        ("X_0", "poisson", PS.hamiltonian(Z)),
        ("{0, g}", "poisson", PS.bracket(Z, W["g"])),
        ("{f, 0}", "poisson", PS.bracket(f, Z)),
        ("ω(0, Y) a2", "tangent", MultiEval(a2, Z, Y)),
        ("⋆_g(0)", "tangent", HodgeStar(Z, 3, metric=gm)),
    ]
    return out


def _row_ids():
    return [label for label, _, _ in _rows("plain")]


@pytest.mark.parametrize("label", _row_ids())
def test_a_linear_zero_closes_with_the_ordinary_prove(label):
    """``prove(node, 0)`` with no engine: the table answers for every linear class (no family rule needed)."""
    if label in KNOWN_OPEN:
        pytest.skip(KNOWN_OPEN[label])
    rows = {lab: e for lab, _, e in _rows("plain")}
    cls = label.split("[")[0]
    W = _world("plain")
    if cls == "CourantD":  # not declared linear: D(0) = 0 needs the module's separate assumption
        assert prove(rows[label], Z, registry=W["reg"]).status != CLOSED, label
        return
    assert prove(rows[label], Z, registry=W["reg"]).status == CLOSED, label


@pytest.mark.parametrize("names", sorted(NAMES))
def test_the_ledger_forms_close_with_and_without_the_family_engine(names):
    rows = {lab: (fam, e) for lab, fam, e in _rows(names)}
    reg = _world(names)["reg"]
    for label in ("Π₃♯(a∧a)", "Π₃♯(a∧a)(f)", "X_0", "{0, g}", "{f, 0}", "g(0, Y) MetricValue",
                  "g(0, Y) MultiEval", "KoszulBracket[0]", "KoszulBracket[1]", "Antisymmetrization[0]", "⋆_g(0)"):
        fam, e = rows[label]
        assert prove(e, Z, registry=reg).status == CLOSED, (names, label)
        assert prove(e, Z, engine=_engine(fam, names), registry=reg).status == CLOSED, (names, label)


# --------------------------------------------------------------------- #
# Plain computations with a linear zero inside                           #
# --------------------------------------------------------------------- #


def _computations(names):
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.pairing import Pairing
    from jacopy.core.symmetrize import Antisymmetrization
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.core.wedge import Wedge
    from jacopy.packages.metric_affine.metric import MetricValue
    from jacopy.packages.poisson.koszul import KoszulBracket

    W = _world(names)
    f, g, X, Y, om, et, a2, PS = (W[k] for k in "f g X Y om et a2 PS".split())
    br = PS.bracket
    return [
        ("{f, g} + {0, g} = {f, g}", "poisson", Sum(br(f, g), br(Z, g)), br(f, g)),
        ("g(X, Y) + g(0, Y) = g(X, Y)", "metric_affine", Sum(MetricValue("g", X, Y), MetricValue("g", Z, Y)),
         MetricValue("g", X, Y)),
        ("f·{0, g} = 0", "poisson", Product(f, br(Z, g)), Z),
        ("ι_0 a2 + ι_X a2 = ι_X a2", "tangent", Sum(Act(Interior(Z), a2), Act(Interior(X), a2)),
         Act(Interior(X), a2)),
        ("L_0 om ∧ et = 0", "tangent", Wedge(Act(CARTAN_TM.lie(Z), om), et), Z),
        ("[0, et]_π + [om, et]_π = [om, et]_π", "poisson",
         Sum(KoszulBracket(PS.pi, Z, et), KoszulBracket(PS.pi, om, et)), KoszulBracket(PS.pi, om, et)),
        ("X_0(f) + X_g(f) = X_g(f)", "poisson", Sum(Act(PS.hamiltonian(Z), f), Act(PS.hamiltonian(g), f)),
         Act(PS.hamiltonian(g), f)),
        ("Alt(om ⊗ 0) = 0", "tangent", Antisymmetrization(TensorProduct(om, Z)), Z),
        ("{0, g}·{f, g} = 0", "poisson", Product(br(Z, g), br(f, g)), Z),
        ("<om, X> - <0, Y> = <om, X>", "tangent", Sum(Pairing(om, X), Neg(Pairing(Z, Y))), Pairing(om, X)),
    ]


@pytest.mark.parametrize("names", sorted(NAMES))
def test_plain_computations_with_a_linear_zero_close(names):
    reg = _world(names)["reg"]
    for label, fam, lhs, rhs in _computations(names):
        assert prove(lhs, rhs, registry=reg).status == CLOSED, (names, label)
        assert prove(lhs, rhs, engine=_engine(fam, names), registry=reg).status == CLOSED, (names, label)


# --------------------------------------------------------------------- #
# Wrong twins: never CLOSED                                              #
# --------------------------------------------------------------------- #


def _nonlinear_twins(names):
    """A zero in a position the node is NOT linear in (at least 30 per name set over three sets)."""
    from jacopy.central.objects.metric import Metric
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.wedge import Wedge
    from jacopy.packages.metric_affine.metric import MetricValue
    from jacopy.packages.metric_affine.torsion_curvature import Curvature

    W = _world(names)
    f, g, X, Y, om, a2, PS = (W[k] for k in "f g X Y om a2 PS".split())
    br = PS.bracket
    gm = Metric("g")
    inv = Integer(-1)
    star0 = HodgeStar(om, 3, metric=Z)  # *_0 w: the Hodge star of the zero "metric" (undefined)
    return [
        # a linear zero in a DENOMINATOR (undefined, never 0)
        ("den f·<0, X>^-1", "tangent", Product(f, Power(Pairing(Z, X), inv))),
        ("den f·a2(0, Y)^-1", "tangent", Product(f, Power(MultiEval(a2, Z, Y), inv))),
        ("den g·{f, 0}^-1", "poisson", Product(g, Power(br(f, Z), inv))),
        ("den f·g(X, 0)^-1", "metric_affine", Product(f, Power(MetricValue("g", X, Z), inv))),
        ("den {0, g}^-1·{f, g}", "poisson", Product(Power(br(Z, g), inv), br(f, g))),
        ("den <0, X>^-1", "tangent", Power(Pairing(Z, X), inv)),
        ("den g(0, Y)^-2 MultiEval", "tangent", Power(MultiEval(gm, Z, Y), Integer(-2))),
        # a linear zero as a POWER BASE with exponent 0 (= 1) or negative (undefined)
        ("base a2(0, Y)^0", "tangent", Power(MultiEval(a2, Z, Y), Integer(0))),
        ("base g(0, Y)^0 MetricValue", "metric_affine", Power(MetricValue("g", Z, Y), Integer(0))),
        ("base {f, 0}^-2", "poisson", Power(br(f, Z), Integer(-2))),
        ("base <0, X>^0 + f", "tangent", Sum(Power(Pairing(Z, X), Integer(0)), Neg(f))),
        # a linear zero in an EXPONENT (f^0 = 1)
        ("exp f^{0, g}", "poisson", Power(f, br(Z, g))),
        ("exp g^(a2(0, Y))", "tangent", Power(g, MultiEval(a2, Z, Y))),
        ("exp f^(g(0, Y)) MetricValue", "metric_affine", Power(f, MetricValue("g", Z, Y))),
        # a ZERO-HEADED power whose exponent is zero or negative (0^0, 0^(-1/2): never 0); a positive symbolic
        # exponent closes under its recorded condition h > 0 (the library's 0^h rule), not a twin
        ("zhead {0, g}^(g - g)", "poisson", Power(br(Z, g), Sum(g, Neg(g)))),
        ("zhead {0, g}^(-1/2)", "poisson", Power(br(Z, g), Rational(-1, 2))),
        ("zhead g(0, Y)^(0·f) MetricValue", "metric_affine", Power(MetricValue("g", Z, Y), Product(Z, f))),
        ("zhead <0, X>^(f - f)", "tangent", Power(Pairing(Z, X), Sum(f, Neg(f)))),
        # the Hodge star's METRIC edge (not linear: *_0 is undefined), alone and beside a linear zero
        ("metric *_(g:=0) om", "tangent", star0),
        ("metric *_(g:=0) a2", "tangent", HodgeStar(a2, 3, metric=Z)),
        ("metric *_(g:=0)(0)", "tangent", HodgeStar(Z, 3, metric=Z)),
        ("metric *_(g:=0)(0·om)", "tangent", HodgeStar(Product(Z, om), 3, metric=Z)),
        ("metric *_(0·g)(0)", "tangent", HodgeStar(Z, 3, metric=Product(Z, gm))),
        ("metric *_(g:=0)(om) ∧ om", "tangent", Wedge(star0, om)),
        ("metric f·*_(g:=0)(om)", "tangent", Product(f, star0)),
        ("metric (*_(g:=0) om)(X, Y)", "tangent", MultiEval(star0, X, Y)),
        ("metric <*_(g:=0) a2, X>", "tangent", Pairing(HodgeStar(a2, 3, metric=Z), X)),
        ("metric *(*_(g:=0) om)", "tangent", HodgeStar(star0, 3)),
        # a linear zero beside an UNDEFINED neighbour in another linear edge
        ("undef R(0^-1·X, Y)0", "metric_affine", Curvature("∇", Product(W["undef"], X), Y, Z)),
        ("undef {f·(f - f)^-1, 0}", "poisson", br(Product(f, Power(Sum(f, Neg(f)), inv)), Z)),
        ("undef a2(0^-1·X, 0)", "tangent", MultiEval(a2, Product(W["undef"], X), Z)),
    ]


@pytest.mark.parametrize("names", sorted(NAMES))
def test_a_zero_in_a_non_linear_position_never_closes(names):
    reg = _world(names)["reg"]
    twins = _nonlinear_twins(names)
    assert len(twins) >= 30
    for label, fam, e in twins:
        assert prove(e, Z, registry=reg).status != CLOSED, (names, label)
        assert prove(e, Z, engine=_engine(fam, names), registry=reg).status != CLOSED, (names, label)


def _design_twins(names):
    """The design's 46 wrong twins (ill-typed zero, undefined neighbour, foreign bundle, non-linear position,
    caller subclass, non-zero lookalike)."""
    from jacopy.central.algebroid.context import MetricSharp
    from jacopy.central.algebroid.operators import Jacobiator, Predator, section_map
    from jacopy.central.objects.endomorphism import EndoForm, EndoVF
    from jacopy.central.objects.metric import Metric
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.wedge import Wedge
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.metric_affine.metric import MetricValue, NonMetricity
    from jacopy.packages.metric_affine.torsion_curvature import Curvature, Torsion
    from jacopy.packages.poisson.core import PoissonBracketValue
    from jacopy.packages.poisson.koszul import KoszulBracket

    W = _world(names)
    f, g, X, Y, Zv, om, et, a2 = (W[k] for k in "f g X Y Z om et a2".split())
    E, u, v, w, mu, PS, N, SY, z, XE = (W[k] for k in "E u v w mu PS N SY z XE".split())
    U = Power(Z, Integer(-1))
    Uf = Power(Sum(f, Neg(f)), Integer(-1))
    gm = Metric("g")
    Rho = section_map("Rho", E.bundle, X.bundle)

    class MyBracket(PoissonBracketValue):
        pass

    class MyMetricValue(MetricValue):
        pass

    class MyKoszul(KoszulBracket):
        pass

    P = Product
    return [
        ("T1 {0·X, g}", "poisson", PS.bracket(P(Z, X), g)),
        ("T1 {f, 0·om}", "poisson", PS.bracket(f, P(Z, om))),
        ("T1 X_(0·om)", "poisson", PS.hamiltonian(P(Z, om))),
        ("T1 Pi3#(0·X)", "nambu", N.sharp_vf(P(Z, X))),
        ("T1 [0·X, et]_pi", "poisson", KoszulBracket(PS.pi, P(Z, X), et)),
        ("T1 g(0·om, Y) MetricValue", "metric_affine", MetricValue("g", P(Z, om), Y)),
        ("T1 T(0·om, Y)", "metric_affine", Torsion("∇", P(Z, om), Y)),
        ("T1 R(X, Y, 0·om)", "metric_affine", Curvature("∇", X, Y, P(Z, om))),
        ("T1 A(0·om) EndoVF", "tangent", EndoVF("A", P(Z, om))),
        ("T1 A~(0·X) EndoForm", "tangent", EndoForm("A", P(Z, X))),
        ("T1 X^w_(0·X)", "symplectic", SY.hamiltonian(P(Z, X))),
        ("T1 chi(0·X)", "exact", Xe.ChiSec(XE, P(Z, X))),
        ("T1 *(0·X)", "tangent", HodgeStar(P(Z, X), 3)),
        ("T1 <0·X, Y>", "tangent", Pairing(P(Z, X), Y)),
        ("T2 {0, 0^-1}", "poisson", PS.bracket(Z, U)),
        ("T2 {0, (f-f)^-1}", "poisson", PS.bracket(Z, Uf)),
        ("T2 g(0, 0^-1·Y) MetricValue", "metric_affine", MetricValue("g", Z, P(U, Y))),
        ("T2 T(0, (f-f)^-1·Y)", "metric_affine", Torsion("∇", Z, P(Uf, Y))),
        ("T2 R(0, Y, 0^-1·Z)", "metric_affine", Curvature("∇", Z, Y, P(U, Zv))),
        ("T2 Q(0, Y, 0^-1·Z)", "metric_affine", NonMetricity("∇", "g", Z, Y, P(U, Zv))),
        ("T2 [0, 0^-1·et]_pi", "poisson", KoszulBracket(PS.pi, Z, P(U, et))),
        ("T2 P(0, 0^-1·v)", "algebroid", Predator("E", Rho, Z, P(U, v))),
        ("T2 J(0, v, 0^-1·w)", "algebroid", Jacobiator("E", Z, v, P(U, w))),
        ("T2 w(0, (f-f)^-1·Y)", "tangent", MultiEval(a2, Z, P(Uf, Y))),
        ("T2 g(0, 0^-1·Y) MultiEval", "tangent", MultiEval(gm, Z, P(U, Y))),
        ("T3 g(0, u) MetricValue", "metric_affine", MetricValue("g", Z, u)),
        ("T3 T(0, u)", "metric_affine", Torsion("∇", Z, u)),
        ("T3 P_Rho(0, X)", "algebroid", Predator("E", Rho, Z, X)),
        ("T3 [0, mu]_pi (E-form)", "poisson", KoszulBracket(PS.pi, Z, mu)),
        ("T3 Pi3#(0·mu) (E-form)", "nambu", N.sharp_vf(P(Z, mu))),
        ("T3 MetricSharp(0·om)", "algebroid", MetricSharp("E", P(Z, om))),
        ("T4 <0, X>^0", "tangent", Power(Pairing(Z, X), Integer(0))),
        ("T4 {0, g}^0", "poisson", Power(PS.bracket(Z, g), Integer(0))),
        ("T4 {0, g}^-1", "poisson", Power(PS.bracket(Z, g), Integer(-1))),
        ("T4 f·g(0, Y)^-1 MetricValue", "metric_affine", P(f, Power(MetricValue("g", Z, Y), Integer(-1)))),
        ("T4 f^<0, X>", "tangent", Power(f, Pairing(Z, X))),
        ("T4 *_(g:=0) om", "tangent", HodgeStar(om, 3, metric=Z)),
        ("T4 *_(g:=0) a2", "tangent", HodgeStar(a2, 3, metric=Z)),
        ("T4 *_(g:=0)(om) ∧ om", "tangent", Wedge(HodgeStar(om, 3, metric=Z), om)),
        ("T5 MyBracket(pi; 0, g)", "poisson", MyBracket(PS.pi, Z, g)),
        ("T5 MyMetricValue(0, Y)", "metric_affine", MyMetricValue("g", Z, Y)),
        ("T5 MyKoszul(0, et)", "poisson", MyKoszul(PS.pi, Z, et)),
        ("T6 Pi3#(om ∧ et)", "nambu", N.sharp_vf(Wedge(om, et))),
        ("T6 g(X, Y + 0) MetricValue", "metric_affine", MetricValue("g", X, Sum(Y, Z))),
        ("T6 {f, g + 0}", "poisson", PS.bracket(f, Sum(g, Z))),
        ("T6 X_(f·g)", "poisson", PS.hamiltonian(P(f, g))),
    ]


@pytest.mark.parametrize("names", sorted(NAMES))
def test_the_design_wrong_twins_never_close(names):
    reg = _world(names)["reg"]
    twins = _design_twins(names)
    assert len(twins) == 46
    for label, fam, e in twins:
        assert prove(e, Z, registry=reg).status != CLOSED, (names, label)
        assert prove(e, Z, engine=_engine(fam, names), registry=reg).status != CLOSED, (names, label)


# --------------------------------------------------------------------- #
# The definedness judgment reads the same source                         #
# --------------------------------------------------------------------- #


def test_the_definedness_judgment_does_not_count_the_hodge_metric_linear():
    from jacopy.central.objects.metric import Metric
    from jacopy.core.hodge import HodgeStar
    from jacopy.proof.kernel.extensionality import _zero_why

    W = _world("plain")
    reg, om = W["reg"], W["om"]
    gm = Metric("g")
    for e in (HodgeStar(om, 3, metric=Z), HodgeStar(Z, 3, metric=Z)):
        why = _zero_why(e, reg)
        assert why is not None and why[1] is False, (e, why)  # MAY be a zero, never certainly
    why = _zero_why(HodgeStar(Z, 3, metric=gm), reg)
    assert why is not None and why[1] is True  # linear in its form


def test_the_definedness_judgment_reads_a_declared_class():
    from jacopy.proof.kernel.extensionality import _zero_why

    W = _world("plain")
    why = _zero_why(W["PS"].bracket(Z, W["g"]), W["reg"])
    assert why is not None and why[1] is True


# --------------------------------------------------------------------- #
# CourantD: its module grants only the Leibniz law (L)                    #
# --------------------------------------------------------------------- #


@functools.lru_cache(maxsize=None)
def _courant(names):
    from jacopy.packages.generalized.courant_axioms import courant_context, courant_engine

    C = courant_context("C")
    return C, courant_engine(C, _world(names)["reg"])


def _courant_d_forms(names):
    from jacopy.packages.generalized.courant_axioms import CourantD

    f = _world(names)["f"]
    C, _ = _courant(names)
    return [
        ("D(0) = 0", CourantD(C, Z), Z),
        ("D(f - f) = 0", CourantD(C, Sum(f, Neg(f))), Z),
        ("D(f) + D(0) = D(f)", Sum(CourantD(C, f), CourantD(C, Z)), CourantD(C, f)),
    ]


@pytest.mark.parametrize("names", sorted(NAMES))
def test_courant_d_of_zero_is_no_closed_theorem_without_a_recorded_assumption(names):
    """``D`` is R-linear only under a separately declared assumption (``DNumericHomogeneityDeclaration``), so
    ``D(0) = 0`` and its relatives stay open on every path with nothing recorded, as before the zero table read the
    declarations."""
    reg = _world(names)["reg"]
    _, eng = _courant(names)
    for label, lhs, rhs in _courant_d_forms(names):
        for path, r in (
            ("plain", prove(lhs, rhs, registry=reg)),
            ("engine", prove(lhs, rhs, engine=eng, registry=reg)),
            ("search", prove(lhs, rhs, engine=eng, registry=reg, method="search")),
        ):
            assert not (r.status == CLOSED and not r.requires), (names, label, path)
            assert r.status == "RESIDUAL", (names, label, path, r.status)


def test_zero_node_reads_a_declared_class():
    from jacopy.proof.kernel.extensionality import zero_node

    W = _world("plain")
    assert zero_node(W["PS"].bracket(Z, W["g"]), W["reg"])
    assert not zero_node(W["PS"].bracket(W["f"], W["g"]), W["reg"])
