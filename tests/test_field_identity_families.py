"""K1-16 audit gate: for EVERY parametric node family, every identity
field is identity and only presentation is display.

Each row builds the family from keyword parameters. Changing any one
IDENTITY parameter gives a node that is ``!=`` and has another
structural key; changing only the display name gives an ``==`` node
with the same key and hash (and the custom name survives a rebuild).
The table is the per-family audit of the K1-16 conversion (phase 2):
an identity datum that used to live only in a display string (the
anchor of an anchored vector field) must appear here as an identity
parameter.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.brackets.base import BracketApply
from jacopy.brackets.derived import DerivedBracket
from jacopy.central.algebroid.context import AlgebroidBracket, AnchoredVF, LocalityOperator, MetricSharp
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.operators import Derivator, Jacobiator, MappedSection, Predator, section_map
from jacopy.central.calculus.bracket_calculus import LieDerivative
from jacopy.central.objects import Bundle, PVector, forms, functions, vector_fields
from jacopy.central.objects.bundle import TM
from jacopy.central.objects.connection import CovariantOp
from jacopy.central.objects.endomorphism import EndoVF
from jacopy.central.objects.frame import Coframe, Frame
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.metric import Metric
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.objects.musical import Flat, Sharp
from jacopy.central.objects.tilde_interior import TildeInterior
from jacopy.central.tangent.schouten import SN
from jacopy.core.expr import Symbol
from jacopy.core.hodge import HodgeStar
from jacopy.core.order import structural_key
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.packages.generalized.courant_axioms import CourantD
from jacopy.packages.metric_affine.torsion_curvature import Curvature, Torsion
from jacopy.packages.poisson.core import HamiltonianVF, PoissonBracketValue, SharpVF
from jacopy.packages.poisson.koszul_forms import KoszulBracket
from jacopy.packages.poisson.nambu import NambuSharpVF
from jacopy.packages.poisson.symplectic import SymplecticHamiltonianVF
from jacopy.packages.poisson.tilde import TildeAnholonomyCoefficient

X, Y, Z, W = vector_fields("X Y Z W")
u, v, w2 = Symbol("u"), Symbol("v"), Symbol("w")
f, g = functions("f g", registry=PropertyRegistry())
(a1, b1) = forms("α β", degree=1)
(om2,) = forms("ω", degree=2)
P2, Q2 = PVector("π", degree=2), PVector("ρπ", degree=2)
P3, Q3 = PVector("Π", degree=3), PVector("Ξ", degree=3)
E, F = Bundle("E"), Bundle("F")
_AE = algebroid("E", E)
_AE_F = algebroid("E", F)  # the same name over another bundle
_AE_sigma = algebroid("E", E, anchor_name="σ")  # the same name and bundle, another anchor

#: family -> (builder, base kwargs, {identity param: alternative}, display param or None)
FAMILIES = {
    "Interior": (lambda X, name=None: Interior(X, name=name), dict(X=X), dict(X=Y), "name"),
    "LieBracketVF": (lambda X, Y, name=None: LieBracketVF(X, Y, name=name), dict(X=X, Y=Y), dict(X=Z, Y=Z), "name"),
    "TildeInterior": (lambda a, name=None: TildeInterior(a, name=name), dict(a=a1), dict(a=b1), "name"),
    "Flat": (lambda g, name=None: Flat(g, name=name), dict(g=Metric("g")), dict(g=Metric("h")), "name"),
    "Sharp": (lambda p, name=None: Sharp(p, name=name), dict(p=P2), dict(p=Q2), "name"),
    "MultivectorInterior": (lambda P, name=None: MultivectorInterior(P, name=name), dict(P=Wedge(X, Y)),
                            dict(P=Wedge(X, Z)), "name"),
    "HodgeStar": (lambda arg, dim, metric: HodgeStar(arg, dim, metric=metric), dict(arg=a1, dim=3, metric=Metric("g")),
                  dict(arg=b1, dim=4, metric=Metric("h")), None),
    "CovariantOp": (lambda c, X, bundle=None, name=None: CovariantOp(c, X, bundle=bundle, name=name),
                    dict(c="∇", X=X, bundle=TM), dict(c="D", X=Y, bundle=E), "name"),
    "LieDerivative": (lambda c, X, op_name="L", name=None: LieDerivative(c, X, op_name=op_name, name=name),
                      dict(c="Cartan-A", X=X), dict(c="Cartan-B", X=Y), "name"),
    "EndoVF": (lambda e, X, inverted=False: EndoVF(e, X, inverted=inverted), dict(e="A", X=X, inverted=False),
               dict(e="B", X=Y, inverted=True), None),
    "BracketApply[DerivedBracket]": (
        lambda Q, a, b, degree_Q=1, name=None: BracketApply(DerivedBracket(SN, Q, degree_Q=degree_Q, name=name), a, b),
        dict(Q=Symbol("Q"), a=X, b=Y), dict(Q=Symbol("R"), a=Z, b=W, degree_Q=3), "name"),
    "AnchoredVF": (lambda alg, s, anchor_name="ρ", name=None: AnchoredVF(alg, s, anchor_name=anchor_name, name=name),
                   dict(alg="E", s=u, anchor_name="ρ"), dict(alg="F", s=v, anchor_name="σ"), "name"),
    "AlgebroidBracket": (lambda alg, a, b, name=None: AlgebroidBracket(alg, a, b, name=name), dict(alg="E", a=u, b=v),
                         dict(alg="F", a=v, b=u), "name"),
    "LocalityOperator": (lambda alg, form, a, b, name=None: LocalityOperator(alg, form, a, b, name=name),
                         dict(alg="E", form=a1, a=u, b=v), dict(alg="F", form=b1, a=v, b=u), "name"),
    "MetricSharp": (lambda alg, form, metric_name="g", name=None: MetricSharp(alg, form, metric_name=metric_name, name=name),
                    dict(alg="E", form=a1, metric_name="g"), dict(alg="F", form=b1, metric_name="h"), "name"),
    "MappedSection": (lambda m, s, name=None: MappedSection(m, s, name=name),
                      dict(m="Φ", s=u), dict(m="Ψ", s=v), "name"),
    # K-SAG phase 2.5 root 3: the MAP is identity (name, source, target), and
    # tangency is read from it, never passed in (K-60)
    "MappedSection[map]": (lambda m, s, name=None: MappedSection(m, s, name=name),
                           dict(m=section_map("Φ", E, F), s=u), dict(m=section_map("Φ", E, TM)), "name"),
    "Jacobiator": (lambda alg, a, b, c, name=None: Jacobiator(alg, a, b, c, name=name),
                   dict(alg="E", a=u, b=v, c=w2), dict(alg="F", a=v, b=w2, c=u), "name"),
    "Jacobiator[carrier]": (lambda alg, a, b, c, name=None: Jacobiator(alg, a, b, c, name=name),
                            dict(alg=_AE, a=u, b=v, c=w2), dict(alg=_AE_F), "name"),
    "Derivator": (lambda alg, m, a, b, name=None: Derivator(alg, m, a, b, name=name),
                  dict(alg="E", m="Φ", a=u, b=v), dict(alg="F", m="Ψ", a=v, b=u), "name"),
    "Derivator[map]": (lambda alg, m, a, b, name=None: Derivator(alg, m, a, b, name=name),
                       dict(alg=_AE, m=section_map("Φ", E, E), a=u, b=v),
                       # one field at a time, each alternative well formed: Φ: E → E is the
                       # constructor's check (K-SAG F25-4 T5), so the carrier varies by its
                       # anchor and the map by its name
                       dict(alg=_AE_sigma, m=section_map("Ψ", E, E)), "name"),
    "Predator": (lambda alg, m, a, b, name=None: Predator(alg, m, a, b, name=name),
                 dict(alg="E", m="Φ", a=u, b=v), dict(alg="F", m="Ψ", a=v, b=u), "name"),
    # a section map called like the anchor is not the anchor (T2a-S4)
    "Predator[anchor]": (lambda alg, m, a, b, name=None: Predator(alg, m, a, b, name=name),
                         dict(alg=_AE, m=section_map("ρ", E, TM), a=u, b=v), dict(m=_AE.carrier), "name"),
    # the carrier (bundle, anchor) is identity, not only the name
    "AlgebroidBracket[bundle]": (lambda alg, a, b, name=None: AlgebroidBracket(alg, a, b, name=name),
                                 dict(alg=_AE, a=u, b=v), dict(alg=_AE_F), "name"),
    "AlgebroidBracket[anchor]": (lambda alg, a, b, name=None: AlgebroidBracket(alg, a, b, name=name),
                                 dict(alg=_AE, a=u, b=v), dict(alg=_AE_sigma), "name"),
    "AnchoredVF[carrier]": (lambda alg, s, name=None: AnchoredVF(alg, s, name=name),
                            dict(alg=_AE, s=u), dict(alg=_AE_F), "name"),
    "LocalityOperator[carrier]": (lambda alg, form, a, b, name=None: LocalityOperator(alg, form, a, b, name=name),
                                  dict(alg=_AE, form=a1, a=u, b=v), dict(alg=_AE_sigma), "name"),
    "CourantD": (lambda alg, f, name=None: CourantD(alg, f, name=name), dict(alg="E", f=f), dict(alg="F", f=g), "name"),
    "Torsion": (lambda c, X, Y, bundle=None, name=None: Torsion(c, X, Y, bundle=bundle, name=name),
                dict(c="∇", X=X, Y=Y, bundle=TM), dict(c="D", X=Y, Y=X, bundle=E), "name"),
    "Curvature": (lambda c, X, Y, Z, bundle=None, name=None: Curvature(c, X, Y, Z, bundle=bundle, name=name),
                  dict(c="∇", X=X, Y=Y, Z=Z, bundle=TM), dict(c="D", X=Y, Y=X, Z=W, bundle=E), "name"),
    "HamiltonianVF": (lambda pi, f, name=None: HamiltonianVF(pi, f, name=name), dict(pi=P2, f=f), dict(pi=Q2, f=g), "name"),
    "SharpVF": (lambda pi, a, name=None: SharpVF(pi, a, name=name), dict(pi=P2, a=a1), dict(pi=Q2, a=b1), "name"),
    "NambuSharpVF": (lambda pi, om, name=None: NambuSharpVF(pi, om, name=name), dict(pi=P3, om=om2),
                     dict(pi=Q3, om=forms("η", degree=2)[0]), "name"),
    "SymplecticHamiltonianVF": (lambda om, f, name=None: SymplecticHamiltonianVF(om, f, name=name), dict(om=om2, f=f),
                                dict(om=forms("η", degree=2)[0], f=g), "name"),
    "PoissonBracketValue": (lambda pi, a, b: PoissonBracketValue(pi, a, b), dict(pi=P2, a=f, b=g), dict(pi=Q2, a=g, b=f), None),
    "KoszulBracket": (lambda pi, a, b: KoszulBracket(pi, a, b), dict(pi=P2, a=a1, b=b1), dict(pi=Q2, a=b1, b=a1), None),
    "TildeAnholonomyCoefficient": (lambda pi, fr, x, y, z: TildeAnholonomyCoefficient(pi, fr, x, y, z),
                                   dict(pi=P2, fr="e", x="a", y="b", z="c"),
                                   # the alternatives of the two upper labels are other labels: two equal upper
                                   # labels are the value 0, no atom (K-SAG F26 round 10f)
                                   dict(pi=Q2, fr="f", x="p", y="q", z="d"), None),
    # K-SAG F26-T fix round 6 (gate r6 S-1, S-2): a component is (frame, index), not its joined
    # name; an inverse metric records the metric it inverts (fix round 10, item 5 (c): an index label does not
    # start with a digit, so the index that joins to the other frame's name is "a_2", not "1_2")
    "FrameField": (lambda fr, i, bundle=TM: Frame(fr, bundle=bundle).field(i), dict(fr="e", i="a_2", bundle=TM),
                   dict(fr="e_a", i="2", bundle=E), None),
    "CoframeField": (lambda fr, i, bundle=TM: Coframe(fr, bundle=bundle).field(i), dict(fr="e", i="a^2", bundle=TM),
                     dict(fr="e^a", i="2", bundle=E), None),
    "InverseMetric": (lambda g, name: g.inverse(name), dict(g=Metric("g"), name="k"),
                      dict(g=Metric("h"), name="j"), None),
}


def _emetric(owner_decl, u, v):
    from jacopy.central.algebroid import algebroid

    return algebroid("E", E, declare=owner_decl).metric(u, v)


FAMILIES["EMetric"] = (_emetric, dict(owner_decl=(), u=u, v=v), dict(owner_decl=("positive-rank",), u=w2, v=w2), None)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_identity_field_is_identity(family):
    make, base, alts, _ = FAMILIES[family]
    node = make(**base)
    for field, alt in alts.items():
        other = make(**dict(base, **{field: alt}))
        assert other != node, (family, field)
        assert structural_key(other) != structural_key(node), (family, field)


@pytest.mark.parametrize("family", sorted(k for k, row in FAMILIES.items() if row[3]))
def test_display_is_presentation_only(family):
    make, base, _, disp = FAMILIES[family]
    node = make(**base)
    named = make(**dict(base, **{disp: "custom"}))
    assert named == node and hash(named) == hash(node) and structural_key(named) == structural_key(node)
    assert "custom" in repr(named) and "custom" not in repr(node)
    slots = getattr(named, "rewritable_slots", ())
    if slots and not isinstance(named, BracketApply):
        assert repr(named.with_slots(*slots)) == repr(named)


def test_every_parametric_library_family_is_audited():
    # every class the conformance gate knows as parametric (display not
    # identity) or owner-referencing has a row here
    import sys

    sys.path.insert(0, "tests")
    from test_contract_fields import _variants

    from jacopy.core.fields import display_name_is_identity, reference_field_names

    have = {k.split("[")[0] for k in FAMILIES} | {"BracketApply"}
    need = {type(n).__name__ for n in _variants().values()
            if not display_name_is_identity(n) or reference_field_names(n)}
    assert need <= have, sorted(need - have)


@pytest.mark.parametrize("bad", [True, False])
def test_tensor_index_counts_reject_bool(bad):
    # K-SAG gate 2 K-3: a bool is not an index count (True == 1 but its
    # structural key differs, breaking "key equal <=> ==")
    from jacopy.central.objects import Tensor

    with pytest.raises(ValueError):
        Tensor("T", upper=bad, lower=1)
    with pytest.raises(ValueError):
        Tensor("T", upper=1, lower=bad)


# --- K-SAG gate 1: identity fields of section 1.1 not covered by a row above


def _distinct(a, b):
    return a != b and structural_key(a) != structural_key(b)


def _same(a, b):
    return a == b and hash(a) == hash(b) and structural_key(a) == structural_key(b)


def test_lie_derivative_right_leibniz_is_identity_and_op_name_is_not():
    from jacopy.central.calculus.bracket_calculus import BracketCalculus
    from jacopy.central.tangent.exterior import lie_bracket

    kw = dict(anchor=lambda v: v, bracket=lie_bracket, skew=True)
    right = BracketCalculus("Cx", right_leibniz=True, **kw)
    left = BracketCalculus("Cx", right_leibniz=False, **kw)
    assert _distinct(LieDerivative("Cx", X, calculus=right), LieDerivative("Cx", X, calculus=left))
    assert _same(LieDerivative("Cx", X, op_name="L"), LieDerivative("Cx", X, op_name="M"))


def test_derived_bracket_base_acting_on_d_and_lie_derivative_are_identity():
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
    from jacopy.central.tangent.schouten import SchoutenBracket

    class OtherSN(SchoutenBracket):
        pass

    Q = Symbol("Q")

    def db(**kw):
        return BracketApply(DerivedBracket(kw.pop("base", SN), kw.pop("Q", Q), **kw), X, Y)

    assert _distinct(db(degree_Q=1), db(base=OtherSN(), degree_Q=1))
    assert _same(db(degree_Q=1, name="A"), db(degree_Q=1, name="B"))
    k = dict(Q=P2, acting_on=Interior(Z))  # any Derivation: identity is what is tested
    assert _distinct(db(**k), db(Q=P2, acting_on=Interior(W)))
    assert _distinct(db(**k), db(**k, d=ExteriorDerivative("C")))
    assert _distinct(db(**k, d=ExteriorDerivative("C")), db(**k, d=ExteriorDerivative("C2")))

    def lie_a(X):
        return LieDerivative("A", X)

    def lie_b(X):
        return LieDerivative("B", X)

    # a plain function factory is identity by object; it has no structural
    # key, and the order refuses it loudly instead of conflating two
    from jacopy.errors import JacoPyTypeError

    assert db(**k, lie_derivative=lie_a) != db(**k, lie_derivative=lie_b)
    assert db(**k, lie_derivative=lie_a) == db(**k, lie_derivative=lie_a)
    with pytest.raises(JacoPyTypeError, match="opaque"):
        structural_key(db(**k, lie_derivative=lie_a))


def test_multivector_interior_degree_is_identity():
    P = Symbol("P")
    assert _distinct(MultivectorInterior(P, multivector_degree=2), MultivectorInterior(P, multivector_degree=3))
    assert _same(MultivectorInterior(P, multivector_degree=2), MultivectorInterior(P, multivector_degree=2))
