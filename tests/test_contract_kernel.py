"""Contract: the derivation kernel's records and the extensionality
preconditions (jacopy.proof.kernel).

* InferenceRecord: kernel-only construction, closed name set, identity
  attachment — every copy / pickle / subclass of a step carries none;
* GenericProbe: the probe TABLE (constants, composites, wrappers,
  occurrence in the claim, name collisions, registry facts, wrong
  kind / bundle) for function and section probes; fresh probes write no
  registry; certificates are unforgeable and re-checkable in a citing
  registry;
* the structural vector-field allowlist and the strip preconditions."""

from __future__ import annotations

import copy
import gc
import pickle

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, Form, forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.probe import ProbeFunction
from jacopy.core.expr import Integer, Neg, Product, Rational, Sum, Symbol
from jacopy.core.properties import Closed, Graded, NonDegenerate, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import NonGenericProbeError
from jacopy.proof.kernel import (
    INFERENCE_NAMES,
    GenericProbe,
    InferenceRecord,
    fresh_generic_function,
    fresh_generic_section,
    function_extensionality_conditions,
    inference_of,
    is_inference,
    is_tangent_vector_field,
    nondegeneracy_conditions,
    nondegeneracy_source,
    recheck,
    require_generic_function,
    require_generic_section,
)
from jacopy.proof.kernel import record as R
from jacopy.proof.step import ProofStep, is_minted

x, y = Symbol("x"), Symbol("y")


# --------------------------------------------------------------------- #
# inference records                                                      #
# --------------------------------------------------------------------- #


def test_records_are_kernel_only():
    with pytest.raises(TypeError):
        InferenceRecord("trans", (), ())
    with pytest.raises(ValueError):
        R._make_record("by-hand")  # not in the closed set
    with pytest.raises(TypeError):
        R._make_record("trans", premises=("a step",))
    assert {"trans", "lin", "function_extensionality", "nondegeneracy", "instantiate"} <= INFERENCE_NAMES


def test_attachment_is_by_identity_and_copies_carry_nothing():
    leg = R._infer(x, y, "normalize")
    step = R._infer(x, y, "trans", params={"via": y}, premises=[leg])
    rec = inference_of(step)
    assert rec.name == "trans" and rec.params == {"via": y} and rec.premises == (leg,)
    assert is_minted(step) and is_inference(step) and step.children == (leg,)
    for clone in (copy.copy(step), copy.deepcopy(step)):
        assert inference_of(clone) is None and not is_minted(clone)
    hand = ProofStep(x, y, "trans")  # same metadata, built by hand
    assert inference_of(hand) is None
    with pytest.raises(TypeError):
        pickle.dumps(rec)
    with pytest.raises(TypeError):
        copy.deepcopy(rec)
    with pytest.raises(AttributeError):
        rec._name = "lin"

    class Sub(ProofStep):
        pass

    with pytest.raises(TypeError):
        R._attach(Sub(x, y, "trans"), rec)


def test_a_dead_steps_record_is_forgotten():
    step = R._infer(x, y, "refl")
    k = id(step)
    del step
    gc.collect()
    assert k not in R._INFERENCES


# --------------------------------------------------------------------- #
# generic function probes                                                #
# --------------------------------------------------------------------- #

reg = PropertyRegistry()
f, g = functions("f g", registry=reg)
c = Symbol("c")
reg.declare(c, Scalar())
k = Symbol("k")
reg.declare(k, Graded(0))
reg.declare(k, Closed())
X, Y, U = vector_fields("X Y U")
(om,) = forms("ω", degree=1)
claim = Act(X, f) + Act(Y, f)

FUNCTION_PROBES = [
    # (label, probe, generic?)
    ("declared function", g, True),
    ("fresh probe", ProbeFunction("hp"), True),
    # another object under a declared name: the name is the registry's (merge F25-5, lanes O and P4)
    ("a declared name, another object", ProbeFunction("c"), False),
    ("integer", Integer(7), False),
    ("rational", Rational(2, 3), False),
    ("g - g (composite)", Sum(g, Neg(g)), False),
    ("g*f (composite)", Product(g, f), False),
    ("wrapped Neg(Neg(g))", Neg(Neg(g)), False),
    ("declared Scalar", c, False),
    ("occurs in the claim", f, False),
    ("name collision", ProbeFunction("f"), False),
    ("undeclared symbol", Symbol("q"), False),
    ("extra property", k, False),
    ("a vector field", U, False),
    ("a 1-form", om, False),
    ("a 0-form called like a claim field", Form("X", degree=0), False),
]


@pytest.mark.parametrize("label,probe,ok", FUNCTION_PROBES, ids=[t[0] for t in FUNCTION_PROBES])
def test_function_probe_table(label, probe, ok):
    if ok:
        cert = require_generic_function(probe, avoid=(claim,), registry=reg)
        assert type(cert) is GenericProbe and cert.atom == probe and cert.sort == "function"
    else:
        with pytest.raises(NonGenericProbeError) as e:
            require_generic_function(probe, avoid=(claim,), registry=reg)
        assert e.value.reasons and e.value.probe == probe


def test_fresh_probes_write_no_registry_and_are_deterministic():
    before = len(reg)
    a = fresh_generic_function(avoid=(claim, ProbeFunction("f1")), registry=reg)
    b = fresh_generic_function(avoid=(claim, ProbeFunction("f1")), registry=reg)
    assert len(reg) == before
    assert a.atom == b.atom and a.atom.name not in {"f", "f1"}
    assert isinstance(a.atom, ProbeFunction)


def test_certificates_are_unforgeable_and_rechecked_in_a_citing_context():
    cert = require_generic_function(g, avoid=(claim,), registry=reg)
    with pytest.raises(TypeError):
        GenericProbe(g, "function", None, frozenset(), ())
    with pytest.raises(TypeError):
        copy.copy(cert)
    with pytest.raises(TypeError):
        pickle.dumps(cert)
    assert recheck(cert, avoid=(claim,), registry=reg) == ()
    other = PropertyRegistry()
    other.declare(g, Scalar())  # the citing context says g is a constant
    assert recheck(cert, avoid=(claim,), registry=other)
    assert recheck("not a certificate", avoid=()) == ("not a GenericProbe certificate",)
    assert recheck(cert, avoid=(Act(X, g),), registry=reg)  # g now occurs in the claim


# --------------------------------------------------------------------- #
# generic section probes                                                 #
# --------------------------------------------------------------------- #

E = algebroid("E", Bundle("E"))
F = algebroid("F", Bundle("F"))
u, v = E.sections("u v")
(p,) = F.sections("p")
(w,) = E.sections("w")
sclaim = E.bracket(u, v)


@pytest.mark.parametrize(
    "label,probe,ok",
    [
        ("own fresh section", w, True),
        ("operand of the claim", u, False),
        ("section of another bundle", p, False),
        ("TM vector field", X, False),
        ("zero", Integer(0), False),
        ("composite", u + w, False),
    ],
)
def test_section_probe_table(label, probe, ok):
    if ok:
        assert require_generic_section(probe, bundle=E.bundle, avoid=(sclaim,)).sort == "section"
    else:
        with pytest.raises(NonGenericProbeError):
            require_generic_section(probe, bundle=E.bundle, avoid=(sclaim,))


def test_fresh_section_avoids_the_claim():
    cert = fresh_generic_section(bundle=E.bundle, avoid=(sclaim, w))
    assert cert.atom.bundle == E.bundle and cert.atom.name not in {"u", "v", "w"}


# --------------------------------------------------------------------- #
# what may be stripped                                                   #
# --------------------------------------------------------------------- #


def test_vector_field_allowlist():
    # f·X with f a certified function IS a vector field (C∞(M)-module; gate 3 K-2);
    # a form, an untyped symbol or a second field as "coefficient" is not
    yes = [X, Neg(X), X + Y, Product(Integer(2), X), LieBracketVF(X, Y), Product(c, X), Product(f, X)]
    no = [u, Interior(X), om, Product(om, X), Product(Symbol("q"), X), Act(X, Y), Symbol("V"), Product(Integer(2), X, Y)]
    for V in yes:
        assert is_tangent_vector_field(V, reg), V
    for V in no:
        assert not is_tangent_vector_field(V, reg), V
    assert not is_tangent_vector_field(Product(c, X))  # c is a constant only by the registry


def test_function_extensionality_preconditions():
    cert = fresh_generic_function(avoid=(X, Y))
    assert function_extensionality_conditions(X - Y, cert) == ()
    assert function_extensionality_conditions(Interior(X), cert)  # not a vector field
    assert function_extensionality_conditions(X, "a string")  # no certificate
    assert function_extensionality_conditions(X + Act(X, cert.atom) * Y, cert)  # probe occurs in V
    scert = fresh_generic_section(bundle=E.bundle, avoid=(u,))
    assert function_extensionality_conditions(X, scert)  # a section probe is not a function probe


class _Pair(Symbol):
    """A pairing head that is non-degenerate by definition."""

    __slots__ = ()
    definitionally_nondegenerate = True


def test_nondegeneracy_needs_a_source():
    gpair = Symbol("g_E")
    assert nondegeneracy_source(gpair) is None
    r = PropertyRegistry()
    r.declare(gpair, NonDegenerate())
    assert "declared" in nondegeneracy_source(gpair, r)
    # a CALLER's class attribute grants nothing (it would be an unrecorded assumption)
    assert nondegeneracy_source(_Pair("⟨,⟩")) is None
    E_ = algebroid("Ed", Bundle("Ed"))
    (s1, s2) = E_.sections("s1 s2")
    assert "definition" in nondegeneracy_source(E_.metric(s1, s2))  # the library E-metric [MC Def 3.1]
    cert = fresh_generic_section(bundle=E.bundle, avoid=(u,))
    assert nondegeneracy_conditions(gpair, cert, bundle=E.bundle, avoid=(u,), registry=r) == ()
    assert nondegeneracy_conditions(gpair, cert, bundle=E.bundle, avoid=(u,))  # undeclared
    assert nondegeneracy_conditions(gpair, cert, bundle=F.bundle, avoid=(u,), registry=r)  # wrong bundle
    assert nondegeneracy_conditions(gpair, cert, bundle=E.bundle, avoid=(cert.atom,), registry=r)  # occurs


# --------------------------------------------------------------------- #
# generic pairing-factor cancellation (audit M3 / V2, item S-5)         #
# --------------------------------------------------------------------- #

from jacopy.core.expr import Power  # noqa: E402
from jacopy.proof.kernel import generic_pairing_factor_cancel_conditions as cancel  # noqa: E402
from jacopy.proof.kernel.extensionality import POSITIVE_RANK, polynomial_in  # noqa: E402

Er = algebroid("Er", Bundle("Er"), declare=(POSITIVE_RANK,))
Er0 = algebroid("Er", Bundle("Er"))  # same name, rank ≥ 1 NOT declared
xs, ys, zs = Er.sections("x y z")
(hf,) = functions("h", registry=reg)
theta = (f, hf, zs)  # the claim's other parameters
cx = require_generic_section(xs, bundle=Er.bundle, avoid=theta)
cy = require_generic_section(ys, bundle=Er.bundle, avoid=theta)

# the three Uchino site shapes (courant_axioms.py :1006, :1145, :1416)
SITE_Z = {
    "2.1(ii): Z free of x, y": Act(Er.anchor(zs), hf),
    "2.2: Z linear in y (metric + anchor slots)": Integer(4) * Er.metric(zs, ys) + Neg(Integer(2) * Act(Er.anchor(ys), f)),
    "Rem 2.1: section-valued Z free of x, y": zs + Neg(f * zs),
}


@pytest.mark.parametrize("label", sorted(SITE_Z))
def test_cancellation_is_admitted_at_the_three_sites(label):
    assert cancel(Er.metric(xs, ys), SITE_Z[label], owner=Er, certificates=(cx, cy), avoid=theta) == ()


def test_u_equals_v_and_either_slot_order():
    assert cancel(Er.metric(xs, xs), SITE_Z["2.1(ii): Z free of x, y"], owner=Er, certificates=(cx,), avoid=theta) == ()
    assert cancel(Er.metric(ys, xs), SITE_Z["2.2: Z linear in y (metric + anchor slots)"], owner=Er, certificates=(cy, cx), avoid=theta) == ()


def test_counterexample_1_the_factor_is_not_a_pairing():
    # E = M × V, bracket = ρ = D = 0 is a Courant model where ρ(x)(f) ≡ 0: no such factor cancels
    Z = Integer(1)
    for factor in (Act(Er.anchor(xs), f), Er.metric(Er.bracket(xs, ys), zs), f, Integer(3), Neg(Er.metric(xs, ys))):
        assert cancel(factor, Z, owner=Er, certificates=(cx, cy), avoid=theta), factor


def test_counterexample_2_rank_zero_is_not_excluded_without_the_declaration():
    # on the rank-0 bundle every ⟨x, y⟩·Z = 0 holds vacuously
    reasons = cancel(Er0.metric(xs, ys), Integer(1), owner=Er0, certificates=(cx, cy), avoid=theta)
    assert any("positive-rank" in r for r in reasons)


def test_counterexample_3_non_generic_sections():
    (p_other,) = algebroid("F", Bundle("F")).sections("p")
    Z = Integer(1)
    # not certified at all
    assert cancel(Er.metric(xs, zs), Z, owner=Er, certificates=(cx,), avoid=theta)
    # certified for another claim: z is one of the claim's parameters
    assert cancel(Er.metric(xs, ys), Z, owner=Er, certificates=(cx, cy), avoid=theta + (ys,))
    # the citing registry says something about y
    r = PropertyRegistry()
    r.declare(ys, NonDegenerate())  # Closed on a section is refused since K-SAG F26-T T0.0 (only a form is closed)
    assert cancel(Er.metric(xs, ys), Z, owner=Er, certificates=(cx, cy), avoid=theta, registry=r)
    # sections of another bundle / composites / zero cannot be certified
    for bad in (p_other, xs + zs, Integer(0), X):
        with pytest.raises(NonGenericProbeError):
            require_generic_section(bad, bundle=Er.bundle, avoid=theta)
    # a forged certificate
    assert cancel(Er.metric(xs, ys), Z, owner=Er, certificates=("cert", cy), avoid=theta)


def test_remainder_must_be_real_polynomial_in_the_probes():
    m = Er.metric(xs, ys)
    assert polynomial_in(Er.metric(zs, ys) * Er.metric(xs, zs), (xs, ys))
    assert not polynomial_in(Power(Er.metric(zs, ys), Integer(-1)), (xs, ys))  # 1/⟨z, y⟩
    from jacopy.algebra.commutator import Commutator

    assert not polynomial_in(Commutator(ys, zs), (xs, ys))  # an unlisted node
    assert polynomial_in(Commutator(zs, zs), (xs, ys))  # no occurrence: unconstrained
    assert cancel(m, Power(Er.metric(zs, ys), Integer(-1)), owner=Er, certificates=(cx, cy), avoid=theta)


def test_wrappers_and_renaming():
    m = Er.metric(xs, ys)
    Z = SITE_Z["2.2: Z linear in y (metric + anchor slots)"]
    # wrapped factors are not the pairing itself
    for wrapped in (Neg(Neg(m)), Product(Integer(1), m), Sum(m, Integer(0))):
        assert cancel(wrapped, Z, owner=Er, certificates=(cx, cy), avoid=theta), wrapped
    # a pairing slot holding a composite is not a generic atom
    assert cancel(Er.metric(xs + zs, ys), Z, owner=Er, certificates=(cx, cy), avoid=theta)
    # renaming the probes changes nothing
    a, b = Er.sections("a b")
    ca = require_generic_section(a, bundle=Er.bundle, avoid=theta)
    cb = require_generic_section(b, bundle=Er.bundle, avoid=theta)
    Zr = Integer(4) * Er.metric(zs, b) + Neg(Integer(2) * Act(Er.anchor(b), f))
    assert cancel(Er.metric(a, b), Zr, owner=Er, certificates=(cb, ca), avoid=theta) == ()
    # the factor of another algebroid (same section atoms) does not cancel here
    Eother = algebroid("G", Bundle("Er"), declare=(POSITIVE_RANK,))
    assert cancel(Eother.metric(xs, ys), Z, owner=Er, certificates=(cx, cy), avoid=theta)
