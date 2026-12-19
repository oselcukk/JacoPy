"""Shared world of the root-class contract scans (K-SAG F25-4 lane KS).

``KAPI-KOK-SINIFLARI.md`` names the logic errors behind the false-CLOSED bugs
of the F25G3 gate round (a check present in one copy and missing in its
sibling, two sources of one answer, a zero shortcut that skips the type,
a node not bound to its structure, a sub-proof outside the kernel, a wrong
fallback branch of the type query, an over-read declaration, an unrecorded
user datum). The scans in ``tests/test_contract_root_classes*.py`` look for
each of them across the WHOLE library; this module holds what they share:

* :func:`world` -- typed leaves on TM, on an algebroid E and on a FOREIGN
  algebroid F (the foreign values feed the bundle-fidelity probes);
* :func:`catalogue` -- one well-typed instance of every library node class
  (two-way against the classes the library defines: a new node class
  without an instance here, or an instance of a class that is gone, is red);
* :func:`swap_outcomes` -- every edge of every catalogue node replaced by a
  value of a foreign bundle, of a wrong kind, and by an undefined value
  (``0^(-1)``), and the type query's answer classified;
* :func:`library_modules` / :func:`parsed` -- the library's sources as ASTs
  (the static inventories).

Deterministic: fixed leaves, fixed order, no randomness."""

from __future__ import annotations

import ast
import functools
import importlib
import pathlib
import pkgutil
import sys

import pytest

import jacopy

ROOT = pathlib.Path(jacopy.__file__).parent

#: classes that are bases / internal markers, never a node a caller builds
INTERNAL = frozenset({"_PropertyMarker", "_SlotAtom", "_DirectedAtom", "Atom", "Derivation", "Expr", "_BoundSumToken"})


# --------------------------------------------------------------------- #
# static: the library as ASTs                                            #
# --------------------------------------------------------------------- #


@functools.lru_cache(maxsize=None)
def parsed():
    """``{relative path: ast.Module}`` of every library source file."""
    out = {}
    for f in sorted(ROOT.rglob("*.py")):
        rel = str(f.relative_to(ROOT))
        out[rel] = ast.parse(f.read_text(encoding="utf-8"))
    return out


def classes_defining(method):
    """``{(file, class): ast.FunctionDef}`` of every library class whose body defines ``method``."""
    out = {}
    for rel, tree in parsed().items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for st in node.body:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == method:
                        out[(rel, node.name)] = st
    return out


def functions_named(name):
    """``{(file, qualified name): ast.FunctionDef}`` of every library function or method called ``name``."""
    out = {}
    for rel, tree in parsed().items():
        stack = [(tree, "")]
        while stack:
            node, prefix = stack.pop()
            for st in ast.iter_child_nodes(node):
                if isinstance(st, ast.ClassDef):
                    stack.append((st, prefix + st.name + "."))
                elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if st.name == name:
                        out[(rel, prefix + st.name)] = st
                    stack.append((st, prefix + st.name + "."))
    return out


def call_name(call):
    f = call.func
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def calls_in(fn):
    """the names of every call inside ``fn`` (nested functions included)."""
    return {call_name(n) for n in ast.walk(fn) if isinstance(n, ast.Call)} - {None}


def names_in(fn):
    out = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.keyword) and n.arg:
            out.add(n.arg)
    return out


@functools.lru_cache(maxsize=None)
def library_node_classes():
    """``{class name: class}`` of every library ``Expr`` subclass (internal bases excluded)."""
    pytest.importorskip("sympy")  # walks every module, jacopy.oracle included (sympy extra)
    from jacopy.core.expr import Expr

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)
    seen, out = set(), {}
    stack = [Expr]
    while stack:
        c = stack.pop()
        for s in c.__subclasses__():
            if s in seen:
                continue
            seen.add(s)
            stack.append(s)
            # a library class is one its module really defines (a test's throwaway class may set
            # ``__module__ = "jacopy..."`` to pose as one)
            mod = sys.modules.get(s.__module__)
            if (s.__module__.startswith("jacopy.") and s.__name__ not in INTERNAL
                    and getattr(mod, s.__name__, None) is s):
                out[s.__name__] = s
    return out


# --------------------------------------------------------------------- #
# runtime: a typed world                                                 #
# --------------------------------------------------------------------- #


@functools.lru_cache(maxsize=None)
def world():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, functions, p_vectors, vector_fields
    from jacopy.core.expr import Integer, Power
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.nambu import nambu_structure
    from jacopy.packages.poisson.symplectic import symplectic_structure

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    om, et = forms("om et", degree=1)
    (a2,) = forms("a2", degree=2)
    (P2,) = p_vectors("P2", degree=2)
    E = algebroid("E", Bundle("E"), declare=("lie",))
    u, v, w = E.sections("u v w")
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    F = algebroid("F", Bundle("F"), declare=("lie",))
    (q,) = F.sections("q")
    (nu,) = forms("nu", degree=1, bundle=F.bundle)
    PS = poisson_structure("pi")
    N = nambu_structure("Pi3", p=2)
    SY = symplectic_structure("sw")
    B = BP.BourbakiPreCalculus()
    z, y = B.z_sections("z y")
    (r,) = B.r_sections("r")
    # the structure carries its quintet (lane R, BourbakiAlgebroid): the world's z, y, r are its own
    XE = Xe.exact_bourbaki_context("XE", quintet=B)
    undef = Power(Integer(0), Integer(-1))
    return dict(reg=reg, f=f, g=g, X=X, Y=Y, Z=Z, om=om, et=et, a2=a2, P2=P2, E=E, u=u, v=v, w=w, mu=mu,
                F=F, q=q, nu=nu, PS=PS, N=N, SY=SY, B=B, z=z, y=y, r=r, XE=XE, undef=undef)


def catalogue(W=None):
    """One well-typed instance of every library node class (where the
    library can type it at all), built through the public constructors."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Act
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.brackets.base import BracketApply
    from jacopy.central.algebroid.context import CoboundaryForm, EMetric, LocalityOperator, MetricSharp
    from jacopy.central.algebroid.operators import Derivator, Jacobiator, Predator, section_map
    from jacopy.central.objects import PVector, frame
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.endomorphism import EndoForm, EndoVF
    from jacopy.central.objects.frame import FrameIndex, KroneckerDelta
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.metric import InverseMetric, Metric
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.partial_eval import musical_view
    from jacopy.central.objects.probe import ProbeFunction
    from jacopy.central.objects.tensor import Tensor
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.central.tangent.anholonomy import anholonomy_coefficient
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.schouten import SN
    from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.symmetrize import Antisymmetrization, Symmetrization
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.core.wedge import Wedge
    from jacopy.core.wildcards import SeqWildcard, Wildcard
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.packages.generalized import bourbaki_structure as BS
    from jacopy.packages.generalized.courant_axioms import CourantD
    from jacopy.packages.generalized.general_twist import PsiInvSec, PsiSec, twist_morphism
    from jacopy.packages.metric_affine.frame_components import ConnectionCoefficient, ConnectionForm
    from jacopy.packages.metric_affine.metric import InverseMetricComponent, MetricValue, NonMetricity
    from jacopy.packages.metric_affine.nonmetricity_forms import NonMetricityForm
    from jacopy.packages.metric_affine.torsion_curvature import Curvature, Torsion
    from jacopy.packages.poisson.koszul import KoszulBracket
    from jacopy.packages.poisson.tilde import TildeAnholonomyCoefficient

    W = W or world()
    f, g, X, Y, Z, om, et, a2, P2 = (W[k] for k in "f g X Y Z om et a2 P2".split())
    E, u, v, w, mu, PS, N, SY, z, y, r = (W[k] for k in "E u v w mu PS N SY z y r".split())
    XE = W["XE"]
    fr = frame()
    co = fr.dual()
    phi_E = section_map("Phi", E.bundle, E.bundle)
    return {
        "Symbol": Symbol("s"), "Integer": Integer(-3), "Rational": Rational(1, 3),
        "Neg": Neg(f), "Sum": Sum(f, Neg(g)), "Product": Product(f, X),
        "Power": Power(f, Integer(2)), "Wedge": Wedge(om, et),
        "TensorProduct": TensorProduct(om, et), "HodgeStar": HodgeStar(om, 3),
        "IndexedSum": IndexedSum(Symbol("i"), (0, 1), X),
        "MultiEval": MultiEval(a2, X, Y), "Pairing": Pairing(om, X),
        "PartialEval": musical_view(Metric("g"), X),
        "Symmetrization": Symmetrization(TensorProduct(om, et)),
        "Antisymmetrization": Antisymmetrization(TensorProduct(om, et)),
        "Wildcard": Wildcard("w"), "SeqWildcard": SeqWildcard("ws"),
        "Act": Act(X, f), "Commutator": Commutator(X, Y),
        "LieBracketVF": LieBracketVF(X, Y),
        "BracketApply": BracketApply(SN, X, Y),
        "VectorField": X, "Form": om, "PVector": PVector("R", degree=3),
        "FrameField": fr.field("a"), "CoframeField": co.field("b"),
        "FrameIndex": FrameIndex("a"),
        "KroneckerDelta": KroneckerDelta("a", "b"),
        "AnholonomyCoefficient": anholonomy_coefficient(fr, "c", "a", "b"),
        "Metric": Metric("g"), "InverseMetric": InverseMetric("g"),
        "Tensor": Tensor("T", upper=1, lower=2),
        "Flat": Flat(Metric("g")), "Sharp": Sharp(PS.pi),
        "Interior": Interior(X), "TildeInterior": TildeInterior(om),
        "MultivectorInterior": MultivectorInterior(N.pi),
        "LieDerivative": CARTAN_TM.lie(X),
        "ExteriorDerivative": CARTAN_TM.d,
        "CovariantOp": CovariantOp("∇", X),
        "EndoVF": EndoVF("A", X), "EndoForm": EndoForm("A", om),
        "AlgebroidBracket": E.bracket(u, v), "AnchoredVF": E.anchor(u),
        "CoboundaryForm": CoboundaryForm("E", f, E.bundle),
        "EMetric": EMetric("E", u, v),
        "LocalityOperator": LocalityOperator("E", mu, u, v),
        "MetricSharp": MetricSharp("E", mu),
        "Jacobiator": Jacobiator("E", u, v, w),
        "Derivator": Derivator("E", phi_E, u, v), "Predator": Predator("E", section_map("Rho", E.bundle, X.bundle), u, v),
        "MappedSection": phi_E(u),
        "SharpVF": PS.sharp_vf(om), "HamiltonianVF": PS.hamiltonian(f),
        "PoissonBracketValue": PS.bracket(f, g),
        "KoszulBracket": KoszulBracket(PS.pi, om, et), "NambuSharpVF": N.sharp_vf(a2),
        "SymplecticHamiltonianVF": SY.hamiltonian(f),
        "TildeAnholonomyCoefficient": TildeAnholonomyCoefficient(PS.pi, "e", "a", "b", "c"),
        "MetricValue": MetricValue("g", X, Y),
        "InverseMetricComponent": InverseMetricComponent("g", "e", "a", "b"),
        "NonMetricity": NonMetricity("∇", "g", X, Y, Z),
        "Torsion": Torsion("∇", X, Y), "Curvature": Curvature("∇", X, Y, Z),
        "ConnectionCoefficient": ConnectionCoefficient("∇", "e", "a", "b", "c"),
        "ConnectionForm": ConnectionForm("∇", "e", "a", "b"),
        "NonMetricityForm": NonMetricityForm("∇", "g", "e", "a", "b"),
        "CourantD": CourantD("E", f),
        "BD": BP.BD(r), "BIota": BP.BIota(X, z), "BLieR": BP.BLieR(X, r), "BLieZ": BP.BLieZ(X, z),
        "BSymbol": BP.BSymbol(f, z), "BDop": BS.BDop(XE, BS.BMetric(XE, Xe.ChiSec(XE, z), Xe.ChiSec(XE, y))),
        "BLieRE": BS.BLieRE(XE, Xe.ChiSec(XE, z), BS.BMetric(XE, Xe.ChiSec(XE, z), Xe.ChiSec(XE, y))),
        "BMetric": BS.BMetric(XE, Xe.ChiSec(XE, z), Xe.ChiSec(XE, y)), "BSymbolL": BS.BSymbolL(XE, f, r),
        "ChiSec": Xe.ChiSec(XE, z), "PhiSec": Xe.PhiSec(XE, X), "PsiSec": PsiSec(twist_morphism(E), u),
        "PsiInvSec": PsiInvSec(twist_morphism(E), u),
        "ProbeFunction": ProbeFunction("h"),
        # the engine's placeholder (lane E), built as the abstraction builds it: a 1-form's type and order profile
        "OpaqueOperand": __import__("jacopy.core.opaque_operand", fromlist=["OpaqueOperand"]).OpaqueOperand(
            __import__("jacopy.central.objects.kind", fromlist=["kind_of"]).kind_of(om, W["reg"]),
            __import__("jacopy.central.calculus.scalars", fromlist=["order_profile"]).order_profile(om, W["reg"]), om),
    }


def show(k):
    b = k.bundle
    bn = "" if b is None else "@" + str(getattr(b, "name", b))
    d = "" if k.degree is None or str(k.degree) == "Unknown" else ":" + str(k.degree)
    return f"{k.kind}{bn}{d}"


def _foreign(k, W):
    """a value of the same kind as ``k`` on ANOTHER bundle (None: no such value here)."""
    from jacopy.core.trust import is_tangent_bundle

    if k.kind == "vector":
        return W["q"] if (k.bundle is None or is_tangent_bundle(k.bundle)) else W["X"]
    if k.kind == "form":
        return W["nu"] if (k.bundle is None or is_tangent_bundle(k.bundle)) else W["om"]
    return None


def _wrong(k, W):
    """a value of a known WRONG kind for an edge of kind ``k``."""
    if k.kind in ("vector", "function", "multivector"):
        return W["om"]
    if k.kind in ("form", "tensor"):
        return W["X"]
    return None


def swap_outcomes(W=None, nodes=None):
    """``{(class, edge index or 'all', variant): outcome}`` for every typed
    catalogue node. Variants: ``foreign`` (a value of another bundle),
    ``foreign-all`` (every edge of the node's first edge bundle moved at
    once: ``g(u, v)`` of a TM metric), ``wrong`` (a known wrong kind),
    ``undef`` (``0^(-1)``). Outcome: ``mismatch`` / ``unknown`` / ``same``
    (the node's kind did not change) / the new kind, or ``raise:<type>``."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.fields import edges, rebuild

    W = W or world()
    reg = W["reg"]
    nodes = catalogue(W) if nodes is None else nodes
    out = {}

    def classify(n, k0, new):
        try:
            k1 = kind_of(rebuild(n, new), reg)
        except Exception as ex:  # a constructor refusing the value is a fine answer
            return "raise:" + type(ex).__name__
        if k1.kind in ("mismatch", "unknown"):
            return k1.kind
        return "same" if show(k1) == show(k0) else show(k1)

    for name, n in sorted(nodes.items()):
        k0 = kind_of(n, reg)
        es = tuple(edges(n))
        if not es or not k0.known:
            continue
        kinds = [kind_of(e, reg) for e in es]
        for i, ke in enumerate(kinds):
            for variant, val in (("foreign", _foreign(ke, W)), ("wrong", _wrong(ke, W)), ("undef", W["undef"])):
                if val is None:
                    continue
                out[(name, i, variant)] = classify(n, k0, tuple(val if j == i else x for j, x in enumerate(es)))
        first = next((ke for ke in kinds if ke.kind in ("vector", "form") and ke.bundle is not None), None)
        if first is not None:
            group = [i for i, ke in enumerate(kinds) if ke.kind == first.kind and show(ke) == show(first)]
            if len(group) > 1:
                val = _foreign(first, W)
                out[(name, "all", "foreign-all")] = classify(
                    n, k0, tuple(val if j in group else x for j, x in enumerate(es)))
    return out


def suspicious(outcomes):
    """the swap outcomes that type an ill-typed node: a foreign-bundle edge
    that left the kind unchanged, a wrong-kind edge that is not a mismatch,
    an undefined edge that still has a known kind."""
    bad = {}
    for key, o in outcomes.items():
        variant = key[2]
        if variant in ("foreign", "foreign-all") and o == "same":
            bad[key] = o
        elif variant == "wrong" and o not in ("mismatch", "unknown") and not o.startswith("raise:"):
            bad[key] = o
        elif variant == "undef" and o not in ("mismatch", "unknown") and not o.startswith("raise:"):
            bad[key] = o
    return bad


# --------------------------------------------------------------------- #
# KS-2: one sign source (sort_product's Koszul swap vs THE type query)    #
# --------------------------------------------------------------------- #


def sign_disagreements():
    """``{(node, partner): what}`` for every swap of a typed FORM of the
    typing-totality sweep (depth 2) past a declared 1-, 2- or k-form where
    sort_product's Koszul exponent (from ``degree_of``) differs from the
    product of THE type query's exterior degrees, or the sorter refuses a
    factor the type query grades. A typed zero (``a·ι_X f``) lies in every
    degree and is not compared."""
    import _typing_totality as tt

    from jacopy.algorithms.sort_product import _swap_behavior
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.symbolic_degree import Degree
    from jacopy.errors import UngradedFactorError

    nodes = {}
    out, W = tt.sweep(2, nodes)
    reg = W["reg"]
    partners = (("a", W["a"]), ("b", W["b"]), ("h", W["h"]))
    bad = {}
    for name in sorted(nodes):
        if out.get(name) != "form":
            continue
        e = nodes[name]
        ke = kind_of(e, reg)
        if ke.zero or not isinstance(ke.degree, Degree):
            continue
        for pn, p in partners:
            try:
                can, s = _swap_behavior(e, p, reg)
            except UngradedFactorError:
                bad[(name, pn)] = "refused"
                continue
            if not can:
                continue
            want = ke.degree * kind_of(p, reg).degree
            ps, pw = s.parity(), want.parity()
            if (ps != pw) if (ps is not None and pw is not None) else (s != want):
                bad[(name, pn)] = "sign"
    return bad
