"""The typing-totality generator (K-SAG F25-T4): every building block that
:func:`jacopy.central.objects.kind.kind_of` recognises, applied to typed leaves,
at depth 1 and 2.

THE principle (lead decision 2026-10-29): when the inputs have a type, the
result has one -- a definite kind, or ``mismatch`` when it is not well typed.
``unknown`` is allowed for two reasons only:

* ``bare-symbol``: an undeclared leaf (a plain :class:`Symbol`) somewhere in it;
* ``undeclared-structure``: a caller's structure (an operator, a bracket, a
  calculus) that does not declare the kind / degree of its output.

The generator is deterministic: leaves and constructors in a fixed order, a
node named by its constructor path (``"d(iX(h))"``)."""

from __future__ import annotations

import collections


def _world():
    from jacopy.algebra.commutator import Commutator  # noqa: F401
    from jacopy.algebra.derivation import Derivation
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.objects import Bundle, forms, functions, metric, p_vectors, tensors, vector_fields
    from jacopy.central.objects.connection import connection
    from jacopy.core.expr import Symbol
    from jacopy.core.registry import PropertyRegistry
    from jacopy.core.symbolic_degree import Degree
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_calculus

    k = Degree.var("k")
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    (b,) = forms("b", degree=2)
    (h,) = forms("h", degree=k)
    (P,) = p_vectors("P", degree=2)
    (Q,) = p_vectors("Q", degree=k)
    (T,) = tensors("T", upper=1, lower=1)
    (S,) = tensors("S", upper=0, lower=2)
    g = metric("g")
    nabla = connection("nabla")
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    PS = poisson_structure("pi")
    tilde = tilde_calculus(PS)
    calcE = algebroid_calculus(E)

    class UserOp(Derivation):
        """A caller's operator that declares no output degree."""

        def __init__(self):
            super().__init__("D")

    w = Symbol("s")  # an undeclared leaf
    leaves = {
        "f": f, "X": X, "a": a, "b": b, "h": h, "P": P, "Q": Q, "T": T, "S": S,
        "u": u, "mu": mu, "s": w,
    }
    return dict(reg=reg, f=f, X=X, Y=Y, a=a, b=b, h=h, P=P, Q=Q, T=T, S=S, g=g, nabla=nabla, E=E, u=u,
                mu=mu, PS=PS, tilde=tilde, calcE=calcE, UserOp=UserOp, leaves=leaves, k=k)


def constructors(W):
    """``(name, build)`` pairs: ``build(e)`` makes the node of that block with
    ``e`` in its (first) operand slot."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Act
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.partial_eval import PartialEval
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.central.objects.frame import FrameIndex
    from jacopy.brackets.base import BracketApply
    from jacopy.central.tangent.exterior import CARTAN_TM, d
    from jacopy.central.tangent.schouten import SN
    from jacopy.core.expr import Integer, Neg, Power, Product, Sum
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.symbolic_degree import Degree
    from jacopy.core.symmetrize import Antisymmetrization, Symmetrization
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.core.wedge import Wedge

    X, Y, f, a, P, g, u = W["X"], W["Y"], W["f"], W["a"], W["P"], W["g"], W["u"]
    tilde, calcE, nabla, UserOp = W["tilde"], W["calcE"], W["nabla"], W["UserOp"]
    i = FrameIndex("i")
    return (
        ("d", lambda e: d(e)),
        ("iX", lambda e: Act(Interior(X), e)),
        ("iP", lambda e: Act(MultivectorInterior(P), e)),
        ("X()", lambda e: Act(X, e)),
        ("ev1", lambda e: MultiEval(e, Y)),
        ("ev2", lambda e: MultiEval(e, X, Y)),
        ("pair", lambda e: Pairing(e, Y)),
        ("pe", lambda e: PartialEval(e, 2, {0: Y})),
        ("flat", lambda e: Act(Flat(g), e)),
        ("sharp", lambda e: Act(Sharp(P), e)),
        ("star", lambda e: HodgeStar(e, Degree.var("n"), metric=g)),
        ("alt", lambda e: Antisymmetrization(e)),
        ("sym", lambda e: Symmetrization(e)),
        ("f*", lambda e: Product(f, e)),
        ("*f", lambda e: Product(e, f)),
        ("a*", lambda e: Product(a, e)),
        ("*a", lambda e: Product(e, a)),
        ("*u", lambda e: Product(e, u)),
        ("iX*", lambda e: Product(Interior(X), e)),
        ("*iX", lambda e: Product(e, Interior(X))),
        ("neg", lambda e: Neg(e)),
        ("+", lambda e: Sum(e, e)),
        ("+b", lambda e: Sum(e, W["b"])),
        ("+X", lambda e: Sum(e, X)),
        ("+f", lambda e: Sum(e, f)),
        ("+S", lambda e: Sum(e, W["S"])),
        ("^a", lambda e: Wedge(e, a)),
        ("(x)a", lambda e: TensorProduct(e, a)),
        ("pow2", lambda e: Power(e, Integer(2))),
        ("Sum_i", lambda e: IndexedSum(i, "n", e)),
        ("[X,]", lambda e: LieBracketVF(X, e)),
        ("[X,]c", lambda e: Commutator(X, e)),
        ("[,P]SN", lambda e: BracketApply(SN, e, P)),
        ("LX", lambda e: Act(CARTAN_TM.lie(X), e)),
        ("nX", lambda e: Act(nabla.op(X), e)),
        ("dt", lambda e: Act(tilde.d, e)),
        ("Lt", lambda e: Act(tilde.lie(a), e)),
        ("it", lambda e: Act(TildeInterior(a), e)),
        ("dE", lambda e: Act(calcE.d, e)),
        ("LE", lambda e: Act(calcE.lie(u), e)),
        ("D()", lambda e: Act(UserOp(), e)),
    )


def sweep(depth: int = 2, nodes=None, leaves=None):
    """``{name: kind}`` for every node of the sweep up to ``depth`` (a node that
    cannot be constructed -- the constructor refuses it -- is recorded as
    ``"refused"``; a ``kind_of`` that raises as ``"RAISE <type>"``). ``nodes``:
    a dict that receives ``{name: node}``."""
    from jacopy.central.objects.kind import kind_of

    W = _world()
    reg = W["reg"]
    ctors = constructors(W)
    out = {}
    level = dict(W["leaves"] if leaves is None else leaves(W))
    for _ in range(depth):
        nxt = {}
        for nm, e in level.items():
            for cn, mk in ctors:
                tag = f"{cn}({nm})"
                try:
                    x = mk(e)
                except Exception:  # noqa: BLE001 - a refused construction is a recorded outcome
                    out[tag] = "refused"
                    continue
                if nodes is not None:
                    nodes[tag] = x
                try:
                    kk = kind_of(x, reg).kind
                except Exception as exc:  # noqa: BLE001 - recorded, never hidden
                    out[tag] = "RAISE " + type(exc).__name__
                    continue
                out[tag] = kk
                if kk not in ("mismatch", "unknown"):
                    nxt[tag] = x
        level = nxt
    return out, W


def reason_of(node, W) -> str:
    """WHY ``node`` may be of unknown kind: ``"bare-symbol"`` (an undeclared
    plain Symbol leaf in it), ``"undeclared-structure"`` (the caller's operator
    that declares no output degree), ``"no-identity"`` (a structure node built
    from a bare name: it records no bundle, so no slot of a named or tangent
    bundle is shown to take it -- K-SAG F25-5), or ``""`` (no allowed reason)."""
    from jacopy.core.expr import Expr, Symbol
    from jacopy.core.fields import edges

    stack, seen, found = [node], set(), set()
    while stack:
        n = stack.pop()
        if not isinstance(n, Expr) or id(n) in seen:
            continue
        seen.add(id(n))
        if type(n) is Symbol and W["reg"] is not None and not tuple(W["reg"].all_for(n)):
            found.add("bare-symbol")
        if isinstance(n, W["UserOp"]):
            found.add("undeclared-structure")
        if isinstance(getattr(n, "_algebroid_name", None), str) and getattr(n, "_carrier", None) is None:
            found.add("no-identity")
        stack.extend(edges(n))
        op = getattr(n, "op", None)
        if isinstance(op, Expr):
            stack.append(op)
    if "bare-symbol" in found:
        return "bare-symbol"
    if "undeclared-structure" in found:
        return "undeclared-structure"
    return "no-identity" if found else ""


def coverage_leaves(W):
    """The typed values of every class THE typing dispatches on, or that types
    itself through a library ``value_kind`` hook, beyond the sweep's leaves
    (K-SAG F25-4 T5, F25G3 T1 K-2 / R-15): swept at depth 1 (each building
    block on each of them), so the sweep's coverage is checked two-way
    (:func:`dispatch_classes`)."""
    from jacopy.central.algebroid.operators import Derivator, MappedSection, Predator, section_map
    from jacopy.central.objects.bundle import TM
    from jacopy.central.objects.endomorphism import EndoForm, EndoVF
    from jacopy.central.objects.metric import InverseMetric
    from jacopy.core.expr import Integer, Product, Rational, Sum
    from jacopy.core.symmetrize import Antisymmetrization
    from jacopy.packages.generalized.courant_axioms import CourantD
    from jacopy.packages.metric_affine.metric import MetricValue, NonMetricity
    from jacopy.packages.metric_affine.torsion_curvature import Curvature, Torsion
    from jacopy.packages.poisson.core import HamiltonianVF, PoissonBracketValue, SharpVF
    from jacopy.packages.poisson.koszul_forms import KoszulBracket
    from jacopy.packages.poisson.nambu import NambuSharpVF
    from jacopy.packages.poisson.symplectic import SymplecticHamiltonianVF
    from jacopy.central.objects import PVector

    X, Y, f, a, b, P, u, E, g, mu = (W[n] for n in ("X", "Y", "f", "a", "b", "P", "u", "E", "g", "mu"))
    P3 = PVector("Pi3", degree=3)
    return {
        "g": g, "ginv": InverseMetric("g"), "q": Rational(1, 2), "mX": EndoVF("m", X), "ma": EndoForm("m", a),
        "au+bu": Sum(Product(a, u), Product(b, u)),  # an inhomogeneous E-valued form (F25G3 K4 M-1)
        "mu(au+cu)": Product(mu, Sum(Product(a, u), Product(b, u))),  # two bases (F25G3 K4 S-1)
        "0u+X": Sum(Product(Integer(0), u), X),  # a zero of another bundle (F25G3 K3 S-1)
        "alt": Antisymmetrization(b),
        "Psh": SharpVF(P, a), "Ham": HamiltonianVF(P, f), "PB": PoissonBracketValue(P, f, f),
        "KB": KoszulBracket(P, a, a), "NS": NambuSharpVF(P3, b), "SH": SymplecticHamiltonianVF(b, f),
        "gXY": MetricValue("g", X, Y), "Q": NonMetricity("n", "g", X, Y, Y), "Tor": Torsion("n", X, Y),
        "Cur": Curvature("n", X, Y, X), "Der": Derivator(E, section_map("Phi", E.bundle, E.bundle), u, u),
        "Pred": Predator(E, section_map("Psi", E.bundle, TM), u, u), "Map": MappedSection(section_map("Phi", E.bundle, TM), u),
        "CD": CourantD("E", f),
        # the engine's placeholder (lane E), one per phase-1 kind (a function, a 1-form, a 2-vector, a TM vector,
        # an E-section and an E-valued 1-form: the bundle carried as is), typed by the kind it carries
        **{f"opq_{n}": __import__("jacopy.core.opaque_operand", fromlist=["OpaqueOperand"]).OpaqueOperand(
            __import__("jacopy.central.objects.kind", fromlist=["kind_of"]).kind_of(v, W["reg"]),
            __import__("jacopy.central.calculus.scalars", fromlist=["order_profile"]).order_profile(v, W["reg"]), v)
           for n, v in (("f", f), ("a", a), ("P", P), ("X", X), ("u", u), ("mu", mu))},
    }


def dispatch_classes():
    """The classes :func:`jacopy.central.objects.kind._kind_of_impl` dispatches
    on (``isinstance`` / ``type(...) is``, read from its source) and the library
    classes that define a ``value_kind`` hook."""
    import ast
    import importlib
    import inspect
    import pkgutil

    import jacopy
    from jacopy.central.objects import kind as K
    from jacopy.core.expr import Expr

    tree = ast.parse(inspect.getsource(K._kind_of_impl))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "isinstance":
            a = n.args[1]
            names |= {x.id for x in (a.elts if isinstance(a, ast.Tuple) else [a]) if isinstance(x, ast.Name)}
        if isinstance(n, ast.Compare) and isinstance(n.left, ast.Call) and getattr(n.left.func, "id", None) == "type":
            names |= {c.id for c in n.comparators if isinstance(c, ast.Name)}
    hooks = set()
    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        try:
            mod = importlib.import_module(m.name)
        except Exception:  # noqa: BLE001 - an optional module that does not import holds no class here
            continue
        for _, c in inspect.getmembers(mod, inspect.isclass):
            if c.__module__ == mod.__name__ and issubclass(c, Expr) and "value_kind" in vars(c):
                hooks.add(c)
    return names, hooks


def summary(out):
    return collections.Counter(out.values())
