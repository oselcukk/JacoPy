"""K-SAG F26 B03: the tilde engine of a structure that declares the FI cites the pairing swap itself.

The paper suite asks ``Π(dι_{Πη}ω) + Π(dι_{Πω}η) = 0`` (the Lambda^p slot under the fundamental identity)
of ``nambu_tilde_engine(N, reg, declare_fi=True)`` directly, with ``ExpandAndSimplify``. Since the hand-stamped
swap rule was removed (MEK-instance fix 1) only the builders cited the derived swap record (they retry on the
residual), so the direct use was left with the residual. The contract: the engine of a structure declaring the
FI carries a rule that cites, at each swap site, the record DERIVED there from that declaration; the chain
names the record, the requirements name the FI declaration alone, every record replays. Without the
declaration, with the wrong sign, with one term, with another structure's sharp, with the declaration on
another structure or with forms of the wrong degree, nothing closes.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry

#: three name sets; the last one meaningless (no verdict may rest on a symbol name)
NAMINGS = [("omega eta", "h"), ("alpha beta", "g"), ("zq7 kx", "w9")]
FI_NAME = "declared FI (bracket morphism): [Πω, Πη] = Π[ω,η]_Kos"


def _setup(p, names, *, declare=True, degree=None, pi="Π"):
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    (h,) = functions(names[1], registry=reg)
    a, b = forms(names[0], degree=p if degree is None else degree)
    N = nambu_structure(pi, p=p)
    if declare:
        N = N.with_declarations("fundamental-identity")
    return reg, h, a, b, N


def _term(N, x, y):
    """``Π(d ι_{Πx} y)``."""
    return N.sharp_vf(d(Act(Interior(N.sharp_vf(x)), y)))


def _prove(expr, h, reg, engine):
    from jacopy.proof.result import prove
    from jacopy.proof.strategies import ExpandAndSimplify

    return prove(Act(expr, h), Integer(0), method=ExpandAndSimplify(), registry=reg, engine=engine,
                 max_steps=600000)


def _engine(N, reg, **kw):
    from jacopy.packages.drinfeld.tilde_calculus import nambu_tilde_engine

    return nambu_tilde_engine(N, reg, **kw)


def _all_steps(steps):
    for s in steps:
        yield s
        yield from _all_steps(list(s.children))


@pytest.mark.parametrize("names", NAMINGS)
@pytest.mark.parametrize("p", [2, 3])
def test_the_suite_engine_closes_the_pairing_swap_on_the_derived_record(p, names):
    from jacopy.packages.drinfeld.tilde_calculus import FIPairingSwapConsequence
    from jacopy.proof.replay import unaccountable_steps
    from jacopy.proof.theorems import Theorem

    reg, h, a, b, N = _setup(p, names, declare=False)
    swap = Sum(_term(N, b, a), _term(N, a, b))
    r = _prove(swap, h, reg, _engine(N, reg, declare_fi=True))
    assert r.status == "CLOSED", r.reason
    declared = [x.name for x in r.requires if getattr(x, "kind", None) == "declared"]
    assert declared == [FI_NAME]
    assert not any(getattr(x, "kind", None) in ("legacy", "hypothesis", "caller") for x in r.requires)
    steps = list(r.chain.steps)
    assert unaccountable_steps(steps) == ()
    cited = [s.cites for s in _all_steps(steps) if FIPairingSwapConsequence.__name__ in str(s.key)]
    assert cited, "the swap is no step of the chain"
    for record in cited:
        assert type(record) is Theorem
        assert record.chain_replayed and not record.legacy, record.name
        assert [x.name for x in record.requires if getattr(x, "kind", None) == "declared"] == [FI_NAME]
        assert unaccountable_steps(list(record.proof.steps)) == ()


def test_the_rule_is_carried_only_with_the_declaration():
    from jacopy.packages.drinfeld.tilde_calculus import FIPairingSwapConsequence, _tilde_engine

    reg, h, a, b, N = _setup(2, NAMINGS[0], declare=False)
    has = lambda eng: any(isinstance(r, FIPairingSwapConsequence) for r in eng.definitions)  # noqa: E731
    assert not has(_tilde_engine(N, reg))
    assert has(_tilde_engine(N, reg, declare_fi=True))
    assert has(_tilde_engine(N.with_declarations("fundamental-identity"), reg))
    assert not has(_tilde_engine(N.with_declarations("fundamental-identity"), reg, swap=False))


# ---- wrong twins: none closes ------------------------------------------------------------------- #

def _twin(kind, p, names):
    reg, h, a, b, N = _setup(p, names, declare=False)
    NF = N.with_declarations("fundamental-identity")
    if kind == "no-declaration":
        return _prove(Sum(_term(N, b, a), _term(N, a, b)), h, reg, _engine(N, reg, declare_fi=False))
    if kind == "sign-reversed":
        return _prove(Sum(_term(NF, b, a), Neg(_term(NF, a, b))), h, reg, _engine(NF, reg))
    if kind == "one-term":
        return _prove(_term(NF, b, a), h, reg, _engine(NF, reg))
    if kind == "other-structure-sharp":
        from jacopy.packages.poisson.nambu import nambu_structure

        L = nambu_structure("Λ", p=p)
        return _prove(Sum(_term(L, b, a), _term(L, a, b)), h, reg, _engine(NF, reg))
    if kind == "declaration-elsewhere":
        from jacopy.packages.poisson.nambu import nambu_structure
        from jacopy.research.engine_assembly import assemble_engine

        LF = nambu_structure("Λ", p=p, declare=("fundamental-identity",))
        swap = Sum(_term(N, b, a), _term(N, a, b))
        return _prove(swap, h, reg, assemble_engine(Act(swap, h), registry=reg, structures=(N, LF)))
    if kind == "degree-mismatch":
        reg, h, a, b, N = _setup(p, names, degree=p + 1)
        return _prove(Sum(_term(N, b, a), _term(N, a, b)), h, reg, _engine(N, reg))
    raise AssertionError(kind)


TWINS = ["no-declaration", "sign-reversed", "one-term", "other-structure-sharp", "declaration-elsewhere",
         "degree-mismatch"]


@pytest.mark.parametrize("kind", TWINS)
@pytest.mark.parametrize("names", NAMINGS[1:])
def test_wrong_twins_do_not_close(kind, names):
    r = _twin(kind, 2, names)
    assert r.status != "CLOSED", (kind, r.status)
    assert r.status not in ("UNVERIFIED",), (kind, r.status)


@pytest.mark.parametrize("kind", ["no-declaration", "sign-reversed", "degree-mismatch"])
def test_wrong_twins_do_not_close_p3(kind):
    r = _twin(kind, 3, NAMINGS[2])
    assert r.status not in ("CLOSED", "UNVERIFIED"), (kind, r.status)
