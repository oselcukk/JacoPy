"""The verdict of an identity does not depend on the names of its objects.

K-SAG F26 name dependence (gate r11): the simplifier's collecting phases
group evaluations by all slots but the last (a coefficient folded into the
last slot) and products by their leading factor, and the structural order —
which compares names last — decides which atom stands last or leads. So
``ι_X ι_(f·V) B = f·ι_X ι_V B`` closed for ``X, Y`` and stayed open for
``X, V``. The expanded comparison phase of :func:`jacopy.algorithms.simplify`
opens every evaluation slot (sums distributed, typed scalars pulled out of
any slot) before the collecting phases, so the comparison no longer reads the
name order.

Each true identity below closes under every permutation of its names, with
plain, meaningless, Unicode and number-like names, in both roots (``prove``'s
default engine and ``tangent_engine``; the contraction family needs the
interior rules, so the tangent root only), with the same requirements once
the names are carried over. Each false twin stays open under every
permutation. Gate r12 (SA S1) added the sign families: a negation, an
explicit −1 coefficient or a difference in a slot; gate r12 (SA S2, K1 R2)
the shapes above the expanded comparison's size limit.
"""

from __future__ import annotations

import re
import warnings
from itertools import permutations

import pytest

from jacopy import PropertyRegistry, forms, functions, prove, vector_fields
from jacopy import interior as i
from jacopy.central.tangent import tangent_engine
from jacopy.core.multi_eval import multi_eval as m
from jacopy.core.pairing import Pairing

NAME_SETS = [
    ("A", "M", "Y"),
    ("X", "V", "W"),
    ("kedi", "kopek", "kus"),
    ("Ж", "ü", "λ"),
    ("1", "2", "3"),
    ("-1/2", "7", "x1"),
]

ROLES = ("@x", "@v", "@z")


def _setup(x, v, z):
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, V, Z = vector_fields(" ".join((x, v, z)))
    B, = forms("B", degree=2)
    C, = forms("C", degree=3)
    D, E = forms("w" + x + " w" + v, degree=1)
    P, Q, R = vector_fields("P Q R")
    return reg, dict(f=f, g=g, X=X, V=V, Z=Z, B=B, C=C, D=D, E=E, P=P, Q=Q, R=R)


def _pairing_product(o, Q, R):
    u = Pairing(o["D"], o["P"])
    return u * Pairing(o["E"], Q) + u * Pairing(o["E"], R), u * Pairing(o["E"], Q + R)


# (name, needs the interior rules, goal builder) — true identities
TRUE = [
    ("iota_fV", True, lambda o: (i(o["X"])(i(o["f"] * o["V"])(o["B"])), o["f"] * i(o["X"])(i(o["V"])(o["B"])))),
    ("iota_fV_other_order", True,
     lambda o: (i(o["f"] * o["V"])(i(o["X"])(o["B"])), o["f"] * i(o["V"])(i(o["X"])(o["B"])))),
    ("slot_scalar", False, lambda o: (m(o["B"], o["X"], o["f"] * o["V"]), o["f"] * m(o["B"], o["X"], o["V"]))),
    ("slot_number", False, lambda o: (m(o["B"], o["X"], 2 * o["V"]), 2 * m(o["B"], o["X"], o["V"]))),
    ("slot_sum", False,
     lambda o: (m(o["B"], o["X"], o["V"] + o["Z"]), m(o["B"], o["X"], o["V"]) + m(o["B"], o["X"], o["Z"]))),
    ("three_form_scalar", False,
     lambda o: (m(o["C"], o["X"], o["Z"], o["f"] * o["V"]), o["f"] * m(o["C"], o["X"], o["Z"], o["V"]))),
    ("pairing_product", False, lambda o: _pairing_product(o, o["Q"], o["R"])),
]

# writing-order variants of the true identities (inner product order, sum term order, sides exchanged)
VARIANTS = [
    ("slot_sum_terms_reversed", False,
     lambda o: (m(o["B"], o["X"], o["Z"] + o["V"]), m(o["B"], o["X"], o["Z"]) + m(o["B"], o["X"], o["V"]))),
    ("slot_sum_sides_exchanged", False,
     lambda o: (m(o["B"], o["X"], o["V"]) + m(o["B"], o["X"], o["Z"]), m(o["B"], o["X"], o["V"] + o["Z"]))),
    ("iota_sides_exchanged", True,
     lambda o: (o["f"] * i(o["X"])(i(o["V"])(o["B"])), i(o["X"])(i(o["f"] * o["V"])(o["B"])))),
    ("pairing_product_sides_exchanged", False,
     lambda o: tuple(reversed(_pairing_product(o, o["Q"], o["R"])))),
    ("pairing_product_terms_reversed", False, lambda o: _pairing_product(o, o["R"], o["Q"])),
]

# false twins: sign flipped, coefficient on the wrong term, a missing term, f·V for g·V
FALSE = [
    ("iota_sign", True, lambda o: (i(o["X"])(i(o["f"] * o["V"])(o["B"])), -(o["f"] * i(o["X"])(i(o["V"])(o["B"]))))),
    ("iota_other_function", True,
     lambda o: (i(o["X"])(i(o["g"] * o["V"])(o["B"])), o["f"] * i(o["X"])(i(o["V"])(o["B"])))),
    ("slot_scalar_wrong_term", False,
     lambda o: (m(o["B"], o["X"], o["V"] + o["f"] * o["Z"]),
                o["f"] * m(o["B"], o["X"], o["V"]) + m(o["B"], o["X"], o["Z"]))),
    ("slot_sum_missing_term", False,
     lambda o: (m(o["B"], o["X"], o["V"] + o["Z"]), m(o["B"], o["X"], o["V"]))),
    ("three_form_sign", False,
     lambda o: (m(o["C"], o["X"], o["Z"], o["f"] * o["V"]), -(o["f"] * m(o["C"], o["X"], o["Z"], o["V"])))),
    ("pairing_product_missing_term", False,
     lambda o: (Pairing(o["D"], o["P"]) * Pairing(o["E"], o["Q"]),
                Pairing(o["D"], o["P"]) * Pairing(o["E"], o["Q"] + o["R"]))),
]


# a negation in a slot (gate r12 SA S1): ``B(X, −V)`` and ``B(X, V − Z)`` closed or stayed open by the
# name order of X and V; a negation (or an explicit −1 coefficient) is opened like a scalar −1 pulled out
SIGNS = [
    ("slot_neg", False, lambda o: (m(o["B"], o["X"], -o["V"]), -m(o["B"], o["X"], o["V"]))),
    ("slot_minus_one", False, lambda o: (m(o["B"], o["X"], -1 * o["V"]), -m(o["B"], o["X"], o["V"]))),
    ("slot_difference", False,
     lambda o: (m(o["B"], o["X"], o["V"] - o["Z"]), m(o["B"], o["X"], o["V"]) - m(o["B"], o["X"], o["Z"]))),
    ("three_form_neg", False,
     lambda o: (m(o["C"], o["X"], -o["Z"], o["V"]), -m(o["C"], o["X"], o["Z"], o["V"]))),
    ("pairing_difference", False,
     lambda o: (Pairing(o["D"], o["X"] - o["V"]), Pairing(o["D"], o["X"]) - Pairing(o["D"], o["V"]))),
    ("slot_neg_of_scalar", False,
     lambda o: (m(o["B"], o["X"], -(o["f"] * o["V"])), -(o["f"] * m(o["B"], o["X"], o["V"])))),
]

# their false twins: the sign of one term is wrong
SIGNS_FALSE = [
    ("slot_neg_sign", False, lambda o: (m(o["B"], o["X"], -o["V"]), m(o["B"], o["X"], o["V"]))),
    ("slot_minus_one_sign", False, lambda o: (m(o["B"], o["X"], -1 * o["V"]), m(o["B"], o["X"], o["V"]))),
    ("slot_difference_sign", False,
     lambda o: (m(o["B"], o["X"], o["V"] - o["Z"]), m(o["B"], o["X"], o["V"]) + m(o["B"], o["X"], o["Z"]))),
    ("three_form_neg_sign", False,
     lambda o: (m(o["C"], o["X"], -o["Z"], o["V"]), m(o["C"], o["X"], o["Z"], o["V"]))),
    ("pairing_difference_sign", False,
     lambda o: (Pairing(o["D"], o["X"] - o["V"]), Pairing(o["D"], o["X"]) + Pairing(o["D"], o["V"]))),
    ("slot_neg_of_scalar_sign", False,
     lambda o: (m(o["B"], o["X"], -(o["f"] * o["V"])), o["f"] * m(o["B"], o["X"], o["V"]))),
]


def _roots(needs_interior):
    return ("tangent",) if needs_interior else ("default", "tangent")


def _run(build, root, names):
    reg, o = _setup(*names)
    lhs, rhs = build(o)
    eng = None if root == "default" else tangent_engine(registry=reg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prove(lhs, rhs, engine=eng, registry=reg)


def _carried(result, names):
    """The declared requirements with the names replaced by their roles (the
    reads of undeclared properties are a record of what the proof looked at,
    not a requirement)."""
    out = set()
    for a in result.requires:
        text = str(a)
        if "relies on undeclared properties" in text:
            continue
        for name, role in zip(names, ROLES):
            text = re.sub(r"(?<![\w/.-])" + re.escape(name) + r"(?![\w/.-])", role, text)
        out.add(text)
    return out


def _cases(table):
    return [pytest.param(build, root, base, id=f"{name}-{root}-{'_'.join(base)}")
            for name, needs, build in table for root in _roots(needs) for base in NAME_SETS]


@pytest.mark.parametrize("build, root, base", _cases(TRUE + VARIANTS + SIGNS))
def test_true_identity_closes_under_every_name_permutation(build, root, base):
    seen = {}
    for names in permutations(base):
        r = _run(build, root, names)
        assert r.status == "CLOSED", (names, r.status, r.residual)
        seen[names] = frozenset(_carried(r, names))
    assert len(set(seen.values())) == 1, seen


@pytest.mark.parametrize("build, root, base", _cases(FALSE + SIGNS_FALSE))
def test_false_twin_stays_open_under_every_name_permutation(build, root, base):
    for names in permutations(base):
        r = _run(build, root, names)
        assert r.status != "CLOSED", (names, r.status)


def test_contraction_without_interior_rules_is_open_for_every_name():
    """The default engine has no interior rules: ``ι_X ι_(f·V) B`` stays open
    there — for every name alike (a completeness gap, not a name dependence)."""
    build = TRUE[0][2]
    statuses = {_run(build, "default", names).status for names in permutations(("A", "M", "Y"))}
    assert statuses == {"RESIDUAL"}


def test_opened_comparison_repeats_no_split_collect_pair():
    """The opened form is never fed back to the collecting phases: the
    transcript of a closed sum-slot identity holds no step that undoes an
    earlier one."""
    for names in permutations(("A", "M", "Y")):
        r = _run(TRUE[4][2], "tangent", names)
        assert r.status == "CLOSED"
        pairs = [(s.before, s.after) for s in r.chain.steps]
        for before, after in pairs:
            assert (after, before) not in pairs, names
        assert len(r.chain.steps) <= 4, (names, len(r.chain.steps))


# above the expanded comparison's size limit (gate r12 SA S2): ``u·⟨b, U⟩ + u·⟨b, W⟩ = u·⟨b, U + W⟩`` with
# ``u = ⟨a, X₀ + … + Xₙ₋₁⟩`` (4n opened terms) closed or stayed open by the names of a and b once 4n > 256;
# the largest sites now stay closed instead of the collecting phases deciding

def _over_limit(n, first, second, root, wrong_sign=False):
    reg = PropertyRegistry()
    a, b = forms(f"{first} {second}", degree=1)
    U, W = vector_fields("U W")
    u = Pairing(a, sum(vector_fields(" ".join(f"X{j}" for j in range(n)))))
    lhs = u * Pairing(b, U) + u * Pairing(b, W)
    rhs = u * Pairing(b, U - W if wrong_sign else U + W)
    eng = None if root == "default" else tangent_engine(registry=reg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prove(lhs, rhs, engine=eng, registry=reg)


@pytest.mark.parametrize("root", ("default", "tangent"))
@pytest.mark.parametrize("n", (64, 65, 128, 200))
def test_common_factor_over_the_limit_closes_under_both_name_orders(n, root):
    for names in (("a", "b"), ("b", "a")):
        r = _over_limit(n, *names, root)
        assert r.status == "CLOSED", (n, names, r.status)


@pytest.mark.parametrize("n", (65, 200))
def test_common_factor_over_the_limit_wrong_sign_stays_open(n):
    for names in (("a", "b"), ("b", "a")):
        assert _over_limit(n, *names, "default", wrong_sign=True).status != "CLOSED", (n, names)


def test_many_slot_scalars_at_the_limit_one_verdict_per_size():
    """K1 r12 R2: n copies of ``B(X_k, f·V_k) = f·B(X_k, V_k)`` (2n terms, no
    slot sum): CLOSED at n = 128 and, at n = 129, one verdict for both name
    orders (a completeness cliff, not a name dependence)."""
    from jacopy.core.expr import Sum

    def run(n, xp, vp):
        reg = PropertyRegistry()
        f, = functions("f", registry=reg)
        B, = forms("B", degree=2)
        Xs = vector_fields(" ".join(f"{xp}{k:03d}" for k in range(n)))
        Vs = vector_fields(" ".join(f"{vp}{k:03d}" for k in range(n)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return prove(Sum(*[m(B, X, f * V) for X, V in zip(Xs, Vs)]),
                         Sum(*[f * m(B, X, V) for X, V in zip(Xs, Vs)]), registry=reg).status

    assert {run(128, "a", "m"), run(128, "m", "a")} == {"CLOSED"}
    assert len({run(129, "a", "m"), run(129, "m", "a")}) == 1
