"""F25-4 lane O: algebroid identity (K4X-D2 K-2).

An ``Algebroid`` validates its anchor name where it is built (its carrier
is built once, at construction), not at the first comparison or node.
"""

import pickle

import pytest

from jacopy.central.algebroid import Algebroid, algebroid
from jacopy.central.objects import Bundle

B = Bundle("E")


@pytest.mark.parametrize("anchor", ["", None, 3])
def test_an_invalid_anchor_name_is_refused_at_construction(anchor):
    with pytest.raises(ValueError, match="anchor_name"):
        Algebroid("E", B, anchor_name=anchor)
    with pytest.raises(ValueError, match="anchor_name"):
        algebroid("E", B, anchor_name=anchor)


def test_a_valid_algebroid_keeps_one_carrier():
    A = Algebroid("E", B, anchor_name="σ", declare=("antisymmetric",))
    assert A.carrier is A.carrier
    assert (A.name, A.bundle, A.anchor_name) == ("E", B, "σ")
    back = pickle.loads(pickle.dumps(A))
    assert back == A and hash(back) == hash(A) and back.carrier == A.carrier
    assert A != Algebroid("E", B, declare=("antisymmetric",))  # another anchor
    assert A.with_declarations("local").carrier == A.carrier


def test_a_rule_scope_is_a_structure_never_a_name():
    from jacopy.central.algebroid.context import AlgebroidBracket, scope_owns

    E = algebroid("E", B)
    u, v = E.sections("u v")
    node = E.bracket(u, v)
    bare = AlgebroidBracket("E", u, v)
    assert scope_owns(E, node) and scope_owns(None, bare)
    assert not scope_owns(algebroid("E", Bundle("F")), node)  # same name, another structure
    for scope in ("E", 3):
        with pytest.raises(TypeError, match="bare name owns nothing"):
            scope_owns(scope, bare)
