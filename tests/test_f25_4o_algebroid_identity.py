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
