"""F25-4 lane O: trust, identity and oracle independence.

* K4X-D K-3: the oracle's decision reads (which axiom a proof used, whether
  a structure is a modeled one) never go through an engine predicate. A
  caller's structure the ENGINE accepts through its opt-in registry
  (``DeclaringStructure.register``) is not a modeled structure for the
  oracle, even under a library class's name.
* The record readers test classes nominally (MRO), never by ``isinstance``,
  which an ABC registration or a ``__class__`` property answers.
"""

import pytest

from jacopy.core.trust import (
    key_of,
    library_declarations,
    owner_of,
    record_kind,
    records_owner,
    step_label,
    step_role,
    structure_declarations,
)
from jacopy.proof.declarations import DeclaringStructure
from jacopy.proof.expansion import Definition
from jacopy.proof.result import Assumption
from jacopy.proof.step import ProofStep

pytest.importorskip("sympy")

from jacopy.central.objects.multivector import PVector  # noqa: E402
from jacopy.oracle.check import poisson_requires, unmodeled_assumption  # noqa: E402
from jacopy.packages.poisson.core import poisson_structure  # noqa: E402

PI = PVector("π", degree=2)


def _caller_poisson():
    class PoissonStructure:  # noqa: D401 - deliberately the library class's name
        def __init__(self, pi):
            self.pi = pi
            self.declarations = frozenset({"poisson"})

    DeclaringStructure.register(PoissonStructure)
    return PoissonStructure(PI)


def test_a_caller_structure_the_engine_accepts_is_not_modeled_by_the_oracle():
    mine = _caller_poisson()
    # the engine accepts the opted-in structure's declarations ...
    assert structure_declarations(mine) == frozenset({"poisson"})
    # ... the oracle reads only a library structure's
    assert library_declarations(mine) is None
    used = (Assumption("declared", "Poisson", owner=mine),)
    assert unmodeled_assumption(requires=used) == "assumption[PoissonStructure]"
    assert poisson_requires(requires=used) == set()


def test_the_library_structure_is_modeled():
    P = poisson_structure("π", declare=("poisson",))
    assert library_declarations(P) == structure_declarations(P) == frozenset({"poisson"})
    used = (Assumption("declared", "Poisson", owner=P),)
    assert unmodeled_assumption(requires=used) is None
    assert poisson_requires(requires=used) == {"π"}


def test_record_readers_are_nominal():
    class Virtual:
        owner = "fake"

    Definition.register(Virtual)  # an ABC registration: isinstance would say yes
    v = Virtual()
    assert isinstance(v, Definition)
    assert records_owner(v) is False
    assert owner_of(v) is None and key_of(v) is None

    class Spoof:
        @property
        def __class__(self):  # isinstance(Spoof(), ProofStep) is True
            return ProofStep

    s = Spoof()
    assert isinstance(s, ProofStep)
    assert step_role(s) is None and step_label(s) is None
    assert owner_of(s) is None and key_of(s) is None
    assert record_kind(s) is None


def test_record_readers_read_library_records():
    a = Assumption("declared", "Poisson", owner="O", key=("k",))
    assert record_kind(a) == "declared" and owner_of(a) == "O" and key_of(a) == ("k",)
