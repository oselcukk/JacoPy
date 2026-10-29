"""F25-4 lane O: a custom display name labels its own node (K4X-D2 K-3).

A rebuild with the same slots keeps the name; a rebuild with other slots
is another node and shows the default display spelled from its new
parameters, so a printed chain never reads ``X -> f·X``. Ratchet: every
``with_slots`` of the library asks :func:`jacopy.core.fields.rebuilt_display_name`
instead of passing its own custom name on.
"""

import ast
from pathlib import Path

import jacopy
from jacopy.central.algebroid import MappedSection, SectionMap, algebroid, algebroid_engine
from jacopy.central.objects import Bundle, functions
from jacopy.core.expr import Product
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove

B = Bundle("E")


def _named_map():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E", B, declare=("antisymmetric",))
    u, v = E.sections("u v")
    phi = SectionMap("Φ", B, B)
    return reg, f, E, u, v, phi, MappedSection(phi, Product(f, u), name="X")


def test_a_rebuild_with_other_slots_drops_the_custom_name():
    reg, f, E, u, v, phi, m = _named_map()
    other = m.with_slots(v)
    assert other != m and repr(other) == "Φ(v)"
    res = prove(m, Product(f, phi(u)), engine=algebroid_engine(E, registry=reg), registry=reg)
    assert res.status == "CLOSED", res.reason
    shown = [repr(s.after) for s in res.chain.steps]
    assert shown and not any("X" in s for s in shown), shown


def test_a_rebuild_with_the_same_slots_keeps_the_custom_name():
    _, f, E, u, v, phi, m = _named_map()
    same = m.with_slots(*m.rewritable_slots)
    assert same == m and repr(same) == "X"
    r = E.bracket(u, v)
    named = type(r)(E, u, v, name="B")
    assert repr(named.with_slots(u, v)) == "B" and repr(named.with_carrier(E)) == "B"
    assert repr(named.with_slots(v, u)) != "B"


def _name_carry_sites(sources):
    """``(file, class)`` of every ``with_slots`` that passes ``self.custom_name``
    / ``self._custom_name`` on (the rebuild would keep a name chosen for
    another node)."""
    found = set()
    for rel, text in sources:
        tree = ast.parse(text)
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "with_slots":
                    for n in ast.walk(fn):
                        if (isinstance(n, ast.Attribute) and n.attr in ("custom_name", "_custom_name")
                                and isinstance(n.value, ast.Name) and n.value.id == "self"):
                            found.add((rel, cls.name))
    return found


def test_no_with_slots_carries_its_own_name_on():
    root = Path(jacopy.__file__).parent
    sources = [(str(p.relative_to(root)), p.read_text(encoding="utf-8")) for p in sorted(root.rglob("*.py"))]
    assert _name_carry_sites(sources) == set()


def test_wrong_fix_a_name_carrying_with_slots_is_seen():
    src = ("class A:\n    def with_slots(self, x):\n        return A(x, name=self.custom_name)\n"
           "class B:\n    def with_slots(self, x):\n        return B(x, name=self._custom_name)\n"
           "class C:\n    def with_carrier(self, a):\n        return C(a, name=self.custom_name)\n")
    assert _name_carry_sites([("synthetic.py", src)]) == {("synthetic.py", "A"), ("synthetic.py", "B")}
