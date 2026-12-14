"""A caller registers a bibliographic reference of their own and cites it
(K-SAG F26 side lane, user references).

Contract:

* ``jacopy.register_reference`` registers a work; ``bibliography.cite``
  cites it from a caller's ``Definition``, ``ExplicitAssumption`` and
  ``Theorem``; the citation prints exactly like a library one (ASCII step,
  ``references=True`` list, LaTeX ``Source:`` row and document, biblatex,
  Jupyter);
* a library key or alias is never replaced; re-registering identical
  fields is a no-op, different fields need ``replace=True``;
* an unknown key and a plain-text ``source`` are refused with a message
  that names ``register_reference``, the plain text where it is declared;
* the user table does not leak (``reference_scope``, ``unregister_reference``);
* a source is metadata only: with and without it, the same verdict and
  the same ``requires``.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.bibliography import (
    BIBLIOGRAPHY,
    Citation,
    Reference,
    as_citations,
    bibtex_entries,
    check_source,
    cite,
    in_text,
    reference,
    reference_scope,
    register_reference,
    unregister_reference,
    user_references,
)
from jacopy.core.expr import Symbol
from jacopy.display import chain_to_ascii, chain_to_latex, chain_to_latex_document
from jacopy.display.jupyter import display_chain_collapsible
from jacopy.display.latex import cite_to_latex, theorem_to_latex_document
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine, ExplicitAssumption
from jacopy.proof.theorems import Theorem, TheoremBook

DOE = dict(authors=(("Doe", "J."),), title="A note on brackets", year=2026,
           kind="unpublished", description="Unpublished manuscript")


@pytest.fixture(autouse=True)
def _no_leak():
    # every test starts and ends with an empty user table
    assert user_references() == ()
    with reference_scope():
        yield
    assert user_references() == ()


def _rule(src):
    a, b = Symbol("a"), Symbol("b")

    class MyRule(Definition):
        name = "my rule: a -> b"
        source = src

        def matches(self, e):
            return e == a

        def rewrite(self, e):
            return b

    return MyRule(), a, b


# ---- registration -------------------------------------------------------- #


def test_register_returns_the_reference_and_cite_resolves_it():
    ref = jacopy.register_reference("Doe2026", **DOE)
    assert isinstance(ref, Reference) and ref.year == "2026" and ref.key == "Doe2026"
    assert reference("Doe2026") is ref
    c = cite("Doe2026", "Lemma 1")
    assert isinstance(c, Citation) and c.reference is ref
    assert in_text(c) == "(Doe, 2026, Lemma 1)"
    assert "Doe2026" not in BIBLIOGRAPHY  # the library table is untouched
    assert jacopy.register_reference is register_reference


def test_a_ready_reference_object_is_accepted():
    ref = Reference(key="Roe2025", authors=(("Roe", "R."),), year="2025", title="Notes",
                    kind="article", journal="Journal of Examples", volume="3", pages="1–9")
    assert register_reference(ref) is ref
    assert cite("Roe2025", "Eq. (2)").in_text() == "(Roe, 2025, Eq. [2])"
    with pytest.raises(TypeError, match="either a Reference or its fields"):
        register_reference(ref, title="x")


def test_incomplete_fields_are_refused_by_name():
    with pytest.raises(ValueError, match="needs journal"):
        register_reference("Doe2026", authors=(("Doe", "J."),), title="T", year="2026")
    with pytest.raises(ValueError, match="title"):
        register_reference("Doe2026", authors=(("Doe", "J."),), year="2026", kind="unpublished")
    with pytest.raises(TypeError, match="family name, initials"):
        register_reference("Doe2026", authors=("Doe",), title="T", year="2026", kind="unpublished")
    with pytest.raises(TypeError, match="fields are those of"):
        register_reference("Doe2026", **DOE, isbn="X")  # not a Reference field ("publisher" is, for kind "book")
    with pytest.raises(ValueError, match="needs publisher"):
        register_reference("Doe2027", authors=(("Doe", "J."),), title="T", year="2027", kind="book")
    assert user_references() == ()


@pytest.mark.parametrize("key", ["Uchino2002", "Uchino", "DereliDogan2020", "MC"])
def test_a_library_key_or_alias_is_never_replaced(key):
    lib = reference(key)
    with pytest.raises(ValueError, match="library reference") as err:
        register_reference(key, **DOE)
    assert lib.key in str(err.value)
    with pytest.raises(ValueError, match="library reference"):
        register_reference("Doe2026", alias=key, **DOE)
    assert reference(key) is lib and user_references() == ()
    with pytest.raises(ValueError, match="library reference"):
        unregister_reference(key)


def test_re_registration_rules():
    first = register_reference("Doe2026", **DOE)
    assert register_reference("Doe2026", **DOE) is first          # a re-run cell: no-op
    changed = dict(DOE, title="A different title")
    with pytest.raises(ValueError, match="already registered with different fields"):
        register_reference("Doe2026", **changed)
    assert reference("Doe2026") is first
    second = register_reference("Doe2026", replace=True, **changed)
    assert reference("Doe2026") is second and second.title == "A different title"
    # a user alias cannot name another user work
    register_reference("Roe2025", authors=(("Roe", "R."),), title="Notes", year=2025,
                       kind="unpublished", alias="RN")
    with pytest.raises(ValueError, match="user reference"):
        register_reference("Moe2024", authors=(("Moe", "M."),), title="M", year=2024,
                           kind="unpublished", alias="Roe2025")
    assert cite("RN").key == "Roe2025"


# ---- isolation ----------------------------------------------------------- #


def test_scope_and_unregister_undo_registrations():
    with reference_scope():
        register_reference("Doe2026", **DOE)
        inner = cite("Doe2026")
    with pytest.raises(KeyError):
        cite("Doe2026")
    with pytest.raises(KeyError):
        inner.reference  # noqa: B018 - a citation outliving its scope does not resolve
    register_reference("Doe2026", **DOE)
    assert unregister_reference("Doe2026").key == "Doe2026"
    with pytest.raises(KeyError, match="not a registered user reference"):
        unregister_reference("Doe2026")
    with pytest.raises(RuntimeError):
        with reference_scope():
            register_reference("Doe2026", **DOE)
            raise RuntimeError
    assert user_references() == ()


# ---- messages ------------------------------------------------------------ #


def test_unknown_key_says_how_to_register():
    with pytest.raises(KeyError, match="register_reference"):
        cite("Nobody2026", "Lemma 1")
    with pytest.raises(KeyError, match="register_reference"):
        Citation("Nobody2026")


def test_plain_text_source_is_refused_where_it_is_declared():
    with pytest.raises(TypeError, match="register_reference"):
        _rule("Doe, 2026, Lemma 1")                       # at class definition
    with pytest.raises(TypeError, match="register_reference"):
        _rule(("Doe 2026", "Lemma 1"))
    with pytest.raises(TypeError, match="register_reference"):
        ExplicitAssumption(Symbol("a"), source="Doe 2026")
    a = Symbol("a")
    with pytest.raises(TypeError, match="register_reference"):
        Theorem("t", "a = a", a, a, ProofChain(), source="Doe 2026")
    with pytest.raises(TypeError, match="register_reference"):  # the late check stays
        as_citations("Doe 2026")
    with pytest.raises(TypeError, match="register_reference"):
        check_source(5)
    for ok in (None, cite("Uchino2002"), (cite("Uchino2002"), cite("Severa2017"))):
        check_source(ok)


def test_the_two_cite_functions_are_different():
    assert jacopy.cite is not cite
    assert jacopy.cite.__module__ == "jacopy.proof.theorems" and cite.__module__ == "jacopy.bibliography"


# ---- output -------------------------------------------------------------- #


def test_a_user_citation_prints_like_a_library_one():
    register_reference("Doe2026", **DOE)
    both = (cite("Doe2026", "Lemma 1"), cite("Uchino2002", "Section 1, axiom [C5]"))
    rule, a, b = _rule(both)
    res = jacopy.prove(a, b, engine=ExpansionEngine([rule]))
    assert res.status == "CLOSED"
    (step,) = res.chain.steps
    assert step.source == both
    text = chain_to_ascii(res.chain, references=True)
    assert "— (Doe, 2026, Lemma 1; Uchino, 2002, Section 1, axiom [C5])" in text
    refs = text.split("References", 1)[1]
    assert "Doe, J. (2026). A note on brackets [Unpublished manuscript]." in refs
    assert "Uchino, K. (2002)." in refs and refs.index("Doe") < refs.index("Uchino")
    latex = chain_to_latex(res.chain)
    assert "Source: (Doe, 2026, Lemma 1; Uchino, 2002, Section 1, axiom [C5])" in latex
    doc = chain_to_latex_document(res.chain)
    assert r"Doe, J. (2026). \textit{A note on brackets} [Unpublished manuscript]." in doc
    assert cite_to_latex(both, "biblatex") == r"\parencites[Lemma 1]{Doe2026}[Section 1, axiom {[}C5{]}]{Uchino2002}"
    bib = chain_to_latex_document(res.chain, references="biblatex")
    assert r"\parencites[Lemma 1]{Doe2026}" in bib and "@unpublished{Doe2026," in bibtex_entries(both)
    html = display_chain_collapsible(res.chain).html
    assert "— (Doe, 2026, Lemma 1; Uchino, 2002, Section 1, axiom [C5])" in html


def test_a_user_reference_joins_the_apa_rules_of_the_whole_table():
    # same author and year as a library work: APA letters both (§8.19)
    register_reference("Uchino2002b", authors=(("Uchino", "K."),), year="2002",
                       title="Another remark", kind="unpublished")
    assert cite("Uchino2002b").in_text() == "(Uchino, 2002a)"
    assert cite("Uchino2002").in_text() == "(Uchino, 2002b)"


# ---- soundness boundary -------------------------------------------------- #


def _verdict(res):
    return res.status, [(r.kind, r.name) for r in res.requires]


def test_a_source_changes_neither_verdict_nor_requires_of_a_rule():
    register_reference("Doe2026", **DOE)
    plain, a, b = _rule(None)
    sourced, _, _ = _rule(cite("Doe2026", "Lemma 1"))
    r0 = jacopy.prove(a, b, engine=ExpansionEngine([plain]))
    r1 = jacopy.prove(a, b, engine=ExpansionEngine([sourced]))
    assert _verdict(r0) == _verdict(r1) and r0.status == "CLOSED"
    assert plain.key == sourced.key and plain.identity == sourced.identity
    wrong = Symbol("c")
    assert _verdict(jacopy.prove(a, wrong, engine=ExpansionEngine([plain]))) == \
        _verdict(jacopy.prove(a, wrong, engine=ExpansionEngine([sourced])))


def test_a_source_changes_neither_verdict_nor_requires_of_an_assumption():
    register_reference("Doe2026", **DOE)
    a, b = Symbol("a"), Symbol("b")
    h0 = ExplicitAssumption(a, b)
    h1 = ExplicitAssumption(a, b, source=cite("Doe2026", "Lemma 2"))
    assert h0.identity == h1.identity and h0.key == h1.key
    r0 = jacopy.prove(a, b, engine=ExpansionEngine([h0]))
    r1 = jacopy.prove(a, b, engine=ExpansionEngine([h1]))
    assert _verdict(r0) == _verdict(r1)
    assert r1.chain.steps[0].source == (cite("Doe2026", "Lemma 2"),)


def test_a_source_changes_neither_verdict_nor_requires_of_a_cited_theorem():
    register_reference("Doe2026", **DOE)
    X, Y = jacopy.vector_fields("X Y")
    br = jacopy.lie_bracket(X, Y)
    out, steps = ExpansionEngine([ExplicitAssumption(br)]).expand(br)
    results, theorems = [], []
    for src in (None, cite("Doe2026", "Theorem 3")):
        t = Theorem("xy", "[X, Y] = 0", br, out, ProofChain(steps), source=src).with_structural_requires()
        assert t.source == src
        theorems.append(t)
        book = TheoremBook()
        book.add(t)
        engine = jacopy.cite(ExpansionEngine(), book, "xy")   # the theorem first, then what it needs
        engine.register(ExplicitAssumption(br))
        results.append(jacopy.prove(br, jacopy.Zero, engine=engine))
    assert _verdict(results[0]) == _verdict(results[1]) and results[0].status == "CLOSED"
    assert theorems[0].requires == theorems[1].requires
    assert [s.rule for s in results[0].chain.steps] == [s.rule for s in results[1].chain.steps]
    (step,) = results[1].chain.steps
    assert step.rule.startswith("theorem xy") and step.source == (cite("Doe2026", "Theorem 3"),)
    assert "(Doe, 2026, Theorem 3)" in chain_to_ascii(results[1].chain)
    assert "(Doe, 2026, Theorem 3)" in theorem_to_latex_document(theorems[1])
