"""Side lane fix round 2 (K-SAG F26 side lane).

* ``CannasDaSilva2006``: the year 2006 is that of the author's revision of
  January 2006; the year of the printed Lecture Notes edition was not seen.
  The record lists that year as missing, and both the APA entry and the
  biblatex entry say so in words, so neither reads as a dated Springer
  edition.
* The two bracket-twist example notebooks label the equation numbers of an
  unpublished manuscript (in preparation) as "manuscript Eq. (…)" and never
  call that manuscript "the paper".
* biblatex output (``cite_style="biblatex"``, ``references="biblatex"``)
  shows a citation whose user reference was registered in a closed
  ``reference_scope()`` by its key and "[no longer registered]" instead of
  raising ``KeyError``, like the APA output; no bib entry is written for
  it and the verdict does not change.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import jacopy
from jacopy.bibliography import (
    apa_reference,
    bibtex_entry,
    cite,
    reference,
    reference_scope,
    register_reference,
    user_references,
)
from jacopy.core.expr import Symbol
from jacopy.display import chain_to_latex, chain_to_latex_document
from jacopy.display.latex import cite_to_latex
from jacopy.proof.expansion import Definition, ExpansionEngine

ROOT = Path(__file__).resolve().parents[1]

# ---- CannasDaSilva2006: the year is the revision's ------------------ #

_REVISION_NOTE = "Year of the author's revision of January 2006; year of the printed edition not in source"


def test_cannas_record_lists_the_printed_edition_year_as_missing():
    ref = reference("CannasDaSilva2006")
    assert ref.key == "CannasDaSilva2006" and ref.year == "2006"
    assert "year of the printed edition" in ref.missing
    assert "revision" in ref.caveat and "2006" in ref.caveat


def test_cannas_apa_entry_says_the_year_is_the_revisions():
    assert apa_reference("CannasDaSilva2006") == (
        "Cannas da Silva, A. (2006). Lectures on symplectic geometry (Lecture Notes in Mathematics, "
        f"Vol. 1764) [{_REVISION_NOTE}]. Springer-Verlag. [DOI not in source]"
    )


def test_cannas_biblatex_entry_says_the_year_is_the_revisions():
    bib = bibtex_entry("CannasDaSilva2006")
    assert bib.startswith("@book{CannasDaSilva2006,")
    assert f"note = {{{_REVISION_NOTE}}}" in bib
    assert "date = {2006}" in bib and "publisher = {Springer-Verlag}" in bib


# ---- notebooks: manuscript numbers are labelled ---------------------- #

_NOTEBOOKS = ("bracket_twist_walkthrough.ipynb", "bracket_twist_research_interface.ipynb")
_MANUSCRIPT_NUMBER = re.compile(r"4\.1[0-5]")


def _markdown_lines(name):
    path = ROOT / "examples" / name
    if not path.is_file():
        pytest.skip(f"examples/{name} is not next to the tests (wheel run)")
    nb = json.loads(path.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"]).splitlines()
        for cell in nb["cells"]
        if cell["cell_type"] == "markdown"
    ]


@pytest.mark.parametrize("name", _NOTEBOOKS)
def test_notebook_manuscript_numbers_are_labelled(name):
    for cell in _markdown_lines(name):
        for line in cell:
            if _MANUSCRIPT_NUMBER.search(line):
                assert "manuscript" in line, line


@pytest.mark.parametrize("name", _NOTEBOOKS)
def test_notebook_frame_formula_is_not_called_the_paper(name):
    for cell in _markdown_lines(name):
        text = "\n".join(cell)
        if "Π^{[a₁a₂a₃}" in text:
            assert "paper" not in text.lower(), text


# ---- biblatex: a gone user reference --------------------------------- #


@pytest.fixture(autouse=True)
def _no_leak():
    assert user_references() == ()
    yield
    assert user_references() == ()


def _gone_rule():
    a, b = Symbol("a"), Symbol("b")
    with reference_scope():
        register_reference("Gone2026", authors=(("Gone", "G."),), title="Gone", year=2026, kind="unpublished")

        class GoneRule(Definition):
            name = "a -> b (gone)"
            role = "assumption"
            source = cite("Gone2026", "Lemma 1")

            def matches(self, e):
                return e == a

            def rewrite(self, e):
                return b

        inside = jacopy.prove(a, b, engine=ExpansionEngine([GoneRule()]))
    return a, b, GoneRule, inside


def test_biblatex_in_text_shows_a_gone_reference_by_key():
    a, b, GoneRule, inside = _gone_rule()
    after = jacopy.prove(a, b, engine=ExpansionEngine([GoneRule()]))
    assert after.status == inside.status == "CLOSED"
    text = chain_to_latex(after.chain, cite_style="biblatex")
    assert "Gone2026" in text and "no longer registered" in text
    assert "{Gone2026}" not in text  # no \parencite of a key with no bib entry
    mixed = cite_to_latex((cite("Uchino2002", "Remark 1"), GoneRule.source), "biblatex")
    assert mixed.startswith("\\parencites[Remark 1]{Uchino2002}")
    assert "Gone2026" in mixed and "no longer registered" in mixed and "Lemma 1" in mixed


def test_biblatex_document_shows_a_gone_reference_and_writes_no_bib_entry_for_it():
    a, b, GoneRule, _ = _gone_rule()
    after = jacopy.prove(a, b, engine=ExpansionEngine([GoneRule()]))
    doc = chain_to_latex_document(after.chain, references="biblatex")
    assert "Gone2026" in doc and "no longer registered" in doc
    assert "@unpublished{Gone2026" not in doc and "{Gone2026}" not in doc
    assert jacopy.prove(a, b, engine=ExpansionEngine([GoneRule()])).status == "CLOSED"
