"""
Bibliography and source citations for rules, theorems and proof steps.

One table, :data:`BIBLIOGRAPHY`, maps a short key to the structured
fields of a reference (authors, year, title, venue, identifiers, the
local PDF the entry was checked against). Everything a reader sees is
GENERATED from those fields in APA 7 style:

* :meth:`Citation.in_text` — the parenthetical in-text citation with a
  locator, e.g. ``(Uchino, 2002, Section 1, axiom [C5])``;
* :func:`apa_reference` — the reference-list entry (plain text,
  Markdown or LaTeX).

A rule (:class:`~jacopy.proof.expansion.Definition`) or a theorem
(:class:`~jacopy.proof.theorems.Theorem`) states where it comes from
with its ``source`` attribute — a :class:`Citation` or a tuple of them,
built with :func:`cite`. The engine copies it onto every
:class:`~jacopy.proof.step.ProofStep` the rule produces, and the
display layer prints it next to the rule name. The attribute is
METADATA ONLY: no matching, rewriting or classification reads it.

A caller cites their own works the same way after registering them
with :func:`register_reference` (kept apart from the library table; a
library entry is never replaced; undo with :func:`unregister_reference`
or :func:`reference_scope`). Two functions are named ``cite``: this
module's :func:`cite` builds a LITERATURE citation for a ``source``
attribute, while the top-level :func:`jacopy.cite`
(:func:`jacopy.proof.theorems.cite`) cites a PROVEN theorem into an
engine as a rewrite rule.

Field policy (no invented data): every field below was read from the
title page of the local PDF named in ``pdf``, or — for works whose PDF
is not in the repository — from the reference list of a local paper
named in ``secondary``. A field neither source gives is left empty and
listed in ``missing``; :func:`apa_reference` prints such a gap as
``[… not in source]`` rather than guessing it. The citations page
(https://oselcukk.github.io/JacoPy/development/citations.html) records
which code label was checked against which page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Tuple, Union


# --------------------------------------------------------------------- #
# reference records                                                      #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Reference:
    """Structured fields of one bibliography entry.

    ``authors`` is a tuple of ``(family name, initials)`` pairs, e.g.
    ``("Liu", "Z.-J.")``. ``kind`` selects the APA template:
    ``"article"``, ``"preprint"``, ``"thesis"``, ``"book"`` (a published
    book or lecture-note volume: ``publisher``, optionally ``series`` and
    ``series_number``) or ``"unpublished"`` (material without a
    publisher).
    """

    key: str
    authors: Tuple[Tuple[str, str], ...]
    year: str
    title: str  # sentence case, as APA prints it
    kind: str = "article"
    journal: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    article_number: str = ""
    doi: str = ""
    arxiv: str = ""
    institution: str = ""  # thesis: degree-granting institution
    description: str = ""  # bracketed APA description ("Doctoral dissertation")
    #: file name of the local copy (repository root, untracked), or ""
    pdf: str = ""
    #: version / edition of the local copy, e.g. "arXiv v1"
    pdf_version: str = ""
    #: where the fields come from when there is no local PDF
    secondary: str = ""
    #: fields neither the PDF nor the secondary source gives
    missing: Tuple[str, ...] = ()
    #: the short alias the code base uses in docstrings ("MC", "ADM", …)
    alias: str = ""
    #: work with no author: the (shortened) title in Title Case that
    #: APA puts in the author slot of the in-text citation
    in_text_title: str = ""
    #: an open question about the identification (shown in the docs)
    caveat: str = ""
    #: book: the publisher
    publisher: str = ""
    #: book: the series it appears in ("Lecture Notes in Mathematics")
    series: str = ""
    #: book: its number in that series
    series_number: str = ""

    @property
    def has_pdf(self) -> bool:
        return bool(self.pdf)


def _r(**kw) -> Reference:
    return Reference(**kw)


#: key → :class:`Reference`. Keys are author-year handles (stable,
#: ASCII). Aliases are the abbreviations the docstrings already use.
BIBLIOGRAPHY = {
    r.key: r
    for r in (
        _r(
            key="Uchino2002",
            alias="Uchino",
            authors=(("Uchino", "K."),),
            year="2002",
            title="Remarks on the definition of a Courant algebroid",
            kind="preprint",
            arxiv="math/0204010",
            pdf="uchino.pdf",
            pdf_version="arXiv v4, 27 Apr 2002",
        ),
        _r(
            key="DereliDogan2020",
            alias="MC",
            authors=(("Dereli", "T."), ("Doğan", "K.")),
            year="2020",
            title=(
                "Metric-connection geometries on pre-Leibniz algebroids: "
                "A search for geometrical structure in string models"
            ),
            kind="preprint",
            arxiv="2006.05957",
            pdf="metric-connection.pdf",
            pdf_version="arXiv v1, 10 Jun 2020",
        ),
        _r(
            key="CatalOzerDereliDogan2022",
            alias="B",
            authors=(("Çatal-Özer", "A."), ("Dereli", "T."), ("Doğan", "K.")),
            year="2022",
            title="Pre-metric-Bourbaki algebroids: Cartan calculus for M-theory",
            kind="preprint",
            arxiv="2210.00548",
            pdf="pre-metric-bourbaki.pdf",
            pdf_version="arXiv v1, 2 Oct 2022",
        ),
        _r(
            key="DereliDogan2023",
            alias="ADM",
            authors=(("Dereli", "T."), ("Doğan", "K.")),
            year="2023",
            title="‘Anti-commutable’ local pre-Leibniz algebroids and admissible connections",
            kind="article",
            journal="Journal of Geometry and Physics",
            volume="186",
            article_number="104752",
            doi="10.1016/j.geomphys.2023.104752",
            pdf="admissible.pdf",
            pdf_version="journal version",
        ),
        _r(
            key="CatalOzerDoganYetismisoglu2024",
            alias="DD",
            authors=(("Çatal-Özer", "A."), ("Doğan", "K."), ("Yetişmişoğlu", "C.")),
            year="2024",
            title=(
                "Drinfel’d double of bialgebroids for string and M theories: "
                "Dual calculus framework"
            ),
            kind="article",
            journal="Journal of High Energy Physics",
            volume="2024",
            issue="7",
            article_number="030",
            doi="10.1007/JHEP07(2024)030",
            arxiv="2312.06584",
            pdf="drinfeld double.pdf",
            pdf_version="journal version",
        ),
        _r(
            key="CatalOzerDoganYetismisoglu2025",
            alias="TW",
            authors=(("Çatal-Özer", "A."), ("Doğan", "K."), ("Yetişmişoğlu", "C.")),
            year="2025",
            title=(
                "Drinfel’d doubles, twists and all that… in stringy geometry "
                "and M theory"
            ),
            kind="article",
            journal="Journal of High Energy Physics",
            volume="2025",
            issue="1",
            article_number="192",
            doi="10.1007/JHEP01(2025)192",
            arxiv="2409.11973",
            pdf="drinfeld doubles twitss.pdf",
            pdf_version="journal version",
        ),
        _r(
            key="LiuWeinsteinXu1997",
            alias="LWX",
            authors=(("Liu", "Z.-J."), ("Weinstein", "A."), ("Xu", "P.")),
            year="1997",
            title="Manin triples for Lie bialgebroids",
            kind="article",
            journal="Journal of Differential Geometry",
            volume="45",
            pages="547–574",
            arxiv="dg-ga/9508013",
            secondary=(
                "Uchino (2002) ref. [2]; Dereli & Doğan (2023) ref. [28] "
                "(no local PDF)"
            ),
            missing=("issue", "doi"),
        ),
        _r(
            key="Roytenberg1999",
            alias="Roytenberg",
            authors=(("Roytenberg", "D."),),
            year="1999",
            title="Courant algebroids, derived brackets and even symplectic supermanifolds",
            kind="thesis",
            description="Doctoral dissertation",
            institution="University of California, Berkeley",
            arxiv="math/9910078",
            secondary="Uchino (2002) ref. [4]; Dereli & Doğan (2020) ref. [20] (no local PDF)",
        ),
        _r(
            key="GrabowskiMarmo2001",
            alias="Grabowski-Marmo",
            authors=(("Grabowski", "J."), ("Marmo", "G.")),
            year="2001",
            title="Non-antisymmetric versions of Nambu-Poisson and algebroid brackets",
            kind="article",
            journal="Journal of Physics A: Mathematical and General",
            volume="34",
            pages="3803–3809",
            secondary="Uchino (2002) ref. [3] (no local PDF)",
            missing=("issue", "doi"),
        ),
        _r(
            key="KosmannSchwarzbach2004",
            alias="Kosmann-Schwarzbach",
            authors=(("Kosmann-Schwarzbach", "Y."),),
            year="2004",
            title="Derived brackets",
            kind="article",
            journal="Letters in Mathematical Physics",
            volume="69",
            pages="61–87",
            doi="10.1007/s11005-004-0608-8",
            arxiv="math/0312524",
            secondary=(
                "Çatal-Özer et al. (2025) ref. [67]; Çatal-Özer et al. (2024) ref. [90]; last page and DOI "
                "from the arXiv abstract page of math/0312524 (journal reference, DOI) (no local PDF)"
            ),
            missing=("issue",),
            caveat=(
                "AMBIGUOUS: the code cites 'Kosmann-Schwarzbach 1996' (derived "
                "brackets); no local source lists a 1996 work, only this 2004 one"
            ),
        ),
        _r(
            key="AsakawaMurakiSasaWatamura2015",
            alias="Watamura",
            authors=(("Asakawa", "T."), ("Muraki", "H."), ("Sasa", "S."), ("Watamura", "S.")),
            year="2015",
            title="Poisson-generalized geometry and R-flux",
            kind="article",
            journal="International Journal of Modern Physics A",
            volume="30",
            article_number="1550097",
            arxiv="1408.2649",
            secondary="Çatal-Özer et al. (2024) ref. [56]; Çatal-Özer et al. (2025) ref. [95] (no local PDF)",
            missing=("issue", "doi"),
            caveat="no local PDF: equation numbers cited from it are unverified",
        ),
        _r(
            key="Severa2017",
            alias="Ševera",
            authors=(("Ševera", "P."),),
            year="2017",
            title="Letters to Alan Weinstein about Courant algebroids",
            kind="preprint",
            arxiv="1707.00265",
            secondary="Çatal-Özer et al. (2022) ref. [16] (no local PDF)",
        ),
        _r(
            key="KosmannSchwarzbach2008",
            authors=(("Kosmann-Schwarzbach", "Y."),),
            year="2008",
            title="Poisson manifolds, Lie algebroids, modular classes: A survey",
            kind="article",
            journal="SIGMA",
            volume="4",
            article_number="005",
            doi="10.3842/SIGMA.2008.005",
            arxiv="0710.3098",
            secondary=(
                "arXiv:0710.3098v3 (16 Jan 2008), first page; DOI from the arXiv abstract page "
                "(no local PDF)"
            ),
        ),
        _r(
            key="Marle2008",
            authors=(("Marle", "C.-M."),),
            year="2008",
            title="Calculus on Lie algebroids, Lie groupoids and Poisson manifolds",
            kind="article",
            journal="Dissertationes Mathematicae",
            volume="457",
            arxiv="0806.0919",
            secondary=(
                "arXiv:0806.0919v3 (29 Sep 2008); journal reference from the arXiv abstract page: "
                "'Dissertationes Mathematicae 457, Institute of mathematics, Polish Academy of Sciences, "
                "Warszawa 2008' (no local PDF)"
            ),
            missing=("pages", "doi"),
            caveat=(
                "the journal reference is the author-supplied one of the arXiv abstract page; the "
                "page and section numbers cited from this work are those of arXiv v3"
            ),
        ),
        _r(
            key="McMillan2011",
            authors=(("McMillan", "A. F."),),
            year="2011",
            title="On embedding singular Poisson spaces",
            kind="thesis",
            description="Doctoral dissertation",
            institution="University of California, Berkeley",
            arxiv="1108.2207",
            secondary="arXiv:1108.2207v1 (10 Aug 2011); title page: Spring 2011 (no local PDF)",
        ),
        _r(
            key="CannasDaSilva2006",
            authors=(("Cannas da Silva", "A."),),
            year="2006",
            title="Lectures on symplectic geometry",
            kind="book",
            publisher="Springer-Verlag",
            series="Lecture Notes in Mathematics",
            series_number="1764",
            # the year is that of the author's revision, not of the printed
            # Springer-Verlag edition: the description says so in the APA
            # entry and the biblatex note, and "missing" lists the other year
            description="Year of the author's revision of January 2006; year of the printed edition not in source",
            secondary=(
                "author's revision hosted at math.mit.edu (cover: 'revised January 2006', 'Published by "
                "Springer-Verlag as number 1764 of the series Lecture Notes in Mathematics') (no local PDF)"
            ),
            missing=("year of the printed edition", "ISBN", "doi", "printed page numbers"),
            caveat=(
                "read in the author's revision of January 2006, and 2006 is the year of that revision; "
                "the printed Lecture Notes edition (year, ISBN, DOI, page numbers) was not seen, so it "
                "is cited by section and definition number only"
            ),
        ),
    )
}

#: alias (the abbreviations docstrings use) → key
ALIASES = {r.alias: r.key for r in BIBLIOGRAPHY.values() if r.alias}


# --------------------------------------------------------------------- #
# user references                                                        #
# --------------------------------------------------------------------- #
#
# A caller's own works live in a table of their own, next to (never
# inside) the library table: :data:`BIBLIOGRAPHY` stays the library's
# entries, and no user entry can replace one of them. The table is
# process-wide, like the other caller registrations
# (``register_structure_kind``, ``register_family``): a citation is a
# class attribute built when the rule class is defined, before any
# registry or engine exists, and the same rule class serves many
# engines, so its source cannot depend on which registry is active.
# A source is metadata only — nothing in the proof logic reads it — so
# the table cannot change a verdict. :func:`unregister_reference` and
# :func:`reference_scope` undo registrations (tests, notebooks).

#: key → :class:`Reference` of the caller's registered works
_USER_REFERENCES: dict = {}
#: alias → key of the caller's registered works
_USER_ALIASES: dict = {}

#: the APA templates a :class:`Reference` may select
REFERENCE_KINDS = ("article", "preprint", "thesis", "book", "unpublished")

_REGISTER_HINT = ("register it with jacopy.register_reference(key, authors=((family, initials), ...), "
                  "title=..., year=..., kind=...) and cite it with jacopy.bibliography.cite(key, locator)")

#: shown after the key of a citation whose user reference is no longer
#: registered (registered inside a reference_scope that has closed)
_GONE_MARK = "[no longer registered]"


def _lookup(key: str) -> Optional[Reference]:
    """The entry under ``key`` or alias, library first, else ``None``."""
    if key in BIBLIOGRAPHY:
        return BIBLIOGRAPHY[key]
    if key in ALIASES:
        return BIBLIOGRAPHY[ALIASES[key]]
    if key in _USER_REFERENCES:
        return _USER_REFERENCES[key]
    if key in _USER_ALIASES:
        return _USER_REFERENCES[_USER_ALIASES[key]]
    return None


def _all_references() -> Tuple[Reference, ...]:
    """Library entries, then the caller's registered ones."""
    return (*BIBLIOGRAPHY.values(), *_USER_REFERENCES.values())


def reference(key: str) -> Reference:
    """The :class:`Reference` for ``key`` (or for one of its aliases):
    a library entry or one registered with :func:`register_reference`."""
    found = _lookup(key)
    if found is not None:
        return found
    users = f"; registered user references: {sorted(_USER_REFERENCES)}" if _USER_REFERENCES else ""
    raise KeyError(
        f"unknown bibliography key {key!r}: it is neither a library reference nor a registered "
        f"user reference. To cite your own source, {_REGISTER_HINT}. "
        f"Library keys: {sorted(BIBLIOGRAPHY)}{users}"
    )


def _describe(ref: Reference) -> str:
    who = ", ".join(fam for fam, _ in ref.authors) or "no author"
    return f"{ref.key!r} ({who}, {ref.year}: {ref.title})"


def _check_reference(ref: Reference) -> None:
    """Fields a reference needs so that its APA entry is complete."""
    if not isinstance(ref.key, str) or not ref.key.strip():
        raise ValueError("a reference key must be a non-empty string")
    if not isinstance(ref.title, str) or not ref.title.strip():
        raise ValueError(f"reference {ref.key!r} needs a non-empty title")
    if not isinstance(ref.year, str) or not ref.year.strip():
        raise ValueError(f"reference {ref.key!r} needs a year (a string such as '2026', or 'n.d.')")
    if not isinstance(ref.authors, tuple) or not all(
        isinstance(a, tuple) and len(a) == 2 and all(isinstance(x, str) for x in a) and a[0]
        for a in ref.authors
    ):
        raise TypeError(
            f"reference {ref.key!r}: authors must be (family name, initials) pairs, "
            "e.g. (('Doe', 'J.'), ('Roe', 'R. S.'))")
    if ref.kind not in REFERENCE_KINDS:
        raise ValueError(f"reference {ref.key!r}: kind must be one of {REFERENCE_KINDS}, got {ref.kind!r}")
    values = {
        "kind": ref.kind, "journal": ref.journal, "volume": ref.volume, "issue": ref.issue,
        "pages": ref.pages, "article_number": ref.article_number, "doi": ref.doi, "arxiv": ref.arxiv,
        "institution": ref.institution, "description": ref.description, "pdf": ref.pdf,
        "pdf_version": ref.pdf_version, "secondary": ref.secondary, "alias": ref.alias,
        "in_text_title": ref.in_text_title, "caveat": ref.caveat, "publisher": ref.publisher,
        "series": ref.series, "series_number": ref.series_number,
    }
    needed = {"article": ("journal",), "preprint": ("arxiv",),
              "thesis": ("institution", "description"), "book": ("publisher",), "unpublished": ()}[ref.kind]
    lacking = [f for f in needed if not values[f]]
    if lacking:
        raise ValueError(
            f"reference {ref.key!r} of kind {ref.kind!r} needs {', '.join(lacking)} "
            "(or choose another kind, e.g. kind='unpublished' for a manuscript or notes)")
    for f, v in values.items():
        if not isinstance(v, str):
            raise TypeError(f"reference {ref.key!r}: field {f!r} must be a string")
    if not isinstance(ref.missing, tuple) or not all(isinstance(m, str) for m in ref.missing):
        raise TypeError(f"reference {ref.key!r}: missing must be a tuple of strings")


def register_reference(key, *, authors=None, title=None, year=None, replace: bool = False,
                       **fields) -> Reference:
    """Register one of YOUR OWN works so that :func:`cite` can cite it.

    ``key`` is a short ASCII handle (``"Doe2026"``); the other arguments
    are the fields of :class:`Reference`: ``authors`` as ``(family name,
    initials)`` pairs, ``title`` in sentence case, ``year`` (``"2026"``;
    an ``int`` is accepted), ``kind`` (``"article"`` — the default, needs
    ``journal`` — ``"preprint"`` (needs ``arxiv``), ``"thesis"`` (needs
    ``institution`` and ``description``), ``"book"`` (needs
    ``publisher``; optionally ``series`` and ``series_number``) or
    ``"unpublished"``), and
    optionally ``journal``, ``volume``, ``issue``, ``pages``,
    ``article_number``, ``doi``, ``arxiv``, ``alias`` … A ready
    :class:`Reference` may be passed instead of ``key`` and the fields.

    Returns the registered :class:`Reference`. A citation of it prints
    exactly like a library citation: next to the proof step, in the
    ``references=True`` list, in LaTeX and in Jupyter.

    Rules: a library key or alias cannot be registered (the library's
    entries are never replaced); registering the same key again with the
    same fields is a no-op (a notebook cell may run twice); different
    fields under a registered key raise :class:`ValueError` unless
    ``replace=True``. The table is process-wide; undo with
    :func:`unregister_reference` or register inside
    :func:`reference_scope`. A source is metadata only: it never changes
    a verdict, a requirement or a rule's identity.

    Note the two ``cite`` functions: :func:`jacopy.bibliography.cite`
    (this module) builds a literature citation for a ``source``
    attribute; the top-level :func:`jacopy.cite` cites a PROVEN theorem
    into an engine."""
    if isinstance(key, Reference):
        if authors is not None or title is not None or year is not None or fields:
            raise TypeError("register_reference: pass either a Reference or its fields, not both")
        ref = key
    else:
        if not isinstance(key, str):
            raise TypeError("register_reference: key must be a string or a Reference")
        if isinstance(year, int) and not isinstance(year, bool):
            year = str(year)
        if isinstance(authors, list):
            authors = tuple(authors)
        if isinstance(authors, tuple):
            authors = tuple(tuple(a) if isinstance(a, list) else a for a in authors)
        if isinstance(fields.get("missing"), list):
            fields["missing"] = tuple(fields["missing"])
        try:
            ref = Reference(key=key, authors=() if authors is None else authors,
                            year="" if year is None else year, title="" if title is None else title, **fields)
        except TypeError as exc:
            raise TypeError(f"register_reference: {exc}; the fields are those of jacopy.bibliography.Reference") from None
    _check_reference(ref)
    names = ((ref.key, "key"), (ref.alias, "alias")) if ref.alias else ((ref.key, "key"),)
    for name, what in names:
        lib =BIBLIOGRAPHY.get(name) or (BIBLIOGRAPHY[ALIASES[name]] if name in ALIASES else None)
        if lib is not None:
            raise ValueError(
                f"cannot register {what} {name!r}: it names the library reference {_describe(lib)}; "
                "user references never replace library entries — choose another key"
                + ("" if what == "key" else " or alias"))
        other_key = _USER_ALIASES.get(name) if name in _USER_ALIASES else (name if name in _USER_REFERENCES else None)
        if other_key is not None and other_key != ref.key:
            raise ValueError(
                f"cannot register {what} {name!r}: it already names the user reference "
                f"{_describe(_USER_REFERENCES[other_key])}; unregister that one first")
    old = _USER_REFERENCES.get(ref.key)
    if old is not None:
        if old == ref:
            return old
        if not replace:
            raise ValueError(
                f"user reference {ref.key!r} is already registered with different fields "
                f"({_describe(old)}); pass replace=True to replace it, or unregister_reference({ref.key!r})")
        _drop_user(ref.key)
    _USER_REFERENCES[ref.key] = ref
    if ref.alias:
        _USER_ALIASES[ref.alias] = ref.key
    return ref


def _drop_user(key: str) -> Reference:
    ref = _USER_REFERENCES.pop(key)
    if ref.alias and _USER_ALIASES.get(ref.alias) == key:
        del _USER_ALIASES[ref.alias]
    return ref


def unregister_reference(key: str) -> Reference:
    """Remove a reference registered with :func:`register_reference`
    (by key or alias) and return it. Library entries cannot be removed."""
    if key in BIBLIOGRAPHY or key in ALIASES:
        raise ValueError(f"{key!r} is a library reference; only user references can be unregistered")
    if key in _USER_ALIASES:
        key = _USER_ALIASES[key]
    if key not in _USER_REFERENCES:
        raise KeyError(f"{key!r} is not a registered user reference; registered: {sorted(_USER_REFERENCES)}")
    return _drop_user(key)


def user_references() -> Tuple[Reference, ...]:
    """The caller's registered references, in registration order."""
    return tuple(_USER_REFERENCES.values())


class reference_scope:
    """Context manager: user references registered inside the block are
    removed on exit, and the table is restored to what it was on entry
    (also after an error) — for tests and notebooks::

        with reference_scope():
            register_reference("Doe2026", authors=(("Doe", "J."),),
                               title="A lemma", year=2026, kind="unpublished")
            ...
    """

    def __enter__(self) -> "reference_scope":
        self._saved = (dict(_USER_REFERENCES), dict(_USER_ALIASES))
        return self

    def __exit__(self, *exc) -> bool:
        refs, aliases = self._saved
        _USER_REFERENCES.clear()
        _USER_REFERENCES.update(refs)
        _USER_ALIASES.clear()
        _USER_ALIASES.update(aliases)
        return False


# --------------------------------------------------------------------- #
# citations                                                              #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Citation:
    """A pointer into one reference: ``key`` plus an APA locator.

    ``locator`` is what follows the year in the in-text citation —
    ``"Proposition 2.1(i)"``, ``"Eq. (7.8)"``, ``"Section 1, axiom
    [C5]"`` — or ``""`` for a citation of the whole work. ``note`` is
    free commentary for the reader (shown in the reference block, never
    in the in-text citation)."""

    key: str
    locator: str = ""
    note: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not isinstance(self.locator, str):
            raise TypeError("Citation key and locator must be strings")
        ref = reference(self.key)  # validates; normalises an alias
        if ref.key != self.key:
            object.__setattr__(self, "key", ref.key)

    @property
    def reference(self) -> Reference:
        return reference(self.key)

    def author_year(self) -> str:
        """``Uchino, 2002`` — the APA author–date part."""
        return f"{_in_text_authors(self.reference)}, {year_label(self.reference)}"

    def in_text(self, style: str = "plain") -> str:
        """APA parenthetical citation, e.g. ``(Uchino, 2002, Proposition 2.2)``."""
        return in_text(self, style)

    def __str__(self) -> str:
        return self.in_text()


Source = Union[Citation, Tuple[Citation, ...], None]


def cite(key: str, locator: str = "", note: str = "") -> Citation:
    """Build a :class:`Citation`; ``key`` may be a key or an alias."""
    return Citation(reference(key).key, locator, note)


def as_citations(source) -> Tuple[Citation, ...]:
    """Normalise a ``source`` attribute (``None`` / one citation / an
    iterable of citations) to a tuple."""
    if source is None:
        return ()
    if isinstance(source, Citation):
        return (source,)
    bad = isinstance(source, (str, bytes, Reference))
    if not bad:
        try:
            out = tuple(source)
        except TypeError:
            bad = True
        else:
            bad = not all(isinstance(c, Citation) for c in out)
    if bad:
        raise TypeError(
            f"a source must be a Citation or a tuple of Citations built with "
            f"jacopy.bibliography.cite(key, locator), got {_short_repr(source)}. "
            f"For a work that is not in the library, {_REGISTER_HINT}")
    return out


def _short_repr(value) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_citation_source(value) -> bool:
    return isinstance(value, Citation) or (
        isinstance(value, tuple) and bool(value) and all(isinstance(c, Citation) for c in value))


def rule_source(own, owner=None):
    """The source a fired rule's step carries: the rule's own ``source``,
    else the ``source`` of the structure that owns it (a caller's
    provider may name one: the default of all its axiom rules). An
    owner attribute of that name that is not a citation, a tuple or a
    list of them (a section map's source bundle, plain text, a field
    with another meaning, a property that raises) is not a literature
    source and is ignored here: a plain-text structure source is refused
    where the caller DECLARES the structure (:func:`check_structure_source`,
    run by ``require_provider``), never at a proof step. Display
    metadata only: no verdict, requirement or key reads it."""
    if own is not None and as_citations(own):
        return own
    if owner is not None:
        try:
            inherited = getattr(owner, "source", None)
        except Exception as exc:  # an unrelated attribute of the caller's object: not a citation
            from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            inherited = None
        if isinstance(inherited, list):
            inherited = tuple(inherited)  # the forms check_structure_source accepts
        if _is_citation_source(inherited):
            return inherited
    return own


def check_structure_source(structure) -> None:
    """Validate the optional ``source`` of a caller's structure (provider
    protocol): ``None``, a :class:`Citation`, a tuple or a list of them
    (a step shows a list as a tuple); plain text is refused with the
    guidance of :func:`check_source`."""
    src = getattr(structure, "source", None)
    if isinstance(src, (str, bytes, tuple, list, Citation)):
        check_source(src)


def check_source(source) -> None:
    """Validate a ``source`` attribute when it is DECLARED (a rule class,
    an explicit assumption, a theorem), so that a plain-text source is
    refused at the declaration rather than at the first proof step.
    ``None``, a :class:`Citation` or an iterable of them passes; anything
    else raises :class:`TypeError` saying how to cite your own work."""
    as_citations(source)


def work_locators(cits) -> dict:
    """``{key: [locator, …]}`` in first-use order, each locator once; a
    locator that only names the enclosing place of another one of the
    same work (``Definition 4.1`` next to ``Definition 4.1, Eq.
    (4.4)``) is dropped as subsumed. ``[]`` = the whole work."""
    by_work: dict = {}
    for c in as_citations(cits):
        locs = by_work.setdefault(c.key, [])
        if c.locator and c.locator not in locs:
            locs.append(c.locator)
    for k, locs in by_work.items():
        by_work[k] = [l for l in locs if not any(o != l and o.startswith(l + ",") for o in locs)]
    return by_work


def in_text(source, style: str = "plain") -> str:
    """APA 7 parenthetical citation of one or several sources.

    Every cited PLACE is one author–date–locator item, and items are
    separated by semicolons (§8.12):

    * works in one parenthesis, alphabetical by the (accent-folded)
      author string, then by year;
    * a locator always follows its own author and year — two places in
      one work, or works of the same authors in different years, are
      separate items (``Dereli & Doğan, 2020, Definition 3.1; Dereli &
      Doğan, 2023, Proposition 3.7``), because a locator may itself
      contain a comma (``Definition 4.1, Eq. [4.6]``) and a bare
      ``…, 2022, Definition 4.1, Eq. [4.4], Definition 4.1, 2025, …``
      cannot be read back;
    * only works of the same authors cited WITHOUT a locator join their
      years (``Dereli & Doğan, 2020, 2023``);
    * a locator subsumed by a more specific one of the same work is
      dropped (:func:`work_locators`);
    * parentheses inside a locator become brackets (§6.9):
      ``Eq. (3.10)`` → ``Eq. [3.10]``;
    * a work with no author is cited by its italic Title-Case title.

    ``style`` selects the MARKUP only — the citation format is always
    APA 7: ``"plain"`` (no markup; ``"apa"`` is accepted as its alias),
    ``"markdown"`` or ``"latex"`` (escaped text, ``\\textit`` titles).
    Any other value raises :class:`ValueError` naming the valid ones."""
    cits = as_citations(source)
    it, esc = _fmt(style)
    if not cits:
        return ""
    by_work = work_locators(cits)
    groups: dict = {}
    gone = []  # keys whose user reference is no longer registered (a closed reference_scope)
    for k in by_work:
        if _lookup(k) is None:
            gone.append(k)
            continue
        groups.setdefault(_in_text_authors(reference(k)), []).append(k)
    parts = []
    for authors in sorted(groups, key=_fold):
        keys = sorted(groups[authors], key=lambda k: (year_label(reference(k)), k))
        head = it(esc(authors)) if not reference(keys[0]).authors else esc(authors)
        bare: list = []  # consecutive locator-free years of these authors

        def flush():
            if bare:
                parts.append(", ".join([head, *bare]))
                bare.clear()

        for k in keys:
            year = year_label(reference(k))
            if not by_work[k]:
                bare.append(year)
                continue
            flush()
            for loc in by_work[k]:
                parts.append(f"{head}, {year}, {esc(apa_locator(loc))}")
        flush()
    for k in sorted(gone):
        head = f"{esc(k)} {esc(_GONE_MARK)}"
        parts.extend([f"{head}, {esc(apa_locator(loc))}" for loc in by_work[k]] or [head])
    return "(" + "; ".join(parts) + ")"


def apa_locator(locator: str) -> str:
    """APA §6.9: inside the citation's parentheses, parentheses become
    brackets — ``Eq. (3.10)`` → ``Eq. [3.10]``."""
    return locator.replace("(", "[").replace(")", "]")


# --------------------------------------------------------------------- #
# APA 7 formatting                                                       #
# --------------------------------------------------------------------- #

_ACCENT_FOLD = str.maketrans({"ı": "i", "İ": "I", "Ç": "C", "ç": "c", "Ş": "S", "ş": "s",
                               "Ğ": "G", "ğ": "g", "Ö": "O", "ö": "o", "Ü": "U", "ü": "u"})


def _fold(text: str) -> str:
    """Alphabetising key: accents folded to the base letter (Turkish
    letters explicitly), case-insensitive — ``Çatal-Özer`` sorts as
    ``catal-ozer``, ``Ševera`` as ``severa``."""
    import unicodedata

    t = unicodedata.normalize("NFKD", text.translate(_ACCENT_FOLD))
    return "".join(c for c in t if not unicodedata.combining(c)).casefold()


def _sort_name(ref: Reference) -> str:
    """APA reference-list order: author family names (then initials), or
    the title for a work with no author."""
    import re

    raw = ref.title if not ref.authors else " ".join(f"{fam} {ini}" for fam, ini in ref.authors)
    # letter by letter, punctuation ignored
    return re.sub(r"[^\w ]", "", _fold(raw))


def _ref_sort_key(ref: Reference):
    return (_sort_name(ref), "0" if ref.year == "n.d." else ref.year, _fold(ref.title))


def _initials_needed(ref: Reference) -> bool:
    """APA §8.20: first authors with the same surname but different
    initials are cited with initials."""
    if not ref.authors:
        return False
    fam, ini = ref.authors[0]
    return any(r.authors and r.authors[0][0] == fam and r.authors[0][1] != ini
               for r in _all_references())


def _short_authors(ref: Reference, n: int) -> str:
    """First ``n`` names then "et al." (all names, with "&", when ``n``
    reaches the list length)."""
    fam = [a[0] for a in ref.authors]
    if _initials_needed(ref):
        fam[0] = f"{ref.authors[0][1]} {fam[0]}"
    if len(fam) == 1:
        return fam[0]
    if len(fam) == 2:
        return f"{fam[0]} & {fam[1]}"
    if n >= len(fam):
        return ", ".join(fam[:-1]) + ", & " + fam[-1]
    if n == 1:
        return f"{fam[0]} et al."
    return ", ".join(fam[:n]) + ", et al."


def _in_text_authors(ref: Reference) -> str:
    """The APA in-text author string: one or two names in full, three or
    more as "First et al." — extended by as many names as it takes to
    tell apart works of the same year whose author LISTS differ but
    shorten to the same form (§8.18). No author: the title (§8.14)."""
    if not ref.authors:
        return ref.in_text_title or ref.title
    if len(ref.authors) < 3:
        return _short_authors(ref, len(ref.authors))
    rivals = [r for r in _all_references()
              if r is not ref and r.year == ref.year and len(r.authors) >= 3
              and r.authors != ref.authors]
    n = 1
    while n < len(ref.authors) and any(
        _short_authors(r, n) == _short_authors(ref, n) for r in rivals
    ):
        n += 1
    return _short_authors(ref, n)


def year_label(ref: Reference) -> str:
    """The year with an APA ``a``/``b`` suffix — only for works with the
    IDENTICAL author list and year, lettered by title (§8.19)."""
    same = sorted(
        (r for r in _all_references() if r.year == ref.year and r.authors == ref.authors),
        key=lambda r: _fold(r.title),
    )
    if len(same) <= 1:
        return ref.year
    suffix = "abcdefghijklmnopqrstuvwxyz"[same.index(ref)]
    return f"{ref.year}-{suffix}" if ref.year == "n.d." else ref.year + suffix


def _author_list(ref: Reference) -> str:
    names = [f"{fam}, {ini}" if ini else fam for fam, ini in ref.authors]
    if len(names) == 1:
        return names[0]
    if len(names) <= 20:
        return ", ".join(names[:-1]) + ", & " + names[-1]
    return ", ".join(names[:19]) + ", . . . " + names[-1]


#: markup styles of :func:`in_text` / :func:`apa_reference` (the
#: citation FORMAT is always APA 7; ``"apa"`` is an alias of ``"plain"``)
TEXT_STYLES = ("plain", "markdown", "latex")


def _fmt(style: str):
    """Italic / escaping helpers for ``style`` in plain|markdown|latex
    (``"apa"`` = ``"plain"``)."""
    if style in ("plain", "apa"):
        return (lambda s: s), (lambda s: s)
    if style == "markdown":
        return (lambda s: f"*{s}*"), (lambda s: s)
    if style == "sentinel":  # internal: italics marked by \x01 … \x02
        return (lambda s: f"\x01{s}\x02"), (lambda s: s)
    if style == "latex":
        from jacopy.display.latex import text_to_latex

        return (lambda s: r"\textit{" + s + "}"), text_to_latex
    raise ValueError(
        f"unknown style {style!r}: expected one of {TEXT_STYLES} — the style "
        "selects markup only, the format is always APA 7 ('apa' is accepted "
        "as an alias of 'plain'); for biblatex \\parencite commands use "
        "jacopy.display.latex.cite_to_latex(source, style='biblatex')"
    )


def _end(s: str) -> str:
    return s if s.endswith((".", "?", "!", "…")) else s + "."


def apa_reference(key_or_ref, style: str = "plain") -> str:
    """The APA 7 reference-list entry for a key / :class:`Reference`.

    ``style``: ``"plain"`` (no markup; alias ``"apa"``), ``"markdown"``
    (``*italics*``) or ``"latex"`` (``\\textit``, escaped text). A field the sources do
    not give is printed as ``[<field> not in source]``."""
    ref = key_or_ref if isinstance(key_or_ref, Reference) else reference(key_or_ref)
    it, esc = _fmt(style)
    url = ""
    if ref.doi:
        url = f"https://doi.org/{ref.doi}"
    elif ref.arxiv:
        url = f"https://doi.org/10.48550/arXiv.{ref.arxiv}"
    if not ref.authors:
        # APA 7 work with no author: the title moves to the author slot
        desc = f" [{ref.description}]" if ref.description else ""
        return f"{it(esc(ref.title))}{esc(desc)}. ({year_label(ref)})."
    authors = _author_list(ref)
    if not authors.endswith("."):
        authors += "."
    head = f"{esc(authors)} ({year_label(ref)}). "
    gaps = [m for m in ref.missing if m in ("issue", "pages", "volume", "last page", "doi")]
    if ref.kind == "article":
        title = esc(_end(ref.title))
        venue = it(esc(ref.journal))
        vol = it(ref.volume) if ref.volume else ""
        if ref.issue:
            vol += f"({ref.issue})"
        bits = [venue]
        if vol:
            bits.append(vol)
        if ref.pages:
            bits.append(esc(ref.pages))
        elif ref.article_number:
            bits.append(f"Article {ref.article_number}")
        body = f"{head}{title} " + ", ".join(bits) + "."
        if gaps:
            names = ", ".join("DOI" if g == "doi" else g for g in gaps)
            body += " " + esc(f"[{names} not in source]")
        if ref.doi:
            body += f" https://doi.org/{ref.doi}"
        elif ref.arxiv:
            # no DOI in the sources: the arXiv identifier of the preprint
            body += f" arXiv:{ref.arxiv}"
        return body
    if ref.kind == "preprint":
        return f"{head}{it(esc(ref.title))} (arXiv:{ref.arxiv}). arXiv. {url}"
    if ref.kind == "thesis":
        desc = f"[{ref.description}, {ref.institution}]"
        tail = f" arXiv. {url}" if url else ""
        return f"{head}{it(esc(ref.title))} {esc(desc)}.{tail}"
    if ref.kind == "book":
        # APA 7 book in a series: Title (Series, Vol. n) [description]. Publisher.
        series = ""
        if ref.series:
            series = f" ({ref.series}, Vol. {ref.series_number})" if ref.series_number else f" ({ref.series})"
        desc = f" [{ref.description}]" if ref.description else ""
        body = f"{head}{it(esc(ref.title))}{esc(series)}{esc(desc)}. {esc(_end(ref.publisher))}"
        if gaps:
            names = ", ".join("DOI" if g == "doi" else g for g in gaps)
            body += " " + esc(f"[{names} not in source]")
        if ref.doi:
            body += f" https://doi.org/{ref.doi}"
        return body
    # unpublished material with an author
    desc = f" [{ref.description}]" if ref.description else ""
    return f"{head}{it(esc(ref.title))}{esc(desc)}."


# --------------------------------------------------------------------- #
# collecting the sources of a chain                                      #
# --------------------------------------------------------------------- #


def step_sources(step) -> Tuple[Citation, ...]:
    """The citations a :class:`ProofStep` carries (``()`` if none)."""
    return as_citations(getattr(step, "source", None))


def chain_sources(steps: Iterable, *, recurse: bool = True) -> Tuple[Citation, ...]:
    """Every distinct citation in ``steps`` (and, with ``recurse``,
    their children), in first-use order."""
    seen: dict = {}

    def walk(ss):
        for s in ss:
            for c in step_sources(s):
                seen.setdefault((c.key, c.locator), c)
            if recurse:
                walk(getattr(s, "children", ()))

    walk(steps)
    return tuple(seen.values())


def cited_references(citations: Iterable[Citation]) -> Tuple[Reference, ...]:
    """The distinct references behind ``citations``, APA-ordered
    (alphabetical by first author, then year). A citation whose user
    reference is no longer registered (a closed :class:`reference_scope`)
    has no reference to list and is skipped."""
    refs = {c.key: _lookup(c.key) for c in citations}
    return tuple(sorted((r for r in refs.values() if r is not None), key=_ref_sort_key))


def references_block(citations: Iterable[Citation], style: str = "plain") -> str:
    """A ``References`` block (APA list) for ``citations``; a citation
    whose user reference is no longer registered is listed by its key
    and ``[no longer registered]``."""
    citations = tuple(citations)
    refs = cited_references(citations)
    gone = sorted({c.key for c in citations if _lookup(c.key) is None})
    if not refs and not gone:
        return ""
    _, esc = _fmt(style)
    lines = [apa_reference(r, style) for r in refs] + [f"{esc(k)} {esc(_GONE_MARK)}" for k in gone]
    return "References\n" + "\n".join(lines)


# --------------------------------------------------------------------- #
# BibTeX / biblatex-apa export                                           #
# --------------------------------------------------------------------- #


def _bib_protect(title: str) -> str:
    """Brace every word that carries a capital — the first word, the word
    after a colon and every proper noun (Courant, Lie, Pre-metric-Bourbaki,
    M-theory, Drinfel’d …) — so biblatex-apa's sentence casing can change
    none of them."""
    import re

    out = []
    for w in title.split(" "):
        if any(c.isupper() for c in w):
            core = w.rstrip(":,.;")
            w = "{" + core + "}" + w[len(core):]
        out.append(w)
    return " ".join(out)


def bibtex_entry(key_or_ref) -> str:
    """One biblatex entry (UTF-8, for ``biblatex`` + ``style=apa`` +
    biber), generated from the same structured fields as
    :func:`apa_reference`."""
    ref = key_or_ref if isinstance(key_or_ref, Reference) else reference(key_or_ref)
    fields = []
    if ref.authors:
        fields.append(("author", " and ".join(f"{fam}, {ini}" if ini else "{" + fam + "}" for fam, ini in ref.authors)))
    fields.append(("title", _bib_protect(ref.title)))
    if ref.year != "n.d.":
        fields.append(("date", ref.year))
    if ref.kind == "article":
        etype = "article"
        fields.append(("journaltitle", ref.journal))
        if ref.volume:
            fields.append(("volume", ref.volume))
        if ref.issue:
            fields.append(("number", ref.issue))
        if ref.pages:
            fields.append(("pages", ref.pages.replace("–", "--")))
        elif ref.article_number:
            fields.append(("eid", ref.article_number))
    elif ref.kind == "preprint":
        etype = "online"
        fields.append(("eprinttype", "arxiv"))
        fields.append(("eprint", ref.arxiv))
    elif ref.kind == "thesis":
        etype = "thesis"
        fields.append(("type", "phdthesis"))
        fields.append(("institution", ref.institution))
    elif ref.kind == "book":
        etype = "book"
        fields.append(("publisher", ref.publisher))
        if ref.series:
            fields.append(("series", ref.series))
        if ref.series_number:
            fields.append(("number", ref.series_number))
        if ref.description:
            fields.append(("note", ref.description))
    else:
        etype = "unpublished"
        if ref.description:
            fields.append(("note", ref.description))
    if ref.doi:
        fields.append(("doi", ref.doi))
    elif ref.arxiv and ref.kind != "preprint":
        fields.append(("eprinttype", "arxiv"))
        fields.append(("eprint", ref.arxiv))
    if ref.kind in ("preprint", "thesis") and ref.arxiv and not ref.doi:
        fields.append(("doi", f"10.48550/arXiv.{ref.arxiv}"))
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields)
    return f"@{etype}{{{ref.key},\n{body}\n}}\n"


def bibtex_entries(citations: Iterable[Citation]) -> str:
    """The ``.bib`` text of the works behind ``citations``."""
    return "".join(bibtex_entry(r) for r in cited_references(citations))


__all__ = [
    "ALIASES",
    "BIBLIOGRAPHY",
    "Citation",
    "Reference",
    "apa_reference",
    "as_citations",
    "bibtex_entries",
    "bibtex_entry",
    "REFERENCE_KINDS",
    "chain_sources",
    "check_source",
    "check_structure_source",
    "cite",
    "cited_references",
    "in_text",
    "reference",
    "reference_scope",
    "references_block",
    "register_reference",
    "rule_source",
    "step_sources",
    "unregister_reference",
    "user_references",
    "year_label",
]
