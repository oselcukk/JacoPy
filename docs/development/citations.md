# Literature citations

JacoPy's rules and theorems cite the works they are drawn from. This
page describes how those citations are attached to the code, how each
label was checked, and which questions remain open. The bibliography
for readers is on the [bibliography page](../reference/bibliography.md).

Rules and theorems carry their source as data (`Definition.source`,
`Theorem.source`, built with `jacopy.bibliography.cite`); the engine
copies it onto each proof step, and the ASCII and LaTeX renderers print
it as an APA 7 in-text citation, for example
`(Liu et al., 1997; Uchino, 2002, Section 1, axiom [C5])`. The reference
list below is generated from `jacopy/bibliography.py` (test:
`tests/test_citations.py`).

## How labels were checked

Every label the code uses ([C1]-[C5], (L), (7.8), Definition 7.1,
Lemma 9.1, Uchino Proposition 2.2, and so on) was compared with the text
of the cited work. Quotes are kept to one short line. Each label was
given one of these statuses:

* **verified**: the number and the content match the work;
* **number corrected**: JacoPy cited the right work under the wrong
  number; the label in JacoPy was corrected;
* **work corrected**: JacoPy attributed the number to the wrong work;
  the label in JacoPy was corrected;
* **label not found**: the label JacoPy used does not occur in the work;
  JacoPy's label was corrected or replaced;
* **ambiguous**: the status cannot be decided from the text;
* **secondary source only**: the work was not consulted directly; its
  fields and the cited claims come from a secondary source;
* **other**: not a number check (wording or over-claims in JacoPy's own
  descriptions, which were corrected; file-name or style citations; and
  rules that had no label and were given a verified source).

| scope | verified | number corrected | work corrected | label not found | ambiguous | secondary source only | other | total |
|---|---|---|---|---|---|---|---|---|
| Uchino (2002), LWX, Roytenberg and other works consulted through secondary sources: generalized and Courant modules | 27 | 0 | 0 | 0 | 0 | 4 | 2 | 33 |
| Çatal-Özer, Dereli & Doğan (2022) [B]: Bourbaki modules | 30 | 1 | 0 | 1 | 0 | 2 | 0 | 34 |
| Dereli & Doğan (2020) [MC], Dereli & Doğan (2023) [ADM], B §4 and other sources: central, metric-affine, Poisson | 43 | 3 | 1 | 1 | 2 | 2 | 8 | 60 |
| Çatal-Özer, Doğan & Yetişmişoğlu (2024) [DD] and (2025) [TW]: Drinfel'd package | 36 | 8 | 2 | 2 | 3 | 2 | 1 | 54 |
| all | 136 | 12 | 3 | 4 | 5 | 10 | 11 | 181 |

## References (APA 7)

Generated from `jacopy/bibliography.py`. Fields come from the title page
of the work or, for works consulted through a secondary source, from the
reference list named in the entry's `secondary` field. A bracketed gap
marks a field that no source gives.

<!-- references:begin -->

Asakawa, T., Muraki, H., Sasa, S., & Watamura, S. (2015). Poisson-generalized geometry and R-flux. *International Journal of Modern Physics A*, *30*, Article 1550097. [issue, DOI not in source] arXiv:1408.2649

Cannas da Silva, A. (2006). *Lectures on symplectic geometry* (Lecture Notes in Mathematics, Vol. 1764) [Year of the author's revision of January 2006; year of the printed edition not in source]. Springer-Verlag. [DOI not in source]

Çatal-Özer, A., Dereli, T., & Doğan, K. (2022). *Pre-metric-Bourbaki algebroids: Cartan calculus for M-theory* (arXiv:2210.00548). arXiv. https://doi.org/10.48550/arXiv.2210.00548

Çatal-Özer, A., Doğan, K., & Yetişmişoğlu, C. (2024). Drinfel’d double of bialgebroids for string and M theories: Dual calculus framework. *Journal of High Energy Physics*, *2024*(7), Article 030. https://doi.org/10.1007/JHEP07(2024)030

Çatal-Özer, A., Doğan, K., & Yetişmişoğlu, C. (2025). Drinfel’d doubles, twists and all that… in stringy geometry and M theory. *Journal of High Energy Physics*, *2025*(1), Article 192. https://doi.org/10.1007/JHEP01(2025)192

Dereli, T., & Doğan, K. (2020). *Metric-connection geometries on pre-Leibniz algebroids: A search for geometrical structure in string models* (arXiv:2006.05957). arXiv. https://doi.org/10.48550/arXiv.2006.05957

Dereli, T., & Doğan, K. (2023). ‘Anti-commutable’ local pre-Leibniz algebroids and admissible connections. *Journal of Geometry and Physics*, *186*, Article 104752. https://doi.org/10.1016/j.geomphys.2023.104752

Grabowski, J., & Marmo, G. (2001). Non-antisymmetric versions of Nambu-Poisson and algebroid brackets. *Journal of Physics A: Mathematical and General*, *34*, 3803–3809. [issue, DOI not in source]

Kosmann-Schwarzbach, Y. (2004). Derived brackets. *Letters in Mathematical Physics*, *69*, 61–87. [issue not in source] https://doi.org/10.1007/s11005-004-0608-8

Kosmann-Schwarzbach, Y. (2008). Poisson manifolds, Lie algebroids, modular classes: A survey. *SIGMA*, *4*, Article 005. https://doi.org/10.3842/SIGMA.2008.005

Liu, Z.-J., Weinstein, A., & Xu, P. (1997). Manin triples for Lie bialgebroids. *Journal of Differential Geometry*, *45*, 547–574. [issue, DOI not in source] arXiv:dg-ga/9508013

Marle, C.-M. (2008). Calculus on Lie algebroids, Lie groupoids and Poisson manifolds. *Dissertationes Mathematicae*, *457*. [pages, DOI not in source] arXiv:0806.0919

McMillan, A. F. (2011). *On embedding singular Poisson spaces* [Doctoral dissertation, University of California, Berkeley]. arXiv. https://doi.org/10.48550/arXiv.1108.2207

Roytenberg, D. (1999). *Courant algebroids, derived brackets and even symplectic supermanifolds* [Doctoral dissertation, University of California, Berkeley]. arXiv. https://doi.org/10.48550/arXiv.math/9910078

Ševera, P. (2017). *Letters to Alan Weinstein about Courant algebroids* (arXiv:1707.00265). arXiv. https://doi.org/10.48550/arXiv.1707.00265

Uchino, K. (2002). *Remarks on the definition of a Courant algebroid* (arXiv:math/0204010). arXiv. https://doi.org/10.48550/arXiv.math/0204010

<!-- references:end -->

## Sources of the reference fields

| key | alias | fields taken from | missing fields | caveat |
|---|---|---|---|---|
| `AsakawaMurakiSasaWatamura2015` | Watamura | Çatal-Özer et al. (2024) ref. [56]; Çatal-Özer et al. (2025) ref. [95] | issue, doi | secondary source only: equation numbers cited from it are unverified |
| `CannasDaSilva2006` | — | cover of the author's revision hosted at math.mit.edu ("revised January 2006"; "Published by Springer-Verlag as number 1764 of the series Lecture Notes in Mathematics") | year of the printed edition, ISBN, doi, printed page numbers | the printed Lecture Notes edition was not seen: cited by section and definition number only |
| `CatalOzerDereliDogan2022` | B | title page (arXiv v1, 2 Oct 2022) | — | — |
| `CatalOzerDoganYetismisoglu2024` | DD | title page (journal version) | — | — |
| `CatalOzerDoganYetismisoglu2025` | TW | title page (journal version) | — | — |
| `DereliDogan2020` | MC | title page (arXiv v1, 10 Jun 2020) | — | — |
| `DereliDogan2023` | ADM | title page (journal version) | — | — |
| `GrabowskiMarmo2001` | Grabowski-Marmo | Uchino (2002) ref. [3] | issue, doi | — |
| `KosmannSchwarzbach2004` | Kosmann-Schwarzbach | Çatal-Özer et al. (2025) ref. [67]; Çatal-Özer et al. (2024) ref. [90]; last page and DOI: arXiv abstract page of math/0312524 | issue | ambiguous: the code cites "Kosmann-Schwarzbach 1996" (derived brackets); the sources consulted list only this 2004 work |
| `KosmannSchwarzbach2008` | — | first page of arXiv:0710.3098v3 (16 Jan 2008); DOI from the arXiv abstract page | — | — |
| `LiuWeinsteinXu1997` | LWX | Uchino (2002) ref. [2]; Dereli & Doğan (2023) ref. [28] | issue, doi | — |
| `Marle2008` | — | arXiv:0806.0919v3 (29 Sep 2008); journal reference from the arXiv abstract page | pages, doi | the journal reference is the author-supplied one; page and section numbers cited from this work are those of arXiv v3 |
| `McMillan2011` | — | arXiv:1108.2207v1 (10 Aug 2011), title page | — | a doctoral dissertation, not a refereed journal |
| `Roytenberg1999` | Roytenberg | Uchino (2002) ref. [4]; Dereli & Doğan (2020) ref. [20] | — | — |
| `Severa2017` | Ševera | Çatal-Özer et al. (2022) ref. [16] | — | — |
| `Uchino2002` | Uchino | title page (arXiv v4, 27 Apr 2002) | — | — |

## Open questions

- **Watamura et al., arXiv:1408.2649.** Cited with the reference fields
  of the secondary sources (`AsakawaMurakiSasaWatamura2015`). The work
  was not consulted directly, so every section or equation number cited
  from it (§2.2, §3, (2.6)-(2.7)) is unverified.
- **Kosmann-Schwarzbach 1996 or 2004.** `brackets/derived.py` and
  `proof/strategies.py` name "Kosmann-Schwarzbach 1996" for the
  derived-bracket theorem, but the sources consulted list only
  "Derived brackets" (2004, `KosmannSchwarzbach2004`). The citation is
  left as written until the intended work is confirmed.
- **Two cited conventions differ from JacoPy's by a sign.** The declared
  compatibility `π = ω⁻¹` (`SharpFlatIdentityDeclaration`) cites
  Kosmann-Schwarzbach (2008), Sect. 7.4, whose sign convention for ω is
  the opposite one (the rule's docstring states the translation), and
  the decomposable multivector interior
  (`MultivectorInteriorDecomposableDefinition`) cites Marle (2008),
  Sect. 4.2.3(iv)–(vi), whose composition order is the reverse one
  (a factor (−1)^{p(p−1)/2}). The degree-0 part of the tilde interior,
  `ι̃_α f → 0`, is a library convention with no source.
- **Unpublished manuscript.** Equation numbers (4.10)–(4.15) in the
  exceptional-twist modules are numbers of an unpublished manuscript (in
  preparation), written "manuscript Eq. (…)"; they are unverified and
  the work has no entry in the reference table.
