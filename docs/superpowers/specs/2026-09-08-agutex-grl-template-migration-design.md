# AGUTeX GRL Template Migration Design

## Objective

Convert the authoritative manuscript at
`JGR_Diffusion_model_for_Wavlet_resshift/` from its current CVPR article
wrapper to the official AGUTeX submission format for *Geophysical Research
Letters*. The resulting `main.tex` must use the single-column draft layout
with line numbers and compile both locally and after upload to Overleaf.

## Migration Strategy

The migration is performed in place. The official files required by the
Overleaf AGUTeX template are added to the manuscript directory, and the CVPR
wrapper in `main.tex` is replaced by an AGU journal wrapper. Existing section,
table, figure, and bibliography source files remain the source of manuscript
content.

The original ZIP archive remains unchanged and is the recovery source for the
pre-migration state. No second active CVPR root document is introduced because
two competing entry points would make subsequent edits ambiguous.

## AGU Document Structure

The new root document uses `\documentclass[draft]{agujournal2019}` and declares
`\journalname{Geophysical Research Letters}`. It contains, in AGUTeX order:

1. title;
2. authors, affiliations, and corresponding-author metadata;
3. three concise key points;
4. the existing scientific abstract;
5. a plain-language summary;
6. the existing main-text section inputs;
7. acknowledgments;
8. an Open Research statement;
9. the existing `main.bib` bibliography.

The draft is single-column and line-numbered. The author names, affiliations,
email addresses, repository URL, and persistent data identifier are not
invented. Existing anonymized author placeholders are mapped to valid AGUTeX
commands, while missing submission metadata is identified in comments that do
not prevent compilation.

## Content Preservation

The migration does not change scientific claims, metric values, equations,
citations, model names, or experimental conclusions. Existing modular section
files remain in their current order. Key points and the plain-language summary
are concise restatements of claims already present in the abstract and
experiments; they introduce no new quantitative result.

CVPR-only settings are removed from the active compilation path, including the
CVPR package, conference identifiers, paper ID, CVPR-specific hyperlink
settings, and IEEE bibliography style. Only packages required by the existing
math, algorithms, tables, and graphics are retained, subject to AGUTeX
compatibility. AGUTeX controls captions, page geometry, typography, hyperlinks,
and bibliography formatting.

## Compatibility Handling

The migration checks all current source files for constructs that depend on a
two-column computer-vision template. Starred figures and tables are retained
when AGUTeX accepts them and converted to their unstarred equivalents only when
the draft class requires it. Custom macros used by existing sections are kept
in a small manuscript preamble without overriding AGU layout rules.

The template's bibliography style and class dependencies are stored locally so
the project does not depend on a system-wide TeX installation or a private
Overleaf project. Files unrelated to the active AGUTeX build may remain in the
directory for provenance, but `main.tex` must not load them.

## Validation

The migrated project is accepted only when:

- `main.tex` loads `agujournal2019` in draft mode and names GRL;
- the generated PDF is single-column and displays line numbers;
- title, author, affiliation, key-points, abstract, plain-language-summary,
  acknowledgments, Open Research, and references sections are present;
- every existing section, table, figure, equation, citation, and cross-reference
  resolves without a fatal LaTeX error;
- the log contains no undefined citations or references introduced by the
  migration;
- the active source no longer loads CVPR or IEEE formatting;
- representative pages are visually inspected for clipped tables, oversized
  figures, broken captions, and algorithm incompatibilities.

Warnings caused solely by unresolved author or repository metadata are
reported explicitly rather than filled with fabricated information.

