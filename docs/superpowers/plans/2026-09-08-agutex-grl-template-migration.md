# AGUTeX GRL Template Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert `JGR_Diffusion_model_for_Wavlet_resshift` into a self-contained, compilable AGUTeX draft manuscript for submission to *Geophysical Research Letters*.

**Architecture:** Install the 2019 AGU journal class used by the selected Overleaf template, replace only the CVPR root wrapper and preamble, and retain the existing modular scientific content. Validate the migration through source assertions, a complete BibTeX build, log inspection, and visual inspection of the generated PDF rather than adding test files.

**Tech Stack:** AGUTeX `agujournal2019`, pdfLaTeX, BibTeX/apacite, latexmk, existing LaTeX section/table/figure sources.

---

### Task 1: Install The AGUTeX Template Dependency

**Files:**
- Create: `JGR_Diffusion_model_for_Wavlet_resshift/agujournal2019.cls`

- [ ] **Step 1: Copy the inspected AGUTeX class into the manuscript**

Use the `agujournal2019.cls` retrieved from the public AGUTeX template copy at
`/tmp/agutex_grl_template_20260908/agujournal2019.cls`. Preserve the class file
byte for byte rather than rewriting template internals.

- [ ] **Step 2: Verify class identity and dependencies**

Run:

```bash
head -n 35 JGR_Diffusion_model_for_Wavlet_resshift/agujournal2019.cls
kpsewhich apacite.sty
kpsewhich lineno.sty
```

Expected: the class reports the April 16, 2019 AGU version and both required
packages resolve locally.

### Task 2: Replace The CVPR Root With A GRL Draft Root

**Files:**
- Modify: `JGR_Diffusion_model_for_Wavlet_resshift/main.tex`
- Modify: `JGR_Diffusion_model_for_Wavlet_resshift/preamble.tex`

- [ ] **Step 1: Install the AGU document header**

Replace the CVPR class, package, paper ID, conference metadata, author syntax,
hyperlink configuration, and IEEE bibliography style with:

```tex
\documentclass[draft]{agujournal2019}
\usepackage{amsmath,amssymb,mathtools,bm}
\usepackage{booktabs,multirow,threeparttable}
\usepackage{algorithm}
\usepackage[noend]{algpseudocode}
\usepackage{microtype}
\usepackage{url}
\graphicspath{{figures/source/}{figures/}}
\input{preamble}

\journalname{Geophysical Research Letters}
\begin{document}
```

Do not load `cvpr`, `caption`, `hyperref`, `geometry`, or an explicit
bibliography style; AGUTeX owns those functions.

- [ ] **Step 2: Map manuscript metadata to AGU commands**

Keep the current title. Represent the anonymized authors with `\authors`,
`\affil`, `\affiliation`, and `\correspondingauthor`. Keep existing affiliation
text and email placeholders without inventing identities. Add comments next to
the placeholders stating that they must be finalized before submission.

- [ ] **Step 3: Add GRL front matter**

Add three key points, each containing one claim already supported by the
experiments:

```tex
\begin{keypoints}
\item Native coarse-grid simulations can be refined into fine-grid three-component displacement responses on held-out source scenarios
\item Wavelet-domain residual-shifting diffusion improves spatial reconstruction strong-amplitude fidelity and displacement-spectrum agreement
\item Peak displacement waveform phase and sampled peak timing are retained within the evaluated regional simulation setting
\end{keypoints}
```

After the existing abstract input, add a `\section*{Plain Language Summary}`
that explains the cost-resolution problem, independent coarse/fine simulations,
the proposed reconstruction, and the limited evaluated scope without formulas
or unsupported acceleration claims.

- [ ] **Step 4: Add AGU back matter**

Use `\acknowledgments` with a non-fabricated author placeholder. Add an
`\section*{Open Research}` statement that says the code and paired simulation
data availability information will be supplied before submission; do not claim
that unpublished data already have a DOI. End with `\bibliography{main}` only.

- [ ] **Step 5: Reduce `preamble.tex` to compatible macros**

Retain only the red/todo commands and harmless math helpers used by section
files. Remove comments and recommendations that assume CVPR page limits or
caption behavior.

### Task 3: Resolve AGUTeX Source Compatibility

**Files:**
- Modify only as required: `JGR_Diffusion_model_for_Wavlet_resshift/sections/*.tex`
- Modify only as required: `JGR_Diffusion_model_for_Wavlet_resshift/tables/*.tex`
- Modify only as required: `JGR_Diffusion_model_for_Wavlet_resshift/figures/code/*.tex`

- [ ] **Step 1: Run the first complete build**

Run:

```bash
cd JGR_Diffusion_model_for_Wavlet_resshift
latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Expected at this stage: either a complete PDF or a concrete incompatibility
that identifies the exact source construct requiring adjustment.

- [ ] **Step 2: Apply only evidence-driven compatibility fixes**

For each fatal error, identify the failing command from `main.log` and make the
smallest correction. Likely allowed corrections are converting `figure*` or
`table*` to their single-column forms, removing unsupported placement flags,
or replacing a CVPR-only command. Do not revise scientific prose or numeric
results as part of template compatibility.

- [ ] **Step 3: Rebuild until the document completes**

Repeat the latexmk command after each isolated fix. Stop only when it exits 0
and `main.pdf` is produced.

### Task 4: Verify Submission Layout And Content Preservation

**Files:**
- Generated: `JGR_Diffusion_model_for_Wavlet_resshift/main.pdf`

- [ ] **Step 1: Assert the active template and required GRL sections**

Run:

```bash
rg -n '\\documentclass\[draft\]\{agujournal2019\}|\\journalname\{Geophysical Research Letters\}|\\begin\{keypoints\}|Plain Language Summary|\\acknowledgments|Open Research|\\bibliography\{main\}' JGR_Diffusion_model_for_Wavlet_resshift/main.tex
rg -n 'cvpr|paperID|confName|bibliographystyle\{ieeenat' JGR_Diffusion_model_for_Wavlet_resshift/main.tex
```

Expected: every AGU requirement is found and no active CVPR/IEEE formatting is
found.

- [ ] **Step 2: Inspect the build log**

Run:

```bash
rg -n -i 'LaTeX Error|Undefined control sequence|Citation.*undefined|Reference.*undefined|There were undefined' JGR_Diffusion_model_for_Wavlet_resshift/main.log
```

Expected: no fatal error and no undefined citation or reference introduced by
the migration. Existing overfull boxes are recorded and corrected only when
they visibly clip content.

- [ ] **Step 3: Confirm draft layout from the generated PDF**

Rasterize the first page and representative pages containing a wide table,
figure, equation, and references. Visually verify a single text column, line
numbers, readable author/front matter, non-clipped floats, and formatted
references.

- [ ] **Step 4: Compare scientific content boundaries**

Confirm that all eight existing section inputs, five tables, existing figures,
`main.bib`, and reported metric values remain present. Report author,
acknowledgment, code URL, and data DOI placeholders as submission metadata that
the authors still need to provide.

