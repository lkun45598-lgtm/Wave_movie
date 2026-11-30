# AGUTeX manuscript for Geophysical Research Letters

This directory contains the single-column, line-numbered review draft of
*Wavelet-Domain Residual-Shifting Diffusion for Three-Component Seismic
Wavefield Super-Resolution*.

The manuscript uses the official 2019 AGUTeX class selected for the Overleaf
GRL template:

```tex
\documentclass[draft]{agujournal2019}
```

Compile the paper with:

```bash
latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Compile the separate Supporting Information with:

```bash
latexmk -g -pdf -interaction=nonstopmode -halt-on-error supporting_information.tex
```

`main.tex` is the root document, `main.bib` contains the references, and the
scientific text is split across `sections/`. Tables and figures are stored in
their corresponding subdirectories. The author list, corresponding-author
metadata, acknowledgments, and permanent code/data availability identifiers
must be finalized before submission.

Any `cvpr.sty` or `ieeenat_fullname.bst` files retained from the original
archive are legacy artifacts and are not loaded by the AGUTeX draft.
