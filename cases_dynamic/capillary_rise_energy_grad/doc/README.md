# Explanatory note: the energy-gradient contact line, its three-interface extension, and the literature

`main.pdf` (21 pages) is a human-readable companion to the two slide decks
in `../presentation/`.  It was written on 2026-10-05 after the author asked
for (1) a slower explanation of the model, in particular of the dual
contact-line lengths `l_c` and their sum `P_h`, (2) a clean, separate
description of the three-interface model (all variables and their origin,
the Onsager derivation, its predictive use, and the algorithm that moves the
mesh), and (3) a re-derivation of the literature results of slide 16 and the
chain from a Gibbs free energy model to a predictive friction for mixtures.

```
doc/
  main.tex                         preamble, abstract, \input of the sections
  sections/01_model.tex            Section 1: the model, l_c, P_h, global balance, Jurin height
  sections/02_three_interface.tex  Section 2: three-interface model, variables, Onsager, algorithm
  sections/03_literature.tex       Section 3: slide 16 re-derived (Blake 2002, Blake & Batts 2019)
  sections/predictive_chain.tex    Section 4: where T enters, zeta/mu, Gibbs energy -> friction chain, MD
  predictive_chain_numbers.py      every number of Section 4, computed from the tables in ../lit/
  references.bib                   papers read (PDFs in ../lit/)
  references_predictive.bib        Section 4 references: Long2026 (read) + 17 entries whose
                                   existence was verified through Crossref but whose content
                                   is cited from general knowledge (marked in the % comments)
  latexmkrc
  _render/                         page PNGs (pdftoppm -r 70), for checking the layout
```

Build:

```bash
cd cases_dynamic/capillary_rise_energy_grad/doc && latexmk -pdf -interaction=nonstopmode main.tex
/home/endres/anaconda3/envs/ddg/bin/python predictive_chain_numbers.py   # prints the Section 4 numbers
```

Figures are the house-style figures of the second deck
(`../presentation/media2/`, regenerated from `../results/*.json` by
`../presentation/make_deck2_media.py`); no figure is produced here.  Every
`\cite` carries a comment with the page of the PDF in `../lit/` and the
claim taken from it; statements without a verifiable source are marked
`[Citation needed]` (one, the mixture combining rule for the polar and
dispersive tension components) or as unverified in the text.  Plain
BibTeX with natbib (biber is not installed).  No em dashes.

Correction made while writing Section 4 (2026-10-05): the
Fernández-Toledano MD barrier fraction was quoted as 0.48 in
`../ZETA_SCALING.md`, `../lit/README.md` and the second deck; that was a
zero-intercept fit caused by an unscaled design matrix in
`../lit_comparison.py`.  The two-parameter fit gives slope 0.190 nm² and
a fraction of about 1 (1.23 for the lattice spacing, 1.03 for the jump
distance).  Script and documents were corrected; `_scratch/` holds the
subagent's standalone compile and can be deleted.
