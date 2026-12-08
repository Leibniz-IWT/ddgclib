# Slide deck: energy-gradient three-phase contact line

`three_phase_contact_line.pptx` (13 slides, 16:9, about 4.3 MiB) summarises
THEORY.md and the results of this case in the notation of
`../Three_phase_angles.pdf` (Θ_C, Θ_Local, γ_LG, **f**_i, HNdA_i, **F**_b = −∇U).
The three capillary-rise models are named, not lettered:

| deck name | THEORY.md / README.md |
|---|---|
| Washburn model | Level A |
| spherical-cap model | Level B |
| DDG thin-film model | Level C |

Leibniz-IWT house style: the deck is laid onto the departmental master
(`Inhalt` and `1_Ende` layouts) carried by
`cases_mean_flow/equil_bubble/manuscript/slides/bubble_detachment_mars_iwt.pptx`,
whose slides are dropped at build time; Arial, orange `EB811B`, dark red
`B0282C`, grey `484747`.  The two videos on slide 11 are embedded H.264 MP4
with PowerPoint's click-to-play timing.

Rebuild (post-processes `../results/` only, nothing is re-simulated):

```bash
python cases_dynamic/capillary_rise_energy_grad/presentation/make_deck_media.py   # media/ (LaTeX, ffmpeg)
python cases_dynamic/capillary_rise_energy_grad/presentation/build_deck.py        # python-pptx
```

`make_deck_media.py --no-video` skips the two videos (about 2 min).

## Second deck: mesh-independent contact line

`mesh_independent_contact_line.pptx` (19 slides, 16:9, October 2026, about
7 MiB) is the sequel to the deck above, not a replacement.  It presents the
contact vertex of the volume-constrained discrete problem and the exact
global balance with the two further choices that make the tube exact (axial
contact degree of freedom, perimeter-consistent boundary polygon; THEORY.md
Section 2.4), the mesh-independence results (README.md Results 6), the
data-free self-comparison (README.md Results 7, slides 8 to 12), the
three-interface contact-line model and the decision to develop it (THEORY.md
Section 3c), and the negative results: no gain from the extra dissipation
channel (ZETA_SCALING.md Section 4.3), the literature checks (Section 4.2),
the full Lagrangian driver, and the prior art (THEORY.md Section 7).

Self-comparison slides (no experiment and no reference model, the method
against itself on meshes from 3 to 1537 vertices):

* slide 8: equilibrium column height against the exact Jurin height, at the
  double-precision round-off level on every mesh, with the two controls that
  are not exact (`results/self_comparison_*_static.json`);
* slide 9: the meshes with their edges and what stays mesh dependent (angle
  of the end segment, contact-line height);
* slide 10: the transient, which is second order and not machine precision
  (`results/self_comparison_{2d,3d}_three-interface*_rise.json`);
* slides 11 and 12: two embedded H.264 MP4 videos (click to play, poster
  frames, 1280 x 720, 12 s each, about 1.6 MB together) of the same rise on
  2, 4, 8, 32 segments and on 1, 2, 4, 8 hexagonal rings side by side, with
  segments, triangle edges and vertices drawn, contact vertices highlighted
  and the mean column height of each mesh marked and printed
  (`results/self_comparison_*_rise_n*.npz`).

If a rise result is missing when the scripts run, the corresponding figure
or video is skipped and the deck shows a visible `[stub: ...]` in its place.

Same house style, master and naming as deck 1.  Notation differences against
THEORY.md, chosen to stay consistent with deck 1:

| deck 2 | THEORY.md |
|---|---|
| F_i (wall-parallel contact-line force per unit length) | f_i (in the decks **f**_i is a vertex position) |
| u_cl | U |
| LG, γ_LG, ζ_LG | LV, γ_LV, ζ_LV |
| Θ_Local (chord of the end segment), Θ_F (force-equivalent angle) | θ_geom, force-equivalent angle |
| "U_h force (deck 1)", "constrained force" | `contact_force='energy'`, `'constrained'` |

Rebuild (post-processes `../results/` and the four driver runs in
`../../capillary_rise/results/` only; nothing is re-simulated):

```bash
python cases_dynamic/capillary_rise_energy_grad/presentation/make_deck2_media.py   # media2/ (LaTeX, ffmpeg)
python cases_dynamic/capillary_rise_energy_grad/presentation/build_deck2.py        # python-pptx
```

`make_deck2_media.py --no-video` skips the two videos (about 2 min) and keeps
the ones rendered earlier.

`make_deck2_media.py` imports the matplotlib style and palette of
`make_deck_media.py` and writes only to `media2/` (own `manifest.json`);
`build_deck2.py` carries a copy of the layout helpers of `build_deck.py` and
reads every number on the slides and in the speaker notes from the result
files at build time.  Neither script touches `media/` or the first deck.
