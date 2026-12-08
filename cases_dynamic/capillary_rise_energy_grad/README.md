# Capillary rise with an energy-gradient dynamic contact line

Implements the contact-line model proposed in `Three_phase_angles.pdf` and
`grok_report.pdf` (this directory): the three-phase force on a contact
vertex is the exact gradient of the discrete wetting energy on the
complex, no contact angle is reconstructed from $K$ and $H$, and dynamic
contact-angle models enter only through the contact-line mobility.  The
theory, the discrete operators and the model catalogue are in
[THEORY.md](THEORY.md).

## Layout

| file | content |
|---|---|
| `src/_contact_angle_models.py` | `DynamicContactAngleModel` ABC + registry: `static`, `experimental`, `linear-friction` (`gnbc`, `mkt-linear`), `cox-voinov`, `kistler`, `blake-mkt`, `mkt-energy` (angle-free, built from the three surface energies), `three-interface` (one dissipation coefficient per interface); forward `theta_d(U)`, inverse `contact_line_speed(theta_geom)` and force form `contact_line_speed_from_force(f)` |
| `src/_contact_line_force.py` | discrete force $F_i=-\partial U_h/\partial x_i$ (2D/3D), wall geometries (`PlaneWall`, `CylinderWall`, `SlitWalls2D`), wetted-area gradient, geometric-angle diagnostic |
| `src/_meshes.py` | 2D arc chain, 3D spherical-cap disk (structured hex rings / polar), hyperct `Complex` builder for per-vertex operators |
| `src/_reduced_models.py` | Level A (Washburn + model), Level B (lumped cap, angle as a state), one-parameter fits |
| `src/_meniscus_solver.py` | Level C: stand-alone over-damped Lagrangian meniscus + reduced column |
| `run_static_verification.py` | operator cross-checks, FD gradient consistency, planar exactness, angle convergence |
| `run_reduced_comparison.py` | Levels A/B for all nine datasets, fits of $\zeta$ and $\ln(L/\lambda)$ |
| `run_meniscus.py`, `summarize_meniscus_runs.py` | Level C runs (`--mobility force|angle`, `--model mkt-energy`) and their summary / convergence figure |
| `zeta_scaling_analysis.py`, `run_mkt_energy_prediction.py` | friction-coefficient scaling study and the zero-fit three-energy predictions ([ZETA_SCALING.md](ZETA_SCALING.md)) |
| `run_mesh_independence.py` | self-comparison of Level C across mesh sizes for the two contact-vertex force definitions (Results 6) |
| `run_self_comparison.py` | data-free self-comparison from the sparsest to fine meshes: equilibrium height to round-off (Newton solve), transient rise with snapshots (Results 7) |
| `run_three_interface_fit.py` | refit of the nine datasets with the three-interface dissipation model, identifiability of the split |
| `lit/`, `lit_comparison.py` | retrieved papers (`FirstauthorYEAR.pdf`, catalogue in [lit/README.md](lit/README.md)) and the test of the friction relations against their tabulated numbers |
| `src/_free_surface_bc.py` | discrete Young-Laplace pressure condition for the free-surface chain of the full Lagrangian driver |
| `src/_stabilisation.py` | gradient-corrected density diffusion on the dual faces (delta-SPH type) |
| `run_free_surface_static_check.py` | static force balance of the production stress operator + polyline tension on a curved meniscus |
| `debug_quiescent_column.py` | bisection of the column instability (re-implemented time loop, ingredients switchable) |
| `inspect_dynca_state.py`, `analyze_dynca_variants.py` | state dumps and variant comparison of the full driver |
| `make_meniscus_videos.py`, `animate_dynca_history.py` | Level C animations from dense snapshots; re-render a driver animation from its persisted history |
| `tests/` | 41 pytest checks: operators, models, reduced models, meniscus solver (incl. mesh independence, the global balance and the round-off equilibrium), driver regressions |
| `doc/` | explanatory note `main.pdf` (LaTeX): the dual contact-line length $\ell_c$ and $P_h$, the three-interface model (variables, Onsager derivation, algorithm), the slide-16 literature numbers re-derived, and the Gibbs-free-energy chain to a predictive friction for mixtures ([doc/README.md](doc/README.md)) |
| `presentation/` | two slide decks (`three_phase_contact_line.pptx`, `mesh_independent_contact_line.pptx`) and their build scripts |

```bash
PY=/home/endres/anaconda3/envs/ddg/bin/python
$PY -m pytest cases_dynamic/capillary_rise_energy_grad/tests -v
$PY cases_dynamic/capillary_rise_energy_grad/run_static_verification.py
$PY cases_dynamic/capillary_rise_energy_grad/run_reduced_comparison.py
$PY cases_dynamic/capillary_rise_energy_grad/run_meniscus.py --dim 2 --n 24 --model linear-friction
$PY cases_dynamic/capillary_rise_energy_grad/run_meniscus.py --dim 3 --n 6 --model linear-friction
$PY cases_dynamic/capillary_rise_energy_grad/run_meniscus.py --dim 3 --n 4 --short --operator ddgclib-vertex
$PY cases_dynamic/capillary_rise_energy_grad/summarize_meniscus_runs.py
# angle-free three-energy model, nothing fitted (Level A, nine datasets; Level C water):
$PY cases_dynamic/capillary_rise_energy_grad/run_mkt_energy_prediction.py
$PY cases_dynamic/capillary_rise_energy_grad/run_meniscus.py --dim 2 --n 12 --model mkt-energy --mobility force --short
# the full ddgclib Lagrangian driver with the new model instead of measured CA(t):
$PY cases_dynamic/capillary_rise/capillary_rise_2D_dynCA.py --smoke --drive-mode surface --ca-model linear-friction
```

Experimental data: Heshmati & Piri (2014) as sampled by Lunowa et al.
(2022), loaded through `cases_dynamic/capillary_rise/src` (nine
fluid/radius pairs: water, soltrol, glycerol).

## Which parts of ddgclib are used (and what was found)

Used **in the force operator and in the Level C time loop**:

* `ddgclib._curvatures_heron.heron_mean_curvature_vectors(points, faces)`
  (vectorised Heron / cotangent kernel) for $\partial A_{LG}/\partial x_i$ in
  3D, including the one-sided boundary edges at the contact line.  It
  works as documented for open surfaces; the conormal pull on the contact
  line is already inside it.
* `ddgclib._curvatures_heron.hndA_i(v, HC=HC)` on a hyperct `Complex`
  built with `hyperct.ddg.connect_and_cache_simplices` (per-vertex
  operator, `--operator ddgclib-vertex`): agrees with the vectorised
  kernel and with an independent per-triangle gradient to $2\cdot10^{-16}$,
  and gives bit-identical Level C results.  Too slow for production
  (complex rebuilt every step) but it confirms the library's vertex path.
* `ddgclib.operators.curvature_2d.integrated_curvature_normal_2d` for the
  interior chain vertices in 2D.  It returns zero at a chain end (needs
  two interface neighbours), so the one-sided end term is added here.
* `ddgclib.operators._registry.MethodRegistry` for the model registry.

**Library finding:** the two Heron implementations have opposite sign
conventions.  `hndA_i` returns $+\partial A/\partial x_i$ (so
`surface_tension_force = -gamma * hndA_i` is the physical force), while
`heron_mean_curvature_vectors` returns $-\partial A/\partial x_i$.  Both
are internally consistent and treat boundary vertices correctly; the
wrapper `surface_area_gradient` fixes the sign (see
`results/static_verification.json`, entry `3d_raw_kernel_sign`).

**Not used** (deliberately, per the stability note): the ddgclib dynamic
integrators, stress operators, EOS, `MultiphaseSystem`, `hyperct.remesh`.
The Level C solver is a small over-damped sharp-interface meniscus solver
written for this case (`src/_meniscus_solver.py`, ~300 lines) coupled to
the reduced column momentum balance.  Its purpose is to exercise the
discrete contact-line model *dynamically* with the library's curvature
operators, not to replace the multiphase pipeline.

**Full Lagrangian driver:** `capillary_rise_2D_dynCA.py` gained an optional
`--ca-model` (the model replaces the measured CA(t) in the contact pull
and the kinematic slaving; default behaviour unchanged).  Its result is
reported below; the free-surface compression pathology documented in
`cases_dynamic/capillary_rise/README.md` is unchanged by the contact
model.

## Results

### 1. Static verification (`results/static_verification.json`)

| check | result |
|---|---|
| vectorised Heron vs per-triangle reference vs `hndA_i` (rough open cap) | max diff $1.9\cdot10^{-16}$ |
| translation invariance $\sum_i\partial A/\partial x_i$ | $1.6\cdot10^{-15}$ |
| $F_i = -\partial U_h/\partial x_i$, 3D cap in a tube with line tension, all contact vertices (FD + Richardson) | rel. err. $4.3\cdot10^{-11}$ (FD-limited) |
| same, 2D chain | rel. err. $2.5\cdot10^{-12}$ |
| planar interface on a flat wall, $\theta = 5\ldots150^\circ$: $\cos\theta_{\text{geom}}$, Young force, wall-normal leak | $\le 2\cdot10^{-16}$, $\le 2\cdot10^{-17}$, $0$ |
| $\theta_{\text{geom}}$ convergence, 2D arc ($\theta=10,30,60^\circ$) | rate 1.00 (chord angle) |
| $\theta_{\text{geom}}$ convergence, 3D cap, hex / polar rings along the meridian | rate 0.95-0.98 |

`fig/static_angle_convergence.png`.  The geometric angle of a curved
polyhedral meniscus is the chord angle of the boundary triangles: first
order in the mesh size, with the same constant as the 2D arc.  Uniform
ring spacing in $r$ (instead of along the meridian) degrades the 3D rate
to 0.6 for $\theta = 10^\circ$ because the surface is steep at the wall.

### 2. Reduced models, all nine datasets (`results/reduced_comparison.json`)

Normalised L2 of $h(t)$ against the measured rise (Level A; Level B is
identical to four digits for every velocity-dependent model):

| case | static | measured CA(t) | Kistler | Cox-Voinov (fit $\ln L/\lambda$) | linear friction / GNBC (fit $\zeta$) |
|---|---|---|---|---|---|
| water 0.375 mm | 0.0157 | 0.0001 | 0.0083 | 0.0025 (4.2) | 0.0001 ($\zeta$=0.042 Pa s) |
| water 0.5 mm | 0.0434 | 0.0005 | 0.0366 | 0.0047 (3.2) | 0.0003 (0.031) |
| water 0.65 mm | 0.0357 | 0.0004 | 0.0081 | 0.0037 (5.7) | 0.0003 (0.048) |
| soltrol 0.375 mm | 0.0363 | 0.0001 | 0.0068 | 0.0073 (8.8) | 0.0001 (0.150) |
| soltrol 0.5 mm | 0.0666 | 0.0001 | 0.0153 | 0.0126 (10.3) | 0.0001 (0.156) |
| soltrol 0.65 mm | 0.0884 | 0.0002 | 0.0214 | 0.0153 (11.1) | 0.0001 (0.157) |
| glycerol 0.25 mm | 0.0211 | 0.0002 | 0.0052 | 0.0050 (8.8) | 0.0002 (85.8) |
| glycerol 0.5 mm | 0.0660 | 0.0002 | 0.0261 | 0.0151 (14.3) | 0.0002 (90.2) |
| glycerol 1.0 mm | 0.1331 | 0.0002 | 0.0604 | 0.0270 (18.3) | 0.0002 (90.8) |

`fig/reduced_h_<fluid>.png`, `fig/reduced_theta_<fluid>.png`.  A single
friction coefficient per fluid and radius reproduces the rise as well as
the measured contact angle does, and also reproduces the measured
$\theta(t)$ (L2 $\le 3\cdot10^{-3}$).  $\zeta$ scales with the viscosity
($\zeta/\mu \approx 30$-$40$ water, $60$ soltrol, $90$ glycerol) and is
nearly radius independent for soltrol and glycerol.  Cox-Voinov's fitted
$\ln(L/\lambda)$ of 3-18 is in the usual range.  Level A and Level B
agreeing confirms that "angle as a state driven by the mobility law" and
"angle as a function of the column speed" are the same physics in the
quasi-static limit (Section 4 of THEORY.md).

### 3. Discrete meniscus with the energy-gradient contact line (Level C)

See the table produced by `summarize_meniscus_runs.py`
(`results/meniscus_summary.json`, `fig/meniscus_convergence.png`,
`fig/meniscus_<dim>d_<label>_{height,angle,diag,profiles}.png`).
Summary (water, R = 0.5 mm, linear friction with the fitted $\zeta$ unless
stated):

Full experimental window ($t_0$ = 5 % of the final rise to $t_{max}$;
$n$ = chain segments / hex rings; "L2 h vs B" is the pure mesh error
because Level B is the converged limit of the same model):

| run | $n$ (vertices) | L2 h vs exp | L2 h vs B | L2 $\theta$ vs exp | $\theta$ end sim/exp | $h$ end error | steps | wall |
|---|---|---|---|---|---|---|---|---|
| 2D linear friction | 24 (25) | 0.0137 | 0.0137 | 0.011 | 10.75 / 10.80 | +1.3 % | 218 k | 160 s |
| 2D Cox-Voinov | 24 | 0.0137 | 0.0142 | 0.048 | 11.42 / 10.80 | +1.0 % | 208 k | 163 s |
| 2D Kistler | 24 | 0.0212 | 0.0165 | 0.238 | 13.76 / 10.80 | -0.7 % | 237 k | 163 s |
| 2D measured CA(t) (penalty mobility) | 24 | 0.0109 | 0.0108 (vs A) | 0.029 | 10.87 / 10.80 | +1.2 % | 216 k | 148 s |
| 2D static angle (penalty mobility) | 24 | 0.0468 | 0.0056 (vs A) | 0.333 | 10.02 / 10.80 | +2.4 % | 143 k | 96 s |
| 2D soltrol, linear friction | 24 | 0.0151 | 0.0151 | 0.005 | 9.79 / 9.79 | +1.1 % | 282 k | 183 s |
| 2D glycerol, linear friction | 24 | 0.0124 | 0.0124 | 0.005 | 5.63 / 5.63 | +0.6 % | 285 k | 184 s |
| 3D linear friction | 6 rings (127) | 0.0418 | 0.0419 | 0.032 | 10.54 / 10.80 | +3.8 % | 124 k | 260 s |
| 3D linear friction | 8 rings (217) | 0.0325 | 0.0326 | 0.025 | 10.61 / 10.80 | +3.0 % | 224 k | 584 s |
| 3D Cox-Voinov | 6 rings | 0.0432 | 0.0443 | 0.050 | 11.04 / 10.80 | +3.7 % | 123 k | 270 s |
| 3D soltrol, linear friction | 6 rings | 0.0396 | 0.0396 | 0.014 | 9.79 / 9.79 | +2.6 % | 133 k | 277 s |
| 3D glycerol, linear friction | 6 rings | 0.0306 | 0.0306 | 0.015 | 5.63 / 5.63 | +1.1 % | 135 k | 282 s |

Mesh convergence toward Level B on the first 10 % of the window
(t = 0.0032-0.032 s, the fastest part of the rise; `fig/meniscus_convergence.png`):

| 2D chain segments | 6 | 12 | 24 | 48 | 96 | rate |
|---|---|---|---|---|---|---|
| L2 h vs B | 0.0387 | 0.0184 | 0.0093 | 0.0050 | 0.0029 | 0.93 |
| L2 $\theta$ vs B | 0.150 | 0.073 | 0.039 | 0.022 | 0.014 | 0.86 |

| 3D hex rings (vertices) | 3 (37) | 4 (61) | 6 (127) | 8 (217) | 12 (469) | rate |
|---|---|---|---|---|---|---|
| L2 h vs B | 0.0537 | 0.0449 | 0.0323 | 0.0251 | 0.0176 | 0.80 |
| L2 $\theta$ vs B | 0.328 | 0.219 | 0.144 | 0.109 | 0.075 | 1.06 |

The 4-ring run repeated with the per-vertex hyperct/ddgclib operator
(`--operator ddgclib-vertex`) gives the same numbers to all printed digits
(0.0449) at 5x the cost.

Diagnostics common to all runs: Young-Laplace residual of the relaxed
meniscus $10^{-6}$-$10^{-3}$ (median; largest on the coarsest 3D mesh),
energy-gradient (chain-rule) closure $10^{-10}$-$10^{-7}$ (median),
vectorised vs per-vertex ddgclib operator $\le 4\cdot10^{-16}$, and the
identity $\zeta\ell_cU_{cl}=F^{\text{young}}_c\cdot m_c$ to $\le 3\cdot10^{-13}$
whenever the contact line is moving (at the end of the soltrol and
glycerol runs the line is at rest, $F^{\text{young}}\to0$, and the
relative measure degrades to $10^{-6}$-$10^{-5}$ by round-off).

What the Level C results say: the discrete solver converges to the lumped
model at first order in the mesh size, in 2D and in 3D, because the
contact-line speed is driven by the chord angle (Section 5 of THEORY.md).
At the resolutions run here that geometric error (1-3 % in the final
height) is larger than the difference between the good contact-angle
models, so model discrimination has to be done on the reduced models
(Section 2) or with a finer / curved-boundary mesh.

**Force mobility and the zero-fit model in Level C (2026-10-01).**
`MeniscusRise(..., mobility='force')` (now the default) moves each
contact vertex with `model.contact_line_speed_from_force(F_i.m_i/l_i)`,
the unbalanced Young force per unit length of the three-energy gradient,
instead of the geometric angle; for linear friction both give the same
trajectory to 1e-12 (`test_force_mobility_equals_angle_mobility`).  With
the angle-free `mkt-energy` model and nothing fitted
(`run_meniscus.py --dim 2 --n 12 --model mkt-energy --mobility force --short`,
water R = 0.5 mm, 3-32 ms): h_final +0.96 % vs experiment, L2(h) 0.0073
vs experiment and 0.018 vs Level A (the usual first-order n = 12 gap),
Young-Laplace residual median 1e-4, energy-gradient closure 2e-9,
ddgclib operator vs reference 0.0
(`results/meniscus_2d_water_R0.5mm_mkt-energy_n12_short_force.json`).

### 4. Full ddgclib Lagrangian driver with the model (`--ca-model`)

Smoke configuration of `capillary_rise_2D_dynCA.py` (water, R = 0.5 mm,
nx = 4, 260 vertices, window t = 0.010-0.030 s, resolved-surface drive;
results in `cases_dynamic/capillary_rise/results/`):

| contact-line treatment | steps | wall | h at 0.030 s sim / exp | L2 h | mass closure |
|---|---|---|---|---|---|
| measured CA(t) (existing data-driven baseline) | 8227 | 10.5 min | 0.267 / 1.124 cm (-76 %) | 0.72 | 1.9e-15 |
| `--ca-model linear-friction` ($\zeta$ = 0.031 Pa s) | 8430 | 11.3 min | 0.296 / 1.124 cm (-74 %) | 0.67 | 2.1e-15 |

Both runs stalled in the same way, and the contact-angle model changed the
outcome by a few per cent only: the solver, not the contact line, was the
blocker.  Section 5 documents how the cause was found and fixed.

### 5. Diagnosis and fix of the "free-surface compression pathology"

**5.1 Two cheap tests.**  (a) Sound-speed sweep of the smoke case:
`c0_factor` 5 / 10 / 20 gave final heights of -73 / -70 / -91 %, so the
EOS sensitivity amplifies but does not cause the stall.  (b) Static
force balance on a circular-arc meniscus with the EOS density set to the
exact Young-Laplace value (`run_free_surface_static_check.py`,
`results/free_surface_static_check_*.json`): the production pressure
operator closes every truncated half cell to $4\cdot10^{-15}$, interior
residual $6\cdot10^{-15}$, and the only surface residual is the
second-order polygon effect (3 % at 8 cells, 6 % at 4).  The driver's
positional boundary tagging is harmless because `compute_vd` closes
boundary cells topologically when a simplex cache exists.  So the
operators are consistent; the problem had to be dynamic.

**5.2 Locating the source.**  State dumps (`inspect_dynca_state.py`) showed
EOS pressures of $\pm3000$-$6000$ Pa between neighbouring vertices
throughout the column, horizontal velocities of $\pm0.8$ m/s in a channel
flow and vertex masses from 2.5 to 22 µg on an initially uniform mesh,
also in the body-force run without any resolved surface tension.  A
**quiescent test** (`--quiescent`: no flow, no capillary drive) produced
$\pm1800$ Pa noise and 1.5 m/s velocities within 1000 steps, with or
without remeshing, and a four-times smaller time step only scaled the
noise.  A re-implementation of the same loop without the mesh-maintenance
code (`debug_quiescent_column.py`) stayed at 2 Pa (exactly zero without
gravity), so the driver's per-step machinery was injecting the noise.  A
per-step force decomposition of the most accelerated vertex (`--debug`)
showed a polyline-tension force of $0.7\gamma$ on a supposedly flat
surface at step 0.

**Root cause.**  `_cleanup_orphans()` (run inside `maintain_mesh()` at
step 0) merges every vertex with two or fewer neighbours.  In the
structured strip the two **top corner vertices** have exactly two
neighbours, so they were deleted at step 0.  The surface chain then ran
from the top row diagonally down to the wall vertex one row below: a
permanent 45-degree kink in the polyline tension (6000 m/s² on an 8 µg
half cell) at both walls, and a contact vertex slaved from one row below
racing up at the 1.2 m/s velocity cap.  Everything else (compression
spikes, churning, wall-side velocity extremes, insensitivity to every
surface treatment) followed from this.

**5.3 Fix.**  Domain-boundary vertices are exempt from the orphan
cleanup (one guard in `capillary_rise_2D_dynCA.py`).  Quiescent column
after the fix: pressure noise 2-7 Pa, velocities of a few cm/s (draining
under gravity), mass closure $10^{-15}$.  Regression test:
`tests/test_free_surface_driver.py`.

**5.4 Second, flow-excited mechanism.**  With flow the pressure noise
returned at $\pm1200$ Pa with the characteristic alternating sign between
neighbours: the checkerboard density mode that a face-averaged
(collocated) pressure flux cannot see, excited by shear, remeshing and
mass resets and damped by nothing.  The gradient-corrected density
diffusion of `src/_stabilisation.py` (pairwise-antisymmetric flux on the
dual faces, exact on linear density fields, exactly mass conserving)
damps it while leaving momentum untouched; `--delta-diff 0.05-0.1` cuts
the column noise to $\pm200$-$500$ Pa and is the ingredient that turns the
rise from a stall into a quantitative result.

**5.5 Results with the fixed driver** (water, R = 0.5 mm, nx = 4, smoke
window 0.010-0.030 s; `results/dynca_variants.json`,
`fig/dynca_variants_height.png`, `fig/dynca_variants_pressure.png`):

| configuration (all with the corner fix) | $h$ at 30 ms sim/exp | L2 |
|---|---|---|
| YL-BC + mobility (linear friction) + arc IC + $\delta$ = 0.05 | 1.21 / 1.12 cm (+7.6 %) | **0.075** |
| same, $\delta$ = 0.1 | 0.97 / 1.12 (-13 %) | 0.130 |
| same, full tension, $\delta$ = 0.1 | 1.28 / 1.12 (+14 %) | 0.169 |
| mobility + arc IC, no YL-BC, $\delta$ = 0.1 | 0.82 / 1.12 (-27 %) | 0.203 |
| YL-BC + arc IC, measured CA(t) slaving, $\delta$ = 0.1 | 1.20 / 1.12 (+7 %) | 0.242 |
| same as first row, $\delta$ = 0.2 / 0.3 | +3 % / +25 % | 0.248 / 0.265 |
| YL-BC + mobility + arc IC, no diffusion | 0.76 / 1.12 (-32 %) | 0.260 |
| measured CA(t) slaving (original treatment) + $\delta$ = 0.1 | 0.73 / 1.12 (-35 %) | 0.318 |
| original configuration, corner fix only | 0.41 / 1.12 (-64 %) | 0.579 |
| original configuration, before the fix (Section 4) | 0.27 / 1.12 (-76 %) | 0.720 |

Cox-Voinov in its inverse form is too stiff for the full driver at large
angle mismatch (contact line at 4 m/s, run aborted): its use there needs
a capillary-number limiter; the linear friction law is well behaved.

**5.6 Longer window and finer mesh.**  Over 0.010-0.060 s the best
configuration ($\delta$ = 0.1) follows the experiment to within 3 % at
40 ms (1.33 vs 1.38 cm) and then recedes (final -41 %, L2 0.21): a
contact vertex detaches from the meniscus and runs up the wall at the
friction-limited 2 m/s once its end segment degenerates and reads a flat
angle.  An attachment guard (the contact vertex may not move away from
its chain neighbour beyond 1.5 cells) was added; results of the guarded
runs and of the finer mesh (nx = 6):

| run (YL-BC + mobility + arc IC, corner fix) | 30 ms | 40 ms | 49 ms | 60 ms | L2 |
|---|---|---|---|---|---|
| experiment [cm] | 1.13 | 1.38 | 1.59 | 1.80 | |
| $\delta$ = 0.1, no guard | 1.28 (+13 %) | 1.33 (-3 %) | 1.24 (-22 %, receding) | 1.06 (-41 %) | 0.213 |
| $\delta$ = 0.1, attachment guard | 1.19 (+6 %) | 1.35 (-2 %) | 1.38 (-13 %) | 1.39 (-23 %) | 0.121 |
| $\delta$ = 0.05, attachment guard | 0.96 (-16 %) | 1.15 (-16 %) | 1.16 (-27 %) | 1.32 (-27 %) | 0.209 |
| smoke window (0.010-0.030 s), $\delta$ = 0.05 / 0.1, guard | 1.09 / 1.07 (-3 % / -5 %) | | | | 0.040 / 0.048 |
| nx = 6 (1623 vertices), $\delta$ = 0.1, no guard, 0.010-0.030 s | 1.38 (+22 %) | | | | 0.236 |

The guard removes the recession (the column keeps rising) but it fires
continuously after 30 ms (thousands of events): the chain end
degenerates because the surface vertex next to the wall lags behind, the
guard then pins the contact line, and the rise slows to about half the
measured rate.  The finer mesh over-rises instead of converging, so the
remaining error is not resolution but the driver's remaining numerics
(next section).

**5.6b Switchable methods in the library (2026-09-26).**  Two new
explicit axes of `ddgclib.methods` (registry in `ddgclib/methods/_axes.py`,
tables in `METHODS.md`, fields of `SolverMethods`):

| axis | values | where |
|---|---|---|
| `pressure_flux` | `centred` (default, unchanged) / `acoustic-riemann` | `ddgclib/operators/stress.py`: `pressure_flux_methods` registry, `stress_force(..., pressure_flux=)`, bound by `SolverMethods.dudt_fn` only when not default (needs an EOS) |
| `density_diffusion` | `None` (default) / `delta > 0` | `ddgclib/operators/stabilisation.py:density_diffusion_step`; integrator kwarg of `euler` / `symplectic_euler` via `SolverMethods.integrator_kwargs` (needs `pressure_model=EOS`) |

```python
from ddgclib.methods import SolverMethods
m = SolverMethods(dim=2, connectivity="dual_only", pressure_flux="acoustic-riemann",
                  density_diffusion=0.05)
dudt = m.dudt_fn(HC, mu=mu, pressure_model=eos)
m.integrate(HC, bV, dudt, dt=dt, n_steps=n, pressure_model=eos)
```

The acoustic-Riemann flux is the Lagrangian Godunov contact pressure
$p^* = \tfrac12(p_i+p_j) - \tfrac12\bar\rho\bar c\,(\mathbf u_j-\mathbf u_i)\cdot\hat{\mathbf n}_{ij}$:
momentum conserving, zero for rigid translation and tangential jumps,
dissipative on normal velocity jumps (tests in
`ddgclib/tests/test_pressure_flux_stabilisation.py`).  Its A/B on the
driver (`--pressure-flux acoustic-riemann`):

| configuration (smoke window, corner fix) | centred flux | acoustic-Riemann flux |
|---|---|---|
| YL-BC + mobility + arc IC, no diffusion | L2 0.260 (-32 %) | 0.527 (-53 %) |
| YL-BC + mobility + arc IC, $\delta$ = 0.05 | 0.075 (+7.6 %), guard: 0.040 | 0.502 (-50 %) |
| original configuration (measured CA(t) slaving) | 0.579 (-64 %) | 0.550 (-56 %) |
| quiescent column (drains under gravity) | -61 % | -61 % |

At the sound speed used here (10 times the rise speed) the Riemann term's
numerical bulk viscosity $\rho c\,\Delta x \approx 0.5$ Pa s is seven
hundred times the physical viscosity: the acoustic velocity noise is
damped, but so is the driven rise.  It is the correct tool for acoustic
velocity oscillations and the wrong one at low Mach number; its registry
status is therefore `measured-worse` here, and the density-diffusion
axis (which touches masses, not momenta) is the recommended
stabilisation.  A low-Mach-scaled variant (dissipation multiplied by the
local Mach number, as in preconditioned Godunov schemes) is the natural
next option for the registry.

**Two caveats on the numbers above.**  (i) The driver's height is the
mass above the datum over $\rho\,w$; it includes the frozen no-slip wall
film, whose half-cells are 25 % of the cross-section at nx = 4.  Checked
on the final states: the film's share is the same 0.24 cm in every run,
whether or not film vertices ran ahead of the meniscus (runaway film
vertices are slivers of negligible mass), so the comparison with the
experiment is fair, but the film can be seen in the videos.  (ii) The
driver is not run-to-run deterministic (set / `id()`-ordered loops in the
mesh maintenance): two identical best-configuration runs ended at 1.093
and 1.053 cm at 30 ms, a 4 % scatter, so differences between the top
rows of the table (L2 0.04-0.13) are within that noise band, while the
difference to the stalled configurations (0.5-0.7) is not.

**5.7 What remains.**  The mid-window overshoot and the sensitivity to
$\delta$ (rows 1, 2, 6 of the table) show that the density diffusion is a
regulariser, not a cure: the collocated pressure flux still has the
checkerboard null space, and a Rhie-Chow-type or staggered pressure flux
on the dual mesh would remove it at the source.  The remesh cadence
(merges/splits every five steps under the wall shear) and the wall-film
absorption still create small cells at the wall where the residual
pressure extremes sit.  Recommended order: (1) library-level invariant
check in the remesh / cleanup operations that domain-boundary topology is
preserved, (2) pressure-flux stabilisation in `stress_force`, (3)
contact-line attachment handled by the remesher (split the end segment)
instead of a guard.

### 6. Mesh independence: self-comparison (2026-10-01)

`run_mesh_independence.py` solves one physical problem (one fluid, one
tube, one contact-line law, one meniscus relaxation time) on a sequence of
meshes and compares the runs with each other; the mesh-free Level B model
is an external check only.  Two definitions of the force on a contact
vertex (THEORY.md Section 2.4):

* `energy`: gradient of the surface energy $U_h$ alone (what Sections 3-5
  above used);
* `constrained`: gradient of the volume-constrained energy
  $U_h-\Delta p V_h$, i.e. the pressure jump on the contact vertex's share
  of the meniscus is added.  Default of `MeniscusRise` from now on.

Water, R = 0.5 mm, linear friction, column height at the end of a 12 ms
window (2D slit) and a 6 ms window (3D tube), relative to Level B:

| 2D segments | 4 | 6 | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|---|
| `energy` | +7.29 % | +4.34 % | +3.10 % | +1.98 % | +1.46 % | +0.96 % | +0.72 % | +0.48 % |
| `constrained` | −0.019 % | −0.011 % | −0.015 % | −0.014 % | −0.014 % | −0.014 % | −0.014 % | −0.014 % |
| chord angle of the end segment, `constrained` | 49.8° | 44.3° | 41.6° | 39.0° | 37.8° | 36.6° | 36.0° | 35.4° |

| 3D rings | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| `energy` | +3.29 % | +2.39 % | +2.04 % | +1.78 % | +1.42 % |
| `constrained` | −0.032 % | −0.030 % | −0.026 % | −0.025 % | −0.022 % |
| `constrained`, first version (boundary on the tube radius, contact vertices moved along the normal of the discrete contact line) | +0.355 % | +0.183 % | +0.117 % | +0.078 % | +0.037 % |

Reading: with the constrained force the 2D result is the same on 4 and on
48 segments to $5\times10^{-5}$ (the remaining −0.014 % against Level B is
the finite relaxation time, identical on every mesh).  In 3D the runs on 3
to 8 rings agree within $9\times10^{-5}$ once the boundary polygon has the
perimeter-to-area ratio of the tube and the contact vertices slide along
the tube axis (Results 7; both are now defaults); the first version of the
constrained force, without these two, converged at second order (0.36 % to
0.04 %).  Without the constrained force the same meshes differ by percent
and converge at first order (observed order 1.5 → 1.05 in 2D).  The force-equivalent angle is 34.11° on every 2D mesh
while the chord angle of the end segment runs from 49.8° to 35.4°: the
angle read off a mesh is mesh dependent, the force is not.  The reason is the exact global balance
$\sum_c f_c\ell_c = \Delta pA_{cs} + (\gamma_{SV}-\gamma_{SL})P_h$, which
holds on every mesh for any contact-line law
(`MeniscusRise.global_balance_residual()`, tested).  The same holds for
the three-interface dissipation model (2D, 4 to 32 segments: spread
$6\times10^{-5}$; `fig/mesh_independence_2d_water_three-interface.png`)
and in the viscous regime (glycerol, R = 0.5 mm, 20 s window: `energy`
+9.9 % on 4 segments to +0.95 % on 32, `constrained` −0.23 % to −0.26 %,
spread $3\times10^{-4}$ shrinking at second order).  Consequence for the
earlier Level C results (Results 3): they were obtained with the `energy`
force and carry its first-order error; the convergence table there is that
error.

**Full Lagrangian driver.**  The same term is available as an opt-in in
`capillary_rise_2D_dynCA.py` (`--contact-force constrained`; the pressure
is the discrete Young-Laplace pressure of the surface cell next to the
contact vertex).  Water R = 0.5 mm, nx = 4 and nx = 6, best
configuration of Results 5 (`--surface-bc yl --contact-mode mobility
--init-arc --delta-diff 0.05`), 10-30 ms, one run each (the driver is not
deterministic, about 4 % scatter).  Column height relative to the
experiment:

| t [ms] | 12 | 14 | 16 | 18 | 20 | 22 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|
| `energy`, nx = 4 | +7.2 % | +12.1 % | +16.8 % | +18.2 % | +13.6 % | +11.2 % | +4.6 % | −0.9 % |
| `energy`, nx = 6 | +7.4 % | +13.6 % | +11.3 % | +13.5 % | +5.5 % | −2.6 % | −12.1 % | −16.6 % |
| `constrained`, nx = 4 | +4.7 % | +0.3 % | +5.3 % | +1.6 % | +0.7 % | −6.2 % | −10.6 % | −15.4 % |
| `constrained`, nx = 6 | −0.7 % | +4.1 % | −2.6 % | −5.4 % | −9.1 % | −10.7 % | −14.9 % | −10.7 % |

L2 over the window: 0.119, 0.146 (`energy`), 0.130, 0.132
(`constrained`).  What this shows and what it does not:

* With the `energy` force both resolutions over-rise by 7 to 18 % in the
  first 8 ms, and the over-rise does not shrink from nx = 4 to nx = 6, so
  it is not only the chord error of Level C.  With the `constrained`
  force the over-rise is gone at both resolutions (within about 5 % of the
  experiment up to 20 ms at nx = 4 and up to 16 ms at nx = 6).
* In all four runs the contact-line attachment guard then pins the line
  (906 to 2565 guard events, surface chain broken) and the column stalls
  10 to 17 % low; the stall starts earlier on the finer mesh.  The
  `energy` run at nx = 4 ends at the right height only because its
  over-rise compensates the stall.
* **The driver is therefore not mesh independent with either force.**
  The two resolutions differ by up to 10 points with the `constrained`
  force and more with the `energy` force.  The term fixes the early
  over-rise; the remaining mesh dependence comes from the remesh-side
  attachment of the contact vertex and the wall film (Limitations), which
  the contact-line force cannot repair.  The mesh independence
  demonstrated above is that of the contact-line model in the Level C
  solver, not yet of the full multiphase driver.

### 7. Self-comparison without data: machine precision at equilibrium (2026-10-01)

`run_self_comparison.py` compares the method only with itself: the same
problem on meshes from the sparsest possible (2D: 2 segments, 3 vertices;
3D: 1 ring, 7 vertices) to fine ones.  No experiment and no reference model
enter.

**Equilibrium (Newton solve of the discrete stationarity conditions).**

| | meshes | vertices | spread of the equilibrium height | deviation from the exact Jurin height |
|---|---|---|---|---|
| 2D slit | 2 to 256 segments | 3 to 257 | 4.7e-16 | 3.3e-16 |
| 3D tube, hexagonal rings | 1 to 16 rings | 7 to 817 | 1.2e-15 | 6.7e-16 |
| 3D tube, polar mesh | 1 to 16 rings | 7 to 1537 | 8.3e-16 | 6.7e-16 |

The mean column height at equilibrium is identical on all meshes to the
last bits of a double, and it is the exact height of the continuous
problem.  This follows from the global balance (THEORY.md Section 2.4)
and needs three things, each of which was a deviation before it was
fixed: the contact-vertex force of the volume-constrained energy
(`contact_force='constrained'`), contact vertices that slide along the
tube axis with the force taken along the same direction
(`contact_dof='axial'`; with the normal-direction motion a hexagonal mesh
is off by 3e-4 to 7e-6), and a boundary polygon with the perimeter-to-area
ratio of the tube (`perimeter_consistent=True`; on the tube radius itself
the height is off by 21 % on 1 ring and 0.07 % on 16).  All three are now
the defaults of `MeniscusRise`.  Local quantities stay mesh dependent: the
angle of the end segment is 60.5° on 2 segments and 10.3° on 256 for
$\theta_e$ = 9.99°, and the contact-line height is second order.

**Transient (rise from rest, three-interface law, quasi-static
meniscus).**  Not exact, second order.  Largest difference to the finest
mesh over the whole rise, in units of the exact equilibrium (Jurin) height:

| 2D segments | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| vs 32 segments | 7.5e-4 | 3.6e-4 | 2.0e-4 | 4.6e-5 | 3.3e-5 |

| 3D hexagonal rings | 1 (7 vertices) | 2 (19) | 4 (61) |
|---|---|---|---|
| vs 8 rings (217 vertices) | 8.9e-4 | 2.1e-4 | 5.0e-5 |

The cause is kinematic: the link between the contact-line speed and the
column speed goes through the shape of the polyhedral cap.  Snapshots of
all runs are in `results/self_comparison_*_rise_n*.npz` (videos with the
mesh edges visible are in the second slide deck,
`presentation/mesh_independent_contact_line.pptx`).

```bash
$PY run_self_comparison.py --dim 2 --static 2 3 4 6 8 16 32 64 128 256
$PY run_self_comparison.py --dim 3 --static 1 2 3 4 6 8 12 16 --pattern hex --dofs vertical
$PY run_self_comparison.py --dim 2 --rise 2 3 4 8 16 32
$PY run_self_comparison.py --dim 3 --rise 1 2 4 8 --pattern hex --tag _hex --t-end 0.25
```

## Is $\zeta$ a function of the fluid properties?

See [ZETA_SCALING.md](ZETA_SCALING.md) (`zeta_scaling_analysis.py`,
`results/zeta_scaling.json`, `fig/zeta_scaling.png`).  Short version:
$\zeta$ is a fluid property (one value per fluid loses nothing);
$\zeta \approx 57\mu$ holds within a factor 2 over three decades of
viscosity, power laws in $\mu$ or Ohnesorge number fit better but do not
predict; the molecular-kinetic free-energy relation
$\zeta = \mu\,(v_m/\lambda^3)\exp(\lambda^2\gamma(1+\cos\theta_e)/k_BT)$
with one site spacing $\lambda$ = 0.32 nm reproduces all three fluids
within a factor 1.3 and predicts each from the other two within 1.55
(`LinearFriction.from_molecular_kinetic`).  A water-glycerol mixture
series or a temperature series would decide between the two readings;
the published datasets that could serve are tabulated with their access
status in ZETA_SCALING.md Section 4.1.

**Angle-free three-energy formulation (2026-10-01).**  The contact-line
force is now written as the three tensions it is made of,
$\mathbf F_i = \gamma_{LV}\mathbf g_i + (\gamma_{SV}-\gamma_{SL})\ell_i\mathbf m_i$,
and the contact line moves under the unbalanced Young force per unit
length $f_i = \mathbf F_i\cdot\mathbf m_i/\ell_i$ through a force law
(`contact_line_speed_from_force`; Level C `--mobility force`, driver
`--contact-mode mobility`).  No angle enters; Young's equation is the
equilibrium $f = 0$ and the "angle" is the rotation of the discrete
surface tension relative to the wall.  Closing the force law with the
same three energies (Eyring viscosity + $\lambda^2 W_a$, registry key
`mkt-energy`) gives a model whose inputs are $\gamma_{LV}$,
$\gamma_{SV}-\gamma_{SL}$, $\mu$, $\rho$, $M$, $\lambda$, $T$ and nothing
fitted: mean L2 0.009 over the nine datasets against 0.056 for the static
angle and 0.0002 for the per-dataset fit (THEORY.md Section 3b,
ZETA_SCALING.md Section 3.1, `run_mkt_energy_prediction.py`).

**Check against the retrieved literature (2026-10-01, `lit/`,
`lit_comparison.py`, ZETA_SCALING.md Section 4.2).**  Three results change
the reading above.  (1) Blake & Batts 2019: $\zeta/\mu$ is constant
within 3 % from 15 to 55 °C, so the exponential is not an Arrhenius law
in temperature (it predicted a factor 3 drop); the model now takes a
reference state (`T_ref`, `W_a_ref`) and then reproduces that series
within 1 %.  (2) Blake & Shikhmurzaev 2002: $\zeta/\mu$ = 38 for all
eight water-glycerol solutions on PET, so the molecular-volume prefactor
is not seen there.  (3) O'Loughlin et al. 2013 bound the friction of
glycerol in clean glass capillaries at $\zeta/\eta \le 19$, four times
below the value fitted here on the Heshmati-Piri/Lunowa glycerol data,
which are model-generated surrogates: the glycerol point and the
calibration $\lambda$ = 0.317 nm are unconfirmed.  Supported by three
independent sources: the friction grows exponentially with the
solid-liquid energy; the barrier is $(0.3$-$0.5)\,W_a$ in the two
experiments and about $W_a$ in the molecular dynamics (ZETA_SCALING.md
4.2 (b)).  What is taken from the literature and what is new
in this case is listed in THEORY.md Section 7.

## Videos

Generated like the other dynamic cases (mp4 through ffmpeg, gif fallback):

| file | content |
|---|---|
| `fig/meniscus_2d_water_R0.5mm_linear-friction_n24_video.mp4` | Level C, 2D slit: meniscus chain with the liquid column, geometric angle and measured CA, h(t) vs experiment |
| `fig/meniscus_3d_water_R0.5mm_linear-friction_n6_video.mp4` | Level C, 3D tube: meridional section, triangulated surface (Heron operator), h(t) |
| `fig/meniscus_3d_glycerol_R0.5mm_linear-friction_n6_video.mp4` | same for glycerol (956 s window) |
| `../capillary_rise/fig/dynca_2d_water_R0.5mm_video_ca-linear-friction_yl_mob_arc_dd0.05_smoke.mp4` | full Lagrangian driver, best configuration (library `dynamic_plot_fluid`: pressure + velocity panels) |
| `..._smoke_column.mp4` (same stem) | same run, column view: clipped pressure, velocity magnitude + arrows, surface height vs experiment |
| `../capillary_rise/fig/dynca_2d_water_R0.5mm_video_smoke.mp4`, `..._smoke_column.mp4` | full driver, original data-driven configuration with the corner fix only |
| `../capillary_rise/fig/dynca_2d_water_R0.5mm_video_unfixed_smoke.mp4`, `..._smoke_column.mp4` | full driver with the pre-fix corner bug reproduced (`--unfixed-corners`): the checkerboard pressure, the wall-side churning and the receding column on video |

```bash
$PY run_meniscus.py --dim 2 --n 24 --n-snapshots 180 --tag _video && $PY make_meniscus_videos.py
$PY ../capillary_rise/capillary_rise_2D_dynCA.py --smoke --drive-mode surface --gif \
    --ca-model linear-friction --surface-bc yl --contact-mode mobility --init-arc --delta-diff 0.05
# re-render from the persisted history (no rerun), column view:
$PY animate_dynca_history.py ../capillary_rise/results/dynca_2d_<label>_history.pkl --style column
```

## Limitations and next steps

* The first-order error of the contact-line law is removed by the
  constrained contact force (Results 6); no reconstruction of the angle
  was needed.  The chord angle of the end segment stays first order and is
  a diagnostic only.  In the full driver the same term is opt-in and the
  next limitation there is the attachment of the contact vertex under
  remeshing.
* **Cite Buscaglia & Ausas (2011) as the first to use this approach**
  (three energies, contact-line force as the shape derivative of the
  energy, line friction, no angle in the formulation); see THEORY.md
  Section 7 for what is and is not new here, for the list of their
  techniques we could adopt (variable $\gamma$ with Marangoni force,
  semi-implicit surface tension, total wetting) and for their test cases,
  which we should reproduce once the full dynamic solver works.
* Model for further development (decided 2026-10-01): the three-interface
  model of THEORY.md Section 3c.  It gives the same results as the single
  friction when its liquid-vapour coefficient is zero, is equally mesh
  independent, and keeps one energy and one dissipation coefficient per
  interface, which is the form that connects to molecular dynamics and to
  the mixture thermodynamics.
* The Level C solver is over-damped and quasi-static by construction
  (Bond and Weber numbers small; early water rise has We ~ 1); the
  physical meniscus dynamics are not resolved.  The explicit relaxation
  needs $\sim n_{\text{relax}}(R/h)^2$ steps per run; an implicit step
  would remove that.
* Promotion path: `_contact_angle_models.py` and `_contact_line_force.py`
  depend only on numpy/scipy and the two ddgclib operators; they can move
  to `ddgclib/operators/contact_line.py` unchanged.  Inside the multiphase
  pipeline the contact vertices would receive $F_i^{\parallel}$ (with the
  equilibrium angle) plus the friction $-\zeta\ell_i u_i^{\parallel}$, i.e.
  the GNBC on dual cells of the grok report.
