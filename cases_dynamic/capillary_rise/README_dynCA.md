# Dynamic Capillary Rise

Two generations of drivers live here:

- `capillary_rise_2D.py` / `capillary_rise_3D.py` — original scaffold
  (static-contact-angle Washburn body force, closed reservoir).
- `capillary_rise_2D_dynCA.py` / `capillary_rise_3D_dynCA.py` — **dynCA**
  (2026-07): data-driven contact forcing using the machinery validated in
  the oscillating-droplet solver campaign (exact barycentric dual volumes,
  EOS clip coherence, mass-conserving remesh, no global retriangulation).

## Data-driven contact force (no contact-angle model)

There is no rigorous mesh-independent three-phase contact force model in
the library.  The dynCA cases therefore *back-compute* the meniscus
driving force from the measured dynamic contact angle CA(t) of
Heshmati & Piri (2014), as sampled by the Lunowa et al. (2022) fitting
repository vendored under `data/caprise/` (note: the CSVs there are
model-generated surrogates of the experiment, not the raw measurements —
see `data/caprise/dynamic-capillary-rise-main/README.md`).

Two closure directions, both in `src/_dynamic_ca.py`:

1. **Forward** — drive the momentum balance with measured CA(t) and
   predict the rise h(t).
2. **Inverse** — from measured h(t), back-compute the driving pressure
   / implied contact angle and compare with the measured CA(t).

`backcompute_contact_force.py` runs both directions of the *reduced*
(ODE) closure for all 9 fluid/radius datasets:

```bash
python cases_dynamic/capillary_rise/backcompute_contact_force.py
```

Result (see `results/backcompute_summary.json`): the measured-CA(t)
forcing reproduces the measured rise to normalized L2 ~ 1e-4–5e-4 on all
datasets, versus 0.016–0.13 with the static angle — the dynamic contact
angle is the entire story; Poiseuille drag + gravity + inertia explain
the rest of the experiment.

## Matched 2D slit

The 2D mesh case uses a slit of half-width `a = R/2` with viscosity
`mu_2d = (2/3) mu`, which makes the 2D reduced dynamics *identical* to
the 3D tube (same driving pressure, drag coefficient, and Jurin height),
so simulated h(t) compares directly against tube experiments.

## dynCA mesh simulation (2D)

```bash
# short sanity window
python cases_dynamic/capillary_rise/capillary_rise_2D_dynCA.py --smoke --drive-mode body
# production window
python cases_dynamic/capillary_rise/capillary_rise_2D_dynCA.py --t0 0.01 --t-end 0.06 --nx 4 --drive-mode body
```

Ingredients (all bookkept in an exchange ledger; mass closure checks to
~1e-15 every run):

- **Reservoir** — Eulerian mass-source band below the datum (y < 0)
  held at the hydrostatic EOS density each step, plus adaptive-remesh
  edge splits: vertex injection without a ghost mesh.
- **Walls** — frozen no-slip film with prescribed hydrostatic density
  (dummy-particle treatment); fluid within 0.05 dx of the wall line is
  absorbed into the film; the wall is impenetrable.
- **Contact line** — slaved kinematically to the measured dynamic
  contact angle (force-free: a finite line force on a point vertex of
  vanishing mass is mesh-dependent), with contact-line speed limited to
  ~3x the measured rise rate.
- **Free surface** — polyline chain with normal-projected line tension;
  `--drive-mode surface` uses the full measured-CA drive at the contact
  (resolved-meniscus prototype), `--drive-mode body` uses the
  Washburn-equivalent body force `P_cap(t)/(rho h)` with the tension
  acting only as a cohesion regularizer.
- **Mesh maintenance** — mass-conserving merge + adaptive remesh every
  few steps (Poiseuille shear slides the fast center columns past the
  frozen wall film), followed by a density-continuity repair.

### 2026-09-25 update: root cause of the stall found and fixed

The "spurious compression at the free-surface half-cells" below was not a
free-surface problem.  `_cleanup_orphans()` (inside `maintain_mesh()`,
run at step 0) merged every vertex with two or fewer neighbours, which
deleted the two **top corner vertices** of the structured strip (they
have exactly two neighbours in the alternating-diagonal pattern).  The
free-surface chain then ran from the top row diagonally down to the wall
vertex one row below: a permanent 45-degree kink in the polyline tension
(0.7 gamma on an 8 ug half-cell, 6000 m/s^2) at both walls, and a contact
vertex slaved from one row below racing up at the velocity cap.  A column
*at rest* produced +-1800 Pa pressure noise within 1000 steps.  Fix:
domain-boundary vertices are exempt from the orphan cleanup (quiescent
noise now 2-7 Pa).  The second, flow-excited noise source (checkerboard
density mode of the collocated pressure flux) is damped by the optional
gradient-corrected density diffusion `--delta-diff`.  New opt-in flags
(defaults unchanged): `--surface-bc yl` (discrete Young-Laplace pressure
on the surface half-cells), `--contact-mode mobility` (energy-gradient
contact line with a dynamic contact-angle model, `--ca-model`),
`--tension full`, `--init-arc`, `--delta-diff`, `--quiescent`,
`--c0-factor`, `--print-every`.  Diagnosis, tests and results:
`cases_dynamic/capillary_rise_energy_grad/README.md` (Section 5).

### Status / known limitation (pre-2026-09-25 text, kept for the record)

Best configuration to date (`results/dynca_2d_water_R0.5mm_prod2.json`,
water R=0.5 mm): over the healthy window t = 0.010–0.013 s the resolved
simulation reaches h = 0.514 cm vs 0.544 cm measured (−5.5 %,
normalized L2 = 0.14) with a rise rate of 25 vs 38 cm/s; it peaks at
0.573 cm at t = 0.017 s and then stalls: spurious compression
accumulates at the free-surface half-cells and the surface region churns
(full-window L2 = 0.69; mass-exchange ledger closes to ~4e-15).  The
single-phase free surface under capillary tension is the open problem —
the proper fix is the two-phase (liquid/gas) interface treatment from
the oscillating-droplet pipeline, which requires a contact-line model at
the wall.  Ghost-pressure (p = 0) and slaved-piston closures were both
tried and fail structurally (pressure-field inversion / momentum
absorption + crowding sink).

### Solver findings fed back upstream

- `hyperct.remesh edge_flip_2d` now performs barycentric-share mass /
  m_phase / momentum transfer (flips previously stepped all four quad
  vertices' densities by O(1); observed as a contact-corner density
  halving to the EOS clip floor).  Fast suite: 833 passed / 0 failed.
- `edge_collapse_2d` still does not compensate *ring-neighbour* dual
  share changes — the dynCA driver works around this with its
  density-continuity repair; a proper upstream fix would mirror the
  flip treatment.
- The 3D extruded-disk Delaunay tube requires *topological* boundary
  tags (`boundary_from_simplices`) — positional tags crash the legacy
  3D dual walk.

## 3D diagnostic case

```bash
python cases_dynamic/capillary_rise/capillary_rise_3D_dynCA.py --t0 0.03 --t-end 0.045 --n-rings 2
```

3D remains diagnostic-quality: the exact simplex dual-volume switch is
intentionally not enabled in 3D (see `NOTE(lane3-dual-volume)`), there
is no 3D adaptive remesh, and the reservoir band stretches without
resolution recovery — keep windows short.

## References

- Heshmati & Piri (2014), Langmuir 30, 14151–14162.
- Lunowa, Bringedal & Pop (2022), Langmuir 38 (DOI 10.1021/acs.langmuir.1c02680).
