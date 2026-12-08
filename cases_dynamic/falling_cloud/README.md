# Falling cloud: 300 unresolved particles, one explicit step

A spherical cloud of 300 glass beads in glycerol, in a closed 1 cm cube,
settles at 0.932 of the closed-box Stokes reference velocity at 2 mesh edges
per cloud radius (Figure 1, measured 2026-12-07). The drag exchange of all
particles cancels to 5.5e-15 of the total net weight, contact detection runs
every step and finds no contact, and a step costs 1.1 s, of which the coupling
of 300 particles takes 0.04 s. The default run takes about 7 minutes.

![Cloud](fig/falling_cloud_3D_N300_r3_k1.5mm.png)

**Figure 1.** Left: particle positions at the end, colored by the particle
velocity relative to an isolated particle, in units of V0. Right: cloud
velocity over the unbounded value V0 against time in viscous times. Dotted:
V0. Dashed: the closed-box reference r V0. The early overshoot is the acoustic
transient of the weakly compressible fluid.

## Model

Stage 1 of the falling cloud of Metzger, Nicolas and Guazzelli (J. Fluid Mech.
580, 2007): the initial velocity of the cloud. Fluid parcels i and particles p
advance in one explicit step from the state at time n:

    m_i du_i/dt = F_stress,i - sum_p w_pi D_p
    m_p dv_p/dt = m_p g + F_p + D_p + (contact forces)
    D_p = c' (u_f(x_p) - v_p),   u_f(x_p) = sum_i w_pi u_i,   c' = c / (1 - c M)

with the coupler of `PRESETS['falling_cloud_3D']`: two-way coupling,
closed-form drag update, pressure-gradient force, the Wendland C2 transfer
kernel of radius R_k = 1.5 mm normalized with the dual volumes, and the
regularized-Stokeslet self correction. Each particle sees the flow of the
others and of the walls, not its own (derivation in
`cases_dynamic/settling_sphere/README.md`). The fluid carries the reduced
pressure. Contacts use a soft linear spring, k_n = 0.05 N/m, so that a
contact lasts 19 fluid steps. The DEM step applies contact forces
explicitly, outside the closed-form drag update.

**Reference.** In unbounded Stokes flow a spherical cloud of N point forces
F and radius R0 settles, on top of the velocity U0 of an isolated particle, at

    V0 = N F / (5 pi mu R0)

(Metzger et al. 2007, p. 285, after Eq. 2.2, the Hadamard-Rybczynski velocity
of a drop with the viscosity of the fluid). We report V = <v_p> - U0, with
U0 = F / (6 pi mu a). The closed cube slows the cloud to r V0, where r is the
ratio recorded for a uniformly forced sphere at the box center by the
independent staggered-grid Stokes solver of study 04
(`manuscripts/single_phase/04_fluid_particle_system/data/ref_box_stokes.json`,
128^3 cells): r = 0.2877 at R0 / L = 0.25. That solver is a continuum
reference. It has no particles and no kernel.

| quantity | value |
|---|---|
| particles N, radius a | 300, 128 µm (volume fraction N (a/R0)^3 = 0.04, as set A of Metzger et al.) |
| cloud radius R0, box side L | 2.5 mm, 10 mm |
| fluid, particles | rho_f 1260, mu 1.41 Pa s, rho_p 2500 (SI) |
| U0, V0, V0 / U0 | 3.13e-5 m/s, 5.75e-4 m/s, 18.4 |
| cloud Reynolds number rho_f V0 R0 / mu | 1.3e-3 |
| mesh | refinement 3, 1241 vertices, mean edge 1.28 mm, R0 / h = 1.96 |
| kernel radius R_k, a / a_eff | 1.5 mm = 0.6 R0 = 2.5 mean particle spacings, 0.18 |
| run | 0.3 viscous times rho_f L^2 / mu, 348 steps, dt = 7.7e-5 s |

## Results

| transfer | V / V0 | V / (r V0) | contacts | exchange / (N F) | s per step |
|---|---|---|---|---|---|
| kernel + self correction (default) | 0.2681 +- 0.0003 | 0.932 | 0 | 5.5e-15 | 1.10 |
| inverse distance, no correction | 0.2772 +- 0.0003 | 0.963 | 0 | 5.2e-15 | 0.95 |

Measured. V is the mean over the last third of the run, +- its standard
deviation there. The cloud moves 0.002 R0, so this is the quasi-static initial
velocity. The inverse-distance run looks closer to the reference only because
each particle also rides on its own disturbance, A d / h U0 = 0.19 U0 = 0.010 V0
with A = 0.97 from the settling sphere (inferred). Without it the run gives
0.927, which agrees with the kernel run (0.932). That self-induced shift is the
same for every particle only on average. With inverse distance it varies by a
factor 1.5 with the place in the stencil.

Study 04 found 0.88 to 0.93 of the same reference at 1.6 to 2.4 mesh edges
per radius and 0.964 at 3.1 with its prototype driver (recorded). The
remaining 7 % deficit has two candidate causes that this run cannot separate:
the mesh resolves the cloud with two edges per radius, and the kernel smears
each force over 0.6 R0, which makes the effective cloud larger and slower
(inferred). The next run is refinement 4 at the same R_k (R0 / h = 4, about
2 hours for 0.15 viscous times), then a sweep in R_k.

**Contacts.** Contact detection runs every step and found no overlapping pair
(the cloud is dilute, 4 % solids, and particles move 0.002 R0 relative to the
box). Contacts are active but did not occur.

**Cost per step** (measured, loaded machine): fluid 1.01 s, coupling of 300
particles 0.042 s with the kernel (0.026 s with inverse distance), DEM step
and contact detection 0.013 s. The fluid step dominates, as in study 04.

## Run

From the repository root, in the `ddg` environment:

```bash
python cases_dynamic/falling_cloud/falling_cloud_3D.py                  # about 7 min
python cases_dynamic/falling_cloud/falling_cloud_3D.py --transfer idw   # inverse distance, no correction
python cases_dynamic/falling_cloud/falling_cloud_3D.py --refinement 2 --n-particles 40 --kernel-radius 3e-3 --t-end 0.03 --no-anim  # smoke
```

Options: `--transfer {preset,idw}`, `--refinement N`, `--n-particles N`,
`--cloud-radius R0/L`, `--volume-fraction phi`, `--kernel-radius R_k` (m),
`--contact-stiffness k_n` (N/m), `--t-end T` (viscous times), `--seed`,
`--record-every N`, `--no-anim`.

## Outputs

- `results/<tag>/summary.json`: V / V0, V / (r V0), contacts, exchange
  residual, cost per step and its split, run parameters
- `results/<tag>/timeseries.csv`: cloud velocity, its spread, contacts and
  exchange residual every `--record-every` steps
- `results/<tag>/particles.npz`: initial and final positions, final velocities
- `results/<tag>/methods.json`, `results/<tag>/snapshots/` (`u`, `p`)
- `fig/<tag>.png`, `fig/<tag>.mp4`

`<tag>` is `falling_cloud_3D_N<N>_r<refinement>_k<R_k>mm` or `..._idw`.
Interactive replay:

```bash
python -m ddgclib.scripts.view_polyscope --snapshots cases_dynamic/falling_cloud/results/falling_cloud_3D_N300_r3_k1.5mm/snapshots
```

## Open

- Convergence in R0 / h and in R_k (refinement 4, then R_k from 0.3 to 0.6 R0).
- The time evolution of Metzger et al. (Figs. 4 and 6) needs the cloud to
  fall many radii: a reconnecting mesh, the near-field pair correction below
  the kernel radius, and contact forces inside the closed-form drag update
  (four-way coupling). The coupler keeps them separate so they can be added.
- The real vessel (4 x 10 cm cross-section) instead of the 1 cm cube.
