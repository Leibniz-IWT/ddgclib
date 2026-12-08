# Settling sphere: one unresolved particle, two-way coupled

With a smooth transfer kernel and the derived self correction, a glass bead
(d = 50 µm) in glycerol in a closed 1 cm box settles within 1 % of the
wall-corrected Stokes velocity on every mesh and kernel radius tested
(Figure 2, measured 2026-12-07). Once the kernel radius R is two mesh edges or
more, it is within 0.3 %. With the inverse-distance weights of the default preset
it settles too fast by A d / h, where h is the mean mesh edge and A = 0.95 to
1.51 depends on where the particle sits in its stencil. Three meshes confirm
this law together with the continuum wall term (Figure 1). The momentum budget
of fluid plus particle closes to 1.8e-13 of the net weight in every run.

## Model

Fluid parcels i (fixed mass m_i, dual cell V_i) and the particle p advance in
one explicit step from the state at time n:

    m_i du_i/dt = F_stress,i - w_pi D_p
    m_p dv_p/dt = m_p g + F_p + D_p
    D_p = c (u_f*(x_p) - v_p),   c = 3 pi mu d,   u_f(x_p) = sum_i w_pi u_i
    F_p = -V_p (grad p' + rho_f g)

F_stress,i is the integrated Cauchy stress over the dual cell. The fluid
carries the reduced pressure p' = p - rho_f g . x and no body force, so the
coupler adds the hydrostatic part -rho_f V_p g of the pressure force. The same
weights w_pi (sum 1) interpolate the velocity and spread the reaction, so the
exchange conserves momentum to round-off and its power -D . (u_f - v) only
dissipates. The particle relaxation time tau_p = m_p / c = 2.5e-7 s is far
below the step, so the drag uses the closed-form relaxation over the step.

Two transfers are compared (registry axis `particle_transfer`):

- `idw`: inverse distance over the 6 nearest vertices. Its width is about one
  mesh edge and it is not smooth in x_p.
- `kernel`: the Wendland C2 kernel W(q) = (1 - q)^4 (1 + 4 q), q = |x_i - x_p| / R,
  of support radius R (a length of its own, not tied to the mesh), normalized
  with the dual volumes: w_pi = W_i V_i / sum_j W_j V_j.

**Self correction** (axis `particle_self_correction`, derived, not calibrated).
A force F spread with the normalized kernel Ŵ drives, in unbounded Stokes
flow, a flow whose kernel average is M F with

    M = <1/r> / (6 pi mu),   <1/r> = ∫∫ Ŵ(x) Ŵ(y) / |x - y| dx dy = (1536 / 715) / R,

because the Oseen tensor averaged over directions is I / (6 pi mu r). Newton's
shell theorem turns <1/r> into polynomial integrals (a Monte Carlo check
gives 2.152 against 2.1483). The particle should see the flow without its own
disturbance, u_f* = u_f + M D. With D = c (u_f* - v) this is the drag
coefficient

    c' = c / (1 - c M),   c M = a / a_eff,   a_eff = 0.4655 R,

against the plain interpolated velocity, used in the closed-form update. The
walls' flow is kept. At steady state the coupling dissipates F^2 / c' and the
mesh flow F^2 M, which add up to the Stokes dissipation F^2 / c. A second
value, `regularized_oseenlet`, scales M by the steady Oseen factor of the
kernel for particles that outrun their disturbance (Section 3).

| preset | transfer | self correction |
|---|---|---|
| `settling_sphere_3D` | `idw` | none |
| `settling_sphere_3D_kernel` | `kernel`, R = `--kernel-radius` (2.5 mm) | `regularized_stokeslet` |

Both use `particle_coupling='two_way'`, `particle_drag_update='exponential'`,
`particle_pressure_force='pressure_gradient'`, `connectivity='dual_only_bare'`
and `edge_area_source='p_ij_simplex'`. Each run records its `methods.json`.

Physics (SI): rho_f = 1260, mu = 1.41, rho_p = 2500, g = 9.81, L = 0.01, so
v_St = (rho_p - rho_f) g d^2 / (18 mu) = 1.198e-6 m/s. Numerics: the box
builder at refinement 2, 3, 4 (189, 1241, 9009 vertices, lattice spacing
L / 4, L / 8, L / 16, mean edge h = 2.57, 1.28, 0.64 mm), a linear Tait
equation of state with c0 = 4 mu / (rho_f h), step
min(0.25 h_min / c0, 0.1 rho_f h_min^2 / mu). The terminal velocity is the
mean over the last fifth of 0.3 (refinement 2), 0.15 (3) or 0.1 (4) viscous
times rho_f L^2 / mu. At refinement 3 the value at 0.15 differs from the one at
0.5 by 3e-4 v_St. The particle moves about 0.1 µm, so this case tests the
force balance, not transport through the mesh.

**Reference.** A resolved sphere in a closed box settles slower than Stokes'
law. For a point force at the center of the cube

    v_ref = v_St (1 - K d / L),   K = 1.962 +- 0.01,

inferred from the recorded closed-box Stokes solutions of study 04
(`manuscripts/single_phase/04_fluid_particle_system/data/ref_box_stokes.json`,
staggered grid at 64^3 and 128^3, a uniformly forced sphere of radius R0
settles at V0 (1 - k R0 / L - k2 (R0 / L)^3), k = 3.27 from the grid-extrapolated
values at R0 / L = 0.05 and 0.1, K = 0.6 k). Here v_ref = 0.99019 v_St. The
particles sit within 0.08 L of the center, where the wall term changes at
second order only (inferred, under 0.02 % of v_St).

## 1. Inverse-distance weights: the self-induced velocity

![IDW scaling](fig/scaling_idw.png)

**Figure 1.** Excess settling velocity with inverse-distance weights against
d / h, for four places of the particle in its stencil (offsets from the box
center in lattice units, the same place on every mesh). Gray: the fit
A d / h + B d / L. Dotted: the wall-corrected Stokes value.

At steady state the exponential update gives exactly
v_p = v_St + u_f(x_p) + (pressure self-force) / c, and the pressure
self-force is below 2e-5 v_St. So the excess is the fluid velocity the particle
induced itself, plus the return flow of the box. Fits of

    v_p / v_St - 1 = A d / h + B d / L

(measured, `results/scaling_study.json`):

| offset (lattice units) | refinements | A | B | A with B = -1.962 per mesh |
|---|---|---|---|---|
| (0, 0, 0), on a vertex | 2, 3, 4 | 1.480 | -1.795 | 1.509, 1.511, 1.489 |
| (0.31, 0.17, 0.42), generic | 2, 3, 4 | 0.952 | -1.887 | 0.970, 0.962, 0.956 |
| (0.25, 0.25, 0.25), mid edge | 2, 3 | 0.951 | -1.835 | 0.983, 0.967 |
| (0.5, 0.5, 0), face center | 2, 3 | 0.978 | -1.955 | 0.980, 0.979 |

On three meshes the two-parameter law fits to 4e-4 v_St (on the vertex) and
2e-5 v_St (generic point), with d / h = 0.019, 0.039, 0.078 and excesses up to
+10.7 %. The wall term B agrees with the continuum value -1.962 within 9 %, and A
is constant over the meshes within 1.5 % at each position (the refinement 4
runs are 0.1 viscous times long, which accounts for about 3e-4 v_St). So the
diagnosis holds: the error
is the particle's own disturbance, smeared over about one edge, and it grows
linearly in d / h. Inverse distance puts almost all the weight on a vertex
the particle sits on, which is why A is 1.5 there and about 0.97 elsewhere.
In terms of the regularized Stokeslet below, A = 0.97 corresponds to an
effective blob radius a_eff = 0.52 h.

## 2. Smooth kernel and self correction

![Kernel scaling](fig/scaling_kernel.png)

**Figure 2.** Settling velocity over the wall-corrected Stokes value with the
kernel, against R / h (left) and R / L (right). Filled: with the self
correction. Open: without it (from the same runs: at steady state the fluid is
driven by D = -F_o through the same weights either way, F_o = m_p g + F_p).
Gray band: 1 %.

| R [mm] | R / L | refinement | R / h | corrected | uncorrected | a / a_eff |
|---|---|---|---|---|---|---|
| 1.25 | 0.125 | 3 | 0.98 | +0.91 % | +5.24 % | 4.30 % |
| 1.25 | 0.125 | 4 | 1.97 | +0.24 % | +4.57 % | 4.30 % |
| 2.5 | 0.25 | 2 | 0.97 | +0.64 % | +2.81 % | 2.15 % |
| 2.5 | 0.25 | 3 | 1.96 | +0.26 % | +2.43 % | 2.15 % |
| 2.5 | 0.25 | 4 | 3.93 | +0.08 % | +2.25 % | 2.15 % |
| 3.75 | 0.375 | 2 | 1.46 | +0.50 % | +1.94 % | 1.43 % |
| 3.75 | 0.375 | 3 | 2.94 | +0.13 % | +1.58 % | 1.43 % |
| 3.75 | 0.375 | 4 | 5.90 | +0.10 % | +1.55 % | 1.43 % |

Measured, against v_ref. Findings:

- **The kernel alone is not enough.** Without the correction the excess is
  about a / a_eff plus a mesh error, 1.6 to 5.2 %. Pushing it below 1 % by
  width alone needs a_eff > 100 a, a kernel of half the box here.
- **The correction is needed, and it works.** It removes a / a_eff exactly,
  and what is left is the difference between the mesh's flow of the blob and
  the continuum one. That residual depends on R / h alone (+0.26 % with R = 2.5
  mm on refinement 3 and +0.24 % with R = 1.25 mm on refinement 4, both at
  R / h = 2). It falls from 0.6 to 0.9 % at one edge to 0.1 % at four to six
  edges, where it levels off. The floor of about 0.1 % is inferred to be the
  wall flow averaged over the kernel and the short refinement 4 runs (3e-4).
- **Position independence.** At refinement 3 and R = 2.5 mm the residual is
  +0.24, +0.26 and +0.51 % at three places in the stencil (the last on a
  vertex at the box center), a spread of 0.27 %. Inverse distance on the same
  mesh spreads by 2.2 % (+3.8 to +6.0 %).
- **Check of the inference.** A run without the correction (refinement 3,
  R = 2.5 mm) settles at 1.01421 v_St, the uncorrected value inferred from
  the corrected run to 5 digits.
- **Trade-off.** A wider kernel resolves the blob better, but it also averages
  the wall flow over its support and, with many particles, smooths the
  interaction between particles closer than R. The correction is for steady
  Stokes flow: it assumes the disturbance has had R^2 / nu to build up and that
  the kernel Reynolds number rho_f v R / mu is well below one (here 3e-6).
  Section 3 shows what happens when it is not.

## 3. Like for like: single particle sedimentation of Robinson et al. (2014)

`robinson2014_sps.py` reruns the test of Robinson, Ramaioli and Luding (Int. J.
Multiphase Flow 59, 2014, Sect. 5, Table 1 p. 125): a glass bead d = 0.1 mm,
rho_p = 2500, released at 0.8 of the height of a 4 x 4 x 6 mm column of water
(rho 1000, mu 8.9e-4, Re_p = 1.03) or water with glycerol (rho 1150, mu 8.9e-3,
Re_p = 0.011), Stokes drag, two-way coupling. Reference, their Eq. (35):
v(t) = u_t (1 - exp(-t / t_d)). Their result (p. 127, 128, Figs. 4 and 5):
below 1 % after about t_d, and Fig. 4 spans 10 t_d. In water the terminal velocity
averaged over 0.34 s is off by 0.2 % (mean) +- 0.8 % (standard deviation) at
h / d = 6, where h is the SPH smoothing length and the coupling kernel has the
radius 2 h = 12 d. Ours: refinement 3 (cells 0.5 x 0.5 x 0.75 mm, mean edge
6.0 d), kernel radius 12 d, the same 0.34 s window in water and the last
0.2 s of 0.6 s in water-glycerol (where the particle falls 0.5 mm).

| fluid | transfer | mean error | std | Robinson et al. |
|---|---|---|---|---|
| water | inverse distance | +7.0 % | 1.3 % | +0.2 % +- 0.8 % |
| water | kernel, 12 d | +3.0 % | 0.4 % | |
| water | kernel, 12 d, steady correction | -5.8 % | 0.3 % | |
| water | kernel, 12 d, Oseen correction | +0.35 % | 0.35 % | |
| water, mesh edge 3 d | kernel, 12 d, Oseen correction | -0.10 % | 0.24 % | |
| water-glycerol | inverse distance | +11.7 % | 0.2 % | below 1 % up to 10 t_d |
| water-glycerol | kernel, 12 d | +5.7 % | 0.06 % | |
| water-glycerol | kernel, 12 d, steady correction | -3.2 % | 0.03 % | |
| water-glycerol | kernel, 12 d, Oseen correction | -3.0 % | 0.03 % | |

Measured. In water the kernel Reynolds number rho_f u_t R / mu is 12. The
particle outruns its disturbance, so the steady Stokes correction (a / a_eff =
8.95 %) over-corrects. The steady Oseen self-mobility of the same kernel,

    M_Os / M = ∫ |Ŵ(k)|^2 g(s) dk / ((4/3) ∫ |Ŵ(k)|^2 dk),
    g(s) = 2 [(1 + s^2) atan(s) / s^3 - 1 / s^2],   s = rho_f u_t / (mu k),

is 0.297 at Re_R = 12.4, so the kernel should see +2.66 % of its own
disturbance. That matches the measured +3.0 %. The derivation: a force moving
at U through fluid at rest drives, in its own frame,
u^(k) = (I - k k / k^2) F Ŵ(k) / (mu k^2 - i rho_f k . U), and the kernel
average along F parallel to U reduces to the integral above. Used as the
self-mobility (axis value `regularized_oseenlet`, the kernel Reynolds number
from the drag-dominated slip |F_o| / c), it brings water to +0.35 % +- 0.35 %,
next to their +0.2 % +- 0.8 % (measured). It is steady: at 10 t_d, before the
disturbance has formed, it still over-corrects by 2.2 %. In
water-glycerol (Re_R = 0.13, M_Os / M = 0.98) the disturbance builds up fully.
The uncorrected excess +5.7 % is the steady self-velocity 8.95 % minus a slowdown
by the closed box. The corrected -3.2 % is that slowdown plus the mesh
residual of Section 2 (+0.3 % at R / h = 2 in the 1 cm box). The slowdown is
physical (the lid is 12 d above the release point, the side walls 20 d away),
but we have no reference for this box, so the corrected number is not yet a
verdict. Their Fig. 4 comparison stops at 10 t_d = 1.6 ms, before any
disturbance exists. Our step there is 15.6 t_d (3.5 t_d in water), so the
first step is already past it.

**What their case needs that we lack.** (1) A self-mobility that also
depends on the time since release (the Oseen one is steady). (2) Periodic
side walls with the coupler: the library has periodic connectivity, but the
stencil search does not wrap across the seam. (3) The hydrostatic pressure in
the fluid: we use the reduced pressure, because a weakly compressible column
needs c0 > 10 sqrt(g H), 30 (glycerol) to 100 (water) times our step count.
The hydrostatic part of the buoyancy is exact by construction
(`test_dem_coupling.py::TestPressureForce`). (4) A closed-box reference for
the water-glycerol column.

**Resolution.** Halving the mesh edge to 3.0 d at the same kernel radius
12 d takes the uncorrected water run from +2.97 % to +2.51 % +- 0.28 %, toward
the continuum Oseen value 2.66 % (measured, refinement 4). With the Oseen
correction it settles at -0.10 % +- 0.24 % (+0.35 % on the coarser mesh), at
mesh edges of 3 d and 6 d against their 1.5 d to 6 d.

## Momentum budget

Per sampled step,

    (P^{n+1} - P^n) / dt = W_net - F_wall + sum_i F_stress,i,
    P = sum_i m_i u_i + m_p v_p,   W_net = m_p g + F_p,

with F_wall the force of the fluid on the frozen wall vertices. Measured in
every run: closure residual below 1.8e-13 W_net, drag exchange (reactions plus
drag) below 3.1e-15 W_net, and the walls carry 0.99998 W_net at the end of the
refinement 2 run. Without feedback (`--arm one_way`) the particle settles at
Stokes' law to 2e-14, the walls carry nothing and the budget misses one net
weight per step.

## Run

From the repository root, in the `ddg` environment:

```bash
python cases_dynamic/settling_sphere/settling_sphere_3D.py               # about 40 s
python cases_dynamic/settling_sphere/settling_sphere_3D.py --arm one_way # reference without feedback
python cases_dynamic/settling_sphere/settling_sphere_3D.py --preset settling_sphere_3D_kernel --refinement 3 --t-end 0.15 --no-anim
python cases_dynamic/settling_sphere/settling_sphere_3D.py --refinement 3 --offset 0 0 0 --t-end 0.15 --no-anim
python cases_dynamic/settling_sphere/scaling_study.py                    # tables and Figures 1, 2 from stored runs
python cases_dynamic/settling_sphere/robinson2014_sps.py --fluid water --no-anim
```

Options of `settling_sphere_3D.py`: `--preset`, `--kernel-radius R` (m),
`--self-correction {preset,none}`, `--arm {two_way,one_way}`,
`--refinement N`, `--offset OX OY OZ` (lattice units from the center),
`--diameter d`, `--t-end T` (viscous times), `--record-every N`, `--no-anim`.
Refinement 3 takes 3 to 4 minutes for 0.15 viscous times. Refinement 4 takes
8 s per step on a quiet machine and 12 s on a loaded one, about 1.5 hours for
0.1 viscous times; most of a step is the geometry refresh (profile of study 04).

## Outputs

- `results/<tag>/summary.json`: terminal velocity over v_St and over v_ref,
  its parts, the uncorrected and corrected steady values, budget residuals
- `results/<tag>/timeseries.csv`, `results/<tag>/budget.csv`,
  `results/<tag>/methods.json`, `results/<tag>/snapshots/`
- `results/scaling_study.csv`, `results/scaling_study.json`: one row per run
  and the fits of Section 1
- `results/robinson2014_sps_<fluid>_r<N>_<transfer>/`: the Section 3 runs
- `fig/<tag>_velocity.png`, `fig/<tag>_momentum.png`, `fig/scaling_*.png`,
  `fig/robinson2014_sps_*_error.png`

`<tag>` is the preset name with `_k<R>mm`, `_nocorr`, `_one_way`, `_r<N>` and
`_o<offset>` appended as they apply. Interactive replay:

```bash
python -m ddgclib.scripts.view_polyscope --snapshots cases_dynamic/settling_sphere/results/settling_sphere_3D/snapshots
```

## Open

- A self-mobility that depends on the time since release (both corrections
  are steady and over-correct by about 2 % in the first 10 t_d), and a test of
  the Oseen value away from the Robinson water case.
- A resolved reference for the off-center positions (the wall term is taken
  at the center).
- Many particles: `cases_dynamic/falling_cloud/`.
