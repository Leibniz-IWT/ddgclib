# laneS (December): a viscous bound in the droplet runners' time step, the 2D error separated by amplitude, a signed pin beside the 2D l2

Date: 2026-12-06, the owner's workstation (AMD Ryzen 9 7950X, conda env
`ddg`: Python 3.13, the live hyperct tree). HEAD before the lane:
ddgclib `b0b3af9`, hyperct `9b7fa00` (not touched). Not to be confused
with the October lane S (`laneS-exact-setup-dual-volumes.md`).

Notation as in the lane C log of December: "N/M" is outer refinement N /
droplet refinement M. Errors are in units of eps R0 (eps = 0.05, R0 =
0.01 m, so 5e-4 m). "l2" is the case's `l2_error_normalized` against the
Rayleigh-Lamb reference, "l2 two-fluid" the same against the two-fluid
reference. "Late error" is the mean signed apex error over the last
quarter of the frames (positive = the droplet decays too slowly). Arms
are `replace` keywords on `oscillating_droplet_2D_projection1` through
the shipped runner, so `p2` IS the default preset
`PRESETS['oscillating_droplet_2D']` and `base` the previous default.
Every number is one fresh process per run (protocol rule 8), at most 8
solver processes at once.

## 0. Verdict

- **The time step of both droplet runners now carries a viscous term**

      dt = min( 0.25 dx_min / c_s,  0.5 sqrt(rho_d dx_min^3 / gamma),
                c_visc min_{edges (i,j), phases k on the edge} |x_j - x_i|^2 / nu_k ),
      nu_k = mu_k / rho0_k (reference density of phase k),  c_visc = 0.5

  (`ddgclib.operators.multiphase_stress.explicit_viscous_dt`, `c_visc`
  in `src/_params.py`). It is inactive on every pinned mesh and every
  droplet pin is equal to the bit (section 3). It decides the step on
  every 2D mesh with droplet refinement 4 or finer and on none with
  droplet refinement 2 or 3 (outer refinement 2 to 5 measured): 2/4,
  3/4 and 4/4 6.3598e-05 -> 5.1772e-05 s, 5/4 6.8178e-06 -> 3.7185e-06
  s, 2/5 to 5/5 2.8188e-05 -> 1.0170e-05 s. (The first version of this
  log said "at 4/4 and 5/5 and nowhere else". That was wrong for the
  off-diagonal meshes; corrected in the fix round, section 11.)
- **The limit is derived for the viscous term on the set-up mesh, and it
  agrees with the measured bracket.** The viscous flux of the
  multiphase force is a weighted graph Laplacian.
  Explicit Euler in the velocity is stable for `dt lambda_max <= 2`.
  On the 4/4 mesh that limit is `nu dt / dx^2 = 0.808` on the deciding
  edge (0.823 / 0.860 / 0.764 on 2/2, 3/3 and 5/5). The run is stable
  at 0.798 over 960 steps and lost at 0.829 by step 192 (section 2).
  `c_visc = 0.5` is a margin of 1.5 to 1.7 below the limit of the
  initial mesh on the diagonal meshes. On the stitched 5/4 mesh, whose
  shortest edge is isolated, the edge number is far too strict: the
  operator allows 11.25 there (section 2).
- **Fix round 1 (2026-12-07): the runs made before this lane reproduce
  again** (section 11). An explicit `main(dt=)` is held to the
  acoustic and capillary step only, as before the lane, so lane C's
  fixed-step commands run unchanged; the score records the viscous
  number of the step taken. A runner-step run made before this lane on
  a mesh where the bound is active is reproduced with
  `diagnose_lane_d_arms.py run ... --c-visc inf`. A new test class
  checks that both runners hand the viscous step to the integrator.
- **The bound is sufficient over the full horizon at 4/4 and 5/5**
  (section 4). 5/5 with the runner's own step (1.0170e-05 s, 11238
  steps) is stable: l2 0.048064407730066185, l2 two-fluid
  0.05708111014660309, late error -0.0854, KE max 0.194 of the free
  energy of the perturbation. With the old step it was lost within 24
  steps. 4/4 with its new step: l2 0.03322897667722985, l2 two-fluid
  0.03969961711383197, late error -0.0616.
- **The limit of the late error near -0.09 is carried by the share that
  is linear in the amplitude** (section 5). At 4/4 the late error with
  the unperturbed (eps = 0) run of the same mesh subtracted is -0.081 /
  -0.095 / -0.103 / -0.110 / -0.110 at eps = 0.1 / 0.05 / 0.025 / 0.0125
  / 0.00625. The nonlinear share is about +0.016 at the case's eps and
  has the opposite sign. About a quarter of the linear share is the
  compressibility of the case (sound speed 1 m/s). What the rest is
  made of is open.
- **New: the mesh trend of the default is the motion of the unperturbed
  droplet.** The eps = 0 droplet of the default preset is not at rest in
  2D either. Its apex sits +0.306 / +0.116 / +0.034 / +0.020 above R0
  in the last quarter at 2/2 / 3/3 / 4/4 / 5/5. With that run subtracted
  the late error of the default is -0.089 / -0.087 / -0.095 / -0.105 on
  the same meshes: a range of 0.018, against 0.30 in the raw error
  (+0.216 / +0.029 / -0.062 / -0.085). The sign change between 3/3 and
  4/4 is the shrinking offset of the unperturbed droplet crossing an
  over-decay of about 0.09 to 0.11 that hardly depends on the mesh.
- **Signed pin** (section 6): `late_mean_error_normalized` is a key of
  the score and is pinned beside the l2 in the slow 3/3 tests of both
  presets. The 2D flip rule now reads "judged on 3/3 AND 4/4".

No preset, no axis value and no existing pinned number changed.

## 1. What changed and where

The table describes the final tree. The rows marked "fix round" were
changed after the review (section 11).

| file | change |
|---|---|
| `ddgclib/operators/multiphase_stress.py` | NEW `explicit_viscous_dt(HC, mps, dim, c_visc=0.5)`: `c_visc` times the minimum of `d_ij^2 / nu_k` over the edges and the phases whose sub-face the two-point viscous flux books on the edge (`edge_phase_area_fractions`). No existing function changed. Fix round: the docstring carries the measured limits (0.764 to 0.860 on the diagonal meshes, 11.25 on 5/4). |
| `cases_dynamic/oscillating_droplet/src/_params.py` | NEW `c_visc = 0.5` with the reasons (fix round: the constants of section 2, `float('inf')` = the step before this lane). |
| `cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py` | the runner's own step is `min(acoustic, capillary, c_visc * explicit_viscous_dt(..., c_visc=1))`; `main(epsilon_setup=)` as in the 3D runner (the mesh built at another amplitude, suffixed artifacts, scores normalized by the case's eps); the new score key is printed. Fix round: an explicit `main(dt=)` is checked against the acoustic and capillary step only, as before the lane (a step above the viscous one prints a warning and the score gets `viscous_number` next to `dt_override`); `methods.json` `extra['dt_cfl']` has its old meaning again (acoustic and capillary), and `extra` gains `dt_viscous`, `c_visc`, `viscous_number` (max `nu dt / dx^2` of the step taken), `epsilon`, `epsilon_setup`. |
| `cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py` | the same minimum; `extra` gains `dt_viscous`, `c_visc` and (fix round) `viscous_number`. |
| `cases_dynamic/oscillating_droplet/src/_metrics.py` | `oscillation_score` writes the NEW key `late_mean_error_normalized`, `add_two_fluid_reference` the NEW key `late_mean_error_normalized_two_fluid` (one helper `_late_mean`). Fix round: `oscillation_score_3d` writes `late_mean_error_normalized` as well (on R_max, the construction of its l2), so the 3D score carries the signed late error against both references, as the 2D score does. No existing key changed. |
| `cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py` | `run --dim 2` takes `--eps E` (the case amplitude, the runner's module-level `epsilon`; scores normalized by E R0), `--eps-setup 0` (2D as well) and `--k-factor F` (both bulk moduli times F); `laneD.json` gains `eps`, `k_factor`, `excursion`, `r_apex_late_over_scale`. Fix round: `run --c-visc C` (2D and 3D) sets the runner module's `c_visc` for the run, `inf` = the step before this lane (directory suffix `_cv<C>`, `laneD.json` key `c_visc`). |
| `cases_dynamic/oscillating_droplet/diagnose_lane_s_timestep.py` | NEW. `numbers` (the three step terms and the viscous number per mesh), `operator` (the viscous operator as a matrix, checked against the shipped force, its largest eigenvalue and its Gershgorin bound), `eps` (the amplitude tables of section 5 from the arm directories). |
| `cases_dynamic/oscillating_droplet/diagnose_lane_c_convergence.py` | one comment: the `stability` probe keeps the step without the viscous term, so that `--dt-factor` can cross the limit. |
| `ddgclib/tests/test_case_oscillating_droplet.py` | NEW fast class `TestViscousTimeStep2D` (3 tests: the library function on the pinned meshes and at 4/4); the mirror `_score` takes the same minimum and reads `late_mean_error` from the score key; `TestOscillationBaseline2D` pins the signed late error of both presets (new assertions only). Fix round: NEW fast class `TestViscousTimeStepInRunners` (4 tests, section 11). |
| `ddgclib/methods/_axes.py`, `METHODS.md` | evidence on `integrator` (`symplectic_euler`) and `projection_every` (`N>1`); a note on the `integrator` axis that the step is an input, not an axis. |

The dynCA runners cannot move: the library change is one new function
that only the droplet runners, the droplet tests and the diagnose
script call.

**Is the step a method axis? Decided: no.** By the registry's standard an
axis selects a code path of the integrator, the force or the retopology
and is a field of `SolverMethods`. The step is the `dt=` input of
`methods.integrate` and is recorded in `methods.json` under `extra`
(`dt`, `dt_cfl`, now `dt_viscous` and `c_visc`). The bound is a library
function, so no case file hand-rolls it. If the owner wants the step
formula in the registry, the natural form is a `SolverMethods.stable_dt`
builder that the about 20 files with the hand-written acoustic and
capillary formula would call. That is a larger refactor than this lane.
`c_visc` is a case parameter in `src/_params.py`, like the bulk moduli;
it is recorded in `methods.json` `extra`.

## 2. The explicit viscous limit, derived on the mesh

The two-point viscous flux of `multiphase_stress_force` on the phase-k
sub-face of edge (i, j) is

    F_ij^(k) = (mu_k / |d_ij|) (u_j - u_i) (d_hat_ij . A_ij^(k)),   d_ij = x_j - x_i.

`u` is the velocity vector of a vertex, `A_ij^(k)` the dual face vector
of the phase-k part of the face, `mu_k` a scalar. Summed over the
neighbors this is a weighted graph Laplacian, the same for every
velocity component:

    a_i = (1 / m_i) sum_j w_ij (u_j - u_i),   w_ij = sum_k mu_k (d_hat_ij . A_ij^(k)) / |d_ij|.

Symplectic Euler updates `u` with the acceleration of the old state, so
the viscous term is explicit. For the matrix `L = M^-1 W` the update
`u <- (1 + dt L) u` is stable when

    dt lambda_max(-L) <= 2.

`diagnose_lane_s_timestep.py operator` builds `L` on the set-up mesh of
the default preset, checks it against the shipped force (`a(u) - a(0)`
for random `u` against `L u`: relative difference 2.4e-16 to 3.4e-16),
and takes the eigenvalues. All are real, none is positive, and no weight
`w_ij` is negative on these meshes.

| mesh | lambda_max [1/s] | limit of dt [s] | `nu dt / dx^2` on the deciding edge at the limit | Gershgorin limit `2 / G` [s] (in `nu dt / dx^2`) | step before the lane, as `dt lambda_max / 2` | runner's step now, as `dt lambda_max / 2` |
|---|---|---|---|---|---|---|
| 2/2 | 516.8788414715008 | 3.8694e-03 | 0.823 | 2.6330e-03 (0.560) | 0.111 | 0.111 |
| 2/3 (fast mirror) | 3762.766634719818 | 5.3152e-04 | 0.832 | 3.2445e-04 (0.508) | 0.297 | 0.297 |
| 3/3 | 3762.7666265910552 | 5.3152e-04 | 0.860 | 3.2445e-04 (0.525) | 0.117 | 0.117 |
| 4/4 | 23905.82646858864 | 8.3662e-05 | 0.808 | 5.0913e-05 (0.492) | 0.760 | 0.619 |
| 5/5 (fix round) | 128694.85601503118 | 1.5541e-05 | 0.764 | 9.6711e-06 (0.475) | 1.814 | 0.654 |
| 5/4 (fix round) | 23905.94452646582 | 8.3661e-05 | 11.249 | 5.0913e-05 (6.846) | 0.081 | 0.044 |

`G` is the Gershgorin bound of `-L`, `max_i 2 sum_j w_ij / m_i`, so
`2 / G = min_i m_i / sum_j w_ij`: a sufficient condition that needs no
eigenvalue solve. The 5/5 and 5/4 rows were added in the fix round
(`operator --refine 5` and `operator --refine 4 --refine-outer 5`;
matrix against the shipped force 2.2e-16 and 2.3e-16, no growing
eigenvalue, no negative weight). Lane C's fixed step at 5/5
(1.4094e-05 s) is 0.907 of the limit there, which is why it ran.

The measured bracket agrees. Lane C's probe
(`diagnose_lane_c_convergence.py stability`, the first steps of the
default with the old step times a factor, stopped when the KE exceeds
the free energy of the perturbation), 4/4:

| dt factor | `nu dt / dx^2` | `dt lambda_max / 2` | result | source |
|---|---|---|---|---|
| 1.25 | 0.768 | 0.950 | stable over 480 steps | lane C |
| 1.30 | 0.798 | 0.988 | stable over 960 steps (KE 0.171 E0 at step 959, smooth) | this lane |
| 1.35 | 0.829 | 1.026 | UNSTABLE: KE 3.76 E0 at step 192 | this lane |
| 1.5 | 0.921 | 1.140 | UNSTABLE by step 48 | lane C |
| 2 | 1.228 | 1.520 | UNSTABLE by step 24 | lane C |

So lane C's bracket 0.77 to 0.92 is now 0.798 to 0.829, and the
eigenvalue limit 0.808 lies inside it. What is derived and what is not:
the limit `dt lambda_max = 2` is exact for the viscous term alone on the
INITIAL mesh. The run also carries the pressure and surface-tension
terms and the mesh moves, so the limit of a full run can sit lower. The
edge number `dx^2 / nu` is a stand-in for `1 / lambda_max`. Its value at
the limit is 0.76 to 0.86 on the diagonal meshes above, not a constant,
so `c_visc` stays a calibrated constant. `c_visc = 0.5` is 0.62 of the
eigenvalue limit at 4/4 and 0.65 at 5/5 (margins of 1.6 and 1.5). The
Gershgorin bound gives 0.56 / 0.52 / 0.49 / 0.48 on 2/2, 3/3, 4/4, 5/5
in the same units, so on the diagonal meshes 0.5 is close to what a
guaranteed bound would give. **On the stitched 5/4 mesh the edge
number is far too strict.** Its shortest edge (2.7271e-05 m, against
2.5439e-04 m at 4/4) is isolated and does not set the spectrum: the
largest eigenvalue is that of 4/4 to 5e-6. The edge form puts the
step at 3.7185e-06 s, 22.5 times below the limit 8.3661e-05 s and 1.83
times below the old step, at which lane C ran this mesh stably for
16763 steps. The Gershgorin form (5.0913e-05 s) would leave the
acoustic step of that mesh in charge. That form is an owner decision
(end of section 11); the brief prescribed the edge form.

## 3. The step on every mesh, and bit identity of the pins

`diagnose_lane_s_timestep.py numbers` (the three terms on the set-up
mesh; the acoustic term decided on every mesh before the lane). The
fix round measured every pair of outer refinement 2 to 5 and droplet
refinement 2 to 5 (`numbers --dim 2 --refine 2 3 4 5 --refine-outer O`
for O = 2 to 5); the rows not shown repeat a value of the same droplet
refinement:

| mesh | vertices | shortest edge [m] | step before [s] | viscous step, c_visc 0.5 [s] | step after [s] | max `nu dt / dx^2` before | after | bound active |
|---|---|---|---|---|---|---|---|---|
| 2D 2/2 | 97 | 1.7143e-03 | 0.00042856409530942017 | 0.0023509399524912866 | unchanged | 0.0911 | 0.0911 | no |
| 2D 3/2, 4/2, 5/2 | 197, 581, 2101 | 1.5433e-03, 7.8507e-04, 7.8507e-04 | 0.00038582984999999993, 0.00019626682092783781, same | 0.0023509399524912866, same, 0.0014546684692545578 | unchanged | 0.0821, 0.0417, 0.0675 | same | no |
| 2D 2/3 (fast mirror) | 217 | 6.3194e-04 | 0.00015798550936329972 | 0.00031948059096040016 | unchanged | 0.2473 | 0.2473 | no |
| 2D 3/3 (the pins), 4/3, 5/3 | 317, 701, 2221 | 2.4867e-04 | 6.216657500000009e-05 | 0.00030917464377845085 | unchanged | 0.1005 | 0.1005 | no |
| 2D 4/4, 2/4, 3/4 | 1133, 649, 749 | 2.5439e-04 | 6.359767887466489e-05 | 5.177170890553596e-05 | 5.177170890553596e-05 | 0.6142 | 0.5000 | YES |
| 2D 5/4 (stitched, one short edge) | 2653 | 2.7271e-05 | 6.817761159097513e-06 | 3.7185493777998934e-06 | 3.7185493777998934e-06 | 0.9167 | 0.5000 | YES |
| 2D 5/5, 2/5, 3/5, 4/5 | 4285, 2281, 2381, 2765 | 1.1275e-04 | 2.818782188250805e-05 | 1.0170282271743998e-05 | 1.0170282271743998e-05 | 1.3858 | 0.5000 | YES |
| 3D 2/2 (the pins) | 475 | 9.0089e-04 | 0.0002252229797287169 | 0.0006492849996528898 | unchanged | 0.1734 | 0.1734 | no |
| 3D 3/3 | 2867 | 4.0811e-04 | 0.0001020265792146316 | 0.00013324061268786555 | unchanged | 0.3829 | 0.3829 | no |

So in 2D the bound is active on every mesh with droplet refinement 4 or
finer and on none with droplet refinement 2 or 3, for outer refinement
2 to 5. Lane C's box-2 meshes were run at a fixed step only and are not
in the table.

The number is the maximum over the edges AND the phases the flux sees
on each edge. It differs from lane C's "nu_d on the shortest
droplet-droplet edge" at 2/2 and 3/3 (0.081 / 0.097 there): at 2/2 the
shortest edge lies on the interface and carries a droplet sub-face, at
3/3 the shortest edge is an outer one and decides although nu_o is the
smaller viscosity. At 4/4 and 5/5 the two numbers are the same.

**The 3D runner has the same gap in its formula but not in its numbers
yet**: 0.17 at 2/2 and 0.38 at 3/3. It got the same term so that a 4/4
run cannot repeat the 2D experience. No 3D run changes its step.

Bit identity of the droplet pins with the bounded step (the arm driver
through the shipped runners, fresh processes):

| pin | pinned | this lane |
|---|---|---|
| 2D default, 3/3: l2 / l2 two-fluid / tail / tail deviation | 0.03884136316899254 / 0.023062128950394195 / 1.3936743069474324 / -0.16957795866577374 | equal to the bit in all four (`p2 --refine 3`) |
| 2D previous default, 3/3: l2 / tail (the workstation's values) | 0.17439096487275688 / 0.9998871416222583 | equal to the bit (`base --refine 3`) |
| 2D default, 2/2 (lane C's value; the mesh of the previous default's fast mirror) | 0.15304577901840444 / 0.1415077244872812 | equal to the bit (`p2 --refine 2`) |
| 2D previous default, 2/2 | 0.05461805995022517 (lane C: 0.054618059950225173) | equal |
| 3D default (legendre), 2/2: l2 / tail / R_max peak / l2 two-fluid | 0.10102577175913009 / 0.1500827821684199 / 0.010552403800366223 / 0.09160674675632004 | equal to the bit (`--dim 3 --arm base`) |
| 3D old shape (cos), 2/2 (the workstation's values) | 0.24811443122046267 / 0.08417379610321848 / 0.010790237633926624 | equal to the bit (`--perturbation cos`) |
| fast mirrors, the 2x endurance run, the floors | bounds and rtol 1e-7 | the fast and the slow battery pass (section 10), in the first version and in the fix round |

## 4. 4/4 and 5/5 with the runner's own (bounded) step

The default preset `oscillating_droplet_2D` (`p2`), the shipped runner,
no `--dt`:

| mesh | dt [s] | steps | l2 | l2 two-fluid | late error | two-fluid | quarter means | tail deviation | KE max / E0 | late KE growth (reference) | mass drift | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4/4, before the lane (lane C) | 6.3598e-05 | 1798 | 0.03325906484992221 | 0.03974240475154089 | -0.0616 | -0.0638 | +0.0019 +0.0030 -0.0186 -0.0616 | -0.09943009844237027 | 0.19710 | 1.1016 (1.1368) | 1.2e-14 | 600 |
| **4/4, bounded step** | 5.177170890553596e-05 | 2208 | **0.03322897667722985** | **0.03969961711383197** | -0.06160 | -0.06381 | +0.0019 +0.0031 -0.0186 -0.0616 | -0.09974530930539771 | 0.19709 | 1.1020 (1.1373) | 3.2e-14 | 659 |
| 5/5, before the lane (lane C) | 2.8188e-05 | 4055 | 3.6051821714052212 | 3.6194159052227146 | -4.362 | -4.365 | lost within 24 steps | | 5167.1 | | | |
| 5/5, half the old step (lane C) | 1.4094e-05 | 8109 | 0.04803986769445109 | 0.05707160073190242 | -0.0850 | -0.0874 | -0.0061 -0.0128 -0.0382 -0.0850 | -0.12172680589305163 | 0.19433 | 1.0900 | 5.3e-13 | 10482 |
| **5/5, bounded step** | 1.0170282271743998e-05 | 11238 | **0.048064407730066185** | **0.05708111014660309** | -0.08535 | -0.08759 | -0.0061 -0.0127 -0.0384 -0.0854 | -0.12174547181396145 | 0.19433 | 1.0881 (1.1376) | 2.0e-13 | 14344 |

The previous default (`base`) at 5/5 with the bounded step, same
columns: l2 0.28547495214777846, l2 two-fluid 0.2969368066528828, late
error -0.43357 (two-fluid -0.43581), quarter means -0.0413 -0.1773
-0.3192 -0.4336, tail deviation -0.4038494167948852, KE max 0.14305 E0,
mass drift 1.2e-12, 14215 s. With the old step it reached 2.07e9 E0
(lane C).

- **Sufficient: yes, on both meshes, for both presets that were run.**
  The interface keeps its 64 / 128 flagged vertices, the KE maximum
  stays at 0.19 to 0.20 E0 (0.14 for the previous default), the mass
  drift at or below 1.2e-12. The three 5/5 runs of this lane (default,
  previous default, the eps = 0 droplet of the default) all ran the
  full 11238 steps.
- **The step is not a factor of the score, again.** 4/4: l2 moves by
  -3.0e-05 (0.09 %) for a step 0.81 times the old one. 5/5: l2
  0.048064 at 1.0170e-05 s against 0.048040 at lane C's 1.4094e-05 s,
  two-fluid 0.057081 against 0.057072, late error -0.0854 against
  -0.0850.
- Cost: the 5/5 run takes 11238 steps instead of 4055. It is 4.0 h here
  with 8 processes at once (lane C's half-step run: 2.9 h for 8109
  steps).

## 5. The late error against the amplitude

The error is normalized by eps R0. Write the late error as

    e(eps) = a / eps + b + c eps.

`a / eps` is a motion that does not depend on the amplitude (the
unperturbed droplet). `b` is the share that is linear in the amplitude:
the discretization of the linear mode, or anything the linear references
leave out at every amplitude. `c eps` is the share that is nonlinear in
the amplitude (the references are linear in eps). The term `a` is
measured directly by the run with eps = 0 on the same mesh
(`--eps-setup 0`), and "subtracted" below means

    e_sub(t) = [ r_apex(t; eps) - (r_apex(t; 0) - R0) - r_ref(t; eps) ] / (eps R0),

with the eps = 0 run interpolated to the frame times. Runs:
`diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine N --eps E`, the
runner's own step (the bounded one at 4/4), tables by
`diagnose_lane_s_timestep.py eps`.

**Default preset, late error (two-fluid reference in brackets):**

| mesh | eps | l2 | l2 two-fluid | late error | eps = 0 run subtracted | subtracted l2 |
|---|---|---|---|---|---|---|
| 2/2 | 0.05 | 0.15304577901840444 | 0.1415077244872812 | +0.21629 (+0.21424) | -0.08920 (-0.09125) | 0.05414 |
| 2/2 | 0.025 | 0.3547885214649995 | 0.3433040143287361 | +0.51401 (+0.51196) | -0.09697 (-0.09902) | 0.05842 |
| 2/2 | 0.0125 | 0.7660719197501479 | 0.7546764035157705 | +1.12522 (+1.12317) | -0.09674 (-0.09879) | 0.05883 |
| 3/3 | 0.1 | 0.017296539186977645 | 0.005269879198826423 | -0.00761 (-0.00961) | -0.06556 (-0.06756) | 0.03609 |
| 3/3 | 0.05 (the pin) | 0.03884136316899254 | 0.023062128950394195 | +0.02887 (+0.02687) | -0.08703 (-0.08903) | 0.04888 |
| 3/3 | 0.025 | 0.10843888963770872 | 0.09469904893347718 | +0.12821 (+0.12621) | -0.10361 (-0.10561) | 0.05794 |
| 3/3 | 0.0125 | 0.2716476709734912 | 0.25920772140652504 | +0.37219 (+0.37019) | -0.09144 (-0.09344) | 0.05148 |
| 4/4 | 0.1 | 0.03426095749286713 | 0.04087609226780022 | -0.06364 (-0.06584) | -0.08058 (-0.08278) | 0.04456 |
| 4/4 | 0.05 | 0.03322897667722985 | 0.03969961711383197 | -0.06160 (-0.06381) | -0.09549 (-0.09769) | 0.05445 |
| 4/4 | 0.025 | 0.02167983145197284 | 0.02153987632649849 | -0.03485 (-0.03705) | -0.10263 (-0.10483) | 0.05932 |
| 4/4 | 0.0125 | 0.04256085318768299 | 0.026050414569025147 | +0.02514 (+0.02294) | -0.11041 (-0.11261) | 0.06419 |
| 4/4 | 0.00625 | 0.13602276593250281 | 0.12210398238749112 | +0.16144 (+0.15924) | -0.10966 (-0.11186) | 0.06377 |
| 5/5 | 0.05 | 0.048064407730066185 | 0.05708111014660309 | -0.08535 (-0.08759) | -0.10502 (-0.10726) | 0.06043 |

Fits (least squares over the amplitudes of each mesh):

| mesh | amplitudes | `a / 0.05` | `b` | `c * 0.05` | eps = 0 run, late apex offset (direct `a / 0.05`) | fit of the subtracted error: `b`, `c * 0.05` |
|---|---|---|---|---|---|---|
| 2/2 | 3 | +0.3082 | -0.1130 | +0.0210 | +0.3055 | -0.1006, +0.0108 |
| 3/3 | 4 | +0.1188 | -0.1159 | +0.0245 | +0.1159 | -0.1042, +0.0184 |
| 4/4 | 5 | +0.0333 | -0.1094 | +0.0146 | +0.0339 | -0.1122, +0.0160 |

What the tables say:

1. **The raw late error is not a function of eps alone.** It grows like
   1 / eps toward small amplitudes (4/4: -0.062, -0.035, +0.025, +0.161
   at eps 0.05 to 0.00625). That is the term `a`: a motion of fixed size
   in meters. The fitted `a` equals the late apex offset of the eps = 0
   run to 0.003 on every mesh, so the three-term model holds.
2. **The linear share carries the limit.** `b` is -0.10 to -0.12 at
   2/2, 3/3 and 4/4, from the three-term fit and from the subtracted runs
   alike. The subtracted late error at 4/4 saturates at -0.110 for eps
   <= 0.0125.
3. **The nonlinear share is small and has the other sign.** `c eps` is
   +0.011 to +0.025 at the case's eps = 0.05. Doubling eps to 0.1 moves
   the subtracted error by +0.015 (4/4) and +0.021 (3/3). The
   references being linear in eps does not explain the over-decay. It
   hides about 0.015 of it at the case's amplitude.
4. **The linear share hardly depends on the mesh.** At eps = 0.05 the
   subtracted late error is -0.089 / -0.087 / -0.095 / -0.105 on 2/2 /
   3/3 / 4/4 / 5/5 (subtracted l2 0.054 / 0.049 / 0.054 / 0.060). The
   raw values on the same meshes are +0.216 / +0.029 / -0.062 / -0.085.
   So the mesh trend that lane C measured (+0.217, +0.029, -0.061,
   -0.085 at its fixed step, "levelling off near -0.09") is the offset
   of the unperturbed droplet, which shrinks with refinement (+0.306,
   +0.116, +0.034, +0.020), on top of an over-decay of about 0.09 that
   is already there at 2/2. The 3/3 pin sits next to the zero crossing
   because +0.116 and -0.087 nearly cancel there. The subtracted error
   is not constant: it drifts by about -0.01 per level from 3/3 on.
   With the offset still at +0.020 at 5/5, the raw late error is
   heading for about -0.11, a little below lane C's Aitken value of
   -0.094 (an extrapolation from two differences, unverified).
5. **The previous default** (`base`, the projection every step) with its
   own eps = 0 run subtracted: late error -0.390 / -0.411 / -0.432 at
   2/2 / 3/3 / 4/4 (raw -0.030 / -0.284 / -0.406; l2 at 4/4 with the
   bounded step 0.26586481794781064, two-fluid 0.2771851657789223). Its
   over-decay depends on the mesh much less than the raw numbers say,
   and lane C's limit of about -0.44 is where it is heading.

**Is the linear share the compressibility?** One cheap control at 3/3:
both bulk moduli times 4 and times 16 (sound speed 2 and 4 m/s instead
of 1 m/s; the acoustic step follows), each with its own eps = 0 run.

| bulk moduli | dt [s] | l2 | l2 two-fluid | late error | eps = 0 late apex offset | subtracted late error | subtracted l2 |
|---|---|---|---|---|---|---|---|
| x 1 (the pin) | 6.2167e-05 | 0.03884136316899254 | 0.023062128950394195 | +0.02887 | +0.1159 | -0.08703 | 0.04888 |
| x 4 | 3.1083e-05 | 0.045672442402381275 | 0.030299485169598496 | +0.03870 | +0.1187 | -0.07996 | 0.04347 |
| x 16 | 1.5542e-05 | 0.05067029534250613 | 0.036521157682775696 | +0.05288 | +0.1229 | -0.07006 | 0.03839 |
| x 64 | 7.7708e-06 | 0.05356663426628301 | 0.03938027594219229 | +0.05587 | +0.1251 | -0.06923 | 0.03746 |
| x 256 | 3.8854e-06 | 0.05802349790175903 | 0.04421753982332224 | +0.06324 | +0.1250 | -0.06176 | 0.03322 |
| x 1024 | 1.9427e-06 | 0.05802849410720215 | 0.04405905036479576 | +0.06250 | +0.1265 | -0.06396 | 0.03477 |

The subtracted late error goes -0.087, -0.080, -0.070, -0.069, -0.062,
-0.064 and levels off near -0.063 (the last two differ by 0.002, which
is the scatter of this readout). So the compressibility of the case
(sound speed 1 m/s) carries about 0.024 of the 0.087, a quarter. About
0.063 stays in the stiff limit and is not compressibility. The raw l2
gets WORSE with a stiffer fluid (0.0388 -> 0.0580) because the
cancellation with the unperturbed motion weakens. The step is 2 to 32
times smaller in these runs. Lane C showed that the step alone moves
the late error by 0.0006 at 3/3 over a factor 4.4.

What is NOT separated: what the rest of the mesh-independent linear
over-decay is made of (about 0.063 of 0.087 at 3/3 in the stiff limit).
Excluded as carriers so far: the amplitude (this section), the mesh
spacing between 2/2 and 4/4 (this section), the compressibility beyond
a quarter (this section),
the time step, the projection cadence between 2 and 10, the remap and
the wall distance (lane C). Candidates that remain:

- The two-point viscous flux. It is not linearly precise on an
  irregular mesh, and the `simplex_gradient` flux is registered for the
  single-phase force only.
- The projection itself at any cadence above 1. Cadence 10 against 2
  moves the late error by +0.005 at 4/4, so a residual would have to be
  cadence independent.
- The references. The two-fluid reference is unbounded and is a single
  normal mode, not the initial-value solution.

## 5b. The unperturbed 2D droplet (for the 3D follow-up lane)

`diagnose_lane_d_arms.py run --dim 2 --arm ARM --refine N --eps-setup 0`:
the mesh built with eps = 0, everything else the preset, the runner's
step. Units: the case's eps R0 = 5e-4 m. "Apex" is the interface vertex
nearest theta = 0, the vertex the score follows.

| preset | mesh | R_max - R0, largest | R_min - R0, smallest | apex r - R0, quarter means | KE max [J] (E0 = 5.8905e-6 J) |
|---|---|---|---|---|---|
| default (`p2`) | 2/2 | +0.3265 | -0.3178 | +0.0351 +0.1273 +0.2388 +0.3055 | 5.5991e-07 |
| default (`p2`) | 3/3 | +0.1255 | -0.1478 | +0.0158 +0.0566 +0.0913 +0.1159 | 8.9205e-08 |
| default (`p2`) | 4/4 | +0.0360 | -0.0472 | +0.0075 +0.0191 +0.0278 +0.0339 | 1.5517e-08 |
| default (`p2`) | 5/5 | +0.0214 | -0.0372 | +0.0014 +0.0071 +0.0144 +0.0197 | 1.1667e-08 |
| previous default (`base`) | 2/2 | +0.3663 | -0.4828 | +0.0479 +0.2035 +0.3165 +0.3598 | 6.6262e-07 |
| previous default (`base`) | 3/3 | +0.1286 | -0.1657 | +0.0275 +0.0896 +0.1186 +0.1273 | 7.0103e-08 |
| previous default (`base`) | 4/4 | +0.0258 | -0.0426 | +0.0087 +0.0194 +0.0237 +0.0254 | 3.1639e-08 |
| default, bulk moduli x 4 | 3/3 | +0.1299 | -0.1462 | +0.0134 +0.0520 +0.0887 +0.1187 | 9.3067e-08 |
| default, bulk moduli x 16 | 3/3 | +0.1340 | -0.1455 | +0.0117 +0.0498 +0.0908 +0.1229 | 9.3769e-08 |
| default, bulk moduli x 64 | 3/3 | +0.1364 | -0.1453 | +0.0105 +0.0494 +0.0914 +0.1251 | 9.4400e-08 |
| default, bulk moduli x 256 | 3/3 | +0.1356 | -0.1455 | +0.0103 +0.0500 +0.0932 +0.1250 | 9.2282e-08 |
| default, bulk moduli x 1024 | 3/3 | +0.1371 | -0.1450 | +0.0101 +0.0509 +0.0957 +0.1265 | 9.2539e-08 |

- The unperturbed 2D droplet moves by +0.33 / +0.13 / +0.036 / +0.021
  eps R0 in R_max at 2/2 / 3/3 / 4/4 / 5/5. In 3D lane R found +0.42 at
  2/2 and +0.96 at 3/3, growing with refinement. **In 2D it shrinks with
  refinement**, by factors 2.6, 3.5 and 1.7 per level. That is no clean
  order: the last step is the smallest, so the motion may level off
  above zero. R_min shrinks more slowly (-0.318 / -0.148 / -0.047 /
  -0.037).
- The apex moves outward monotonically over the horizon and has not
  settled at t_end. R_max and R_min have opposite signs and similar
  size, so the motion is a shape change and not a change of area. The
  droplet-in-box mesh has the four-fold symmetry of the box.
- It depends little on the projection cadence (previous default: +0.127
  against +0.116 late at 3/3, +0.025 against +0.034 at 4/4) and little
  on the bulk modulus (+0.119 to +0.127 from x 4 to x 1024): it is not
  an acoustic transient.
- Consequence for scoring: at 3/3 the unperturbed motion (+0.116 late)
  is larger than the pinned late error (+0.029) and than the pinned l2
  (0.039). A 2D arm should be read with its own eps = 0 run subtracted,
  as lane R does in 3D.

## 6. The signed pin and the flip rule

`oscillation_score` now writes `late_mean_error_normalized`: the mean of
`r_apex - r_ref` over the last quarter of the frames
(`np.array_split(..., 4)[-1]`) divided by eps R0, against the
Rayleigh-Lamb reference. `add_two_fluid_reference` writes
`late_mean_error_normalized_two_fluid`. New assertions in
`TestOscillationBaseline2D` (slow, rtol 1e-7 like the l2):

| test | preset | `late_mean_error_normalized` | `..._two_fluid` |
|---|---|---|---|
| `test_default_projection_every_2` | `oscillating_droplet_2D` | +0.028874454098002 | +0.026874196540750437 |
| `test_previous_default_every_step` | `oscillating_droplet_2D_projection1` | -0.28406242147974914 | -0.28606267903700067 |

No existing assertion changed. The baselines under `baselines/` were not
re-written (the new keys are asserted against the constants above, as
lane C did for `summary_two_fluid_gate`). Lane C quoted +0.0295 and
-0.2826 for these runs: those are the values at its fixed step
1.4094e-05 s. The pins are at the runner's step.

`debugging_plan.md`, protocol rule 5, the 2D flip rule: one sentence
added. A 2D candidate is judged on 3/3 AND 4/4 and its signed late
error is reported on both.

## 7. Decisions taken in this lane (old -> new, for the owner to reverse)

| decision | old | new | reason | how to reverse |
|---|---|---|---|---|
| viscous term in the droplet runners' step | none | `c_visc * min dx^2 / nu`, both runners | 5/5 was lost within 24 steps on every arm (lane C) | `c_visc = float('inf')` in `src/_params.py` |
| `c_visc` | (0.75 was the alternative that leaves 4/4 unchanged) | 0.5 | a margin of 1.5 below the measured bracket; 1.6 below the eigenvalue limit 0.808 | edit `c_visc`; no pin moves for any value above 0.2473 (the fast mirror) |
| the 4/4 step of the 2D runner | 6.359767887466489e-05 s | 5.177170890553596e-05 s | follows from 0.5 | as above. l2 0.03325906484992221 -> 0.03322897667722985, two-fluid 0.03974240475154089 -> 0.03969961711383197 |
| an explicit `main(dt=)` of the 2D runner (fix round) | held to the acoustic and capillary step (before the lane); held to the bounded step (first version of this lane) | held to the acoustic and capillary step again; a step above the viscous one prints a warning and the score records `viscous_number` | the first version refused lane C's documented fixed-step commands at 5/5 (rule 5: earlier results stay reproducible) | compare `dt` with `dt_runner` instead of `dt_cfl` in the check of `main` |
| the 4/4 runner-step runs before the lane (fix round) | the runner's step | reproduced with `diagnose_lane_d_arms.py run ... --c-visc inf` | the old step stays reachable without a flag in the library | |
| the step is not a method axis | | a library function plus `extra` keys | section 1 | |
| the signed late error is a score key and a slow pin | computed by diagnose scripts and the fast mirror only | `late_mean_error_normalized` (+ `_two_fluid`) | the 3/3 l2 sits next to a zero crossing | new assertions only |
| 2D flip rule | judged at the pinned 3/3 | judged on 3/3 AND 4/4 | the same | one sentence in protocol rule 5 |

## 8. Measured DO-NOTs and known limits

DO-NOTs (measured):

- Do not read the mesh trend of the 2D default as convergence of the
  mode. It is the offset of the unperturbed droplet shrinking. Subtract
  the eps = 0 run of the same mesh first.
- Do not look for the over-decay of about 0.10 in the amplitude: at 4/4
  it is -0.110 for eps -> 0 and the nonlinear share is +0.016 at the
  case's eps.
- Do not lower the amplitude to make the case "more linear" without the
  eps = 0 subtraction: the raw l2 at 3/3 goes 0.039 -> 0.108 -> 0.272
  for eps 0.05 -> 0.025 -> 0.0125, because the unperturbed motion has a
  fixed size in meters.
- Do not raise `c_visc` above 0.76: the eigenvalue limit of the initial
  mesh is 0.764 at 5/5 and 0.808 at 4/4, and at 4/4 the run is lost at
  0.829.
- Do not read the edge number as the stability margin of a stitched
  mesh: at 5/4 it is 0.92 for the old step, which ran stably, because
  the operator's limit there is 11.25 in that number.
- Do not expect the acoustic term to protect a fine mesh: it scales
  with dx, the viscous term with dx^2. In 3D the number is already 0.38
  at 3/3.

Known limits:

- The eigenvalue limit is that of the viscous term alone on the initial
  mesh. The full-horizon runs at 4/4 and 5/5 are the evidence that 0.5
  is enough for the moving mesh of this case. Between 0.5 and the limit
  the full-horizon runs are lane C's 4/4 run at 0.614 (0.760 of the
  limit) and its 5/5 runs at 0.693 (0.907 of the limit), all stable.
- The edge form over-restricts a mesh whose shortest edge is isolated.
  On the stitched 5/4 mesh it sets the step 22.5 times below the limit
  of the operator and 1.83 times below the old step (section 2). A run
  there costs 1.83 times the steps of lane C's run. The Gershgorin form
  would not do this (follow-ups).
- The bound is evaluated once, on the set-up mesh. A run whose shortest
  edge shrinks by more than the margin (a factor 1.27 in length) would
  need the bound re-evaluated. In the 4/4 probe the shortest edge
  shrinks by 0.8 % over 960 steps.
- The other droplet scripts that carry the hand-written two-term step
  (`static_droplet_2D.py`, `oscillating_droplet_2D_adaptive.py`,
  `oscillating_droplet_2D_mass_redist.py`, the diagnose scripts, the
  test fixtures other than the mirror) were not changed. They run at
  2/2 or 3/3, where the term is inactive.
- The amplitude study was made at 2/2, 3/3 and 4/4 (5/5: eps = 0.05
  and eps = 0 only), on the default preset, at one amplitude sweep per mesh. The previous default has the
  eps = 0 subtraction at 2/2, 3/3 and 4/4 and no amplitude sweep.
- The eps = 0 subtraction assumes that the unperturbed motion and the
  mode superpose. The check is the fit: `a` from three to five
  amplitudes equals the direct eps = 0 offset to 0.003.
- No figure: the campaign's lane logs are tables, and PNG files are
  ignored by git in this repository.

## 9. How to reproduce

Repo root, `PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python`,
`D=cases_dynamic/oscillating_droplet`, `O` a scratch directory.

    # sections 2 and 3
    $PY $D/diagnose_lane_s_timestep.py numbers --dim 2 --refine 2 3 4 5
    $PY $D/diagnose_lane_s_timestep.py numbers --dim 2 --refine 3 --refine-outer 2
    $PY $D/diagnose_lane_s_timestep.py numbers --dim 3 --refine 2 3
    $PY $D/diagnose_lane_s_timestep.py operator --refine 4 --dt-factor 1 1.25 1.3 1.35 1.5 2
    $PY $D/diagnose_lane_s_timestep.py operator --refine 3     # and --refine 2, --refine 3 --refine-outer 2
    $PY $D/diagnose_lane_c_convergence.py stability --refine 4 --dt-factor 1.3 --steps 960 --every 96
    $PY $D/diagnose_lane_c_convergence.py stability --refine 4 --dt-factor 1.35 --steps 960 --every 96
    # section 3, the pins (2.5 min each in 2D, 5 min in 3D)
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 3 --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm base --refine 3 --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm base --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm base --perturbation cos --out $O
    # section 4 (11 min; 5/5: 4 h each)
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 5 --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm base --refine 5 --out $O
    # section 5
    for r in 2 3 4; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine $r --eps-setup 0 --out $O
      for e in 0.025 0.0125; do
        $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine $r --eps $e --out $O; done; done
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 3 --eps 0.1 --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --eps 0.1 --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --eps 0.00625 --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 5 --eps-setup 0 --out $O
    for r in 2 3 4; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm base --refine $r --out $O
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm base --refine $r --eps-setup 0 --out $O; done
    for k in 4 16 64 256 1024; do     # 5 min to 75 min each
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 3 --k-factor $k --out $O
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 3 --k-factor $k --eps-setup 0 --out $O; done
    $PY $D/diagnose_lane_s_timestep.py eps --out $O
    # section 11 (fix round)
    for o in 2 3 4 5; do
      $PY $D/diagnose_lane_s_timestep.py numbers --dim 2 --refine 2 3 4 5 --refine-outer $o; done
    $PY $D/diagnose_lane_s_timestep.py operator --refine 5        # 4285 vertices, dense eigenvalues
    $PY $D/diagnose_lane_s_timestep.py operator --refine 4 --refine-outer 5
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --c-visc inf --out $O      # 10 min
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm base --refine 4 --c-visc inf --out $O
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --dt 2.818782188250805e-05 --out $O        # 20 min
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 5 --dt 1.4093910941254026e-05 --out $O/dt2   # 3 h
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --refine-outer 5 --c-visc inf --out $O     # 3.5 h
    $PY -m pytest ddgclib/tests/test_case_oscillating_droplet.py -q -k ViscousTimeStep -p no:cacheprovider

The runs behind this log are kept in
`/home/stefan_endres/scratch/ddgclib-lanes-8/laneS/` (`runs/`: the arm
directories; `logs/`: the run logs, `numbers_*.log`, `operator_*.log`,
`stability_*.log`, `eps_table.md`; `fix1/`: the runs, logs and the
comparison script `cmp_fix1.py` of the fix round).

## 10. Battery

Fix round, final tree:

- fast: `1387 passed, 1 skipped, 49 deselected, 2 xfailed` in 195 s (also
  222 s on the first run of the fix round). The baseline is 1380 passed;
  the seven new tests are the three of `TestViscousTimeStep2D` and the
  four of `TestViscousTimeStepInRunners`
  (`test_2d_runner_takes_the_viscous_step`,
  `test_2d_runner_default_is_the_old_step_at_2_2`,
  `test_2d_explicit_dt_held_to_the_cfl_step_only`,
  `test_3d_runner_takes_the_viscous_step`).
- slow: `48 passed, 1390 deselected, 1 xfailed` in 2929 s, run beside
  the reproduction runs of section 11 (the baseline counts with the seven
  fast tests added to the deselected ones). No failure: both 2D
  baselines with the signed pins, the 2x endurance run and both 3D
  baselines pass.
- hyperct (not modified): `363 passed, 15 skipped, 50 deselected, 6
  xfailed`.

Validity: the runner path of the fix round (`oscillating_droplet_2D.py`,
`_3D.py`, `src/_metrics.py`, `src/_params.py`, `multiphase_stress.py`,
`diagnose_lane_d_arms.py`) was edited before the reproduction runs
started, except for text that no run executes: the docstring of
`explicit_viscous_dt`, the comment on `c_visc`, the runner's docstring
and the text of its warning (the limits of section 2, edited after the
5/5 operator result). The slow and the fast battery ran after the last
edit of a tested file.

First version (before the review):

- fast: `1383 passed, 1 skipped, 49 deselected, 2 xfailed` in 196 s. The
  baseline is 1380 passed. The three new tests are
  `TestViscousTimeStep2D::test_inactive_on_the_pinned_meshes`,
  `::test_shortest_edge_and_its_phase` and `::test_active_at_4_4`.
- slow: `48 passed, 1386 deselected, 1 xfailed` in 2802 s (the baseline
  counts with the three fast tests added to the deselected ones). Run
  twice: once beside the solver runs before the registry text and the
  documentation (3105 s), once on the final tree. No failure.
  `TestOscillationBaseline2D` (both 2D baselines at rtol 1e-7 with the
  new signed pins, and the 2x endurance run) and
  `TestOscillationBaseline3D` pass with the bounded step.
- hyperct (not modified): `363 passed, 15 skipped, 50 deselected, 6
  xfailed`.

No pinned number moved. Validity of the runs: every file on the runner
path (`oscillating_droplet_2D.py`, `_3D.py`, `src/_metrics.py`,
`src/_params.py`, `multiphase_stress.py`) was last edited before the
first run started. The arm driver got the `--k-factor` option after
the first runs had started (the 4/4 and 5/5 runs among them; the option
does nothing at its default). Five of those were re-run from the final
tree
(`recheck/`: default at 2/2, 3/3, 4/4, 3/3 with eps = 0 and 3/3 at eps
0.025) and are equal in every key of `score.json`.

## 11. Fix round 1 (2026-12-07): earlier runs reproduce, the runners are tested

The independent review re-measured every number of this log and
confirmed them, and failed the lane on one blocking issue: **runs that
earlier logs document could no longer be reproduced, and the log did not
say so** (protocol rule 5). The first version held an explicit
`main(dt=)` of the 2D runner to the bounded step, so lane C's command
`diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 5 --dt
1.4093910941254026e-05` stopped with `ValueError: dt=1.4093910941254026e-05
exceeds the CFL step 1.0170282271743998e-05`. Runs made with the
runner's own step on a mesh where the bound is active silently ran at
another step. And the debugging plan said the bound decides "at 4/4 and
5/5 and nowhere else", which is wrong: it decides on every mesh with
droplet refinement 4 or finer (section 3). The non-blocking findings:
the edge form over-restricts the stitched 5/4 mesh; no test showed that
the runners apply the bound (the pins sit where it is inactive); stale
constants in a docstring and a comment; `extra['dt_cfl']` had changed
its meaning; the 3D score carried the two-fluid late mean but not the
Rayleigh-Lamb one.

### What changed

| finding | fix |
|---|---|
| an explicit step was refused | `main(dt=)` is held to the acoustic and capillary step only, as before the lane. A step above the viscous one prints a warning, and the score records `viscous_number` (max `nu dt / dx^2` of the step taken) next to `dt_override`. The runner's own step is unchanged: `min(acoustic, capillary, viscous)`. |
| runner-step runs at droplet refinement 4 or finer | `diagnose_lane_d_arms.py run ... --c-visc inf` sets the runner module's `c_visc` to infinity: the step before this lane. The runner computes the bound at `c_visc = 1` and multiplies, so infinity stays finite in `viscous_number`. `methods.json` then carries `c_visc: Infinity` (Python's JSON reads it). |
| "nowhere else" | section 3 now has every outer / droplet pair from 2 to 5; corrected in section 0, the debugging plan, the registry evidence and `METHODS.md`. |
| the edge form over-restricts 5/4 | measured on the operator (section 2: limit 11.25 in the edge number, Gershgorin 6.8); left to the owner (decision below). |
| no runner test | NEW fast class `TestViscousTimeStepInRunners`, 4 tests, 4 s together. Each runs the shipped `main` at 2/2 and stops it at `SolverMethods.integrate`, before the first step. With the runner module's `c_visc` set to 0.05 (2D) or 0.1 (3D), below the viscous number of the 2/2 mesh, the step handed to the integrator must equal `c_visc * explicit_viscous_dt(HC, mps, c_visc=1)` of the set-up mesh and lie below the acoustic and capillary step. With the default `c_visc` the 2D step at 2/2 must equal the old step. An explicit 2D `dt=` between the viscous and the CFL step must be accepted unchanged, one above the CFL step must raise. Check of the check: with the runners' `explicit_viscous_dt` patched to return infinity (the bound removed), both runner tests fail. |
| stale constants | `explicit_viscous_dt` docstring, `src/_params.py`, the runner docstring and warning, the test docstring: the limits of section 2 (0.764 to 0.860 on the diagonal meshes, 11.25 on 5/4), the margin 1.5 to 1.7. |
| `extra['dt_cfl']` | the acoustic and capillary step again (its meaning before the lane); the bounded step is `extra['dt']` of a runner-step run. |
| 3D score | `oscillation_score_3d` writes `late_mean_error_normalized` (R_max against the Rayleigh-Lamb envelope, last quarter, units of eps R0), beside the two-fluid one. Not pinned. The 3D default at 2/2: -0.08103251761204935 (two-fluid -0.08939170401656282). |

The files are those of section 1. In the fix round the code of the two
runners, of `src/_metrics.py` (the 3D key), of the arm driver and of the
tests changed; `explicit_viscous_dt` and `src/_params.py` changed in
their docstring and comment only; the rest is documentation (this log,
lane C's and lane T's logs, the debugging plan, the registry evidence,
`METHODS.md`).

### Which documented runs the bound touches, and how they reproduce

A run is touched when it used the runner's own step on a 2D mesh with
droplet refinement 4 or finer and was made before this lane.

| log | runs | step on record | runner's step now | reproduce with |
|---|---|---|---|---|
| lane T, section 4 | seven arms at 4/4 on 1x; `base` and `p2` at 4/4 on 2x | 6.3598e-05 s | 5.1772e-05 s | `--c-visc inf` |
| lane C, sections 2 and 6 | six arms at 4/4 | 6.3598e-05 s | 5.1772e-05 s | `--c-visc inf` |
| lane C, section 2 | six arms at 5/5, the unstable runs | 2.8188e-05 s | 1.0170e-05 s, stable | `--c-visc inf` |
| lane C, section 4 (d) | `p2` at outer 5 / droplet 4 | 6.8178e-06 s | 3.7185e-06 s | `--c-visc inf` |
| lane C, every `--dt` run (2.8188e-05 and 1.4094e-05 s, every mesh, box 2) | | the fixed step | the fixed step | the documented command |
| lane 5 (July), `dual_only` at 4/4 | the runner of July | 6.3598e-05 s | 5.1772e-05 s | `--c-visc inf` needed too; not re-run, the runner changed in many other ways since |
| this lane, sections 4 and 5 | the bounded step | | unchanged | the documented command |

Lane C's and lane T's logs carry the same note in their reproduction
sections. Measured, one fresh process each, final runner code, every
common numeric key of `score.json` compared (`fix1/cmp_fix1.py`):

| run | command | on record | fix round |
|---|---|---|---|
| default, 4/4, old step | `--arm p2 --refine 4 --c-visc inf` | lane C and lane T: l2 0.03325906484992221, two-fluid 0.03974240475154089 | equal to the bit in all 30 common keys (lane C), 29 (lane T), 31 (the review's HEAD-tree run); late error -0.06161367342155851 |
| previous default, 4/4, old step | `--arm base --refine 4 --c-visc inf` | lane T: 0.2660085309049265 / 0.2773386420332851 | equal to the bit (29 keys lane T, 30 lane C); late error -0.40633105954387616 |
| default, 4/4, bounded step | `--arm p2 --refine 4` | this lane: 0.03322897667722985 / 0.03969961711383197 | equal to the bit in all 33 keys |
| default, 4/4, fixed step | `--arm p2 --refine 4 --dt 2.818782188250805e-05` | lane C: 0.03313956895718166 / 0.03961801888353047 | equal to the bit (31 keys); `viscous_number` 0.27223190501534633, no warning |
| default, 5/5, fixed step | `--arm p2 --refine 5 --dt 1.4093910941254026e-05` | lane C: 0.04803986769445109 / 0.05707160073190242 | equal to the bit (31 keys, 8109 steps, 9718 s); `viscous_number` 0.6928967438991841, the warning printed; late error -0.08504809539162667 |
| default, outer 5 / droplet 4, old step | `--arm p2 --refine 4 --refine-outer 5 --c-visc inf` | lane C: 0.04189015627866708 / 0.04970266550807429 | equal to the bit (30 keys, 16763 steps, 11626 s); late error -0.07620298708538778. Its edge number is 0.9167, above every diagonal limit, and the run is stable over the full horizon (KE max 0.193 E0): the measured confirmation that the edge number is not the limit on this mesh |
| 3D default, 2/2 | `--dim 3 --arm base` | 0.10102577175913009 / tail 0.1500827821684199 / R_max peak 0.010552403800366223 / two-fluid 0.09160674675632004 | equal to the bit in all 43 common keys; the new key `late_mean_error_normalized` -0.08103251761204935 |

The 2D pins at 3/3 and the 3D pins at 2/2 pass in the slow battery of
the fix round (the bound is inactive on them; the step code path
changed only in the order of two multiplications by 1.0 and `c_visc`,
which is exact).

### The decision the fix round leaves to the owner

**The form of the bound.** The edge form `c_visc min d_ij^2 / nu_k` was
prescribed by the brief. The Gershgorin form `dt <= min_i m_i / sum_j
w_ij`, built from the same weights as the viscous flux, is a sufficient
condition for the viscous term on the given mesh (no calibrated
constant), and section 2 shows what it would do:

| mesh | edge form, `c_visc` 0.5 [s] | Gershgorin form [s] | ratio | runner's step with it |
|---|---|---|---|---|
| 2/2, 2/3, 3/3 | 2.3509e-03, 3.1948e-04, 3.0917e-04 | 2.6330e-03, 3.2445e-04, 3.2445e-04 | 1.12, 1.02, 1.05 | unchanged (inactive) |
| 4/4 | 5.1772e-05 | 5.0913e-05 | 0.983 | 1.7 % smaller |
| 5/5 | 1.0170e-05 | 9.6711e-06 | 0.951 | 4.9 % smaller |
| 5/4 | 3.7185e-06 | 5.0913e-05 | 13.7 | the acoustic step 6.8178e-06 s, as before the lane |

My recommendation: adopt the Gershgorin form in a follow-up lane. It
needs no calibration, it equals 0.61 to 0.68 of the eigenvalue limit on
every mesh measured, and it does not over-restrict a mesh with an
isolated short edge. Cost: the 4/4 and 5/5 numbers of this log move
with their steps (4/4 and 5/5 re-run, 4 h), no pin moves. Not done
here because the brief fixed the edge form and `c_visc = 0.5`.
