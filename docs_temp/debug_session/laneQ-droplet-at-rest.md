# laneQ (December): the unperturbed droplet at rest, then the 3D projection cadence re-judged

Date: 2026-12-07, the owner's workstation (AMD Ryzen 9 7950X, conda env
`ddg`: Python 3.13, the live hyperct tree). HEAD before the lane:
ddgclib `2b4396a`, hyperct master (not touched). Chosen by the session
owner under the owner's standing instruction of 2026-12-05. Not to be
confused with the October lane Q (`laneQ-exact-simplex-dual-face-areas.md`).

Notation. "N/M" is outer refinement N / droplet refinement M. Lengths
are in units of the case amplitude `eps R0` (eps = 0.05, R0 = 0.01 m, so
5e-4 m). `E0` is the free energy of the case perturbation
(3D 6.283185307179589e-08 J, 2D 5.890486225480864e-06 J). "l2" is the
case's `l2_error_normalized` against the Rayleigh-Lamb pair, "l2
two-fluid" the same against the viscous two-fluid normal mode (lane R in
3D, lane C in 2D). Forces are integrated per vertex, `F_i = m_i a_i`, in
units of `gamma R0` (3D) or `gamma` (2D, per unit depth). Every run is
one fresh process through the shipped runner unless stated, at most 8 at
once.

## 0. Verdict

- **The unperturbed droplet is at rest, in 3D at 2/2 and 3/3 and in 2D
  at 3/3 and 4/4.** Over the scored horizon `R_max` and `R_min` stay
  within 1e-07 `eps R0` of the start (bound of the brief 0.05), the
  kinetic energy below 1e-22 E0 (bound 0.01), mass drift at most 2e-16.
  Before: `R_max` +0.42 / `R_min` -0.99 / KE 1.08 E0 at 3D 2/2, `R_max`
  +0.96 at 3/3, +0.13 / -0.15 in 2D at 3/3.
- **Cause.** The discrete force of the round droplet with the analytical
  Young-Laplace jump is not zero. Its rms radial part per interface
  vertex is 0.0753 `gamma R0` at 3D 2/2 and 0.0143 at 3/3: 2.9 and 2.2
  times the restoring force of the 5 % perturbation that the case
  measures. It is a pattern of the mesh (no l = 2 part, 3 % l = 0), not
  an offset: the best scalar pressure jump removes 8 % of it. The
  compressibility, the mass assignment, the redistribution and a scalar
  preload are measured not to be the driver.
- **Fix.** A new method axis, `force_balance='reference_residual'`: the
  force of the unperturbed droplet is recorded once by the setup and
  subtracted, `a_i = (F_i - F_i^ref) / m_i`. The reference must be taken
  after the run's own first retopology: in 3D the first projected step
  changes the force of a balanced droplet by 0.030 `gamma R0`, and a
  reference taken before it leaves the droplet moving by +0.20 / -0.35.
  The old behavior is `force_balance=None`.
- **3D default flipped**, under the rule of the brief:
  `PRESETS['oscillating_droplet_3D']` now carries the force balance and
  `projection_every=2`. Against the same preset with the every-step
  projection its l2 is 0.1175 against 0.3632 at 2/2 and 0.0395 against
  0.3852 at 3/3 (two-fluid 0.1387 / 0.3936 and 0.0474 / 0.4162), the
  gate with the regrowth check passes on 1x and 2x, and the KE maximum
  is 0.13 E0.
- **Three things changed in what the 3D benchmark says.** (1) The
  cadence does not pump. Lane R's KE regrowth (3.1 to 3.4 on 2x)
  belonged to the unperturbed droplet. (2) The default converges between
  the two meshes (l2 falls by 3.0) where the previous one diverged
  (0.101 -> 0.438). (3) The headline l2 at 2/2 is HIGHER than the old
  pin, 0.1175 against 0.1010. The old number was +0.42 against -0.50.
  The new one is a one-signed over-decay of -0.21 `eps R0` in the last
  quarter that shrinks to -0.076 at 3/3.
- **2D not flipped.** The same option brings the 2D droplet to rest and
  fails the 2D l2 rule on both meshes (0.0542 against 0.0388 at 3/3,
  0.0617 against 0.0332 at 4/4), because the 2D pin is a cancellation as
  well. It confirms lane S's over-decay directly: -0.092 at 3/3, -0.106
  at 4/4.
- The previous 3D default is the preset
  `oscillating_droplet_3D_unbalanced` (policy `dual_only_unbalanced`).
  Its `legendre` pin is reproduced to the bit in every key through the
  policy string, its `cos` pin as before (5.7e-10 from the baseline of
  the dev PC). Both are held by slow tests. No 2D pin moved.
- Tests (final tree): fast `1403 passed, 1 skipped, 50 deselected, 2 xfailed` (before the
  lane 1387 passed and 49 deselected: +16 fast tests in
  `test_force_balance.py`, +1 slow test), slow `49 passed, 1406
  deselected, 1 xfailed` (5823 s; before 48 passed), hyperct (not
  touched) `363 passed, 15 skipped, 50 deselected, 6 xfailed`. No
  failure.

![R_max and KE of the 3D droplet before and after](laneQ-droplet-at-rest.png)

Figure 1. Refinement 2/2. Left: largest interface radius. The previous
default (orange) agreed with the references because its unperturbed
droplet (dotted) drifts outward while the perturbed one decays too fast.
With the force balance the unperturbed droplet is the line at zero, the
every-step projection (dashed blue) shows its over-decay alone, and the
projection every second step (solid blue, the new default) follows the
two-fluid mode at first and then decays too fast: the over-decay that
is left, -0.21 in the last quarter here and -0.076 at 3/3. Right: kinetic energy. The burst of the previous default
near 0.01 s is the unperturbed droplet. It is gone, and the new default
has one maximum of 0.13 E0 near the reference's.

## 1. Cause: what drives the eps = 0 droplet (task 1)

### 1.1 The residual force of the start state

`diagnose_lane_q_rest.py residual --dim D --refine N` (the presets
without the force balance, eps = 0, state after the run's own first
retopology, which is the state the first force evaluation sees):

| quantity | 3D 2/2 | 3D 3/3 | 2D 3/3 | 2D 4/4 |
|---|---|---|---|---|
| interface vertices | 98 | 386 | 32 | 64 |
| largest force on an interface vertex | 0.1430 | 0.0891 | 0.0475 | 0.0222 |
| rms of the radial part | 0.0753 | 0.0143 | 0.0211 | 0.0073 |
| restoring force of the case perturbation per vertex (for scale) | 0.0256 | 0.0065 | 0.0295 | 0.0147 |
| rms radial part over that scale | 2.9 | 2.2 | 0.72 | 0.50 |
| largest tangential part | 0.0358 | 0.0036 | 0.0070 | 0.0043 |
| sum of the radial parts (l = 0) | +0.793 | -0.261 | +0.0034 | -0.0577 |
| projection on the l = 2 mode | -4e-15 | +4e-15 | +3e-15 | below 1e-14 |
| projection on the first harmonic of the mesh (cubic l = 4, `cos 4 theta`) | -0.058 | +0.455 | +0.223 | +0.0017 |
| largest force on a bulk vertex | 1.5e-11 | 6.1e-03 | 1.8e-14 | 1e-14 |
| pressure jump assigned / least-squares jump (Pa) | 10 / 8.891 | 10 / 9.365 | 5 / 4.892 | 5 / 5.010 |
| rms radial part left by the least-squares jump | 0.0696 | 0.0136 | 0.0207 | 0.0073 |

3D 2/2 by interface valence (mean radial force): 12 valence-4 vertices
-0.1430, 6 valence-8 vertices +0.1332, 80 valence-6 vertices +0.0214
(-0.0482 to +0.0566). 3D 3/3: valence-4 -0.0338, valence-6 -0.0011
(-0.0134 to +0.0140), valence-8 +0.0891.

Readings.

- The assigned jump is the analytical `(dim - 1) gamma / R0`, uniform to
  1e-13 Pa in both phases. The discrete surface tension force of the
  polyhedral sphere balances another field. The mismatch is not an
  offset: the best single jump removes 8 % of the rms in 3D at 2/2, 5 %
  at 3/3 and 2 % in 2D. It is a pattern of the mesh, carried in 3D by
  the 12 valence-4 and 6 valence-8 vertices of the cube-sphere (lane G).
- It has no l = 2 part (1e-15: the cube-sphere and the square-symmetric
  2D mesh have no l = 2 harmonic), so it does not push the scored mode
  directly. It moves the vertices the score reads: `R_max` is the
  largest of the face-center vertices.
- Per vertex it is 2.9 times (3D 2/2) and 2.2 times (3D 3/3) the
  restoring force the case measures. As a traction (force per vertex
  times the vertex count) it falls by only 25 % per refinement in 3D
  (7.4 to 5.5), which is why the bump of the unperturbed 3D droplet does
  not shrink (lanes G and R). In 2D it is 0.72 and 0.50 times the
  restoring force and falls by 1.4 per level as a traction.
- The force of the SETUP state is not the force the run sees in 3D: the
  first retopology replaces the dual faces of the setup by the fan cache
  of the run, and the force changes by up to 0.030 (2/2) and 0.013
  (3/3). A second retopology at the same positions changes it by 3e-14:
  the projected step is idempotent at rest. In 2D the first retopology
  changes the force by 1e-9.

### 1.2 One factor at a time (eps = 0, the scored horizon)

`diagnose_lane_q_rest.py rest --out DIR` over the runs of section 8.
"At rest" is the acceptance of the brief: `R_max` and `R_min` within
0.05 and KE below 0.01 E0.

| run | largest R_max - R0 (eps R0) | smallest R_min - R0 (eps R0) | KE max / E0 | at t (s) | mass drift | at rest (0.05 / 0.05 / 0.01) |
|---|---|---|---|---|---|---|
| `2d_fb_p2_eps0` | +2.2363e-08 | -3.3561e-08 | 9.5790e-25 | 0.1143 | 1.8e-16 | yes |
| `2d_fb_p2_r4_eps0` | +5.3835e-08 | -6.7960e-08 | 1.2281e-24 | 0.1143 | 0.0e+00 | yes |
| `2d_p2_eps0` | +1.2548e-01 | -1.4775e-01 | 1.5144e-02 | 0.0465 | 1.1e-14 | NO |
| `3d_base_eps0` | +4.2480e-01 | -9.8858e-01 | 1.0825e+00 | 0.0113 | 3.6e-14 | NO |
| `3d_base_eps0_h4` | +7.0362e-01 | -1.0617e+00 | 1.0825e+00 | 0.0113 | 6.3e-14 | NO |
| `3d_fb_eps0` | +6.6667e-08 | -3.3561e-08 | 2.5454e-24 | 0.1547 | 0.0e+00 | yes |
| `3d_fb_noredis_eps0` | +6.6667e-08 | -3.3561e-08 | 1.2883e-25 | 0.1601 | 0.0e+00 | yes |
| `3d_fb_p2_eps0` | +6.6667e-08 | -3.3561e-08 | 3.0647e-24 | 0.1601 | 1.1e-16 | yes |
| `3d_fb_p3_eps0` | +6.6667e-08 | -3.3563e-08 | 2.7212e-23 | 0.1601 | 2.2e-16 | yes |
| `3d_fb_p2_r3_eps0` | +1.0172e-07 | -9.2394e-08 | 4.5752e-24 | 0.1601 | 1.1e-16 | yes |
| `3d_fb_r3_eps0` | +1.0172e-07 | -9.2394e-08 | 4.2634e-26 | 0.1601 | 0.0e+00 | yes |
| `3d_noredis_eps0` | +3.6581e-01 | -8.5136e-01 | 7.6279e-01 | 0.0081 | 1.1e-16 | NO |
| `factor_3d_r2_k16` | +4.2079e-01 | -9.7446e-01 | 1.0656e+00 | 0.0111 | 8.7e-14 | NO |
| `factor_3d_r2_preload_lsq` | +4.1134e-01 | -1.0011e+00 | 1.0762e+00 | 0.0113 | 7.4e-14 | NO |
| `factor_3d_r2_ref_setup` | +1.9500e-01 | -3.5332e-01 | 6.7009e-02 | 0.0239 | 3.3e-14 | NO |

Readings.

- **Not the compressible relaxation.** Bulk moduli times 16:
  `R_max` +0.4208 / `R_min` -0.9745 / KE max 1.0656 E0 against +0.4245 / -0.9884 / 1.0825 E0.
- **Not the per-phase mass assignment.** At eps = 0 the setup assigns
  masses and volumes on the same sphere: the pressures are uniform and
  no bulk vertex carries a force (2e-14). (At eps > 0 the masses are
  those of the sphere while the shape has 3 eps^2 / 5 more volume. The
  first projection turns that into a uniform droplet pressure of 9.69 Pa
  for 10, an l = 0 offset that lane R sized at 6 % of E0.)
- **Not the redistribution.** Without it the droplet moves as far
  (+0.3658 / -0.8514 / 0.763 E0).
- **Not a scalar preload.** With the least-squares jump the droplet
  moves as before (8.891 Pa for 10: +0.4113 / -1.0011 / 1.0762 E0), as lane G measured in July.
- **The residual force of section 1.1 is the driver.** With it
  subtracted the droplet stays at rest to round-off.
- **The first projected step matters in 3D.** With the residual of the
  setup state subtracted, i.e. a droplet in exact balance BEFORE its
  first retopology, the first step leaves 0.030 `gamma R0` and the
  droplet moves by +0.1950 / -0.3533 with 0.067 E0. The reference has to be taken
  in the state the run evaluates its force in.

## 2. The fix: the axis `force_balance` (task 2)

A state that is an equilibrium of the continuous problem is not one of
the discrete operators. The option makes it one:

    a_i = ( F_i(x, u, p) - F_i^ref ) / m_i,      F_i^ref = F_i(reference state at rest)

`F_i` is the discrete force on vertex `i` (pressure, viscous and surface
tension parts, the function the presets bind), `m_i` its mass, and
`F_i^ref` a vector in N per vertex, fixed in the laboratory frame,
recorded once. The scheme then integrates the deviation from the
reference state. The truncation error of the reference state no longer
drives a flow. The truncation error of the deviation is unchanged.

Where it lives:

- `ddgclib/operators/force_balance.py`: `balanced_dudt(dudt_fn, dim)`
  (the wrapper, reads `v.F_ref` at call time) and
  `record_reference_force(HC, bV, dudt_fn, dim)`.
- `SolverMethods.force_balance` (`None` or `'reference_residual'`),
  registered in `ddgclib/methods/_axes.py`. `SolverMethods.dudt_fn`
  wraps its result when the axis is set. `SolverMethods
  .record_reference_force(HC, bV, dudt_fn, bc_set=, mps=)` runs one step
  of the configured integrator with zero force and `dt = 0` (the run's
  own retopology, no vertex moves), restores the projection-cadence
  counter of `mps`, and stores the force.
- `cases_dynamic/oscillating_droplet/src/_setup.py`: with the axis set,
  the setup gives the unperturbed droplet its Young-Laplace masses,
  records the reference, and applies the perturbation last, as a
  displacement of that state (`r -> r (1 + eps P_l)` on the builder's
  radii, so eps = 0 moves no vertex).

Why this candidate and not the other two of the brief.

1. *Start pressures from the discrete force balance.* A scalar jump
   removes 2 to 8 % of the residual (section 1.1) and the run does not
   change (section 1.2). A per-vertex pressure cannot balance it either:
   the residual has a tangential part (0.036 at 2/2), the redistribution
   equalizes the droplet pressure at every projection, and a non-uniform
   bulk pressure drives a flow of its own. Lane G reached the same
   conclusion with the exact volume gradient.
2. *Relax the unperturbed droplet first.* It does not come to rest on
   the time scale of the case: after four horizons the unperturbed
   droplet of the previous default still gains +0.087 in `R_max` during the fourth horizon (+0.42, +0.52, +0.62, +0.70 after 1, 2, 3, 4 horizons) and holds 0.052 to 0.064 E0 of kinetic energy, above both thresholds. A relaxed
   start state would also change what the score reads: its `R_max`
   vertices sit +0.42 outside and its valence-4 vertices -0.99 inside,
   as large as the perturbation.
3. *Subtract the frozen residual.* Reaches the acceptance to round-off
   on both meshes and in 2D. It is a change of the force, so it is an
   axis and not a setup keyword, and the old behavior is one
   `replace(force_balance=None)` away.

Acceptance (eps = 0, the scored horizon, `diagnose_lane_d_arms.py run
--dim 3 --arm fb --eps-setup 0 [--refine 3]`):

| run | largest `R_max - R0` | smallest `R_min - R0` | KE max / E0 | mass drift | before (same preset without the balance) |
|---|---|---|---|---|---|
| 3D 2/2, projection every step | +6.7e-08 | -3.4e-08 | 2.5e-24 | 0.0 | +0.4248 / -0.9886 / 1.0825 E0 |
| 3D 3/3, projection every step | +1.0e-07 | -9.2e-08 | 4.3e-26 | 0.0 | +0.9602 / -0.44 / 0.2221 E0 (lane R) |
| 3D 2/2, projection every 3rd step | +6.7e-08 | -3.4e-08 | 2.7e-23 | 2.2e-16 | +0.2902 / -0.86 / 0.8175 E0, KE not decaying (lane R) |
| 3D 2/2, projection every 2nd step (the new default) | +6.7e-08 | -3.4e-08 | 3.1e-24 | 1.1e-16 | not run |
| 3D 3/3, projection every 2nd step (the new default) | +1.0e-07 | -9.2e-08 | 4.6e-24 | 1.1e-16 | not run |
| 3D 2/2, no redistribution | +6.7e-08 | -3.4e-08 | 1.3e-25 | 0.0 | +0.3658 / -0.8514 / 0.7628 E0 |
| 2D 3/3, the 2D default with the balance | +2.2e-08 | -3.4e-08 | 9.6e-25 | 1.8e-16 | +0.1255 / -0.1478 / 0.0151 E0 |
| 2D 4/4, the 2D default with the balance | +5.4e-08 | -6.8e-08 | 1.2e-24 | 0.0 | +0.036 / -0.047 (lane S) |

Bound of the brief: 0.05, 0.05 and 0.01 E0, at 2/2 AND 3/3 in 3D. **Met
on both meshes, with a margin of five orders of magnitude.** Mass is
conserved as before (drift at most 2e-16 at eps = 0, 1e-14 to 6e-14 in
the perturbed runs, as the previous default). The dual volume drift of
the perturbed runs is 5e-06 (2/2).

The offsets of 7e-08 and 3e-08 are the builder's radii (they differ from
R0 by 1e-9 R0), constant in time.

## 3. The 3D arms with the droplet at rest (task 3)

Every arm is `oscillating_droplet_3D_unbalanced.replace(...)` (the
default until this lane), shape `legendre`, through the shipped runner.
`fb` = `force_balance='reference_residual'`, `fb_pN` = the same with
`projection_every=N`. The pin of the comparison is `fb`: the previous
default with the new start state. `base` is the previous default itself,
re-run in this tree (equal to lane R's pin in every key).

### 3.1 Refinement 2/2, scored horizon (0.16 s, 104 frames)

| arm | l2 | l2 two-fluid | late error (two-fluid) | tail deviation | KE max / E0 (at) | late growth | regrowth | quarter means against two-fluid |
|---|---|---|---|---|---|---|---|---|
| `base` (previous default) | 0.10102577175913009 | 0.09160674675632004 | -0.0894 | -0.8622 | 1.1608 (0.011 s) | 0.103 | 1.0000 | +0.083, +0.060, -0.091, -0.089 |
| `fb` (pin of this table) | 0.36324545246394424 | 0.39359607821678594 | -0.4983 | -0.5644 | 0.1626 (0.035 s) | 0.160 | 1.0000 | -0.077, -0.335, -0.493, -0.498 |
| `fb_p2` (**the new default**) | 0.11752792572331776 | 0.13869840170920134 | -0.2112 | -0.0842 | 0.1299 (0.074 s) | 0.818 | 1.0000 | -0.028, -0.078, -0.156, -0.211 |
| `fb_p3` | 0.1181516253239709 | 0.1390393925638453 | -0.2118 | -0.0812 | 0.1302 (0.082 s) | 0.822 | 1.0000 | -0.024, -0.076, -0.158, -0.212 |
| `fb_p5` | 0.11826154894690409 | 0.13907449420689222 | -0.2119 | -0.0815 | 0.1310 (0.081 s) | 0.822 | 1.0000 | -0.022, -0.076, -0.158, -0.212 |
| `fb_p10` | 0.11820128355906595 | 0.13899435631980184 | -0.2115 | -0.0818 | 0.1315 (0.081 s) | 0.822 | 1.0000 | -0.020, -0.076, -0.159, -0.212 |
| `fb_p2_pij_simplex` (exact dual faces as well) | 0.11530 | 0.13834 | not read | not read | 0.1239 (0.074 s) | not read | not read | -0.032, -0.088, -0.159, -0.204 |
| `fb_p2_csf_dual` | 0.19699 | 0.21775 | not read | not read | 0.2413 (0.095 s) | not read | not read | -0.030, -0.106, -0.237, -0.343 |

2x horizon (0.32 s, 205 frames. The reference's KE half-split ratio is
0.8096 and its late growth 0.356 there):

| arm | l2 | l2 two-fluid | apex l2 | tail deviation | KE max / E0 | late growth | regrowth |
|---|---|---|---|---|---|---|---|
| `base` | 0.1348968374203606 | 0.18503972057370716 | 0.1265 | -0.8915 | 1.1608 | 0.078 | 1.0000 |
| `fb` (pin) | 0.35983966069695 | 0.3453155469039584 | 0.3647 | -0.9215 | 0.1626 | 0.031 | 1.0000 |
| `fb_p2` | 0.20524873587212128 | 0.16534329310119547 | 0.2080 | -0.3347 | 0.1299 | 0.142 | 1.0000 |
| `fb_p3` | 0.2052605134195173 | 0.16534833697377943 | 0.2087 | -0.3306 | 0.1302 | 0.146 | 1.0000 |
| `fb_p5` | 0.20533019480577083 | 0.16542659115785205 | 0.2093 | -0.3327 | 0.1310 | 0.156 | 1.0000 |
| `fb_p10` | 0.20542182831913167 | 0.1655236187106425 | 0.2099 | -0.3362 | 0.1315 | 0.167 | 1.0000 |

### 3.2 Refinement 3/3, scored horizon (107 frames, about 70 min per run)

| arm | l2 | l2 two-fluid | late error (two-fluid) | tail deviation | KE max / E0 (at) | late growth | regrowth | quarter means against two-fluid |
|---|---|---|---|---|---|---|---|---|
| previous default (lane R) | 0.438318370282527 | 0.40305040342164355 | not read | not read | 0.3304 (0.019 s) | not read | 1.0000 | +0.256, +0.516, +0.469, +0.435 (Rayleigh-Lamb) |
| `fb` (pin) | 0.38523969638626115 | 0.4161527161584767 | -0.5242 | -0.3378 | 0.1291 (0.037 s) | 0.406 | 1.0000 | -0.097, -0.368, -0.516, -0.524 |
| `fb_p2` (**the new default**) | 0.03946970072743623 | 0.04743083076827058 | -0.0759 | -0.0361 | 0.1319 (0.104 s) | 0.985 | 1.0000 | -0.010, -0.028, -0.048, -0.076 |
| `fb_p3` | 0.04022541899355708 | 0.04514440689839792 | -0.0744 | -0.0311 | 0.1346 (0.113 s) | 0.996 | 1.0024 | -0.008, -0.023, -0.045, -0.074 |

### 3.3 The flip rule of this lane

Lower l2 against both references at 2/2 AND 3/3, the gate including the
regrowth check passed on 1x and 2x at 2/2, KE max below the energy bound
(`diagnose_lane_t_gate.py table --dim 3 --pin fb [--refine 3]`):

| arm | l2 lower 2/2 (both) | l2 lower 3/3 (both) | gate 1x / 2x at 2/2 | regrowth 1x / 2x at 2/2 | KE max | verdict |
|---|---|---|---|---|---|---|
| `fb_p2` | yes | yes | pass / pass | pass / pass | 0.130 E0 | **PASSES** |
| `fb_p3` | yes | yes | pass / pass | pass / pass | 0.130 E0 | passes (regrowth 1.0024 at 3/3 on 1x, which the rule does not read) |
| `fb_p5` | yes | not run | pass / pass | pass / pass | 0.131 E0 | no 3/3 run |
| `fb_p10` | yes | not run | pass / pass | pass / pass | 0.132 E0 | no 3/3 run |

Lane R's check (c), the apex l2 on 2x not above the pin's, holds as well
(0.208 against 0.365). Between `fb_p2` and `fb_p3` the tie rule of the
protocol decides: one replaces the other only when it is better in l2
AND in the deviation. `fb_p3` is not better in l2 against the
Rayleigh-Lamb pair on either mesh, so the smallest cadence stays:
**`projection_every=2` with the force balance is the new 3D default.**

### 3.4 Readings

- **The cadence was never the pump.** With the droplet at rest the
  cadences 2, 3, 5 and 10 are one run to three digits (l2 0.1175 to
  0.1183), their KE has a single maximum near the reference's and falls
  after it (regrowth 1.0000 on 1x and 2x). Lane R measured 3.1 to 3.4 on
  2x for the same cadences. The regrowth belonged to the unperturbed
  droplet, which did not settle under a cadence above 1, as lane R
  suspected. It is at rest now under every cadence (section 2).
- **The every-step projection over-decays, and that is all the pin
  `fb` shows**: last-quarter error -0.498 at 2/2 and -0.524 at 3/3,
  mesh independent, the 3D counterpart of the 2D value -0.418 (section
  4). Lane R's subtraction gave -0.505 and -0.529. A cadence of 2 removes
  it.
- **The new default converges on this mesh pair, the previous one did
  not.** l2 0.1175 -> 0.0395 and two-fluid 0.1387 -> 0.0474 from 2/2 to
  3/3 (a factor 3.0 and 2.9), late error -0.211 -> -0.076. The previous
  default went 0.101 -> 0.438. Two meshes are not an order of
  convergence. 1/1 and 4/4 are not run.
- **The energy bound is met with room**: KE max 0.130 E0 at 2/2 and
  0.132 E0 at 3/3, at 0.074 s and 0.104 s. The reference's KE peaks at
  0.106 s and the modal estimate of lane R is 0.16 E0. The previous
  default had 1.16 E0 at 0.011 s, 93 % of it the unperturbed droplet.
- **The headline l2 at 2/2 went UP, from 0.1010 to 0.1175** (two-fluid
  0.0916 to 0.1387). The old number was the sum of +0.42 (bump of the
  unperturbed droplet) and -0.50 (over-decay). The new one is a
  one-signed under-resolved decay that shrinks with the mesh. At 3/3 the
  new default is 11 times closer than the old (0.0395 against 0.438).
- **What is left is a one-signed over-decay**, -0.21 at 2/2 and -0.076
  at 3/3 in the last quarter, growing through the run. On the 2x horizon
  at 2/2 the l2 rises to 0.205 (two-fluid 0.165). Against the
  Rayleigh-Lamb pair the previous default reads lower there (0.135), by
  the same cancellation. Against the two-fluid reference it does not
  (0.185).
- **Other axes with the droplet at rest** (one run each at 2/2, not
  judged by the rule): the exact dual faces on top of the new default
  give 0.1153 / 0.1383 (2 % and 0.3 % lower), `csf_dual` 0.197 / 0.218
  (worse).

## 4. 2D (task 4)

Lane S's eps = 0 numbers put the 2D droplet above the threshold of the
brief (0.05): the default moves by +0.1254 / -0.1477 at 3/3 (this lane's
re-run: +0.1255 / -0.1478, KE max 0.0151 E0). So the same option was
applied in 2D, where it needs no change of the library: the arms
`fb_pN` are `oscillating_droplet_2D_projection1.replace(
force_balance='reference_residual', projection_every=N)`.

**The unperturbed 2D droplet is at rest with it**: `R_max` +2.2e-08 /
`R_min` -3.4e-08 at 3/3 and +5.4e-08 / -6.8e-08 at 4/4 (the builder's
radii again), KE max 1e-24 E0, mass drift 2e-16.

**It is not adopted in 2D: it fails the 2D rule on both meshes.**

| arm | mesh | l2 | l2 two-fluid | late error | late error two-fluid | tail deviation | KE max / E0 |
|---|---|---|---|---|---|---|---|
| `p2` (the default, pin) | 3/3 | 0.03884136316899254 | 0.023062128950394195 | +0.0289 | +0.0269 | -0.1696 | 0.194 |
| `fb_p2` | 3/3 | 0.05418125622766715 | 0.06441484998516066 | -0.0918 | -0.0938 | -0.0931 | 0.183 |
| `fb_p3` | 3/3 | 0.051640201147087055 | 0.061599600701908924 | -0.0887 | -0.0907 | -0.0836 | 0.185 |
| `fb_p5` | 3/3 | 0.05037228234924449 | 0.060178353083922616 | -0.0871 | -0.0891 | -0.0795 | 0.186 |
| `fb` (projection every step) | 3/3 | 0.2758405785165899 | 0.2872195645611077 | -0.4184 | -0.4204 | -0.4036 | 0.135 |
| `p2` (the default) | 4/4 | 0.03322897667722985 | 0.03969961711383197 | -0.0616 | -0.0638 | -0.0997 | 0.197 |
| `fb_p2` | 4/4 | 0.061715934044750086 | 0.07163927964359783 | -0.1055 | -0.1077 | -0.0811 | 0.196 |

("Late error" is the mean signed apex error over the last quarter of the
frames, `late_mean_error_normalized`.) On the 2x horizon `fb_p2` at 3/3
reads l2 0.1665 / two-fluid 0.1044, tail deviation +0.0014, late growth
0.894, KE max 0.185 E0, regrowth 1.0027. The default there: 0.0708 /
0.0191, -0.0074, 0.854, 0.194 E0, 1.0. `diagnose_lane_t_gate.py table
--pin p2` prints "fails" for `fb_p2` (both l2 higher, the gate passed on
1x and 2x).

Readings.

- The l2 of the 2D default is lower because its two errors cancel, as
  lane S showed by subtraction: the unperturbed droplet sits +0.116
  above R0 late in the run and the mode decays 0.09 too far. With the
  droplet at rest the second part stands alone: -0.092 at 3/3 and -0.106
  at 4/4. Lane S's subtracted values were -0.087 and -0.095. The
  agreement confirms that the subtraction was a fair estimate, and the
  direct run is the cleaner number.
- The cadence does not carry it (2, 3, 5: -0.092, -0.089, -0.087). The
  every-step projection has -0.418, the 2D counterpart of the 3D pin of
  section 3.
- The balanced run is closer to the reference in the KE channel (tail
  deviation -0.093 against -0.170) and passes the gate. It loses on the
  l2 alone.

So the 2D default, its baseline and every 2D pin are unchanged. The
option is registered and works in 2D, and the numbers a 2D flip would
pin are the `fb_p2` rows above. Whether the 2D default should follow the
3D one on the at-rest criterion instead of the l2 rule is an owner
decision (section 7).

## 5. Pins

The method behind the 3D default changed deliberately (two axes), so its
pins move. A/B through presets: `oscillating_droplet_3D_unbalanced`
(old) against `oscillating_droplet_3D` (new), shipped runner, shape
`legendre`, 2/2. The new values are equal in every key in three fresh
processes (two runs of the shipped runner and the arm `fb_p2`).

| key (`baselines/baseline_oscillation_3d.json`) | old | new |
|---|---|---|
| `l2_error_normalized` (= `summary`) | 0.10102577175913009 | 0.11752792572331776 |
| `l2_error_normalized_two_fluid` | 0.09160674675632004 | 0.13869840170920134 |
| `linf_error_normalized` | 0.18486332291575702 | 0.23587203722567548 |
| `linf_error_normalized_two_fluid` | 0.14322035111136514 | 0.22339281313512108 |
| `apex_l2_error_normalized` | 0.10102577175948554 | 0.11752792572359426 |
| `late_mean_error_normalized` / `..._two_fluid` | -0.0810 / -0.0894 (lane S, not in the file) | -0.2028177646181957 / -0.21117694862234562 |
| `tail_growth` | 0.1500827821684199 | 0.9976551569898029 |
| `tail_deviation_two_fluid` | -0.8622301997027231 | -0.08419373023873267 |
| `ke_max_over_surface_energy` | 1.160804791672578 | 0.129891492269529 |
| `ke_late_growth` | 0.1026776669063549 | 0.8180639990910387 |
| `ke_regrowth_after_ref_peak` | 1.0 | 1.0 |
| `summary_two_fluid_gate` | 0.1608047916725781 | 0.11752792572331776 |
| `R_max_peak` | 0.010552403800366223 | 0.0105 |
| `mass_drift` | 4.6e-14 | 2.1e-14 |
| `dual_vol_step0_jump` / `dual_vol_drift_post` | 0.3516 / 1.04e-04 | 0.0 / 4.66e-06 |
| `t_end`, `tail_growth_two_fluid_ref`, `ke_late_growth_two_fluid_ref` | 0.16013353858711576, 1.0893735916331027, 0.9795478870938372 | 0.16013354108203234, 1.089373582526217, 0.9795478821097219 |
| methods block | | `force_balance: reference_residual`, `projection_every: 2` |

The last three keys move by 1.6e-08 relative because the perturbation is
applied to the builder's radii (1e-9 from R0), which changes the
shortest edge and so the time step and the frame times. The first-step
jump of the total dual volume is zero because the first retopology now
happens in the setup (the reference step).

2x endurance pins of the default (`test_default_endurance_2x`), old ->
new: l2 0.1348968374203606 -> 0.20524873587212128, l2 two-fluid
0.18503972057370716 -> 0.16534329310119547, `tail_growth`
0.08782154562526019 -> 0.5386132577860381, tail deviation
-0.8915287178994881 -> -0.3347410222051599, late growth
0.07842073988141597 -> 0.14221667149805198, KE max over E0
1.160804791672578 -> 0.129891492269529, apex l2 0.12652510617760504 ->
0.20798785146773358, reference half-split ratio 0.8096294606703625 ->
0.8096294462216811.

Kept, bit-identical: the previous default on `legendre`
(`baseline_oscillation_3d_unbalanced.json`, the old file byte for byte,
new slow test `test_previous_default_unbalanced`) and on `cos`
(`baseline_oscillation_3d_cos.json`, `test_old_shape_cos_through_the_
keyword`, now through the policy string `dual_only_unbalanced`). The
arm `base` of `diagnose_lane_d_arms.py` reproduces lane R's pin in every
key, and `p2` in 2D reproduces the 2D pin (0.03884136316899254 /
0.023062128950394195 / late +0.028874454098002, at 4/4
0.03322897667722985).

Fast tests adapted, no pin among them: `test_methods.py::
test_3d_dual_only_partial` (the hand-written partial is the previous
default, and the default binds `projection_every=2` in addition),
`test_edge_area_source.py` and `test_oscillation_score_3d.py` (the setup
gets `methods=`, as the runners pass it, because a configuration with
the force balance must record its reference), `test_wall_clamp.py` (the
reference step applies the boundary conditions once more: 11 calls for
10 steps on the 3D default) and `TestViscousTimeStepInRunners` (its mock
of `integrate` lets the reference step through).

## 6. Measured DO-NOTs

- Do not record the reference force in the state the setup returns. In
  3D the run's first retopology changes the dual faces: 0.030 `gamma R0`
  of force appears at 2/2 and the droplet moves by +0.195 / -0.353.
  Record after one retopology of the run (the library method does).
- Do not let the reference step consume a call of the projection
  cadence. The counter lives on `mps`. Left advanced, the first run step
  of a cadence-2 preset skips its projection and the perturbed 2D
  droplet starts with pressures between -80 and +241 Pa (measured on the
  first version of this lane's code).
- Do not try a scalar pressure preload again for this symptom (lane G
  measured it in July, this lane again): least-squares jump 8.891 Pa,
  motion unchanged.
- Do not relax the unperturbed droplet to find a start state: it still
  moves +0.087 per horizon after four horizons and its settled shape is
  as bumpy as the perturbation.
- Do not read the 2/2 l2 of the previous default (0.1010) as better than
  the new one (0.1175). At 3/3 they read 0.438 and 0.0395.
- Do not judge a 3D cadence on a preset whose unperturbed droplet moves.
  Lane R's regrowth of 3.1 to 3.4 on 2x was that droplet.
- Do not use `projection_every=1` with the balance as a 3D default: its
  over-decay (-0.50 in the last quarter) does not shrink with the mesh.
- Do not apply the option in 2D on the l2 rule: it loses on 3/3 and 4/4
  for the reason of the previous point but one.

## 7. Known limits

- The balance is the residual of ONE state, fixed in the laboratory
  frame. It is exact for the unperturbed droplet and first-order for a
  5 % deformation. A droplet that translates, rotates, deforms strongly
  or changes its interface vertex set is not balanced by it. Not
  measured beyond eps = 0.05.
- A one-signed over-decay remains in 3D: -0.21 at 2/2, -0.076 at 3/3 in
  the last quarter against the two-fluid mode. What it is made of is not
  separated. The 2D counterpart is -0.092 / -0.106 at 3/3 / 4/4, of
  which lane S attributed a quarter to the compressibility.
- On the 2x horizon at 2/2 the l2 of the new default is 0.205 (two-fluid
  0.165). There is no 2x run at 3/3 (2.3 h).
- Two meshes do not give an order of convergence. 1/1 and 4/4 are not
  run with the new default.
- Not re-judged with the droplet at rest: the shape `cos`, the 3D
  conservative remap, per-step Delaunay, `redistribute_mass=False`
  perturbed. One run each for the exact dual faces (0.1153 / 0.1383,
  marginally better) and `csf_dual` (worse).
- The integrators other than `symplectic_euler` are not exercised with
  the option (`record_reference_force` uses one fixed step of the
  configured integrator, and `euler_adaptive` raises).
- No setup but the droplet's records a reference. The hydrostatic column
  and the capillary rise have a known state at rest and could.
- The dynCA runners and the capillary-rise cases cannot move: the
  default of the axis is `None`, for which `SolverMethods.dudt_fn`
  returns the object it returned before, and no other library operator
  changed.
- Owner decisions left open. (1) 2D: adopt the balance on the at-rest
  criterion, as in 3D, or keep the l2 rule. Recommended: adopt, in a
  lane that re-pins the 2D baselines and the fast mirror, because the
  2D pin is a cancellation by lane S's and this lane's measurement. The
  numbers it would pin are in section 4. (2) 3D: the exact dual faces on
  top of the new default (2 % lower l2 at 2/2 in one run). Recommended:
  judge it with 2x and 3/3 before deciding.

## 8. Reproduce

```bash
PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python
D=cases_dynamic/oscillating_droplet
O=/home/stefan_endres/scratch/ddgclib-lanes-8/laneQ/arms
# section 1.1
for a in "3 2" "3 3" "2 3" "2 4"; do set -- $a; $PY $D/diagnose_lane_q_rest.py residual --dim $1 --refine $2; done
# section 1.2 and the acceptance of section 2
for a in base noredis fb fb_noredis fb_p2 fb_p3; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --eps-setup 0 --out $O; done
for a in fb fb_p2; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --refine 3 --eps-setup 0 --out $O; done   # about 70 min each
$PY $D/diagnose_lane_d_arms.py run --dim 3 --arm base --eps-setup 0 --horizon 4 --out $O
for v in ref_setup preload_lsq k16; do $PY $D/diagnose_lane_q_rest.py factor --dim 3 --refine 2 --variant $v --out $O; done
for a in p2 fb_p2; do $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --eps-setup 0 --out $O; done
$PY $D/diagnose_lane_d_arms.py run --dim 2 --arm fb_p2 --refine 4 --eps-setup 0 --out $O
$PY $D/diagnose_lane_q_rest.py rest --out $O
# section 3
for a in fb_p2_pij_simplex fb_p2_csf_dual; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --out $O; done
for a in base fb fb_p2 fb_p3 fb_p5 fb_p10; do
  $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --out $O
  $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --horizon 2 --out $O
done
for a in fb fb_p2 fb_p3; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --refine 3 --out $O; done   # about 70 min each
$PY $D/diagnose_lane_t_gate.py table --dim 3 --pin fb --out $O
$PY $D/diagnose_lane_t_gate.py table --dim 3 --pin fb --refine 3 --out $O
# section 4
for a in p2 fb fb_p2 fb_p3 fb_p5; do $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --out $O; done
for a in p2 fb_p2; do
  $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine 4 --out $O
  $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --horizon 2 --out $O
done
$PY $D/diagnose_lane_t_gate.py table --pin p2 --out $O
# the pins (the shipped runner)
$PY $D/diagnose_box_shift.py fullrun --runner 3d --no-anim --out DIR                                 # new default
$PY $D/diagnose_box_shift.py fullrun --runner 3d --policy dual_only_unbalanced --no-anim --out DIR   # previous default
# Figure 1
$PY $D/diagnose_lane_q_rest.py figure --out $O --png docs_temp/debug_session/laneQ-droplet-at-rest.png
```

`score.json`, `methods.json`, `laneD.json` and `diag_series.json` of
every arm run are under `$O/<dim>d_<arm>[_r<N>][_eps0][_h<N>]/results/`,
the factor runs under `$O/factor_*.json`. A 3D 2/2 run takes about 5
min, a 2x run 10 min, a 3/3 run about 70 min with 8 processes on the
machine.

## 9. What changed, where

| file | change |
|---|---|
| `ddgclib/operators/force_balance.py` (new) | `balanced_dudt`, `record_reference_force`, the attribute name `REFERENCE_FORCE_ATTR = 'F_ref'` |
| `ddgclib/methods/_config.py` | field `force_balance`; `dudt_fn` wraps its result through `_balanced`; `record_reference_force` (one zero-force step with `dt = 0`, the cadence counter restored, then the record); `integrate` raises when the axis is set and no vertex carries a reference |
| `ddgclib/methods/_axes.py` | axis `force_balance` (group forces) with both options, measurements as evidence; notes on `projection_every` |
| `ddgclib/methods/_presets.py` | `oscillating_droplet_3D` gains `force_balance='reference_residual'` and `projection_every=2`; new `oscillating_droplet_3D_unbalanced` (every axis of the previous default) |
| `cases_dynamic/oscillating_droplet/src/_setup.py` | with the axis set: Young-Laplace masses on the unperturbed droplet, reference recorded, perturbation last and relative to the builder's radii (`_apply_perturbation(relative=True)`); `params['reference_force_max']`. Without the axis the order and every number are unchanged |
| `cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py`, `oscillating_droplet_2D.py` | `reference_force_max` in the `extra` block of `methods.json`; 3D: policy `dual_only_unbalanced` -> the previous default (suffixed artifacts) |
| `cases_dynamic/oscillating_droplet/src/_params.py` | comment block of `retopo_policy_3d` |
| `cases_dynamic/oscillating_droplet/diagnose_lane_q_rest.py` (new) | `residual`, `factor`, `rest`, `figure` |
| `cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py` | arms `fb*` in 2D and 3D; the 3D base preset of the arms is `oscillating_droplet_3D_unbalanced`, so the 3D commands of the lane D, E and R logs reproduce their numbers |
| `cases_dynamic/oscillating_droplet/diagnose_lane_s_timestep.py`, `diagnose_3d_edge_area_source.py`, `diagnose_curvature_path.py`, `diagnose_box_shift.py` (mesh fixtures), `diagnose_lane_t_gate.py` (docstring) | the 3D preset they name is the previous default, so the 3D numbers of their lane logs reproduce |
| `cases_dynamic/diagnose_determinism.py` | the rows `droplet3d` and `droplet3d_frozen` name the previous default (the preset lane T measured) |
| `cases_dynamic/oscillating_droplet/baselines/baseline_oscillation_3d.json` | re-pinned on the new default, with its methods block |
| `cases_dynamic/oscillating_droplet/baselines/baseline_oscillation_3d_unbalanced.json` (new) | the previous file, byte for byte: the pin of the previous default |
| `ddgclib/tests/test_force_balance.py` (new, fast) | the wrapper, the axis, the unperturbed droplet at rest in 2D (2/2, 40 steps) and 3D (1/1, 20 steps) with and without the balance, the reference independent of the amplitude, the cadence counter |
| `ddgclib/tests/test_case_oscillating_droplet.py` | `TestOscillationBaseline3D`: the new default (1x and 2x), the previous default through its policy string on both shapes |
| `docs_temp/debug_session/laneQ-droplet-at-rest.png` (new) | Figure 1 |
| `debugging_plan.md`, `METHODS.md`, `cases_dynamic/oscillating_droplet/README.md` | status entry, the 3D part of the droplet section, protocol rule 5; regenerated tables and the case matrix rows; run instructions |

For the commit step: `baselines/baseline_oscillation_3d_unbalanced.json`
and `docs_temp/debug_session/laneQ-droplet-at-rest.png` are matched by
`.gitignore` (`*.json`, `*.png`) and need `git add -f`, as the tracked
baselines did. `DEVELOPMENT.md` (not tracked) has the lane's block.
