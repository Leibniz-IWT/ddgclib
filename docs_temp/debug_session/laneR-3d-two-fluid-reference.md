# laneR: a 3D two-fluid reference for the oscillating droplet, laneT's gate in 3D, the 3D arms re-judged

Date: 2026-12-06, the owner's workstation (AMD Ryzen 9 7950X, conda env
`ddg`: Python 3.13, the live hyperct tree). HEAD before the lane:
ddgclib `51fd4e2`, hyperct master (not modified). The owner's decision of
2026-12-05. Every run is one fresh process through the shipped runner
(`oscillating_droplet_3D.py main(methods=...)`); the pin was run in three
fresh processes and cadence 3 in two, equal in every key.

## 0. Verdict

- **Reference.** `cases_dynamic/oscillating_droplet/src/_two_fluid_3d.py`:
  the viscous two-fluid normal-mode dispersion relation in 3D, derived in
  the module and tested against four closed-form limits. For the case
  parameters the least-damped root is
  `s = -8.600434546570959 + 4.719471111905265i`
  (omega = |s| = 9.810243726124217, beta = 8.600434546570959): a weakly
  oscillatory mode, as in 2D.
- **What the numbers of the 3D score are.** 16.514456476895408 is the
  INVISCID two-fluid frequency (Lamb), 31.25 is Lamb's weak-viscosity
  decay rate of a drop WITHOUT outer fluid. The exact root is 3.50 times
  below the first in `w_d` (1.68 times in `|s|`) and 3.63 times below the
  second. The `R_max(t)` of the old pair is nevertheless within 0.061
  eps R0 of the root's on the scored horizon (l2 of the difference
  0.040); the KE histories differ (maximum at 0.047 s against 0.106 s).
- **Score.** The 3D score carries the two-fluid channels beside the old
  ones (l2 against the two-fluid `R_max`, laneT's KE channels with the
  3D free energy `gamma 2 pi R0^2 eps^2 (l-1)(l+2) / (2l+1)` =
  6.283185307179589e-08 J). LaneT's hand estimate is confirmed: the
  pinned run's KE maximum is 1.160804791672578 of that energy, at
  0.0113 s. Old channels unchanged to the bit.
- **Nothing flipped.** `projection_every` 3, 5 and 10 pass the rule of
  the brief as written (lower l2 against both references, laneT's gate
  on 1x and 2x). They are not adopted, on measured grounds (section 4):
  their kinetic energy grows again after the reference's KE maximum
  (3.2 to 3.4 times on 2x; a new KE maximum on 4x: 1.12 E0 for cadence
  3, 1.73 E0 for cadence 5), the pole leaves `R_max` (apex l2 on 2x
  0.245 against the pin's 0.127), and at 3/3 cadence 3 is worse than the
  pin on both references. LaneT's late-growth check cannot see the
  regrowth because it is scaled by an early KE maximum that the
  UNPERTURBED droplet produces alone. The pump control (per-step
  Delaunay) is rejected, by the energy bound (129.8 E0).
- **The eps = 0 run** of the pin: the unperturbed droplet does not stay
  at rest. `R_max` goes to +0.42 eps R0 and `R_min` to -0.99 eps R0, the
  KE maximum is 1.08 E0 at 0.0113 s. With it subtracted the pin is a
  one-signed over-decay (quarter means -0.06, -0.28, -0.45, -0.50; l2
  0.366 / two-fluid 0.396): the pinned l2 0.101 is a cancellation.
- **What the reference attributes the gap to.** None of the late
  over-decay: the two-fluid `R_max` lies ABOVE the old pair in the
  middle of the horizon, so the second-half mean error of the pin goes
  from -0.062 to -0.090. Half of the second-quarter overshoot (+0.117 ->
  +0.060); the first quarter barely moves (+0.102 -> +0.083).
- **Refinement of the default** (1/1, 2/2, 3/3; a 3/3 run takes 66 min):
  l2 3.210 / 0.101 / 0.438, two-fluid 3.185 / 0.092 / 0.403. Not
  converging: 2/2 is where the error changes sign. The unperturbed
  droplet's bump GROWS with refinement (+0.42 -> +0.96 eps R0 at 2/2 ->
  3/3).
- **New 3D check** `regrowth` (`tail_gate_two_fluid(..., regrowth=True)`,
  channel `ke_regrowth_after_ref_peak`): no KE rise after the
  reference's KE maximum that the pin does not have. It is in the 3D
  flip rule of the protocol and not in the 2D one.
- Tests (final tree): fast 1380 passed, 1 skipped, 49 deselected, 2
  xfailed (before: 1367 passed, 48 deselected; +13 fast tests, +1 slow
  test); slow 48 passed, 1383 deselected, 1 xfailed (3157 s; before 47
  passed; the slow run was started before the last edits of preset
  notes, registry evidence and documentation, none of which is read by
  a slow test); hyperct, not modified, 363 passed, 15 skipped, 50
  deselected, 6 xfailed. No failure.

## 1. The reference

### 1.1 Derivation (in the docstring of `two_fluid_dispersion_det_3d`)

Linearised incompressible Navier-Stokes about rest, perturbations
`~ exp(s t) Y_l`. A solenoidal poloidal field is written with one radial
function per phase, `u_r = l(l+1) f / r Y_l`, `u_t = (f' + f/r) r grad
Y_l`; the momentum equation splits into a potential part (`p = -rho s
phi`) and a vortical part without pressure, `(lap - q^2) u = 0`, `q^2 =
rho s / mu`. Basis, normalised at `r = R0`: inner `(r/R)^l` and
`i_l(q_i r) / i_l(q_i R)`, outer `(R/r)^(l+1)` and `k_l(q_o r) / k_l(q_o
R)` (modified spherical Bessel functions, computed from the
exponentially scaled `I_(l+1/2)`, `K_(l+1/2)` with the helpers the 2D
relation already had). Four conditions at `r = R0`: `u_r` and `u_t`
continuous, tangential stress `mu [f'' + (l-1)(l+2) f / R^2]`
continuous, normal stress jump `= gamma (l-1)(l+2) eta / R^2` with
`s eta = u_r`. The determinant of the 4 x 4 system is the dispersion
function; its roots are found by the multi-seed complex Newton search of
the 2D relation, which is now one shared helper (`_dispersion_roots`,
`_omega_beta_from_roots` in `_analytical.py`; the 2D root is unchanged
to the bit, 8.752846836064652 / 6.8325509767081405).

Sources: the problem is that of Miller and Scriven (J. Fluid Mech. 32,
1968) and Prosperetti (J. Fluid Mech. 100, 1980); the closed forms are
Lamb's (Hydrodynamics, 1932). The determinant was derived, not
transcribed, and **no equation number is verified against a source** (the
papers were not at hand); the docstrings say so. What stands in for the
equation numbers is the set of limits below.

### 1.2 Limits (`ddgclib/tests/test_case_oscillating_droplet_two_fluid_3d.py`, fast, 13 tests)

| limit | closed form | what the root does |
|---|---|---|
| inviscid, two fluids (Lamb) | `omega^2 = gamma l (l+1)(l-1)(l+2) / (R^3 ((l+1) rho + l rho_o))` | l = 2, 3, 4, viscosities scaled by 1e-4, 1e-6, 1e-8: distance to `i omega` falls by 10 per factor 100 (the boundary-layer term), below 2e-4 at 1e-8 |
| one fluid, weak viscosity (Lamb) | `beta = (l-1)(2l+1) mu / (rho R^2)` | outer phase 1e-12 Pa s / 1e-9 kg/m^3, mu scaled by 1e-2, 1e-3, 1e-4: relative distance 4.6 %, 1.4 %, 0.6 % (l = 2), monotone |
| two fluids, weak viscosity (Miller and Scriven boundary layer) | `beta = (2l+1)^2 sqrt(omega mu mu_o rho rho_o) / (2 sqrt(2) R [l rho_o + (l+1) rho] [sqrt(mu rho) + sqrt(mu_o rho_o)])`, frequency `omega - beta` | scale 1e-3, 1e-5, 1e-7: relative distance falls by 10 per factor 100, below 2e-3 at 1e-7; case viscosities times 1e-5: root -0.017267 + 16.497246i, formula 0.017210 and 16.497246 |
| creeping flow, l = 2 (drop retraction) | `s = -40 gamma (lam + 1) / (mu_o R (2 lam + 3)(19 lam + 16))` | densities scaled by 1e-2, 1e-3, 1e-4 at `lam = 0.2`: relative distance 6.6e-3, 6.6e-4, 6.6e-5 |

The boundary-layer formula and the retraction rate were written from
memory and are confirmed by the roots (the formula involves both
viscosities and both densities; agreement to 0.33 % at 1e-5 with the
remainder falling as sqrt(mu) is not an accident). An O(mu) correction
to the boundary-layer rate that I recalled did NOT agree with the roots
(coefficient off by 0.61) and is not in the module.

### 1.3 The case root and the numbers the score uses

`python cases_dynamic/oscillating_droplet/diagnose_lane_r_3d.py reference`:

- root `-8.600434546570959 + 4.719471111905265i`; one root found for
  l = 2 (l = 3: -16.1395 + 5.2886i; l = 4: -22.3551 + 4.5027i);
- score pair: omega 16.514456476895408 = inviscid two-fluid frequency
  (exact for mu = mu_o = 0); beta 31.25 = single-fluid weak-viscosity
  rate, applied outside its range (it needs beta << omega). Ratios to
  the root: 3.4992 (to `w_d`), 1.6834 (to `|s|`), 3.6335 (beta);
- the pair is an overdamped oscillator with rates 4.720106911773517 and
  57.78 1/s; its started-from-rest `R_max(t)` minus the two-fluid one is
  at most -0.06085 eps R0 (at 0.0694 s), +0.01233 at 0.16 s, l2 0.04029,
  quarter means -0.0207, -0.0571, -0.0474, -0.0098. On the frames of the
  pinned run: l2 0.03982, quarter means -0.0189, -0.0568, -0.0471,
  -0.0084;
- KE shape `x'(t)^2` of the reference: maximum at t* = 0.10634 s, inside
  the scored horizon; half-split ratio 1.0825 on 1x and 0.8065 on 2x
  (on the run's frames 1.08937 and 0.80963), last-quarter ratio 0.9835
  and 0.3556. The old pair peaks at 0.0472 s;
- the boundary-layer rate at the case viscosities is 5.44 1/s (outside
  its range, for orientation only).

### 1.4 What the reference does not contain

- the finite box (no-slip cube at 5 R0; the outer fluid is unbounded);
- nonlinearity (linear; the case runs eps = 0.05);
- compressibility (the case has c_s = 1 m/s, an acoustic time R0 / c_s
  of 0.01 s, and its shape `R0 (1 + eps P_2)` has 3 eps^2 / 5 = 0.15 %
  more volume than the sphere whose mass it carries);
- the initial-value transient: one normal mode with started-from-rest
  weights; the vorticity-diffusion transient and the continuous spectrum
  of the unbounded outer fluid are neglected, as in the 2D reference;
- the modal mass: only the shape of the KE history is used. An ESTIMATE
  outside the reference (oscillator with the inviscid modal mass): KE
  max / E0 = exp(-2 beta t*) = 0.1605. The same estimate in 2D gives
  0.185 against 0.194 measured on the 2D default.

## 2. Score

- `src/_metrics.py`: `add_two_fluid_reference(..., radius='R_max')`
  scores `R_max(t)` against the reference at theta = 0 (the construction
  of the 3D primary metric); `add_two_fluid_ke_gate(..., dim=3)` uses
  `perturbation_surface_energy_3d`. Both are laneT's / laneC's functions
  with one keyword each, nothing duplicated; the 2D defaults are
  unchanged. New key in both dimensions: `ke_regrowth_after_ref_peak`.
- `oscillating_droplet_3D.py`: the channels in `score.json`,
  `diag_series.json` beside it, `main(horizon=, refinement=,
  epsilon_setup=)`, CLI `--horizon`.
- Free energy of the Legendre mode at constant volume, derived in the
  docstring and tested by quadrature (l = 2, 3, 4): `gamma 2 pi R0^2
  eps^2 (l-1)(l+2) / (2l+1)` = 6.283185307179589e-08 J. The setup
  applies the shape without the volume correction `a0 = -eps^2 / (2l+1)`,
  so its area excess is twice that (tested); the half beyond is balanced
  by pressure work to first order and leaves an elastic term `K V (3
  eps^2 / 5)^2 / 2` = 3.8e-9 J (6 % of E0).
- **LaneT's 1.16:** confirmed. KE max of the pin 7.293551611540806e-08
  J at 0.01126 s = 1.160804791672578 E0. With the elastic term the
  available energy is about 1.06 E0, still exceeded. The cause is
  section 5: the unperturbed droplet reaches 1.0825 E0 at the same time.

Baseline: `baselines/baseline_oscillation_3d.json` re-written from a
fresh run of the shipped runner; every key it had is bit-identical (l2
0.10102577175913009, tail 0.1500827821684199, R_max_peak
0.010552403800366223, ...); 12 keys added (l2 two-fluid
0.09160674675632004, linf two-fluid 0.14322035111136514, tail deviation
-0.8622301997027231, KE max over surface energy 1.160804791672578, late
growth 0.1026776669063549, regrowth 1.0, summary_two_fluid_gate
0.1608047916725781, the reference's ratios, inputs, horizon); the
methods block gains the key `delaunay_ties: null` (the axis of laneH)
and the laneR sentence in its notes. `baseline_oscillation_3d_cos.json`
is untouched (the old shape reproduces 0.24811443122046267 /
0.08417379610321848; its new channels are not pinned: the energy bound
does not apply to that shape, KE max 27.7 E0).

## 3. The arms (refinement 2/2, shape `legendre`, `oscillating_droplet_3D.replace(...)`)

`diagnose_lane_d_arms.py run --dim 3 --arm NAME [--horizon 2] --out DIR`,
then `diagnose_lane_t_gate.py table --dim 3 --pin base --out DIR`.
Reference KE shape on the frames: half-split ratio 1.0893735916331027
(1x), 0.8096294606703625 (2x); late growth 0.9795 (1x), 0.3562 (2x).

Scored horizon (0.16 s, 104 frames):

| arm | replace | l2 | l2 two-fluid | tail (old) | tail deviation | KE max / E0 | late growth | regrowth | quarter means against two-fluid |
|---|---|---|---|---|---|---|---|---|---|
| `base` (pin) | | 0.10102577175913009 | 0.09160674675632004 | 0.1500827821684199 | -0.86223 | 1.1608 | 0.1027 | 1.0000 | +0.083, +0.060, -0.091, -0.089 |
| `p2` | `projection_every=2` | 0.10170586990097823 | 0.06479465060261545 | 0.4527436474565017 | -0.58440 | 0.8869 | 0.3340 | 1.0000 | +0.062, +0.086, +0.051, -0.028 |
| `p3` | `projection_every=3` | 0.09082237499135766 | 0.06414144259537699 | 0.49624044302122194 | -0.54447 | 0.8424 | 0.3984 | 1.0095 | +0.052, +0.064, +0.009, -0.086 |
| `p5` | `projection_every=5` | 0.0830251291623092 | 0.06572841200126477 | 0.5049036360556823 | -0.53652 | 0.8173 | 0.4482 | 1.0269 | +0.045, +0.048, -0.025, -0.100 |
| `p10` | `projection_every=10` | 0.07695388464626812 | 0.06612166552184166 | 0.4994789076796765 | -0.54150 | 0.8004 | 0.4817 | 1.0304 | +0.041, +0.037, -0.048, -0.097 |
| `noredis` | `redistribute_mass=False` | 0.3754160200469402 | 0.4077014866202075 | 0.015112334956078319 | -0.98613 | 31.67 | 0.0115 | 1.0379 | -0.534, -0.433, -0.331, -0.148 |
| `pij_simplex` | `edge_area_source='p_ij_simplex'` | 0.18994813269364044 | 0.21083491212981828 | 0.2153162498368412 | -0.80235 | 0.8621 | 0.1553 | 1.0000 | +0.039, -0.089, -0.280, -0.288 |
| `pij_simplex_p3` | both | 0.07491657698050212 | 0.07940565403378737 | 0.4509946607659804 | -0.58601 | 0.5814 | 0.3478 | 1.0111 | +0.030, -0.014, -0.075, -0.132 |
| `delaunay` (pump control) | `connectivity='delaunay'` | 1.5965356178174008 | 1.5697819633278447 | 0.3588777054015333 | -0.67057 | 129.84 | 0.3441 | 25.60 | -0.080, +1.017, +1.804, +2.164 |

The old channels of every arm lane E measured are lane E's values to the
bit.

2x horizon (0.32 s, 205 frames):

| arm | l2 | l2 two-fluid | apex l2 | tail deviation | late growth (reference 0.356) | regrowth | apex minus R_max at the end, eps R0 |
|---|---|---|---|---|---|---|---|
| `base` | 0.1348968374203606 | 0.18503972057370716 | 0.12653 | -0.89153 | 0.0784 | 1.0000 | -0.000 |
| `p2` | 0.08733067705988025 | 0.08292518092654741 | 0.17570 | -0.37033 | 0.5098 | 3.1167 | -0.367 |
| `p3` | 0.08058479666389763 | 0.10316692510807525 | 0.24522 | -0.10795 | 0.7222 | 3.4475 | -0.552 |
| `p5` | 0.08235945931685713 | 0.120266135517492 | 0.29826 | +0.00787 | 0.8160 | 3.3172 | -0.681 |
| `p10` | 0.08743621833206124 | 0.13319759853212823 | 0.33501 | +0.08950 | 0.8821 | 3.2274 | -0.770 |
| `noredis` | 0.2824101724611348 | 0.3266132703358481 | 0.50225 | -0.96283 | 0.0301 | 4.3158 | -0.874 |
| `pij_simplex` | 0.16004743774087243 | 0.1740337603706124 | 0.16827 | -0.83043 | 0.1241 | 1.0000 | -0.003 |
| `pij_simplex_p3` | 0.08268118989445325 | 0.07881297381091608 | 0.17273 | -0.68305 | 0.2117 | 1.8198 | not read |
| `delaunay` | 2.020752592942624 | 2.058246090769983 | 2.02075 | -0.48193 | 0.3399 | 31.21 | not read |

Verdicts:

| arm | l2 lower | l2 two-fluid lower | laneT gate 1x | laneT gate 2x | rule of the brief | regrowth 1x / 2x | 3D rule (with regrowth) |
|---|---|---|---|---|---|---|---|
| `base` (against itself) | | | FAIL (energy bound, 1.1608) | FAIL (energy bound) | | pass / pass | |
| `p2` | no (0.10171 against 0.10103) | yes | pass | pass | fails | pass / FAIL | fails |
| `p3` | yes | yes | pass | pass | PASSES | FAIL / FAIL | fails |
| `p5` | yes | yes | pass | pass | PASSES | FAIL / FAIL | fails |
| `p10` | yes | yes | pass | pass | PASSES | FAIL / FAIL | fails |
| `noredis` | no | no | FAIL (energy 31.7, tail) | FAIL | fails | FAIL / FAIL | fails |
| `pij_simplex` | no | no | pass | pass | fails | pass / pass | fails |
| `pij_simplex_p3` | yes | yes | pass | pass | PASSES | FAIL / FAIL | fails |
| `delaunay` | no | no | FAIL (energy 129.8) | FAIL | fails (the gate rejects the pump) | FAIL / FAIL | fails |

Among `p3`, `p5`, `p10` the tie rule of the protocol (one replaces
another only when better in l2 AND in the deviation, else the smallest
cadence) names `p3`.

## 4. Why cadence 3 is not adopted although it passes the rule as written

Measured, in the order found:

1. **KE regrowth.** After the reference's KE maximum (0.106 s) the KE of
   every cadence arm falls to a trough near 0.19 to 0.25 s and rises
   again: `p3` from 1.109e-08 J (0.221 s) to 3.823e-08 J (0.297 s), a
   factor 3.45; `p2` 3.12, `p5` 3.32, `p10` 3.23. The pin and the exact
   faces fall monotonically (1.00). The reference decays there.
2. **4x horizon** (0.64 s, 408 frames; `--horizon 4`): `p3` ends at its
   KE maximum, 7.038e-08 J = 1.1202 E0, `p5` at 1.7334 E0; the pin decays
   monotonically to 0.056 E0. Against the pin's 4x run both fail every
   check of the gate: energy bound (1.1202 / 1.7334), tail deviation
   (+11.24 / +18.52 against the pin's -0.337), late growth (1.138 /
   1.634 with the reference at 0.004), regrowth (6.35 / 8.62 against
   1.0). The cadence arms are slow KE pumps in 3D; the 2x horizon is too
   short for laneT's three checks to see it. For the record, the l2 of
   `R_max` is still lower for them on 4x (0.2127 / 0.2480 against the
   pin's 0.4053; two-fluid 0.2795 / 0.3179 against 0.4763): the pin's
   `R_max` creeps outward (+0.80 eps R0 at 0.64 s) while its KE decays,
   and the l2 of `R_max` does not separate a pump from a creep.
3. **Loss of the axisymmetric shape.** On 2x the tracked pole of `p3`
   goes to -0.18 eps R0 while `R_max` (another vertex) stays at +0.37;
   the apex l2 is 0.245 against the pin's 0.127 (on 1x 0.0917 against
   0.1010). The l2 of `R_max` does not see it.
4. **Why the gate passes it.** Checks (i) and (iii) are scaled by the
   largest KE of the run, which in 3D at 2/2 is an early burst near 0.01
   s (the acoustic time R0 / c_s) of 0.80 to 1.16 E0 that the
   unperturbed droplet produces alone (section 5: 1.0825 E0 on the pin,
   0.8175 E0 with cadence 3). The pin fails the energy bound and the
   cadence arms pass it on the size of that eps-independent burst, and a
   later regrowth below it is invisible to the late-growth ratio.
5. **Refinement** (section 6): at 3/3 `p3` is worse than the pin on both
   references (0.552 / 0.523 against 0.438 / 0.403).

Adopting cadence 3 would have put a preset that pumps on the main 3D
benchmark for a 10 % lower l2 on one mesh. The numbers a flip would pin
are recorded in section 3 (two fresh processes, bit-identical), so the
owner can flip with one line if this reading is not shared.

The check that expresses 1 and 2 without a threshold of its own is
`regrowth`: `ke_regrowth_after_ref_peak` (the largest KE over the
smallest earlier KE, both after the reference's KE maximum on the run's
frames; 1 for the reference) at most the pin's. Measured: 3D pin 1.0 on
1x, 2x and 4x; cadence arms 1.009 to 1.030 on 1x and 3.1 to 3.4 on 2x;
pump 25.6 / 31.2. 2D (laneT's scratch runs, 2x): default and previous
default 1.0, cadence 3 / 5 1.0005 / 1.0010, bare Delaunay 2.22. It is
relative to the pin; with a pin at exactly 1 it rejects any rise, which
is why it is added to the 3D rule only (section 8).

## 5. The eps = 0 run (laneD's proposal)

`diagnose_lane_d_arms.py run --dim 3 --arm base --eps-setup 0 --out DIR`
(the mesh built with eps = 0, its own time step, scores normalised by
the case eps), then `diagnose_lane_r_3d.py eps0 --out DIR [--arm NAME]`.
The bump `R_max - R0` of the unperturbed droplet is interpolated to the
frames of the perturbed run and subtracted from its `R_max`.

| configuration | unperturbed: `R_max - R0` at the end / largest, eps R0 | unperturbed: `R_min - R0` at the end | unperturbed KE max / E0 (perturbed) | l2 before -> after (Rayleigh-Lamb) | l2 before -> after (two-fluid) | quarter means after, against two-fluid |
|---|---|---|---|---|---|---|
| pin, 2/2 | +0.4248 / +0.4248 | -0.99 | 1.0825 at 0.0113 s (1.1608) | 0.10103 -> 0.36594 | 0.09161 -> 0.39612 | -0.078, -0.334, -0.496, -0.505 |
| `p3`, 2/2 | +0.2902 / +0.2902 | -0.86 | 0.8175 at 0.0081 s (0.8424) | 0.09082 -> 0.20161 | 0.06414 -> 0.22390 | -0.038, -0.140, -0.229, -0.351 |
| `pij_simplex`, 2/2 | +0.2452 / +0.3331 | not read | 0.7788 (0.8621) | 0.18995 -> 0.42680 | 0.21083 -> 0.45852 | -0.102, -0.415, -0.583, -0.552 |
| `pij_simplex_p3`, 2/2 | +0.2340 / +0.2340 | not read | 0.5581 (0.5814) | 0.07492 -> 0.22178 | 0.07941 -> 0.24821 | -0.046, -0.188, -0.282, -0.355 |
| pin, 3/3 | +0.9602 / +0.9602 | -0.44 | 0.2221 at 0.0154 s (0.3304) | 0.43832 -> 0.38290 | 0.40305 -> 0.41337 | -0.091, -0.359, -0.510, -0.529 |
| `p3`, 3/3 | +0.8840 / +0.8840 | -0.39 | 0.3428 at t_end, rising (0.4438) | 0.55209 -> 0.03656 | 0.52320 -> 0.05303 | -0.021, -0.043, -0.055, -0.076 |

Readings:

- The unperturbed droplet is not at rest: at 2/2 its `R_max` settles at
  +0.42 eps R0 (2.1 % of R0, laneG's July value at droplet refinement 2
  was +2.0 %) and its `R_min` at -0.99 eps R0. The discrete shape of the
  cube-sphere is as large as the perturbation. It is not the fan cache:
  the exact faces give +0.25 to +0.33.
- 93 % of the pin's early KE maximum is that of the unperturbed droplet
  (1.0825 of 1.1608 E0). The 3D energy bound at 2/2 measures the mesh,
  not the mode.
- With the bump removed the every-step projection is a one-signed
  over-decay of the same size on both meshes (last quarter -0.505 at
  2/2, -0.529 at 3/3 against the two-fluid reference): the 3D
  counterpart of the 2D over-decay of the every-step projection (2D
  limit about -0.44, laneC). Cadence 3 removes most of it at 3/3 (last
  quarter -0.076, l2 two-fluid 0.053; the 2D default reads 0.023 to
  0.057 on its meshes).
- The KE regrowth of the cadence arms is in the unperturbed droplet as
  well (`p3`, eps = 0, 2/2: KE stays near 1.5e-08 J and the six
  face-centre vertices stop being equivalent, apex +0.07 against `R_max`
  +0.29; 3/3: KE still rising at t_end). The pump belongs to the
  discrete shape under a cadence above 1, not to the l = 2 mode.

Limits of the subtraction: it is a linear superposition, the two runs
have different meshes at the interface (hence time steps; at eps = 0 the
frames are interpolated), `R_max` of the unperturbed droplet is the
largest of six face-centre vertices and the perturbed pole is one of
them, and kinetic energies are not additive (the KE column is a size).
The 3/3 `p3` agreement (0.037 / 0.053) rests on a subtraction of 0.88
from a signal of 1.3; it is one mesh and one arm.

## 6. Refinement check of the default (task 4)

`diagnose_lane_d_arms.py run --dim 3 --arm base --refine N --out DIR`
(outer = droplet = N; the runner's own time step on each mesh).

| refinement | vertices / interface | steps (dt) | wall | l2 | l2 two-fluid | quarter means (Rayleigh-Lamb) | KE max / E0 (at) | `R_max` at the end, eps R0 | regrowth |
|---|---|---|---|---|---|---|---|---|---|
| 1/1 | 95 / 26 | 245 (6.5457e-04 s) | 21 s | 3.2097510380707375 | 3.184734718277105 | +0.426, +2.041, +3.536, +4.901 | 31.22 (0.036 s) | +6.021 | 1.0000 |
| 2/2 (pin) | 475 / 98 | 711 (2.2522e-04 s) | 289 s | 0.10102577175913009 | 0.09160674675632004 | +0.102, +0.117, -0.044, -0.081 | 1.1608 (0.0113 s) | +0.445 | 1.0000 |
| 3/3 | 2867 / 386 | 1569 (1.0203e-04 s) | 3978 s | 0.438318370282527 | 0.40305040342164355 | +0.256, +0.516, +0.469, +0.435 | 0.3304 (0.0185 s) | +0.969 | 1.0000 |

The default does not converge to either reference on this mesh family:
the l2 has its minimum at 2/2, where the signed error changes sign, and
at 3/3 the droplet ends 0.97 eps R0 outside (the references: 0.51 /
0.50). The 3/3 error is the unperturbed bump (+0.96) on top of the same
over-decay as at 2/2 (section 5). The early KE burst falls with
refinement (31 / 1.16 / 0.33 E0), so the pin passes the energy bound at
3/3.

Cadence 3 on the same meshes: 0.8216468039681083 / 0.7921208120942229
(1/1), 0.09082237499135766 / 0.06414144259537699 (2/2),
0.5520865014798801 / 0.5231986128412901 (3/3, quarter means +0.139,
+0.437, +0.652, +0.760; regrowth 1.0109); cadence 5 at 3/3
0.5452092082563708 / 0.51644204696267. **Cadence 3 is better than the
default at 1/1 and 2/2 and worse at 3/3.** Viscous number of the step
`nu_d dt / dx^2` on the shortest edge: about 0.17 at 2/2 and 0.38 at
3/3 (from dt and the acoustic term of the step; under the limit of 0.77
to 0.92 laneC measured in 2D). No 2x run at 3/3 (about 2.2 h each).

## 7. Measured DO-NOTs

- Do not adopt a 3D cadence above 1 on the l2 of `R_max` and laneT's
  three checks: at 2/2 they pass and the run pumps (regrowth 3.1 to 3.4
  on 2x, a new KE maximum on 4x).
- Do not read the 3D energy bound at 2/2 as a statement about the mode:
  the unperturbed droplet reaches 1.08 E0.
- Do not read the pinned 3D l2 0.101 as agreement to 10 %: it is +0.42
  (unperturbed bump) against -0.50 (over-decay) at the end of the
  horizon, and it is 0.44 at 3/3.
- Do not expect the two-fluid reference to explain the late over-decay:
  it makes it larger (second-half mean -0.062 -> -0.090).
- Do not use 16.51 / 31.25 as "the Miller-Scriven reference": they are
  the inviscid frequency and the single-fluid weak-viscosity rate; that
  their `R_max(t)` is within 0.06 of the exact mode on this horizon is a
  coincidence of the slow rate 4.7201 1/s with the root's `w_d` 4.7195.
- Do not use the O(mu) correction to the boundary-layer rate from
  memory: the one I recalled is off by a factor 0.61 against the roots.
- Do not score `R_max` alone on a longer horizon: on 2x and 4x the
  pin's `R_max` rises again (+0.45, +0.52, +0.80 at 1x, 2x, 4x) while
  its KE decays; it creeps toward the discrete shape.

## 8. The 3D flip rule (protocol rule 5, debugging_plan.md)

An arm flips `PRESETS['oscillating_droplet_3D']` when, at the pinned
refinement and shape: (a) its l2 is lower against the Rayleigh-Lamb pair
AND against the two-fluid reference on the scored horizon; (b)
`tail_gate_two_fluid(score, pin, regrowth=True)` passes on the scored
horizon and on the 2x horizon (`--horizon 2`): laneT's three checks plus
`regrowth`; (c) its apex l2 on 2x is not above the pin's (the pole stays
the `R_max` vertex). Until the unperturbed droplet stays at rest, the
energy bound and the l2 are to be read with the eps = 0 run of the same
arm next to them.

## 9. Known limits

- The dispersion relation is derived, not checked against the printed
  equations of Miller and Scriven or Prosperetti.
- One normal mode; the initial-value transient is not in the reference.
- The `regrowth` check is relative to a pin at exactly 1.0 and so
  rejects a rise of any size (the 1x values 1.009 to 1.030 of the
  cadence arms fail it as the 2x values 3.1 to 3.4 do).
- The 3/3 comparison has no 2x run and no gate verdict on 2x.
- The 3D pin fails the energy bound of the gate it is judged with.
- The dynCA runners and the capillary-rise cases cannot move: no library
  operator changed (the lane touches the droplet case's `src/`, its
  runner and diagnose scripts, and tests).

## 10. What changed, where

| file | change |
|---|---|
| `cases_dynamic/oscillating_droplet/src/_two_fluid_3d.py` (new) | `two_fluid_dispersion_det_3d`, `two_fluid_dispersion_roots_3d`, `two_fluid_omega_beta_3d`, `boundary_layer_damping_rate_3d`, `perturbation_surface_energy_3d` |
| `src/_analytical.py` | the root search and the (omega, beta) mapping of the 2D relation moved into `_dispersion_roots` / `_omega_beta_from_roots` (shared; 2D bit-identical); `radius_perturbation_two_fluid(shape=)`; the Bessel ratio helpers take a real order |
| `src/_metrics.py` | `add_two_fluid_reference(radius=)`, `add_two_fluid_ke_gate(dim=)` and its new key `ke_regrowth_after_ref_peak`, `tail_gate_two_fluid(regrowth=)` |
| `src/_params.py` | comment block of `retopo_policy_3d` |
| `oscillating_droplet_3D.py` | two-fluid channels, `diag_series.json`, `main(horizon=, refinement=, epsilon_setup=)`, `--horizon` |
| `diagnose_lane_d_arms.py` | 3D arms `p3`, `p10`, `pij_simplex_p3/5/10`; `--horizon`, `--refine`, `--refine-outer` for 3D, `--eps-setup`; two-fluid quarter means in 3D |
| `diagnose_lane_t_gate.py` | `--dim 3`, the regrowth column, the 3D verdict |
| `diagnose_box_shift.py` | `fullrun --runner 3d --horizon N` |
| `diagnose_lane_r_3d.py` (new) | `reference`, `attribution`, `eps0` |
| `baselines/baseline_oscillation_3d.json` | 12 keys added, old keys bit-identical |
| `ddgclib/tests/test_case_oscillating_droplet_two_fluid_3d.py` (new, fast, 13 tests) | limits, case root, surface energy, 3D channels, regrowth |
| `ddgclib/tests/test_case_oscillating_droplet.py` | `TestOscillationBaseline3D`: two-fluid channels of the pin, new slow `test_default_endurance_2x` |
| `ddgclib/methods/_presets.py`, `_axes.py`, `METHODS.md` | notes and evidence only; no field of any preset changed |

## 11. Reproduce

```bash
PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python
D=cases_dynamic/oscillating_droplet
O=/home/stefan_endres/scratch/ddgclib-lanes-7/laneR/arms
$PY $D/diagnose_lane_r_3d.py reference
for a in base p2 p3 p5 p10 noredis pij_simplex pij_simplex_p3 delaunay; do
  $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --out $O
  $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --horizon 2 --out $O
done
for a in base p3 p5; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --horizon 4 --out $O; done
for a in base p3 pij_simplex pij_simplex_p3; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --eps-setup 0 --out $O; done
for a in base p3; do for r in 1 3; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --refine $r --out $O; done; done
for a in base p3; do $PY $D/diagnose_lane_d_arms.py run --dim 3 --arm $a --refine 3 --eps-setup 0 --out $O; done
$PY $D/diagnose_lane_t_gate.py table --dim 3 --pin base --out $O            # sections 3, 4
$PY $D/diagnose_lane_t_gate.py table --dim 3 --pin base --refine 3 --out $O  # section 6
$PY $D/diagnose_lane_r_3d.py attribution --out $O --arm base
$PY $D/diagnose_lane_r_3d.py eps0 --out $O --arm base                        # section 5
$PY $D/diagnose_box_shift.py fullrun --runner 3d --no-anim --out DIR          # the pin
```

`score.json`, `methods.json`, `laneD.json` and `diag_series.json` of
every run are under `$O/3d_<arm>[_r<N>][_eps0][_h<N>]/results/`. The
runs of sections 3 to 6 that were started before the regrowth key
existed are completed from their `diag_series` by the table script.
A 2/2 run takes about 5 min, a 2x run 9 min, a 3/3 run 66 min.
