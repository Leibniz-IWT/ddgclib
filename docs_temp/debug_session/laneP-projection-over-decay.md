# laneP (December): why the every-step projection over-decays

Date: 2026-12-07, the owner's workstation (AMD Ryzen 9 7950X, conda env
`ddg`: Python 3.13, the live hyperct tree). HEAD before the lane:
ddgclib `ea002f7`, hyperct master (not touched). Chosen by the session
owner under the owner's standing instruction of 2026-12-05. Not to be
confused with the October lane P (`laneP-hydrostatic-library-integrators.md`).

Notation. "N/M" is outer refinement N / droplet refinement M. Lengths
are in units of the case amplitude `eps R0` (eps = 0.05, R0 = 0.01 m).
`E0` is the free energy of the case perturbation (2D
5.890486225480864e-06 J per unit depth, 3D 6.283185307179589e-08 J).
"l2" is the case's `l2_error_normalized` against the Rayleigh-Lamb
pair, "l2 two-fluid" the same against the viscous two-fluid normal
mode. "Late error" is the mean signed error over the last quarter of
the frames against the two-fluid mode. "Projection" is the
pressure-preserving redistribution of the per-phase masses in the
retopology call, and its cadence `N` is the method axis
`projection_every`. "First call only" is `projection_every=1000000`.
"Force balance" is the axis `force_balance='reference_residual'` of
lane Q (the unperturbed droplet at rest). Every run is one fresh
process through the shipped runner, at most 8 at once.

## 0. Verdict

- **The every-step projection removes the fluid's bulk modulus. That is
  the whole mechanism.** A projected call sets the masses so that every
  cell keeps the pressure it had before the step. The pressure field
  then never answers a compression. Measured: of the elastic response
  of a cell to the step, the run retains the fraction 0.0000 at `N=1`,
  in 2D and in 3D.
- **A cadence N retains (N - 1) / N of it**: 0.5001, 0.6668, 0.8001 at
  N = 2, 3, 5 and 1.0000 with the projection at the first call only
  (Figure 1, left). Cadence N is the same fluid with the bulk modulus
  `K (N - 1) / N`. At the case's sound speed of 1 m/s and speeds of a
  few mm/s every N from 2 on is nearly incompressible. N = 1 is the
  only one that is not. This is why 2 against 1 is a jump and 2, 3, 5,
  10 are alike.
- **No sub-step of the projection removes the energy.** The mass
  redistribution changes the kinetic energy by +0.0006 E0 over the 2D
  run. The loss is viscous work in the velocity update: 0.944 E0 at
  N = 1 against 0.515 E0 with the projection at the first call only
  (2D, force balance). Without a pressure response the flow is not
  divergence free, and the viscous flux damps the extra motion. The
  loss is per unit time, not per projection.
- **Controls.** (1) Pairs of N and bulk modulus with the same
  `K (N - 1) / N` give the same run at one time step (Figure 1, right).
  (2) At N = 1 the result does not depend on the bulk modulus (l2
  0.27584 at K, 0.27590 at 16 K) or the time step (0.27572). (3) The 3D
  budget at 2/2 shows the same pattern.
- **Fix: none beyond the cadence, and I can say why.** A projection that
  keeps the step's elastic response is the off-cadence call that lane H
  wrote. A repaired every-step projection is therefore the projection
  at the first call only, which the axis already reaches. It was
  measured: with the force balance it beats cadence 2 in 2D on both
  meshes and ties it in 3D. No flip rule is met (section 4).
- **The other presets that ship N = 1 keep it.** On the cube-to-droplet
  cases N = 1 reads much closer to the Laplace jump (3D: +9.9 %
  against +68 % at N = 2). The every-step projection does one useful
  thing: it holds the pressure level that the unprojected calls let
  drift. The static electrolysis bubble improves a little with N = 2
  (3D +14.9 % to +12.6 %). Nothing is flipped (section 5).
- **A lead for the over-decay that is left** (about -0.09 `eps R0` in
  2D at any cadence from 2 on). The pressure force does -0.26 to -0.28
  E0 of work in 2D and the equation of state stores only +0.09 to
  +0.10 E0. In 3D it is -0.80 against +0.27. A static test shows why:
  on an interface vertex the pressure force is twice the gradient of
  the volumes the equation of state reads (2D), and on the first row of
  bulk vertices it is zero where that gradient is not. Section 6.
- No library operator, preset, baseline or pin changed. Tests: section
  8.

![Retained stiffness and the effective bulk modulus control](laneP-projection-over-decay.png)

Figure 1. Left: the fraction `s` of the elastic pressure response that
a run retains, against the cadence N, for the 2D droplet at 3/3
(circles) and the 3D droplet at 2/2 (squares), with the line
`(N - 1) / N`. Middle: late error of the 2D droplet against
`k (N - 1) / N`, where k multiplies both bulk moduli, all runs at the
time step 4.39e-05 s. N = 1 sits alone at -0.42. Right: the same
without N = 1, enlarged. Runs with the same product lie together within
0.0012: the cadence acts through the bulk modulus and through nothing
else.

## 1. What a projected call does

For one phase with equation of state `p = eos(rho)`, cell masses `m_i`
and dual sub-volumes `V_i`, an unprojected call leaves the masses alone:

    p_i^+ = eos( m_i / V_i^+ )  ~  p_i^-  -  K (V_i^+ - V_i^-) / V_i^-

A projected call replaces the masses first:

    m_i <- c * eos^{-1}(p_i^-) * V_i^+ ,     c from  sum_i m_i = const
    =>  p_i^+ = p_i^-  +  (one uniform shift per phase)

`p_i^-` and `p_i^+` are the cell pressures before and after the call,
`V_i^-` and `V_i^+` the sub-volumes, K the bulk modulus, c one scalar
per phase. The second form has no term in the cell's own volume change.
Over a cycle of N calls with one projection the pressure structure
collects the response of N - 1 steps:

    K_eff = K (N - 1) / N

At N = 1 only the mean pressure of each phase responds (through c). The
two phases stay at one uniform pressure each for the whole run.

The scheme with N = 1 therefore solves surface tension and viscosity in
a medium that does not resist local compression. Mass is moved between
cells without a momentum cost, so the interface relaxes without having
to push the bulk fluid aside. That is faster than the real mode, which
must accelerate the fluid around the droplet.

## 2. The budget (task 1)

`diagnose_lane_p_budget.py run --dim D --arm ARM --out DIR` runs the arm
through the shipped runner and reads three energies after every
sub-step of the retopology call and of the integrator:

    KE  = sum_i m_i |u_i|^2 / 2
    E_s = gamma * (interface length in 2D, interface area in 3D)
    E_c = sum_i sum_k m_ik ( e_k(rho_ik) - e_k(rho0_k) ),   de_k/d rho = p_k / rho^2

The velocity update is split by force part with the exact work of the
symplectic Euler step, `W = dt sum_i F_i . (u_i + u_i') / 2`. The first
call of a run projects the setup state under every cadence and is kept
apart. All numbers in units of E0, summed over the run.

### 2.1 2D, 3/3, 1839 steps, with the force balance

| quantity | N = 1 | N = 2 | N = 3 | N = 5 | first call only |
|---|---|---|---|---|---|
| retained stiffness (outer, droplet) | 0.0000, 0.0000 | 0.5001, 0.5001 | 0.6668, 0.6668 | 0.8001, 0.8001 | 1.0000, 1.0000 |
| rms rate of cell volume change, outer / droplet (1/s) | 0.206 / 0.286 | 0.0173 / 0.0264 | 0.0147 / 0.0218 | 0.0133 / 0.0192 | 0.0117 / 0.0169 |
| mean of max speed / R0 (1/s) | 0.338 | 0.192 | 0.191 | 0.190 | 0.188 |
| surface energy released | 1.1684 | 0.9750 | 0.9770 | 0.9747 | 0.9909 |
| work of surface tension | +1.1684 | +0.9752 | +0.9772 | +0.9749 | +0.9912 |
| work of the viscous flux | -0.9438 | -0.5180 | -0.5160 | -0.5152 | -0.5152 |
| work of the pressure flux | -0.1186 | -0.2598 | -0.2627 | -0.2611 | -0.2777 |
| work of the reference force | -0.0106 | -0.0149 | -0.0141 | -0.0134 | -0.0126 |
| KE at the end | 0.0962 | 0.1833 | 0.1852 | 0.1859 | 0.1871 |
| KE change in the redistribution | +0.0006 | +0.0008 | +0.0008 | +0.0007 | +0.0015 |
| compression energy stored after the first call | +0.1015 | +0.1074 | +0.0991 | +0.0902 | +0.0976 |
| loss per projected / per unprojected step, times 1e4 | 5.84 / none | 4.31 / 4.31 | 4.32 / 4.31 | 4.30 / 4.29 | none / 4.38 |
| l2 / l2 two-fluid | 0.27584 / 0.28722 | 0.05418 / 0.06441 | 0.05164 / 0.06160 | 0.05037 / 0.06018 | 0.04919 / 0.05883 |
| late error | -0.4204 | -0.0938 | -0.0907 | -0.0891 | -0.0876 |

("Loss per step" is the change of KE + E_s over the integrator steps
that follow a projected or an unprojected call, divided by their
number.) The first call removes 0.098 E0 of compression energy in all
five runs. It is the same call in all of them.

Readings.

- **Which sub-step removes the energy.** None of the projection's own.
  The redistribution changes KE by +0.0006 to +0.0015 E0. The velocity
  update carries the loss, through the viscous flux.
- **Per projection or per unit time.** Per unit time. At N = 2 the
  steps after a projected call and after an unprojected call lose the
  same amount (4.31e-4 E0 each). At N = 1 the loss does not move with
  the time step (control 3.2).
- **Why 2 is far from 1 and 2, 3, 5, 10 are alike.** The retained
  stiffness is 0, 1/2, 2/3, 4/5, 1. The rate of cell volume change is 17
  times larger at N = 1 than with the first call only, and as large as
  the shear rate of the flow (0.29 against 0.34 1/s). From N = 2 on it
  is 5 to 8 % of the shear rate and falls slowly with N. The viscous
  work is 0.944 at N = 1 and 0.515 to 0.518 for every other cadence.
- **The candidates of the brief.** The pressure reset is the mechanism,
  in the form above: it removes the whole elastic response, not an
  acoustic part. A sub-step that is idempotent only after one
  unprojected step: no, the projected and unprojected steps of N = 2
  behave alike. A diffusive momentum remap: no, KE moves by 1e-3 E0 in
  the calls. Redistribution acting on the interface normal velocity:
  no, the redistribution does not touch velocities and its KE change is
  the 1e-3 above.

### 2.2 2D, 3/3, the shipped presets (no force balance)

| quantity | N = 1 (`oscillating_droplet_2D_projection1`) | N = 2 (`oscillating_droplet_2D`, the default) |
|---|---|---|
| retained stiffness | 0.0000, 0.0000 | 0.5000, 0.5001 |
| rms rate of cell volume change (1/s) | 0.210 / 0.291 | 0.0170 / 0.0264 |
| work of the viscous flux | -1.1011 | -0.6339 |
| work of the pressure flux | +0.0373 | +0.0825 |
| surface energy released | 1.1637 | 0.7444 |
| l2 / l2 two-fluid (the pins) | 0.17439 / 0.18420 | 0.03884 / 0.02306 |

The same mechanism without the force balance. Both runs reproduce their
pins.

### 2.3 3D, 2/2, 711 steps, with the force balance (task 2)

| quantity | N = 1 | N = 2 (`oscillating_droplet_3D`, the default) | first call only |
|---|---|---|---|
| retained stiffness (outer, droplet) | 0.0000, 0.0000 | 0.5002, 0.5011 | 1.0000, 1.0000 |
| rms rate of cell volume change, outer / droplet (1/s) | 0.0341 / 0.2444 | 0.0076 / 0.0298 | 0.0060 / 0.0181 |
| mean of max speed / R0 (1/s) | 0.310 | 0.247 | 0.247 |
| surface energy released | 1.7232 | 1.8549 | 1.9031 |
| work of the viscous flux | -1.2342 | -1.1159 | -1.1264 |
| work of the pressure flux | -0.4568 | -0.7075 | -0.8017 |
| KE at the end | 0.0102 | 0.0695 | 0.0699 |
| KE change in the redistribution | -0.0007 | 0.0000 | none |
| elastic energy that appears in the pressure update / removed by the projection | +0.3207 / -0.0807 | +0.2428 / -0.0064 | +0.2704 / none |
| l2 / l2 two-fluid | 0.36325 / 0.39360 | 0.11753 / 0.13870 | 0.11811 / 0.13890 |
| late error | -0.4983 | -0.2112 | -0.2111 |

The 3D preset keeps the connectivity, so the sub-steps of the call are
only the pressure update and the redistribution, and their compression
energies can be read one by one. The pattern is the 2D one: stiffness
0, 1/2, 1, a droplet-phase volume rate 13 times larger at N = 1, and no
energy lost in the redistribution. The first call removes 51.8 E0 of
compression energy that the perturbation put into the cells (the masses
are those of the unperturbed droplet). That is the one projection the
run needs.

In 3D the viscous work differs less between N = 1 and the others (1.23
against 1.12 to 1.13) than in 2D. The surface energy released is
smaller at N = 1 (1.72 against 1.85 to 1.90) and the KE at the end is 7
times smaller. I have not separated why the 3D energy split differs
from the 2D one. The 3D numbers are one mesh and one horizon.

## 3. Controls (task 2)

### 3.1 Equal effective bulk modulus gives equal runs

2D, 3/3, force balance, all at the fixed time step 4.39e-05 s (the
runner's step for twice the bulk modulus), 2604 steps. `k` multiplies
both bulk moduli (`--k-factor`).

| N | k | k (N - 1) / N | l2 | l2 two-fluid | late error |
|---|---|---|---|---|---|
| 1 | 1 | 0 | 0.27572 | 0.28709 | -0.4203 |
| 2 | 1 | 0.5 | 0.05413 | 0.06436 | -0.0938 |
| first call only | 0.5 | 0.5 | 0.05438 | 0.06457 | -0.0943 |
| 2 | 2 | 1 | 0.04984 | 0.05947 | -0.0887 |
| 3 | 1.5 | 1 | 0.04927 | 0.05888 | -0.0878 |
| 5 | 1.25 | 1 | 0.04910 | 0.05872 | -0.0875 |
| first call only | 1 | 1 | 0.04914 | 0.05878 | -0.0876 |
| first call only | 2 | 2 | 0.04903 | 0.05830 | -0.0884 |

Halving the bulk modulus without any further projection reproduces
cadence 2 (late error -0.0943 against -0.0938). Doubling the bulk
modulus at cadence 2 recovers 0.0051 of the 0.0062 gap to the first
call only in the late error and 86 % of the gap in l2. The rest (l2 0.0007
at N = 2, 0.0001 at N = 3) is what the alternation of projected and
unprojected steps adds on top of the mean stiffness.

### 3.2 At N = 1 neither the bulk modulus nor the time step matters

2D, 3/3, force balance, N = 1: l2 0.27584 (runner step 6.2167e-05 s),
0.27572 (4.39e-05 s), 0.27590 (both bulk moduli times 16, runner step
1.5542e-05 s). A fluid without a pressure response has no bulk modulus
to change.

## 4. Is there a fix? (task 3)

The mechanism is not a bug of one sub-step. It is what "project to the
pressure of the previous step" means. A projection that kept the step's
elastic response would target the previous pressure advanced by the
cell's own strain. That is `evolve_snapshot_local_strain`, the
off-cadence call lane H wrote. On the connectivity-preserving path the
masses that reproduce this target are the masses the cells already
have, so the repaired projection is the identity. A repaired every-step
projection is therefore "project at the first call only", which is
`projection_every` with a number larger than the run. No new axis is
needed and none was added.

That limit was judged under the flip rules of the droplet (lower l2
against both references on both meshes, the gate on 1x and 2x):

| preset family | mesh | N = 2 (l2 / two-fluid / late error) | first call only | verdict |
|---|---|---|---|---|
| 2D, force balance | 3/3 | 0.05418 / 0.06441 / -0.0938 | 0.04919 / 0.05883 / -0.0876 | better |
| 2D, force balance | 4/4 | 0.06172 / 0.07164 / -0.1077 | 0.05929 / 0.06879 / -0.1047 | better |
| 2D default (no force balance) | 3/3 | 0.03884 / 0.02306 / +0.0269 | 0.04337 / 0.02780 / +0.0329 | worse: fails |
| 3D default (force balance) | 2/2 | 0.11753 / 0.13870 / -0.2112 | 0.11811 / 0.13890 / -0.2111 | not better: fails |

- **3D default: stays at N = 2.** The first call only is not better at
  2/2, as lane Q found for N = 3, 5 and 10. The 3/3 run was not made
  because the rule already fails at 2/2.
- **2D default: stays at N = 2.** Its pin is a cancellation between the
  outward drift of the unperturbed droplet and the over-decay (lanes S
  and Q), and a stiffer fluid weakens the cancellation. Lane S saw the
  same with larger bulk moduli.
- **2D with the force balance** is not a shipped preset. If the owner
  adopts the force balance in 2D (the open decision of lane Q), the
  first call only is the better cadence on both meshes, by 9 % and 4 %
  in l2. The gate on 2x was not run for it.

So `projection_every=1` is not made as good as 2. It is explained, and
the cadence axis is the fix that exists.

## 5. The other multiphase presets that ship N = 1 (task 3)

The examples of the brief do not apply: the static capillary rise and
the hydrostatic columns are single-phase presets without
redistribution, so the axis does not reach them. The multiphase presets
with the every-step projection and an analytical comparison are the
cube-to-droplet relaxation, the electrolysis bubble and the shearing
plate. Bare per-step Delaunay presets (`static_droplet_floor_2D / _3D`,
`oscillating_droplet_3D_delaunay`) cannot take a cadence above 1 (it
raises by design). The dam break has no analytical comparison. The
dynCA runners were not executed.

One run each, the case's own integrated comparison against the Laplace
jump `gamma (dim - 1) / R` (`ddgclib.analytical.integrated_phase_pressure_jump`):

| case (preset) | N = 1 (shipped) | N = 2 | first call only |
|---|---|---|---|
| `cube_to_droplet_2D`, refinement 4, 5000 steps: jump error / circularity at the end | +6.99 % / 0.9079 | +8.67 % / 0.8529 | +16.94 % / 0.8476 |
| `cube_to_droplet_3D`, refinement 2, 2000 steps: jump error / sphericity | +9.86 % / 0.8677 | +68.28 % / 0.8675 | +139.45 % / 0.8673 |
| `shearing_plate_droplet_2D`, short window 3/3: jump for 6 Pa / deformation D | 6.0181 Pa / 0.00141 | 6.0628 Pa / 0.00097 | not run |
| the same, quiescent (U = 0): jump / KE max | 6.0182 Pa / 5.39e-08 J | 6.0716 Pa / 2.72e-08 J | not run |
| `electrolysis_bubble_3D`, static, 2/2, 2000 steps: jump for 144 Pa / KE max | 165.41 Pa (+14.86 %) / 2.55e-10 J | 162.10 Pa (+12.57 %) / 2.31e-10 J | not run |
| `electrolysis_bubble_2D`, static, 2/3, 1500 steps: jump for 72 Pa / KE max | 72.83 Pa (+1.15 %) / 3.46e-09 J | 72.62 Pa (+0.86 %) / 2.83e-09 J | not run |
| the same with gravity and gas injection, 2/2, 2300 steps (no analytical value): jump / volume over the sphere / KE max | 1332.76 Pa / 1.0724 / 8.55e-08 J | 1319.69 Pa / 1.0707 / 8.97e-08 J | not run |

The shipped values reproduce the registry (cube +6.987 % and +9.864 %,
shearing plate digest `3c66efcb929b9e1c`, bubble 165.406 Pa).

Readings.

- **Cube to droplet: N = 1 stays, clearly.** With the pressure response
  kept, the bulk pressure of the droplet climbs far above the Laplace
  jump while the shape relaxes no further (3D sphericity 0.8675 in all
  three). The every-step projection hides this: it pins every cell to
  its previous pressure. So the projection does have a function in
  these presets. It holds the pressure level against a drift of the
  unprojected update under a large change of shape. What drifts was not
  investigated here. Section 6 names a suspect.
- In 2D the cube also relaxes more slowly at N = 2 (circularity 0.853
  against 0.908 at the end of the horizon), which is the over-decay of
  N = 1 seen from the other side: the horizon was chosen with the
  faster relaxation. The jump error is taken at the end of a horizon
  that the N = 2 run has not finished.
- **Shearing plate: N = 1 stays.** Its jump is closer in both windows.
  The deformation in the short window is far from the Taylor value and
  cannot rank the two.
- **Electrolysis bubble: N = 2 is a little closer** in 2D and 3D, with a
  lower KE maximum. The case has no flip rule and its pins are digests.
  It is left as it is and listed as a candidate (section 9).

No preset was flipped and no pin moved.

## 6. A lead for the over-decay that remains

With the mechanism of N = 1 out of the way, the budget of the first
call only (the cleanest run: the equation of state alone) does not
close on the pressure side:

| run | work of the pressure flux | compression energy stored | difference | total loss of KE + E_s + E_c |
|---|---|---|---|---|
| 2D 3/3, remap, first call only | -0.2777 | +0.0976 | -0.180 | -0.706 |
| 2D 3/3, connectivity kept, first call only | -0.2639 | +0.0927 | -0.171 | -0.707 |
| 3D 2/2, connectivity kept, first call only | -0.8017 | +0.2704 | -0.531 | -1.563 |

(The second row is the arm `fb_p1000_dual_only`: l2 0.05271 / 0.06245,
late error -0.0930.) If the pressure force were the gradient of the
compression energy, `F_i = - dE_c / dx_i`, the two columns would cancel.
They do not: a quarter of the total loss in 2D and a third in 3D is
work of the pressure force with no stored counterpart. The remap is not
the cause (rows 1 and 2 agree). The surface tension part does close:
its work equals the surface energy released to 3e-4 E0 in every run.

**The static test, run.** `diagnose_lane_p_budget.py gradient` takes
the perturbed droplet after the run's first retopology call (uniform
pressure in each phase), moves one vertex by 1e-5 of the shortest edge
in each direction, repeats the run's unprojected retopology call, and
compares the pressure part of the discrete force `F_p` with the
gradient of the energy the equation of state stores at fixed pressures:

    g_i = sum_j sum_k p_jk dV_jk / dx_i

`V_jk` is the sub-volume of phase k in the dual cell of vertex j and
`p_jk` its pressure. An energy-consistent pair has `F_p,i = g_i` at
every vertex.

| vertices | quantity | 2D 3/3 | 3D 2/2 |
|---|---|---|---|
| interface (32 / 98) | `abs(F_p) / abs(g)`: smallest, median, largest | 1.982, 2.000, 2.000 | 1.347, 1.840, 2.437 |
| bulk, next to the interface (8 sampled) | largest `abs(F_p)` over the mean interface force | 4e-12 | 2e-05 |
| the same | `abs(g)` over the mean interface force: mean, largest | 0.270, 0.323 | 0.355, 0.710 |
| interface | mean `abs(F_p - g)` over the mean interface force | 0.500 | 0.486 |

Readings.

- **The pressure force is not the gradient of the volumes the equation
  of state reads.** On an interface vertex it is twice that gradient in
  2D (1.3 to 2.4 times in 3D). On a bulk vertex next to the interface
  it is zero (uniform pressure) while the gradient is a quarter to a
  third of the interface force.
- With uniform phase pressures the force acts on interface vertices
  only, like the pressure jump on the enclosed volume. (It is not
  exactly that either: at the apex it is 1.12 times the pressure jump
  times the gradient of the polygon area, one vertex checked by hand.)
  The equation of state reads the sum of the dual sub-volumes of the
  phase, and the default split (`split_method='neighbour_count'`) gives
  an interface cell to the two phases by a fixed fraction. That sum
  also changes when a bulk vertex next to the interface moves, and it
  changes half as much as the force assumes when an interface vertex
  moves.
- For a displacement that carries the first bulk row along with the
  interface the two can agree in sum (not tested). They
  differ for motion of the interface relative to the first row of bulk
  vertices. Such motion does pressure work that is never stored, and it
  changes the stored pressure without any change of the enclosed
  volume. The first is the unmatched work of the table. The second fits
  the drift of the cube's pressure (section 5).
- One more data point, not a result: with `split_method='simplex'`
  (arm `fb_p1000_dual_only_simplex`) the same test gives `F_p = g` to
  8e-10 of the force scale on the 8 bulk vertices, and a ratio of 0.74
  to 1.34 (median 0.96) on the 32 interface vertices. That split cannot
  be used on the droplet as it is: lane D measured l2 11.4 with the
  interface lost, and the state of this test has pressures from -96 to
  +375 Pa. It only says that the consistency depends on the split.

Measured: the tables above. Inferred, not tested: that this mismatch
carries the over-decay that remains at cadences from 2 on. For scale:
at the end of the 2D run the mode is 0.088 `eps R0` short of the
reference amplitude of about 0.70, which is roughly 0.1 E0 of surface
energy. The unmatched pressure work is 0.17 to 0.18 E0. Same order.

The experiment that decides it: a pressure force built as the gradient
`g_i` of the split in use (it then also acts on the first row of bulk
vertices), behind an axis, A/B on the droplet with the force balance.
That is a new method and a lane of its own (section 9).

## 7. Measured DO-NOTs and known limits

DO-NOTs.

- Do not look for the over-decay of N = 1 in the redistribution's
  kinetic energy or in a momentum remap. It is 1e-3 E0. Lane H measured
  the same in July.
- Do not try to cure N = 1 with a stiffer equation of state or a smaller
  time step. It has no stiffness to scale (l2 0.27584 / 0.27590 /
  0.27572).
- Do not add a "strain-aware projection" option. It is the identity on
  the connectivity-preserving path and the existing off-cadence call
  under the remap.
- Do not flip `cube_to_droplet_2D / _3D` to a cadence above 1: the jump
  error goes from +9.9 % to +68 % in 3D.
- Do not read the E_c columns of a remap run sub-step by sub-step. The
  pressures between stage 1 and the restore are scratch values (lane
  H's raw recompute) and swing by 1e6 E0. The table prints one row for
  the whole call for that reason.
- Do not wait on a shell loop that tests `pgrep -f PATTERN` from a
  script whose own text contains the pattern. It never ends (lost 10
  minutes here).

Known limits.

- The stiffness is measured on bulk cells only (not on interface or
  wall cells) and as a regression over the whole run.
- The (N, k) control is 2D, 3/3, one time step. The 3D control is the
  budget of three cadences at 2/2.
- The rate of cell volume change is not zero for the first call only
  (5 to 8 % of the shear rate in 2D). Dual cells of an irregular mesh
  change volume in a shear flow. I use it as a relative measure.
- The comparisons of section 5 are single runs at the shipped
  refinement. The shearing plate and the bubble were not run with the
  first call only.
- Section 6: the mismatch between the pressure force and the stored
  energy is measured (budget and static test). That it carries the
  remaining over-decay is a hypothesis. The static test samples 8 bulk
  vertices and one state per dimension.
- The dynCA runners and the capillary-rise cases cannot move: no
  library operator changed.

## 8. Tests

Final tree, the commands of the campaign rules, one process each:

- fast: `1403 passed, 1 skipped, 50 deselected, 2 xfailed` (201 s). The
  same counts as lane Q's final tree, which is this lane's HEAD. (The
  brief's baseline of 1380 / 49 predates lanes S and Q, which added 23
  fast tests and one slow test.)
- slow: `49 passed, 1406 deselected, 1 xfailed` (3194 s). As lane Q.
- hyperct (not touched): `363 passed, 15 skipped, 50 deselected, 6
  xfailed`.

No failure, no count moved, no pin changed. The slow battery ran while
the evidence strings of `ddgclib/methods/_axes.py`, the arm table of
`diagnose_lane_d_arms.py` and the documents were still being edited. No
library operator, preset or test file changed during or after it. The
fast suite was run again on the final tree.

## 9. Open decisions and next experiments

1. (Next lane, recommended.) A pressure force that is the gradient of
   the energy the equation of state stores, `F_p,i = sum p dV / dx_i`
   for the split in use, behind a registered axis. Today the force is
   twice that gradient on interface vertices and zero on the first bulk
   row (section 6). This is the best lead for the remaining -0.09 in 2D
   and -0.21 / -0.076 in 3D. A/B on the droplet with the force balance
   and the projection at the first call only, then on the cube.
2. (Owner decision, from lane Q, now with one more number.) If the
   force balance is adopted in 2D, take the first call only instead of
   cadence 2: l2 0.0492 against 0.0542 at 3/3 and 0.0593 against 0.0617
   at 4/4. Its 2x gate run is outstanding.
3. (Candidate, no rule yet.) `electrolysis_bubble_2D / _3D` with
   `projection_every=2`: static jump error +0.86 % against +1.15 % and
   +12.57 % against +14.86 %. A flip needs a rule for that case and new
   digests.
4. The cube-to-droplet pressure drift at N above 1 is worth one look
   after item 1. It may be the same mismatch at large deformation.

## 10. Reproduce

```bash
PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python
D=cases_dynamic/oscillating_droplet
S=/home/stefan_endres/scratch/ddgclib-lanes-8/laneP
# section 2 (2D about 5 min per run, 3D about 25 min)
for a in fb fb_p2 fb_p3 fb_p5 fb_p1000 base p2 fb_p1000_dual_only; do $PY $D/diagnose_lane_p_budget.py run --dim 2 --arm $a --out $S/budget2; done
for a in fb fb_p2 fb_p1000; do $PY $D/diagnose_lane_p_budget.py run --dim 3 --arm $a --out $S/budget2; done
$PY $D/diagnose_lane_p_budget.py table --out $S/budget2
# section 3
DT=4.39e-05
for nk in "fb 1" "fb_p2 1" "fb_p2 2" "fb_p3 1.5" "fb_p5 1.25" "fb_p1000 1" "fb_p1000 0.5" "fb_p1000 2"; do set -- $nk
  $PY $D/diagnose_lane_p_budget.py run --dim 2 --arm $1 --k-factor $2 --dt $DT --out $S/keff; done
$PY $D/diagnose_lane_d_arms.py run --dim 2 --arm fb --k-factor 16 --out $S/keff
$PY $D/diagnose_lane_p_budget.py table --out $S/keff
# section 4
$PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p1000 --out $S/arms
$PY $D/diagnose_lane_d_arms.py run --dim 2 --arm fb_p1000 --refine 4 --out $S/arms
# section 5 (the cube runners write next to their own file: run a copy)
for d in 2D 3D; do for arm in base p2 p_first; do
  mkdir -p $S/other/c2d_${d}_$arm/cases_dynamic/cube2droplet
  cp cases_dynamic/cube2droplet/cube_to_droplet_$d.py $S/other/c2d_${d}_$arm/cases_dynamic/cube2droplet/
  (cd $S/other/c2d_${d}_$arm && PYTHONPATH=/home/stefan_endres/projects/ddgclib $PY cases_dynamic/cube2droplet/cube_to_droplet_$d.py --arm $arm --no-anim)
done; done
SP=cases_dynamic/shearing_plate_droplet/diagnose_short_window.py
EB=cases_dynamic/electrolysis_bubble/diagnose_static_bubble.py
for r in "" "--replace projection_every=2"; do
  $PY $SP $r --out $S/other/shear; $PY $SP --U 0 $r --out $S/other/shear
  $PY $EB --dim 2 --ro 2 --rd 3 --steps 1500 $r --out $S/other/bubble
  $PY $EB --dim 3 --ro 2 --rd 2 --steps 2000 $r --out $S/other/bubble
  $PY $EB --dim 3 --ro 2 --rd 2 --inject --g 9.81 --steps 2300 $r --out $S/other/bubble
done
# section 6, the static test (2D seconds, 3D about 3 min)
$PY $D/diagnose_lane_p_budget.py gradient --dim 2 --arm fb_p1000_dual_only
$PY $D/diagnose_lane_p_budget.py gradient --dim 3 --arm fb_p1000
$PY $D/diagnose_lane_p_budget.py gradient --dim 2 --arm fb_p1000_dual_only_simplex
# Figure 1
$PY $D/diagnose_lane_p_budget.py figure --out $S/budget2 --keff $S/keff --png docs_temp/debug_session/laneP-projection-over-decay.png
```

Each budget run writes `lanePbudget.json` next to the arm's
`score.json`, `methods.json` and `laneD.json` under
`DIR/<dim>d_<arm>[...]/results/`.

## 11. What changed, where

| file | change |
|---|---|
| `cases_dynamic/oscillating_droplet/diagnose_lane_p_budget.py` (new) | `run` (the budget around the shipped runner; wraps library functions for the run and restores them), `table`, `figure`, `gradient` (the static test of section 6) |
| `cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py` | arms `p1000`, `fb_p10`, `fb_p1000`, `fb_p1000_dual_only`, `fb_p1000_dual_only_simplex` (2D) and `fb_p1000` (3D) |
| `cases_dynamic/cube2droplet/cube_to_droplet_2D.py`, `_3D.py` | A/B arms `p2` and `p_first` (`preset.replace(projection_every=...)`); the default arm is unchanged |
| `ddgclib/methods/_axes.py` | evidence of both options of `projection_every` and of `split_method='neighbour_count'`; no status, default or option changed |
| `METHODS.md` | regenerated; case matrix rows of the droplet, the cube, the shearing plate and the bubble |
| `debugging_plan.md` | status entry, the droplet section |
| `cases_dynamic/oscillating_droplet/README.md` | the two commands of the budget script |
| `docs_temp/debug_session/laneP-projection-over-decay.png` (new) | Figure 1 |

For the commit step: the PNG is matched by `.gitignore` (`*.png`) and
needs `git add -f`. `DEVELOPMENT.md` (not tracked) has the lane's block.
