# laneT (December): the 2D tail gate recalibrated on the two-fluid reference, `projection_every=2` adopted

Date: 2026-12-04, the owner's workstation (AMD Ryzen 9 7950X, conda env
`ddg`: Python 3.13, the live hyperct tree). HEAD before the lane: ddgclib
`df0f8a6` (lane E), hyperct `9b7fa00` (not touched). Every number is the
value of one fresh process per arm, at most 8 at once; the arms that lane D
ran yesterday (`base`, `bare`, `dual_only`, `p2`, `p5`, `p2_dual_only`,
`p5_dual_only`) reproduce lane D's values to the bit, and the shipped
runner on the two presets equals the arms `p2` and `base` in every numeric
key (process check of protocol rule 8). Not to be confused with the
October lane T (`laneT-deterministic-iteration-order.md`).

Brief (the owner's decision of 2026-12-04): recalibrate the tail gate of
the 2D oscillating droplet on the two-fluid reference of lane C, keep the
old channel, show that the known KE pump (bare per-step Delaunay) is still
rejected, re-judge `projection_every=2` with its neighbours and on a 2x
horizon, adopt by the flip rule.

## 0. Verdict

- **The gate is recalibrated** (section 2): three channels beside the old
  `tail_growth`, no threshold chosen by hand. The flip rule of protocol
  rule 5 reads them (`debugging_plan.md`).
- **`projection_every=2` on the remap preset passes and is adopted.**
  `PRESETS['oscillating_droplet_2D']` now carries `projection_every=2`;
  `baseline_oscillation.json` is re-pinned with its methods block. The
  previous default stays as `oscillating_droplet_2D_projection1` (policy
  `delaunay_remap_p1`) with its baseline
  `baseline_oscillation_projection1.json`.
- **Pins, refinement 3/3, old -> new** (workstation): l2
  0.17439096487275688 -> 0.03884136316899254 (-78 %), l2 two-fluid
  0.18420032366673672 -> 0.023062128950394195 (-87 %), linf 0.32316 ->
  0.05596, tail (old channel) 0.9998871416222583 -> 1.3936743069474324,
  tail deviation from the two-fluid KE shape -0.4042163817538761 ->
  -0.16957795866577374, KE max / surface energy 0.14198 -> 0.19436, mass
  drift 1.8e-14 -> 1.2e-14.
- **The pump is rejected, but only by the new energy bound** (and by l2):
  bare Delaunay holds 6.9e3 times the free energy of the perturbation.
  Its late-KE RATIO (-0.252 from the reference) is closer to the
  reference than the old pin's (-0.404): no gate on a KE ratio alone can
  pass the reference and reject this pump.
- **Honest limits of the adoption** (section 4): on the coarse mesh 2/2
  the new default is WORSE in l2 (0.153 against 0.055); at 4/4 it is 8.0
  times better (0.0333 against 0.2660). Its error moves from under-decay
  to over-decay with refinement and is not shown converged. The cadence
  is not a single point: 2, 3 and 5 are within 9 % of each other in l2 on
  every mesh and all pass.
- **3D:** no recalibration (no 3D two-fluid reference); section 6 says
  what is needed. The 3D preset and baselines are unchanged.

## 1. What changed and where

| file | change |
|---|---|
| `cases_dynamic/oscillating_droplet/src/_analytical.py` | NEW `mode_temporal_ivp_rate` (x'(t) of the started-from-rest mode in the three regimes), `kinetic_energy_shape_two_fluid` (x'(t)^2: the KE history of the mode up to a factor), `perturbation_surface_energy_2d` (`gamma pi R0 eps^2 (l^2 - 1) / 2`). |
| `cases_dynamic/oscillating_droplet/src/_metrics.py` | NEW `add_two_fluid_ke_gate` (keys `tail_growth_two_fluid_ref`, `tail_deviation_two_fluid`, `ke_max_over_surface_energy`, `ke_late_growth`, `ke_late_growth_two_fluid_ref`, `surface_energy`; the old keys are untouched) and `tail_gate_two_fluid(score, pin)` (the verdict). |
| `cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py` | the score carries the new channels; `main(horizon=1)` and CLI `--horizon N` (the standard frames continued to N t_end, artifacts suffixed `_hN`, `horizon` in `score.json` and `methods.json`); policy `delaunay_remap_p1` -> the previous default. The default call writes the same old keys as before. |
| `ddgclib/methods/_presets.py` | `oscillating_droplet_2D`: `projection_every=2`. NEW `oscillating_droplet_2D_projection1` = the previous default, axes and notes kept. Notes on `..._projection2` (same axes as the default now, name kept) and `..._dual_only_projection2`. |
| `ddgclib/methods/_axes.py` | `projection_every`: value `N>1` status `opt-in` -> `validated` (default of a pinned case), evidence on both values. No axis or value added. |
| `cases_dynamic/oscillating_droplet/baselines/` | `baseline_oscillation.json` re-pinned (the new default, workstation, methods block of the preset); `baseline_oscillation_projection1.json` = the file as it was at HEAD (byte-identical: the dev PC's pin of lane B). The new file matches `*.json` in `.gitignore` (line 15): it needs `git add -f` at the commit, as `baseline_oscillation_3d_cos.json` did, or `TestOscillationBaseline2D::test_previous_default_every_step` fails on a clean checkout. |
| `cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py` | arms `p3`, `p3_dual_only`; `run --horizon N`, `run --refine N` (2D); `BASE[2]` is `oscillating_droplet_2D_projection1`, so every 2D arm of the lane D log and of this log is the same `replace` on the same preset as before (the arm `p2` is the new default). |
| `cases_dynamic/oscillating_droplet/diagnose_lane_t_gate.py` | NEW, reads the arms' scores and prints the tables of sections 3 and 4 and the flip verdicts (`table --out DIR [--refine N] [--pin base]`); completes a pre-lane `score.json` from its `diag_series.json`. No run of its own. |
| `cases_dynamic/oscillating_droplet/diagnose_box_shift.py` | `fullrun --runner 2d --horizon N`; help text of `--policy`. |
| `cases_dynamic/oscillating_droplet/src/_params.py`, `README.md` | policy comments, the flip record, run lines. |
| `ddgclib/tests/test_case_oscillating_droplet_two_fluid.py` | `TestTwoFluidKEGate` (4): the rate is the derivative, the reference KE peaks at 0.1234 s, the surface energy against quadrature, the channels and the verdict on the reference, on an over-decaying KE, on a pump and on the 2x horizon. |
| `ddgclib/tests/test_case_oscillating_droplet.py` | section 5. |
| `ddgclib/tests/test_methods.py` | section 5. |
| `METHODS.md`, `debugging_plan.md`, `DEVELOPMENT.md` | regenerated / section 4 rows; the droplet section, protocol rule 5, the status entry; the feature entry. |

No library operator changed; the lane changes one preset. The dynCA
runners are not touched and cannot move (they do not use this preset; no
library code path changed).

## 2. The recalibrated gate

Reference. Lane C's two-fluid dispersion gives omega 8.752846836064652,
beta 6.8325509767081405 (w_d 5.4707) for the case; the mode started from
rest is `x(t) = exp(-beta t) [cos(w_d t) + (beta / w_d) sin(w_d t)]`
(`mode_temporal_ivp`), so its kinetic energy is proportional to
`x'(t)^2 = (omega^2 / w_d)^2 exp(-2 beta t) sin^2(w_d t)`. It rises from
0 to its maximum at `t* = atan(w_d / beta) / w_d = 0.1234 s`, after the
scored horizon t_end = 0.1143 s, and decays afterwards. On the 207 frames
of the 3/3 run its half-split ratio (the construction of `tail_growth`)
is 1.6782722971902786; on the 411 frames of the 2x horizon 1.0076879105954162.
Only ratios of the shape are used: the modal mass of the viscous two-fluid
mode is not derived (the potential-flow estimate `pi R0^2 (rho_d + rho_o)
(eps R0 x')^2 / (2 l)` peaks at 5.0e-7 J; the faithful runs peak at 1.04e-6
to 1.16e-6 J, the old pin at 8.4e-7 J).

Why a ratio cannot be the whole gate. The bare-Delaunay control has
`tail_growth` 1.2549547006902309: above the old pin (0.99989), below the
reference (1.6783) and below every faithful arm (1.356 to 1.394). Its KE
is flat noise at 4.1e-2 J. Any gate on the late-KE ratio that passes the
reference passes this pump. What separates it is the SCALE, and the scale
has an analytical bound: a run started from rest cannot hold more kinetic
energy than the free energy of the initial perturbation, `E0 = gamma pi R0
eps^2 (l^2 - 1) / 2` = 5.890486225480864e-06 J per unit depth (gamma times
the perimeter excess over the circle of the same area; checked against
quadrature in the tests; the elastic energy of the weakly compressible
setup, `K pi R0^2 eps^4 / 8` = 1.96e-7 J, 3.3 %, is not included).

Definition (`src/_metrics.py`), fixed from the reference and the pump
control before the candidates were judged, with no hand-chosen threshold:

| channel (key in `score.json`) | definition | gate (`tail_gate_two_fluid(score, pin)`) |
|---|---|---|
| `tail_growth` (old, unchanged) | max KE of the second half of the frames / max KE of the first half | none any more in 2D (was: at most the pin's, which sat at 0.99989) |
| `tail_growth_two_fluid_ref` | the same ratio of the reference KE shape at the run's frame times | |
| `tail_deviation_two_fluid` | `tail_growth / tail_growth_two_fluid_ref - 1` | `tail`: absolute value at most the pin's on the same horizon |
| `ke_max_over_surface_energy` | max KE / E0 | `energy_bound`: at most 1 |
| `ke_late_growth`, `ke_late_growth_two_fluid_ref` | max KE of the last quarter of the frames / max before it, run and reference | `late_growth`: below 1 wherever the reference's is (it is 1.1356 on the scored horizon, so the check is vacuous there, and 0.8615 on 2x) |

Flip rule (protocol rule 5): an arm replaces the pin when its l2 is lower
against BOTH references on the scored horizon, the gate passes on the
scored horizon, and the gate passes on the 2x horizon against the pin's
2x run (the endurance half: a run that passes at t_end and keeps setting
new KE maxima while the reference decays fails `late_growth`; one that
pumps fails `energy_bound`).

What the definition does not do. The `tail` check is relative to the pin,
and the old pin's own deviation is large (-0.404), so it was a weak bar
for this flip; it is -0.170 from now on. The pump control passes the two
ratio channels on the pinned mesh (table below) and is rejected by the
energy bound alone, with a margin of 6.9e3; a pump weaker than the free
energy of the perturbation would have to be caught by `late_growth` on
the 2x horizon or by l2. `summary` in `score.json` is still `max(l2, mass
drift, tail_growth - 1)`, the old gate: it reads 0.39367 for the new pin
and is kept only for comparability.

## 3. Arms under the old and the new gate (refinement 3/3)

Every arm is `PRESETS['oscillating_droplet_2D_projection1'].replace(...)`
(the pin of the comparison, arm `base`): `bare` = `remap=None` (preset
`..._bare_delaunay`, the pump control), `dual_only` =
`connectivity='dual_only', remap=None`, `pN` = `projection_every=N`,
`pN_dual_only` = both. 317 vertices, 1839 steps (3678 on 2x), dt 6.2e-5.
Scores, `methods.json`, `diag_series.json` and logs:
`/home/stefan_endres/scratch/ddgclib-lanes-6/laneT/2d_<arm>[_h2]/results/`.

Scored horizon (t_end 0.1143 s, 207 frames; reference tail
1.6782722971902786, reference late growth 1.1356):

| arm | l2 | l2 two-fluid | tail (old) | old gate (tail <= pin) | tail deviation | KE max / E0 | late growth | energy bound | tail | new gate |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` (the pin) | 0.17439096487275688 | 0.18420032366673672 | 0.9998871416222583 | pass | -0.404216 | 0.14198 | 0.897836 | pass | pass | pass |
| `dual_only` | 0.17946703683367024 | 0.18943294451735315 | 0.9998387858042844 | pass | -0.404245 | 0.14250 | 0.901909 | pass | FAIL (by 3e-5) | FAIL |
| `p2` | 0.03884136316899254 | 0.023062128950394195 | 1.3936743069474324 | FAIL | -0.169578 | 0.19436 | 1.078149 | pass | pass | pass |
| `p3` | 0.04106036070708977 | 0.025384786823913038 | 1.3823159257197284 | FAIL | -0.176346 | 0.19352 | 1.063982 | pass | pass | pass |
| `p5` | 0.042209216049796106 | 0.02658230839053355 | 1.3766173362941634 | FAIL | -0.179741 | 0.19305 | 1.058627 | pass | pass | pass |
| `p2_dual_only` | 0.028752043369977175 | 0.012256685730090455 | 1.3559437225617894 | FAIL | -0.192060 | 0.17681 | 1.068686 | pass | pass | pass |
| `p3_dual_only` | 0.030018563882315878 | 0.013529364477565196 | 1.362488324512262 | FAIL | -0.188160 | 0.17782 | 1.061387 | pass | pass | pass |
| `p5_dual_only` | 0.03047992833474903 | 0.014023018966257397 | 1.3726257401777042 | FAIL | -0.182120 | 0.17901 | 1.064410 | pass | pass | pass |
| `bare` (pump control) | 0.6826189533655268 | 0.690335286612676 | 1.2549547006902309 | FAIL | -0.252234 | 6949.5 | 1.124011 | FAIL | pass | FAIL |

2x horizon (0.2286 s, 411 frames; reference tail 1.0076879105954162,
reference late growth 0.8614847946479817). l2 here is over the 2x horizon
and is not comparable with a standard pin:

| arm | l2 | l2 two-fluid | tail (old) | tail deviation | KE max / E0 | late growth | energy bound | tail | late growth | new gate |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` (the pin) | 0.3001506947362043 | 0.2481413237350129 | 0.7066692995801337 | -0.298722 | 0.14198 | 0.343652 | pass | pass | pass | pass |
| `dual_only` | 0.30723700984835106 | 0.2552428217595165 | 0.7127875729077116 | -0.292650 | 0.14250 | 0.344272 | pass | pass | pass | pass |
| `p2` | 0.0707789584057449 | 0.019055513134894512 | 1.0002532473188877 | -0.007378 | 0.19438 | 0.854161 | pass | pass | pass | pass |
| `p3` | 0.06978756810571447 | 0.02139592761449786 | 0.9999363683004233 | -0.007692 | 0.19352 | 0.856501 | pass | pass | pass | pass |
| `p5` | 0.06924346979760376 | 0.022731178158004833 | 0.9999724098290518 | -0.007657 | 0.19305 | 0.859053 | pass | pass | pass | pass |
| `p2_dual_only` | 0.07596161185682115 | 0.009620615338018465 | 0.9997321260735257 | -0.007895 | 0.17681 | 0.865196 | pass | pass | pass | pass |
| `p3_dual_only` | 0.07716456608062575 | 0.010932317105165719 | 1.00082018235596 | -0.006815 | 0.17791 | 0.862992 | pass | pass | pass | pass |
| `p5_dual_only` | 0.07831527382987166 | 0.011695122023636415 | 1.0003363154304437 | -0.007296 | 0.17904 | 0.860394 | pass | pass | pass | pass |
| `bare` (pump control) | 0.6703696139940891 | 0.6448643172308832 | 0.8626553629457053 | -0.143926 | 6949.5 | 0.689156 | FAIL | pass | pass | FAIL |

On 2x the cadence arms follow the reference past its KE maximum: late-KE
ratio within 0.8 % of the reference's (the old pin 30 % below), last
quarter 0.854 to 0.865 against 0.861, KE maximum at 0.112 to 0.118 s
against t* = 0.1234 s (old pin 0.057 s), l2 two-fluid 0.0096 to 0.0227
against 0.248. Quarter-horizon mean errors against the two-fluid
reference on 2x: `p2` +0.013, +0.028, +0.018, +0.007 of eps R0; `base`
-0.055, -0.244, -0.323, -0.272. The single-fluid l2 of the cadence arms
on 2x (0.069 to 0.078) is the distance between the two references late
on, not a run error (the single-fluid quarter means of `p2`: +0.028,
+0.041, -0.033, -0.122).

Flip verdicts against `base` (`diagnose_lane_t_gate.py table`): `p2`,
`p3`, `p5`, `p2_dual_only`, `p3_dual_only`, `p5_dual_only` PASS (lower l2
against both references, gate on both horizons); `dual_only` and `bare`
fail.

Which of the six. Rule fixed before the runs were read: one candidate
replaces another only if it is better in l2 AND in the tail deviation;
without dominance the candidate with the fewest changed axes, then the
smallest cadence. On the remap preset `p2` dominates `p3` and `p5` (l2
0.03884 < 0.04106 < 0.04221, deviation 0.1696 < 0.1763 < 0.1797).
`p2_dual_only` has the lower l2 (0.02875, two-fluid 0.01226) and the
larger deviation (0.1921), and loses at refinement 4/4 (section 4): no
dominance, so the single-axis change wins, which also keeps the
reconnection of the lane E default active. Adopted: `projection_every=2`
on delaunay + conservative remap.

## 4. Refinement (not asked for by the brief; it qualifies the adoption)

The fast mirror of the runner at refinement 2/2
(`TestOscillationEnvelopeRegression2D`) reads the other way round, so
the four arms were run at 2/2 and 4/4 through the shipped runner
(`diagnose_lane_d_arms.py run --refine N`; outer = droplet refinement;
97 / 317 / 1133 vertices, 267 / 1839 / 1798 steps, 16 / 32 / 64 interface
vertices).

| refinement | arm | l2 | l2 two-fluid | tail deviation | KE max / E0 | quarter means against the single-fluid reference | against the two-fluid reference |
|---|---|---|---|---|---|---|---|
| 2/2 | `base` | 0.05461805995022517 | 0.03880734970535832 | -0.436687 | 0.24189 | +0.025, +0.078, +0.053, -0.030 | +0.018, +0.055, +0.030, -0.032 |
| 2/2 | `p2` | 0.15304577901840444 | 0.1415077244872812 | -0.399792 | 0.20994 | +0.025, +0.104, +0.185, +0.216 | +0.018, +0.081, +0.162, +0.214 |
| 2/2 | `p3` | 0.15054201841146156 | 0.1388976734413127 | -0.403112 | 0.20471 | +0.024, +0.106, +0.182, +0.211 | |
| 2/2 | `p5` | 0.14889805022862476 | 0.13725526248824604 | -0.405833 | 0.20067 | +0.024, +0.106, +0.179, +0.209 | |
| 2/2 | `dual_only` | 0.050010419457345565 | 0.036200401021972584 | -0.451333 | 0.24803 | +0.019, +0.069, +0.041, -0.043 | |
| 2/2 | `p2_dual_only` | 0.1349566111873389 | 0.12323527480717072 | -0.399146 | 0.19898 | +0.019, +0.095, +0.166, +0.187 | |
| 2/2 | `bare` | 1.7737596000316849 | 1.7720761701390588 | +0.583414 | 32245 | | |
| 3/3 | `base` | 0.17439096487275688 | 0.18420032366673672 | -0.404216 | 0.14198 | -0.007, -0.075, -0.184, -0.284 | -0.014, -0.098, -0.207, -0.286 |
| 3/3 | `p2` | 0.03884136316899254 | 0.023062128950394195 | -0.169578 | 0.19436 | +0.012, +0.046, +0.052, +0.029 | +0.005, +0.022, +0.029, +0.027 |
| 4/4 | `base` | 0.2660085309049265 | 0.2773386420332851 | -0.400802 | 0.14213 | -0.033, -0.161, -0.297, -0.406 | -0.040, -0.184, -0.320, -0.409 |
| 4/4 | `p2` | 0.03325906484992221 | 0.03974240475154089 | -0.099430 | 0.19710 | +0.002, +0.003, -0.019, -0.062 | -0.005, -0.021, -0.042, -0.064 |
| 4/4 | `p3` | 0.03174469558596974 | 0.037492120494139004 | -0.096755 | 0.19794 | +0.003, +0.006, -0.016, -0.059 | |
| 4/4 | `p5` | 0.03087879422607898 | 0.036197338985819734 | -0.096409 | 0.19842 | +0.004, +0.008, -0.014, -0.057 | |
| 4/4 | `dual_only` | 0.27071220004726027 | 0.2821058582822474 | -0.400734 | 0.14269 | -0.038, -0.165, -0.302, -0.412 | |
| 4/4 | `p2_dual_only` | 0.04011745219730957 | 0.048292942846482854 | -0.100025 | 0.19790 | -0.003, -0.005, -0.029, -0.073 | |
| 4/4 | `bare` | 0.3827637247343626 | 0.39217539928093487 | -0.679146 | 2493.4 | | |

4/4 on the 2x horizon: `p2` tail deviation -0.004850, late growth
0.845915 (reference 0.860489), KE max / E0 0.19747, l2 two-fluid
0.08179020982485273 (quarter means -0.012, -0.052, -0.093, -0.122);
`base` -0.316984, 0.288295, 0.14213, 0.35573153297352084. `p2` passes
the flip rule at 4/4 as well (`table --refine 4`).

Reading.

- The every-step projection DIVERGES from both references under
  refinement: l2 0.0546 -> 0.1744 -> 0.2660, last-quarter error -0.030 ->
  -0.284 -> -0.406. Its good score at 2/2 is a cancellation: the coarse
  droplet under-decays (the cadence arms show it: +0.216 in the last
  quarter) and the projection's over-decay offsets it.
- The cadence arms go 0.153 -> 0.0388 -> 0.0333 in l2, but their signed
  error keeps moving: last quarter +0.216 -> +0.029 -> -0.062, and the l2
  against the two-fluid reference rises again from 0.0231 to 0.0397. From
  3/3 to 4/4 (the time step is almost the same, 6.2e-5 and 6.4e-5 s) both
  families shift by about -0.09 to -0.12 in the last quarter. So a part
  of the over-decay grows with the refinement at every cadence; the
  cadence removes most of it, not all. NOT mesh converged, and I did not
  find where the remaining part comes from.
- The advantage of the adopted preset grows with refinement (4.5 times
  at 3/3, 8.0 times at 4/4 in l2; 8.0 and 7.0 times against the
  two-fluid reference) and is reversed at 2/2 (2.8 times worse).
- The cadence choice is flat: at every refinement 2, 3 and 5 are within
  9 % in l2 (3/3: 2 is best; 2/2 and 4/4: 5 is best by 3 % and 7 %).
- The pump control fails the energy bound on every mesh (3.2e4, 6.9e3,
  2.5e3 times E0).

## 5. The flip and the pins that moved

`PRESETS['oscillating_droplet_2D']`: `projection_every` 1 -> 2 (every
other axis unchanged: delaunay, conservative remap, redistribution,
`neighbour_count`). Policy strings of the runner: `delaunay_remap` (the
default, unchanged string) -> this preset; `delaunay_remap_p1` ->
`oscillating_droplet_2D_projection1`; `delaunay_remap_p2` ->
`oscillating_droplet_2D_projection2` (same axes as the default, kept).

| pin | old | new |
|---|---|---|
| `baselines/baseline_oscillation.json` (the default, refinement 3/3) | dev PC, lane B: l2 0.17439096487276182 / tail 0.9998871416222597 / linf 0.323163334437819 / l2 two-fluid 0.18420032366674188 / mass drift 1.48e-14 (workstation 0.17439096487275688 / 0.9998871416222583) | workstation: l2 0.03884136316899254 / tail 1.3936743069474324 / linf 0.0559633547893186 / l2 two-fluid 0.023062128950394195 / linf two-fluid 0.029674320825703177 / tail deviation -0.16957795866577374 / KE max over surface energy 0.1943552885824045 / late growth 1.0781488683719567 / mass drift 1.16e-14 / summary 0.39367430694743244, methods block = the preset |
| `baselines/baseline_oscillation_projection1.json` | (did not exist) | the old file, byte-identical |
| `TestOscillationBaseline2D` (NEW, slow, 3 tests, the shipped runner through `diagnose_box_shift.cmd_fullrun`, rtol 1e-7) | | `test_default_projection_every_2` against the new baseline; `test_previous_default_every_step` (policy `delaunay_remap_p1`) against the old one, plus its tail deviation -0.4042163817538761; `test_default_endurance_2x`: the gate's 2x half (energy bound, late growth below 1, deviation below the previous default's 0.2987) and the 2x values tail 1.0002532473188877 / late growth 0.8541609779080798 / l2 0.0707789584057449 / l2 two-fluid 0.019055513134894512 / deviation -0.007377942315627828 (1e-4) |
| `TestOscillationEnvelopeRegression2D::test_shortened_run_metrics` (fast mirror, 2/2) | `PRESETS['oscillating_droplet_2D']`, l2 < 0.0600 (0.054618), tail < 1.004 (0.93732) | the same pins on `oscillating_droplet_2D_projection1`, the configuration they were measured on (0.05461805995022517 / 0.9373195572122455) |
| `...::test_shortened_run_metrics_default` (NEW) | | the default at 2/2: l2 and l2 two-fluid < 0.1680 (0.15304577901840444, 0.1415077244872812), KE max / E0 < 1 (0.20994), abs tail deviation < 0.4367 (-0.39979; the previous default -0.43669) |
| `TestConservativeRetopoRemap2D.METHODS` | `oscillating_droplet_2D` | `oscillating_droplet_2D_projection1` (the remap net stays on the configuration its numbers were measured on; assertions unchanged) |
| `TestDelaunayRemapEndurance2D` | the default | the default AND the previous default (sub-tests; assertions unchanged) |
| `test_methods.py::test_retopo_partial_equals_runner_dispatch` | row `oscillating_droplet_2D` = `{retopo_remap: conservative}` | that row gains `projection_every: 2`; new row `..._projection1` with the old keywords |
| `test_methods.py::test_integrate_is_bit_identical_to_runner_path` | hand-written partial `retopo_remap='conservative'` | plus `projection_every=2` (the default's dispatch) |
| `test_methods.py::test_status_lookup` | `N>1` is `opt-in` | `validated` |

Not moved, and what follows the default from now on: `test_frozen_set.py`
`TestMultiphaseMembership`, `test_determinism.py` (`droplet2d`: equality
across processes, no stored digest), `test_wall_clamp.py` (state equal to
the preset's), `diagnose_determinism.py`, `diagnose_box_shift.py
envelope|floors`, `diagnose_curvature_path.py`, `Hagen_Poiseuile/
diagnose_frozen_set.py`. Their numbers recorded in earlier logs for
`oscillating_droplet_2D` (lane T of October: digests `9baa00d24e0bee92`,
`52a42ad941f29aed`; lanes B, L, M, O) were measured with the projection
every step and are reproduced with `oscillating_droplet_2D_projection1`
in place of the name; I did not re-run them. The 3D presets, the dam
break, the electrolysis and shearing-plate presets do not set
`projection_every` and are unchanged.

## 6. 3D

The recalibration does not carry over, and no 3D gate is defined here.

- There is no 3D two-fluid reference. The 3D score uses the Miller-Scriven
  frequency with the single-fluid Lamb rate. The 2D gate needs the
  reference's (omega, beta): its KE shape, its half-split ratio on the
  run's frames, the position of its KE maximum relative to the horizon.
- What would be needed: the 3D analogue of lane C's dispersion relation
  (the viscous two-fluid normal mode of a drop in an unbounded second
  fluid, Miller and Scriven 1968 / Prosperetti 1980: spherical Bessel
  functions in place of I_l and K_l), its least-damped root for the case
  parameters mapped to (omega, beta) as `two_fluid_omega_beta_2d` does,
  the limits tested as in `test_case_oscillating_droplet_two_fluid.py`
  (inviscid: Lamb's two-fluid frequency; vanishing outer phase: the
  single-fluid rate), `add_two_fluid_reference` for R_max, and then
  `add_two_fluid_ke_gate` unchanged (`kinetic_energy_shape_two_fluid` and
  `mode_temporal_ivp_rate` do not depend on the dimension). Lane D and
  lane E named the same reference as the next 3D experiment; it would
  also judge `projection_every=5` in 3D (l2 0.0830 against 0.1010, tail
  0.505 against 0.150), which is a rejection by the flip rule today and
  not a physics verdict.
- The one channel that needs no dispersion relation is the energy bound.
  UNVERIFIED hand calculation, not implemented and not tested: the free
  energy of `R0 (1 + eps P_l(cos theta))` at constant volume is `gamma
  2 pi R0^2 eps^2 (l - 1)(l + 2) / (2 l + 1)` = 6.283e-8 J for the case,
  and lane D's log gives KE max 7.2936e-8 J at 0.0113 s for the pinned 3D
  run (shape `legendre`): 1.16 times that energy, early. If the formula
  holds, the 3D pin holds more kinetic energy than its perturbation
  supplies, which points at the discrete equilibrium of the cube-sphere
  (lane G's shape mode: the eps = 0 droplet moves as well), not at a late
  pump. The eps = 0 run of the same configuration subtracted is the
  experiment lane E already lists; the energy channel would make it a
  number.

## 7. Measured DO-NOTs

- Do not gate a KE pump on the late-KE ratio alone: the bare-Delaunay
  pump sits between the old pin and the reference on the pinned mesh
  (tail 1.255; deviation -0.252 against the pin's -0.404). Use the
  energy bound.
- Do not read `summary` of a 2D score as the verdict: it still contains
  `tail_growth - 1`.
- Do not judge the cadence on the 2/2 mirror: the every-step projection
  wins there by cancellation (0.0546 against 0.153) and loses by 4.5 and
  8.0 times at 3/3 and 4/4.
- Do not expect a finer cadence choice to matter: 2, 3 and 5 are within
  9 % in l2 on three meshes.
- Do not quote the 2x-horizon l2 against a standard pin (rule 4); on 2x
  the single-fluid and the two-fluid reference themselves differ by more
  than the cadence arms' error.
- Do not transfer the adoption to 3D: lanes D and E measured cadence 2
  worse or neutral there, and there is no reference to gate its tail.

## 8. Known limits

- Neither default is mesh converged (section 4). The adopted preset
  over-decays mildly at 4/4 (last quarter -0.062; -0.122 against the
  two-fluid reference at the end of 2x). 5/5 was not run.
- The reference is the least-damped two-fluid normal mode with
  started-from-rest weights (lane C's stated approximation); the wall at
  5 R0 is not in it. The KE gate uses its SHAPE only.
- The `tail` check is relative to the pin; the energy bound is the only
  absolute check. The elastic energy of the setup (3.3 % of E0) is not
  in the bound.
- The new baseline is the workstation's; the dev PC has not run it. The
  kept old baseline is the dev PC's (the workstation differs in the 13th
  digit, as lane D recorded).
- The fast mirror of the default now pins l2 0.153 at 2/2, a worse
  number than the previous default's 0.0546 on that mesh.
- Earlier diagnose scripts follow the default preset (section 5).
- Refinement runs: one process each; `p3`, `p5` not run on 2x at 4/4,
  `dual_only` arms not run on 2x at 4/4.

## 9. How to reproduce

**Since lane S (2026-12-06, fix round 2026-12-07;
`laneS-viscous-time-step.md` section 11)** the 2D runner's step has a
viscous term that is active at 4/4 (5.1772e-05 s instead of 6.3598e-05
s). The `--refine 4` runs below reproduce this log's numbers with
`--c-visc inf` added (re-run in the fix round: `p2` and `base` at 4/4,
equal to the bit in every common key of `score.json`).
The 3/3 and 2/2 runs are not affected.

From the repo root, `PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python`,
`D=cases_dynamic/oscillating_droplet`,
`O=/home/stefan_endres/scratch/ddgclib-lanes-6/laneT` (any directory):

    for a in base bare dual_only p2 p3 p5 p2_dual_only p3_dual_only p5_dual_only; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --out $O               # 81 to 140 s
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --horizon 2 --out $O   # 155 to 267 s
    done
    $PY $D/diagnose_lane_t_gate.py table --out $O                # section 3 and the verdicts
    for a in base p2 p3 p5 dual_only p2_dual_only bare; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine 2 --out $O    # 6 to 8 s
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine 4 --out $O    # 312 to 518 s
    done
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm base --refine 4 --horizon 2 --out $O   # 1008 s
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --horizon 2 --out $O
    $PY $D/diagnose_lane_t_gate.py table --out $O --refine 4     # section 4 (and --refine 2)
    # the pins through the shipped runner
    $PY $D/diagnose_box_shift.py fullrun --runner 2d --out $O/pins --no-anim                              # the default: l2 0.03884136316899254
    $PY $D/diagnose_box_shift.py fullrun --runner 2d --policy delaunay_remap_p1 --out $O/pins --no-anim   # 0.17439096487275688
    $PY $D/diagnose_box_shift.py fullrun --runner 2d --horizon 2 --out $O/pins --no-anim                  # endurance
    $PY $D/oscillating_droplet_2D.py [--horizon 2]              # writes into the case directory

The arms are `replace` keywords on `oscillating_droplet_2D_projection1`
(`BASE[2]` of the driver), so `base` is the previous default and `p2`
the new one. The lane D scratch tree
(`/home/stefan_endres/scratch/ddgclib-lanes-5/laneD`) can be read with
`diagnose_lane_t_gate.py table --out` as well: its scores are completed
from the `diag_series.json` next to them.

## 10. Battery

Run on the workstation. The slow battery ran after the last change of
behaviour; the edits that followed are comments in `src/_params.py` and
documentation, after which the fast suite and `TestOscillationBaseline2D`
were run again. "Before" is lane E's record for HEAD `df0f8a6` (not
re-measured here); the BASELINE line of the workflow (1353 passed, 43
deselected; slow 41 passed) predates lane E's 5 fast and 2 slow tests.

| suite | before the lane (HEAD `df0f8a6`, lane E's log) | after |
|---|---|---|
| fast, `pytest ddgclib/tests -q -m "not slow" -p no:cacheprovider` | 1358 passed, 1 skipped, 45 deselected, 2 xfailed | 1364 passed, 1 skipped, 48 deselected, 2 xfailed, 2 subtests passed (166 s): +4 `TestTwoFluidKEGate`, +1 `test_shortened_run_metrics_default`, +1 preset row in `test_retopo_partial_equals_runner_dispatch` |
| slow, `pytest ddgclib/tests -q -m slow -p no:cacheprovider` | 1 failed, 43 passed, 1361 deselected, 1 xfailed | 1 failed, 46 passed, 1367 deselected, 1 xfailed (2130 s): +3 `TestOscillationBaseline2D`. The failure is the known (b), `test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column`, with the identical value 0.15269571220608844 against the pin 0.15305813130485327; not touched by this lane (lane H owns it) |
| hyperct, `pytest hyperct/tests -k "not benchmark" -q -p no:cacheprovider` (not modified) | 363 passed, 15 skipped, 50 deselected, 6 xfailed | the same (8 s) |

Verification in fresh processes: the shipped runner on the default
(`fullrun --runner 2d`) equals the arm `p2` in every numeric key of
`score.json` (l2 0.03884136316899254, tail 1.3936743069474324, deviation
-0.16957795866577374), and on the policy `delaunay_remap_p1` it equals
the arm `base` (0.17439096487275688 / 0.9998871416222583 /
-0.4042163817538761); the arms `base`, `bare`, `dual_only`, `p2`, `p5`,
`p2_dual_only`, `p5_dual_only` equal lane D's values of 2026-12-03 to the
bit; the 2/2 arm `base` equals the fast mirror (0.05461805995022517).
