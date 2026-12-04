# laneE: the Legendre shape is the default 3D initial shape of the oscillating droplet

Date: 2026-12-04, the owner's workstation (AMD Ryzen 9 7950X, conda env
`ddg`: Python 3.13, the live hyperct tree). HEAD before the lane:
ddgclib `57a5d09`, hyperct master (not modified). Every number below is
the value of one fresh process per arm; the runs that were repeated in a
second (or third) fresh process are named in section 6 and reproduce to
the bit.

This is the owner's decision of 2026-12-04 ("go ahead and make legendre
the default"), NOT a flip-rule adoption. Lane D
(`laneD-droplet-all-methods.md`, section 4) showed that the pinned 3D
shape `R0 (1 + eps cos(2 theta))` is `(4 P_2(cos theta) - 1) / 3` in 3D:
the l = 2 mode at 4/3 of the amplitude plus an l = 0 part with a 4.73 %
droplet volume deficit. The old pin therefore scored another problem
than the Rayleigh-Lamb reference describes. By the flip rule the new
shape would not have been adopted (l2 better, tail ratio worse).

## 0. Verdict

- **Default.** `perturbation='legendre'` (`R0 (1 + eps P_l(cos theta))`)
  is the default of the 3D setup, the 3D runner and `src/_params.py`.
  2D keeps `cos(l theta)`, which is the mode there, and is unchanged to
  the bit.
- **Re-pin** of `baselines/baseline_oscillation_3d.json`, preset
  `oscillating_droplet_3D` (dual_only, fan cache), refinement 2/2,
  `box_shift='move_all'`:

  | | old pin (shape `cos`, pinned on the dev PC) | new pin (shape `legendre`, pinned on THIS workstation) |
  |---|---|---|
  | l2 against the Rayleigh-Lamb envelope / (eps R0) | 0.24811443136179492 | 0.10102577175913009 |
  | tail (KE tail max / head max) | 0.0841737962816189 | 0.1500827821684199 |
  | R_max_peak | 0.010790237633926668 | 0.010552403800366223 |
  | linf | 0.5992731933474778 | 0.18486332291575702 |
  | apex l2 (secondary) | 0.2481144313619428 | 0.10102577175948554 |
  | mass drift | 4.8e-14 | 4.6e-14 |
  | steps / frames | 872 / 111 | 711 / 104 |

  The old pin stays reachable through the keyword
  (`perturbation='cos'`, `--perturbation cos`) and is kept verbatim as
  `baselines/baseline_oscillation_3d_cos.json` (plus the key
  `perturbation`). On this workstation the keyword gives l2
  0.24811443122046267 / tail 0.08417379610321848 / R_max_peak
  0.010790237633926624, the values lane D measured here before the
  lane: 5.7e-10 / 2.1e-9 / 4e-15 relative from the dev PC's pin.
- **Which machine.** The new pin is the workstation's. The dev PC has
  not run the Legendre shape; expect a difference of the size seen on
  the old shape (5.7e-10 relative in l2).
- **Pin test.** No test consumed the 3D baseline before this lane (it
  was compared by hand with `diff_baselines`). The new slow test
  `TestOscillationBaseline3D` runs the shipped runner for both shapes
  and holds both baselines at rtol 1e-7. There was no "existing
  tolerance" to pass; the choice of 1e-7 is argued in section 3.
- **Score.** The apex secondary score of `oscillation_score_3d` reads
  `P_l(cos theta)` for the Legendre shape and `cos(l theta)` for the
  old one.
- **Re-judged arms: nothing passes the flip rule, no preset flipped.**
  Section 4. One arm is better in l2 (`projection_every=5`: 0.08303
  against 0.10103) and worse in tail (0.50490 against 0.15008).
- **Remaining 3D gap on the mode:** quarter-horizon mean errors +0.102,
  +0.117, -0.044, -0.081 of eps R0 (+0.10 early, -0.08 late).

## 1. What changed and where

| file | change |
|---|---|
| `cases_dynamic/oscillating_droplet/src/_setup.py` | `PERTURBATION_DEFAULT = {2: 'cos', 3: 'legendre'}`; `setup_oscillating_droplet(perturbation=None)` resolves `None` to it (was `'cos'`); `params['perturbation']` records the resolved value. `_apply_perturbation` is unchanged. |
| `cases_dynamic/oscillating_droplet/src/_params.py` | `perturbation_3d = 'legendre'` next to `retopo_policy_3d`, with the old and new numbers. |
| `cases_dynamic/oscillating_droplet/src/_analytical.py` | `radius_perturbation(..., shape='cos')`: `'legendre'` uses `P_l(cos theta)` as the angular factor. Default unchanged, so the 2D score and every other caller are untouched. |
| `cases_dynamic/oscillating_droplet/src/_metrics.py` | `oscillation_score_3d(..., perturbation='legendre')` passes the shape to the apex secondary score and records it in `inputs['perturbation']`. The primary R_max score does not depend on it (both shapes are 1 at theta = 0). |
| `cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py` | `main(perturbation=perturbation_3d)`, CLI default the same; artifacts are suffixed when the shape is NOT the default (`score_cos.json`, ...); the score is called with `perturbation=params['perturbation']`. |
| `cases_dynamic/oscillating_droplet/baselines/baseline_oscillation_3d.json` | re-pinned (section 0), with the methods block of the preset and `perturbation: legendre`. |
| `cases_dynamic/oscillating_droplet/baselines/baseline_oscillation_3d_cos.json` | NEW: the old pin, every key verbatim, plus `perturbation: cos`. |
| `cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py` | `run` / `iface` take `--perturbation {cos,legendre}` (3D; output directory `3d_<arm>_<shape>`); without it an arm runs on the default shape. `table` also lists those directories. No arm added, no loop duplicated. |
| `cases_dynamic/oscillating_droplet/diagnose_box_shift.py` | `fullrun --runner 3d --perturbation {cos,legendre}` (lane B's 3D full-run numbers are `--perturbation cos`). |
| `diagnose_3d_edge_area_source.py` (lanes J, Q), `diagnose_curvature_path.py` (lane M), `diagnose_3d_remap_afterfix.py`, `cases_dynamic/diagnose_area_orientation.py` (lane O), `cases_dynamic/diagnose_determinism.py` (lane T) | pass `perturbation='cos'` to the setup explicitly (and to the 3D score where they score), with the reason in a comment: their lane logs were measured on that shape and stay reproducible. `diagnose_curvature_path.py` prints the `cos` baseline as its pinned reference. |
| `ddgclib/methods/_presets.py` | notes of `oscillating_droplet_3D` and `_3D_delaunay` (lane E numbers; which earlier numbers are the old shape). No axis of any preset changed. |
| `ddgclib/methods/_axes.py` | the setup-choice paragraph on the `mesh` axis; lane E evidence on `connectivity` (`delaunay`, `dual_only`), `remap='conservative'`, `projection_every`, `redistribute_mass=False`, `curvature_path='csf_dual'`, `edge_area_source='p_ij_simplex'`. No status changed, no axis or value added. |
| `ddgclib/tests/test_oscillation_score_3d.py` | `TestApexScoreShape` (4 tests, section 2). |
| `ddgclib/tests/test_case_oscillating_droplet.py` | `TestPerturbationShape3D.test_default_shape_is_the_mode_of_the_dimension` (fast); `TestOscillationBaseline3D` (slow, 2 tests, section 3). |
| `cases_dynamic/oscillating_droplet/README.md`, `METHODS.md`, `debugging_plan.md` | run instructions; regenerated sections 2 and 3 and the 3D row of section 4; "Where the oscillating droplet stands" and the status entry. |

COMMIT NOTE: `.gitignore` ignores `*.json` (the two tracked baselines
were force-added), so the new file
`cases_dynamic/oscillating_droplet/baselines/baseline_oscillation_3d_cos.json`
does not show in `git status` or `lane_diff.sh` and needs `git add -f`.
Without it `TestOscillationBaseline3D::test_old_shape_cos_through_the_keyword`
fails on a fresh checkout.

No library operator changed and hyperct is untouched. The dynCA runners
are not touched and none of the changes can move their numbers (case
files of the droplet, registry text only).

`perturbation` stays a setup choice (like `box_shift`), not a solver
method axis: it selects the problem, not a method. That is why the old
shape is kept as a keyword value and not as a registry option with a
status.

### Consumers of the 3D setup

| consumer | what happened |
|---|---|
| `oscillating_droplet_3D.py`, `baseline_oscillation_3d.json` | moved deliberately, old -> new in section 0 |
| `test_case_oscillating_droplet.py::TestPerturbedDroplet3D`, `test_oscillation_score_3d.py::TestDualOnlyRetopoPolicy3D`, `test_edge_area_source.py::TestDropletRuns`, `test_wall_clamp.py::TestOscillatingDroplet` (3D case), `test_interface_cache_invalidation.py`, `test_curvature_path.py` (3D cases) | run on the new shape now. None pins a number of the perturbed 3D droplet (structure, conservation, identity between two arms, relative tolerances between sources); all pass unchanged |
| `TestPerturbationShape3D` (lane D) | passes both shapes explicitly; unchanged |
| eps = 0 consumers (`TestStaticDroplet3DRetopologyFloor`, `static_droplet_floor_3D`, `diagnose_a5_*`, `diagnose_box_shift.py mesh / floors`, the `oscillating_droplet_p_ref` scripts) | bit-identical by construction: `R0 (1 + 0 * angular)` is `R0` for both shapes. The pinned 3D floors pass in the slow battery |
| diagnose drivers of lanes J, Q, M, O, T and `diagnose_3d_remap_afterfix.py` | pinned to `perturbation='cos'` explicitly (their logs) |
| `diagnose_box_shift.py fullrun --runner 3d` (lanes B, W), `diagnose_lane_d_arms.py` (lane D) | run the runner's default shape; the recorded numbers of those lanes need `--perturbation cos` |
| 2D consumers | untouched: `None` resolves to `'cos'`, the arithmetic is the same. Checked by the test above (default state == explicit `'cos'` state) and by the full run (section 6) |

## 2. The apex score (task 2)

`oscillation_score_3d` scores R_max against the envelope (primary) and,
when the frames carry `r_apex` / `theta_apex`, the tracked apex against
`radius_perturbation` at its angle (secondary). The secondary reference
used `cos(l theta)`; for the Legendre shape it is wrong off the apex.
Now `radius_perturbation(shape='legendre')` evaluates
`numpy.polynomial.legendre.legval(cos theta, e_l)`.

Unit tests against an analytical P_2 surface (`TestApexScoreShape`):
frames `r_apex = R0 (1 + eps T(t) P_2(cos theta_i))` with theta_i from
0.05 to 1.2 rad and `T` the envelope's time factor.

- `perturbation='legendre'`: apex l2 and linf below 1e-13 (exact).
- `perturbation='cos'`: off by `T(t) sin(theta)^2 / 2` in units of
  eps R0, because `P_2(cos theta) - cos(2 theta) = sin(theta)^2 / 2`;
  the test compares l2 and linf with that closed form to 12 places.
- The primary score is equal under both values.
- `radius_perturbation` against the closed forms of `cos(2 theta)`,
  `P_2` and `P_3`; a refused value raises.

On the real run the tracked apex vertex stays on the axis, so the
correction is invisible there: apex l2 0.10102577175948554 against the
R_max l2 0.10102577175913009. The secondary score would matter for a
run whose apex vertex drifts. Not measured: what the old `cos` reference
would have read on the Legendre run (the frames are not stored; from the
two numbers above the difference is below 1e-11).

## 3. The pin test (task 3)

`TestOscillationBaseline3D` (slow): `diagnose_box_shift.cmd_fullrun`
runs the shipped runner into a temporary directory, once per shape, and
compares `l2_error_normalized`, `tail_growth`, `R_max_peak`,
`linf_error_normalized`, `summary` (and the apex l2 on the new shape)
with the baseline at rtol 1e-7, the frame and interface counts exactly,
the recorded method configuration against the baseline's methods block
(axes missing from the older block read as their defaults), the shape
recorded in `score.json` and `methods.json`, and mass drift below 1e-12.

Why 1e-7. Above: the machine difference of the old shape (5.7e-10 in
l2, 2.1e-9 in tail) and the response of this run to a 1e-15 shift of
the free vertices (1.3e-9, lane T's yardstick in `debugging_plan.md`).
Below: every method change measured on either shape (the smallest in
one key is `projection_every=2` on the new shape, 6.7e-3 relative in l2,
with the tail tripled; `csf_dual` moves the tail by 1.0e-2).
Cost: about 4.5 min per shape in the slow battery.

## 4. Re-judged arms on the new pin (task 4)

Each arm is `PRESETS['oscillating_droplet_3D'].replace(...)`, scored by
the shipped runner through `diagnose_lane_d_arms.py run --dim 3 --arm
NAME` (default shape = `legendre`), one fresh process per arm, at most 7
at once. Refinement 2/2, 475 vertices, `box_shift='move_all'`. l2 and
linf against the single-fluid Rayleigh-Lamb envelope (Miller-Scriven
frequency 16.5145, Lamb rate 31.25), normalised by eps R0. Quarter
means: mean of (R_max - envelope) / (eps R0) over the four quarters of
the horizon. `score.json`, `methods.json`, `laneD.json` and the log of
each arm are under
`/home/stefan_endres/scratch/ddgclib-lanes-6/laneE/arms/3d_<arm>/results/`.

| arm | replace | l2 | tail | linf | R_max peak | KE max [J] | quarter means | flip rule (pin 0.10103 / 0.15008) |
|---|---|---|---|---|---|---|---|---|
| `base` (the pin) | `{}` | 0.10102577175913009 | 0.1500827821684199 | 0.18486 | 0.010552 | 7.2936e-08 | +0.102, +0.117, -0.044, -0.081 | |
| `pij_simplex` | `edge_area_source='p_ij_simplex'` | 0.18994813269364044 | 0.2153162498368412 | 0.28520 | 0.010522 | 5.4166e-08 | +0.058, -0.032, -0.232, -0.280 | worse on both |
| `csf_dual` | `curvature_path='csf_dual'` | 0.14592803729895854 | 0.1516300739332938 | 0.25486 | 0.010543 | 6.9606e-08 | +0.090, +0.025, -0.208, -0.145 | worse on both |
| `p2` | `projection_every=2` | 0.10170586990097823 | 0.4527436474565017 | 0.15324 | 0.010538 | 5.5727e-08 | +0.081, +0.143, +0.098, -0.020 | worse on both (l2 by 0.7 %) |
| `p5` | `projection_every=5` | 0.0830251291623092 | 0.5049036360556823 | 0.12030 | 0.010529 | 5.1351e-08 | +0.064, +0.105, +0.022, -0.092 | l2 better (-18 %), tail worse (3.4 x): no flip |
| `noredis` | `redistribute_mass=False` | 0.3754160200469402 | 0.015112334956078319 | 0.74633 | 0.010500 | 1.9900e-06 | -0.515, -0.376, -0.284, -0.139 | tail better, l2 worse: no flip |
| `pij_simplex_noredis` | both | 0.40937641996235 | 0.009777763127478648 | 0.73824 | 0.010500 | 1.9367e-06 | -0.514, -0.439, -0.334, -0.214 | tail better, l2 worse: no flip |
| `delaunay` (control, preset `..._3D_delaunay`) | `connectivity='delaunay'` | 1.5965356178174008 | 0.3588777054015333 | 2.56137 | 0.011543 | 8.1580e-06 | -0.061, +1.074, +1.851, +2.173 | worse on both |
| `remap` | `connectivity='delaunay', remap='conservative'` | 2.04919391868207 | 0.258924744269898 | 2.83473 | 0.011675 | 6.7466e-08 | +0.425, +1.662, +2.433, +2.775 | worse on both |
| `remap_pij_simplex` | remap + `p_ij_simplex` | 1.9348838701381266 | 0.3134424874237516 | 2.77809 | 0.011645 | 5.2534e-08 | +0.378, +1.528, +2.279, +2.663 | worse on both |
| `remap_p2` | remap + `projection_every=2` | 1.3141178471726498 | 0.798145562411757 | 1.95501 | 0.011233 | 4.5719e-08 | +0.293, +0.935, +1.534, +1.868 | worse on both |
| `remap_p5` | remap + `projection_every=5` | 1.316960049496691 | 0.9086757933545188 | 1.98122 | 0.011246 | 4.8848e-08 | +0.264, +0.890, +1.558, +1.883 | worse on both |

The interface flag count is 98 throughout in every arm, mass drift is
at most 8.1e-14 (1.1e-16 without redistribution), 0 clamp put-backs.

Confirmed rather than assumed: lane D's `legendre_pij_simplex`
(0.18994813269364044 / 0.2153162498368412), `legendre_p2`
(0.10170586990097823 / 0.4527436474565017), `legendre_noredis`
(0.3754160200469402 / 0.015112334956078319) and
`legendre_pij_simplex_noredis` (0.40937641996235 /
0.009777763127478648) are reproduced to the bit by the plain arms on
the new default.

Against the old shape (lane D's table, same arms on `cos`):

| arm | old shape l2 / tail (pin 0.24811 / 0.08417) | new shape l2 / tail (pin 0.10103 / 0.15008) | verdict changed? |
|---|---|---|---|
| `pij_simplex` | 0.28653 / 0.08825 | 0.18995 / 0.21532 | no (worse on both) |
| `csf_dual` | 0.27849 / 0.08568 | 0.14593 / 0.15163 | no |
| `p2` | 0.28898 / 0.21087 | 0.10171 / 0.45274 | no |
| `p5` | 0.42309 / 0.42216 | 0.08303 / 0.50490 | l2 changes sign (worse -> better); still no flip on the tail |
| `noredis` | 0.26658 / 0.01013 | 0.37542 / 0.01511 | no (tail only) |
| `delaunay` | 1.52911 / 0.45945 | 1.59654 / 0.35888 | no |
| `remap` | 1.87331 / 0.25332 | 2.04919 / 0.25892 | no |
| `remap_p2` / `remap_p5` | 1.21276 / 0.82873, 1.21219 / 0.95710 | 1.31412 / 0.79815, 1.31696 / 0.90868 | no |

Reading of `p5`. On the old shape the cadence inflated late (second-half
quarter means +0.46 / +0.49); on the mode it removes most of the error
of the third quarter (+0.022 against -0.044) and leaves the fourth
(-0.092 against -0.081), with linf 0.120 against 0.185. The KE tail
ratio is 0.505 against 0.150: the KE decays more slowly in the second
half. In 2D the same pattern (better l2, higher tail) is what the exact
two-fluid reference supports; in 3D there is no two-fluid reference, so
whether this tail is physics or an artefact is NOT known. By the flip
rule the arm is not adopted. Lane D's DO-NOT "do not use
projection_every > 1 in 3D for the droplet ... gains nothing on the mode
itself" was measured at cadence 2 only and is narrowed below.

## 5. Measured DO-NOTs

- Do not compare a 3D droplet number with a pin without checking
  `perturbation` in its `score.json` / `methods.json`: every 3D droplet
  number recorded before 2026-12-04 is the shape `cos` unless it says
  `legendre`.
- Do not re-run a lane B, J, M, Q or D reproduction command for the 3D
  full run without `--perturbation cos` (the drivers of J, M, Q, O, T
  pass it themselves; `fullrun` and `diagnose_lane_d_arms.py run` need
  the option).
- Do not expect the exact faces, `csf_dual`, per-step Delaunay or the
  3D conservative remap to pass on the mode: all are worse on both
  channels, as on the old shape (the remap 2.05, cadence 2 / 5 on it
  1.31 / 1.32).
- Do not adopt `projection_every=5` in 3D on its l2 alone (0.0830): the
  tail ratio is 3.4 times the pin's and no 3D reference exists to judge
  it. Cadence 2 gains nothing (0.1017, tail 0.453).
- Do not read the 3D tail ratios of the two shapes against each other:
  the old shape's head contains the breathing KE (KE max 1.74e-6 J
  against 7.29e-8 J), which lowers its ratio; absolute tail KE is
  1.47e-7 J (old) against 1.09e-8 J (new), lane D.

## 6. Reproducibility (rule 8)

Fresh processes on this machine, all equal to the bit within each group:

| run | processes | l2 / tail / R_max_peak |
|---|---|---|
| 3D default (`legendre`) | 3: the `base` arm, `diagnose_box_shift.py fullrun --runner 3d` (the baseline file), lane D's `legendre` arm of 2026-12-03 (two more processes there) | 0.10102577175913009 / 0.1500827821684199 / 0.010552403800366223 |
| 3D `--perturbation cos` | 2: `base --perturbation cos`, `fullrun --runner 3d --perturbation cos`; equal to lane D's `base` of 2026-12-03 | 0.24811443122046267 / 0.08417379610321848 / 0.010790237633926624 |
| 3D `p5` | 2 | 0.0830251291623092 / 0.5049036360556823 / 0.010529492092611371 |
| 2D `base` (unchanged to the bit) | 1; equal to lane D's 2D `base` of 2026-12-03 | 0.17439096487275688 / 0.9998871416222583 (two-fluid l2 0.18420) |

The other arms of section 4 were run once; the four that lane D had
measured as `legendre_*` arms reproduce its values to the bit.

## 7. Known limits

- One mesh (refinement 2/2). No refinement study of the Legendre shape.
- The new pin is from one machine; the dev PC value is not known.
- The remaining error on the mode (+0.10 early, -0.08 late) is not
  separated into lane G's discrete shape mode and the over-decay.
- No 3D two-fluid reference: the tail of `projection_every=5` cannot be
  judged, and the single-fluid Lamb rate is the only 3D reference.
- The legendre run takes 711 steps (dt 2.252e-4) against 872 on the old
  shape: the CFL step follows the smallest edge of the perturbed mesh.
  The horizon t_end = 0.16 s is the same.
- Cadences other than 2 and 5, and combinations with `p5`, were not
  run (the brief names single axes).
- The drivers pinned to `cos` (lanes J, M, O, Q, T) were not re-run
  after the edit; the change is one keyword that selects the shape they
  used before, and the shape itself is verified through the runner
  (section 6). `test_determinism.py` imports the lane T driver and
  passes in the fast suite.

## 8. How to reproduce

From the repo root, `PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python`,
`D=cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py`,
`O=/home/stefan_endres/scratch/ddgclib-lanes-6/laneE` (any directory):

    $PY $D run --dim 3 --arm base --out $O/arms                      # 247 s; the new pin
    $PY $D run --dim 3 --arm base --perturbation cos --out $O/arms   # 302 s; the old pin on this machine
    $PY $D run --dim 3 --arm p5 --out $O/arms                        # any arm of section 4
    $PY $D run --dim 2 --arm base --out $O/arms                      # 2D unchanged
    $PY $D table --out $O/arms                                       # the table
    # the baseline files as written (policy 'dual_only', the preset's label)
    $PY cases_dynamic/oscillating_droplet/diagnose_box_shift.py fullrun --runner 3d --no-anim --out $O/final
    $PY cases_dynamic/oscillating_droplet/diagnose_box_shift.py fullrun --runner 3d --no-anim --perturbation cos --out $O/final
    # the runner itself (writes into the case directory)
    $PY cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py
    $PY cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py --perturbation cos
    # tests
    $PY -m pytest ddgclib/tests/test_oscillation_score_3d.py ddgclib/tests/test_case_oscillating_droplet.py -q -m "not slow" -p no:cacheprovider
    $PY -m pytest ddgclib/tests/test_case_oscillating_droplet.py -q -m slow -k TestOscillationBaseline3D -p no:cacheprovider

At most 8 processes at once; one fresh process per arm.

## 9. Battery

Run on the workstation after the last code change (the documentation
edits that followed touch no test input).

| suite | before the lane (BASELINE of the workflow) | after |
|---|---|---|
| fast, `pytest ddgclib/tests -q -m "not slow" -p no:cacheprovider` | 1353 passed, 1 skipped, 43 deselected, 2 xfailed | 1358 passed, 1 skipped, 45 deselected, 2 xfailed (161 s): +4 `TestApexScoreShape`, +1 `test_default_shape_is_the_mode_of_the_dimension` |
| slow, `pytest ddgclib/tests -q -m slow -p no:cacheprovider` | 1 failed, 41 passed, 1356 deselected, 1 xfailed | 1 failed, 43 passed, 1361 deselected, 1 xfailed (1730 s): +2 `TestOscillationBaseline3D` (231 s for `legendre`, 285 s for `cos`). The failure is the known (b), `test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column`, with the identical value 0.15269571220608844 against the pin 0.15305813130485327; not touched by this lane (lane H owns it) |
| hyperct, `pytest hyperct/tests -k "not benchmark" -q -p no:cacheprovider` (not modified) | 363 passed, 15 skipped, 50 deselected, 6 xfailed | the same (8 s) |

The two baseline tests pass inside the battery process (after 30 other
slow tests), i.e. not only in a fresh process.

Not done in this lane: the kept outputs of the case directory
(`results_3d/score.json`, `methods.json`, snapshots, `fig/
oscillating_droplet_3D_*`) still hold the last run of the old shape
under the unsuffixed names. A plain
`python cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py`
refreshes them (about 5 min plus the animation); every probe run of the
lane wrote to scratch only.
