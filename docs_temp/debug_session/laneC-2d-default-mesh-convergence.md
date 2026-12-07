# laneC (December): mesh convergence of the 2D droplet default, the fast mirror moved to a representative mesh

Date: 2026-12-05 / 06, the owner's workstation (AMD Ryzen 9 7950X, conda
env `ddg`: Python 3.13, the live hyperct tree). HEAD before the lane:
ddgclib `c617066` (lane K), hyperct `9b7fa00` (not touched). Not to be
confused with the July lane C (`laneC-two-fluid-reference.md`), whose
two-fluid reference this lane scores against.

The lane was run by two implementers. The first was cut off on
2026-12-06 at about 01:20 before it wrote a log; its queued runs finished
on their own. The second (this log) read its diff, re-ran 15 of its runs
in fresh processes (one or more per family, every run made before the
last edit of the runner path: all equal to the bit in l2 against both
references, section 10), added the 5/5 runs at half the time step and the
stability probe, and wrote the documentation. Every number is the value
of one fresh process per arm, at most 8 solver processes at once.

Brief (the owner's decisions of 2026-12-05): run the default
`PRESETS['oscillating_droplet_2D']` (delaunay + conservative remap,
`projection_every=2` since lane T) at 5/5, score 2/2 to 5/5 against both
references, separate the refinement-dependent over-decay one factor at a
time at a fixed physical dt (projection cadence, remap, outer wall), state
an order of convergence or say that there is none; move the fast pinned
mirror of the default to a configuration that represents the shipped 3/3
run; carry three small items from the lane T review.

Notation: "N/M" is outer refinement N / droplet refinement M. Errors are
in units of eps R0. "l2" is the case's `l2_error_normalized` against the
Rayleigh-Lamb reference, "l2 two-fluid" the same against lane C's
two-fluid reference; "late error" is the mean signed apex error over the
last quarter of the frames (positive = the droplet decays too slowly).
Arms are `replace` keywords on `oscillating_droplet_2D_projection1`, so
`p2` IS the default preset and `base` the previous default.

## 0. Verdict

- **5/5 cannot be run with the runner's time step.** Every arm loses the
  solution within 24 steps (default: l2 3.61, KE 5.2e3 times the free
  energy of the perturbation). The cause is the explicit viscous step in
  the droplet, not a method of the preset: the runner's step has an
  acoustic and a capillary term and no viscous one, and `nu_d dt /
  dx^2` on the shortest droplet edge is 0.08 / 0.10 / 0.61 / 1.39 at 2/2
  to 5/5; the measured limit is between 0.77 and 0.92 (section 3). At
  half the step the 5/5 run is stable over the full horizon.
- **The default at the fixed step 1.4094e-05 s on 2/2, 3/3, 4/4, 5/5**
  (section 2): l2 0.15275 / 0.03896 / 0.03309 / **0.04804**; l2 two-fluid
  0.14116 / 0.02315 / 0.03957 / **0.05707**; late error +0.2170 / +0.0295
  / -0.0611 / **-0.0850**. The l2 against both references RISES again at
  5/5: the default does not converge to either reference.
- **What it does converge to.** The signed late error moves in one
  direction with shrinking steps, -0.1875, -0.0906, -0.0239 (ratios 2.07
  and 3.79): on these four meshes it behaves like a sequence with a limit
  near -0.09 of eps R0 (Aitken value -0.094), an over-decay against both
  references, not zero. The two ratios are a first-order and a
  second-order value, so I state NO order of convergence; three
  differences do not carry one. The previous default shows the same
  pattern around another limit: -0.0267 / -0.2826 / -0.4055 / -0.4330
  (steps -0.2559, -0.1229, -0.0275; Aitken -0.441), l2 0.0547 / 0.1736 /
  0.2655 / 0.2854.
- **Which factor carries the trend: none of the three that were asked
  for** (section 4). The time step: under 1 % in l2 over a factor 30.
  The cadence: 2, 3, 5 and 10 shift by the same -0.090 to -0.091 from 3/3
  to 4/4. The remap: `dual_only` + cadence 2 has the steps -0.173,
  -0.087, -0.023. The wall: a box of twice the size at the same spacing
  changes l2 by at most 1.2 % and the late error by at most 0.001. The
  trend follows the mesh spacing itself, in the droplet and in the outer
  fluid separately (refining the outer mesh alone moves the late error by
  -0.015 to -0.048 per level at droplet refinement 3 and 4), in every family alike.
  What the limit of -0.09 is made of (the discretisation, or the
  references being linear in eps = 0.05 and incompressible) is NOT
  separated by this lane.
- **No cadence candidate** (section 6): cadence 3, 5 and 10 are worse
  than 2 at 3/3 against both references and fail the gate at 2/2. No
  preset, pin or baseline of a full run changed.
- **Fast mirror** (section 7): moved from 2/2 on the full horizon (l2
  0.15305, 3.9 times the shipped 3/3 value, the two presets in reversed
  order) to outer 2 / droplet 3 on the first half of the horizon: l2
  0.03170 (0.91 of the 3/3 value on the same horizon), late error
  +0.0475 (3/3: +0.0515), the previous default worse by 1.77 as at 3/3
  (1.68). Wall 5.7 s -> 19.0 s.
- **Carried items** (section 8): done.

## 1. What changed and where

No library file changed (`ddgclib/`, `hyperct/`): no method, no preset,
no axis value. The dynCA runners cannot move.

| file | change |
|---|---|
| `cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py` | `main(dt=None)`: a fixed time step in place of the runner's (refused above it), recorded as `dt_override` in `score.json`; `methods.json` `extra` gains `dt_cfl` and `L_domain`; the new summary key is printed. The default call computes the same step and writes the same old keys (the slow baseline tests pass at rtol 1e-7). |
| `cases_dynamic/oscillating_droplet/src/_metrics.py` | `add_two_fluid_ke_gate` writes the NEW key `summary_two_fluid_gate` (section 8). `summary` is unchanged. |
| `cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py` | arm `p10` (`projection_every=10`); `run --dim 2` takes `--dt DT` (fixed step), `--refine-outer M` (the outer mesh alone) and `--box B` (the wall at B * 5 R0, the outer refinement raised by log2 B so the outer spacing is kept); `laneD.json` records `box`, `dt_override` and the actual refinement pair. Run directories get the suffixes `_o<M>`, `_box<B>`, `_dt`. |
| `cases_dynamic/oscillating_droplet/diagnose_lane_c_convergence.py` | NEW. `table` / `order` / `flip` read the arm directories (no run of their own); `stability` runs the first steps of the default on N/N with a scaled time step and scaled viscosities (section 3). |
| `cases_dynamic/oscillating_droplet/diagnose_lane_t_gate.py` | `--pin` defaults to `p2` (the default preset since lane T) instead of `base`; docstring says how to reproduce the lane T tables (`--pin base`). |
| `cases_dynamic/diagnose_determinism.py`, `oscillating_droplet/diagnose_box_shift.py`, `oscillating_droplet/diagnose_curvature_path.py`, `Hagen_Poiseuile/diagnose_frozen_set.py` | repointed to `oscillating_droplet_2D_projection1` where their logged numbers belong to it (section 8). |
| `ddgclib/tests/test_case_oscillating_droplet.py` | `TestOscillationEnvelopeRegression2D._score(refine=, horizon=)` and the key `late_mean_error`; `test_shortened_run_metrics_default` moved from 2/2 to 2/3 on the first half of the horizon with new bounds (section 7); `TestOscillationBaseline2D.test_default_projection_every_2` (slow) also asserts the two summary keys. |
| `ddgclib/tests/test_case_oscillating_droplet_two_fluid.py` | `TestTwoFluidKEGate`: assertions on `summary_two_fluid_gate` (the reference, the pump, late growth). |

## 2. The diagonal meshes with the runner's time step

`diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine N`, the shipped
runner on the default preset. 2/2 to 4/4 reproduce lane T's values to the
bit.

| mesh | dt | steps | l2 | l2 two-fluid | quarter means | against the two-fluid reference | tail deviation | KE max / E0 | late growth (reference) | mass drift |
|---|---|---|---|---|---|---|---|---|---|---|
| 2/2 | 4.2856e-04 | 267 | 0.15304577901840444 | 0.1415077244872812 | +0.0247 +0.1043 +0.1853 +0.2163 | +0.0177 +0.0806 +0.1624 +0.2142 | -0.3997918391146644 | 0.20994 | 0.8560 (1.1354) | 5.0e-15 |
| 3/3 | 6.2167e-05 | 1839 | 0.03884136316899254 | 0.023062128950394195 | +0.0118 +0.0456 +0.0521 +0.0289 | +0.0051 +0.0220 +0.0293 +0.0269 | -0.16957795866577374 | 0.19436 | 1.0781 (1.1356) | 1.2e-14 |
| 4/4 | 6.3598e-05 | 1798 | 0.03325906484992221 | 0.03974240475154089 | +0.0019 +0.0030 -0.0186 -0.0616 | -0.0047 -0.0205 -0.0415 -0.0638 | -0.09943009844237027 | 0.19710 | 1.1016 (1.1368) | 1.2e-14 |
| 5/5 | 2.8188e-05 | 4055 | 3.6051821714052212 | 3.6194159052227146 | -1.288 -3.479 -4.294 -4.362 | -1.295 -3.503 -4.317 -4.365 | -0.9541716621253997 | 5167.1 | 0.0527 (1.1402) | 1.7e-13 |

Cost, one process each: 2/2 9 s, 3/3 154 s, 4/4 600 s (590 s in the
re-run), 5/5 6259 s with 9 processes at once.

The 5/5 row is not a discretisation result: the run is unstable from the
first steps (section 3). The same four meshes at one time step that is
stable on all of them, dt = 1.4093910941254026e-05 s (half the runner's
step of 5/5; 8109 steps):

| mesh | arm | l2 | l2 two-fluid | quarter means | against the two-fluid reference | tail deviation | KE max / E0 | late growth (reference 1.1403) | mass drift | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 2/2 | `p2` | 0.15275154723108778 | 0.1411613024996059 | +0.0235 +0.1027 +0.1849 +0.2170 | +0.0168 +0.0791 +0.1619 +0.2146 | -0.40674732668748403 | 0.20950 | 0.8606 | 8.8e-15 | (stopped for a while) |
| 3/3 | `p2` | 0.03896418939181523 | 0.023149204234564687 | +0.0119 +0.0456 +0.0524 +0.0295 | +0.0052 +0.0221 +0.0294 +0.0271 | -0.17036578627375032 | 0.19435 | 1.0813 | 1.7e-14 | 623 |
| 4/4 | `p2` | 0.033094565126810006 | 0.03956995981044714 | +0.0019 +0.0031 -0.0182 -0.0611 | -0.0047 -0.0204 -0.0412 -0.0635 | -0.0996840392227698 | 0.19708 | 1.1046 | 9.6e-14 | 2439 |
| **5/5** | `p2` | **0.04803986769445109** | **0.05707160073190242** | -0.0061 -0.0128 -0.0382 -0.0850 | -0.0128 -0.0363 -0.0612 -0.0874 | -0.12172680589305163 | 0.19433 | 1.0900 | 5.3e-13 | 10482 |
| 2/2 | `base` | 0.05473541311855521 | 0.03868726868460882 | +0.0237 +0.0787 +0.0557 -0.0267 | +0.0171 +0.0551 +0.0326 -0.0291 | -0.44046554295269635 | 0.24167 | 0.7236 | 2.4e-14 | 184 |
| 3/3 | `base` | 0.17360556384522358 | 0.1835141763844014 | -0.0070 -0.0743 -0.1821 -0.2826 | -0.0136 -0.0979 -0.2051 -0.2850 | -0.40644734948321926 | 0.14189 | 0.9017 | 3.6e-14 | 624 |
| 4/4 | `base` | 0.2655426512880597 | 0.2768802276255411 | -0.0332 -0.1606 -0.2959 -0.4055 | -0.0398 -0.1842 -0.3190 -0.4079 | -0.40199543002265126 | 0.14218 | 0.9137 | 1.0e-13 | 2393 |
| 5/5 | `base` | 0.28543308505888254 | 0.29690768501927467 | -0.0419 -0.1780 -0.3185 -0.4330 | -0.0486 -0.2016 -0.3416 -0.4354 | -0.4038398994030149 | 0.14305 | 0.8966 | 8.9e-13 | 10401 |
| 4/4 | `p5` | 0.03072613410358548 | 0.03603036205542477 | +0.0042 +0.0076 -0.0140 -0.0566 | -0.0024 -0.0159 -0.0370 -0.0590 | -0.09661245915886807 | 0.19840 | 1.1033 | 4.3e-14 | 2498 |
| 5/5 | `p5` | 0.04629232928051048 | 0.054927305922625354 | -0.0041 -0.0095 -0.0359 -0.0827 | -0.0107 -0.0331 -0.0590 -0.0851 | -0.11990318509890519 | 0.19510 | 1.0872 | 1.2e-13 | 10556 |
| 4/4 | `p2_dual_only` | 0.03994010158896207 | 0.04811758997568913 | -0.0034 -0.0050 -0.0285 -0.0724 | -0.0100 -0.0286 -0.0515 -0.0748 | -0.10040546139442352 | 0.19788 | 1.1047 | 1.4e-14 | 1469 |
| 5/5 | `p2_dual_only` | 0.05538805010348955 | 0.06513522478660147 | -0.0114 -0.0203 -0.0472 -0.0956 | -0.0181 -0.0439 -0.0702 -0.0980 | -0.11822755370271443 | 0.19951 | 1.0933 | 3.2e-14 | 6043 |

Gate channels of the default: the energy bound holds on every mesh (KE
max 0.19 to 0.21 of E0); the tail deviation from the two-fluid KE shape
goes -0.407 / -0.170 / -0.100 / -0.122 (closer to the reference with
refinement up to 4/4, slightly further at 5/5); the late growth is
checked against the reference only on the 2x horizon, which was not run
here. Mass drift stays below 1e-12. The interface keeps its 16 / 32 / 64
/ 128 flagged vertices over every stable run of this section.

## 3. 5/5 with the runner's time step is unstable: the explicit viscous limit

The runner's step is `min(0.25 dx_min / c_s, 0.5 sqrt(rho_d dx_min^3 /
gamma))` on the shortest edge of the initial mesh; on all four meshes the
acoustic term decides. It has no viscous term. The droplet is the viscous
phase (nu_d = mu_d / rho_d = 6.25e-4 m^2/s, nu_o = 1.0e-4), and its
shortest edge shrinks faster than the mesh spacing halves:

| mesh | vertices | interface vertices | shortest edge (phase) | shortest droplet edge | runner's dt | steps | c dt / dx_min | nu_d dt / dx_droplet^2 |
|---|---|---|---|---|---|---|---|---|
| 2/2 | 97 | 16 | 1.7143e-03 (interface) | 1.8215e-03 | 4.2856e-04 | 267 | 0.25 | 0.081 |
| 3/3 | 317 | 32 | 2.4867e-04 (outer) | 6.3194e-04 | 6.2167e-05 | 1839 | 0.25 | 0.097 |
| 4/4 | 1133 | 64 | 2.5439e-04 (droplet) | 2.5439e-04 | 6.3598e-05 | 1798 | 0.25 | 0.614 |
| 5/5 | 4285 | 128 | 1.1275e-04 (droplet) | 1.1275e-04 | 2.8188e-05 | 4055 | 0.25 | 1.386 |

At 5/5 every arm run with the runner's step loses the solution within
the first 24 steps (t < 7.1e-4 s; the KE maximum of the default is at
t = 1.16e-3 s):

| arm at 5/5, runner's dt | l2 | l2 two-fluid | KE max / E0 | note |
|---|---|---|---|---|
| `p2` (the default) | 3.6051821714052212 | 3.6194159052227146 | 5167 | |
| `base` | 10.252003232050257 | 10.262465663843361 | 2.07e9 | |
| `p3` | 53.65186198010671 | 53.64055798418422 | 3.61e9 | |
| `p5` | 3.829039871069102 | 3.8338171622510795 | 3.35e6 | |
| `p10` | 84.13583914488963 | 84.12944160276865 | 8.36e8 | |
| `p2_dual_only` | | | | NaN positions, `ValueError: cannot convert float NaN to integer` in the vertex merge |

These six runs cost 6259 to 6552 s each (9 processes at once).

The probe `diagnose_lane_c_convergence.py stability` separates the two
limits of the explicit step: the first steps of the default with the
runner's step times `--dt-factor` and both viscosities times
`--mu-factor`, stopped at the first KE above the free energy of the
perturbation E0 (the energy bound of the lane T gate):

| mesh | dt factor | mu factor | c dt / dx_min | nu_d dt / dx_droplet^2 | result |
|---|---|---|---|---|---|
| 5/5 | 1 | 1 | 0.250 | 1.386 | UNSTABLE: KE / E0 1.4e-3 at step 12, 7.5e3 at step 24 |
| 5/5 | 1 | 0.5 | 0.250 | 0.693 | stable over 120 steps (KE / E0 6.7e-3, smooth) |
| 4/4 | 2 | 1 | 0.500 | 1.228 | UNSTABLE by step 24 (KE / E0 496) |
| 4/4 | 2 | 0.5 | 0.500 | 0.614 | stable over 240 steps |
| 4/4 | 1.5 | 1 | 0.375 | 0.921 | UNSTABLE by step 48 (KE / E0 4.35) |
| 4/4 | 1.25 | 1 | 0.313 | 0.768 | stable over 480 steps |
| 3/3 | 2 | 1 | 0.500 | 0.195 | stable over 240 steps |
| 3/3 | 4 | 1 | 1.000 | 0.389 | stable over 240 steps |
| 2/2 | 4 | 1 | 1.000 | 0.323 | stable over 60 steps |

At the same time step and the same acoustic number, halving the
viscosities alone makes the 5/5 and the 4/4 run stable; an acoustic
number of 1.0 is stable where the viscous number is small. So the 5/5
failure is the stability limit of the explicit viscous step in the
droplet, between 0.77 and 0.92 in `nu_d dt / dx^2` on the shortest
droplet edge (short probes; a full horizon may sit lower). It is not a
property of the cadence, the remap or the default preset: the runner's
step formula stops being sufficient between 4/4 (0.61) and 5/5 (1.39).

The 5/5 runs of sections 2, 4 and 5 therefore use half the runner's step,
dt = 1.4093910941254026e-05 s (viscous number 0.693, 8109 steps), and the
coarser meshes were run at the same dt beside them.

## 4. One factor at a time

Every arm is `oscillating_droplet_2D_projection1.replace(...)` through
the shipped runner. "Fixed dt" in this section is 2.818782188250805e-05 s
(the runner's step of 5/5, stable on 2/2 to 4/4) unless the 5/5 column is
involved, which is at 1.4093910941254026e-05 s. Entries are l2 / late
error.

**The time step is not a factor.** The default on one mesh at three
steps:

| mesh | runner's dt | 2.8188e-05 | 1.4094e-05 |
|---|---|---|---|
| 2/2 | 0.15304577901840444 / +0.2163 (4.2856e-04) | 0.15276032003817433 / +0.2170 | 0.15275154723108778 / +0.2170 |
| 3/3 | 0.03884136316899254 / +0.0289 (6.2167e-05) | 0.038939132420627486 / +0.0294 | 0.03896418939181523 / +0.0295 |
| 4/4 | 0.03325906484992221 / -0.0616 (6.3598e-05) | 0.03313956895718166 / -0.0612 | 0.033094565126810006 / -0.0611 |

At 2/2 a factor 30 in dt moves l2 by 0.2 %. The previous default is as
insensitive (3/3: 0.17439 / 0.17370 / 0.17361), so its over-decay does
not scale with the number of projections per unit time either.

**(a) The redistribution on the projected steps (cadence).**

| mesh | `base` (every step) | `p2` (default) | `p3` | `p5` | `p10` |
|---|---|---|---|---|---|
| 2/2 | 0.05472873465830684 / -0.0268 | 0.15276032003817433 / +0.2170 | 0.15027154993157507 / +0.2121 | 0.14866223617782506 / +0.2097 | 0.14767413633146073 / +0.2086 |
| 3/3 | 0.1736990163027839 / -0.2827 | 0.038939132420627486 / +0.0294 | 0.041159181085480785 / +0.0324 | 0.042306427485386225 / +0.0339 | 0.04295088666781472 / +0.0347 |
| 4/4 | 0.2656432160006011 / -0.4056 | 0.03313956895718166 / -0.0612 | 0.03162725628887438 / -0.0584 | 0.030763773967967863 / -0.0566 | 0.030327561709868417 / -0.0557 |
| 5/5 (1.4094e-05) | 0.28543308505888254 / -0.4330 | 0.04803986769445109 / -0.0850 | not run | 0.04629232928051048 / -0.0827 | not run |
| step 3/3 -> 4/4 in the late error | -0.1229 | -0.0906 | -0.0908 | -0.0905 | -0.0904 |
| step 4/4 -> 5/5 (1.4094e-05) | -0.0275 | -0.0239 | | -0.0261 | |

Projecting five times less often (10 against 2) moves the late error by
+0.005 at 4/4; the refinement moves it by -0.090 at every cadence from 2
to 10. The refinement-dependent part does not scale with the number of
projections. (With the runner's step the same table reads 0.14793 /
0.04285 / 0.03044 for `p10` and is in section 6.)

**(b) The conservative remap** (`p2_dual_only`: frozen connectivity, no
remap, cadence 2, against `p2`: Delaunay + remap):

| mesh | `p2` | `p2_dual_only` |
|---|---|---|
| 2/2 | 0.15276032003817433 / +0.2170 | 0.13489364971507736 / +0.1882 |
| 3/3 | 0.038939132420627486 / +0.0294 | 0.028840875544351566 / +0.0151 |
| 4/4 | 0.03313956895718166 / -0.0612 | 0.03998517776385223 / -0.0724 |
| 5/5 (1.4094e-05) | 0.04803986769445109 / -0.0850 | 0.05538805010348955 / -0.0956 |
| steps of the late error | -0.1875, -0.0906, -0.0239 | -0.1731, -0.0875, -0.0232 |

Without any reconnection and remap the late error takes the same steps;
the remap arm sits +0.011 to +0.029 above it on every mesh. The trend is
not the remap's. (`dual_only` + cadence 2 is better at 3/3 only, by the
position of the zero crossing; at 4/4 and 5/5 the default is better
against both references.)

**(c) The outer wall at 5 R0.** The setup allows a larger box:
`droplet_in_box` takes `L_domain`, and one more outer refinement level
keeps the outer spacing (`--box 2`: wall at 10 R0, outer refinement
raised by one, the droplet mesh unchanged; 201 against 97 and 717
against 317 vertices).

| droplet mesh | arm | wall at 5 R0 | wall at 10 R0, same spacing |
|---|---|---|---|
| 2 | `p2` | 0.15276032003817433 / +0.2170 | 0.15252805687487167 / +0.2164 |
| 2 | `base` | 0.05472873465830684 / -0.0268 | 0.05442967439967404 / -0.0283 |
| 3 | `p2` | 0.038939132420627486 / +0.0294 | 0.038483429616748326 / +0.0283 |
| 3 | `base` | 0.1736990163027839 / -0.2827 | 0.17412827349409396 / -0.2833 |

l2 two-fluid of the default: 0.14117 -> 0.14093 and 0.02312 -> 0.02257.
Doubling the box changes l2 by at most 1.2 % and the late error by at
most 0.0015. The wall is not the factor. Not run at droplet refinement 4
(the 3/3 and 4/4 shift it would have to explain is -0.09).

**(d) What does carry it: the spacing, in the droplet and in the outer
fluid separately.** The default at the fixed dt on meshes with different
outer and droplet refinement (rows: droplet refinement; columns: outer
refinement; l2 / l2 two-fluid / late error):

| droplet \ outer | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| 2 | 0.15276 / 0.14117 / +0.2170 | 0.20603 / 0.21952 / -0.2761 | 0.25464 / 0.26767 / -0.3525 | 0.02907 / 0.01241 / -0.0069 |
| 3 | 0.04513 / 0.03297 / +0.0563 | 0.03894 / 0.02312 / +0.0294 | 0.03481 / 0.01784 / +0.0173 | 0.01804 / 0.02183 / -0.0311 |
| 4 | 0.00236 / 0.01705 / -0.0000 | 0.01772 / 0.02209 / -0.0312 | 0.03314 / 0.03962 / -0.0612 | 0.04189 / 0.04970 / -0.0762 (its own step 6.8178e-06 s, see below) |

(exact values: `table --out DIR`; the box-2 run of (c) is the cell
"droplet 2, outer 3" at another wall distance and shows that the outer
SPACING, not the outer refinement count, is what matters: it equals the
cell "droplet 2, outer 2".)

- At droplet refinement 3 and 4 a finer outer mesh alone moves the late
  error down: +0.056, +0.029, +0.017, -0.031 and -0.000, -0.031, -0.061,
  -0.076. At droplet 3 it is not converged in the outer spacing (the
  last step, -0.048, is the largest); at droplet 4 the steps are -0.031,
  -0.030, -0.015. The cell "droplet 4, outer 5" (2653 vertices) could not
  be run at the fixed dt: the stitched mesh has one short edge that puts
  the runner's step at 6.817761159097513e-06 s, so it ran at that step
  (16763 steps, 12315 s; l2 0.04189015627866708, two-fluid
  0.04970266550807429). Section 4 shows that the step does not matter at
  this size.
- At a fixed outer mesh a finer droplet moves it down as well: outer 3
  +0.029 -> -0.031, outer 4 +0.017 -> -0.061.
- Droplet refinement 2 (16 interface vertices) is erratic in the outer
  mesh (+0.217, -0.276, -0.353, -0.007): no reading from that row.
- The cell "droplet 4, outer 2" scores l2 0.0023639421755341475 against
  the Rayleigh-Lamb reference with all four quarter means within 0.003.
  That is the zero crossing of the two opposite trends, not a converged
  result: against the two-fluid reference it has 0.017 (quarter means
  -0.010, -0.023, -0.021, -0.002), its KE maximum is 0.132 of E0 against
  0.19 to 0.20 on the diagonal, and both neighbours move away from it.
  Do not read it as the accuracy of the method.

## 5. Order of convergence

Diagonal meshes, the fixed step 1.4093910941254026e-05 s
(`diagnose_lane_c_convergence.py order --out DIR/dt2 --fixed-dt`):

| arm | channel | 2/2 | 3/3 | 4/4 | 5/5 | differences | ratios |
|---|---|---|---|---|---|---|---|
| `p2` | l2 | 0.15275 | 0.03896 | 0.03309 | 0.04804 | -0.11379, -0.00587, +0.01495 | no sign |
| `p2` | l2 two-fluid | 0.14116 | 0.02315 | 0.03957 | 0.05707 | -0.11801, +0.01642, +0.01750 | no sign |
| `p2` | late error | +0.21699 | +0.02948 | -0.06112 | -0.08505 | -0.18751, -0.09060, -0.02392 | 2.07, 3.79 |
| `p2` | late error two-fluid | +0.21459 | +0.02708 | -0.06352 | -0.08744 | -0.18751, -0.09060, -0.02392 | 2.07, 3.79 |
| `base` | l2 | 0.05474 | 0.17361 | 0.26554 | 0.28543 | +0.11887, +0.09194, +0.01989 | 1.29, 4.62 |
| `base` | late error | -0.02667 | -0.28259 | -0.40553 | -0.43299 | -0.25593, -0.12293, -0.02746 | 2.08, 4.48 |

- **Against the references there is no convergence.** The l2 of the
  default has its minimum at 4/4 (Rayleigh-Lamb) or 3/3 (two-fluid) and
  rises at 5/5 against both. The minimum is where the signed error
  changes sign, between 3/3 and 4/4.
- **The signed late error is a monotone sequence with shrinking steps**
  in both families (and in `dual_only` + cadence 2: -0.1731, -0.0875,
  -0.0232). The ratios of consecutive steps are 2.07 and 3.79 (default),
  2.08 and 4.48 (previous default): a first-order value followed by a
  second-order one. That is not an order; with three differences I can
  say that the sequence looks convergent, not at which rate. Aitken's
  extrapolation of the last three values gives -0.094 for the default,
  -0.441 for the previous default and -0.104 for `dual_only` + cadence 2
  (an estimate from a non-constant ratio, unverified by a finer mesh).
- So the plain statement: the default is NOT converging to the
  Rayleigh-Lamb or the two-fluid reference; on 2/2 to 5/5 it approaches a
  state that decays faster than both by about 0.09 of eps R0 in the last
  quarter (l2 about 0.05). The lane T reading "the over-decay grows with
  refinement" holds from 2/2 to 5/5 but the growth is levelling off. The
  pinned 3/3 value 0.0388 is close to the minimum of a sign change, as
  lane T suspected for the old 2/2 value.
- The previous default approaches an over-decay of about -0.44: the gap
  between the two presets, -0.244 / -0.312 / -0.344 / -0.348 on the four
  meshes, is the share of the every-step projection, and it does not
  vanish under refinement or with the time step.

## 6. The flip rule per mesh: no cadence candidate

`diagnose_lane_c_convergence.py flip` applies lane T's rule per mesh
against the default `p2` (lower l2 against both references, the gate on
the scored horizon; the 2x horizon only matters for an arm that passes
1x on every mesh). Runner's time step on 2/2 to 4/4, 1.4094e-05 s at 5/5;
l2 / l2 two-fluid / abs tail deviation:

| mesh | `p2` (pin) | `p3` | `p5` | `p10` |
|---|---|---|---|---|
| 2/2 | 0.15305 / 0.14151 / 0.39979 | 0.15054 / 0.13890 / 0.40311: lower l2, gate FAILS | 0.14890 / 0.13726 / 0.40583: gate FAILS | 0.14793 / 0.13631 / 0.40447: gate FAILS |
| 3/3 | 0.03884 / 0.02306 / 0.16958 | 0.04106 / 0.02538 / 0.17635: l2 HIGHER | 0.04221 / 0.02658 / 0.17974: l2 HIGHER | 0.04285 / 0.02726 / 0.18089: l2 HIGHER |
| 4/4 | 0.03326 / 0.03974 / 0.09943 | 0.03174 / 0.03749 / 0.09676: passes 1x | 0.03088 / 0.03620 / 0.09641: passes 1x | 0.03044 / 0.03547 / 0.09631: passes 1x |
| 5/5 | 0.04804 / 0.05707 / 0.12173 | not run | 0.04629 / 0.05493 / 0.11990: passes 1x | not run |

No cadence dominates cadence 2 on every mesh: all three lose at 3/3 on
both references (by 6 to 18 %) and fail the tail-deviation check at 2/2.
At 4/4 and 5/5 the slower cadences are better by 4 to 11 % in l2, which is
the same sign change again (their late error is 0.003 to 0.006 less
negative). No candidate, no 2x runs, the preset is unchanged. Cadence 3
and 10 were not run at 5/5 (three hours each) because the rule had
already failed on two meshes.

## 7. The fast mirror of the default

`TestOscillationEnvelopeRegression2D::test_shortened_run_metrics_default`
ran the default on the 2/2 mesh over the full horizon. That fixture does
not represent the shipped 3/3 run: its l2 is 3.9 times the 3/3 pin
(0.15305 against 0.03884), and the order of the two presets is reversed
there (the previous default scores 0.05462 at 2/2).

New fixture: outer refinement 2 / droplet refinement 3 (217 vertices, 32
interface vertices as at 3/3, the outer mesh of the 2/2 fixture), first
HALF of the production horizon (362 steps, 123 frames at the production
record cadence, every score restricted to that horizon). Candidates
measured through the test's own `_score` (`refine=`, `horizon=`):

| fixture | preset | l2 | l2 two-fluid | late error | tail deviation | KE max / E0 | wall s |
|---|---|---|---|---|---|---|---|
| 2/2 full (old mirror) | default | 0.15304577901840444 | 0.1415077244872812 | +0.2163 | -0.3997918391146644 | 0.20994 | 5.7 |
| **2/3 half (new mirror)** | default | **0.03170291503677716** | **0.013815054698123332** | **+0.0475** | -0.3902707124544963 | 0.10554 | 19.0 |
| 2/3 half | previous default | 0.05614684815661172 | 0.0733934838534419 | -0.0984 | -0.5561473158683035 | 0.13606 | 18.1 |
| 3/3 half | default | 0.03467151739238824 | 0.016750736315575464 | +0.0515 | -0.3085435856531985 | 0.14064 | 67.3 |
| 3/3 half | previous default | 0.05816892604953239 | 0.07540597076254384 | -0.1017 | -0.5461392365123486 | 0.14198 | 67.7 |
| 2/3 quarter | default | 0.014466078815312188 | 0.005708679576911453 | +0.0248 | -0.4285 | 0.06492 | 9.2 |
| 2/3 quarter | previous default | 0.01175794822183087 | 0.02041212573734937 | -0.0217 | -0.4898 | 0.11404 | 9.0 |
| 2/3 full | default | 0.04496687259859905 | 0.03292183106038904 | +0.0559 | -0.1999 | 0.14022 | 37.1 |
| 3/3 full (the slow pin) | default | 0.03884136316899254 | 0.023062128950394195 | +0.0289 | -0.16957795866577374 | 0.19436 | 136 |

Why 2/3 on half the horizon: its l2 is 0.914 of the 3/3 value on the
same horizon (0.816 of the full-horizon 3/3 pin), the quarter means of
the signed error (+0.002, +0.019, +0.037, +0.048) have the sign and the
size of the 3/3 run's (+0.003, +0.022, +0.041, +0.052), and the previous
default is worse there by the factor 1.77 with the opposite sign (3/3 on
the same horizon: 1.68). A quarter horizon is too short (the previous
default has the lower l2), the full horizon on 2/3 costs twice the time,
3/3 on half the horizon 3.5 times.

Pins old -> new (`test_shortened_run_metrics_default`; headroom about
10 % as before):

| assertion | old (2/2, full horizon) | new (2/3, half horizon) |
|---|---|---|
| l2 | < 0.1680 (measured 0.15304577901840444) | < 0.0349 (measured 0.03170291503677716) |
| l2 two-fluid | < 0.1680 (0.1415077244872812) | < 0.0152 (0.013815054698123332) |
| late error | not asserted | > 0 and < 0.0523 (+0.04745775179788314) |
| KE max / E0 | < 1 (0.20994) | < 1 (0.10554) |
| abs tail deviation | < 0.4367, the previous default's on the fixture (-0.3997918391146644) | < 0.5561, the previous default's on the new fixture (-0.3902707124544963) |

Wall time of the test: 5.7 s before, 19.0 s after (6.7 s and 19.8 s
inside pytest with 8 solver processes running beside it), so the fast
suite grows by about 13 s (about 170 s before). The previous default's
2/2 mirror (`test_shortened_run_metrics`, l2 < 0.0600, tail < 1.004) and
the full-horizon 3/3 pins of the slow battery are unchanged.

## 8. Carried from the lane T review

- **Summary key.** `summary` still carries the old gate term
  `tail_growth - 1` (0.39367430694743244 on the default pin, where l2 is
  0.0388). NEW beside it, `summary_two_fluid_gate` = `max(l2, mass drift,
  ke_max_over_surface_energy - 1, ke_late_growth - 1 where the
  reference's is below 1)`, the excesses clipped at 0: it equals the l2
  of a run that passes the absolute checks of `tail_gate_two_fluid` (the
  check relative to a pin is not in it). On the default pin it is
  0.03884136316899254; for the synthetic pump of the unit test (KE max
  1e4 E0) it is 1e4 - 1. `summary` is untouched and
  `baseline_oscillation.json` was not re-written (so its missing trailing
  newline stays; the key is asserted against the fresh score, not read
  from the baseline).
- **`diagnose_lane_t_gate.py`**: `--pin` default `base` -> `p2`.
- **Diagnose scripts repointed to `oscillating_droplet_2D_projection1`**
  (the preset their logged numbers were measured on):
  `diagnose_box_shift.py envelope` (re-run: l2 0.054618059950225173 /
  tail 0.93731955721224547 for `move_all`, 0.05451425932968184 /
  0.93689037089269334 for `evict`, the lane B log's values; `floors` uses
  the static floor presets and needed nothing),
  `diagnose_curvature_path.py` (`RUN_PRESET[2]`, `MOVING_PRESETS[2]` and
  the baseline it compares with, `baseline_oscillation_projection1.json`),
  `Hagen_Poiseuile/diagnose_frozen_set.py droplet_2D` (re-run: hull and
  membership bit-identical, KE max 2.454644e-09).
  `cases_dynamic/diagnose_determinism.py` is a detector of the SHIPPED
  default, so `droplet2d` and `droplet2d_workers` keep following
  `oscillating_droplet_2D`; the cases `droplet2d_projection1` and
  `droplet2d_projection1_workers` were added for the logged October
  digests (re-run here: R_max 0.010500054457108332 / KE
  1.4245968791947038e-06 and R_max 0.010505523004456379 / KE
  9.775532573087998e-07, the lane W log's scalars to 14 digits; the
  digests are machine specific).

## 9. Measured DO-NOTs and known limits

DO-NOTs (measured):

- Do not run the 2D droplet at droplet refinement 5 or finer with the
  runner's time step: `nu_d dt / dx^2` is 1.39 on the shortest droplet
  edge and the run is lost within 24 steps on every arm. Half the step
  (0.69) is stable over the full horizon; 0.92 is not stable at 4/4.
- Do not read the l2 of one mesh as the accuracy of the preset: on the
  diagonal it passes through a sign change of the error between 3/3 and
  4/4, and off the diagonal (outer 2 / droplet 4) it reaches 0.0024 by
  cancellation.
- Do not look for the refinement-dependent over-decay in the projection
  cadence, the remap, the wall distance or the time step: each is
  excluded above with the factor alone changed.
- Do not use the 2/2 mesh, or a quarter of the horizon, as a mirror of
  the default: the two presets come out in the reversed order there.
- Do not expect outer refinement 5 with droplet refinement 4 to run at
  the fixed dt of this study: the stitched mesh has an edge that puts the
  runner's step at 6.8e-06 s (3.4 h for one run).

Known limits:

- The 5/5 runs with the runner's step (section 3 table) were made by the
  first implementer before the last edit of the runner file and were NOT
  re-run in the final tree (1.7 h each); their exact l2 values are on
  record as measured then. The failure itself is reproduced in the final
  tree by the `stability` probe (KE / E0 7.5e3 at step 24).
- The stability limit 0.77 to 0.92 comes from probes of 120 to 480
  steps on two meshes; it is a bracket, not a derived criterion, and the
  runner's step formula was NOT changed (a viscous term would bite at
  4/4 already if set at 0.5 and would change no pin if set at 0.75; that
  is a decision for the owner, see the follow-ups).
- 5/5 was run for four arms at one time step only (no dt variation at
  5/5, no cadence 3 / 10, no larger box, no 2x horizon).
- The limit of the late error (-0.09) is an extrapolation from four
  meshes. Whether it is discretisation error or the references' own
  limits (linear in eps = 0.05, incompressible, the two-fluid reference
  unbounded) is not separated. The cheapest separating run is the default
  at 4/4 with eps halved (the error is normalised by eps R0: a share
  that is nonlinear in eps halves).
- The fast mirror runs on half the horizon: it guards the early and
  middle part of the default's error (the first two quarters of the full
  run) and the order of the two presets, not the late sign change. The
  full horizon stays pinned in the slow battery.

## 10. Validity of the first implementer's runs

The first implementer's runs are under
`/home/stefan_endres/scratch/ddgclib-lanes-7/laneC/` (55 arm
directories, queue scripts `queueA.sh`, `queueB.sh`, `queueC.sh`). The
runner path was last edited at 22:44 (`oscillating_droplet_2D.py`,
`_metrics.py`) and 22:52 (`diagnose_lane_d_arms.py`) on 2026-12-05; the
runs started at 22:42. Re-run in fresh processes from the final tree
into `.../laneC/recheck/` (script `recheck.sh`), compared in l2 and l2
two-fluid and in every key of `score.json`:

| family | re-run | result |
|---|---|---|
| runner's dt, 2/2 (all six arms were made before the last edit) | `p2`, `base`, `p3`, `p5`, `p10`, `p2_dual_only` | equal to the bit; the scores made before 22:44 lack only the new key `summary_two_fluid_gate` |
| runner's dt, 3/3 | `p2`, `base`, `p5`, `p2_dual_only` | equal to the bit in every key |
| runner's dt, 4/4 | `p2` | equal to the bit in every key |
| fixed dt | `p2` at 2/2 | equal to the bit |
| box 2 | `p2` at droplet 2 | equal to the bit in every key |
| outer refinement alone | `p2` at 2/3 and at 3/2 | equal to the bit in every key |
| runner's dt, 5/5 | none (see the known limits) | the blow-up reproduced by the probe |

The edits after 22:42 added the `dt` keyword, record keys and the summary
key; none changes a default run, which the bit-equal re-runs and the slow
baseline tests confirm. The mirror numbers of the first implementer were
re-measured through the test's `_score`; its "3/3 half horizon" column
(0.03441850695414531) could not be reproduced by running 3/3 over half
the horizon (0.03467151739238824) and is replaced in the test docstring
by the re-measured values.

## 11. How to reproduce

**Since lane S (2026-12-06, fix round 2026-12-07;
`laneS-viscous-time-step.md` section 11)** the 2D runner's own step has
a viscous term, `0.5 min dx^2 / nu_k`, active on every mesh with droplet
refinement 4 or finer. The `--dt` commands below are held to the
acoustic and capillary step only, as here, and reproduce unchanged
(re-run in the lane S fix round: `p2` at 4/4 with `--dt
2.818782188250805e-05` and at 5/5 with `--dt 1.4093910941254026e-05`, equal to the bit in every common key of `score.json`; the 5/5 run prints a warning that its step exceeds the viscous one).
The commands WITHOUT `--dt` at droplet refinement 4 or 5 need `--c-visc
inf` to run at the step of this log: the 4/4 rows of sections 2 and 6
(6.3598e-05 s; with the bound 5.1772e-05 s), the 5/5 rows of section 2
(the unstable runs; with the bound they are stable) and the cell outer 5
/ droplet 4 of section 4 (d) (6.8178e-06 s; with the bound 3.7185e-06
s). Re-run with `--c-visc inf` in the fix round, equal to the bit in
every common key: `p2` and `base` at 4/4, `p2` at outer 5 / droplet 4. The `stability` probes compute their own step and
are not affected.

Repo root, `PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python`,
`D=cases_dynamic/oscillating_droplet`, `O` a scratch directory. One
process per run; 5/5 at the half step takes 2.9 h, 4/4 at that step 40
minutes.

    # section 2, runner's step (2/2 to 4/4; 5/5 is the unstable run)
    for r in 2 3 4; do for a in p2 base p3 p5 p10 p2_dual_only; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine $r --out $O; done; done
    # sections 2, 4, 5: the fixed steps
    for r in 2 3 4; do for a in p2 base p3 p5 p10 p2_dual_only; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine $r \
          --dt 2.818782188250805e-05 --out $O; done; done
    for r in 2 3 4 5; do for a in p2 base; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine $r \
          --dt 1.4093910941254026e-05 --out $O/dt2; done; done
    for r in 4 5; do for a in p5 p2_dual_only; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine $r \
          --dt 1.4093910941254026e-05 --out $O/dt2; done; done
    # section 4 (c) and (d)
    for r in 2 3; do for a in p2 base; do
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --refine $r --box 2 \
          --dt 2.818782188250805e-05 --out $O; done; done
    for c in "2 3" "2 4" "2 5" "3 2" "3 4" "3 5" "4 2" "4 3"; do set -- $c
      $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine $1 --refine-outer $2 \
          --dt 2.818782188250805e-05 --out $O; done
    $PY $D/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --refine-outer 5 --out $O
    # tables
    $PY $D/diagnose_lane_c_convergence.py table --out $O        # and --out $O/dt2
    $PY $D/diagnose_lane_c_convergence.py order --out $O/dt2 --fixed-dt [--arm base]
    $PY $D/diagnose_lane_c_convergence.py flip --out $O         # and --out $O/dt2 --fixed-dt
    # section 3
    $PY $D/diagnose_lane_c_convergence.py stability --refine 5
    $PY $D/diagnose_lane_c_convergence.py stability --refine 5 --mu-factor 0.5
    $PY $D/diagnose_lane_c_convergence.py stability --refine 4 --dt-factor 2 --steps 240 --every 24 [--mu-factor 0.5]
    $PY $D/diagnose_lane_c_convergence.py stability --refine 4 --dt-factor 1.5 --steps 240 --every 24
    $PY $D/diagnose_lane_c_convergence.py stability --refine 4 --dt-factor 1.25 --steps 480 --every 48
    $PY $D/diagnose_lane_c_convergence.py stability --refine 3 --dt-factor 4 --steps 240 --every 24
    # section 7: any row of the mirror table
    $PY -c "from ddgclib.methods import PRESETS; \
    from ddgclib.tests.test_case_oscillating_droplet import TestOscillationEnvelopeRegression2D as T; \
    s = T._score(PRESETS['oscillating_droplet_2D'], refine=(2, 3), horizon=0.5); \
    print(s['l2_error_normalized'], s['l2_error_normalized_two_fluid'], s['late_mean_error'])"

The runs behind this log are kept in
`/home/stefan_endres/scratch/ddgclib-lanes-7/laneC/` (main directory:
runner's step and 2.8188e-05; `dt2/`: 1.4094e-05; `recheck/`; `logs/`
with the probe outputs `stability_*.log`). A directory name `_o<M>` is
outer refinement M; `refinement` in `laneD.json` is [outer, droplet].

## 12. Battery

Final tree (after the last edit of a tested file; the slow battery was
run twice, before and after the registry text and the documentation):

- fast: `1367 passed, 1 skipped, 48 deselected, 2 xfailed` in 212 s (207 s
  on the first run). The workflow's baseline line says 1366 passed; lane
  K's entry (HEAD) records 1367, and this lane adds or removes no test
  function (assertions only), so the count is HEAD's.
- slow: `47 passed, 1370 deselected, 1 xfailed` in 2442 s (2540 s on the
  first run, with 8 solver processes beside it). No failure.
  `TestOscillationBaseline2D` (both 2D baselines at rtol 1e-7 and the 2x
  endurance run) passes with the edited runner.
- hyperct (not modified): `363 passed, 15 skipped, 50 deselected, 6
  xfailed`.

No pinned number of a full run moved. The one pin set that changed is
the fast mirror of section 7 (old -> new there).
