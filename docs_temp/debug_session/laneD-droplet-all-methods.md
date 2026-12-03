# laneD: every new method on the oscillating droplet, 2D and 3D

Date: 2026-12-03, the owner's workstation (AMD Ryzen 9 7950X, conda env
`ddg`: Python 3.13, the live hyperct tree). HEAD before the lane:
ddgclib `0569092` (lane V-review), hyperct `9b7fa00`. Every number below
is the value of one fresh process per arm; the arms that are the
identity on this case (eight in 2D, four in 3D), the pre-lane tree and
a second run of the 3D base and `legendre` arms reproduce their numbers
to the bit from separate processes, which is the process check of
protocol rule 8 on this machine. Brief: try every method axis that was
added or changed since 2026-09-25 on the droplet, score each arm with
the case's own score against the analytical references, adopt by the
flip rule (better l2 AND tail than the pin).

## 0. Verdict

- **No preset is flipped and no baseline is re-pinned.** 21 arms in 2D
  and 26 in 3D (single axes, the combinations, and five arms of a setup
  choice; one 3D arm aborts); none is better than the pin in l2 AND tail. Every candidate
  that improves one channel and worsens the other is listed in section 3.
- **Identity on this case, confirmed to the bit over the full horizons**
  (2D l2 0.17439096487275688, 3D 0.24811443122046267): `frozen_set=
  'membership'`, `area_orientation='dual_midpoint'` (2D preset),
  `phase_ledger='adopt'` and `'snapshot'`, `face_closure='skip'`,
  `wall_clamp='project'` (0 put-backs in 1839 / 872 calls; newly wired
  into `setup_oscillating_droplet`), `merge_cdist` = 0.1 dx_min with
  `merge_all` and with `mass_conserving` (0 merges).
- **Measured worse:** `curvature_path='csf_dual'` (2D 0.20411 / 1.02520,
  3D 0.27849 / 0.08568), `edge_area_source='p_ij_simplex'` in 3D
  (0.28653 / 0.08825), the 3D conservative remap in every variant
  (l2 1.21 to 1.87), `redistribute_mass=False` (better tail, worse l2).
- **Not usable on the droplet:** `split_method='simplex'` (the setup
  assigns the masses before the perturbation; section 5) and with it
  `simplex_vote='mass_fraction'` (in 3D it also moves the interface of
  the unperturbed droplet at setup: 98 to 122 flags).
- **Best 2D candidate:** `dual_only` + `projection_every=2`, l2
  0.028752043369977175 (pin 0.17439), l2 against the two-fluid reference
  0.01226 (pin 0.18420), tail 1.35594 (pin 0.99989). It fails the flip
  rule on the tail. The KE shape of the two-fluid reference itself has
  tail 1.6783 on this horizon, so the gate rejects the faithful run.
  Registered as the opt-in preset
  `oscillating_droplet_2D_dual_only_projection2` so the number is
  reproducible by name.
- **New attribution in 3D (the main finding).** The pinned initial shape
  `R0 (1 + eps cos(2 theta))` is the l = 2 mode in 2D but NOT in 3D:
  `cos(2 theta) = (4 P_2(cos theta) - 1) / 3`, the l = 2 mode at 4/3 of
  the amplitude plus an l = 0 part of `-eps / 3` that shrinks the
  droplet volume by 4.73 % (labelled simplices) while the masses are
  those of the sphere. The droplet pressure reads 33.7 Pa instead of 10
  after the first step and the droplet breathes out. With the mode
  itself (`perturbation='legendre'`, a setup choice like `box_shift`)
  the SAME preset scores l2 0.10102577175913009 against
  0.24811443122046267 (-59 %), linf 0.185 against 0.599, R_max peak
  1.0552 R0 against 1.0790 R0, KE max 7.29e-8 against 1.74e-6 J. The
  tail ratio is 0.15008 against 0.08417 (the absolute tail KE falls from
  1.47e-7 to 1.09e-8 J; the ratio rises because the head no longer
  contains the breathing KE). By the flip rule as written the default
  shape is NOT changed; this is the owner's decision (section 4).
- **Machine dependence of the baselines.** The baselines were pinned on
  the dev PC. This workstation gives 2D 0.17439096487275688 /
  0.9998871416222583 (pin 0.17439096487276182 / 0.9998871416222597) and
  3D 0.24811443122046267 / 0.08417379610321848 / R_max_peak
  0.010790237633926624 (pin 0.24811443136179492 / 0.0841737962816189 /
  0.010790237633926668), identically from the pre-lane tree (`git
  archive HEAD` run from scratch) and from the lane tree, in every
  process. Rule 8 is per machine; the baselines are not re-pinned.

## 1. What changed and where

| file | change |
|---|---|
| `cases_dynamic/oscillating_droplet/src/_setup.py` | `setup_oscillating_droplet(clamp_gap=None, perturbation='cos')`. The clamp of the axis `wall_clamp` is built with `methods.wall_clamp_bc(box=[(-L, L)] * dim, min_gap=clamp_gap, exclude=bV)` and added to the `bc_set` (as in the dam break; default gap 0.1 of `wall_vertex_spacing(bV, axis=0, level=-L, along=1)`: 1.25e-3 in 2D at refinement 3, 2.5e-3 in 3D at refinement 2); `params['clamp_gap']`. `_apply_perturbation(shape=)`: `'cos'` (default, the arithmetic of every pin is unchanged) or `'legendre'` (3D only: `P_l(cos theta)`); `params['perturbation']`. |
| `cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py` | `main(methods=None)`: an A/B arm runs instead of the policy preset and is recorded as policy `'arm'`; policy `'dual_only_p2'` maps to the new preset; `clamp_gap` in `methods.json`. Default call unchanged. |
| `cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py` | `main(methods=None, perturbation='cos')`, CLI `--perturbation {cos,legendre}` (suffixed artifacts), `perturbation` in `score.json` and `methods.json`, `clamp_gap` in `methods.json`. Default call unchanged. |
| `cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py` | NEW, measurement only. `ARMS[dim][name]` = `replace` keywords on the base preset (plus `_setup` for the setup choice); `run` scores one arm with the SHIPPED runner (output directories redirected as `diagnose_box_shift.py fullrun` does; no time loop of its own) and writes `laneD.json` (quarter-mean errors, KE max, R_max peak and end, interface flag counts, vertex counts, clamp put-backs) next to the runner's `score.json` / `methods.json`; `iface` traces the interface flag count over the first rebuilds; `table` prints the table of section 2. |
| `cases_dynamic/oscillating_droplet/src/_params.py` | policy comments (2D and 3D). |
| `ddgclib/methods/_presets.py` | new opt-in preset `oscillating_droplet_2D_dual_only_projection2`; lane D notes on `oscillating_droplet_2D` and `_3D`. No existing preset changes an axis. |
| `ddgclib/methods/_axes.py` | evidence on 14 options (section 3) and the second setup-choice paragraph on the `mesh` axis. No status changed, no axis or value added. |
| `ddgclib/tests/test_wall_clamp.py` | `TestOscillatingDroplet` (2 cases): the clamp is built, has the six / four planes and the gap, fires 0 times and the state after 40 (2D) / 10 (3D) steps equals the preset's to the bit. |
| `ddgclib/tests/test_case_oscillating_droplet.py` | `TestPerturbationShape3D` (2): droplet volume -4.7264 % under `'cos'`, +0.1089 % under `'legendre'`, the same apex; refused values. |
| `ddgclib/tests/test_methods.py` | the new preset in `test_retopo_partial_equals_runner_dispatch`. |
| `METHODS.md`, `debugging_plan.md` | regenerated / section 4 rows; the section "Where the oscillating droplet stands (2026-10)" and the status entry. |

No library operator changed. The dynCA runners are not touched and none
of the changes can move their numbers (case files of the droplet,
registry text and one new preset only).

## 2. Results table

Runner horizons: 2D refinement 3/3, 317 vertices, 1839 steps to t =
0.1143 s; 3D refinement 2/2, 475 vertices, 872 steps to t = 0.1600 s;
`box_shift='move_all'`. `replace` is the difference from the base preset
(`oscillating_droplet_2D` = delaunay + conservative remap,
`oscillating_droplet_3D` = dual_only), read back from the recorded
configuration; `perturbation` is the setup choice. l2, linf: against the
single-fluid Rayleigh-Lamb reference (the pinned score), normalised by
eps R0. l2 two-fluid: against the exact 2D two-fluid dispersion (lane C
of July; not implemented in 3D). Quarter means: mean of (r - reference)
/ (eps R0) over the four quarters of the horizon (2D: apex radius, 3D:
R_max against the envelope; lane G of July). Each arm's `score.json`,
`methods.json`, `laneD.json` and log are under
`/home/stefan_endres/scratch/ddgclib-lanes-5/laneD/<dim>d_<arm>/results/`.

| dim | arm | replace | l2 | tail | linf | l2 two-fluid | mass drift | R_max peak | KE max | quarter means | n_interface (start, min, max, end) | put-backs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | `base` | `{}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `dual_only` | `{'connectivity': 'dual_only', 'remap': None}` | 0.17946703683367024 | 0.9998387858042844 | 0.33051 | 0.18943 | 2.1e-14 | 0.010500 | 8.3938e-07 | -0.013, -0.080, -0.190, -0.291 | [32, 32, 32, 32] | 0 |
| 2 | `bare` | `{'remap': None}` | 0.6826189533655268 | 1.2549547006902309 | 1.22126 | 0.69034 | 1.9e-14 | 0.010891 | 4.0936e-02 | -0.392, +0.150, -0.889, -0.450 | [32, 32, 32, 32] | 0 |
| 2 | `p2` | `{'projection_every': 2}` | 0.03884136316899254 | 1.3936743069474324 | 0.05596 | 0.02306 | 1.2e-14 | 0.010500 | 1.1448e-06 | +0.012, +0.046, +0.052, +0.029 | [32, 32, 32, 32] | 0 |
| 2 | `p5` | `{'projection_every': 5}` | 0.042209216049796106 | 1.3766173362941634 | 0.05911 | 0.02658 | 2.1e-14 | 0.010500 | 1.1372e-06 | +0.013, +0.049, +0.056, +0.033 | [32, 32, 32, 32] | 0 |
| 2 | `membership` | `{'frozen_set': 'membership'}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `orient_legacy` | `{'area_orientation': 'dual_midpoint'}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `noredis` | `{'remap': None, 'redistribute_mass': False}` | 13.468692949030729 | 1.4641225899882195 | 20.83006 | 13.47555 | 0.0e+00 | 0.012962 | 3.6964e-01 | -1.308, -4.523, -15.392, -20.754 | [32, 0, 43, 0] | 0 |
| 2 | `dual_only_noredis` | `{'connectivity': 'dual_only', 'remap': None, 'redistribute_mass': False}` | 0.6264458145588594 | 0.0057607241407656405 | 1.31237 | 0.64004 | 0.0e+00 | 0.010500 | 5.0247e-04 | -0.703, -0.637, -0.566, -0.480 | [32, 32, 32, 32] | 0 |
| 2 | `ledger_adopt` | `{'phase_ledger': 'adopt'}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `ledger_snapshot` | `{'phase_ledger': 'snapshot'}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `closure_skip` | `{'face_closure': 'skip'}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `split_simplex` | `{'split_method': 'simplex'}` | 11.440066797196002 | 3.184039447902352 | 20.77211 | 11.44672 | 2.5e-02 | 0.020935 | 1.4913e+01 | -6.564, -5.222, -7.376, -16.735 | [32, 0, 46, 0] | 0 |
| 2 | `csf_dual` | `{'curvature_path': 'csf_dual'}` | 0.2041112129331864 | 1.0252046890273319 | 0.37992 | 0.21380 | 1.1e-14 | 0.010500 | 1.0655e-06 | -0.008, -0.087, -0.214, -0.333 | [32, 32, 32, 32] | 0 |
| 2 | `wall_clamp` | `{'wall_clamp': 'project'}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `vote` | `{'split_method': 'simplex', 'simplex_vote': 'mass_fraction'}` | 66.93314706658514 | 0.01642075729474609 | 94.44913 | 66.94477 | 1.1e-14 | 0.070711 | 6.3724e+02 | -5.270, +41.821, +87.066, +90.214 | [32, 6, 92, 25] | 0 |
| 2 | `vote_merge` | `{'split_method': 'simplex', 'simplex_vote': 'mass_fraction', 'merge_cdist': 2.4866630000000036e-05, 'merge_method': 'mass_conserving'}` | 31.061650673939713 | 1.2923542126076413 | 71.93099 | 31.06569 | 1.4e-14 | 0.051530 | 1.6790e+00 | -10.778, -4.336, +22.737, +48.961 | [32, 8, 84, 11] | 0 |
| 2 | `merge_mc` | `{'merge_cdist': 2.4866630000000036e-05, 'merge_method': 'mass_conserving'}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `merge_all` | `{'merge_cdist': 2.4866630000000036e-05}` | 0.17439096487275688 | 0.9998871416222583 | 0.32316 | 0.18420 | 1.8e-14 | 0.010500 | 8.3634e-07 | -0.007, -0.075, -0.184, -0.284 | [32, 32, 32, 32] | 0 |
| 2 | `p2_dual_only` | `{'connectivity': 'dual_only', 'remap': None, 'projection_every': 2}` | 0.028752043369977175 | 1.3559437225617894 | 0.04397 | 0.01226 | 9.7e-15 | 0.010500 | 1.0415e-06 | +0.007, +0.035, +0.040, +0.015 | [32, 32, 32, 32] | 0 |
| 2 | `p5_dual_only` | `{'connectivity': 'dual_only', 'remap': None, 'projection_every': 5}` | 0.03047992833474903 | 1.3726257401777042 | 0.04593 | 0.01402 | 1.1e-14 | 0.010500 | 1.0545e-06 | +0.008, +0.037, +0.042, +0.017 | [32, 32, 32, 32] | 0 |
| 3 | `base` | `{}` | 0.24811443122046267 | 0.08417379610321848 | 0.59927 | n/a | 2.5e-14 | 0.010790 | 1.7430e-06 | +0.325, +0.245, -0.061, -0.140 | [98, 98, 98, 98] | 0 |
| 3 | `delaunay` | `{'connectivity': 'delaunay'}` | 1.5291100089487586 | 0.45945325785475893 | 2.26889 | n/a | 2.3e-14 | 0.011400 | 4.0119e-06 | +0.097, +1.102, +1.803, +2.107 | [98, 98, 98, 98] | 0 |
| 3 | `pij_simplex` | `{'edge_area_source': 'p_ij_simplex'}` | 0.2865308761198315 | 0.08825446497184469 | 0.56246 | n/a | 5.9e-14 | 0.010772 | 1.7047e-06 | +0.279, +0.093, -0.257, -0.346 | [98, 98, 98, 98] | 0 |
| 3 | `p2` | `{'projection_every': 2}` | 0.2889789410451092 | 0.2108652636860517 | 0.58777 | n/a | 1.3e-14 | 0.010784 | 1.6343e-06 | +0.347, +0.245, +0.238, +0.256 | [98, 98, 98, 98] | 0 |
| 3 | `p5` | `{'projection_every': 5}` | 0.42309410590878266 | 0.42216011398487613 | 0.57683 | n/a | 1.4e-14 | 0.010779 | 1.6089e-06 | +0.301, +0.370, +0.459, +0.493 | [98, 98, 98, 98] | 0 |
| 3 | `noredis` | `{'redistribute_mass': False}` | 0.2665845896380123 | 0.010133883763754356 | 0.60340 | n/a | 1.1e-16 | 0.010500 | 6.5232e-06 | -0.371, -0.213, -0.208, -0.121 | [98, 98, 98, 98] | 0 |
| 3 | `ledger_adopt` | `{'phase_ledger': 'adopt'}` | 0.24811443122046267 | 0.08417379610321848 | 0.59927 | n/a | 2.5e-14 | 0.010790 | 1.7430e-06 | +0.325, +0.245, -0.061, -0.140 | [98, 98, 98, 98] | 0 |
| 3 | `ledger_snapshot` | `{'phase_ledger': 'snapshot'}` | 0.24811443122046267 | 0.08417379610321848 | 0.59927 | n/a | 2.5e-14 | 0.010790 | 1.7430e-06 | +0.325, +0.245, -0.061, -0.140 | [98, 98, 98, 98] | 0 |
| 3 | `closure_skip` | `{'face_closure': 'skip'}` | 0.24811443122046267 | 0.08417379610321848 | 0.59927 | n/a | 2.5e-14 | 0.010790 | 1.7430e-06 | +0.325, +0.245, -0.061, -0.140 | [98, 98, 98, 98] | 0 |
| 3 | `csf_dual` | `{'curvature_path': 'csf_dual'}` | 0.2784903890507905 | 0.08567541805066545 | 0.59602 | n/a | 3.3e-14 | 0.010789 | 1.7400e-06 | +0.311, +0.137, -0.271, -0.236 | [98, 98, 98, 98] | 0 |
| 3 | `wall_clamp` | `{'wall_clamp': 'project'}` | 0.24811443122046267 | 0.08417379610321848 | 0.59927 | n/a | 2.5e-14 | 0.010790 | 1.7430e-06 | +0.325, +0.245, -0.061, -0.140 | [98, 98, 98, 98] | 0 |
| 3 | `vote` | `{'split_method': 'simplex', 'simplex_vote': 'mass_fraction'}` | 59.84826858109073 | 31.42767824837924 | 165.07704 | n/a | 2.6e-14 | 0.092905 | 2.6869e-01 | +3.519, +82.376, +34.352, +30.999 | [122, 13, 170, 35] | 0 |
| 3 | `remap` | `{'connectivity': 'delaunay', 'remap': 'conservative'}` | 1.8733135900241624 | 0.25332303001809225 | 2.60321 | n/a | 2.7e-14 | 0.011559 | 6.1348e-08 | +0.402, +1.546, +2.228, +2.535 | [98, 98, 98, 98] | 0 |
| 3 | `remap_pij_simplex` | `{'connectivity': 'delaunay', 'remap': 'conservative', 'edge_area_source': 'p_ij_simplex'}` | 1.739068711463642 | 0.2698019511635607 | 2.47779 | n/a | 5.9e-14 | 0.011495 | 4.6375e-08 | +0.355, +1.407, +2.062, +2.380 | [98, 98, 98, 98] | 0 |
| 3 | `remap_membership` | `{'connectivity': 'delaunay', 'remap': 'conservative', 'frozen_set': 'membership'}` | 1.8733135900241624 | 0.25332303001809225 | 2.60321 | n/a | 2.7e-14 | 0.011559 | 6.1348e-08 | +0.402, +1.546, +2.228, +2.535 | [98, 98, 98, 98] | 0 |
| 3 | `remap_p2` | `{'connectivity': 'delaunay', 'remap': 'conservative', 'projection_every': 2}` | 1.2127556760548455 | 0.828733411444716 | 1.76412 | n/a | 1.5e-14 | 0.011144 | 4.2054e-08 | +0.285, +0.892, +1.436, +1.705 | [98, 98, 98, 98] | 0 |
| 3 | `remap_p5` | `{'connectivity': 'delaunay', 'remap': 'conservative', 'projection_every': 5}` | 1.2121856068283867 | 0.9571036694701219 | 1.79327 | n/a | 4.2e-14 | 0.011152 | 4.1910e-08 | +0.257, +0.847, +1.452, +1.717 | [98, 98, 98, 98] | 0 |
| 3 | `remap_pij_simplex_p2` | `{'connectivity': 'delaunay', 'remap': 'conservative', 'projection_every': 2, 'edge_area_source': 'p_ij_simplex'}` | 1.3241617222652404 | 0.8118981454234737 | 2.06822 | n/a | 4.6e-14 | 0.011295 | 3.9444e-08 | +0.268, +0.928, +1.497, +1.952 | [98, 98, 98, 98] | 0 |
| 3 | `pij_simplex_noredis` | `{'redistribute_mass': False, 'edge_area_source': 'p_ij_simplex'}` | 0.32625367445775016 | 0.00955295466699543 | 0.62052 | n/a | 1.1e-16 | 0.010500 | 6.4088e-06 | -0.384, -0.341, -0.280, -0.201 | [98, 98, 98, 98] | 0 |
| 3 | `pij_simplex_p2` | `{'projection_every': 2, 'edge_area_source': 'p_ij_simplex'}` | 0.3458142782821759 | 0.14696420710551214 | 0.58418 | n/a | 1.5e-14 | 0.010781 | 1.5965e-06 | +0.360, +0.261, +0.308, +0.392 | [98, 98, 98, 98] | 0 |
| 3 | `legendre` | `{'perturbation': 'legendre'}` | 0.10102577175913009 | 0.1500827821684199 | 0.18486 | n/a | 4.6e-14 | 0.010552 | 7.2936e-08 | +0.102, +0.117, -0.044, -0.081 | [98, 98, 98, 98] | 0 |
| 3 | `legendre_pij_simplex` | `{'edge_area_source': 'p_ij_simplex', 'perturbation': 'legendre'}` | 0.18994813269364044 | 0.2153162498368412 | 0.28520 | n/a | 7.3e-14 | 0.010522 | 5.4166e-08 | +0.058, -0.032, -0.232, -0.280 | [98, 98, 98, 98] | 0 |
| 3 | `legendre_noredis` | `{'redistribute_mass': False, 'perturbation': 'legendre'}` | 0.3754160200469402 | 0.015112334956078319 | 0.74633 | n/a | 1.1e-16 | 0.010500 | 1.9900e-06 | -0.515, -0.376, -0.284, -0.139 | [98, 98, 98, 98] | 0 |
| 3 | `legendre_pij_simplex_noredis` | `{'redistribute_mass': False, 'edge_area_source': 'p_ij_simplex', 'perturbation': 'legendre'}` | 0.40937641996235 | 0.009777763127478648 | 0.73824 | n/a | 1.1e-16 | 0.010500 | 1.9367e-06 | -0.514, -0.439, -0.334, -0.214 | [98, 98, 98, 98] | 0 |
| 3 | `legendre_p2` | `{'projection_every': 2, 'perturbation': 'legendre'}` | 0.10170586990097823 | 0.4527436474565017 | 0.15324 | n/a | 1.6e-14 | 0.010538 | 5.5727e-08 | +0.081, +0.143, +0.098, -0.020 | [98, 98, 98, 98] | 0 |

Not in the table: 3D `split_simplex` aborts (`ValueError: cannot convert
float NaN to integer` in `compute_vd`) after t = 0.088 s (R_max 8.8 R0,
KE 4.7 J at the last record).

Wall time per arm (one process, up to 8 at once): 2D 79 to 159 s; 3D
dual_only 236 to 322 s with the fan cache and 141 to 178 s with
`p_ij_simplex`; 3D delaunay + remap 520 to 533 s (306 to 311 s with
`p_ij_simplex`).

Two-fluid KE shape (2D), computed on the run frames from
`exp(-2 beta t) sin^2(omega_d t)` with the lane C dispersion (omega
8.7528, beta 6.8326):

| arm | tail | t of KE max [s] | correlation of KE(t) with the reference shape |
|---|---|---|---|
| reference shape | 1.6783 | 0.1234 (after t_end 0.1143) | 1 |
| `base` (pin) | 0.9999 | 0.0566 | 0.5967 |
| `dual_only` | 0.9998 | 0.0560 | 0.6019 |
| `csf_dual` | 1.0252 | 0.0683 | 0.7906 |
| `p2` | 1.3937 | 0.1143 | 0.9900 |
| `p5` | 1.3766 | 0.1136 | 0.9900 |
| `p2_dual_only` | 1.3559 | 0.1120 | 0.9849 |
| `p5_dual_only` | 1.3726 | 0.1143 | 0.9878 |

## 3. Arm by arm

Applicability first (what the registry refuses, checked by construction):

- `connectivity='delaunay_material'`: single-phase only
  (`SolverMethods` raises for `phases='multi'`); not an arm.
- `area_orientation='dual_midpoint'`: a 2D option (`dims=(2,)`); no 3D arm.
- `frozen_set='membership'`: implemented under `delaunay` and `periodic`
  only, so in 3D it is an arm of the delaunay + remap configuration, not
  of the `dual_only` preset.
- `merge_method='mass_conserving'`: needs `merge_cdist` and a Delaunay
  or adaptive rebuild; it does not apply to the 3D `dual_only` preset
  (construction raises). `merge_cdist` in 2D: 0.1 of the smallest setup
  edge = 2.4866630000000036e-05 m (`merge_cdist_for`).
- `edge_area_source`: a 3D axis.

| axis value | 2D (pin 0.17439 / 0.99989) | 3D (pin 0.24811 / 0.08417) | decision |
|---|---|---|---|
| `frozen_set='membership'` | bit-identical | delaunay + remap arm bit-identical to its hull twin (1.8733135900241624) | no effect: no wall vertex leaves the hull of the closed box |
| `area_orientation='dual_midpoint'` (legacy control) | bit-identical | n/a | the remap run reads no flipped vector |
| `edge_area_source='p_ij_simplex'` | n/a | 0.2865308761198315 / 0.08825446497184469 | worse on both; not adopted (lane Q's result, reproduced: 0.28653087631979274 on the dev PC) |
| `remap='conservative'` (3D re-try) | (the preset) | 1.8733135900241624 / 0.25332; with `p_ij_simplex` 1.739068711463642 / 0.26980 | still rejected; the July number 1.87348 did not depend on the lossy mesh or the fan cache |
| `projection_every=2` | 0.03884136316899254 / 1.39367 (two-fluid 0.02306) | 0.2889789410451092 / 0.21087; with the 3D remap 1.21276 / 0.82873; remap + `p_ij_simplex` 1.32416 / 0.81190 | 2D: l2 better, tail worse, no flip. 3D: worse on both |
| `projection_every=5` | 0.042209216049796106 / 1.37662 (two-fluid 0.02658) | 0.42309410590878266 / 0.42216; with the 3D remap 1.21219 / 0.95710 | as above |
| `redistribute_mass=False` | under `dual_only` 0.6264458145588594 / 0.00576; under bare Delaunay the interface is lost (l2 13.47, flags 32 to 0). The remap requires redistribution, so there is no such arm of the preset itself | 0.2665845896380123 / 0.010133883763754356; with `p_ij_simplex` 0.32625367445775016 / 0.00955 | tail better, l2 worse, no flip. One-signed over-decay (3D quarter means -0.371, -0.213, -0.208, -0.121) |
| `phase_ledger='adopt'`, `'snapshot'` | bit-identical | bit-identical | inert at P0 = 0 with a constant interface set (confirms lane F) |
| `face_closure='skip'` | bit-identical | bit-identical | inert (confirms lane F) |
| `split_method='simplex'` | 11.440066797196002 / 3.18404, interface lost | NaN abort after t = 0.088 s | not usable as set up (section 5) |
| `curvature_path='csf_dual'` (control) | 0.2041112129331864 / 1.0252046890273319 | 0.2784903890507905 / 0.08567541805066545 | measured worse on all four |
| `wall_clamp='project'` | bit-identical, 0 put-backs in 1839 calls, gap 1.25e-3 | bit-identical, 0 put-backs in 872 calls, gap 2.5e-3 | the identity; no vertex comes within the gap of a wall (largest coordinate L in every arm that completes on the pin). Presets stay `None` |
| `simplex_vote='mass_fraction'` + `split_method='simplex'` | 66.93 / 0.016; with `merge_method='mass_conserving'` 31.06 / 1.292, 66 of 317 vertices merged | 59.85 / 31.43; the setup relabel moves the interface (98 to 122 flags) | not usable |
| `merge_method='mass_conserving'` alone, and `merge_all` at the same `merge_cdist` | bit-identical (0 merges) | does not apply | no effect |
| `connectivity='dual_only'` + `projection_every=2` (combination) | 0.028752043369977175 / 1.3559437225617894 (two-fluid 0.012257, linf 0.04397) | (3D p2 above) | best l2 measured; tail worse, no flip; opt-in preset |
| `connectivity='dual_only'` + `projection_every=5` (combination) | 0.03047992833474903 / 1.3726257401777042 (two-fluid 0.01402) | | no flip |
| bare Delaunay (preset `..._2D_bare_delaunay`, `..._3D_delaunay`; controls) | 0.6826189533655268 / 1.2549547006902309 | 1.5291100089487586 / 0.45945325785475893 | measured worse. The 2D value differs from lane O's 0.5038 / 1.2281, which was measured before lane B (lossy mesh) on another machine; the arm is a KE pump (KE max 4.1e-2 J against 8.4e-7) and I did not attribute the difference |

Combinations run (8): 2D `p2_dual_only`, `p5_dual_only`; 3D `remap_p2`,
`remap_p5`, `remap_pij_simplex`, `remap_pij_simplex_p2`,
`pij_simplex_noredis`, `pij_simplex_p2`. `vote_merge` and
`remap_membership` are the two-axis arms the brief names.

Interface flag count over the first 12 rebuilds (`iface`, the lane X
observation that the first Delaunay rebuild halves the flag count of the
SQUARE droplet): it does NOT happen on the round droplet. 2D `base`,
`bare`, `dual_only`, `wall_clamp`, `merge_mc`, `split_simplex`, `vote`:
32 flags and 113 bulk droplet vertices at setup and after each of the 12
steps, 1832 directed edges throughout (no flip in the window). 3D `base`:
98 / 91, 6220 directed edges; 3D `delaunay` and `remap`: 98 / 91
throughout while the first rebuild reconnects (6220 to 6028 directed
edges, then 6010 to 6054). Over the full horizons the flag count stays
32 (2D) and 98 (3D) in every arm that does not diverge (table). The
exception is the vote: 3D `vote` starts at 122 flags and 59 bulk droplet
vertices because the setup refresh already relabels.

## 4. The 3D initial shape (setup choice `perturbation`)

Measured on the refinement 2/2 mesh, `oscillating_droplet_3D` preset:

| quantity | `'cos'` (pinned) | `'legendre'` |
|---|---|---|
| droplet volume from the labelled simplices, eps 0 -> 0.05 | 3.906136e-06 -> 3.721514e-06 (-4.7264 %) | 3.906136e-06 -> 3.910391e-06 (+0.1089 %) |
| droplet sub-volume (neighbour_count) at setup -> after step 1 | 4.301746e-06 -> 4.195998e-06 (-2.46 %) | 4.301746e-06 -> 4.303274e-06 (+0.036 %) |
| droplet pressure at the interface vertices after step 1 (setup 10.0 Pa) | 33.74 Pa | 9.69 Pa |
| l2 / linf | 0.24811443122046267 / 0.59927 | 0.10102577175913009 / 0.18486 |
| tail (KE tail max / head max) | 0.08417379610321848 | 0.1500827821684199 |
| KE max, absolute tail KE | 1.7430e-06 J at 0.0061 s, 1.47e-07 J | 7.2936e-08 J at 0.0113 s, 1.09e-08 J |
| R_max peak | 0.010790 | 0.010552 |
| quarter means | +0.325, +0.245, -0.061, -0.140 | +0.102, +0.117, -0.044, -0.081 |
| mass drift | 2.5e-14 | 4.6e-14 |

Reading. `cos(2 theta) = (4 P_2 - 1) / 3` exactly, so at the apex the
linear solution of the pinned shape is `R0 [1 + (4 eps / 3) T_2(t) -
(eps / 3) T_0(t)]`, where `T_0` is the relaxation of the l = 0
compression (not in the reference) and `T_2` the l = 2 decay; the
reference is `R0 [1 + eps T_2(t)]`. Once `T_0` has relaxed the run sits
`(eps / 3) T_2` above the reference: +0.33 eps R0 early, decaying. The
measured first-quarter mean of the pinned run is +0.325. This is the
"outward bump" of the cancellation lanes G (July) and Q described; the
larger part of it is the initial shape, not the solver. What remains on
the mode itself is +0.10 / +0.12 early (lane G's discrete shape mode is
the candidate; not separated here) and -0.04 / -0.08 late (over-decay).

The other axes on the mode: `p_ij_simplex` 0.18994813269364044 / 0.21532
(quarter means +0.058, -0.032, -0.232, -0.280: the exact faces remove
most of the early error and expose a larger over-decay, as on the pinned
shape); `redistribute_mass=False` 0.3754160200469402 / 0.01511, with
`p_ij_simplex` 0.40937641996235 / 0.00978; `projection_every=2`
0.10170586990097823 / 0.45274. The fan-cache preset is the best of the
five on the mode as well.

Decision. The default shape is unchanged and no baseline is re-pinned:
the tail ratio worsens (0.150 against 0.084), and the flip rule asks for
both. I recommend the owner adopt `'legendre'` as the 3D shape with a
re-pin (the reference describes that mode; both tails are far below the
gate of 1; the absolute tail KE falls 13 times), keeping `'cos'`
reachable by the setup choice. The apex secondary score of
`oscillation_score_3d` uses `cos(l theta)` at the tracked apex angle; at
the apex both shapes equal 1, off it they differ, so only the primary
R_max score is quoted for the `'legendre'` arms.

## 5. `split_method='simplex'` on the droplet (not fixed)

`setup_oscillating_droplet` computes the per-phase sub-volumes and
masses on the unperturbed mesh (step 2), moves the interface (step 3),
sets the droplet masses from the step-2 sub-volumes (step 4) and
refreshes (step 5). Under `neighbour_count` a sub-volume is a neighbour
fraction times the setup `v.dual_vol`, so step 5 reproduces the step-2
sub-volumes. The simplex split reads the positions: step 5 re-splits at
the moved positions against masses of the unmoved ones.

| probe (2D, 50 steps) | `neighbour_count` | `simplex` |
|---|---|---|
| eps = 0: droplet pressure at the interface vertices, max abs u at step 49 | 5.00 Pa, 2.145e-3 m/s | 5.00 to 5.03 Pa, 2.104e-3 m/s |
| eps = 0.05: droplet / outer pressure at the interface vertices after step 1 | 5.00 / 0.00 Pa | [-85.8, 300.1] / [-96.3, 375.2] Pa (the clip limits) |
| eps = 0.05: max abs u at step 49 | 2.211e-3 m/s | 2.647e-1 m/s |

Two repairs were tried in the setup and reverted (measured DO-NOTs as
they stand): (a) re-split and reset the masses after the perturbation:
the pressure is uniform again but the Laplace preload is gone after the
first rebuild (2D droplet pressure 0.00 Pa instead of 5.00, uniform),
and the 3D droplet reads -89.2 Pa (clip); (b) the same after a
`bare_dual_refresh`: the 3D masses are inconsistent (100 of 189 droplet
entries with density below 700, largest 1995). The consistent initial
state for a geometric split is a follow-up. Until then the simplex
split and the mass-fraction vote cannot be scored on the perturbed
droplet; the dam break evidence of lanes F and V is not affected (no
perturbation step there).

## 6. Measured DO-NOTs

- Do not re-try the 3D conservative remap expecting the lossy mesh or
  the fan cache to have been its problem (1.873 / 1.739; cadence 2 and 5
  give 1.21 with tail 0.83 / 0.96).
- Do not read the 2D tail gate as physics: the two-fluid KE shape has
  tail 1.6783 on the horizon. A run that follows the reference fails it.
- Do not use `projection_every > 1` in 3D for the droplet: it inflates
  late (quarter means of the second half +0.24 / +0.26 at 2, +0.46 /
  +0.49 at 5) and gains nothing on the mode itself.
- Do not use `split_method='simplex'` or `simplex_vote='mass_fraction'`
  on `setup_oscillating_droplet` with eps > 0 (section 5).
- Do not attribute the early 3D outward error to the solver before
  removing the l = 0 part of the initial shape (section 4).
- Do not expect `frozen_set`, `phase_ledger`, `face_closure`,
  `wall_clamp` or the merge to move a droplet number: the box is closed,
  P0 = 0, the interface set is constant and no pair of vertices comes
  within 0.1 dx_min.

## 7. Known limits

- One mesh per dimension (the pinned refinements). No refinement study
  of the `'legendre'` shape or of the `dual_only` + cadence arm.
- The remaining 3D error on the mode (+0.10 early, -0.08 late) is not
  separated into lane G's shape mode and the over-decay.
- 3D has no two-fluid reference; the 3D reference is the single-fluid
  Lamb rate with the Miller-Scriven frequency.
- The 2D bare-Delaunay control differs from lane O's number (0.683
  against 0.504); not attributed (different mesh, different machine, a
  KE-pump arm).
- The baselines are the dev PC's; this machine differs in the 13th
  digit (2D) and at 5.7e-10 relative (3D). Not re-pinned.
- `dual_only` + cadence keeps the builder connectivity: it cannot serve
  a case that needs reconnection.

## 8. How to reproduce

From the repo root, `PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python`,
`D=cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py`,
`O=/home/stefan_endres/scratch/ddgclib-lanes-5/laneD` (any directory):

    $PY $D list                                   # every arm with its replace keywords
    $PY $D run --dim 2 --arm base --out $O        # 124 s; l2 0.17439096487275688
    $PY $D run --dim 3 --arm base --out $O        # 264 s; l2 0.24811443122046267
    $PY $D run --dim 2 --arm p2_dual_only --out $O
    $PY $D run --dim 3 --arm legendre --out $O    # l2 0.10102577175913009
    $PY $D iface --dim 3 --arm delaunay --out $O/iface --n-steps 12
    $PY $D table --out $O                         # the table of section 2
    # the new preset by its policy name, and the shape through the runner CLI
    $PY cases_dynamic/oscillating_droplet/diagnose_box_shift.py fullrun --runner 2d --policy dual_only_p2 --out $O/rerun --no-anim
    $PY cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py --perturbation legendre   # writes suffixed artifacts into the case directory

At most 8 processes at once; one fresh process per arm. The pre-lane
control was `git archive HEAD cases_dynamic ddgclib | tar -x -C
$O/head_tree` and `diagnose_box_shift.py fullrun --runner 2d|3d
--no-anim` from that tree.

## 9. Battery

Run on the workstation after the last code change (the documentation
edits that followed touch no test input except `METHODS.md`, re-checked
with `test_methods.py`).

| suite | before the lane (HEAD `0569092`) | after |
|---|---|---|
| fast, `pytest ddgclib/tests -q -m "not slow" -p no:cacheprovider` | 1348 passed, 1 skipped, 43 deselected, 2 xfailed (150 s). The workflow's BASELINE line names one failure, (a); it does not occur at HEAD: lane V-review repaired it at the cause | 1353 passed, 1 skipped, 43 deselected, 2 xfailed (172 s): +2 `TestOscillatingDroplet`, +2 `TestPerturbationShape3D`, +1 preset case in `test_methods.py` |
| slow, `pytest ddgclib/tests -q -m slow -p no:cacheprovider` | BASELINE: 1 failed, 41 passed, 1 xfailed | 1 failed, 41 passed, 1356 deselected, 1 xfailed (1217 s). The failure is the known (b), `test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column`, with the identical value 0.15269571220608844 against the pin 0.15305813130485327; not touched by this lane |
| hyperct, `pytest hyperct/tests -k "not benchmark" -q -p no:cacheprovider` (not modified) | 363 passed, 15 skipped, 50 deselected, 6 xfailed | the same (7 s) |

Verification reruns in fresh processes: 3D `base` 0.24811443122046267 /
0.08417379610321848 / R_max_peak 0.010790237633926624 and 3D `legendre`
0.10102577175913009 / 0.1500827821684199 / 0.010552403800366223, both
equal to the first run to the bit; the new preset by its policy name
(`diagnose_box_shift.py fullrun --runner 2d --policy dual_only_p2`) l2
0.028752043369977175 / tail 1.3559437225617894 / two-fluid
0.012256685730090455, equal to the `p2_dual_only` arm.
