# laneK: `delaunay_ties='previous'` is the 2D default as well

Date: 2026-12-05, the owner's workstation (conda env `ddg`: Python 3.13,
numpy with OpenBLAS, default kernel SkylakeX; the live hyperct tree, not
modified). HEAD before the lane: ddgclib `728263b`, hyperct master.
Owner's decision of 2026-12-05 ("yes, please go ahead to make that
default"), follow-up 1 of
[laneH-delaunay-ties.md](laneH-delaunay-ties.md). Every number is from
this lane's own runs on the live tree unless it is marked "reviewer"
(the addendum of the lane H log).

## 0. Verdict

- **Flip.** `retopologize_material_delaunay(..., delaunay_ties=None)`
  resolves to `'previous'` in 2D too (it was `'qhull'` in 2D, `'previous'`
  in 3D). `'qhull'` stays registered, status `broken`, reachable by
  `.replace(delaunay_ties='qhull')`, and gives the values HEAD gave before
  the lane on this machine to the bit (section 3).
- **The 2D pin was tie-decided too.** Lane H wrote "no 2D pin is
  tie-decided". Measured here: the pinned 2D remap run (refinement 2, 40
  t_ac) with qhull's ties takes one of TWO branches under a 1e-15 shift
  of the interior vertices: KE at 40 t_ac 2.7216e-06 (the old pin; the
  unshifted run on three BLAS kernels and 3 of 8 seeds) or 1.5840e-06 (5
  of 8 seeds). With `'previous'` it is 1.407159497893853e-06 to 1.2e-17
  under the shift and 1.0e-18 between kernels.
- **Three pins move** (found by running both suites; tolerance and
  assertions unchanged):

  | pin | old | new |
  |---|---|---|
  | `test_case_hydrostatic.py` `PIN_2D_REMAP_KE_40` | 2.721558596123262e-06 | 1.407159497893853e-06 |
  | `test_material_delaunay.py` `PIN_UMAX` | 0.20282519399577198 | 0.2029544789831138 |
  | `test_material_delaunay.py` `PIN_VOLUME` | 0.995147730045464 | 0.9951490775167587 |

- **Accuracy against the analytical solutions: about the same, not
  uniformly better.** Worse with `'previous'`, each with its number in
  section 4: the largest cell error of the pinned 2D column (+0.10 % /
  +0.22 %), its l2 against the better of qhull's two branches (+0.54 %;
  -2.0 % against the branch the pin sat on), the 6 t_ac material column
  of `test_material_delaunay.py` (volume and bottom pressure about 1 %
  further from the analytical values, mid-ringing), l2 of the 2D
  refinement 3 column at 100 t_ac (+0.57 %), the 3D static capillary rise
  (reviewer, re-measured: h_error_rel +0.12 %). Better: KE at 40 t_ac of
  the pinned run (below both qhull branches), l2 at refinement 3 at 40 and
  200 t_ac, p_l2 of the 2D capillary rise remap arm (-0.39 %).
- **Not covered by the rule (new known limit):** a 2D lattice at rest
  (equilibrium start). The vertices oscillate through the cocircular
  positions, the diagonals flip by the strict criterion in 4468 of 4525
  rebuilds with either value of the axis (section 5.2).
- **Plain `connectivity='delaunay'` (task 6):** the 2D droplet default is
  tie-decided on its builder mesh (100 tied facets; 1e-15 seeds decide up
  to 42 edges differently); its pinned l2 moves by 5.6e-05 relative under
  the shift, 4.6e-12 between two kernels. The 2D dam break has no tie.
  The rule was NOT moved into the shared rebuild (section 6).

## 1. What changed and where

| file | change |
|---|---|
| `ddgclib/methods/_retopo.py` | `retopologize_material_delaunay`: `delaunay_ties=None` resolves to `'previous'` in both dimensions (one line and its comment, the docstring sentence) |
| `ddgclib/methods/_axes.py` | axis `delaunay_ties`: option `None` described as "previous in both dimensions", the 2D evidence, the reviewer's 3D capillary rise numbers, the tie tolerance limit, the re-measured stale numbers, the plain-path tie counts; `'qhull'` evidence extended to 2D |
| `ddgclib/tests/test_material_delaunay.py` | new `test_2d_ties_keep_the_previous_simplices`; `test_domain_volume_and_frozen_set` on a probe that reconnects strictly (`_shear_interior`), with two more assertions; `test_delaunay_ties_axis_binding_and_refusals` expects `'previous'` as the 2D default; `PIN_UMAX`, `PIN_VOLUME` re-pinned |
| `ddgclib/tests/test_case_hydrostatic.py` | `PIN_2D_REMAP_KE_40` re-pinned |
| `cases_dynamic/Hydrostatic_column/diagnose_column.py` | mode `ties`: `--only hydrostatic_2D` (the 2D column, refinement 2 and 3, 8 seeds); `_ties_job` takes `ic` and returns two envelopes |
| `cases_dynamic/diagnose_delaunay_ties.py` | new: modes `material_pin`, `caprise`, `stale`, `plain`, `droplet_pin` (everything of this log that is not the column) |
| `METHODS.md`, `debugging_plan.md`, the lane P / T / Q logs (one dated note each) | regenerated / status entry / pointer |

No hyperct change. No new axis, field or preset: the field default stays
`None` (a non-None value is still refused outside
`connectivity='delaunay_material'` and bound into the partial).

### 1.1 Is `keep_tied_simplices` dimension-general? (task 1)

Read and measured, no code change needed:

- Cocircular cells. On the 2D builder lattice (squares with a centre
  vertex) the two triangles on either side of every square edge have a
  common circumcircle (two corners and two cell centres form a rotated
  square): each cell is a pair, and both diagonals are Delaunay. The two
  triangles inside one square that share a centre-corner edge are not
  tied (far corner at 1.25 r^2). `_circumspheres`, the union-find over
  tied facets and `_measure` take `dim` from the arrays; the placeholder
  for a flat simplex (`np.eye(dim + 1, dim)`) is a proper triangle in 2D.
- Boundary edges instead of facets. `_facet_keys` gives the 3 edges of a
  triangle. A cocircular cell is a convex polygon, so every triangulation
  of it has the same outline: the set `differ` of `keep_tied_simplices`
  (facets on which the old and the new triangulation of a cell differ in
  ownership) is empty in 2D whenever the volume test passes. The 3D
  special case (two diagonals of a wall square, facets on the domain
  boundary) has no 2D counterpart, and a 2D wall (an edge) carries no tie.
- The volume test (`abs(a_vol.sum() - c_vol) <= tol * c_vol`) uses
  unsigned areas in 2D as it uses unsigned volumes in 3D.
- Measured on the refinement 2 column (41 vertices, 64 triangles,
  `test_2d_ties_keep_the_previous_simplices`): the first rebuild of the
  untouched lattice keeps all 64 triangles and all edges; four 1e-15
  shifts of the free vertices change none. With `'qhull'` the first
  rebuild swaps 24 diagonals (48 changed edges, 96 simplex keys in the
  symmetric difference) and 26, 32, 20, 28 of the 64 triangles change in
  the four shifted calls. The new test fails with `'qhull'` (its second
  half asserts exactly that the old behaviour re-decides).

### 1.2 The reconnection probe (task 3)

`test_domain_volume_and_frozen_set` asserted "probe must reconnect" on
the dented column; the only reconnection of that probe was qhull
re-deciding the cocircular pairs (38 edges), so with the tie rule nothing
changed. The assertion is kept. The probe is now the dent plus
`_shear_interior` (free vertices moved by `0.1 sin(pi x) y^2` sideways):

- on the sheared builder connectivity 13 interior edges violate the
  empty-circle criterion strictly (margin `(d^2 - r^2) / r^2` down to
  -0.50), and no four points stay cocircular: the smallest margin of the
  new triangulation is 1.6e-03, against the tie tolerance 1e-10;
- the rebuild changes 26 edges (13 flips), the same with `'previous'` and
  `'qhull'`.

Added assertions: exactly 26 changed edges, and a twin column rebuilt with
`delaunay_ties='qhull'` has the same simplices (no tie decided anything).
Nothing was removed or loosened; the volume, frozen-set, boundary-tag and
cache assertions that follow are unchanged and pass.

## 2. Reproducibility in 2D (task 4)

The pinned run: `remap_arm(PRESETS['hydrostatic_2D'])`, i.e. `dim=2,
phases='single', integrator='symplectic_euler',
connectivity='delaunay_material', remap='conservative',
redistribute_mass=True`, `delaunay_ties=None` (now `'previous'`) against
`.replace(delaunay_ties='qhull')`; refinement 2 (41 vertices),
uniform-density start, 40 acoustic times, 905 steps, alpha_art 0.5.

KE at 40 t_ac (the pinned quantity) / integrated l2 [Pa]:

| environment | `qhull` | `previous` |
|---|---|---|
| default kernel (SkylakeX), unshifted | 2.721558596040624e-06 / 177.88786719302598 | 1.407159497893853e-06 / 174.37127946948127 |
| `OPENBLAS_CORETYPE=Haswell`, unshifted | 2.721558595999211e-06 / 177.88786719305935 | 1.4071594978928225e-06 / 174.37127946958017 |
| `OPENBLAS_CORETYPE=Sandybridge`, unshifted | 2.721558595999211e-06 / 177.88786719305935 | 1.4071594978928225e-06 / 174.37127946958017 |
| 8 seeds of a 1e-15 shift, default kernel | 1.5839761949443732e-06 to 2.721558596068009e-06 / 173.43579905731767 to 177.88786719324912 | 1.4071594978868056e-06 to 1.407159497898617e-06 / 174.37127946950247 to 174.37127946963136 |
| the same 8 seeds, Haswell and Sandybridge (identical) | 1.5839761949593148e-06 to 2.7215585960803378e-06 / 173.43579905714563 to 177.88786719327322 | 1.4071594978838499e-06 to 1.4071594979002075e-06 / 174.37127946947473 to 174.37127946966396 |

Spread of KE at 40 t_ac: `qhull` 4.1e-17 across the three kernels
unshifted (the same branch) but 1.14e-06 (42 % of the pin) under the
shift; `previous` 1.0e-18 across kernels and 1.2e-17 to 1.6e-17 under the
shift (relative 1.2e-11). The pin tolerance is rel 1e-5 (1.4e-11
absolute).

The two branches of `qhull` under the shift (default kernel; seeds 0, 2,
7 and the unshifted run on the first, seeds 1, 3, 4, 5, 6 on the second):

| | branch A (the old pin) | branch B | `previous` (all 9 runs) |
|---|---|---|---|
| KE at 40 t_ac | 2.7216e-06 | 1.5840e-06 | 1.4072e-06 |
| l2 [Pa] | 177.8879 | 173.4358 | 174.3713 |
| max \|p V - int P dV\| | 11.6810 | 11.6668 | 11.6927 |
| max\|u\| end | 2.797e-04 | 1.072e-04 | 1.064e-04 |
| max\|u\| peak | 0.2028251939958 | 0.2028390703682 | 0.2029544789831 |
| changed edges / rebuilds that reconnect | 154 / 28 of 905 | 228 / 45 of 905 | 72 / 11 of 905 (last at step 683) |
| mass moved per step, mean of the last 10 steps | 4.2e-03 | 1.0e-02 | 0 |

Not process dependent (protocol rule 8): the `previous` value is the same
in the forked workers of the diagnose script, inside the test class and
in the whole slow battery (1.407159497893853e-06 in all).

`PIN_UMAX` run (`test_material_delaunay.py`, 6 t_ac) on the three kernels:
`previous` 0.2029544789831138 / 0.9951490775167587 on all three;
`qhull` 0.20282519399577323 on all three, volume 0.9951477300454616
(SkylakeX) and 0.9951477300454619 (Haswell, Sandybridge).

## 3. `'qhull'` reproduces the old numbers to the bit

`.replace(delaunay_ties='qhull')` takes the code path of HEAD (the lane
changed only what `None` resolves to). Shown on the two 2D pinned runs,
live tree with the option against an export of HEAD (`git archive HEAD
ddgclib`, default arguments), same machine, same kernel:

| run | HEAD `728263b`, default | live tree, `.replace(delaunay_ties='qhull')` | recorded pin |
|---|---|---|---|
| `TestColumnThroughTheIntegrator` material arm, max\|u\| peak | 0.20282519399577323 | 0.20282519399577323 | 0.20282519399577198 |
| the same, volume | 0.9951477300454616 | 0.9951477300454616 | 0.995147730045464 |
| `hydrostatic_2D` remap arm, refinement 2, KE at 40 t_ac | 2.721558596040624e-06 | 2.721558596040624e-06 | 2.721558596123262e-06 |
| the same, integrated l2 [Pa] | 177.88786719302598 | 177.88786719302598 | not pinned |

The recorded pins differ from what this machine gave at HEAD in the last
digits (6e-15 and 3e-11 relative, inside their tolerances 1e-6 / 1e-9 /
1e-5): they were recorded by lane P on its machine and tree (lane
V-review measured 2.721558596040624e-06 with `remap_unchanged='keep'` and
2.7215585961848294e-06 with `'reconstruct'` and did not re-pin). Bit
identity is therefore shown against HEAD on this machine, not against the
recorded digits.

## 4. Re-pins with the analytical comparison (task 2)

Every pin the flip moves, found by running the fast and the slow suite on
the flipped tree (3 failures: the two pin tests below and the probe of
section 1.2; nothing else moved).

### 4.1 `PIN_2D_REMAP_KE_40`: 2.721558596123262e-06 -> 1.407159497893853e-06

A/B through the preset (`remap_arm(PRESETS['hydrostatic_2D'])` against
`.replace(delaunay_ties='qhull')`; fixed-connectivity preset for scale),
integrated comparison with the analytical compressible hydrostatic
profile (`column_errors`: `ddgclib.analytical.integrated_l2_norm` /
`integrated_pressure_error`; rho g H = 9810 Pa), default kernel, one run
per arm except where a band is given:

| refinement, horizon | arm | KE end | l2 [Pa] | l2 interior [Pa] | max_int | max\|u\| end | changed edges |
|---|---|---|---|---|---|---|---|
| 2, 40 t_ac (pinned) | preset (`dual_only`) | 9.87276507002688e-07 | 139.3408 | 13.0811 | 10.2969 | 2.031e-04 | 0 |
| 2, 40 t_ac | remap `qhull`, 9 runs | 1.5840e-06 or 2.7216e-06 | 173.4358 or 177.8879 | 131.5160 or 137.8992 | 11.6668 or 11.6810 | 1.072e-04 or 2.797e-04 | 228 or 154 |
| 2, 40 t_ac | remap `previous`, 9 runs | 1.407159497893853e-06 | 174.3713 | 132.6613 | 11.6927 | 1.064e-04 | 72 |
| 3, 40 t_ac | preset | 1.0038522875989369e-05 | 51.2564 | 9.1673 | 1.3087 | 5.869e-04 | 0 |
| 3, 40 t_ac | remap `qhull` | 1.2318790574532007e-05 | 63.0965 | 48.1487 | 1.3348 | 5.995e-04 | 678 in 74 of 1810 |
| 3, 40 t_ac | remap `previous` | 1.1404360316663062e-05 | 62.5881 | 47.6810 | 1.3113 | 5.617e-04 | 292 in 39 of 1810 |
| 3, 100 t_ac | remap `qhull` | 3.0823479724284005e-06 | 57.1954 | 40.2210 | 1.2906 | 3.470e-04 | 688 in 79 of 4525 |
| 3, 100 t_ac | remap `previous` | 3.032537185715078e-06 | 57.5205 | 40.7938 | 1.2723 | 3.456e-04 | 300 in 41 of 4525 |
| 3, 200 t_ac | remap `qhull` | 2.8467045768301723e-07 | 56.6140 | 39.3207 | 1.2866 | 1.195e-04 | 688 in 79 of 9051 |
| 3, 200 t_ac | remap `previous` | 2.9748462288741707e-07 | 56.5956 | 39.2988 | 1.2836 | 1.189e-04 | 304 in 42 of 9051 |

Reading, pinned run: against branch A (the branch the old pin sat on)
`previous` is better in l2 (-2.0 %), KE (-48 %) and max|u| (-62 %) and
worse in the largest cell error (+0.10 %); against branch B it is WORSE
in l2 (+0.54 %) and in the largest cell error (+0.22 %) and better in KE
(-11 %) and max|u| (-0.7 %). Refinement 3: better at 40 t_ac in every
column; at 100 t_ac l2 is WORSE by 0.57 % (57.52 against 57.20), KE and
the largest cell error better; at 200 t_ac l2 and the largest cell error
are better, KE WORSE by 4.5 %. The refinement 3 `qhull` rows are single
realisations. The remap arm stays above the fixed-connectivity preset in
l2 with either value (the interior part: 132 against 13 Pa); that is the
remap arm's own offset, not the ties.

### 4.2 `PIN_UMAX` 0.20282519399577198 -> 0.2029544789831138, `PIN_VOLUME` 0.995147730045464 -> 0.9951490775167587

Run of `TestColumnThroughTheIntegrator` (unit square, refinement 2, 6
acoustic times, `SolverMethods(dim=2, connectivity='delaunay_material',
remap='conservative', redistribute_mass=True)`; not a preset-named case,
the A/B is the default against `.replace(delaunay_ties='qhull')`).
Analytical values: the settled column has volume 1 - rho g H / (2 K) =
0.995 and bottom pressure rho g H; at 6 t_ac the column is still ringing,
so these are mid-ringing comparisons:

| arm | max\|u\| peak | volume | \|volume - 0.995\| | p_bottom / (rho g H) | max\|u\| end |
|---|---|---|---|---|---|
| `dual_only` (fixed connectivity) | 0.1951860472291084 | 0.9951209955999524 | 1.210e-04 | 0.991856 | 5.252e-03 |
| material, `qhull` | 0.20282519399577323 | 0.9951477300454616 | 1.477e-04 | 0.970019 | 9.652e-03 |
| material, `previous` (default) | 0.2029544789831138 | 0.9951490775167587 | 1.491e-04 | 0.969627 | 9.850e-03 |

`previous` is WORSE here in every column: volume error +0.9 %, bottom
pressure error 3.037 % against 2.998 % (+1.3 %), end velocity +2.0 %,
peak further from the fixed-connectivity arm (+3.98 % against +3.91 %).
The other assertions of the class (`rel=0.1` to the fixed arm, `abs=1e-4`
on the volume, `rel=0.05` on the bottom pressure) pass unchanged.

### 4.3 Static capillary rise, remap arm (unpinned; lane I section 5.1, the reviewer's addendum of lane H)

`remap_arm(PRESETS['capillary_rise_static_2D'])` / `..._3D` against
`.replace(delaunay_ties='qhull')`; `young_laplace` start, alpha_art 0.05;
`static_errors`: volume-averaged height against the compressible
Young-Laplace reference, integrated pressure against P(y)
(`ddgclib.analytical`). One run per arm, default kernel.

| case | arm | h_mean [m] | h_error_rel | shape RMS [m] | p_l2 [Pa] | p_max_int | KE end | max\|u\| end |
|---|---|---|---|---|---|---|---|---|
| 2D, refinement 2, 300 t_ac | preset (`dual_only`) | 3.694613e-03 | +2.9117e-03 | 5.646e-05 | 2.99369 | 4.4348e-06 | 1.337e-11 | 1.094e-04 |
| 2D | remap `qhull` | 3.872564317e-03 | +5.121703e-02 | 2.032503e-04 | 3.19593 | 3.702216e-06 | 6.475e-14 | 4.598e-06 |
| 2D | remap `previous` | 3.872563209e-03 | +5.121673e-02 | 2.032494e-04 | 3.18355 | 3.702232e-06 | 6.489e-14 | 4.595e-06 |
| 3D, refinement 1, 20 t_ac | preset (`dual_only_bare`) | 7.841487e-03 | +6.43363e-02 | 5.424e-04 | 2.66580 | 8.447e-09 | 8.347e-12 | 7.989e-04 |
| 3D | remap `qhull` | 7.848274e-03 | +6.52574e-02 | 5.487e-04 | 2.63026 | 1.4282e-08 | 1.0721e-11 | 9.341e-04 |
| 3D | remap `previous` | 7.848855e-03 | +6.53363e-02 | 5.495e-04 | 2.63764 | 1.5014e-08 | 1.1197e-11 | 9.629e-04 |

2D: the same to 6e-06 in the height (the lane I number 3.872564e-03,
+5.1e-02 stands), p_l2 0.39 % better, p_max_int 4e-06 WORSE, KE 0.2 %
WORSE. 3D (the default there since lane H; re-measured, equal to the
reviewer's digits): marginally WORSE than qhull in every column
(h_error_rel +0.12 %, p_max_int +5.1 %, KE +4.4 %, max|u| +3.1 %, p_l2
+0.28 %); the reviewer's band of qhull over three kernels is h_error_rel
0.0652574 to 0.0652665, p_max_int 1.4282e-08 to 1.4932e-08, KE
1.0721e-11 to 1.1097e-11, max|u| 9.341e-04 to 9.481e-04, p_l2 2.6303 to
2.6844, and `previous` is reproducible to 1e-12 across kernels
(reviewer, not repeated). The remap arm is the measured-worse arm of
this case with either value (the preset is `dual_only`).

## 5. The stale 3D (and 2D) remap-arm numbers (task 5)

### 5.1 Re-measured with the current default

`remap_arm(PRESETS['hydrostatic_3D'])` (default = `'previous'`) and
`.replace(delaunay_ties='qhull')` (one realisation each, default kernel;
the qhull value is one of a band, lane H section 2). "env" is the largest
max|u| of a window.

| run | quantity | number in the earlier log | `qhull` now | `previous` now |
|---|---|---|---|---|
| 3D refinement 2, drop, 40 t_ac | env of the last tenth (lane T `hydro3d_remap_40tac`) | 1.7288121037225635e-03 (before lane Q's exact faces) | 1.5434392190522015e-03 | 1.4882395463581492e-03 |
| | env 36 to 40 t_ac (lane P section 11) | 1.718e-03 / 1.728e-03 / 1.728e-03 | 1.5438563111538188e-03 | 1.4889149135880262e-03 |
| | max\|u\| peak -> end (lane P section 5) | 0.1566 -> 1.597e-03 | 0.15269571220608844 -> 1.470e-03 | 0.1525294242861752 -> 1.434e-03 |
| | l2 / max_int (lane P section 5) | 173.4 Pa / 4.246 | 176.776 / 4.298 | 173.657 / 4.446 |
| 3D refinement 2, drop, 100 t_ac | env of the last 4 t_ac (lane P: 5.651e-04 / 5.575e-04; METHODS.md "5.6e-4 to 5.7e-4") | | 5.549923608034636e-04 | 6.532229403331042e-04 |
| | l2 / max_int / KE end | not recorded | 152.491 / 3.566 / 2.0477e-06 | 149.184 / 3.552 / 2.7430e-06 |
| 3D refinement 2, equilibrium start, 40 t_ac | env of the last 4 t_ac (lane P: 7.0165e-07; METHODS.md "floor 9.9e-7") | | 6.313207085901151e-07 | 5.006026697252763e-07 |
| | l2 / max_int | not recorded | 0.7824 / 7.008e-03 | 0.7958 / 7.459e-03 |
| | changed edges | | 51226 in 739 of 739 | 356 in 7 of 739 |
| 3D refinement 1, drop, 40 t_ac (lane Q section 5.1) | max\|u\| peak | 0.0971664601801251 (`p_ij_ring`) | 0.09716646018013729 | 0.09694997056886807 |
| | KE end / l2 | 1.0457e-04 / 2120.6 | 8.6347e-05 / 2173.98 | 8.5895e-05 / 2246.98 |
| | changed edges | | 1216 in 239 of 370 | 32 in 2 of 370 |

Against the analytical profile `previous` is WORSE than this qhull
realisation in: the 100 t_ac envelope (+18 %) and KE (+34 %); l2 and the
largest cell error of the equilibrium start (+1.7 % / +6.4 %); l2 of
refinement 1 (+3.4 %); the largest cell error at 40 t_ac (+3.4 %, lane H).
So is the refinement 1 envelope (1.903e-03 against 1.882e-03, +1.2 %).
It is better in l2 at 40 and 100 t_ac (-1.8 % / -2.2 %) and in the
envelopes of the 40 t_ac runs at refinement 2 (-3.6 %, equilibrium start
-21 %). Lane H's verdict stands: a reproducibility
fix at an accuracy that is the same to a few percent.

2D, the unpinned remap numbers of the METHODS.md `Hydrostatic_2D` row
(refinement 3, 145 vertices; "1.2e-4 at 200 t_ac, noise floor 2.3e-6"):
200 t_ac env of the last 4 t_ac 1.2386e-04 (`previous`) / 1.2441e-04
(`qhull`); the other rows are in section 4.1; the equilibrium start is
section 5.2.

### 5.2 A lattice at rest in 2D: the rule does not apply (known limit)

`remap_arm(PRESETS['hydrostatic_2D'])`, refinement 3, equilibrium start,
100 t_ac (4525 steps), unshifted and 8 seeds of a 1e-15 shift:

| | `qhull` (9 runs) | `previous` (9 runs) |
|---|---|---|
| changed edges | 100074 to 112420 | 116136 (8 runs), 116120 (seed 7) |
| rebuilds that reconnect | 4488 to 4507 of 4525 | 4468 of 4525 |
| l2 [Pa] | 39.358 (unshifted, seed 3) to 46.078 | 41.93530096 (8 runs, 8 digits), 43.19246 (seed 7) |
| max_int | 1.24312 to 1.24333 | 1.24326 (8 runs), 1.24324 |
| KE end | 1.549e-11 to 7.627e-11 | 5.3542e-11 (8 runs), 4.654e-11 |
| env of the last 4 t_ac | 1.854e-06 to 3.298e-06 | 2.3045e-06 (8 runs), 2.653e-06 |

The vertices oscillate around the lattice positions at 1e-06 m/s, so the
cocircular pairs pass through the tie in both directions and the
diagonals flip by the strict criterion: both values of the axis reconnect
in nearly every rebuild. `previous` is reproducible in 8 of 9 runs here
(not all 9), and its l2 lies inside the qhull band, above the unshifted
qhull run (+6.5 %). Against that one unshifted `qhull` run `previous`
is also 2.3 times higher in KE (5.3542e-11 against 2.3341e-11) and 7.4 %
higher in the envelope of the last 4 t_ac (2.3045e-06 against
2.1450e-06); both lie inside the 9-run `qhull` bands of the table. In 3D the same start reconnects 7 times (section
5.1), because there the walls hold exact ties. A hysteresis (keep the
previous simplices while the violation is below a threshold) would be a
different method; not attempted.

### 5.3 Marked, not re-measured

Measured with qhull's ties and still reproducible by
`.replace(delaunay_ties='qhull')` up to the round-off band of lane H
section 2 (3D) or the two branches of section 2 here (2D); each log
carries a dated note pointing here:

- lane P (`laneP-hydrostatic-library-integrators.md`): the remaining 3D
  and 2D remap rows of `diagnose_column.py arms` / `remap` (settled
  max|a|, the domain-volume change per call 1.2e-6 / 1.6e-6, the
  refinement 1 volume offset 0.99713, the wall times).
- lane T (`laneT-deterministic-iteration-order.md`): the digests of
  `hydro3d_remap`, `hydro3d_remap_r1`, `hydro3d_remap_40tac`,
  `pin_hydro3d_remap`, `hydro2d_remap` and the 150-step KE 2.804e-04.
- lane Q (`laneQ-exact-simplex-dual-face-areas.md`): the `remap/<arm>`
  rows of `diagnose_3d_edge_area_source.py` other than the refinement 1
  row above, and the 1e-15 sensitivities of `pin_hydro3d_remap`.
- lane O (`cases_dynamic/diagnose_area_orientation.py`): its 2D
  `delaunay_material` arm.
- lane V-review: 2.721558596040624e-06 / 177.887867 Pa for the 2D remap
  arm (equal to branch A above).

## 6. Ties on the plain `connectivity='delaunay'` path (task 6)

`cases_dynamic/diagnose_delaunay_ties.py plain --steps 100` and
`droplet_pin`. A tie is counted as in `keep_tied_simplices`: an interior
facet of the Delaunay triangulation of the vertex cloud whose far vertex
is on the circumsphere of the other owner to 1e-10 of its squared radius.

| | 2D droplet, `PRESETS['oscillating_droplet_2D']`, refinement 3/3 (the pinned runner) | 2D dam break, `PRESETS['dam_break_2D']`, refinement 3 (the runner default) |
|---|---|---|
| vertices / Delaunay simplices / builder edges | 317 / 600 / 916 | 145 / 256 / 400 |
| tied facets: builder mesh, after steps 1 to 10 | 100, 100, 100, 98, 96, 92, 84, 80, 80, 80, 80 | 0 at every step |
| tied facets after step 100 | 24 | 0 |
| edges changed by steps 1 to 10 | 0, 0, 48, 14, 26, 4, 4, 8, 20, 4 | 0 |
| edges changed over 100 steps | 416 in 37 steps | 0 |
| 8 seeds of a 1e-15 shift: edges that differ from the unshifted run after step 1 / at most / after step 100 | 0 / 32 to 42 / 0 | 0 / 0 / 0 |
| first step with a difference, steps with one | step 3 (all seeds), 29 to 37 of 100 | none |
| end scalars over the 9 runs (relative spread) | KE 1.0e-04, R_max 2.1e-08, mass 1.0e-14 | KE 8.5e-14 |

So the dam break is not tie-decided, and the 2D droplet default is: a
ninth of its builder facets is tied, and from the third step on round-off
decides up to 42 edges.

What that does to the pinned droplet score (the full runner, 1839 steps,
unshifted and 8 seeds; `PRESETS['oscillating_droplet_2D']`):

| score | unshifted (= the pin) | range over 9 runs, default kernel | relative spread | unshifted, Haswell |
|---|---|---|---|---|
| l2 against Rayleigh-Lamb | 0.03884136316899254 | 0.03883918159278458 to 0.03884136316899254 | 5.6e-05 | 0.038841363169171146 |
| l2 two-fluid | 0.023062128950394195 | 0.023059751928194188 to 0.023062128950394195 | 1.0e-04 | 0.023062128950580657 |
| linf | 0.0559633547893186 | 0.05596077043596229 to 0.0559633547893186 | 4.6e-05 | 0.055963354789492076 |
| tail | 1.3936743069474324 | 1.3936569884697994 to 1.3936743069474324 | 1.2e-05 | 1.3936743069461104 |
| tail deviation two-fluid | -0.16957795866577374 | -0.16958827789574438 to -0.16957795866577374 | 6.1e-05 | -0.16957795866656267 |

(Haswell, 9 runs: l2 0.038839181592984336 to 0.038841363169171146, the
same relative spread 5.6e-05; every seed agrees with the default kernel
to 1.2e-11 relative.) In both tables the unshifted run is the largest l2
of the nine.

Correction of 2026-12-05 (review fix round 1): the first version of this
table (l2 0.038838773697384 to 0.03884136316899254, 6.7e-05; Haswell up
to 0.03884162343894497; "700 tolerances") came from a defect of
`_droplet_pin_job`: it replaced the runner's module-level setup by its
shifting wrapper and never put it back, so a pool worker that ran a
second job shifted the mesh twice with two seeds, and the result depended
on `--procs`. The job now restores the setup and the mode runs every job
in a fresh process (`maxtasksperchild=1`); `--procs 5` and `--procs 7`
give byte-identical `droplet_pin.json`, and seeds 0 to 3 equal the
reviewer's values.

Decision: the rule was NOT moved into the shared rebuild. The effect on
the accuracy against the reference is 6e-05 of the score, three orders
below any difference between methods the campaign decides on (percent).
The pin itself (tolerance 1e-7) is reproduced unshifted on both kernels
(4.6e-12 apart), so no test is at risk today; but the pin is 560 times its tolerance away from a run that
differs by one ulp in a coordinate, so a change of a summation order
upstream can move it by up to 6e-05 without being a regression. Moving
`keep_tied_simplices` into `_retopologize` / `_retopologize_multiphase`
would re-pin the main benchmark and has to deal with what the multiphase
rebuild does to the simplices (merge, interface vote, per-phase split);
that is a lane of its own (follow-up 1).

## 7. Pins

| name | old | new | reason |
|---|---|---|---|
| `PIN_2D_REMAP_KE_40` (`test_case_hydrostatic.py`) | 2.721558596123262e-06 | 1.407159497893853e-06 | `delaunay_ties='previous'` is the 2D default; the old value was one of two branches of qhull's ties |
| `PIN_UMAX` (`test_material_delaunay.py`) | 0.20282519399577198 | 0.2029544789831138 | the same |
| `PIN_VOLUME` (`test_material_delaunay.py`) | 0.995147730045464 | 0.9951490775167587 | the same run |

Every other pin in `ddgclib/tests` is bit-identical (fast and slow
batteries, section 9). No baseline JSON with a methods block is affected
(the droplet baselines do not use `delaunay_material`). The presets
`hydrostatic_2D` and `capillary_rise_static_2D` (`dual_only`) never
rebuild and are untouched.

## 8. Measured DO-NOTs and known limits

- DO NOT read the old 2D pin as the qhull value: it is one of two
  branches (2.7216e-06 / 1.5840e-06), chosen by a 1e-15 shift.
- DO NOT expect the rule to quiet a 2D lattice at rest (section 5.2):
  the flips there are strict, 116136 changed edges with the rule.
- The rule is not an accuracy method. Where it is worse against an
  analytical solution, by at most a few percent, is listed in sections
  4 and 5.1.
- Tie tolerance: 1e-10 of the squared circumradius of the simplex, not an
  axis. Relative, so for a sliver with a very large circumradius it is a
  loose absolute distance: a neighbour that is not cospherical can be
  grouped into the cell and the previous simplices kept (hysteresis;
  reviewer of lane H: no Delaunay violation beyond -2.4e-15 seen). A
  genuine flip is delayed by at most the step in which the configuration
  passes within 1e-10 of cospherical.
- Not bit-identical across BLAS kernels even with the rule in 2D (KE at
  40 t_ac 1.0e-18 apart, 7e-13 relative), as in 3D.
- Only `connectivity='delaunay_material'` has the rule (section 6).
- The dynCA runners, `src/_setup_dynca.py` and
  `cases_dynamic/capillary_rise_energy_grad/` do not use
  `delaunay_material`: the lane cannot move their numbers. The static
  capillary rise runners move only with `--arm remap` (section 4.3).
- hyperct is not modified.

## 9. Tests

- Fast (`-m "not slow"`): 1367 passed, 1 skipped, 48 deselected, 2 xfailed, no failure (171 s). One more than the baseline 1366: the new `test_2d_ties_keep_the_previous_simplices`. Before the re-pins the flipped tree failed exactly three fast tests (`test_domain_volume_and_frozen_set` on "probe must reconnect", `test_delaunay_ties_axis_binding_and_refusals` on the 2D default, `test_material_arm_pinned`).
- Slow (`-m slow`): 47 passed, 1370 deselected, 1 xfailed, no failure (2209 s), the baseline counts. Before the re-pin the flipped tree failed exactly one slow test (`TestColumnSettlesOver40AcousticTimes::test_remap_arm_settles_like_the_fixed_connectivity` on `PIN_2D_REMAP_KE_40`, obtained 1.407159497893853e-06). `test_case_hydrostatic.py`, `test_material_delaunay.py` and `test_determinism.py` (fast and slow) also pass under `OPENBLAS_CORETYPE=Haswell`: 60 passed.
- hyperct: not touched, suite not run.
- After review fix round 1 (2026-12-05; only the diagnose script, the evidence text of the axis, one test comment and the documents changed): fast 1367 passed, 1 skipped, 48 deselected, 2 xfailed, no failure (172 s); slow 47 passed, 1370 deselected, 1 xfailed, no failure (2225 s). The independent reviewer measured the same counts on the tree before the fix.

## 10. Reproduce

```bash
PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python
cd /home/stefan_endres/projects/ddgclib
OUT=/home/stefan_endres/scratch/ddgclib-lanes-7/laneK
# sections 2 and 4.1: the pinned 2D run, refinement 2 and 3, 8 seeds (40 s)
$PY cases_dynamic/Hydrostatic_column/diagnose_column.py ties --only hydrostatic_2D --procs 8 --out $OUT/ties2d
OPENBLAS_CORETYPE=Haswell $PY cases_dynamic/Hydrostatic_column/diagnose_column.py ties --only hydrostatic_2D --procs 8 --out $OUT/ties2d_Haswell
OPENBLAS_CORETYPE=Sandybridge $PY cases_dynamic/Hydrostatic_column/diagnose_column.py ties --only hydrostatic_2D --procs 8 --out $OUT/ties2d_Sandybridge
# section 4.2 (5 s; also under OPENBLAS_CORETYPE)
$PY cases_dynamic/diagnose_delaunay_ties.py material_pin --out $OUT/material_pin
# section 4.3 (8 min in 2D, 1 min in 3D)
$PY cases_dynamic/diagnose_delaunay_ties.py caprise --dim 2 --n-tac 300 --out $OUT/caprise
$PY cases_dynamic/diagnose_delaunay_ties.py caprise --dim 3 --n-tac 20 --out $OUT/caprise
# section 5.1 (3 min) and 5.2 (5 min)
$PY cases_dynamic/diagnose_delaunay_ties.py stale --out $OUT/stale
$PY cases_dynamic/diagnose_delaunay_ties.py stale --eq-seeds --out $OUT/stale
# section 6 (10 s; 5 min)
$PY cases_dynamic/diagnose_delaunay_ties.py plain --steps 100 --out $OUT/plain
$PY cases_dynamic/diagnose_delaunay_ties.py droplet_pin --out $OUT/droplet_pin
# section 3: HEAD before the lane (read-only export)
mkdir -p $OUT/head && git archive 728263b ddgclib | tar -x -C $OUT/head
(cd $OUT && $PY -c "
import sys; sys.path.insert(0, '$OUT/head')
from ddgclib.methods import SolverMethods
from ddgclib.tests.test_material_delaunay import TestColumnThroughTheIntegrator as T
u, vol, p, _ = T()._run(SolverMethods(dim=2, connectivity='delaunay_material', remap='conservative', redistribute_mass=True))
print(repr(float(u.max())), repr(vol))")
# the tests
$PY -m pytest ddgclib/tests/test_material_delaunay.py -q -p no:cacheprovider
$PY -m pytest "ddgclib/tests/test_case_hydrostatic.py::TestColumnSettlesOver40AcousticTimes" -m slow -q -p no:cacheprovider
```

The old behaviour in any run: `methods.replace(delaunay_ties='qhull')`
(a `UserWarning` names the status `broken`).

## 11. Follow-ups

1. A tie rule for the plain rebuild (`_retopologize`,
   `_retopologize_multiphase`) behind the same axis: the 2D droplet
   default is tie-decided on its builder mesh (section 6); it would
   re-pin the main benchmark, by about 6e-05.
2. The 2D lattice at rest (section 5.2): a hysteresis for strict flips of
   near-cocircular cells, if the remap arm from the equilibrium start is
   ever needed quiet.
3. Carried from lane H: the residual max|u| of the 3D remap arm (4.9
   times the preset at 40 t_ac although it no longer reconnects).
