# laneH: the 3D hydrostatic remap pin was decided by Delaunay ties; the rebuild now keeps the previous simplices of a tied cell

Date: 2026-12-04, the owner's workstation (conda env `ddg`: Python 3.13,
numpy with OpenBLAS, default kernel SkylakeX; the live hyperct tree, not
modified). HEAD before the lane: ddgclib `b6ab478`, hyperct master.
Every number is from this lane's own runs on the live tree unless it is
marked "investigator" (the parallel report
`/home/stefan_endres/scratch/ddgclib-lanes-6/hydro3d/REPORT.md`, whose
patch `fix.patch` is the starting point of the library change).

## 0. Verdict

- **Cause.** `ddgclib/tests/test_case_hydrostatic.py::TestColumn3D::
  test_remap_arm_holds_the_3d_column` was red because its pin could not
  be reproduced on any machine but the one that recorded it. No commit
  moved it. The run (`hydrostatic_3D` remap arm:
  `connectivity='delaunay_material'`, `remap='conservative'`, refinement
  2, 189 vertices, 37 steps) rebuilds a Delaunay triangulation every
  step, and on the structured column the 4 corners of every frozen wall
  square and the cube centre behind it are cospherical at every step.
  Both diagonals of the square are Delaunay; qhull picks one by
  round-off. All 37 rebuilds reconnect, the conservative remap moves
  2.2 % of the total mass between vertices per step, and a one-ulp
  difference (another BLAS kernel) picks other diagonals.
- **Fix (outcome 1 of the brief: at the cause, in the library).** New
  axis `delaunay_ties` of `retopologize_material_delaunay`. `'previous'`
  (the 3D default) keeps the previous simplices of every tied Delaunay
  cell (`ddgclib/methods/_retopo.py:keep_tied_simplices`); `'qhull'` is
  the old behaviour, registered `broken`, reachable by
  `.replace(delaunay_ties='qhull')`. 2D keeps `'qhull'` (the field
  default `None` resolves by dimension), so no 2D number moves.
- **Re-pin** (the only two pins that move):

  | pin (`test_case_hydrostatic.py`) | old (lane Q, another machine) | measured here before the lane (`qhull`) | new (`previous`) |
  |---|---|---|---|
  | `PIN_3D_REMAP_UMAX_PEAK` | 0.15305813130485327 | 0.15269571220608844 | 0.1525294242861752 |
  | `PIN_3D_REMAP_KE_END` | 0.528851067635385 | 0.5287639953025952 | 0.5299813807996917 |

  Tolerance unchanged (rel 1e-6). No assertion removed.
- **Why the new value is the right one.** It is the only reproducible
  one (section 2), and against the analytical compressible hydrostatic
  profile it is no worse than the old arm (section 3): at 40 acoustic
  times the integrated l2 error, the kinetic energy and max|u| lie below
  the whole round-off band of the `qhull` arm; the largest single-cell
  error is 3 % above it.

## 1. What changed and where

| file | change |
|---|---|
| `ddgclib/methods/_retopo.py` | new `_circumspheres`, `_once`, `keep_tied_simplices(HC, old, dim, tol=1e-10)`; `retopologize_material_delaunay(..., delaunay_ties=None)` calls it after the peel when the resolved value is `'previous'` (None: 3D `'previous'`, 2D `'qhull'`) and leaves the value on `HC._delaunay_ties` |
| `ddgclib/methods/_axes.py` | axis `delaunay_ties` (group connectivity; options `None` validated, `'previous'` validated, `'qhull'` broken) with the evidence below |
| `ddgclib/methods/_config.py` | field `SolverMethods.delaunay_ties: str \| None = None`; refused unless `connectivity='delaunay_material'`; `retopologize_fn()` binds it into the partial when not None (a config with nothing to bind still returns the bare function) |
| `ddgclib/methods/_effective.py` | `effective_methods` reports `delaunay_ties` (what the last material rebuild ran) |
| `ddgclib/tests/test_material_delaunay.py` | `test_3d_ties_keep_the_previous_simplices` (four 1e-15 shifts of a refinement 2 box leave the 768 tetrahedra unchanged; with `'qhull'` 58, 78, 44, 46 of them change, and one `'qhull'` call at the end must change the set); `test_delaunay_ties_axis_binding_and_refusals` |
| `ddgclib/tests/test_case_hydrostatic.py` | the two re-pins, docstring and pin comments |
| `cases_dynamic/Hydrostatic_column/diagnose_column.py` | mode `ties` (every measurement of this log) |
| `METHODS.md`, `debugging_plan.md` | regenerated / status entry |

How `keep_tied_simplices` decides. The new simplices are grouped into
Delaunay cells: two simplices that share a facet are linked when the far
vertex of one is on the circumsphere of the other to 1e-10 of the
squared radius (exact ties give about 1e-15; one time step of the column
moves a vertex by about 1e-3 of an edge). For a cell of two or more
simplices the previous simplices whose vertices all lie in the cell are
collected. They replace qhull's when none is flat, their volume is the
cell's (1e-10 relative) and the facets on which the two triangulations
differ have no owner outside the cell (so they are domain boundary: the
two diagonals of a wall square). Every triangulation of a cospherical
cell is Delaunay, so the result is still a Delaunay triangulation. Edges
are connected / disconnected to match; iteration is in list order, never
in `id()` order (lane T).

## 2. Reproducibility (the pinned run: refinement 2, uniform-density start, 2 acoustic times, 37 steps)

`SolverMethods`: `remap_arm(PRESETS['hydrostatic_3D'])`, i.e.
`dim=3, phases='single', integrator='symplectic_euler',
connectivity='delaunay_material', remap='conservative',
redistribute_mass=True, edge_area_source='p_ij_simplex'`, with
`delaunay_ties=None` (resolves to `'previous'`) against
`.replace(delaunay_ties='qhull')`.

max|u| peak / KE end:

| environment | `qhull` (before the lane) | `previous` (now) |
|---|---|---|
| default kernel (SkylakeX), also `OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=12345`, also inside pytest | 0.15269571220608844 / 0.5287639953025952 | 0.1525294242861752 / 0.5299813807996917 |
| `OPENBLAS_CORETYPE=Haswell`, `Zen`, `Nehalem` (identical) | 0.15275751113121536 / 0.5288223261372464 | 0.15252942428619026 / 0.529981380799786 |
| `OPENBLAS_CORETYPE=Sandybridge` | 0.15277807434119478 / 0.529270745105455 | 0.1525294242861972 / 0.5299813807997941 |
| 8 seeds of a 1e-15 shift of the interior vertices, default kernel | 0.15260174907471286 to 0.1530447139893388 / 0.5289017731000445 to 0.5293916542772314 | 0.1525294242861631 to 0.1525294242861908 / 0.5299813807996943 to 0.5299813807998629 |
| the same 8 seeds, Haswell | 0.1525740819729762 to 0.15306718714349138 | 0.15252942428615562 to 0.1525294242861929 |
| the same 8 seeds, Sandybridge | 0.1525842257267595 to 0.15307909187739963 | 0.15252942428615293 to 0.1525294242861974 |
| the machine that pinned it (lane Q log) | 0.15305813130485327 / 0.528851067635385 | not run there |

Spread of the peak: `qhull` 8.2e-5 across kernels and 4.4e-4 to 4.9e-4
under the shift; `previous` 2.2e-14 across kernels and 2.8e-14 to
4.4e-14 under the shift (KE end 1.7e-13 to 2.8e-13). The pin tolerance
is 1.5e-7 absolute.

Connectivity and remap activity of the same run (edges = size of the
symmetric difference of the edge set across one rebuild; mass moved =
half the sum of |dm| over the vertices divided by the total mass):

| | `qhull` | `previous` |
|---|---|---|
| rebuilds that change an edge | 37 of 37 | 5 of 37 (steps 1 to 5) |
| edges changed, summed | 3006 | 320 |
| mass moved per step, mean / mean of the last 10 steps | 2.18e-2 / 1.72e-2 | 5.3e-3 / 0 |
| simplices at the end | 768 | 768 |
| mass drift | -2.2e-15 | 2.4e-15 |

At 40 acoustic times (739 steps): 54756 changed edges in 739 of 739
rebuilds against the same 320 in the first 5.

Not process dependent before or after (protocol rule 8): the value is
the same alone, in the test class, in the whole slow battery and in a
forked worker of the diagnose script; the dependence was on the
arithmetic of the BLAS kernel.

The investigator's exported-tree runs gave the `qhull` value
0.15269571220608844 on every pair from the pin commit (ddgclib `386a308`
+ hyperct `48d163a`) to HEAD, and exact rational arithmetic gives an
insphere determinant of 0 for the flipped cells (investigator, not
repeated here). That the pin machine decided the ties differently is
inferred from this sensitivity; it was not re-run there.

## 3. Accuracy against the analytical solution (integrated, `ddgclib.analytical` through `column_errors`; rho g H = 9810 Pa)

hydrostatic_3D, refinement 2, uniform-density start. `l2` is the
volume-weighted integrated L2 pressure error against the compressible
hydrostatic profile over the free vertices, `max_int` is
max |p_i V_i - int P dV|; the analytical state is at rest, so KE and
max|u| are errors too.

| t_ac | arm | l2 [Pa] | l2 interior [Pa] | max_int | KE end | max\|u\| end | mass drift |
|---|---|---|---|---|---|---|---|
| 2 | preset (fixed connectivity, `dual_only_bare`) | 1884.8381 | 1960.8949 | 37.6528 | 0.5733219073980381 | 8.648e-2 | 0 |
| 2 | remap `qhull` | 1723.3635 | 1767.1678 | 20.5726 | 0.5287639953025952 | 8.688e-2 | -2.2e-15 |
| 2 | remap `previous` | 1724.5033 | 1768.5980 | 20.5497 | 0.5299813807996917 | 8.625e-2 | 2.4e-15 |
| 10 | preset | 261.8453 | 270.4385 | 4.4968 | 1.4228761489057634e-4 | 1.287e-3 | 0 |
| 10 | remap `qhull` | 311.0451 | 314.9719 | 5.6213 | 1.3647153706117715e-4 | 1.429e-3 | -2.0e-14 |
| 10 | remap `previous` | 308.8640 | 313.1546 | 5.7528 | 1.4786772467544027e-4 | 1.336e-3 | 2.4e-15 |
| 40 | preset | 174.9465 | 181.3896 | 3.7156 | 6.38829951105516e-6 | 2.939e-4 | 0 |
| 40 | remap `qhull` | 176.7760 | 177.2855 | 4.2985 | 1.8185777949217933e-5 | 1.470e-3 | -2.6e-15 |
| 40 | remap `previous` | 173.6574 | 174.2309 | 4.4457 | 1.7412912717197084e-5 | 1.434e-3 | 2.4e-15 |

The 2 t_ac rows are mid-ringing (the column has not settled); they are
the pinned horizon, not a settled comparison.

Round-off band at 40 t_ac, 8 seeds of the 1e-15 shift plus the unshifted
run (9 runs per arm):

| | `qhull` | `previous` |
|---|---|---|
| l2 [Pa] | 176.7760 to 178.4526 | 173.6574003749 to 173.6574003751 |
| max_int | 4.2941 to 4.3339 | 4.4457099963 to 4.4457099963 |
| KE end | 1.7880e-5 to 1.8749e-5 | 1.74129127172e-5 (11 digits) |
| max\|u\| end | 1.4672e-3 to 1.4844e-3 | 1.4339234012e-3 |

So at 40 t_ac `previous` is below every `qhull` run in l2 (-1.8 % to
-2.7 %), KE (-2.6 % to -7.1 %) and max|u| (-2.3 % to -3.4 %), and above
every one in `max_int` (+2.6 % to +3.5 %). At 10 t_ac (one run per arm)
l2 is 0.7 % lower, max|u| 6.5 % lower, KE 8.4 % higher, max_int 2.3 %
higher. This is a reproducibility fix with an accuracy that is the same
to a few percent; it is not claimed as an accuracy gain.

Not caused by the ties, unchanged by the lane: the remap arm keeps a
residual max|u| of 1.4e-3 m/s at 40 t_ac, 4.9 times the preset's
2.9e-4, although with `previous` it reconnects nothing and moves no
mass after step 5. The residual therefore belongs to the mesh the arm
settles on or to its dual convention, not to ongoing reconnection.
Not investigated.

### 2D (measured, not adopted)

`delaunay_ties='previous'` passed explicitly in 2D
(`remap_arm(PRESETS['hydrostatic_2D']).replace(delaunay_ties='previous')`),
uniform-density start, 40 t_ac, one run per arm:

| refinement | arm | KE end | l2 [Pa] | max_int | changed edges |
|---|---|---|---|---|---|
| 2 (the pinned run) | preset | 9.87276507002688e-07 | 139.3408 | 10.2969 | 0 |
| 2 | remap, default (`qhull`) | 2.721558596040624e-06 | 177.8879 | 11.6810 | not counted |
| 2 | remap `previous` | 1.407159497893853e-06 | 174.3713 | 11.6927 | not counted |
| 3 | preset | 1.0038522875989369e-05 | 51.2564 | 1.3087 | 0 |
| 3 | remap, default (`qhull`) | 1.2318790574532007e-05 | 63.0965 | 1.3348 | 678 in 74 of 1810 rebuilds |
| 3 | remap `previous` | 1.1404360316663062e-05 | 62.5881 | 1.3113 | 292 in 39 of 1810 rebuilds |

The 2D default was left at `'qhull'`: no 2D pin is red, a 2D wall is an
edge and carries no persistent tie, and adopting it would move
`PIN_2D_REMAP_KE_40` (2.721558596123262e-06 -> 1.407159497893853e-06)
and `PIN_UMAX` of `test_material_delaunay.py` (investigator:
0.20282519399577198 -> 0.2029544789831138, not re-measured) and break
the probe of `test_domain_volume_and_frozen_set` (its only reconnection
is a re-decided tie; investigator). The numbers above say it would be
the better default; that is a decision for the owner (follow-up 1).

## 4. Pins

| name | old | new | reason |
|---|---|---|---|
| `PIN_3D_REMAP_UMAX_PEAK` | 0.15305813130485327 | 0.1525294242861752 | tie rule `delaunay_ties='previous'` is the 3D default; the old value was round-off decided and reproduced on no other machine |
| `PIN_3D_REMAP_KE_END` | 0.528851067635385 | 0.5299813807996917 | the same run |

Every other pin in `ddgclib/tests` is bit-identical (fast and slow
batteries, section 6). The preset `hydrostatic_3D` itself
(`dual_only_bare`) never rebuilds and is untouched.

## 5. Measured DO-NOTs and known limits

- DO NOT re-pin to 0.15269571220608844 without the tie rule: it is the
  value of this machine's default BLAS kernel only (Haswell-class
  kernels give 0.15275751113121536, Sandybridge 0.15277807434119478).
- Not bit-identical across BLAS kernels even with the rule (2.2e-14):
  the kernels differ by an ulp in the arithmetic itself, and qhull still
  decides the ORDER of the simplices, hence summation orders. What the
  rule removes is the amplification from 1e-16 to 5e-4.
- A tied cell keeps the previous simplices only when they fill it and
  close on the same facets. A tied cell whose vertex set changed since
  the last call (a neighbour joined or left the common sphere within
  1e-10) is decided by qhull again. On the column that happens in the
  first 5 steps only (the builder lattice resolving, 320 edges).
- `tol=1e-10` is not an axis. A genuine flip is delayed by at most the
  step in which the configuration passes within 1e-10 of cospherical.
- Only `connectivity='delaunay_material'` has the rule. The plain
  rebuild of `_retopologize` (`connectivity='delaunay'`, the multiphase
  droplet, dam break, Poiseuille) takes qhull's decision as before; no
  pinned run of those is known to be tie-decided after its first
  rebuild, and none was measured here.
- Numbers of earlier logs that ran the 3D material rebuild move with the
  new default and were not re-measured: the 3D remap arms of lane P
  (`laneP-hydrostatic-library-integrators.md`, 3D rows of
  `diagnose_column.py arms` / `remap`), lane T's
  `hydro3d_remap_40tac` envelope (1.7288e-3), lane Q's 3D remap rows
  (`diagnose_3d_edge_area_source.py`), and the 3D `--arm remap` of
  `cases_dynamic/capillary_rise/capillary_rise_3D.py` (static rise; its
  recorded remap numbers are 2D). All reproduce with
  `.replace(delaunay_ties='qhull')` up to the round-off band of
  section 2.
- The dynCA runners, `src/_setup_dynca.py` and
  `cases_dynamic/capillary_rise_energy_grad/` do not use
  `delaunay_material`: the lane cannot move their numbers.
- hyperct is not modified.

## 6. Tests

- Fast (`-m "not slow"`): 1366 passed, 1 skipped, 48 deselected, 2
  xfailed, no failure. Two tests are new
  (`test_3d_ties_keep_the_previous_simplices`,
  `test_delaunay_ties_axis_binding_and_refusals`); the brief's baseline
  count (1353) predates the tests lanes E and T committed.
- Slow (`-m slow`): 47 passed, 1 xfailed, no failure (2100 s). The former failure (b) passes; the brief's baseline (41 passed, 1 failed) predates the 5 slow tests lanes E and T committed. The same three files (`test_case_hydrostatic.py`, `test_material_delaunay.py`, `test_determinism.py`, fast and slow) also pass under `OPENBLAS_CORETYPE=Haswell`: 59 passed
- hyperct: not touched, suite not run.

## 7. Reproduce

```bash
PY=/home/stefan_endres/.anaconda3/envs/ddg/bin/python
cd /home/stefan_endres/projects/ddgclib
OUT=/home/stefan_endres/scratch/ddgclib-lanes-6/laneH
# sections 2 and 3: every arm, 2 / 10 / 40 t_ac in 3D, 40 t_ac in 2D, 8 seeds at 2 t_ac (about 7 minutes)
$PY cases_dynamic/Hydrostatic_column/diagnose_column.py ties --procs 8 --out $OUT/ties_full
# the round-off band at 40 t_ac (about 12 minutes)
$PY cases_dynamic/Hydrostatic_column/diagnose_column.py ties --n-tac 40 --procs 8 --out $OUT/ties_40
# another BLAS kernel (Haswell, Zen, Nehalem, Sandybridge), 11 s each
OPENBLAS_CORETYPE=Haswell $PY cases_dynamic/Hydrostatic_column/diagnose_column.py ties --n-tac 2 --procs 8 --out $OUT/ties_Haswell
# the test
$PY -m pytest "ddgclib/tests/test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column" -m slow -q -p no:cacheprovider
$PY -m pytest ddgclib/tests/test_material_delaunay.py -q -p no:cacheprovider -k ties
```

The old behaviour in any run: `methods.replace(delaunay_ties='qhull')`
(a `UserWarning` names the status `broken`).

## 8. Follow-ups

1. Decide whether `delaunay_ties='previous'` becomes the 2D default as
   well (measured better on the hydrostatic 2D remap arm, section 3;
   moves two 2D pins and needs a new reconnection probe in
   `test_domain_volume_and_frozen_set`).
2. The residual max|u| of the 3D remap arm (4.9 times the preset at 40
   t_ac) is now known not to come from reconnection: look at the mesh it
   settles on.
3. A tie rule for the plain `_retopologize` rebuild (multiphase runs on
   structured builder meshes), if a run there turns out to be
   tie-decided.

## Reviewer addendum (2026-12-04, added by the session owner after the commit)

Measured by the independent reviewer, not by the lane; single measurement,
probe `/home/stefan_endres/scratch/ddgclib-lanes-6/review_H/probe_caprise3d.py`.

- The 3D static capillary rise remap arm (`remap_arm(PRESETS['capillary_rise_static_3D'])`)
  moves with the new 3D default `delaunay_ties='previous'`. At 20 t_ac against
  the Young-Laplace reference it is marginally worse than the three-kernel band
  of `'qhull'`: h_error_rel 0.0653363 against 0.0652574 to 0.0652665; p_max_int
  1.5014e-08 against 1.4282e-08 to 1.4932e-08; KE end 1.1197e-11 against
  1.0721e-11 to 1.1097e-11; max|u| end 9.629e-04 against 9.341e-04 to 9.481e-04;
  p_l2 2.6376 inside 2.6303 to 2.6844. With `'previous'` it is reproducible to
  1e-12 across kernels. Not yet in the registry evidence of `delaunay_ties`.
- Known limit not stated above: the tie tolerance of `keep_tied_simplices` is
  relative to the squared circumradius (1e-10 r^2). For a sliver with a very
  large circumradius that is a loose absolute distance, so a neighbour that is
  not cospherical can be grouped into a cell and the previous simplices kept
  (hysteresis; the reviewer saw no Delaunay violation beyond -2.4e-15).
- The investigator's report counts 16 edge changes in steps 1 to 9 for its
  patch; the live tree gives 320 changed edges in steps 1 to 5. The difference
  is unexplained; the live-tree number is the confirmed one.
