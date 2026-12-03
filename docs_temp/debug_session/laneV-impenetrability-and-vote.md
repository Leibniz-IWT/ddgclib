# laneV: impenetrability (a library wall clamp) and the interface vote

Date: 2026-10-07 (cloud session, branch `claude/relaxed-davinci-tkh95t`,
Python 3.13.16, numpy 2.5.3, scipy 1.18.1; every 2D number below is the
value of one process, process-independent on this machine by protocol
rule 8; digests are this machine's and differ from the owner's machine
for the reconnecting runs, see section 8).
Brief: the two blockers every free-surface case shares. (1) Walls are
vertices and a fluid vertex can pass between two of them (laneL known
limit 1: HP2D with a vertex 5.1e-3 outside the top wall at t = 30, the
dam break at refinement 4 and its `split_method='simplex'` arm ending
with a vertex through the floor). (2) The simplex vote erases a lone
liquid vertex (laneF follow-up: a tie goes to the lower phase ID), and a
mass-conserving sliver merge for the refinement 4 small-cell spike.
Goal: a library wall clamp behind a registered BC and a method axis,
replacing the case-local clamps; an interface-aware vote as a registered
option; the sliver merge extended to `m_phase` behind an axis; each
measured one at a time through `preset.replace(...)` on the dam break
(alpha_art 0.1 and refinement 4), on HP2D (profile error against the
analytical solution) and on the electrolysis case (Laplace jump against
the analytical value, gas mass drift); adoption by the flip rule.

## 0. Verdict

- Three new method axes: `wall_clamp` (None / `'project'`),
  `simplex_vote` (`'bulk_majority'` / `'mass_fraction'`) and
  `merge_method` (`'merge_all'` / `'mass_conserving'`). The library
  class `ddgclib._boundary_conditions.WallClampBC` (planes or a box, a
  put-down gap, the frozen set excluded) replaces the case-local
  `WallClampBC` of the electrolysis case bit-identically (every
  electrolysis digest unchanged); it is built by
  `SolverMethods.wall_clamp_bc(...)` in the dam break, Hagen-Poiseuille
  2D and electrolysis setups, so the policy is recorded and applied
  together. The dynCA clamp of `capillary_rise` is untouched (section 7).
- ADOPTED: `wall_clamp='project'` on `dam_break_2D`, `dam_break_3D`
  and `hagen_poiseuille_2D` (and recorded on the three electrolysis
  presets whose setups already applied it). The clamp is one-sided: the
  identity on a run in which no non-excluded vertex comes within the gap
  of a named plane, otherwise an exclusion band of width `min_gap` that
  holds the vertex at the gap whether or not it crossed the wall (the
  refinement 4 run fires from step 1327, 1565 steps before the first
  crossing; wording corrected by the review of 2026-10-10, section 11).
  No pin moves (0 put-backs on every pinned run: refinement
  3 dam break at alpha 0.3 / 0.2 / 0.1 bit-identical with 0 put-backs,
  the HP2D developing pin equal to the digit, the 3D dam break and the
  electrolysis pins unchanged). The dam break at refinement 4 (alpha 0.3,
  3170 steps) completes its horizon instead of ending at step 2892 with
  an air vertex 1.2e-6 m under the floor; the pre-laneH HP2D
  configuration of laneL goes from 54 vertices outside the walls to 0
  and its profile error against the analytical Poiseuille profile from
  l2 0.554 to 0.399 (transverse velocity 0.556 to 8.4e-4).
- The put-down gap matters: ON the wall line (gap 0) the put-back vertex
  is a hull vertex whose half cell is open to the absolute pressure
  (633 N on 2e-6 kg at refinement 4, |a| 3e8 m/s^2 absorbed by the clamp
  every step); the default gap of 0.1 wall vertex spacing keeps it
  strictly inside with a closed cell (section 2.1).
- NOT adopted, registered with their evidence (every simplex / vote /
  merge number of this log that is not marked "preset" was measured
  with `.replace(wall_clamp=None)`, before the preset flip; section 12
  has the preset arms): `simplex_vote=
  'mass_fraction'` keeps the one-cell liquid tongue of the dam break
  (with the simplex split and the merge at alpha 0.2: front 0.0772
  instead of the preset's 0.0654, the toe kick gone, KE_liq peak 4.2e-3
  instead of the preset's 2.77e-2 J on the detector's 15-step sample,
  section 8; against the simplex split alone: 0.0657 / 3.75e-2, table
  2.2) but only with `split_method=
  'simplex'` AND the merge; with the preset's `neighbour_count` split it
  blows up at step 0 (the half-fractions of the neighbour count make
  every (liquid, air, interface) triangle a tie that the preloaded
  density tips, section 3); on the electrolysis bubble the vote alone is
  bit-identical and simplex + vote collapses the bubble.
  `merge_method='mass_conserving'` (`merge_cdist` 0.1 h) removes the
  refinement 4 small-cell spike on the unclamped run
  (`.replace(wall_clamp=None)`: |u|max 2.59 to 0.50 m/s, |a|max 6.8e4 to
  8.4e3 m/s^2) but does not carry the run alone (the floor crossing
  remains); with the clamp it completes the horizon, but on the shipped
  preset gap the merge makes |u|max WORSE (3.66 against 2.53 without the
  merge; the 0.51 of the gap-0 arm is the DO-NOT gap; corrected by the
  review of 2026-12, section 12). It is opt-in: it
  never fires at refinement 3 alpha 0.3 / 0.2 and changes the alpha 0.1
  run by one merge, and the preset cannot carry a mesh-dependent
  `merge_cdist`.
- Fast suite, slow battery and hyperct: green by the session's definition
  (section 6); three new test files, one fast pin per adopted method.

## 1. Task 1: the blockers reproduced through the presets

| blocker | command | result on the pre-lane library |
|---|---|---|
| HP2D, laneL's configuration (hull inlet, two-point flux, L 15, dt 0.01, 3000 steps) | `diagnose_frozen_set.py hp2d --L 15 --dt 0.01 --steps 3000 --arm membership` | 64 walls frozen and unmoved; first vertex outside 0 <= y <= D at step 1248, up to 54 outside, 15 at the end; KE_max 0.1532, |u|max 0.708; profile on x in [L/2, L] against the analytical Poiseuille profile: l2 0.5537, u_max 0.2737 (analytical 0.2), transverse 0.556 |
| dam break refinement 4, alpha 0.3 (3170 steps, dt 6.31e-5) | `diagnose_sliver_ejection.py --alpha 0.3 --refine 4` | ends at step 2892 (t = 0.1826 s) with one air vertex outside: (0.0653, -1.2e-6), dual volume 2.35e-6 m^2 (6.5 % of the mean cell), speed 0.2 m/s; the small-cell F/m spike of laneF known limit 1 at step 1725 (|a| 6.8e4 m/s^2 on a 4.0e-6 m^2 air cell at (0.0626, 0.0010), |u|max 2.59 m/s) is survived; 0 holes, 0 strandings, 86 flip steps, 949 s |
| the same with `split_method='simplex'` | `... --refine 4 --replace split_method=simplex` | ejected at step 1343 (|u| 6.9 m/s = 7 u_ref): an air sliver between two floor vertices, (0.0620, 0.0010), dual volume 3.9e-6 m^2, 3 neighbours, 0.62 N of VISCOUS force on 4.8e-6 kg (|a| 1.6e5) |
| the lone liquid vertex erased by the vote (laneF: the simplex arm, step 1182) | `--alpha 0.2 --replace split_method=simplex` with the new census of the detector (section 1.1) | 2 events: at step 1182 an interface vertex at (0.0697, 0.0053) carrying 0.1097 kg of liquid is relabelled bulk air by the vote and its whole liquid mass leaves the vertex (released into the pool by the volume ledger), at step 1206 another at (0.0672, 0.0196) with 0.0503 kg: 0.160 kg of liquid, the toe, gone in two steps. Under the preset's `neighbour_count` split the same toe event releases 0.0748 kg at step 1427 (two interface vertices keep their label but lose their liquid sub-volume: laneF's cost) |

### 1.1 Detector additions (`cases_dynamic/dam_break/diagnose_sliver_ejection.py`)

`--gap` (the clamp's put-down distance, default the setup's), a census
of bulk vertices relabelled straight into the other bulk phase between
two steps (0 in every run of this lane: the erasure goes through the
interface state), a census of (vertex, phase) masses that leave a vertex
whole in one step (count, mass per phase, the first 200 events with the
label before and after), and the clamp activity (put-backs, steps,
first step). `cases_dynamic/Hagen_Poiseuile/diagnose_frozen_set.py`:
`--replace axis=value` and `--gap` for the hp2d case, the clamp
activity, and the profile error of `src/_metrics.py:profile_error` on
the downstream half at the end.

## 2. Task 2: the three methods, measured one at a time

### 2.1 `wall_clamp='project'` (the library `WallClampBC`)

Each step every vertex not in the excluded set (`bV`) that is past a
plane is put back to `level + direction * gap` on that axis and loses its
velocity component into the wall (the component away from it is kept).
Target vertices of the `BoundaryConditionSet` are ignored (the set's
default target is `bV`, the excluded set), as the electrolysis clamp did.
`SolverMethods.wall_clamp_bc(planes= | box=, axes=, min_gap=, exclude=)`
returns the BC or `None`. Setups: the dam break (`clamp_gap=None` = 0.1
of the wall vertex spacing along the floor, from the new helper
`wall_vertex_spacing`), `setup_poiseuille_2d_lagrangian` and
`setup_poiseuille_developing` (2D wall lines; the round 3D pipe wall
raises), the electrolysis setup (bottom electrode and top wall, gap 0.02
R0 as before; `use_wall_clamp` is honoured only when `methods=None`) and
`setup_fritz_dynamics`. The resolved gap is in `params['clamp_gap']`.

Dam break, refinement 3, 1585 steps (the preset = the clamp now;
`.replace(wall_clamp=None)` = before the lane):

| alpha | preset digest (this machine) | `wall_clamp=None` | put-backs |
|---|---|---|---|
| 0.3 (shipped) | `b69bcb3d7fce85df` | identical | 0 |
| 0.2 | `cc2a87e93c46209b` | identical | 0 |
| 0.1 | `1f7e46cb66f4fadb` | identical | 0 |

No vertex leaves the tank at refinement 3, so the BC never fires: the
fast pin (refinement 2 / alpha 0.1), the slow pin (refinement 3 / alpha
0.2) and both 3D pins pass unchanged (section 6).

Dam break, refinement 4, alpha 0.3, 3170 steps, KE_liq on the detector's
31-step sample:

| arm | steps | outside | KE_liq peak | KE_liq at 0.1 s | front at 0.1 s / end | |u|max | |a|max | vertices |
|---|---|---|---|---|---|---|---|---|
| `wall_clamp=None` (before the lane) | 2893 (ends, 1 outside) | 1 at step 2892 | 7.91e-3 at 0.141 s | 3.6465e-3 | 0.06595 / 0.07206 | 2.592 (step 1725) | 6.8e4 | 545 |
| clamp, gap 0 (on the wall line) [G0] | 3170 | 0 | 1.03e-2 at 0.198 s | 3.6465e-3 | 0.06595 / 0.06918 | 2.592 | 3.0e8 (section 2.1, below) | 545 |
| clamp, gap 1.25e-3 (= 0.1 x 0.0125, the setup default) | 3170 | 0 | 9.31e-3 at 0.200 s | 3.5892e-3 | 0.06593 / 0.06923 | 2.530 | 7.5e4 (an interior 3.3e-6 m^2 cell at (0.0737, 0.0025), step 3079) | 545 |
| merge only, `wall_clamp=None` (section 2.3) | 2764 (ends, 1 outside) | 1 at step 2763 | 8.10e-3 at 0.143 s | 3.9371e-3 | 0.06713 / 0.07088 | 0.504 | 8.4e3 | 544 |
| clamp gap 0 + merge [G0] | 3170 | 0 | 9.37e-3 at 0.200 s (still rising) | 3.9371e-3 | 0.06713 / 0.06872 | 0.510 | 4.2e7 | 541 |
| clamp gap 1.25e-3 + merge | 3170 | 0 | 1.06e-2 at 0.200 s (still rising) | 3.9371e-3 | 0.06713 / 0.06904 | 3.663 | 1.05e5 (interior 2.3e-6 m^2 cell at (0.0740, 0.0025), step 3059) | 544 |
| simplex + mass_fraction + merge + clamp gap 1.25e-3 (the preset arm; workstation 2026-12-03, section 12.1) | 3170 | 0 | 7.15e-3 at 0.047 s | 2.3353e-3 | 0.06960 / 0.08225 | 0.430 | 1.39e3 (step 1263) | 542 |
| the same as logged by the cloud (not reproduced; probably a gap-0 arm) [G0?] | 3170 | 0 | 7.15e-3 at 0.047 s | 1.7402e-3 | 0.06931 / 0.08146 | 0.430 | 8.6e2 | 541 |

[G0]: the gap-0 arms are one cloud measurement of 2026-10-07. Since the
review of 2026-10-10 (`e1631e1`) `wall_clamp_bc` refuses `min_gap <= 0`,
so they can no longer be run through the library (`--gap 0` raises
`ValueError: min_gap=0.0: the put-down gap must be > 0`); the numbers
stand as measured then and are not re-measured (section 12.2).

[G0?]: the cloud row of the simplex + vote + merge arm is not reproduced
by its section 10 command on the workstation (section 12.1). Its 541
vertices equal the gap-0 + merge row (the preset-gap merge row has
544) and its KE_liq peak, reached at 0.047 s before the first put-back
(step 1249, 0.079 s), equals the preset arm's, so it is probably a
gap-0 arm; that cannot be checked since `e1631e1`.

Until the first event the arms are the base run (KE and front equal at
0.1 s). The gap: with the vertex put down ON the wall line (gap 0) the
Delaunay makes it a hull vertex between the two wall vertices (tagged
`boundary`, half cell): the absolute pressure acts on its open half
cell, 633 N on an air cell of 1.7e-6 m^2 and 2.1e-6 kg (|a| 3.0e8 m/s^2
at (0.0659, 0.0), recorded on 10 of the last 12 samples), and only the
clamp's zeroing of the inward velocity every step keeps the state
finite (|u|max stays 2.59, the step-1725 spike). With the default gap of
0.1 wall spacing the vertex is interior with a closed cell, and the
clamp is an exclusion band: it fires from step 1327 on (2457 put-backs
on 1790 steps, about one vertex per step held at y = gap while it slides
along the floor with its inward velocity discarded, a free-slip contact
on a virtual wall 1.25 mm above the floor) instead of once at the
crossing, so the run departs from the base run earlier (KE_liq at 0.1 s
3.5892e-3 against 3.6465e-3) and its largest accelerations are the
usual interior small-cell spikes (7.5e4 m/s^2 on a 3.3e-6 m^2 cell)
instead of the open half cell; |u|max 2.53 (the step-1725 spike of the
base run, before the clamp ever fires). Both gaps complete the horizon;
the default is the closed-cell one. With the merge the gap arm reaches
|u|max 3.66 (a 2.3e-6 m^2 cell at the toe, step 3059) against 0.51 at
gap 0: the merge and the band interact at the toe, so the merge stays
opt-in (section 2.3).
`wall_vertex_spacing(bV, axis=gravity_axis, level=0, along=0)` is 0.05 /
0.025 / 0.0125 m at refinement 2 / 3 / 4.

HP2D, laneL's configuration (`diagnose_frozen_set.py hp2d --L 15 --dt
0.01 --steps 3000 --arm membership`, the preset's `wall_clamp` applied
by the setup; `--replace wall_clamp=None` = before the lane):

| arm | outside (max / end) | first outside | put-backs | KE_max / KE_end | |u|max | profile l2 on [L/2, L] | u_max (analytical 0.2) | transverse |
|---|---|---|---|---|---|---|---|---|
| `wall_clamp=None` | 54 / 15 | step 1248 | 0 | 0.1532 / 0.1440 | 0.708 | 0.5537 | 0.2737 | 0.556 |
| `--gap 0` (cloud measurement before `e1631e1`, not reproducible, see [G0] above) | 1 / 0 (one vertex past the outlet buffer end, not a wall) | 1796 | 40056 on 1749 steps | 0.0870 / 0.0828 | 0.293 | 0.4096 | 0.2584 | 0.0577 |
| gap 0.05 (= 0.1 x 0.5, the setup default) | 0 / 0 | never | 109591 on 1849 steps | 0.1123 / 0.1123 | 0.253 | 0.3990 | 0.2438 | 8.4e-4 |

The profile error does not grow, it falls (0.554 to 0.399); the
configuration is still laneH's "not validated" one (hull inlet, pressure
advected with the vertices, two-point flux, 45 vertices in the window),
so 0.399 is not a validation of the channel. The shipped developing
preset (`run_developing`, the fast pin: L 3, mu 0.1, refinement 1, 500
steps) is bit-identical with and without the clamp: l2
0.013084885355719682, u_max 0.1495783625570828, nothing outside, 0
put-backs (`test_case_hagen_poiseuille.py` unchanged). 3D
(`hagen_poiseuille_3D`): the pipe wall is round, no clamp; the setup
raises on a request.

Electrolysis: the presets `electrolysis_bubble_2D` / `_3D` /
`_fritz_2D` carry `wall_clamp='project'` as the record of the clamp
their setups have applied since 2026-07 (gap 0.02 R0 = 2e-5 m); the
library class is arithmetically the case class, every digest of
`test_case_electrolysis_bubble.py` is unchanged (3D static
`ed70a7c01e8a2f0a`, injection `eac3602aa359adb0`, 2D `22a178b7ef93e21f` /
`30d427443eae547e`, the slow 2/2 static), the static bubble of laneG
reproduces (224.0641 Pa at 2000 steps, digest `7f61e7da0348ecf0`).

### 2.2 `simplex_vote='mass_fraction'`

Every vertex votes with the weight of phase k equal to its
volume-equivalent mass share `(m_phase[k] / rho0_k) / sum_j (m_phase[j] /
rho0_j)`; a vertex without a ledger votes by its label; the simplex goes
to the largest total, a tie to the lower phase ID. Under the bulk
majority a triangle (liquid bulk, air bulk, interface) is always a tie
(-> air), and an interface row that still carries liquid mass cannot
vote at all. Wired: `mps.refresh(simplex_vote=)` at the setups' runtime
refreshes and in `multiphase_rebuild_with_ledger` (both multiphase
retopology paths); bound into the partial only when not the default.

Dam break, refinement 3, 1585 steps, one axis at a time
(`diagnose_sliver_ejection.py --alpha ... --replace ...`). The rows with
the simplex split were measured with `--replace wall_clamp=None` (before
the preset flip); on the preset the exclusion band fires in each of
them and the numbers differ (section 12.1):

| arm | alpha | result |
|---|---|---|
| preset + `simplex_vote='mass_fraction'` | 0.2 and 0.1 | EJECTED at step 0 (|u| 250 m/s at the column corner (0.05, 0.05)): the setup's final refresh re-votes the preloaded state; under `neighbour_count` the interface vertices carry exact half fractions, every (liquid, air, interface) triangle of the column face is a tie between the two votes, and the preloaded liquid density (rho(P) > rho0) tips it to liquid, so the interface vertex (0.05, 0.0375) keeps its liquid mass on a sub-volume one third as large: p_liq at the EOS clip 120945 Pa. DO-NOT combine with `neighbour_count` |
| `split_method='simplex'` + vote | 0.2 | the tongue is kept (front 0.0760 at the end against 0.0657 for simplex alone, KE_liq peak 6.5e-3 against 3.75e-2 J: no toe kick, 1 whole-mass event of 0.0159 kg of liquid at (0.0412, 0.0433), step 1040, against 2 / 0.160 kg; the log said 0 until the review of 2026-12), but EJECTED at step 1407: a 9.1e-6 m^2 air cell next to the floor at (0.0737, 0.0010) takes 0.75 N of viscous force (|a| 6.7e4, |u| 6.5 m/s): the small-cell F/m spike |
| simplex + vote + merge (cdist 2.5e-3) | 0.2 | completes: front 0.0772, KE_liq peak 4.19e-3 at 0.087 s, end 1.4e-4, |u|max 0.491, |a|max 693, 14 flip steps, 2 whole-mass events (0.0159 kg of liquid at a free-surface vertex (0.041, 0.043) at step 1040, 6.4e-5 kg of air at the floor corner), 143 vertices (2 merges), digest `73082212bde3fd2f` |
| the same | 0.1 | completes: front 0.0854, KE_liq peak 3.43e-2 at 0.127 s (preset 2.32e-2 at 0.102), end 6.7e-4 (5.7e-3), |u|max 2.85 (1.40), |a|max 3406 (2729), 180 flip steps (37), 7 whole-mass events / 0.134 kg of liquid (preset: 3 / 0.110), 143 vertices, digest `e91ed94b8f0c1dd6` |
| the same on the preset (clamp gap 1.25e-3, merge cdist 1.25e-3) | refinement 4, alpha 0.3 | completes (table of 2.1; workstation 2026-12-03): front 0.0823 at the end, |u|max 0.43, |a|max 1.39e3, 220 flip steps, 1796 put-backs from step 1249, but 173 whole-mass events moving 1.632 kg of liquid through the pool (the column holds 2.5 kg): the ledger reshuffles the toe continuously; digest `238d56797f9fd4f5`. The cloud logged front 0.0815, 110 events / 1.213 kg for this row, which its command does not reproduce (probably a gap-0 arm, section 12.1) |

Electrolysis static bubble (3D, refinement 1/1, 2000 steps, g = 0, no
injection; `diagnose_static_bubble.py --dim 3 --ro 1 --rd 1 --steps
2000`, jump against 2 gamma / R0 = 144 Pa):

| arm | jump at the end | V / V_exact (setup -> end) | gas cells / interface | gas mass drift | digest |
|---|---|---|---|---|---|
| preset (`dual_only`, neighbour_count) | 224.064 Pa (+0.556) | 1.1305 -> 1.1296 | 35 / 26 | 2.8e-15 | `7f61e7da0348ecf0` |
| `.replace(simplex_vote='mass_fraction')` | 224.064, bit-identical | | | | `7f61e7da0348ecf0` |
| `.replace(split_method='simplex')` | 289.091 (+1.008) | 0.7797 -> 0.7786 | 35 / 26 | 8.1e-15 | `f99c65e872210b2f` |
| simplex + vote | 101172.6 (+701.6): the setup already relabels 8 gas cells (V / V_exact 0.5755, jump 186.2 at t = 0), the bubble collapses to 15 cells / 14 interface vertices | 0.5755 -> 0.0664 | 15 / 14 | -1.8e-15 | `16e6e6631729d306` |

Verdict: the vote reads the ledger as intended (the tongue survives, the
kick vanishes) but it needs the simplex split, the merge and a setup
whose preload is made on its own labels; measured-worse at alpha 0.1
(speeds doubled) and on the bubble. Registered `experimental` with
these DO-NOTs; not on any preset.

### 2.3 `merge_method='mass_conserving'`

`mass_conserving_merge(HC, cdist, prefer=bV)`: the survivor takes the
sum of `m`, of `m_phase` per phase and of the momentum (`u`
mass-weighted), `p` averaged, a member of `bV` preferred as the survivor
(laneL known limit 4: `merge_all` could merge a wall vertex into a mobile
one); the label and `p_phase` of the survivor are left to the next
refresh. Applied in `_retopologize` step 0 in place of `HC.V.merge_all`
when `merge_cdist > 0` and the Delaunay / adaptive rebuild runs;
`SolverMethods` refuses the value without `merge_cdist` or under another
connectivity. Per-phase ledger exact (`test_merge_method.py`:
mass, `m_phase` and momentum to 1e-14; `merge_all` loses the merged
vertex's mass).

| run | cdist (0.1 wall spacing) | result |
|---|---|---|
| refinement 3, alpha 0.3 / 0.2 | 2.5e-3 | never fires: bit-identical (`b69bcb3d7fce85df`, `cc2a87e93c46209b`) |
| refinement 3, alpha 0.1 | 2.5e-3 | one merge late in the run (145 -> 144 vertices): KE_liq peak equal (2.3158e-2 at 0.1024 s), end 5.15e-3 against 5.72e-3, front 0.06743 against 0.06750, |u|max equal, digest `0ee49ba2a4550aa7` against `1f7e46cb66f4fadb` |
| refinement 4, alpha 0.3, `wall_clamp=None` | 1.25e-3 | the step-1725 spike is gone (|a|max 6.8e4 -> 8.4e3, |u|max 2.59 -> 0.50 m/s, 545 -> 544 vertices) but the run still ends with an air vertex under the floor at step 2763 (0.18 m/s): impenetrability is the clamp's job; with the clamp at gap 0 [G0]: completes, 541 vertices (4 merges), |u|max 0.51; on the preset (gap 1.25e-3): completes, 544 vertices, |u|max 3.66, worse than the preset without the merge (2.53) |

Opt-in (status `opt-in`): the gain is real at refinement 4 and the
ledger is exact, but a preset cannot carry a mesh-dependent
`merge_cdist`, and at refinement 3 the one merge of the alpha 0.1 run
would move that pin for nothing. The old `merge_all` stays the default
(validated: no preset sets `merge_cdist`).

## 3. Task 3: adoption

By protocol rule 5: the clamp is a preset change on `dam_break_2D`,
`dam_break_3D` and `hagen_poiseuille_2D` (and the record on the three
electrolysis presets). The flip rule: every pinned run is bit-identical
(no vertex leaves in any pinned run, so the one-sided BC is the
identity), and the two runs that the brief names as blocked complete.
No pin moves; nothing to re-pin. The old behaviour is the registered
value `None` (`.replace(wall_clamp=None)`, status `validated` on every
pin until this lane). `simplex_vote` and `merge_method` stay at their
old defaults (sections 2.2 and 2.3).

Known fragility that the adoption carries: the clamp handles the planes
the setup names (the four tank walls, the two channel wall lines, the
electrode and the top wall); a vertex that steps past the outlet end of
the HP2D buffer (the one "outside" of the gap-0 arm) is not a wall and
is left to the outlet BC.

## 4. Task 4: pins

- `test_wall_clamp.py` (fast, 8 tests): the BC (planes, box, put-back,
  inward velocity zeroed, outward kept, gap, excluded walls, target
  ignored), the builder and validation, the electrolysis / HP2D / dam
  break wiring, `test_identity_on_a_run_that_stays_inside` (40 steps of
  the refinement 2 dam break: preset == `.replace(wall_clamp=None)` to
  the bit) and the pin `test_pushed_through_the_floor`: an air vertex
  displaced 4 mm under the floor with 0.3 m/s downward is put back at the
  gap 0.1 x 0.05 m after one step with no downward velocity, stays inside
  for 30 steps, digest `39710661593753f5` (`PIN_PUSHED_DIGEST`); without
  the clamp it stays outside.
- `test_simplex_vote.py` (fast, 8 tests): the hand-labelled grid (bulk
  majority unchanged, the ledger read, the (liquid, air, interface) tie
  decided by the interface share, a vertex without a ledger votes by its
  label), the binding, the dam break setup on the arm (labels of every
  interface-free simplex equal, 20 steps finite).
- `test_merge_method.py` (fast, 4 tests): the ledger sums, the wall
  survives, the `_retopologize` axis against `merge_all`, the builder
  and refusals.
- The preset flips leave every existing pin unchanged (section 6).

## 5. Known limits

1. The clamp is planar: a curved wall (the 3D pipe) has none; a general
   wall (the polyline / surface of the frozen wall vertices) would need a
   projection onto the nearest wall facet and is not implemented.
2. Gap 0 puts the vertex on the hull with an open half cell at the
   absolute pressure (section 2.1): use the default (0.1 wall spacing) or
   a positive gap.
3. The clamp does not stop a vertex from passing between two wall
   vertices of a wall the setup did not name (the HP2D outlet buffer
   end).
4. `simplex_vote='mass_fraction'` is fragile under `neighbour_count`
   (exact half fractions) and needs the simplex split, the merge and a
   setup whose preload is made on its own labels; it reshuffles the
   ledger at refinement 4 (1.63 kg of the 2.5 kg of liquid through the
   pool on the preset, section 12.1).
5. `merge_method` is applied on the Delaunay / adaptive path only (the
   periodic rebuild keeps `HC.V.merge_all`), and `merge_cdist` is a
   fixed length: a preset cannot scale it with the mesh.
6. Not measured: the electrolysis injection horizon with the vote (the
   static bubble is bit-identical, the injection was not re-run), the
   3D dam break with the vote or the merge (dual_only: the merge does not
   apply), the 2D electrolysis static bubble with the vote.
7. The r4 arm of section 2.1 with an explicit `--gap 1.25e-3` and the
   run on the preset default (`diagnose_sliver_ejection.py --alpha 0.3
   --refine 4`, gap `0.1 * 0.012499999999999983`) differ in the last bits
   of the put-down position: the preset run completes its 3170 steps with
   the same summary to the printed digits (KE_liq peak 9.3064e-3 at
   0.1996 s, end 8.351556832e-3 against 8.351556833e-3, front 0.06923,
   |u|max 2.530, |a|max 7.49e4, 2457 put-backs on 1790 steps from step
   1327, 40 whole-mass events / 0.0918 kg) and a different digest
   (`81cd39f4c5a203bd` against `f9e1c33376598f3c`): the reconnecting run
   amplifies the 1e-16 difference to 1e-10 relative at the end (rule 8).
   Quote the preset run.
8. Two vertices clamped onto the same corner key in one step raise
   hyperct's `VertexCollisionError` (seen only in the step-0 blow-up of
   the `mass_fraction` + `neighbour_count` arm, where the clamp meets
   vertices flying out of the tank at 250 m/s): a lost run, not a clamp
   defect, but the exception is the failure mode.

## 6. Battery

The implementer was cut off (model usage limit) before running the
suites; the session owner ran them on the final tree of this lane
(uncommitted state, 2026-10-07, this machine), from the repo root with
`PYTHONPATH=<ddgclib root>`:

| suite | result |
|---|---|
| fast, `-m "not slow"` | 1 failed, 1327 passed, 11 skipped, 2 xfailed in 577 s; the failure is the environment baseline (a) `test_single_phase_remap.py::TestBoxDecayWithEOS::test_remap_matches_fixed_connectivity` (one ulp) |
| slow, `-m slow` | 1 failed, 41 passed, 1 xfailed in 4438 s; the failure is the environment baseline (b) `test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column` (0.15269571220608844 against the pin 0.15305813130485327) |
| hyperct | untouched by this lane; not re-run |

Green by the session's definition (docs_temp/HANDOFF_2026-10-07.md).
This lane has NOT been independently reviewed with its numbers
re-measured: see the hand-off and section 11 (the static review of
2026-10-10). On the owner's dev PC after the merge (2026-10-10, numpy
2.4.2) the two failures reproduce with the identical values; their cause
is in docs_temp/HANDOFF_2026-10-10.md section 2.

## 7. What the dynCA clamp would take

`cases_dynamic/capillary_rise/src/_setup_dynca.py` and the dynCA runners
are read-only for this lane. Their wall treatment is a contact-line
model (the dynamic contact angle sets the slip of the contact vertex),
not a put-back clamp: the library class would replace only the part
that keeps interior vertices off the tube wall, by
`methods.wall_clamp_bc(planes=[(0, 0, +1), (0, 2 half_width, -1)],
exclude=bV)` in 2D (the slit walls) and a cylindrical wall for the 3D
tube, which `WallClampBC` does not have (limit 1). Nothing of this lane
moves the dynCA numbers: the capillary-rise setups do not take
`methods` for a clamp and bind no vote or merge.

## 8. DO-NOTs (measured)

- Do not put a clamped vertex ON the wall line (gap 0): hull vertex, open
  half cell, 633 N at atmospheric pressure (section 2.1; the library
  refuses it since `e1631e1`, so the evidence is the one cloud
  measurement).
- Do not use `simplex_vote='mass_fraction'` with `split_method=
  'neighbour_count'` (step-0 ejection) or without the merge (the
  simplex + vote arm ejects at step 1407 on a 9e-6 m^2 cell), or on the
  electrolysis bubble with the simplex split (collapse at setup).
- Do not read the refinement 4 clamp-only run as clean: its survival at
  gap 0 is the clamp absorbing 3e8 m/s^2 every step.
- Do not compare digests across machines: the alpha 0.2 defaults run is
  `e98a3ce60a279df9` on the owner's machine (laneF) and
  `cc2a87e93c46209b` here (and on the workstation, section 12) with KE_liq peak 3.0123940492238016e-02 on the
  every-step sample of `run_pinned` (the slow pin passes here) and
  2.765e-2 on the detector's 15-step sample.

## 9. Files

Library: `ddgclib/_boundary_conditions.py` (`WallClampBC`,
`wall_vertex_spacing`), `ddgclib/multiphase.py`
(`assign_simplex_phases_from_vertices(vote=)`, `refresh(simplex_vote=)`,
`mass_conserving_merge(prefer=)` with `m_phase`),
`ddgclib/dynamic_integrators/_integrators_dynamic.py`
(`_retopologize(merge_method=)`, `_retopologize_multiphase(simplex_vote=,
merge_method=)`), `ddgclib/methods/_retopo.py`
(`retopologize_multiphase_periodic(simplex_vote=)`,
`multiphase_rebuild_with_ledger(simplex_vote=)`), `ddgclib/methods/
_axes.py` (three axes), `_config.py` (fields `wall_clamp`,
`simplex_vote`, `merge_method`, builder `wall_clamp_bc`, validation,
partial bindings), `_presets.py` (the flips and records). Cases:
`cases_dynamic/dam_break/src/_setup.py` (`clamp_gap`, the vote at the
runtime refreshes), `diagnose_sliver_ejection.py` (section 1.1),
`cases_dynamic/Hagen_Poiseuile/src/_setup.py` (`methods=`, `clamp_gap`,
`_wall_clamp`), `src/_run.py` (passes `methods` to the setup),
`diagnose_frozen_set.py` (section 1.1),
`cases_dynamic/electrolysis_bubble/src/_setup.py` (the library clamp
through the axis), `electrolysis_bubble_fritz_2D.py`,
`diagnose_static_bubble.py` (`--no-clamp` = `.replace(wall_clamp=None)`).
Tests: `test_wall_clamp.py`, `test_simplex_vote.py`,
`test_merge_method.py` (new). Docs: `METHODS.md`, `debugging_plan.md`,
this log. hyperct: untouched. Review of 2026-10-10 (section 11):
`_config.py` (`integrate` refuses a `wall_clamp` / `bc_set` mismatch,
`wall_clamp_bc(min_gap=)` required and > 0, `simplex_vote` refused under
a connectivity that never votes), `_boundary_conditions.py`
(`BoundaryConditionSet.has`, docstring), `_integrators_dynamic.py`
(`merge_method` checked before the periodic dispatch, docstring),
`_axes.py` and `_presets.py` (wording), the electrolysis setup
(`use_wall_clamp=None`, a contradicting flag raises; `clamp_gap` in
params), `diagnose_static_bubble.py` (`--no-clamp` applied to the
recorded methods), the dam break, HP and electrolysis runners
(`clamp_gap` in `methods.json`), the droplet and shearing-plate setups
(`simplex_vote` forwarded at their final refresh), `test_frozen_set.py`
(the laneL reproducer records `wall_clamp=None`), the three test files.

## 10. Reproduce

Run from the ddgclib root with the interpreter of the `ddg` environment
(`PY=python` with the editable installs; on the cloud machine it was
`env PYTHONPATH=<root> /usr/bin/python`), outputs to a scratch directory
`OUT` outside the repository:

    $PY -m pytest ddgclib/tests/test_wall_clamp.py ddgclib/tests/test_simplex_vote.py ddgclib/tests/test_merge_method.py -q -p no:cacheprovider
    # section 1 (the blockers; --replace wall_clamp=None is the pre-lane preset)
    $PY cases_dynamic/Hagen_Poiseuile/diagnose_frozen_set.py hp2d --L 15 --dt 0.01 --steps 3000 --arm membership --replace wall_clamp=None --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.3 --refine 4 --replace wall_clamp=None --out $OUT     # 16 min
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.3 --refine 4 --replace split_method=simplex --replace wall_clamp=None --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.2 --replace split_method=simplex --replace wall_clamp=None --out $OUT
    # section 2.1 (the preset = the clamp with the default gap). The gap-0
    # rows ([G0]) have no command: --gap 0 raises since e1631e1.
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.3 --refine 4 --out $OUT
    # "merge only" (wall_clamp=None), then the same on the preset (clamp gap 1.25e-3 + merge)
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.3 --refine 4 --replace merge_cdist=1.25e-3 --replace merge_method=mass_conserving --replace wall_clamp=None --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.3 --refine 4 --replace merge_cdist=1.25e-3 --replace merge_method=mass_conserving --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.3 --refine 4 --gap 1.25e-3 --replace merge_cdist=1.25e-3 --replace merge_method=mass_conserving --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.3 --refine 4 --replace split_method=simplex --replace simplex_vote=mass_fraction --replace merge_cdist=1.25e-3 --replace merge_method=mass_conserving --out $OUT
    for a in 0.3 0.2 0.1; do $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha $a --out $OUT; $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha $a --replace wall_clamp=None --out $OUT; done
    $PY cases_dynamic/Hagen_Poiseuile/diagnose_frozen_set.py hp2d --L 15 --dt 0.01 --steps 3000 --arm membership --out $OUT
    # section 2.2 (the step-0 ejection is the same with and without the clamp;
    # the simplex arms carry --replace wall_clamp=None = the numbers of the
    # table; without it they are the preset arms of section 12.1)
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.2 --replace simplex_vote=mass_fraction --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.2 --replace split_method=simplex --replace simplex_vote=mass_fraction --replace wall_clamp=None --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.2 --replace split_method=simplex --replace simplex_vote=mass_fraction --replace merge_cdist=2.5e-3 --replace merge_method=mass_conserving --replace wall_clamp=None --out $OUT
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.1 --replace split_method=simplex --replace simplex_vote=mass_fraction --replace merge_cdist=2.5e-3 --replace merge_method=mass_conserving --replace wall_clamp=None --out $OUT
    $PY cases_dynamic/electrolysis_bubble/diagnose_static_bubble.py --dim 3 --ro 1 --rd 1 --steps 2000 --out $OUT
    $PY cases_dynamic/electrolysis_bubble/diagnose_static_bubble.py --dim 3 --ro 1 --rd 1 --steps 2000 --replace simplex_vote=mass_fraction --out $OUT
    $PY cases_dynamic/electrolysis_bubble/diagnose_static_bubble.py --dim 3 --ro 1 --rd 1 --steps 2000 --replace split_method=simplex --replace simplex_vote=mass_fraction --out $OUT
    # section 2.3
    $PY cases_dynamic/dam_break/diagnose_sliver_ejection.py --alpha 0.1 --replace merge_cdist=2.5e-3 --replace merge_method=mass_conserving --out $OUT
    # suites: rule 7 of the brief

## 11. Static review (2026-10-10, merge session on the owner's dev PC)

An independent reviewer read the commit `08979e1` without running a
simulation (the owner forbade simulations on the busy dev PC): the code
against the pre-lane sources, the new tests against behavioural mutants
applied in memory, the registry, the presets and this log. Verdict on the
static part: FAIL on three repairable findings, repaired at the cause in
the same session (commit named in docs_temp/HANDOFF_2026-10-10.md); every
measured claim of sections 1 to 3 stays UNVERIFIED until the workstation
review re-measures it (the commands of section 10).

Blocking, fixed:

1. The headline "identity wherever impenetrability holds" was false by
   the code (`apply` tests `y < level + min_gap`, so every vertex inside
   the band is moved) and by this log's own table 2.1 (2457 put-backs
   from step 1327, 1565 steps before the first crossing). Wording fixed
   here, in the registry, the class docstring, the test docstring and the
   status log: the identity holds on a run in which no non-excluded
   vertex enters the band (0 put-backs on every pinned run); otherwise
   the clamp is an exclusion band.
2. The axis `wall_clamp` was applied only by the setups that call
   `methods.wall_clamp_bc`; `SolverMethods.integrate` never read it, so a
   configuration could record a clamp that never ran
   (`diagnose_static_bubble.py --no-clamp` recorded `'project'`;
   `test_frozen_set.py` integrated the HP2D preset on a setup without a
   clamp; lane D's planned `.replace(wall_clamp='project')` arm on the
   droplet would have confirmed nothing). Now `integrate` raises when
   `wall_clamp` and the `bc_set` disagree (`BoundaryConditionSet.has`),
   the diagnose script applies `--no-clamp` to the recorded methods and
   the reproducer records `wall_clamp=None` (its numbers cannot move: no
   clamp ever ran there).
3. Two tests could not fail: `test_prefer_keeps_the_wall_vertex` moved
   the mobile vertex onto the wall, which hyperct re-keys last, so the
   wall was the order-based survivor anyway; the dam-break refresh test
   compared only interface-free simplices, where both votes agree by
   construction. The first now moves the wall vertex and checks both
   `prefer` arms, the second asserts that an interface-touching label
   differs, and `TestForwarding` runs `_retopologize_multiphase` on the
   hand-labelled strip for the vote (tie labels 0 under the bulk
   majority, 1 under the mass fraction) and for the merge (the air mass
   total kept by `mass_conserving`, 1.0 of 6.5 lost by `merge_all`). The
   reviewer's mutants `merge_ignores_prefer`, `refresh_drops_vote` and
   `rebuild_drops_vote`, undetected before, now fail 1 / 2 / 1 tests.

Non-blocking, fixed: the `'adopt'` sentence of the `phase_ledger`
docstring had landed under `merge_method`; `wall_clamp_bc(min_gap=)` is
required and refuses 0 (the measured DO-NOT); `_retopologize` checks
`merge_method` before the periodic dispatch, which silently dropped a
non-default value; `SolverMethods` refuses `simplex_vote='mass_fraction'`
under `frozen`, `custom`, `dual_only_bare` and `delaunay_material`, which
never vote; the electrolysis `use_wall_clamp` flag defaults to None and a
contradicting flag raises instead of being ignored; `clamp_gap` is in
the electrolysis params and in the `methods.json` of the dam break, HP
and electrolysis runners; the droplet and shearing-plate setups forward
`simplex_vote` at their final (vote-labelled) refresh, so lane D's arm
applies at the setup state as in the run (the default vote leaves every
pin unchanged, 254 targeted tests); the registry text of the merge
(the completing r4 arm with the clamp is the gap-0 DO-NOT arm; with the
preset gap it completes with 544 vertices and |u|max 3.663), the
`merge_all` evidence and the HP preset note (0.399).

Non-blocking, carried to the workstation review (not changed here): the
case-local electrolysis clamp applied its two planes as two BCs
(plane-major), the library class loops vertex-major, so `HC.V` order
differs when both planes fire in one step (rule 8; positions and
velocities equal; a plane-major loop would restore the old order);
`mass_fraction` weighs by `rho0`, so a compressed phase votes more than
its volume (the mechanism of the step-0 ejection; the snapshot `p_phase`
density would give the true share); `mass_conserving_merge` now sums
`m_phase` for every caller (the droplet, electrolysis and fritz setups
call it at `cdist` 1e-12 / 1e-10: the reviewer counted 0 merges on the
pinned setups, so no pin moves, but the function-level change is
declared here); the exception `VertexCollisionError` when two vertices
are clamped onto one key is the failure mode of a lost run (known limit
8); the fritz runner does not record its gap (0.02 R_top, fixed in the
setup).

## 12. Review 2026-10 (workstation)

Lane V-review, run on the owner's workstation on 2026-12-03 (the lane
named in the hand-off of 2026-10-10; Python 3.13, the `ddg` conda
environment, editable ddgclib and hyperct). An independent reviewer
re-ran every headline command of section 10 (one fresh process per arm,
outputs under `<scratch>/review_V-review/`), then a fix round repaired
what did not hold. Verdict of the review: the ADOPTED method
(`wall_clamp='project'`) and its accuracy claims hold to the digit; the
configuration behind the non-adopted vote / merge numbers was wrong
(12.1), three reproduce commands raised (12.2), and the remap identity
of the hand-off was open (12.4). All three are repaired here. No pin
moved, no tolerance changed, no assertion deleted.

### 12.0 Re-measured, confirmed

| claim | this machine |
|---|---|
| (1) refinement 3 dam break, preset against `.replace(wall_clamp=None)`, 1585 steps | digests equal pairwise, 0 put-backs in all six runs: alpha 0.3 `b69bcb3d7fce85df`, 0.2 `cc2a87e93c46209b`, 0.1 `1f7e46cb66f4fadb` (alpha 0.2: KE_liq peak 0.027652977538340805, end 0.0023920630569393654, front 0.06543644759233777 in both arms). The digests EQUAL the cloud digests of section 2.1 (the sentence of the header that they would differ does not hold for these runs) |
| (2) refinement 4, alpha 0.3, preset | 3170 / 3170 steps, 0 outside, 2457 put-backs on 1790 steps from step 1327, KE_liq peak 9.3064e-3 at 0.1996 s, end 8.351556832385141e-3, front 0.069233, \|u\|max 2.5303, \|a\|max 7.49e4 at step 3079, 40 whole-mass events / 0.0918 kg, digest `81cd39f4c5a203bd` (= known limit 7). About 7 min |
| (2) the same, `wall_clamp=None` | ends at step 2892 with 1 vertex outside, \|u\|max 2.5921 and \|a\|max 6.82e4 at step 1725, KE_liq peak 7.9077e-3, front 0.072062, digest `bc02fa4feb18e015` |
| (3) HP2D laneL configuration, `wall_clamp=None` | outside max 54, first at step 1248; profile l2 against the analytical Poiseuille profile 0.5537134, u_max 0.273670 (analytical 0.2), transverse 0.5562, KE_max 0.153156 |
| (3) the same on the preset (gap 0.05) | outside max 0; l2 0.3989999, u_max 0.243829, transverse 8.372e-4, KE_max 0.1122656; 109591 put-backs on 1849 steps from step 1151, i.e. BEFORE the first crossing of the unclamped run (1248), about 59 of roughly 100 non-wall vertices held in the band per step: an exclusion-band effect, not a validation of the channel |
| (4) HP2D developing pin (L 3, mu 0.1, refinement 1, dt 0.02, 500 steps) | l2 0.013084885355719682, u_max 0.1495783625570828 on the preset and on `.replace(wall_clamp=None)`, both equal to the pin; 0 outside. Electrolysis, dam break and HP pin files untouched by `08979e1` / `e1631e1` and passing |
| (5a) preset + `simplex_vote='mass_fraction'`, alpha 0.2 and 0.1 | ejected at step 0, \|u\| 249.86 m/s at (0.05, 0.05), p_liq at the EOS clip 120945 Pa; no `VertexCollisionError` |
| (6a) merge at refinement 3 (cdist 2.5e-3) | alpha 0.3 `b69bcb3d7fce85df`, 0.2 `cc2a87e93c46209b` (= preset, never fires); alpha 0.1 `0ee49ba2a4550aa7`, KE_liq peak 0.023158233263739378 (= preset), end 5.1547e-3 against 5.7168e-3, front 0.067428 against 0.067501; the same digest with and without the clamp (0 put-backs) |
| (7) electrolysis static bubble, 3D 1/1, 2000 steps, Laplace jump against 2 gamma / R0 = 144 Pa | preset 224.0641 Pa (+0.5560), V / V_exact 1.130514 -> 1.129630, 35 gas cells / 26 interface, gas mass drift 2.79e-15, `7f61e7da0348ecf0`; `simplex_vote='mass_fraction'`: the same digest and every printed number; `split_method='simplex'`: 289.0914 Pa (+1.0076), 0.779697 -> 0.778585, `f99c65e872210b2f`; simplex + vote: setup jump 186.249 Pa at V / V_exact 0.575549, end 101172.55 Pa (+701.59), 0.066438, 15 / 14, `16e6e6631729d306` |
| simplex split alone, alpha 0.2 | front 0.065748, KE_liq peak 3.7507e-2, 2 whole-mass events / 0.16000 kg, `a38f94324f62b789`, 0 put-backs (the same with and without the clamp) |

### 12.1 The vote and merge arms: which `wall_clamp` is behind which number

The numbers of sections 2.2 and 2.3 (and of the "merge only" row of
table 2.1) were measured before the preset flip, i.e. with
`wall_clamp=None`; section 10 and the registry presented them as
`preset --replace ...` arms. On the preset the exclusion band fires in
every one of them. Both sets, this machine (refinement 3 gap 2.5e-3,
refinement 4 gap 1.25e-3; merge cdist 2.5e-3 / 1.25e-3):

| arm | `--replace wall_clamp=None` (= sections 2.2 / 2.3) | preset (`wall_clamp='project'`) |
|---|---|---|
| simplex + vote, alpha 0.2 | ejected at step 1407, cell 9.118e-6 m^2 at (0.07366, 0.00098), \|a\| 6.65e4, \|u\| 6.469, front 0.07603, KE_liq peak 6.487e-3; 1 whole-mass event (0.01588 kg of liquid at (0.0412, 0.0433), step 1040), not 0 | 122 put-backs; ejected at step 1365, \|u\| 6.571, \|a\| 7.7e4, on a 6.4e-6 m^2 air cell held at the gap line (y = 0.0025, x 0.0729 to 0.0737); front 0.07530, KE_liq peak 7.25e-3; the same 1 event |
| simplex + vote + merge, alpha 0.2 | completes; front 0.077208, KE_liq peak 4.19e-3, end 1.4047e-4, \|a\|max 692.7, 14 flip steps, 2 events / 0.0159 kg, `73082212bde3fd2f` | 148 put-backs from step 1209; completes; front 0.075809, KE_liq peak 4.1864e-3 at 0.0872 s, end 1.018e-3, \|u\|max 0.4904, \|a\|max 846, 15 flip steps, 4 events / 0.0525 kg, `b69fd3c0d2df82f6` |
| the same, alpha 0.1 | completes; front 0.085418, end 6.653e-4, 180 flip steps, `e91ed94b8f0c1dd6` | 438 put-backs from step 757; completes; front 0.085234, KE_liq peak 3.4252e-2, end 4.135e-3, \|u\|max 2.8485, \|a\|max 3406, 166 flip steps, 7 events / 0.134 kg, `702e031de83a80f1` |
| simplex + vote + merge, refinement 4, alpha 0.3 | not run | 1796 put-backs from step 1249; completes 3170 steps; front 0.069602 at 0.1 s, 0.082254 at the end, KE_liq peak 7.151457090294191e-3 at 0.0470 s, 2.3353e-3 at 0.1 s, end 5.802e-4, \|u\|max 0.43009, \|a\|max 1.3937e3 at step 1263, 220 flip steps, 173 whole-mass events / 1.6319 kg of liquid, 545 -> 542 vertices, `238d56797f9fd4f5` (two fresh processes, identical). The cloud row (front 0.08146, KE_liq at 0.1 s 1.7402e-3, \|a\|max 8.6e2, 110 events / 1.213 kg, 541 vertices) is NOT reproduced by its command |
| merge only, refinement 4, alpha 0.3 | \|u\|max 0.50355, \|a\|max 8.427e3, 544 vertices, still ends at step 2763 with 1 outside, `15e22bcec5bfc59c` | 1580 put-backs from step 1891; completes 3170 steps; \|u\|max 3.6625 (worse than the preset without the merge, 2.5303, and than the unclamped base, 2.5921), \|a\|max 1.05e5 at step 3059, 544 vertices, `3ea90b2a9bab492c` (the "clamp gap 1.25e-3 + merge" row of table 2.1) |

The verdicts are the same in both columns (preset reference at alpha
0.1: \|u\|max 1.3973, KE_liq peak 2.3158e-2, 37 flip steps, 0.110 kg
released): the vote needs the simplex split and the merge, is worse at
alpha 0.1, and stays experimental; the merge stays opt-in. Repaired:
the section 10 commands of these arms carry `--replace wall_clamp=None`,
tables 2.1 / 2.2 / 2.3 say which arm they are, the "0 whole-mass
releases" of 2.2 is corrected to 1 event, the summary sentence of
section 0 no longer mixes the 0.50 of the unclamped merge arm with the
0.51 of the gap-0 arm, and the registry evidence of `simplex_vote`,
`merge_method` and `wall_clamp` quotes both configurations. For lane D:
the band is inert only on the pinned configurations, so an A/B of
another axis on a clamped preset reports the put-backs or runs both
arms with `wall_clamp=None`.

Fix round 2: the refinement 4 simplex + vote + merge row of table 2.1
was the one arm round 1 left with the cloud numbers and a preset
command. Its command gives the numbers of the table above on this
machine, not the cloud's: the two agree up to the KE_liq peak at
0.047 s and differ after the first put-back (step 1249, 0.079 s), and
the cloud's 541 vertices equal the gap-0 + merge row, so the cloud row
is probably a gap-0 arm (not checkable since `e1631e1`, section 12.2).
Tables 2.1 / 2.2, known limit 4 and the `simplex_vote` registry
evidence carry the workstation numbers and mark the cloud ones as not
reproduced. The verdict on the vote is unchanged and stronger: 1.63 kg
of the 2.5 kg of liquid is reshuffled through the ledger, not 1.21 kg.

### 12.2 The gap-0 arms

`wall_clamp_bc` refuses `min_gap <= 0` since `e1631e1`, so `--gap 0`
raises in both detectors (checked on the dam break and the HP2D one).
The gap-0 rows (table 2.1 rows 2 and 5, the HP2D row, the 633 N /
3e8 m/s^2 DO-NOT, the "541 of 545 vertices, |u|max 0.51" sentence of
the registry) are the cloud implementer's single measurement of
2026-10-07 and are NOT re-measured; they are marked [G0] and their
commands are removed from section 10. No back door was added to run
the DO-NOT arm: the refusal is the repair of the DO-NOT, and the adopted
default does not rest on these rows.

### 12.3 Accuracy against the analytical references

| case | reference | `wall_clamp=None` | preset |
|---|---|---|---|
| HP2D developing pin | Poiseuille profile, l2 | 0.013084885355719682 | 0.013084885355719682 (= pin) |
| HP2D laneL configuration | Poiseuille profile, l2 (u_max 0.2) | 0.5537134 (u_max 0.27367) | 0.3989999 (u_max 0.24383) |
| electrolysis static bubble 3D | Laplace jump 2 gamma / R0 = 144 Pa | 224.0641 Pa is the preset (the clamp was always on there); the lane does not change it | 224.0641 Pa (+0.556), bit-identical with the vote |
| dam break | none (no analytical reference) | refinement 3 arms bit-identical to the preset | |

No accuracy against an analytical solution got worse and no pin moved.

### 12.4 The remap identity (hand-off 2026-10-10, section 2): fixed at the cause

Reproduced with the hand-off probe: at the first callback the vertex
order and the 208 directed edges are identical in the REMAP and the
DUAL_ONLY arm of `test_single_phase_remap.py`, the mass ratio lies in
[1.0, 1.0000000000000004], 29 of 41 vertices differ, total mass
1000.0000000000006 against 1000.0000000000005. The single-phase
conservative remap re-targeted every mass to `scale * rho(p_snapshot) *
Vol` on every rebuild, also when the rebuild reconnected nothing.

Fix: `_retopologize` and `retopologize_material_delaunay` (the two
callers of the single-phase remap) compare the edge set across the
rebuild (`mass_redistribution.connectivity_edges`) and leave the masses
untouched when it is unchanged. New axis `remap_unchanged`: `'keep'`
(default, validated) / `'reconstruct'` (the old behaviour, status
`broken`, kept so earlier numbers stay reproducible); `SolverMethods`
refuses a non-default value outside `phases='single'` +
`remap='conservative'`. The multiphase remap
(`multiphase_rebuild_with_ledger`) is a different closure and is not
touched, so no multiphase preset or pin can move. No shipped preset is
single-phase with the remap (the remap arms of the hydrostatic and
static capillary-rise cases and the test configurations are); the
dynCA runners do not use the remap, their numbers cannot move.

A/B, `SolverMethods(...)` against `.replace(remap_unchanged=
'reconstruct')`, one process each:

| run (methods) | reconnecting rebuilds / steps | `keep` (new default) | `reconstruct` (before) | pin, tolerance |
|---|---|---|---|---|
| box decay, `SolverMethods(dim=2, connectivity='delaunay', remap='conservative', redistribute_mass=True)`, 200 steps | 3 / 200 | KE(t = dt) 0.43990437705748414 (= the `dual_only` arm, to the bit), KE end 0.008987112540608529 | 0.4399043770574842, 0.00898711254060852 | `PIN_KE0` 0.43990437705748403 rel 1e-9, `PIN_KE_END` 0.008987112540608227 rel 1e-7: hold, not re-pinned |
| 2D column, `SolverMethods(dim=2, connectivity='delaunay_material', remap='conservative', redistribute_mass=True)` (`test_material_delaunay.py`) | 10 / 136 | umax 0.20282519399577323, volume 0.9951477300454616 | 0.2028251939957982, 0.9951477300454594 | `PIN_UMAX` 0.20282519399577198 rel 1e-6, `PIN_VOLUME` 0.995147730045464 rel 1e-9: hold |
| `remap_arm(PRESETS['hydrostatic_2D'])`, refinement 2, 40 acoustic times | 28 / 905 | KE end 2.721558596040624e-06; integrated pressure l2 against the hydrostatic solution 177.88786719302598 Pa (rho g H 9810); mass drift 7.96e-16 | 2.7215585961848294e-06; 177.887867194523 Pa; 4.55e-15 | `PIN_2D_REMAP_KE_40` 2.721558596123262e-06 rel 1e-6: holds |
| `remap_arm(PRESETS['hydrostatic_3D'])`, refinement 2, 2 acoustic times | 37 / 37 | umax peak 0.15269571220608844, KE end 0.5287639953025952 | the same to the bit | baseline failure (b), unchanged: see below |

`test_remap_matches_fixed_connectivity` (baseline failure (a)) passes
with its equality untouched. New tests:
`test_single_phase_remap.py::TestRemapOnAnUnchangedEdgeSet` (4: the
identity to the bit through both callers with 0 redistribution calls
under `keep` and 1 under `reconstruct`, a reconnecting rebuild is still
remapped, the binding and the refusals).

Limits of the `keep` default. (i) It rests on "the same edge set
implies the same dual volumes". Measured in 2D only (reviewer,
instrumented `reconstruct` runs): on a rebuild with an unchanged edge
set the reconstruction moves a mass by at most 9.99e-16 relative (box,
197 of 200 rebuilds), 1.55e-15 (2D material column, 126 of 136) and
1.55e-15 (hydrostatic 2D, 877 of 905). In 3D an edge set does not
strictly determine the tetrahedra, and the only 3D remap run has no
unchanged-edge rebuild (37 of 37 reconnect), so the 3D branch of the
skip is exercised by no test and no measurement: UNVERIFIED in 3D.
(ii) Cost: `connectivity_edges` is built twice per rebuild under
`keep` (an O(E) set of id pairs, 18 microseconds at 104 edges). The
skipped reconstruction costs more: box decay 0.83 s under `keep`
against 0.88 to 0.95 s under `reconstruct` (3 runs each, one process),
hydrostatic 2D remap arm 4.32 / 4.33 s against 4.54 / 4.55 s. Not
measured on a large mesh or in 3D.

Baseline failure (b) is NOT this: every rebuild of the 3D remap arm
reconnects, both `remap_unchanged` values give the identical
0.15269571220608844 against the pin 0.15305813130485327. Its cause (the
tie of the cospherical mesh) was not looked for in this lane; it stays
a follow-up.

Reproduce (from the ddgclib root):

    $PY -m pytest ddgclib/tests/test_single_phase_remap.py -q -p no:cacheprovider
    $PY - <<'PYEOF'
    import warnings; warnings.simplefilter('ignore')
    from ddgclib.tests import test_single_phase_remap as T
    for m in (T.REMAP, T.REMAP.replace(remap_unchanged='reconstruct'), T.DUAL_ONLY):
        HC, ke, umax = T._run(m)
        print(m.remap, m.remap_unchanged, repr(ke[0]), repr(ke[-1]))
    from cases_dynamic.Hydrostatic_column.src._column import CASES, build_column, column_errors, remap_arm, run_column
    from ddgclib.methods import PRESETS
    for mode in ('keep', 'reconstruct'):
        kw = CASES['hydrostatic_2D']
        col = build_column(kw['dim'], 2, H=kw['H'], side_walls=kw['side_walls'], ic='drop')
        res = run_column(col, remap_arm(PRESETS['hydrostatic_2D']).replace(remap_unchanged=mode), n_tac=40.0)
        print(mode, repr(float(res['ke'][-1])), column_errors(col))
    PYEOF

### 12.5 Rules, suites, carried items

Rules checked by the reviewer and held: no tolerance loosened, no
assertion deleted, the three lane V axes registered with `SolverMethods`
fields and recorded in `methods.json` (`clamp_gap` in extra), the dynCA
files without a lane diff, no em dash in new prose (the dashes of the
METHODS.md axis headings are the generator's format for every axis).

Suites after the fix round (this machine): see the status entry of
2026-12-03 in `debugging_plan.md` (fast: 0 failed; slow: the one
baseline failure (b), unchanged; hyperct untouched).

Files of the fix round: `ddgclib/operators/mass_redistribution.py`
(`connectivity_edges`), `ddgclib/dynamic_integrators/
_integrators_dynamic.py` (`_retopologize(remap_unchanged=)`),
`ddgclib/methods/_retopo.py` (`retopologize_material_delaunay(
remap_unchanged=)`), `ddgclib/methods/_config.py` (field, validation,
bindings), `ddgclib/methods/_axes.py` (the axis; evidence text of
`wall_clamp`, `simplex_vote`, `merge_method`), `METHODS.md`,
`ddgclib/tests/test_single_phase_remap.py`, `debugging_plan.md`, this
log.

Carried, unchanged and not re-examined (section 11): the vertex-major
loop order of `WallClampBC`; `mass_fraction` weighing by `rho0`;
`mass_conserving_merge` summing `m_phase` for every caller;
`VertexCollisionError` as the failure mode of two vertices clamped onto
one key; the fritz runner not recording its gap. New from this review:
`simplex_vote='mass_fraction'` is forwarded at the setup refresh only by
the dam break, electrolysis, droplet and shearing-plate setups (the
cube2droplet and fritz setups would vote `bulk_majority` at setup and
`mass_fraction` at run time without an error; experimental option, on
no preset); the `wall_clamp` / `bc_set` mismatch check sits in
`SolverMethods.integrate` only (a caller that uses `integrator_kwargs`
directly is not checked); with the remap identity a single-phase run
whose density sits outside the EOS `rho_clip` keeps its mass on a
non-reconnecting rebuild where `reconstruct` would have re-targeted it
to the clipped density (not seen in any measured run).
