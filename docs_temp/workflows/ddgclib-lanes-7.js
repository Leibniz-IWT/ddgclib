export const meta = {
  name: 'ddgclib-lanes-7',
  description: 'ddgclib campaign lanes K, C and R: delaunay_ties previous as the 2D default with re-pins, mesh convergence of the new 2D droplet default with its fast mirror moved to a representative mesh, and a 3D two-fluid reference with a 3D gate',
  phases: [
    { title: 'K tie rule as the 2D default', detail: 'delaunay_ties=previous in 2D, re-pin the 2D remap pins, new reconnection probe, capillary rise remap arms re-measured' },
    { title: 'C 2D droplet convergence and fast mirror', detail: 'refinement 5/5 of the 2D default, separation of the refinement-dependent over-decay, fast mirror on a representative mesh' },
    { title: 'R 3D two-fluid reference and gate', detail: 'viscous two-fluid dispersion in 3D, KE gate channels in 3D, projection_every=5 re-judged' },
  ],
}

// ---------------------------------------------------------------------------
// REPLACE THESE FIVE CONSTANTS FOR THE WORKSTATION BEFORE LAUNCHING.
// ROOT: the ddgclib clone; HYP: the hyperct clone next to it (ROOT/hyperct is
// a symlink to HYP/hyperct); SCRATCH: a scratch directory outside both repos;
// PY: the interpreter of the conda env where ddgclib and hyperct are editable
// installs (pip install -e ROOT; pip install -e HYP); BRANCH: master.
// CORES / MAX_PROCS: the workstation's core count and how many solver
// processes a lane may run at once (3D droplet arms are about 8 min each on a
// fast core; the 2D full run about 4 min).
// ---------------------------------------------------------------------------
const ROOT = '/home/stefan_endres/projects/ddgclib'
const HYP = '/home/stefan_endres/projects/hyperct'
const SCRATCH = '/home/stefan_endres/scratch/ddgclib-lanes-7'
const PY = '/home/stefan_endres/.anaconda3/envs/ddg/bin/python'
const BRANCH = 'master'
const CORES = 32
const MAX_PROCS = 8
// Baseline of the three suites on the machine that merged the cloud work
// (the owner's dev PC, 2026-10-10, Python 3.13.12, numpy 2.4.2, scipy
// 1.17.0, matplotlib 3.10.8, OpenBLAS). Two pre-existing failures there,
// both the cloud session's environment items with the identical values and
// present on the hand-off tree before any cloud work (HANDOFF_2026-10-10.md
// section 2 has the measured cause of (a)):
//   (a) test_single_phase_remap.py::TestBoxDecayWithEOS::test_remap_matches_fixed_connectivity
//       (0.4399043770574842 != 0.43990437705748414: the conservative remap is
//       1 + ulp instead of the identity on an unchanged edge set)
//   (b) test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column
//       (umax peak 0.15269571220608844 against the pin 0.15305813130485327)
// Re-measure once on the workstation before launching and replace the three
// strings with what it prints; say in the first lane log which of (a) / (b)
// reproduce there.
const BASELINE = {
  fast: '1366 passed, 1 skipped, 48 deselected, 2 xfailed (no failure)',
  slow: '47 passed, 1369 deselected, 1 xfailed (no failure)',
  hyperct: '363 passed, 15 skipped, 50 deselected, 6 xfailed',
}

for (const [k, v] of Object.entries({ ROOT, HYP, SCRATCH, PY })) {
  if (v.includes('REPLACE')) throw new Error(`constant ${k} still holds the placeholder; edit the head of this script for the workstation`)
}
for (const [k, v] of Object.entries(BASELINE)) {
  if (v.includes('PLACEHOLDER')) throw new Error(`BASELINE.${k} still holds the placeholder; run the suite once and paste its summary line`)
}

const COMMON = `
You are continuing the ddgclib dynamics debugging campaign on the owner's workstation. ddgclib is a Lagrangian discrete-differential-geometry fluid solver (repo root ${ROOT}). Its mesh backend hyperct lives at ${HYP} and is symlinked into the repo as ./hyperct; both are editable installs of the interpreter ${PY}. The owner's standing instructions: get every relevant dynamic test case working with the oscillating droplet as the main benchmark; always ship a fix into the library as long as the method is separated behind the method wrappers (ddgclib.methods: SolverMethods, AXES, PRESETS) and no code is duplicated; commit verified work on master; never touch the owner's unrelated work. The campaign's adversarial metric is accuracy against analytical solutions (ddgclib.analytical and the case references): every claim of improvement is a measured number against an analytical or reference solution, before and after, through presets.

READ FIRST (skim what is not relevant to your lane):
- The top of debugging_plan.md: 'Where the oscillating droplet stands (2026-10)' and the entries of lanes H, T, E, D and V-review (2026-12-03 / 04), with their logs docs_temp/debug_session/laneH-delaunay-ties.md (including the reviewer addendum at its end), laneT-tail-gate-two-fluid.md, laneE-legendre-default.md, laneD-droplet-all-methods.md. Since those lanes: the 3D droplet default shape is perturbation='legendre' (pin l2 0.10102577175913009 / tail 0.1500827821684199), PRESETS['oscillating_droplet_2D'] carries projection_every=2 (pin l2 0.03884136316899254; previous default kept as oscillating_droplet_2D_projection1), and delaunay_ties='previous' is the 3D default of connectivity='delaunay_material'.
- docs_temp/HANDOFF_2026-10-10.md (the earlier hand-off of the merge session: state of every lane, what the static review of lane V found and fixed, what is deferred to this machine).
- docs_temp/HANDOFF_2026-10-07.md (the cloud session: lanes F-review, G, I, X; environment baseline there; open items).
- debugging_plan.md: the status entries from 2026-10-01 onward (lanes R, S, P, L, H, T, O, B, Q, M, W, F, G, I, X, V) and the section "Reproducibility protocol for method lanes" (binding rules, including rule 8 on process dependence).
- METHODS.md: every method axis with status and evidence, the presets, and the case matrix (section 4).
- docs_temp/NEXT_SESSION_PROMPT.md (the standing rules of the campaign and the original lane D brief).
- The lane logs in docs_temp/debug_session/ that your brief names.

RULES
1. Python: run every command from the repo root ${ROOT} as \`${PY} ...\` (editable installs: ddgclib and the live hyperct tree import directly; check once with \`${PY} -c "import hyperct; print(hyperct.__file__)"\`, it must point into ${HYP}). For the hyperct suite: cd ${HYP} && ${PY} -m pytest hyperct/tests -k "not benchmark" -q -p no:cacheprovider. The machine has ${CORES} cores: run at most ${MAX_PROCS} solver processes at once and never a pytest -n fan-out (several pins are process-order sensitive by protocol rule 8).
2. Git: never commit, stash, checkout, reset, restore or otherwise use git to change either working tree or history (the only exception is the dedicated commit step that runs after a lane passes review). Read-only git (log, diff, status, show) is fine. ddgclib is on ${BRANCH} and hyperct on master, so HEAD is the pre-lane state in both: the lane's changes are exactly what \`bash docs_temp/workflows/lane_diff.sh\` prints (add --stat for the file list). The owner has unrelated uncommitted work in the tree (benchmarks/, cases_mean_flow/, .gitignore, ddgclib/tests/test_integrated_validation.py, the dynCA files under cases_dynamic/capillary_rise/); lane_diff.sh excludes it; never touch it.
3. Off limits, never edit AND never execute anything from them, not even from a scratch copy (several scripts chdir to an absolute repo path and overwrite the owner's manuscript files; this happened once): cases_mean_flow/, benchmarks/, tutorials/, test_cases/, manuscript directories. Also off limits for edits: cases_dynamic/capillary_rise_energy_grad/ (another agent owns it); in cases_dynamic/capillary_rise/ do not change the behaviour of the dynCA runners, src/_setup_dynca.py or README_dynCA.md. If a library change of yours can move the numbers of those runners, say so in your lane log.
4. Library over case code: a method a case needs goes into ddgclib (or hyperct) behind a registered axis in ddgclib/methods/_axes.py with a SolverMethods field or builder in ddgclib/methods/_config.py. Cases consume a preset from ddgclib/methods/_presets.py and write methods.json with record_methods. No duplicate hand-rolled loops or closures in case files. Keep changes minimal and surgical, match the existing style, add nothing speculative.
5. Pins: every pinned number in ddgclib/tests must stay bit-identical unless your lane deliberately changes the method behind it. If it does, A/B through presets (preset versus preset.replace(...)), re-pin together with the methods block (baselines under cases_dynamic/oscillating_droplet/baselines carry one), and record old and new values in the lane log. Never loosen a tolerance or delete an assertion to make a test pass. When a lane replaces a default because the old behaviour is a defect, keep the old behaviour reachable as a registered option with status 'broken' when that costs a flag, so earlier results stay reproducible; say so if it is not feasible.
6. Scratch and outputs: do not create files you would need to delete. Probe runs write only under ${SCRATCH}/lane<ID>/ (run case runners from scratch copies or pass an explicit output directory). Anything the lane log needs for reproduction (detector and diagnose scripts) lives in the repository, not in scratch. Only results that are meant to be kept go into the case directory (fig/, results/). A diagnose script worth keeping goes next to its case as diagnose_*.py. Never leave stray outputs in either repository: compare git status --short before you finish.
7. Tests. Fast suite: ${PY} -m pytest ddgclib/tests -q -m "not slow" -p no:cacheprovider. Slow pinned battery: ${PY} -m pytest ddgclib/tests -q -m slow -p no:cacheprovider. hyperct, when you touch it: see rule 1 (the bare pytest -q at the hyperct root fails at collection for unrelated reasons). Use a generous timeout. BASELINE measured before this workflow: fast "${BASELINE.fast}"; slow "${BASELINE.slow}"; hyperct "${BASELINE.hyperct}". "Green" means: no failure beyond the ones named in the BASELINE, and those unchanged (a lane that moves one of them must say why). There is no known failure: the former (a) was fixed by lane V-review (0569092, axis remap_unchanged) and the former (b) by lane H (50f917d, axis delaunay_ties). If any other count moves, say which test and why.
8. Use validation by integrated comparisons (ddgclib.analytical), never point-wise pressure comparisons. Stay in the Lagrangian formalism.
9. Documentation when done: a lane log docs_temp/debug_session/lane<ID>-<slug>.md (what changed and where, measurements with exact numbers and the SolverMethods configuration behind each, measured DO-NOTs, known limits, how to reproduce); a new entry at the TOP of the status log in debugging_plan.md; evidence and status in ddgclib/methods/_axes.py; then ${PY} -m ddgclib.methods --update METHODS.md and edit the case matrix rows in section 4 of METHODS.md by hand. Never use an em dash in prose.
10. If part of the brief turns out wrong or infeasible, do everything that is achievable and state exactly what is left and why. Report honestly: failing tests with their output, unverified claims marked as unverified. State numbers from process-dependent runs as ranges over several fresh processes.
`

const LANES = [
  {
    id: 'K', phase: 'K tie rule as the 2D default',
    brief: `
LANE K: make delaunay_ties='previous' the default in 2D as well. Owner's decision of 2026-12-05 ('yes, please go ahead to make that default').

Evidence: docs_temp/debug_session/laneH-delaunay-ties.md (lane H, commit 50f917d: keep_tied_simplices in ddgclib/methods/_retopo.py, axis delaunay_ties in ddgclib/methods/_axes.py, None resolves by dimension to 3D 'previous' / 2D 'qhull'; measured and not adopted in 2D: pinned 2D hydrostatic remap run, refinement 2, 40 t_ac, KE end 1.407159497893853e-06 with 'previous' against 2.721558596040624e-06 with 'qhull' (fixed-connectivity preset 9.87276507002688e-07), l2 174.37 against 177.89 Pa; refinement 3: 1.1404e-05 against 1.2319e-05; it moves PIN_2D_REMAP_KE_40 in test_case_hydrostatic.py and PIN_UMAX in test_material_delaunay.py (investigator: 0.20282519399577198 -> 0.2029544789831138, not re-measured), and test_domain_volume_and_frozen_set fails on its own assertion 'probe must reconnect' because the only reconnection of that probe was a re-decided tie; it also moves the 2D static capillary rise remap-arm numbers of lane I (docs_temp/debug_session/laneI-static-capillary-rise.md)).

Tasks.
1. Flip the 2D default of the axis to 'previous' ('qhull' stays registered as the old behaviour, status broken, reachable by .replace(delaunay_ties='qhull'), reproducing every old number to the bit: show it on the two 2D pins). Check the code path is really dimension-general in 2D (cocircular cells, boundary edges instead of facets, the volume test) and add a 2D unit test of the same kind as test_3d_ties_keep_the_previous_simplices (1e-15 shifts leave the connectivity unchanged; it must fail with 'qhull').
2. Re-pin with evidence: every pin the flip moves (find them by running the suites, not from the list above), each with old -> new, the A/B through the preset, and the analytical comparison before and after (integrated hydrostatic error, column_errors; Young-Laplace mean height and integrated pressure for the capillary rise remap arm). If any accuracy against an analytical solution gets worse, say so with the number; the decision to flip stands, but the lane log must show it.
3. test_domain_volume_and_frozen_set: give it a probe that reconnects for a real reason (a perturbed or sheared mesh where the Delaunay criterion changes strictly, not a tie) so the assertion keeps its meaning. Do not delete or weaken the assertion.
4. Reproducibility evidence in 2D as lane H gave in 3D: the pinned 2D remap run across OPENBLAS_CORETYPE default / Haswell / Sandybridge and under 8 seeds of a 1e-15 shift, 'qhull' against 'previous'.
5. Carried from the lane H review: put the reviewer's 3D capillary rise remap-arm numbers (the addendum at the end of the lane H log) into the registry evidence of delaunay_ties; state the tie tolerance limit (relative to the squared circumradius) in the axis evidence; re-measure the stale unpinned 3D remap-arm numbers the lane H log lists (lane P / T / Q logs, the METHODS.md Hydrostatic_3D row) with the current default, or mark each as measured under 'qhull'.
6. Say whether any run on the plain connectivity='delaunay' path (the 2D droplet default, the dam break) is tie-decided on its builder mesh: count exact ties at the first rebuilds of those two cases (the insphere criterion to 1e-10 r^2) and report; do not move the rule into the shared rebuild in this lane unless the count shows it matters, and then only behind the same axis with an A/B.
`,
  },
  {
    id: 'C', phase: 'C 2D droplet convergence and fast mirror',
    brief: `
LANE C: mesh convergence of the new 2D droplet default, and its fast mirror moved to a mesh where the default is representative. Owner's decisions of 2026-12-05.

RESUMED LANE: a first implementer of this lane was cut off by a usage limit on 2026-12-06 at about 01:20 before it wrote its lane log or returned. Its partial work is in the working tree (bash docs_temp/workflows/lane_diff.sh --stat: edits to oscillating_droplet_2D.py, src/_metrics.py, the two droplet test files, the diagnose scripts of task 3, and the new cases_dynamic/oscillating_droplet/diagnose_lane_c_convergence.py) and its runs are under ${SCRATCH}/laneC/ (about 55 arm directories named 2d_<arm>_r<refinement>[_dt|_box2_dt|_o<n>_dt] with results/score.json and methods.json, logs/, the queue scripts queueA/B/C.sh and mirror_explore.py). Nothing of it is reviewed. Read the diff and the driver first, decide for each finished run whether it is valid for the current tree (re-run one arm per family in a fresh process and compare to the bit before you rely on the family; re-run whatever was produced before the last edit of the code path it used), finish what is missing, and bring every half-made edit to a consistent state or revert it by editing the file back (never by git). Do not start over what is sound.

Evidence: docs_temp/debug_session/laneT-tail-gate-two-fluid.md (lane T, commit b6ab478): PRESETS['oscillating_droplet_2D'] now carries projection_every=2. Refinement table of the default against the Rayleigh-Lamb reference: 2/2 l2 0.15304577901840444 (previous default 0.05461805995022517), 3/3 0.03884136316899254 (0.17439096487275688), 4/4 0.03325906484992221 (0.2660085309049265); last-quarter mean error +0.216 / +0.029 / -0.062 of eps R0: under-decay on the coarse mesh, over-decay on the fine one, not mesh converged; two-fluid l2 0.02306 at 3/3 and 0.03974 at 4/4; cadences 2, 3, 5 within 9 % in l2, cadence 5 7 % better than 2 at 4/4. The fast mirror of the default in ddgclib/tests/test_case_oscillating_droplet.py runs at 2/2, where the new default is worse than the previous one. Tools: cases_dynamic/oscillating_droplet/diagnose_lane_t_gate.py and diagnose_lane_d_arms.py (reuse; note the lane T review: diagnose_lane_t_gate.py still defaults to --pin base, which is now the PREVIOUS default: fix that default and the docstring), the two-fluid reference module of lane C (July).

Tasks.
1. Convergence: run the default at 5/5 (measure the cost of 4/4 first and budget; at most ${MAX_PROCS} processes) and score all of 2/2, 3/3, 4/4, 5/5 against both references with the lane T gate channels. Then separate the refinement-dependent over-decay at fixed physical dt where the CFL allows (the same dt on two meshes), one factor at a time through preset.replace(...): the redistribution on projected steps (cadence 2 / 3 / 5 / 10), the conservative remap (dual_only against delaunay + remap), and the outer wall at 5 R0 that the two-fluid reference does not contain (a larger box if the setup allows it, otherwise say what is needed). State an observed order of convergence if there is one, or say plainly that the default is not converging and which factor carries the trend. No adoption is asked for; if one cadence dominates cadence 2 on every mesh under the full flip rule of lane T (l2 against both references, the gate on both horizons), report it as a candidate with the numbers and leave the preset unless the dominance is strict on all four meshes, in which case flip, re-pin and keep cadence 2 as a named preset.
2. Fast mirror: move the fast pinned mirror of the 2D default to a configuration where the default is representative of the shipped 3/3 run (same sign of the late error as 3/3, l2 within a stated factor of the 3/3 value) and that still runs in the fast suite's budget (state the wall time before and after; the fast suite is about 170 s in total, keep the mirror in the same order as the one it replaces). Candidates: 3/3 on a shortened horizon with the score restricted to that horizon, or an intermediate mesh (3/2, 2/3). The old 2/2 pin of the default is removed only by being replaced; the previous default's 2/2 mirror (oscillating_droplet_2D_projection1) stays as it is. Old -> new on record. The full-horizon 3/3 pin in the slow battery stays untouched.
3. Carried from the lane T review, where cheap: the 2D score's summary key still carries the old gate term (tail_growth - 1): add a recalibrated summary key beside it (do not change the old one); repoint the diagnose scripts whose logged October numbers belong to the previous default (cases_dynamic/diagnose_determinism.py, diagnose_box_shift.py envelope / floors, diagnose_curvature_path.py, Hagen_Poiseuile/diagnose_frozen_set.py) to oscillating_droplet_2D_projection1 so their logs reproduce by the same command, or say per script why it should follow the default; restore the trailing newline of baseline_oscillation.json only if the file is re-written anyway.
4. Update the 2D part of the droplet section at the top of debugging_plan.md.
`,
  },
  {
    id: 'R', phase: 'R 3D two-fluid reference and gate',
    brief: `
LANE R: a 3D two-fluid reference for the oscillating droplet, the gate channels of lane T in 3D, and the 3D arms re-judged. Owner's decision of 2026-12-05.

Evidence: the 2D exact two-fluid reference of lane C (July; find its module under cases_dynamic/oscillating_droplet/src/ and its tests: the viscous two-fluid dispersion relation solved for the complex frequency, limits tested against the inviscid and the single-fluid results) and how lane T (docs_temp/debug_session/laneT-tail-gate-two-fluid.md, add_two_fluid_ke_gate) builds the gate from its KE shape; docs_temp/debug_session/laneE-legendre-default.md (the 3D default shape is the l = 2 Legendre mode; pin l2 0.10102577175913009 / tail 0.1500827821684199 against the Rayleigh-Lamb reference with Miller-Scriven omega 16.514456476895408 and Lamb beta 31.25; quarter means +0.102, +0.117, -0.044, -0.081 of eps R0; arms: projection_every=5 l2 0.0830251291623092 / tail 0.5049036360556823, projection_every=2 0.10170586990097823 / 0.4527436474565017, redistribute_mass=False 0.3754160200469402 / 0.015112334956078319, exact faces 0.18994813269364044 / 0.2153162498368412); lane T's unverified hand estimate that the pinned 3D run's early KE max is about 1.16 of its perturbation's free energy; lane D's proposal to subtract the eps = 0 run to remove lane G's discrete shape mode.

Tasks.
1. Reference: the normal-mode dispersion relation of small-amplitude shape oscillations of a viscous drop in a viscous outer fluid in 3D (Miller and Scriven 1968; Prosperetti 1980; spherical Bessel / Hankel functions of complex argument), solved for the complex frequency of mode l with the case's parameters, as a library-quality module beside the 2D one with the same interface (frequency, decay rate, R_max(t), KE shape). Derive it or take it from the literature with the equation numbers cited in the docstring (author, year, equation; if you cannot verify an equation number against a source you can actually read, say 'not verified against the source' instead of inventing one). Unit tests against limits that are known in closed form: inviscid two-fluid (Lamb: omega^2 = gamma l (l+1)(l-1)(l+2) / (R^3 ((l+1) rho_in + l rho_out))), low-viscosity single-fluid decay (Lamb: beta = (l-1)(2l+1) nu / R^2), the Miller-Scriven boundary-layer correction at small viscosity, and consistency with the numbers the case already uses (16.514456476895408 and 31.25: say exactly which approximation each of those is and how far the exact root is from them). State what the reference does not contain (the finite box at 5 R0, nonlinearity at eps = 0.05, compressibility).
2. Score: add the two-fluid channels to the 3D score beside the existing ones (l2 against the two-fluid R_max, and the lane T gate: tail deviation from the reference KE shape on the run's frames, KE max over the perturbation's surface free energy for the Legendre mode in 3D (derive it; check lane T's 1.16 estimate), late growth on a 2x horizon), reusing lane T's function rather than duplicating it. Old channels stay.
3. Re-judge in 3D under the full flip rule (lower l2 against both references AND the gate on both horizons), each arm as preset.replace(...) in a fresh process, at most ${MAX_PROCS} at once, score.json and methods.json under ${SCRATCH}/laneR/<arm>/: the pin, projection_every in {2, 3, 5, 10}, redistribute_mass=False, edge_area_source='p_ij_simplex' alone and with the best cadence, and a pump control (the 3D delaunay preset) that the gate must reject. Also the eps = 0 run of the pin, subtracted, to size lane G's discrete shape mode in the early positive error. If an arm wins: flip PRESETS['oscillating_droplet_3D'], re-pin the baseline with the methods block, keep the previous default as a named preset with its numbers pinned in a slow test, move dependent pins deliberately with old -> new. If nothing wins, flip nothing and say what the two-fluid reference attributes the remaining gap to (how much of the late over-decay the reference itself explains).
4. One refinement check of whatever is the default at the end (refinement 3/3 if a run fits in about 2 hours of wall time; otherwise 1/1 against 2/2 and say so): a default that wins on one mesh only must be reported as such (lane T's 2D default is worse at 2/2).
5. Update the 3D part of the droplet section at the top of debugging_plan.md and the protocol's flip-rule text for 3D.
`,
  },
]

const IMPL_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string', description: 'What was done and what was measured, with exact numbers' },
    lane_log: { type: 'string', description: 'Path of the lane log written' },
    files_changed: { type: 'array', items: { type: 'string' } },
    pins_changed: { type: 'array', items: { type: 'object', properties: { name: { type: 'string' }, old: { type: 'string' }, new: { type: 'string' }, reason: { type: 'string' } }, required: ['name', 'old', 'new', 'reason'] } },
    accuracy: { type: 'array', items: { type: 'object', properties: { case: { type: 'string' }, analytical: { type: 'string' }, before: { type: 'string' }, after: { type: 'string' }, methods: { type: 'string' } }, required: ['case', 'analytical', 'before', 'after', 'methods'] }, description: 'Error against the analytical or reference solution before and after the lane, with the SolverMethods configuration' },
    tests: { type: 'object', properties: { fast: { type: 'string' }, slow: { type: 'string' }, hyperct: { type: 'string' } }, required: ['fast', 'slow', 'hyperct'] },
    case_status: { type: 'array', items: { type: 'object', properties: { case: { type: 'string' }, status: { type: 'string' }, evidence: { type: 'string' } }, required: ['case', 'status', 'evidence'] } },
    not_done: { type: 'array', items: { type: 'string' }, description: 'Parts of the brief left open, with the reason' },
    followups: { type: 'array', items: { type: 'string' } },
  },
  required: ['summary', 'lane_log', 'files_changed', 'pins_changed', 'accuracy', 'tests', 'case_status', 'not_done', 'followups'],
}

const VERIFY_SCHEMA = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['pass', 'fail'] },
    tree_green: { type: 'boolean', description: 'fast, slow and (if touched) hyperct suites all pass and METHODS.md is current' },
    goals_met: { type: 'string', enum: ['full', 'partial', 'none'] },
    tests: { type: 'object', properties: { fast: { type: 'string' }, slow: { type: 'string' }, hyperct: { type: 'string' } }, required: ['fast', 'slow', 'hyperct'] },
    remeasured: { type: 'array', items: { type: 'object', properties: { claim: { type: 'string' }, result: { type: 'string' }, confirmed: { type: 'boolean' } }, required: ['claim', 'result', 'confirmed'] } },
    accuracy_verdict: { type: 'string', description: 'For each analytical comparison the lane claims: the number you measured yourself, whether it matches, and whether any accuracy got worse' },
    blocking_issues: { type: 'array', items: { type: 'string' } },
    nonblocking_issues: { type: 'array', items: { type: 'string' } },
  },
  required: ['verdict', 'tree_green', 'goals_met', 'tests', 'remeasured', 'accuracy_verdict', 'blocking_issues', 'nonblocking_issues'],
}

function implPrompt(lane) {
  return `${COMMON}
${lane.brief}
Finish only when the test suites are green and the documentation of rule 9 is written. Your structured result is read by an adversarial reviewer who will re-run the tests and re-measure your headline numbers and every analytical comparison.`
}

function verifyPrompt(lane, impl, round) {
  return `${COMMON}
YOU ARE THE INDEPENDENT, ADVERSARIAL REVIEWER of lane ${lane.id} (review round ${round + 1}). You did not write it. Do not edit any source, test or documentation file; you may write scratch files under ${SCRATCH}/review_${lane.id}/. Your job is to find what is wrong or unproven. Default to doubt: a number you have not measured yourself is unverified.

The lane brief was:
${lane.brief}
The implementer reported:
${JSON.stringify(impl, null, 1)}

Steps.
1. Read the complete lane diff: bash docs_temp/workflows/lane_diff.sh (add --stat for the file list); re-pinned baselines under cases_dynamic/oscillating_droplet/baselines are tracked in git and appear in it. ${lane.reviewOnly ? 'For this review-only lane the diff to read is the committed one named in the brief (git show).' : ''}
2. Re-run the fast suite, the slow battery, and the hyperct suite if hyperct changed. Quote the summary lines.
3. The adversarial metric: re-measure every accuracy claim against the analytical or reference solution yourself (run the lane's reproduce commands, through the presets, with the methods block the lane names) and compare before (HEAD preset, or the preset the lane kept as the old behaviour) and after. Compare numbers digit by digit where a pin is involved. For every re-pinned number check that old and new values are on record and that the baselines carry the methods block. If any accuracy against an analytical solution got worse without the lane saying so, that is blocking.
4. Check the rules: no pinned number changed without evidence; no loosened tolerance or deleted assertion; new switches registered in _axes.py with a SolverMethods field; no duplicate case-local code where the library could do it; METHODS.md current (the drift test in ddgclib/tests/test_methods.py passes); lane log and debugging_plan.md entry written; no em dashes in new prose; off-limits directories neither edited nor executed; no stray probe outputs left in the repositories (compare git status --short of both repos with the lane's file list and the owner's pre-existing uncommitted work listed in docs_temp/HANDOFF_2026-10-10.md).
5. Read the changed code for correctness bugs: wrong conditions, stale caches, silently ignored arguments, behaviour that differs between 2D and 3D without being stated, tests that cannot fail (check new tests against the pre-lane sources where that is cheap: export the HEAD version of the changed modules with git show HEAD:<path> into a scratch package directory and put it first on PYTHONPATH).
6. Judge whether the lane goal is met in full, in part, or not at all, on the evidence you measured yourself.

verdict = pass only when the tree is green and there is no blocking issue. A lane that honestly documents a part it could not finish can still pass with goals_met = partial; list that part under nonblocking_issues. Blocking issues are: red tests, a pin moved without evidence, a claim you could not reproduce, an accuracy regression the lane did not declare, a correctness bug, a rule violation that can still be repaired, missing documentation.`
}

function fixPrompt(lane, impl, verdict, round) {
  return `${COMMON}
YOU ARE FIXING lane ${lane.id} after independent review (fix round ${round}).

The lane brief was:
${lane.brief}
The implementer reported:
${JSON.stringify(impl, null, 1)}

The reviewer's findings:
${JSON.stringify(verdict, null, 1)}

Resolve every blocking issue at its cause (not by weakening a test), address the non-blocking ones where cheap, bring the suites to green, and update the lane log, debugging_plan.md entry and METHODS.md so they describe the final state. If you disagree with a finding, show the measurement that refutes it. Return the full updated report for the lane (not only the delta).`
}

const COMMIT_SCHEMA = {
  type: 'object',
  properties: {
    ddgclib_sha: { type: 'string', description: 'empty string when nothing was committed' },
    hyperct_sha: { type: 'string', description: 'empty string when the lane did not change hyperct' },
    left_unstaged: { type: 'array', items: { type: 'string' }, description: 'lane files deliberately not committed, with the reason' },
  },
  required: ['ddgclib_sha', 'hyperct_sha', 'left_unstaged'],
}

function commitPrompt(lane, impl) {
  return `YOU ARE THE COMMIT STEP for lane ${lane.id} of the ddgclib campaign. The lane passed independent review with green tests. The owner's standing rule is to ship verified work in both repositories (${ROOT} on ${BRANCH} and ${HYP} on master). Do not edit any file. Do not run tests.

The implementer's file list and summary:
${JSON.stringify({ files_changed: impl.files_changed, lane_log: impl.lane_log, pins_changed: impl.pins_changed, summary: impl.summary }, null, 1)}

Steps.
1. cd ${ROOT} && bash docs_temp/workflows/lane_diff.sh --stat shows the lane's files in both repos. Cross-check with the list above. If there is nothing to commit (a review-only lane that found nothing wrong), report empty shas and stop.
2. First run git diff --cached --stat in both repos: the index must be empty. If it is not (a stale staged snapshot from an interrupted step), do NOT commit it: run git reset -q (index only, the working tree is untouched) and check that git diff --cached is now empty. Then stage with explicit paths only: git add <path> <path> ... (this stages the working-tree content). Never use git add -A, -u, . or a directory that contains anything outside the lane. After staging, git diff --cached --stat must list exactly the lane's files and no deletion you did not intend. Baselines under cases_dynamic/oscillating_droplet/baselines are tracked: include them when they changed. A NEW baseline or reference .json file is ignored by the *.json rule of .gitignore and does not appear in lane_diff.sh: stage it with git add -f <path> when the implementer lists it. The workflow script docs_temp/workflows/ddgclib-lanes-7.js is committed by the session owner, not by you.
   NEVER stage: .gitignore; anything under cases_mean_flow/, benchmarks/, tutorials/, test_cases/, cases_dynamic/capillary_rise_energy_grad/; the dynCA runners, src/_setup_dynca.py and README_dynCA.md under cases_dynamic/capillary_rise/; ddgclib/tests/test_integrated_validation.py; generated outputs (results/, fig/, *.log, *.pkl, *.mp4, *.png, pytest-of-*, *.run.xml); anything untracked that is not a source, test or documentation file of this lane.
3. Commit hyperct first (if it changed; branch must be master), then ddgclib (branch must be ${BRANCH}; check git branch --show-current; if it is anything else, stop and report). Message: first line with the repo's prefix convention ENH: / BUG: / MAINT:, a plain one-line summary, ending with (lane ${lane.id}); a body of 5 to 15 lines saying what changed, the headline measured numbers, and every pin that moved as old -> new; no em dashes; then a blank line and exactly this last line:
Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
4. No push, no amend, no rebase, no branch, no tag, no checkout/restore/stash, no other git command that changes history or the working tree (git reset -q without paths or arguments, to clear a stale index, is the one allowed exception).
5. Run git status --short in both repos and report the two commit hashes and any lane file you left unstaged with the reason.`
}

const results = []
for (const lane of LANES) {
  phase(lane.phase)
  let impl
  if (lane.reviewOnly) {
    impl = { summary: 'Committed lane V (08979e1, merged 556d57d) plus the static-review fixes of 2026-10-10 (docs_temp/HANDOFF_2026-10-10.md); never independently reviewed with its numbers re-measured; see docs_temp/debug_session/laneV-impenetrability-and-vote.md', lane_log: 'docs_temp/debug_session/laneV-impenetrability-and-vote.md', files_changed: ['see git show --stat 08979e1 and the fix commit named in docs_temp/HANDOFF_2026-10-10.md'], pins_changed: [], accuracy: [], tests: { fast: 'see docs_temp/HANDOFF_2026-10-10.md', slow: 'see docs_temp/HANDOFF_2026-10-10.md', hyperct: 'unchanged by lane V' }, case_status: [], not_done: [], followups: [] }
  } else {
    impl = await agent(implPrompt(lane), { label: `${lane.id}:implement`, phase: lane.phase, schema: IMPL_SCHEMA })
  }
  if (!impl) {
    log(`lane ${lane.id}: implement agent returned nothing; stopping the chain`)
    results.push({ lane: lane.id, status: 'implement agent returned nothing' })
    break
  }
  let verdict = null
  let fixed_any = false
  const MAX_FIX = 2
  for (let round = 0; round <= MAX_FIX; round++) {
    verdict = await agent(verifyPrompt(lane, impl, round), { label: `${lane.id}:verify${round + 1}`, phase: lane.phase, schema: VERIFY_SCHEMA })
    if (!verdict || verdict.verdict === 'pass' || round === MAX_FIX) break
    log(`lane ${lane.id}: review round ${round + 1} found ${verdict.blocking_issues.length} blocking issue(s); fixing`)
    const fixed = await agent(fixPrompt(lane, impl, verdict, round + 1), { label: `${lane.id}:fix${round + 1}`, phase: lane.phase, schema: IMPL_SCHEMA })
    if (fixed) { impl = fixed; fixed_any = true }
  }
  const status = !verdict ? 'review agent returned nothing' : verdict.verdict
  results.push({ lane: lane.id, status, goals_met: verdict ? verdict.goals_met : 'unknown', impl, verdict })
  log(`lane ${lane.id}: ${status}${verdict ? ' (goals ' + verdict.goals_met + ', tree green ' + verdict.tree_green + ')' : ''}`)
  if (!verdict || !verdict.tree_green) {
    log(`lane ${lane.id} left the tree not green or unreviewed; stopping the chain so the next lane does not build on it`)
    break
  }
  if (verdict.verdict !== 'pass') {
    log(`lane ${lane.id} is green but still has blocking review findings after the fix rounds; not committed, stopping the chain`)
    break
  }
  if (lane.reviewOnly && !fixed_any) {
    log(`lane ${lane.id}: review passed without changes; nothing to commit`)
    continue
  }
  const commit = await agent(commitPrompt(lane, impl), { label: `${lane.id}:commit`, phase: lane.phase, schema: COMMIT_SCHEMA, effort: 'low' })
  results[results.length - 1].commit = commit
  log(`lane ${lane.id}: committed ${commit ? commit.ddgclib_sha + ' ' + commit.hyperct_sha : '(commit agent returned nothing)'}`)
  if (!commit) break
}
return results
