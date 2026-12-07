export const meta = {
  name: 'ddgclib-lanes-8',
  description: 'ddgclib campaign lanes S, Q and P: a viscous bound in the droplet time step and the 2D error limit separated by amplitude, the unperturbed droplet brought to rest with the 3D cadences re-judged, and the mechanism of the over-decay of the every-step projection',
  phases: [
    { title: 'S viscous time step bound and 2D error limit', detail: 'viscous number in the droplet time step (2D and 3D), eps halved at 4/4, signed late error pinned beside l2' },
    { title: 'Q unperturbed droplet at rest', detail: 'cause of the eps = 0 motion in 3D and 2D, a consistent start state behind a registered option, 3D cadences re-judged on two meshes' },
    { title: 'P over-decay of the every-step projection', detail: 'energy budget of one projected step, which sub-step dissipates, a fix behind an axis if one is found' },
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
const SCRATCH = '/home/stefan_endres/scratch/ddgclib-lanes-8'
const PY = '/home/stefan_endres/.anaconda3/envs/ddg/bin/python'
const BRANCH = 'master'
const CORES = 32
const MAX_PROCS = 8
// Only the mechanical commit step runs on this model; every other agent
// inherits the session model (owner's instruction of 2026-12-07).
const MODEL = 'opus'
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
  fast: '1380 passed, 1 skipped, 49 deselected, 2 xfailed (no failure)',
  slow: '48 passed, 1383 deselected, 1 xfailed (no failure)',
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
- The top of debugging_plan.md: 'Where the oscillating droplet stands (2026-10)' and the entries of lanes R, C and K (2026-12-05 / 06; commits 7b04477, 51fd4e2, c617066; their logs are docs_temp/debug_session/laneR-3d-two-fluid-reference.md, laneC-2d-default-mesh-convergence.md, laneK-delaunay-ties-2d.md: delaunay_ties='previous' is the default in 2D and 3D; the 2D default is not mesh converged and its fast mirror runs at outer 2 / droplet 3 on half the horizon; the 3D score carries a viscous two-fluid reference and the gate channels, no 3D preset was flipped, and the unperturbed 3D droplet is not at rest), then the entries of lanes H, T, E, D and V-review (2026-12-03 / 04), with their logs docs_temp/debug_session/laneH-delaunay-ties.md (including the reviewer addendum at its end), laneT-tail-gate-two-fluid.md, laneE-legendre-default.md, laneD-droplet-all-methods.md. Since those lanes: the 3D droplet default shape is perturbation='legendre' (pin l2 0.10102577175913009 / tail 0.1500827821684199), PRESETS['oscillating_droplet_2D'] carries projection_every=2 (pin l2 0.03884136316899254; previous default kept as oscillating_droplet_2D_projection1), and delaunay_ties='previous' is the 3D default of connectivity='delaunay_material'.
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
    id: 'S', phase: 'S viscous time step bound and 2D error limit',
    brief: `
LANE S: a viscous bound in the droplet runners' time step, the source of the 2D error limit separated by amplitude, and a signed pin beside the 2D l2. Decisions taken by the session owner under the owner's standing instruction of 2026-12-05 to continue autonomously and choose defaults (each must be recorded in the lane log as old -> new with the reason, so the owner can reverse it).

Evidence: docs_temp/debug_session/ lane C log of 2026-12-06 (commit 51fd4e2; laneC-2d-default-mesh-convergence.md): the 2D default at refinement 5/5 with the runner's step is lost within 24 steps on every arm; the runner's step has no viscous term; nu_d dt/dx^2 on the shortest droplet edge is 0.081 / 0.097 / 0.614 / 1.386 on 2/2..5/5; measured limit between 0.77 and 0.92 (short probes, diagnose_lane_c_convergence.py stability). Diagonal at one stable dt: l2 0.15275 / 0.03896 / 0.03309 / 0.04804, signed last-quarter error +0.2170 / +0.0295 / -0.0611 / -0.0850 of eps R0, levelling off near -0.09 (Aitken, unverified); the pinned 3/3 l2 sits next to the sign change of the error; the stitched droplet-in-box mesh has isolated short edges for unequal refinements.

Tasks.
1. Time step: add the viscous restriction to the time step of the 2D droplet runner (and the 3D runner if it has the same gap: measure its viscous number at 2/2 and 3/3 first) as dt = min(current step, C_visc dx_min^2 / nu_max) over the edges and the phase viscosities that the explicit viscous term actually sees. If a shared time-step helper exists in the library, put it there, not in the case file; if the step is a method choice by the registry's standards, register it. Decision: C_visc = 0.5 (a margin of 1.5 below the measured failure bracket; 0.75 was the alternative that leaves 4/4 unchanged). Requirement: no pinned run changes its step (3/3 is at 0.097, the fast mirror at 0.25): show bit identity of every droplet pin. Then run the default at 5/5 with the runner's own (now bounded) step and at 4/4 with its new step, score both against both references, and state whether the bound is sufficient over the full horizon. Sharpen the bracket only if it is cheap; say plainly that it is an empirical bracket unless you derive the limit for the explicit operator on this mesh.
2. Source of the limit near -0.09: run the default at 4/4 (and 3/3) with eps halved and, if cheap, quartered (add an eps option to the arm driver; the runner reads a module-level epsilon). The error is normalised by eps R0, so a share that is nonlinear in eps scales with eps and a discretisation share does not: report the signed late error against eps and state which share carries the limit. Also run eps = 0 in 2D at 3/3 and 4/4 and report how far the unperturbed 2D droplet moves in units of eps R0 (lane R found the 3D unperturbed droplet moves by +0.42 eps R0 at 2/2; lane Q follows up on it, so write the 2D numbers where lane Q finds them).
3. Signed pin: add the signed last-quarter error as a pinned channel beside l2 in the slow 3/3 pin of the default and of the previous default (new assertions only; no existing pin moves), so a method change cannot win by moving the zero crossing unnoticed. Add one line to the protocol's 2D flip rule in debugging_plan.md: a candidate is judged on 3/3 AND 4/4.
4. Update the 2D part of the droplet section at the top of debugging_plan.md.
`,
  },
  {
    id: 'Q', phase: 'Q unperturbed droplet at rest',
    brief: `
LANE Q: bring the unperturbed droplet to rest, then re-judge the 3D cadences. Chosen by the session owner under the owner's standing instruction of 2026-12-05 to continue autonomously; it is the first follow-up of lane R.

Evidence: docs_temp/debug_session/ lane R log of 2026-12-06 (commit 7b04477; laneR-3d-two-fluid-reference.md): the eps = 0 run of the 3D pin is not at rest: R_max goes to +0.4248 eps R0 and R_min to -0.99 eps R0 with KE max 1.0825 E0 (E0 = free energy of the Legendre perturbation, 6.283185307179589e-08 J); at 3/3 the bump grows to +0.96 eps R0; with the eps = 0 run subtracted the pin is a one-signed over-decay (l2 0.10103 -> 0.36594), so the pinned l2 is a cancellation; the 3D default does not converge (l2 3.21 / 0.101 / 0.438 at 1/1, 2/2, 3/3); cadences 3, 5, 10 pass lane T's gate but pump kinetic energy on 2x and 4x and were not adopted; the 3D pin fails the energy bound (1.1608 E0). docs_temp/debug_session/laneG-3d-inflation-gap.md (discrete shape mode) and lane S of this round (2D eps = 0 numbers). Criterion command: cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 3 --arm base --eps-setup 0.

Tasks.
1. Cause. Measure what drives the eps = 0 droplet, one factor at a time, in 3D at 2/2 and 3/3 and in 2D at 3/3: the residual force of the start state per vertex (surface tension force of the discrete sphere against the pressure jump the setup assigns; is the assigned jump 2 gamma / R of the analytical sphere while the discrete curvature operator on the polyhedral droplet gives another value, and is the residual a constant offset or an l >= 2 pattern of the mesh), the per-phase mass and density assignment (lane D found the setup assigns per-phase masses before the perturbation), the first projection / redistribution / remap step (does a projected step move a droplet that is in exact discrete force balance), and the compressible relaxation of the pressure. Report the residual force as an integrated quantity (per vertex force over gamma R0, and its projection on the l = 2 mode), not point-wise pressures.
2. Fix at the cause, in the library behind a registered option (a setup keyword of the droplet setup if it is a start-state choice, as perturbation= is; an axis if it is a method), old behaviour reachable. Candidates, to be decided by measurement: assign the start pressures from the discrete force balance (the pressure jump that the discrete surface tension operator balances on this mesh); or relax the unperturbed discrete droplet to its discrete equilibrium shape first and impose the perturbation as a displacement of that shape; or subtract the frozen residual force of the eps = 0 state. Prefer the one that is a consistent start state over one that alters the dynamics. Acceptance: the eps = 0 run stays within 0.05 eps R0 in R_max and R_min and below 0.01 E0 in KE over the scored horizon at 2/2 AND 3/3 in 3D, with mass and volume conserved as before. If it cannot be reached, report how far each candidate gets and why.
3. Re-judge with the fix as the start state, each arm as preset.replace(...) in a fresh process, at most ${MAX_PROCS} at once, under ${SCRATCH}/laneQ/<arm>/: the pin and projection_every in {2, 3, 5, 10} at 2/2 on 1x and 2x, and the pin and the best two at 3/3 on 1x (3/3 costs about 66 min per 1x run), against both references with every gate channel including lane R's regrowth check. Flip rule for this lane (stricter than the brief of lane R, decided now): lower l2 against both references at 2/2 AND 3/3, the gate including regrowth passed on 1x and 2x at 2/2, and KE max below the energy bound. If the new start state is accepted (task 2) make it the 3D default and re-pin the 3D baseline with its methods block, old shape and old start state reachable and the old numbers kept in a named baseline file as lane E did; if in addition a cadence wins the rule, flip PRESETS['oscillating_droplet_3D'], keep the previous default as a named preset pinned in a slow test, and move dependent pins deliberately with old -> new. If the start state is not accepted, flip nothing.
4. 2D: apply the same start state in 2D only if lane S's eps = 0 numbers show the 2D droplet moves by more than 0.05 eps R0; then A/B the 2D default on 3/3 and 4/4 with the signed late error and adopt under the 2D rule (both meshes). Otherwise state that 2D is at rest and leave it.
5. Update the 3D part of the droplet section at the top of debugging_plan.md.
`,
  },
  {
    id: 'P', phase: 'P over-decay of the every-step projection',
    brief: `
LANE P: why the every-step projection over-decays, and a fix if the mechanism allows one. Chosen by the session owner under the owner's standing instruction of 2026-12-05 to continue autonomously.

Evidence: lane C log (commit 51fd4e2): the every-step projection's share of the 2D over-decay is -0.244 / -0.312 / -0.344 / -0.348 of eps R0 on 2/2..5/5 and does not vanish with the mesh or the time step: a consistent error of projection_every=1, which is still the default of every multiphase preset except the 2D droplet, and of 3D. Lane R log (commit 7b04477): the same in 3D (subtracted last-quarter mean -0.505 at 2/2, -0.529 at 3/3). Lane T log: projection_every=2 adopted in 2D on that evidence; cadences 2 / 3 / 5 / 10 differ little, so the error is not proportional to the number of projections. Lane Q of this round (start state at rest; read its log first and use its start state if it was adopted).

Tasks.
1. Energy budget of one projected step in 2D at 3/3 (the cheap case), split by sub-step in the order the integrator runs them (retopology, conservative remap of mass and momentum, mass redistribution, pressure update from the equation of state, anything else the projection does): kinetic energy, surface energy (gamma times interface length), compression energy and their sum before and after each sub-step, summed over the run, for projection_every 1 and 2. Which sub-step removes the energy, and is the loss per projection or per unit time? Explain why cadence 2 loses so much less than cadence 1 while 2, 3, 5, 10 are alike (candidates to test, not to assume: a sub-step that is idempotent only after one unprojected step; a pressure reset that removes the acoustic part every step; a momentum remap that is first-order diffusive in the displacement per step; redistribution acting on the interface vertices' normal velocity).
2. Confirm the mechanism with a control that isolates it (switch the single sub-step off or replace it by its conservative variant through preset.replace(...) where an axis exists; a scratch monkeypatch is acceptable for diagnosis only, never shipped) and with the same budget in 3D at 2/2 on a short horizon.
3. If the mechanism is a defect of one sub-step, fix it in the library behind a registered axis (old behaviour reachable, status broken if it is a defect), A/B through presets on the 2D droplet at 3/3 and 4/4 (l2 against both references, signed late error, the gate on 1x and 2x) and on the 3D droplet at 2/2, and on every other multiphase preset that ships projection_every=1 with its own analytical comparison (capillary rise static height, the two-phase hydrostatic column, whatever METHODS.md section 4 lists; do not execute the dynCA runners). Adopt per case only under that case's flip rule; re-pin deliberately with old -> new. If the fix makes projection_every=1 as good as 2 in 2D, say so and leave the 2D preset's cadence as it is unless the rule is met on both meshes.
4. If no fix is found, report the mechanism with the budget table, what was ruled out, and the experiment that would decide it. Do not flip a cadence in another case as a workaround without that case's rule being met.
5. Update debugging_plan.md (droplet section and status entry).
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
2. First run git diff --cached --stat in both repos: the index must be empty. If it is not (a stale staged snapshot from an interrupted step), do NOT commit it: run git reset -q (index only, the working tree is untouched) and check that git diff --cached is now empty. Then stage with explicit paths only: git add <path> <path> ... (this stages the working-tree content). Never use git add -A, -u, . or a directory that contains anything outside the lane. After staging, git diff --cached --stat must list exactly the lane's files and no deletion you did not intend. Baselines under cases_dynamic/oscillating_droplet/baselines are tracked: include them when they changed. A NEW baseline or reference .json file is ignored by the *.json rule of .gitignore and does not appear in lane_diff.sh: stage it with git add -f <path> when the implementer lists it. The workflow script docs_temp/workflows/ddgclib-lanes-8.js is committed by the session owner, not by you.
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
  const commit = await agent(commitPrompt(lane, impl), { label: `${lane.id}:commit`, phase: lane.phase, schema: COMMIT_SCHEMA, effort: 'low', model: MODEL })
  results[results.length - 1].commit = commit
  log(`lane ${lane.id}: committed ${commit ? commit.ddgclib_sha + ' ' + commit.hyperct_sha : '(commit agent returned nothing)'}`)
  if (!commit) break
}
return results
