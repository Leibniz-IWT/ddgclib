export const meta = {
  name: 'ddgclib-lanes-6',
  description: 'ddgclib campaign lanes E, T and H: Legendre shape as the 3D droplet default with a re-pin, recalibrated 2D tail gate with projection_every=2 re-judged, and the failing 3D hydrostatic remap pin fixed at the cause',
  phases: [
    { title: 'E legendre default for the 3D droplet', detail: 'perturbation=legendre becomes the 3D default, baseline re-pinned, P_l apex score, 3D arms re-judged on the new shape' },
    { title: 'T 2D tail gate on the two-fluid reference', detail: 'recalibrate the tail gate, 2x-horizon endurance, re-judge projection_every=2, adopt by the flip rule' },
    { title: 'H hydrostatic 3D remap pin', detail: 'apply the parallel investigation of test_remap_arm_holds_the_3d_column at the cause' },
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
const SCRATCH = '/home/stefan_endres/scratch/ddgclib-lanes-6'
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
  fast: '1353 passed, 1 skipped, 43 deselected, 2 xfailed (no failure)',
  slow: '1 failed, 41 passed, 1356 deselected, 1 xfailed (the failure is (b))',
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
- The top of debugging_plan.md: 'Where the oscillating droplet stands (2026-10)' and the lane D and lane V-review entries (2026-12-03), with docs_temp/debug_session/laneD-droplet-all-methods.md (lane D: 47 arms, nothing passed the flip rule; commits 0569092 lane V-review and 627f8d3 lane D are HEAD~1 and HEAD~2 of this session's start).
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
7. Tests. Fast suite: ${PY} -m pytest ddgclib/tests -q -m "not slow" -p no:cacheprovider. Slow pinned battery: ${PY} -m pytest ddgclib/tests -q -m slow -p no:cacheprovider. hyperct, when you touch it: see rule 1 (the bare pytest -q at the hyperct root fails at collection for unrelated reasons). Use a generous timeout. BASELINE measured before this workflow: fast "${BASELINE.fast}"; slow "${BASELINE.slow}"; hyperct "${BASELINE.hyperct}". "Green" means: no failure beyond the ones named in the BASELINE, and those unchanged (a lane that moves one of them must say why). The one known failure is (b) test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column (umax peak 0.15269571220608844 against the pin 0.15305813130485327; measured identically on the cloud machine and here, on every tree since 2026-10-06). Never fix it by loosening a tolerance: lane H owns it; lanes E and T leave it alone. The former failure (a) (test_remap_matches_fixed_connectivity) was fixed by lane V-review (0569092, axis remap_unchanged). If any other count moves, say which test and why.
8. Use validation by integrated comparisons (ddgclib.analytical), never point-wise pressure comparisons. Stay in the Lagrangian formalism.
9. Documentation when done: a lane log docs_temp/debug_session/lane<ID>-<slug>.md (what changed and where, measurements with exact numbers and the SolverMethods configuration behind each, measured DO-NOTs, known limits, how to reproduce); a new entry at the TOP of the status log in debugging_plan.md; evidence and status in ddgclib/methods/_axes.py; then ${PY} -m ddgclib.methods --update METHODS.md and edit the case matrix rows in section 4 of METHODS.md by hand. Never use an em dash in prose.
10. If part of the brief turns out wrong or infeasible, do everything that is achievable and state exactly what is left and why. Report honestly: failing tests with their output, unverified claims marked as unverified. State numbers from process-dependent runs as ranges over several fresh processes.
`

const LANES = [
  {
    id: 'E', phase: 'E legendre default for the 3D droplet',
    brief: `
LANE E: make the Legendre shape the default initial shape of the 3D oscillating droplet and re-pin. This is the owner's decision of 2026-12-04 ('go ahead and make legendre the default'), not a flip-rule adoption: lane D showed that the pinned 3D shape R0 (1 + eps cos(2 theta)) is (4 P_2 - 1) / 3 in 3D, the l = 2 mode at 4/3 amplitude plus an l = 0 part with a 4.73 % droplet volume deficit, so the old pin scored a different problem than the Rayleigh-Lamb reference describes.

Evidence: docs_temp/debug_session/laneD-droplet-all-methods.md (the legendre arm: l2 0.10102577175913009 / tail 0.1500827821684199 / R_max_peak 0.010552 on this machine against 0.24811443122046267 / 0.08417379610321848 for the old shape; absolute tail KE 1.09e-8 against 1.47e-7 J), cases_dynamic/oscillating_droplet/src/_setup.py and _params.py (the perturbation keyword lane D added), oscillating_droplet_3D.py (--perturbation), src/_metrics.py (oscillation_score_3d: its apex secondary score still uses cos(l theta) and is wrong off the apex for the Legendre shape), baselines/baseline_oscillation_3d.json with its methods block, ddgclib/tests/test_case_oscillating_droplet.py, diagnose_lane_d_arms.py (the arm driver: reuse it, do not duplicate it).

Tasks.
1. Default: perturbation='legendre' becomes the default of the 3D setup, runner and params; the old shape stays reachable by its keyword value with its old numbers on record (a pinned test of the old shape through the keyword, so 0.24811443136179492 / 0.0841737962816189 stays reproducible). 2D is unchanged (cos(2 theta) is the mode there): check that no 2D number moves, to the bit. Find every consumer of the 3D setup (tests, diagnose drivers of lanes J, M, Q, B, D, the 3D delaunay control, README, METHODS.md case matrix) and either move it deliberately with old -> new on record or pin it to the old shape explicitly with the reason.
2. Score: extend the apex secondary score of oscillation_score_3d to P_l for the Legendre shape (keep the cos(l theta) form for the old shape), with a unit test against an analytical P_2 surface.
3. Re-pin baseline_oscillation_3d.json with the methods block and the perturbation recorded; old and new values in the lane log. State the numbers of this machine; the previous baselines were pinned on another build and differ at 5.7e-10 relative, so say which machine the new pin is from and that the pin test passes here to its existing tolerance.
4. Re-judge on the new shape: re-run the 3D single-axis arms of lane D that were measured on the old shape and could change verdict (edge_area_source='p_ij_simplex', remap='conservative' with and without projection_every in {2, 5}, redistribute_mass=False, curvature_path='csf_dual', the delaunay control) against the new pin, at most ${MAX_PROCS} processes at once, and apply the flip rule (better l2 AND tail). Lane D already measured exact faces on the Legendre shape at l2 0.190 and the projection cadence at 0.1017; confirm rather than assume. If something wins, flip the preset, re-pin, keep the previous preset as a named preset.
5. Update 'Where the oscillating droplet stands (2026-10)' at the top of debugging_plan.md (the 3D rows and the remaining 3D gap: +0.10 early, -0.08 late on the mode) and add the lane entry.
`,
  },
  {
    id: 'T', phase: 'T 2D tail gate on the two-fluid reference',
    brief: `
LANE T: recalibrate the tail gate of the 2D oscillating droplet on the two-fluid reference, then re-judge projection_every=2. Owner's decision of 2026-12-04.

Evidence: docs_temp/debug_session/laneD-droplet-all-methods.md and the droplet section at the top of debugging_plan.md: the flip rule is 'better l2 AND tail against the pin', where tail is the growth ratio of the late kinetic energy; the exact two-fluid reference of lane C (July) itself has tail 1.6783 on the scored horizon (its KE peak at 0.1234 s lies after t_end 0.1143 s; uniform sampling gives 1.6595), while the pinned preset sits at 0.99989 because it over-decays. So the gate rewards the over-decay and rejected the two most faithful arms: projection_every=2 with remap (l2 0.03884 / tail 1.39367) and dual_only + projection_every=2 (l2 0.028752043369977175 / tail 1.3559437225617894, two-fluid l2 0.012257; opt-in preset oscillating_droplet_2D_dual_only_projection2). The tail gate exists to catch a KE pump (the bare-Delaunay control, tail 1.255, l2 0.683, is the known pump): the new gate must still reject that arm. Code: cases_dynamic/oscillating_droplet/src/_metrics.py, the two-fluid reference module of lane C, the protocol section 'Reproducibility protocol for method lanes' in debugging_plan.md (the flip rule text), ddgclib/tests/test_case_oscillating_droplet.py, diagnose_lane_d_arms.py.

Tasks.
1. Define the recalibrated gate and implement it in the case's score as a new channel beside the old one (the old tail stays in score.json so every earlier number remains comparable): the tail measured against the reference's own tail on the same frames (deviation of the run's late-KE ratio from the two-fluid KE shape's ratio, sampled at the run's frame times), and an endurance channel on a 2x horizon (KE envelope against the reference's envelope, no growth beyond it). Choose the exact definition by what separates the known pump (bare Delaunay) from the faithful arms with margin, show the numbers for the pin, dual_only, projection2, dual_only_projection2 and bare_delaunay under old and new gate, and write the definition into the protocol section. Do not tune the definition until a preferred arm passes: fix it from the reference and the pump control, then read off the verdicts.
2. Re-judge under the new gate: projection_every=2 on the remap preset and on dual_only, each also on the 2x horizon (a run that passes the short horizon and pumps on the long one fails), plus projection_every in {3, 5} as neighbours so the cadence choice is not a single point. Every arm as preset.replace(...) in a fresh process with score.json and methods.json under ${SCRATCH}/laneT/<arm>/.
3. Adopt by the flip rule under the new gate (better l2 AND the recalibrated tail, AND the 2x endurance holds). If an arm wins: flip PRESETS['oscillating_droplet_2D'], re-pin baseline 2D with the methods block, keep the previous preset as a named preset with its numbers pinned, move every dependent pin deliberately with old -> new on record. If nothing wins under the honest gate, say so with the numbers and flip nothing.
4. 3D: say whether the same recalibration applies (there is no 3D two-fluid reference; lane D named building one as the next experiment). Do not invent a 3D gate without a reference; record what would be needed.
5. Update the droplet section at the top of debugging_plan.md (2D rows, the gate definition, what remains) and add the lane entry.
`,
  },
  {
    id: 'H', phase: 'H hydrostatic 3D remap pin',
    brief: `
LANE H: the one remaining red test, ddgclib/tests/test_case_hydrostatic.py::TestColumn3D::test_remap_arm_holds_the_3d_column (slow): umax peak 0.15269571220608844 against the pin 0.15305813130485327 +- 1.5e-07 (2.4e-3 relative). The identical failing value was measured on the cloud machine (2026-10-06, another BLAS) and on this machine on every tree since, so it is not machine noise: either the pin was recorded from a state that no committed tree reproduces, or a later lane moved the run without a re-pin. The test's docstring says the cospherical mesh is tie-decided at 1e-15.

A parallel investigator was started at the same time as this workflow and writes its findings to ${SCRATCH}/hydro3d/REPORT.md (cause, the commit that moved the number if any, measurements, a proposed fix, and a patch file beside it if it has one). Read that report first. If it is missing or inconclusive, investigate yourself: export the trees with git archive into scratch (ddgclib and hyperct at the commit that recorded the pin, found with git log -S on the pin value, and at later lane commits) and bisect the value with PYTHONPATH pointing at the exported pair; check whether the result depends on the process (PYTHONHASHSEED, test order, OPENBLAS_NUM_THREADS) and on tie-breaking of cospherical points in the 3D Delaunay / dual.

Goal: the test is green for a reason. Acceptable outcomes, in order of preference: (1) a real tie-dependence or bug fixed at the cause in the library (or hyperct), with every pin that the fix moves A/B-ed and re-pinned with evidence; (2) the pin shown to be stale (the commit that moved the method is identified and the move was deliberate but its re-pin missed this test): re-pin with old -> new and the commit on record, and state why the new value is the right one (compare the run's physics before and after: column held, umax, mass drift, integrated hydrostatic pressure error). Not acceptable: a looser tolerance, a skip, an xfail. If the run is tie-decided and cannot be made deterministic across builds, say what would make it so and leave the test as it is with the evidence in the lane log.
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
2. First run git diff --cached --stat in both repos: the index must be empty. If it is not (a stale staged snapshot from an interrupted step), do NOT commit it: run git reset -q (index only, the working tree is untouched) and check that git diff --cached is now empty. Then stage with explicit paths only: git add <path> <path> ... (this stages the working-tree content). Never use git add -A, -u, . or a directory that contains anything outside the lane. After staging, git diff --cached --stat must list exactly the lane's files and no deletion you did not intend. Baselines under cases_dynamic/oscillating_droplet/baselines are tracked: include them when they changed. The workflow script docs_temp/workflows/ddgclib-lanes-6.js is committed by the session owner, not by you.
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
