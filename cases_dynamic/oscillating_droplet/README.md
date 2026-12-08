# Oscillating Droplet Case Study

Multiphase oscillating droplet validation case.  An ellipsoidally
perturbed droplet relaxes toward its equilibrium shape under surface
tension, with analytical comparison to the Lamb/Rayleigh solution.

## Running the simulations

```bash
# 2D (overdamped, ~2 min)
python cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py

# 3D (overdamped, ~5 min)
python cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py

# 2D mesh convergence study
python cases_dynamic/oscillating_droplet/mesh_convergence_2D.py

# A/B against the pre-2026-10-05 outer mesh (lane B): the builders used to
# lose outer vertices in their box shift (6 of 145 in 2D, 3 of 189 in 3D,
# the box corner included).  --box-shift evict rebuilds that mesh and
# writes suffixed artifacts (score_evict.json, snapshots_evict/, ...);
# the choice is recorded in methods.json (extra.box_shift).  Both arms of
# every pinned number: diagnose_box_shift.py (census, mesh, floors,
# envelope, shearrun, fullrun).
python cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py --box-shift evict
python cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py --box-shift evict
python cases_dynamic/oscillating_droplet/static_droplet_2D.py --box-shift evict

# 3D initial shape (lanes D and E, 2026-12).  The 3D runner deforms to
# R0 (1 + eps P_2(cos theta)), the l = 2 mode of the Rayleigh-Lamb reference
# (default since 2026-12-04: perturbation_3d = 'legendre' in src/_params.py;
# baselines/baseline_oscillation_3d.json, l2 0.10103 / tail 0.150).  Every
# earlier 3D number used R0 (1 + eps cos(2 theta)), which is not that mode in
# 3D: cos(2 theta) = (4 P_2 - 1) / 3 carries an l = 0 part that shrinks the
# droplet volume by 4.7 % (l2 0.24811 / tail 0.084,
# baselines/baseline_oscillation_3d_cos.json).  --perturbation cos runs that
# shape and writes suffixed artifacts (score_cos.json, ...); the shape is
# recorded in score.json and methods.json (extra.perturbation).  2D has one
# shape (cos(2 theta) is the mode there).
python cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py --perturbation cos

# Every method axis as an A/B arm of the presets (lane D): the arm list,
# one scored arm (the shipped runner with redirected outputs), the table.
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py list
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 2 --arm p2_dual_only --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 3 --arm pij_simplex --out <dir>                     # on the default shape (lane E)
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 3 --arm pij_simplex --perturbation cos --out <dir>  # as lane D measured it
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py table --out <dir>

# 2D default and tail gate (lane T, 2026-12-04).  The 2D runner projects the
# pressure every SECOND step (preset oscillating_droplet_2D: delaunay +
# conservative remap, projection_every=2; baselines/baseline_oscillation.json,
# l2 0.03884, l2 against the two-fluid reference 0.02306).  The default until
# then, the projection every step (l2 0.17439,
# baselines/baseline_oscillation_projection1.json), is the preset
# oscillating_droplet_2D_projection1, policy string delaunay_remap_p1.
# score.json carries the recalibrated KE channels next to the old tail_growth:
# tail_deviation_two_fluid (late-KE ratio against the two-fluid KE shape on the
# same frames), ke_max_over_surface_energy (bound 1), ke_late_growth.
# --horizon 2 continues the same frames to 2 t_end (endurance half of the
# gate; suffixed artifacts score_h2.json, ...).  The 2D arms of
# diagnose_lane_d_arms.py are replace keywords on the PREVIOUS default (arm
# base = every step, arm p2 = the default); diagnose_lane_t_gate.py prints the
# gate table and the flip verdicts from their scores.
python cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py --horizon 2
python cases_dynamic/oscillating_droplet/diagnose_box_shift.py fullrun --runner 2d --policy delaunay_remap_p1 --out <dir> --no-anim
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 2 --arm p2 --horizon 2 --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 2 --arm p2 --refine 4 --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_t_gate.py table --out <dir> [--refine 4]

# 3D two-fluid reference and gate (lane R, 2026-12-06).  src/_two_fluid_3d.py
# solves the viscous two-fluid dispersion relation of the l mode in 3D (root
# -8.6004 + 4.7195i for the case; the 16.51 / 31.25 of the old channels are
# the inviscid frequency and the single-fluid weak-viscosity rate).  The 3D
# score.json carries l2_error_normalized_two_fluid and the KE channels of
# the 2D gate, plus ke_regrowth_after_ref_peak (KE rise after the
# reference's KE maximum; part of the 3D flip rule).  No 3D preset changed:
# projection_every > 1 lowers the l2 and pumps the kinetic energy on longer
# horizons.  The unperturbed droplet (--eps-setup 0) is not at rest on this
# mesh (R_max +0.42 eps R0 at 2/2): read the 3D l2 with that run next to it.
python cases_dynamic/oscillating_droplet/diagnose_lane_r_3d.py reference
python cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py --horizon 2
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 3 --arm p3 --horizon 2 --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 3 --arm base --eps-setup 0 --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 3 --arm base --refine 3 --out <dir>   # about 66 min
python cases_dynamic/oscillating_droplet/diagnose_lane_t_gate.py table --dim 3 --pin base --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_r_3d.py eps0 --out <dir> --arm base

# 3D default since lane Q (2026-12-07): the unperturbed droplet at rest.  The
# discrete force of the round droplet is not zero on these meshes (a residual
# with the pattern of the mesh, 2.9 times the restoring force of the 5 %
# perturbation per interface vertex at 3D refinement 2/2), so the droplet
# moved without any perturbation.  The method axis force_balance=
# 'reference_residual' records that residual once, in the setup, and subtracts
# it: a_i = (F_i - F_i^ref) / m_i (ddgclib/operators/force_balance.py).  The
# preset oscillating_droplet_3D carries it together with projection_every=2
# (baselines/baseline_oscillation_3d.json).  The default until then is the
# preset oscillating_droplet_3D_unbalanced, policy string dual_only_unbalanced
# (baselines/baseline_oscillation_3d_unbalanced.json; with --perturbation cos
# baselines/baseline_oscillation_3d_cos.json).  The 3D arms of
# diagnose_lane_d_arms.py are replace keywords on the PREVIOUS default (arm
# base = the previous default, arm fb_p2 = the default).  The 2D default is
# unchanged (the option works there and fails the 2D l2 rule; arms fb_p2, ...).
python cases_dynamic/oscillating_droplet/oscillating_droplet_3D.py --retopo dual_only_unbalanced
python cases_dynamic/oscillating_droplet/diagnose_lane_q_rest.py residual --dim 3 --refine 2
python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 3 --arm fb_p2 --eps-setup 0 --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_q_rest.py rest --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_t_gate.py table --dim 3 --pin fb --out <dir>

# laneP (2026-12-07): the energy budget of a run by sub-step (KE, surface
# energy, compression energy; the velocity update split by force part) and
# the fraction of the elastic pressure response a cadence retains: 0 with
# projection_every=1 (the fluid has no bulk modulus, which is its
# over-decay), (N - 1) / N at cadence N.  Arms fb_p1000 / p1000 = the
# projection at the first call only.  Log:
# docs_temp/debug_session/laneP-projection-over-decay.md
python cases_dynamic/oscillating_droplet/diagnose_lane_p_budget.py run --dim 2 --arm fb --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_p_budget.py table --out <dir>

# laneF (2026-12-07): the pressure force as the gradient of the stored
# compression energy (method axis pressure_force='energy_gradient',
# arms *_eg).  It closes the energy budget (pressure work + stored
# energy 2e-05 E0 against -0.17) and is measured worse than the centred
# force in 3D and on the cube; not adopted.  reference = the size of the
# force-balance reference force, closure = the budget table, ab = the
# arm table, figure = trajectories against the two-fluid mode.  Log:
# docs_temp/debug_session/laneF-energy-gradient-pressure.md
python cases_dynamic/oscillating_droplet/diagnose_lane_p_budget.py run --dim 2 --arm fb_p1000_eg --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_f_energy_gradient.py closure --out <dir>
python cases_dynamic/oscillating_droplet/diagnose_lane_f_energy_gradient.py reference --dim 2 --arm fb_p2 --arm fb_p2_eg
```

## Outputs

All outputs are saved **within this case directory**:

```
cases_dynamic/oscillating_droplet/
    fig/                                    # Plots and animations
        oscillating_droplet_2D_fluid.png    # Final pressure + velocity snapshot
        oscillating_droplet_2D_phases.png   # Final phase field
        oscillating_droplet_2D_radius.png   # R_max(t) vs analytical
        oscillating_droplet_2D_energy.png   # KE(t)
        oscillating_droplet_2D.mp4          # 2D animation
        oscillating_droplet_3D.mp4          # 3D animation
    results/
        snapshots/                          # JSON state snapshots for replay
            state_000000_t0.000062.json
            state_000001_t0.000684.json
            ...
```

## Viewing results in polyscope

After running a simulation, use the interactive polyscope viewer:

```bash
# Case-specific viewer (auto-detects snapshot path):
python cases_dynamic/oscillating_droplet/view_polyscope.py

# Or use the generic library viewer:
python -m ddgclib.scripts.view_polyscope \
    --snapshots cases_dynamic/oscillating_droplet/results/snapshots/ \
    --scalars p --vectors u
```

## Generating animations

Animations are generated automatically when the simulation scripts run.
They use the standard `dynamic_plot_fluid` from `ddgclib.visualization`
with multiphase overlays (`phase_field`, `interface_field`, `reference_R`).

To regenerate manually from saved snapshots:

```python
from ddgclib.data import StateHistory
from ddgclib.visualization import dynamic_plot_fluid
from ddgclib.scripts.view_polyscope import load_history_from_dir

history, HC = load_history_from_dir('cases_dynamic/oscillating_droplet/results/snapshots/',
                                     fields=('u', 'p', 'phase', 'is_interface'))

dynamic_plot_fluid(history, HC,
                   save_path='output.mp4',
                   phase_field='phase',
                   interface_field='is_interface',
                   reference_R=0.01)
```

## Parameters

See `src/_params.py` for physical parameters.  Two parameter sets:

- **Overdamped** (default): high-viscosity oil, monotonic decay
- **Underdamped**: water-like, oscillatory decay

## Physics

See `INTERFACE_STRESS.md` for the stress computation design and
`FEATURES.md` (project root) for planned improvements.
