"""Physical parameters for the oscillating droplet test case.

Two parameter sets are provided:

- **Overdamped (high viscosity)**: Oil-like droplet in a viscous outer fluid.
  Monotonic decay of perturbation — easiest to validate.
- **Underdamped (water-like)**: Lower viscosity, oscillatory decay.
  Harder but shows frequency validation.

References
----------
- Lamb, H. (1932). *Hydrodynamics*, Cambridge University Press, §275.
- Rayleigh, Lord (1879). "On the capillary phenomena of jets".
  Proc. R. Soc. Lond. 29, 71–97.
- Prosperetti, A. (1980). "Free oscillations of drops and bubbles:
  the initial-value problem". J. Fluid Mech. 100(2), 333–347.
"""
import numpy as np


# =====================================================================
# Overdamped case (high viscosity — monotonic decay)
# =====================================================================

# Droplet (phase 1) — viscous oil
rho_d = 800.0          # kg/m³
mu_d = 0.5             # Pa·s  (high viscosity)

# Outer fluid (phase 0)
rho_o = 1000.0         # kg/m³
mu_o = 0.1             # Pa·s

# Interface
gamma = 0.05           # N/m (surface tension)
R0 = 0.01              # m (equilibrium radius)

# Perturbation (mode l=2 ellipsoidal deformation)
epsilon = 0.05         # relative amplitude: 5% of R0
l = 2                  # oscillation mode number

# Analytical (3D, mode l=2)
omega_sq_3d = l * (l - 1) * (l + 2) * gamma / (rho_d * R0**3)
beta_3d = (l - 1) * (2 * l + 1) * mu_d / (rho_d * R0**2)

# Analytical (2D, mode l=2)
omega_sq_2d = (l**3 - l) * gamma / (rho_d * R0**3)
beta_2d = (2 * l**2 - 1) * mu_d / (rho_d * R0**2)

# Timescales
T_osc_3d = 2 * np.pi / np.sqrt(omega_sq_3d) if omega_sq_3d > 0 else np.inf
tau_damp_3d = 1.0 / beta_3d if beta_3d > 0 else np.inf
T_osc_2d = 2 * np.pi / np.sqrt(omega_sq_2d) if omega_sq_2d > 0 else np.inf
tau_damp_2d = 1.0 / beta_2d if beta_2d > 0 else np.inf

# Simulation time (5 damping times)
t_end_3d = 5 * tau_damp_3d
t_end_2d = 5 * tau_damp_2d

# EOS (weakly compressible)
# Sound speed: 10× the max expected velocity scale.
# NOTE: raising the floor to 50 m/s cleans up acoustic reflections but
# tightens dt by ~10x — net effect on the oscillation score is weak
# once the real KE-growth bugs (interface stress) dominate.  Revisit
# this after Phase 6 (per-phase interface stress rewrite) lands.
u_scale = epsilon * R0 * max(np.sqrt(abs(omega_sq_3d)), beta_3d)
c_s = max(10.0 * u_scale, 1.0)   # floor at 1 m/s
K_d = rho_d * c_s**2             # bulk modulus (droplet)
K_o = rho_o * c_s**2             # bulk modulus (outer)

# Viscous restriction of the explicit time step of both dynamic runners
# (laneS, 2026-12-06, docs_temp/debug_session/laneS-viscous-time-step.md):
# dt <= c_visc * dx^2 / nu over the edges and phases the viscous flux
# sees (ddgclib.operators.multiphase_stress.explicit_viscous_dt).  The
# step had an acoustic and a capillary term only; nu_d dt / dx^2 was 0.61
# at 2D refinement 4/4 and 1.39 at 5/5.  The explicit-Euler limit of the
# viscous operator is 0.808 of this number at 4/4 (measured: stable at
# 0.798, lost at 0.829; laneC's bracket was 0.77 to 0.92) and 0.764 at
# 5/5, so 0.5 keeps a margin of 1.5 to 1.6; 0.75 was the alternative
# that leaves the 4/4 step unchanged.  Inactive on every pinned mesh (2D 3/3: 0.10, the 2/3 fast
# mirror: 0.25, 3D 2/2: 0.17); active on every 2D mesh with droplet
# refinement 4 or finer.  float('inf') restores the step before laneS
# (diagnose_lane_d_arms.py run --c-visc inf reproduces the runner-step
# runs made before laneS on those meshes).
c_visc = 0.5

# Retopology policy for the 2D dynamic oscillation runner
# (oscillating_droplet_2D.py).  Lane-5 dynamic configuration sweep
# (2026-07-02, docs_temp/debug_session/lane5-dynamic-config-sweep.md)
# on the full 1839-step run at identical parameters:
#
#   policy                     l2_error  tail_growth  KE_max [J]
#   per-step Delaunay (old)    0.48992   1.72505      4.07e-02 (still growing)
#   dual_only (new default)    0.17857   0.99925      8.32e-07 (physical decay)
#
# 'dual_only' keeps the interface-conforming builder connectivity for
# the whole run (skip_triangulation=True in _retopologize_multiphase)
# while still refreshing duals, per-phase splits, mass redistribution
# and EOS pressures every step.  Per-step global Delaunay reconnection
# on the moving mesh injects spurious KE ~5e4x the physical level and
# is the dominant l2/tail error source; with dual_only the KE(t)
# envelope quantitatively matches the analytical overdamped decay
# (peak t 0.055 vs 0.060 s; tail decay rate 6.79 vs 7.18 1/s).
# Displacement-gated Delaunay (eps in {0.01,0.05,0.2}*h_min) and
# hybrid gate+dual-refresh policies were all worse than either
# extreme; see the lane log for the full sweep table.
#
# DEFAULT FLIPPED 2026-07-29 (lane E adoption,
# docs_temp/debug_session/laneE-adoption-defaults.md) to
# 'delaunay_remap': per-step FULL Delaunay reconnection with the
# lane-D conservative remap (retopo_remap='conservative' in
# _retopologize_multiphase).  Same full 1839-step run:
#
#   policy                     l2_error  tail_growth  KE_max [J]
#   per-step Delaunay          0.48992   1.72505      4.07e-02 (growing)
#   dual_only (lane-5 default) 0.17857   0.99925      8.32e-07
#   delaunay_remap (default)   0.17479   0.99990      8.3173e-07
#
# Rationale: scores at least as well as dual_only on every channel,
# keeps retopology honestly ACTIVE every step (the library targets
# complex/changing topologies — dual_only freezes connectivity and
# cannot generalize to large-deformation cases), and long-run proofs
# are clean: 2000-step static endurance (u=0, per-step Delaunay,
# remap ON) holds the pinned 2.2717e-3 force floor with rel spread
# 1.3e-15 and machine-precision mass; a 2x-horizon (3678-step)
# dynamic run shows no late-time KE growth (late max / t=3/4 value
# = 1.0) with mass drift 4.5e-14.  Cost: 1.61x wall vs dual_only
# (205.8 s vs 127.5 s full run).  Known cosmetic caveat: the outer
# phase's TaitMurnaghan pressure() saturates transiently on churned
# corner/boundary dual cells during the pre-restore EOS evaluation
# (clip_count ~5.7e4 over the full run; the conservative remap then
# overwrites those values for persistent (vertex, phase) entries, and
# every outcome channel above is clean).
# The pinned floor tests (test_case_oscillating_droplet.py) keep
# exercising the per-step Delaunay path via setup's default retopo_fn;
# 'dual_only' remains supported here as an opt-in.
#
# laneH (2026-07-30, docs_temp/debug_session/laneH-2d-over-decay.md):
# the residual l2 0.17479 is ATTRIBUTED — the every-call
# pressure-preserving mass redistribution erases each step's local EOS
# compression response (pressure STRUCTURE frozen, laneD §1.1), which
# makes the l=2 amplitude decay 3-4x the analytical rate.  The opt-in
# fix is `projection_every=N` in `_retopologize_multiphase` (bind via
# partial into retopo_fn, exactly like retopo_remap): with
# delaunay_remap + projection_every in {2,3,5,20} the same full run
# scores l2 0.0380-0.0419 (vs 0.17479) and lands on the exact
# two-fluid reference (laneC) to ~2% (l2_two_fluid 0.0219-0.0261,
# KE-shape corr 0.994) with reconnection still active every step.
# NOT adopted as default: tail_growth then reads 1.38-1.40 because the
# genuine two-fluid KE peaks at t=0.1234 s, beyond t_end=0.1143 (the
# analytic two-fluid tail on this horizon is 1.66) — the tail<=1.0
# gate is calibrated on the single-fluid overdamped envelope and is
# unattainable for a faithful run; the current default passes it only
# because the every-call projection reshapes KE onto that envelope.
# Recalibrate the score references before revisiting adoption.
#
# Policy strings map to solver-method presets in ddgclib.methods.PRESETS
# (oscillating_droplet_2D.py:_POLICY_PRESETS); every method axis of each
# preset, its status and evidence are tabulated in METHODS.md:
#   'delaunay_remap'    -> 'oscillating_droplet_2D'              (default;
#                          projection_every=2 since laneT 2026-12-04)
#   'delaunay_remap_p1' -> 'oscillating_droplet_2D_projection1'  (the default
#                          until laneT: projection every step)
#   'dual_only'         -> 'oscillating_droplet_2D_dual_only'
#   'delaunay'          -> 'oscillating_droplet_2D_bare_delaunay' (measured worse)
#   'delaunay_remap_p2' -> 'oscillating_droplet_2D_projection2'  (laneH opt-in;
#                          the same axes as the default since laneT)
#   'dual_only_p2'      -> 'oscillating_droplet_2D_dual_only_projection2'
#                          (laneD 2026-12 opt-in: l2 0.02875, two-fluid l2
#                          0.01226, tail 1.356; fails the flip rule on tail)
#
# laneD (2026-12, docs_temp/debug_session/laneD-droplet-all-methods.md):
# every method axis added or changed since 2026-09-25 was tried on both
# runners (diagnose_lane_d_arms.py); no arm is better in l2 AND tail than
# the pins, so both defaults stay.  The tail gate itself is the open
# decision in 2D: the KE shape of the two-fluid reference has tail 1.6783
# on this horizon (the pin 0.99989 correlates with it at 0.597, the
# projection arms at 0.985 to 0.990).
#
# DEFAULT PRESET CHANGED 2026-12-04 (laneT, the owner's decision to
# recalibrate the gate; docs_temp/debug_session/laneT-tail-gate-two-fluid.md):
# the policy string stays 'delaunay_remap', its preset
# 'oscillating_droplet_2D' carries projection_every=2.  The tail gate is
# recalibrated on the two-fluid KE shape (src/_metrics.py:
# add_two_fluid_ke_gate, tail_gate_two_fluid; debugging_plan.md protocol
# rule 5): tail deviation from the reference's late-KE ratio on the same
# frames, KE max over the free energy of the perturbation (bound 1), late
# growth on the 2x horizon.  Same full 1839-step run, workstation:
#
#   preset                       l2_error  l2_two_fluid  tail_growth  tail_dev  KE_max/E0
#   ..._projection1 (old)        0.17439   0.18420       0.99989      -0.404    0.142
#   oscillating_droplet_2D       0.03884   0.02306       1.39367      -0.170    0.194
#   ..._dual_only_projection2    0.02875   0.01226       1.35594      -0.192    0.177
#   ..._bare_delaunay (pump)     0.68262   0.69034       1.25495      -0.252    6949.5
#
# On the 2x horizon the default follows the reference past its KE maximum
# (late-KE ratio 1.00025 against 1.00769, last-quarter growth 0.854 against
# 0.861; old default 0.70667 and 0.344).  Refinement (l2, new against
# old): 2/2 0.15305 against 0.05462 (the coarse mesh under-decays and the
# every-step over-decay cancels it), 3/3 0.03884 against 0.17439, 4/4
# 0.03326 against 0.26601; neither is mesh converged.  3D is unchanged
# (no 3D two-fluid reference).
retopo_policy_2d = 'delaunay_remap'

# Retopology policy for the 3D dynamic oscillation runner
# (oscillating_droplet_3D.py).  First 3D A/B with the Tier 3B score
# harness (2026-07-29, docs_temp/debug_session/laneB-3d-score-harness.md)
# on the full 872-step run at identical parameters (refine 2/2):
#
#   policy                     l2_error  tail_growth  mass_drift
#   per-step Delaunay (old)    1.52446   0.47067      3.87e-14
#   dual_only (new default)    0.24811   0.08410      1.91e-14
#
# Lane-5's caveat (3D skip-triangulation has different boundary-volume
# bookkeeping, batch_e_star zeroing) was verified BEFORE trusting the
# score: step-granular probe shows identical boundary count (96),
# identical |dV/V0| step-0 boundary-zeroing artefact (0.357050), exact
# simplex volumes engaged in both paths, machine-precision mass; the
# harness's dual_vol_*/n_interface_* fields confirm it on the full run
# (interface 98 constant, no boundary saturation in either policy).
# The pinned 3D floor tests keep exercising the per-step Delaunay path
# via setup's default retopo_fn.
# Lane-E adoption A/B (2026-07-29): 'delaunay_remap' (the new 2D
# default) was measured in 3D and REJECTED — l2 1.87348 / tail 0.25327
# vs dual_only's 0.24811 / 0.08410 (fails the better-l2-AND-tail flip
# rule).  The remap does suppress the Delaunay KE pump (KE_max 6.14e-8
# vs 1.74e-6 J) but amplifies the known droplet-inflation physics gap
# (R_max_peak 0.011559 vs 0.010790), its dual-volume churn matches
# plain Delaunay (drift_post 5.08e-3 vs 1.07e-4), and the lane-D
# 3D-bookkeeping caveat is real (droplet vol_corr gauge reaches 0.9696
# within 20 steps; outer-phase EOS pressure clips fire on the Delaunay
# path).  Keep 'dual_only'; see laneE-adoption-defaults.md.
# Presets (ddgclib.methods.PRESETS, METHODS.md): 'dual_only' ->
# 'oscillating_droplet_3D', 'delaunay' -> 'oscillating_droplet_3D_delaunay',
# 'dual_only_unbalanced' -> 'oscillating_droplet_3D_unbalanced' (the default
# until laneQ, 2026-12-07; every number of this block above that entry).
# laneD (2026-12) re-tried the remap in 3D after lanes O, Q and B (full
# outer mesh; fan cache and exact faces; projection cadence 2 and 5):
# l2 1.21 to 1.87, still rejected.  It also found that the pinned initial
# shape R0 (1 + eps cos(2 theta)) is not the l = 2 mode in 3D (it carries
# an l = 0 part of -eps / 3, a 4.7 % volume deficit): with the setup choice
# perturbation='legendre' (--perturbation legendre) the same preset scores
# l2 0.10103 / tail 0.15008 against 0.24811 / 0.08417.  Lane D left the
# default shape unchanged (worse tail ratio); see its lane log, section 4.
#
# laneR (2026-12-06, docs_temp/debug_session/laneR-3d-two-fluid-reference.md):
# the 3D score carries a two-fluid reference as well (src/_two_fluid_3d.py:
# the viscous two-fluid dispersion relation, least-damped root s = -8.6004
# + 4.7195i for these parameters, i.e. omega 9.8102 / beta 8.6004 in place
# of the inviscid-frequency / single-fluid-decay pair 16.5145 / 31.25) and
# the KE channels of laneT's gate.  Default shape, refinement 2/2,
# workstation:
#
#   arm (preset.replace)       l2       l2_two_fluid  KE_max/E0  regrowth 2x  apex l2 2x
#   dual_only (default, pin)   0.10103  0.09161       1.1608     1.00         0.127
#   projection_every=2         0.10171  0.06479       0.8869     3.12         0.176
#   projection_every=3         0.09082  0.06414       0.8424     3.45         0.245
#   projection_every=5         0.08303  0.06573       0.8173     3.32         0.298
#   projection_every=10        0.07695  0.06612       0.8004     3.23         0.335
#   edge_area_source p_ij_simplex  0.18995  0.21083   0.8621     1.00         0.168
#   redistribute_mass=False    0.37542  0.40770       31.67      4.32         0.502
#   connectivity='delaunay'    1.59654  1.56978       129.8      31.2         2.021
#
# NOTHING FLIPPED.  Cadences 3, 5 and 10 pass laneT's gate as written
# (lower l2 against both references, energy bound, tail, late growth on
# 1x and 2x), but their kinetic energy grows again after the reference's
# KE maximum (column "regrowth": largest KE over the smallest earlier KE
# after 0.1063 s; on the 4x horizon cadence 3 ends at a new KE maximum,
# 1.12 E0, cadence 5 at 1.73 E0) and the pole leaves R_max (apex l2).  The
# gate's late-growth check cannot see it: it is scaled by an early KE
# maximum near 0.01 s that the UNPERTURBED droplet (eps = 0, same preset)
# produces alone, 1.08 E0 on the default and 0.82 E0 with cadence 3.  That
# droplet settles at R_max +0.42 eps R0 / R_min -0.99 eps R0 (laneG's
# discrete shape of the cube-sphere), so the pinned l2 0.101 is a
# cancellation: with the eps = 0 run subtracted the default is a
# one-signed over-decay (quarter means -0.06, -0.28, -0.45, -0.50; l2
# 0.366, two-fluid 0.396).  The two-fluid reference explains none of the
# late over-decay: it lies above the old pair by 0.057 / 0.047 eps R0 in
# the middle quarters.  The 3D flip rule therefore carries a fourth check
# (tail_gate_two_fluid(..., regrowth=True); debugging_plan.md rule 5).
#
# DEFAULT PRESET CHANGED 2026-12-07 (laneQ,
# docs_temp/debug_session/laneQ-droplet-at-rest.md): the policy string
# stays 'dual_only', its preset 'oscillating_droplet_3D' carries
# force_balance='reference_residual' and projection_every=2.  The default
# until then is the policy 'dual_only_unbalanced' -> preset
# 'oscillating_droplet_3D_unbalanced' (baselines/
# baseline_oscillation_3d_unbalanced.json; with --perturbation cos
# baselines/baseline_oscillation_3d_cos.json).  Cause of the motion of the
# unperturbed droplet: the discrete force of the round droplet with the
# analytical Young-Laplace jump is not zero.  Per interface vertex its rms
# radial part is 0.0753 gamma R0 at 2/2 and 0.0143 at 3/3, which is 2.9
# and 2.2 times the restoring force of the 5 % perturbation, with the
# pattern of the cube-sphere (no l = 2 part, 3 % l = 0; the best scalar
# jump removes 8 %).  The axis records that force once (the setup, after
# the run's own first retopology) and subtracts it:
#     a_i = (F_i - F_i^ref) / m_i.
# Unperturbed droplet over the scored horizon, before -> after (eps R0, E0):
#   2/2  R_max +0.4248 -> +6.7e-08   R_min -0.9886 -> -3.4e-08   KE 1.0825 -> 2.5e-24
#   3/3  R_max +0.9602 -> +1.0e-07   R_min -0.44   -> -9.2e-08   KE 0.2221 -> 4.3e-26
# Arms with the droplet at rest (replace keywords on the previous default,
# shape legendre, workstation):
#
#   arm                          l2 2/2   two-fluid  l2 3/3   two-fluid  KE_max/E0  regrowth 2x
#   previous default             0.10103  0.09161    0.43832  0.40305    1.1608     1.00
#   balance, projection_every=1  0.36325  0.39360    0.38524  0.41615    0.1626     1.00
#   balance, projection_every=2  0.11753  0.13870    0.03947  0.04743    0.1299     1.00   <- default
#   balance, projection_every=3  0.11815  0.13904    0.04023  0.04514    0.1302     1.00
#   balance, projection_every=5  0.11826  0.13907    not run             0.1310     1.00
#   balance, projection_every=10 0.11820  0.13899    not run             0.1315     1.00
#
# The second row is the over-decay of the every-step projection alone (last
# quarter -0.50 eps R0 on both meshes); the old pin 0.10103 was that against
# the +0.42 of the unperturbed droplet.  A cadence of 2 removes it, and with
# the droplet at rest it no longer pumps: one KE maximum of 0.13 E0 near the
# reference's (0.074 s at 2/2, 0.104 s at 3/3; reference 0.106 s).  The l2
# at 2/2 is higher than the old pin and falls by 3 to 3/3.  2D: the option
# brings the 2D droplet to rest as well and fails the 2D l2 rule (0.05418
# against 0.03884 at 3/3, 0.06172 against 0.03323 at 4/4), so
# retopo_policy_2d and its preset are unchanged.
retopo_policy_3d = 'dual_only'

# Initial shape of the 3D runner (oscillating_droplet_3D.py
# --perturbation; setup_oscillating_droplet(perturbation=)).
# DEFAULT CHANGED 2026-12-04 (lane E, the owner's decision, not a
# flip-rule adoption; docs_temp/debug_session/laneE-legendre-default.md)
# from 'cos' to 'legendre': R0 (1 + eps P_l(cos theta)) is the mode l the
# Rayleigh-Lamb reference describes, 'cos' in 3D is (4 P_2 - 1) / 3.
#
#   shape                 l2_error             tail_growth          R_max_peak
#   'cos' (old pin)       0.24811443122046267  0.08417379610321848  0.010790
#   'legendre' (default)  0.10102577175913009  0.1500827821684199   0.010552
#
# (the workstation's numbers on the preset that was the default until laneQ,
# 2026-12-07, now 'oscillating_droplet_3D_unbalanced' / --retopo
# dual_only_unbalanced: baselines/baseline_oscillation_3d_unbalanced.json
# is its 'legendre' run, baselines/baseline_oscillation_3d_cos.json its
# 'cos' run; baselines/baseline_oscillation_3d.json is the default preset
# on 'legendre').  2D has one shape: cos(l theta) is the mode there.
perturbation_3d = 'legendre'

# Domain size (outer box should be ≥ 5× droplet radius)
L_domain = 5.0 * R0

# Default mesh refinement
n_refine_outer = 3
n_refine_droplet = 3

# Time stepping
dt_default = 0.1 * R0 / c_s     # CFL-based default dt
n_steps_default = int(t_end_3d / dt_default) + 1
record_every = max(1, n_steps_default // 100)

# Young-Laplace pressure jump at equilibrium
delta_P_2d = gamma / R0           # 2D: ΔP = γ/R
delta_P_3d = 2 * gamma / R0       # 3D: ΔP = 2γ/R


# =====================================================================
# Underdamped case (water-like — oscillatory decay)
# =====================================================================

class UnderdampedParams:
    """Lower-viscosity parameter set for oscillatory validation."""
    rho_d = 1000.0       # kg/m³
    mu_d = 0.001         # Pa·s (water)
    rho_o = 1.225        # kg/m³ (air)
    mu_o = 1.81e-5       # Pa·s (air)
    gamma = 0.072        # N/m (water-air)
    R0 = 0.001           # m (1 mm droplet)
    epsilon = 0.05
    l = 2
    # omega_sq_3d ≈ 5.76e8 → ω ≈ 24000 rad/s → T ≈ 0.26 ms
    # beta_3d ≈ 5.0 → very underdamped
