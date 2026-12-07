#!/usr/bin/env python3
"""2D oscillating droplet simulation.

Produces:
  fig/oscillating_droplet_2D_fluid.png    — final pressure + velocity snapshot
  fig/oscillating_droplet_2D_phases.png   — final phase field
  fig/oscillating_droplet_2D_radius.png   — R_max(t) vs analytical
  fig/oscillating_droplet_2D_energy.png   — KE(t)
  fig/oscillating_droplet_2D.mp4          — animation (pressure + velocity + interface)
  results/oscillating_droplet_2D/snapshots/ — JSON snapshots for polyscope

Usage
-----
    python cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py
    python cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py \
        --box-shift evict    # A/B: the lossy pre-laneB outer mesh (6 of
                             # 145 outer vertices missing); writes
                             # suffixed artifacts (score_evict.json, ...)
    python cases_dynamic/oscillating_droplet/oscillating_droplet_2D.py \
        --horizon 2          # endurance run of the tail gate (laneT): the
                             # same frames continued to 2 t_end; writes
                             # suffixed artifacts (score_h2.json, ...)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet.src._params import (
    R0, epsilon, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o,
    L_domain, n_refine_outer, n_refine_droplet, beta_2d, t_end_2d,
    retopo_policy_2d, c_visc,
)
from cases_dynamic.oscillating_droplet.src._analytical import (
    rayleigh_frequency, lamb_damping_rate, damped_frequency,
    max_radius_envelope, lamb_damping_rate_two_fluid,
    two_fluid_omega_beta_2d,
)
from cases_dynamic.oscillating_droplet.src._setup import (
    setup_oscillating_droplet,
)
from cases_dynamic.oscillating_droplet.src._plot_helpers import (
    plot_droplet_fluid, plot_droplet_phases,
    plot_radius_envelope, plot_energy_history, plot_apex_trajectory,
    compute_diagnostics,
)
from cases_dynamic.oscillating_droplet.src._metrics import (
    oscillation_score, save_score, add_two_fluid_reference,
    add_two_fluid_ke_gate,
)
from ddgclib.data import StateHistory
from ddgclib.methods import PRESETS, record_methods
from ddgclib.operators.multiphase_stress import explicit_viscous_dt
from ddgclib.visualization import dynamic_plot_fluid

_CASE_DIR = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_CASE_DIR, 'fig')
_RESULTS = os.path.join(_CASE_DIR, 'results')
_SNAPSHOTS = os.path.join(_RESULTS, 'snapshots')

# Retopology policy string (src/_params.py) -> solver-method preset
# (ddgclib.methods.PRESETS; every axis of each preset is documented in
# METHODS.md at the repo root).
_POLICY_PRESETS = {
    'delaunay_remap': 'oscillating_droplet_2D',      # cadence 2 since laneT
    'delaunay_remap_p1': 'oscillating_droplet_2D_projection1',
    'dual_only': 'oscillating_droplet_2D_dual_only',
    'delaunay': 'oscillating_droplet_2D_bare_delaunay',
    'delaunay_remap_p2': 'oscillating_droplet_2D_projection2',
    'dual_only_p2': 'oscillating_droplet_2D_dual_only_projection2',
}


def main(box_shift: str = 'move_all', methods=None, horizon: int = 1,
         dt: float | None = None, epsilon_setup: float | None = None):
    """*methods*: an A/B arm (``preset.replace(...)``, laneD
    ``diagnose_lane_d_arms.py``); ``None`` = the preset of
    ``retopo_policy_2d``.  An arm is recorded as policy ``'arm'``.
    *horizon*: the run continues to ``horizon * t_end`` with the frame
    cadence of the standard run (laneT: 2 = the endurance horizon of the
    tail gate; its score is not comparable with a standard pin).
    *dt*: a fixed time step in place of the runner's one (laneC of
    December: the same physical dt on several meshes; recorded as
    ``dt_override`` in the score).  It must not exceed the acoustic and
    capillary (CFL) step of the mesh.  It is NOT held to the viscous
    step of laneS, so that the fixed-step runs made before laneS
    reproduce: a step above it prints a warning, and the score records
    ``viscous_number`` = max nu dt / dx^2 (the explicit limit is 0.76
    to 0.86 of it on the diagonal meshes, ``src/_params.py:c_visc``).
    *epsilon_setup*: the amplitude the mesh is built with in place of
    the case's ``epsilon``, as in the 3D runner (laneS: 0.0 = the
    unperturbed droplet).  The time step is that of its own mesh and the
    scores stay normalised by the case's ``epsilon``; suffixed
    artifacts."""
    dim = 2
    eps_setup = epsilon if epsilon_setup is None else epsilon_setup
    policy = retopo_policy_2d if methods is None else 'arm'
    print("=" * 60)
    print("2D Oscillating Droplet — Overdamped Case")
    print("=" * 60)
    # laneB (2026-10-05): the outer box shift of droplet_in_box_2d is a
    # setup choice ('move_all' keeps every outer vertex; 'evict' is the
    # lossy loop every number before laneB was produced on).  Non-default
    # arms write suffixed artifacts so an A/B never clobbers the baseline.
    suffix = '' if box_shift == 'move_all' else f'_{box_shift}'
    if epsilon_setup is not None:
        suffix += f'_eps{epsilon_setup:g}'
    if horizon != 1:
        suffix += f'_h{horizon}'
    snapshots_dir = _SNAPSHOTS + suffix

    # -- Solver methods (single source of truth for every method switch) --
    if methods is None:
        methods = PRESETS[_POLICY_PRESETS[retopo_policy_2d]]
    print(methods.describe())

    omega = rayleigh_frequency(l, gamma, rho_d, R0, dim=dim, rho_outer=rho_o)
    beta = lamb_damping_rate(l, mu_d, rho_d, R0, dim=dim)
    omega_d = damped_frequency(omega, beta)
    regime = "underdamped" if omega_d > 0 else "overdamped"
    print(f"Mode l={l}: omega={omega:.2f}, beta={beta:.2f}, "
          f"omega_d={omega_d:.2f} ({regime})")

    # -- Setup --
    print("\nBuilding mesh...")
    # The preset owns every method choice of the setup (split_method,
    # redistribute_mass at mps.refresh; the force axes in dudt_fn) and of
    # the run (methods.integrate below): setup and runtime cannot drift.
    HC, bV, mps, bc_set, dudt_fn, _setup_retopo_fn, params = \
        setup_oscillating_droplet(
            dim=dim, R0=R0, epsilon=eps_setup, l=l,
            rho_d=rho_d, rho_o=rho_o, mu_d=mu_d, mu_o=mu_o,
            gamma=gamma, K_d=K_d, K_o=K_o, L_domain=L_domain,
            refinement_outer=n_refine_outer,
            refinement_droplet=n_refine_droplet,
            box_shift=box_shift,
            methods=methods,
        )
    n_verts = sum(1 for _ in HC.V)
    n_iface = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
    print(f"Mesh: {n_verts} vertices, {n_iface} interface "
          f"(box_shift={box_shift})")

    # -- Retopology policy: lane-5 sweep + lane-E adoption + lane-H
    # cadence opt-in, all documented in src/_params.py and METHODS.md.
    # The preset builds the same partial(_retopologize_multiphase, ...)
    # the policy dispatch used to build by hand (bit-identical, see
    # ddgclib/tests/test_methods.py).
    print(f"Retopo policy: {policy} -> preset "
          f"{_POLICY_PRESETS.get(policy, methods.label)}")

    # -- CFL timestep --
    c_s = np.sqrt(K_d / rho_d)
    dx_min = min(
        np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim])
        for v in HC.V for nb in v.nn
        if np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]) > 1e-15
    )
    dt_cfl = min(0.25 * dx_min / c_s,
                 0.5 * np.sqrt(rho_d * dx_min**3 / gamma) if gamma > 0 else 1.0)
    # laneS (2026-12-06): the viscous restriction of the explicit step,
    # c_visc * dx^2 / nu over the edges and phases the viscous flux sees.
    # Inactive on the pinned meshes (3/3: 0.10 of dx^2 / nu), it decides
    # on every mesh with droplet refinement 4 or finer (0.61 at 4/4, 1.39
    # at 5/5 without it).  dx2_nu: the bound at c_visc = 1, so that
    # c_visc = inf (no bound, the step before laneS) stays finite below.
    dx2_nu = explicit_viscous_dt(HC, mps, dim=dim, c_visc=1.0)
    dt_viscous = c_visc * dx2_nu
    dt_runner = min(dt_cfl, dt_viscous)
    if dt is None:
        dt = dt_runner
    elif dt > dt_cfl * (1 + 1e-12):
        raise ValueError(f"dt={dt!r} exceeds the CFL step {dt_cfl!r}")
    viscous_number = dt / dx2_nu        # max nu dt / dx^2 of the step taken
    if dt > dt_viscous * (1 + 1e-12):
        print(f"WARNING: dt={dt!r} exceeds the viscous step "
              f"{dt_viscous!r}: nu dt / dx^2 = {viscous_number:.4f} > "
              f"c_visc = {c_visc} (explicit limit 0.76 to 0.86, laneS)")
    t_end = min(t_end_2d, 5.0 / beta if beta > 0 else 0.01)
    n_steps = int(t_end / dt) + 1
    record_every = max(1, n_steps // 200)
    if horizon != 1:        # the standard run's frames, continued
        t_end = horizon * t_end
        n_steps = int(t_end / dt) + 1
    print(f"dt={dt:.2e}, n_steps={n_steps}, t_end={t_end:.4f}")

    # -- Recording --
    os.makedirs(snapshots_dir, exist_ok=True)
    os.makedirs(_FIG, exist_ok=True)

    # StateHistory records u, p AND phase/interface for multiphase animation
    history = StateHistory(
        fields=['u', 'p', 'phase', 'is_interface'],
        record_every=record_every,
        save_dir=snapshots_dir,
    )

    diag_list: list[dict] = []

    def record(t):
        d = compute_diagnostics(HC, dim=dim)
        d['t'] = float(t)
        diag_list.append(d)

    record(0.0)

    def callback(step, t, HC_cb, bV_cb=None, diagnostics=None):
        history.callback(step, t, HC_cb, bV_cb, diagnostics)
        if step % record_every == 0:
            record(t)
            if step % (record_every * 10) == 0:
                d = diag_list[-1]
                print(f"  t={t:.4e} | R_max={d['R_max']:.6f} | "
                      f"r_apex={d['r_apex']:.6f} | "
                      f"KE={d['KE']:.4e} | mass={d['total_mass']:.6f}")

    # -- Run --
    print("\nRunning simulation...")
    # methods.integrate builds retopologize_fn + every integrator-level
    # retopology kwarg (remesh_mode, remesh_kwargs, ...) from the preset.
    t_final = methods.integrate(
        HC, bV, dudt_fn, dt=dt, n_steps=n_steps,
        bc_set=bc_set, callback=callback, mps=mps,
    )

    record(t_final)

    t_arr = np.array([d['t'] for d in diag_list])
    R_max_arr = np.array([d['R_max'] for d in diag_list])
    KE_arr = np.array([d['KE'] for d in diag_list])
    mass_arr = np.array([d['total_mass'] for d in diag_list])
    r_apex_arr = np.array([d['r_apex'] for d in diag_list])
    theta_apex_arr = np.array([d['theta_apex'] for d in diag_list])
    R_max_analytical = max_radius_envelope(t_arr, R0, epsilon, omega, beta, l=l)

    print(f"\nMass conservation: |dM/M0| = "
          f"{abs(mass_arr[-1] - mass_arr[0]) / mass_arr[0]:.4e}")
    print(f"Final R_max: {R_max_arr[-1]:.6f} (R0 = {R0})")
    print(f"StateHistory: {history.n_snapshots} snapshots")

    # -- Score --
    score = oscillation_score(
        diag_list, R0=R0, epsilon=epsilon, l=l, omega=omega, beta=beta,
    )
    # Secondary two-fluid reference (lane C): exact 2D two-fluid
    # normal-mode dispersion (outer bath rho_o/mu_o included; no-slip
    # wall at 5*R0 still NOT modelled).  The pinned metric above stays
    # the single-fluid Lamb one for regression continuity.
    omega_tf, beta_tf = two_fluid_omega_beta_2d(
        l, gamma, mu_d, rho_d, R0, mu_outer=mu_o, rho_outer=rho_o,
    )
    beta_tf_energy = lamb_damping_rate_two_fluid(
        l, mu_d, rho_d, R0, mu_outer=mu_o, rho_outer=rho_o,
    )
    score = add_two_fluid_reference(
        score, diag_list, R0=R0, epsilon=epsilon, l=l,
        omega_two_fluid=omega_tf, beta_two_fluid=beta_tf,
        beta_energy=beta_tf_energy,
    )
    # Recalibrated KE channels (laneT): the late-KE ratio against the
    # two-fluid KE shape on the same frames, KE max against the free
    # energy of the perturbation.  The pinned tail_growth stays.
    score = add_two_fluid_ke_gate(
        score, diag_list, R0=R0, epsilon=epsilon, l=l, gamma=gamma,
        omega_two_fluid=omega_tf, beta_two_fluid=beta_tf,
    )
    score['horizon'] = horizon
    if dt != dt_runner:
        score['dt_override'] = dt
        score['viscous_number'] = viscous_number
    if epsilon_setup is not None:
        score['epsilon_setup'] = epsilon_setup
    # Setup choices the score depends on (laneB; baseline diffs ignore
    # non-numeric keys).
    score['refinement_outer'] = n_refine_outer
    score['refinement_droplet'] = n_refine_droplet
    score['retopo_policy'] = policy
    score['box_shift'] = params['box_shift']
    score_path = os.path.join(_RESULTS, f'score{suffix}.json')
    save_score(score_path, score, methods=methods)   # self-describing score
    # Methods actually used (requested config + implicit choices resolved
    # on the final mesh + git state), next to the score.
    record_methods(
        os.path.join(_RESULTS, f'methods{suffix}.json'), methods, HC,
        extra={'retopo_policy': policy, 'dt': dt, 'dt_cfl': dt_cfl,
               'dt_viscous': dt_viscous, 'c_visc': c_visc,
               'viscous_number': viscous_number,
               'epsilon': epsilon, 'epsilon_setup': eps_setup,
               'L_domain': L_domain,
               'n_steps': n_steps, 't_end': t_end, 'horizon': horizon,
               'refinement_outer': n_refine_outer,
               'refinement_droplet': n_refine_droplet,
               'box_shift': params['box_shift'],
               'clamp_gap': params['clamp_gap'],
               'reference_force_max': params['reference_force_max'],
               'K_d': K_d, 'K_o': K_o},
    )
    # Raw diagnostic series alongside (scalar fields only — 'com' is an
    # ndarray), so future reference changes can re-score without
    # re-running the case.
    diag_scalars = [
        {k: float(v) for k, v in dd.items() if np.ndim(v) == 0}
        for dd in diag_list
    ]
    save_score(os.path.join(_RESULTS, f'diag_series{suffix}.json'),
               {'kind': 'diag_series', 'diags': diag_scalars})
    print(f"\nOscillation score saved to {score_path}")
    print(f"  summary                  = {score['summary']:.4e}")
    print(f"  summary_two_fluid_gate   = "
          f"{score['summary_two_fluid_gate']:.4e}")
    print(f"  l2_error_normalized      = {score['l2_error_normalized']:.4e}")
    print(f"  linf_error_normalized    = {score['linf_error_normalized']:.4e}")
    print(f"  late_mean_error_norm     = "
          f"{score['late_mean_error_normalized']:+.4e}")
    print(f"  tail_growth              = {score['tail_growth']:.4e}")
    print(f"  mass_drift               = {score['mass_drift']:.4e}")
    print(f"  -- two-fluid reference (omega={omega_tf:.4f}, "
          f"beta={beta_tf:.4f}; energy-method beta={beta_tf_energy:.4f}) --")
    print(f"  l2_error_norm_two_fluid  = "
          f"{score['l2_error_normalized_two_fluid']:.4e}")
    print(f"  linf_error_norm_two_fluid= "
          f"{score['linf_error_normalized_two_fluid']:.4e}")
    print(f"  tail_deviation_two_fluid = "
          f"{score['tail_deviation_two_fluid']:+.4e} (reference tail "
          f"{score['tail_growth_two_fluid_ref']:.4f})")
    print(f"  ke_max_over_surface_energy = "
          f"{score['ke_max_over_surface_energy']:.4e}")
    print(f"  ke_late_growth           = {score['ke_late_growth']:.4e} "
          f"(reference {score['ke_late_growth_two_fluid_ref']:.4f})")

    # -- Static plots --
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        plot_droplet_fluid(HC, bV=bV, t=t_final, dim=dim,
                           save_path=os.path.join(_FIG, f'oscillating_droplet_2D_fluid{suffix}.png'))
        plot_droplet_phases(HC, bV=bV, dim=dim,
                            title=f"Phase field (t={t_final:.4f} s)",
                            save_path=os.path.join(_FIG, f'oscillating_droplet_2D_phases{suffix}.png'))

        fig, ax = plt.subplots(figsize=(8, 5))
        plot_radius_envelope(t_arr, R_max_arr, R_max_analytical, R0=R0, ax=ax)
        fig.savefig(os.path.join(_FIG, f'oscillating_droplet_2D_radius{suffix}.png'), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        plot_energy_history(t_arr, KE_arr, ax=ax)
        fig.savefig(os.path.join(_FIG, f'oscillating_droplet_2D_energy{suffix}.png'), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        plot_apex_trajectory(
            t_arr, r_apex_arr, theta_apex_arr,
            R0=R0, epsilon=epsilon, l=l, omega=omega, beta=beta, ax=ax,
        )
        fig.savefig(os.path.join(_FIG, f'oscillating_droplet_2D_apex{suffix}.png'), dpi=150)
        plt.close(fig)
        print("Static plots saved to fig/")
    except ImportError:
        pass

    # -- Animation (uses unified dynamic_plot_fluid with phase overlay) --
    if history.n_snapshots > 1:
        try:
            anim = dynamic_plot_fluid(
                history, HC, bV=bV,
                save_path=os.path.join(_FIG, f'oscillating_droplet_2D{suffix}.mp4'),
                fps=20, dpi=100,
                xlim=(-2.5 * R0, 2.5 * R0),
                ylim=(-2.5 * R0, 2.5 * R0),
                phase_field='phase',
                interface_field='is_interface',
                reference_R=R0,
            )
            print(f"Animation saved to fig/oscillating_droplet_2D{suffix}.mp4")
        except Exception as e:
            print(f"Animation failed: {e}")

    print(f"\nTo view in polyscope:")
    print(f"  python -m ddgclib.scripts.view_polyscope "
          f"--snapshots {os.path.relpath(snapshots_dir)}")
    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--box-shift', choices=('move_all', 'evict'), default='move_all',
        dest='box_shift',
        help="Outer box shift of droplet_in_box_2d (laneB): 'move_all' "
             "keeps every outer vertex (default); 'evict' is the lossy "
             "pre-laneB mesh, written to suffixed artifacts")
    parser.add_argument(
        '--horizon', type=int, default=1,
        help="Run to horizon * t_end with the standard frame cadence "
             "(laneT: 2 = endurance horizon of the tail gate), written to "
             "suffixed artifacts")
    args = parser.parse_args()
    main(box_shift=args.box_shift, horizon=args.horizon)
