"""One unresolved sphere settling in a closed 3D box of quiescent viscous fluid.

Fluid parcels and the particle advance in ONE explicit step from the state
at time n (no fluid-particle sub-iteration):

    m_i du_i/dt = F_stress_i - sum_p w_pi D_p                 (fluid parcel i)
    m_p dv_p/dt = m_p g + F_p + D_p                            (particle p)
    D_p = 3 pi mu d (u_f(x_p) - v_p),  u_f(x_p) = sum_i w_pi u_i
    F_p = -V_p (grad p' + rho_f g)                             (buoyancy)

F_stress_i is the integrated Cauchy stress of the dual cell, w_pi the
transfer weights of the coupler (sum 1).  The fluid carries the
reduced pressure p' = p - rho_f g . x (no body force on the fluid), so the
hydrostatic part of the pressure force on the particle, -rho_f V_p g, is
added by the coupler.  The drag is advanced with the closed-form
relaxation (tau_p is about 1e-6 of the step here, where the explicit drag
update diverges).  Every method choice is a preset, recorded in
``methods.json``: ``PRESETS['settling_sphere_3D']`` (two-way coupling,
exponential drag update, pressure-gradient force, inverse-distance
weights over the 6 nearest vertices) or ``settling_sphere_3D_kernel``
(the same with the Wendland C2 kernel of radius --kernel-radius and the
regularized-Stokeslet self correction, D_p = c' (u_f - v_p),
c' = c / (1 - c M)).

Reported: the terminal velocity against Stokes' law
    v_St = (rho_p - rho_f) g d^2 / (18 mu)
and against the wall-corrected value v_St (1 - K_WALL d / L) of a point
force at the center of the closed cube, split exactly into its parts
(v_p = u_f(x_p) + F_o / c' at steady state, F_o = m_p g + F_p), and the
momentum budget of fluid + particle:
    d/dt (sum_i m_i u_i + m_p v_p) = W_net - F_wall + sum_i F_stress_i,
W_net = m_p g + F_p (the net weight), F_wall the force the fluid puts on
the frozen walls, and sum_i F_stress_i = 0 up to round-off.

Run from the repository root (``ddg`` environment):

    python cases_dynamic/settling_sphere/settling_sphere_3D.py            # ~1 min
    python cases_dynamic/settling_sphere/settling_sphere_3D.py --arm one_way
    python cases_dynamic/settling_sphere/settling_sphere_3D.py \\
        --preset settling_sphere_3D_kernel --refinement 3 --t-end 0.15
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, 'fig')
_RESULTS = os.path.join(_HERE, 'results')

# Physics: a glass bead in glycerol at 20 C (SI units)
RHO_F = 1260.0      # fluid density [kg/m^3]
MU = 1.41           # dynamic viscosity [Pa s]
RHO_P = 2500.0      # particle density [kg/m^3]
G = 9.81            # gravity [m/s^2]
L = 0.01            # box side [m]

# Wall correction of a point force at the center of a closed no-slip cube
# of side L: v / v_St = 1 - K_WALL d / L to first order in d / L.  Inferred
# from the recorded closed-box Stokes solutions of a uniformly forced
# sphere of radius R (manuscripts/single_phase/04_fluid_particle_system/
# data/ref_box_stokes.json, staggered grid 64^3 and 128^3): the mean
# velocity is V0 (1 - k R / L - k2 (R / L)^3) with V0 = F / (5 pi mu R);
# the grid-extrapolated values at R / L = 0.05 and 0.1 give k = 3.27
# (+-0.015), so u_wall = -k F / (5 pi mu L) and K_WALL = 0.6 k.
K_WALL = 1.962
PRESET_NAMES = ('settling_sphere_3D', 'settling_sphere_3D_kernel')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--preset', choices=PRESET_NAMES,
                   default='settling_sphere_3D',
                   help='method preset (inverse-distance or kernel transfer)')
    p.add_argument('--kernel-radius', type=float, default=2.5e-3,
                   help='support radius of the transfer kernel [m] '
                        '(settling_sphere_3D_kernel only)')
    p.add_argument('--self-correction', choices=('preset', 'none'),
                   default='preset',
                   help="'none' switches the self correction of the kernel "
                        "preset off")
    p.add_argument('--arm', choices=('two_way', 'one_way'), default='two_way',
                   help='particle_coupling of the preset (one_way: the fluid '
                        'does not feel the particle)')
    p.add_argument('--refinement', type=int, default=2,
                   help='box refinement (2: 189 vertices, h about L/4)')
    p.add_argument('--diameter', type=float, default=50e-6,
                   help='particle diameter d [m]')
    p.add_argument('--offset', type=float, nargs=3, default=None,
                   metavar=('OX', 'OY', 'OZ'),
                   help='particle start as an offset from the box center in '
                        'units of the lattice spacing L / 2^refinement (the '
                        'same place in the stencil on every mesh); default '
                        'the fixed point (0.53, 0.47, 0.55) L')
    p.add_argument('--t-end', type=float, default=1.0,
                   help='end time in viscous times rho_f L^2 / mu')
    p.add_argument('--record-every', type=int, default=10,
                   help='steps between snapshots and wall-force samples')
    p.add_argument('--no-anim', action='store_true', help='skip the mp4')
    return p.parse_args(argv)


def setup(refinement: int, d: float, methods,
          offset: list[float] | None = None,
          kernel_radius: float | None = None):
    """Mesh, fluid at rest, one particle, coupler and fluid force."""
    from hyperct.ddg import compute_vd

    from ddgclib.dem import Particle, ParticleSystem
    from ddgclib.eos import TaitMurnaghan
    from ddgclib.geometry.domains import box
    from ddgclib.initial_conditions import (
        CompositeIC, DualVolumeMass, UniformPressure, ZeroVelocity,
    )
    from ddgclib.operators.stress import cache_dual_volumes

    res = box(Lx=L, Ly=L, Lz=L, refinement=refinement, flow_axis=2)
    HC, bV = res.HC, res.bV
    for v in HC.V:
        v.boundary = v in bV
    compute_vd(HC, method='barycentric')
    cache_dual_volumes(HC, 3)
    edges = [float(np.linalg.norm(v.x_a[:3] - nb.x_a[:3]))
             for v in HC.V for nb in v.nn]
    h_mean, h_min = float(np.mean(edges)), float(min(edges))
    # numerical sound speed: acoustic and viscous step limits of one size
    c0 = 4.0 * MU / (RHO_F * h_mean)
    eos = TaitMurnaghan(rho0=RHO_F, P0=0.0, K=RHO_F * c0**2, n=1.0)

    # the run's own dual refresh first, so that the masses give rho_f
    # exactly on the dual volumes the force reads (p' = 0 at t = 0)
    ZeroVelocity(dim=3).apply(HC, bV)
    UniformPressure(P0=0.0).apply(HC, bV)
    methods.integrate(HC, bV, lambda v: np.zeros(3), dt=0.0, n_steps=1)
    CompositeIC(DualVolumeMass(rho=RHO_F)).apply(HC, bV)

    ps = ParticleSystem(dim=3, gravity=np.array([0.0, 0.0, -G]))
    # off the box center and off every vertex (the self-induced velocity
    # of a point force depends on where it sits in the stencil)
    x_p = L * np.array([0.53, 0.47, 0.55])
    if offset is not None:
        x_p = L * (0.5 + np.asarray(offset, dtype=float) / 2**refinement)
    part = ps.add(Particle.sphere(x=x_p, radius=d / 2, rho_s=RHO_P, dim=3))

    coupler = methods.particle_coupler(HC, ps, mu=MU, rho_f=RHO_F,
                                       kernel_radius=kernel_radius)
    dudt_fn = methods.dudt_fn(HC, mu=MU, pressure_model=eos, coupler=coupler)
    dt = min(0.25 * h_min / c0, 0.1 * RHO_F * h_min**2 / MU)
    params = dict(refinement=refinement, n_vertices=sum(1 for _ in HC.V),
                  n_walls=len(bV), h_mean=h_mean, h_min=h_min, c0=c0, dt=dt,
                  L=L, rho_f=RHO_F, mu=MU, rho_p=RHO_P, g=G, d=d,
                  x_p0=x_p.tolist(), kernel_radius=kernel_radius)
    return HC, bV, eos, ps, part, coupler, dudt_fn, params


def momentum(HC, ps) -> np.ndarray:
    return sum(v.m * v.u[:3] for v in HC.V) + ps.total_momentum()


def main(argv: list[str] | None = None) -> dict:
    a = parse_args(argv)
    from ddgclib.data import StateHistory
    from ddgclib.dem import ContactDetector, HertzContact, dem_step
    from ddgclib.dem._coupling import kernel_self_mobility
    from ddgclib.methods import PRESETS, record_methods

    methods = PRESETS[a.preset]
    kernel = methods.particle_transfer == 'kernel'
    if a.arm == 'one_way':
        methods = methods.replace(particle_coupling='one_way',
                                  label=methods.label + ' --arm one_way')
    if a.self_correction == 'none' and kernel:
        methods = methods.replace(particle_self_correction=None,
                                  label=methods.label
                                  + ' --self-correction none')
    two_way = methods.particle_coupling == 'two_way'
    tag = a.preset + ('' if two_way else '_one_way')
    if kernel:
        tag += f'_k{a.kernel_radius * 1e3:g}mm'
        if methods.particle_self_correction is None:
            tag += '_nocorr'
    if a.refinement != 2:
        tag += f'_r{a.refinement}'
    if a.offset is not None:
        tag += '_o' + '_'.join(f'{o:g}' for o in a.offset)
    out = os.path.join(_RESULTS, tag)
    os.makedirs(out, exist_ok=True)
    os.makedirs(_FIG, exist_ok=True)

    HC, bV, eos, ps, part, coupler, dudt_fn, prm = setup(
        a.refinement, a.diameter, methods, a.offset,
        a.kernel_radius if kernel else None)
    d, dt = prm['d'], prm['dt']
    t_visc = RHO_F * L**2 / MU
    n_steps = int(np.ceil(a.t_end * t_visc / dt))
    c_drag = 3.0 * np.pi * MU * d
    tau_p = part.m / c_drag
    V_p = np.pi * d**3 / 6.0
    v_st = (RHO_P - RHO_F) * G * d**2 / (18.0 * MU)
    W_net = np.array([0.0, 0.0, -(part.m - RHO_F * V_p) * G])
    print(methods.describe())
    print(f"mesh {prm['n_vertices']} vertices ({prm['n_walls']} frozen wall), "
          f"h_mean/L {prm['h_mean'] / L:.3f}, d/h_mean "
          f"{d / prm['h_mean']:.2e}; dt {dt:.3e} s = {dt / tau_p:.2e} tau_p, "
          f"{n_steps} steps to {a.t_end} viscous times ({t_visc:.3e} s); "
          f"v_St {v_st:.6e} m/s")

    detector, contact = ContactDetector(ps), HertzContact()
    history = StateHistory(fields=['u', 'p'], record_every=a.record_every,
                           save_dir=os.path.join(out, 'snapshots'))
    rows, budget = [], []
    P0 = momentum(HC, ps)
    impulse_W = np.zeros(3)
    t, t0 = 0.0, time.time()
    for n in range(n_steps):
        coupler.fluid_to_particle(dt)
        coupler.particle_to_fluid(dt)
        sample = n % a.record_every == 0 or n == n_steps - 1
        if sample:
            # force on the frozen walls at state n, on the duals this step
            # uses (the dt = 0 step is the run's own dual refresh)
            methods.integrate(HC, bV, lambda v: np.zeros(3), dt=0.0,
                              n_steps=1, pressure_model=eos)
            # sum of the stress forces over every vertex (zero by pair
            # antisymmetry); two-way dudt_fn also carries the reaction
            F_all = sum(v.m * dudt_fn(v) for v in HC.V)
            if two_way:
                F_all = F_all - sum(v.dem_feedback_force for v in HC.V)
            F_wall = sum(v.m * dudt_fn(v) for v in bV)
            P_n = momentum(HC, ps)
        W_ext = (part.m * ps.gravity
                 + coupler.pressure_forces.get(part.id, np.zeros(3)))
        methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=1,
                          pressure_model=eos)
        dem_step(ps, detector, contact, dt=dt, dim=3,
                 method='symplectic_euler',
                 external_forces_fn=coupler.get_external_forces_fn())
        t += dt
        impulse_W += dt * W_ext
        P = momentum(HC, ps)
        if sample:
            # momentum budget of this step: dP/dt = W_ext - F_wall + F_all
            closure = (P - P_n) / dt - (W_ext - F_wall)
            exch = (sum(v.dem_feedback_force for v in HC.V)
                    + coupler.drag_forces[part.id])
            budget.append(dict(
                t=t, F_wall_z_over_W=F_wall[2] / W_net[2],
                closure_over_W=float(np.abs(closure).max()) / abs(W_net[2]),
                stress_sum_over_W=float(np.abs(F_all).max()) / abs(W_net[2]),
                exchange_over_W=float(np.abs(exch).max()) / abs(W_net[2])))
        rows.append(dict(
            t=t, z_p=part.x_a[2], w_p=part.u[2],
            P_fluid_z=float(sum(v.m * v.u[2] for v in HC.V)),
            P_particle_z=float(part.m * part.u[2]),
            impulse_W_z=float(impulse_W[2])))
        history.callback(n, t, HC, bV)
    wall = time.time() - t0

    # terminal state: mean over the last fifth, and its exact decomposition
    w = np.array([r['w_p'] for r in rows])
    w_t = float(np.mean(w[-max(1, len(w) // 5):]))
    u_f = coupler.interpolated_fluid_velocity(part)
    coupler.fluid_to_particle(dt)
    F_p = coupler.pressure_forces.get(part.id, np.zeros(3))
    p_self = (F_p[2] - RHO_F * V_p * G) / c_drag   # -V_p dp'/dz / c
    # steady state of the exponential update on the end state, without
    # and with the self correction (c' = c / (1 - c M)); the fluid state
    # is the same for both, it is driven by D = -F_o through the same w_pi
    F_o = part.m * ps.gravity + F_p
    cM = (c_drag * kernel_self_mobility(a.kernel_radius) / MU if kernel
          else 0.0)
    v_unc = u_f + F_o / c_drag
    v_cor = u_f + F_o * (1.0 - cM) / c_drag
    v_ref = v_st * (1.0 - K_WALL * d / L)
    last = budget[-1]
    summary = dict(
        preset=a.preset, arm=a.arm,
        transfer=methods.particle_transfer,
        self_correction=methods.particle_self_correction,
        wall_time_s=wall,
        n_steps=n_steps, t_end_s=t, t_visc_s=t_visc, tau_p_s=tau_p,
        dt_over_tau_p=dt / tau_p, v_stokes=v_st, v_terminal=-w_t,
        v_terminal_over_stokes=-w_t / v_st,
        wall_corrected_over_stokes=v_ref / v_st,
        v_terminal_over_wall_corrected=-w_t / v_ref,
        self_velocity_over_stokes=float(-u_f[2] / v_st),
        kernel_self_velocity_over_stokes=cM,
        v_steady_uncorrected_over_stokes=float(-v_unc[2] / v_st),
        v_steady_corrected_over_stokes=float(-v_cor[2] / v_st),
        pressure_self_force_over_stokes=float(-p_self / v_st),
        wall_load_over_net_weight_end=last['F_wall_z_over_W'],
        budget_closure_max_over_W=max(b['closure_over_W'] for b in budget),
        stress_sum_max_over_W=max(b['stress_sum_over_W'] for b in budget),
        exchange_residual_max_over_W=max(b['exchange_over_W'] for b in budget),
        **{f'param_{k}': v for k, v in prm.items()})
    print(json.dumps(summary, indent=2))
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    for name, data in (('timeseries.csv', rows), ('budget.csv', budget)):
        with open(os.path.join(out, name), 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    record_methods(os.path.join(out, 'methods.json'), methods, HC,
                   extra=dict(prm, n_steps=n_steps, arm=a.arm,
                              preset=a.preset, t_end_viscous=a.t_end,
                              record_every=a.record_every))
    _plot(rows, budget, v_st, t_visc, tag)
    if not a.no_anim:
        _animate(history, HC, bV, tag)
    return summary


def _plot(rows: list[dict], budget: list[dict], v_st: float, t_visc: float,
          tag: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = np.array([r['t'] for r in rows]) / t_visc
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.axhline(1.0, color='k', ls=':', lw=1.0, label="Stokes' law")
    ax.plot(t, -np.array([r['w_p'] for r in rows]) / v_st, color='tab:orange',
            lw=1.5, label='particle')
    ax.set_xlabel(r'$t\,\mu/(\rho_f L^2)$')
    ax.set_ylabel(r'$v_p / v_\mathrm{St}$')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, f'{tag}_velocity.png'), dpi=150)
    plt.close(fig)

    tb = np.array([b['t'] for b in budget]) / t_visc
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.0, 5.0), sharex=True)
    a1.axhline(1.0, color='k', ls=':', lw=1.0)
    a1.plot(tb, [b['F_wall_z_over_W'] for b in budget], color='tab:orange',
            lw=1.5, marker='o', ms=3)
    a1.set_ylabel(r'$F_\mathrm{wall} / W_\mathrm{net}$')
    for key, col, ls, lab in (
            ('closure_over_W', 'tab:orange', '-', 'budget closure'),
            ('stress_sum_over_W', 'tab:blue', '--', r'$|\sum_i F_i|$'),
            ('exchange_over_W', 'tab:green', ':', 'drag exchange')):
        # exact zeros (the fluid at rest at t = 0) are drawn at 1e-18
        a2.semilogy(tb, np.maximum([b[key] for b in budget], 1e-18),
                    color=col, ls=ls, marker='o', ms=3, label=lab)
    a2.set_ylim(1e-18, 1e-12)
    a2.set_ylabel(r'residual $/\, W_\mathrm{net}$')
    a2.set_xlabel(r'$t\,\mu/(\rho_f L^2)$')
    a2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, f'{tag}_momentum.png'), dpi=150)
    plt.close(fig)
    print(f"  -> fig/{tag}_velocity.png, fig/{tag}_momentum.png")


def _animate(history, HC, bV, tag: str) -> None:
    from ddgclib.visualization import dynamic_plot_fluid
    path = os.path.join(_FIG, f'{tag}.mp4')
    try:
        dynamic_plot_fluid(history, HC, bV=bV, save_path=path)
        print(f"  -> fig/{tag}.mp4")
    except Exception as e:  # noqa: BLE001 - the animation is optional
        print(f"  animation skipped ({type(e).__name__}: {e})")


if __name__ == '__main__':
    main()
