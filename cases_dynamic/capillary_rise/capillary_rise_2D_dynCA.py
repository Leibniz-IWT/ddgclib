#!/usr/bin/env python3
"""2D Dynamic Capillary Rise — data-driven contact-line forcing (dynCA).

Modern version of the dynamic capillary rise case using the machinery
validated in the 2026-07 oscillating-droplet campaign (exact barycentric
dual volumes, EOS clip coherence, mass-conserving adaptive remesh, no
global retriangulation).

The three-phase contact force is NOT modelled: the meniscus driving
pressure is back-computed from the *measured* dynamic contact angle
CA(t) of Heshmati & Piri (2014) / Lunowa et al. (2022), and the
simulation predicts the meniscus rise h(t), which is compared against
the measured rise.

Geometry: matched 2D slit (half-width a = R/2, mu_2d = 2/3 mu) whose
reduced-order dynamics are identical to the experimental 3D tube.
Reservoir: Eulerian mass-source band below the datum (y < 0) with
adaptive edge splitting — a constant-pressure reservoir without ghost
mesh injection.

Usage
-----
    python cases_dynamic/capillary_rise/capillary_rise_2D_dynCA.py \
        [--fluid water] [--R-mm 0.5] [--t0 0.01] [--t-end T] [--nx 6] [--smoke]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.capillary_rise.src._params import FLUIDS, g as G
from cases_dynamic.capillary_rise.src._dynamic_ca import (
    ExperimentalDrive, matched_slit_params, rise_ode_solve,
)
from cases_dynamic.capillary_rise.src._setup_dynca import (
    build_strip_2d, tag_groups_2d, make_eos, band_mass_reset,
    boundary_mass_reset, apply_ics, make_dudt_dynca,
    extract_surface_chain, surface_tension_forces,
)

from hyperct.remesh import adaptive_remesh
from hyperct.ddg import rebuild_simplex_cache_2d
from ddgclib.multiphase import mass_conserving_merge
from ddgclib.data import StateHistory, save_state
from ddgclib.operators.stress import cache_dual_volumes
from ddgclib.dynamic_integrators._integrators_dynamic import (
    _recompute_duals, _move,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, 'fig')
_RESULTS = os.path.join(_HERE, 'results')
os.makedirs(_FIG, exist_ok=True)
os.makedirs(_RESULTS, exist_ok=True)


def _savefig(fig, bn):
    fig.savefig(os.path.join(_FIG, f'{bn}.png'), dpi=150)
    fig.savefig(os.path.join(_FIG, f'{bn}.pdf'))
    print(f"  -> fig/{bn}.png")


def main(fluid='water', R_mm=0.5, t0=0.01, t_end=None, nx=6, cfl=0.4,
         c0_factor=10.0, H_res_frac=4.0, remesh_every=5, record_dt=None,
         gif=False, tag='', debug=False, drive_mode='surface',
         ca_model=None, surface_bc='shave', contact_mode='slave',
         tension='proj', init_arc=False, delta_diff=0.0,
         quiescent=False, print_every=500, unfixed_corners=False,
         pressure_flux='centred', contact_force='energy') -> dict:
    """``ca_model``: optional dynamic contact-angle model
    (``cases_dynamic/capillary_rise_energy_grad``).  When given (surface
    drive only), the contact pull ``gamma cos theta`` and the kinematic
    slaving angle use ``theta_d(U_cl)`` from the model instead of the
    measured CA(t); ``U_cl`` is the contact vertices' velocity of the
    previous step.

    Free-surface options (2026-09, energy-gradient case):

    ``surface_bc``  'shave' (default: clip compression spikes at 1.1 rho0)
                    | 'yl' (prescribe the surface half-cell density from the
                    discrete Young-Laplace pressure every step)
    ``contact_mode`` 'slave' (default: kinematic slaving to the angle) |
                    'mobility' (contact line moves with
                    ``ca_model.contact_line_speed(theta_geom)``, the
                    geometric angle read from the discrete energy gradient)
    ``contact_force`` (mobility mode) 'energy' (default: wall-parallel
                    gradient of the surface energy at the contact vertex) |
                    'constrained' (adds the pressure jump on the contact
                    vertex's share of the surface, ``p dV/dy_c``: the natural
                    boundary condition of the volume-constrained discrete
                    energy; removes the first-order chord error, see
                    capillary_rise_energy_grad/run_mesh_independence.py)
    ``tension``     'proj' (default: normal component of the polyline
                    tension) | 'full' (exact length gradient)
    ``init_arc``    bend the initial flat surface into the circular arc of
                    the measured contact angle at ``t0``
    ``delta_diff``  > 0: gradient-corrected density diffusion (delta-SPH
                    type) on the free column cells, coefficient delta
    ``quiescent``   diagnostic: zero initial velocity and zero capillary
                    drive (column at rest; any pressure noise is scheme noise)
    """
    dim, gravity_axis = 2, 1
    drive = ExperimentalDrive(fluid, R_mm)
    rho, mu, gamma = drive.rho, drive.mu, drive.gamma
    a, mu2 = matched_slit_params(drive.R, mu)      # matched slit
    width = 2.0 * a
    if t_end is None:
        t_end = drive.t_max

    h0 = float(drive.h_exp(t0))
    hdot0 = 0.0 if quiescent else float(drive.hdot_exp(t0))
    h_jurin = 2.0 * gamma * np.cos(np.deg2rad(drive.theta_s_deg)) / (rho * G * drive.R)

    # Sound speed: 10x the fastest expected signal (rise velocity or
    # gravity wave on the final column)
    tq = np.linspace(drive.t_min, drive.t_max, 500)
    u_ref = max(float(np.max(np.abs(drive.hdot_exp(tq)))), np.sqrt(G * h_jurin))
    c0 = c0_factor * u_ref
    eos = make_eos(rho, c0)

    label = f"{fluid}_R{R_mm:g}mm{tag}"
    print("=" * 64)
    print(f"2D dynCA capillary rise — {fluid}, R={R_mm} mm (matched slit)")
    print("=" * 64)
    print(f"  a = {a*1e3:.3f} mm, mu_2d = {mu2:.3e} Pa s, rho = {rho}")
    print(f"  window: t_exp in [{t0}, {t_end}] s, h0 = {h0*100:.3f} cm, "
          f"hdot0 = {hdot0*100:.2f} cm/s")
    print(f"  h_jurin(tube) = {h_jurin*100:.3f} cm, c0 = {c0:.2f} m/s")

    # ── Mesh ────────────────────────────────────────────────────────────
    H_res = H_res_frac * width          # reservoir band depth below datum
    HC, meta = build_strip_2d(width, -H_res, h0, nx)
    dx0 = meta['dx']
    # geometric tolerance: fluid within 5% of a cell of the wall line is
    # absorbed into the wall film (prevents un-tagged stragglers pushing
    # through the wall)
    wall_tol = 0.05 * dx0
    n_verts0 = sum(1 for _ in HC.V)
    print(f"  mesh: {n_verts0} verts, dx = {dx0*1e6:.1f} um, band depth "
          f"{H_res*1e3:.2f} mm")

    theta0_deg = float(drive.theta_exp_deg(t0))
    if init_arc:
        # bend the flat top into the circular arc of the measured contact
        # angle at t0 (blended linearly down to the floor: no inversion)
        from cases_dynamic.capillary_rise_energy_grad.src._meshes import arc_sag
        th0 = np.deg2rad(theta0_deg)
        for v in list(HC.V):
            x, y = float(v.x_a[0]), float(v.x_a[1])
            sag = float(arc_sag(np.array([x - a]), a, th0)[0])
            frac = max(0.0, (y + H_res) / (h0 + H_res))
            HC.V.move(v, (x, y - frac * sag))
        print(f"  initial surface: circular arc at theta = {theta0_deg:.2f} deg")
    print(f"  surface_bc = {surface_bc}, contact_mode = {contact_mode}, tension = {tension}")
    if surface_bc == 'yl':
        from cases_dynamic.capillary_rise_energy_grad.src._free_surface_bc import (
            young_laplace_mass_reset)
    if contact_mode == 'mobility':
        if ca_model is None:
            raise ValueError("contact_mode='mobility' needs a ca_model")
        from cases_dynamic.capillary_rise_energy_grad.src._contact_line_force import (
            SlitWalls2D, contact_line_force)
        slit_wall = SlitWalls2D(a)
        cos_e = float(np.cos(np.deg2rad(drive.theta_s_deg)))
    n_cl_cap_events = 0
    n_cl_guard_events = 0

    groups = tag_groups_2d(HC, width, -H_res, wall_tol)
    _recompute_duals(HC)
    cache_dual_volumes(HC, dim=dim)

    # ── ICs + forcing ───────────────────────────────────────────────────
    apply_ics(HC, dim, rho, eos, G, a, hdot0, -H_res, wall_tol)
    band_mass_reset(HC, eos, rho, G, gravity_axis)

    state = {'t': t0, 'h': h0, 'p_cap': 0.0, 'F_surf': {}}
    p_cap_fn = (lambda t: 0.0) if quiescent else drive.p_cap_slit
    dudt_fn, update_state = make_dudt_dynca(
        dim, mu2, HC, eos, rho, G, p_cap_fn, state,
        drive_mode=drive_mode, pressure_flux=pressure_flux)
    print(f"  pressure flux: {pressure_flux}")
    if quiescent:
        print("  QUIESCENT diagnostic: hdot0 = 0, P_cap = 0 (column at rest)")
    if delta_diff > 0.0:
        from cases_dynamic.capillary_rise_energy_grad.src._stabilisation import (
            density_diffusion_step)
        print(f"  density diffusion: delta = {delta_diff}")
    update_state(t0, h0)
    print(f"  drive mode: {drive_mode}"
          + (" (resolved meniscus line tension + data contact force)"
             if drive_mode == 'surface' else " (Washburn-equivalent)"))
    print(f"  P_cap(t0) = {state['p_cap']:.1f} Pa "
          f"(static-theta: {gamma*np.cos(np.deg2rad(drive.theta_s_deg))/a:.1f} Pa)")

    # ── History / diagnostics ──────────────────────────────────────────
    snap_dir = os.path.join(_RESULTS, 'snapshots', f'dynca_2d_{label}')
    history = StateHistory(fields=['u', 'p'], record_every=1, save_dir=snap_dir)
    if record_dt is None:
        record_dt = (t_end - t0) / 150.0

    t_arr = [t0]
    h_arr = [h0]
    KE_arr = [0.5 * sum(v.m * float(v.u @ v.u) for v in HC.V)]
    mass_tot0 = sum(v.m for v in HC.V)
    mass_arr = [mass_tot0]
    injected = 0.0
    inj_arr = [0.0]
    pcap_arr = [state['p_cap']]
    # free-surface pressure diagnostics (EOS pressure of surface half-cells
    # vs column interior), recorded with the height history
    p_surf_max_arr, p_surf_min_arr, p_col_mean_arr = [0.0], [0.0], [0.0]
    p_col_std_arr = [0.0]

    def _pressure_diag(surf_set, frozen_set):
        ps = [eos.pressure(v.m / v.dual_vol) for v in surf_set
              if v not in frozen_set and getattr(v, 'dual_vol', 0.0) > 0.0]
        pc = [eos.pressure(v.m / v.dual_vol) for v in HC.V
              if v.x_a[1] > 0.0 and v not in surf_set and v not in frozen_set
              and getattr(v, 'dual_vol', 0.0) > 0.0]
        return (float(max(ps)) if ps else 0.0, float(min(ps)) if ps else 0.0,
                float(np.mean(pc)) if pc else 0.0, float(np.std(pc)) if pc else 0.0)
    history.append(t0, HC)

    # ── Mesh maintenance: merge collapsing pairs + local remesh ────────
    # Lagrangian Poiseuille shear slides the fast center columns past the
    # frozen wall columns, so connectivity must be repaired continuously
    # (flips) and near-coincident pairs merged before the CFL dt
    # collapses.  All ops are the mass-conserving lane4 remesh primitives.
    n_cap_events = 0

    def _cleanup_orphans():
        """Merge under-connected vertices (nn <= 2) into their nearest
        neighbour — mass and momentum conserving.  A free surface with
        no resolved surface tension has no cohesion beyond EOS tension,
        and boundary-adjacent remesh ops can leave torn-off vertices
        whose duals are degenerate."""
        n = 0
        # Domain-boundary vertices (walls / floor, incl. the strip's top
        # corners) legitimately have only two neighbours in the structured
        # strip; merging them tears the free-surface chain at the walls
        # (a permanent 45-deg kink in the polyline tension + a contact
        # vertex slaved from one row below) -- diagnosed 2026-09-25 as the
        # source of the free-surface "compression" pathology.
        def _on_domain_boundary(v):
            if unfixed_corners:          # diagnostic: reproduce the old bug
                return False
            return (v.x_a[0] < wall_tol or v.x_a[0] > width - wall_tol
                    or v.x_a[1] < -H_res + wall_tol)

        for v in [v for v in HC.V if len(list(v.nn)) <= 2
                  and not _on_domain_boundary(v)]:
            nbs = list(v.nn)
            if not nbs:
                HC.V.remove(v)
                n += 1
                continue
            w = min(nbs, key=lambda q: float(
                np.linalg.norm(q.x_a[:dim] - v.x_a[:dim])))
            m_v = getattr(v, 'm', 0.0)
            m_w = getattr(w, 'm', 0.0)
            if m_v > 0.0 and m_w + m_v > 0.0:
                w.u = (m_w * w.u + m_v * v.u) / (m_w + m_v)
                w.m = m_w + m_v
            for q in nbs:
                if q is not w:
                    q.connect(w)
            HC.V.remove(v)
            n += 1
        return n

    def maintain_mesh():
        n_merged = mass_conserving_merge(HC, cdist=0.3 * dx0)
        stats = adaptive_remesh(
            HC, dim=2, L_min=0.45 * dx0, L_max=1.6 * dx0,
            quality_target_deg=15.0, max_iterations=1,
            smooth_iterations=0)
        # collapse/flip can themselves leave a near-zero edge — sweep again
        n_merged += mass_conserving_merge(HC, cdist=0.3 * dx0)
        n_orph = _cleanup_orphans()
        if n_merged or n_orph or stats['n_splits'] or stats['n_collapses'] \
                or stats['n_flips']:
            # Local ops bypass connect_and_cache_simplices — rebuild the
            # simplex cache so exact dual volumes stay fresh
            # (lane4-remesh-upstream, 2026-07-02).
            rebuild_simplex_cache_2d(HC)
        stats['n_orphans'] = n_orph
        return n_merged + n_orph, stats

    def min_edge():
        return min((float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]))
                    for v in HC.V for nb in v.nn
                    if float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim])) > 0),
                   default=dx0)

    # ── Manual CFL loop ────────────────────────────────────────────────
    t_sim, step = 0.0, 0
    T_win = t_end - t0
    next_rec = record_dt
    wall_t0 = time.time()
    aborted = None

    while t_sim < T_win:
        groups = tag_groups_2d(HC, width, -H_res, wall_tol)
        _recompute_duals(HC)
        cache_dual_volumes(HC, dim=dim)

        # mesh maintenance on cadence or when an edge is collapsing
        dx_min = min_edge()
        if step % remesh_every == 0 or dx_min < 0.25 * dx0:
            # Density-continuity repair: local remesh ops conserve mass
            # within each op, but ring-neighbour dual shares still shift
            # (e.g. collapse neighbours), stepping densities and firing
            # spurious EOS forces.  Snapshot fresh densities, remesh,
            # then restore each surviving vertex's density at its new
            # dual volume; the difference is booked to the exchange
            # ledger so closure stays exactly auditable.
            dens0 = {id(v): v.m / v.dual_vol for v in HC.V
                     if getattr(v, 'dual_vol', 0.0) > 0.0}
            n_merged, stats = maintain_mesh()
            if n_merged or stats['n_splits'] or stats['n_collapses'] \
                    or stats['n_flips']:
                _recompute_duals(HC)
                cache_dual_volumes(HC, dim=dim)
                for v in HC.V:
                    tgt = dens0.get(id(v))
                    vol = getattr(v, 'dual_vol', 0.0)
                    if tgt is not None and vol > 0.0:
                        m_new = tgt * vol
                        injected += m_new - v.m
                        v.m = m_new
                groups = tag_groups_2d(HC, width, -H_res, wall_tol)
            dx_min = min_edge()
            if dx_min < 0.05 * dx0:
                aborted = f"degenerate edge {dx_min:.3e} m survived merge"
                print(f"  ABORT: {aborted}")
                break

        # resolved free-surface chain (surface verts + contact endpoints)
        chain = extract_surface_chain(HC, width, -H_res, wall_tol)
        if chain is not None:
            contact = {chain[0], chain[-1]}
            surf = set(chain)
            frozen = (groups['frozen'] - surf) | (groups['bottom'] - contact)
        else:
            if step % 500 == 0:
                print(f"  step {step}: WARNING surface chain broken, "
                      f"falling back to positional groups")
            contact = groups['contact']
            surf = groups['surface']
            frozen = groups['frozen']
        injected += band_mass_reset(HC, eos, rho, G, gravity_axis)
        injected += boundary_mass_reset(HC, frozen | contact, eos, rho, G,
                                        gravity_axis)
        for v in frozen:                      # strict no-slip on the film
            v.u[:dim] = 0.0
        # One-sided free-surface BC with a 10% tolerance band: a free
        # surface cannot support COMPRESSION (spurious +p spikes at
        # truncated half-cells stall the rise), but shaving at exactly
        # rho0 bleeds mass on every noise fluctuation (production run:
        # early rise rate dropped to ~25% of experiment), and clamping
        # to p=0 outright inverts the pressure field of a column under
        # capillary suction.  Shave only clear compression spikes.
        if surface_bc == 'yl' and chain is not None and len(chain) >= 3:
            # Dirichlet pressure BC through the EOS: surface half-cell
            # density from the discrete Young-Laplace pressure (see
            # capillary_rise_energy_grad/src/_free_surface_bc.py)
            dm, _p_yl = young_laplace_mass_reset(chain, eos, gamma, frozen)
            injected += dm
        else:
            for v in surf:
                vol = getattr(v, 'dual_vol', 0.0)
                if vol > 0.0 and v not in frozen and v.m > 1.10 * rho * vol:
                    m_new = 1.10 * rho * vol
                    injected += m_new - v.m
                    v.m = m_new

        if debug:
            for v in HC.V:
                if v in frozen:
                    continue          # reset to target every step
                vol = getattr(v, 'dual_vol', None)
                dens = v.m / vol if vol and vol > 0 else np.nan
                if (vol is None or vol <= 0 or v.m <= 0
                        or not np.isfinite(v.x_a[:dim]).all()
                        or not np.isfinite(v.u[:dim]).all()
                        or not (0.25 * rho < dens < 3.5 * rho)):
                    print(f"  DEBUG step {step}: invariant violation at "
                          f"x={v.x_a[:dim].tolist()} m={v.m:.3e} "
                          f"vol={vol} dens={dens:.1f} u={v.u[:dim].tolist()} "
                          f"nn={len(list(v.nn))} "
                          f"frozen={v in frozen} contact={v in contact}")
                    aborted = 'debug invariant violation'
                    break
            if aborted:
                break

        # Contact vertices are slaved kinematically (see below), not
        # force-integrated: a finite line force on a point vertex of
        # vanishing mass has mesh-dependent acceleration — the discrete
        # face of the missing mesh-independent contact force model.
        iv = [v for v in HC.V if v not in frozen and v not in contact]
        u_max = max((float(np.linalg.norm(v.u[:dim])) for v in iv), default=0.0)
        v_umax = max(iv, key=lambda v: float(np.linalg.norm(v.u[:dim]))) if iv else None

        def _loc(v):
            if v is None:
                return '-'
            near_wall = v.x_a[0] < 1.5 * dx0 or v.x_a[0] > width - 1.5 * dx0
            return (f"({v.x_a[0]*1e6:.0f}um,{v.x_a[1]*1e3:.2f}mm,"
                    f"{'S' if v in surf else 'I'}{'W' if near_wall else ''})")
        dt_cap = 0.5 * np.sqrt(rho * dx_min ** 3 / gamma)
        dt = min(cfl * dx_min / (c0 + u_max), dt_cap, T_win - t_sim)

        # meniscus height + time-dependent forcing
        # column height from mass above datum — smooth and immune to
        # surface-chain churn (h = M+ / (rho0 * width) per unit depth)
        m_above = sum(v.m for v in HC.V if v.x_a[1] > 0.0)
        h_now = m_above / (rho * width)
        F_surf = None
        u_cl_prev = 0.0
        if chain is not None:
            # surface mode: measured-CA contact pull drives the rise;
            # body mode: zero contact pull — tension only regularizes
            if ca_model is not None and drive_mode == 'surface':
                u_cl_prev = 0.5 * float(chain[0].u[1] + chain[-1].u[1])
                cos_drive = float(ca_model.cos_theta_d(u_cl_prev, t0 + t_sim))
            else:
                cos_drive = (float(drive.cos_theta_exp(t0 + t_sim))
                             if drive_mode == 'surface' else 0.0)
            F_surf = surface_tension_forces(chain, gamma, cos_drive,
                                            project=(tension == 'proj'))
        update_state(t0 + t_sim, h_now, F_surf)

        if delta_diff > 0.0:
            # density diffusion among the free column cells (walls, floor
            # and prescribed surface cells excluded); mass-conserving
            diff_set = set(iv)
            if surface_bc == 'yl' and chain is not None:
                diff_set -= set(chain)
            density_diffusion_step(HC, diff_set, delta_diff, c0, dt, dim=dim)

        acc = {v: dudt_fn(v) for v in iv}
        if debug and step < 6:
            from ddgclib.operators.stress import stress_force as _sf
            va = max(iv, key=lambda v: float(np.linalg.norm(acc[v][:dim])))
            Fs = _sf(va, dim=dim, mu=mu2, HC=HC, pressure_model=eos)
            fsurf = state['F_surf'].get(id(va))
            print(f"  DEBUG step {step}: max|acc| vertex x={va.x_a[:dim].tolist()} "
                  f"acc={acc[va][:dim].tolist()} m={va.m:.3e} vol={va.dual_vol:.3e} "
                  f"p={eos.pressure(va.m/va.dual_vol):.2f} F_stress={Fs.tolist()} "
                  f"F_surf={None if fsurf is None else fsurf.tolist()} "
                  f"in_chain={chain is not None and va in chain} nn={len(va.nn)}")
            for w in va.nn:
                print(f"      nb x={w.x_a[:dim].tolist()} p={eos.pressure(w.m/w.dual_vol) if w.dual_vol > 0 else float('nan'):.2f} "
                      f"m={w.m:.3e} vol={w.dual_vol:.3e} u={w.u[:dim].tolist()} "
                      f"frozen={w in frozen} contact={w in contact}")
        for v in iv:
            v.u[:dim] = v.u[:dim] + dt * acc[v][:dim]
            # failsafe: cap runaway vertices at 2*c0 (count occurrences)
            u_norm = float(np.linalg.norm(v.u[:dim]))
            if u_norm > 2.0 * c0:
                v.u[:dim] *= 2.0 * c0 / u_norm
                n_cap_events += 1
            new_x = v.x_a[:dim] + dt * v.u[:dim]
            if new_x[0] < 0.0 or new_x[0] > width:   # wall is impenetrable
                new_x[0] = min(max(new_x[0], 0.0), width)
                v.u[0] = 0.0
            _move(v, new_x, HC, frozen)

        # Kinematic contact-line slaving: place each contact vertex so
        # the first surface segment meets the wall at the MEASURED
        # dynamic contact angle theta_exp(t) (data-driven, no model).
        if chain is not None and len(chain) >= 3 and contact_mode == 'mobility':
            # Energy-gradient contact line: geometric angle of the end
            # segment from the discrete energy gradient, contact-line
            # speed from the model's mobility law (no angle prescribed)
            P_ch = np.array([[v.x_a[0] - a, v.x_a[1], 0.0] for v in chain])
            res_cl = contact_line_force(P_ch, list(range(len(chain))),
                                        [0, len(chain) - 1], slit_wall, gamma,
                                        cos_e, dim=2)
            if contact_force == 'constrained':
                from cases_dynamic.capillary_rise_energy_grad.src._free_surface_bc import (
                    discrete_young_laplace_pressure as _p_yl_fn)
                p_ch = _p_yl_fn(np.array([v.x_a[:2] for v in chain], float), gamma)
            for k, (vc, vn, xw) in enumerate(((chain[0], chain[1], 0.0),
                                              (chain[-1], chain[-2], width))):
                # angle-free: speed from the unbalanced Young force per unit
                # length (discrete three-energy gradient); identical to the
                # angle form by the Young identity, native for MKT models
                f_cl = float(res_cl.F_drive[k] / max(res_cl.ell[k], 1e-300))
                if contact_force == 'constrained':
                    # gradient of the volume-constrained energy: pressure
                    # jump (discrete Young-Laplace pressure of the adjacent
                    # surface cell, gas at gauge 0) on the contact vertex's
                    # share of the surface, dV/dy_c = half the wall-normal
                    # extent of the end segment
                    f_cl += float(p_ch[1 if k == 0 else -2]) * 0.5 * abs(vn.x_a[0] - xw) \
                        / max(res_cl.ell[k], 1e-300)
                U_cl = float(ca_model.contact_line_speed_from_force(f_cl, t0 + t_sim))
                dy = U_cl * dt
                if abs(dy) > 0.3 * dx0:
                    dy = float(np.clip(dy, -0.3 * dx0, 0.3 * dx0))
                    n_cl_cap_events += 1
                # attachment guard: the contact vertex may not run away from
                # its chain neighbour (a degenerate end segment reads a flat
                # angle and the mobility law then drives the line at the
                # friction-limited speed, detaching it from the meniscus)
                d_old = float(np.hypot(xw - vn.x_a[0], vc.x_a[1] - vn.x_a[1]))
                d_new = float(np.hypot(xw - vn.x_a[0], vc.x_a[1] + dy - vn.x_a[1]))
                if d_new > 1.5 * dx0 and d_new > d_old:
                    dy = 0.0
                    n_cl_guard_events += 1
                vc.u[0] = 0.0
                vc.u[1] = dy / dt
                _move(vc, np.array([xw, vc.x_a[1] + dy]), HC, frozen)
            state['theta_geom_deg'] = float(np.degrees(res_cl.theta_geom.mean()))
        elif chain is not None and len(chain) >= 3:
            # body mode slaves the contact flat (90 deg): the surface is
            # a regularized free surface, the drive is the body force
            if ca_model is not None and drive_mode == 'surface':
                th = float(ca_model.theta_d(u_cl_prev, t0 + t_sim))
            else:
                th = (np.deg2rad(float(drive.theta_exp_deg(t0 + t_sim)))
                      if drive_mode == 'surface' else 0.5 * np.pi)
            tan_th = max(np.tan(th), 1e-6)
            # contact-line speed limited to the physical scale (a few
            # times the measured rise rate) — the slaving velocity feeds
            # the neighbours' viscous flux, so ramming the target angle
            # at the displacement cap catapults the surface.
            v_cl = max(3.0 * abs(float(drive.hdot_exp(t0 + t_sim))), 0.02)
            for vc, vn, xw in ((chain[0], chain[1], 0.0),
                               (chain[-1], chain[-2], width)):
                dx_n = abs(vn.x_a[0] - xw)
                y_t = vn.x_a[1] + dx_n / tan_th
                dy = float(np.clip(y_t - vc.x_a[1], -v_cl * dt, v_cl * dt))
                vc.u[0] = 0.0
                vc.u[1] = dy / dt
                _move(vc, np.array([xw, vc.x_a[1] + dy]), HC, frozen)

        t_sim += dt
        step += 1

        if t_sim >= next_rec or t_sim >= T_win:
            next_rec += record_dt
            t_arr.append(t0 + t_sim)
            h_arr.append(h_now)
            KE_arr.append(0.5 * sum(v.m * float(v.u @ v.u) for v in HC.V))
            mass_arr.append(sum(v.m for v in HC.V))
            inj_arr.append(injected)
            pcap_arr.append(state['p_cap'])
            _pm, _pn, _pc, _ps = _pressure_diag(surf, frozen)
            p_surf_max_arr.append(_pm); p_surf_min_arr.append(_pn)
            p_col_mean_arr.append(_pc); p_col_std_arr.append(_ps)
            history.append(t0 + t_sim, HC)

        if step % print_every == 0:
            rate = step / max(time.time() - wall_t0, 1e-9)
            eta = (T_win - t_sim) / max(dt, 1e-12) / max(rate, 1e-9) / 60.0
            _dg = _pressure_diag(surf, frozen)
            print(f"  step {step}: t_exp={t0+t_sim:.4f}s h={h_arr[-1]*100:.3f}cm "
                  f"h_exp={float(drive.h_exp(t0+t_sim))*100:.3f}cm "
                  f"u_max={u_max:.3f}@{_loc(v_umax)} dx_min/dx0={dx_min/dx0:.2f} "
                  f"p_col={_dg[2]:.0f}+-{_dg[3]:.0f}Pa p_surf=[{_dg[1]:.0f},{_dg[0]:.0f}] "
                  f"n={sum(1 for _ in HC.V)} caps={n_cap_events} "
                  f"cl_caps={n_cl_cap_events} cl_guard={n_cl_guard_events} "
                  f"theta={state.get('theta_geom_deg', float('nan')):.1f} "
                  f"[{rate:.1f} st/s, ETA {eta:.0f} min]")

        if u_max > 5.0 * c0 or not np.isfinite(u_max):
            aborted = f"u_max={u_max:.3e} exceeded 5*c0"
            print(f"  ABORT: {aborted}")
            break

    wall_min = (time.time() - wall_t0) / 60.0
    t_arr, h_arr = np.array(t_arr), np.array(h_arr)
    KE_arr, mass_arr = np.array(KE_arr), np.array(mass_arr)
    inj_arr, pcap_arr = np.array(inj_arr), np.array(pcap_arr)

    # ── Comparison metrics ──────────────────────────────────────────────
    h_exp_i = drive.h_exp(t_arr)
    l2 = float(np.sqrt(np.mean((h_arr - h_exp_i) ** 2)) / max(np.ptp(h_exp_i), 1e-12))
    err_final = float((h_arr[-1] - h_exp_i[-1]) / max(h_exp_i[-1], 1e-12))
    mass_err = float(abs(mass_arr[-1] - mass_arr[0] - inj_arr[-1])
                     / max(mass_arr[0], 1e-30))
    print(f"\n  done: {step} steps in {wall_min:.1f} min "
          f"(t_exp reached {t_arr[-1]:.4f} s)")
    print(f"  h_final sim/exp = {h_arr[-1]*100:.3f} / {h_exp_i[-1]*100:.3f} cm "
          f"({100*err_final:+.1f} %)")
    print(f"  normalized L2(h_sim - h_exp) = {l2:.4f}")
    print(f"  mass closure |dM - injected|/M0 = {mass_err:.3e}")

    # ── ODE references ─────────────────────────────────────────────────
    t_ode, h_dyn, _ = rise_ode_solve(drive, t0, t_end, theta_mode='dynamic')
    _, h_sta, _ = rise_ode_solve(drive, t0, t_end, theta_mode='static')

    # ── Save results ────────────────────────────────────────────────────
    out = {
        'case': 'capillary_rise_2d_dynCA', 'fluid': fluid, 'R_mm': R_mm,
        'matched_a_m': a, 'mu_2d': mu2, 't0': t0, 't_end': t_end,
        'nx': nx, 'cfl': cfl, 'c0': c0, 'steps': step,
        'ca_model': (ca_model.params() if ca_model is not None else None),
        'wall_minutes': wall_min, 'aborted': aborted,
        'n_cap_events': n_cap_events,
        'l2_h_norm': l2, 'err_final_rel': err_final, 'mass_err': mass_err,
        'h_jurin_m': h_jurin,
        't': t_arr.tolist(), 'h_sim': h_arr.tolist(),
        'h_exp': np.asarray(h_exp_i).tolist(),
        'KE': KE_arr.tolist(), 'mass': mass_arr.tolist(),
        'injected': inj_arr.tolist(), 'p_cap': pcap_arr.tolist(),
        'c0_factor': c0_factor, 'K_eos': float(eos.K),
        'surface_bc': surface_bc, 'contact_mode': contact_mode, 'tension': tension,
        'contact_force': contact_force,
        'init_arc': init_arc, 'theta0_deg': theta0_deg,
        'n_cl_cap_events': n_cl_cap_events, 'n_cl_guard_events': n_cl_guard_events,
        'p_surf_max': p_surf_max_arr, 'p_surf_min': p_surf_min_arr,
        'p_col_mean': p_col_mean_arr, 'p_col_std': p_col_std_arr,
        'delta_diff': delta_diff, 'quiescent': quiescent,
        't_ode': t_ode.tolist(), 'h_ode_dynCA': h_dyn.tolist(),
        'h_ode_static': h_sta.tolist(),
    }
    res_path = os.path.join(_RESULTS, f'dynca_2d_{label}.json')
    with open(res_path, 'w') as f:
        json.dump(out, f)
    print(f"  results -> {res_path}")
    final_path = os.path.join(_RESULTS, f'dynca_2d_{label}_final.json')
    save_state(HC, groups['frozen'], t=t_arr[-1], fields=['u', 'p', 'm'],
               path=final_path, extra_meta={'case': 'capillary_rise_2d_dynCA'})
    out['_final_state'] = final_path

    # ── Plots ───────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(drive.t_data, drive.h_data * 100, 'ko', ms=4, mfc='none',
            label='experiment (Lunowa/Heshmati-Piri)')
    ax.plot(t_arr, h_arr * 100, 'b-', lw=2, label='DDG sim (exp CA(t) forcing)')
    ax.plot(t_ode, h_dyn * 100, 'g--', lw=1.5, label='ODE, exp CA(t)')
    ax.plot(t_ode, h_sta * 100, 'r:', lw=1.5, label=r'ODE, static $\theta_s$')
    ax.axhline(h_jurin * 100, color='k', ls=':', lw=1, alpha=0.5,
               label=f'Jurin {h_jurin*100:.2f} cm')
    ax.set_xlabel('t [s]'); ax.set_ylabel('h [cm]')
    ax.set_title(f'Dynamic capillary rise — {fluid}, R={R_mm} mm '
                 f'(L2={l2:.3f})')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); _savefig(fig, f'dynca_2d_{label}_height'); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    tq2 = np.linspace(t0, t_end, 300)
    ax1.plot(drive._t_ca, drive._ca, 'ko', ms=3, label='measured CA')
    ax1.plot(tq2, drive.theta_exp_deg(tq2), 'b-', lw=1, label='interpolant')
    ax1.axhline(drive.theta_s_deg, color='r', ls=':', label=r'$\theta_s$')
    ax1.set_xlabel('t [s]'); ax1.set_ylabel('CA [deg]')
    ax1.set_title('Dynamic contact angle (input)'); ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax2.plot(t_arr, pcap_arr, 'b-', lw=1.5)
    ax2.set_xlabel('t [s]'); ax2.set_ylabel(r'$P_{cap}(t)$ [Pa]')
    ax2.set_title('Back-computed driving pressure'); ax2.grid(True, alpha=0.3)
    fig.tight_layout(); _savefig(fig, f'dynca_2d_{label}_forcing'); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.semilogy(t_arr, np.maximum(KE_arr, 1e-30), 'b-', lw=1)
    ax1.set_xlabel('t [s]'); ax1.set_ylabel('KE [J/m]')
    ax1.set_title('Kinetic energy'); ax1.grid(True, alpha=0.3)
    ax2.plot(t_arr, mass_arr - mass_arr[0], 'k-', lw=1.5, label='dM(t)')
    ax2.plot(t_arr, inj_arr, 'g--', lw=1.5, label='injected (band)')
    ax2.set_xlabel('t [s]'); ax2.set_ylabel('mass [kg/m]')
    ax2.set_title(f'Mass closure (err {mass_err:.1e})')
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
    fig.tight_layout(); _savefig(fig, f'dynca_2d_{label}_diag'); plt.close(fig)

    # velocity profile at mid-height vs Poiseuille
    try:
        ys = np.array([v.x_a[1] for v in HC.V])
        y_mid = 0.5 * float(h_arr[-1])
        band = [v for v in HC.V if abs(v.x_a[1] - y_mid) < 1.2 * dx0]
        if len(band) >= 4:
            xs = np.array([v.x_a[0] for v in band])
            us = np.array([v.u[1] for v in band])
            hd_now = np.gradient(h_arr, t_arr)[-1]
            xi = np.linspace(0, width, 100)
            up = 1.5 * hd_now * (1 - ((xi - a) / a) ** 2)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(xs * 1e3, us * 100, 'bo', label='sim (mid-height)')
            ax.plot(xi * 1e3, up * 100, 'r--', label='Poiseuille @ mean dh/dt')
            ax.set_xlabel('x [mm]'); ax.set_ylabel('u_y [cm/s]')
            ax.set_title('Velocity profile'); ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            _savefig(fig, f'dynca_2d_{label}_profile'); plt.close(fig)
    except Exception as e:
        print(f"  (profile plot skipped: {e})")

    if gif and history.n_snapshots > 1:
        # persist the recorded history so the animation can be re-rendered
        # without rerunning (cases_dynamic/capillary_rise_energy_grad/
        # animate_dynca_history.py)
        import pickle
        hist_path = os.path.join(_RESULTS, f'dynca_2d_{label}_history.pkl')
        with open(hist_path, 'wb') as f:
            pickle.dump({'snapshots': history._snapshots, 'fields': history.fields,
                         'dim': dim, 'width': width, 'H_res': H_res,
                         'label': label, 'fluid': fluid, 'R_mm': R_mm}, f)
        print(f"  history -> {hist_path}")
        try:
            import shutil
            from ddgclib.visualization import dynamic_plot_fluid
            # mp4 through ffmpeg when available (same convention as the
            # oscillating-droplet case), gif via pillow otherwise
            fmt, writer = ('mp4', 'ffmpeg') if shutil.which('ffmpeg') else ('gif', 'pillow')
            # explicit axis limits: dynamic_plot_fluid's default margin is
            # 5 cm, which reduces a 0.5 mm slit to a dot
            y_top = max(k[1] for _, snap, _ in history._snapshots for k in snap)
            dynamic_plot_fluid(
                history, HC, groups['frozen'], scalar_field='p',
                vector_field='u',
                save_path=os.path.join(_FIG, f'dynca_2d_{label}.{fmt}'),
                fps=12, writer=writer,
                xlim=(-0.15 * width, 1.15 * width),
                ylim=(-H_res, y_top + 0.5 * width))
            print(f"  -> fig/dynca_2d_{label}.{fmt}")
        except Exception as e:
            print(f"  animation failed: {e}")
    plt.close('all')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fluid', default='water')
    ap.add_argument('--R-mm', type=float, default=0.5)
    ap.add_argument('--t0', type=float, default=0.01)
    ap.add_argument('--t-end', type=float, default=None)
    ap.add_argument('--nx', type=int, default=6)
    ap.add_argument('--cfl', type=float, default=0.4)
    ap.add_argument('--remesh-every', type=int, default=5)
    ap.add_argument('--gif', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--smoke', action='store_true',
                    help='coarse mesh, short window (sanity check)')
    ap.add_argument('--debug', action='store_true',
                    help='per-step invariant checks (slow)')
    ap.add_argument('--drive-mode', default='surface',
                    choices=['surface', 'body'],
                    help='surface: resolved meniscus line tension + data '
                         'contact force; body: Washburn-equivalent body force')
    ap.add_argument('--ca-model', default=None,
                    choices=['linear-friction', 'cox-voinov', 'kistler'],
                    help='dynamic contact-angle model replacing the measured '
                         'CA(t) (see cases_dynamic/capillary_rise_energy_grad)')
    ap.add_argument('--zeta', type=float, default=None)
    ap.add_argument('--ln-ratio', type=float, default=None)
    ap.add_argument('--c0-factor', type=float, default=10.0,
                    help='artificial sound speed / reference velocity')
    ap.add_argument('--surface-bc', default='shave', choices=['shave', 'yl'])
    ap.add_argument('--contact-mode', default='slave', choices=['slave', 'mobility'])
    ap.add_argument('--contact-force', default='energy', choices=['energy', 'constrained'],
                    help='mobility mode: force on the contact vertex from the surface '
                         'energy alone or from the volume-constrained energy')
    ap.add_argument('--tension', default='proj', choices=['proj', 'full'])
    ap.add_argument('--init-arc', action='store_true')
    ap.add_argument('--delta-diff', type=float, default=0.0,
                    help='density diffusion coefficient (delta-SPH type), 0 = off')
    ap.add_argument('--quiescent', action='store_true',
                    help='diagnostic: column at rest (hdot0 = 0, P_cap = 0)')
    ap.add_argument('--print-every', type=int, default=500)
    ap.add_argument('--unfixed-corners', action='store_true',
                    help='diagnostic: let the orphan cleanup delete the strip '
                         'corners again (reproduces the pre-2026-09-25 stall)')
    ap.add_argument('--pressure-flux', default='centred',
                    choices=['centred', 'acoustic-riemann'],
                    help='pressure flux of stress_force (method axis pressure_flux)')
    args = ap.parse_args()
    ca_model = None
    if args.ca_model is not None:
        from cases_dynamic.capillary_rise_energy_grad.run_meniscus import build_model
        ca_model = build_model(args.ca_model, ExperimentalDrive(args.fluid, args.R_mm),
                               args.zeta, args.ln_ratio)
        print(f"  contact-angle model: {ca_model!r}")
    kw = dict(fluid=args.fluid, R_mm=args.R_mm, t0=args.t0, t_end=args.t_end,
              nx=args.nx, cfl=args.cfl, remesh_every=args.remesh_every,
              gif=args.gif, tag=args.tag + (f'_ca-{args.ca_model}' if args.ca_model else '')
              + (f'_c0x{args.c0_factor:g}' if args.c0_factor != 10.0 else '')
              + ('_yl' if args.surface_bc == 'yl' else '')
              + ('_mob' if args.contact_mode == 'mobility' else '')
              + ('_cfc' if args.contact_force == 'constrained' else '')
              + ('_full' if args.tension == 'full' else '')
              + ('_arc' if args.init_arc else '')
              + (f'_dd{args.delta_diff:g}' if args.delta_diff > 0 else '')
              + ('_quiet' if args.quiescent else '')
              + (f'_cfl{args.cfl:g}' if args.cfl != 0.4 else '')
              + (f'_rm{args.remesh_every}' if args.remesh_every != 5 else '')
              + ('_unfixed' if args.unfixed_corners else '')
              + ('_riemann' if args.pressure_flux == 'acoustic-riemann' else ''),
              debug=args.debug, drive_mode=args.drive_mode, ca_model=ca_model,
              c0_factor=args.c0_factor, surface_bc=args.surface_bc,
              contact_mode=args.contact_mode, tension=args.tension,
              init_arc=args.init_arc, delta_diff=args.delta_diff,
              quiescent=args.quiescent, print_every=args.print_every,
              unfixed_corners=args.unfixed_corners,
              pressure_flux=args.pressure_flux, contact_force=args.contact_force)
    if args.smoke:
        kw.update(nx=4, t_end=args.t0 + 0.02, tag=kw['tag'] + '_smoke')
    main(**kw)
