#!/usr/bin/env python3
"""Bisection of the pressure-noise instability of the quiescent column.

Reproduces the time loop of ``capillary_rise_2D_dynCA.py`` (same mesh,
EOS, operators, symplectic Euler) for a column at rest with no capillary
drive, WITHOUT remeshing, and switches the individual ingredients off one
at a time.  For each variant the growth of the column pressure noise
(std of the EOS pressure above the datum) is printed every ``every``
steps together with the location of the largest acceleration.

Variants
--------
full        band reset + wall/floor reset + gravity + surface shave (driver)
no_band     no reservoir band reset
no_wall     no frozen-wall / floor hydrostatic reset
no_gravity  g = 0 (and hydrostatic band target = rho0)
no_resets   neither band nor wall reset
static_hydro  initial column density hydrostatic everywhere (equilibrium IC)

Usage:  python debug_quiescent_column.py [--nx 4] [--steps 400] [--every 20] [--cfl 0.4]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive, matched_slit_params  # noqa: E402
from cases_dynamic.capillary_rise.src._params import g as G  # noqa: E402
from cases_dynamic.capillary_rise.src._setup_dynca import (  # noqa: E402
    apply_ics, band_mass_reset, boundary_mass_reset, build_strip_2d, hydrostatic_density,
    make_eos, tag_groups_2d,
)
from ddgclib.dynamic_integrators._integrators_dynamic import _move, _recompute_duals  # noqa: E402
from ddgclib.operators.stress import cache_dual_volumes, stress_force  # noqa: E402


def run_variant(name: str, nx: int = 4, steps: int = 400, every: int = 20,
                cfl: float = 0.4, c0_factor: float = 10.0) -> list[float]:
    drive = ExperimentalDrive("water", 0.5)
    rho, mu, gamma = drive.rho, drive.mu, drive.gamma
    a, mu2 = matched_slit_params(drive.R, mu)
    width = 2.0 * a
    t0 = 0.01
    h0 = float(drive.h_exp(t0))
    g = 0.0 if name == "no_gravity" else G
    tq = np.linspace(drive.t_min, drive.t_max, 500)
    h_jurin = 2.0 * gamma * np.cos(np.deg2rad(drive.theta_s_deg)) / (rho * G * drive.R)
    u_ref = max(float(np.max(np.abs(drive.hdot_exp(tq)))), np.sqrt(G * h_jurin))
    c0 = c0_factor * u_ref
    eos = make_eos(rho, c0)
    H_res = 4.0 * width
    HC, meta = build_strip_2d(width, -H_res, h0, nx)
    dx0 = meta["dx"]
    wall_tol = 0.05 * dx0
    groups = tag_groups_2d(HC, width, -H_res, wall_tol)
    _recompute_duals(HC)
    cache_dual_volumes(HC, dim=2)
    apply_ics(HC, 2, rho, eos, g, a, 0.0, -H_res, wall_tol)
    if name == "static_hydro":
        # equilibrium IC: hydrostatic everywhere (p = -rho g y above the datum)
        for v in HC.V:
            y = v.x_a[1]
            alpha = rho * g / eos.K
            P = eos.K * (np.exp(-alpha * y) - 1.0)
            v.m = float(eos.density(P)) * v.dual_vol
            v.p = P
    if name != "no_band":
        band_mass_reset(HC, eos, rho, g, 1)
    frozen = groups["frozen"]
    contact = groups["contact"]
    surf = groups["surface"]
    for v in HC.V:
        v.u = np.zeros(2)

    def p_of(v):
        return float(eos.pressure(v.m / v.dual_vol))

    hist = []
    dt = cfl * dx0 / c0
    for step in range(steps + 1):
        if name == "retag":
            groups = tag_groups_2d(HC, width, -H_res, wall_tol)
            frozen = (groups["frozen"] - groups["surface"]) | (groups["bottom"] - groups["contact"])
            contact = groups["contact"]
            surf = groups["surface"]
        _recompute_duals(HC)
        cache_dual_volumes(HC, dim=2)
        if name == "maint" and step % 5 == 0:
            from hyperct.remesh import adaptive_remesh
            from hyperct.ddg import rebuild_simplex_cache_2d
            from ddgclib.multiphase import mass_conserving_merge
            dens0 = {id(v): v.m / v.dual_vol for v in HC.V if v.dual_vol > 0}
            n_m = mass_conserving_merge(HC, cdist=0.3 * dx0)
            st = adaptive_remesh(HC, dim=2, L_min=0.45 * dx0, L_max=1.6 * dx0,
                                 quality_target_deg=15.0, max_iterations=1, smooth_iterations=0)
            if n_m or st["n_splits"] or st["n_collapses"] or st["n_flips"]:
                rebuild_simplex_cache_2d(HC)
                _recompute_duals(HC)
                cache_dual_volumes(HC, dim=2)
                for v in HC.V:
                    tgt = dens0.get(id(v))
                    if tgt is not None and v.dual_vol > 0:
                        v.m = tgt * v.dual_vol
                if step % every == 0:
                    print(f"     maintenance at step {step}: merges {n_m} splits {st['n_splits']} "
                          f"collapses {st['n_collapses']} flips {st['n_flips']}")
        if name not in ("no_band", "no_resets"):
            band_mass_reset(HC, eos, rho, g, 1)
        if name not in ("no_wall", "no_resets"):
            boundary_mass_reset(HC, frozen | contact, eos, rho, g, 1)
        if name == "shave":
            for v in surf:
                if v not in frozen and v.dual_vol > 0 and v.m > 1.10 * rho * v.dual_vol:
                    v.m = 1.10 * rho * v.dual_vol
        for v in frozen:
            v.u[:] = 0.0
        iv = [v for v in HC.V if v not in frozen and v not in contact]
        col = [v for v in iv if v.x_a[1] > 0.0]
        pc = np.array([p_of(v) for v in col])
        if step % every == 0:
            acc = {v: stress_force(v, dim=2, mu=mu2, HC=HC, pressure_model=eos) / v.m
                   + np.array([0.0, -g]) for v in iv}
            vmax = max(iv, key=lambda v: float(np.linalg.norm(acc[v])))
            amax = float(np.linalg.norm(acc[vmax]))
            umax = max(float(np.linalg.norm(v.u)) for v in iv)
            near_wall = vmax.x_a[0] < 1.5 * dx0 or vmax.x_a[0] > width - 1.5 * dx0
            print(f"  {name:12s} step {step:4d} t={step*dt:.2e}s  p_col mean {pc.mean():8.1f} "
                  f"std {pc.std():8.1f} min {pc.min():8.1f} max {pc.max():8.1f}  "
                  f"|a|max {amax:9.1f} at (x={vmax.x_a[0]*1e6:5.0f}um, y={vmax.x_a[1]*1e3:6.2f}mm, "
                  f"{'S' if vmax in surf else 'I'}{'W' if near_wall else ''}) u_max {umax:.3e}")
            hist.append(float(pc.std()))
        else:
            acc = {v: stress_force(v, dim=2, mu=mu2, HC=HC, pressure_model=eos) / v.m
                   + np.array([0.0, -g]) for v in iv}
        for v in iv:
            v.u[:2] = v.u[:2] + dt * acc[v][:2]
            new_x = v.x_a[:2] + dt * v.u[:2]
            if new_x[0] < 0.0 or new_x[0] > width:
                new_x[0] = min(max(new_x[0], 0.0), width)
                v.u[0] = 0.0
            _move(v, new_x, HC, frozen)
        # contact vertices: slaved flat (body mode) = follow the neighbour height
        for vc in contact:
            nb = [w for w in vc.nn if w in surf and w not in contact]
            if nb:
                y_t = float(np.mean([w.x_a[1] for w in nb]))
                _move(vc, np.array([vc.x_a[0], y_t]), HC, frozen)
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--variants", default="full,no_band,no_wall,no_gravity,no_resets,static_hydro")
    args = ap.parse_args()
    summary = {}
    for name in args.variants.split(","):
        print(f"== variant {name}")
        summary[name] = run_variant(name, nx=args.nx, steps=args.steps, every=args.every, cfl=args.cfl)
    print("\np_col std at the end of each variant:")
    for k, v in summary.items():
        print(f"  {k:12s} {v[-1]:10.2f} Pa  (start {v[0]:.2f})")
