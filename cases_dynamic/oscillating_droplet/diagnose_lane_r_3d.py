#!/usr/bin/env python3
"""laneR (2026-12-06): the 3D oscillating droplet against the 3D
two-fluid reference (``src/_two_fluid_3d.py``).

MEASUREMENT ONLY, and no run of its own: the arms are scored by the
shipped runner through ``diagnose_lane_d_arms.py run --dim 3 --arm NAME
[--horizon 2] [--eps-setup 0] --out DIR`` (one fresh process each); the
gate verdicts are printed by ``diagnose_lane_t_gate.py table --dim 3
--pin base --out DIR``.  This script reads the ``diag_series`` of the
arms and prints what neither of the two does:

``reference``
    the root of the dispersion relation for the case parameters, the
    two numbers the 3D score has used so far, and how far the two
    ``R_max(t)`` and KE histories are apart (analytical only, no run).

``attribution --out DIR [--arm base]``
    quarter-horizon mean errors of the arm against the Rayleigh-Lamb
    pair and against the two-fluid reference, and the share of the
    arm's error the reference change accounts for.

``eps0 --out DIR [--arm base]``
    the eps = 0 run of the same configuration subtracted
    (``DIR/3d_<arm>_eps0/``): ``R_max`` of the unperturbed droplet minus
    R0 is the discrete shape mode of laneG (July) alone; it is
    interpolated to the frame times of the perturbed run (the two
    meshes have different smallest edges, hence time steps) and
    removed from the perturbed ``R_max``.  Prints l2 and quarter means
    before and after against both references, and the kinetic energy of
    the unperturbed run against the free energy of the perturbation.
    The subtraction is a linear superposition and the kinetic energies
    are not additive: the KE lines are sizes, not a corrected score.

Usage (repo root, ddg env python)::

    D=cases_dynamic/oscillating_droplet
    python $D/diagnose_lane_r_3d.py reference
    python $D/diagnose_lane_d_arms.py run --dim 3 --arm base --out DIR
    python $D/diagnose_lane_d_arms.py run --dim 3 --arm base --eps-setup 0 --out DIR
    python $D/diagnose_lane_r_3d.py attribution --out DIR
    python $D/diagnose_lane_r_3d.py eps0 --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet.src._analytical import (  # noqa: E402
    kinetic_energy_shape_two_fluid, lamb_damping_rate, max_radius_envelope,
    radius_perturbation_two_fluid, rayleigh_frequency,
)
from cases_dynamic.oscillating_droplet.src._params import (  # noqa: E402
    R0, epsilon, gamma, l, mu_d, mu_o, rho_d, rho_o, t_end_3d,
)
from cases_dynamic.oscillating_droplet.src._two_fluid_3d import (  # noqa: E402
    boundary_layer_damping_rate_3d, perturbation_surface_energy_3d,
    two_fluid_dispersion_roots_3d, two_fluid_omega_beta_3d,
)

SCALE = epsilon * R0


def _refs():
    omega = rayleigh_frequency(l, gamma, rho_d, R0, dim=3, rho_outer=rho_o)
    beta = lamb_damping_rate(l, mu_d, rho_d, R0, dim=3)
    omega_tf, beta_tf = two_fluid_omega_beta_3d(
        l, gamma, mu_d, rho_d, R0, mu_outer=mu_o, rho_outer=rho_o)
    return omega, beta, omega_tf, beta_tf


def _envelopes(t):
    omega, beta, omega_tf, beta_tf = _refs()
    lamb = np.asarray(max_radius_envelope(t, R0, epsilon, omega, beta, l=l))
    tf = np.asarray(radius_perturbation_two_fluid(
        t, 0.0, R0, epsilon, l, omega_tf, beta_tf, shape='legendre'))
    return lamb, tf


def _q(err) -> str:
    return ', '.join(f'{float(np.mean(x)):+.4f}'
                     for x in np.array_split(np.asarray(err), 4))


def _l2(err) -> float:
    return float(np.sqrt(np.mean(np.asarray(err) ** 2)))


def _series(out: str, tag: str, sfx: str = ''):
    p = os.path.join(out, tag, 'results', f'diag_series{sfx}.json')
    with open(p) as f:
        d = json.load(f)['diags']
    return (np.array([x['t'] for x in d]), np.array([x['R_max'] for x in d]),
            np.array([x['KE'] for x in d]))


def reference() -> None:
    omega, beta, omega_tf, beta_tf = _refs()
    root = two_fluid_dispersion_roots_3d(
        l, gamma, mu_d, rho_d, R0, mu_outer=mu_o, rho_outer=rho_o)[0]
    w_d = math.sqrt(omega_tf ** 2 - beta_tf ** 2)
    print(f'least-damped root s = {root!r}')
    print(f'omega_tf = {omega_tf!r}, beta_tf = {beta_tf!r}, w_d = {w_d!r}')
    print(f'score pair: omega = {omega!r} (inviscid two-fluid, Lamb), '
          f'beta = {beta!r} (single-fluid weak-viscosity, Lamb)')
    print(f'  omega / w_d = {omega / w_d:.4f}, omega / |s| = '
          f'{omega / omega_tf:.4f}, beta / beta_tf = {beta / beta_tf:.4f}')
    d = math.sqrt(beta ** 2 - omega ** 2)
    print(f'  rates of the overdamped pair: {beta - d!r}, {beta + d!r}')
    bl = boundary_layer_damping_rate_3d(
        l, gamma, mu_d, rho_d, R0, mu_o, rho_o)
    print(f'boundary-layer rate at the case viscosities (outside its '
          f'range): {bl!r}')
    t = np.linspace(0.0, t_end_3d, 16001)
    lamb, tf = _envelopes(t)
    e = (lamb - tf) / SCALE
    i = int(np.argmax(np.abs(e)))
    print(f'R_max: (Rayleigh-Lamb pair) - (two-fluid) on [0, {t_end_3d}] '
          f's in eps R0: largest {e[i]:+.5f} at {t[i]:.4f} s, end '
          f'{e[-1]:+.5f}, l2 {_l2(e):.5f}, quarter means {_q(e)}')
    for h in (1, 2):
        th = np.linspace(0.0, h * t_end_3d, 16001)
        ke = kinetic_energy_shape_two_fluid(th, omega_tf, beta_tf)
        n = len(th)
        print(f'KE shape on {h} x t_end: half-split ratio '
              f'{ke[n // 2:].max() / ke[:n // 2].max():.5f}, last quarter '
              f'over before {ke[3 * n // 4:].max() / ke[:3 * n // 4].max():.5f}')
    t_star = math.atan(w_d / beta_tf) / w_d
    print(f'KE maximum of the reference at t* = {t_star:.5f} s; of the '
          f'score pair at '
          f'{t[int(np.argmax(kinetic_energy_shape_two_fluid(t, omega, beta)))]:.5f} s')
    E0 = perturbation_surface_energy_3d(R0, epsilon, l, gamma)
    print(f'free energy of the perturbation E0 = {E0!r} J')
    print(f'ESTIMATE (oscillator with the inviscid modal mass, not part of '
          f'the reference): KE max / E0 = exp(-2 beta_tf t*) = '
          f'{math.exp(-2 * beta_tf * t_star):.4f}')


def attribution(out: str, arm: str) -> None:
    t, R_max, _ = _series(out, f'3d_{arm}')
    lamb, tf = _envelopes(t)
    e_l, e_tf = (R_max - lamb) / SCALE, (R_max - tf) / SCALE
    print(f'arm {arm}: {len(t)} frames to {t[-1]:.4f} s')
    print(f'  against Rayleigh-Lamb: l2 {_l2(e_l)!r}, quarter means '
          f'{_q(e_l)}')
    print(f'  against two-fluid:     l2 {_l2(e_tf)!r}, quarter means '
          f'{_q(e_tf)}')
    print(f'  reference shift (Rayleigh-Lamb - two-fluid) on the frames: '
          f'l2 {_l2((lamb - tf) / SCALE):.5f}, quarter means '
          f'{_q((lamb - tf) / SCALE)}')
    n = len(t)
    late = slice(n // 2, None)
    print(f'  second half, mean error: Rayleigh-Lamb '
          f'{float(np.mean(e_l[late])):+.4f}, two-fluid '
          f'{float(np.mean(e_tf[late])):+.4f}')


def eps0(out: str, arm: str) -> None:
    t, R_max, KE = _series(out, f'3d_{arm}')
    t0, R0_max, KE0 = _series(out, f'3d_{arm}_eps0', '_eps0')
    bump = np.interp(t, t0, R0_max - R0)
    lamb, tf = _envelopes(t)
    E0 = perturbation_surface_energy_3d(R0, epsilon, l, gamma)
    print(f'eps = 0 run of arm {arm}: {len(t0)} frames to {t0[-1]:.4f} s '
          f'(perturbed run: {len(t)} frames to {t[-1]:.4f} s)')
    i = int(np.argmax(np.abs(R0_max - R0)))
    print(f'  R_max - R0 of the unperturbed droplet in eps R0: largest '
          f'{(R0_max[i] - R0) / SCALE:+.4f} at {t0[i]:.4f} s, end '
          f'{(R0_max[-1] - R0) / SCALE:+.4f}, quarter means '
          f'{_q((R0_max - R0) / SCALE)}')
    j = int(np.argmax(KE0))
    k = int(np.argmax(KE))
    print(f'  KE max of the unperturbed droplet {KE0[j]!r} J at '
          f'{t0[j]:.4f} s = {KE0[j] / E0:.4f} E0; of the perturbed run '
          f'{KE[k]!r} J at {t[k]:.4f} s = {KE[k] / E0:.4f} E0')
    for name, ref in (('Rayleigh-Lamb', lamb), ('two-fluid', tf)):
        e = (R_max - ref) / SCALE
        es = (R_max - bump - ref) / SCALE
        print(f'  against {name}: l2 {_l2(e):.5f} -> {_l2(es):.5f} after '
              f'the subtraction; quarter means {_q(e)} -> {_q(es)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('task', choices=('reference', 'attribution', 'eps0'))
    ap.add_argument('--out')
    ap.add_argument('--arm', default='base')
    a = ap.parse_args()
    if a.task == 'reference':
        reference()
    else:
        if a.out is None:
            ap.error('--out DIR is required')
        {'attribution': attribution, 'eps0': eps0}[a.task](a.out, a.arm)
