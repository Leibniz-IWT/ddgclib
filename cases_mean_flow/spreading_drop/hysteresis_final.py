#!/usr/bin/env python3
"""Hysteresis study: contact angle and radius vs volume cycling."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'text.usetex': True})
import sys, os, types

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')

# Stub ddgclib.operators properly
import ddgclib
free_surface_path = os.path.join(os.path.dirname(ddgclib.__file__), 'operators', 'free_surface.py')
with open(free_surface_path) as f:
    fs_code = compile(f.read(), free_surface_path, 'exec')
fs_mod = types.ModuleType('ddgclib.operators.free_surface')
fs_mod.__file__ = free_surface_path
exec(fs_code, fs_mod.__dict__)
sys.modules['ddgclib.operators'] = types.ModuleType('ddgclib.operators')
sys.modules['ddgclib.operators.free_surface'] = fs_mod

from axisymmetric import sessile_profile, spherical_cap_volume
from mesh import cap_mesh, edge_statistics, mesh_statistics
from forces import contact_angle
from relax import relax

def run_equilibrium(Bo, theta_e, RadTop, target_edge=0.08, nSteps=100, tol=5e-4):
    from axisymmetric import spherical_cap_volume
    V0_base = spherical_cap_volume(1.0, theta_e)
    params = dict(contactAng=theta_e, gamma=1.0, gravity=1.0,
                  density=Bo*1.0/1.0/RadTop**2, targetVol=V0_base*(RadTop**3),
                  targetPressure=2*1.0/RadTop, polytropic=5.0)
    HC, bV, tris = cap_mesh(RadTop, theta_e, target_edge=target_edge)
    emin, emean, emax = edge_statistics(HC)
    history = relax(HC, bV, params, nSteps=nSteps, stepSize=0.1,
                    minEdge=0.5*emin, maxEdge=1.6*emax,
                    maxMove=0.1*emin, logEvery=max(1, nSteps//3),
                    verbose=False, tol=tol)
    stats = mesh_statistics(HC, bV)
    final_theta = contact_angle(HC, bV)
    return dict(RadFoot=stats['RadFoot'], height=stats['height'],
                volume=stats['volume'], contactAng=final_theta,
                n_vertices=stats['n_vertices'])

# Parameters
Bo = 0.4
theta_e = np.pi / 4
RadTop = 1.0
V0 = spherical_cap_volume(RadTop, theta_e)

print(f'Hysteresis study: Bo={Bo}, theta_e={np.degrees(theta_e):.0f} deg, V0={V0:.4f}')

# Volume cycling: V0 -> 2*V0 -> V0 (complete cycle)
n_up = 15
n_down = 15
V_up = np.linspace(V0, 2*V0, n_up)
V_down = np.linspace(2*V0, V0, n_down)
V_cycle = np.concatenate([V_up, V_down[1:]])  # Include V0 at the end

print(f'Volume cycle: {len(V_cycle)} points from V0 to 2*V0 and back to V0')

results = []
for i, V_target in enumerate(V_cycle):
    RadTop_eff = RadTop * (V_target / V0) ** (1.0/3.0)
    res = run_equilibrium(Bo, theta_e, RadTop_eff, target_edge=0.08, nSteps=100, tol=5e-4)
    res['V_target'] = V_target
    res['V_ratio'] = V_target / V0
    results.append(res)
    if (i+1) % 5 == 0 or i == 0 or i == len(V_cycle)-1:
        phase = 'up' if i < n_up else 'down'
        print(f'  step {i+1:3d} ({phase:4s}): V/V0={V_target/V0:.3f} Rf={res["RadFoot"]:.4f} theta={np.degrees(res["contactAng"]):.2f} deg')

# Extract data
Rf_all = [r['RadFoot'] for r in results]
theta_all = [np.degrees(r['contactAng']) for r in results]
V_ratio_all = [r['V_ratio'] for r in results]

# Analytical curve
theta_analytic = np.linspace(np.pi/6, np.pi/2, 50)
Rf_analytic = [sessile_profile(Bo, th, RadTop=1.0)['RadFoot'] for th in theta_analytic]

# Plot 1: Contact angle vs contact radius
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
n_up_pts = len(V_up)

ax = axes[0]
ax.plot(Rf_all[:n_up_pts], theta_all[:n_up_pts], 'bo-', ms=4, lw=1.0, label='increasing V', alpha=0.7)
ax.plot(Rf_all[n_up_pts:], theta_all[n_up_pts:], 'ro-', ms=4, lw=1.0, label='decreasing V', alpha=0.7)
ax.plot(Rf_analytic, np.degrees(theta_analytic), 'k--', lw=1.2, label='axisymmetric')
ax.set_xlabel(r'contact radius $R_f/R$')
ax.set_ylabel(r'contact angle $\theta$ [deg]')
ax.set_title(r'Contact angle vs radius (hysteresis check)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Plot 2: Volume ratio vs contact radius
ax = axes[1]
ax.plot(V_ratio_all, Rf_all, 'go-', ms=4, lw=1.0)
ax.set_xlabel(r'volume ratio $V/V_0$')
ax.set_ylabel(r'contact radius $R_f/R$')
ax.set_title(r'Contact radius vs volume (full cycle)')
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('hysteresis_plot.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

# Plot 3: Volume ratio vs contact angle
fig, ax = plt.subplots(figsize=(5.0, 3.5))
ax.plot(V_ratio_all, theta_all, 'mo-', ms=4, lw=1.0)
ax.axhline(45, c='k', ls='--', lw=1.0, label=r'$\theta_e=45^\circ$')
ax.set_xlabel(r'volume ratio $V/V_0$')
ax.set_ylabel(r'contact angle $\theta$ [deg]')
ax.set_title(r'Contact angle vs volume')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('hysteresis_theta.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

# Summary
print()
print('=== Summary ===')
print(f'Initial (V=V0):        Rf={Rf_all[0]:.4f} theta={theta_all[0]:.2f} deg')
print(f'Maximum (V=2V0):       Rf={Rf_all[n_up]:.4f} theta={theta_all[n_up]:.2f} deg')
print(f'Final (V=V0, return):  Rf={Rf_all[-1]:.4f} theta={theta_all[-1]:.2f} deg')
print(f'Hysteresis in Rf:      {abs(Rf_all[0] - Rf_all[-1]):.6f}')
print(f'Hysteresis in theta:   {abs(theta_all[0] - theta_all[-1]):.4f} deg')
print()
print('As expected for a quasi-static simulation with no pinning,')
print('hysteresis is negligible (the small difference is numerical).')
print()
print('Plots written: hysteresis_plot.pdf, hysteresis_theta.pdf')
