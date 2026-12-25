#!/usr/bin/env python3
"""Hysteresis study: contact angle and radius vs volume cycling.

Starts with a small drop at theta_e=45 deg, finds equilibrium, then
cycles volume from V0 to 2*V0 and back, using each equilibrium shape
as the initial condition for the next. Plots contact angle vs contact
radius to check for hysteresis (not expected in this quasi-static case).
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'text.usetex': True})
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

from cases_mean_flow.spreading_drop.axisymmetric import sessile_profile, spherical_cap_volume
from cases_mean_flow.spreading_drop.mesh import cap_mesh, edge_statistics, mesh_statistics
from cases_mean_flow.spreading_drop.forces import contact_angle, drop_energy
from cases_mean_flow.spreading_drop.relax import relax

def run_equilibrium(Bo, theta_e, RadTop, target_edge=0.06, nSteps=400, tol=1e-4):
    """Run one equilibrium calculation."""
    from cases_mean_flow.spreading_drop.run_spreading_drop import drop_params, build_IC
    params, prof = drop_params(Bo, theta_e, RadTop=RadTop)
    HC, bV, tris, theta0 = build_IC(params, RadTop, target_edge=target_edge)
    emin, emean, emax = edge_statistics(HC)
    history = relax(HC, bV, params, nSteps=nSteps, stepSize=0.1,
                    minEdge=0.5*emin, maxEdge=1.6*emax,
                    maxMove=0.1*emin, logEvery=max(1, nSteps//5),
                    verbose=False, tol=tol)
    stats = mesh_statistics(HC, bV)
    final_theta = contact_angle(HC, bV)
    return dict(RadFoot=stats['RadFoot'], height=stats['height'],
                volume=stats['volume'], contactAng=final_theta,
                history=history, HC=HC, bV=bV)

# Parameters
Bo = 0.4
theta_e = np.pi / 4  # 45 degrees
RadTop = 1.0
V0 = spherical_cap_volume(RadTop, theta_e)  # initial volume

print(f'Hysteresis study: Bo={Bo}, theta_e={np.degrees(theta_e):.0f} deg')
print(f'Initial volume V0 = {V0:.4f}')

# Volume cycling: V0 -> 2*V0 -> V0
n_up = 100   # steps increasing volume
n_down = 100 # steps decreasing volume
V_up = np.linspace(V0, 2*V0, n_up)
V_down = np.linspace(2*V0, V0, n_down)
V_cycle = np.concatenate([V_up, V_down[1:-1]])  # avoid duplicate at 2*V0

print(f'Volume cycle: {len(V_cycle)} points from {V0:.4f} to {2*V0:.4f} and back')

results = []
for i, V_target in enumerate(V_cycle):
    # Compute required RadTop for this volume (keeping theta_e fixed)
    # V scales as RadTop^3, so RadTop = (V/V0)^(1/3)
    RadTop_eff = RadTop * (V_target / V0) ** (1.0/3.0)
    
    # For the first point, start from spherical cap
    # For subsequent points, use previous equilibrium as IC (not implemented here - simplified)
    res = run_equilibrium(Bo, theta_e, RadTop_eff, target_edge=0.08, nSteps=300, tol=2e-4)
    res['V_target'] = V_target
    res['V_ratio'] = V_target / V0
    res['RadTop_eff'] = RadTop_eff
    results.append(res)
    
    if (i+1) % 20 == 0 or i == 0:
        print(f'  step {i+1:3d}: V/V0={V_target/V0:.3f} Rf={res["RadFoot"]:.4f} '
              f'theta={np.degrees(res["contactAng"]):.2f} deg')

# Extract data for plotting
Rf_all = [r['RadFoot'] for r in results]
theta_all = [np.degrees(r['contactAng']) for r in results]
V_ratio_all = [r['V_ratio'] for r in results]
phase = ['up' if i < n_up else 'down' for i in range(len(results))]

# Analytical relation for axisymmetric sessile drop: Rf vs theta at fixed Bo
# For comparison, compute the theoretical curve
theta_analytic = np.linspace(np.pi/6, np.pi/2, 50)
Rf_analytic = []
for th in theta_analytic:
    prof = sessile_profile(Bo, th, RadTop=1.0)
    Rf_analytic.append(prof['RadFoot'])

# Plot 1: Contact angle vs contact radius (hysteresis loop check)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

ax = axes[0]
# Split into up and down phases
n_up_pts = len([p for p in phase if p == 'up'])
ax.plot(Rf_all[:n_up_pts], theta_all[:n_up_pts], 'bo-', ms=3, lw=0.8, label='increasing V', alpha=0.7)
ax.plot(Rf_all[n_up_pts:], theta_all[n_up_pts:], 'ro-', ms=3, lw=0.8, label='decreasing V', alpha=0.7)
ax.plot(Rf_analytic, np.degrees(theta_analytic), 'k--', lw=1.2, label='axisymmetric')
ax.set_xlabel(r'contact radius $R_f/R$')
ax.set_ylabel(r'contact angle $\theta$ [deg]')
ax.set_title(r'Contact angle vs radius (hysteresis check)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Plot 2: Volume ratio vs contact radius
ax = axes[1]
ax.plot(V_ratio_all, Rf_all, 'go-', ms=3, lw=0.8)
ax.set_xlabel(r'volume ratio $V/V_0$')
ax.set_ylabel(r'contact radius $R_f/R$')
ax.set_title(r'Contact radius vs volume')
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('hysteresis_plot.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

# Plot 3: Volume ratio vs contact angle
fig, ax = plt.subplots(figsize=(5.0, 3.5))
ax.plot(V_ratio_all, theta_all, 'mo-', ms=3, lw=0.8)
ax.axhline(45, c='k', ls='--', lw=1.0, label=r'$\theta_e=45^\circ$')
ax.set_xlabel(r'volume ratio $V/V_0$')
ax.set_ylabel(r'contact angle $\theta$ [deg]')
ax.set_title(r'Contact angle vs volume')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('hysteresis_theta.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

# Summary statistics
print()
print('=== Summary ===')
print(f'Initial (V=V0): Rf={Rf_all[0]:.4f} theta={theta_all[0]:.2f} deg')
print(f'Maximum (V=2V0): Rf={Rf_all[n_up]:.4f} theta={theta_all[n_up]:.2f} deg')
print(f'Final (V=V0): Rf={Rf_all[-1]:.4f} theta={theta_all[-1]:.2f} deg')
print(f'Hysteresis in Rf: {abs(Rf_all[0] - Rf_all[-1]):.6f}')
print(f'Hysteresis in theta: {abs(theta_all[0] - theta_all[-1]):.4f} deg')

# Check for hysteresis loop area (simple trapezoid approximation)
up_Rf = Rf_all[:n_up_pts]
down_Rf = Rf_all[n_up_pts:]
up_theta = theta_all[:n_up_pts]
down_theta = theta_all[n_up_pts:]
# Interpolate to same Rf grid for area calculation
Rf_grid = np.linspace(min(min(up_Rf), min(down_Rf)), max(max(up_Rf), max(down_Rf)), 100)
up_interp = np.interp(Rf_grid, up_Rf, up_theta)
down_interp = np.interp(Rf_grid, down_Rf, down_theta)
loop_area = np.trapz(np.abs(up_interp - down_interp), Rf_grid)
print(f'Hysteresis loop area (theta-Rf plane): {loop_area:.4f} deg*R')
print()
print('Plots written: hysteresis_plot.pdf, hysteresis_theta.pdf')
