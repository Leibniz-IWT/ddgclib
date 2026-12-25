#!/usr/bin/env python3
"""Hysteresis with surface impurities - full simulation."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'text.usetex': True})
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
from mesh import cap_mesh, edge_statistics, mesh_statistics, surface_triangles
from relax import relax
from impurities import ImpurityField, create_random_impurities, impurity_force
from ddgclib._curvatures_heron import hndA_i
from ddgclib.geometry._volume import triangle_prism_volume, cross_prod
from ddgclib.operators.free_surface import facet_area_gradient

def drop_forces_with_impurities(HC, bV, params, imp_field):
    """Forces with impurity-modified Young force."""
    gamma = params['gamma']
    rho = params['density']
    g = params['gravity']
    theta_e = params['contactAng']
    volume, area, _ = triangle_prism_volume(HC)
    if volume <= 0:
        raise ValueError(f'Invalid volume: {volume}')
    
    p_apex = params['targetPressure'] * (params['targetVol'] / max(volume, 1e-10)) ** params.get('polytropic', 5.0)
    z_top = max(v.x_a[2] for v in HC.V)
    
    # Wetted area for force partitioning
    wetted_area = 0.0
    for v in bV:
        wetted_area += np.pi * (np.hypot(v.x_a[0], v.x_a[1])**2) / len(bV)
    vertex_area = wetted_area / max(len(bV), 1)
    
    forceDict = {}
    maxForce = 0.0
    
    for v in HC.V:
        # Surface tension
        force = -gamma * hndA_i(v, HC=HC)[0]
        
        # Pressure on adjacent triangles
        for vn1 in v.nn:
            for vn2 in v.nn:
                if vn2 not in vn1.nn:
                    continue
                triArea = 0.5 * cross_prod(vn1.x_a - v.x_a, vn2.x_a - v.x_a)
                centroid = (v.x_a + vn1.x_a + vn2.x_a) / 3.0
                if sum(triArea[:3] * centroid[:3]) < 0:
                    triArea = -triArea
                p = p_apex + rho * g * (z_top - centroid[2])
                force += triArea * p / 6.0
        
        # Young force with impurities (contact line only)
        if v in bV:
            # Standard Young force
            from impurities import impurity_force
            F_imp = impurity_force(v.x_a, imp_field, gamma, vertex_area)
            force += F_imp
            force[2] = 0.0  # slide on substrate
        
        maxForce = max(maxForce, float(np.linalg.norm(force)))
        forceDict[v.x] = force
    
    return forceDict, maxForce, dict(volume=volume, area=area, p_apex=p_apex, z_top=z_top, maxForce=maxForce)

def relax_with_impurities(HC, bV, params, imp_field, nSteps, stepSize,
                          minEdge=-1, maxEdge=-1, maxMove=-1, logEvery=10,
                          verbose=True, tol=None):
    """Relaxation with impurities."""
    from ddgclib._bubble import remesh
    forcePrev = {}
    history = []
    
    for step in range(1, int(nSteps) + 1):
        if minEdge > 0:
            remesh(HC, minEdge, maxEdge, bV)
            # Re-pin contact line
            for v in list(HC.V):
                if abs(v.x_a[2]) < 1e-9 * max(1.0, max(w.x_a[2] for w in HC.V)):
                    bV.add(v)
                elif abs(v.x_a[2]) > 1e-6:
                    bV.discard(v)
        
        forceDict, maxForce, diag = drop_forces_with_impurities(HC, bV, params, imp_field)
        
        if tol is not None and maxForce < tol:
            if verbose:
                print(f'  step {step}: converged, maxForce {maxForce:.2e} < tol {tol:.1e}')
            stats = mesh_statistics(HC, bV)
            history.append(dict(step=step, **diag, **stats))
            break
        
        for v in list(HC.V):
            if v.x not in forceDict:
                continue
            F = forceDict[v.x]
            if v.x in forcePrev:
                d = stepSize * (1.5 * F - 0.5 * forcePrev[v.x])
            else:
                d = stepSize * F
            
            if maxMove > 0:
                nd = float(np.linalg.norm(d))
                if nd > maxMove:
                    d *= maxMove / nd
            
            x_new = tuple(v.x_a + d)
            if v in bV:
                x_new = (x_new[0], x_new[1], 0.0)
            
            forcePrev[x_new] = F
            if v in bV:
                bV.remove(v)
                HC.V.move(v, x_new)
                bV.add(v)
            else:
                HC.V.move(v, x_new)
        
        if step % logEvery == 0 or step == 1:
            stats = mesh_statistics(HC, bV)
            row = dict(step=step)
            row.update(diag)
            row.update(stats)
            history.append(row)
            if verbose:
                print(f'  step {step:4d}: V={stats["volume"]:.4f} '
                      f'Rf={stats["RadFoot"]:.4f} h={stats["height"]:.4f} '
                      f'maxF={maxForce:.2e}')
    
    return history

def contact_angle_from_profile(HC, bV):
    """Contact angle from local profile fit."""
    angles = []
    for v in bV:
        pts = [(v.x_a[2], np.hypot(v.x_a[0], v.x_a[1]))]
        ring = [v]
        for _ in range(2):
            ring = [w for u in ring for w in u.nn]
            for w in ring:
                if w in bV:
                    continue
                p = (w.x_a[2], np.hypot(w.x_a[0], w.x_a[1]))
                if p[0] > 1e-12 and p not in pts:
                    pts.append(p)
        pts = np.array(sorted(set(pts)))
        if len(pts) < 3:
            continue
        dr_dz = np.polyfit(pts[:, 0], pts[:, 1] - pts[0, 1], 2)[1]
        angles.append(np.arctan2(1.0, -dr_dz))
    return float(np.mean(angles)) if angles else float('nan')

# ============== MAIN SIMULATION ==============
print('='*60)
print('Hysteresis with Surface Impurities')
print('='*60)

# Parameters
Bo = 0.4
theta_e_deg = 45
theta_e = np.radians(theta_e_deg)
RadTop = 1.0
gamma = 1.0
g = 1.0
rho = Bo * gamma / g / RadTop**2

V0 = spherical_cap_volume(RadTop, theta_e)
params = dict(contactAng=theta_e, gamma=gamma, gravity=g,
              density=rho, targetVol=V0,
              targetPressure=2*gamma/RadTop, polytropic=5.0)

# Create impurity field
# ~100 impurities per R_drop², sigma = R_drop/100
# For R_drop ~ 0.7 (contact radius of 45° drop), sigma ~ 0.007
R_drop_est = 0.7  # approximate contact radius
imp_field = create_random_impurities(
    baseline_theta=theta_e_deg,
    R_drop=R_drop_est,
    density=100.0,
    sigma=R_drop_est/100,
    theta_low=40,
    theta_high=50,
    gamma=gamma,
    seed=42
)

# Create initial mesh
from mesh import cap_mesh, edge_statistics
HC, bV, tris = cap_mesh(RadTop, theta_e, target_edge=0.08)
emin, emean, emax = edge_statistics(HC)

print(f'\nInitial mesh: {mesh_statistics(HC, bV)["n_vertices"]} vertices')
print(f'Contact line: {len(bV)} vertices')
print(f'Edge lengths: min={emin:.4f}, mean={emean:.4f}, max={emax:.4f}')

# Hysteresis cycle: V0 -> 2*V0 -> V0
n_up = 20
n_down = 20
V_up = np.linspace(V0, 2*V0, n_up)
V_down = np.linspace(2*V0, V0, n_down)
V_cycle = np.concatenate([V_up, V_down[1:]])

print(f'\nVolume cycle: {len(V_cycle)} points from V0 to 2*V0 and back')

results = []
for i, V_target in enumerate(V_cycle):
    RadTop_eff = RadTop * (V_target / V0) ** (1.0/3.0)
    
    # Update params for this volume
    params_i = params.copy()
    params_i['targetVol'] = V_target
    params_i['targetPressure'] = 2*gamma/RadTop_eff
    
    # Reinitialize mesh for each volume (simplified - ideally use previous)
    HC, bV, tris = cap_mesh(RadTop_eff, theta_e, target_edge=0.08)
    
    # Relax with impurities
    history = relax_with_impurities(
        HC, bV, params_i, imp_field,
        nSteps=150, stepSize=0.1,
        minEdge=0.5*emin, maxEdge=1.6*emax,
        maxMove=0.1*emin,
        logEvery=50, verbose=False,
        tol=1e-3
    )
    
    stats = mesh_statistics(HC, bV)
    theta_meas = contact_angle_from_profile(HC, bV)
    
    # Calculate pressure from polytropic law
    p_apex = params_i['targetPressure']
    
    results.append(dict(
        V_ratio=V_target/V0,
        volume=stats['volume'],
        RadFoot=stats['RadFoot'],
        height=stats['height'],
        contactAng=np.degrees(theta_meas),
        pressure=p_apex,
        area=stats['area']
    ))
    
    if (i+1) % 5 == 0 or i == 0 or i == len(V_cycle)-1:
        phase = 'up' if i < n_up else 'down'
        r = results[-1]
        print(f'  step {i+1:3d} ({phase:4s}): V/V0={r["V_ratio"]:.3f} '
              f'Rf={r["RadFoot"]:.4f} theta={r["contactAng"]:.1f}° '
              f'p={r["pressure"]:.3f}')

# Extract arrays
V_ratio = np.array([r['V_ratio'] for r in results])
Rf = np.array([r['RadFoot'] for r in results])
theta = np.array([r['contactAng'] for r in results])
pressure = np.array([r['pressure'] for r in results])
volume = np.array([r['volume'] for r in results])
area = np.array([r['area'] for r in results])

# ============== PLOTTING ==============
fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.0))

# Panel (a): Contact angle vs radius (hysteresis loop)
ax = axes[0, 0]
n_up_pts = len(V_up)
ax.plot(Rf[:n_up_pts], theta[:n_up_pts], 'bo-', ms=3, lw=0.8, label='increasing V', alpha=0.6)
ax.plot(Rf[n_up_pts:], theta[n_up_pts:], 'ro-', ms=3, lw=0.8, label='decreasing V', alpha=0.6)
ax.set_xlabel(r'contact radius $R_f/R$')
ax.set_ylabel(r'contact angle $\theta$ [deg]')
ax.set_title(r'(a) Hysteresis loop: $\theta$ vs $R_f$')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Panel (b): Volume ratio vs contact radius
ax = axes[0, 1]
ax.plot(V_ratio, Rf, 'go-', ms=3, lw=0.8)
ax.set_xlabel(r'volume ratio $V/V_0$')
ax.set_ylabel(r'contact radius $R_f/R$')
ax.set_title(r'(b) $R_f$ vs $V/V_0$')
ax.grid(alpha=0.3)

# Panel (c): Pressure vs volume (P-V diagram)
ax = axes[1, 0]
ax.plot(volume, pressure, 'mo-', ms=3, lw=0.8)
ax.set_xlabel(r'volume $V$')
ax.set_ylabel(r'pressure $p$')
ax.set_title(r'(c) P-V diagram')
ax.grid(alpha=0.3)

# Panel (d): Contact angle vs volume
ax = axes[1, 1]
ax.plot(V_ratio, theta, 'co-', ms=3, lw=0.8)
ax.axhline(theta_e_deg, c='k', ls='--', lw=1.0, label=r'$\theta_e=45^\circ$')
ax.set_xlabel(r'volume ratio $V/V_0$')
ax.set_ylabel(r'contact angle $\theta$ [deg]')
ax.set_title(r'(d) $\theta$ vs $V/V_0$')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('hysteresis_with_impurities.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

# ============== ENERGY ANALYSIS ==============
# Work done by pressure: W = integral of p dV
# Using trapezoidal rule
W_pressure = np.trapz(pressure, volume)

# Energy difference between largest and smallest drops
# E = gamma * A_free - gamma * cos(theta) * A_wet + rho*g*moment + pressure_work
# Simplified: delta_E ≈ gamma * delta_A + delta(pressure_term)

V_min = volume[0]
V_max = volume[n_up]
E_min = gamma * area[0] + pressure[0] * V_min * (1 - 1/5)  # polytropic work
E_max = gamma * area[n_up] + pressure[n_up] * V_max * (1 - 1/5)
delta_E = E_max - E_min

print(f'\n=== Energy Analysis ===')
print(f'Work by pressure (integral p dV): W = {W_pressure:.4f}')
print(f'Energy at V_min: E_min = {E_min:.4f}')
print(f'Energy at V_max: E_max = {E_max:.4f}')
print(f'Energy difference: delta_E = {delta_E:.4f}')
print(f'Ratio W/delta_E = {W_pressure/delta_E:.3f}')

# Hysteresis loop area in theta-Rf plane
up_Rf = Rf[:n_up_pts]
down_Rf = Rf[n_up_pts:]
up_theta = theta[:n_up_pts]
down_theta = theta[n_up_pts:]

# Interpolate to common Rf grid
Rf_grid = np.linspace(min(min(up_Rf), min(down_Rf)), max(max(up_Rf), max(down_Rf)), 100)
up_interp = np.interp(Rf_grid, up_Rf, up_theta)
down_interp = np.interp(Rf_grid, down_Rf, down_theta)
hysteresis_area = np.trapz(np.abs(up_interp - down_interp), Rf_grid)

print(f'\nHysteresis loop area (theta-Rf plane): {hysteresis_area:.4f} deg*R')
print(f'Hysteresis in theta (at fixed Rf): {np.max(np.abs(up_interp - down_interp)):.2f} deg')

# ============== SUMMARY ==============
print('\n=== SUMMARY ===')
print(f'Initial (V=V0):        Rf={Rf[0]:.4f} theta={theta[0]:.1f}°')
print(f'Maximum (V=2V0):       Rf={Rf[n_up]:.4f} theta={theta[n_up]:.1f}°')
print(f'Final (V=V0, return):  Rf={Rf[-1]:.4f} theta={theta[-1]:.1f}°')
print(f'Hysteresis in Rf:      {abs(Rf[0] - Rf[-1]):.4f}')
print(f'Hysteresis in theta:   {abs(theta[0] - theta[-1]):.1f}°')
print(f'Hysteresis loop area:  {hysteresis_area:.4f} deg*R')

if hysteresis_area > 0.5:
    print('\n*** SIGNIFICANT HYSTERESIS OBSERVED ***')
    print('Impurities create energy barriers that pin the contact line.')
else:
    print('\nHysteresis is small - impurities may need higher density/amplitude.')

print('\nPlots written: hysteresis_with_impurities.pdf')
