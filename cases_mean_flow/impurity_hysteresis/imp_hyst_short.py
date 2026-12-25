#!/usr/bin/env python3
"""Very short hysteresis test with small steps."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'text.usetex': True})
import sys, os, types

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')
sys.path.insert(0, '/agent/cases_mean_flow/spreading_drop')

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
from impurities import ImpurityField, create_random_impurities
from ddgclib._curvatures_heron import hndA_i
from ddgclib.geometry._volume import triangle_prism_volume, cross_prod
from ddgclib.operators.free_surface import facet_area_gradient

def young_force_imp(bV, gamma, imp_field, origin=None):
    if origin is None:
        origin = np.zeros(3)
    order = sorted(bV, key=lambda v: np.arctan2(v.x_a[1], v.x_a[0]))
    F = {v: np.zeros(3) for v in order}
    n = len(order)
    if n < 3:
        return F
    for i, v in enumerate(order):
        cos_t = imp_field.cos_theta_at(v.x_a[0], v.x_a[1])
        pts = [np.array(origin, dtype=float), v.x_a]
        for w in (order[(i - 1) % n], order[(i + 1) % n]):
            F[v] += gamma * cos_t * facet_area_gradient(np.array(pts + [w.x_a]), 1)
    return F

def drop_forces_imp(HC, bV, params, imp_field):
    gamma = params['gamma']
    rho = params['density']
    g = params['gravity']
    volume, area, _ = triangle_prism_volume(HC)
    if volume <= 0:
        return None, 0.0, {}
    p_apex = params['targetPressure'] * (params['targetVol'] / max(volume, 1e-10)) ** params.get('polytropic', 5.0)
    z_top = max(v.x_a[2] for v in HC.V)
    young = young_force_imp(bV, gamma, imp_field)
    forceDict = {}
    maxForce = 0.0
    for v in HC.V:
        force = -gamma * hndA_i(v, HC=HC)[0]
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
        if v in bV:
            force += young[v]
            force[2] = 0.0
        maxForce = max(maxForce, float(np.linalg.norm(force)))
        forceDict[v.x] = force
    return forceDict, maxForce, dict(volume=volume, area=area, p_apex=p_apex, z_top=z_top, maxForce=maxForce)

def relax_imp(HC, bV, params, imp_field, nSteps, stepSize, maxMove, tol=None):
    from ddgclib._bubble import remesh
    forcePrev = {}
    for step in range(1, int(nSteps) + 1):
        remesh(HC, 0.02, 0.12, bV)
        for v in list(HC.V):
            if abs(v.x_a[2]) < 1e-9 * max(1.0, max(w.x_a[2] for w in HC.V)):
                bV.add(v)
            elif abs(v.x_a[2]) > 1e-6:
                bV.discard(v)
        forceDict, maxForce, diag = drop_forces_imp(HC, bV, params, imp_field)
        if forceDict is None:
            break
        if tol is not None and maxForce < tol:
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
    return mesh_statistics(HC, bV), contact_angle(HC, bV)

print('Starting short hysteresis test')
Bo = 0.4
theta_e_deg = 45
theta_e = np.radians(theta_e_deg)
RadTop = 1.0
gamma = 1.0
g = 1.0
rho = Bo * gamma / g / RadTop**2
V0 = spherical_cap_volume(RadTop, theta_e)

imp_field = create_random_impurities(theta_e_deg, 0.7, density=100, theta_low=40, theta_high=50, seed=42)

params = dict(contactAng=theta_e, gamma=gamma, gravity=g,
              density=rho, targetVol=V0,
              targetPressure=2*gamma/RadTop, polytropic=5.0)

# Small step size - 0.001 is much less than sigma=0.007
maxMove = 0.001
stepSize = 0.01
nSteps = 300
n_up = 6
n_down = 6
V_up = np.linspace(V0, 2*V0, n_up)
V_down = np.linspace(2*V0, V0, n_down)
V_cycle = np.concatenate([V_up, V_down[1:]])

print(f'maxMove={maxMove}, stepSize={stepSize}, nSteps={nSteps}')
print(f'Cycle: {len(V_cycle)} points')

results = []
for i, V_target in enumerate(V_cycle):
    RadTop_eff = RadTop * (V_target / V0) ** (1.0/3.0)
    params_i = params.copy()
    params_i['targetVol'] = V_target
    params_i['targetPressure'] = 2*gamma/RadTop_eff
    HC, bV, tris = cap_mesh(RadTop_eff, theta_e, target_edge=0.08)
    stats, theta_meas = relax_imp(HC, bV, params_i, imp_field, nSteps, stepSize, maxMove, tol=5e-3)
    results.append(dict(
        V_ratio=V_target/V0, RadFoot=stats['RadFoot'],
        contactAng=np.degrees(theta_meas)
    ))
    if (i+1) % 2 == 0 or i == 0:
        phase = 'up' if i < n_up else 'down'
        r = results[-1]
        print(f'  {i+1:3d} ({phase:4s}): V/V0={r["V_ratio"]:.3f} Rf={r["RadFoot"]:.4f} theta={r["contactAng"]:.1f}°')

# Extract and analyze
V_ratio = np.array([r['V_ratio'] for r in results])
Rf = np.array([r['RadFoot'] for r in results])
theta = np.array([r['contactAng'] for r in results])

n_up_pts = len(V_up)
up_Rf, down_Rf = Rf[:n_up_pts], Rf[n_up_pts:]
up_theta, down_theta = theta[:n_up_pts], theta[n_up_pts:]

# Interpolate for hysteresis area
Rf_grid = np.linspace(min(min(up_Rf), min(down_Rf)), max(max(up_Rf), max(down_Rf)), 50)
up_i = np.interp(Rf_grid, up_Rf, up_theta)
down_i = np.interp(Rf_grid, down_Rf, down_theta)
hyst_area = np.trapz(np.abs(up_i - down_i), Rf_grid)
max_diff = np.max(np.abs(up_i - down_i))

print(f'\n=== SUMMARY ===')
print(f'Initial: Rf={Rf[0]:.4f} theta={theta[0]:.1f}°')
print(f'Maximum: Rf={Rf[n_up]:.4f} theta={theta[n_up]:.1f}°')
print(f'Final: Rf={Rf[-1]:.4f} theta={theta[-1]:.1f}°')
print(f'Hysteresis area: {hyst_area:.4f} deg*R')
print(f'Max theta difference: {max_diff:.2f}°')

if hyst_area > 0.5:
    print('\n*** SIGNIFICANT HYSTERESIS ***')
else:
    print(f'\nHysteresis area {hyst_area:.4f} - may need even smaller steps')

# Plot
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
ax = axes[0]
ax.plot(Rf[:n_up_pts], theta[:n_up_pts], 'bo-', ms=3, lw=0.8, label='increasing V', alpha=0.6)
ax.plot(Rf[n_up_pts:], theta[n_up_pts:], 'ro-', ms=3, lw=0.8, label='decreasing V', alpha=0.6)
ax.set_xlabel(r'$R_f/R$'); ax.set_ylabel(r'$\theta$ [deg]')
ax.set_title(f'Hysteresis (maxMove={maxMove:.4f})')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(V_ratio, Rf, 'go-', ms=3, lw=0.8)
ax.set_xlabel(r'$V/V_0$'); ax.set_ylabel(r'$R_f/R$')
ax.set_title('Rf vs V')
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('hysteresis_short.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: hysteresis_short.pdf')
