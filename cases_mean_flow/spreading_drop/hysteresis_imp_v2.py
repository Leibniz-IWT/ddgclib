#!/usr/bin/env python3
"""Hysteresis with surface impurities - corrected version."""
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
from mesh import cap_mesh, edge_statistics, mesh_statistics
from forces import contact_angle
from relax import relax

# ============== IMPURITY-MODIFIED FORCES ==============
from ddgclib._curvatures_heron import hndA_i
from ddgclib.geometry._volume import triangle_prism_volume, cross_prod
from ddgclib.operators.free_surface import facet_area_gradient

class ImpurityField:
    """Spatially-varying contact angle modifier."""
    def __init__(self, impurities, baseline_theta, gamma=1.0):
        self.impurities = np.asarray(impurities, dtype=float)  # (N, 3): x, y, cos_amp
        self.baseline_theta = float(baseline_theta)
        self.gamma = float(gamma)
        self.baseline_cos = np.cos(baseline_theta)
        self.sigma = 0.007  # R_drop/100
    
    def cos_theta_at(self, x, y):
        cos_t = self.baseline_cos
        for imp in self.impurities:
            xi, yi, Ai = imp
            r2 = (x - xi)**2 + (y - yi)**2
            cos_t += Ai * np.exp(-r2 / (2 * self.sigma**2))
        return np.clip(cos_t, -1, 1)
    
    def theta_at(self, x, y):
        return np.arccos(self.cos_theta_at(x, y))

def create_impurities(baseline_theta_deg, R_drop, density=100, 
                      theta_low=40, theta_high=50, seed=42):
    """Create random Gaussian impurities."""
    np.random.seed(seed)
    sigma = R_drop / 100
    n_imp = int(density * np.pi)  # ~100 per R^2 in area pi*R^2
    
    r = np.sqrt(np.random.uniform(0, 1.5**2, n_imp)) * R_drop
    phi = np.random.uniform(0, 2*np.pi, n_imp)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    
    cos_low = np.cos(np.radians(theta_low))
    cos_high = np.cos(np.radians(theta_high))
    cos_base = np.cos(np.radians(baseline_theta_deg))
    
    amp_low = cos_low - cos_base   # positive
    amp_high = cos_high - cos_base  # negative
    
    amps = np.where(np.random.random(n_imp) < 0.5, amp_low, amp_high)
    
    field = ImpurityField(np.stack([x, y, amps], axis=1), 
                          np.radians(baseline_theta_deg))
    field.sigma = sigma
    print(f'Created {n_imp} impurities, sigma={sigma:.5f}')
    print(f'  cos amp: low={amp_low:.4f}, high={amp_high:.4f}')
    return field

def young_force_with_impurities(bV, gamma, imp_field, origin=None):
    """Young force with spatially-varying contact angle."""
    if origin is None:
        origin = np.zeros(3)
    order = sorted(bV, key=lambda v: np.arctan2(v.x_a[1], v.x_a[0]))
    F = {v: np.zeros(3) for v in order}
    n = len(order)
    if n < 3:
        return F
    
    for i, v in enumerate(order):
        # Local cos(theta) at this vertex
        cos_t = imp_field.cos_theta_at(v.x_a[0], v.x_a[1])
        
        # Sum over two adjacent fan triangles
        pts = [np.array(origin, dtype=float), v.x_a]
        for w in (order[(i - 1) % n], order[(i + 1) % n]):
            F[v] += gamma * cos_t * facet_area_gradient(np.array(pts + [w.x_a]), 1)
    
    return F

def drop_forces_imp(HC, bV, params, imp_field):
    """Forces with impurity-modified Young force."""
    gamma = params['gamma']
    rho = params['density']
    g = params['gravity']
    
    volume, area, _ = triangle_prism_volume(HC)
    if volume <= 0 or volume != volume:
        raise ValueError(f'Invalid volume: {volume}')
    
    p_apex = params['targetPressure'] * (params['targetVol'] / max(volume, 1e-10)) ** params.get('polytropic', 5.0)
    z_top = max(v.x_a[2] for v in HC.V)
    
    # Young force with impurities
    young = young_force_with_impurities(bV, gamma, imp_field)
    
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

def relax_imp(HC, bV, params, imp_field, nSteps, stepSize,
              minEdge=-1, maxEdge=-1, maxMove=-1, logEvery=10,
              verbose=True, tol=None):
    """Relaxation with impurities."""
    from ddgclib._bubble import remesh
    forcePrev = {}
    history = []
    
    for step in range(1, int(nSteps) + 1):
        if minEdge > 0:
            remesh(HC, minEdge, maxEdge, bV)
            for v in list(HC.V):
                if abs(v.x_a[2]) < 1e-9 * max(1.0, max(w.x_a[2] for w in HC.V)):
                    bV.add(v)
                elif abs(v.x_a[2]) > 1e-6:
                    bV.discard(v)
        
        forceDict, maxForce, diag = drop_forces_imp(HC, bV, params, imp_field)
        
        if tol is not None and maxForce < tol:
            if verbose:
                print(f'  step {step}: converged maxF={maxForce:.2e}')
            stats = mesh_statistics(HC, bV)
            row = dict(step=step); row.update(diag); row.update(stats); history.append(row)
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
            row = dict(step=step); row.update(diag); row.update(stats); history.append(row)
            if verbose:
                print(f'  {step:4d}: V={stats["volume"]:.4f} Rf={stats["RadFoot"]:.4f} '
                      f'theta={np.degrees(contact_angle(HC,bV)):.1f}° maxF={maxForce:.2e}')
    
    return history

# ============== MAIN ==============
print('='*60)
print('Hysteresis with Surface Impurities (v2)')
print('='*60)

Bo = 0.4
theta_e_deg = 45
theta_e = np.radians(theta_e_deg)
RadTop = 1.0
gamma = 1.0
g = 1.0
rho = Bo * gamma / g / RadTop**2
V0 = spherical_cap_volume(RadTop, theta_e)

# Impurity field
R_drop_est = 0.7
imp_field = create_impurities(theta_e_deg, R_drop_est, density=100,
                               theta_low=40, theta_high=50, seed=42)

params = dict(contactAng=theta_e, gamma=gamma, gravity=g,
              density=rho, targetVol=V0,
              targetPressure=2*gamma/RadTop, polytropic=5.0)

HC, bV, tris = cap_mesh(RadTop, theta_e, target_edge=0.08)
emin, emean, emax = edge_statistics(HC)

print(f'Initial: {mesh_statistics(HC,bV)["n_vertices"]} vertices, {len(bV)} on CL')
print(f'Edges: min={emin:.4f}, mean={emean:.4f}, max={emax:.4f}')

# Hysteresis cycle
n_up = 15
n_down = 15
V_up = np.linspace(V0, 2*V0, n_up)
V_down = np.linspace(2*V0, V0, n_down)
V_cycle = np.concatenate([V_up, V_down[1:]])

print(f'Cycle: {len(V_cycle)} points')

results = []
for i, V_target in enumerate(V_cycle):
    RadTop_eff = RadTop * (V_target / V0) ** (1.0/3.0)
    params_i = params.copy()
    params_i['targetVol'] = V_target
    params_i['targetPressure'] = 2*gamma/RadTop_eff
    
    HC, bV, tris = cap_mesh(RadTop_eff, theta_e, target_edge=0.08)
    
    history = relax_imp(HC, bV, params_i, imp_field,
                        nSteps=150, stepSize=0.1,
                        minEdge=0.5*emin, maxEdge=1.6*emax,
                        maxMove=0.1*emin, logEvery=50,
                        verbose=False, tol=2e-3)
    
    stats = mesh_statistics(HC, bV)
    theta_meas = contact_angle(HC, bV)
    p_apex = params_i['targetPressure']
    
    results.append(dict(
        V_ratio=V_target/V0, volume=stats['volume'],
        RadFoot=stats['RadFoot'], height=stats['height'],
        contactAng=np.degrees(theta_meas), pressure=p_apex,
        area=stats['area']
    ))
    
    if (i+1) % 5 == 0 or i == 0 or i == len(V_cycle)-1:
        phase = 'up' if i < n_up else 'down'
        r = results[-1]
        print(f'  {i+1:3d} ({phase:4s}): V/V0={r["V_ratio"]:.3f} Rf={r["RadFoot"]:.4f} '
              f'theta={r["contactAng"]:.1f}°')

# Extract
V_ratio = np.array([r['V_ratio'] for r in results])
Rf = np.array([r['RadFoot'] for r in results])
theta = np.array([r['contactAng'] for r in results])
pressure = np.array([r['pressure'] for r in results])
volume = np.array([r['volume'] for r in results])
area = np.array([r['area'] for r in results])

# ============== PLOTTING ==============
fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.0))

ax = axes[0, 0]
n_up_pts = len(V_up)
ax.plot(Rf[:n_up_pts], theta[:n_up_pts], 'bo-', ms=3, lw=0.8, label='increasing V', alpha=0.6)
ax.plot(Rf[n_up_pts:], theta[n_up_pts:], 'ro-', ms=3, lw=0.8, label='decreasing V', alpha=0.6)
ax.set_xlabel(r'$R_f/R$'); ax.set_ylabel(r'$\theta$ [deg]')
ax.set_title('(a) Hysteresis: theta vs Rf')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(V_ratio, Rf, 'go-', ms=3, lw=0.8)
ax.set_xlabel(r'$V/V_0$'); ax.set_ylabel(r'$R_f/R$')
ax.set_title('(b) Rf vs V')
ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.plot(volume, pressure, 'mo-', ms=3, lw=0.8)
ax.set_xlabel(r'$V$'); ax.set_ylabel(r'$p$')
ax.set_title('(c) P-V diagram')
ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(V_ratio, theta, 'co-', ms=3, lw=0.8)
ax.axhline(theta_e_deg, c='k', ls='--', lw=1.0, label=r'$\theta_e=45^\circ$')
ax.set_xlabel(r'$V/V_0$'); ax.set_ylabel(r'$\theta$ [deg]')
ax.set_title('(d) theta vs V')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('hysteresis_with_impurities.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

# ============== ANALYSIS ==============
W_pressure = np.trapz(pressure, volume)
E_min = gamma * area[0] + pressure[0] * volume[0] * 0.8
E_max = gamma * area[n_up] + pressure[n_up] * volume[n_up] * 0.8
delta_E = E_max - E_min

# Hysteresis area
up_Rf, down_Rf = Rf[:n_up_pts], Rf[n_up_pts:]
up_theta, down_theta = theta[:n_up_pts], theta[n_up_pts:]
Rf_grid = np.linspace(min(min(up_Rf), min(down_Rf)), max(max(up_Rf), max(down_Rf)), 100)
up_i = np.interp(Rf_grid, up_Rf, up_theta)
down_i = np.interp(Rf_grid, down_Rf, down_theta)
hyst_area = np.trapz(np.abs(up_i - down_i), Rf_grid)

print(f'\n=== SUMMARY ===')
print(f'Initial: Rf={Rf[0]:.4f} theta={theta[0]:.1f}°')
print(f'Maximum: Rf={Rf[n_up]:.4f} theta={theta[n_up]:.1f}°')
print(f'Final: Rf={Rf[-1]:.4f} theta={theta[-1]:.1f}°')
print(f'Hysteresis Rf: {abs(Rf[0]-Rf[-1]):.4f}, theta: {abs(theta[0]-theta[-1]):.1f}°')
print(f'Hysteresis area: {hyst_area:.4f} deg*R')
print(f'W_pressure = {W_pressure:.4f}, delta_E = {delta_E:.4f}, W/delta_E = {W_pressure/delta_E:.3f}')

if hyst_area > 0.5:
    print('\n*** SIGNIFICANT HYSTERESIS ***')
else:
    print('\nHysteresis is small')

print('\nSaved: hysteresis_with_impurities.pdf')
