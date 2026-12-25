#!/usr/bin/env python3
"""Hysteresis with STRONG, SHARP impurities that should create barriers."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10})  # No usetex to avoid latex issues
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
from ddgclib._curvatures_heron import hndA_i
from ddgclib.geometry._volume import triangle_prism_volume, cross_prod
from ddgclib.operators.free_surface import facet_area_gradient

class StrongImpurityField:
    """Strong, sharp impurities with explicit force calculation."""
    def __init__(self, R_drop, n_imp=50, theta_low=30, theta_high=60, sigma=None, seed=42):
        np.random.seed(seed)
        self.sigma = sigma if sigma is not None else R_drop / 30  # SHARPER
        self.baseline_theta = np.radians(45)
        self.baseline_cos = np.cos(self.baseline_theta)
        self.gamma = 1.0
        
        # Fewer but STRONGER impurities
        self.n_imp = n_imp
        # Positions in a ring around expected contact line
        r_imp = np.random.uniform(0.5, 0.9, n_imp) * R_drop
        phi_imp = np.random.uniform(0, 2*np.pi, n_imp)
        self.x_imp = r_imp * np.cos(phi_imp)
        self.y_imp = r_imp * np.sin(phi_imp)
        
        # STRONG amplitudes: 30° to 60°
        cos_low = np.cos(np.radians(theta_low))
        cos_high = np.cos(np.radians(theta_high))
        self.amp_low = cos_low - self.baseline_cos   # ~+0.16
        self.amp_high = cos_high - self.baseline_cos  # ~-0.16
        
        self.amps = np.where(np.random.random(n_imp) < 0.5, self.amp_low, self.amp_high)
        
        print(f'Created {n_imp} STRONG impurities')
        print(f'  sigma = {self.sigma:.5f}')
        print(f'  theta range: {theta_low}° to {theta_high}°')
        print(f'  cos amp: {self.amp_low:.4f} / {self.amp_high:.4f}')
    
    def cos_theta_at(self, x, y):
        cos_t = self.baseline_cos
        for i in range(self.n_imp):
            r2 = (x - self.x_imp[i])**2 + (y - self.y_imp[i])**2
            cos_t += self.amps[i] * np.exp(-r2 / (2 * self.sigma**2))
        return np.clip(cos_t, -1, 1)
    
    def theta_at(self, x, y):
        return np.arccos(self.cos_theta_at(x, y))
    
    def young_force_at(self, x, y, arc_length):
        """Young force with spatially-varying contact angle."""
        cos_t = self.cos_theta_at(x, y)
        # Radial direction
        r = np.hypot(x, y)
        if r < 1e-10:
            return np.zeros(3), cos_t
        rh = np.array([x/r, y/r, 0.0])
        F_mag = self.gamma * cos_t * (arc_length / 2)
        return F_mag * rh, cos_t

# ============== YOUNG FORCE WITH IMPURITIES ==============
def young_force_imp_strong(bV, gamma, imp_field):
    """Young force with strong impurities."""
    order = sorted(bV, key=lambda v: np.arctan2(v.x_a[1], v.x_a[0]))
    F = {v: np.zeros(3) for v in order}
    n = len(order)
    if n < 3:
        return F, []
    
    R_cl = np.mean([np.hypot(v.x_a[0], v.x_a[1]) for v in order])
    arc_length = 2 * np.pi * R_cl / n
    
    cos_vals = []
    for i, v in enumerate(order):
        F_imp, cos_t = imp_field.young_force_at(v.x_a[0], v.x_a[1], arc_length)
        F[v] = F_imp
        cos_vals.append(cos_t)
    
    return F, cos_vals

def drop_forces_imp_strong(HC, bV, params, imp_field):
    """Forces with strong impurity Young force."""
    gamma = params['gamma']
    rho = params['density']
    g = params['gravity']
    
    volume, area, _ = triangle_prism_volume(HC)
    if volume <= 0:
        return None, 0.0, {}
    
    p_apex = params['targetPressure'] * (params['targetVol'] / max(volume, 1e-10)) ** params.get('polytropic', 5.0)
    z_top = max(v.x_a[2] for v in HC.V)
    
    young, cos_vals = young_force_imp_strong(bV, gamma, imp_field)
    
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
    
    return forceDict, maxForce, dict(volume=volume, area=area, p_apex=p_apex, z_top=z_top, 
                                     maxForce=maxForce, cos_range=[min(cos_vals), max(cos_vals)])

def relax_imp_strong(HC, bV, params, imp_field, nSteps, stepSize, maxMove, tol=None):
    """Relaxation with strong impurities."""
    from ddgclib._bubble import remesh
    forcePrev = {}
    for step in range(1, int(nSteps) + 1):
        remesh(HC, 0.02, 0.12, bV)
        for v in list(HC.V):
            if abs(v.x_a[2]) < 1e-9 * max(1.0, max(w.x_a[2] for w in HC.V)):
                bV.add(v)
            elif abs(v.x_a[2]) > 1e-6:
                bV.discard(v)
        
        forceDict, maxForce, diag = drop_forces_imp_strong(HC, bV, params, imp_field)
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

# ============== MAIN ==============
print('='*60)
print('Hysteresis with STRONG, SHARP Impurities')
print('='*60)

Bo = 0.4
theta_e_deg = 45
theta_e = np.radians(theta_e_deg)
RadTop = 1.0
gamma = 1.0
g = 1.0
rho = Bo * gamma / g / RadTop**2
V0 = spherical_cap_volume(RadTop, theta_e)

# STRONG impurities: sigma = R/30 (sharper), theta 30° to 60° (stronger)
imp_field = StrongImpurityField(0.7, n_imp=50, theta_low=30, theta_high=60, 
                                 sigma=0.7/30, seed=42)

params = dict(contactAng=theta_e, gamma=gamma, gravity=g,
              density=rho, targetVol=V0,
              targetPressure=2*gamma/RadTop, polytropic=5.0)

# Test: sample cos(theta) around contact line
R_cl = 0.7
n_test = 100
theta_test = np.linspace(0, 2*np.pi, n_test)
cos_test = [imp_field.cos_theta_at(R_cl*np.cos(t), R_cl*np.sin(t)) for t in theta_test]
print(f'\nAt R={R_cl}:')
print(f'  cos(θ) range: [{min(cos_test):.4f}, {max(cos_test):.4f}]')
print(f'  θ range: [{np.degrees(np.arccos(max(cos_test))):.1f}°, {np.degrees(np.arccos(min(cos_test))):.1f}°]')

# Hysteresis cycle
n_up = 8
n_down = 8
V_up = np.linspace(V0, 2*V0, n_up)
V_down = np.linspace(2*V0, V0, n_down)
V_cycle = np.concatenate([V_up, V_down[1:]])

# Small step size - smaller than sigma
maxMove = imp_field.sigma / 3  # ~0.008
stepSize = 0.02
nSteps = 400

print(f'\nSimulation: maxMove={maxMove:.5f}, stepSize={stepSize}, nSteps={nSteps}')
print(f'Cycle: {len(V_cycle)} points')

results = []
for i, V_target in enumerate(V_cycle):
    RadTop_eff = RadTop * (V_target / V0) ** (1.0/3.0)
    params_i = params.copy()
    params_i['targetVol'] = V_target
    params_i['targetPressure'] = 2*gamma/RadTop_eff
    HC, bV, tris = cap_mesh(RadTop_eff, theta_e, target_edge=0.08)
    stats, theta_meas = relax_imp_strong(HC, bV, params_i, imp_field, nSteps, stepSize, maxMove, tol=1e-3)
    results.append(dict(
        V_ratio=V_target/V0, RadFoot=stats['RadFoot'],
        contactAng=np.degrees(theta_meas)
    ))
    if (i+1) % 2 == 0 or i == 0:
        phase = 'up' if i < n_up else 'down'
        r = results[-1]
        print(f'  {i+1:3d} ({phase:4s}): V/V0={r["V_ratio"]:.3f} Rf={r["RadFoot"]:.4f} theta={r["contactAng"]:.1f}°')

# Analyze hysteresis
V_ratio = np.array([r['V_ratio'] for r in results])
Rf = np.array([r['RadFoot'] for r in results])
theta = np.array([r['contactAng'] for r in results])

n_up_pts = len(V_up)
up_Rf, down_Rf = Rf[:n_up_pts], Rf[n_up_pts:]
up_theta, down_theta = theta[:n_up_pts], theta[n_up_pts:]

# Interpolate for hysteresis area
Rf_grid = np.linspace(min(min(up_Rf), min(down_Rf)), max(max(up_Rf), max(down_Rf)), 100)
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
    print('\n*** SIGNIFICANT HYSTERESIS OBSERVED ***')
elif hyst_area > 0.1:
    print('\n*** MODERATE HYSTERESIS ***')
else:
    print(f'\nHysteresis area {hyst_area:.4f} - still small')

# Plot
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))

ax = axes[0]
ax.plot(Rf[:n_up_pts], theta[:n_up_pts], 'bo-', ms=4, lw=1.2, label='increasing V', alpha=0.7)
ax.plot(Rf[n_up_pts:], theta[n_up_pts:], 'ro-', ms=4, lw=1.2, label='decreasing V', alpha=0.7)
ax.set_xlabel('Rf/R'); ax.set_ylabel('theta [deg]')
ax.set_title(f'Hysteresis (sigma={imp_field.sigma:.4f})')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(V_ratio, Rf, 'go-', ms=4, lw=1.2)
ax.set_xlabel('V/V0'); ax.set_ylabel('Rf/R')
ax.set_title('Rf vs Volume')
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('hysteresis_strong.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

# Plot energy landscape
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.plot(np.degrees(theta_test), np.degrees(np.arccos(cos_test)), 'b-', lw=1.5)
ax.axhline(45, c='k', ls='--', lw=1.0, label='baseline')
ax.set_xlabel('azimuthal angle [deg]')
ax.set_ylabel('theta_local [deg]')
ax.set_title(f'Energy landscape at R={R_cl}')
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('landscape_strong.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)

print('\nSaved: hysteresis_strong.pdf, landscape_strong.pdf')
