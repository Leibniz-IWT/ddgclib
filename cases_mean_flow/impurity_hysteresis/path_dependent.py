#!/usr/bin/env python3
"""Path-dependent hysteresis: FEW steps per volume, reuse previous mesh."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10})
import sys, os, types, pickle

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
from ddgclib._bubble import remesh

class StrongField:
    """Impurity field: Gaussians in cos(theta)."""
    def __init__(self, R, n_imp=50, dcos=0.30, sigma=None, seed=42):
        np.random.seed(seed)
        self.sigma = sigma if sigma is not None else R / 30
        self.gamma = 1.0
        self.baseline_cos = np.cos(np.radians(45))
        r = np.random.uniform(0.3, 1.2, n_imp) * R
        phi = np.random.uniform(0, 2*np.pi, n_imp)
        self.x = r * np.cos(phi); self.y = r * np.sin(phi)
        self.amp = np.random.choice([-dcos, dcos], n_imp)
        self.n = n_imp

    def cos_at(self, x, y):
        c = self.baseline_cos
        for i in range(self.n):
            d2 = (x-self.x[i])**2 + (y-self.y[i])**2
            c += self.amp[i] * np.exp(-d2 / (2*self.sigma**2))
        return np.clip(c, -1, 1)

def young_force_imp(bV, gamma, field):
    """Young force with spatially varying cos(theta)."""
    order = sorted(bV, key=lambda v: np.arctan2(v.x_a[1], v.x_a[0]))
    F = {v: np.zeros(3) for v in order}
    n = len(order)
    if n < 3:
        return F
    R_cl = np.mean([np.hypot(v.x_a[0], v.x_a[1]) for v in order])
    arc = 2 * np.pi * R_cl / n
    for i, v in enumerate(order):
        cos_t = field.cos_at(v.x_a[0], v.x_a[1])
        r = max(np.hypot(v.x_a[0], v.x_a[1]), 1e-10)
        rh = np.array([v.x_a[0]/r, v.x_a[1]/r, 0.0])
        F[v] = gamma * cos_t * (arc / 2) * rh
    return F

def forces_imp(HC, bV, params, field):
    gamma = params['gamma']; rho = params['density']; g = params['gravity']
    volume, area, _ = triangle_prism_volume(HC)
    if volume <= 0:
        return None, 0.0, {}
    p_apex = params['targetPressure'] * (params['targetVol']/max(volume,1e-10))**5.0
    z_top = max(v.x_a[2] for v in HC.V)
    young = young_force_imp(bV, gamma, field)
    fd = {}; maxF = 0.0
    for v in HC.V:
        f = -gamma * hndA_i(v, HC=HC)[0]
        for vn1 in v.nn:
            for vn2 in v.nn:
                if vn2 not in vn1.nn: continue
                tA = 0.5 * cross_prod(vn1.x_a - v.x_a, vn2.x_a - v.x_a)
                c = (v.x_a + vn1.x_a + vn2.x_a) / 3.0
                if sum(tA[:3]*c[:3]) < 0: tA = -tA
                f += tA * (p_apex + rho*g*(z_top - c[2])) / 6.0
        if v in bV:
            f = f + young[v]
            f[2] = 0.0
        maxF = max(maxF, float(np.linalg.norm(f)))
        fd[v.x] = f
    return fd, maxF, dict(volume=volume, area=area, p_apex=p_apex)

def few_step_relax(HC, bV, params, field, n_relax, stepSize, maxMove):
    """Take only a FEW relaxation steps (path-dependent)."""
    forcePrev = {}
    for step in range(n_relax):
        fd, maxF, diag = forces_imp(HC, bV, params, field)
        if fd is None: break
        for v in list(HC.V):
            if v.x not in fd: continue
            F = fd[v.x]
            if v.x in forcePrev:
                d = stepSize * (1.5*F - 0.5*forcePrev[v.x])
            else:
                d = stepSize * F
            nd = float(np.linalg.norm(d))
            if nd > maxMove: d *= maxMove / nd
            xn = tuple(v.x_a + d)
            if v in bV:
                xn = (xn[0], xn[1], 0.0)
            forcePrev[xn] = F
            if v in bV:
                bV.remove(v); HC.V.move(v, xn); bV.add(v)
            else:
                HC.V.move(v, xn)
    # Light remesh to keep mesh valid
    remesh(HC, 0.02, 0.14, bV)
    for v in list(HC.V):
        if abs(v.x_a[2]) < 1e-9 * max(1.0, max(w.x_a[2] for w in HC.V)):
            bV.add(v)
        elif abs(v.x_a[2]) > 1e-6:
            bV.discard(v)
    return mesh_statistics(HC, bV), contact_angle(HC, bV)

# ============== MAIN ==============
print('='*60)
print('PATH-DEPENDENT HYSTERESIS (few steps, reuse mesh)')
print('='*60)

Bo = 0.4; theta_e = np.radians(45); RadTop = 1.0
gamma = 1.0; g = 1.0; rho = Bo*gamma/g/RadTop**2
V0 = spherical_cap_volume(RadTop, theta_e)

# Strong impurities: sigma = R/30, Delta cos = 0.30 (~ +/-20 deg)
field = StrongField(0.7, n_imp=50, dcos=0.30, sigma=0.7/30, seed=42)
print(f'Impurities: {field.n}, sigma={field.sigma:.4f}, dcos={field.amp[0]:.2f}')

params = dict(contactAng=theta_e, gamma=gamma, gravity=g,
              density=rho, targetVol=V0,
              targetPressure=2*gamma/RadTop, polytropic=5.0)

# KEY PARAMETERS FOR PATH DEPENDENCE
# maxMove per step, and only n_relax steps per volume point
maxMove = 0.002    # << sigma = 0.023
stepSize = 0.02
n_relax = 5        # FEW steps -> total displacement ~ 5*0.002 = 0.01 < sigma

print(f'\nmaxMove={maxMove}, n_relax={n_relax}, total disp/vol step={n_relax*maxMove:.4f}')
print(f'  sigma={field.sigma:.4f}, so total disp is {n_relax*maxMove/field.sigma:.0%} of sigma')
print(f'  -> contact line CANNOT jump over impurities')

# Volume cycle with MANY small steps
n_vol = 40   # many volume steps so the path is smooth
V_up = np.linspace(V0, 2*V0, n_vol//2)
V_down = np.linspace(2*V0, V0, n_vol//2)
V_cycle = np.concatenate([V_up, V_down[1:]])

print(f'\nCycle: {len(V_cycle)} volume points ({n_vol//2} up + {n_vol//2-1} down)')

# Build initial mesh ONCE, then evolve it
HC, bV, tris = cap_mesh(RadTop, theta_e, target_edge=0.06)
print(f'Initial mesh: {mesh_statistics(HC, bV)["n_vertices"]} vertices, {len(bV)} on contact line')

results = []
for i, V_t in enumerate(V_cycle):
    RadTop_eff = RadTop * (V_t / V0)**(1/3)
    params['targetVol'] = V_t
    params['targetPressure'] = 2*gamma/RadTop_eff
    
    # Take only a few steps (DO NOT iterate to convergence)
    stats, theta_m = few_step_relax(HC, bV, params, field, n_relax, stepSize, maxMove)
    
    results.append(dict(V_ratio=V_t/V0, RadFoot=stats['RadFoot'],
                        contactAng=np.degrees(theta_m),
                        volume=stats['volume'], area=stats['area'],
                        pressure=params['targetPressure']))
    
    if (i+1) % 10 == 0 or i == 0 or i == len(V_cycle)-1:
        ph = 'up' if i < n_vol//2 else 'dn'
        r = results[-1]
        print(f'  {i+1:3d}({ph}): V/V0={r["V_ratio"]:.3f} Rf={r["RadFoot"]:.4f} '
              f'theta={r["contactAng"]:.1f}')

# Extract
V_ratio = np.array([r['V_ratio'] for r in results])
Rf = np.array([r['RadFoot'] for r in results])
theta = np.array([r['contactAng'] for r in results])
pressure = np.array([r['pressure'] for r in results])
volume = np.array([r['volume'] for r in results])

n_up = len(V_up)

# Hysteresis analysis
up_Rf, dn_Rf = Rf[:n_up], Rf[n_up:]
up_th, dn_th = theta[:n_up], theta[n_up:]

# Interpolate for loop area
Rf_grid = np.linspace(max(min(up_Rf),min(dn_Rf)), min(max(up_Rf),max(dn_Rf)), 200)
u_i = np.interp(Rf_grid, up_Rf, up_th)
d_i = np.interp(Rf_grid, dn_Rf[::-1], dn_th[::-1])
hyst_area = np.trapz(np.abs(u_i - d_i), Rf_grid)
max_diff = np.max(np.abs(u_i - d_i)) if len(u_i) > 0 else 0

# Advancing / receding angles
theta_a = np.max(up_th)   # advancing (max during increasing V)
theta_r = np.min(dn_th)   # receding (min during decreasing V)
delta_theta = theta_a - theta_r

# P-V loop area (dissipated work)
W_loop = np.trapz(pressure[:n_up], volume[:n_up]) - np.trapz(pressure[n_up:], volume[n_up:])

print(f'\n{"="*60}')
print(f'RESULTS')
print(f'{"="*60}')
print(f'Advancing angle:  theta_a = {theta_a:.2f} deg')
print(f'Receding angle:   theta_r = {theta_r:.2f} deg')
print(f'Hysteresis:       Delta theta = {delta_theta:.2f} deg')
print(f'Max theta diff (up vs down): {max_diff:.2f} deg')
print(f'Hysteresis loop area: {hyst_area:.4f} deg*R')
print(f'P-V loop work: {W_loop:.5f}')
print(f'  Initial: Rf={Rf[0]:.4f}, theta={theta[0]:.1f}')
print(f'  Max V:  Rf={Rf[n_up]:.4f}, theta={theta[n_up]:.1f}')
print(f'  Final:  Rf={Rf[-1]:.4f}, theta={theta[-1]:.1f}')

if hyst_area > 0.5:
    print(f'\n*** SIGNIFICANT HYSTERESIS (area={hyst_area:.3f}) ***')
elif hyst_area > 0.05:
    print(f'\n*** MEASURABLE HYSTERESIS (area={hyst_area:.3f}) ***')
else:
    print(f'\nHysteresis small: area={hyst_area:.4f}')

# ============== PLOTS ==============
fig, axes = plt.subplots(2, 2, figsize=(8, 6))

# (a) theta vs Rf -- THE hysteresis loop
ax = axes[0,0]
ax.plot(up_Rf, up_th, 'b-o', ms=3, lw=1.0, label='advancing', alpha=0.7)
ax.plot(dn_Rf, dn_th, 'r-^', ms=3, lw=1.0, label='receding', alpha=0.7)
ax.set_xlabel('Rf / R'); ax.set_ylabel('theta [deg]')
ax.set_title(f'(a) Hysteresis loop (area={hyst_area:.3f})')
ax.legend(); ax.grid(alpha=0.3)

# (b) Rf vs V/V0
ax = axes[0,1]
ax.plot(V_ratio[:n_up], Rf[:n_up], 'b-o', ms=3, lw=1.0, label='increasing V')
ax.plot(V_ratio[n_up:], Rf[n_up:], 'r-^', ms=3, lw=1.0, label='decreasing V')
ax.set_xlabel('V / V0'); ax.set_ylabel('Rf / R')
ax.set_title('(b) Contact radius')
ax.legend(); ax.grid(alpha=0.3)

# (c) P-V diagram
ax = axes[1,0]
ax.plot(volume[:n_up], pressure[:n_up], 'b-o', ms=3, lw=1.0, label='increasing')
ax.plot(volume[n_up:], pressure[n_up:], 'r-^', ms=3, lw=1.0, label='decreasing')
ax.set_xlabel('V'); ax.set_ylabel('p')
ax.set_title(f'(c) P-V diagram (loop work={W_loop:.4f})')
ax.legend(); ax.grid(alpha=0.3)

# (d) theta vs V/V0
ax = axes[1,1]
ax.plot(V_ratio[:n_up], theta[:n_up], 'b-o', ms=3, lw=1.0, label='advancing')
ax.plot(V_ratio[n_up:], theta[n_up:], 'r-^', ms=3, lw=1.0, label='receding')
ax.axhline(45, c='k', ls='--', lw=0.8, label='theta_e')
ax.set_xlabel('V / V0'); ax.set_ylabel('theta [deg]')
ax.set_title('(d) Contact angle')
ax.legend(); ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('path_dependent_hysteresis.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)
print('\nSaved: path_dependent_hysteresis.pdf')

# Save data
with open('hysteresis_data.pkl', 'wb') as f:
    pickle.dump(dict(results=results, hyst_area=hyst_area,
                     theta_a=theta_a, theta_r=theta_r,
                     delta_theta=delta_theta, W_loop=W_loop), f)
print('Saved: hysteresis_data.pkl')
