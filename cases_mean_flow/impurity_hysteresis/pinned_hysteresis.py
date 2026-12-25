#!/usr/bin/env python3
"""Hysteresis with EXPLICIT PINNING for a parallelogram loop."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
plt.rcParams.update({'font.size': 10})
import sys, os, types, pickle

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')
sys.path.insert(0, '/agent/cases_mean_flow/spreading_drop')

import ddgclib
_fsp = os.path.join(os.path.dirname(ddgclib.__file__), 'operators', 'free_surface.py')
with open(_fsp) as f: _fc = compile(f.read(), _fsp, 'exec')
_fm = types.ModuleType('ddgclib.operators.free_surface'); _fm.__file__ = _fsp
exec(_fc, _fm.__dict__)
sys.modules['ddgclib.operators'] = types.ModuleType('ddgclib.operators')
sys.modules['ddgclib.operators.free_surface'] = _fm

from axisymmetric import sessile_profile, spherical_cap_volume
from mesh import cap_mesh, edge_statistics, mesh_statistics
from forces import contact_angle
from ddgclib._curvatures_heron import hndA_i
from ddgclib.geometry._volume import triangle_prism_volume, cross_prod
from ddgclib.operators.free_surface import facet_area_gradient
from ddgclib._bubble import remesh

class ImpurityField3D:
    """Gaussian impurity field for 3D visualization and force calc."""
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

    def theta_at(self, x, y):
        return np.degrees(np.arccos(self.cos_at(x, y)))

def compute_pinned_forces(HC, bV, params, field, F_pin):
    """Forces with EXPLICIT PINNING: contact line doesn't move below F_pin."""
    gamma = params['gamma']; rho = params['density']; g = params['gravity']
    volume, area, _ = triangle_prism_volume(HC)
    if volume <= 0:
        return None, 0.0, {}
    p_apex = params['targetPressure'] * (params['targetVol']/max(volume,1e-10))**5.0
    z_top = max(v.x_a[2] for v in HC.V)
    
    fd = {}; maxF = 0.0; n_pinned = 0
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
            # Young force with local impurity
            cos_t = field.cos_at(v.x_a[0], v.x_a[1])
            r = max(np.hypot(v.x_a[0], v.x_a[1]), 1e-10)
            rh = np.array([v.x_a[0]/r, v.x_a[1]/r, 0.0])
            n_cl = len(bV)
            arc = 2 * np.pi * r / n_cl
            young = gamma * cos_t * (arc / 2) * rh
            f = f + young
            f[2] = 0.0
            
            # PINNING: if in-plane force < F_pin, don't move this vertex
            f_inplane = np.hypot(f[0], f[1])
            if f_inplane < F_pin:
                f[0] = 0.0; f[1] = 0.0
                n_pinned += 1
        
        maxF = max(maxF, float(np.linalg.norm(f)))
        fd[v.x] = f
    
    return fd, maxF, dict(volume=volume, area=area, p_apex=p_apex, n_pinned=n_pinned)

def relax_pinned(HC, bV, params, field, F_pin, nSteps, stepSize, maxMove):
    """Relaxation with pinning."""
    forcePrev = {}
    for step in range(nSteps):
        fd, maxF, diag = compute_pinned_forces(HC, bV, params, field, F_pin)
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
            if v in bV: xn = (xn[0], xn[1], 0.0)
            forcePrev[xn] = F
            if v in bV:
                bV.remove(v); HC.V.move(v, xn); bV.add(v)
            else:
                HC.V.move(v, xn)
    remesh(HC, 0.02, 0.14, bV)
    for v in list(HC.V):
        if abs(v.x_a[2]) < 1e-9 * max(1.0, max(w.x_a[2] for w in HC.V)):
            bV.add(v)
        elif abs(v.x_a[2]) > 1e-6:
            bV.discard(v)
    return mesh_statistics(HC, bV), contact_angle(HC, bV)

# ============== MAIN ==============
print('='*60)
print('PINNED HYSTERESIS (parallelogram loop)')
print('='*60)

Bo = 0.4; theta_e = np.radians(45); RadTop = 1.0
gamma = 1.0; g = 1.0; rho = Bo*gamma/g/RadTop**2
V0 = spherical_cap_volume(RadTop, theta_e)

field = ImpurityField3D(0.7, n_imp=50, dcos=0.30, sigma=0.7/30, seed=42)

# PINNING FORCE: must exceed impurity barrier force
# F_barrier = gamma * sigma * dcos ~ 1 * 0.023 * 0.30 ~ 0.007
F_pin = 0.005  # Just below barrier force

params = dict(contactAng=theta_e, gamma=gamma, gravity=g,
              density=rho, targetVol=V0,
              targetPressure=2*gamma/RadTop, polytropic=5.0)

maxMove = 0.002; stepSize = 0.02; n_relax = 8

print(f'Impurities: {field.n}, sigma={field.sigma:.4f}')
print(f'Pinning force F_pin = {F_pin}')
print(f'maxMove={maxMove}, n_relax={n_relax}')

# Volume cycle with MANY steps
n_vol = 40
V_up = np.linspace(V0, 2*V0, n_vol//2)
V_down = np.linspace(2*V0, V0, n_vol//2)
V_cycle = np.concatenate([V_up, V_down[1:]])

# Build initial mesh ONCE
HC, bV, tris = cap_mesh(RadTop, theta_e, target_edge=0.06)
print(f'Mesh: {mesh_statistics(HC, bV)["n_vertices"]} vertices, {len(bV)} on contact line')

results = []
for i, V_t in enumerate(V_cycle):
    RadTop_eff = RadTop * (V_t / V0)**(1/3)
    params['targetVol'] = V_t
    params['targetPressure'] = 2*gamma/RadTop_eff
    
    stats, theta_m = relax_pinned(HC, bV, params, field, F_pin, n_relax, stepSize, maxMove)
    
    results.append(dict(V_ratio=V_t/V0, RadFoot=stats['RadFoot'],
                        contactAng=np.degrees(theta_m),
                        volume=stats['volume'], area=stats['area'],
                        pressure=params['targetPressure']))
    
    if (i+1) % 10 == 0 or i == 0 or i == len(V_cycle)-1:
        ph = 'up' if i < n_vol//2 else 'dn'
        r = results[-1]
        print(f'  {i+1:3d}({ph}): V/V0={r["V_ratio"]:.3f} Rf={r["RadFoot"]:.4f} '
              f'theta={r["contactAng"]:.1f}')

V_ratio = np.array([r['V_ratio'] for r in results])
Rf = np.array([r['RadFoot'] for r in results])
theta = np.array([r['contactAng'] for r in results])
pressure = np.array([r['pressure'] for r in results])
volume = np.array([r['volume'] for r in results])
n_up = len(V_up)

# Analysis
up_Rf, dn_Rf = Rf[:n_up], Rf[n_up:]
up_th, dn_th = theta[:n_up], theta[n_up:]
theta_a = np.max(up_th); theta_r = np.min(dn_th)
delta_theta = theta_a - theta_r
Rf_grid = np.linspace(max(min(up_Rf),min(dn_Rf)), min(max(up_Rf),max(dn_Rf)), 200)
u_i = np.interp(Rf_grid, up_Rf, up_th)
d_i = np.interp(Rf_grid, dn_Rf[::-1], dn_th[::-1])
hyst_area = np.trapz(np.abs(u_i - d_i), Rf_grid)
W_loop = np.trapz(pressure[:n_up], volume[:n_up]) - np.trapz(pressure[n_up:], volume[n_up:])

print(f'\n{"="*60}')
print(f'RESULTS')
print(f'{"="*60}')
print(f'theta_a = {theta_a:.2f}, theta_r = {theta_r:.2f}, Delta theta = {delta_theta:.2f}')
print(f'Hysteresis loop area: {hyst_area:.4f}')
print(f'P-V loop work: {W_loop:.5f}')
print(f'Rf range up: {up_Rf.min():.4f} - {up_Rf.max():.4f}')
print(f'Rf range dn: {dn_Rf.min():.4f} - {dn_Rf.max():.4f}')

# Check if Rf is nearly constant (parallelogram)
rf_var_up = np.std(up_Rf); rf_var_dn = np.std(dn_Rf)
print(f'Rf std dev: up={rf_var_up:.5f}, dn={rf_var_dn:.5f}')
if rf_var_up < 0.005 and rf_var_dn < 0.005:
    print('  -> Rf nearly constant: PARALLELOGRAM-like behavior')

# ============== PLOTS ==============
fig, axes = plt.subplots(2, 2, figsize=(8, 6))

# (a) theta vs Rf -- parallelogram?
ax = axes[0,0]
ax.plot(up_Rf, up_th, 'b-o', ms=4, lw=1.2, label='advancing', alpha=0.7)
ax.plot(dn_Rf, dn_th, 'r-^', ms=4, lw=1.2, label='receding', alpha=0.7)
ax.set_xlabel('Rf / R'); ax.set_ylabel('theta [deg]')
ax.set_title(f'(a) Hysteresis (dtheta={delta_theta:.1f})')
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
ax.plot(volume[:n_up], pressure[:n_up], 'b-o', ms=3, lw=1.0)
ax.plot(volume[n_up:], pressure[n_up:], 'r-^', ms=3, lw=1.0)
ax.set_xlabel('V'); ax.set_ylabel('p')
ax.set_title(f'(c) P-V (work={W_loop:.4f})')
ax.grid(alpha=0.3)

# (d) theta vs V/V0
ax = axes[1,1]
ax.plot(V_ratio[:n_up], theta[:n_up], 'b-o', ms=3, lw=1.0, label='advancing')
ax.plot(V_ratio[n_up:], theta[n_up:], 'r-^', ms=3, lw=1.0, label='receding')
ax.axhline(45, c='k', ls='--', lw=0.8, label='theta_e')
ax.set_xlabel('V / V0'); ax.set_ylabel('theta [deg]')
ax.set_title('(d) Contact angle')
ax.legend(); ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig('pinned_hysteresis.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)
print('\nSaved: pinned_hysteresis.pdf')

# ============== 3D VISUALIZATION ==============
print('\nCreating 3D visualization...')

fig = plt.figure(figsize=(10, 4))

# Panel 1: impurity landscape (top view)
ax1 = fig.add_subplot(121)
# Create a grid of the impurity field
n_grid = 100
x_grid = np.linspace(-0.9, 0.9, n_grid)
y_grid = np.linspace(-0.9, 0.9, n_grid)
X, Y = np.meshgrid(x_grid, y_grid)
theta_landscape = np.zeros_like(X)
for i in range(n_grid):
    for j in range(n_grid):
        theta_landscape[i,j] = field.theta_at(X[i,j], Y[i,j])

im = ax1.contourf(X, Y, theta_landscape, levels=20, cmap='RdYlBu_r')
plt.colorbar(im, ax=ax1, label='theta_local [deg]')

# Plot contact line positions
for i, r in enumerate(results):
    if i % 5 == 0:
        ph = 'up' if i < n_up else 'dn'
        color = 'blue' if ph == 'up' else 'red'
        # Draw circle at contact radius
        theta_circle = np.linspace(0, 2*np.pi, 50)
        ax1.plot(r['RadFoot']*np.cos(theta_circle), 
                r['RadFoot']*np.sin(theta_circle),
                color=color, lw=0.8, alpha=0.4)

ax1.set_xlabel('x / R'); ax1.set_ylabel('y / R')
ax1.set_title('Impurity landscape + contact line')
ax1.set_aspect('equal')

# Panel 2: 3D surface plot
ax2 = fig.add_subplot(122, projection='3d')
# Plot the impurity "height" as theta_local
ax2.plot_surface(X, Y, theta_landscape, cmap='RdYlBu_r', alpha=0.6,
                 rstride=4, cstride=4)

# Plot the contact line in 3D (at theta_local height)
for i, r in enumerate(results):
    if i % 8 == 0:
        ph = 'up' if i < n_up else 'dn'
        color = 'blue' if ph == 'up' else 'red'
        theta_circle = np.linspace(0, 2*np.pi, 50)
        # Get theta_local at each contact line point
        cl_theta = [field.theta_at(r['RadFoot']*np.cos(t), 
                                   r['RadFoot']*np.sin(t)) for t in theta_circle]
        ax2.plot(r['RadFoot']*np.cos(theta_circle),
                r['RadFoot']*np.sin(theta_circle),
                cl_theta, color=color, lw=2, alpha=0.7)

ax2.set_xlabel('x / R'); ax2.set_ylabel('y / R'); ax2.set_zlabel('theta [deg]')
ax2.set_title('Contact line on impurity landscape')

fig.tight_layout()
fig.savefig('impurity_3d.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: impurity_3d.pdf')

# Save data
with open('pinned_hysteresis_data.pkl', 'wb') as f:
    pickle.dump(dict(results=results, hyst_area=hyst_area,
                     theta_a=theta_a, theta_r=theta_r,
                     delta_theta=delta_theta, W_loop=W_loop), f)
print('Saved: pinned_hysteresis_data.pkl')
