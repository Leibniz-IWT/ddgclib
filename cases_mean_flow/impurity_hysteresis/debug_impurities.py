#!/usr/bin/env python3
"""Debug: verify impurities create energy barriers."""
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

print('=== DEBUG: Impurity Energy Landscape ===\n')

# Create impurity field
gamma = 1.0
theta_e_deg = 45
imp_field = create_random_impurities(theta_e_deg, 0.7, density=100, 
                                      theta_low=40, theta_high=50, seed=42)

print(f'Impurities: {len(imp_field.impurities)}')
print(f'Sigma: {imp_field.sigma:.5f}')
print(f'Baseline cos(θ): {imp_field.baseline_cos:.4f}')

# Sample cos(θ) along a radial line
x_vals = np.linspace(0.5, 0.9, 200)
y_fixed = 0.0
cos_vals = [imp_field.cos_theta_at(x, y_fixed) for x in x_vals]
theta_vals = [np.degrees(imp_field.theta_at(x, y_fixed)) for x in x_vals]

# Find max/min
print(f'\nAlong y=0, x∈[0.5,0.9]:')
print(f'  cos(θ) range: [{min(cos_vals):.4f}, {max(cos_vals):.4f}]')
print(f'  θ range: [{min(theta_vals):.1f}°, {max(theta_vals):.1f}°]')

# Plot the energy landscape
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))

ax = axes[0]
ax.plot(x_vals, cos_vals, 'b-', lw=1.5)
ax.axhline(imp_field.baseline_cos, c='k', ls='--', lw=1.0, label='baseline')
ax.set_xlabel('x [R]')
ax.set_ylabel('cos(θ_local)')
ax.set_title('Spatial variation of cos(θ)')
ax.grid(alpha=0.3)

# Show impurity locations
for imp in imp_field.impurities:
    xi, yi, Ai = imp
    if abs(yi) < 0.1:  # near y=0
        ax.plot(xi, imp_field.cos_theta_at(xi, 0), 'r.', ms=8, alpha=0.5)
ax.legend(fontsize=8)

ax = axes[1]
ax.plot(x_vals, theta_vals, 'r-', lw=1.5)
ax.axhline(theta_e_deg, c='k', ls='--', lw=1.0, label='baseline')
ax.set_xlabel('x [R]')
ax.set_ylabel(r'$\theta_{local}$ [deg]')
ax.set_title('Local equilibrium contact angle')
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig('debug_landscape.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: debug_landscape.pdf')

# Now compute the Young force along the contact line
# F_Y = gamma * cos(θ_local) * dA_wet/dx
# The gradient dA_wet/dx points radially outward

print('\n=== Young Force Analysis ===')

# Create a circular contact line at R = 0.7
R_cl = 0.7
n_vertices = 64
theta_angles = np.linspace(0, 2*np.pi, n_vertices, endpoint=False)
contact_positions = [(R_cl * np.cos(t), R_cl * np.sin(t), 0.0) for t in theta_angles]

# Compute cos(θ) at each position
cos_at_cl = [imp_field.cos_theta_at(x, y) for x, y, z in contact_positions]
theta_at_cl = [np.degrees(np.arccos(c)) for c in cos_at_cl]

print(f'Contact line at R={R_cl}:')
print(f'  n vertices: {n_vertices}')
print(f'  cos(θ) range: [{min(cos_at_cl):.4f}, {max(cos_at_cl):.4f}]')
print(f'  θ range: [{min(theta_at_cl):.1f}°, {max(theta_at_cl):.1f}°]')
print(f'  cos(θ) std dev: {np.std(cos_at_cl):.4f}')

# Young force magnitude at each vertex (radial component only)
# F_radial = gamma * cos(θ_local) * (arc_length / 2)
arc_length = 2 * np.pi * R_cl / n_vertices
F_radial = [gamma * c * (arc_length / 2) for c in cos_at_cl]

print(f'\nYoung force (radial):')
print(f'  F range: [{min(F_radial):.5f}, {max(F_radial):.5f}]')
print(f'  F std dev: {np.std(F_radial):.5f}')
print(f'  arc_length per vertex: {arc_length:.5f}')

# The key question: does the force VARY significantly along the contact line?
# If std(F) is small compared to mean(F), impurities won't trap the contact line

mean_F = np.mean(np.abs(F_radial))
rel_variation = np.std(F_radial) / mean_F if mean_F > 0 else 0

print(f'\nRelative force variation: {rel_variation:.2%}')
if rel_variation < 0.05:
    print('  >> Force variation is SMALL - impurities too weak to trap')
elif rel_variation < 0.2:
    print('  >> Force variation is MODERATE')
else:
    print('  >> Force variation is LARGE - should see hysteresis')

# Plot force around the contact line
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.plot(np.degrees(theta_angles), F_radial, 'b.-', ms=4)
ax.axhline(gamma * imp_field.baseline_cos * (arc_length/2), c='k', ls='--', lw=1.0, label='baseline')
ax.set_xlabel('azimuthal angle [deg]')
ax.set_ylabel('F_radial')
ax.set_title(f'Young force around contact line (R={R_cl})')
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig('debug_force.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: debug_force.pdf')

# ANALYSIS: Why hysteresis might not appear
print('\n=== ANALYSIS: Why hysteresis might not appear ===')
print(f'1. Impurity spacing: {2*np.pi*R_cl/n_vertices:.4f} (arc length between vertices)')
print(f'   vs sigma: {imp_field.sigma:.4f}')
print(f'   Ratio: {(2*np.pi*R_cl/n_vertices)/imp_field.sigma:.1f}')
if (2*np.pi*R_cl/n_vertices) > imp_field.sigma * 2:
    print('   >> Vertices SPARSER than impurities - averaging effect')

print(f'\n2. Force variation std: {np.std(F_radial):.5f}')
print(f'   Typical force magnitude: {mean_F:.5f}')
print(f'   Ratio: {np.std(F_radial)/mean_F:.2%}')

print(f'\n3. Energy barrier height:')
delta_cos = max(cos_at_cl) - min(cos_at_cl)
print(f'   Δcos(θ) = {delta_cos:.4f}')
print(f'   ΔE_barrier ~ gamma * σ² * Δcos(θ) = {gamma * imp_field.sigma**2 * delta_cos:.6f}')
print(f'   This is the energy to move contact line by one sigma')

# What's needed for hysteresis?
print('\n=== What\'s needed for hysteresis? ===')
print('1. Force variation >> numerical tolerance (currently ~1e-3)')
print(f'   Current std(F): {np.std(F_radial):.5f}')
print(f'   Need std(F) >> 1e-3')

print('\n2. Impurities must be RESOLVED by the mesh')
print(f'   Current: {n_vertices} vertices on R={R_cl} circle')
print(f'   Need: vertices closer than sigma spacing')
print(f'   Required n_vertices > 2*π*R / σ = {2*np.pi*R_cl/imp_field.sigma:.0f}')

print('\n3. Stronger impurities (larger Δθ)')
print(f'   Current: 40° to 50° (Δcos = {delta_cos:.4f})')
print(f'   Try: 30° to 60° or larger')
