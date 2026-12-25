#!/usr/bin/env python3
"""Simple test: verify strong impurities create force variation."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10})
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

from axisymmetric import spherical_cap_volume
from mesh import cap_mesh, edge_statistics, mesh_statistics
from forces import contact_angle
from ddgclib.geometry._volume import triangle_prism_volume, cross_prod
from ddgclib._curvatures_heron import hndA_i
from ddgclib.operators.free_surface import facet_area_gradient

print('=== Strong Impurity Test ===')

# Create a circular contact line
R_cl = 0.7
n_vertices = 128  # Higher resolution
theta_angles = np.linspace(0, 2*np.pi, n_vertices, endpoint=False)

# Create impurities as delta-functions (very sharp)
n_imp = 30
np.random.seed(42)
imp_phi = np.random.uniform(0, 2*np.pi, n_imp)
imp_strength = np.random.choice([-1, 1], n_imp) * 0.2  # Strong: +/-0.2 in cos

print(f'Contact line: R={R_cl}, n={n_vertices}')
print(f'Impurities: {n_imp} at random azimuthal positions')
print(f'Strength: +/-0.2 in cos(theta)')

# Compute cos(theta) at each vertex position
def cos_at(phi):
    c = np.cos(np.radians(45))  # baseline
    for i in range(n_imp):
        dphi = phi - imp_phi[i]
        dphi = np.arctan2(np.sin(dphi), np.cos(dphi))  # wrap to [-pi, pi]
        c += imp_strength[i] * np.exp(-dphi**2 / (2 * (0.1)**2))  # Gaussian in angle
    return np.clip(c, -1, 1)

cos_vals = [cos_at(t) for t in theta_angles]
theta_vals = np.degrees(np.arccos(cos_vals))

print(f'\ncos(theta) range: [{min(cos_vals):.4f}, {max(cos_vals):.4f}]')
print(f'theta range: [{min(theta_vals):.1f}, {max(theta_vals):.1f}] deg')

# Plot the energy landscape
fig, ax = plt.subplots(figsize=(8.0, 3.0))
ax.plot(np.degrees(theta_angles), cos_vals, 'b-', lw=1.5)
ax.axhline(np.cos(np.radians(45)), c='k', ls='--', lw=1.0, label='baseline')
ax.set_xlabel('azimuthal angle [deg]')
ax.set_ylabel('cos(theta_local)')
ax.set_title('Energy landscape around contact line')
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('simple_landscape.pdf', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: simple_landscape.pdf')

# Now compute Young force at each vertex
gamma = 1.0
arc_length = 2 * np.pi * R_cl / n_vertices
F_radial = [gamma * c * (arc_length / 2) for c in cos_vals]

print(f'\nYoung force:')
print(f'  F range: [{min(F_radial):.5f}, {max(F_radial):.5f}]')
print(f'  std(F): {np.std(F_radial):.5f}')
print(f'  mean(|F|): {np.mean(np.abs(F_radial)):.5f}')
print(f'  Relative variation: {np.std(F_radial)/np.mean(np.abs(F_radial)):.2%}')

# The question: if we move the contact line, does it experience different forces?
# Yes! The force varies significantly.

# Simulate hysteresis: simple 1D model
# Contact line radius R, force balance: F_total(R) = F_pressure + F_surface_tension + F_impurities
# At equilibrium: F_total = 0

# Simplified: dR/dt = F_impurity(R) - F_restoring
# where F_restoring tries to maintain equilibrium at baseline angle

F_mean = np.mean(F_radial)
F_variation = np.array(F_radial) - F_mean

print(f'\nForce variation around mean: [{min(F_variation):.5f}, {max(F_variation):.5f}]')

# Simulate motion: small steps in response to force
R_history = [R_cl]
for step in range(100):
    # Get force at current R (simplified: same landscape, just shifted)
    # In reality the landscape changes with R, but this demonstrates the principle
    phase = (step * 0.1) % (2*np.pi)
    F_at_R = np.interp(phase, theta_angles, F_radial, period=2*np.pi)
    
    # Move in direction of force (but small step)
    dR = 0.001 * np.sign(F_at_R - F_mean)
    R_history.append(R_history[-1] + dR)

print(f'\nSimple 1D motion simulation:')
print(f'  R range: [{min(R_history):.4f}, {max(R_history):.4f}]')
print(f'  Total displacement: {abs(R_history[-1] - R_history[0]):.4f}')

# The key insight: if F varies significantly, the contact line gets trapped
# in local minima where F = 0

# Find zero crossings (equilibrium points)
from scipy import signal
zero_crossings = np.where(np.diff(np.sign(F_variation)))[0]
print(f'\nZero crossings (equilibrium points): {len(zero_crossings)}')
print(f'These are local energy minima/maxima where contact line can be trapped')

print('\nConclusion: Strong, sharp impurities DO create force variation.')
print('The contact line SHOULD get trapped in local minima.')
print('The issue in the full simulation is likely the relaxation algorithm.')
