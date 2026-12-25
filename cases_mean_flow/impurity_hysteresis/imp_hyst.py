#!/usr/bin/env python3
"""Hysteresis with local minima - minimal version."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'text.usetex': True})
import sys, os, types

sys.path.insert(0, '/tmp/shim')
sys.path.insert(0, '/agent')
sys.path.insert(0, '/agent/cases_mean_flow/spreading_drop')

print('sys.path:', sys.path[:3])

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
from impurities import ImpurityField, create_random_impurities
from ddgclib._curvatures_heron import hndA_i
from ddgclib.geometry._volume import triangle_prism_volume, cross_prod
from ddgclib.operators.free_surface import facet_area_gradient

print('Imports OK')
print('Creating impurity field...')
imp_field = create_random_impurities(45, 0.7, density=100, theta_low=40, theta_high=50, seed=42)
print('Impurities created')
print('sigma =', imp_field.sigma)
print('cos at (0,0):', imp_field.cos_theta_at(0,0))
print('theta at (0,0):', np.degrees(imp_field.theta_at(0,0)))
