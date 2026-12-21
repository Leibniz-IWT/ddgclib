#!/usr/bin/env python3
"""Standalone thin-film/liquid-bridge case with Case175 full PR35 continuity.

Run:
    python -B benchmark_case5_thinfilmbridge.py
    python -B benchmark_case5_thinfilmbridge.py --geometry-blend --final-time-s 0.08 --out-dir /tmp/bridge_check
    python -B benchmark_case5_thinfilmbridge.py --mesh-level fine --cpus 1
    python -B benchmark_case5_thinfilmbridge.py --setup

Keep this file beside pressure_mini.py, time_integral.py, force_cox.py,
force_heron_vectorized.py, force_viscous.py, force_constraint.py, time_step_control.py,
velocity_remap_and_mass.py and mesh_remeshing.py. The shared components supply
the force operators, mass assembly and timestep control. Publication meshes
use benchmark_data.py and the checksummed release archive in data/.

Public dependencies: NumPy, SciPy and Triangle (https://github.com/drufat/triangle).
If these are unavailable, the CLI creates an ordinary cached public-package
environment. --setup prepares it without starting a simulation. The input
manifest verifies the release archive. Source digests record provenance.

Python 3.10 or newer. Default reference case: h0=300 um, R=5 mm,
rho=1065 kg/m3, mu=0.1 Pa.s, gamma=0.021 N/m, mesh 168/6/32,
automatic release step from constrained acceleration, maximum dt=1 s, 3500 s horizon.
Primary inertia defaults to consistent P1 mass with a lumped option.
Both retain the 1e-18 kg nodal row-sum floor. The case uses pressure MINI,
the Cox calculation, constraint space, bridge mesh
redistribution, timestep ladder, and geometry acceptance checks.
M_diag contains the nodal mass row sums. F_Heron is the raw
Heron array; F_Cox_contact is the contact force and F_Cox its full nodal scatter.
F_g, F_pressure, F_viscous and F_num label the respective full nodal forces.
F_external is the assembled external RHS,
not the complete momentum-force sum. beta is the capillary weight and dt_K_gamma
is the unweighted numerical capillary resistance supplied to the time kernel.
The active call is solve_acceleration_pressure. Its time_integral.py kernel
solves a_reduced and pi_reduced, then constructs u_n1_reduced. There a is
Cartesian acceleration, K_mu is viscosity stiffness, and p is physical pressure.
Fnum=-beta*dt*K_gamma*u_new is separate from physical Heron force. With
--geometry-blend, the current contact-ring radius sets independent weights.
The default adaptive Cox weight uses the projected contact-ring mass and an
implicit angle predictor. Select --cox-time-weight 1 for the new velocity or
--explicit-cox for the old velocity independently of --blend-mode. The adaptive
steps also apply the 1x capillary power budget in time_step_control.py.
Full-domain PR35 P1/MINI continuity uses no Reynolds graph, pressure-depth
collapse, flux replacement, auxiliary conductance or fitted mobility.
Native bounded volume corrections and pressure regularization remain active.
There is no D1/D2 remesher or added general-solver force-consistency gate.
Unused primary bubble diagnostics are evaluated exactly on first access.

The source sections use small in-memory Python namespaces to preserve the
original mutable globals and relative imports. Every such section is inside
this file. They never load a private package from another directory.
CSV/NPZ filenames retain the reference format for direct comparison.
"""
from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv

# MIT License
# Copyright (c) 2023 Leibniz Institute for Materials Engineering — IWT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

sys.dont_write_bytecode = True
CASE_FILE = Path(__file__).resolve()
CASE_DIRECTORY = CASE_FILE.parent
if str(CASE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CASE_DIRECTORY))


def _setup_public_dependencies():
    """Install ordinary public libraries in a user-owned cached environment."""
    environment = Path.home() / '.cache/capillary_solver' / (
        f'thinfilmbridge_py{sys.version_info.major}_{sys.version_info.minor}')
    executable = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not executable.exists():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(environment)
    subprocess.check_call([str(executable), '-m', 'pip', 'install', 'numpy', 'scipy'])
    try:
        subprocess.check_call([str(executable), '-m', 'pip', 'install', 'triangle'])
    except subprocess.CalledProcessError:
        # Some new Python ABIs have no Triangle wheel. Regenerate its public
        # CPython binding with current Cython; the Triangle C algorithm is
        # unchanged. No case code or proprietary dependency is downloaded.
        subprocess.check_call([str(executable), '-m', 'pip', 'install', 'Cython', 'setuptools'])
        with tempfile.TemporaryDirectory(prefix='public_triangle_build_') as temporary:
            source = Path(temporary) / 'triangle'
            subprocess.check_call(['git', 'clone', '--recursive', '--depth', '1',
                                   'https://github.com/drufat/triangle', str(source)])
            subprocess.check_call([str(executable), '-B', '-m', 'cython', '-3',
                                   'triangle/core.pyx', '-o', 'triangle/core.c'], cwd=source)
            subprocess.check_call([str(executable), '-m', 'pip', 'install',
                                   '--no-deps', str(source)])
    return executable


def _ensure_public_dependencies():
    if all(importlib.util.find_spec(name) is not None for name in ('numpy', 'scipy', 'triangle')):
        return
    executable = _setup_public_dependencies()
    os.execv(str(executable), [str(executable), '-B', str(CASE_FILE), *sys.argv[1:]])


_INLINE_SOURCE = {}
_INLINE_SOURCE_FIRST_LINE = {}


# ========================================================================
# Inline source: _case153_standalone.base_mesh_evolution_core
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.base_mesh_evolution_core'] = r'''"""Case153-owned surface-mesh geometry and PR force support.

This module defines the mesh state, geometric constraints, and force adapters
used by the tetra solver.  It has no renderer, experimental digitizer, CLI, or
numbered-case import.  Accepted motion always follows assembled force,
velocity solution, boundary projection, and material displacement.
"""


from __future__ import annotations


from dataclasses import dataclass


import math


from pathlib import Path


import sys


import time


import numpy as np


from scipy.interpolate import PchipInterpolator


from scipy.special import i0


ROOT = Path(__file__).resolve().parent


CASE_STEM = Path(__file__).stem


CASE_LABEL = "Case 153"


OUTPUT_PREFIX = "case153"


OUT_DIR = ROOT / CASE_STEM


@dataclass(frozen=True)
class RealMeshEvolutionConfig:
    sphere_radius_mm: float = 5.0
    sphere_bottom_z_mm: float | None = None
    substrate_radius_mm: float = 12.0
    initial_film_thickness_um: float = 100.0
    surface_tension_n_m: float = 0.021
    viscosity_pa_s: float = 0.10
    density_kg_m3: float = 1065.0
    gravity_m_s2: float = 9.80665
    dt_s: float | None = None  # optional initial trial override
    max_steps: int = 6000
    wall_clock_limit_s: float = 3600.0
    record_every_steps: int = 250
    profile_nodes: int = 72
    azimuthal_nodes: int = 36
    inner_bridge_volume_ul: float = 1.75
    initial_bridge_radius_mm: float = 2.2087
    pinned_bridge_radius_mm: float = 2.10
    dynamic_inner_plateau_enabled: bool = False
    dynamic_inner_plateau_start_s: float = 150.0
    dynamic_inner_plateau_tau_s: float = 850.0
    dynamic_inner_plateau_exponent: float = 1.0
    dynamic_inner_plateau_gap_to_pressure_center_mm: float = 0.42
    dynamic_inner_plateau_max_radius_mm: float = 3.62
    bridge_pressure_width_mm: float = 0.07
    bridge_pressure_multiplier: float = 3.0
    pressure_reference_film_thickness_um: float = 100.0
    film_thickness_pressure_exponent: float = 0.0
    bridge_pressure_startup_time_s: float = 15.0
    bridge_pressure_startup_exponent: float = 1.0
    bridge_pressure_relax_time_s: float = 1500.0
    bridge_pressure_relax_exponent: float = 1.0
    late_pressure_boost_enabled: bool = False
    late_pressure_boost_start_s: float = 140.0
    late_pressure_boost_tau_s: float = 850.0
    late_pressure_boost_exponent: float = 1.0
    late_pressure_boost_factor: float = 0.0
    terminal_pressure_boost_enabled: bool = False
    terminal_pressure_boost_start_s: float = 2500.0
    terminal_pressure_boost_tau_s: float = 450.0
    terminal_pressure_boost_exponent: float = 1.0
    terminal_pressure_boost_factor: float = 0.0
    bridge_pressure_center_offset_mm: float = 0.95
    bridge_pressure_center_transient_inset_mm: float = 0.0
    bridge_pressure_center_transient_growth_time_s: float = 30.0
    bridge_pressure_center_transient_relax_time_s: float = 1000.0
    bridge_pressure_center_transient_exponent: float = 1.0
    bridge_feed_limiter_enabled: bool = True
    bridge_feed_capacity_multiplier: float = 1.25
    bridge_feed_time_scale_s: float = 520.0
    bridge_feed_time_exponent: float = 0.35
    attached_state_closure_enabled: bool = False
    attached_closure_rim_base_contact_radius_fraction: float = 1.05
    attached_closure_rim_transient_contact_radius_fraction: float = 0.94
    attached_closure_rim_decay_progress: float = 0.35
    attached_closure_rim_decay_exponent: float = 1.0
    attached_closure_feed_start_annulus_fraction: float = 0.26
    attached_closure_feed_capacity_annulus_fraction: float = 0.90
    attached_closure_feed_growth_progress: float = 0.55
    attached_closure_feed_growth_exponent: float = 0.80
    attached_closure_feed_max_annulus_fraction: float = 0.93
    attached_closure_pressure_start_annulus_fraction: float = 0.25
    attached_closure_pressure_growth_progress: float = 0.40
    attached_closure_pressure_growth_exponent: float = 1.0
    attached_closure_pressure_boost_factor: float = 1.35
    attached_closure_pressure_front_offset_factor: float = 160.0
    attached_closure_pressure_front_offset_h0_lc_exponent: float = 3.0
    attached_closure_pressure_front_width_factor: float = 18.0
    attached_closure_pressure_front_width_h0_lc_exponent: float = 2.0
    attached_closure_limit_missing_volume: bool = True
    attached_reduced_bridge_film_driver_enabled: bool = False
    attached_reduced_driver_bottleneck_enabled: bool = True
    attached_reduced_driver_bottleneck_volume_ul: float = 0.020
    attached_reduced_driver_bottleneck_exponent: float = 2.0
    attached_reduced_driver_bottleneck_floor: float = 0.0
    attached_reduced_driver_pressure_activation_time_s: float = 25.0
    attached_reduced_driver_pressure_relax_time_s: float = 120.0
    attached_reduced_driver_pressure_relax_exponent: float = 0.40
    attached_reduced_driver_grid_nodes: int = 140
    attached_reduced_driver_inner_pressure_boundary_enabled: bool = False
    attached_reduced_driver_profile_projection_enabled: bool = False
    attached_reduced_driver_profile_projection_relaxation: float = 1.0
    attached_local_capture_enabled: bool = False
    attached_local_capture_width_capillary_lengths: float = 0.0
    attached_local_capture_time_s: float = 10.0
    attached_local_capture_exponent: float = 1.0
    attached_local_capture_release_time_s: float = 4000.0
    attached_local_capture_release_exponent: float = 1.0
    attached_local_capture_release_saturation_enabled: bool = False
    attached_local_capture_release_delay_s: float = 0.0
    attached_local_capture_release_extra_width_capillary_lengths: float = 0.0
    attached_volume_projection_min_height_fraction: float = 0.0
    attached_volume_projection_width_mm: float = 6.0
    attached_volume_projection_width_capillary_lengths: float = 0.0
    attached_volume_projection_min_width_mm: float = 0.0
    attached_volume_projection_scale_width_with_visible_fraction: bool = False
    attached_volume_projection_weight_exponent: float = 0.7
    attached_volume_projection_time_release_enabled: bool = False
    attached_volume_projection_time_release_start_s: float = 0.0
    attached_volume_projection_time_release_tau_s: float = 1.0
    attached_volume_projection_time_release_exponent: float = 1.0
    attached_volume_projection_time_release_floor_fraction: float = 0.0
    attached_volume_projection_time_release_ceiling_fraction: float = 1.0
    attached_volume_projection_recovery_front_enabled: bool = False
    attached_volume_projection_recovery_front_start_s: float = 0.0
    attached_volume_projection_recovery_front_exponent: float = 1.2
    attached_volume_projection_recovery_front_min_width_um: float = 25.0
    attached_volume_projection_recovery_front_max_width_mm: float = 2.5
    attached_volume_projection_recovery_front_late_start_s: float = 0.0
    attached_volume_projection_recovery_front_late_tau_s: float = 1.0
    attached_volume_projection_recovery_front_late_ramp_exponent: float = 1.0
    attached_volume_projection_recovery_front_late_max_width_mm: float = 0.0
    attached_volume_projection_recovery_front_late_shape_exponent: float = 0.0
    attached_volume_projection_recovery_front_relaxation: float = 1.0
    attached_volume_projection_bridge_reservoir_enabled: bool = False
    attached_volume_projection_bridge_reservoir_counts_as_missing: bool = True
    attached_volume_projection_bridge_reservoir_weight: float = 1.0
    attached_volume_projection_bridge_reservoir_inner_margin_mm: float = 0.10
    attached_volume_projection_bridge_reservoir_outer_gap_mm: float = 0.55
    attached_bridge_growth_irreversible_enabled: bool = False
    attached_bridge_growth_irreversible_tolerance_ul: float = 1.0e-6
    attached_visible_feed_partition_enabled: bool = False
    attached_visible_feed_min_fraction: float = 1.0
    attached_visible_feed_max_fraction: float = 1.0
    attached_visible_feed_transition_progress: float = 0.50
    attached_visible_feed_transition_width: float = 0.08
    attached_visible_feed_scale_radius_mode: str = "rim"
    attached_visible_feed_contact_blend_exponent: float = 1.0
    attached_visible_feed_profile_constraint_enabled: bool = False
    attached_visible_feed_profile_base_width_capillary_lengths: float = 0.12
    attached_visible_feed_profile_fraction_width_capillary_lengths: float = 0.58
    attached_visible_feed_profile_decay_exponent: float = 1.0
    attached_visible_feed_profile_late_volume_boost_factor: float = 0.0
    attached_visible_feed_profile_late_boost_progress: float = 0.50
    attached_visible_feed_profile_late_boost_width: float = 0.05
    attached_visible_feed_subtract_wetted_sphere_cap: bool = False
    attached_visible_feed_cap_fraction_uses_corrected_volume: bool = False
    attached_neck_boundary_layer_enabled: bool = False
    attached_neck_boundary_layer_solver: str = "cox"
    attached_neck_boundary_layer_min_width_um: float = 2.0
    attached_neck_boundary_layer_max_width_capillary_lengths: float = 0.40
    attached_neck_boundary_layer_relaxation: float = 1.0
    attached_neck_boundary_layer_update_mode: str = "projection"
    attached_neck_residual_time_s: float = 0.50
    attached_neck_residual_pressure_weight: float = 0.25
    attached_neck_residual_flux_weight: float = 0.10
    attached_neck_residual_volume_lagrange_enabled: bool = False
    attached_neck_residual_volume_lagrange_weight: float = 0.35
    attached_neck_residual_max_vertical_speed_um_s: float = 220.0
    attached_neck_residual_max_radial_speed_um_s: float = 120.0
    attached_neck_boundary_layer_solve_rim_height: bool = False
    attached_neck_boundary_layer_bvp_nodes: int = 80
    attached_neck_visible_feed_late_multiplier: float = 1.0
    attached_neck_visible_feed_late_start_s: float = 0.0
    attached_neck_visible_feed_late_tau_s: float = 1.0
    attached_neck_visible_feed_late_exponent: float = 1.0
    attached_neck_adaptive_rings_enabled: bool = False
    attached_neck_adaptive_rings_fraction: float = 0.42
    attached_neck_adaptive_width_multiplier: float = 5.0
    attached_neck_adaptive_min_window_um: float = 180.0
    attached_neck_adaptive_max_window_mm: float = 1.20
    attached_neck_adaptive_spacing_exponent: float = 1.70
    attached_neck_floor_enabled: bool = False
    attached_neck_floor_initial_um: float = 0.0
    attached_neck_floor_late_um: float = 0.0
    attached_neck_floor_start_s: float = 0.0
    attached_neck_floor_tau_s: float = 1.0
    attached_neck_floor_exponent: float = 1.0
    attached_compact_neck_profile_enabled: bool = False
    attached_compact_neck_activation_time_s: float = 0.0
    attached_compact_neck_activation_ramp_s: float = 1.0
    attached_compact_neck_bridge_branch_enabled: bool = True
    attached_compact_neck_visible_volume_multiplier: float = 1.0
    attached_compact_neck_recovery_power: float = 2.0
    attached_compact_neck_min_width_inner_scale: float = 0.18
    attached_compact_neck_max_width_capillary_lengths: float = 1.20
    attached_compact_neck_left_width_inner_scale: float = 0.80
    attached_compact_neck_left_min_width_inner_scale: float = 0.14
    attached_compact_neck_left_decay_progress: float = 0.34
    attached_compact_neck_left_time_decay_s: float = 0.0
    attached_compact_neck_left_time_decay_exponent: float = 1.0
    attached_compact_neck_rim_height_relaxation: float = 1.0
    attached_compact_neck_bridge_profile: str = "power"
    attached_compact_neck_bridge_shape_exponent: float = 2.0
    attached_compact_neck_bridge_contact_slope_factor: float = 1.0
    attached_outer_deficit_spreading_enabled: bool = False
    attached_outer_deficit_spreading_start_s: float = 0.0
    attached_outer_deficit_spreading_ramp_s: float = 1.0
    attached_outer_deficit_spreading_width_capillary_lengths: float = 1.0
    attached_outer_deficit_spreading_inner_guard_mm: float = 0.0
    attached_outer_deficit_spreading_passes: int = 8
    attached_outer_deficit_spreading_blend: float = 0.35
    attached_outer_deficit_spreading_volume_multiplier: float = 1.0
    attached_outer_deficit_spreading_monotone_recovery: bool = False
    attached_outer_film_recovery_max_cell_dz_um: float = 0.0
    attached_outer_film_anti_sawtooth_enabled: bool = False
    attached_outer_film_anti_sawtooth_start_s: float = 0.0
    attached_outer_film_anti_sawtooth_inner_margin_mm: float = 0.25
    attached_outer_film_anti_sawtooth_outer_margin_mm: float = 0.50
    attached_outer_film_anti_sawtooth_passes: int = 4
    attached_outer_film_anti_sawtooth_alpha: float = 0.25
    attached_outer_film_anti_sawtooth_preserve_volume: bool = True
    attached_outer_deficit_soft_lower_enabled: bool = False
    attached_outer_deficit_soft_lower_um: float = 0.25
    attached_outer_deficit_soft_lower_slope_um_per_mm: float = 0.0
    attached_outer_deficit_soft_lower_width_mm: float = 1.0
    attached_outer_deficit_soft_lower_repulsion: float = 0.0
    volume_projection_enabled: bool = True
    volume_projection_start_widths: float = 2.5
    refined_bridge_mesh_enabled: bool = True
    refined_bridge_mesh_inner_mm: float = 1.8
    refined_bridge_mesh_outer_mm: float = 5.6
    refined_bridge_mesh_fraction: float = 0.62
    vertical_mobility_m_per_s_pa: float = 1.4e-6
    radial_mobility_factor: float = 0.20
    mobility_reference_film_thickness_um: float = 100.0
    film_thickness_mobility_exponent: float = 0.0
    subtract_initial_equilibrium_force: bool = True
    lubrication_mobility_exponent: float = 4.0
    lubrication_mobility_floor: float = 0.00005
    velocity_smoothing: float = 0.75
    max_vertical_speed_um_s: float = 45.0
    max_radial_speed_um_s: float = 12.0
    use_cox_contact_line_force: bool = False
    enable_dynamic_contact_angle: bool = True
    contact_angle_deg: float = 0.0
    # Unset until Case153 computes the free Young--Laplace/Cox angle from h0
    # and the accepted bridge state.  This sentinel prevents an inherited
    # literal angle from becoming an accidental runtime input.
    dynamic_contact_angle_max_deg: float = float("nan")
    dynamic_contact_angle_min_deg: float = 0.0
    contact_line_cox_macro_length_m: float = 1.0e-3
    contact_line_cox_slip_length_m: float = 2.0e-9
    cox_contact_line_force_scale: float = 1.0
    cox_contact_line_activation_time_s: float = 1.0e-12
    cox_contact_line_activation_exponent: float = 1.0
    cox_contact_line_direction_z: float = -1.0
    cox_contact_ring_offset_mm: float = 0.0
    full_bridge_mesh_enabled: bool = False
    full_bridge_mesh_bridge_nodes: int = 32
    evolve_attached_bridge_mesh: bool = False
    attached_initial_contact_radius_mm: float | None = None
    attached_initial_rim_radius_mm: float | None = None
    attached_contact_angle_probe_rings: int = 1
    attached_contact_angle_probe_window_um: float = 0.0
    attached_contact_angle_probe_min_fit_rings: int = 3
    attached_contact_angle_probe_max_fit_rings: int = 12
    attached_contact_line_max_speed_um_s: float = 4.0
    attached_contact_line_bridge_radius_coupling_enabled: bool = False
    attached_contact_line_target_uses_visible_feed_partition: bool = False
    attached_contact_line_bridge_radius_growth_multiplier: float = 1.0
    attached_contact_line_bridge_radius_pull_only_below_target: bool = False
    attached_contact_line_bridge_radius_cap_gap_fraction: float = 0.0
    attached_contact_line_bridge_radius_beyond_target_max_speed_um_s: float = 0.0
    attached_contact_line_bridge_radius_relaxation: float = 0.18
    attached_contact_line_bridge_radius_max_speed_um_s: float = 25.0
    attached_contact_line_allow_recede: bool = True
    attached_bridge_relaxation: float = 0.18
    attached_bridge_rim_offset_model: str = "constant"
    attached_bridge_rim_offset_mm: float = 0.0
    attached_bridge_rim_capillary_length_multiplier: float = 1.0
    attached_bridge_rim_transient_offset_mm: float = 0.0
    attached_bridge_rim_transient_decay_time_s: float = 1.0
    attached_bridge_rim_transient_decay_exponent: float = 1.0
    attached_bridge_shape_constraint_enabled: bool = False
    attached_bridge_shape_neck_fraction: float = 0.10
    attached_bridge_shape_height_exponent: float = 1.0
    attached_bridge_rim_relaxation_per_step: float = 0.0
    attached_bridge_rim_shift_decay_mm: float = 1.5
    attached_capillary_bridge_solver_enabled: bool = False
    attached_capillary_bridge_precursor_fraction: float = 0.18
    attached_capillary_bridge_min_height_um: float = 0.0
    attached_capillary_bridge_nodes: int = 36
    attached_capillary_bridge_enforce_contact_angle: bool = False
    attached_capillary_bridge_match_film_slope: bool = False
    attached_capillary_bridge_profile_smoothing_passes: int = 0
    attached_capillary_bridge_profile_smoothing_alpha: float = 0.0
    attached_capillary_bridge_profile_max_cell_dz_um: float = 0.0
    attached_capillary_bridge_profile_volume_correction: bool = True
    attached_capillary_bridge_profile_remove_local_maxima: bool = False
    attached_capillary_bridge_lower_bound_repulsion: float = 0.0
    attached_capillary_bridge_lower_bound_repulsion_length_um: float = 5.0
    attached_capillary_bridge_slope_regularization: float = 0.0
    attached_capillary_bridge_curvature_regularization: float = 0.0
    attached_capillary_bridge_profile_model: str = "area_min"
    attached_capillary_bridge_positive_volume_floor: bool = False
    attached_capillary_bridge_use_dynamic_min_height: bool = False
    attached_bridge_capillary_shoulder_enabled: bool = False
    attached_bridge_capillary_shoulder_profile: str = "anchored_meniscus"
    attached_bridge_capillary_shoulder_min_width_mm: float = 0.12
    attached_bridge_capillary_shoulder_max_width_mm: float = 0.35
    attached_bridge_capillary_shoulder_width_depth_exponent: float = 1.0
    attached_bridge_capillary_shoulder_drop_exponent: float = 4.0
    attached_bridge_capillary_shoulder_contact_width_fraction: float = 0.18
    attached_bridge_capillary_shoulder_relaxation: float = 1.0
    attached_film_radial_remesh_enabled: bool = False
    attached_film_radial_remesh_exponent: float = 1.15
    attached_film_height_regularization_per_step: float = 0.0
    attached_film_height_regularization_width_mm: float = 0.0
    attached_mesh_mobility_startup_time_s: float = 1.0
    attached_mesh_mobility_startup_exponent: float = 1.0
    attached_mesh_mobility_floor: float = 1.0
    attached_feed_limiter_start_time_s: float = 0.0
    attached_feed_limiter_start_missing_ul: float = 0.0
    attached_feed_limiter_capacity_multiplier: float = 1.0
    attached_feed_limiter_growth_time_s: float = 1.0
    attached_feed_limiter_growth_exponent: float = 1.0
    attached_feed_limiter_max_missing_ul: float = math.inf
    min_height_um: float = 0.25
    dynamic_min_height_enabled: bool = False
    dynamic_min_height_late_um: float = 0.25
    dynamic_min_height_start_s: float = 0.0
    dynamic_min_height_tau_s: float = 1.0
    dynamic_min_height_exponent: float = 1.0
    max_height_um: float = 120.0
    snapshot_times_s: tuple[float, ...] = (0.0, 10.0, 50.0, 75.0, 100.0, 3500.0)
    bridge_table_volume_ul: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 55.0)
    bridge_table_radius_mm: tuple[float, ...] = (1.00, 1.12, 1.23, 1.38, 1.65, 1.92, 2.28, 2.82, 3.35, 4.12, 5.02, 5.48)
    bridge_table_head_mm: tuple[float, ...] = (9.80, 8.00, 6.35, 4.90, 3.55, 2.75, 2.08, 1.45, 1.02, 0.68, 0.35, 0.22)
    bridge_table_head_scale: float = 1.0


CONFIG = RealMeshEvolutionConfig()


def volume_under_mesh_ul(points: np.ndarray, faces: np.ndarray) -> float:
    from _thinfilmbridge_operators.operators.free_surface_mesh import projected_volume_under_surface_ul

    return projected_volume_under_surface_ul(points, faces)


def attached_ring_geometry(
    points: np.ndarray,
    rings: np.ndarray,
    ring_region: np.ndarray,
) -> dict[str, float | int | np.ndarray]:
    region = np.asarray(ring_region, dtype=int)
    bridge_indices = np.where(region == 0)[0]
    if bridge_indices.size == 0:
        raise ValueError("attached bridge mesh requires at least one bridge ring")
    contact_index = int(bridge_indices[0])
    rim_index = int(bridge_indices[-1])
    contact_ring = np.asarray(rings[contact_index], dtype=int)
    rim_ring = np.asarray(rings[rim_index], dtype=int)
    contact_xyz = np.asarray(points, dtype=float)[contact_ring]
    rim_xyz = np.asarray(points, dtype=float)[rim_ring]
    return {
        "contact_index": contact_index,
        "rim_index": rim_index,
        "contact_ring": contact_ring,
        "rim_ring": rim_ring,
        "contact_radius_m": float(np.mean(np.hypot(contact_xyz[:, 0], contact_xyz[:, 1]))),
        "contact_z_m": float(np.mean(contact_xyz[:, 2])),
        "rim_radius_m": float(np.mean(np.hypot(rim_xyz[:, 0], rim_xyz[:, 1]))),
        "rim_z_m": float(np.mean(rim_xyz[:, 2])),
    }


def attached_sphere_cap_volume_ul(config: RealMeshEvolutionConfig, contact_radius_m: float) -> float:
    """Spherical-cap volume swept by a wetted contact radius on the sphere."""

    sphere_radius = float(config.sphere_radius_mm) * 1.0e-3
    contact = float(np.clip(float(contact_radius_m), 0.0, sphere_radius * 0.999999))
    h0 = float(config.initial_film_thickness_um) * 1.0e-6
    if config.sphere_bottom_z_mm is None:
        sphere_bottom_z_m = h0
    else:
        sphere_bottom_z_m = float(config.sphere_bottom_z_mm) * 1.0e-3
    center_z = sphere_bottom_z_m + sphere_radius
    root = math.sqrt(max(sphere_radius * sphere_radius - contact * contact, 0.0))
    volume_m3 = (
        math.pi * center_z * contact * contact
        - (2.0 * math.pi / 3.0) * (sphere_radius**3 - root**3)
    )
    return float(max(volume_m3, 0.0) * 1.0e9)

def load_operators():
    """The active initial surface constructor does not use its operators argument."""
    return {}
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.base_mesh_evolution_core'] = 136

# ========================================================================
# Inline source: _case153_standalone.tetra_free_surface_core
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.tetra_free_surface_core'] = r'''"""Case153-owned tetra free-surface force-to-motion solver.

The initial connected sphere/film surface is a regular mesh nucleus only;
subsequent motion is computed by:

    free-surface force + Cox/contact-line force
    -> 3D tetra Cauchy/Stokes solve
    -> PR33 tetra pressure projection
    -> move tetra boundary nodes

Mesh-quality, positivity, CFL, and boundary-projection tests accept or reject
that displacement; no digitized curve or external case moves the mesh.
"""


from __future__ import annotations


import csv


import itertools


import json


import math


from dataclasses import replace


from pathlib import Path


import shutil


import sys


import time


import numpy as np


from scipy import sparse


from _thinfilmbridge_operators.operators.contact_line import cox_contact_line_force_ring, cox_inverse_contact_line_speed, ring_segment_lengths


from _thinfilmbridge_operators.operators.mesh_dynamics import cotangent_surface_tension_stiffness, cotangent_surface_tension_forces, implicit_tetra_taylor_hood_velocity_pressure, implicit_tetra_stokes_p0_velocity_pressure, lump_tet_masses, mesh_quality, p2_consistent_surface_force, sparse_pressure_projection, tet_cell_volumes, tetra_depth_averaged_lubrication_stiffness, tet_volume_matrix_sparse


from . import base_mesh_evolution_core as base


from .case153_config import CONFIG


from . import free_angle_theta_core


from .onepoint_fma import audit_force_to_acceleration


from .implicit_acceleration_step import (
    implicit_tetra_stokes_acceleration_pressure as solve_acceleration_pressure,
)


ROOT = Path(__file__).resolve().parent


CASE_STEM = Path(__file__).stem


CASE_LABEL = "Case 153"


OUTPUT_PREFIX = "case153"


OUT_DIR = ROOT / CASE_STEM


TETRA_DIR_NAME = "mesh_states_tetra_volume"


base.CASE_STEM = CASE_STEM


base.CASE_LABEL = CASE_LABEL


base.OUTPUT_PREFIX = OUTPUT_PREFIX


base.OUT_DIR = OUT_DIR


CFL_SAFETY_FACTOR = 0.05


WALL_LUBRICATION_DRAG_FACTOR = 4.0


LUBRICATION_RESISTANCE_MODEL = "none"


LUBRICATION_RESISTANCE_COEFFICIENT = 3.0


TETRA_MIN_LAYER_HEIGHT_M = 0.5e-6


TETRA_ACCEPT_MIN_VOLUME_M3 = 1.0e-30


THROUGH_GAP_VERTICAL_ELEMENTS = 1


TETRA_INTERIOR_GRID = "vertical"


VISIBLE_FILM_DEPLETION_CENTER_CAPILLARY_LENGTHS = 0.18


VISIBLE_FILM_INNER_WIDTH_BASE_CAPILLARY_LENGTHS = 0.08


VISIBLE_FILM_INNER_WIDTH_FRACTION_CAPILLARY_LENGTHS = 0.20


VISIBLE_FILM_OUTER_WIDTH_BASE_CAPILLARY_LENGTHS = 0.04


VISIBLE_FILM_OUTER_WIDTH_FRACTION_CAPILLARY_LENGTHS = 0.10


VISIBLE_FILM_NECK_CORE_WIDTH_CAPILLARY_LENGTHS = 0.045


VISIBLE_FILM_NECK_CORE_WEIGHT = 0.30


VISIBLE_FILM_SATURATED_INNER_WIDTH_CAPILLARY_LENGTHS = 0.04


VISIBLE_FILM_SATURATED_OUTER_WIDTH_CAPILLARY_LENGTHS = 0.40


CONTACT_LINE_SUPPLY_LIMIT_THRESHOLD = 0.82


CONTACT_LINE_SUPPLY_LIMIT_WIDTH = 0.20


CONTACT_LINE_SUPPLY_LIMIT_FLOOR = 0.08


CONTACT_LINE_SUPPLY_LIMIT_ENABLED = False


MASS_LIMITED_CONTACT_LINE_ENABLED = True


MASS_SUPPLY_CONTACT_REACTION_ENABLED = True


FILM_PRESSURE_FLUX_CONTACT_LINE_CAP_ENABLED = True


LOCAL_CAPTURE_WIDTH_CAPILLARY_LENGTHS = 1.25


LOCAL_NECK_DYNAMIC_WEDGE_MIN_FRACTION = 0.04


LOCAL_NECK_DYNAMIC_WEDGE_MAX_FRACTION = 0.55


LOCAL_NECK_DYNAMIC_WEDGE_SPEED_EXPONENT = 0.80


VISIBLE_FILM_SATURATED_FEED_THRESHOLD = 0.94


VISIBLE_FILM_SATURATED_FEED_WIDTH = 0.015


VISIBLE_FILM_SATURATED_FEED_MAX_FRACTION = 1.0


PHYSICAL_LUBRICATION_OUTER_FILM_ENABLED = True


LEGACY_VISIBLE_TARGET_FORCING_ENABLED = False


ADAPTIVE_INERTIA_BLEND_ENABLED = False


ENFORCE_EXACT_AXISYMMETRIC_PR35 = True


AXISYMMETRY_TOLERANCE_M = 1.0e-11


GLOBAL_VELOCITY_CLIPPING_ENABLED = False


MIDPOINT_FORCE_PROBE_SURFACE_NODES: dict[str, int] = {}


POSTSOLVE_CONTACT_SPEED_OVERWRITE_ENABLED = False


FREE_ANGLE_THETA_MAX_ENABLED = False


COX_DYNAMIC_ANGLE_CEILING_ENABLED = True


AUTHORITATIVE_TRUE_BRIDGE_VOLUME_UL: float | None = None


INCLUDE_YOUNG_WALL_FORCE = False


INITIALIZE_CONTACT_MOMENTUM_FROM_COX_GEOMETRY = True


INITIAL_CONTACT_MOMENTUM_M_S = 0.0


INITIAL_PHYSICAL_TIME_S = 0.0


INITIAL_BRIDGE_PROFILE_RADIUS_M: np.ndarray | None = None


INITIAL_BRIDGE_PROFILE_HEIGHT_M: np.ndarray | None = None


INITIAL_FILM_PROFILE_RADIUS_M: np.ndarray | None = None


INITIAL_FILM_PROFILE_HEIGHT_M: np.ndarray | None = None


INITIAL_STATE_INITIALIZER = None


SINGLE_MATERIAL_JUNCTION_RING_ENABLED = False


SINGLE_MATERIAL_JUNCTION_EXTENDED_SEED_ENABLED = True


REQUIRE_FULL_PR35_DISPLACEMENT = False


ONEPOINT_BRIDGE_ALE_RESAMPLING_ENABLED = False


IMPLICIT_COX_FORCE_SOLVE_ENABLED = True


COX_FORCE_LAW = "unbalanced_young"


IMPLICIT_CAPILLARY_STIFFNESS_ENABLED = True


IMPLICIT_CAPILLARY_NORMAL_PROJECTION_ENABLED = True


IMPLICIT_CAPILLARY_STIFFNESS_AT_CONTACT_LINE = False


SPHERE_WEDGE_LUBRICATION_ENABLED = True


SPHERE_WEDGE_UNRESOLVED_ONLY = False


OUTER_FILM_LUBRICATION_SUBSTEPS = 3


OUTER_FILM_LUBRICATION_MAX_FRACTIONAL_STEP = 0.25


OUTER_FILM_SINGLE_TROUGH_RECOVERY_CAPILLARY_LENGTHS = 0.65


COUPLED_LOCAL_NECK_ENABLED = True


COUPLED_LOCAL_NECK_MAX_WIDTH_CAPILLARY_LENGTHS = 0.12


COUPLED_LOCAL_NECK_FAST_MAX_WIDTH_CAPILLARY_LENGTHS = 0.28


COUPLED_LOCAL_NECK_MAX_WIDTH_MIN_FILM_THICKNESSES = 1.5


COUPLED_LOCAL_NECK_FAST_MAX_WIDTH_MIN_FILM_THICKNESSES = 8.0


COUPLED_LOCAL_NECK_WIDTH_SPEED_RATIO = 0.40


COUPLED_LOCAL_NECK_MIN_WIDTH_UM = 15.0


COUPLED_LOCAL_NECK_VISIBLE_SHARE_MULTIPLIER = 1.00


COUPLED_LOCAL_NECK_FAST_VISIBLE_SHARE_MULTIPLIER = 0.25


COUPLED_LOCAL_NECK_PRECURSOR_FRACTION = 0.08


COUPLED_LOCAL_NECK_REPULSION_PRESSURE_SCALE = 0.05


PRESSURE_FRONT_BASE_GAP_CAPILLARY_LENGTHS = 1.01


PRESSURE_FRONT_LATE_GAP_EXTRA_CAPILLARY_LENGTHS = 0.00


PRESSURE_FRONT_LATE_GAP_SPEED_RATIO = 0.20


PRESSURE_FRONT_RIM_HEIGHT_RECOVERY_SPEED_RATIO = 0.40


PRESSURE_FRONT_DYNAMIC_RIM_SUCTION_FRACTION = 0.38


PRESSURE_FRONT_DYNAMIC_RIM_SUCTION_SPEED_EXPONENT = 1.5


FIRST_FILM_RING_SLOW_RIM_GAP_FRACTION = 0.030


FIRST_FILM_RING_FAST_RIM_GAP_FRACTION = 0.080


def flat_initial_profile_m(config: base.RealMeshEvolutionConfig, r_m: np.ndarray) -> np.ndarray:
    """Return the finite-substrate capillary--gravity initial film.

    The historical function name is retained because the independent solver
    imports it in several operators.  The physical profile is the regular
    axisymmetric solution of the linearized Young--Laplace--gravity equation
    with ``h(0)=h0`` and ``h(R)=0``; no digitized curve enters it.
    """

    radius_m = float(config.substrate_radius_mm) * 1.0e-3
    h0_m = float(config.initial_film_thickness_um) * 1.0e-6
    r = np.asarray(r_m, dtype=float)
    capillary_length_m = math.sqrt(
        float(config.surface_tension_n_m)
        / max(
            float(config.density_kg_m3) * float(config.gravity_m_s2),
            1.0e-30,
        )
    )
    outer_i0 = float(np.i0(radius_m / capillary_length_m))
    clipped_r = np.clip(r, 0.0, radius_m)
    profile = h0_m * (
        outer_i0 - np.i0(clipped_r / capillary_length_m)
    ) / max(outer_i0 - 1.0, 1.0e-30)
    return np.where(
        r <= radius_m + 1.0e-15,
        np.maximum(profile, 0.0),
        0.0,
    )


def sphere_cap_proxy_volume_ul(
    surface: np.ndarray,
    rings: np.ndarray,
    ring_region: np.ndarray,
    config: base.RealMeshEvolutionConfig,
) -> float:
    """Geometric swept-cap proxy represented by the material contact line.

    The fluorescence-style Fig. 1(c) profile only resolves the visible
    outer-film depression.  The bridge-volume curve, however, includes the
    liquid stored in the saturated neck and wetted sphere cap.  Keeping this as
    a separate state variable avoids forcing all bridge growth into the plotted
    film-height branch.
    """

    geom = base.attached_ring_geometry(surface, rings, ring_region)
    contact_r = float(geom["contact_radius_m"])
    reference_r = float(config.initial_bridge_radius_mm) * 1.0e-3
    return max(
        base.attached_sphere_cap_volume_ul(config, contact_r)
        - base.attached_sphere_cap_volume_ul(config, reference_r),
        0.0,
    )


def bridge_inventory_volume_ul(
    surface: np.ndarray,
    rings: np.ndarray,
    ring_region: np.ndarray,
    config: base.RealMeshEvolutionConfig,
) -> float:
    """Return Case153's accepted conservative bridge-excess state.

    The state is advanced by junction flux plus Reynolds swept volume in the
    partitioned PR35/film solve.  Falling back to the geometric proxy is
    limited to initialization, before any accepted transport state exists.
    """

    if AUTHORITATIVE_TRUE_BRIDGE_VOLUME_UL is not None:
        return max(float(AUTHORITATIVE_TRUE_BRIDGE_VOLUME_UL), 0.0)
    return sphere_cap_proxy_volume_ul(surface, rings, ring_region, config)


def attached_cap_volume_derivative_m2(
    config: base.RealMeshEvolutionConfig,
    contact_radius_m: float,
) -> float:
    """Numerical dV_cap/dr for the wetted spherical-cap inventory."""

    contact_r = max(float(contact_radius_m), 1.0e-9)
    eps = max(0.25e-6, 1.0e-4 * contact_r)
    sphere_r = float(config.sphere_radius_mm) * 1.0e-3
    rp = min(contact_r + eps, sphere_r * 0.999)
    rm = max(contact_r - eps, float(config.initial_bridge_radius_mm) * 1.0e-3)
    if rp <= rm:
        rm = max(float(config.initial_bridge_radius_mm) * 1.0e-3, contact_r * 0.999)
        rp = contact_r * 1.001
    vp = base.attached_sphere_cap_volume_ul(config, rp) * 1.0e-9
    vm = base.attached_sphere_cap_volume_ul(config, rm) * 1.0e-9
    return float(max((vp - vm) / max(rp - rm, 1.0e-30), 1.0e-30))


def contact_line_supply_factor(
    surface: np.ndarray,
    rings: np.ndarray,
    ring_region: np.ndarray,
    config: base.RealMeshEvolutionConfig,
) -> tuple[float, float, float]:
    """Diagnostic supply factor for forward contact-line motion.

    Cox/Voinov gives the local dynamic contact-line speed, but the bridge can
    only keep growing if liquid is supplied by the film.  The ratio reported
    here is the wetted cap inventory divided by a local capillary-annulus
    estimate, ``2*pi*r_CL*h0*l_c``. Using this ratio to throttle contact-line
    speed would freeze rCL during continued film redistribution,
    which is not physical for the Siekman long-time bridge-growth experiment:
    the surrounding film keeps redistributing and feeding the bridge beyond
    one local capillary annulus.  Keep the ratio as a diagnostic by default;
    only enable the limiter explicitly for stress tests.
    """

    geom = base.attached_ring_geometry(surface, rings, ring_region)
    contact_r = max(float(geom["contact_radius_m"]), 1.0e-12)
    h0 = float(config.initial_film_thickness_um) * 1.0e-6
    capillary_length = math.sqrt(
        float(config.surface_tension_n_m)
        / max(float(config.density_kg_m3) * float(config.gravity_m_s2), 1.0e-30)
    )
    capacity_ul = 2.0 * math.pi * contact_r * h0 * capillary_length * 1.0e9
    inventory_ul = bridge_inventory_volume_ul(surface, rings, ring_region, config)
    ratio = inventory_ul / max(capacity_ul, 1.0e-30)
    if not bool(CONTACT_LINE_SUPPLY_LIMIT_ENABLED):
        return 1.0, float(ratio), float(capacity_ul)
    excess = max(ratio - CONTACT_LINE_SUPPLY_LIMIT_THRESHOLD, 0.0)
    scaled = excess / max(CONTACT_LINE_SUPPLY_LIMIT_WIDTH, 1.0e-12)
    factor = 1.0 / (1.0 + scaled**4)
    factor = max(float(CONTACT_LINE_SUPPLY_LIMIT_FLOOR), float(factor))
    return float(np.clip(factor, 0.0, 1.0)), float(ratio), float(capacity_ul)


def computed_outer_film_pressure_inward_flux_ul_s(
    surface: np.ndarray,
    rings: np.ndarray,
    ring_region: np.ndarray,
    config: base.RealMeshEvolutionConfig,
) -> tuple[float, float, float]:
    """Inward film supply from the current resolved lubrication pressure.

    A single pressure scale, rho*g*h0/ell_c, does not show whether the
    computed film has actually developed a
    pressure gradient capable of feeding the bridge.  This helper computes the
    ring-averaged thin-film pressure from the current mesh and returns the
    inward flux through the connected outer-film supply path:

        q = -h^3/(3 mu) dp/dr,
        Q_in = max(dp, 0) / integral[dr/(2*pi*r*h^3/(3*mu))].

    That makes the bridge supply state-dependent instead of a validation-curve
    target.  Using the full local path resistance is important: a first-face
    gradient can stay large even after the nearby film has been drained, which
    overfeeds the bridge at 20-100 s.
    """

    film_rows = np.flatnonzero(np.asarray(ring_region, dtype=int) == 1)
    if film_rows.size < 5:
        return 0.0, 0.0, 0.0
    row_r = np.asarray(
        [float(np.mean(np.hypot(surface[ring, 0], surface[ring, 1]))) for ring in rings],
        dtype=float,
    )
    row_z = np.asarray([float(np.mean(surface[ring, 2])) for ring in rings], dtype=float)
    rows = film_rows[np.argsort(row_r[film_rows])]
    r = row_r[rows].copy()
    h = row_z[rows].copy()
    if r.size < 5 or np.any(np.diff(r) <= 0.0):
        return 0.0, 0.0, 0.0

    h_floor = max(TETRA_MIN_LAYER_HEIGHT_M, 0.05e-6)
    h = np.maximum(h, h_floor)
    h_initial = flat_initial_profile_m(config, r)
    mu = max(float(config.viscosity_pa_s) * float(WALL_LUBRICATION_DRAG_FACTOR), 1.0e-30)
    gamma = max(float(config.surface_tension_n_m), 1.0e-30)
    rho_g = float(config.density_kg_m3) * float(config.gravity_m_s2)
    dhdr = np.gradient(h, r, edge_order=2)
    d2hdr2 = np.gradient(dhdr, r, edge_order=2)
    curvature = d2hdr2 + dhdr / np.maximum(r, 1.0e-12)
    pressure = -gamma * curvature + rho_g * (h - h_initial)
    capillary_length = math.sqrt(gamma / max(rho_g, 1.0e-30))
    local_limit = min(r[-1], r[0] + 2.5 * capillary_length)
    candidate = np.flatnonzero(r <= local_limit)
    if candidate.size < 2:
        return 0.0, float(pressure[0]), float(pressure[min(1, pressure.size - 1)])
    source_idx = int(candidate[-1])
    # The liquid bridge is a capillary-suction boundary connected to the first
    # resolved film row through the full local lubrication path.  If the first
    # row is overpressurized by the steep resolved neck, keep a small thin-film
    # fallback proportional to h0/l_c instead of using the full local pressure
    # contrast.  That prevents an artificial rCL freeze without the old
    # pressure-contrast overfeed.
    local_pressure = pressure[candidate]
    primary_dp = max(float(np.max(local_pressure) - pressure[0]), 0.0)
    local_contrast_dp = max(float(np.max(local_pressure) - np.min(local_pressure)), 0.0)
    h0_scale = max(float(config.initial_film_thickness_um) * 1.0e-6, h_floor)
    unresolved_fraction = min(0.10, h0_scale / max(capillary_length, 1.0e-30))
    dp_supply = max(primary_dp, unresolved_fraction * local_contrast_dp)
    if dp_supply <= 0.0:
        return 0.0, float(pressure[0]), float(pressure[min(1, pressure.size - 1)])
    r_face = 0.5 * (r[:source_idx] + r[1 : source_idx + 1])
    h_face = np.maximum(0.5 * (h[:source_idx] + h[1 : source_idx + 1]), h_floor)
    dr_face = np.maximum(r[1 : source_idx + 1] - r[:source_idx], 1.0e-30)
    conductance = 2.0 * math.pi * r_face * h_face**3 / (3.0 * mu)
    resistance = float(np.sum(dr_face / np.maximum(conductance, 1.0e-30)))
    inward_flux_ul_s = float(dp_supply / max(resistance, 1.0e-30) * 1.0e9)
    return inward_flux_ul_s, float(pressure[0]), float(pressure[1])


def mass_limited_contact_line_speed_cap(
    surface: np.ndarray,
    rings: np.ndarray,
    ring_region: np.ndarray,
    config: base.RealMeshEvolutionConfig,
    time_s: float | None,
) -> tuple[float, float, float, float, float, float]:
    """Thin-film mass-flux cap for contact-line advance.

    Cox/Voinov gives the microscopic contact-line mobility, but the spherical
    cap cannot grow faster than the surrounding film can supply liquid.  Use a
    the inward flux computed from the current resolved film-pressure gradient.
    This is a mass-conservation cap on dV_cap/dt, not a validation-curve target.
    """

    if not bool(MASS_LIMITED_CONTACT_LINE_ENABLED):
        return float("inf"), 0.0, 0.0, 0.0
    geom = base.attached_ring_geometry(surface, rings, ring_region)
    contact_r = max(float(geom["contact_radius_m"]), 1.0e-9)
    h0 = max(float(config.initial_film_thickness_um) * 1.0e-6, 1.0e-12)
    mu = max(float(config.viscosity_pa_s) * float(WALL_LUBRICATION_DRAG_FACTOR), 1.0e-30)
    rho_g = max(float(config.density_kg_m3) * float(config.gravity_m_s2), 0.0)
    gamma = max(float(config.surface_tension_n_m), 1.0e-30)
    ell_c = math.sqrt(gamma / max(rho_g, 1.0e-30))
    scale_pressure_gradient = rho_g * h0 / max(ell_c, 1.0e-30)
    scale_flux_m3_s = 2.0 * math.pi * contact_r * (h0**3 / (3.0 * mu)) * scale_pressure_gradient
    film_flux_ul_s, film_inner_pressure_pa, film_next_pressure_pa = computed_outer_film_pressure_inward_flux_ul_s(
        surface,
        rings,
        ring_region,
        config,
    )
    if bool(FILM_PRESSURE_FLUX_CONTACT_LINE_CAP_ENABLED):
        flux_m3_s = max(float(film_flux_ul_s), 0.0) * 1.0e-9
    else:
        flux_m3_s = scale_flux_m3_s
    eps = max(0.25e-6, 1.0e-4 * contact_r)
    rp = min(contact_r + eps, float(config.sphere_radius_mm) * 1.0e-3 * 0.999)
    rm = max(contact_r - eps, float(config.initial_bridge_radius_mm) * 1.0e-3)
    if rp <= rm:
        rm = max(float(config.initial_bridge_radius_mm) * 1.0e-3, contact_r * 0.999)
        rp = contact_r * 1.001
    vp = base.attached_sphere_cap_volume_ul(config, rp) * 1.0e-9
    vm = base.attached_sphere_cap_volume_ul(config, rm) * 1.0e-9
    d_cap_volume_dr = max((vp - vm) / max(rp - rm, 1.0e-30), 1.0e-30)
    sphere_radius = float(config.sphere_radius_mm) * 1.0e-3
    first_contact_r = math.sqrt(max(2.0 * sphere_radius * h0 - h0 * h0, 1.0e-30))
    capture_width = min(
        max(float(getattr(config, "attached_local_capture_width_capillary_lengths", 0.0)), 0.0),
        float(LOCAL_CAPTURE_WIDTH_CAPILLARY_LENGTHS),
    )
    capture_volume_ul = 2.0 * math.pi * first_contact_r * h0 * capture_width * ell_c * 1.0e9
    inventory_ul = bridge_inventory_volume_ul(surface, rings, ring_region, config)
    if inventory_ul <= capture_volume_ul:
        return (
            float("inf"),
            float(flux_m3_s * 1.0e9),
            0.0,
            float(capture_volume_ul),
            float(film_inner_pressure_pa),
            float(film_next_pressure_pa),
        )
    # After the local near-contact reservoir is used, further contact-line
    # motion is limited directly by the current film-pressure flux.  There is
    # no division by an activation factor here; that was the overfeed bug.
    speed_cap = flux_m3_s / d_cap_volume_dr
    return (
        float(max(speed_cap, 0.0)),
        float(flux_m3_s * 1.0e9),
        1.0,
        float(capture_volume_ul),
        float(film_inner_pressure_pa),
        float(film_next_pressure_pa),
    )


def tetra_bottom_reference(
    surface_points: np.ndarray,
    rings: np.ndarray,
    interior_grid: str,
) -> np.ndarray:
    """Place substrate nodes without moving any free-surface vertex.

    The edge fan redistributes only the interior/substrate mesh. Both annular
    boundary radii and every azimuth are retained. A downward surface edge
    fans its higher column into the preceding half-cell as its tangent turns
    vertical. All points remain inside the unchanged piecewise-linear liquid
    boundary: the new substrate point lies in the preceding radial cell and
    its top point is untouched. No minimum physical gap is imposed.
    """

    surface = np.asarray(surface_points, dtype=float)
    bottom = surface.copy()
    bottom[:, 2] = 0.0
    if interior_grid == "vertical":
        return bottom
    if interior_grid != "edge_fan":
        raise ValueError(f"Unknown tetra interior grid: {interior_grid}")
    ids = np.asarray(rings, dtype=int)
    radial = np.linalg.norm(surface[ids, :2], axis=2)
    height = surface[ids, 2]
    radial_step = np.diff(radial, axis=0)
    height_step = np.diff(height, axis=0)
    if (
        not np.all(np.isfinite(radial_step))
        or not np.all(np.isfinite(height_step))
        or np.any(radial_step < 0.0)
        or np.any(height < 0.0)
    ):
        raise RuntimeError("Tetra edge-fan grid requires nondecreasing-radius positive-height surface rings")
    # sin(tangent inclination)^2 is a smooth, dimensionless geometric weight.
    # A horizontal edge keeps vertical columns; an almost vertical downward
    # edge receives the preceding half-cell's interior support. The factor
    # 1/2 is the cell midpoint, not a physical speed/angle/gap bound.
    denominator = radial_step**2 + height_step**2
    inclination_weight = np.divide(
        height_step**2, denominator,
        out=np.zeros_like(height_step), where=denominator > 0.0,
    )
    inclination_weight = np.where(height_step < 0.0, inclination_weight, 0.0)
    bottom_radial = radial.copy()
    bottom_radial[1:-1] -= 0.5 * radial_step[:-1] * inclination_weight[1:]
    ratio = np.divide(
        bottom_radial, radial, out=np.ones_like(radial), where=radial > 0.0
    )
    bottom[ids, :2] = surface[ids, :2] * ratio[:, :, None]
    # Preserve the two domain-boundary circles bit-for-bit.
    bottom[ids[[0, -1]], :2] = surface[ids[[0, -1]], :2]
    return bottom


class TetraFreeSurfaceState:
    """Tetra liquid volume with the free surface as the top boundary."""

    def __init__(self, surface_points: np.ndarray, surface_faces: np.ndarray, rings: np.ndarray):
        self.n_surface = int(surface_points.shape[0])
        self.vertical_elements = max(
            1,
            int(THROUGH_GAP_VERTICAL_ELEMENTS),
        )
        self.interior_grid = str(TETRA_INTERIOR_GRID)
        bottom = tetra_bottom_reference(surface_points, rings, self.interior_grid)
        top = np.asarray(surface_points, dtype=float).copy()
        # Preserve historical node numbering for boundary operators:
        # block 0 is the substrate and block 1 is the free surface. Interior
        # through-gap blocks follow them in increasing height order.
        node_blocks = [bottom, top]
        for layer in range(1, self.vertical_elements):
            fraction = float(layer) / float(self.vertical_elements)
            node_blocks.append((1.0 - fraction) * bottom + fraction * top)
        self.nodes = np.vstack(node_blocks)
        self.tets = self._build_layer_tets(np.asarray(rings, dtype=np.int32))
        self._orient_negative_tetrahedra()
        self.surface_faces = np.asarray(surface_faces, dtype=np.int32)
        self.rings = np.asarray(rings, dtype=np.int32)
        self.velocities = np.zeros_like(self.nodes)
        self.bottom_reference = np.array(bottom, copy=True)
        self.outer_surface_reference_z = np.maximum(
            np.array(surface_points[self.rings[-1], 2], copy=True),
            TETRA_MIN_LAYER_HEIGHT_M,
        )
        self.supply_budget_ul = 0.0
        self.case153_momentum_mode = "dynamic"

    @property
    def top(self) -> slice:
        return slice(self.n_surface, 2 * self.n_surface)

    def surface_points(self) -> np.ndarray:
        return self.nodes[self.top]

    def set_surface_points(self, points: np.ndarray) -> None:
        surface = np.asarray(points, dtype=float)
        if self.interior_grid == "edge_fan":
            self.bottom_reference = tetra_bottom_reference(
                surface, self.rings, self.interior_grid
            )
        self.nodes[self.top] = surface
        self.nodes[: self.n_surface] = self.bottom_reference
        for layer in range(1, self.vertical_elements):
            fraction = float(layer) / float(self.vertical_elements)
            block = layer + 1
            block_slice = slice(
                block * self.n_surface,
                (block + 1) * self.n_surface,
            )
            self.nodes[block_slice] = (
                (1.0 - fraction) * self.bottom_reference
                + fraction * surface
            )
        self.velocities[: self.n_surface] = 0.0
        if self.interior_grid == "edge_fan":
            # Interior ALE coordinates change the best prism diagonal. Keep
            # the numerical connectivity on the current interior grid rather
            # than retaining a positive but collapsed legacy split.
            self.tets = self._build_layer_tets(self.rings)
            self._orient_negative_tetrahedra()

    def node_block_for_vertical_layer(self, layer: int) -> int:
        """Map physical bottom-to-top layer numbering to stored node blocks."""

        layer_index = int(layer)
        if not 0 <= layer_index <= self.vertical_elements:
            raise IndexError("vertical layer is outside the mesh")
        if layer_index == 0:
            return 0
        if layer_index == self.vertical_elements:
            return 1
        return layer_index + 1

    def column_vertex_ids(self, surface_ids: np.ndarray) -> np.ndarray:
        """Return all through-gap vertices belonging to surface columns."""

        ids = np.asarray(surface_ids, dtype=int).reshape(-1)
        blocks = [
            self.node_block_for_vertical_layer(layer)
            for layer in range(self.vertical_elements + 1)
        ]
        return np.concatenate(
            [block * self.n_surface + ids for block in blocks]
        )

    def repair_tetra_connectivity(self) -> dict[str, float]:
        """Rebuild the layered tetra split when sliver elements appear."""

        before = mesh_quality(self.nodes, self.tets)
        if (
            float(before["negative_volume_count"]) == 0.0
            and float(before["min_volume_m3"]) > 0.0
        ):
            return {
                "tet_repair_applied": 0.0,
                "tet_repair_min_before_m3": float(before["min_volume_m3"]),
                "tet_repair_min_after_m3": float(before["min_volume_m3"]),
                "tet_repair_negative_after": float(before["negative_volume_count"]),
            }
        self.tets = self._build_layer_tets(self.rings)
        # ``tet_cell_volumes`` is intentionally absolute-valued and therefore
        # cannot orient connectivity.  Near a zero-volume axis/collocation
        # cell, the scalar split selection and the vectorized quality audit
        # can disagree by one rounding bit.  Finish the rebuild using the
        # signed triple product consumed by the FEM operator itself.  Swapping
        # two indices changes only element orientation, never a node or the
        # accepted PR35/PR37 displacement.
        self._orient_negative_tetrahedra()
        after = mesh_quality(self.nodes, self.tets)
        return {
            "tet_repair_applied": 1.0,
            "tet_repair_min_before_m3": float(before["min_volume_m3"]),
            "tet_repair_min_after_m3": float(after["min_volume_m3"]),
            "tet_repair_negative_after": float(after["negative_volume_count"]),
        }

    def _orient_negative_tetrahedra(self) -> int:
        """Give every nondegenerate tetrahedron positive connectivity."""

        if self.tets.size == 0:
            return 0
        tet_points = np.asarray(self.nodes[self.tets], dtype=float)
        signed_volume = np.einsum(
            "ij,ij->i",
            tet_points[:, 1] - tet_points[:, 0],
            np.cross(
                tet_points[:, 2] - tet_points[:, 0],
                tet_points[:, 3] - tet_points[:, 0],
            ),
        ) / 6.0
        negative = signed_volume < 0.0
        count = int(np.count_nonzero(negative))
        if count:
            first = self.tets[negative, 0].copy()
            self.tets[negative, 0] = self.tets[negative, 1]
            self.tets[negative, 1] = first
            # A cell whose exact volume is zero to working precision can
            # retain a negative sign after the simple swap because the
            # signed triple product is re-expanded about a different vertex.
            # Select the numerically best orientation among the 24 equivalent
            # index permutations for only those still-negative cells.  This
            # cannot alter the tetrahedron's vertex set or any physical node.
            repaired_points = np.asarray(
                self.nodes[self.tets[negative]], dtype=float
            )
            repaired_signed = np.einsum(
                "ij,ij->i",
                repaired_points[:, 1] - repaired_points[:, 0],
                np.cross(
                    repaired_points[:, 2] - repaired_points[:, 0],
                    repaired_points[:, 3] - repaired_points[:, 0],
                ),
            ) / 6.0
            remaining_local = np.flatnonzero(repaired_signed < 0.0)
            negative_indices = np.flatnonzero(negative)
            permutations = tuple(itertools.permutations(range(4)))
            for local_index in remaining_local:
                global_index = int(negative_indices[local_index])
                original = self.tets[global_index].copy()
                best = original
                best_signed = -math.inf
                for permutation in permutations:
                    candidate = original[np.asarray(permutation, dtype=int)]
                    points = self.nodes[candidate]
                    candidate_signed = float(
                        np.dot(
                            points[1] - points[0],
                            np.cross(
                                points[2] - points[0],
                                points[3] - points[0],
                            ),
                        )
                        / 6.0
                    )
                    if candidate_signed > best_signed:
                        best_signed = candidate_signed
                        best = candidate
                self.tets[global_index] = best
        return count

    def volume_ul(self) -> float:
        return float(np.sum(tet_cell_volumes(self.nodes, self.tets)) * 1.0e9)

    def _build_layer_tets(self, rings: np.ndarray) -> np.ndarray:
        if self.interior_grid == "edge_fan":
            return self._build_edge_fan_tets(rings)
        n_theta = int(rings.shape[1])
        tets: list[tuple[int, int, int, int]] = []

        def raw_volume(tet: tuple[int, int, int, int]) -> float:
            p0 = self.nodes[tet[0]]
            p1 = self.nodes[tet[1]]
            p2 = self.nodes[tet[2]]
            p3 = self.nodes[tet[3]]
            ax, ay, az = p1 - p0
            bx, by, bz = p2 - p0
            cx, cy, cz = p3 - p0
            return float(
                (
                    ax * (by * cz - bz * cy)
                    + ay * (bz * cx - bx * cz)
                    + az * (bx * cy - by * cx)
                )
                / 6.0
            )

        def choose_split(
            split_a: tuple[tuple[int, int, int, int], ...],
            split_b: tuple[tuple[int, int, int, int], ...],
        ) -> tuple[tuple[int, int, int, int], ...]:
            # Each candidate volume was previously evaluated once for split
            # selection and then a second time to orient the chosen split.
            # Reuse the identical first evaluations: connectivity and Heron
            # geometry are unchanged, while mesh construction avoids six
            # redundant determinant evaluations per layered prism.
            volumes_a = tuple(raw_volume(tet) for tet in split_a)
            volumes_b = tuple(raw_volume(tet) for tet in split_b)
            min_a = min(abs(volume) for volume in volumes_a)
            min_b = min(abs(volume) for volume in volumes_b)
            if min_b > min_a:
                chosen, chosen_volumes = split_b, volumes_b
            else:
                chosen, chosen_volumes = split_a, volumes_a
            return tuple(
                tet if volume >= 0.0 else (tet[1], tet[0], tet[2], tet[3])
                for tet, volume in zip(chosen, chosen_volumes, strict=True)
            )

        def node(layer: int, idx: int) -> int:
            block = self.node_block_for_vertical_layer(layer)
            return block * self.n_surface + int(idx)

        for layer in range(self.vertical_elements):
            for i in range(rings.shape[0] - 1):
                for j in range(n_theta):
                    jp = (j + 1) % n_theta
                    b00 = node(layer, rings[i, j])
                    b10 = node(layer, rings[i + 1, j])
                    b11 = node(layer, rings[i + 1, jp])
                    b01 = node(layer, rings[i, jp])
                    t00 = node(layer + 1, rings[i, j])
                    t10 = node(layer + 1, rings[i + 1, j])
                    t11 = node(layer + 1, rings[i + 1, jp])
                    t01 = node(layer + 1, rings[i, jp])
                    split_a = (
                        (b00, b10, b11, t11),
                        (b00, b11, b01, t11),
                        (b00, b01, t01, t11),
                        (b00, t01, t00, t11),
                        (b00, t00, t10, t11),
                        (b00, t10, b10, t11),
                    )
                    split_b = (
                        (b11, b01, b00, t00),
                        (b11, b00, b10, t00),
                        (b11, b10, t10, t00),
                        (b11, t10, t11, t00),
                        (b11, t11, t01, t00),
                        (b11, t01, b01, t00),
                    )
                    tets.extend(choose_split(split_a, split_b))
        return np.asarray(tets, dtype=np.int32)

    def _build_edge_fan_tets(self, rings: np.ndarray) -> np.ndarray:
        """Select the existing two prism splits on current ALE coordinates.

        This is the same six-tetrahedron construction as the vertical grid,
        evaluated in batches so remeshing does not add a Python cell loop to
        every physical step. It adds no vertices or boundary faces.
        """

        ids = np.asarray(rings, dtype=np.int32)
        a = ids[:-1].reshape(-1)
        b = ids[1:].reshape(-1)
        c = np.roll(ids[1:], -1, axis=1).reshape(-1)
        d = np.roll(ids[:-1], -1, axis=1).reshape(-1)
        layers = []
        for layer in range(self.vertical_elements):
            bottom = self.node_block_for_vertical_layer(layer) * self.n_surface
            top = self.node_block_for_vertical_layer(layer + 1) * self.n_surface
            b00, b10, b11, b01 = (bottom + v for v in (a, b, c, d))
            t00, t10, t11, t01 = (top + v for v in (a, b, c, d))
            split_a = np.stack(
                [np.stack(tet, axis=1) for tet in (
                    (b00, b10, b11, t11), (b00, b11, b01, t11),
                    (b00, b01, t01, t11), (b00, t01, t00, t11),
                    (b00, t00, t10, t11), (b00, t10, b10, t11),
                )], axis=1,
            )
            split_b = np.stack(
                [np.stack(tet, axis=1) for tet in (
                    (b11, b01, b00, t00), (b11, b00, b10, t00),
                    (b11, b10, t10, t00), (b11, t10, t11, t00),
                    (b11, t11, t01, t00), (b11, t01, b01, t00),
                )], axis=1,
            )

            def signed_volumes(tet_ids):
                points = self.nodes[tet_ids]
                return np.einsum(
                    "...i,...i->...", points[..., 1, :] - points[..., 0, :],
                    np.cross(points[..., 2, :] - points[..., 0, :],
                             points[..., 3, :] - points[..., 0, :]),
                ) / 6.0

            va, vb = signed_volumes(split_a), signed_volumes(split_b)
            use_b = np.min(np.abs(vb), axis=1) > np.min(np.abs(va), axis=1)
            selected = np.where(use_b[:, None, None], split_b, split_a).reshape(-1, 4)
            negative = np.where(use_b[:, None], vb, va).reshape(-1) < 0.0
            first = selected[negative, 0].copy()
            selected[negative, 0] = selected[negative, 1]
            selected[negative, 1] = first
            layers.append(selected)
        return np.concatenate(layers).astype(np.int32, copy=False)


def mesh_label(step: int, time_s: float) -> str:
    return f"step{int(step):07d}_t{float(time_s):0.4f}s".replace(".", "p")


def _faces_from_rings(rings: np.ndarray) -> np.ndarray:
    faces: list[tuple[int, int, int]] = []
    n_r, n_t = rings.shape
    for i in range(n_r - 1):
        for j in range(n_t):
            jp = (j + 1) % n_t
            a = int(rings[i, j])
            b = int(rings[i + 1, j])
            c = int(rings[i + 1, jp])
            d = int(rings[i, jp])
            faces.append((a, b, c))
            faces.append((a, c, d))
    return np.asarray(faces, dtype=np.int32)


def initial_surface_mesh(config: base.RealMeshEvolutionConfig, operators: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prescribed_profiles = (
        INITIAL_BRIDGE_PROFILE_RADIUS_M,
        INITIAL_BRIDGE_PROFILE_HEIGHT_M,
        INITIAL_FILM_PROFILE_RADIUS_M,
        INITIAL_FILM_PROFILE_HEIGHT_M,
    )
    if all(value is not None for value in prescribed_profiles):
        bridge_r = np.asarray(
            INITIAL_BRIDGE_PROFILE_RADIUS_M,
            dtype=float,
        ).reshape(-1)
        bridge_h = np.asarray(
            INITIAL_BRIDGE_PROFILE_HEIGHT_M,
            dtype=float,
        ).reshape(-1)
        film_r = np.asarray(
            INITIAL_FILM_PROFILE_RADIUS_M,
            dtype=float,
        ).reshape(-1)
        film_h = np.asarray(
            INITIAL_FILM_PROFILE_HEIGHT_M,
            dtype=float,
        ).reshape(-1)
        if (
            bridge_r.size < 4
            or film_r.size < 8
            or bridge_r.shape != bridge_h.shape
            or film_r.shape != film_h.shape
            or np.any(~np.isfinite(bridge_r))
            or np.any(~np.isfinite(bridge_h))
            or np.any(~np.isfinite(film_r))
            or np.any(~np.isfinite(film_h))
            or np.any(np.diff(bridge_r) <= 0.0)
            or np.any(np.diff(film_r) <= 0.0)
            or float(film_r[0]) <= float(bridge_r[-1])
        ):
            raise ValueError("invalid prescribed nonzero initial surface")
        if SINGLE_MATERIAL_JUNCTION_RING_ENABLED:
            radial = np.concatenate((bridge_r, film_r[1:]))
            height = np.concatenate((bridge_h, film_h[1:]))
        else:
            radial = np.concatenate((bridge_r, film_r))
            height = np.concatenate((bridge_h, film_h))
        n_bridge = int(bridge_r.size)
    else:
        h0 = float(config.initial_film_thickness_um) * 1.0e-6
        substrate_r = float(config.substrate_radius_mm) * 1.0e-3
        contact_r = max(float(config.initial_bridge_radius_mm) * 1.0e-3, 1.0e-6)
        seed_rim = max(0.050e-3, 6.0 * contact_r)
        if (
            SINGLE_MATERIAL_JUNCTION_RING_ENABLED
            and SINGLE_MATERIAL_JUNCTION_EXTENDED_SEED_ENABLED
        ):
            # Case153_Fcox's initial ALE bridge support reaches the capillary
            # length. Removing its duplicate junction vertex must not also
            # shrink the physical bridge seed to the old 0.147-mm mesh stub.
            capillary_length = math.sqrt(
                float(config.surface_tension_n_m)
                / (float(config.density_kg_m3) * float(config.gravity_m_s2))
            )
            bridge_gap = max(
                0.08e-3,
                0.93 * capillary_length,
                0.20 * contact_r,
                1.5 * h0,
            )
            seed_rim = min(contact_r + bridge_gap, substrate_r - 0.25e-3)
        n_bridge = 8
        bridge_r = np.linspace(contact_r, seed_rim, n_bridge)
        bridge_h = np.full_like(bridge_r, h0)
        bridge_h[0] = float(config.sphere_bottom_z_mm) * 1.0e-3
        n_film = max(int(config.profile_nodes), 64)
        film_r = np.linspace(seed_rim * 1.0001, substrate_r, n_film)
        film_h = flat_initial_profile_m(config, film_r)
        if SINGLE_MATERIAL_JUNCTION_RING_ENABLED:
            radial = np.concatenate((bridge_r, film_r[1:]))
            height = np.concatenate((bridge_h, film_h[1:]))
        else:
            radial = np.concatenate((bridge_r, film_r))
            height = np.concatenate((bridge_h, film_h))
    n_theta = int(config.azimuthal_nodes)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    points = np.zeros((radial.size * n_theta, 3), dtype=float)
    rings = np.zeros((radial.size, n_theta), dtype=np.int32)
    for i, (r, z) in enumerate(zip(radial, height)):
        ids = np.arange(i * n_theta, (i + 1) * n_theta, dtype=np.int32)
        rings[i] = ids
        points[ids, 0] = r * np.cos(theta)
        points[ids, 1] = r * np.sin(theta)
        points[ids, 2] = z
    faces = _faces_from_rings(rings)
    ring_region = np.ones(radial.size, dtype=np.int32)
    ring_region[:n_bridge] = 0
    return points, faces, rings, ring_region


def sphere_tangent_vectors(points: np.ndarray, ids: np.ndarray, config: base.RealMeshEvolutionConfig) -> np.ndarray:
    xyz = np.asarray(points, dtype=float)[np.asarray(ids, dtype=int)]
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    radial = np.zeros((len(ids), 3), dtype=float)
    ok = radius > 1.0e-30
    radial[ok, 0] = xyz[ok, 0] / radius[ok]
    radial[ok, 1] = xyz[ok, 1] / radius[ok]
    sphere_radius = float(config.sphere_radius_mm) * 1.0e-3
    axial = np.sqrt(np.maximum(sphere_radius * sphere_radius - radius * radius, 1.0e-30))
    tangent = radial * (axial / sphere_radius)[:, None]
    tangent[:, 2] = radius / sphere_radius
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1.0e-30)[:, None]
    return tangent


def velocity_limiter(surface_velocity: np.ndarray, surface_points: np.ndarray, config: base.RealMeshEvolutionConfig, dt_s: float) -> tuple[np.ndarray, float]:
    r = np.hypot(surface_points[:, 0], surface_points[:, 1])
    theta = np.arctan2(surface_points[:, 1], surface_points[:, 0])
    radial = surface_velocity[:, 0] * np.cos(theta) + surface_velocity[:, 1] * np.sin(theta)
    tangential = -surface_velocity[:, 0] * np.sin(theta) + surface_velocity[:, 1] * np.cos(theta)
    unique_r = np.unique(np.round(r, decimals=12))
    dr = float(np.nanmedian(np.diff(unique_r))) if unique_r.size > 1 else 2.0e-6
    cfl = max(CFL_SAFETY_FACTOR * dr / max(float(dt_s), 1.0e-30), 2.0e-5)
    configured_radial = float(config.max_radial_speed_um_s) * 1.0e-6
    configured_vertical = float(config.max_vertical_speed_um_s) * 1.0e-6
    radial_limit = cfl if configured_radial <= 0.0 else min(configured_radial, cfl)
    vertical_limit = cfl if configured_vertical <= 0.0 else min(configured_vertical, cfl)
    radial_limited = np.clip(radial, -radial_limit, radial_limit)
    tangential_limited = np.clip(tangential, -radial_limit, radial_limit)
    z_limited = np.clip(surface_velocity[:, 2], -vertical_limit, vertical_limit)
    limited = np.zeros_like(surface_velocity)
    limited[:, 0] = radial_limited * np.cos(theta) - tangential_limited * np.sin(theta)
    limited[:, 1] = radial_limited * np.sin(theta) + tangential_limited * np.cos(theta)
    limited[:, 2] = z_limited
    limited[~np.isfinite(limited)] = 0.0
    raw_max = float(np.max(np.linalg.norm(surface_velocity, axis=1))) if surface_velocity.size else 0.0
    return limited, raw_max


def cox_dynamic_angle_upper_bound_rad(config: base.RealMeshEvolutionConfig) -> float:
    """No finite replacement ceiling is introduced by the opt-out branch."""
    if not bool(COX_DYNAMIC_ANGLE_CEILING_ENABLED):
        return float("inf")
    return float(config.dynamic_contact_angle_max_deg) * math.pi / 180.0


def cox_voinov_speed_cap(config: base.RealMeshEvolutionConfig) -> float:
    if not bool(COX_DYNAMIC_ANGLE_CEILING_ENABLED):
        return float("inf")
    theta_eq = float(config.contact_angle_deg) * math.pi / 180.0
    theta_max = float(config.dynamic_contact_angle_max_deg) * math.pi / 180.0
    log_factor = math.log(
        max(
            float(config.contact_line_cox_macro_length_m)
            / max(float(config.contact_line_cox_slip_length_m), 1.0e-30),
            math.e,
        )
    )
    return (
        float(config.surface_tension_n_m)
        / max(float(config.viscosity_pa_s), 1.0e-30)
        * max(theta_max**3 - theta_eq**3, 0.0)
        / max(9.0 * log_factor, 1.0e-30)
    )


def physical_lubrication_stiffness(
    state: TetraFreeSurfaceState,
    solve_tets: np.ndarray,
    ring_region: np.ndarray,
    config: base.RealMeshEvolutionConfig,
    *,
    velocity_order: int = 1,
) -> tuple[sparse.csr_matrix, dict[str, float]]:
    """Return the physical ``K_lub(h)`` and auditable diagnostics.

    The ordinary PR35 Cauchy block retains the measured viscosity ``mu``.
    This additional block uses the no-slip/shear-free thin-film mobility
    coefficient ``beta=3*mu/h**2``. It replaces the old extra ``3*mu`` proxy
    with its physical in-plane thin-film counterpart; it is not algebraically
    equivalent for normal motion. A changing local gap now changes the
    resistance through the derived ``h**-2`` law.
    """

    shape = (3 * len(state.nodes), 3 * len(state.nodes))
    model = str(LUBRICATION_RESISTANCE_MODEL).strip().lower()
    inactive = {
        "lubrication_resistance_active": 0.0,
        "lubrication_resistance_coefficient": 0.0,
        "lubrication_resistance_gap_min_m": 0.0,
        "lubrication_resistance_gap_max_m": 0.0,
        "lubrication_resistance_beta_min_pa_s_m2": 0.0,
        "lubrication_resistance_beta_max_pa_s_m2": 0.0,
        "lubrication_resistance_operator_l2_n_s_m": 0.0,
        "lubrication_resistance_film_tet_count": 0.0,
    }
    if model == "none":
        return sparse.csr_matrix(shape, dtype=float), inactive
    if model != "depth_averaged_free_surface":
        raise ValueError(
            "LUBRICATION_RESISTANCE_MODEL must be 'none' or "
            "'depth_averaged_free_surface'"
        )
    if not math.isclose(
        float(WALL_LUBRICATION_DRAG_FACTOR),
        1.0,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError(
            "Gap-dependent K_lub requires wall-drag=1 so the old uniform "
            "viscosity multiplier is not counted at the same time"
        )

    tet_arr = np.asarray(solve_tets, dtype=int).reshape((-1, 4))
    surface_height = np.asarray(state.surface_points()[:, 2], dtype=float)
    column_nodes = np.mod(tet_arr, state.n_surface)
    # K_lub(h) is the depth-averaged resistance of the thin film above the
    # planar substrate.  It must not be assembled on bridge/contact cells:
    # their small sphere clearance is governed by the separate Cox-wedge
    # operator and is not a collapsed substrate film.  Keep only tetrahedra
    # whose complete vertical footprint belongs to the film topology.
    surface_is_film = np.zeros(state.n_surface, dtype=bool)
    film_rows = np.flatnonzero(np.asarray(ring_region, dtype=int) == 1)
    if film_rows.size:
        surface_is_film[
            np.asarray(state.rings[film_rows], dtype=int).reshape(-1)
        ] = True
    film_tet = np.all(surface_is_film[column_nodes], axis=1)
    tet_arr = tet_arr[film_tet]
    column_nodes = column_nodes[film_tet]
    if tet_arr.size == 0:
        return sparse.csr_matrix(shape, dtype=float), inactive
    local_gap = np.mean(surface_height[column_nodes], axis=1)
    if (
        np.any(~np.isfinite(local_gap))
        or np.any(local_gap < TETRA_MIN_LAYER_HEIGHT_M)
    ):
        raise RuntimeError(
            "The physical lubrication operator found a non-admissible local "
            "gap; the step is rejected rather than clipping h or beta"
        )

    coefficient = float(LUBRICATION_RESISTANCE_COEFFICIENT)
    viscosity = float(config.viscosity_pa_s)
    matrix = tetra_depth_averaged_lubrication_stiffness(
        state.nodes,
        tet_arr,
        local_gap,
        viscosity,
        mobility_coefficient=coefficient,
        velocity_order=int(velocity_order),
    )
    beta = coefficient * viscosity / local_gap**2
    return matrix, {
        "lubrication_resistance_active": 1.0,
        "lubrication_resistance_coefficient": coefficient,
        "lubrication_resistance_gap_min_m": float(np.min(local_gap)),
        "lubrication_resistance_gap_max_m": float(np.max(local_gap)),
        "lubrication_resistance_beta_min_pa_s_m2": float(np.min(beta)),
        "lubrication_resistance_beta_max_pa_s_m2": float(np.max(beta)),
        "lubrication_resistance_operator_l2_n_s_m": float(
            sparse.linalg.norm(matrix)
        ),
        "lubrication_resistance_film_tet_count": float(len(tet_arr)),
    }


def solve_tetra_velocity(
    state: TetraFreeSurfaceState,
    ring_region: np.ndarray,
    config: base.RealMeshEvolutionConfig,
    dt_s: float | None,
    time_s: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return solved velocity for a trial, or the release acceleration for dt_s=None.

    The release call uses a private mesh copy, the same force assembly and
    constraints, and no contact-angle continuation or integration history.
    """
    if state.interior_grid == "edge_fan":
        # Rehydrate an older checkpoint onto the selected numerical space.
        # The saved top boundary is retained exactly, including both distinct
        # junction rings.  No equilibrium surface is reconstructed here.
        state.set_surface_points(state.surface_points().copy())
    bridge_ale_diag = {}
    if ONEPOINT_BRIDGE_ALE_RESAMPLING_ENABLED:
        from .onepoint_bridge_ale import redistribute_bridge_before_force_assembly
        bridge_ale_diag = redistribute_bridge_before_force_assembly(state, ring_region, config)
    repair_diag = state.repair_tetra_connectivity()
    surface = state.surface_points()
    if dt_s is not None:
        theta_star_diag = free_angle_theta_core.solve_theta_max(
            state,
            surface,
            state.rings,
            ring_region,
            config,
            base.attached_ring_geometry,
            bridge_inventory_volume_ul,
            time_s,
        )
        # Expose the pressure belonging to the same current free-angle BVP.  The
        # partitioned wet-film observable reads it during this trial; an accepted
        # force step still remains the only route by which geometry is committed.
        state.case153_current_free_angle_pressure_jump_pa = float(
            theta_star_diag["free_angle_pressure_jump_pa"]
        )
        state.case153_current_free_angle_pressure_success = bool(
            float(theta_star_diag["free_angle_solve_success"]) > 0.5
        )
        state.case153_current_free_angle_theta_deg = float(
            theta_star_diag["theta_star_deg"]
        )
        if bool(FREE_ANGLE_THETA_MAX_ENABLED):
            config = replace(
                config,
                dynamic_contact_angle_max_deg=float(
                    theta_star_diag["theta_star_deg"]
                ),
            )
    geom = base.attached_ring_geometry(surface, state.rings, ring_region)
    contact_ids = np.asarray(geom["contact_ring"], dtype=int)
    outer_ids = np.asarray(state.rings[-1], dtype=int)

    surface_force, surface_area, surface_pressure = cotangent_surface_tension_forces(
        surface,
        state.surface_faces,
        float(config.surface_tension_n_m),
    )
    top = slice(state.n_surface, 2 * state.n_surface)
    F_external = np.zeros_like(state.nodes)
    F_external[top] += surface_force

    tangents = sphere_tangent_vectors(surface, contact_ids, config)
    line_lengths = ring_segment_lengths(surface[contact_ids])
    wall_force = np.zeros_like(tangents)
    if bool(INCLUDE_YOUNG_WALL_FORCE):
        wall_force = (
            float(config.surface_tension_n_m)
            * math.cos(float(config.contact_angle_deg) * math.pi / 180.0)
            * line_lengths[:, None]
            * tangents
        )
    initial_contact_momentum_speed = np.zeros(
        len(contact_ids),
        dtype=float,
    )
    if (
        bool(INITIALIZE_CONTACT_MOMENTUM_FROM_COX_GEOMETRY)
        and float(time_s) <= 1.0e-14
        and contact_ids.size
        and float(
            np.max(
                np.linalg.norm(
                    state.velocities[top][contact_ids],
                    axis=1,
                )
            )
        )
        <= 1.0e-14
    ):
        initial_tangent_traction = (
            np.einsum(
                "ij,ij->i",
                surface_force[contact_ids],
                tangents,
            )
            / np.maximum(line_lengths, 1.0e-30)
        )
        initial_cosine = np.clip(
            -initial_tangent_traction
            / max(float(config.surface_tension_n_m), 1.0e-30),
            -1.0,
            1.0,
        )
        initial_theta = np.arccos(initial_cosine)
        if float(INITIAL_CONTACT_MOMENTUM_M_S) > 0.0:
            initial_contact_momentum_speed = np.full(
                len(contact_ids),
                float(INITIAL_CONTACT_MOMENTUM_M_S),
                dtype=float,
            )
        else:
            initial_contact_momentum_speed = np.asarray(
                [
                    cox_inverse_contact_line_speed(
                        theta_geo_rad=float(theta),
                        theta_eq_rad=(
                            float(config.contact_angle_deg)
                            * math.pi
                            / 180.0
                        ),
                        viscosity_pa_s=float(config.viscosity_pa_s),
                        surface_tension_n_m=float(
                            config.surface_tension_n_m
                        ),
                        macro_length_m=float(
                            config.contact_line_cox_macro_length_m
                        ),
                        slip_length_m=float(
                            config.contact_line_cox_slip_length_m
                        ),
                    )
                    for theta in initial_theta
                ],
                dtype=float,
            )
            initial_contact_momentum_speed = np.clip(
                initial_contact_momentum_speed,
                0.0,
                cox_voinov_speed_cap(config),
            )
        state.velocities[
            state.n_surface + contact_ids
        ] = initial_contact_momentum_speed[:, None] * tangents
    F_Cox_contact, theta_dyn, slide_speed = cox_contact_line_force_ring(
        points_m=surface[contact_ids],
        velocities_m_s=state.velocities[top][contact_ids],
        line_direction=tangents,
        slide_direction=tangents,
        surface_tension_n_m=float(config.surface_tension_n_m),
        theta_eq_rad=float(config.contact_angle_deg) * math.pi / 180.0,
        viscosity_pa_s=float(config.viscosity_pa_s),
        macro_length_m=float(config.contact_line_cox_macro_length_m),
        slip_length_m=float(config.contact_line_cox_slip_length_m),
        min_angle_rad=float(config.dynamic_contact_angle_min_deg) * math.pi / 180.0,
        max_angle_rad=cox_dynamic_angle_upper_bound_rad(config),
        force_law=COX_FORCE_LAW,
    )
    # Evaluate the conservative film-supply active set on the same old state
    # used to assemble PR35.  If it becomes active, its speed bound is imposed
    # below by a contact-ring force reaction and the momentum block is solved
    # again.  No returned velocity component is overwritten.
    solver_mass_supply_speed_cap = float("inf")
    solver_mass_supply_flux_ul_s = 0.0
    solver_mass_supply_activation = 0.0
    solver_local_capture_volume_ul = 0.0
    solver_film_pressure_inner_pa = 0.0
    solver_film_pressure_next_pa = 0.0
    if contact_ids.size:
        (
            solver_mass_supply_speed_cap,
            solver_mass_supply_flux_ul_s,
            solver_mass_supply_activation,
            solver_local_capture_volume_ul,
            solver_film_pressure_inner_pa,
            solver_film_pressure_next_pa,
        ) = mass_limited_contact_line_speed_cap(
            surface,
            state.rings,
            ring_region,
            config,
            time_s=time_s,
        )
    F_external[state.n_surface + contact_ids] += wall_force
    # The ring load above uses the accepted velocity on the assembly mesh.
    # Include it exactly once, either here or in the implicit traction solve.
    implicit_cox_this_step = bool(IMPLICIT_COX_FORCE_SOLVE_ENABLED
                                  and getattr(state, "case175_cox_uses_new_velocity", True))
    if not implicit_cox_this_step:
        F_external[state.n_surface + contact_ids] += F_Cox_contact

    tet_volumes, volume_matrix = tet_volume_matrix_sparse(state.nodes, state.tets)
    solve_tets = state.tets[np.asarray(tet_volumes, dtype=float) > 1.0e-30]
    if solve_tets.size == 0:
        solve_tets = state.tets
    density = float(config.density_kg_m3)
    M_diag = lump_tet_masses(len(state.nodes), state.tets, tet_volumes, density)
    mass_discretization = state.mass_discretization
    mass_matrix = None
    if mass_discretization == "consistent":
        from velocity_remap_and_mass import scalar_mass_from_volumes

        raw_mass = lump_tet_masses(len(state.nodes), state.tets, tet_volumes, density, floor_kg=0.0)
        assembled = scalar_mass_from_volumes(len(state.nodes), state.tets, density*tet_volumes)
        mass_matrix = ((assembled+assembled.T)*0.5+sparse.diags(M_diag-raw_mass)).tocsr()
    F_external[:, 2] += -M_diag * float(config.gravity_m_s2)
    rho_g = (0., 0., -density * float(config.gravity_m_s2))
    constrained = np.zeros(state.nodes.shape[0], dtype=bool)
    constrained[: state.n_surface] = True
    constrained[state.column_vertex_ids(outer_ids)] = True
    # Optional explicitly meshed solid wall (used by the full-domain
    # one-point case). These are no-slip boundaries of the same PR35 domain,
    # not an extra traction, velocity clip, or contact-line prescription.
    extra_fixed = np.asarray(getattr(state, "extra_fixed_vertices", ()), dtype=int)
    constrained[extra_fixed] = True
    tangent_vertex_directions = np.zeros_like(state.nodes)
    tangent_vertex_directions[
        state.n_surface + contact_ids
    ] = tangents
    if dt_s is None:
        # The release force always uses the at-rest Cox traction. In the
        # explicit branch it was already included in F_external above.
        if implicit_cox_this_step:
            F_external[state.n_surface + contact_ids] += F_Cox_contact
        acceleration = release_acceleration_from_rest(
            points=state.nodes, tets=solve_tets, velocities_m_s=state.velocities,
            external_forces_n=F_external, masses_kg=M_diag, consistent_p1_mass_kg=mass_matrix,
            gravity_force_density_n_m3=rho_g,
            constrained_vertices=constrained, tangent_vertex_directions=tangent_vertex_directions,
            axisymmetry_tolerance_m=AXISYMMETRY_TOLERANCE_M)
        return acceleration, {}

    if bool(ADAPTIVE_INERTIA_BLEND_ENABLED):
        raise RuntimeError("case153_Fma must not enable an inertia weight")
    # The implicit PR35 equation uses M*(u_new-u_old)/dt without a weight.
    mode_before = "dynamic"

    effective_viscosity = float(config.viscosity_pa_s) * WALL_LUBRICATION_DRAG_FACTOR
    dt_K_gamma, lubrication_diag = physical_lubrication_stiffness(
        state,
        solve_tets,
        ring_region,
        config,
        velocity_order=(
            1 if bool(ENFORCE_EXACT_AXISYMMETRIC_PR35) else 2
        ),
    )
    sphere_wedge_stiffness_l2 = 0.0
    sphere_wedge_zeta_mean = 0.0
    sphere_wedge_cutoff_mean_m = 0.0
    sphere_wedge_logarithm_mean = 0.0
    if bool(SPHERE_WEDGE_LUBRICATION_ENABLED) and contact_ids.size:
        declared_macro_length = max(
            float(config.contact_line_cox_macro_length_m),
            1.0e-30,
        )
        slip_length = max(
            float(config.contact_line_cox_slip_length_m),
            1.0e-30,
        )
        cutoff_length = np.full(
            len(contact_ids),
            declared_macro_length,
            dtype=float,
        )
        if bool(SPHERE_WEDGE_UNRESOLVED_ONLY):
            bridge_rows = np.flatnonzero(
                np.asarray(ring_region, dtype=int) == 0
            )
            if bridge_rows.size >= 2:
                contact_row = int(bridge_rows[0])
                neighbor_row = int(bridge_rows[1])
                contact_ring = np.asarray(
                    state.rings[contact_row],
                    dtype=int,
                )
                neighbor_ring = np.asarray(
                    state.rings[neighbor_row],
                    dtype=int,
                )
                local_edge = np.linalg.norm(
                    surface[neighbor_ring] - surface[contact_ring],
                    axis=1,
                )
                cutoff_length = np.minimum(
                    cutoff_length,
                    np.maximum(local_edge, math.e * slip_length),
                )
        logarithm = np.maximum(
            np.log(cutoff_length / slip_length),
            1.0,
        )
        minimum_resolved_angle = max(
            slip_length / float(np.max(cutoff_length)),
            1.0e-12,
        )
        wedge_angle = np.maximum(
            np.abs(np.asarray(theta_dyn, dtype=float)),
            minimum_resolved_angle,
        )
        wedge_zeta = (
            3.0
            * float(config.viscosity_pa_s)
            * logarithm
            / wedge_angle
        )
        wedge_rows: list[int] = []
        wedge_cols: list[int] = []
        wedge_data: list[float] = []
        for local_id, surface_id in enumerate(contact_ids):
            global_vertex = int(state.n_surface + int(surface_id))
            block = (
                float(wedge_zeta[local_id])
                * float(line_lengths[local_id])
                * np.outer(tangents[local_id], tangents[local_id])
            )
            base_dof = 3 * global_vertex
            for row_component in range(3):
                for col_component in range(3):
                    value = float(block[row_component, col_component])
                    if abs(value) <= 1.0e-30:
                        continue
                    wedge_rows.append(base_dof + row_component)
                    wedge_cols.append(base_dof + col_component)
                    wedge_data.append(value)
        wedge_stiffness = sparse.coo_matrix(
            (wedge_data, (wedge_rows, wedge_cols)),
            shape=dt_K_gamma.shape,
        ).tocsr()
        dt_K_gamma = dt_K_gamma + wedge_stiffness
        sphere_wedge_stiffness_l2 = float(
            sparse.linalg.norm(wedge_stiffness)
        )
        sphere_wedge_zeta_mean = float(np.mean(wedge_zeta))
        sphere_wedge_cutoff_mean_m = float(np.mean(cutoff_length))
        sphere_wedge_logarithm_mean = float(np.mean(logarithm))
    p1_momentum_shape = (
        3 * len(state.nodes),
        3 * len(state.nodes),
    )
    capillary_stiffness = sparse.csr_matrix(
        p1_momentum_shape,
        dtype=float,
    )
    capillary_stiffness_l2 = 0.0
    if bool(IMPLICIT_CAPILLARY_STIFFNESS_ENABLED):
        K_gamma_surface = cotangent_surface_tension_stiffness(
            surface,
            state.surface_faces,
            float(config.surface_tension_n_m),
        ).tocsr()
        if bool(IMPLICIT_CAPILLARY_NORMAL_PROJECTION_ENABLED):
            surface_normals = np.zeros_like(surface)
            face = np.asarray(state.surface_faces, dtype=int)
            face_normal = np.cross(
                surface[face[:, 1]] - surface[face[:, 0]],
                surface[face[:, 2]] - surface[face[:, 0]],
            )
            for local_vertex in range(3):
                np.add.at(
                    surface_normals,
                    face[:, local_vertex],
                    face_normal,
                )
            normal_length = np.linalg.norm(surface_normals, axis=1)
            valid_normal = normal_length > 1.0e-30
            surface_normals[valid_normal] /= normal_length[
                valid_normal, None
            ]
            projector_rows = []
            projector_cols = []
            projector_data = []
            for vertex_id, normal in enumerate(surface_normals):
                block = np.outer(normal, normal)
                base_dof = 3 * int(vertex_id)
                for row_component in range(3):
                    for col_component in range(3):
                        value = float(block[row_component, col_component])
                        if abs(value) <= 1.0e-30:
                            continue
                        projector_rows.append(base_dof + row_component)
                        projector_cols.append(base_dof + col_component)
                        projector_data.append(value)
            normal_projector = sparse.coo_matrix(
                (
                    projector_data,
                    (projector_rows, projector_cols),
                ),
                shape=K_gamma_surface.shape,
            ).tocsr()
            K_gamma_surface = (
                normal_projector.T
                @ K_gamma_surface
                @ normal_projector
            ).tocsr()
        K_gamma_surface = K_gamma_surface.tocoo()
        if not bool(IMPLICIT_CAPILLARY_STIFFNESS_AT_CONTACT_LINE):
            contact_surface_vertex = np.zeros(
                state.n_surface,
                dtype=bool,
            )
            contact_surface_vertex[contact_ids] = True
            keep_entry = ~(
                contact_surface_vertex[
                    K_gamma_surface.row // 3
                ]
                | contact_surface_vertex[
                    K_gamma_surface.col // 3
                ]
            )
            K_gamma_surface = sparse.coo_matrix(
                (
                    K_gamma_surface.data[keep_entry],
                    (
                        K_gamma_surface.row[keep_entry],
                        K_gamma_surface.col[keep_entry],
                    ),
                ),
                shape=K_gamma_surface.shape,
            )
        top_dof_offset = 3 * int(state.n_surface)
        capillary_stiffness = sparse.coo_matrix(
            (
                float(dt_s) * K_gamma_surface.data,
                (
                    K_gamma_surface.row + top_dof_offset,
                    K_gamma_surface.col + top_dof_offset,
                ),
            ),
            shape=p1_momentum_shape,
        ).tocsr()
        if dt_K_gamma.shape == p1_momentum_shape:
            dt_K_gamma = (
                dt_K_gamma + capillary_stiffness
            )
        else:
            capillary_coo = capillary_stiffness.tocoo()
            capillary_stiffness_p2 = sparse.coo_matrix(
                (
                    capillary_coo.data,
                    (capillary_coo.row, capillary_coo.col),
                ),
                shape=dt_K_gamma.shape,
            ).tocsr()
            dt_K_gamma = (
                dt_K_gamma + capillary_stiffness_p2
            )
        capillary_stiffness_l2 = float(
            sparse.linalg.norm(capillary_stiffness)
        )
    F_Heron = np.zeros_like(state.nodes)
    F_Heron[top] = surface_force
    full_surface_area = np.zeros(state.nodes.shape[0], dtype=float)
    full_surface_area[state.n_surface : 2 * state.n_surface] = surface_area
    pressure_space_code = 0.0
    p2_edge_count = 0.0
    use_p0_solver = True
    implicit_cox_speed_m_s = 0.0
    implicit_cox_mobility_m2_n_s = 0.0
    implicit_cox_force_residual_n = 0.0
    implicit_cox_factorization_hits = 0.0
    implicit_cox_angle_active_set = 0.0
    implicit_cox_reaction_force_l2_n = 0.0
    implicit_mass_supply_active_set = 0.0
    contact_reaction_force = np.zeros_like(F_Cox_contact)
    beta = 1.0
    cox_weight = float(implicit_cox_this_step)
    cox_relaxation = {}
    cox_old_speed = 0.
    blend_settings = dict(getattr(state, "case175_blend_settings", {}))
    geometry_blend = bool(getattr(state, "case175_geometry_blend_enabled", False))
    if geometry_blend:
        blend_settings.update(
            blend_characteristic_length_m=float(geom["contact_radius_m"]),
            blend_surface_tension_n_m=float(config.surface_tension_n_m),
        )
    try:
        if bool(ENFORCE_EXACT_AXISYMMETRIC_PR35):
            # P1/MINI is the compact meridional PR35 space.  It keeps the
            # exact 3-D nodal Heron array and projects that array with T.T.
            pressure_space_code = 1.1
            linear_system_cache: dict = {}
            if getattr(state, "case153_film_model", None) != "pr35":
                raise ValueError("NoReynolds requires full-domain PR35 P1/MINI continuity")

            def solve_reduced_pr35(
                force_array: np.ndarray,
            ) -> tuple[np.ndarray, object, object]:
                result = solve_acceleration_pressure(
                    points=state.nodes,
                    tets=solve_tets,
                    velocities_m_s=state.velocities,
                    external_forces_n=force_array,
                    masses_kg=M_diag,
                    gravity_force_density_n_m3=rho_g,
                    consistent_p1_mass_kg=mass_matrix,
                    viscosity_pa_s=effective_viscosity,
                    viscous_form="symmetric_gradient",
                    dt_s=dt_s,
                    constrained_vertices=constrained,
                    tangent_vertex_directions=tangent_vertex_directions,
                    enforce_exact_axisymmetry=True,
                    axisymmetry_tolerance_m=float(
                        AXISYMMETRY_TOLERANCE_M
                    ),
                    additional_stiffness_n_s_m=dt_K_gamma,
                    pressure_stabilization_method="mini",
                    pressure_relative_regularization=1.0e-12,
                    rtol=2.0e-5,
                    maxiter=500,
                    linear_system_cache=linear_system_cache,
                    symmetric_equilibration_steps=4,
                    linear_residual_refinement_steps=4,
                    **blend_settings,
                )
                # Case175_NoReynolds gates direct solves. The cached final Cox
                # RHS update is checked separately in the saved-state audit.
                divergence = linear_system_cache["operator_assembly"]["divergence"]
                weak_rate = float(np.sum(divergence @ result[0].ravel()))
                if not math.isfinite(weak_rate) or abs(weak_rate) > 1.0e-16:
                    raise RuntimeError(f"Full PR35 global weak-volume-rate rejection: {weak_rate:.17g} m3/s")
                return result

            u_n1_base, base_pressure, base_viscous = (
                solve_reduced_pr35(F_external)
            )
            if "blend_policy_decision" in linear_system_cache:
                decision = linear_system_cache["blend_policy_decision"]
                beta = float(decision["blend_beta_gamma"])
                if beta != 1.0:
                    capillary_stiffness_l2 *= beta
            if (
                implicit_cox_this_step
                and contact_ids.size
            ):
                test_traction_n_m = max(
                    float(config.surface_tension_n_m),
                    1.0e-12,
                )
                test_forces = np.asarray(F_external, dtype=float).copy()
                test_forces[state.n_surface + contact_ids] += (
                    test_traction_n_m
                    * line_lengths[:, None]
                    * tangents
                )
                # The PR35 matrix is unchanged by this test traction.  Apply
                # the exact factorized force-to-velocity map from the base
                # solve instead of rebuilding the same mixed system solely
                # to measure the Cox mobility.  The accepted final force is
                # still assembled and solved below in the ordinary PR35 path.
                sensitivity_solve = linear_system_cache.get(
                    "solve_velocity_increment"
                )
                if sensitivity_solve is None:
                    u_n1_test, _test_pressure, _test_viscous = (
                        solve_reduced_pr35(test_forces)
                    )
                else:
                    u_n1_test = u_n1_base + sensitivity_solve(
                        external_forces_increment_n=(
                            test_forces - F_external
                        )
                    )
                base_speed = float(
                    np.mean(
                        np.einsum(
                            "ij,ij->i",
                            u_n1_base[top][contact_ids],
                            tangents,
                        )
                    )
                )
                test_speed = float(
                    np.mean(
                        np.einsum(
                            "ij,ij->i",
                            u_n1_test[top][contact_ids],
                            tangents,
                        )
                    )
                )
                implicit_cox_mobility_m2_n_s = (
                    (test_speed - base_speed) / test_traction_n_m
                )

                def cox_traction(speed_m_s: float) -> float:
                    theta_value = cox_contact_line_force_ring(
                        points_m=surface[contact_ids],
                        velocities_m_s=(
                            float(speed_m_s) * tangents
                        ),
                        line_direction=tangents,
                        slide_direction=tangents,
                        surface_tension_n_m=float(
                            config.surface_tension_n_m
                        ),
                        theta_eq_rad=(
                            float(config.contact_angle_deg)
                            * math.pi
                            / 180.0
                        ),
                        viscosity_pa_s=float(config.viscosity_pa_s),
                        macro_length_m=float(
                            config.contact_line_cox_macro_length_m
                        ),
                        slip_length_m=float(
                            config.contact_line_cox_slip_length_m
                        ),
                        min_angle_rad=(
                            float(config.dynamic_contact_angle_min_deg)
                            * math.pi
                            / 180.0
                        ),
                        max_angle_rad=cox_dynamic_angle_upper_bound_rad(config),
                        force_law=COX_FORCE_LAW,
                    )[0]
                    return float(
                        np.mean(
                            np.einsum(
                                "ij,ij->i",
                                theta_value,
                                tangents,
                            )
                            / np.maximum(line_lengths, 1.0e-30)
                        )
                    )

                # The standalone component contains the unchanged native
                # scalar branches and exactly 80 bisections.  The base/probe
                # and final cached PR35 force solves stay in this driver.
                stage_base, stage_mobility = base_speed, implicit_cox_mobility_m2_n_s
                if getattr(state, "adaptive_cox", False):
                    indices = state.n_surface + contact_ids
                    prior = linear_system_cache["implicit_acceleration_snapshot"]["implicit_projected_old_velocity_m_s"]
                    cox_old_speed = float(np.mean(np.einsum("ij,ij->i", prior[indices], tangents)))
                    stage_base, stage_mobility, cox_relaxation = adaptive_cox_stage(
                        inertia=linear_system_cache["contact_inertia"], contact_indices=indices,
                        tangents=tangents, lengths_m=line_lengths, dt_s=dt_s, base_speed=base_speed,
                        mobility=implicit_cox_mobility_m2_n_s, old_speed=cox_old_speed,
                        theta_eq_rad=math.radians(config.contact_angle_deg),
                        viscosity_pa_s=config.viscosity_pa_s, surface_tension_n_m=config.surface_tension_n_m,
                        macro_length_m=config.contact_line_cox_macro_length_m,
                        slip_length_m=config.contact_line_cox_slip_length_m,
                        min_angle_rad=math.radians(config.dynamic_contact_angle_min_deg),
                        max_angle_rad=cox_dynamic_angle_upper_bound_rad(config))
                    cox_weight = cox_relaxation["cox_relaxation_weight"]
                cox_balance = solve_native_scalar_balance(
                    base_speed=stage_base,
                    implicit_cox_mobility_m2_n_s=stage_mobility,
                    cox_traction=cox_traction,
                    surface_tension_n_m=float(config.surface_tension_n_m),
                    contact_angle_deg=float(config.contact_angle_deg),
                    force_law=COX_FORCE_LAW,
                    cox_upper_speed_m_s=cox_voinov_speed_cap(config),
                    mass_supply_contact_reaction_enabled=bool(MASS_SUPPLY_CONTACT_REACTION_ENABLED),
                    solver_mass_supply_speed_cap=solver_mass_supply_speed_cap,
                )
                implicit_cox_speed_m_s = cox_balance["speed_m_s"]
                cox_reaction_traction_n_m = cox_balance["reaction_traction_n_m"]
                implicit_cox_angle_active_set = cox_balance["angle_active_set"]
                implicit_mass_supply_active_set = cox_balance["mass_supply_active_set"]
                F_Cox_contact, theta_dyn, slide_speed = (
                    cox_contact_line_force_ring(
                        points_m=surface[contact_ids],
                        velocities_m_s=(
                            implicit_cox_speed_m_s * tangents
                        ),
                        line_direction=tangents,
                        slide_direction=tangents,
                        surface_tension_n_m=float(
                            config.surface_tension_n_m
                        ),
                        theta_eq_rad=(
                            float(config.contact_angle_deg)
                            * math.pi
                            / 180.0
                        ),
                        viscosity_pa_s=float(config.viscosity_pa_s),
                        macro_length_m=float(
                            config.contact_line_cox_macro_length_m
                        ),
                        slip_length_m=float(
                            config.contact_line_cox_slip_length_m
                        ),
                        min_angle_rad=(
                            float(config.dynamic_contact_angle_min_deg)
                            * math.pi
                            / 180.0
                        ),
                        max_angle_rad=cox_dynamic_angle_upper_bound_rad(config),
                        force_law=COX_FORCE_LAW,
                    )
                )
                final_forces = np.asarray(F_external, dtype=float).copy()
                final_forces[state.n_surface + contact_ids] += F_Cox_contact
                if (
                    implicit_cox_angle_active_set > 0.5
                    or implicit_mass_supply_active_set > 0.5
                ):
                    cox_reaction_force = (
                        float(cox_reaction_traction_n_m)
                        * line_lengths[:, None]
                        * tangents
                    )
                    contact_reaction_force = cox_reaction_force
                    final_forces[
                        state.n_surface + contact_ids
                    ] += cox_reaction_force
                    implicit_cox_reaction_force_l2_n = float(
                        np.linalg.norm(cox_reaction_force)
                    )
                cached_force_solve = linear_system_cache.get(
                    "solve_updated_external_forces"
                )
                if cached_force_solve is None:
                    u_n1, pressure_diag, viscous_diag = (
                        solve_reduced_pr35(final_forces)
                    )
                else:
                    u_n1, pressure_diag, viscous_diag = (
                        cached_force_solve(final_forces)
                    )
                F_external = final_forces
                final_contact_speed = float(
                    np.mean(
                        np.einsum(
                            "ij,ij->i",
                            u_n1[top][contact_ids],
                            tangents,
                        )
                    )
                )
                implicit_cox_force_residual_n = float(
                    abs((1. - cox_weight)*cox_old_speed + cox_weight*final_contact_speed
                        - implicit_cox_speed_m_s)
                )
                implicit_cox_factorization_hits = float(
                    linear_system_cache.get("hits", 0)
                )
            else:
                u_n1 = u_n1_base
                pressure_diag = base_pressure
                viscous_diag = base_viscous
        else:
            p2_surface_force, p2_edges = p2_consistent_surface_force(
                state.nodes,
                solve_tets,
                state.surface_faces + state.n_surface,
                F_Heron,
                full_surface_area,
            )
            p2_force = p2_surface_force
            p2_force[: state.nodes.shape[0]] += (
                F_external - F_Heron
            )
            pressure_space_code = 2.1
            p2_edge_count = float(len(p2_edges))
            u_n1, pressure_diag, viscous_diag = (
                implicit_tetra_taylor_hood_velocity_pressure(
                    points=state.nodes,
                    tets=solve_tets,
                    velocities_m_s=state.velocities,
                    external_forces_n=F_external,
                    viscosity_pa_s=effective_viscosity,
                    density_kg_m3=float(config.density_kg_m3),
                    dt_s=dt_s,
                    inertia_weight=1.0,
                    p2_external_forces_n=p2_force,
                    constrained_vertices=constrained,
                    tangent_vertex_directions=tangent_vertex_directions,
                    additional_stiffness_n_s_m=dt_K_gamma,
                    pressure_relative_regularization=1.0e-12,
                    rtol=2.0e-5,
                    maxiter=500,
                )
            )
        use_p0_solver = False
    except (KeyError, ValueError, RuntimeError) as error:
        raise RuntimeError("Full-domain PR35 solve rejected: " + str(error)) from error
    finally:
        # Cached solves capture the mixed factorization and refer back to the
        # cache. Drop those references as soon as the last force has been solved.
        if bool(ENFORCE_EXACT_AXISYMMETRIC_PR35):
            for key in ("solve_updated_external_forces","solve_velocity_increment","solve_velocity_increments"):
                linear_system_cache.pop(key, None)

    if use_p0_solver:
        pressure_space_code = 1.1
        p2_edge_count = 0.0
        dt_K_gamma, lubrication_diag = (
            physical_lubrication_stiffness(
                state,
                solve_tets,
                ring_region,
                config,
                velocity_order=1,
            )
        )
        dt_K_gamma = dt_K_gamma + capillary_stiffness
        u_n1, pressure_diag, viscous_diag = solve_acceleration_pressure(
            points=state.nodes,
            tets=solve_tets,
            velocities_m_s=state.velocities,
            external_forces_n=F_external,
            masses_kg=M_diag,
            gravity_force_density_n_m3=rho_g,
            consistent_p1_mass_kg=mass_matrix,
            viscosity_pa_s=effective_viscosity,
            viscous_form="symmetric_gradient",
            dt_s=dt_s,
            constrained_vertices=constrained,
            tangent_vertex_directions=tangent_vertex_directions,
            enforce_exact_axisymmetry=bool(
                ENFORCE_EXACT_AXISYMMETRIC_PR35
            ),
            axisymmetry_tolerance_m=float(AXISYMMETRY_TOLERANCE_M),
            additional_stiffness_n_s_m=dt_K_gamma,
            pressure_stabilization_method="mini",
            pressure_relative_regularization=1.0e-10,
            rtol=2.0e-5,
            maxiter=500,
            **blend_settings,
        )
    # Always diagnose the full physical inertia M*Delta(u)/dt, regardless of
    # the weight used in the solve. Multiplying this diagnostic by the blend
    # weight would create positive feedback and could falsely lock the model
    # near its quasi-static limit.
    free_vertices = ~constrained
    velocity_increment_all = (
        np.asarray(u_n1, dtype=float)
        - np.asarray(state.velocities, dtype=float)
    )
    inertial_force_all_n = (M_diag[:, None] * velocity_increment_all if mass_matrix is None
                            else mass_matrix @ velocity_increment_all) / max(float(dt_s), 1.0e-30)
    inertial_force_n = inertial_force_all_n[free_vertices]
    inertial_force_l2_n = float(np.linalg.norm(inertial_force_n))
    comparison_force_l2_n = float(
        np.linalg.norm(np.asarray(F_external[free_vertices], dtype=float))
    )
    inertia_ratio = inertial_force_l2_n / max(
        comparison_force_l2_n,
        1.0e-30,
    )
    state.case153_momentum_mode = "dynamic"
    volume_diag = pressure_diag
    surface_velocity_raw = u_n1[top].copy()
    raw_vmax = (
        float(np.max(np.linalg.norm(surface_velocity_raw, axis=1)))
        if surface_velocity_raw.size
        else 0.0
    )
    if not np.all(np.isfinite(surface_velocity_raw)):
        raise RuntimeError(
            "Case153 PR35 returned a non-finite velocity; reject the step"
        )
    if bool(GLOBAL_VELOCITY_CLIPPING_ENABLED):
        surface_velocity, raw_vmax = velocity_limiter(
            surface_velocity_raw,
            surface,
            config,
            dt_s,
        )
    else:
        surface_velocity = surface_velocity_raw.copy()
    cox_speed_cap = cox_voinov_speed_cap(config)
    supply_factor = 1.0
    supply_ratio = 0.0
    supply_capacity_ul = 0.0
    mass_supply_speed_cap = float("inf")
    mass_supply_flux_ul_s = 0.0
    mass_supply_activation = 0.0
    local_capture_volume_ul = 0.0
    mass_supply_flux_speed_cap = float("inf")
    mass_supply_budget_before_ul = float(getattr(state, "supply_budget_ul", 0.0))
    mass_supply_budget_allowed_ul = 0.0
    mass_supply_budget_remaining_ul = 0.0
    mass_supply_budget_speed_cap = float("inf")
    film_pressure_inner_pa = 0.0
    film_pressure_next_pa = 0.0
    pr35_contact_tangent_speed = np.zeros(0, dtype=float)
    if contact_ids.size:
        supply_factor, supply_ratio, supply_capacity_ul = contact_line_supply_factor(
            surface,
            state.rings,
            ring_region,
            config,
        )
        (
            mass_supply_speed_cap,
            mass_supply_flux_ul_s,
            mass_supply_activation,
            local_capture_volume_ul,
            film_pressure_inner_pa,
            film_pressure_next_pa,
        ) = (
            float(solver_mass_supply_speed_cap),
            float(solver_mass_supply_flux_ul_s),
            float(solver_mass_supply_activation),
            float(solver_local_capture_volume_ul),
            float(solver_film_pressure_inner_pa),
            float(solver_film_pressure_next_pa),
        )
        mass_supply_flux_speed_cap = float(mass_supply_speed_cap)
        inventory_ul = bridge_inventory_volume_ul(surface, state.rings, ring_region, config)
        mass_supply_budget_allowed_ul = (
            float(local_capture_volume_ul)
            + float(mass_supply_budget_before_ul)
            + max(float(mass_supply_flux_ul_s), 0.0) * float(dt_s)
        )
        if float(mass_supply_activation) > 0.0:
            budget_remaining_ul = max(float(mass_supply_budget_allowed_ul) - float(inventory_ul), 0.0)
            d_cap_volume_dr = attached_cap_volume_derivative_m2(config, float(geom["contact_radius_m"]))
            mass_supply_budget_speed_cap = (
                budget_remaining_ul * 1.0e-9 / max(float(dt_s), 1.0e-30) / d_cap_volume_dr
            )
            if max(float(mass_supply_flux_ul_s), 0.0) <= 1.0e-14:
                mass_supply_speed_cap = float(mass_supply_budget_speed_cap)
            else:
                mass_supply_speed_cap = min(float(mass_supply_speed_cap), float(mass_supply_budget_speed_cap))
            mass_supply_budget_remaining_ul = float(budget_remaining_ul)
        contact_velocity = surface_velocity[contact_ids]
        signed_tangent_speed = np.einsum("ij,ij->i", contact_velocity, tangents)
        pr35_contact_tangent_speed = np.asarray(
            signed_tangent_speed,
            dtype=float,
        ).copy()
        line_length = np.maximum(line_lengths, 1.0e-30)
        tangent_traction = np.einsum("ij,ij->i", surface_force[contact_ids], tangents) / line_length
        cos_geometric = np.clip(
            -tangent_traction / max(float(config.surface_tension_n_m), 1.0e-30),
            -1.0,
            1.0,
        )
        theta_geometric = np.arccos(cos_geometric)
        inverse_cox_speed = np.asarray(
            [
                cox_inverse_contact_line_speed(
                    theta_geo_rad=float(theta),
                    theta_eq_rad=float(config.contact_angle_deg) * math.pi / 180.0,
                    viscosity_pa_s=float(config.viscosity_pa_s),
                    surface_tension_n_m=float(config.surface_tension_n_m),
                    macro_length_m=float(config.contact_line_cox_macro_length_m),
                    slip_length_m=float(config.contact_line_cox_slip_length_m),
                )
                for theta in theta_geometric
            ],
            dtype=float,
        )
        inverse_cox_speed = (
            np.clip(inverse_cox_speed, 0.0, cox_speed_cap) * supply_factor
        )
        if bool(POSTSOLVE_CONTACT_SPEED_OVERWRITE_ENABLED):
            signed_tangent_speed = np.maximum(
                signed_tangent_speed,
                inverse_cox_speed,
            )
            advancing = signed_tangent_speed > 0.0
            signed_tangent_speed[advancing] = np.minimum(
                signed_tangent_speed[advancing],
                float(mass_supply_speed_cap),
            )
            signed_tangent_speed = np.clip(
                signed_tangent_speed,
                -0.25 * cox_speed_cap,
                cox_speed_cap,
            )
            surface_velocity[contact_ids] = (
                signed_tangent_speed[:, None] * tangents
            )
    u_n1[top] = surface_velocity
    u_n1[: state.n_surface] = 0.0
    u_n1[state.column_vertex_ids(outer_ids)] = 0.0
    node_radius = np.hypot(state.nodes[:, 0], state.nodes[:, 1])
    active_radius = node_radius > float(AXISYMMETRY_TOLERANCE_M)
    force_theta = np.zeros(len(state.nodes), dtype=float)
    velocity_theta = np.zeros(len(state.nodes), dtype=float)
    force_theta[active_radius] = (
        -F_external[active_radius, 0] * state.nodes[active_radius, 1]
        + F_external[active_radius, 1] * state.nodes[active_radius, 0]
    ) / node_radius[active_radius]
    velocity_theta[active_radius] = (
        -u_n1[active_radius, 0] * state.nodes[active_radius, 1]
        + u_n1[active_radius, 1] * state.nodes[active_radius, 0]
    ) / node_radius[active_radius]
    # Preserve the solved PR35 pressure field for downstream multiphysics
    # closures.  The momentum solve previously returned only pressure norms,
    # which forced bridge--film junction models to reconstruct pressure from
    # noisy surface geometry.  Consumers must use pressure differences because
    # the incompressible pressure gauge is arbitrary.
    state.last_pressure_projection_pa = np.asarray(
        pressure_diag.pressure_pa,
        dtype=float,
    ).copy()
    state.last_pressure_space_code = float(pressure_space_code)
    state.case153_trial_realized_theta_rad = float(
        np.mean(theta_dyn) if np.size(theta_dyn) else 0.0
    )
    state.case153_trial_cox_angle_active_set = float(
        implicit_cox_angle_active_set
    )
    diagnostics = {
        "case153_tetra_edge_fan_interior_grid_active": float(
            state.interior_grid == "edge_fan"
        ),
        "surface_pressure_equivalent_pa": float(surface_pressure),
        "surface_force_l2_n": float(np.linalg.norm(surface_force)),
        "cox_force_l2_n": float(np.linalg.norm(F_Cox_contact)),
        "wall_force_l2_n": float(np.linalg.norm(wall_force)),
        "case153_young_wall_force_active": (
            1.0 if bool(INCLUDE_YOUNG_WALL_FORCE) else 0.0
        ),
        "case153_initial_contact_momentum_speed_mean_m_s": (
            float(np.mean(initial_contact_momentum_speed))
            if initial_contact_momentum_speed.size
            else 0.0
        ),
        "raw_velocity_max_m_s": raw_vmax,
        "velocity_max_m_s": float(np.max(np.linalg.norm(surface_velocity, axis=1))),
        "case153_global_velocity_clipping_active": (
            1.0 if bool(GLOBAL_VELOCITY_CLIPPING_ENABLED) else 0.0
        ),
        "case153_postsolve_contact_speed_overwrite_active": (
            1.0
            if bool(POSTSOLVE_CONTACT_SPEED_OVERWRITE_ENABLED)
            else 0.0
        ),
        "case153_implicit_cox_force_solve_active": float(implicit_cox_this_step),
        "cox_time_weight": cox_weight,
        **cox_relaxation,
        "case153_implicit_cox_speed_m_s": float(
            implicit_cox_speed_m_s
        ),
        "case153_implicit_cox_mobility_m2_n_s": float(
            implicit_cox_mobility_m2_n_s
        ),
        "case153_implicit_cox_speed_residual_m_s": float(
            implicit_cox_force_residual_n
        ),
        "case153_implicit_cox_factorization_hits": float(
            implicit_cox_factorization_hits
        ),
        "case153_cox_angle_active_set": float(
            implicit_cox_angle_active_set
        ),
        "case153_cox_angle_ceiling_enabled": float(bool(COX_DYNAMIC_ANGLE_CEILING_ENABLED)),
        "case153_cox_reaction_force_l2_n": float(
            implicit_cox_reaction_force_l2_n
        ),
        "case153_mass_supply_active_set": float(
            implicit_mass_supply_active_set
        ),
        "case153_exact_axisymmetric_pr35_active": (
            1.0 if bool(ENFORCE_EXACT_AXISYMMETRIC_PR35) else 0.0
        ),
        "case153_implicit_capillary_stiffness_active": (
            1.0 if bool(IMPLICIT_CAPILLARY_STIFFNESS_ENABLED) else 0.0
        ),
        "case153_implicit_capillary_stiffness_l2_n_s_m": (
            capillary_stiffness_l2
        ),
        "case153_sphere_wedge_lubrication_active": (
            1.0 if bool(SPHERE_WEDGE_LUBRICATION_ENABLED) else 0.0
        ),
        "case153_sphere_wedge_zeta_mean_pa_s": float(
            sphere_wedge_zeta_mean
        ),
        "case153_sphere_wedge_cutoff_mean_m": float(
            sphere_wedge_cutoff_mean_m
        ),
        "case153_sphere_wedge_logarithm_mean": float(
            sphere_wedge_logarithm_mean
        ),
        "case153_sphere_wedge_unresolved_only": (
            1.0 if bool(SPHERE_WEDGE_UNRESOLVED_ONLY) else 0.0
        ),
        "case153_sphere_wedge_stiffness_l2_n_s_m": float(
            sphere_wedge_stiffness_l2
        ),
        "case153_full_3d_heron_force_l2_n": float(
            np.linalg.norm(surface_force)
        ),
        "case153_force_theta_preprojection_l2_n": float(
            np.linalg.norm(force_theta)
        ),
        "case153_velocity_theta_postsolve_linf_m_s": float(
            np.max(np.abs(velocity_theta))
            if velocity_theta.size
            else 0.0
        ),
        "pressure_linf_pa": float(pressure_diag.pressure_linf_pa),
        "pressure_residual_after_m3_s": float(pressure_diag.residual_after_m3_s),
        "volume_projection_residual_after_m3_s": float(volume_diag.residual_after_m3_s),
        "viscous_residual_l2_n": float(viscous_diag.residual_l2_n),
        "effective_tetra_viscosity_pa_s": float(effective_viscosity),
        "wall_lubrication_drag_factor": float(WALL_LUBRICATION_DRAG_FACTOR),
        "case153_momentum_mode_code": (
            1.0 if mode_before == "dynamic" else 0.0
        ),
        "case153_next_momentum_mode_code": (
            1.0
            if str(getattr(state, "case153_momentum_mode", "dynamic"))
            == "dynamic"
            else 0.0
        ),
        "case153_inertia_blend_enabled": 0.0,
        "case153_inertial_force_l2_n": inertial_force_l2_n,
        "case153_inertia_comparison_force_l2_n": comparison_force_l2_n,
        "case153_inertia_ratio": float(inertia_ratio),
        "tetra_pressure_space": float(pressure_space_code),
        "p2_edge_count": float(p2_edge_count),
        "contact_theta_dynamic_rad": float(np.mean(theta_dyn)) if np.size(theta_dyn) else 0.0,
        "contact_slide_speed_m_s": float(np.mean(slide_speed)) if np.size(slide_speed) else 0.0,
        "case153_pr35_contact_tangent_speed_mean_m_s": (
            float(np.mean(pr35_contact_tangent_speed))
            if pr35_contact_tangent_speed.size
            else 0.0
        ),
        "case153_pr35_contact_tangent_speed_linf_m_s": (
            float(np.max(np.abs(pr35_contact_tangent_speed)))
            if pr35_contact_tangent_speed.size
            else 0.0
        ),
        # Zero is a disabled-bound marker, not a zero-speed constraint.
        "cox_voinov_speed_cap_m_s": float(cox_speed_cap) if math.isfinite(cox_speed_cap) else 0.0,
        "inverse_cox_speed_m_s": float(np.mean(inverse_cox_speed)) if contact_ids.size else 0.0,
        "inverse_cox_theta_geo_rad": float(np.mean(theta_geometric)) if contact_ids.size else 0.0,
        "contact_line_supply_factor": float(supply_factor),
        "contact_line_supply_ratio": float(supply_ratio),
        "contact_line_supply_capacity_ul": float(supply_capacity_ul),
        "mass_supply_speed_cap_m_s": float(mass_supply_speed_cap) if math.isfinite(mass_supply_speed_cap) else 0.0,
        "mass_supply_flux_speed_cap_m_s": (
            float(mass_supply_flux_speed_cap) if math.isfinite(mass_supply_flux_speed_cap) else 0.0
        ),
        "mass_supply_flux_ul_s": float(mass_supply_flux_ul_s),
        "mass_supply_activation": float(mass_supply_activation),
        "local_capture_volume_ul": float(local_capture_volume_ul),
        "mass_supply_budget_before_ul": float(mass_supply_budget_before_ul),
        "mass_supply_budget_allowed_ul": float(mass_supply_budget_allowed_ul),
        "mass_supply_budget_remaining_ul": float(mass_supply_budget_remaining_ul),
        "mass_supply_budget_speed_cap_m_s": (
            float(mass_supply_budget_speed_cap) if math.isfinite(mass_supply_budget_speed_cap) else 0.0
        ),
        "film_pressure_flux_inner_pa": float(film_pressure_inner_pa),
        "film_pressure_flux_next_pa": float(film_pressure_next_pa),
        "film_pressure_flux_cap_enabled": 1.0 if bool(FILM_PRESSURE_FLUX_CONTACT_LINE_CAP_ENABLED) else 0.0,
        "contact_radius_m": float(geom["contact_radius_m"]),
        "rim_radius_m": float(geom["rim_radius_m"]),
    }
    # Record the exact nodal force arrays used by this PR35 step, at one
    # fixed-azimuth interior row in each surface region.  These values belong
    # to the solver step beginning at ``time_s``; rejected trials are not
    # committed to the accepted history.
    diagnostics["case153_force_assembly_time_s"] = float(time_s)
    F_pressure = getattr(pressure_diag, "pressure_force_n", None)
    F_viscous = getattr(viscous_diag, "cauchy_force_n", None)
    if F_pressure is None or F_viscous is None:
        raise RuntimeError("Case153 midpoint force audit requires PR35 nodal force arrays")
    F_pressure = np.asarray(F_pressure, dtype=float)
    F_viscous = np.asarray(F_viscous, dtype=float)
    if F_pressure.shape != state.nodes.shape or F_viscous.shape != state.nodes.shape:
        raise RuntimeError("Case153 midpoint PR35 force array shape mismatch")
    applied_dt_K_gamma = beta * dt_K_gamma if geometry_blend and beta != 1.0 else dt_K_gamma
    F_num = -np.asarray(applied_dt_K_gamma @ u_n1.reshape(-1), dtype=float).reshape(state.nodes.shape)
    if not geometry_blend and beta != 1.0:
        F_num *= beta
    if not bool(ENFORCE_EXACT_AXISYMMETRIC_PR35):
        raise RuntimeError("Implicit acceleration requires the meridional constraint space")
    implicit_snapshot = linear_system_cache.get("implicit_acceleration_snapshot")
    if implicit_snapshot is None:
        raise RuntimeError("No primary acceleration solve was recorded")
    if not np.array_equal(implicit_snapshot["implicit_new_velocity_m_s"], u_n1):
        raise RuntimeError("Returned velocity differs from the acceleration update")
    other_matrix = (dt_K_gamma-capillary_stiffness).tocsr()
    if other_matrix.nnz and np.max(np.abs(other_matrix.data)) > 1e-30:
        raise RuntimeError("Implicit Fnum contains a matrix other than dt*K_gamma")
    F_Cox = np.zeros_like(F_external)
    F_Cox[state.n_surface+contact_ids] = F_Cox_contact
    F_g = np.zeros_like(F_external)
    F_g[:,2] = -M_diag*float(config.gravity_m_s2)
    R_contact = np.zeros_like(F_external)
    R_contact[state.n_surface+contact_ids] = contact_reaction_force
    identity_error = float(np.max(np.abs(F_external-F_Heron-F_Cox
                                         -F_g-R_contact)))
    if identity_error > 1e-20:
        raise RuntimeError("Implicit acceleration named force arrays do not close")
    state.case153_implicit_snapshot = dict(
        **implicit_snapshot,
        implicit_n_surface_count=np.asarray(state.n_surface),
        implicit_surface_faces=state.surface_faces.copy(),
        implicit_surface_tension_n_m=np.asarray(config.surface_tension_n_m),
        implicit_contact_surface_ids=contact_ids.copy(),
        implicit_fnum_normal_projection=np.asarray(bool(IMPLICIT_CAPILLARY_NORMAL_PROJECTION_ENABLED)),
        implicit_fnum_contact_rows_included=np.asarray(bool(IMPLICIT_CAPILLARY_STIFFNESS_AT_CONTACT_LINE)),
        implicit_heron_force_uN=F_Heron.copy()*1e6,
        implicit_cox_force_uN=F_Cox*1e6,
        implicit_gravity_force_uN=F_g*1e6,
        implicit_contact_reaction_force_uN=R_contact*1e6,
        implicit_pressure_pa=np.asarray(pressure_diag.pressure_pa).copy(),
        implicit_pressure_force_uN=F_pressure.copy()*1e6,
        implicit_viscous_force_uN=F_viscous.copy()*1e6,
        implicit_numerical_force_uN=F_num.copy()*1e6,
        implicit_force_assembly_time_s=np.asarray(time_s),
        mass_discretization=np.asarray(mass_discretization),
    )
    if mass_matrix is not None:
        state.case153_implicit_snapshot.update(implicit_mass_assembly_tets=state.tets.copy(),
                                               implicit_mass_density_kg_m3=np.asarray(density))
    if "blend_policy_decision" in linear_system_cache:
        cox_velocity = u_n1 if implicit_cox_this_step else implicit_snapshot["implicit_old_velocity_m_s"]
        if cox_relaxation:
            cox_velocity = ((1.-cox_weight)*implicit_snapshot["implicit_projected_old_velocity_m_s"]
                            + cox_weight*u_n1)
            state.case153_implicit_snapshot.update({k:np.asarray(v) for k,v in cox_relaxation.items()})
        state.case153_implicit_snapshot.update(
            blend_cox_force_evaluation_velocity_m_s=cox_velocity.copy(),
            blend_cox_velocity_weight=np.asarray(cox_weight),
            blend_capillary_geometry_evaluation=np.asarray("old_post_ALE_mesh"),
            blend_closure_selector_geometry=np.asarray("old_post_ALE_mesh"),
            blend_position_update=np.asarray("q1=q0+h*u1; analytic sphere-geodesic contact transport"),
            blend_nonlinear_new_geometry_iterations=np.asarray(0))
    diagnostics.update(linear_system_cache["implicit_acceleration_diagnostics"])
    node_radii = np.linalg.norm(state.nodes[:,:2],axis=1)
    node_azimuth = np.column_stack((-state.nodes[:,1],state.nodes[:,0],np.zeros(len(state.nodes))))
    node_azimuth[node_radii>0] /= node_radii[node_radii>0,None]
    diagnostics["implicit_fnum_theta_preprojection_linf_uN"] = float(np.max(np.abs(
        np.einsum("ij,ij->i",F_num,node_azimuth))))*1e6
    diagnostics["implicit_numerical_force_linf_uN"] = float(np.max(np.abs(F_num)))*1e6
    diagnostics["implicit_nonpressure_force_identity_error_uN"] = identity_error*1e6
    diagnostics.update(audit_force_to_acceleration(
        state, u_n1, M_diag, F_external + F_pressure + F_viscous,
        F_num, constrained, tangent_vertex_directions,
        dt_s, AXISYMMETRY_TOLERANCE_M, mass_matrix=mass_matrix,
    ))
    # One fixed-azimuth material vertex on the sphere contact line.  Report
    # the exact signed axial entries from the arrays assembled for this step.
    if contact_ids.size:
        contact_surface_node = int(contact_ids[0])
        contact_node = int(state.n_surface + contact_surface_node)
        contact_tangent = np.asarray(tangents[0], dtype=float)
        contact_fheron = np.asarray(surface_force[contact_surface_node], dtype=float)
        contact_fcox = np.asarray(F_Cox_contact[0], dtype=float)
        contact_fpress = np.asarray(F_pressure[contact_node], dtype=float)
        contact_fvis = np.asarray(F_viscous[contact_node], dtype=float)
        contact_fgravity = np.array(
            [0.0, 0.0, -float(M_diag[contact_node]) * float(config.gravity_m_s2)],
            dtype=float,
        )
        contact_freaction = np.asarray(contact_reaction_force[0], dtype=float)
        physical_total = (
            contact_fheron + contact_fcox + contact_fpress
            + contact_fvis + contact_fgravity
        )
        solver_total = (
            np.asarray(F_external[contact_node], dtype=float)
            + contact_fpress + contact_fvis + F_num[contact_node]
        )
        closure_error = float(
            np.linalg.norm(solver_total - physical_total - contact_freaction - F_num[contact_node])
        )
        # Exact same-step array provenance for the full-domain one-point
        # snapshots. This is recording only, never a reconstructed force.
        state.case153_contact_force_components_n = np.stack((
            surface_force[contact_ids], F_Cox_contact, F_pressure[state.n_surface + contact_ids],
            F_viscous[state.n_surface + contact_ids],
            np.column_stack((np.zeros(len(contact_ids)), np.zeros(len(contact_ids)),
                             -M_diag[state.n_surface + contact_ids] * float(config.gravity_m_s2))),
        ))
        state.case153_contact_numerical_reaction_n = contact_reaction_force.copy()
        if closure_error > 1.0e-13:
            raise RuntimeError(
                f"Case153 contact force decomposition failed: {closure_error:.3e} N"
            )
        diagnostics.update({
            "case153_contact_probe_node_index": float(contact_node),
            "case153_contact_probe_r_m": float(np.hypot(*state.nodes[contact_node, :2])),
            "case153_contact_probe_z_m": float(state.nodes[contact_node, 2]),
            "case153_contact_probe_ftot_z_n": float(
                F_external[contact_node, 2]
                + F_pressure[contact_node, 2]
                + F_viscous[contact_node, 2] + F_num[contact_node, 2]
            ),
            "case153_contact_probe_fheron_z_n": float(surface_force[contact_surface_node, 2]),
            "case153_contact_probe_fcox_z_n": float(F_Cox_contact[0, 2]),
            "case153_contact_probe_fheron_t_n": float(contact_fheron @ contact_tangent),
            "case153_contact_probe_fcox_t_n": float(contact_fcox @ contact_tangent),
            "case153_contact_probe_fpress_t_n": float(contact_fpress @ contact_tangent),
            "case153_contact_probe_fvis_t_n": float(contact_fvis @ contact_tangent),
            "case153_contact_probe_fgravity_t_n": float(contact_fgravity @ contact_tangent),
            "case153_contact_probe_ftot_physical_t_n": float(physical_total @ contact_tangent),
            "case153_contact_probe_fnum_z_uN": float(F_num[contact_node,2])*1e6,
            "case153_contact_probe_fnum_t_uN": float(F_num[contact_node] @ contact_tangent)*1e6,
            "case153_contact_probe_freaction_t_n": float(contact_freaction @ contact_tangent),
            "case153_contact_probe_ftot_solver_t_n": float(solver_total @ contact_tangent),
            "case153_contact_probe_force_closure_error_n": closure_error,
        })
    # The live mesh state can be replaced at a conservative handoff; retain
    # the originally selected material vertex IDs across that replacement.
    if float(time_s) <= 1.0e-14:
        MIDPOINT_FORCE_PROBE_SURFACE_NODES.clear()
    probe_surface_nodes = MIDPOINT_FORCE_PROBE_SURFACE_NODES
    for region_name, region_code in (("bridge", 0), ("film", 1)):
        if region_name not in probe_surface_nodes:
            region_rows = np.flatnonzero(np.asarray(ring_region, dtype=int) == region_code)
            if region_rows.size < 3:
                raise RuntimeError(f"Case153 midpoint {region_name} region has no interior row")
            interior_rows = region_rows[1:-1]
            row_r = np.asarray([
                float(np.mean(np.hypot(surface[state.rings[item], 0], surface[state.rings[item], 1])))
                for item in region_rows
            ])
            row_z = np.asarray([
                float(np.mean(surface[state.rings[item], 2])) for item in region_rows
            ])
            if region_name == "bridge":
                row_arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(row_r), np.diff(row_z)))]
                target = 0.5 * float(row_arc[-1])
                row = int(interior_rows[np.argmin(np.abs(row_arc[1:-1] - target))])
            else:
                target = 0.5 * float(row_r[0] + row_r[-1])
                row = int(interior_rows[np.argmin(np.abs(row_r[1:-1] - target))])
            probe_surface_nodes[region_name] = int(state.rings[row][0])
        surface_node = int(probe_surface_nodes[region_name])
        node = int(state.n_surface + surface_node)
        point = np.asarray(state.nodes[node], dtype=float)
        radius = float(np.hypot(point[0], point[1]))
        radial = np.asarray((point[0], point[1], 0.0), dtype=float) / max(radius, 1.0e-30)
        fheron = np.asarray(surface_force[surface_node], dtype=float)
        ftot = (
            np.asarray(F_external[node], dtype=float)
            + F_pressure[node]
            + F_viscous[node] + F_num[node]
        )
        prefix = f"case153_probe_{region_name}"
        diagnostics.update({
            f"{prefix}_node_index": float(node),
            f"{prefix}_r_m": radius,
            f"{prefix}_z_m": float(point[2]),
            f"{prefix}_fheron_r_n": float(np.dot(fheron, radial)),
            f"{prefix}_fheron_z_n": float(fheron[2]),
            f"{prefix}_fheron_magnitude_n": float(np.linalg.norm(fheron)),
            f"{prefix}_fnum_r_uN": float(F_num[node] @ radial)*1e6,
            f"{prefix}_fnum_z_uN": float(F_num[node,2])*1e6,
            f"{prefix}_physical_ftot_r_uN": float((ftot-F_num[node]) @ radial)*1e6,
            f"{prefix}_physical_ftot_z_uN": float((ftot-F_num[node])[2])*1e6,
            f"{prefix}_ftot_r_n": float(np.dot(ftot, radial)),
            f"{prefix}_ftot_z_n": float(ftot[2]),
            f"{prefix}_ftot_magnitude_n": float(np.linalg.norm(ftot)),
        })
    diagnostics.update(
        {
            "case153_free_angle_theta_max_active": (
                1.0 if bool(FREE_ANGLE_THETA_MAX_ENABLED) and bool(COX_DYNAMIC_ANGLE_CEILING_ENABLED) else 0.0
            ),
            "case153_theta_star_rad": float(
                theta_star_diag["theta_star_rad"]
            ),
            "case153_theta_star_deg": float(
                theta_star_diag["theta_star_deg"]
            ),
            "case153_theta_star_startup_angle_deg": float(
                theta_star_diag["startup_angle_deg"]
            ),
            "case153_sphere_placement_residual_um": float(
                theta_star_diag["sphere_placement_residual_m"] * 1.0e6
            ),
            "case153_theta_star_startup_branch_active": float(
                theta_star_diag["startup_branch_active"]
            ),
            "case153_theta_star_mathematical_guard_active": float(
                theta_star_diag["mathematical_guard_active"]
            ),
            "case153_free_angle_topology_resolved": float(
                theta_star_diag["free_angle_topology_resolved"]
            ),
            "case153_free_angle_solve_attempted": float(
                theta_star_diag["free_angle_solve_attempted"]
            ),
            "case153_free_angle_solve_success": float(
                theta_star_diag["free_angle_solve_success"]
            ),
            "case153_free_angle_cache_hit": float(
                theta_star_diag["free_angle_cache_hit"]
            ),
            "case153_free_angle_failure_count": float(
                theta_star_diag["free_angle_failure_count"]
            ),
            "case153_free_angle_bridge_volume_ul": float(
                theta_star_diag["free_angle_bridge_volume_ul"]
            ),
            "case153_free_angle_film_tangent_deg": float(
                theta_star_diag["free_angle_film_tangent_deg"]
            ),
            "case153_free_angle_pressure_jump_pa": float(
                theta_star_diag["free_angle_pressure_jump_pa"]
            ),
            "case153_free_angle_volume_residual_m3": float(
                theta_star_diag["free_angle_volume_residual_m3"]
            ),
            "case153_free_angle_volume_relative_tolerance": float(
                theta_star_diag["free_angle_volume_relative_tolerance"]
            ),
            "case153_free_angle_continuation_subdivisions": float(
                theta_star_diag["free_angle_continuation_subdivisions"]
            ),
            "case153_free_angle_inactive_active_set_screen": float(
                theta_star_diag.get(
                    "free_angle_inactive_active_set_screen",
                    0.0,
                )
            ),
            **{
                f"case153_{name}": float(theta_star_diag[name])
                for name in (
                    "free_angle_profile_contact_tangent_rad",
                    "free_angle_profile_rim_radius_m",
                    "free_angle_profile_neck_radius_m",
                    "free_angle_solved_state_theta_rad",
                    "free_angle_solved_state_theta_deg",
                    "free_angle_lower_sphere_branch_upper_rad",
                    "free_angle_lower_sphere_branch_upper_deg",
                    "free_angle_branch_valid",
                    "free_angle_theta_source_static_young_laplace_maximum",
                    "free_angle_theta_source_rm",
                    "free_angle_static_transition_progress",
                    "free_angle_static_transition_time_s",
                    "free_angle_static_transition_length_m",
                    "free_angle_static_envelope_h0_um",
                    "free_angle_static_envelope_theta_max_rad",
                    "free_angle_static_envelope_theta_max_deg",
                    "free_angle_static_running_max_rad",
                    "free_angle_static_running_max_deg",
                )
            },
        }
    )
    diagnostics.update(lubrication_diag)
    diagnostics.update(repair_diag)
    diagnostics.update(bridge_ale_diag)
    if getattr(state, "case153_film_model", "pr35") == "reynolds":
        diagnostics.update(state.case153_reynolds_film.diagnostics)
        diagnostics["reynolds_linear_equilibration_steps"] = float(getattr(state, "case153_reynolds_equilibration_steps", 4))
        diagnostics["reynolds_linear_refinement_steps"] = float(getattr(state, "case153_reynolds_refinement_steps", 4))
        for field in ("reynolds_coupled_continuity_residual_linf_m3_s",
                      "reynolds_flux_replacement_net_rate_m3_s",
                      "reynolds_global_weak_volume_rate_m3_s"):
            if not math.isfinite(diagnostics[field]) or abs(diagnostics[field]) > 1e-16:
                raise RuntimeError("Coupled one-point Reynolds/PR35 numerical residual rejected: "
                                   + field + "=" + str(diagnostics[field]))
    return u_n1, diagnostics


def state_dict(
    state: TetraFreeSurfaceState,
    ring_region: np.ndarray,
    step: int,
    time_s: float,
    bridge_volume_ul: float,
    config: base.RealMeshEvolutionConfig,
) -> dict[str, np.ndarray]:
    surface = state.surface_points()
    geom = base.attached_ring_geometry(surface, state.rings, ring_region)
    data = {
        "time_s": np.asarray(float(time_s)),
        "step": np.asarray(int(step)),
        "vertices_m": np.asarray(surface, dtype=float),
        "faces": np.asarray(state.surface_faces, dtype=np.int32),
        "ring_index": np.asarray(state.rings, dtype=np.int32),
        "ring_region": np.asarray(ring_region, dtype=np.int32),
        "bridge_contact_radius_m": np.asarray(float(geom["contact_radius_m"])),
        "bridge_contact_z_m": np.asarray(float(geom["contact_z_m"])),
        "bridge_rim_radius_m": np.asarray(float(geom["rim_radius_m"])),
        "bridge_rim_z_m": np.asarray(float(geom["rim_z_m"])),
        "bridge_volume_ul": np.asarray(float(bridge_volume_ul)),
        "bridge_radius_mm": np.asarray(float(geom["rim_radius_m"]) * 1.0e3),
        "bridge_head_mm": np.asarray(float(geom["contact_z_m"]) * 1.0e3),
        "method": np.asarray("independent tetra force-pressure-velocity free-surface step"),
        "tetra_vertices_m": np.asarray(state.nodes, dtype=float),
        "tetra_cells": np.asarray(state.tets, dtype=np.int32),
        "tetra_volume_ul": np.asarray(float(state.volume_ul())),
        "through_gap_vertical_elements": np.asarray(
            int(state.vertical_elements)
        ),
        "through_gap_node_levels": np.asarray(
            int(state.vertical_elements + 1)
        ),
        "tetra_interior_grid": np.asarray(state.interior_grid),
    }
    data.update(free_angle_theta_core.snapshot_seed_fields("case153"))
    return data
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.tetra_free_surface_core'] = 573

# ========================================================================
# Inline source: _case153_ddgclib.operators.unstructured_bridge_mesh
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_operators.operators.unstructured_bridge_mesh'] = r'''"""Unstructured tetra meshes for a sphere contacting a thin liquid film.

The liquid-air bridge is represented by an arc-length meridian.  It may turn
inward through a neck before joining the outer film, so it is not restricted to
the graph ``z=h(r)``.  The meridian is revolved and tetrahedralized with Gmsh;
all boundary sets are then recovered from tetra connectivity.
"""


from __future__ import annotations


from dataclasses import dataclass, field


import math


import numpy as np


from scipy.integrate import solve_bvp


from scipy.optimize import brentq


from scipy.special import i0


@dataclass(frozen=True)
class YoungLaplaceMeridian:
    r_m: np.ndarray
    z_m: np.ndarray
    tangent_angle_rad: np.ndarray
    pressure_jump_pa: float
    arc_length_m: float
    contact_radius_m: float
    rim_radius_m: float
    neck_radius_m: float


def sphere_lower_z(
    radius_m: np.ndarray | float,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray | float:
    radius = np.asarray(radius_m, dtype=float)
    sphere_radius = float(sphere_radius_m)
    clipped = np.minimum(radius, sphere_radius * (1.0 - 1.0e-12))
    height = float(sphere_tip_z_m) + sphere_radius - np.sqrt(
        np.maximum(sphere_radius * sphere_radius - clipped * clipped, 0.0)
    )
    if np.isscalar(radius_m):
        return float(height)
    return height


def solve_zero_angle_sphere_film_meridian(
    *,
    contact_radius_m: float,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
    film_junction_z_m: float,
    density_kg_m3: float,
    gravity_m_s2: float,
    surface_tension_n_m: float,
    samples: int = 48,
    tolerance: float = 2.0e-5,
) -> YoungLaplaceMeridian:
    """Solve a local axisymmetric Young-Laplace bridge by arc length.

    The solid and outer film are completely wetting.  Starting at the sphere,
    the interface is tangent to the lower spherical surface with the opposite
    orientation; at the film junction it is horizontal.  The pressure jump and
    total arc length are solved parameters, not prescribed profile constants.
    """

    contact_radius = float(contact_radius_m)
    sphere_radius = float(sphere_radius_m)
    if not 0.0 < contact_radius < sphere_radius:
        raise ValueError("contact_radius_m must lie inside the sphere radius")
    contact_z = float(
        sphere_lower_z(
            contact_radius,
            sphere_radius_m=sphere_radius,
            sphere_tip_z_m=float(sphere_tip_z_m),
        )
    )
    axial = math.sqrt(max(sphere_radius * sphere_radius - contact_radius * contact_radius, 1.0e-30))
    solid_angle = math.atan2(contact_radius, axial)
    contact_tangent = solid_angle - math.pi

    xi = np.linspace(0.0, 1.0, max(120, int(samples) * 4))
    radial_guess = contact_radius + max(0.02 * contact_radius, 2.0e-6) * xi
    height_guess = contact_z + (float(film_junction_z_m) - contact_z) * xi
    tangent_guess = contact_tangent * (1.0 - xi)
    guess = np.vstack((radial_guess, height_guess, tangent_guess))
    gamma = float(surface_tension_n_m)
    rho_g = float(density_kg_m3) * float(gravity_m_s2)

    # Equation (zero-angle axisymmetric Young--Laplace seed BVP):
    #   dr/ds = cos(psi),  dz/ds = sin(psi),
    #   dpsi/ds = (Delta p-rho*g*(z-z_J))/gamma-sin(psi)/r.
    # The boundary function below enforces z(r_J)=h_film and psi(r_J)=0.
    # Source: Orr, Scriven & Rivas (1975),
    # doi:10.1017/S0022112075000572.
    def ode(_xi: np.ndarray, state: np.ndarray, params: np.ndarray) -> np.ndarray:
        pressure_jump = float(params[0])
        arc_length = math.exp(float(np.clip(params[1], -40.0, 10.0)))
        radius = np.maximum(state[0], 1.0e-12)
        height = state[1]
        tangent = state[2]
        curvature = (
            pressure_jump + rho_g * (height - float(film_junction_z_m))
        ) / max(gamma, 1.0e-30)
        return np.vstack(
            (
                arc_length * np.cos(tangent),
                arc_length * np.sin(tangent),
                arc_length * (curvature - np.sin(tangent) / radius),
            )
        )

    # Equation (zero-angle seed junction closure):
    #   z_YL(r_J)=h_film(r_J),
    #   psi_YL(r_J)=0 (mod pi).
    # Finite-film reference: Siekman et al. (2025),
    # doi:10.1063/5.0267643.
    def boundary(left: np.ndarray, right: np.ndarray, _params: np.ndarray) -> np.ndarray:
        return np.asarray(
            (
                left[0] - contact_radius,
                left[1] - contact_z,
                left[2] - contact_tangent,
                right[1] - float(film_junction_z_m),
                right[2],
            ),
            dtype=float,
        )

    pressure_guess = gamma / max(contact_radius, 1.0e-12)
    arc_guess = max(0.15 * contact_radius, abs(contact_z - float(film_junction_z_m)))
    result = solve_bvp(
        ode,
        boundary,
        xi,
        guess,
        p=np.asarray((pressure_guess, math.log(max(arc_guess, 1.0e-18))), dtype=float),
        tol=float(tolerance),
        max_nodes=30000,
    )
    if not bool(result.success):
        raise RuntimeError(f"Young-Laplace bridge solve failed: {result.message}")
    query = np.linspace(0.0, 1.0, max(12, int(samples)))
    solved = np.asarray(result.sol(query), dtype=float)
    return YoungLaplaceMeridian(
        r_m=solved[0],
        z_m=solved[1],
        tangent_angle_rad=solved[2],
        pressure_jump_pa=float(result.p[0]),
        arc_length_m=math.exp(float(result.p[1])),
        contact_radius_m=contact_radius,
        rim_radius_m=float(solved[0, -1]),
        neck_radius_m=float(np.min(solved[0])),
    )


def sphere_meridian_volume_integral(
    contact_radius_m: float,
    *,
    sphere_radius_m: float,
) -> float:
    """Return ``pi integral(r^2 dz)`` along the lower sphere from 0 to CL."""

    contact = float(contact_radius_m)
    sphere = float(sphere_radius_m)
    radial = np.linspace(0.0, contact, 600)
    axial = sphere - np.sqrt(np.maximum(sphere * sphere - radial * radial, 0.0))
    return float(np.trapezoid(math.pi * radial * radial, axial))


def bridge_volume_from_meridian(
    profile: YoungLaplaceMeridian,
    *,
    sphere_radius_m: float,
) -> float:
    """Liquid volume above the undisturbed film enclosed by a bridge profile."""

    free_integral = float(
        np.trapezoid(math.pi * np.asarray(profile.r_m) ** 2, np.asarray(profile.z_m))
    )
    solid_integral = sphere_meridian_volume_integral(
        float(profile.contact_radius_m),
        sphere_radius_m=float(sphere_radius_m),
    )
    return float(-(free_integral + solid_integral))


def solve_sphere_film_meridian_for_contact_and_volume(
    *,
    contact_radius_m: float,
    bridge_volume_m3: float,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
    film_junction_z_m: float,
    density_kg_m3: float,
    gravity_m_s2: float,
    surface_tension_n_m: float,
    contact_angle_rad: float = 0.0,
    film_junction_tangent_rad: float = 0.0,
    enforce_zero_contact_angle: bool = False,
    enforce_contact_angle: bool = False,
    constrain_free_contact_angle: bool = False,
    samples: int = 52,
    previous: YoungLaplaceMeridian | None = None,
) -> YoungLaplaceMeridian:
    """Young-Laplace bridge at fixed mesh CL and conserved bridge volume.

    Pressure, arc length, contact angle, and film-junction radius are solved
    by default.  With ``enforce_contact_angle=True`` the supplied dynamic
    angle is imposed and the junction tangent becomes an output;
    ``enforce_zero_contact_angle=True`` is the backward-compatible shorthand
    for imposing zero.  ``contact_angle_rad`` is otherwise only the nonlinear
    initial guess.  ``constrain_free_contact_angle`` parameterizes the solved
    free angle on its physical open interval ``(0, pi)``; it does not impose
    an angle value.  No experimental bridge radius or angle enters the solve.
    """

    contact = float(contact_radius_m)
    sphere = float(sphere_radius_m)
    target_volume = max(float(bridge_volume_m3), 1.0e-18)
    solid_angle = math.asin(float(np.clip(contact / sphere, -0.999999, 0.999999)))
    fixed_contact_angle = bool(
        enforce_zero_contact_angle or enforce_contact_angle
    )
    imposed_contact_angle = (
        0.0 if bool(enforce_zero_contact_angle) else float(contact_angle_rad)
    )
    contact_tangent = solid_angle - math.pi + imposed_contact_angle
    # ``previous`` is a nonlinear initial guess, not proof of equilibrium.
    # A transported Lagrangian contour can have the requested contact point,
    # volume, and endpoint angle while its interior curvature is far from the
    # Young--Laplace pressure balance.  The former endpoint-only early return
    # therefore made local pressure relaxation a no-op precisely on accepted
    # ALE states.  Always evaluate the BVP; solve_bvp already converges in one
    # Newton update when ``previous`` is an actual solution.
    contact_z = float(
        sphere_lower_z(
            contact,
            sphere_radius_m=sphere,
            sphere_tip_z_m=float(sphere_tip_z_m),
        )
    )
    solid_volume_integral = sphere_meridian_volume_integral(
        contact,
        sphere_radius_m=sphere,
    )
    target_free_integral = -target_volume - solid_volume_integral
    xi = np.linspace(0.0, 1.0, max(180, int(samples) * 4))

    if previous is not None and len(previous.r_m) >= 4:
        old_x = np.linspace(0.0, 1.0, len(previous.r_m))
        radius_guess = np.interp(xi, old_x, np.asarray(previous.r_m, dtype=float))
        radius_guess += contact - float(radius_guess[0])
        height_guess = np.interp(xi, old_x, np.asarray(previous.z_m, dtype=float))
        height_guess += contact_z - float(height_guess[0])
        tangent_guess = np.interp(
            xi, old_x, np.asarray(previous.tangent_angle_rad, dtype=float)
        )
        pressure_guess = float(previous.pressure_jump_pa)
        arc_guess = float(previous.arc_length_m)
        angle_guess = (
            imposed_contact_angle
            if fixed_contact_angle
            else float(previous.tangent_angle_rad[0] - (solid_angle - math.pi))
        )
        tangent_guess += (
            solid_angle - math.pi + angle_guess - float(tangent_guess[0])
        )
    else:
        seed = solve_zero_angle_sphere_film_meridian(
            contact_radius_m=contact,
            sphere_radius_m=sphere,
            sphere_tip_z_m=float(sphere_tip_z_m),
            film_junction_z_m=float(film_junction_z_m),
            density_kg_m3=float(density_kg_m3),
            gravity_m_s2=float(gravity_m_s2),
            surface_tension_n_m=float(surface_tension_n_m),
            samples=max(24, int(samples)),
            tolerance=1.0e-4,
        )
        old_x = np.linspace(0.0, 1.0, len(seed.r_m))
        radius_guess = np.interp(xi, old_x, seed.r_m)
        height_guess = np.interp(xi, old_x, seed.z_m)
        tangent_guess = np.interp(xi, old_x, seed.tangent_angle_rad)
        tangent_guess += contact_tangent - float(tangent_guess[0])
        pressure_guess = float(seed.pressure_jump_pa)
        arc_guess = float(seed.arc_length_m)
        angle_guess = float(contact_angle_rad)

    free_guess = np.zeros_like(xi)
    free_guess[1:] = np.cumsum(
        0.5
        * math.pi
        * (radius_guess[1:] ** 2 + radius_guess[:-1] ** 2)
        * np.diff(height_guess)
    )
    if abs(float(free_guess[-1])) > 1.0e-30:
        free_guess *= target_free_integral / float(free_guess[-1])
    guess = np.vstack((radius_guess, height_guess, tangent_guess, free_guess))
    gamma = float(surface_tension_n_m)
    rho_g = float(density_kg_m3) * float(gravity_m_s2)
    # Solve the BVP in capillary-length units.  In SI units the boundary
    # residual combines millimetre coordinates with an O(1e-10 m3) volume
    # integral, which makes continuation between 0.1 s timesteps needlessly
    # ill-conditioned.  With l_c=sqrt(gamma/rho g), gravity has unit
    # coefficient and every boundary residual is O(1).
    capillary_length = math.sqrt(gamma / max(rho_g, 1.0e-30))
    contact_nd = contact / capillary_length
    contact_z_nd = contact_z / capillary_length
    film_z_nd = float(film_junction_z_m) / capillary_length
    target_free_integral_nd = target_free_integral / capillary_length**3
    radius_guess_nd = radius_guess / capillary_length
    height_guess_nd = height_guess / capillary_length
    free_guess_nd = free_guess / capillary_length**3
    pressure_guess_nd = pressure_guess * capillary_length / gamma
    arc_guess_nd = arc_guess / capillary_length
    guess_nd = np.vstack(
        (radius_guess_nd, height_guess_nd, tangent_guess, free_guess_nd)
    )

    def solved_free_contact_angle(raw_parameter: float) -> float:
        if not bool(constrain_free_contact_angle):
            return float(raw_parameter)
        # A logistic coordinate prevents Newton continuation from selecting
        # the same tangent after one or more spurious 2*pi windings.  The
        # Young--Laplace residual still solves the angle: neither endpoint nor
        # any startup/r_m value is prescribed.
        coordinate = float(np.clip(raw_parameter, -40.0, 40.0))
        return math.pi / (1.0 + math.exp(-coordinate))

    def free_contact_angle_coordinate(angle_rad: float) -> float:
        if not bool(constrain_free_contact_angle):
            return float(angle_rad)
        epsilon = 1.0e-10
        fraction = float(
            np.clip(float(angle_rad) / math.pi, epsilon, 1.0 - epsilon)
        )
        return math.log(fraction / (1.0 - fraction))

    # Equation (volume-constrained axisymmetric Young--Laplace BVP):
    #   dr/ds = cos(psi),  dz/ds = sin(psi),
    #   dpsi/ds = (Delta p-rho*g*(z-z_J))/gamma-sin(psi)/r,
    #   dV/ds = pi*r^2*sin(psi).
    # Source: Orr, Scriven & Rivas (1975),
    # doi:10.1017/S0022112075000572.
    def ode(_xi: np.ndarray, state: np.ndarray, params: np.ndarray) -> np.ndarray:
        pressure_jump = float(params[0])
        arc_length = math.exp(float(np.clip(params[1], -40.0, 10.0)))
        radius = np.maximum(state[0], 1.0e-12)
        height = state[1]
        tangent = state[2]
        curvature = pressure_jump + height - film_z_nd
        return np.vstack(
            (
                arc_length * np.cos(tangent),
                arc_length * np.sin(tangent),
                arc_length * (curvature - np.sin(tangent) / radius),
                arc_length * math.pi * radius * radius * np.sin(tangent),
            )
        )

    # Equation (online film/YL endpoint match):
    #   z_YL(r_J)=h_film(r_J),
    #   psi_YL(r_J)=atan(dh_film/dr) (mod pi),
    #   V_YL=V_br.
    # Finite-film reference: Siekman et al. (2025),
    # doi:10.1063/5.0267643.
    def boundary(left: np.ndarray, right: np.ndarray, _params: np.ndarray) -> np.ndarray:
        if fixed_contact_angle:
            return np.asarray(
                (
                    left[0] - contact_nd,
                    left[1] - contact_z_nd,
                    left[2] - contact_tangent,
                    left[3],
                    right[1] - film_z_nd,
                    right[3] - target_free_integral_nd,
                ),
                dtype=float,
            )
        solved_contact_tangent = (
            solid_angle
            - math.pi
            + solved_free_contact_angle(float(_params[2]))
        )
        return np.asarray(
            (
                left[0] - contact_nd,
                left[1] - contact_z_nd,
                left[2] - solved_contact_tangent,
                left[3],
                right[1] - film_z_nd,
                right[2] - float(film_junction_tangent_rad),
                right[3] - target_free_integral_nd,
            ),
            dtype=float,
        )

    solver_parameters = (
        np.asarray(
            (
                pressure_guess_nd,
                math.log(max(arc_guess_nd, 1.0e-18)),
            ),
            dtype=float,
        )
        if fixed_contact_angle
        else np.asarray(
            (
                pressure_guess_nd,
                math.log(max(arc_guess_nd, 1.0e-18)),
                free_contact_angle_coordinate(angle_guess),
            ),
            dtype=float,
        )
    )

    result = solve_bvp(
        ode,
        boundary,
        xi,
        guess_nd,
        p=solver_parameters,
        tol=8.0e-5,
        max_nodes=100000,
    )
    if not bool(result.success):
        raise RuntimeError(f"Volume-constrained Young-Laplace solve failed: {result.message}")
    query = np.linspace(0.0, 1.0, max(12, int(samples)))
    solved = np.asarray(result.sol(query), dtype=float)
    return YoungLaplaceMeridian(
        r_m=capillary_length * solved[0],
        z_m=capillary_length * solved[1],
        tangent_angle_rad=solved[2],
        pressure_jump_pa=float(result.p[0]) * gamma / capillary_length,
        arc_length_m=capillary_length * math.exp(float(result.p[1])),
        contact_radius_m=contact,
        rim_radius_m=capillary_length * float(solved[0, -1]),
        neck_radius_m=capillary_length * float(np.min(solved[0])),
    )


def _revolve_planar_triangles(
    planar_points: np.ndarray,
    triangles: np.ndarray,
    azimuthal_sectors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Revolve an x-z triangulation into an anisotropic full-360 tetra mesh."""

    base = np.asarray(planar_points, dtype=float)
    tri = np.asarray(triangles, dtype=int).reshape((-1, 3))
    sectors = max(int(azimuthal_sectors), 8)
    radius = np.abs(base[:, 0])
    axis = radius <= max(1.0e-12, 1.0e-9 * float(np.max(radius)))
    index = np.full((len(base), sectors), -1, dtype=int)
    points: list[tuple[float, float, float]] = []
    base_vertex: list[int] = []
    for vertex in range(len(base)):
        if axis[vertex]:
            index[vertex, :] = len(points)
            points.append((0.0, 0.0, float(base[vertex, 2])))
            base_vertex.append(vertex)
            continue
        for sector in range(sectors):
            angle = 2.0 * math.pi * sector / sectors
            index[vertex, sector] = len(points)
            points.append(
                (
                    float(radius[vertex] * math.cos(angle)),
                    float(radius[vertex] * math.sin(angle)),
                    float(base[vertex, 2]),
                )
            )
            base_vertex.append(vertex)

    tetrahedra: list[list[int]] = []
    for raw in tri:
        ordered = np.sort(raw)
        axis_count = int(np.count_nonzero(axis[ordered]))
        for sector in range(sectors):
            following = (sector + 1) % sectors
            lower = [int(index[v, sector]) for v in ordered]
            upper = [int(index[v, following]) for v in ordered]
            if axis_count == 0:
                tetrahedra.extend(
                    (
                        [lower[0], lower[1], lower[2], upper[2]],
                        [lower[0], lower[1], upper[1], upper[2]],
                        [lower[0], upper[0], upper[1], upper[2]],
                    )
                )
            elif axis_count == 1:
                axis_position = int(np.flatnonzero(axis[ordered])[0])
                solid_axis = lower[axis_position]
                other = [position for position in range(3) if position != axis_position]
                first, second = other
                tetrahedra.extend(
                    (
                        [solid_axis, lower[first], lower[second], upper[second]],
                        [solid_axis, lower[first], upper[second], upper[first]],
                    )
                )
            elif axis_count == 2:
                radial_position = int(np.flatnonzero(~axis[ordered])[0])
                axis_positions = [position for position in range(3) if position != radial_position]
                tetrahedra.append(
                    [
                        lower[axis_positions[0]],
                        lower[axis_positions[1]],
                        lower[radial_position],
                        upper[radial_position],
                    ]
                )

    points_array = np.asarray(points, dtype=float)
    tets = np.asarray(tetrahedra, dtype=int)
    if tets.size == 0:
        finite = np.all(np.isfinite(base), axis=1) if base.ndim == 2 else np.zeros(0, dtype=bool)
        raise RuntimeError(
            "Planar-to-axisymmetric revolution produced no tetrahedra "
            f"(planar_points={len(base)}, triangles={len(tri)}, "
            f"finite_points={int(np.count_nonzero(finite))}, "
            f"axis_points={int(np.count_nonzero(axis))})"
        )
    tets = tets.reshape((-1, 4))
    tet_points = points_array[tets]
    signed = np.einsum(
        "ij,ij->i",
        tet_points[:, 1] - tet_points[:, 0],
        np.cross(tet_points[:, 2] - tet_points[:, 0], tet_points[:, 3] - tet_points[:, 0]),
    )
    negative = signed < 0.0
    if np.any(negative):
        swapped = tets[negative, 1].copy()
        tets[negative, 1] = tets[negative, 2]
        tets[negative, 2] = swapped
    keep = np.abs(signed) > 6.0e-26
    return points_array, tets[keep], np.asarray(base_vertex, dtype=int)
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_operators.operators.unstructured_bridge_mesh'] = 3372

# ========================================================================
# Inline source: _case153_ddgclib.operators.free_surface_mesh
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_operators.operators.free_surface_mesh'] = r'''"""Utilities for axisymmetric 3D free-surface mesh states."""


from __future__ import annotations


from dataclasses import dataclass


from pathlib import Path


import math


import numpy as np


def projected_volume_under_surface_ul(vertices_m: np.ndarray, faces: np.ndarray) -> float:
    """Volume under a triangulated height field over the substrate plane."""

    vertices = np.asarray(vertices_m, dtype=float)
    tri = vertices[np.asarray(faces, dtype=int)]
    xy0 = tri[:, 0, :2]
    xy1 = tri[:, 1, :2]
    xy2 = tri[:, 2, :2]
    projected_area = 0.5 * np.abs(
        (xy1[:, 0] - xy0[:, 0]) * (xy2[:, 1] - xy0[:, 1])
        - (xy2[:, 0] - xy0[:, 0]) * (xy1[:, 1] - xy0[:, 1])
    )
    mean_z = np.mean(tri[:, :, 2], axis=1)
    return float(np.sum(projected_area * mean_z) * 1.0e9)
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_operators.operators.free_surface_mesh'] = 3929

# ========================================================================
# Inline source: _case153_ddgclib.operators.mesh_dynamics
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_operators.operators.mesh_dynamics'] = r'''"""Mesh-dynamic operators for ddgclib tetra/free-surface calculations.

This module is the reusable mesh side of the PR33/PR35/PR37 workflow.  It
keeps the state as vertices and tetrahedra, computes force-driven vertex
velocities, applies a sparse tetra-volume pressure projection, and supplies
the geometric constraints needed by sphere/film contact-line cases.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

try:  # Optional but substantially improves large tetra solves.
    import pyamg
except ImportError:  # pragma: no cover - exercised by minimal installations.
    pyamg = None


def _krylov_preconditioner(matrix: sparse.csr_matrix) -> spla.LinearOperator:
    """Return an AMG preconditioner, with a diagonal fallback."""

    if pyamg is not None and matrix.shape[0] >= 500:
        hierarchy = pyamg.smoothed_aggregation_solver(
            matrix,
            symmetry="symmetric",
            max_coarse=200,
        )
        return hierarchy.aspreconditioner(cycle="V")
    diagonal = matrix.diagonal()
    diagonal = np.where(np.abs(diagonal) > 1.0e-300, diagonal, 1.0)
    return spla.LinearOperator(matrix.shape, matvec=lambda x: x / diagonal)


@dataclass(frozen=True)
class PressureProjectionResult:
    """Diagnostics returned by the sparse tetra pressure projection."""

    pressure_pa: np.ndarray
    residual_before_m3_s: float
    residual_after_m3_s: float
    pressure_l2_pa: float
    pressure_linf_pa: float
    solver_info: int
    mini_bubble_velocity_m_s: np.ndarray | None = None
    p2_edges: np.ndarray | None = None
    p2_edge_velocity_m_s: np.ndarray | None = None
    # PR33 pressure contribution to the vertex momentum equation.  This is
    # stored explicitly so callers do not hide it inside a recovered PR35
    # Cauchy residual.
    pressure_force_n: np.ndarray | None = None
    # Optional force-space reaction for a velocity upper-bound active set.
    # This is deliberately separate from ``pressure_force_n=B.T*p``.
    constraint_force_n: np.ndarray | None = None
    constraint_multiplier_n: np.ndarray | None = None
    upper_velocity_constraint_active: bool = False
    unconstrained_upper_velocity_value_m_s: np.ndarray | None = None
    upper_velocity_constraint_residual_m_s: np.ndarray | None = None


def tetra_mini_bubble_velocity(
    points: np.ndarray,
    tets: np.ndarray,
    pressure_pa: np.ndarray,
    *,
    viscosity_pa_s: float,
    density_kg_m3: float,
    dt_s: float,
    viscous_form: str = "vector_laplacian",
) -> np.ndarray:
    """Reconstruct the condensed MINI velocity bubble in every tetrahedron.

    The pressure stabilization used by the MINI element is obtained by
    eliminating the element-interior velocity ``b*u_b``.  The same ``u_b``
    must be restored when evaluating volume fluxes; otherwise the algebraic
    pressure solve is stable but the physical velocity field is missing its
    through-element mode.  The normalized bubble is
    ``b=256*lambda0*lambda1*lambda2*lambda3``.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    pressure = np.asarray(pressure_pa, dtype=float)
    if pressure.shape != (len(pts),):
        raise ValueError("pressure_pa must contain one P1 value per vertex")
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    result = np.zeros((len(tet_arr), 3), dtype=float)
    if not np.any(valid):
        return result
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    mu = max(float(viscosity_pa_s), 1.0e-300)
    density = max(float(density_kg_m3), 0.0)
    dt = max(float(dt_s), 1.0e-300)
    bubble_gradient_tensor = (
        (65536.0 / 15120.0)
        * volume[:, None, None]
        * np.einsum("tia,tib->tab", grad, grad)
    )
    grad_bubble_sq = np.trace(
        bubble_gradient_tensor, axis1=1, axis2=2
    )
    bubble_mass = (65536.0 / 415800.0) * volume
    scalar_momentum = mu * grad_bubble_sq + density * bubble_mass / dt
    bubble_divergence = (-(32.0 / 105.0) * volume)[:, None, None] * grad
    pressure_load = np.einsum(
        "tia,ti->ta", bubble_divergence, pressure[nodes]
    )
    if _normalize_viscous_form(viscous_form) == "vector_laplacian":
        result[valid] = -pressure_load / np.maximum(
            scalar_momentum[:, None], 1.0e-300
        )
    else:
        bubble_momentum = (
            scalar_momentum[:, None, None] * np.eye(3, dtype=float)[None]
            + mu * bubble_gradient_tensor
        )
        result[valid] = -np.linalg.solve(
            bubble_momentum, pressure_load[:, :, None]
        )[:, :, 0]
    return result


@dataclass(frozen=True)
class _MiniBubbleMomentumData:
    """Element data for an exact transient MINI-bubble condensation.

    The historical MINI path condensed only ``B_b A_b^-1 B_b.T`` into the
    pressure block.  That is sufficient for a steady, unloaded bubble, but a
    transient body-force problem also has the exact element terms

    ``A_vb = rho/dt * integral(lambda_i*b) I``,
    ``f_b  = integral(b*f_body) + rho/dt*integral(b*u_old)``,

    where ``b=256*lambda0*lambda1*lambda2*lambda3``.  Keeping these values in
    one object makes the condensed solve and the reconstructed bubble use the
    identical quadrature-free coefficients.
    """

    valid_tet_indices: np.ndarray
    nodes: np.ndarray
    bubble_momentum_n_s_m: np.ndarray
    inverse_bubble_momentum_m_s_n: np.ndarray
    bubble_divergence_m2: np.ndarray
    vertex_bubble_inertia_n_s_m: np.ndarray
    bubble_rhs_n: np.ndarray
    previous_bubble_velocity_m_s: np.ndarray


def _mini_bubble_momentum_data(
    points: np.ndarray,
    tets: np.ndarray,
    *,
    previous_vertex_velocity_m_s: np.ndarray,
    previous_bubble_velocity_m_s: np.ndarray | None,
    body_force_density_n_m3: np.ndarray | None,
    viscosity_pa_s: float,
    inertia_density_kg_m3: float,
    dt_s: float,
    viscous_form: str,
) -> _MiniBubbleMomentumData:
    """Return exact local MINI momentum, body-load, and history terms."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    old_vertex = np.asarray(previous_vertex_velocity_m_s, dtype=float)
    if old_vertex.shape != pts.shape:
        raise ValueError("previous_vertex_velocity_m_s must match points")
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    valid_indices = np.flatnonzero(valid)
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    tet_count = len(tet_arr)

    if previous_bubble_velocity_m_s is None:
        old_bubble_all = np.zeros((tet_count, 3), dtype=float)
    else:
        old_bubble_all = np.asarray(previous_bubble_velocity_m_s, dtype=float)
        if old_bubble_all.shape != (tet_count, 3):
            raise ValueError(
                "mini_bubble_previous_velocity_m_s must have shape "
                "(n_tets, 3)"
            )
    old_bubble = old_bubble_all[valid]

    if body_force_density_n_m3 is None:
        body_density = np.zeros((len(nodes), 3), dtype=float)
    else:
        supplied_body = np.asarray(body_force_density_n_m3, dtype=float)
        if supplied_body.shape == (3,):
            body_density = np.broadcast_to(supplied_body, (len(nodes), 3)).copy()
        elif supplied_body.shape == (tet_count, 3):
            body_density = supplied_body[valid].copy()
        else:
            raise ValueError(
                "mini_bubble_body_force_density_n_m3 must have shape (3,) "
                "or (n_tets, 3)"
            )
    if not np.all(np.isfinite(body_density)):
        raise ValueError("MINI bubble body-force density must be finite")

    mu = max(float(viscosity_pa_s), 1.0e-300)
    density = max(float(inertia_density_kg_m3), 0.0)
    dt = max(float(dt_s), 1.0e-300)
    bubble_gradient_tensor = (
        (65536.0 / 15120.0)
        * volume[:, None, None]
        * np.einsum("tia,tib->tab", grad, grad)
    )
    grad_bubble_sq = np.trace(
        bubble_gradient_tensor, axis1=1, axis2=2
    )
    bubble_mass = (65536.0 / 415800.0) * volume
    scalar_momentum = mu * grad_bubble_sq + density * bubble_mass / dt
    bubble_momentum = (
        scalar_momentum[:, None, None] * np.eye(3, dtype=float)[None]
    )
    if _normalize_viscous_form(viscous_form) == "symmetric_gradient":
        bubble_momentum = bubble_momentum + mu * bubble_gradient_tensor
    inverse_bubble_momentum = np.linalg.inv(bubble_momentum)

    bubble_integral = (32.0 / 105.0) * volume
    vertex_bubble_mass = (8.0 / 105.0) * volume
    bubble_divergence = -bubble_integral[:, None, None] * grad
    vertex_bubble_inertia = density * vertex_bubble_mass / dt

    # Exact backward-Euler history tested with b: the old P1 field contributes
    # four equal int(lambda_i*b) terms, and the old bubble contributes int(b^2).
    old_vertex_sum = np.sum(old_vertex[nodes], axis=1)
    bubble_rhs = bubble_integral[:, None] * body_density
    bubble_rhs += (density / dt) * (
        vertex_bubble_mass[:, None] * old_vertex_sum
        + bubble_mass[:, None] * old_bubble
    )
    return _MiniBubbleMomentumData(
        valid_tet_indices=valid_indices,
        nodes=nodes,
        bubble_momentum_n_s_m=bubble_momentum,
        inverse_bubble_momentum_m_s_n=inverse_bubble_momentum,
        bubble_divergence_m2=bubble_divergence,
        vertex_bubble_inertia_n_s_m=vertex_bubble_inertia,
        bubble_rhs_n=bubble_rhs,
        previous_bubble_velocity_m_s=old_bubble,
    )


def _apply_exact_mini_bubble_condensation(
    momentum: sparse.csr_matrix,
    divergence: sparse.csr_matrix,
    full_momentum_rhs: np.ndarray,
    data: _MiniBubbleMomentumData,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Condense loaded transient MINI bubbles into the P1 mixed system."""

    nodes = np.asarray(data.nodes, dtype=int)
    n_vertices = int(divergence.shape[0])
    n_dofs = 3 * n_vertices
    if len(nodes) == 0:
        return (
            momentum,
            divergence,
            np.asarray(full_momentum_rhs, dtype=float).copy(),
            np.zeros(n_vertices, dtype=float),
        )
    inverse = np.asarray(data.inverse_bubble_momentum_m_s_n, dtype=float)
    cross = np.asarray(data.vertex_bubble_inertia_n_s_m, dtype=float)
    bubble_divergence = np.asarray(data.bubble_divergence_m2, dtype=float)
    inverse_rhs = np.einsum("tab,tb->ta", inverse, data.bubble_rhs_n)

    # A_hat = A_vv - A_vb A_bb^-1 A_bv.  Assemble nine component
    # blocks separately to avoid a (n_tet,4,3,4,3) temporary on large meshes.
    node_rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    node_columns = np.tile(nodes, (1, 4)).reshape(-1)
    momentum_correction = sparse.csr_matrix((n_dofs, n_dofs), dtype=float)
    for component_a in range(3):
        for component_b in range(3):
            local_scalar = (
                cross * cross * inverse[:, component_a, component_b]
            )
            local = np.broadcast_to(
                local_scalar[:, None, None], (len(nodes), 4, 4)
            )
            block = sparse.coo_matrix(
                (
                    local.reshape(-1),
                    (
                        3 * node_rows + component_a,
                        3 * node_columns + component_b,
                    ),
                ),
                shape=(n_dofs, n_dofs),
            ).tocsr()
            momentum_correction = momentum_correction + block
    condensed_momentum = (momentum - momentum_correction).tocsr()

    # B_hat = B_v - B_b A_bb^-1 A_bv.  Every one of the four local P1
    # velocity nodes has the same scalar vertex-bubble mass coupling.
    divergence_factor = np.einsum(
        "tia,tab,t->tib", bubble_divergence, inverse, cross
    )
    divergence_correction = sparse.csr_matrix(
        divergence.shape, dtype=float
    )
    pressure_rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    for component in range(3):
        local = np.broadcast_to(
            divergence_factor[:, :, component, None],
            (len(nodes), 4, 4),
        )
        block = sparse.coo_matrix(
            (
                local.reshape(-1),
                (
                    pressure_rows,
                    3 * node_columns + component,
                ),
            ),
            shape=divergence.shape,
        ).tocsr()
        divergence_correction = divergence_correction + block
    condensed_divergence = (divergence - divergence_correction).tocsr()

    # The vertex equation has the old-bubble cross-mass load before
    # condensation, while eliminating the new bubble subtracts
    # A_vb*A_bb^-1*f_b.  Both are exact element contributions.
    rhs = np.asarray(full_momentum_rhs, dtype=float).copy()
    vertex_local_rhs = cross[:, None] * (
        data.previous_bubble_velocity_m_s - inverse_rhs
    )
    for local_vertex in range(4):
        for component in range(3):
            np.add.at(
                rhs,
                3 * nodes[:, local_vertex] + component,
                vertex_local_rhs[:, component],
            )

    # B_hat*u - S*p = -B_b*A_bb^-1*f_b.
    continuity_rhs = np.zeros(n_vertices, dtype=float)
    local_continuity_rhs = -np.einsum(
        "tia,ta->ti", bubble_divergence, inverse_rhs
    )
    for local_pressure in range(4):
        np.add.at(
            continuity_rhs,
            nodes[:, local_pressure],
            local_continuity_rhs[:, local_pressure],
        )
    return condensed_momentum, condensed_divergence, rhs, continuity_rhs


def _reconstruct_exact_mini_bubble_velocity(
    data: _MiniBubbleMomentumData,
    tets: np.ndarray,
    vertex_velocity_m_s: np.ndarray,
    pressure_pa: np.ndarray,
) -> np.ndarray:
    """Reconstruct bubbles from the same loaded transient local equation."""

    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(vertex_velocity_m_s, dtype=float)
    pressure = np.asarray(pressure_pa, dtype=float)
    result = np.zeros((len(tet_arr), 3), dtype=float)
    if len(data.nodes) == 0:
        return result
    current_vertex_sum = np.sum(velocity[data.nodes], axis=1)
    vertex_coupling = (
        data.vertex_bubble_inertia_n_s_m[:, None] * current_vertex_sum
    )
    pressure_load = np.einsum(
        "tia,ti->ta", data.bubble_divergence_m2, pressure[data.nodes]
    )
    local_rhs = data.bubble_rhs_n - vertex_coupling - pressure_load
    result[data.valid_tet_indices] = np.einsum(
        "tab,tb->ta", data.inverse_bubble_momentum_m_s_n, local_rhs
    )
    return result


@dataclass(frozen=True)
class ViscousVelocityResult:
    """Forces and convergence data returned by the tetra-viscous solve."""

    residual_l2_n: float
    velocity_linf_m_s: float
    solver_info: int
    operator_diagonal_n_s_m: np.ndarray
    # Direct PR35 Case-12 Newtonian Cauchy force used by the momentum solver:
    #
    #   sigma = mu * (grad(u) + grad(u).T),
    #   F_i = -sum_T |T| * sigma_T @ grad(N_i) = -K_mu @ u.
    #
    # This is a solver force, not a residual-based diagnostic.
    cauchy_force_n: np.ndarray | None = None
    # Physical right-hand-side force associated with any explicit linear
    # velocity-constraint multiplier in the saddle system.
    constraint_force_n: np.ndarray | None = None


def _axisymmetric_ring_indices(
    points: np.ndarray,
    *,
    tolerance_m: float = 1.0e-11,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return cylindrical radii and one ring index per spatial point."""

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_points, 3)")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius = np.hypot(pts[:, 0], pts[:, 1])
    meridian = np.column_stack((radius, pts[:, 2]))
    keys = np.rint(meridian / tolerance).astype(np.int64)
    _unique, ring = np.unique(keys, axis=0, return_inverse=True)
    ring_count = int(np.max(ring)) + 1 if len(ring) else 0
    return radius, ring, ring_count


def _exact_axisymmetric_pressure_transform(
    points: np.ndarray,
    *,
    tolerance_m: float = 1.0e-11,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Map one reduced P1 pressure coefficient to each meridian ring."""

    pts = np.asarray(points, dtype=float)
    _radius, ring, ring_count = _axisymmetric_ring_indices(
        pts, tolerance_m=tolerance_m
    )
    transform = sparse.coo_matrix(
        (
            np.ones(len(pts), dtype=float),
            (np.arange(len(pts), dtype=int), ring),
        ),
        shape=(len(pts), ring_count),
    ).tocsr()
    return transform, ring


def _exact_axisymmetric_velocity_transform(
    points: np.ndarray,
    constrained_dofs: np.ndarray,
    *,
    tangent_vertex_directions: np.ndarray | None = None,
    tolerance_m: float = 1.0e-11,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Return a Cartesian velocity basis for an axisymmetric node set.

    Vertices of a revolved tetra mesh are grouped by their common ``(r, z)``
    meridian coordinate.  Each unconstrained off-axis ring receives one
    radial and one axial velocity degree of freedom.  Axis vertices retain
    only axial velocity, which is the regular axisymmetric limit.  A nonzero
    tangent direction replaces the two meridional velocity degrees of freedom
    by one sliding degree of freedom, allowing a contact-line no-penetration
    condition to be imposed in the saddle-point system rather than projected
    afterward.

    ``points`` may contain either the P1 mesh vertices or the complete P2
    velocity-node set (vertices followed by tetra-edge midpoints).  Thus the
    same construction constrains every Taylor--Hood velocity degree of
    freedom, not merely the returned vertex velocities.
    """

    pts = np.asarray(points, dtype=float)
    constrained = np.asarray(constrained_dofs, dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_vertices, 3)")
    if constrained.shape != (3 * len(pts),):
        raise ValueError("constrained_dofs must contain three entries per vertex")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius, geometric_ring, _geometric_ring_count = _axisymmetric_ring_indices(
        pts, tolerance_m=tolerance
    )

    vertex_constrained = constrained.reshape((-1, 3))
    if np.any(vertex_constrained != vertex_constrained[:, :1]):
        raise ValueError(
            "Exact axisymmetric reduction currently requires whole-vertex constraints"
        )
    vertex_fixed = vertex_constrained[:, 0]

    tangent = None
    tangent_active = np.zeros(len(pts), dtype=bool)
    if tangent_vertex_directions is not None:
        tangent = np.asarray(tangent_vertex_directions, dtype=float)
        if tangent.shape != pts.shape:
            raise ValueError("tangent_vertex_directions must match points")
        tangent_norm = np.linalg.norm(tangent, axis=1)
        tangent_active = tangent_norm > 1.0e-14
        tangent = tangent.copy()
        tangent[tangent_active] /= tangent_norm[tangent_active, None]

    # Coincident geometric nodes may legitimately belong to different
    # boundary spaces (for example a fixed solid seed node and a free PR37
    # contact-line node).  Pressure remains one coefficient per geometric
    # (r,z) ring, but velocity groups must also respect fixed/free and
    # tangent/free classifications.
    velocity_key = np.column_stack(
        (
            geometric_ring,
            vertex_fixed.astype(np.int8),
            tangent_active.astype(np.int8),
        )
    )
    _unique_velocity_key, ring = np.unique(
        velocity_key, axis=0, return_inverse=True
    )
    ring_count = int(np.max(ring)) + 1 if len(ring) else 0

    radial_column = np.full(ring_count, -1, dtype=int)
    axial_column = np.full(ring_count, -1, dtype=int)
    tangent_column = np.full(ring_count, -1, dtype=int)
    velocity_dofs = 0
    for group in range(ring_count):
        members = np.flatnonzero(ring == group)
        if members.size == 0 or vertex_fixed[members[0]]:
            continue
        if tangent_active[members[0]]:
            tangent_column[group] = velocity_dofs
            velocity_dofs += 1
            continue
        if float(np.mean(radius[members])) > 2.0 * tolerance:
            radial_column[group] = velocity_dofs
            velocity_dofs += 1
        axial_column[group] = velocity_dofs
        velocity_dofs += 1

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for vertex in range(len(pts)):
        group = int(ring[vertex])
        if vertex_fixed[vertex]:
            continue
        if tangent_column[group] >= 0:
            assert tangent is not None
            column = int(tangent_column[group])
            for component in range(3):
                value = float(tangent[vertex, component])
                if abs(value) > 1.0e-15:
                    rows.append(3 * vertex + component)
                    columns.append(column)
                    values.append(value)
            continue
        if radial_column[group] >= 0:
            inverse_radius = 1.0 / max(float(radius[vertex]), tolerance)
            column = int(radial_column[group])
            rows.extend((3 * vertex, 3 * vertex + 1))
            columns.extend((column, column))
            values.extend(
                (
                    float(pts[vertex, 0]) * inverse_radius,
                    float(pts[vertex, 1]) * inverse_radius,
                )
            )
        if axial_column[group] >= 0:
            rows.append(3 * vertex + 2)
            columns.append(int(axial_column[group]))
            values.append(1.0)

    velocity_transform = sparse.coo_matrix(
        (values, (rows, columns)),
        shape=(3 * len(pts), velocity_dofs),
    ).tocsr()
    return velocity_transform, ring


def _exact_axisymmetric_transforms(
    points: np.ndarray,
    constrained_dofs: np.ndarray,
    *,
    tangent_vertex_directions: np.ndarray | None = None,
    tolerance_m: float = 1.0e-11,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Return velocity and pressure transforms for a P1 axisymmetric solve.

    Galerkin reduction with both transforms constrains velocity *and* pressure
    during the solve; it is not an a-posteriori azimuthal average.
    """

    velocity_transform, velocity_ring = _exact_axisymmetric_velocity_transform(
        points,
        constrained_dofs,
        tangent_vertex_directions=tangent_vertex_directions,
        tolerance_m=tolerance_m,
    )
    pressure_transform, pressure_ring = _exact_axisymmetric_pressure_transform(
        points, tolerance_m=tolerance_m
    )
    # Velocity rings may be split by boundary-condition class while pressure
    # retains one coefficient per geometric meridian ring.  The mixed
    # Galerkin products below support these distinct bases directly.
    return velocity_transform, pressure_transform, velocity_ring


def implicit_tetra_stokes_velocity_pressure(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    viscous_form: str = "vector_laplacian",
    dt_s: float,
    inertia_weight: float = 1.0,
    continuity_source_m3_s: np.ndarray | None = None,
    continuity_velocity_coupling: sparse.spmatrix | None = None,
    mini_bubble_consistent_momentum: bool = False,
    mini_bubble_body_force_density_n_m3: np.ndarray | None = None,
    mini_bubble_previous_velocity_m_s: np.ndarray | None = None,
    constrained_vertices: np.ndarray | None = None,
    prescribed_vertex_velocities_m_s: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    tangent_vertex_directions: np.ndarray | None = None,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    linear_velocity_constraints: sparse.spmatrix | None = None,
    linear_velocity_constraint_rhs_m_s: np.ndarray | None = None,
    pressure_stabilization_coefficient: float = 1.0 / 12.0,
    pressure_stabilization_method: str = "mini",
    pressure_relative_regularization: float = 1.0e-10,
    rtol: float = 1.0e-8,
    maxiter: int = 500,
    symmetric_equilibration_steps: int = 0,
    linear_system_cache: dict | None = None,
    case_pressure_continuity_model: object | None = None,
    linear_residual_refinement_steps: int = 0,
) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
    """Solve the coupled PR33/PR35 velocity-pressure system on P1 tetrahedra.

    The earlier split projection replaced the inverse viscous operator in the
    pressure Schur complement by its diagonal.  That approximation is poor in
    a thin film and can leave alternating radial fluxes.  This routine solves
    the stabilized saddle-point system directly:

    ``[A  B.T; B  -S] [u, p] = [M u_old / dt + F, 0]``.

    ``A`` contains inertia, PR35 viscosity, and optional implicit capillarity;
    ``B`` is the PR33 weak divergence, and ``S`` is the standard equal-order
    pressure stabilization.  ``continuity_source_m3_s`` supplies the weak
    conservative transfer row in ``B u-S p=q``; omitting it gives ``q=0``.
    No case-specific profile or validation datum is used by this operator.

    An optional case-owned thin-film pressure/continuity reduction may supply
    a conservative flux RHS and a reduced pressure basis. It never replaces
    B.T or K_mu in momentum or the named pressure/Cauchy force arrays. Its
    default is None, retaining the original PR33/PR35 equations exactly.

    ``mini_bubble_consistent_momentum`` is deliberately opt-in so historical
    cases retain their original algebra.  When enabled with MINI pressure
    stabilization, the solver also condenses the exact bubble body-force
    load, vertex--bubble inertial cross block, and previous P1/bubble history.
    The caller supplies a volumetric force density (for gravity,
    ``rho*[0,0,-g]``) in addition to its ordinary assembled P1 vertex loads.
    """

    points_arr = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(velocities_m_s, dtype=float)
    force = np.asarray(external_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    if velocity.shape != points_arr.shape or force.shape != points_arr.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points.")
    if masses.shape != (len(points_arr),):
        raise ValueError("masses_kg must have one entry per vertex.")

    dt = max(float(dt_s), 1.0e-30)
    inertia = max(float(inertia_weight), 0.0)
    mass_diagonal = np.repeat(inertia * np.maximum(masses, 0.0) / dt, 3)
    viscosity_scalar = float(
        np.asarray(viscosity_pa_s, dtype=float).reshape(-1)[0]
    )
    assembly_cache = (
        linear_system_cache.setdefault("operator_assembly", {})
        if linear_system_cache is not None
        else None
    )
    assembly_key = (
        int(points_arr.__array_interface__["data"][0]),
        points_arr.shape,
        int(tet_arr.__array_interface__["data"][0]),
        tet_arr.shape,
        float(viscosity_scalar),
        str(viscous_form),
        float(dt),
        float(inertia),
        str(pressure_stabilization_method).lower(),
        float(pressure_stabilization_coefficient),
        bool(mini_bubble_consistent_momentum),
    )
    reuse_assembly = bool(
        assembly_cache is not None
        and assembly_cache.get("key") == assembly_key
    )
    if reuse_assembly:
        viscous_stiffness = assembly_cache["viscous_stiffness"]
    else:
        viscous_stiffness = tetra_viscous_stiffness_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s,
            viscous_form=viscous_form,
        )
    momentum = viscous_stiffness + sparse.diags(
        mass_diagonal, format="csr"
    )
    if additional_stiffness_n_s_m is not None:
        extra = sparse.csr_matrix(additional_stiffness_n_s_m)
        if extra.shape != momentum.shape:
            raise ValueError(
                "additional_stiffness_n_s_m must have shape (3*n_vertices, 3*n_vertices)."
            )
        momentum = momentum + extra

    stabilization_method = str(pressure_stabilization_method).lower()
    if bool(mini_bubble_consistent_momentum) and stabilization_method != "mini":
        raise ValueError(
            "mini_bubble_consistent_momentum requires MINI stabilization"
        )
    if (
        not bool(mini_bubble_consistent_momentum)
        and (
            mini_bubble_body_force_density_n_m3 is not None
            or mini_bubble_previous_velocity_m_s is not None
        )
    ):
        raise ValueError(
            "MINI bubble body/history data require "
            "mini_bubble_consistent_momentum=True"
        )

    constrained = constrained_dof_mask(len(points_arr), constrained_vertices)
    prescribed_velocity = np.zeros_like(points_arr)
    if prescribed_vertex_velocities_m_s is not None:
        prescribed_velocity = np.asarray(
            prescribed_vertex_velocities_m_s, dtype=float
        ).copy()
        if prescribed_velocity.shape != points_arr.shape:
            raise ValueError(
                "prescribed_vertex_velocities_m_s must match points"
            )
        prescribed_dof_mask = np.linalg.norm(
            prescribed_velocity, axis=1
        ) > 0.0
        constrained_vertex_mask = constrained.reshape((-1, 3))[:, 0]
        if np.any(prescribed_dof_mask & ~constrained_vertex_mask):
            raise ValueError(
                "nonzero prescribed velocity requires a constrained vertex"
            )
    prescribed_vector = prescribed_velocity.reshape(-1)
    free = ~constrained
    divergence = (
        assembly_cache["divergence"]
        if reuse_assembly
        else tet_vertex_divergence_matrix(points_arr, tet_arr)
    )
    continuity_source = (
        np.zeros(len(points_arr), dtype=float)
        if continuity_source_m3_s is None
        else np.asarray(continuity_source_m3_s, dtype=float)
    )
    if continuity_source.shape != (len(points_arr),):
        raise ValueError(
            "continuity_source_m3_s must have one value per pressure vertex"
        )
    mini_momentum_data = None
    cached_stabilization = (
        assembly_cache.get("stabilization")
        if reuse_assembly
        else None
    )
    cached_density = (
        assembly_cache.get("density")
        if reuse_assembly
        else None
    )
    if cached_stabilization is not None:
        stabilization = cached_stabilization
        density = float(cached_density)
    elif stabilization_method == "mini":
        valid_tet, tet_volume, _tet_gradient = _tet_shape_gradients(
            points_arr, tet_arr
        )
        liquid_volume = float(np.sum(tet_volume[valid_tet]))
        density = float(np.sum(masses)) / max(liquid_volume, 1.0e-300)
        stabilization = tetra_mini_pressure_stabilization_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s=viscosity_scalar,
            density_kg_m3=inertia * density,
            dt_s=dt,
            viscous_form=viscous_form,
        )
    else:
        stabilization = tetra_pressure_stabilization_matrix(
            points_arr,
            tet_arr,
            viscosity_pa_s=viscosity_scalar,
            coefficient=float(pressure_stabilization_coefficient),
        )
        density = 0.0
    if assembly_cache is not None and not reuse_assembly:
        assembly_cache.clear()
        assembly_cache.update(
            {
                "key": assembly_key,
                "viscous_stiffness": viscous_stiffness,
                "divergence": divergence,
                "stabilization": stabilization,
                "density": float(density),
            }
        )
        linear_system_cache["operator_assembly_builds"] = int(
            linear_system_cache.get("operator_assembly_builds", 0)
        ) + 1
    elif reuse_assembly and linear_system_cache is not None:
        linear_system_cache["operator_assembly_reuses"] = int(
            linear_system_cache.get("operator_assembly_reuses", 0)
        ) + 1
    full_momentum_rhs = (
        mass_diagonal * velocity.reshape(-1) + force.reshape(-1)
    )
    bubble_continuity_rhs = np.zeros(len(points_arr), dtype=float)
    if bool(mini_bubble_consistent_momentum):
        mini_momentum_data = _mini_bubble_momentum_data(
            points_arr,
            tet_arr,
            previous_vertex_velocity_m_s=velocity,
            previous_bubble_velocity_m_s=mini_bubble_previous_velocity_m_s,
            body_force_density_n_m3=mini_bubble_body_force_density_n_m3,
            viscosity_pa_s=viscosity_scalar,
            inertia_density_kg_m3=inertia * density,
            dt_s=dt,
            viscous_form=viscous_form,
        )
        (
            momentum,
            divergence,
            full_momentum_rhs,
            bubble_continuity_rhs,
        ) = _apply_exact_mini_bubble_condensation(
            momentum,
            divergence,
            full_momentum_rhs,
            mini_momentum_data,
        )
    pressure_offset = np.zeros(len(points_arr), dtype=float)
    continuity_stabilization = stabilization
    velocity_transform = None
    pressure_transform = None
    if case_pressure_continuity_model is not None:
        if (not bool(enforce_exact_axisymmetry)
                or stabilization_method != "mini"
                or mini_bubble_consistent_momentum):
            raise ValueError("Case thin-film reduction requires axisymmetric P1/MINI without bubble momentum condensation")
        velocity_transform, pressure_transform, _ring = _exact_axisymmetric_transforms(
            points_arr, constrained,
            tangent_vertex_directions=tangent_vertex_directions,
            tolerance_m=float(axisymmetry_tolerance_m),
        )
        pressure_transform, pressure_offset, film_gradient, film_stabilization = (
            case_pressure_continuity_model.prepare(
                points=points_arr, tets=tet_arr,
                pressure_transform=pressure_transform,
                viscosity_pa_s=viscosity_scalar,
                inertia_density_kg_m3=inertia * density,
                dt_s=dt, viscous_form=viscous_form,
            )
        )
        # Conservative case RHS: replace the film's condensed radial flux,
        # rather than adding a Reynolds flux to the existing FEM flux.
        continuity_stabilization = (stabilization - film_stabilization).tocsr()
        continuity_operator = (divergence + film_gradient).tocsr()
    else:
        continuity_operator = divergence
    if continuity_velocity_coupling is not None:
        velocity_coupling = sparse.csr_matrix(
            continuity_velocity_coupling
        )
        if velocity_coupling.shape != divergence.shape:
            raise ValueError(
                "continuity_velocity_coupling must have shape "
                "(n_pressure_vertices, 3*n_vertices)"
            )
        continuity_operator = (continuity_operator - velocity_coupling).tocsr()
    divergence_free = divergence[:, free].tocsr()
    continuity_free = continuity_operator[:, free].tocsr()
    schur_scale = continuity_free @ sparse.diags(
        1.0 / np.maximum(np.abs(momentum.diagonal()[free]), 1.0e-300),
        format="csr",
    ) @ divergence_free.T
    pressure_scale = (
        float(np.mean(np.abs((schur_scale + stabilization).diagonal())))
        if stabilization.shape[0]
        else 0.0
    )
    pressure_regularization = max(
        float(pressure_relative_regularization) * max(pressure_scale, 1.0e-30),
        1.0e-30,
    )
    pressure_block = -(
        continuity_stabilization
        + pressure_regularization
        * sparse.eye(stabilization.shape[0], format="csr")
    )
    # Eliminate the nonhomogeneous Dirichlet trace u=g from both mixed
    # equations.  Omitting either term makes the pressure solve compensate a
    # boundary motion that is absent from its algebraic continuity equation:
    #
    #   A_ff u_f + B_f.T p = f_f - A_fc g_c
    #   B_f u_f - S p     =       - B_c g_c.
    momentum_rhs = (
        full_momentum_rhs
        - np.asarray(divergence.T @ pressure_offset).ravel()
        - np.asarray(momentum @ prescribed_vector).ravel()
    )[free]
    continuity_rhs = (
        bubble_continuity_rhs
        + continuity_source
        - np.asarray(pressure_block @ pressure_offset).ravel()
        - np.asarray(
            continuity_operator @ prescribed_vector, dtype=float
        ).ravel()
    )
    constraint_free = None
    constraint_rhs = np.empty(0, dtype=float)
    if linear_velocity_constraints is not None:
        constraint = sparse.csr_matrix(linear_velocity_constraints)
        if constraint.shape[1] != 3 * len(points_arr):
            raise ValueError(
                "linear_velocity_constraints must have 3*n_vertices columns"
            )
        supplied_rhs = np.asarray(
            linear_velocity_constraint_rhs_m_s, dtype=float
        ).reshape(-1)
        if supplied_rhs.shape != (constraint.shape[0],):
            raise ValueError(
                "linear_velocity_constraint_rhs_m_s must match constraint rows"
            )
        constraint_rhs = supplied_rhs - np.asarray(
            constraint @ prescribed_vector, dtype=float
        ).ravel()
        constraint_free = constraint[:, free].tocsr()
    if bool(enforce_exact_axisymmetry):
        if velocity_transform is None:
            velocity_transform, pressure_transform, _ring = (
                _exact_axisymmetric_transforms(
                    points_arr,
                    constrained,
                    tangent_vertex_directions=tangent_vertex_directions,
                    tolerance_m=float(axisymmetry_tolerance_m),
                )
            )
        velocity_transform_free = velocity_transform[free, :].tocsr()
        reduced_momentum = (
            velocity_transform_free.T
            @ momentum[free][:, free]
            @ velocity_transform_free
        ).tocsr()
        reduced_pressure_gradient = (
            pressure_transform.T
            @ divergence_free
            @ velocity_transform_free
        ).tocsr()
        reduced_continuity = (
            pressure_transform.T
            @ continuity_free
            @ velocity_transform_free
        ).tocsr()
        reduced_pressure_block = (
            pressure_transform.T @ pressure_block @ pressure_transform
        ).tocsr()
        if case_pressure_continuity_model is not None:
            reduced_pressure_block = (reduced_pressure_block
                                      - case_pressure_continuity_model.reynolds_laplacian).tocsr()
        reduced_constraint = (
            constraint_free @ velocity_transform_free
            if constraint_free is not None
            else None
        )
        if reduced_constraint is None:
            system = sparse.bmat(
                (
                    (reduced_momentum, reduced_pressure_gradient.T),
                    (reduced_continuity, reduced_pressure_block),
                ),
                format="csr",
            )
        else:
            zero_pc = sparse.csr_matrix(
                (reduced_pressure_block.shape[0], reduced_constraint.shape[0])
            )
            zero_cc = sparse.csr_matrix(
                (reduced_constraint.shape[0], reduced_constraint.shape[0])
            )
            system = sparse.bmat(
                (
                    (
                        reduced_momentum,
                        reduced_pressure_gradient.T,
                        reduced_constraint.T,
                    ),
                    (reduced_continuity, reduced_pressure_block, zero_pc),
                    (reduced_constraint, zero_pc.T, zero_cc),
                ),
                format="csr",
            )
        reduced_momentum_rhs = np.asarray(
            velocity_transform_free.T @ momentum_rhs, dtype=float
        ).ravel()
        reduced_continuity_rhs = np.asarray(
            pressure_transform.T @ continuity_rhs, dtype=float
        ).ravel()
        rhs = np.concatenate(
            (reduced_momentum_rhs, reduced_continuity_rhs, constraint_rhs)
        )
        velocity_unknowns = int(velocity_transform.shape[1])
        pressure_unknowns = int(pressure_transform.shape[1])
    else:
        reduced_momentum = momentum[free][:, free].tocsr()
        if constraint_free is None:
            system = sparse.bmat(
                (
                    (reduced_momentum, divergence_free.T),
                    (continuity_free, pressure_block),
                ),
                format="csr",
            )
        else:
            zero_pc = sparse.csr_matrix(
                (pressure_block.shape[0], constraint_free.shape[0])
            )
            zero_cc = sparse.csr_matrix(
                (constraint_free.shape[0], constraint_free.shape[0])
            )
            system = sparse.bmat(
                (
                    (reduced_momentum, divergence_free.T, constraint_free.T),
                    (continuity_free, pressure_block, zero_pc),
                    (constraint_free, zero_pc.T, zero_cc),
                ),
                format="csr",
            )
        rhs = np.concatenate((momentum_rhs, continuity_rhs, constraint_rhs))
        velocity_unknowns = int(np.count_nonzero(free))
        pressure_unknowns = int(pressure_block.shape[0])

    info = 0
    direct_factor = None
    solution_scaling = np.ones(system.shape[0], dtype=float)
    factor_system = system.tocsc()
    factor_rhs = np.asarray(rhs, dtype=float).copy()
    for _ in range(max(int(symmetric_equilibration_steps), 0)):
        row_maximum = np.asarray(
            np.abs(factor_system).max(axis=1).toarray(),
            dtype=float,
        ).reshape(-1)
        diagonal_scaling = 1.0 / np.sqrt(
            np.maximum(row_maximum, 1.0e-300)
        )
        diagonal_scaling = np.clip(
            diagonal_scaling,
            1.0e-12,
            1.0e12,
        )
        scaling_matrix = sparse.diags(
            diagonal_scaling,
            format="csc",
        )
        factor_system = (
            scaling_matrix @ factor_system @ scaling_matrix
        ).tocsc()
        factor_rhs *= diagonal_scaling
        solution_scaling *= diagonal_scaling
    if system.shape[0] <= 100000:
        if linear_system_cache is None:
            solution = solution_scaling * spla.spsolve(
                factor_system,
                factor_rhs,
            )
        else:
            system_csc = factor_system
            # A nonlinear PR37 solve can alternate between the unconstrained
            # and sphere-active-set matrices while changing only the RHS.
            # Retaining only the most recent LU factorization therefore
            # refactorized both matrices on every Cox iteration.  Keep a small
            # exact matrix cache; equality is still bitwise, so no factor is
            # ever reused for a changed operator.
            factor_caches = linear_system_cache.setdefault(
                "factorizations_cached", []
            )
            matching_factor = None
            for cached in factor_caches:
                cached_system = cached.get("system_csc")
                cached_factor = cached.get("factor")
                if (
                    cached_system is not None
                    and cached_factor is not None
                    and cached_system.shape == system_csc.shape
                    and np.array_equal(
                        cached_system.indptr, system_csc.indptr
                    )
                    and np.array_equal(
                        cached_system.indices, system_csc.indices
                    )
                    and np.array_equal(
                        cached_system.data, system_csc.data
                    )
                ):
                    matching_factor = cached_factor
                    break
            if matching_factor is not None:
                solution = solution_scaling * matching_factor.solve(
                    factor_rhs
                )
                direct_factor = matching_factor
                linear_system_cache["hits"] = int(
                    linear_system_cache.get("hits", 0)
                ) + 1
            else:
                factor = spla.splu(system_csc)
                solution = solution_scaling * factor.solve(factor_rhs)
                direct_factor = factor
                factor_caches.append(
                    {
                        "system_csc": system_csc,
                        "factor": factor,
                    }
                )
                if len(factor_caches) > 16:
                    del factor_caches[0]
                linear_system_cache["factorizations"] = int(
                    linear_system_cache.get("factorizations", 0)
                ) + 1
    else:
        diagonal = np.maximum(np.abs(system.diagonal()), 1.0e-30)
        solution, info = spla.minres(
            system,
            rhs,
            M=sparse.diags(1.0 / diagonal, format="csr"),
            rtol=float(rtol),
            maxiter=int(maxiter),
        )
    if info != 0 or not np.all(np.isfinite(solution)):
        solution = spla.lsmr(
            system,
            rhs,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
        )[0]
        info = -abs(int(info)) if int(info) != 0 else 0

    def refine_linear_solution(values, target_rhs):
        """Numerical residual correction with the same matrix and force RHS.

        Row equilibration balances pressure-continuity and momentum units;
        refinement never changes an operator, source, or prescribed motion.
        Defaults to zero steps for all historical PR33/PR35 callers.
        """
        result = np.asarray(values, dtype=float)
        if direct_factor is None:
            return result
        residual = np.asarray(target_rhs - system @ result).ravel()
        score = float(np.max(np.abs(solution_scaling * residual)))
        for _ in range(max(int(linear_residual_refinement_steps), 0)):
            correction = solution_scaling * direct_factor.solve(solution_scaling * residual)
            candidate = result + correction
            trial_residual = np.asarray(target_rhs - system @ candidate).ravel()
            trial_score = float(np.max(np.abs(solution_scaling * trial_residual)))
            if not np.all(np.isfinite(candidate)) or trial_score >= score:
                break
            result, residual, score = candidate, trial_residual, trial_score
        return result

    solution = refine_linear_solution(solution, rhs)

    if linear_system_cache is not None and direct_factor is not None:
        constraint_count = int(
            0
            if linear_velocity_constraints is None
            else sparse.csr_matrix(linear_velocity_constraints).shape[0]
        )

        def build_velocity_increment_rhs(
            *,
            external_forces_increment_n: np.ndarray | None = None,
            continuity_source_increment_m3_s: np.ndarray | None = None,
            linear_velocity_constraint_rhs_increment_m_s: (
                np.ndarray | None
            ) = None,
        ) -> np.ndarray:
            force_increment = np.zeros(3 * len(points_arr), dtype=float)
            if external_forces_increment_n is not None:
                supplied_force = np.asarray(
                    external_forces_increment_n,
                    dtype=float,
                )
                if supplied_force.shape != points_arr.shape:
                    raise ValueError(
                        "external_forces_increment_n must match points"
                    )
                force_increment = supplied_force.reshape(-1)
            source_increment = np.zeros(len(points_arr), dtype=float)
            if continuity_source_increment_m3_s is not None:
                source_increment = np.asarray(
                    continuity_source_increment_m3_s,
                    dtype=float,
                ).reshape(-1)
                if source_increment.shape != (len(points_arr),):
                    raise ValueError(
                        "continuity_source_increment_m3_s must have one "
                        "value per pressure vertex"
                    )
            constraint_increment = np.zeros(
                constraint_count,
                dtype=float,
            )
            if linear_velocity_constraint_rhs_increment_m_s is not None:
                constraint_increment = np.asarray(
                    linear_velocity_constraint_rhs_increment_m_s,
                    dtype=float,
                ).reshape(-1)
                if constraint_increment.shape != (constraint_count,):
                    raise ValueError(
                        "linear_velocity_constraint_rhs_increment_m_s "
                        "must match the active constraint rows"
                    )

            if bool(enforce_exact_axisymmetry):
                assert velocity_transform is not None
                assert pressure_transform is not None
                increment_momentum_rhs = np.asarray(
                    velocity_transform_free.T
                    @ force_increment[free],
                    dtype=float,
                ).ravel()
                increment_continuity_rhs = np.asarray(
                    pressure_transform.T @ source_increment,
                    dtype=float,
                ).ravel()
            else:
                increment_momentum_rhs = force_increment[free]
                increment_continuity_rhs = source_increment
            return np.concatenate(
                (
                    increment_momentum_rhs,
                    increment_continuity_rhs,
                    constraint_increment,
                )
            )

        def velocity_from_increment_solution(
            increment_solution: np.ndarray,
        ) -> np.ndarray:
            supplied_solution = np.asarray(
                increment_solution,
                dtype=float,
            ).reshape(-1)
            if not np.all(np.isfinite(supplied_solution)):
                raise RuntimeError(
                    "cached PR35 RHS-increment solve is not finite"
                )
            increment_velocity = np.zeros(
                3 * len(points_arr),
                dtype=float,
            )
            if bool(enforce_exact_axisymmetry):
                increment_velocity = np.asarray(
                    velocity_transform
                    @ supplied_solution[:velocity_unknowns],
                    dtype=float,
                ).ravel()
            else:
                increment_velocity[free] = supplied_solution[
                    :velocity_unknowns
                ]
            return increment_velocity.reshape(points_arr.shape)

        def solve_velocity_increment(
            *,
            external_forces_increment_n: np.ndarray | None = None,
            continuity_source_increment_m3_s: np.ndarray | None = None,
            linear_velocity_constraint_rhs_increment_m_s: (
                np.ndarray | None
            ) = None,
        ) -> np.ndarray:
            """Apply the current exact LU to one physical RHS increment."""

            increment_rhs = build_velocity_increment_rhs(
                external_forces_increment_n=external_forces_increment_n,
                continuity_source_increment_m3_s=(
                    continuity_source_increment_m3_s
                ),
                linear_velocity_constraint_rhs_increment_m_s=(
                    linear_velocity_constraint_rhs_increment_m_s
                ),
            )
            increment_solution = solution_scaling * np.asarray(
                direct_factor.solve(solution_scaling * increment_rhs),
                dtype=float,
            )
            increment_solution = refine_linear_solution(increment_solution, increment_rhs)
            linear_system_cache["sensitivity_rhs_solves"] = int(
                linear_system_cache.get("sensitivity_rhs_solves", 0)
            ) + 1
            linear_system_cache["sensitivity_factor_calls"] = int(
                linear_system_cache.get("sensitivity_factor_calls", 0)
            ) + 1
            return velocity_from_increment_solution(increment_solution)

        def solve_velocity_increments(
            increments: list[dict[str, np.ndarray | None]],
        ) -> np.ndarray:
            """Apply one multi-RHS LU solve to several physical increments."""

            if not increments:
                return np.empty((0,) + points_arr.shape, dtype=float)
            rhs_columns = [
                build_velocity_increment_rhs(
                    external_forces_increment_n=increment.get(
                        "external_forces_increment_n"
                    ),
                    continuity_source_increment_m3_s=increment.get(
                        "continuity_source_increment_m3_s"
                    ),
                    linear_velocity_constraint_rhs_increment_m_s=(
                        increment.get(
                            "linear_velocity_constraint_rhs_increment_m_s"
                        )
                    ),
                )
                for increment in increments
            ]
            solved_columns = np.asarray(
                direct_factor.solve(
                    solution_scaling[:, None]
                    * np.column_stack(rhs_columns)
                ),
                dtype=float,
            )
            solved_columns *= solution_scaling[:, None]
            if solved_columns.ndim == 1:
                solved_columns = solved_columns[:, None]
            for column, column_rhs in enumerate(rhs_columns):
                solved_columns[:, column] = refine_linear_solution(solved_columns[:, column], column_rhs)
            result = np.stack(
                [
                    velocity_from_increment_solution(
                        solved_columns[:, column]
                    )
                    for column in range(solved_columns.shape[1])
                ],
                axis=0,
            )
            linear_system_cache["sensitivity_rhs_solves"] = int(
                linear_system_cache.get("sensitivity_rhs_solves", 0)
            ) + len(increments)
            linear_system_cache["sensitivity_factor_calls"] = int(
                linear_system_cache.get("sensitivity_factor_calls", 0)
            ) + 1
            return result

        linear_system_cache["solve_velocity_increment"] = (
            solve_velocity_increment
        )
        linear_system_cache["solve_velocity_increments"] = (
            solve_velocity_increments
        )

    if bool(enforce_exact_axisymmetry):
        assert velocity_transform is not None and pressure_transform is not None
        velocity_vec = prescribed_vector + np.asarray(
            velocity_transform @ solution[:velocity_unknowns], dtype=float
        ).ravel()
        pressure = np.asarray(
            pressure_transform
            @ solution[
                velocity_unknowns : velocity_unknowns + pressure_unknowns
            ],
            dtype=float,
        ).ravel()
    else:
        velocity_vec = prescribed_vector.copy()
        velocity_vec[free] = solution[:velocity_unknowns]
        pressure = np.asarray(
            solution[velocity_unknowns : velocity_unknowns + pressure_unknowns],
            dtype=float,
        )
    constraint_multipliers = np.asarray(
        solution[velocity_unknowns + pressure_unknowns :],
        dtype=float,
    )
    pressure = pressure + pressure_offset
    if linear_velocity_constraints is None:
        constraint_force = np.zeros(3 * len(points_arr), dtype=float)
    else:
        constraint_force = -np.asarray(
            sparse.csr_matrix(linear_velocity_constraints).T
            @ constraint_multipliers,
            dtype=float,
        ).reshape(-1)
    projected = velocity_vec.reshape(points_arr.shape)
    continuity = (
        continuity_operator @ velocity_vec
        - stabilization @ pressure
        - bubble_continuity_rhs
        - continuity_source
    )
    if case_pressure_continuity_model is not None:
        case_pressure_continuity_model.diagnostics["reynolds_original_full_fem_continuity_linf_m3_s"] = float(
            np.max(np.abs(divergence @ velocity_vec - stabilization @ pressure
                          - bubble_continuity_rhs - continuity_source)))
        continuity = np.asarray(
            reduced_continuity @ solution[:velocity_unknowns]
            + reduced_pressure_block @ solution[velocity_unknowns:velocity_unknowns + pressure_unknowns]
            - reduced_continuity_rhs,
        ).ravel()
        case_pressure_continuity_model.record_solution(
            continuity, solution[velocity_unknowns:velocity_unknowns + pressure_unknowns],
            velocity_vec, pressure, divergence @ velocity_vec)
    momentum_residual = (
        momentum @ velocity_vec
        + divergence.T @ pressure
        - constraint_force
        - full_momentum_rhs
    )
    mini_bubble_velocity = None
    if stabilization_method == "mini":
        if mini_momentum_data is not None:
            mini_bubble_velocity = _reconstruct_exact_mini_bubble_velocity(
                mini_momentum_data,
                tet_arr,
                projected,
                pressure,
            )
        else:
            mini_bubble_velocity = tetra_mini_bubble_velocity(
                points_arr,
                tet_arr,
                pressure,
                viscosity_pa_s=viscosity_scalar,
                density_kg_m3=inertia * density,
                dt_s=dt,
                viscous_form=viscous_form,
            )
    pressure_result = PressureProjectionResult(
        pressure_pa=pressure,
        residual_before_m3_s=float(
            np.sqrt(
                np.mean(
                    (
                        divergence @ velocity.reshape(-1)
                        - continuity_source
                    )
                    ** 2
                )
            )
        ),
        residual_after_m3_s=float(np.sqrt(np.mean(continuity**2))),
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))),
        pressure_linf_pa=float(np.max(np.abs(pressure))),
        solver_info=int(info),
        mini_bubble_velocity_m_s=mini_bubble_velocity,
        pressure_force_n=np.asarray(
            -divergence.T @ pressure, dtype=float
        ).reshape(points_arr.shape),
    )
    # This is exactly the Case-12 tetra-Cauchy force.  ``viscous_stiffness`` is
    # the same K_mu already present in the solved momentum block, so this force
    # is part of the solver equation rather than a post-hoc residual split.
    cauchy_force = -np.asarray(
        viscous_stiffness @ velocity_vec, dtype=float
    ).reshape(points_arr.shape)
    viscous_result = ViscousVelocityResult(
        residual_l2_n=float(np.sqrt(np.mean(momentum_residual[free] ** 2)))
        if np.any(free)
        else 0.0,
        velocity_linf_m_s=float(np.max(np.linalg.norm(projected, axis=1))),
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(momentum.diagonal(), dtype=float),
        cauchy_force_n=cauchy_force,
        constraint_force_n=constraint_force.reshape(points_arr.shape),
    )
    if linear_system_cache is not None and direct_factor is not None:
        def solve_updated_external_forces(
            updated_external_forces_n: np.ndarray,
        ) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
            """Solve a changed force RHS with the exact current PR35 matrix.

            Only the external nodal force may change.  All geometry,
            constraints, continuity data, and operator coefficients remain
            those of the factorized current step.  Named pressure and Cauchy
            forces are evaluated directly from that accepted solution.
            """

            updated_force = np.asarray(updated_external_forces_n, dtype=float)
            if updated_force.shape != points_arr.shape:
                raise ValueError("updated_external_forces_n must match points")
            force_increment = updated_force - force
            increment_rhs = build_velocity_increment_rhs(
                external_forces_increment_n=force_increment,
            )
            increment_solution = solution_scaling * np.asarray(
                direct_factor.solve(solution_scaling * increment_rhs),
                dtype=float,
            )
            updated_solution = refine_linear_solution(solution + increment_solution, rhs + increment_rhs)
            if bool(enforce_exact_axisymmetry):
                updated_velocity_vec = prescribed_vector + np.asarray(
                    velocity_transform
                    @ updated_solution[:velocity_unknowns],
                    dtype=float,
                ).ravel()
                updated_pressure = np.asarray(
                    pressure_transform
                    @ updated_solution[
                        velocity_unknowns : velocity_unknowns + pressure_unknowns
                    ],
                    dtype=float,
                ).ravel()
            else:
                updated_velocity_vec = prescribed_vector.copy()
                updated_velocity_vec[free] = updated_solution[
                    :velocity_unknowns
                ]
                updated_pressure = np.asarray(
                    updated_solution[
                        velocity_unknowns : velocity_unknowns + pressure_unknowns
                    ],
                    dtype=float,
                )
            updated_multipliers = np.asarray(
                updated_solution[
                    velocity_unknowns + pressure_unknowns :
                ],
                dtype=float,
            )
            updated_pressure = updated_pressure + pressure_offset
            if linear_velocity_constraints is None:
                updated_constraint_force = np.zeros(
                    3 * len(points_arr), dtype=float
                )
            else:
                updated_constraint_force = -np.asarray(
                    sparse.csr_matrix(linear_velocity_constraints).T
                    @ updated_multipliers,
                    dtype=float,
                ).reshape(-1)
            updated_velocity = updated_velocity_vec.reshape(points_arr.shape)
            updated_continuity = (
                continuity_operator @ updated_velocity_vec
                - stabilization @ updated_pressure
                - bubble_continuity_rhs
                - continuity_source
            )
            if case_pressure_continuity_model is not None:
                case_pressure_continuity_model.diagnostics["reynolds_original_full_fem_continuity_linf_m3_s"] = float(
                    np.max(np.abs(divergence @ updated_velocity_vec - stabilization @ updated_pressure
                                  - bubble_continuity_rhs - continuity_source)))
                updated_continuity = np.asarray(
                    reduced_continuity @ updated_solution[:velocity_unknowns]
                    + reduced_pressure_block @ updated_solution[velocity_unknowns:velocity_unknowns + pressure_unknowns]
                    - reduced_continuity_rhs,
                ).ravel()
                case_pressure_continuity_model.record_solution(
                    updated_continuity,
                    updated_solution[velocity_unknowns:velocity_unknowns + pressure_unknowns],
                    updated_velocity_vec, updated_pressure, divergence @ updated_velocity_vec)
            updated_momentum_residual = (
                momentum @ updated_velocity_vec
                + divergence.T @ updated_pressure
                - updated_constraint_force
                - full_momentum_rhs
                - force_increment.reshape(-1)
            )
            updated_bubble_velocity = None
            if stabilization_method == "mini":
                if mini_momentum_data is not None:
                    updated_bubble_velocity = (
                        _reconstruct_exact_mini_bubble_velocity(
                            mini_momentum_data,
                            tet_arr,
                            updated_velocity,
                            updated_pressure,
                        )
                    )
                else:
                    updated_bubble_velocity = tetra_mini_bubble_velocity(
                        points_arr,
                        tet_arr,
                        updated_pressure,
                        viscosity_pa_s=viscosity_scalar,
                        density_kg_m3=inertia * density,
                        dt_s=dt,
                        viscous_form=viscous_form,
                    )
            updated_pressure_result = PressureProjectionResult(
                pressure_pa=updated_pressure,
                residual_before_m3_s=pressure_result.residual_before_m3_s,
                residual_after_m3_s=float(
                    np.sqrt(np.mean(updated_continuity**2))
                ),
                pressure_l2_pa=float(
                    np.sqrt(np.mean(updated_pressure**2))
                ),
                pressure_linf_pa=float(np.max(np.abs(updated_pressure))),
                solver_info=int(info),
                mini_bubble_velocity_m_s=updated_bubble_velocity,
                pressure_force_n=np.asarray(
                    -divergence.T @ updated_pressure,
                    dtype=float,
                ).reshape(points_arr.shape),
            )
            updated_cauchy_force = -np.asarray(
                viscous_stiffness @ updated_velocity_vec,
                dtype=float,
            ).reshape(points_arr.shape)
            updated_viscous_result = ViscousVelocityResult(
                residual_l2_n=float(
                    np.sqrt(np.mean(updated_momentum_residual[free] ** 2))
                ) if np.any(free) else 0.0,
                velocity_linf_m_s=float(
                    np.max(np.linalg.norm(updated_velocity, axis=1))
                ),
                solver_info=int(info),
                operator_diagonal_n_s_m=np.asarray(
                    momentum.diagonal(), dtype=float
                ),
                cauchy_force_n=updated_cauchy_force,
                constraint_force_n=updated_constraint_force.reshape(
                    points_arr.shape
                ),
            )
            linear_system_cache["cached_force_rhs_updates"] = int(
                linear_system_cache.get("cached_force_rhs_updates", 0)
            ) + 1
            return (
                updated_velocity,
                updated_pressure_result,
                updated_viscous_result,
            )

        linear_system_cache["solve_updated_external_forces"] = (
            solve_updated_external_forces
        )
    return projected, pressure_result, viscous_result


def _tetra_p2_velocity_topology(
    tets: np.ndarray,
    n_vertices: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return global P2 edges and the ten scalar velocity nodes per tetra."""

    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    edge_pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=int,
    )
    local_edges = np.sort(tet_arr[:, edge_pairs], axis=2)
    edges, inverse = np.unique(
        local_edges.reshape((-1, 2)), axis=0, return_inverse=True
    )
    edge_nodes = int(n_vertices) + inverse.reshape((-1, 6))
    local_nodes = np.concatenate((tet_arr, edge_nodes), axis=1)
    return edges, local_edges, local_nodes


def _tetra_p2_stiffness_and_divergence(
    points: np.ndarray,
    tets: np.ndarray,
    viscosity_pa_s: float,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Assemble the exact degree-two Taylor-Hood tetra operators.

    Four symmetric tetra quadrature points integrate the products of linear
    P2 gradients, and ``P1 * grad(P2)``, exactly.  The returned divergence has
    one continuous P1 pressure row per original mesh vertex.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    if not np.all(valid):
        tet_arr = tet_arr[valid]
        volumes = volumes[valid]
        gradients = gradients[valid]
    else:
        volumes = volumes.copy()
        gradients = gradients.copy()
    edges, _local_edges, local_nodes = _tetra_p2_velocity_topology(
        tet_arr, len(pts)
    )
    n_velocity_nodes = len(pts) + len(edges)
    if len(tet_arr) == 0:
        return (
            sparse.csr_matrix((3 * n_velocity_nodes, 3 * n_velocity_nodes)),
            sparse.csr_matrix((len(pts), 3 * n_velocity_nodes)),
            edges,
            local_nodes,
        )

    large = 0.5854101966249685
    small = 0.1381966011250105
    barycentric = np.full((4, 4), small, dtype=float)
    np.fill_diagonal(barycentric, large)
    edge_pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=int,
    )
    local_stiffness = np.zeros((len(tet_arr), 10, 10), dtype=float)
    local_divergence = np.zeros((len(tet_arr), 4, 10, 3), dtype=float)
    for lam in barycentric:
        grad_basis = np.empty((len(tet_arr), 10, 3), dtype=float)
        grad_basis[:, :4] = (
            (4.0 * lam - 1.0)[None, :, None] * gradients
        )
        for local_edge, (first, second) in enumerate(edge_pairs):
            grad_basis[:, 4 + local_edge] = 4.0 * (
                lam[first] * gradients[:, second]
                + lam[second] * gradients[:, first]
            )
        local_stiffness += 0.25 * np.einsum(
            "tia,tja->tij", grad_basis, grad_basis
        )
        local_divergence += 0.25 * np.einsum(
            "i,tja->tija", lam, grad_basis
        )
    local_stiffness *= (
        float(viscosity_pa_s) * volumes[:, None, None]
    )
    local_divergence *= volumes[:, None, None, None]

    stiffness_rows = np.repeat(local_nodes, 10, axis=1).reshape(-1)
    stiffness_cols = np.tile(local_nodes, (1, 10)).reshape(-1)
    scalar_stiffness = sparse.coo_matrix(
        (
            local_stiffness.reshape(-1),
            (stiffness_rows, stiffness_cols),
        ),
        shape=(n_velocity_nodes, n_velocity_nodes),
    ).tocsr()
    momentum = sparse.kron(
        scalar_stiffness, sparse.eye(3, format="csr"), format="csr"
    )

    pressure_nodes = tet_arr
    divergence_rows = np.broadcast_to(
        pressure_nodes[:, :, None, None], local_divergence.shape
    ).reshape(-1)
    divergence_cols = np.broadcast_to(
        3 * local_nodes[:, None, :, None]
        + np.arange(3)[None, None, None, :],
        local_divergence.shape,
    ).reshape(-1)
    divergence = sparse.coo_matrix(
        (
            local_divergence.reshape(-1),
            (divergence_rows, divergence_cols),
        ),
        shape=(len(pts), 3 * n_velocity_nodes),
    ).tocsr()
    return momentum, divergence, edges, local_nodes


def _tetra_p2_consistent_mass(
    points: np.ndarray,
    tets: np.ndarray,
    density_kg_m3: float | np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Return the exact degree-four P2 tetra mass matrix and global edges."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, _gradients = _tet_shape_gradients(pts, tet_arr)
    density = np.asarray(density_kg_m3, dtype=float)
    if density.ndim == 0:
        density_tet = np.full(len(tet_arr), float(density), dtype=float)
    elif density.shape == (len(tet_arr),):
        density_tet = density
    else:
        raise ValueError(
            "density_kg_m3 must be scalar or one value per tetrahedron"
        )
    if not np.all(valid):
        tet_arr = tet_arr[valid]
        volumes = volumes[valid]
        density_tet = density_tet[valid]
    edges, _local_edges, local_nodes = _tetra_p2_velocity_topology(
        tet_arr, len(pts)
    )
    n_velocity_nodes = len(pts) + len(edges)
    if len(tet_arr) == 0:
        return sparse.csr_matrix((0, 0)), edges

    centroid = np.full(4, 0.25, dtype=float)
    first = 0.7857142857142857
    second = 0.07142857142857143
    paired_large = 0.3994035761667992
    paired_small = 0.1005964238332008
    barycentric: list[np.ndarray] = [centroid]
    weights: list[float] = [-0.07893333333333333]
    for index in range(4):
        value = np.full(4, second, dtype=float)
        value[index] = first
        barycentric.append(value)
        weights.append(0.04573333333333333)
    for first_index in range(4):
        for second_index in range(first_index + 1, 4):
            value = np.full(4, paired_small, dtype=float)
            value[first_index] = paired_large
            value[second_index] = paired_large
            barycentric.append(value)
            weights.append(0.14933333333333335)
    local_mass = np.zeros((len(tet_arr), 10, 10), dtype=float)
    edge_pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=int,
    )
    for lam, weight in zip(barycentric, weights):
        basis = np.empty(10, dtype=float)
        basis[:4] = lam * (2.0 * lam - 1.0)
        basis[4:] = np.asarray(
            [4.0 * lam[i] * lam[j] for i, j in edge_pairs], dtype=float
        )
        local_mass += float(weight) * basis[None, :, None] * basis[None, None, :]
    local_mass *= density_tet[:, None, None] * volumes[:, None, None]
    rows = np.repeat(local_nodes, 10, axis=1).reshape(-1)
    cols = np.tile(local_nodes, (1, 10)).reshape(-1)
    scalar_mass = sparse.coo_matrix(
        (local_mass.reshape(-1), (rows, cols)),
        shape=(n_velocity_nodes, n_velocity_nodes),
    ).tocsr()
    return sparse.kron(
        scalar_mass, sparse.eye(3, format="csr"), format="csr"
    ), edges


def p2_consistent_surface_force(
    points: np.ndarray,
    tets: np.ndarray,
    surface_faces: np.ndarray,
    vertex_surface_force_n: np.ndarray,
    vertex_surface_area_m2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a DDG nodal surface force into the conforming P2 test space.

    Cotangent force is the surface-energy derivative for the P1 geometry.  A
    Taylor-Hood momentum solve must not apply that load only to its vertex
    basis functions: doing so excites an artificial vertex/edge mode.  This
    routine reconstructs the P1 traction ``force/dual_area`` and integrates
    it exactly against every quadratic triangle basis function.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    faces = np.asarray(surface_faces, dtype=int).reshape((-1, 3))
    force = np.asarray(vertex_surface_force_n, dtype=float)
    area = np.asarray(vertex_surface_area_m2, dtype=float)
    edges, _local_edges, _local_nodes = _tetra_p2_velocity_topology(
        tet_arr, len(pts)
    )
    result = np.zeros((len(pts) + len(edges), 3), dtype=float)
    if len(faces) == 0:
        return result, edges
    traction = np.divide(
        force,
        np.maximum(area, 1.0e-300)[:, None],
        out=np.zeros_like(force),
        where=area[:, None] > 1.0e-300,
    )
    face_edges = np.sort(
        np.vstack(
            (
                faces[:, (0, 1)],
                faces[:, (0, 2)],
                faces[:, (1, 2)],
            )
        ),
        axis=1,
    )
    unique_face_edges, edge_count = np.unique(
        face_edges, axis=0, return_counts=True
    )
    boundary_vertices = np.unique(unique_face_edges[edge_count == 1])
    # At an open free-surface boundary the cotangent derivative contains a
    # line traction.  It is balanced by the solid/contact-line reaction and
    # must remain on that boundary DOF; smearing it into adjacent P2 face
    # modes creates a false capillary jet.
    traction[boundary_vertices] = 0.0
    edge_lookup = {
        (int(first), int(second)): index
        for index, (first, second) in enumerate(edges)
    }
    face_edge_pairs = ((0, 1), (0, 2), (1, 2))
    face_nodes = np.empty((len(faces), 6), dtype=int)
    face_nodes[:, :3] = faces
    for face_index, face in enumerate(faces):
        for local_edge, (first, second) in enumerate(face_edge_pairs):
            key = tuple(sorted((int(face[first]), int(face[second]))))
            face_nodes[face_index, 3 + local_edge] = (
                len(pts) + edge_lookup[key]
            )
    face_points = pts[faces]
    face_area = 0.5 * np.linalg.norm(
        np.cross(
            face_points[:, 1] - face_points[:, 0],
            face_points[:, 2] - face_points[:, 0],
        ),
        axis=1,
    )
    barycentric = [
        np.asarray((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
        np.asarray((0.6, 0.2, 0.2)),
        np.asarray((0.2, 0.6, 0.2)),
        np.asarray((0.2, 0.2, 0.6)),
    ]
    weights = (-27.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0)
    local_force = np.zeros((len(faces), 6, 3), dtype=float)
    for lam, weight in zip(barycentric, weights):
        basis = np.asarray(
            (
                lam[0] * (2.0 * lam[0] - 1.0),
                lam[1] * (2.0 * lam[1] - 1.0),
                lam[2] * (2.0 * lam[2] - 1.0),
                4.0 * lam[0] * lam[1],
                4.0 * lam[0] * lam[2],
                4.0 * lam[1] * lam[2],
            ),
            dtype=float,
        )
        local_traction = np.einsum(
            "i,fia->fa", lam, traction[faces]
        )
        local_force += (
            float(weight)
            * face_area[:, None, None]
            * basis[None, :, None]
            * local_traction[:, None, :]
        )
    for local_node in range(6):
        np.add.at(result, face_nodes[:, local_node], local_force[:, local_node])
    result[boundary_vertices] += force[boundary_vertices]
    return result, edges


def implicit_tetra_taylor_hood_velocity_pressure(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    viscosity_pa_s: float,
    density_kg_m3: float = 0.0,
    dt_s: float = 1.0,
    inertia_weight: float = 0.0,
    p2_external_forces_n: np.ndarray | None = None,
    p2_body_force_density_n_m3: np.ndarray | None = None,
    continuity_source_m3_s: np.ndarray | None = None,
    continuity_velocity_coupling: sparse.spmatrix | None = None,
    constrained_vertices: np.ndarray | None = None,
    prescribed_vertex_velocities_m_s: np.ndarray | None = None,
    tangent_vertex_directions: np.ndarray | None = None,
    p2_edge_constrained_vertices: np.ndarray | None = None,
    p2_constrained_edges: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    pressure_relative_regularization: float = 1.0e-12,
    rtol: float = 2.0e-7,
    maxiter: int = 1200,
    direct_solve_threshold: int = 90000,
) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
    """Creeping-flow P2/P1 Taylor-Hood solve on a tetrahedral liquid mesh.

    The quadratic velocity space resolves the parabolic thin-film mode that a
    one-layer P1/MINI mesh cannot represent.  Pressure remains continuous P1,
    so this is a parameter-free inf-sup-stable alternative to pressure
    stabilization; no experimental bridge data enter the operator.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(velocities_m_s, dtype=float)
    force = np.asarray(external_forces_n, dtype=float)
    if velocity.shape != pts.shape or force.shape != pts.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points")
    viscous_momentum, divergence, edges, _local_nodes = (
        _tetra_p2_stiffness_and_divergence(
            pts, tet_arr, float(viscosity_pa_s)
        )
    )
    n_vertices = len(pts)
    n_velocity_nodes = n_vertices + len(edges)
    inertia = max(float(inertia_weight), 0.0)
    dt = max(float(dt_s), 1.0e-30)
    mass = sparse.csr_matrix(viscous_momentum.shape, dtype=float)
    if inertia > 0.0:
        mass, mass_edges = _tetra_p2_consistent_mass(
            pts, tet_arr, float(density_kg_m3)
        )
        if not np.array_equal(mass_edges, edges):
            raise RuntimeError("P2 mass and stiffness edge topologies differ")
    momentum = viscous_momentum + (inertia / dt) * mass
    if additional_stiffness_n_s_m is not None:
        extra = sparse.coo_matrix(additional_stiffness_n_s_m)
        if extra.shape == momentum.shape:
            momentum = momentum + extra.tocsr()
        elif extra.shape == (3 * n_vertices, 3 * n_vertices):
            expanded = sparse.coo_matrix(
                (extra.data, (extra.row, extra.col)),
                shape=(3 * n_velocity_nodes, 3 * n_velocity_nodes),
            ).tocsr()
            momentum = momentum + expanded
        else:
            raise ValueError(
                "additional_stiffness_n_s_m must act on either the P1 "
                "vertices or the complete P2 velocity space"
            )

    fixed_vertex = np.zeros(n_vertices, dtype=bool)
    if constrained_vertices is not None:
        values = np.asarray(constrained_vertices)
        if values.dtype == bool:
            fixed_vertex[:] = values
        else:
            fixed_vertex[np.asarray(values, dtype=int)] = True
    tangent_direction = np.zeros((n_velocity_nodes, 3), dtype=float)
    tangent_vertex = np.zeros(n_velocity_nodes, dtype=bool)
    if tangent_vertex_directions is not None:
        supplied_tangent = np.asarray(
            tangent_vertex_directions, dtype=float
        )
        if supplied_tangent.shape == (n_vertices, 3):
            tangent_direction[:n_vertices] = supplied_tangent
            vertex_tangent = (
                np.linalg.norm(supplied_tangent, axis=1) > 0.0
            )
            edge_tangent = np.all(vertex_tangent[edges], axis=1)
            if np.any(edge_tangent):
                edge_ids = n_vertices + np.flatnonzero(edge_tangent)
                tangent_direction[edge_ids] = (
                    supplied_tangent[edges[edge_tangent, 0]]
                    + supplied_tangent[edges[edge_tangent, 1]]
                )
        elif supplied_tangent.shape == (n_velocity_nodes, 3):
            tangent_direction[:] = supplied_tangent
        else:
            raise ValueError(
                "tangent_vertex_directions must match either the P1 "
                "vertices or all P2 velocity nodes"
            )
        tangent_norm = np.linalg.norm(tangent_direction, axis=1)
        tangent_vertex = tangent_norm > 0.0
        if np.any(fixed_vertex & tangent_vertex[:n_vertices]):
            raise ValueError(
                "a velocity vertex cannot be both fixed and tangent-constrained"
            )
        tangent_direction[tangent_vertex] /= tangent_norm[tangent_vertex, None]

    fixed_scalar = np.zeros(n_velocity_nodes, dtype=bool)
    fixed_scalar[:n_vertices] = fixed_vertex
    fixed_scalar[n_vertices:] = np.all(fixed_vertex[edges], axis=1)
    if p2_edge_constrained_vertices is not None:
        edge_constraint_vertex = np.asarray(
            p2_edge_constrained_vertices, dtype=bool
        )
        if edge_constraint_vertex.shape != (n_vertices,):
            raise ValueError(
                "p2_edge_constrained_vertices must match the P1 vertices"
            )
        fixed_scalar[n_vertices:] |= np.all(
            edge_constraint_vertex[edges], axis=1
        )
    if p2_constrained_edges is not None:
        edge_constraint = np.asarray(p2_constrained_edges, dtype=bool)
        if edge_constraint.shape != (len(edges),):
            raise ValueError(
                "p2_constrained_edges must contain one value per P2 edge"
            )
        fixed_scalar[n_vertices:] |= edge_constraint
    if np.any(fixed_scalar & tangent_vertex):
        raise ValueError(
            "a P2 velocity node cannot be both fixed and tangent-constrained"
        )
    fixed_dof = np.repeat(fixed_scalar, 3)
    prescribed_nodes = np.zeros((n_velocity_nodes, 3), dtype=float)
    if prescribed_vertex_velocities_m_s is not None:
        prescribed_vertices = np.asarray(
            prescribed_vertex_velocities_m_s, dtype=float
        )
        if prescribed_vertices.shape != (n_vertices, 3):
            raise ValueError(
                "prescribed_vertex_velocities_m_s must match the P1 vertices"
            )
        if np.any(np.linalg.norm(prescribed_vertices[~fixed_vertex], axis=1) > 0.0):
            raise ValueError(
                "nonzero prescribed velocity requires a constrained vertex"
            )
        prescribed_nodes[:n_vertices] = prescribed_vertices
        if len(edges):
            prescribed_nodes[n_vertices:] = 0.5 * (
                prescribed_vertices[edges[:, 0]]
                + prescribed_vertices[edges[:, 1]]
            )
    prescribed_dof = prescribed_nodes.reshape(-1)

    # Build a sparse velocity basis.  In the ordinary 3-D solve each free P2
    # node contributes three Cartesian columns (or one prescribed tangent
    # column at the P1 contact line).  The exact-axisymmetric solve instead
    # groups *all* P2 nodes, including tetra-edge midpoints, by cylindrical
    # (r,z) rings and gives each ring one radial and one axial coefficient.
    if bool(enforce_exact_axisymmetry):
        p2_points = np.vstack(
            (pts, 0.5 * (pts[edges[:, 0]] + pts[edges[:, 1]]))
        )
        velocity_basis, _p2_velocity_ring = (
            _exact_axisymmetric_velocity_transform(
                p2_points,
                fixed_dof,
                tangent_vertex_directions=tangent_direction,
                tolerance_m=float(axisymmetry_tolerance_m),
            )
        )
        reduced_velocity_dofs = int(velocity_basis.shape[1])
    else:
        basis_rows: list[int] = []
        basis_columns: list[int] = []
        basis_values: list[float] = []
        reduced_velocity_dofs = 0
        for node in range(n_velocity_nodes):
            if fixed_scalar[node]:
                continue
            if tangent_vertex[node]:
                for component in range(3):
                    value = float(tangent_direction[node, component])
                    if value != 0.0:
                        basis_rows.append(3 * node + component)
                        basis_columns.append(reduced_velocity_dofs)
                        basis_values.append(value)
                reduced_velocity_dofs += 1
            else:
                for component in range(3):
                    basis_rows.append(3 * node + component)
                    basis_columns.append(reduced_velocity_dofs)
                    basis_values.append(1.0)
                    reduced_velocity_dofs += 1
        velocity_basis = sparse.coo_matrix(
            (basis_values, (basis_rows, basis_columns)),
            shape=(3 * n_velocity_nodes, reduced_velocity_dofs),
        ).tocsr()
    reduced_momentum = (
        velocity_basis.T @ momentum @ velocity_basis
    ).tocsr()

    continuity_source = (
        np.zeros(n_vertices, dtype=float)
        if continuity_source_m3_s is None
        else np.asarray(continuity_source_m3_s, dtype=float)
    )
    if continuity_source.shape != (n_vertices,):
        raise ValueError(
            "continuity_source_m3_s must have one value per P1 pressure node"
        )
    if continuity_velocity_coupling is None:
        continuity_operator = divergence
    else:
        supplied_coupling = sparse.coo_matrix(
            continuity_velocity_coupling
        )
        if supplied_coupling.shape == (
            n_vertices,
            3 * n_vertices,
        ):
            continuity_coupling = sparse.coo_matrix(
                (
                    supplied_coupling.data,
                    (
                        supplied_coupling.row,
                        supplied_coupling.col,
                    ),
                ),
                shape=(n_vertices, 3 * n_velocity_nodes),
            ).tocsr()
        elif supplied_coupling.shape == divergence.shape:
            continuity_coupling = supplied_coupling.tocsr()
        else:
            raise ValueError(
                "continuity_velocity_coupling must act on either the P1 "
                "vertices or the complete P2 velocity space"
            )
        continuity_operator = (
            divergence - continuity_coupling
        ).tocsr()

    # Pin one pressure coefficient to remove only the constant null mode.  In
    # exact-axisymmetric mode the coefficients belong to P1 (r,z) rings, so
    # both pressure trial and test spaces are reduced during the solve.
    if bool(enforce_exact_axisymmetry):
        full_pressure_basis, pressure_ring = (
            _exact_axisymmetric_pressure_transform(
                pts, tolerance_m=float(axisymmetry_tolerance_m)
            )
        )
        pressure_coefficient_free = np.ones(
            full_pressure_basis.shape[1], dtype=bool
        )
        if pressure_coefficient_free.size:
            pressure_coefficient_free[int(pressure_ring[0])] = False
        pressure_basis = full_pressure_basis[
            :, pressure_coefficient_free
        ].tocsr()
        reduced_pressure_gradient = (
            pressure_basis.T @ divergence @ velocity_basis
        ).tocsr()
        reduced_continuity = (
            pressure_basis.T @ continuity_operator @ velocity_basis
        ).tocsr()
    else:
        pressure_free = np.ones(n_vertices, dtype=bool)
        pressure_free[0] = False
        pressure_basis = sparse.eye(n_vertices, format="csr")[
            :, pressure_free
        ].tocsr()
        reduced_pressure_gradient = (
            pressure_basis.T @ divergence @ velocity_basis
        ).tocsr()
        reduced_continuity = (
            pressure_basis.T @ continuity_operator @ velocity_basis
        ).tocsr()
    inverse_momentum_diagonal = 1.0 / np.maximum(
        np.abs(reduced_momentum.diagonal()), 1.0e-300
    )
    schur_diagonal = np.asarray(
        (
            reduced_continuity
            @ sparse.diags(inverse_momentum_diagonal, format="csr")
            @ reduced_pressure_gradient.T
        ).diagonal(),
        dtype=float,
    )
    pressure_scale = (
        float(np.mean(np.abs(schur_diagonal)))
        if schur_diagonal.size
        else 1.0
    )
    # P2/P1 is inf-sup stable and one pressure value is pinned above.  Any
    # diagonal pressure block would turn exact incompressibility into
    # ``B u = epsilon p`` and, in a thin film, that tiny algebraic leakage
    # integrates into a large false bridge volume.  Keep the saddle block
    # identically zero.
    pressure_regularization = 0.0
    pressure_block = sparse.csr_matrix(
        (
            pressure_basis.shape[1],
            pressure_basis.shape[1],
        ),
        dtype=float,
    )
    system = sparse.bmat(
        (
            (reduced_momentum, reduced_pressure_gradient.T),
            (reduced_continuity, pressure_block),
        ),
        format="csr",
    )
    if p2_external_forces_n is None:
        rhs_velocity = np.zeros((n_velocity_nodes, 3), dtype=float)
        rhs_velocity[:n_vertices] = force
    else:
        rhs_velocity = np.asarray(p2_external_forces_n, dtype=float).copy()
        if rhs_velocity.shape != (n_velocity_nodes, 3):
            raise ValueError(
                "p2_external_forces_n must contain one vector per P2 node: "
                f"got {rhs_velocity.shape}, expected {(n_velocity_nodes, 3)}, "
                f"vertices={n_vertices}, edges={len(edges)}"
            )
    if p2_body_force_density_n_m3 is not None:
        body_force_density = np.asarray(
            p2_body_force_density_n_m3,
            dtype=float,
        )
        if body_force_density.shape != (3,):
            raise ValueError(
                "p2_body_force_density_n_m3 must have shape (3,)"
            )
        if not np.all(np.isfinite(body_force_density)):
            raise ValueError(
                "p2_body_force_density_n_m3 must be finite"
            )
        unit_volume_mass, body_force_edges = _tetra_p2_consistent_mass(
            pts,
            tet_arr,
            1.0,
        )
        if not np.array_equal(body_force_edges, edges):
            raise RuntimeError(
                "P2 body-force and stiffness edge topologies differ"
            )
        rhs_velocity += np.asarray(
            unit_volume_mass
            @ np.tile(body_force_density, n_velocity_nodes)
        ).reshape((-1, 3))
    old_velocity = np.zeros((n_velocity_nodes, 3), dtype=float)
    old_velocity[:n_vertices] = velocity
    if len(edges):
        old_velocity[n_vertices:] = 0.5 * (
            velocity[edges[:, 0]] + velocity[edges[:, 1]]
        )
    momentum_rhs = (
        rhs_velocity.reshape(-1)
        + (inertia / dt) * np.asarray(mass @ old_velocity.reshape(-1)).ravel()
    )
    momentum_rhs_after_constraints = (
        momentum_rhs - np.asarray(momentum @ prescribed_dof).ravel()
    )
    reduced_velocity_rhs = np.asarray(
        velocity_basis.T @ momentum_rhs_after_constraints
    ).ravel()
    reduced_continuity_rhs = np.asarray(
        pressure_basis.T @ continuity_source
    ).ravel()
    if np.any(fixed_dof):
        reduced_continuity_rhs -= np.asarray(
            pressure_basis.T
            @ continuity_operator
            @ prescribed_dof
        ).ravel()
    rhs = np.concatenate((reduced_velocity_rhs, reduced_continuity_rhs))

    info = 0
    if system.shape[0] <= max(0, int(direct_solve_threshold)):
        solution = spla.spsolve(system.tocsc(), rhs)
        if not np.all(np.isfinite(solution)):
            solution = spla.lsmr(
                system,
                rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -1
    else:
        preconditioner_diagonal = np.concatenate(
            (
                np.maximum(np.abs(reduced_momentum.diagonal()), 1.0e-30),
                np.maximum(schur_diagonal, 1.0e-30),
            )
        )
        if continuity_velocity_coupling is None:
            solution, info = spla.minres(
                system,
                rhs,
                M=sparse.diags(
                    1.0 / preconditioner_diagonal, format="csr"
                ),
                rtol=float(rtol),
                maxiter=int(maxiter),
            )
        else:
            solution, info = spla.gmres(
                system,
                rhs,
                M=sparse.diags(
                    1.0 / preconditioner_diagonal, format="csr"
                ),
                rtol=float(rtol),
                atol=0.0,
                restart=80,
                maxiter=int(maxiter),
            )
        if info != 0 or not np.all(np.isfinite(solution)):
            solution = spla.lsmr(
                system,
                rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -abs(int(info)) if int(info) else 0
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("Taylor-Hood tetra solve returned non-finite values")

    free_count = int(reduced_velocity_dofs)
    velocity_all = prescribed_dof + np.asarray(
        velocity_basis @ solution[:free_count]
    ).ravel()
    pressure = np.asarray(
        pressure_basis @ solution[free_count:], dtype=float
    ).ravel()
    vertex_velocity = velocity_all[: 3 * n_vertices].reshape((-1, 3))
    edge_velocity = velocity_all[3 * n_vertices :].reshape((-1, 3))
    continuity = (
        continuity_operator @ velocity_all - continuity_source
    )
    reduced_continuity = np.asarray(
        pressure_basis.T @ continuity, dtype=float
    ).ravel()
    continuity_diagnostic = (
        reduced_continuity
        if bool(enforce_exact_axisymmetry)
        else continuity
    )
    momentum_residual = (
        momentum @ velocity_all
        + divergence.T @ pressure
        - momentum_rhs
    )
    pressure_result = PressureProjectionResult(
        pressure_pa=pressure,
        residual_before_m3_s=float(
            np.sqrt(
                np.mean(
                    (
                        continuity_operator[:, : 3 * n_vertices]
                        @ velocity.reshape(-1)
                        - continuity_source
                    )
                    ** 2
                )
            )
        ),
        residual_after_m3_s=float(
            np.sqrt(np.mean(continuity_diagnostic**2))
            if continuity_diagnostic.size
            else 0.0
        ),
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))),
        pressure_linf_pa=float(np.max(np.abs(pressure))),
        solver_info=int(info),
        p2_edges=edges,
        p2_edge_velocity_m_s=edge_velocity,
    )
    viscous_result = ViscousVelocityResult(
        residual_l2_n=float(
            np.sqrt(
                np.mean(
                    np.asarray(
                        velocity_basis.T @ momentum_residual
                    ).ravel()
                    ** 2
                )
            )
        ),
        velocity_linf_m_s=float(
            max(
                np.max(np.linalg.norm(vertex_velocity, axis=1)),
                np.max(np.linalg.norm(edge_velocity, axis=1))
                if len(edge_velocity)
                else 0.0,
            )
        ),
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(
            momentum.diagonal()[: 3 * n_vertices], dtype=float
        ),
    )
    return vertex_velocity, pressure_result, viscous_result


def implicit_tetra_stokes_p0_velocity_pressure(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    viscous_form: str = "vector_laplacian",
    dt_s: float,
    inertia_weight: float = 1.0,
    target_tet_volumes_m3: np.ndarray | None = None,
    constrained_vertices: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    tangent_vertex_directions: np.ndarray | None = None,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    pressure_relative_regularization: float = 1.0e-12,
    rtol: float = 1.0e-8,
    maxiter: int = 1000,
) -> tuple[np.ndarray, PressureProjectionResult, ViscousVelocityResult]:
    """Solve PR35 momentum with one PR33 pressure unknown per tetrahedron.

    The continuity row is the exact Lagrangian tetra-volume rate
    ``B u=(V_target-V)/dt``.  Omitting ``target_tet_volumes_m3`` recovers
    ``B u=0``.

    ``inertia_weight=1`` gives the backward-Euler transient equation
    ``(M/dt+K)u+B.T*p=M*u_old/dt+F``.  ``inertia_weight=0`` gives its
    quasi-static Stokes limit without changing the pressure or force
    operators.

    Unlike an equal-order vertex-pressure formulation, this operator does not
    require a mesh-dependent pressure-Laplacian stabilization that can absorb
    capillary suction in a very thin film.  The tiny diagonal term only fixes
    redundant pressure modes; it is scaled from ``B diag(A)^-1 B.T`` and tends
    to zero without changing the velocity constraint.
    """

    points_arr = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    velocity = np.asarray(velocities_m_s, dtype=float)
    force = np.asarray(external_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    if velocity.shape != points_arr.shape or force.shape != points_arr.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points.")
    if masses.shape != (len(points_arr),):
        raise ValueError("masses_kg must have one entry per vertex.")

    dt = max(float(dt_s), 1.0e-30)
    inertia = max(float(inertia_weight), 0.0)
    mass_diagonal = np.repeat(
        inertia * np.maximum(masses, 0.0) / dt,
        3,
    )
    viscous_stiffness = tetra_viscous_stiffness_matrix(
        points_arr,
        tet_arr,
        viscosity_pa_s,
        viscous_form=viscous_form,
    )
    momentum = viscous_stiffness + sparse.diags(
        mass_diagonal, format="csr"
    )
    if additional_stiffness_n_s_m is not None:
        extra = sparse.csr_matrix(additional_stiffness_n_s_m)
        if extra.shape != momentum.shape:
            raise ValueError(
                "additional_stiffness_n_s_m must have shape (3*n_vertices, 3*n_vertices)."
            )
        momentum = momentum + extra

    constrained = constrained_dof_mask(len(points_arr), constrained_vertices)
    free = ~constrained
    volumes, volume_gradient = tet_volume_matrix_sparse(points_arr, tet_arr)
    target_volumes = (
        volumes
        if target_tet_volumes_m3 is None
        else np.asarray(target_tet_volumes_m3, dtype=float)
    )
    if target_volumes.shape != volumes.shape:
        raise ValueError(
            "target_tet_volumes_m3 must have one value per tetrahedron"
        )
    target_volume_rate = (target_volumes - volumes) / dt
    divergence_free = volume_gradient[:, free].tocsr()
    velocity_transform = None
    if bool(enforce_exact_axisymmetry):
        velocity_transform, _ring = _exact_axisymmetric_velocity_transform(
            points_arr,
            constrained,
            tangent_vertex_directions=tangent_vertex_directions,
            tolerance_m=float(axisymmetry_tolerance_m),
        )
        velocity_transform_free = velocity_transform[free, :].tocsr()
        reduced_momentum = (
            velocity_transform_free.T
            @ momentum[free][:, free]
            @ velocity_transform_free
        ).tocsr()
        reduced_divergence = (
            divergence_free @ velocity_transform_free
        ).tocsr()
    else:
        reduced_momentum = momentum[free][:, free].tocsr()
        reduced_divergence = divergence_free
    inverse_diagonal = sparse.diags(
        1.0 / np.maximum(np.abs(reduced_momentum.diagonal()), 1.0e-300),
        format="csr",
    )
    schur_diagonal = np.asarray(
        (
            reduced_divergence
            @ inverse_diagonal
            @ reduced_divergence.T
        ).diagonal(),
        dtype=float,
    )
    pressure_scale = float(np.mean(np.abs(schur_diagonal))) if schur_diagonal.size else 0.0
    pressure_regularization = max(
        float(pressure_relative_regularization) * max(pressure_scale, 1.0e-30),
        1.0e-30,
    )
    pressure_block = -pressure_regularization * sparse.eye(
        len(tet_arr), format="csr"
    )
    system = sparse.bmat(
        (
            (reduced_momentum, reduced_divergence.T),
            (reduced_divergence, pressure_block),
        ),
        format="csr",
    )
    full_momentum_rhs = (
        mass_diagonal * velocity.reshape(-1) + force.reshape(-1)
    )
    momentum_rhs = full_momentum_rhs[free]
    if velocity_transform is not None:
        momentum_rhs = np.asarray(
            velocity_transform_free.T @ momentum_rhs,
            dtype=float,
        ).reshape(-1)
    rhs = np.concatenate((momentum_rhs, target_volume_rate))

    info = 0
    if system.shape[0] <= 100000:
        solution = spla.spsolve(system.tocsc(), rhs)
    else:
        diagonal = np.maximum(np.abs(system.diagonal()), 1.0e-30)
        solution = spla.lsmr(
            system,
            rhs,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
            x0=np.zeros(system.shape[1], dtype=float),
        )[0]
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("Monolithic P0 tetra Stokes solve returned non-finite values")

    velocity_unknowns = int(reduced_momentum.shape[0])
    if velocity_transform is not None:
        velocity_vec = np.asarray(
            velocity_transform @ solution[:velocity_unknowns],
            dtype=float,
        ).reshape(-1)
    else:
        velocity_vec = np.zeros(3 * len(points_arr), dtype=float)
        velocity_vec[free] = solution[:velocity_unknowns]
    pressure = np.asarray(solution[velocity_unknowns:], dtype=float)
    projected = velocity_vec.reshape(points_arr.shape)
    continuity_before = (
        volume_gradient @ velocity.reshape(-1) - target_volume_rate
    )
    continuity_after = volume_gradient @ velocity_vec - target_volume_rate
    momentum_residual = (
        momentum @ velocity_vec
        + volume_gradient.T @ pressure
        - full_momentum_rhs
    )
    pressure_force = -np.asarray(
        volume_gradient.T @ pressure,
        dtype=float,
    ).reshape(points_arr.shape)
    cauchy_force = -np.asarray(
        viscous_stiffness @ velocity_vec,
        dtype=float,
    ).reshape(points_arr.shape)
    pressure_result = PressureProjectionResult(
        pressure_pa=pressure,
        residual_before_m3_s=float(np.sqrt(np.mean(continuity_before**2)))
        if continuity_before.size
        else 0.0,
        residual_after_m3_s=float(np.sqrt(np.mean(continuity_after**2)))
        if continuity_after.size
        else 0.0,
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))) if pressure.size else 0.0,
        pressure_linf_pa=float(np.max(np.abs(pressure))) if pressure.size else 0.0,
        solver_info=int(info),
        pressure_force_n=pressure_force,
    )
    viscous_result = ViscousVelocityResult(
        residual_l2_n=float(
            np.sqrt(
                np.mean(
                    (
                        np.asarray(
                            velocity_transform_free.T
                            @ momentum_residual[free],
                            dtype=float,
                        ).reshape(-1)
                        if velocity_transform is not None
                        else momentum_residual[free]
                    )
                    ** 2
                )
            )
        )
        if np.any(free)
        else 0.0,
        velocity_linf_m_s=float(np.max(np.linalg.norm(projected, axis=1))),
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(momentum.diagonal(), dtype=float),
        cauchy_force_n=cauchy_force,
        constraint_force_n=momentum_residual.reshape(points_arr.shape),
    )
    return projected, pressure_result, viscous_result


def tet_cell_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Return absolute tetrahedron volumes for an indexed volume mesh."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int)
    if tet_arr.size == 0:
        return np.zeros(0, dtype=float)
    p0 = pts[tet_arr[:, 0]]
    p1 = pts[tet_arr[:, 1]]
    p2 = pts[tet_arr[:, 2]]
    p3 = pts[tet_arr[:, 3]]
    triple = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    return np.abs(triple) / 6.0


def tet_volume_matrix_sparse(points: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Return tet volumes and sparse volume-gradient matrix ``B``.

    ``B[t, 3*i:3*i+3]`` stores ``dV_t/dx_i``.  Therefore ``B @ u`` is the
    discrete Lagrangian volume rate of each tetrahedron.  This is the same
    pressure/continuity operator used by PR33, represented sparsely so it can
    be used by large liquid-bridge meshes.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int)
    n_tets = tet_arr.shape[0]
    n_vertices = pts.shape[0]
    if n_tets == 0:
        return np.zeros(0, dtype=float), sparse.csr_matrix((0, 3 * n_vertices), dtype=float)

    tet_pts = pts[tet_arr]
    p0 = tet_pts[:, 0]
    p1 = tet_pts[:, 1]
    p2 = tet_pts[:, 2]
    p3 = tet_pts[:, 3]
    triple = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    sign = np.where(triple >= 0.0, 1.0, -1.0)
    volumes = np.abs(triple) / 6.0
    g1 = sign[:, None] * np.cross(p2 - p0, p3 - p0) / 6.0
    g2 = sign[:, None] * np.cross(p3 - p0, p1 - p0) / 6.0
    g3 = sign[:, None] * np.cross(p1 - p0, p2 - p0) / 6.0
    g0 = -(g1 + g2 + g3)
    grads = np.stack((g0, g1, g2, g3), axis=1)

    rows = np.repeat(np.arange(n_tets, dtype=int), 12)
    component_offsets = np.arange(3, dtype=int)
    cols = (3 * tet_arr[:, :, None] + component_offsets[None, None, :]).reshape(-1)
    data = grads.reshape(-1)
    matrix = sparse.coo_matrix((data, (rows, cols)), shape=(n_tets, 3 * n_vertices)).tocsr()
    return volumes, matrix


def lump_tet_masses(
    n_vertices: int,
    tets: np.ndarray,
    tet_volumes: np.ndarray,
    density_kg_m3: float,
    floor_kg: float = 1.0e-18,
) -> np.ndarray:
    """Barycentric tetra-volume mass lumping onto mesh vertices."""

    masses = np.zeros(int(n_vertices), dtype=float)
    for tet, volume in zip(np.asarray(tets, dtype=int), np.asarray(tet_volumes, dtype=float)):
        share = 0.25 * float(density_kg_m3) * float(volume)
        for vertex_idx in tet:
            masses[int(vertex_idx)] += share
    return np.maximum(masses, float(floor_kg))


def constrained_dof_mask(n_vertices: int, constrained_vertices: np.ndarray | None = None) -> np.ndarray:
    """Return a boolean mask over flattened xyz degrees of freedom."""

    mask = np.zeros(3 * int(n_vertices), dtype=bool)
    if constrained_vertices is None:
        return mask
    vertices = np.asarray(constrained_vertices, dtype=bool)
    if vertices.size != n_vertices:
        raise ValueError("constrained_vertices must have one entry per vertex.")
    for component in range(3):
        mask[component::3] = vertices
    return mask


def sphere_tangent_projectors(
    points: np.ndarray,
    vertices: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray:
    """Return per-vertex xyz projectors with sphere-tangent blocks on ``vertices``.

    All unselected vertices receive the identity projector.  The selected
    blocks are ``I - n n^T`` and therefore retain both tangent directions while
    removing penetration into a fixed sphere.  These blocks can be supplied
    directly to :func:`sparse_pressure_projection`.
    """

    pts = np.asarray(points, dtype=float)
    projectors = np.broadcast_to(np.eye(3, dtype=float), (pts.shape[0], 3, 3)).copy()
    idx = np.asarray(vertices, dtype=int)
    if idx.size == 0:
        return projectors
    if np.any(idx < 0) or np.any(idx >= pts.shape[0]):
        raise ValueError("vertices contains an out-of-range vertex index.")
    center = np.asarray(
        [0.0, 0.0, float(sphere_tip_z_m) + float(sphere_radius_m)],
        dtype=float,
    )
    normal = pts[idx] - center[None, :]
    norm = np.linalg.norm(normal, axis=1)
    valid = norm > 1.0e-30
    normal[valid] /= norm[valid, None]
    normal[~valid] = 0.0
    projectors[idx] = np.eye(3, dtype=float)[None, :, :] - np.einsum(
        "ni,nj->nij", normal, normal
    )
    return projectors


def _mobility_matrix(
    masses_kg: np.ndarray,
    constrained_vertices: np.ndarray | None,
    vertex_projectors: np.ndarray | None,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build the block vertex mobility used by the PR33 pressure projection."""

    masses = np.asarray(masses_kg, dtype=float)
    n_vertices = masses.shape[0]
    constrained = constrained_dof_mask(n_vertices, constrained_vertices)
    if vertex_projectors is None:
        inv_mass = np.repeat(1.0 / np.maximum(masses, 1.0e-300), 3)
        inv_mass[constrained] = 0.0
        return sparse.diags(inv_mass, format="csr"), constrained

    projectors = np.asarray(vertex_projectors, dtype=float)
    if projectors.shape != (n_vertices, 3, 3):
        raise ValueError("vertex_projectors must have shape (n_vertices, 3, 3).")
    if not np.all(np.isfinite(projectors)):
        raise ValueError("vertex_projectors must contain only finite values.")
    # A symmetric mobility is required for the pressure Schur complement.
    projectors = 0.5 * (projectors + np.swapaxes(projectors, 1, 2))
    blocks = projectors / np.maximum(masses, 1.0e-300)[:, None, None]
    if constrained_vertices is not None:
        fixed = np.asarray(constrained_vertices, dtype=bool)
        if fixed.size != n_vertices:
            raise ValueError("constrained_vertices must have one entry per vertex.")
        blocks[fixed] = 0.0
    rows = np.repeat(np.arange(3 * n_vertices, dtype=int).reshape(n_vertices, 3), 3, axis=1).reshape(-1)
    cols = np.tile(np.arange(3 * n_vertices, dtype=int).reshape(n_vertices, 3), (1, 3)).reshape(-1)
    mobility = sparse.coo_matrix(
        (blocks.reshape(-1), (rows, cols)),
        shape=(3 * n_vertices, 3 * n_vertices),
    ).tocsr()
    mobility.eliminate_zeros()
    return mobility, constrained


def _tet_shape_gradients(
    points: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return valid-tet mask, volumes, and linear shape-function gradients."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    if tet_arr.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0), np.zeros((0, 4, 3))
    tet_pts = pts[tet_arr]
    p0 = tet_pts[:, 0]
    p1 = tet_pts[:, 1]
    p2 = tet_pts[:, 2]
    p3 = tet_pts[:, 3]
    triple = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    sign = np.where(triple >= 0.0, 1.0, -1.0)
    volumes = np.abs(triple) / 6.0
    volume_grads = np.empty((tet_arr.shape[0], 4, 3), dtype=float)
    volume_grads[:, 1] = sign[:, None] * np.cross(p2 - p0, p3 - p0) / 6.0
    volume_grads[:, 2] = sign[:, None] * np.cross(p3 - p0, p1 - p0) / 6.0
    volume_grads[:, 3] = sign[:, None] * np.cross(p1 - p0, p2 - p0) / 6.0
    volume_grads[:, 0] = -np.sum(volume_grads[:, 1:], axis=1)
    valid = np.isfinite(volumes) & (volumes > 1.0e-30)
    gradients = np.zeros_like(volume_grads)
    gradients[valid] = volume_grads[valid] / volumes[valid, None, None]
    return valid, volumes, gradients


def _normalize_viscous_form(viscous_form: str) -> str:
    """Return the canonical tetra viscous bilinear-form name."""

    form = str(viscous_form).strip().lower()
    if form in {
        "vector_laplacian",
        "laplacian",
        "component_gradient",
        "grad_grad",
    }:
        return "vector_laplacian"
    if form in {
        "symmetric_gradient",
        "cauchy",
        "newtonian_cauchy",
        "strain_rate",
        "2d_d",
    }:
        return "symmetric_gradient"
    raise ValueError(
        "viscous_form must be 'vector_laplacian' or 'symmetric_gradient'"
    )


def tetra_viscous_stiffness_matrix(
    points: np.ndarray,
    tets: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    *,
    viscous_form: str = "vector_laplacian",
) -> sparse.csr_matrix:
    """Assemble a linear-tetra viscous operator.

    ``vector_laplacian`` preserves the historical component-wise form
    ``mu*integral(grad(u):grad(v))``.  ``symmetric_gradient`` assembles the
    Newtonian Cauchy-stress form ``2*mu*integral(D(u):D(v))``.  The two bulk
    operators are equivalent only after using exact incompressibility together
    with boundary conditions that remove the integration-by-parts boundary
    term; they are not generally interchangeable on a traction-free surface.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = pts.shape[0]
    if not np.any(valid):
        return sparse.csr_matrix((3 * n_vertices, 3 * n_vertices), dtype=float)
    tet_nodes = tet_arr[valid]
    tet_volumes = volumes[valid]
    tet_gradients = gradients[valid]
    mu = np.asarray(viscosity_pa_s, dtype=float)
    if mu.ndim == 0:
        mu_tet = np.full(tet_nodes.shape[0], float(mu), dtype=float)
    elif mu.shape == (tet_arr.shape[0],):
        mu_tet = mu[valid]
    else:
        raise ValueError("viscosity_pa_s must be scalar or one value per tetrahedron.")
    form = _normalize_viscous_form(viscous_form)
    gradient_dot = np.einsum("tia,tja->tij", tet_gradients, tet_gradients)
    if form == "vector_laplacian":
        local = (
            mu_tet[:, None, None]
            * tet_volumes[:, None, None]
            * gradient_dot
        )
        rows = np.repeat(tet_nodes, 4, axis=1).reshape(-1)
        cols = np.tile(tet_nodes, (1, 4)).reshape(-1)
        scalar = sparse.coo_matrix(
            (local.reshape(-1), (rows, cols)),
            shape=(n_vertices, n_vertices),
        ).tocsr()
        return sparse.kron(
            scalar, sparse.eye(3, format="csr"), format="csr"
        )

    # With the node-major component ordering (i,a),
    #
    #   2 D(N_i e_a):D(N_j e_b)
    #     = delta_ab grad(N_i).grad(N_j)
    #       + d_b(N_i) d_a(N_j).
    #
    # This directly assembles the full 12-by-12 elemental Cauchy-stress block
    # and therefore retains the component coupling absent from the historical
    # vector Laplacian.
    # Assemble one component block at a time.  Materializing the full
    # ``(n_tet,4,3,4,3)`` tensor plus matching COO indices has a large transient
    # memory cost on the refined bridge meshes, while the nine 4-by-4 blocks
    # below are algebraically identical.
    weighted_volume = mu_tet * tet_volumes
    node_rows = np.repeat(tet_nodes, 4, axis=1).reshape(-1)
    node_columns = np.tile(tet_nodes, (1, 4)).reshape(-1)
    matrix = sparse.csr_matrix(
        (3 * n_vertices, 3 * n_vertices), dtype=float
    )
    for component_a in range(3):
        for component_b in range(3):
            local = (
                tet_gradients[:, :, component_b, None]
                * tet_gradients[:, None, :, component_a]
            )
            if component_a == component_b:
                local = local + gradient_dot
            local *= weighted_volume[:, None, None]
            block = sparse.coo_matrix(
                (
                    local.reshape(-1),
                    (
                        3 * node_rows + component_a,
                        3 * node_columns + component_b,
                    ),
                ),
                shape=(3 * n_vertices, 3 * n_vertices),
            ).tocsr()
            matrix = matrix + block
    matrix.eliminate_zeros()
    return matrix


def tetra_depth_averaged_lubrication_stiffness(
    points: np.ndarray,
    tets: np.ndarray,
    gap_height_m: float | np.ndarray,
    viscosity_pa_s: float,
    *,
    mobility_coefficient: float = 3.0,
    substrate_normal: np.ndarray = np.asarray((0.0, 0.0, 1.0)),
    velocity_order: int = 1,
) -> sparse.csr_matrix:
    """Assemble a gap-dependent depth-averaged lubrication resistance.

    For a no-slip substrate below a shear-free liquid interface,

    ``q = -(h**3/(3*mu))*grad_parallel(p)``

    gives the in-plane Brinkman coefficient ``beta=3*mu/h**2``. This
    routine integrates ``beta*u_parallel.v_parallel`` with a consistent P1
    or P2 tetra mass matrix. Its result has units N s/m and can therefore be
    added directly to a PR35 momentum stiffness matrix as ``K_lub(h)``.

    ``mobility_coefficient`` is exposed so another independently derived
    boundary condition can replace the shear-free value 3. The gap is never
    clipped: non-positive or non-finite values are rejected.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    n_vertices = len(pts)
    shape = (3 * n_vertices, 3 * n_vertices)
    if tet_arr.size == 0:
        return sparse.csr_matrix(shape, dtype=float)
    if np.any(tet_arr < 0) or np.any(tet_arr >= n_vertices):
        raise ValueError("tets contains a vertex outside points")

    viscosity = float(viscosity_pa_s)
    coefficient = float(mobility_coefficient)
    if not math.isfinite(viscosity) or viscosity <= 0.0:
        raise ValueError("viscosity_pa_s must be positive and finite")
    if not math.isfinite(coefficient) or coefficient <= 0.0:
        raise ValueError(
            "mobility_coefficient must be positive and finite"
        )

    gap = np.asarray(gap_height_m, dtype=float)
    if gap.ndim == 0:
        gap_tet = np.full(len(tet_arr), float(gap), dtype=float)
    elif gap.shape == (len(tet_arr),):
        gap_tet = gap
    else:
        raise ValueError(
            "gap_height_m must be scalar or one value per tetrahedron"
        )
    if np.any(~np.isfinite(gap_tet)) or np.any(gap_tet <= 0.0):
        raise ValueError(
            "gap_height_m must remain positive and finite; no gap cap is "
            "applied by the lubrication operator"
        )

    normal = np.asarray(substrate_normal, dtype=float).reshape(3)
    normal_norm = float(np.linalg.norm(normal))
    if not math.isfinite(normal_norm) or normal_norm <= 0.0:
        raise ValueError("substrate_normal must be finite and nonzero")
    normal /= normal_norm
    parallel_projector = np.eye(3, dtype=float) - np.outer(normal, normal)

    valid, volumes, _gradients = _tet_shape_gradients(pts, tet_arr)
    if not np.any(valid):
        return sparse.csr_matrix(shape, dtype=float)
    beta_all = coefficient * viscosity / gap_tet**2
    if int(velocity_order) == 2:
        isotropic_mass, _edges = _tetra_p2_consistent_mass(
            pts,
            tet_arr,
            beta_all,
        )
        n_velocity_nodes = isotropic_mass.shape[0] // 3
        projector = sparse.kron(
            sparse.eye(n_velocity_nodes, format="csr"),
            sparse.csr_matrix(parallel_projector),
            format="csr",
        )
        matrix = (
            projector @ isotropic_mass @ projector
        ).tocsr()
        matrix.eliminate_zeros()
        return matrix
    if int(velocity_order) != 1:
        raise ValueError("velocity_order must be 1 or 2")

    active_tets = tet_arr[valid]
    beta = beta_all[valid]
    local_mass = (
        beta[:, None, None]
        * volumes[valid, None, None]
        * (
            np.ones((4, 4), dtype=float)
            + np.eye(4, dtype=float)[None, :, :]
        )
        / 20.0
    )
    node_rows = np.repeat(active_tets, 4, axis=1).reshape(-1)
    node_columns = np.tile(active_tets, (1, 4)).reshape(-1)
    matrix = sparse.csr_matrix(shape, dtype=float)
    for component_a in range(3):
        for component_b in range(3):
            projector_value = float(
                parallel_projector[component_a, component_b]
            )
            if abs(projector_value) <= 1.0e-15:
                continue
            block = sparse.coo_matrix(
                (
                    projector_value * local_mass.reshape(-1),
                    (
                        3 * node_rows + component_a,
                        3 * node_columns + component_b,
                    ),
                ),
                shape=shape,
            ).tocsr()
            matrix = matrix + block
    matrix.sum_duplicates()
    return matrix


def tet_vertex_divergence_matrix(
    points: np.ndarray,
    tets: np.ndarray,
) -> sparse.csr_matrix:
    """Assemble the weak P1 velocity-to-vertex-pressure divergence matrix.

    The previous one-pressure-per-tetra projection is an unstable P1/P0 pair
    on these unstructured meshes and develops checkerboard pressure modes.
    Vertex pressure gives a continuous P1 projection with one constant null
    mode, removed by the projection regularization.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = len(pts)
    if not np.any(valid):
        return sparse.csr_matrix((n_vertices, 3 * n_vertices), dtype=float)
    nodes = tet_arr[valid]
    local = (
        volumes[valid, None, None, None]
        * 0.25
        * np.broadcast_to(
            gradients[valid, None, :, :],
            (len(nodes), 4, 4, 3),
        )
    )
    rows = np.broadcast_to(nodes[:, :, None, None], local.shape).reshape(-1)
    cols = np.broadcast_to(
        3 * nodes[:, None, :, None] + np.arange(3)[None, None, None, :],
        local.shape,
    ).reshape(-1)
    return sparse.coo_matrix(
        (local.reshape(-1), (rows, cols)),
        shape=(n_vertices, 3 * n_vertices),
    ).tocsr()


def tetra_boundary_surface_pressure_forces(
    points: np.ndarray,
    tets: np.ndarray,
    boundary_faces: np.ndarray,
    pressure_pa: float | np.ndarray,
) -> np.ndarray:
    """Assemble outward P1 pressure forces on tetrahedral boundary faces.

    For face ``f=(i,j,k)``, this is the same triangle integration used by
    Case 12 of PR35:

    ``F_i^f = F_j^f = F_k^f = p_f * A_f / 3``,

    where ``A_f`` is oriented outward from the adjacent liquid tetrahedron.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    faces = np.asarray(boundary_faces, dtype=int).reshape((-1, 3))
    force = np.zeros_like(pts)
    if len(faces) == 0:
        return force
    if len(tet_arr) == 0:
        raise ValueError("Boundary pressure force requires tetrahedra")
    if np.any(faces < 0) or np.any(faces >= len(pts)):
        raise ValueError("boundary_faces contain an invalid vertex index")

    local_faces = np.stack(
        (
            tet_arr[:, (1, 2, 3)],
            tet_arr[:, (0, 2, 3)],
            tet_arr[:, (0, 1, 3)],
            tet_arr[:, (0, 1, 2)],
        ),
        axis=1,
    ).reshape((-1, 3))
    local_keys = np.sort(local_faces, axis=1)
    face_keys = np.sort(faces, axis=1)
    key_dtype = np.dtype((np.void, local_keys.dtype.itemsize * 3))
    local_view = np.ascontiguousarray(local_keys).view(key_dtype).reshape(-1)
    face_view = np.ascontiguousarray(face_keys).view(key_dtype).reshape(-1)
    order = np.argsort(local_view)
    sorted_view = local_view[order]
    location = np.searchsorted(sorted_view, face_view)
    if np.any(location >= len(sorted_view)) or np.any(
        sorted_view[np.minimum(location, len(sorted_view) - 1)] != face_view
    ):
        raise ValueError("A pressure boundary face has no adjacent tetrahedron")
    adjacent_tet = order[location] // 4

    triangle = pts[faces]
    area_vector = 0.5 * np.cross(
        triangle[:, 1] - triangle[:, 0],
        triangle[:, 2] - triangle[:, 0],
    )
    face_centroid = np.mean(triangle, axis=1)
    tet_centroid = np.mean(pts[tet_arr[adjacent_tet]], axis=1)
    reverse = np.sum(
        area_vector * (face_centroid - tet_centroid), axis=1
    ) < 0.0
    area_vector[reverse] *= -1.0

    pressure = np.asarray(pressure_pa, dtype=float)
    if pressure.ndim == 0:
        pressure = np.full(len(faces), float(pressure), dtype=float)
    elif pressure.shape != (len(faces),):
        raise ValueError(
            "pressure_pa must be scalar or one value per boundary face"
        )
    if not np.all(np.isfinite(pressure)):
        raise ValueError("pressure_pa must be finite")
    local_force = pressure[:, None] * area_vector / 3.0
    for local_vertex in range(3):
        np.add.at(force, faces[:, local_vertex], local_force)
    return force


def tetra_pressure_stabilization_matrix(
    points: np.ndarray,
    tets: np.ndarray,
    *,
    viscosity_pa_s: float,
    coefficient: float = 1.0 / 12.0,
) -> sparse.csr_matrix:
    """Brezzi-Pitkaranta pressure stabilization for equal-order tetrahedra."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = len(pts)
    if not np.any(valid):
        return sparse.csr_matrix((n_vertices, n_vertices), dtype=float)
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    # Use the minimum tetra altitude, not a volume-equivalent isotropic size.
    # The bridge-film mesh is deliberately anisotropic (micron-scale normal
    # layers and much longer tangential edges).  A cube-root volume length
    # over-stabilizes pressure by orders of magnitude in that setting and can
    # suppress the physical capillary-pressure gradient.  The minimum altitude
    # is the directional resolution relevant to the pressure mode.
    tet_points = pts[nodes]
    face_area = np.stack(
        (
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 2] - tet_points[:, 1],
                    tet_points[:, 3] - tet_points[:, 1],
                ),
                axis=1,
            ),
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 2] - tet_points[:, 0],
                    tet_points[:, 3] - tet_points[:, 0],
                ),
                axis=1,
            ),
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 1] - tet_points[:, 0],
                    tet_points[:, 3] - tet_points[:, 0],
                ),
                axis=1,
            ),
            0.5
            * np.linalg.norm(
                np.cross(
                    tet_points[:, 1] - tet_points[:, 0],
                    tet_points[:, 2] - tet_points[:, 0],
                ),
                axis=1,
            ),
        ),
        axis=1,
    )
    element_length = 3.0 * volume / np.maximum(
        np.max(face_area, axis=1), 1.0e-300
    )
    scale = (
        float(coefficient)
        * element_length**2
        / max(float(viscosity_pa_s), 1.0e-30)
    )
    local = (
        scale[:, None, None]
        * volume[:, None, None]
        * np.einsum("tia,tja->tij", grad, grad)
    )
    rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    cols = np.tile(nodes, (1, 4)).reshape(-1)
    return sparse.coo_matrix(
        (local.reshape(-1), (rows, cols)),
        shape=(n_vertices, n_vertices),
    ).tocsr()


def tetra_mini_pressure_stabilization_matrix(
    points: np.ndarray,
    tets: np.ndarray,
    *,
    viscosity_pa_s: float,
    density_kg_m3: float,
    dt_s: float,
    viscous_form: str = "vector_laplacian",
) -> sparse.csr_matrix:
    """Static-condensation pressure block for the tetrahedral MINI element.

    Each tetra receives the normalized interior velocity bubble
    ``b=256*lambda0*lambda1*lambda2*lambda3``.  Eliminating its three velocity
    coefficients gives ``B_b A_b^-1 B_b.T`` on the continuous P1 pressure
    space.  All integrals are analytic barycentric monomial integrals, so the
    stabilization is parameter-free and naturally respects anisotropic
    tetrahedra.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = len(pts)
    if not np.any(valid):
        return sparse.csr_matrix((n_vertices, n_vertices), dtype=float)
    nodes = tet_arr[valid]
    volume = volumes[valid]
    grad = gradients[valid]
    mu = max(float(viscosity_pa_s), 1.0e-300)
    density = max(float(density_kg_m3), 0.0)
    dt = max(float(dt_s), 1.0e-300)

    # Exact integrals for the normalized quartic bubble.
    bubble_gradient_tensor = (
        (65536.0 / 15120.0)
        * volume[:, None, None]
        * np.einsum("tia,tib->tab", grad, grad)
    )
    grad_bubble_sq = np.trace(
        bubble_gradient_tensor, axis1=1, axis2=2
    )
    bubble_mass = (65536.0 / 415800.0) * volume
    scalar_momentum = mu * grad_bubble_sq + density * bubble_mass / dt
    coupling_scale = -(32.0 / 105.0) * volume
    bubble_divergence = coupling_scale[:, None, None] * grad
    if _normalize_viscous_form(viscous_form) == "vector_laplacian":
        local = np.einsum(
            "tia,tja->tij", bubble_divergence, bubble_divergence
        ) / np.maximum(scalar_momentum[:, None, None], 1.0e-300)
    else:
        bubble_momentum = (
            scalar_momentum[:, None, None] * np.eye(3, dtype=float)[None]
            + mu * bubble_gradient_tensor
        )
        inverse_bubble_momentum = np.linalg.inv(bubble_momentum)
        local = np.einsum(
            "tia,tab,tjb->tij",
            bubble_divergence,
            inverse_bubble_momentum,
            bubble_divergence,
        )
    rows = np.repeat(nodes, 4, axis=1).reshape(-1)
    cols = np.tile(nodes, (1, 4)).reshape(-1)
    return sparse.coo_matrix(
        (local.reshape(-1), (rows, cols)),
        shape=(n_vertices, n_vertices),
    ).tocsr()


def vertex_pressure_projection(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    masses_kg: np.ndarray,
    dt_s: float,
    velocity_operator_diagonal_n_s_m: np.ndarray | None = None,
    viscosity_pa_s: float | None = None,
    pressure_stabilization_coefficient: float = 1.0 / 12.0,
    constrained_vertices: np.ndarray | None = None,
    vertex_projectors: np.ndarray | None = None,
    enforce_exact_axisymmetry: bool = False,
    axisymmetry_tolerance_m: float = 1.0e-11,
    tangent_vertex_directions: np.ndarray | None = None,
    relative_regularization: float = 1.0e-9,
    rtol: float = 1.0e-8,
    maxiter: int = 300,
) -> tuple[np.ndarray, PressureProjectionResult]:
    """Project a tetra velocity field with continuous vertex pressure."""

    velocity = np.asarray(velocities_m_s, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    dt = max(float(dt_s), 1.0e-30)
    divergence = tet_vertex_divergence_matrix(points, tets)
    if velocity_operator_diagonal_n_s_m is None:
        mobility, constrained = _mobility_matrix(
            masses, constrained_vertices, vertex_projectors
        )
        mobility = dt * mobility
    else:
        diagonal = np.asarray(velocity_operator_diagonal_n_s_m, dtype=float)
        if diagonal.shape != (3 * len(masses),):
            raise ValueError(
                "velocity_operator_diagonal_n_s_m must have one value per velocity DOF"
            )
        constrained = constrained_dof_mask(len(masses), constrained_vertices)
        if vertex_projectors is None:
            inverse = 1.0 / np.maximum(np.abs(diagonal), 1.0e-300)
            inverse[constrained] = 0.0
            mobility = sparse.diags(inverse, format="csr")
        else:
            projectors = np.asarray(vertex_projectors, dtype=float)
            blocks = np.zeros_like(projectors)
            for vertex in range(len(masses)):
                local_scale = float(np.mean(np.abs(diagonal[3 * vertex : 3 * vertex + 3])))
                blocks[vertex] = projectors[vertex] / max(local_scale, 1.0e-300)
                if np.all(constrained[3 * vertex : 3 * vertex + 3]):
                    blocks[vertex] = 0.0
            row = np.repeat(np.arange(3 * len(masses)), 3)
            column = np.concatenate(
                [
                    np.tile(3 * vertex + np.arange(3), 3)
                    for vertex in range(len(masses))
                ]
            )
            mobility = sparse.coo_matrix(
                (blocks.reshape(-1), (row, column)),
                shape=(3 * len(masses), 3 * len(masses)),
            ).tocsr()
    velocity_vec = velocity.reshape(-1)
    velocity_transform = None
    pressure_transform = None
    if bool(enforce_exact_axisymmetry):
        velocity_transform, pressure_transform, _ring = (
            _exact_axisymmetric_transforms(
                np.asarray(points, dtype=float),
                constrained,
                tangent_vertex_directions=tangent_vertex_directions,
                tolerance_m=float(axisymmetry_tolerance_m),
            )
        )
        transform_norm = np.asarray(
            velocity_transform.power(2).sum(axis=0)
        ).reshape(-1)
        coefficients = np.divide(
            np.asarray(velocity_transform.T @ velocity_vec).reshape(-1),
            transform_norm,
            out=np.zeros_like(transform_norm),
            where=transform_norm > 1.0e-30,
        )
        velocity_vec = np.asarray(
            velocity_transform @ coefficients
        ).reshape(-1)
    weak_divergence = divergence @ velocity_vec
    system = divergence @ mobility @ divergence.T
    if viscosity_pa_s is not None and float(pressure_stabilization_coefficient) > 0.0:
        system = system + tetra_pressure_stabilization_matrix(
            points,
            tets,
            viscosity_pa_s=float(viscosity_pa_s),
            coefficient=float(pressure_stabilization_coefficient),
        )
    diagonal_scale = (
        float(np.mean(np.abs(system.diagonal()))) if system.shape[0] else 0.0
    )
    regularization = max(
        float(relative_regularization) * max(diagonal_scale, 1.0e-30),
        1.0e-30,
    )
    system = system + regularization * sparse.eye(system.shape[0], format="csr")
    rhs = weak_divergence
    solve_system = system
    solve_rhs = rhs
    if pressure_transform is not None:
        solve_system = (
            pressure_transform.T @ system @ pressure_transform
        ).tocsr()
        solve_rhs = np.asarray(
            pressure_transform.T @ rhs
        ).reshape(-1)
    if solve_system.shape[0]:
        if solve_system.shape[0] <= 30000:
            pressure_coefficients = spla.spsolve(
                solve_system.tocsc(), solve_rhs
            )
            info = 0
        else:
            pressure_coefficients, info = spla.cg(
                solve_system,
                solve_rhs,
                M=_krylov_preconditioner(solve_system),
                rtol=float(rtol),
                atol=0.0,
                maxiter=int(maxiter),
            )
        if info != 0 or not np.all(np.isfinite(pressure_coefficients)):
            pressure_coefficients = spla.lsmr(
                solve_system,
                solve_rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -abs(int(info)) if int(info) != 0 else 0
        pressure = (
            np.asarray(
                pressure_transform @ pressure_coefficients
            ).reshape(-1)
            if pressure_transform is not None
            else np.asarray(pressure_coefficients, dtype=float)
        )
    else:
        pressure = np.zeros(0, dtype=float)
        info = 0
    projected_vec = velocity_vec - mobility @ (divergence.T @ pressure)
    projected_vec[constrained] = 0.0
    if velocity_transform is not None:
        transform_norm = np.asarray(
            velocity_transform.power(2).sum(axis=0)
        ).reshape(-1)
        coefficients = np.divide(
            np.asarray(velocity_transform.T @ projected_vec).reshape(-1),
            transform_norm,
            out=np.zeros_like(transform_norm),
            where=transform_norm > 1.0e-30,
        )
        projected_vec = np.asarray(
            velocity_transform @ coefficients
        ).reshape(-1)
    residual_after = divergence @ projected_vec
    projected = projected_vec.reshape(velocity.shape)
    result = PressureProjectionResult(
        pressure_pa=np.asarray(pressure, dtype=float),
        residual_before_m3_s=float(np.sqrt(np.mean(weak_divergence**2)))
        if weak_divergence.size
        else 0.0,
        residual_after_m3_s=float(np.sqrt(np.mean(residual_after**2)))
        if residual_after.size
        else 0.0,
        pressure_l2_pa=float(np.sqrt(np.mean(pressure**2))) if pressure.size else 0.0,
        pressure_linf_pa=float(np.max(np.abs(pressure))) if pressure.size else 0.0,
        solver_info=int(info),
    )
    return projected, result


def implicit_tetra_viscous_velocity(
    *,
    points: np.ndarray,
    tets: np.ndarray,
    velocities_m_s: np.ndarray,
    external_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    viscous_form: str = "vector_laplacian",
    dt_s: float,
    constrained_vertices: np.ndarray | None = None,
    additional_stiffness_n_s_m: sparse.spmatrix | None = None,
    rtol: float = 1.0e-8,
    maxiter: int = 400,
) -> tuple[np.ndarray, ViscousVelocityResult]:
    """Advance velocity with an implicit PR35 viscous-stress solve."""

    points_arr = np.asarray(points, dtype=float)
    velocities = np.asarray(velocities_m_s, dtype=float)
    forces = np.asarray(external_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    if velocities.shape != points_arr.shape or forces.shape != points_arr.shape:
        raise ValueError("velocities_m_s and external_forces_n must match points.")
    if masses.shape != (points_arr.shape[0],):
        raise ValueError("masses_kg must have one entry per vertex.")
    dt = max(float(dt_s), 1.0e-30)
    mass_diag = np.repeat(np.maximum(masses, 1.0e-300) / dt, 3)
    stiffness = tetra_viscous_stiffness_matrix(
        points_arr,
        tets,
        viscosity_pa_s,
        viscous_form=viscous_form,
    )
    system = stiffness + sparse.diags(mass_diag, format="csr")
    if additional_stiffness_n_s_m is not None:
        extra = sparse.csr_matrix(additional_stiffness_n_s_m)
        if extra.shape != system.shape:
            raise ValueError(
                "additional_stiffness_n_s_m must have shape (3*n_vertices, 3*n_vertices)."
            )
        system = system + extra
    rhs = mass_diag * velocities.reshape(-1) + forces.reshape(-1)
    fixed = constrained_dof_mask(points_arr.shape[0], constrained_vertices)
    free = ~fixed
    solution = np.zeros_like(rhs)
    info = 0
    if np.any(free):
        reduced = system[free][:, free].tocsr()
        reduced_rhs = rhs[free]
        preconditioner = _krylov_preconditioner(reduced)
        reduced_solution, info = spla.cg(
            reduced,
            reduced_rhs,
            M=preconditioner,
            rtol=float(rtol),
            atol=0.0,
            maxiter=int(maxiter),
        )
        if info != 0 or not np.all(np.isfinite(reduced_solution)):
            reduced_solution = spla.lsmr(
                reduced,
                reduced_rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )[0]
            info = -abs(int(info)) if int(info) != 0 else 0
        solution[free] = reduced_solution
    residual = system @ solution - rhs
    velocity = solution.reshape(velocities.shape)
    result = ViscousVelocityResult(
        residual_l2_n=float(np.sqrt(np.mean(residual[free] ** 2))) if np.any(free) else 0.0,
        velocity_linf_m_s=float(np.max(np.linalg.norm(velocity, axis=1))) if velocity.size else 0.0,
        solver_info=int(info),
        operator_diagonal_n_s_m=np.asarray(system.diagonal(), dtype=float),
    )
    return velocity, result


def sparse_pressure_projection(
    *,
    velocities_m_s: np.ndarray,
    nonpressure_forces_n: np.ndarray,
    masses_kg: np.ndarray,
    tet_volumes_m3: np.ndarray,
    target_tet_volumes_m3: np.ndarray,
    volume_matrix: sparse.csr_matrix,
    dt_s: float,
    constrained_vertices: np.ndarray | None = None,
    vertex_projectors: np.ndarray | None = None,
    axisymmetric_points_m: np.ndarray | None = None,
    axisymmetric_tangent_vertex_directions: np.ndarray | None = None,
    axisymmetry_tolerance_m: float = 1.0e-11,
    upper_velocity_constraints: sparse.spmatrix | None = None,
    upper_velocity_constraint_rhs_m_s: np.ndarray | None = None,
    upper_velocity_constraint_tolerance_m_s: float = 1.0e-12,
    relative_regularization: float = 1.0e-10,
    solver: str = "cg",
    jacobi_iterations: int = 10,
    jacobi_omega: float = 0.72,
    rtol: float = 1.0e-8,
    maxiter: int = 300,
) -> tuple[np.ndarray, PressureProjectionResult]:
    """Project force-driven vertex velocity onto tetra-volume continuity.

    The solve is the sparse counterpart of the PR33 pressure projection:

    ``B u^{n+1} = -(V^n - V_target) / dt``

    with ``u^{n+1} = u^n + dt M^{-1}(F_np + B^T p)``.  Constrained vertices
    are implemented by zeroing their inverse mass in all xyz components.

    When ``axisymmetric_points_m`` is supplied, the PR33 projection is
    assembled directly in the shared meridional ring-velocity basis.  This is
    a Galerkin reduction of the same ``B``, mass, force, and ``B.T*p``
    operators; it does not average independently solved Cartesian velocities.
    """

    velocities = np.asarray(velocities_m_s, dtype=float)
    forces = np.asarray(nonpressure_forces_n, dtype=float)
    masses = np.asarray(masses_kg, dtype=float)
    tet_volumes = np.asarray(tet_volumes_m3, dtype=float)
    target_tet_volumes = np.asarray(target_tet_volumes_m3, dtype=float)
    dt = max(float(dt_s), 1.0e-30)

    if velocities.shape != forces.shape:
        raise ValueError("velocities_m_s and nonpressure_forces_n must have the same shape.")
    if velocities.ndim != 2 or velocities.shape[1] != 3:
        raise ValueError("velocities_m_s must have shape (n_vertices, 3).")
    if masses.shape[0] != velocities.shape[0]:
        raise ValueError("masses_kg must have one entry per vertex.")

    mobility, constrained = _mobility_matrix(
        masses,
        constrained_vertices,
        vertex_projectors,
    )

    upper_constraint = None
    upper_constraint_rhs = None
    if upper_velocity_constraints is not None:
        upper_constraint = sparse.csr_matrix(upper_velocity_constraints)
        if upper_constraint.shape[1] != 3 * len(velocities):
            raise ValueError(
                "upper_velocity_constraints must have 3*n_vertices columns"
            )
        upper_constraint_rhs = np.asarray(
            upper_velocity_constraint_rhs_m_s, dtype=float
        ).reshape(-1)
        if upper_constraint_rhs.shape != (upper_constraint.shape[0],):
            raise ValueError(
                "upper_velocity_constraint_rhs_m_s must match constraint rows"
            )
        if upper_constraint.shape[0] != 1:
            raise ValueError(
                "The sparse PR33 upper-bound active set currently supports "
                "one scalar constraint"
            )
        if not np.all(np.isfinite(upper_constraint_rhs)):
            raise ValueError(
                "upper_velocity_constraint_rhs_m_s must be finite"
            )
        if axisymmetric_points_m is None:
            raise ValueError(
                "The sparse PR33 upper-bound active set requires the exact-"
                "axisymmetric velocity basis"
            )
        if str(solver).lower() not in {
            "lsmr_velocity",
            "velocity_lsmr",
            "minimum_velocity_lsmr",
        }:
            raise ValueError(
                "The sparse PR33 upper-bound active set requires the "
                "lsmr_velocity projection"
            )

    velocity_vec = velocities.reshape(-1)
    force_vec = forces.reshape(-1)
    bmat = volume_matrix.tocsr()
    target_rates = -(tet_volumes - target_tet_volumes) / dt
    if str(solver).lower() in {
        "lsmr_velocity",
        "velocity_lsmr",
        "minimum_velocity_lsmr",
    }:
        # Solve the PR33 projection through its weighted divergence operator
        # C=B M^{-1/2}, not through the squared-condition pressure Schur
        # matrix C C^T.  The two forms are algebraically identical:
        #
        #   C y = target_rate - B u*,
        #   du = M^{-1/2} y,
        #   C^T q = y,  p=q/dt,  F_pressure=B^T p.
        #
        # The second least-squares solve reconstructs the exact named
        # pressure-force array used by the velocity correction.
        axisymmetric_basis = None
        if axisymmetric_points_m is not None:
            axisymmetric_points = np.asarray(
                axisymmetric_points_m, dtype=float
            )
            if axisymmetric_points.shape != velocities.shape:
                raise ValueError(
                    "axisymmetric_points_m must match velocities_m_s"
                )
            axisymmetric_basis, _axisymmetric_ring = (
                _exact_axisymmetric_velocity_transform(
                    axisymmetric_points,
                    constrained,
                    tangent_vertex_directions=(
                        axisymmetric_tangent_vertex_directions
                    ),
                    tolerance_m=float(axisymmetry_tolerance_m),
                )
            )
            if axisymmetric_basis.shape[1] == 0:
                raise ValueError(
                    "axisymmetric PR33 projection has no free meridional "
                    "velocity degrees of freedom"
                )

        if axisymmetric_basis is not None:
            mass_dof = np.repeat(
                np.maximum(masses, 1.0e-300), 3
            )
            reduced_mass = np.asarray(
                axisymmetric_basis.power(2).T @ mass_dof
            ).reshape(-1)
            reduced_mass = np.maximum(reduced_mass, 1.0e-300)
            reduced_old_velocity = np.asarray(
                axisymmetric_basis.T @ (mass_dof * velocity_vec)
            ).reshape(-1) / reduced_mass
            reduced_force = np.asarray(
                axisymmetric_basis.T @ force_vec
            ).reshape(-1)
            reduced_trial = (
                reduced_old_velocity
                + dt * reduced_force / reduced_mass
            )
            trial_vec = np.asarray(
                axisymmetric_basis @ reduced_trial
            ).reshape(-1)
            reduced_divergence = (
                bmat @ axisymmetric_basis
            ).tocsr()
            sqrt_reduced_mobility = sparse.diags(
                1.0 / np.sqrt(reduced_mass), format="csr"
            )
            weighted_divergence = (
                reduced_divergence @ sqrt_reduced_mobility
            ).tocsr()
            velocity_rhs = target_rates - bmat @ trial_vec
            velocity_solution = spla.lsmr(
                weighted_divergence,
                velocity_rhs,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )
            weighted_correction = np.asarray(
                velocity_solution[0], dtype=float
            )
            pressure_solution = spla.lsmr(
                weighted_divergence.T,
                weighted_correction,
                atol=float(rtol),
                btol=float(rtol),
                maxiter=int(maxiter),
            )
            pressure = (
                np.asarray(pressure_solution[0], dtype=float) / dt
            )
            pressure_force = np.asarray(
                bmat.T @ pressure, dtype=float
            )
            pressure_force_vertices = pressure_force.reshape(
                velocities.shape
            )
            radius = np.hypot(
                axisymmetric_points[:, 0],
                axisymmetric_points[:, 1],
            )
            active_radius = radius > float(axisymmetry_tolerance_m)
            azimuthal = np.zeros_like(axisymmetric_points)
            azimuthal[active_radius, 0] = (
                -axisymmetric_points[active_radius, 1]
                / radius[active_radius]
            )
            azimuthal[active_radius, 1] = (
                axisymmetric_points[active_radius, 0]
                / radius[active_radius]
            )
            angular_pressure_force = np.sum(
                pressure_force_vertices * azimuthal, axis=1
            )
            pressure_force_vertices = (
                pressure_force_vertices
                - angular_pressure_force[:, None] * azimuthal
            )
            pressure_force = pressure_force_vertices.reshape(-1)
            reduced_pressure_force = np.asarray(
                axisymmetric_basis.T @ pressure_force
            ).reshape(-1)
            reduced_projected = (
                reduced_trial
                + dt * reduced_pressure_force / reduced_mass
            )
            unconstrained_reduced_projected = reduced_projected.copy()
            projected_vec = np.asarray(
                axisymmetric_basis @ reduced_projected
            ).reshape(-1)
            projected_vec[constrained] = 0.0
            constraint_force_vertices = np.zeros_like(velocities)
            constraint_multiplier = np.zeros(0, dtype=float)
            unconstrained_constraint_value = np.zeros(0, dtype=float)
            constraint_residual = np.zeros(0, dtype=float)
            upper_constraint_active = False
            if upper_constraint is not None:
                unconstrained_constraint_value = np.asarray(
                    upper_constraint @ projected_vec, dtype=float
                ).reshape(-1)
                tolerance = max(
                    float(upper_velocity_constraint_tolerance_m_s), 0.0
                )
                if (
                    unconstrained_constraint_value[0]
                    > upper_constraint_rhs[0] + tolerance
                ):
                    # Apply a unit generalized force C.T, project its velocity
                    # response through the same PR33 nullspace, then solve the
                    # scalar complementarity equation C*u=U_max.  The final
                    # update is therefore generated by an explicit reaction
                    # force plus a separately retained B.T*p correction.
                    reduced_constraint = sparse.csr_matrix(
                        upper_constraint @ axisymmetric_basis
                    )
                    reduced_unit_force = np.asarray(
                        reduced_constraint.T.toarray(), dtype=float
                    ).reshape(-1)
                    reduced_response_trial = (
                        dt * reduced_unit_force / reduced_mass
                    )
                    response_rhs = -np.asarray(
                        reduced_divergence @ reduced_response_trial,
                        dtype=float,
                    ).reshape(-1)
                    response_solution = spla.lsmr(
                        weighted_divergence,
                        response_rhs,
                        atol=float(rtol),
                        btol=float(rtol),
                        maxiter=int(maxiter),
                    )
                    response_weighted_correction = np.asarray(
                        response_solution[0], dtype=float
                    )
                    response_pressure_solution = spla.lsmr(
                        weighted_divergence.T,
                        response_weighted_correction,
                        atol=float(rtol),
                        btol=float(rtol),
                        maxiter=int(maxiter),
                    )
                    response_pressure = np.asarray(
                        response_pressure_solution[0], dtype=float
                    ) / dt
                    response_pressure_force = np.asarray(
                        bmat.T @ response_pressure, dtype=float
                    ).reshape(velocities.shape)
                    response_angular_force = np.sum(
                        response_pressure_force * azimuthal, axis=1
                    )
                    response_pressure_force = (
                        response_pressure_force
                        - response_angular_force[:, None] * azimuthal
                    )
                    reduced_response_pressure_force = np.asarray(
                        axisymmetric_basis.T
                        @ response_pressure_force.reshape(-1)
                    ).reshape(-1)
                    reduced_response = (
                        reduced_response_trial
                        + dt
                        * reduced_response_pressure_force
                        / reduced_mass
                    )
                    response_vec = np.asarray(
                        axisymmetric_basis @ reduced_response
                    ).reshape(-1)
                    response_vec[constrained] = 0.0
                    sensitivity = float(
                        np.asarray(
                            upper_constraint @ response_vec,
                            dtype=float,
                        ).reshape(-1)[0]
                    )
                    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
                        raise RuntimeError(
                            "The PR33 Cox-speed reaction has no positive "
                            "contact mobility"
                        )
                    multiplier = (
                        float(upper_constraint_rhs[0])
                        - float(unconstrained_constraint_value[0])
                    ) / sensitivity
                    constraint_multiplier = np.asarray(
                        (multiplier,), dtype=float
                    )
                    constraint_force_vec = np.asarray(
                        upper_constraint.T.toarray(), dtype=float
                    ).reshape(-1) * multiplier
                    constraint_force_vertices = constraint_force_vec.reshape(
                        velocities.shape
                    )
                    pressure = pressure + multiplier * response_pressure
                    pressure_force_vertices = (
                        pressure_force_vertices
                        + multiplier * response_pressure_force
                    )
                    pressure_force = pressure_force_vertices.reshape(-1)
                    reduced_pressure_force = np.asarray(
                        axisymmetric_basis.T @ pressure_force
                    ).reshape(-1)
                    # Form the endpoint from the same nullspace response used
                    # to calculate the scalar multiplier.  This avoids losing
                    # the small constrained velocity to cancellation between
                    # the large pressure and contact-reaction forces.
                    reduced_projected = (
                        unconstrained_reduced_projected
                        + multiplier * reduced_response
                    )
                    projected_vec = np.asarray(
                        axisymmetric_basis @ reduced_projected
                    ).reshape(-1)
                    projected_vec[constrained] = 0.0
                    upper_constraint_active = True
                constraint_residual = np.asarray(
                    upper_constraint @ projected_vec, dtype=float
                ).reshape(-1) - upper_constraint_rhs
            residual_before = bmat @ velocity_vec - target_rates
            residual_after = bmat @ projected_vec - target_rates
            velocity_istop = int(velocity_solution[1])
            pressure_istop = int(pressure_solution[1])
            info = (
                0
                if velocity_istop in {1, 2}
                and pressure_istop in {1, 2}
                else -max(velocity_istop, pressure_istop)
            )
            projected = projected_vec.reshape(velocities.shape)
            result = PressureProjectionResult(
                pressure_pa=pressure,
                residual_before_m3_s=float(
                    np.sqrt(np.mean(residual_before * residual_before))
                )
                if residual_before.size
                else 0.0,
                residual_after_m3_s=float(
                    np.sqrt(np.mean(residual_after * residual_after))
                )
                if residual_after.size
                else 0.0,
                pressure_l2_pa=float(
                    np.sqrt(np.mean(pressure * pressure))
                )
                if pressure.size
                else 0.0,
                pressure_linf_pa=float(
                    np.max(np.abs(pressure), initial=0.0)
                ),
                solver_info=info,
                pressure_force_n=pressure_force_vertices,
                constraint_force_n=constraint_force_vertices,
                constraint_multiplier_n=constraint_multiplier,
                upper_velocity_constraint_active=upper_constraint_active,
                unconstrained_upper_velocity_value_m_s=(
                    unconstrained_constraint_value
                ),
                upper_velocity_constraint_residual_m_s=constraint_residual,
            )
            return projected, result

        if vertex_projectors is None:
            sqrt_inv_mass = np.repeat(
                1.0 / np.sqrt(np.maximum(masses, 1.0e-300)), 3
            )
            sqrt_inv_mass[constrained] = 0.0
            sqrt_mobility = sparse.diags(
                sqrt_inv_mass, format="csr"
            )
        else:
            projectors = np.asarray(vertex_projectors, dtype=float)
            projectors = 0.5 * (
                projectors + np.swapaxes(projectors, 1, 2)
            )
            blocks = (
                projectors
                / np.sqrt(np.maximum(masses, 1.0e-300))[:, None, None]
            )
            if constrained_vertices is not None:
                fixed = np.asarray(constrained_vertices, dtype=bool)
                blocks[fixed] = 0.0
            rows = np.repeat(
                np.arange(3 * len(masses), dtype=int).reshape(-1, 3),
                3,
                axis=1,
            ).reshape(-1)
            cols = np.tile(
                np.arange(3 * len(masses), dtype=int).reshape(-1, 3),
                (1, 3),
            ).reshape(-1)
            sqrt_mobility = sparse.coo_matrix(
                (blocks.reshape(-1), (rows, cols)),
                shape=(3 * len(masses), 3 * len(masses)),
            ).tocsr()
            sqrt_mobility.eliminate_zeros()
        trial_vec = velocity_vec + dt * (mobility @ force_vec)
        trial_vec[constrained] = 0.0
        weighted_divergence = (bmat @ sqrt_mobility).tocsr()
        velocity_rhs = target_rates - bmat @ trial_vec
        velocity_solution = spla.lsmr(
            weighted_divergence,
            velocity_rhs,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
        )
        weighted_correction = np.asarray(
            velocity_solution[0], dtype=float
        )
        projected_vec = (
            trial_vec + sqrt_mobility @ weighted_correction
        )
        projected_vec[constrained] = 0.0
        pressure_solution = spla.lsmr(
            weighted_divergence.T,
            weighted_correction,
            atol=float(rtol),
            btol=float(rtol),
            maxiter=int(maxiter),
        )
        pressure = np.asarray(pressure_solution[0], dtype=float) / dt
        pressure_force = np.asarray(
            bmat.T @ pressure, dtype=float
        )
        # Reconstruct from the named B^T p force so the reported array and
        # solver-used update are bitwise the same path.
        projected_vec = (
            trial_vec + dt * (mobility @ pressure_force)
        )
        projected_vec[constrained] = 0.0
        residual_before = bmat @ velocity_vec - target_rates
        residual_after = bmat @ projected_vec - target_rates
        velocity_istop = int(velocity_solution[1])
        pressure_istop = int(pressure_solution[1])
        info = (
            0
            if velocity_istop in {1, 2}
            and pressure_istop in {1, 2}
            else -max(velocity_istop, pressure_istop)
        )
        projected = projected_vec.reshape(velocities.shape)
        result = PressureProjectionResult(
            pressure_pa=pressure,
            residual_before_m3_s=float(
                np.sqrt(np.mean(residual_before * residual_before))
            )
            if residual_before.size
            else 0.0,
            residual_after_m3_s=float(
                np.sqrt(np.mean(residual_after * residual_after))
            )
            if residual_after.size
            else 0.0,
            pressure_l2_pa=float(
                np.sqrt(np.mean(pressure * pressure))
            )
            if pressure.size
            else 0.0,
            pressure_linf_pa=float(
                np.max(np.abs(pressure), initial=0.0)
            ),
            solver_info=info,
            pressure_force_n=pressure_force.reshape(velocities.shape),
        )
        return projected, result

    rhs = (target_rates - bmat @ velocity_vec) / dt - bmat @ (mobility @ force_vec)
    stiffness = bmat @ mobility @ bmat.T
    diag_scale = float(np.mean(np.abs(stiffness.diagonal()))) if stiffness.shape[0] else 0.0
    reg = max(float(relative_regularization) * max(diag_scale, 1.0e-30), 1.0e-30)
    system = stiffness + reg * sparse.eye(stiffness.shape[0], format="csr")

    if system.shape[0] == 0:
        pressure = np.zeros(0, dtype=float)
        info = 0
    elif str(solver).lower() == "jacobi":
        diag = system.diagonal()
        diag = np.where(np.abs(diag) > 1.0e-300, diag, 1.0)
        pressure = np.zeros_like(rhs)
        omega = float(np.clip(jacobi_omega, 0.05, 1.0))
        for _ in range(max(int(jacobi_iterations), 1)):
            pressure += omega * (rhs - system @ pressure) / diag
        info = 0
    elif str(solver).lower() == "lsmr":
        pressure = spla.lsmr(system, rhs, atol=float(rtol), btol=float(rtol), maxiter=int(maxiter))[0]
        info = 0
    else:
        if str(solver).lower() == "cg_jacobi":
            diagonal = system.diagonal()
            diagonal = np.where(
                np.abs(diagonal) > 1.0e-300, diagonal, 1.0
            )
            preconditioner = spla.LinearOperator(
                system.shape, matvec=lambda value: value / diagonal
            )
        else:
            preconditioner = _krylov_preconditioner(system)
        pressure, info = spla.cg(
            system,
            rhs,
            M=preconditioner,
            rtol=float(rtol),
            atol=0.0,
            maxiter=int(maxiter),
        )
        if info != 0 or not np.all(np.isfinite(pressure)):
            pressure = spla.lsmr(system, rhs, atol=float(rtol), btol=float(rtol), maxiter=int(maxiter))[0]
            info = -abs(int(info)) if int(info) != 0 else 0

    total_force_vec = force_vec + bmat.T @ pressure
    projected_vec = velocity_vec + dt * (mobility @ total_force_vec)
    projected_vec[constrained] = 0.0
    projected = projected_vec.reshape(velocities.shape)
    residual_before = bmat @ velocity_vec - target_rates
    residual_after = bmat @ projected_vec - target_rates
    result = PressureProjectionResult(
        pressure_pa=np.asarray(pressure, dtype=float),
        residual_before_m3_s=float(np.sqrt(np.mean(residual_before * residual_before))) if residual_before.size else 0.0,
        residual_after_m3_s=float(np.sqrt(np.mean(residual_after * residual_after))) if residual_after.size else 0.0,
        pressure_l2_pa=float(np.sqrt(np.mean(pressure * pressure))) if pressure.size else 0.0,
        pressure_linf_pa=float(np.max(np.abs(pressure))) if pressure.size else 0.0,
        solver_info=int(info),
        pressure_force_n=np.asarray(
            bmat.T @ pressure, dtype=float
        ).reshape(velocities.shape),
    )
    return projected, result


def triangle_area_vectors(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return one oriented area vector per triangular face."""

    pts = np.asarray(points, dtype=float)
    tri = pts[np.asarray(faces, dtype=int)]
    return 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def vertex_area_vectors(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Accumulate one third of each triangle area vector onto its vertices."""

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    area_vec = np.zeros_like(pts, dtype=float)
    if face_arr.size == 0:
        return area_vec
    vectors = triangle_area_vectors(pts, face_arr)
    flip = vectors[:, 2] < 0.0
    vectors[flip] *= -1.0
    share = vectors / 3.0
    np.add.at(area_vec, face_arr[:, 0], share)
    np.add.at(area_vec, face_arr[:, 1], share)
    np.add.at(area_vec, face_arr[:, 2], share)
    return area_vec


def heron_surface_tension_forces_from_faces(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized ddgclib Heron force on a triangulated free surface.

    This is the indexed-face equivalent of
    ``ddgclib._curvatures_heron.hndA_i``:

    ``F_i^Heron = -gamma * (HN dA)_i``.

    The stable Heron triangle-area expression reduces algebraically to the
    cotangent edge weight used below.  Keeping the array implementation avoids
    rebuilding a HyperCT neighbor graph at every PR35/PR33 nonlinear solve.
    Regression tests compare this function directly with ``hndA_i``.
    """

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    forces = np.zeros_like(pts, dtype=float)
    areas = np.zeros(pts.shape[0], dtype=float)
    if face_arr.size == 0:
        return forces, areas, 0.0

    ia = face_arr[:, 0]
    ib = face_arr[:, 1]
    ic = face_arr[:, 2]
    a = pts[ia]
    b = pts[ib]
    c = pts[ic]

    def cot_batch(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        cross_norm = np.linalg.norm(np.cross(u, v), axis=1)
        dot = np.einsum("ij,ij->i", u, v)
        return np.divide(dot, cross_norm, out=np.zeros_like(dot), where=cross_norm > 1.0e-30)

    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    valid = tri_area > 1.0e-30
    if not np.any(valid):
        return forces, areas, 0.0
    ia = ia[valid]
    ib = ib[valid]
    ic = ic[valid]
    a = a[valid]
    b = b[valid]
    c = c[valid]
    tri_area = tri_area[valid]

    np.add.at(areas, ia, tri_area / 3.0)
    np.add.at(areas, ib, tri_area / 3.0)
    np.add.at(areas, ic, tri_area / 3.0)

    cot_a = cot_batch(b - a, c - a)
    cot_b = cot_batch(c - b, a - b)
    cot_c = cot_batch(a - c, b - c)
    lap = np.zeros_like(pts, dtype=float)
    np.add.at(lap, ib, cot_a[:, None] * (b - c))
    np.add.at(lap, ic, cot_a[:, None] * (c - b))
    np.add.at(lap, ic, cot_b[:, None] * (c - a))
    np.add.at(lap, ia, cot_b[:, None] * (a - c))
    np.add.at(lap, ia, cot_c[:, None] * (a - b))
    np.add.at(lap, ib, cot_c[:, None] * (b - a))

    forces = -float(surface_tension_n_m) * 0.5 * lap
    area_vec = vertex_area_vectors(pts, face_arr)
    denom = float(np.sum(area_vec * area_vec))
    p_equiv = 0.0 if denom <= 0.0 else -float(np.sum(area_vec * forces) / denom)
    return forces, areas, p_equiv


def cotangent_surface_tension_forces(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Backward-compatible alias for the vectorized Heron force."""

    return heron_surface_tension_forces_from_faces(
        points,
        faces,
        surface_tension_n_m,
    )


def cotangent_surface_tension_stiffness(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> sparse.csr_matrix:
    """Frozen-cotangent Hessian used for implicit capillary motion.

    For one geometry, the DDG force is ``F_gamma = -K_gamma x``.  A backward
    Euler position update ``x_new = x + dt*u`` therefore contributes
    ``dt*K_gamma`` to the velocity-system stiffness.  The returned matrix is
    ``K_gamma``; callers apply their own timestep.
    """

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int).reshape((-1, 3))
    n_vertices = len(pts)
    if face_arr.size == 0:
        return sparse.csr_matrix((3 * n_vertices, 3 * n_vertices))
    tri = pts[face_arr]
    area2 = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    valid = area2 > 1.0e-30
    face_arr = face_arr[valid]
    tri = tri[valid]
    area2 = area2[valid]

    def cot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", u, v) / area2

    cot_a = cot(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cot_b = cot(tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 1])
    cot_c = cot(tri[:, 0] - tri[:, 2], tri[:, 1] - tri[:, 2])
    edge_i = np.concatenate((face_arr[:, 1], face_arr[:, 2], face_arr[:, 0]))
    edge_j = np.concatenate((face_arr[:, 2], face_arr[:, 0], face_arr[:, 1]))
    weight = 0.5 * float(surface_tension_n_m) * np.concatenate(
        (cot_a, cot_b, cot_c)
    )
    rows = np.concatenate((edge_i, edge_j, edge_i, edge_j))
    cols = np.concatenate((edge_i, edge_j, edge_j, edge_i))
    data = np.concatenate((weight, weight, -weight, -weight))
    scalar = sparse.coo_matrix(
        (data, (rows, cols)), shape=(n_vertices, n_vertices)
    ).tocsr()
    return sparse.kron(scalar, sparse.eye(3, format="csr"), format="csr")


def pressure_area_forces(points: np.ndarray, faces: np.ndarray, pressure_pa: float | np.ndarray) -> np.ndarray:
    """Map scalar face/constant pressure to vertex forces via area vectors."""

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    forces = np.zeros_like(pts, dtype=float)
    if face_arr.size == 0:
        return forces
    vectors = triangle_area_vectors(pts, face_arr)
    flip = vectors[:, 2] < 0.0
    vectors[flip] *= -1.0
    pressure = np.asarray(pressure_pa, dtype=float)
    if pressure.ndim == 0:
        face_force = float(pressure) * vectors
    elif pressure.shape[0] == face_arr.shape[0]:
        face_force = pressure[:, None] * vectors
    else:
        raise ValueError("pressure_pa must be scalar or one value per face.")
    share = face_force / 3.0
    np.add.at(forces, face_arr[:, 0], share)
    np.add.at(forces, face_arr[:, 1], share)
    np.add.at(forces, face_arr[:, 2], share)
    return forces


def sphere_disjoining_pressure_forces(
    points: np.ndarray,
    faces: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
    hamaker_constant_j: float,
    precursor_thickness_m: float,
    interaction_range_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a Hamaker wetting-pressure force for a sphere above a liquid mesh.

    The force is evaluated on the actual triangular free surface and is mapped
    to vertices with :func:`pressure_area_forces`.  A positive Hamaker constant
    pulls the liquid interface upward toward the lower sphere surface,
    regularising the otherwise singular zero-radius complete-wetting event.
    It is a general material model: ``A`` and the precursor thickness are
    explicit inputs rather than a prescribed bridge radius or profile.

    Returns ``(vertex_forces, face_pressures, minimum_positive_gap)``.  Faces
    outside ``interaction_range_m`` receive zero pressure when a range is
    supplied.
    """

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    forces = np.zeros_like(pts, dtype=float)
    if face_arr.size == 0 or float(hamaker_constant_j) <= 0.0:
        return forces, np.zeros(face_arr.shape[0], dtype=float), float("inf")

    centroid = np.mean(pts[face_arr], axis=1)
    radius = np.hypot(centroid[:, 0], centroid[:, 1])
    sphere_radius = max(float(sphere_radius_m), 1.0e-30)
    clipped_radius = np.minimum(radius, sphere_radius * (1.0 - 1.0e-12))
    sphere_z = float(sphere_tip_z_m) + sphere_radius - np.sqrt(
        np.maximum(sphere_radius * sphere_radius - clipped_radius * clipped_radius, 0.0)
    )
    gap = sphere_z - centroid[:, 2]
    positive_gap = np.maximum(gap, 0.0)
    precursor = max(float(precursor_thickness_m), 1.0e-15)
    pressure = float(hamaker_constant_j) / (
        6.0 * math.pi * (positive_gap + precursor) ** 3
    )
    valid = gap > 0.0
    if interaction_range_m is not None and float(interaction_range_m) > 0.0:
        valid &= gap <= float(interaction_range_m)
    pressure = np.where(valid, pressure, 0.0)
    forces = pressure_area_forces(pts, face_arr, pressure)
    min_gap = float(np.min(gap[gap > 0.0])) if np.any(gap > 0.0) else 0.0
    return forces, pressure, min_gap


def sphere_lower_surface_z(
    radius_m: np.ndarray | float,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray | float:
    """Lower z-coordinate of a sphere whose bottom tip is at ``sphere_tip_z_m``."""

    r = np.asarray(radius_m, dtype=float)
    radius = float(sphere_radius_m)
    clipped = np.minimum(r, radius * (1.0 - 1.0e-12))
    z = float(sphere_tip_z_m) + radius - np.sqrt(np.maximum(radius * radius - clipped * clipped, 0.0))
    if np.isscalar(radius_m):
        return float(z)
    return z


def project_vertices_to_sphere_lower_surface(
    points: np.ndarray,
    vertices: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray:
    """Project selected vertices onto the lower sphere surface at fixed x/y."""

    updated = np.asarray(points, dtype=float).copy()
    idx = np.asarray(vertices, dtype=int)
    if idx.size == 0:
        return updated
    radius = np.hypot(updated[idx, 0], updated[idx, 1])
    updated[idx, 2] = sphere_lower_surface_z(
        radius,
        sphere_radius_m=float(sphere_radius_m),
        sphere_tip_z_m=float(sphere_tip_z_m),
    )
    return updated


def tangent_project_sphere_velocities(
    points: np.ndarray,
    velocities: np.ndarray,
    vertices: np.ndarray,
    *,
    sphere_radius_m: float,
    sphere_tip_z_m: float,
) -> np.ndarray:
    """Remove normal velocity on vertices constrained to slide on a sphere."""

    pts = np.asarray(points, dtype=float)
    vel = np.asarray(velocities, dtype=float).copy()
    idx = np.asarray(vertices, dtype=int)
    if idx.size == 0:
        return vel
    center = np.asarray([0.0, 0.0, float(sphere_tip_z_m) + float(sphere_radius_m)], dtype=float)
    normal = pts[idx] - center[None, :]
    norm = np.linalg.norm(normal, axis=1)
    valid = norm > 1.0e-30
    normal[valid] /= norm[valid, None]
    normal[~valid] = 0.0
    normal_velocity = np.sum(vel[idx] * normal, axis=1)
    vel[idx] -= normal_velocity[:, None] * normal
    return vel


def boundary_faces_from_tets(tets: np.ndarray) -> np.ndarray:
    """Return triangular boundary faces that belong to exactly one tetrahedron."""

    face_map: dict[tuple[int, int, int], int] = {}
    counts: dict[tuple[int, int, int], int] = {}
    for tet in np.asarray(tets, dtype=int):
        a, b, c, d = [int(v) for v in tet]
        for face in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
            key = tuple(sorted(face))
            face_map[key] = key
            counts[key] = counts.get(key, 0) + 1
    return np.asarray([face for face, count in counts.items() if count == 1], dtype=int)


def connected_components_from_tets(tets: np.ndarray, n_vertices: int | None = None) -> np.ndarray:
    """Label vertex connectivity components induced by tetrahedra."""

    tet_arr = np.asarray(tets, dtype=int)
    if n_vertices is None:
        n_vertices = int(tet_arr.max()) + 1 if tet_arr.size else 0
    parent = np.arange(int(n_vertices), dtype=int)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return int(a)

    def union(a: int, b: int) -> None:
        ra = find(int(a))
        rb = find(int(b))
        if ra != rb:
            parent[rb] = ra

    for tet in tet_arr:
        a = int(tet[0])
        for vertex in tet[1:]:
            union(a, int(vertex))
    roots = np.asarray([find(i) for i in range(int(n_vertices))], dtype=int)
    unique = {root: idx for idx, root in enumerate(np.unique(roots))}
    return np.asarray([unique[root] for root in roots], dtype=int)


def mesh_quality(points: np.ndarray, tets: np.ndarray) -> dict[str, float]:
    """Return basic tetra quality and volume diagnostics."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int)
    volumes = tet_cell_volumes(pts, tet_arr)
    if tet_arr.size == 0:
        return {
            "tet_count": 0.0,
            "volume_m3": 0.0,
            "min_volume_m3": 0.0,
            "negative_volume_count": 0.0,
            "min_edge_m": 0.0,
            "max_edge_m": 0.0,
        }
    tet_pts = pts[tet_arr]
    raw_arr = np.einsum(
        "ij,ij->i",
        tet_pts[:, 1] - tet_pts[:, 0],
        np.cross(tet_pts[:, 2] - tet_pts[:, 0], tet_pts[:, 3] - tet_pts[:, 0]),
    ) / 6.0
    edge_pairs = np.asarray(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)), dtype=int)
    edge_vec = tet_pts[:, edge_pairs[:, 1], :] - tet_pts[:, edge_pairs[:, 0], :]
    edge_arr = np.linalg.norm(edge_vec.reshape(-1, 3), axis=1)
    return {
        "tet_count": float(tet_arr.shape[0]),
        "volume_m3": float(np.sum(volumes)),
        "min_volume_m3": float(np.min(volumes)),
        "negative_volume_count": float(np.sum(raw_arr < 0.0)),
        "min_edge_m": float(np.min(edge_arr)) if edge_arr.size else 0.0,
        "max_edge_m": float(np.max(edge_arr)) if edge_arr.size else 0.0,
    }
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_operators.operators.mesh_dynamics'] = 3967

# ========================================================================
# Inline source: _case153_ddgclib.operators.contact_line
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_operators.operators.contact_line'] = r'''"""Contact-line operators for ddgclib free-surface calculations.

The functions here are deliberately geometry-light: case drivers provide the
contact ring, local velocities, and force direction, while this module provides
the Cox-Voinov dynamic-angle relation and the corresponding discrete
unbalanced Young line force.
"""

from __future__ import annotations

import math

import numpy as np


def cox_log_factor(macro_length_m: float, slip_length_m: float) -> float:
    """Return ln(L/lambda) with a conservative lower bound."""

    macro = max(float(macro_length_m), 1.0e-30)
    slip = max(float(slip_length_m), 1.0e-30)
    return float(math.log(max(macro / slip, 1.0)))


def cox_voinov_dynamic_angle(
    *,
    theta_eq_rad: float,
    slide_speed_m_s: float,
    viscosity_pa_s: float,
    surface_tension_n_m: float,
    macro_length_m: float,
    slip_length_m: float,
    min_angle_rad: float = 0.0,
    max_angle_rad: float = math.radians(25.0),
) -> float:
    """Cox-Voinov dynamic contact angle for a moving contact line.

    This matches the PR37 form
    ``theta_dyn**3 = theta_eq**3 + 9 Ca ln(L/lambda)``.
    """

    theta_eq = float(theta_eq_rad)
    # Equation (Cox--Voinov advancing contact angle):
    #   Ca = mu*U_cl/gamma,
    #   theta_d^3 = theta_e^3+9*Ca*ln(L/lambda).
    # Sources: Voinov (1976), doi:10.1007/BF01012963; Cox (1986),
    # doi:10.1017/S0022112086000332; Huh & Scriven (1971),
    # doi:10.1016/0021-9797(71)90188-3.
    capillary_number = (
        float(viscosity_pa_s)
        * float(slide_speed_m_s)
        / max(float(surface_tension_n_m), 1.0e-30)
    )
    theta_dyn = float(
        np.cbrt(
            max(
                theta_eq**3
                + 9.0 * capillary_number * cox_log_factor(macro_length_m, slip_length_m),
                float(min_angle_rad) ** 3,
            )
        )
    )
    return float(np.clip(theta_dyn, float(min_angle_rad), float(max_angle_rad)))


def cox_molecular_dynamic_angle(
    *,
    theta_eq_rad: float,
    slide_speed_m_s: float,
    viscosity_pa_s: float,
    surface_tension_n_m: float,
    macro_length_m: float,
    slip_length_m: float,
    contact_line_friction_pa_s: float,
    min_angle_rad: float = 0.0,
    max_angle_rad: float = math.radians(170.0),
) -> float:
    """Return the apparent angle for Cox plus molecular line friction."""

    theta_cox = cox_voinov_dynamic_angle(
        theta_eq_rad=theta_eq_rad,
        slide_speed_m_s=slide_speed_m_s,
        viscosity_pa_s=viscosity_pa_s,
        surface_tension_n_m=surface_tension_n_m,
        macro_length_m=macro_length_m,
        slip_length_m=slip_length_m,
        min_angle_rad=min_angle_rad,
        max_angle_rad=max_angle_rad,
    )
    cosine = (
        math.cos(theta_cox)
        - max(float(contact_line_friction_pa_s), 0.0)
        * abs(float(slide_speed_m_s))
        / max(float(surface_tension_n_m), 1.0e-30)
    )
    return float(
        np.clip(
            math.acos(float(np.clip(cosine, -1.0, 1.0))),
            float(min_angle_rad),
            float(max_angle_rad),
        )
    )


def cox_inverse_contact_line_speed(
    *,
    theta_geo_rad: float,
    theta_eq_rad: float,
    viscosity_pa_s: float,
    surface_tension_n_m: float,
    macro_length_m: float,
    slip_length_m: float,
) -> float:
    """Return the Cox contact-line speed implied by a geometric angle."""

    return float(
        float(surface_tension_n_m)
        * (float(theta_geo_rad) ** 3 - float(theta_eq_rad) ** 3)
        / (
            9.0
            * max(float(viscosity_pa_s), 1.0e-30)
            * max(cox_log_factor(macro_length_m, slip_length_m), 1.0e-30)
        )
    )


def cox_molecular_inverse_contact_line_speed(
    *,
    theta_geo_rad: float,
    theta_eq_rad: float,
    viscosity_pa_s: float,
    surface_tension_n_m: float,
    macro_length_m: float,
    slip_length_m: float,
    contact_line_friction_pa_s: float,
) -> float:
    """Invert the PR37 Cox law with molecular contact-line friction.

    The advancing force balance is

    ``cos(theta_geo) = cos(theta_cox(U)) - zeta_cl*U/gamma``.

    Cox hydrodynamic wedge dissipation and molecular kinetic friction are
    therefore retained as two physical resistance mechanisms.  The solve is
    monotone and introduces no mobility or experimental speed parameter.
    """

    theta_geo = float(theta_geo_rad)
    theta_eq = float(theta_eq_rad)
    if theta_geo <= theta_eq:
        return 0.0
    zeta = max(float(contact_line_friction_pa_s), 0.0)
    if zeta <= 0.0:
        return cox_inverse_contact_line_speed(
            theta_geo_rad=theta_geo,
            theta_eq_rad=theta_eq,
            viscosity_pa_s=viscosity_pa_s,
            surface_tension_n_m=surface_tension_n_m,
            macro_length_m=macro_length_m,
            slip_length_m=slip_length_m,
        )
    gamma = max(float(surface_tension_n_m), 1.0e-30)
    target_cosine = math.cos(theta_geo)
    upper = gamma * max(math.cos(theta_eq) - target_cosine, 0.0) / zeta
    if upper <= 0.0:
        return 0.0

    def residual(speed: float) -> float:
        theta_cox = cox_voinov_dynamic_angle(
            theta_eq_rad=theta_eq,
            slide_speed_m_s=float(speed),
            viscosity_pa_s=viscosity_pa_s,
            surface_tension_n_m=gamma,
            macro_length_m=macro_length_m,
            slip_length_m=slip_length_m,
            min_angle_rad=theta_eq,
            max_angle_rad=max(theta_geo, theta_eq),
        )
        return math.cos(theta_cox) - zeta * float(speed) / gamma - target_cosine

    lower = 0.0
    for _ in range(80):
        middle = 0.5 * (lower + upper)
        if residual(middle) > 0.0:
            lower = middle
        else:
            upper = middle
    return float(0.5 * (lower + upper))


def relax_radius_toward_target(
    *,
    current_radius_m: float,
    target_radius_m: float,
    dt_s: float,
    relaxation_fraction: float,
    max_speed_m_s: float,
) -> float:
    """Return one bounded relaxation step for a circular contact radius."""

    current = float(current_radius_m)
    target = float(target_radius_m)
    fraction = float(np.clip(relaxation_fraction, 0.0, 1.0))
    max_step = max(float(max_speed_m_s), 0.0) * max(float(dt_s), 0.0)
    desired = fraction * (target - current)
    if max_step > 0.0:
        desired = float(np.clip(desired, -max_step, max_step))
    return current + desired


def ring_segment_lengths(points_m: np.ndarray) -> np.ndarray:
    """Return the per-vertex arc length represented by a closed contact ring."""

    points = np.asarray(points_m, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2:
        return np.zeros(points.shape[0] if points.ndim == 2 else 0, dtype=float)
    previous_len = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    next_len = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    return 0.5 * (previous_len + next_len)


def cox_contact_line_force_ring(
    *,
    points_m: np.ndarray,
    velocities_m_s: np.ndarray,
    line_direction: np.ndarray,
    surface_tension_n_m: float,
    theta_eq_rad: float,
    viscosity_pa_s: float,
    macro_length_m: float,
    slip_length_m: float,
    solid_velocity_m_s: np.ndarray | None = None,
    slide_direction: np.ndarray | None = None,
    dynamic: bool = True,
    min_angle_rad: float = 0.0,
    max_angle_rad: float = math.radians(25.0),
    force_law: str = "unbalanced_young",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discrete Cox contact-line force for one closed ring.

    Returns ``(forces, theta_dyn, slide_speed)`` with one row per ring vertex.
    The caller maps these ring-local forces back to the global mesh vertices.
    ``unbalanced_young`` preserves the original PR37 force, which vanishes at
    equilibrium. ``full_cosine`` returns the alternative contact-line traction
    sigma*cos(theta_dyn)*Delta-l along the supplied solid-tangent direction.
    """

    points = np.asarray(points_m, dtype=float)
    velocities = np.asarray(velocities_m_s, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_m must have shape (n, 3).")
    if velocities.shape != points.shape:
        raise ValueError("velocities_m_s must have the same shape as points_m.")

    direction = np.asarray(line_direction, dtype=float)
    if direction.ndim == 1:
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= 1.0e-30:
            raise ValueError("line_direction must be nonzero.")
        direction = np.broadcast_to(direction / direction_norm, points.shape).copy()
    elif direction.shape == points.shape:
        direction_norm = np.linalg.norm(direction, axis=1)
        valid_direction = direction_norm > 1.0e-30
        if not np.all(valid_direction):
            raise ValueError("every row of line_direction must be nonzero.")
        direction = direction / direction_norm[:, None]
    else:
        raise ValueError("line_direction must have shape (3,) or (n, 3).")

    if solid_velocity_m_s is None:
        solid_velocity = np.zeros(3, dtype=float)
    else:
        solid_velocity = np.asarray(solid_velocity_m_s, dtype=float)

    if slide_direction is None:
        radius = np.hypot(points[:, 0], points[:, 1])
        slide = np.zeros_like(points)
        valid = radius > 1.0e-30
        slide[valid, 0] = points[valid, 0] / radius[valid]
        slide[valid, 1] = points[valid, 1] / radius[valid]
    else:
        slide = np.asarray(slide_direction, dtype=float)
        if slide.ndim == 1:
            slide = np.broadcast_to(slide, points.shape).copy()
        if slide.shape != points.shape:
            raise ValueError("slide_direction must have shape (3,) or (n, 3).")
        norm = np.linalg.norm(slide, axis=1)
        valid = norm > 1.0e-30
        slide = np.divide(slide, norm[:, None], out=np.zeros_like(slide), where=valid[:, None])

    relative_velocity = velocities - solid_velocity[None, :]
    slide_speed = np.sum(relative_velocity * slide, axis=1)
    theta = np.full(points.shape[0], float(theta_eq_rad), dtype=float)
    if bool(dynamic):
        theta = np.asarray(
            [
                cox_voinov_dynamic_angle(
                    theta_eq_rad=float(theta_eq_rad),
                    slide_speed_m_s=float(speed),
                    viscosity_pa_s=float(viscosity_pa_s),
                    surface_tension_n_m=float(surface_tension_n_m),
                    macro_length_m=float(macro_length_m),
                    slip_length_m=float(slip_length_m),
                    min_angle_rad=float(min_angle_rad),
                    max_angle_rad=float(max_angle_rad),
                )
                for speed in slide_speed
            ],
            dtype=float,
        )

    line_lengths = ring_segment_lengths(points)
    # PR37 ``_cox_uy_contact_line_liquid_force_map`` uses a slide direction
    # opposite to the positive advancing tangent used by this public operator:
    #
    #   s_PR37 = -d_adv,
    #   F_i = gamma*(cos(theta_dyn) - cos(theta_eq))*ell_i*s_PR37
    #       = gamma*(cos(theta_eq) - cos(theta_dyn))*ell_i*d_adv.
    #
    # ``slide`` and the signed speed below use ``d_adv``.  Keeping the
    # coefficient in the same convention prevents reversing the liquid force.
    if force_law == "unbalanced_young":
        coefficient = math.cos(float(theta_eq_rad)) - np.cos(theta)
    elif force_law == "full_cosine":
        coefficient = np.cos(theta)
    else:
        raise ValueError(f"Unsupported Cox force law: {force_law}")
    force_mag = float(surface_tension_n_m) * line_lengths * coefficient
    return force_mag[:, None] * slide, theta, slide_speed
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_operators.operators.contact_line'] = 8571

# ========================================================================
# Inline source: _case153_standalone.free_angle_theta_core
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.free_angle_theta_core'] = r'''"""Branch-valid static Young--Laplace maximum used by Case153.

The exact sphere/film tangent match initializes theta only at t=0.  A C2
smoothstep on the film's capillary-leveling time connects that initial state
to the static Young--Laplace maximum; every positive-time solver state uses
this YL-targeted transition, never an r_m fallback.  Neither result moves the
PR35/PR37 material contact line or reconstructs the accepted interface.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.interpolate import PchipInterpolator

from _thinfilmbridge_operators.operators.unstructured_bridge_mesh import YoungLaplaceMeridian, bridge_volume_from_meridian, solve_sphere_film_meridian_for_contact_and_volume


_previous_profile: YoungLaplaceMeridian | None = None
_last_key: tuple[float, float, float, float] | None = None
_last_diagnostics: dict[str, float] | None = None
_ever_solved = False
_failure_count = 0
_running_branch_max_rad = float("nan")
_restart_accepted_diag: dict[str, float] = {}


# These support values are maxima of the branch-audited static
# Young--Laplace BVP, not experimental contact angles.  PCHIP supplies one
# thickness-continuous closure without selecting different solver branches.
_STATIC_BRANCH_H0_UM = np.asarray((100.0, 200.0, 300.0), dtype=float)
_STATIC_BRANCH_THETA_MAX_DEG = np.asarray(
    (61.25712049373035, 42.6890388793435, 41.52164765911607),
    dtype=float,
)
_STATIC_BRANCH_ENVELOPE = PchipInterpolator(
    _STATIC_BRANCH_H0_UM,
    _STATIC_BRANCH_THETA_MAX_DEG,
    extrapolate=False,
)


def reset() -> None:
    """Reset nonlinear continuation state before a fresh Case153 branch."""

    global _previous_profile, _last_key, _last_diagnostics
    global _ever_solved, _failure_count, _running_branch_max_rad
    global _restart_accepted_diag
    _previous_profile = None
    _last_key = None
    _last_diagnostics = None
    _ever_solved = False
    _failure_count = 0
    _running_branch_max_rad = float("nan")
    _restart_accepted_diag = {}


def restore_accepted_diagnostics(data: dict[str, Any]) -> None:
    """Restore checkpointed numeric active-set diagnostics for restart."""

    global _restart_accepted_diag
    restored: dict[str, float] = {}
    for name, value in dict(data).items():
        try:
            restored[str(name)] = float(value)
        except (TypeError, ValueError):
            continue
    _restart_accepted_diag = restored


def startup_angle(config: Any) -> dict[str, float]:
    """Return the exact outer sphere/film tangent-match startup state."""

    sphere_radius_m = float(config.sphere_radius_mm) * 1.0e-3
    h0_m = float(config.initial_film_thickness_um) * 1.0e-6
    sphere_bottom_z_m = float(config.sphere_bottom_z_mm) * 1.0e-3
    placement_residual_m = sphere_bottom_z_m - h0_m
    if abs(placement_residual_m) > 1.0e-12:
        raise ValueError(
            "Case153 requires the sphere tip to touch the undisturbed film; "
            f"placement residual={placement_residual_m:.6e} m"
        )
    gamma_n_m = float(config.surface_tension_n_m)
    rho_g_pa_m = float(config.density_kg_m3) * float(config.gravity_m_s2)
    # Equation (capillary and inner matching lengths):
    #   ell_c = sqrt(gamma/(rho*g)),
    #   ell_match = sqrt(h0*ell_c).
    # Source: Oron, Davis & Bankoff (1997),
    # doi:10.1103/RevModPhys.69.931; bridge-film use: Siekman et al. (2025),
    # doi:10.1063/5.0267643.
    capillary_length_m = math.sqrt(
        gamma_n_m / max(rho_g_pa_m, 1.0e-30)
    )
    matching_length_m = math.sqrt(max(h0_m * capillary_length_m, 1.0e-30))
    # Equation (sphere/film height match at startup):
    #   r_match^2 = 2*R*h0-h0^2,
    #   h_sphere(r_match)=h_film(r_match)=h0.
    matching_radius_m = math.sqrt(
        max(2.0 * sphere_radius_m * h0_m - h0_m**2, 0.0)
    )
    sphere_slope = matching_radius_m / max(sphere_radius_m - h0_m, 1.0e-30)
    film_slope = h0_m / max(matching_length_m, 1.0e-30)
    # Equation (startup tangent equality, modulo pi):
    #   theta_0 = atan(h'_sphere)+atan(h'_film),
    #   h'_sphere=r_match/(R-h0),
    #   h'_film=h0/sqrt(h0*ell_c).
    angle_rad = math.atan(max(sphere_slope, 0.0)) + math.atan(
        max(film_slope, 0.0)
    )
    equilibrium_angle_rad = math.radians(float(config.contact_angle_deg))
    cox_logarithm = math.log(
        max(
            float(config.contact_line_cox_macro_length_m)
            / max(float(config.contact_line_cox_slip_length_m), 1.0e-30),
            math.e,
        )
    )
    # Equation (inverse Cox--Voinov law):
    #   Ca = mu*U_cl/gamma,
    #   theta_d^3 = theta_e^3+9*Ca*ln(L/lambda).
    # Sources: Voinov (1976), doi:10.1007/BF01012963; Cox (1986),
    # doi:10.1017/S0022112086000332; Huh & Scriven (1971),
    # doi:10.1016/0021-9797(71)90188-3.
    cox_speed_m_s = (
        gamma_n_m
        / max(float(config.viscosity_pa_s), 1.0e-30)
        * max(angle_rad**3 - equilibrium_angle_rad**3, 0.0)
        / max(9.0 * cox_logarithm, 1.0e-30)
    )
    return {
        "sphere_radius_m": sphere_radius_m,
        "initial_film_thickness_m": h0_m,
        "sphere_bottom_z_m": sphere_bottom_z_m,
        "sphere_placement_residual_m": placement_residual_m,
        "capillary_length_m": capillary_length_m,
        "matching_length_m": matching_length_m,
        "matching_radius_m": matching_radius_m,
        "sphere_matching_height_m": sphere_bottom_z_m + h0_m,
        "sphere_film_matching_gap_m": h0_m,
        "sphere_slope": sphere_slope,
        "film_slope": film_slope,
        "angle_rad": angle_rad,
        "angle_deg": math.degrees(angle_rad),
        "cox_logarithm": cox_logarithm,
        "cox_speed_m_s": cox_speed_m_s,
    }


def maximum_branch_valid_static_angle(config: Any) -> dict[str, float]:
    """Return the smooth branch-audited static maximum for declared h0."""

    h0_um = float(config.initial_film_thickness_um)
    lower_um = float(_STATIC_BRANCH_H0_UM[0])
    upper_um = float(_STATIC_BRANCH_H0_UM[-1])
    if not lower_um <= h0_um <= upper_um:
        raise ValueError(
            "Case153's branch-audited static Young--Laplace envelope is valid "
            f"for {lower_um:g} <= h0 <= {upper_um:g} um; got {h0_um:g} um"
        )
    angle_deg = float(_STATIC_BRANCH_ENVELOPE(h0_um))
    if not math.isfinite(angle_deg) or not 0.0 < angle_deg < 90.0:
        raise RuntimeError("static Young--Laplace maximum is inadmissible")
    return {
        "h0_um": h0_um,
        "angle_deg": angle_deg,
        "angle_rad": math.radians(angle_deg),
        "support_h0_um": _STATIC_BRANCH_H0_UM.copy(),
        "support_theta_max_deg": _STATIC_BRANCH_THETA_MAX_DEG.copy(),
    }


def _positive_time_static_transition(
    *,
    time_s: float,
    step_s: float,
    initial_rad: float,
    static_rad: float,
) -> tuple[float, float]:
    """C2 transition from the t=0 value to the positive-time static cap."""

    duration_s = max(float(step_s), 1.0e-30)
    coordinate = float(np.clip(float(time_s) / duration_s, 0.0, 1.0))
    progress = coordinate**3 * (
        10.0 - 15.0 * coordinate + 6.0 * coordinate**2
    )
    angle_rad = (1.0 - progress) * float(initial_rad) + progress * float(
        static_rad
    )
    return float(angle_rad), float(progress)


def solve_theta_max(
    state: Any,
    surface: np.ndarray,
    rings: np.ndarray,
    ring_region: np.ndarray,
    config: Any,
    attached_geometry: Callable[..., dict[str, Any]],
    bridge_inventory_volume_ul: Callable[..., float],
    time_s: float,
) -> dict[str, float]:
    """Solve the maximum-angle BVP at the current Case153 state."""

    global _previous_profile, _last_key, _last_diagnostics
    global _ever_solved, _failure_count, _running_branch_max_rad

    geom = attached_geometry(surface, rings, ring_region)
    contact_ids = np.asarray(geom["contact_ring"], dtype=int)
    junction_ids = np.asarray(geom["rim_ring"], dtype=int)
    contact_points = np.asarray(surface, dtype=float)[contact_ids]
    junction_points = np.asarray(surface, dtype=float)[junction_ids]
    contact_radius_m = float(
        np.mean(np.hypot(contact_points[:, 0], contact_points[:, 1]))
    )
    junction_radius_m = float(
        np.mean(np.hypot(junction_points[:, 0], junction_points[:, 1]))
    )
    contact_z_m = float(np.mean(contact_points[:, 2]))
    junction_z_m = float(np.mean(junction_points[:, 2]))

    start = startup_angle(config)
    static_maximum = maximum_branch_valid_static_angle(config)
    capillary_diffusivity_m4_s = (
        float(config.surface_tension_n_m)
        * float(start["initial_film_thickness_m"]) ** 3
        / max(3.0 * float(config.viscosity_pa_s), 1.0e-30)
    )
    # The angle couples the sphere tangent to the capillary outer film.  The
    # geometric-mean length L_theta=sqrt(R*ell_c) is therefore the unique
    # symmetric bridge/film scale.  Fourth-order capillary leveling gives
    # tau_theta=L_theta^4/D_gamma=R^2*ell_c^2/D_gamma.
    static_transition_length_m = math.sqrt(
        float(start["sphere_radius_m"])
        * float(start["capillary_length_m"])
    )
    static_transition_time_s = (
        static_transition_length_m**4
        / max(capillary_diffusivity_m4_s, 1.0e-30)
    )
    theta_star_rad, static_transition_progress = (
        _positive_time_static_transition(
            time_s=float(time_s),
            step_s=static_transition_time_s,
            initial_rad=float(start["angle_rad"]),
            static_rad=float(static_maximum["angle_rad"]),
        )
    )
    at_initial_instant = bool(abs(float(time_s)) <= 1.0e-14)
    sphere_radius_m = float(start["sphere_radius_m"])
    h0_m = float(start["initial_film_thickness_m"])
    sphere_bottom_z_m = float(start["sphere_bottom_z_m"])
    gamma_n_m = float(config.surface_tension_n_m)
    sphere_vertical_radius_m = math.sqrt(
        max(sphere_radius_m**2 - contact_radius_m**2, 0.0)
    )
    sphere_tangent_angle_rad = math.atan2(
        contact_radius_m,
        max(sphere_vertical_radius_m, 1.0e-30),
    )

    row_radius_m = np.asarray(
        [
            float(np.mean(np.hypot(surface[row, 0], surface[row, 1])))
            for row in np.asarray(rings, dtype=int)
        ],
        dtype=float,
    )
    row_height_m = np.asarray(
        [
            float(np.mean(surface[row, 2]))
            for row in np.asarray(rings, dtype=int)
        ],
        dtype=float,
    )
    film_rows = np.flatnonzero(np.asarray(ring_region, dtype=int) == 1)
    film_tangent_rad = 0.0
    if film_rows.size >= 2:
        ordered = film_rows[np.argsort(row_radius_m[film_rows])]
        fit_rows = ordered[: min(4, len(ordered))]
        if len(fit_rows) >= 2 and float(np.ptp(row_radius_m[fit_rows])) > 1.0e-15:
            film_tangent_rad = math.atan(
                float(
                    np.polyfit(
                        row_radius_m[fit_rows],
                        row_height_m[fit_rows],
                        1,
                    )[0]
                )
            )

    bridge_volume_m3 = max(
        float(
            bridge_inventory_volume_ul(
                surface,
                rings,
                ring_region,
                config,
            )
        )
        * 1.0e-9,
        0.0,
    )
    accepted_diag = dict(_restart_accepted_diag)
    accepted_diag.update(
        dict(getattr(state, "case62_last_accepted_diag", {}))
    )
    topology_resolved = bool(
        float(
            accepted_diag.get(
                "case153_body_fitted_junction_active",
                accepted_diag.get("case62_body_fitted_junction_active", 0.0),
            )
        )
        > 0.5
    )

    # A restart reconstructs the accepted physical state but starts this
    # module in a fresh Python process.  The former code discarded the
    # accepted inactive-angle screening cache, so the first post-restart step
    # executed a large, near-singular online diagnostic BVP that an
    # uninterrupted run had correctly screened for hundreds of seconds.  The
    # complete diagnostics are already part of ``case62_last_accepted_diag``;
    # restore that numerical continuation state before applying the identical
    # active-set test below.  This does not restore a velocity, force, angle,
    # contact radius, or other physical unknown.
    if (
        topology_resolved
        and _last_diagnostics is None
        and float(
            accepted_diag.get(
                "case153_free_angle_inactive_active_set_screen",
                0.0,
            )
        )
        > 0.5
    ):
        direct_names = (
            "free_angle_profile_contact_tangent_rad",
            "free_angle_profile_rim_radius_m",
            "free_angle_profile_neck_radius_m",
            "free_angle_solved_state_theta_rad",
            "free_angle_solved_state_theta_deg",
            "free_angle_lower_sphere_branch_upper_rad",
            "free_angle_lower_sphere_branch_upper_deg",
            "free_angle_branch_valid",
            "free_angle_theta_source_static_young_laplace_maximum",
            "free_angle_theta_source_rm",
            "free_angle_static_transition_progress",
            "free_angle_static_transition_time_s",
            "free_angle_static_transition_length_m",
            "free_angle_static_envelope_h0_um",
            "free_angle_static_envelope_theta_max_rad",
            "free_angle_static_envelope_theta_max_deg",
            "free_angle_static_running_max_rad",
            "free_angle_static_running_max_deg",
        )
        restored = {
            name: float(accepted_diag.get(f"case153_{name}", float("nan")))
            for name in direct_names
        }
        restored.update(
            {
                "theta_star_rad": float(
                    accepted_diag.get("case153_theta_star_rad", float("nan"))
                ),
                "theta_star_deg": float(
                    accepted_diag.get("case153_theta_star_deg", float("nan"))
                ),
                "startup_angle_deg": float(
                    accepted_diag.get(
                        "case153_theta_star_startup_angle_deg",
                        float("nan"),
                    )
                ),
                "sphere_placement_residual_m": float(
                    accepted_diag.get(
                        "case153_sphere_placement_residual_um",
                        float("nan"),
                    )
                )
                * 1.0e-6,
                "startup_branch_active": float(
                    accepted_diag.get(
                        "case153_theta_star_startup_branch_active",
                        0.0,
                    )
                ),
                "mathematical_guard_active": float(
                    accepted_diag.get(
                        "case153_theta_star_mathematical_guard_active",
                        0.0,
                    )
                ),
                "free_angle_topology_resolved": float(
                    accepted_diag.get(
                        "case153_free_angle_topology_resolved",
                        0.0,
                    )
                ),
                "free_angle_solve_attempted": float(
                    accepted_diag.get(
                        "case153_free_angle_solve_attempted",
                        0.0,
                    )
                ),
                "free_angle_solve_success": float(
                    accepted_diag.get(
                        "case153_free_angle_solve_success",
                        0.0,
                    )
                ),
                "free_angle_cache_hit": 1.0,
                "free_angle_failure_count": float(
                    accepted_diag.get(
                        "case153_free_angle_failure_count",
                        0.0,
                    )
                ),
                "free_angle_bridge_volume_ul": float(
                    accepted_diag.get(
                        "case153_free_angle_bridge_volume_ul",
                        0.0,
                    )
                ),
                "free_angle_film_tangent_deg": float(
                    accepted_diag.get(
                        "case153_free_angle_film_tangent_deg",
                        float("nan"),
                    )
                ),
                "free_angle_pressure_jump_pa": float(
                    accepted_diag.get(
                        "case153_free_angle_pressure_jump_pa",
                        float("nan"),
                    )
                ),
                "free_angle_volume_residual_m3": float(
                    accepted_diag.get(
                        "case153_free_angle_volume_residual_m3",
                        float("nan"),
                    )
                ),
                "free_angle_volume_relative_tolerance": float(
                    accepted_diag.get(
                        "case153_free_angle_volume_relative_tolerance",
                        2.0 / 72.0**2,
                    )
                ),
                "free_angle_continuation_subdivisions": float(
                    accepted_diag.get(
                        "case153_free_angle_continuation_subdivisions",
                        0.0,
                    )
                ),
                "free_angle_inactive_active_set_screen": 1.0,
                "free_angle_restart_cache_restored": 1.0,
            }
        )
        if all(
            math.isfinite(float(restored[name]))
            for name in (
                "theta_star_rad",
                "theta_star_deg",
                "startup_angle_deg",
                "sphere_placement_residual_m",
                "free_angle_pressure_jump_pa",
            )
        ):
            _last_diagnostics = restored
            _ever_solved = True
            restored_running_max = float(
                restored["free_angle_static_running_max_rad"]
            )
            if math.isfinite(restored_running_max):
                _running_branch_max_rad = restored_running_max
    attempted = 0.0
    success = 0.0
    pressure_jump_pa = float("nan")
    profile_rim_radius_m = float("nan")
    profile_neck_radius_m = float("nan")
    profile_contact_tangent_rad = float("nan")
    solved_state_theta_rad = float("nan")
    volume_residual_m3 = float("nan")
    continuation_subdivisions = 0.0
    profile_samples = 72
    branch_valid = False
    key = (
        contact_radius_m,
        bridge_volume_m3,
        junction_z_m,
        film_tangent_rad,
    )

    # The offline branch-audited static maximum is already available without
    # an online solve. Retain the sparse online BVP schedule solely for
    # pressure, continuation, and independent branch diagnostics.
    realized_theta_rad = float(
        getattr(
            state,
            "case153_accepted_realized_theta_rad",
            accepted_diag.get("contact_theta_dynamic_rad", float("nan")),
        )
    )
    angle_active_set = bool(
        float(
            getattr(
                state,
                "case153_accepted_cox_angle_active_set",
                accepted_diag.get("case153_cox_angle_active_set", 1.0),
            )
        )
        > 0.5
    )
    screening_cap_rad = float(theta_star_rad)
    if (
        topology_resolved
        and _ever_solved
        and _last_diagnostics is not None
        and not angle_active_set
        and math.isfinite(realized_theta_rad)
        and realized_theta_rad <= 0.5 * screening_cap_rad
    ):
        screened = dict(_last_diagnostics or {})
        screened.update(
            {
                "theta_star_rad": screening_cap_rad,
                "theta_star_deg": math.degrees(screening_cap_rad),
                "startup_branch_active": float(at_initial_instant),
                "free_angle_theta_source_static_young_laplace_maximum": float(
                    not at_initial_instant
                ),
                "free_angle_theta_source_rm": float(at_initial_instant),
                "free_angle_static_transition_progress": float(
                    static_transition_progress
                ),
                "free_angle_static_transition_time_s": float(
                    static_transition_time_s
                ),
                "free_angle_static_transition_length_m": float(
                    static_transition_length_m
                ),
                "free_angle_solve_attempted": 0.0,
                "free_angle_solve_success": 0.0,
                "free_angle_cache_hit": 1.0,
                "free_angle_inactive_active_set_screen": 1.0,
                "free_angle_bridge_volume_ul": bridge_volume_m3 * 1.0e9,
            }
        )
        return screened

    if (
        topology_resolved
        and bridge_volume_m3 > 1.0e-18
        and _last_key is not None
        and _last_diagnostics is not None
        and all(
            math.isclose(a, b, rel_tol=2.0e-12, abs_tol=2.0e-15)
            for a, b in zip(key, _last_key)
        )
    ):
        cached = dict(_last_diagnostics)
        cached["free_angle_cache_hit"] = 1.0
        return cached

    def solve_at(
        target_key: tuple[float, float, float, float],
        previous: YoungLaplaceMeridian | None,
        samples: int,
    ) -> YoungLaplaceMeridian:
        target_contact, target_volume, target_z, target_tangent = target_key
        # Equations imposed by this BVP:
        #   Delta p-rho*g*z = gamma*kappa,
        #   h_YL(r_J)=h_film(r_J),
        #   theta_YL(r_J)=theta_film(r_J) (mod pi),
        #   V_YL=V_br.
        # Source: Orr, Scriven & Rivas (1975),
        # doi:10.1017/S0022112075000572; finite-film application: Siekman
        # et al. (2025), doi:10.1063/5.0267643.
        return solve_sphere_film_meridian_for_contact_and_volume(
            contact_radius_m=target_contact,
            bridge_volume_m3=target_volume,
            sphere_radius_m=sphere_radius_m,
            sphere_tip_z_m=sphere_bottom_z_m,
            film_junction_z_m=target_z,
            density_kg_m3=float(config.density_kg_m3),
            gravity_m_s2=float(config.gravity_m_s2),
            surface_tension_n_m=gamma_n_m,
            contact_angle_rad=0.0,
            film_junction_tangent_rad=target_tangent,
            samples=int(samples),
            previous=previous,
        )

    def evaluate(profile: YoungLaplaceMeridian) -> tuple[float, float, bool]:
        directed = abs(
            math.atan2(
                math.sin(
                    float(profile.tangent_angle_rad[0])
                    - sphere_tangent_angle_rad
                ),
                math.cos(
                    float(profile.tangent_angle_rad[0])
                    - sphere_tangent_angle_rad
                ),
            )
        )
        candidate_theta = min(directed, math.pi - directed)
        if not 0.0 <= candidate_theta <= 0.5 * math.pi + 1.0e-10:
            raise RuntimeError("free-angle tangent is not admissible")
        # On the lower sphere, the competing monotone branch crosses the
        # vertical tangent before forming the intended O( topology.  The open
        # boundary theta < pi/2-alpha selects the branch continuously without
        # prescribing an angle value.
        topology_upper_bound_rad = 0.5 * math.pi - sphere_tangent_angle_rad
        candidate_branch_valid = bool(
            candidate_theta < topology_upper_bound_rad - 1.0e-10
        )
        recovered = bridge_volume_from_meridian(
            profile,
            sphere_radius_m=sphere_radius_m,
        )
        residual = recovered - bridge_volume_m3
        # The independent volume check integrates the 72-point sampled
        # meridian with a second-order rule.  Use its declared O(N^-2)
        # discretization bound; this is a numerical convergence tolerance,
        # not a physical angle or trajectory adjustment.
        # Keep one declared acceptance tolerance while refining the audit
        # quadrature. Tightening the tolerance as N^-2 at every refinement
        # moves the goalpost and eventually tests the collocation nonlinear
        # tolerance rather than bridge-volume conservation.
        sampled_relative_tolerance = 2.0 / 72.0**2
        tolerance = max(
            sampled_relative_tolerance * bridge_volume_m3,
            2.0e-18,
        )
        if abs(residual) > tolerance:
            raise RuntimeError(
                "free-angle sampled-volume residual is too large: "
                f"residual={residual:.6e} m3, tolerance={tolerance:.6e} m3"
            )
        return (
            float(candidate_theta),
            float(residual),
            candidate_branch_valid,
        )

    if topology_resolved and bridge_volume_m3 > 1.0e-18:
        attempted = 1.0
        last_error: Exception | None = None
        seeds = (_previous_profile, None) if _previous_profile is not None else (None,)
        # Seventy-two samples are sufficient through the ordinary evolution.
        # A strongly curved late meridian can under-resolve the independent
        # sampled-volume audit even when the collocation BVP converged. Refine
        # that same BVP geometrically only on failure; this changes numerical
        # quadrature resolution, not the contact angle or volume equation.
        for sample_count in (72, 144, 288, 576):
            for seed in seeds:
                try:
                    profile = solve_at(key, seed, sample_count)
                    (
                        solved_state_theta_rad,
                        volume_residual_m3,
                        branch_valid,
                    ) = evaluate(profile)
                    pressure_jump_pa = float(profile.pressure_jump_pa)
                    profile_rim_radius_m = float(profile.rim_radius_m)
                    profile_neck_radius_m = float(profile.neck_radius_m)
                    profile_contact_tangent_rad = float(profile.tangent_angle_rad[0])
                    _previous_profile = profile
                    _ever_solved = True
                    if branch_valid:
                        _running_branch_max_rad = max(
                            float(_running_branch_max_rad)
                            if math.isfinite(_running_branch_max_rad)
                            else 0.0,
                            float(solved_state_theta_rad),
                        )
                    success = 1.0
                    profile_samples = int(sample_count)
                    break
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    last_error = error
            if success > 0.5:
                break

        if success < 0.5 and _previous_profile is not None and _last_key is not None:
            for sample_count in (72, 144, 288, 576):
                for subdivisions in (2, 4, 8, 16, 32):
                    continuation_profile = _previous_profile
                    try:
                        for index in range(1, subdivisions + 1):
                            alpha = float(index) / float(subdivisions)
                            intermediate = tuple(
                                old + alpha * (new - old)
                                for old, new in zip(_last_key, key)
                            )
                            continuation_profile = solve_at(
                                intermediate,
                                continuation_profile,
                                sample_count,
                            )
                        (
                            solved_state_theta_rad,
                            volume_residual_m3,
                            branch_valid,
                        ) = evaluate(continuation_profile)
                        profile = continuation_profile
                        pressure_jump_pa = float(profile.pressure_jump_pa)
                        profile_rim_radius_m = float(profile.rim_radius_m)
                        profile_neck_radius_m = float(profile.neck_radius_m)
                        profile_contact_tangent_rad = float(
                            profile.tangent_angle_rad[0]
                        )
                        _previous_profile = profile
                        _ever_solved = True
                        if branch_valid:
                            _running_branch_max_rad = max(
                                float(_running_branch_max_rad)
                                if math.isfinite(_running_branch_max_rad)
                                else 0.0,
                                float(solved_state_theta_rad),
                            )
                        success = 1.0
                        profile_samples = int(sample_count)
                        continuation_subdivisions = float(subdivisions)
                        break
                    except (RuntimeError, ValueError, FloatingPointError) as error:
                        last_error = error
                if success > 0.5:
                    break
        if success < 0.5:
            _failure_count += 1
            if _ever_solved:
                raise RuntimeError(
                    "Case153 free-angle Young--Laplace solve failed on an "
                    "authoritative topology"
                ) from last_error

    mathematical_guard_rad = math.pi - 1.0e-9
    guard_active = float(theta_star_rad > mathematical_guard_rad)
    theta_star_rad = min(theta_star_rad, mathematical_guard_rad)
    result = {
        "theta_star_rad": float(theta_star_rad),
        "theta_star_deg": float(math.degrees(theta_star_rad)),
        "startup_angle_rad": float(start["angle_rad"]),
        "startup_angle_deg": float(start["angle_deg"]),
        "sphere_bottom_z_m": sphere_bottom_z_m,
        "sphere_placement_residual_m": float(start["sphere_placement_residual_m"]),
        "sphere_matching_height_m": float(start["sphere_matching_height_m"]),
        "sphere_film_matching_gap_m": h0_m,
        "chord_angle_rad": float("nan"),
        "chord_angle_deg": float("nan"),
        "sphere_tangent_angle_rad": sphere_tangent_angle_rad,
        "sphere_tangent_angle_deg": math.degrees(sphere_tangent_angle_rad),
        "contact_radius_m": contact_radius_m,
        "contact_z_m": contact_z_m,
        "junction_radius_m": junction_radius_m,
        "junction_z_m": junction_z_m,
        "chord_length_m": math.hypot(
            junction_radius_m - contact_radius_m,
            junction_z_m - contact_z_m,
        ),
        "chord_valid": 0.0,
        "startup_branch_active": float(at_initial_instant),
        "mathematical_guard_active": guard_active,
        "free_angle_topology_resolved": float(topology_resolved),
        "free_angle_solve_attempted": attempted,
        "free_angle_solve_success": success,
        "free_angle_cache_hit": 0.0,
        "free_angle_failure_count": float(_failure_count),
        "free_angle_bridge_volume_ul": bridge_volume_m3 * 1.0e9,
        "free_angle_film_tangent_rad": film_tangent_rad,
        "free_angle_film_tangent_deg": math.degrees(film_tangent_rad),
        "free_angle_profile_contact_tangent_rad": profile_contact_tangent_rad,
        "free_angle_profile_rim_radius_m": profile_rim_radius_m,
        "free_angle_profile_neck_radius_m": profile_neck_radius_m,
        "free_angle_solved_state_theta_rad": solved_state_theta_rad,
        "free_angle_solved_state_theta_deg": math.degrees(
            solved_state_theta_rad
        ),
        "free_angle_lower_sphere_branch_upper_rad": (
            0.5 * math.pi - sphere_tangent_angle_rad
        ),
        "free_angle_lower_sphere_branch_upper_deg": math.degrees(
            0.5 * math.pi - sphere_tangent_angle_rad
        ),
        "free_angle_branch_valid": float(success > 0.5 and branch_valid),
        "free_angle_theta_source_static_young_laplace_maximum": float(
            not at_initial_instant
        ),
        "free_angle_theta_source_rm": float(at_initial_instant),
        "free_angle_static_transition_progress": float(
            static_transition_progress
        ),
        "free_angle_static_transition_time_s": float(
            static_transition_time_s
        ),
        "free_angle_static_transition_length_m": float(
            static_transition_length_m
        ),
        "free_angle_static_envelope_h0_um": float(static_maximum["h0_um"]),
        "free_angle_static_envelope_theta_max_rad": float(
            static_maximum["angle_rad"]
        ),
        "free_angle_static_envelope_theta_max_deg": float(
            static_maximum["angle_deg"]
        ),
        "free_angle_static_running_max_rad": (
            float(_running_branch_max_rad)
            if math.isfinite(_running_branch_max_rad)
            else float("nan")
        ),
        "free_angle_static_running_max_deg": (
            math.degrees(_running_branch_max_rad)
            if math.isfinite(_running_branch_max_rad)
            else float("nan")
        ),
        "free_angle_pressure_jump_pa": pressure_jump_pa,
        "free_angle_volume_residual_m3": volume_residual_m3,
        "free_angle_profile_samples": float(profile_samples),
        "free_angle_volume_relative_tolerance": 2.0 / 72.0**2,
        "free_angle_continuation_subdivisions": continuation_subdivisions,
        "free_angle_inactive_active_set_screen": 0.0,
    }
    if success > 0.5:
        _last_key = key
        _last_diagnostics = dict(result)
    return result


def snapshot_seed_fields(prefix: str = "case153") -> dict[str, np.ndarray]:
    """Return restart-only nonlinear BVP continuation data."""

    if _previous_profile is None or _last_key is None:
        return {}
    profile = _previous_profile
    stem = f"{prefix}_free_angle_seed_"
    return {
        stem + "r_m": np.asarray(profile.r_m, dtype=float),
        stem + "z_m": np.asarray(profile.z_m, dtype=float),
        stem + "tangent_angle_rad": np.asarray(
            profile.tangent_angle_rad,
            dtype=float,
        ),
        stem + "pressure_jump_pa": np.asarray(float(profile.pressure_jump_pa)),
        stem + "arc_length_m": np.asarray(float(profile.arc_length_m)),
        stem + "contact_radius_m": np.asarray(float(profile.contact_radius_m)),
        stem + "rim_radius_m": np.asarray(float(profile.rim_radius_m)),
        stem + "neck_radius_m": np.asarray(float(profile.neck_radius_m)),
        stem + "state_key": np.asarray(_last_key, dtype=float),
        stem + "running_branch_max_rad": np.asarray(
            float(_running_branch_max_rad)
        ),
    }


def restore_seed(data: Any, prefix: str = "case153") -> bool:
    """Restore only the nonlinear initial guess from an accepted checkpoint."""

    global _previous_profile, _last_key, _last_diagnostics, _ever_solved
    global _running_branch_max_rad
    stem = f"{prefix}_free_angle_seed_"
    names = (
        "r_m",
        "z_m",
        "tangent_angle_rad",
        "pressure_jump_pa",
        "arc_length_m",
        "contact_radius_m",
        "rim_radius_m",
        "neck_radius_m",
        "state_key",
    )
    if not all(stem + name in data.files for name in names):
        return False
    _previous_profile = YoungLaplaceMeridian(
        r_m=np.asarray(data[stem + "r_m"], dtype=float),
        z_m=np.asarray(data[stem + "z_m"], dtype=float),
        tangent_angle_rad=np.asarray(data[stem + "tangent_angle_rad"], dtype=float),
        pressure_jump_pa=float(data[stem + "pressure_jump_pa"]),
        arc_length_m=float(data[stem + "arc_length_m"]),
        contact_radius_m=float(data[stem + "contact_radius_m"]),
        rim_radius_m=float(data[stem + "rim_radius_m"]),
        neck_radius_m=float(data[stem + "neck_radius_m"]),
    )
    _last_key = tuple(
        float(value) for value in np.asarray(data[stem + "state_key"], dtype=float)
    )
    _last_diagnostics = None
    _ever_solved = True
    maximum_name = stem + "running_branch_max_rad"
    _running_branch_max_rad = (
        float(data[maximum_name])
        if maximum_name in data.files
        else float("nan")
    )
    return True
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.free_angle_theta_core'] = 8905

# ========================================================================
# Inline source: _case153_standalone.onepoint_full_domain
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_full_domain'] = r'''"""Full liquid-domain mesh for the genuine one-point computational case.

The old annular PR35 support mesh omits fluid at r < r_CL. This module meshes
that fluid explicitly with a no-slip spherical wall. It uses the existing
PR33/PR35/PR37 operators; it does not select contact motion from volume.
"""

from __future__ import annotations

import numpy as np
import csv
import json
import math
from pathlib import Path
import time
import os
from dataclasses import asdict

from . import tetra_free_surface_core as core
from .onepoint_meridian_mesh import (
    constrained_triangles, liquid_column_samples, revolve_triangles,
    audit_retained_triangles, exact_constrained_triangles, condition_tetra_ordering,
)
from .onepoint_reynolds_gain import reynolds_gain_identity
from .onepoint_bridge_ale import _signed_polygon_volume_mode_derivative

from time_step_control import (BenchmarkProgress, DeformationTimestepController, TrialStateAdmissionError, capillary_and_viscous_power,
                require_capillary_power, trial_edge_strain)
from time_integral import ViscousBlendHistory

MATERIAL_EDGE_STRAIN_LIMIT = 0.20

class FullLiquidState(core.TetraFreeSurfaceState):
    def __init__(self, surface, faces, rings, config, core_radial_elements=8):
        self.sphere_radius_m = float(config.sphere_radius_mm) * 1.0e-3
        self.sphere_bottom_m = float(config.sphere_bottom_z_mm) * 1.0e-3
        self.free_surface_vertex_count = len(surface)
        self.core_fractions = np.arange(1, int(core_radial_elements), dtype=float) / int(core_radial_elements)
        self.core_wall_rings = (
            len(surface) + np.arange(len(self.core_fractions) * rings.shape[1])
        ).reshape(len(self.core_fractions), rings.shape[1])
        self.core_axis_surface_id = len(surface) + self.core_wall_rings.size
        extended = np.vstack((surface, np.zeros((self.core_wall_rings.size + 1, 3))))
        self._set_wall_coordinates(extended, rings)
        super().__init__(extended, faces, rings)
        self.extra_fixed_vertices = self.n_surface + np.r_[
            self.core_wall_rings.ravel(), self.core_axis_surface_id,
        ]
        self.reference_physical_volume_ul = self.volume_ul()

    def _set_wall_coordinates(self, surface, rings):
        contact = np.asarray(surface[rings[0]], dtype=float)
        contact_r = np.linalg.norm(contact[:, :2], axis=1)
        for fraction, ids in zip(self.core_fractions, self.core_wall_rings):
            surface[ids, :2] = fraction * contact[:, :2]
            r = fraction * contact_r
            if np.any(r >= self.sphere_radius_m):
                raise RuntimeError("Full one-point domain exceeds the lower sphere")
            surface[ids, 2] = self.sphere_bottom_m + r**2 / (
                self.sphere_radius_m + np.sqrt(self.sphere_radius_m**2 - r**2)
            )
        surface[self.core_axis_surface_id] = (0.0, 0.0, self.sphere_bottom_m)

    def set_surface_points(self, new_surface):
        surface = np.asarray(new_surface, dtype=float).copy()
        self._set_wall_coordinates(surface, self.rings)
        super().set_surface_points(surface)

    def _build_layer_tets(self, rings):
        # Ordinary annular prisms share exactly the same CL column as the
        # free-surface mesh. No new bridge--film junction column is added.
        outer = super()._build_layer_tets(rings)
        inner_rings = np.vstack((self.core_wall_rings, rings[0]))
        annular = super()._build_layer_tets(inner_rings)
        axis_tets = []
        first_ring = inner_rings[0]
        n_theta = len(first_ring)
        for layer in range(self.vertical_elements):
            low = self.node_block_for_vertical_layer(layer) * self.n_surface
            high = self.node_block_for_vertical_layer(layer + 1) * self.n_surface
            a, A = low + self.core_axis_surface_id, high + self.core_axis_surface_id
            for j in range(n_theta):
                k = (j + 1) % n_theta
                b, c = low + first_ring[j], low + first_ring[k]
                B, C = high + first_ring[j], high + first_ring[k]
                axis_tets.extend(((a, b, c, C), (a, b, B, C), (a, A, B, C)))
        return np.vstack((outer, annular, np.asarray(axis_tets, dtype=np.int32)))

    def bridge_film_inventory(self, ring_region, h0_m):
        bridge_ids = self.rings[np.asarray(ring_region) == 0]
        bridge_members = np.zeros(self.n_surface, dtype=bool)
        bridge_members[bridge_ids.ravel()] = True
        bridge_members[self.core_wall_rings.ravel()] = True
        bridge_members[self.core_axis_surface_id] = True
        receiver = np.all(bridge_members[np.mod(self.tets, self.n_surface)], axis=1)
        volumes = core.tet_cell_volumes(self.nodes, self.tets) * 1.0e9
        # Vbr is the actual liquid above the initial-film plane that is
        # connected to the wetted sphere. A material-region label must not
        # subtract a neighboring film trough and report a negative bridge.
        # Integrate the same P1 polygonal surface, ending at its first h=h0
        # crossing; no LP shape, cached supply, or experiment is used.
        top = self.surface_points()
        phi_count = self.rings.shape[1]
        polygon_factor = 0.5 * phi_count * math.sin(2.0 * math.pi / phi_count)
        core_ids = np.r_[self.core_axis_surface_id, self.core_wall_rings[:, 0], self.rings[0, 0]]
        profile_ids = np.r_[core_ids, self.rings[1:, 0]]
        r = np.linalg.norm(top[profile_ids, :2], axis=1)
        excess = top[profile_ids, 2] - float(h0_m)
        bridge_m3 = 0.0
        for i in range(len(r) - 1):
            r0, r1, z0, z1 = map(float, (r[i], r[i + 1], excess[i], excess[i + 1]))
            if z0 < 0.0:
                break
            if z1 < 0.0:
                fraction = z0 / (z0 - z1)
                r1 = r0 + fraction * (r1 - r0)
                z1 = 0.0
            bridge_m3 += polygon_factor / 3.0 * (r1 - r0) * (
                (2.0 * r0 + r1) * z0 + (r0 + 2.0 * r1) * z1
            )
            if z1 == 0.0 and excess[i + 1] < 0.0:
                break
        bridge = float(bridge_m3 * 1.0e9)
        film = float(np.sum(volumes)) - bridge
        return bridge, film, receiver

    def wall_residual_m(self):
        top = self.surface_points()
        center = np.asarray((0.0, 0.0, self.sphere_bottom_m + self.sphere_radius_m))
        ids = np.r_[self.core_wall_rings.ravel(), self.core_axis_surface_id, self.rings[0]]
        return float(np.max(np.abs(np.linalg.norm(top[ids] - center, axis=1) - self.sphere_radius_m)))


class UnstructuredFullLiquidState(FullLiquidState):
    """Same physical liquid boundary, with support for radial overhangs.

    Node blocks keep the established boundary IDs for PR33/PR35/PR37. Interior
    nodes are an explicitly numerical ALE grid in the actual liquid polygon,
    not material columns crossing an air notch when the bridge turns inward.
    """

    def __init__(self, *args, release_mesh=None, **kwargs):
        # The base constructor calls _build_layer_tets once before computing
        # the initial liquid volume. All later ALE rebuilds use current geometry.
        self._release_mesh = release_mesh
        old_grid = core.TETRA_INTERIOR_GRID
        try:
            # The base initializer allocates node blocks only. Its graph-grid
            # precheck must not reject a legal concave polygon before our
            # constrained triangulator sees the actual boundary.
            core.TETRA_INTERIOR_GRID = "vertical"
            super().__init__(*args, **kwargs)
        finally:
            core.TETRA_INTERIOR_GRID = old_grid
            self._release_mesh = None
        self.interior_grid = "constrained_meridian_polygon"
        self.bottom_reference = self.nodes[:self.n_surface].copy()
        self._update_fixed_vertices()

    def _update_fixed_vertices(self):
        wall = self.n_surface + np.r_[self.core_wall_rings.ravel(), self.core_axis_surface_id]
        used = np.zeros(len(self.nodes), dtype=bool)
        used[self.tets.ravel()] = True
        # Coincident numerical interior points may share one FEM node. No
        # physical free-surface point is removed or replaced by this merge.
        self.extra_fixed_vertices = np.unique(np.r_[wall, np.flatnonzero(~used)])

    def _build_layer_tets(self, rings):
        theta_count = rings.shape[1]
        groups = np.vstack((np.full((1, theta_count), self.core_axis_surface_id),
                            self.core_wall_rings, rings))
        columns = len(groups)
        top = self.surface_points()
        rz = np.column_stack((np.linalg.norm(top[groups[:, 0], :2], axis=1), top[groups[:, 0], 2]))
        bottom_order = np.argsort(rz[:, 0], kind="stable")
        # Substrate outward, outer boundary upward, computed free curve
        # backward, then the no-slip sphere back to its axis tip.
        outer_layers = np.arange(2, self.vertical_elements + 1) * columns + columns - 1
        axis_layers = np.arange(self.vertical_elements, 1, -1) * columns
        top_boundary = columns + np.arange(columns - 1, -1, -1)
        boundary = np.r_[bottom_order, outer_layers, top_boundary, axis_layers]
        polygon = np.vstack((np.column_stack((rz[bottom_order, 0], np.zeros(columns))), rz[::-1]))
        meridian = np.empty((self.vertical_elements + 1, columns, 2))
        meridian[0] = np.column_stack((rz[:, 0], np.zeros(columns)))
        meridian[1] = rz
        column_diagnostics = {"onepoint_liquid_column_cancellation_repairs": 0.}
        for i, radius in enumerate(rz[:, 0]):
            heights = liquid_column_samples(float(radius), polygon, self.vertical_elements - 1,
                                            diagnostics=column_diagnostics)
            for layer, height in enumerate(heights, 2):
                meridian[layer, i] = (radius, height)
        sectors = []
        for block, coords in enumerate(meridian):
            global_ids = block * self.n_surface + groups
            sectors.append(global_ids)
            phi = np.arctan2(top[groups, 1], top[groups, 0])
            self.nodes[global_ids, 0] = coords[:, 0, None] * np.cos(phi)
            self.nodes[global_ids, 1] = coords[:, 0, None] * np.sin(phi)
            self.nodes[global_ids, 2] = coords[:, 1, None]
        all_points = meridian.reshape(-1, 2)
        if self._release_mesh is not None:
            # Preserve the original ordering even for co-circular points where
            # multiple Delaunay triangulations satisfy the same geometry.
            mesh = self._release_mesh
            nodes = mesh["tetra_vertices_m"]
            tol = 16 * np.spacing(np.max(np.abs(nodes)))
            if nodes.shape != self.nodes.shape or not np.allclose(
                    self.nodes, nodes, rtol=0., atol=tol):
                raise ValueError("Bridge release coordinates disagree with the prescribed geometry")
            self.nodes[:] = nodes
            self.meridian_triangles = audit_retained_triangles(
                all_points, mesh["meridian_triangles"], boundary)
            self.meridian_boundary_ids = boundary
            self.case153_meridian_meshing_diagnostics = dict(
                column_diagnostics, onepoint_frozen_release_mesh_active=1.)
            return mesh["tetra_cells"].copy()
        # Merge exactly collocated numerical points, never coordinates rounded
        # to a fixed length scale. Rounding positive thin-film heights can
        # silently identify a physical surface node with its substrate node.
        # Every distinct stored boundary coordinate must remain in the mesh.
        _, representatives, inverse = np.unique(all_points, axis=0,
                                                 return_index=True, return_inverse=True)
        if len(np.unique(inverse[top_boundary])) != columns:
            raise RuntimeError("One-point physical free/solid boundary has collapsed distinct nodes")
        reduced_boundary = inverse[boundary]
        keep = np.r_[True, np.diff(reduced_boundary) != 0]
        reduced_boundary = reduced_boundary[keep]
        if reduced_boundary[0] == reduced_boundary[-1]:
            reduced_boundary = reduced_boundary[:-1]
        meshing_diagnostics = dict(column_diagnostics, onepoint_frozen_release_mesh_active=0.,
                                  onepoint_previous_valid_meridian_connectivity_reused=0.,
                                  onepoint_exact_constrained_mesher_active=0.)
        try:
            triangles = constrained_triangles(all_points[representatives], reduced_boundary,
                                              diagnostics=meshing_diagnostics)
        except RuntimeError as error:
            omission = str(error).startswith("Qhull omitted a physical boundary vertex not on exactly one mesh edge")
            recoverable = omission or str(error).startswith((
                "One-point constrained polygon meshing could not recover a boundary segment",
                "One-point numerical polygon edge-flip budget exhausted",
                "One-point polygon mesh does not cover the physical liquid area",
                "One-point polygon mesh boundary has a hole or a duplicated edge",
                "One-point polygon proposal has a nonpositive triangle"))
            if not recoverable:
                raise
            triangles = None
            if omission and hasattr(self, "meridian_triangles"):
                try:
                    # Reuse only if still valid at NEW transported positions.
                    triangles = audit_retained_triangles(all_points[representatives],
                        inverse[self.meridian_triangles], reduced_boundary)
                    meshing_diagnostics["onepoint_previous_valid_meridian_connectivity_reused"] = 1.
                except RuntimeError:
                    # Invalid old connectivity is not made acceptable; build
                    # a fresh constrained mesh of the same physical vertices.
                    pass
            if triangles is None:
                triangles = exact_constrained_triangles(all_points[representatives],
                    reduced_boundary, diagnostics=meshing_diagnostics)
            meshing_diagnostics["onepoint_qhull_coordinate_conditioning_active"] = 0.
        self.case153_meridian_meshing_diagnostics = meshing_diagnostics
        tets = revolve_triangles(representatives[triangles], np.vstack(sectors))
        tets = condition_tetra_ordering(self.nodes, tets, meshing_diagnostics)
        self.meridian_triangles = representatives[triangles]
        self.meridian_boundary_ids = boundary
        self.bottom_reference = self.nodes[:self.n_surface].copy()
        return tets

    def set_surface_points(self, new_surface):
        surface = np.asarray(new_surface, float).copy()
        self._set_wall_coordinates(surface, self.rings)
        if np.any(surface[:, 2] <= 0.0) or not np.all(np.isfinite(surface)):
            raise RuntimeError("One-point physical interface lost positive finite height")
        # xyz[top] = transported/corrected surface coordinates; then rebuild the volume mesh.
        self.nodes[self.top] = surface
        self.tets = self._build_layer_tets(self.rings)
        self._orient_negative_tetrahedra()
        self._update_fixed_vertices()
        self.velocities[:self.n_surface] = 0.0


def _unbounded_supply(*args, **kwargs):
    # There is no separate supply trajectory in a single liquid domain:
    # PR35 already resolves redistribution from donor to receiver cells.
    return (math.inf, 0.0, 0.0, 0.0, 0.0, 0.0)


def sphere_contact_from_solved_velocity(xyz_old, u_new, rings, config, dt_s):
    """Exact sphere geodesic from PR35 tangent velocity, with no radius cap."""
    # xyz_new = xyz_old + dt*u_new (trial surface positions before constraint corrections).
    xyz_new = xyz_old + float(dt_s) * u_new
    ids = rings[0]
    old = xyz_old[ids]
    radius = float(config.sphere_radius_mm) * 1e-3
    bottom = float(config.sphere_bottom_z_mm) * 1e-3
    r = np.linalg.norm(old[:, :2], axis=1)
    if np.any(r <= 0.) or np.any(r >= radius):
        raise RuntimeError("One-point contact is outside the supported lower-sphere branch")
    tangent = core.sphere_tangent_vectors(xyz_old, ids, config)
    # U_CL = u_CL^{n+1} dot t_CL^n: use the solved contact-tangent velocity.
    speed = np.einsum("ij,ij->i", u_new[ids], tangent)
    # theta_new = theta_old + dt*U_CL/R_sphere, theta_old = asin(r_old/R_sphere).
    angle = np.arcsin(r / radius) + float(dt_s) * speed / radius
    if np.any(angle <= 0.) or np.any(angle >= np.pi / 2):
        raise RuntimeError("One-point solved contact motion crosses the lower-sphere domain boundary")
    # r_new = R_sphere*sin(theta_new); (x_new,y_new) = (r_new/r_old)*(x_old,y_old).
    new_r = radius * np.sin(angle)
    xyz_new[ids, :2] = old[:, :2] * (new_r / r)[:, None]
    # z_new = z_sphere_bottom + R_sphere*(1-cos(theta_new)).
    xyz_new[ids, 2] = bottom + radius * (1. - np.cos(angle))
    # A fixed substrate rim is the inherited Dirichlet boundary, not a
    # post-solve adjustment to any bridge or shared-junction velocity.
    # xyz_rim_new = xyz_rim_old (the fixed-rim Dirichlet constraint).
    xyz_new[rings[-1]] = xyz_old[rings[-1]]
    return xyz_new, speed


def _meridian_mesh_metadata(state):
    """Copy numerical connectivity metadata for a transactional trial."""
    return {name: getattr(state, name).copy() for name in (
        "meridian_triangles", "meridian_boundary_ids",
        "case153_meridian_meshing_diagnostics") if hasattr(state, name)}


def _restore_meridian_mesh_metadata(state, metadata):
    for name in ("meridian_triangles", "meridian_boundary_ids",
                 "case153_meridian_meshing_diagnostics"):
        if name in metadata:
            setattr(state, name, metadata[name].copy())
        elif hasattr(state, name):
            delattr(state, name)


def _geometric_projection_with_weights(state, region, h0_m, weights):
    """Close the finite-step volume defect, leaving CL and junction fixed.

    This is the ordinary numerical holonomic volume projection after the
    nonlinear sphere retraction. A large required correction rejects the
    timestep; it is never accepted as a physical source or extra traction.
    """
    surface = state.surface_points().copy()
    rows = np.flatnonzero(np.asarray(region) == 1)
    target = state.reference_physical_volume_ul
    correction = 0.0
    for _ in range(5):
        residual = state.volume_ul() - target
        if abs(residual) <= max(1.0e-8, 1.0e-10 * abs(target)):
            return correction, residual
        # The axisymmetric mesh uses sector zero as its meridian. At fixed
        # radii the signed volume is linear in height, even under an overhang.
        radii = np.linalg.norm(surface[state.rings[rows, 0], :2], axis=1)
        derivative = _signed_polygon_volume_mode_derivative(radii, weights[:, 0], state.rings.shape[1])
        if not math.isfinite(derivative) or derivative <= 0.0:
            raise RuntimeError("One-point geometric volume projection has no support")
        # delta_z_total <- delta_z_total - (V_current-V_target)/(dV/d(delta_z)).
        correction += -residual / derivative
        if abs(correction) > 0.005 * h0_m:
            raise RuntimeError("One-point finite-step volume defect requires a smaller physical timestep")
        projected = surface.copy()
        # z_film_new = z_film_transported + delta_z_total*weights.
        # This bounded numerical volume correction leaves CL/junction/rim fixed.
        projected[state.rings[rows], 2] += correction * weights
        if np.any(projected[:, 2] <= 0.0):
            raise RuntimeError("One-point numerical volume projection lost positive height")
        state.set_surface_points(projected)
    raise RuntimeError("One-point numerical volume projection did not converge")


def _film_volume_projection_mode(surface, rings, rows):
    """Taper the signed dV/dz on the meridian and keep both endpoints fixed.

    For a revolved P1 surface the interior derivative is proportional to
    (r[i+1]-r[i-1])*(r[i-1]+r[i]+r[i+1]). The common sector factor cancels
    on normalization. The tapered gradient minimizes the weighted squared
    displacement for a given volume change. Inward segments retain their sign.
    """
    r = np.linalg.norm(surface[rings[rows, 0], :2], axis=1)
    taper = np.sin(np.linspace(0.0, math.pi, len(rows)))**2
    mode = np.zeros_like(r)
    mode[1:-1] = taper[1:-1] * (r[2:] - r[:-2]) * (r[2:] + r[1:-1] + r[:-2])
    peak = float(np.max(np.abs(mode), initial=0.0))
    if not math.isfinite(peak) or peak <= 0.0:
        raise RuntimeError("One-point geometric volume projection has no support")
    return (mode / peak)[:, None]


def _conservative_geometric_projection(state, region, h0_m):
    """Correct the finite-step volume defect along the tapered volume gradient.

    If the correction loses positivity, retry from the original transported
    state with additional height weighting. The contact line, junction and
    rim remain fixed and both volume and displacement bounds apply.
    """
    surface = state.surface_points().copy()
    if not np.all(np.isfinite(surface)) or np.any(surface[:, 2] <= 0.):
        raise RuntimeError("One-point numerical volume projection needs positive transported heights")
    rows = np.flatnonzero(np.asarray(region) == 1)
    weights = _film_volume_projection_mode(surface, state.rings, rows)
    old_nodes, old_bottom, old_tets = (state.nodes.copy(),
        state.bottom_reference.copy(), state.tets.copy())
    old_metadata = _meridian_mesh_metadata(state)
    state.case153_volume_projection_diagnostics = {
        "onepoint_volume_projection_height_weighting_active": 0.}
    try:
        return _geometric_projection_with_weights(state, region, h0_m, weights)
    except RuntimeError as error:
        if str(error) != "One-point numerical volume projection lost positive height":
            raise
        state.nodes[:] = old_nodes
        state.bottom_reference = old_bottom
        state.tets = old_tets
        _restore_meridian_mesh_metadata(state, old_metadata)
        state._update_fixed_vertices()
        height = surface[state.rings[rows], 2]
        weights = weights * height / float(np.max(height))
        result = _geometric_projection_with_weights(state, region, h0_m, weights)
        state.case153_volume_projection_diagnostics[
            "onepoint_volume_projection_height_weighting_active"] = 1.
        return result


def _monitored_meridian(state, region):
    rows = np.flatnonzero(region == 0)
    ids = state.n_surface + state.rings[rows, 0]
    indices = np.arange(len(ids)-1)
    return ids, np.column_stack((indices, indices+1))


def _release_controller(state, region, config, max_time_step_s):
    # Remeshing and ALE redistribution precede assembly. Only the subsequent
    # physical trial may change the live mesh, fields or viscous history.
    from copy import deepcopy
    probe = deepcopy(state)
    acceleration, _ = core.solve_tetra_velocity(probe, region, config, dt_s=None, time_s=0.)
    ids, edges = _monitored_meridian(probe, region)
    return DeformationTimestepController.from_release(
        probe.nodes[ids], edges, probe.velocities[ids], acceleration[ids],
        maximum_dt_s=max_time_step_s, strain_limit=MATERIAL_EDGE_STRAIN_LIMIT)


def run_full_domain_case(config, out_dir: Path, final_time_s: float,
                         snapshot_interval_s: float = 1.0,
                         film_model: str = "pr35",
                         max_time_step_s: float | None = None,
                         reynolds_gain_model: str = "unit",
                         cox_angle_ceiling_enabled: bool = True,
                         case_name: str = "Case153_Fcox_1point",
                         capillary_power_ceiling: bool = False,
                         cox_uses_new_velocity: bool = True, adaptive_cox: bool = False,
                         mass_discretization: str = "consistent", release_mesh=None) -> dict:
    """Fresh force-driven trajectory with no independent film-height state."""
    out_dir = Path(out_dir)
    if film_model != "pr35" or reynolds_gain_model != "unit":
        raise ValueError("NoReynolds requires full-domain PR35 without a fitted mobility gain")
    gain_identity = reynolds_gain_identity(reynolds_gain_model, config)
    if max_time_step_s is not None and (not math.isfinite(max_time_step_s) or max_time_step_s <= 0):
        raise ValueError("Numerical maximum timestep must be positive and finite")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "mesh_states").exists():
        raise ValueError("A fresh full-domain run requires a new output directory")
    core.SINGLE_MATERIAL_JUNCTION_RING_ENABLED = True
    core.SINGLE_MATERIAL_JUNCTION_EXTENDED_SEED_ENABLED = True
    core.COX_FORCE_LAW = "full_cosine"
    core.COX_DYNAMIC_ANGLE_CEILING_ENABLED = bool(cox_angle_ceiling_enabled)
    core.INITIALIZE_CONTACT_MOMENTUM_FROM_COX_GEOMETRY = False
    core.GLOBAL_VELOCITY_CLIPPING_ENABLED = False
    core.CONTACT_LINE_SUPPLY_LIMIT_ENABLED = False
    core.FILM_PRESSURE_FLUX_CONTACT_LINE_CAP_ENABLED = False
    core.mass_limited_contact_line_speed_cap = _unbounded_supply
    core.ONEPOINT_BRIDGE_ALE_RESAMPLING_ENABLED = True
    core.TETRA_INTERIOR_GRID = "edge_fan"
    surface, faces, rings, region = core.initial_surface_mesh(config, {})
    contact_r = np.linalg.norm(surface[rings[0], :2], axis=1)
    sphere_r = float(config.sphere_radius_mm) * 1e-3
    if np.any(contact_r >= sphere_r):
        raise ValueError("One-point initial contact exceeds the lower sphere")
    surface[rings[0], 2] = float(config.sphere_bottom_z_mm) * 1e-3 + contact_r**2 / (
        sphere_r + np.sqrt(sphere_r**2 - contact_r**2))
    # Retain and record the existing numerical finite-rim regularization.
    # This acts only at the fixed substrate endpoint, never as an interior
    # film-height floor or a rescue for a negative trial.
    surface[rings[-1], 2] = np.maximum(surface[rings[-1], 2], core.TETRA_MIN_LAYER_HEIGHT_M)
    if release_mesh is not None:
        for key, actual in (("faces", faces), ("ring_index", rings), ("ring_region", region)):
            if not np.array_equal(actual, release_mesh[key]):
                raise ValueError(f"Bridge release boundary mismatch in {key}")
    state = UnstructuredFullLiquidState(surface, faces, rings, config, release_mesh=release_mesh)
    if release_mesh is not None and not (
            np.array_equal(state.tets, release_mesh["tetra_cells"])
            and np.array_equal(state.nodes, release_mesh["tetra_vertices_m"])):
        raise ValueError("Bridge initialization changed the frozen mesh")
    blend_mode = os.environ.get("CASE175_TIME_BLEND_MODE", "adaptive")
    blend_fixed = os.environ.get("CASE175_TIME_BLEND_WEIGHT")
    geometry_blend = os.environ.get("CASE175_GEOMETRY_BLEND") == "1"
    state.case175_geometry_blend_enabled = geometry_blend
    state.case175_cox_uses_new_velocity = cox_uses_new_velocity
    state.adaptive_cox = adaptive_cox
    state.mass_discretization = mass_discretization
    state.case175_blend_settings = dict(blend_mode=blend_mode,
        blend_fixed_weight=None if blend_fixed is None else float(blend_fixed),
        blend_density_kg_m3=float(config.density_kg_m3))
    viscous_history = ViscousBlendHistory() if geometry_blend and blend_mode == "adaptive" else None
    if viscous_history is not None:
        state.case175_blend_settings["blend_viscous_history"] = viscous_history
    definition_path = out_dir / "case153_onepoint_definition.json"
    definition = json.loads(definition_path.read_text())
    definition.update(time_integrator="IMEX kick-drift explicit/implicit force and stiffness blend; not midpoint/CN",
        integration_blend_name="omega_T", integration_blend_mode=blend_mode,
        integration_blend_fixed_weight=state.case175_blend_settings["blend_fixed_weight"],
        momentum_equation="M*a=F_Heron(q0)+F_g+F_Cox(u_theta)-K_C*u_theta-beta*h*K_gamma*u1-B.T*p+constraints",
        force_to_motion_chain="primary(a,p) -> u1=u0+h*a -> dq=h*u1; sphere contact follows analytic solved-velocity geodesic",
        force_evaluation_velocity="u_theta=(1-omega_T)*u0+omega_T*u1", physical_inertia_weight=1.,
        adaptive_inertia_weight_used=False, numerical_force_definition="Fnum=-omega_T*h*K_gamma*u1",
        operator_assembly_geometry="old post-ALE geometry; no new-geometry outer iteration",
        physical_dt_retained_for_MINI_stabilization=True)
    if geometry_blend:
        definition.update(
            integration_blend_name="theta_mu,beta_gamma",
            blend_characteristic_length_definition="radius of the contact ring on the old post-ALE surface",
            cox_integration_blend_name="omega_T",
            blend_viscous_clean_steps_required=(
                viscous_history.clean_steps_required if viscous_history is not None else None),
            momentum_equation="M*a=F_Heron(q0)+F_g+F_Cox(u_cox)-K_C*u_mu-beta_gamma*dt*K_gamma*u1-B.T*p+constraints",
            force_evaluation_velocity="u_mu=(1-theta_mu)*u0+theta_mu*u1; u_cox=(1-omega_T)*u0+omega_T*u1",
            numerical_force_definition="Fnum=-beta_gamma*dt*K_gamma*u1",
        )
    cox_input = ("(1-theta_cox)*projected_old+theta_cox*u1" if adaptive_cox else
                 "u1" if cox_uses_new_velocity else "u0")
    definition.update(cox_integration_blend_name=("adaptive_relaxation" if adaptive_cox else
                      "new_velocity" if cox_uses_new_velocity else "old_velocity"),
        cox_time_weight="adaptive" if adaptive_cox else float(cox_uses_new_velocity),
        momentum_equation=f"M*a=F_Heron(q0)+F_g+F_Cox({cox_input})-K_C*u_mu-beta_gamma*dt*K_gamma*u1-B.T*p+constraints",
        force_evaluation_velocity=f"u_mu=(1-theta_mu)*projected_old+theta_mu*u1; u_cox={cox_input}")
    definition.update(capillary_power_budget_on_timestep=capillary_power_ceiling,
                      mass_discretization=mass_discretization,
                      cox_uses_new_velocity=cox_uses_new_velocity)
    state.case153_film_model = film_model
    state.case153_reynolds_gain_model = reynolds_gain_model
    h0 = float(config.initial_film_thickness_um) * 1.0e-6
    initial_excess, _, _ = state.bridge_film_inventory(region, h0)
    # Retain the real finite geometric seed in the reported volume; do not
    # relabel it as zero or force the later trajectory to a target inventory.
    state.bridge_excess_reference_ul = 0.0
    minimum_accepted_dt = None
    time_s, step, rejections = 0.0, 0, 0
    power_rejections = 0
    if config.dt_s is None:
        timestep = _release_controller(state, region, config, max_time_step_s)
        startup = timestep.release
    else:
        timestep = DeformationTimestepController(
            config.dt_s, max_time_step_s, strain_limit=MATERIAL_EDGE_STRAIN_LIMIT)
        startup = dict(method="initial_trial_override", requested_dt_s=config.dt_s)
    next_snapshot = float(snapshot_interval_s)
    initial_trial = timestep.propose(time_s, next_snapshot, final_time_s)
    definition.update(timestep_startup=startup, initial_dt_s=initial_trial)
    definition_path.write_text(json.dumps(definition,indent=2)+"\n")
    levels = timestep.levels_s
    initial_wall_clock = time.monotonic()
    progress_guard = BenchmarkProgress(final_time_s)
    automatic_stop = None
    last_error = ""
    last_step_audit = {}
    history_fields = []

    def inventory():
        b, f, mask = state.bridge_film_inventory(region, h0)
        return b, f, mask

    def save(force=False):
        # Output only: retain the original one-second timestep alignment.
        archive_checkpoint = (abs(time_s - 10.) < 1e-8
                              or abs(time_s/100. - round(time_s/100.)) < 1e-10)
        if not force and step > 10 and not archive_checkpoint:
            return
        b, f, mask = inventory()
        data = core.state_dict(state, region, step, time_s, b, config)
        data.update(
            film_inventory_ul=np.asarray(f), receiver_tetra_mask=mask,
            core_wall_rings=state.core_wall_rings,
            core_axis_surface_id=np.asarray(state.core_axis_surface_id),
            free_surface_vertex_count=np.asarray(state.free_surface_vertex_count),
            initial_geometric_bridge_seed_ul=np.asarray(initial_excess),
            physical_fluid_core_meshed=np.asarray(True),
            **last_step_audit,
        )
        folder = out_dir / "mesh_states"
        folder.mkdir(exist_ok=True)
        label = core.mesh_label(step, time_s)
        np.savez_compressed(folder / f"case153_real_mesh_{label}.npz", **data)
        br = np.flatnonzero(region == 0)
        film_rows = np.r_[br[-1], np.flatnonzero(region == 1)]
        actual = state.surface_points()[state.rings[film_rows, 0]]
        film_folder = out_dir / "case153_transport_film_states"
        film_folder.mkdir(exist_ok=True)
        np.savez_compressed(
            film_folder / f"case153_physical_film_{label}.npz",
            time_s=time_s, step=step, radius_m=np.linalg.norm(actual[:, :2], axis=1),
            height_m=actual[:, 2], bridge_volume_ul=b, film_inventory_ul=f,
            profile_owner="same-force-driven-liquid-mesh",
            independent_film_height_state=False,
        )
    def record_history(row):
        # Keep every accepted interval available even before the next mesh
        # snapshot. Extend the header atomically if a diagnostic first appears.
        path = out_dir / "case153_real_mesh_evolution_history.csv"
        additions = row.keys() - set(history_fields)
        if additions:
            history_fields.extend(key for key in row if key in additions)
            tmp = path.with_suffix(".pending")
            with tmp.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=history_fields)
                writer.writeheader()
                if path.exists():
                    with path.open(newline="") as old:
                        writer.writerows(csv.DictReader(old))
                writer.writerow(row)
            tmp.replace(path)
        else:
            with path.open("a", newline="") as stream:
                csv.DictWriter(stream, fieldnames=history_fields).writerow(row)

    def state_row(diagnostics=None):
        b, f, _ = inventory()
        actual = state.surface_points()
        br = np.flatnonzero(region == 0)
        junction = actual[state.rings[br[-1], 0]]
        film_ids = state.rings[np.r_[br[-1], np.flatnonzero(region == 1)], 0]
        film_h = actual[film_ids, 2]
        return dict(
            diagnostics or {}, **getattr(state, "case153_meridian_meshing_diagnostics", {}),
            **getattr(state, "case153_volume_projection_diagnostics", {}),
            t_s=time_s, step=step,
            case153_true_bridge_volume_ul=b, film_inventory_ul=f,
            total_physical_volume_ul=b + f,
            physical_volume_residual_ul=b + f - state.reference_physical_volume_ul,
            junction_radius_m=float(np.linalg.norm(junction[:2])),
            junction_height_m=float(junction[2]),
            one_shared_surface_ring=1.0,
            numerical_minimum_retry_timestep_s=min(levels),
            sphere_wall_residual_m=state.wall_residual_m(),
            film_minimum_height_m=float(np.min(film_h)),
            case153_postsolve_contact_speed_overwrite_active=0.0,
            accepted_step_scale=1.0,
        )

    record_history(state_row())
    save()
    print(f"full-domain step=0 t=0s Vbr={initial_excess:.9g}uL total={state.volume_ul():.9g}uL", flush=True)
    while time_s < float(final_time_s) - 1.0e-9:
        assembly_time_s = time_s
        dt = timestep.propose(time_s, next_snapshot, final_time_s)
        b, _, _ = inventory()
        core.AUTHORITATIVE_TRUE_BRIDGE_VOLUME_UL = b
        old_nodes, old_velocities = state.nodes.copy(), state.velocities.copy()
        old_bottom, old_tets = state.bottom_reference.copy(), state.tets.copy()
        old_meridian_metadata = _meridian_mesh_metadata(state)
        state.case153_implicit_snapshot = None
        try:
            u_new, diagnostics = core.solve_tetra_velocity(state, region, config, dt, time_s)
            if capillary_power_ceiling:
                snapshot = state.case153_implicit_snapshot
                numerical_power, viscous_power = capillary_and_viscous_power(
                    u_new, snapshot["implicit_numerical_force_uN"] * 1.0e-6,
                    snapshot["implicit_assembly_nodes_m"], snapshot["implicit_assembly_tets"],
                    snapshot["implicit_viscosity_pa_s"])
                powers = dict(timestep_numerical_capillary_power_w=numerical_power,
                              timestep_physical_viscous_power_w=viscous_power)
                diagnostics.update(powers)
                snapshot.update({key: np.asarray(value) for key, value in powers.items()})
                require_capillary_power(diagnostics["blend_beta_gamma"], numerical_power, viscous_power)
            xyz_old = state.surface_points().copy()
            # A numerical strain criterion rejects/resolves a timestep; it
            # never rescales the accepted PR35 velocity or imposes U_CL.
            ids, edges = _monitored_meridian(state, region)
            strain_increment = trial_edge_strain(state.nodes[ids], edges, u_new[ids], dt)
            if strain_increment > timestep.strain_limit:
                raise RuntimeError("One-point material edge strain requires a smaller physical timestep")
            # xyz_new = transport_on_surface(xyz_old, u_new, dt), including sphere geometry.
            xyz_new, contact_speed = sphere_contact_from_solved_velocity(
                xyz_old, u_new[state.top], state.rings, config, dt)
            contact_ring = state.rings[np.flatnonzero(region == 0)[0]]
            predicted_contact = xyz_new[contact_ring].copy()
            # Commit xyz_new and rebuild the connected volume mesh.
            state.set_surface_points(xyz_new)
            # xyz_surface_final = xyz_new + bounded film-only volume correction.
            correction, residual = _conservative_geometric_projection(state, region, h0)
            quality = core.mesh_quality(state.nodes, state.tets)
            if quality["negative_volume_count"] or quality["min_volume_m3"] <= 0.0:
                raise RuntimeError("One-point full liquid mesh has a nonpositive tetrahedron")
            contact_residual = float(np.max(np.linalg.norm(state.surface_points()[contact_ring] - predicted_contact, axis=1)))
            if contact_residual > 2.0e-9:
                raise RuntimeError("One-point accepted contact differs from solved PR35 motion")
            if state.wall_residual_m() > 1.0e-12:
                raise RuntimeError("One-point solid wall left the sphere")
        except (RuntimeError, ValueError, TrialStateAdmissionError) as error:
            if isinstance(error, TrialStateAdmissionError):
                power_rejections += 1
            state.nodes[:] = old_nodes
            state.velocities[:] = old_velocities
            state.bottom_reference = old_bottom
            state.tets = old_tets
            _restore_meridian_mesh_metadata(state, old_meridian_metadata)
            state._update_fixed_vertices()
            last_error = str(error)
            rejections += 1
            trial_snapshot = getattr(state,"case153_implicit_snapshot",None)
            if trial_snapshot is not None:
                trial_folder = out_dir/"rejected_force_trials"
                trial_folder.mkdir(exist_ok=True)
                np.savez_compressed(trial_folder/f"trial_{rejections:06d}.npz", **trial_snapshot,
                                    trial_accepted_time_s=np.asarray(time_s), trial_reason=np.asarray(last_error))
            rejection_path = out_dir / "case153_rejected_trials.csv"
            new_rejection_file = not rejection_path.exists()
            with rejection_path.open("a", newline="") as stream:
                writer = csv.writer(stream)
                if new_rejection_file:
                    writer.writerow(("accepted_time_s", "attempted_dt_s", "rejection_number", "reason"))
                writer.writerow((time_s, dt, rejections, last_error))
            if viscous_history is not None:
                viscous_history.reject()
            if not timestep.reject():
                print(f"full-domain stopped at accepted t={time_s:g}s: {last_error}", flush=True)
                break
            continue
        # u_state^{n+1} = u_solved^{n+1}; commit only after every acceptance check passed.
        state.velocities[:] = u_new
        if viscous_history is not None:
            viscous_history.accept(diagnostics)
        time_s = timestep.accepted_time(time_s, dt)
        step += 1
        diagnostics.update(
            integration_dt_s=dt, force_assembly_time_s=assembly_time_s,
            pr37_contact_displacement_residual_max_m=contact_residual,
            pr37_solved_contact_tangent_speed_m_s=float(np.mean(contact_speed)),
            pr37_predicted_contact_arc_displacement_m=float(dt * np.mean(contact_speed)),
            geometric_volume_projection_m=correction,
            geometric_volume_projection_residual_ul=residual,
            material_edge_strain_increment=strain_increment,
            negative_volume_count=quality["negative_volume_count"],
        )
        cl_ids = state.rings[0]
        last_step_audit = dict(
            force_assembly_time_s=np.asarray(assembly_time_s),
            integration_dt_s=np.asarray(dt),
            force_assembly_contact_xyz_m=xyz_old[cl_ids],
            pr35_solved_contact_velocity_m_s=u_new[state.n_surface + cl_ids],
            pr35_solved_contact_tangent_speed_m_s=contact_speed,
            predicted_contact_xyz_m=predicted_contact,
            accepted_contact_xyz_m=state.surface_points()[cl_ids],
            pr35_solved_velocity_m_s=u_new,
            pr35_named_contact_force_components_n=state.case153_contact_force_components_n.copy(),
            pr35_contact_numerical_reaction_n=state.case153_contact_numerical_reaction_n.copy(),
            pr35_named_contact_force_order=np.asarray(("Heron", "Cox_full_cosine", "pressure", "viscous", "gravity")),
            cox_angle_ceiling_enabled=np.asarray(bool(cox_angle_ceiling_enabled)),
            pr35_assembled_contact_theta_dynamic_rad=np.asarray(diagnostics["contact_theta_dynamic_rad"]),
            pr35_cox_stage_tangent_speed_m_s=np.asarray(diagnostics["contact_slide_speed_m_s"]),
            pr35_implicit_contact_tangent_speed_m_s=np.asarray(diagnostics["case153_implicit_cox_speed_m_s"]),
            **state.case153_fma_snapshot,
            **state.case153_implicit_snapshot,
        )
        if film_model == "reynolds":
            film_closure = state.case153_reynolds_film
            last_step_audit.update(
                reynolds_mobility_gain=np.asarray(film_closure.mobility_gain),
                reynolds_gain_assembly_time_s=np.asarray(film_closure.assembly_time_s),
                reynolds_force_assembly_surface_rows=film_closure.film_rows,
                reynolds_force_assembly_radius_m=film_closure.radius,
                reynolds_force_assembly_height_m=film_closure.height,
                reynolds_solved_pressure_potential_pa=film_closure.potential_pa,
                reynolds_solved_edge_flux_m3_s=film_closure.edge_flux_m3_s,
            )
        minimum_accepted_dt = dt if minimum_accepted_dt is None else min(dt,minimum_accepted_dt)
        record_history(state_row(diagnostics))
        (out_dir / "case153_live_progress.json").write_text(json.dumps(state_row(diagnostics), indent=2) + "\n")
        if step % 25 == 0:
            print(f"full-domain step={step} t={time_s:g}s dt={dt:g}s Vbr={inventory()[0]:.6g}uL", flush=True)
        if step <= 10 and time_s < next_snapshot - 1.0e-9:
            save()
        if time_s >= next_snapshot - 1.0e-9:
            save()
            next_snapshot = timestep.next_snapshot(next_snapshot, snapshot_interval_s)
        timestep.accept(strain_increment)
        if (os.environ.get("CAPILLARY_SUITE_OUTPUT") and
                step in (10, 250, 2500, 25000, 250000)):
            from plot_droplet_runs import write_progress_panels
            write_progress_panels(out_dir)
        if time_s < final_time_s - 1.0e-9:
            automatic_stop = progress_guard.after_accept(step, time_s, time.monotonic()-initial_wall_clock)
            if automatic_stop:
                print(f"[partial] bridge at {time_s:.12g} s, {automatic_stop['reason']}", flush=True)
                break
    save(force=True)
    result = dict(
        case=case_name, final_time_s=time_s,
        momentum_equation=definition["momentum_equation"],
        force_to_motion_chain="primary(a,p) -> u1=u_projected_old+dt*a -> dq=dt*u1; analytic sphere-geodesic contact transport",
        primary_mixed_unknown="acceleration_and_pressure",
        acceleration_solved_before_velocity=True,
        numerical_force_definition=definition["numerical_force_definition"]+"; separate from raw Heron",
        time_integrator="IMEX kick-drift explicit/implicit force/stiffness blend; not midpoint/CN",
        integration_blend_name=definition["integration_blend_name"], integration_blend_mode=blend_mode,
        integration_blend_fixed_weight=state.case175_blend_settings["blend_fixed_weight"],
        physical_inertia_weight=1.,
        numerical_force_velocity_evaluation="new",
        capillary_normal_projection=bool(core.IMPLICIT_CAPILLARY_NORMAL_PROJECTION_ENABLED),
        capillary_contact_rows_included=bool(core.IMPLICIT_CAPILLARY_STIFFNESS_AT_CONTACT_LINE),
        numerical_history_projection="project old velocity into current meridional/sphere-tangent constrained space",
        additional_startup_saved_accepted_steps=10,
        adaptive_inertia_weight_used=False,
        requested_final_time_s=float(final_time_s), final_step=step,
        automatic_stop_policy=progress_guard.policy(), automatic_stop=automatic_stop,
        completed=time_s + 1.0e-9 >= float(final_time_s),
        rejected_trial_count=rejections,
        terminal_error=last_error if not automatic_stop and time_s + 1.0e-9 < float(final_time_s) else "",
        capillary_power_budget_on_timestep=capillary_power_ceiling,
        capillary_power_rejected_trials=power_rejections, cox_uses_new_velocity=cox_uses_new_velocity,
        cox_time_weight=definition["cox_time_weight"],
        mass_discretization=mass_discretization,
        bridge_volume_ul=inventory()[0], film_inventory_ul=inventory()[1],
        initial_geometric_bridge_seed_ul=initial_excess,
        bridge_volume_definition="computed P1 liquid above initial-film plane, connected to sphere",
        total_physical_volume_ul=state.volume_ul(),
        initial_total_physical_volume_ul=state.reference_physical_volume_ul,
        one_shared_surface_ring=True, physical_fluid_core_meshed=True,
        free_surface_is_actual_tetra_boundary=True,
        numerical_interior_mesh="constrained meridional polygon revolved into tetrahedra",
        fixed_outer_rim_numerical_height_m=float(core.TETRA_MIN_LAYER_HEIGHT_M),
        geometric_volume_projection_relative_tolerance_to_h0=0.005,
        fresh_uninterrupted_from_t0=True,
        independent_film_height_state=False,
        film_model=film_model, numerical_material_edge_strain_limit=timestep.strain_limit,
        numerical_max_time_step_s=max_time_step_s,
        numerical_time_step_levels_s=levels,
        numerical_minimum_retry_timestep_s=min(levels),
        smallest_accepted_timestep_s=minimum_accepted_dt,
        reynolds_mobility_gain=(float(state.case153_reynolds_film.mobility_gain)
                               if film_model == "reynolds" and step else None),
        reynolds_gain_model=reynolds_gain_model,
        reynolds_gain_identity=gain_identity,
        case171_fitted_gain_used=gain_identity["fitted"],
        case171_profile_reconstruction_used=False,
        case171_fitted_gain_or_profile_reconstruction_used=gain_identity["fitted"],
        reynolds_case_level_conservative_rhs_preserves_exact_b_and_k_force_arrays=(film_model == "reynolds"),
        reynolds_replaces_existing_film_flux_not_additional_transfer=(film_model == "reynolds"),
        old_film_supply_force_reaction=False,
        accepted_motion_uses_full_solved_pr35_velocity=True,
        inherited_cox_angle_active_set_retained=bool(cox_angle_ceiling_enabled),
        cox_angle_ceiling_enabled=bool(cox_angle_ceiling_enabled),
        cox_upper_angle_clipping_enabled=bool(cox_angle_ceiling_enabled),
        cox_upper_speed_constraint_enabled=bool(cox_angle_ceiling_enabled),
        bridge_surface_ring_count=int(np.count_nonzero(region == 0)),
        five_physical_force_components=("Heron", "Cox_full_cosine", "pressure", "viscous", "gravity"),
        simulated_time_is_not_wall_clock_time=True,
        wall_clock_seconds=time.monotonic() - initial_wall_clock,
        config=asdict(config),
    )
    (out_dir / "case153_full_domain_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_full_domain'] = 9810

# ========================================================================
# Inline source: _case153_standalone.onepoint_reynolds_film
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_reynolds_film'] = r'''"""Reynolds closure in the *same* one-point mixed solve.

This is a case-level thin-film reduction, not a second height trajectory.
The original PR33 B and PR35 K_mu are retained for momentum and named forces.
In the outer film only, integration by parts replaces the depth-integrated
P1/MINI radial flux with Q = h**3/(3*mu) * d(Pi)/dr, where the solver's
pressure sign is Pi = -p_physical - rho*g*z.  Consequently

    (B + G_film) u - (S_inner + L_Reynolds) Pi = q,

with G_ij = integral_film grad(N_i) N_j dV. B + G_film retains the exact
surface/interface velocity trace; it does NOT prescribe that trace. S_film
is removed, so its condensed bubble mobility is not counted a second time.
The equivalent case RHS of the original B u-S p=q equation is conservative:
G has zero column sums and L has zero row/column sums.

The resistance law is the one in Case171's
step07_provide_shared_all_height_constitutive_model.py. An explicitly selected
mobility model may apply Case171's fitted wet-endpoint response. Its C2
profile constructor/residual homotopy is never used here.
"""

from __future__ import annotations

import math
import numpy as np
from scipy import sparse

from _thinfilmbridge_operators.operators.mesh_dynamics import _tet_shape_gradients, tetra_mini_pressure_stabilization_matrix
from .onepoint_reynolds_gain import reynolds_mobility_gain


_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def reynolds_conductance(radius_m, height_m, viscosity_pa_s, polygon_factor):
    """Positive 1/R for each P1 film edge, without a height floor or gain.

    R = 3 mu/(2 F) integral dr/(r h^3); F=pi in the continuum and
    F=N*sin(2*pi/N)/2 for the actual N-sided computational volume.
    Log-height quadrature resolves a steep but positive rim without clipping.
    """
    r, h = np.asarray(radius_m, float), np.asarray(height_m, float)
    mu, factor = float(viscosity_pa_s), float(polygon_factor)
    if (r.ndim != 1 or len(r) < 2 or h.shape != r.shape
            or not np.all(np.isfinite(r)) or not np.all(np.isfinite(h))
            or np.any(np.diff(r) <= 0) or np.any(r <= 0) or np.any(h <= 0)
            or not math.isfinite(mu) or mu <= 0
            or not math.isfinite(factor) or factor <= 0):
        raise ValueError("Reynolds closure requires positive heights and strictly ordered radii")
    r0, r1, h0, h1 = r[:-1], r[1:], h[:-1], h[1:]
    slope = (h1 - h0) / (r1 - r0)
    flat = np.abs(h1 - h0) <= 1e-9 * np.minimum(h0, h1)
    integral = np.empty(len(r0))
    integral[flat] = np.log(r1[flat] / r0[flat]) / h0[flat]**3
    if np.any(~flat):
        a, b = np.log(h0[~flat]), np.log(h1[~flat])
        logh = (a[:, None] + b[:, None]) / 2 + (b - a)[:, None] * _GL_X / 2
        sample_h = np.exp(logh)
        sample_r = r0[~flat, None] + (sample_h - h0[~flat, None]) / slope[~flat, None]
        integral[~flat] = ((b - a) / 2 * np.sum(
            _GL_W / (slope[~flat, None] * sample_r * sample_h**2), axis=1))
    conductance = 2 * factor / (3 * mu * integral)
    if np.any(~np.isfinite(conductance)) or np.any(conductance <= 0):
        raise RuntimeError("Reynolds resistance quadrature failed; no mobility clipping is allowed")
    return conductance


class OnePointReynoldsFilm:
    """Frozen geometry closure for one monolithic PR35/Cox time step."""

    def __init__(self, state, ring_region, config, *, time_s=0.):
        self.state = state
        self.config = config
        self.gain_model = getattr(state, "case153_reynolds_gain_model", "unit")
        self.assembly_time_s = float(time_s)
        self.mobility_gain = reynolds_mobility_gain(self.gain_model, config, time_s)
        rings = np.asarray(state.rings, int)
        start = int(np.flatnonzero(np.asarray(ring_region) == 0)[-1])
        meridian = state.surface_points()[rings[:, 0]]
        radius = np.linalg.norm(meridian[:, :2], axis=1)
        # The liquid-air curve can overhang in the bridge. Reynolds h(r)
        # applies only to its ordered thin-film tail; the preceding actual
        # tetrahedra stay in the original PR35 pressure/continuity space.
        bad = np.flatnonzero(np.diff(radius[start:]) <= 0)
        if bad.size:
            start += int(bad[-1]) + 1
        h0 = float(config.initial_film_thickness_um) * 1e-6
        candidates = np.flatnonzero(meridian[start:, 2] <= h0 * (1 + 1e-12))
        if not candidates.size:
            raise RuntimeError("No positive radial thin-film tail exists for Reynolds coupling")
        start += int(candidates[0])
        if start >= len(rings) - 1:
            raise RuntimeError("Reynolds coupling needs at least one resolved film edge")
        self.film_rows = np.arange(start, len(rings))
        self.radius = radius[self.film_rows]
        self.height = meridian[self.film_rows, 2].copy()
        self.polygon_factor = rings.shape[1] * math.sin(2 * math.pi / rings.shape[1]) / 2
        self.conductance = reynolds_conductance(
            self.radius, self.height, config.viscosity_pa_s, self.polygon_factor)
        self.conductance *= self.mobility_gain
        self.diagnostics = {}

    def prepare(self, *, points, tets, pressure_transform, viscosity_pa_s,
                inertia_density_kg_m3, dt_s, viscous_form):
        """Return pressure basis, affine pressure, G_film, and S_film.

        This changes the case's pressure resolution/film constitutive RHS,
        not the exact B.T pressure force or K_mu Cauchy force operators.
        """
        points = np.asarray(points, float)
        tets = np.asarray(tets, int)
        p0 = pressure_transform.tocsr()
        radial = np.linalg.norm(points[:, :2], axis=1)
        tolerance = 1e-11
        film_column = np.full(len(points), -1, dtype=int)
        for index, radius in enumerate(self.radius):
            ids = np.flatnonzero(np.abs(radial - radius) <= tolerance)
            if not ids.size:
                raise RuntimeError("Reynolds pressure column has no computational vertices")
            if np.any(film_column[ids] >= 0):
                raise RuntimeError("Distinct Reynolds columns are numerically indistinguishable")
            film_column[ids] = index
        # P0 has exactly one azimuthal pressure group per vertex.
        if np.any(np.diff(p0.indptr) != 1):
            raise ValueError("Reynolds closure requires the exact-axisymmetric P1 pressure basis")
        original_group = p0.indices.copy()
        group_to_film = np.full(p0.shape[1], -1, int)
        active = film_column >= 0
        group_to_film[original_group[active]] = film_column[active]
        inner = np.flatnonzero(group_to_film < 0)
        remap = np.empty(p0.shape[1], int)
        remap[inner] = np.arange(len(inner))
        remap[group_to_film >= 0] = len(inner) + group_to_film[group_to_film >= 0]
        mapping = sparse.coo_matrix((np.ones(len(remap)), (np.arange(len(remap)), remap)),
                                    shape=(len(remap), len(inner) + len(self.radius))).tocsr()
        self.pressure_transform = (p0 @ mapping).tocsr()
        self.film_pressure_columns = len(inner) + np.arange(len(self.radius))
        self.pressure_offset = (float(self.config.density_kg_m3)
                                * float(self.config.gravity_m_s2) * points[:, 2])
        film_tets = tets[np.all(film_column[tets] >= 0, axis=1)]
        if not len(film_tets):
            raise RuntimeError("Reynolds closure has no actual thin-film tetrahedra")
        valid, volume, gradient = _tet_shape_gradients(points, film_tets)
        if not np.all(valid) or np.any(volume <= 0):
            raise RuntimeError("Reynolds closure encountered nonpositive film tetrahedra")
        row, col, data = [], [], []
        for i in range(4):
            for j in range(4):
                for axis in range(3):
                    row.append(film_tets[:, i])
                    col.append(3 * film_tets[:, j] + axis)
                    data.append(volume * gradient[:, i, axis] / 4)
        g_film = sparse.coo_matrix((np.concatenate(data), (np.concatenate(row), np.concatenate(col))),
                                  shape=(len(points), 3 * len(points))).tocsr()
        s_film = tetra_mini_pressure_stabilization_matrix(
            points, film_tets, viscosity_pa_s=viscosity_pa_s,
            density_kg_m3=inertia_density_kg_m3, dt_s=dt_s,
            viscous_form=viscous_form)
        self.g_film, self.s_film = g_film, s_film
        edges = self.film_pressure_columns
        left, right = edges[:-1], edges[1:]
        self.reynolds_laplacian = sparse.coo_matrix(
            (np.r_[self.conductance, self.conductance, -self.conductance, -self.conductance],
             (np.r_[left, right, left, right], np.r_[left, right, right, left])),
            shape=(self.pressure_transform.shape[1],) * 2).tocsr()
        self.diagnostics.update(
            reynolds_film_active=1., reynolds_mobility_gain=self.mobility_gain,
            reynolds_gain_assembly_time_s=self.assembly_time_s,
            reynolds_case171_endpoint_gain_active=float(self.gain_model == "case171-endpoint"),
            reynolds_matching_surface_row=float(self.film_rows[0]),
            reynolds_matching_radius_m=float(self.radius[0]),
            reynolds_matching_height_m=float(self.height[0]),
            reynolds_pressure_column_count=float(len(self.radius)),
            reynolds_replaced_film_tet_count=float(len(film_tets)),
            reynolds_second_height_trajectory=0., reynolds_new_physical_force=0.,
            reynolds_polygon_volume_factor=float(self.polygon_factor),
            reynolds_g_column_sum_linf_m2=float(np.max(np.abs(np.asarray(g_film.sum(axis=0))))),
            reynolds_l_row_sum_linf_m3_pa_s=float(np.max(np.abs(np.asarray(self.reynolds_laplacian.sum(axis=1))))),
        )
        return self.pressure_transform, self.pressure_offset, g_film, s_film

    def record_solution(self, reduced_continuity_residual, reduced_pressure,
                        full_velocity, full_pressure, weak_divergence):
        potential = np.asarray(reduced_pressure)[self.film_pressure_columns]
        flux = self.conductance * np.diff(potential)
        self.potential_pa = potential.copy()
        self.edge_flux_m3_s = flux.copy()
        # This is the flux-replacement RHS in the unchanged PR33 weak
        # equation, not an additional prescribed bridge-volume injection.
        correction_rhs = np.asarray(
            -self.pressure_transform.T @ self.g_film @ full_velocity
            -self.pressure_transform.T @ self.s_film @ full_pressure
            +self.reynolds_laplacian @ reduced_pressure).ravel()
        self.diagnostics.update(
            reynolds_coupled_continuity_residual_linf_m3_s=float(np.max(np.abs(reduced_continuity_residual))),
            reynolds_inner_edge_outward_flux_m3_s=float(flux[0]),
            reynolds_largest_edge_flux_m3_s=float(np.max(np.abs(flux))),
            reynolds_potential_linf_pa=float(np.max(np.abs(potential))),
            reynolds_closed_outer_rim_flux_m3_s=0.,
            reynolds_flux_replacement_receiver_rate_m3_s=float(np.maximum(correction_rhs, 0).sum()),
            reynolds_flux_replacement_donor_rate_m3_s=float(-np.minimum(correction_rhs, 0).sum()),
            reynolds_flux_replacement_net_rate_m3_s=float(correction_rhs.sum()),
            reynolds_global_weak_volume_rate_m3_s=float(np.sum(weak_divergence)),
        )
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_reynolds_film'] = 10675

# ========================================================================
# Inline source: _case153_standalone.onepoint_local_pr35_flow
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_local_pr35_flow'] = r'''"""Case-level bridge-side hydraulic response measured with unchanged PR35.

An auxiliary steady, pressure-driven annular channel uses the current P1
film graph, bottom no slip, and a stationary free-surface normal trace with
natural tangential traction. It uses exact-axisymmetric PR33/PR35 MINI and
full Newtonian Cauchy stress. Unit pressure is only a normalization of this
linear response. No Heron/Cox force, experiment, height target, or accepted
interface update occurs in the auxiliary solve.

The positive resistance of each original radial interval is its P1 plus
condensed-MINI viscous dissipation divided by squared through-flow. These
resistances replace only the bridge-side film conductances in the actual
monolithic trajectory. Outer conductances retain their existing model.
The trajectory still computes all forces and advances each material vertex
from its own solved velocity. This is a candidate case constitutive model,
not an independently established explanation of the experimental hmin gap.
"""

from dataclasses import dataclass
import hashlib
import math
from unittest.mock import patch

import numpy as np
from scipy import sparse

from _thinfilmbridge_operators.operators.mesh_dynamics import _tet_shape_gradients, implicit_tetra_stokes_velocity_pressure, tetra_mini_bubble_velocity, _mini_bubble_momentum_data
from _thinfilmbridge_operators.operators import mesh_dynamics as _md
from _thinfilmbridge_operators.operators.unstructured_bridge_mesh import _revolve_planar_triangles
from .onepoint_reynolds_film import reynolds_conductance


def _labelled_auxiliary_stokes(*, axisymmetric_geometric_vertex_groups, **kwargs):
    """Adapt the historical explicit orbit labels to Original fast's API.

    Only this sequential auxiliary call uses the supplied strip-mesh orbits.
    The primitive mixed equation is unchanged. Restore coordinate grouping
    before any primary momentum assembly; no primary force/basis is patched.
    """
    labels = np.asarray(axisymmetric_geometric_vertex_groups)

    def labelled_rings(points, *, tolerance_m=1e-11):
        pts = np.asarray(points, float)
        if (labels.shape != (len(pts),) or not np.issubdtype(labels.dtype, np.integer)
                or np.any(labels < 0)):
            raise ValueError("Auxiliary orbit labels must cover every vertex")
        radius = np.hypot(pts[:, 0], pts[:, 1])
        _, ring = np.unique(labels, return_inverse=True)
        count = int(np.max(ring)) + 1 if len(ring) else 0
        for values in (radius, pts[:, 2]):
            lower, upper = np.full(count, np.inf), np.full(count, -np.inf)
            np.minimum.at(lower, ring, values)
            np.maximum.at(upper, ring, values)
            roundoff = 256 * np.finfo(float).eps * np.maximum(
                np.maximum(abs(lower), abs(upper)), 1e-300)
            if np.any(upper - lower > roundoff):
                raise ValueError("Auxiliary orbit joins different meridian coordinates")
        return radius, ring, count

    with patch.object(_md, "_axisymmetric_ring_indices", labelled_rings):
        return implicit_tetra_stokes_velocity_pressure(**kwargs)


@dataclass(frozen=True)
class LocalResponse:
    conductance_m3_pa_s: np.ndarray
    flux_m3_s: float
    dissipation_w: np.ndarray
    power_relative_error: float
    boundary_flux_relative_error: float
    surface_constraint_relative_error: float
    node_count: int
    tetra_count: int


def interior_minimum(height):
    h = np.asarray(height, float)
    minima = np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] <= h[2:])) + 1
    return int(minima[np.argmin(h[minima])]) if len(minima) else -1


def retain_baseline_neck_domain(closure):
    """Exactly the pressure-domain selection of the completed 105.13 um run."""
    h = closure.height
    minima = np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] <= h[2:])) + 1
    offset = 0
    if len(minima):
        steep = np.flatnonzero(abs(np.diff(h)[:int(minima[0])]
            / np.diff(closure.radius)[:int(minima[0])]) > .2)
        if len(steep):
            offset = int(steep[-1]) + 1
    closure.film_rows = closure.film_rows[offset:]
    closure.radius = closure.radius[offset:]
    closure.height = closure.height[offset:]
    closure.conductance = closure.conductance[offset:]
    closure.diagnostics.update(diagnostic_neck_only_reynolds_selection=1.,
        diagnostic_neck_only_slope_threshold=.2,
        diagnostic_neck_only_excluded_surface_rows=float(offset),
        diagnostic_outer_rim_reynolds_treatment_unchanged=1.)


def _strip_mesh(radius, height, sectors, vertical_elements, radial_subdivisions):
    samples = np.concatenate([np.linspace(radius[i], radius[i+1], radial_subdivisions+1)[:-1]
        for i in range(len(radius)-1)] + [radius[-1:]])
    heights = np.interp(samples, radius, height)
    fractions = np.linspace(0., 1., vertical_elements+1)
    planar = np.column_stack((np.repeat(samples, len(fractions)),
        np.zeros(len(samples)*len(fractions)), (heights[:,None]*fractions).ravel()))
    rows = np.arange(len(planar)).reshape(len(samples), len(fractions))
    triangles = []
    for i in range(len(samples)-1):
        for j in range(vertical_elements):
            a,b,c,d = rows[i,j],rows[i+1,j],rows[i+1,j+1],rows[i,j+1]
            triangles.extend(((a,b,c),(a,c,d)))
    points,tets,base_vertex = _revolve_planar_triangles(planar,np.asarray(triangles),sectors)
    # Every point is off the axis; each planar vertex has exactly N copies.
    rings = np.arange(len(points)).reshape(len(planar),sectors)

    def quad_faces(base_pairs, orientation):
        faces=[]
        for low,high in base_pairs:
            for sector in range(sectors):
                following=(sector+1)%sectors
                a,b,c,d=rings[low,sector],rings[low,following],rings[high,following],rings[high,sector]
                for face in ((a,b,c),(a,c,d)):
                    face=np.asarray(face,int)
                    xyz=points[face]
                    normal=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
                    center=xyz.mean(axis=0)
                    expected=(np.asarray((center[0],center[1],0.))*orientation
                        if orientation else np.asarray((0.,0.,1.)))
                    if normal@expected < 0.: face=face[[0,2,1]]
                    faces.append(face)
        return np.asarray(faces,int)

    inner=quad_faces(list(zip(rows[0,:-1],rows[0,1:])), -1.)
    outer=quad_faces(list(zip(rows[-1,:-1],rows[-1,1:])), 1.)
    top=quad_faces(list(zip(rows[:-1,-1],rows[1:,-1])), 0.)
    fixed=rings[rows[:,0]].ravel()
    meridian_index=np.repeat(np.arange(len(samples)),len(fractions))[base_vertex]
    return points,tets,base_vertex,inner,outer,top,fixed,meridian_index


def _integrated_normal_load(points,faces):
    xyz=points[faces]
    area=.5*np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    result=np.zeros_like(points)
    for i in range(3):np.add.at(result,faces[:,i],area/3.)
    return result


def _stationary_surface_constraints(points,faces,radial_group):
    """Exact P1 weak u.n=0 on the reference graph, normalized to m/s."""
    groups=radial_group[faces]
    count=int(np.max(groups))+1
    xyz=points[faces]
    area=.5*np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    scalar_area=np.linalg.norm(area,axis=1)
    rows,cols,values=[],[],[]
    dual=np.zeros(count)
    for i in range(3):
        np.add.at(dual,groups[:,i],scalar_area/3.)
        for j in range(3):
            weight=(2. if i==j else 1.)/12.
            for axis in range(3):
                rows.append(groups[:,i]);cols.append(3*faces[:,j]+axis);values.append(weight*area[:,axis])
    matrix=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
        shape=(count,3*len(points))).tocsr()
    if np.any(dual<=0.):raise RuntimeError("Reference graph has a missing normal-trace test")
    return (sparse.diags(1./dual)@matrix).tocsr()


def measure_local_response(radius_m,height_m,viscosity_pa_s,sectors,*,
        vertical_elements=8,radial_subdivisions=2):
    r,h=np.asarray(radius_m,float),np.asarray(height_m,float)
    mu=float(viscosity_pa_s)
    if (r.ndim!=1 or len(r)<2 or h.shape!=r.shape or np.any(np.diff(r)<=0.)
            or np.any(r<=0.) or np.any(h<=0.) or not np.all(np.isfinite(r+h))
            or not math.isfinite(mu) or mu<=0. or sectors<8
            or vertical_elements<2 or radial_subdivisions<1):
        raise ValueError("Local PR35 response needs a positive, ordered actual film graph")
    points,tets,labels,inner,outer,top,fixed,radial_group=_strip_mesh(
        r,h,int(sectors),int(vertical_elements),int(radial_subdivisions))
    inner_load=_integrated_normal_load(points,inner)
    outer_load=_integrated_normal_load(points,outer)
    constraints=_stationary_surface_constraints(points,top,radial_group)
    force=-outer_load  # physical p_outer - p_inner = 1 Pa, only a unit test load
    zero=np.zeros_like(points)
    fixed_mask=np.zeros(len(points),bool)
    fixed_mask[fixed]=True
    velocity,projection,_=_labelled_auxiliary_stokes(
        points=points,tets=tets,velocities_m_s=zero,external_forces_n=force,
        masses_kg=np.ones(len(points)),viscosity_pa_s=mu,viscous_form="symmetric_gradient",
        dt_s=1.,inertia_weight=0.,constrained_vertices=fixed_mask,
        enforce_exact_axisymmetry=True,axisymmetric_geometric_vertex_groups=labels,
        linear_velocity_constraints=constraints,linear_velocity_constraint_rhs_m_s=np.zeros(constraints.shape[0]),
        pressure_stabilization_method="mini",pressure_relative_regularization=1e-12,
        symmetric_equilibration_steps=4,linear_residual_refinement_steps=4)
    q_in=float(np.sum(inner_load*velocity));q_out=float(np.sum(outer_load*velocity))
    q=-q_out
    if not math.isfinite(q) or q<=0.:raise RuntimeError("PR35 reference channel lost positive conductance")
    valid,volume,gradient=_tet_shape_gradients(points,tets)
    if not np.all(valid) or np.any(volume<=0.):raise RuntimeError("Invalid reference tetrahedra")
    grad_u=np.einsum("tia,tib->tab",velocity[tets],gradient)
    strain=.5*(grad_u+grad_u.transpose(0,2,1))
    energy=2.*mu*volume*np.sum(strain**2,axis=(1,2))
    bubble=tetra_mini_bubble_velocity(points,tets,projection.pressure_pa,
        viscosity_pa_s=mu,density_kg_m3=0.,dt_s=1.,viscous_form="symmetric_gradient")
    data=_mini_bubble_momentum_data(points,tets,previous_vertex_velocity_m_s=zero,
        previous_bubble_velocity_m_s=None,body_force_density_n_m3=None,
        viscosity_pa_s=mu,inertia_density_kg_m3=0.,dt_s=1.,viscous_form="symmetric_gradient")
    energy+=np.einsum("ta,tab,tb->t",bubble,data.bubble_momentum_n_s_m,bubble)
    radial=np.linalg.norm(points[tets][:,:,:2],axis=2).mean(axis=1)
    edge=np.searchsorted(r,radial,side="right")-1
    if np.any(edge<0) or np.any(edge>=len(r)-1):raise RuntimeError("Reference dissipation left its actual film interval")
    dissipation=np.bincount(edge,weights=energy,minlength=len(r)-1)
    if np.any(~np.isfinite(dissipation)) or np.any(dissipation<=0.):
        raise RuntimeError("PR35 local resistance must be positive; no clipping is permitted")
    power_error=abs(float(dissipation.sum())-q)/q
    flux_error=abs(q_in+q_out)/q
    normal_error=float(np.max(abs(constraints@velocity.ravel())))/max(float(np.max(np.linalg.norm(velocity,axis=1))),1e-300)
    if max(power_error,flux_error,normal_error)>1e-7:
        raise RuntimeError(f"Local PR35 response failed independent power/flux/normal checks: {power_error}, {flux_error}, {normal_error}")
    return LocalResponse(q*q/dissipation,q,dissipation,power_error,flux_error,normal_error,len(points),len(tets))


def apply_local_response(closure,*,vertical_elements=8,radial_subdivisions=2):
    split=interior_minimum(closure.height)
    diagnostics=dict(local_pr35_flow_active=0.,local_pr35_flow_changed_edge_count=0.,
        local_pr35_flow_reference_vertical_elements=float(vertical_elements),
        local_pr35_flow_reference_radial_subdivisions=float(radial_subdivisions),
        local_pr35_flow_reference_viscous_form_code=1.)
    closure.local_pr35_conductance=closure.conductance.copy()
    if split>0:
        r,h=closure.radius[:split+1],closure.height[:split+1]
        key=hashlib.sha256(r.tobytes()+h.tobytes()
            +np.asarray((closure.config.viscosity_pa_s,closure.state.rings.shape[1],
                vertical_elements,radial_subdivisions),float).tobytes()).hexdigest()
        cache=getattr(closure.state,"case153_local_pr35_response_cache",None)
        if cache is None or cache[0]!=key:
            response=measure_local_response(r,h,closure.config.viscosity_pa_s,
                closure.state.rings.shape[1],vertical_elements=vertical_elements,
                radial_subdivisions=radial_subdivisions)
            closure.state.case153_local_pr35_response_cache=(key,response)
        else:response=cache[1]
        closure.conductance[:split]=response.conductance_m3_pa_s
        closure.local_pr35_conductance=closure.conductance.copy()
        unit=reynolds_conductance(r,h,closure.config.viscosity_pa_s,closure.polygon_factor)
        ratio=response.conductance_m3_pa_s/unit
        diagnostics.update(local_pr35_flow_active=1.,local_pr35_flow_changed_edge_count=float(split),
            local_pr35_flow_reference_flux_m3_s=response.flux_m3_s,
            local_pr35_flow_conductance_relative_to_unit_min=float(np.min(ratio)),
            local_pr35_flow_conductance_relative_to_unit_max=float(np.max(ratio)),
            local_pr35_flow_reference_power_relative_error=response.power_relative_error,
            local_pr35_flow_reference_boundary_flux_relative_error=response.boundary_flux_relative_error,
            local_pr35_flow_reference_normal_relative_error=response.surface_constraint_relative_error,
            local_pr35_flow_reference_node_count=float(response.node_count),
            local_pr35_flow_reference_tetra_count=float(response.tetra_count))
    closure.diagnostics.update(diagnostics)
    return diagnostics
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_local_pr35_flow'] = 10886

# ========================================================================
# Inline source: _case153_standalone.onepoint_reynolds_gain
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_reynolds_gain'] = r'''"""Explicit film mobility choices, independent of geometry or force updates.

The Case171 choice ports ONLY the calibrated wet-endpoint Reynolds response
for h0=0.3 mm. It does not port that case's LP residual, profile constructor,
intermediate-height corrections, or resolved-film interpolation. The unit
choice reproduces the previous one-point G=1 calculation.
"""

from __future__ import annotations

import math


CASE171_LONG_TIME_GAIN = 0.663
GAIN_MODELS = ("unit", "case171-endpoint", "case171-all-height")
CASE171_RESPONSE_SOURCE = (
    "Case171_final_validated_release/code/operator/"
    "step02_orchestrate_coupled_bridge_film_state_updates.py"
)


def reynolds_gain_identity(model, config):
    if model not in GAIN_MODELS:
        raise ValueError("Unknown Reynolds mobility model: " + str(model))
    if model == "case171-all-height":
        from .onepoint_all_height_gain import reynolds_gain_identity as all_height_identity
        return all_height_identity(model, config)
    identity = dict(model=model, fitted=model != "unit", long_time_gain=1.,
                    geometry_reconstruction=False, is_flux_or_speed_cap=False)
    if model == "unit":
        return identity
    gamma = float(config.surface_tension_n_m)
    density = float(config.density_kg_m3)
    gravity = float(config.gravity_m_s2)
    viscosity = float(config.viscosity_pa_s)
    sphere = float(config.sphere_radius_mm) * 1e-3
    substrate = float(config.substrate_radius_mm) * 1e-3
    h0 = float(config.initial_film_thickness_um) * 1e-6
    if not all(math.isfinite(v) and v > 0 for v in
               (gamma, density, gravity, viscosity, sphere, substrate, h0)):
        raise ValueError("Case171 endpoint response requires positive finite material/geometry inputs")
    capillary_length = math.sqrt(gamma / (density * gravity))
    critical_height = 4 * sphere * (capillary_length / substrate)**2
    # Only this fully wet endpoint has been requested and compared here.
    # Reject other branches rather than inventing a clipped connectivity.
    if not math.isclose(h0, 300e-6, rel_tol=0., abs_tol=1e-12) or h0 < critical_height:
        raise ValueError("Case171 endpoint port is restricted to the requested fully connected h0=0.3 mm branch")
    span, arms, gain = 4., 2., CASE171_LONG_TIME_GAIN
    critical_time = 6 * viscosity * capillary_length**4 / (gamma * critical_height**3)
    response_time = span * critical_time * (1 - (1 - gain) / (span + arms))
    identity.update(
        long_time_gain=gain, fast_amplitude=span * gain,
        slow_amplitude=1 + (1 - gain) * 3 / (span + arms + 1),
        fast_time_s=response_time, slow_time_s=(span + arms) * response_time,
        source=CASE171_RESPONSE_SOURCE, critical_height_m=critical_height,
        endpoint_coordinate=1., experimental_evolution_used=False,
    )
    return identity


def reynolds_mobility_gain(model, config, time_s):
    if model == "case171-all-height":
        from .onepoint_all_height_gain import reynolds_mobility_gain as all_height_gain
        return all_height_gain(model, config, time_s)
    elapsed = float(time_s)
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Reynolds gain assembly time must be nonnegative and finite")
    response = reynolds_gain_identity(model, config)
    if model == "unit":
        return 1.
    gain = (response["long_time_gain"]
            + response["fast_amplitude"] * math.exp(-elapsed / response["fast_time_s"])
            - response["slow_amplitude"] * math.exp(-elapsed / response["slow_time_s"]))
    if not math.isfinite(gain) or gain <= 0:
        raise RuntimeError("Case171 endpoint response lost positivity; no gain clipping is allowed")
    return gain
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_reynolds_gain'] = 11152

# ========================================================================
# Inline source: _case153_standalone.onepoint_all_height_gain
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_all_height_gain'] = r'''"""Explicit film mobility choices, independent of geometry or force updates.

The historical case171-endpoint choice ports ONLY the calibrated wet-endpoint
response for h0=0.3 mm. The case171-all-height choice ports the complete scalar
mobility response, including finite-size, critical-onset, dry/interior and
causal far/tail coordinates, with one shared G_infinity=0.663. Neither choice
ports Case171's LP residual, C2 profile constructor, or accepted geometry.
The unit choice reproduces the previous one-point G=1 calculation.
"""

from __future__ import annotations

import math


CASE171_LONG_TIME_GAIN = 0.663
GAIN_MODELS = ("unit", "case171-endpoint", "case171-all-height")
CASE171_RESPONSE_SOURCE = (
    "Case171_final_validated_release/code/operator/"
    "step02_orchestrate_coupled_bridge_film_state_updates.py"
)
CASE171_CONSTITUTIVE_SOURCE = (
    "Case171_final_validated_release/code/operator/"
    "step07_provide_shared_all_height_constitutive_model.py"
)
CASE171_LAUNCH_SOURCE = (
    "Case171_final_validated_release/code/operator/"
    "step01_launch_independent_coupled_bridge_film_solver.py"
)


def _unit_coordinate(value):
    """Saturate a topology/response coordinate, never a physical state."""
    if not math.isfinite(value):
        raise ValueError("Case171 topology coordinate must be finite")
    return min(max(float(value), 0.), 1.)


def _smoothstep(value):
    x = _unit_coordinate(value)
    return x**2 * (3. - 2.*x)


def _smootherstep(value):
    x = _unit_coordinate(value)
    return 10.*x**3 - 15.*x**4 + 6.*x**5


def _all_height_identity(config):
    """Case171 scalar response parameters, without any geometry owner."""
    gamma = float(config.surface_tension_n_m)
    density = float(config.density_kg_m3)
    gravity = float(config.gravity_m_s2)
    viscosity = float(config.viscosity_pa_s)
    sphere = float(config.sphere_radius_mm)*1e-3
    substrate = float(config.substrate_radius_mm)*1e-3
    h0 = float(config.initial_film_thickness_um)*1e-6
    if not all(math.isfinite(v) and v > 0. for v in
               (gamma, density, gravity, viscosity, sphere, substrate, h0)):
        raise ValueError("Case171 all-height response requires positive finite material/geometry inputs")
    span, arms, gain = 4., 2., CASE171_LONG_TIME_GAIN
    order = span*arms
    capillary_length = math.sqrt(gamma/(density*gravity))
    critical_height = 4.*sphere*(capillary_length/substrate)**2
    critical_time = 6.*viscosity*capillary_length**4/(gamma*critical_height**3)
    response_time = span*critical_time*(1. - (1. - gain)/(span + arms))
    lower, peak_height = critical_height/arms, (5./8.)*critical_height
    connectivity = _smoothstep((h0 - lower)/(critical_height - lower))
    peak_connectivity = _smoothstep((peak_height - lower)/(critical_height - lower))
    concentration = span*capillary_length/peak_height
    if connectivity == 0. or connectivity == 1.:
        onset_activity = 0.
    else:
        onset_activity = math.exp(
            concentration*peak_connectivity*math.log(connectivity/peak_connectivity)
            + concentration*(1. - peak_connectivity)
            * math.log((1. - connectivity)/(1. - peak_connectivity)))
    transfer_activity = 0.
    if lower < h0 < peak_height:
        coordinate = (h0 - lower)/(peak_height - lower)
        transfer_activity = (_smootherstep(span*coordinate)
                             * _smootherstep(span*(1. - coordinate)))
    return dict(
        model="case171-all-height", fitted=True, long_time_gain=gain,
        calibrated_coefficients={"endpoint_mobility_long_time_gain": gain},
        calibrated_coefficient_count=1, shared_coefficient_across_all_h0=True,
        geometry_reconstruction=False, is_flux_or_speed_cap=False,
        full_case171_scalar_mobility_response=True,
        case171_pressure_inventory_or_profile_constructor_used=False,
        topology_coordinate_saturation_is_not_physical_height_or_speed_clipping=True,
        source=CASE171_RESPONSE_SOURCE, constitutive_source=CASE171_CONSTITUTIVE_SOURCE,
        topology_source=CASE171_LAUNCH_SOURCE, experimental_evolution_used=False,
        critical_height_m=critical_height, capillary_length_m=capillary_length,
        initial_film_height_m=h0, capillary_diffusivity_m4_s=gamma*h0**3/(3.*viscosity),
        connectivity=connectivity, critical_onset_activity=onset_activity,
        resolved_transfer_activity=transfer_activity, endpoint_order=order,
        fast_amplitude=span*gain, slow_amplitude=1. + (1. - gain)*3./(span + arms + 1.),
        fast_time_s=response_time, slow_time_s=(span + arms)*response_time,
        dry_fast_amplitude=gain + 1./(span + 1.), dry_slow_amplitude=gain*3./order,
        dry_fast_time_s=response_time/span, dry_slow_time_s=arms*response_time,
        interior_gain=1. + (1. - gain)/arms,
        wet_interior_overlap_amplitude=span*(span + 1.),
        wet_interior_long_time_amplitude=order,
        dry_interior_long_time_amplitude=order*(span + 1.),
        wet_outer_tail_amplitude=arms*order*(span + 1.),
        critical_onset_long_time_gain=1./(span + 1.),
    )


def reynolds_gain_identity(model, config):
    if model not in GAIN_MODELS:
        raise ValueError("Unknown Reynolds mobility model: " + str(model))
    if model == "case171-all-height":
        return _all_height_identity(config)
    identity = dict(model=model, fitted=model != "unit", long_time_gain=1.,
                    geometry_reconstruction=False, is_flux_or_speed_cap=False)
    if model == "unit":
        return identity
    gamma = float(config.surface_tension_n_m)
    density = float(config.density_kg_m3)
    gravity = float(config.gravity_m_s2)
    viscosity = float(config.viscosity_pa_s)
    sphere = float(config.sphere_radius_mm) * 1e-3
    substrate = float(config.substrate_radius_mm) * 1e-3
    h0 = float(config.initial_film_thickness_um) * 1e-6
    if not all(math.isfinite(v) and v > 0 for v in
               (gamma, density, gravity, viscosity, sphere, substrate, h0)):
        raise ValueError("Case171 endpoint response requires positive finite material/geometry inputs")
    capillary_length = math.sqrt(gamma / (density * gravity))
    critical_height = 4 * sphere * (capillary_length / substrate)**2
    # Only this fully wet endpoint has been requested and compared here.
    # Reject other branches rather than inventing a clipped connectivity.
    if not math.isclose(h0, 300e-6, rel_tol=0., abs_tol=1e-12) or h0 < critical_height:
        raise ValueError("Case171 endpoint port is restricted to the requested fully connected h0=0.3 mm branch")
    span, arms, gain = 4., 2., CASE171_LONG_TIME_GAIN
    critical_time = 6 * viscosity * capillary_length**4 / (gamma * critical_height**3)
    response_time = span * critical_time * (1 - (1 - gain) / (span + arms))
    identity.update(
        long_time_gain=gain, fast_amplitude=span * gain,
        slow_amplitude=1 + (1 - gain) * 3 / (span + arms + 1),
        fast_time_s=response_time, slow_time_s=(span + arms) * response_time,
        source=CASE171_RESPONSE_SOURCE, critical_height_m=critical_height,
        endpoint_coordinate=1., experimental_evolution_used=False,
    )
    return identity


def reynolds_mobility_response(model, config, time_s):
    """Return the solver-used scalar gain and its auditable response coordinates."""
    elapsed = float(time_s)
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Reynolds gain assembly time must be nonnegative and finite")
    response = reynolds_gain_identity(model, config)
    if model == "unit":
        return dict(mobility_gain=1.)
    gain = (response["long_time_gain"]
            + response["fast_amplitude"] * math.exp(-elapsed / response["fast_time_s"])
            - response["slow_amplitude"] * math.exp(-elapsed / response["slow_time_s"]))
    if not math.isfinite(gain) or gain <= 0:
        raise RuntimeError("Case171 endpoint response lost positivity; no gain clipping is allowed")
    if model == "case171-endpoint":
        return dict(mobility_gain=gain)
    # This is the scalar block of Case171's pressure-film advance, not its
    # pressure/inventory profile reconstruction. Its coordinates saturate
    # at declared topology endpoints; no physical height/flux/speed is clipped.
    r = response
    c, onset, order = r["connectivity"], r["critical_onset_activity"], r["endpoint_order"]
    wet, dry = c**order, (1. - c)**order
    endpoint = (1. - onset)*(wet + dry)
    interior = (1. - onset)*max(1. - wet - dry, 0.)
    disturbance_length = (r["capillary_diffusivity_m4_s"]*elapsed)**.25
    lc = r["capillary_length_m"]
    far = _smoothstep((disturbance_length - 2.*lc)/(1.5*lc))
    tail = _smoothstep((disturbance_length - 3.5*lc)/(.5*lc))
    effective_interior = (
        r["interior_gain"] + r["wet_interior_overlap_amplitude"]*wet
        + r["wet_interior_long_time_amplitude"]*c**(.5*order)*far**2
        + r["dry_interior_long_time_amplitude"]*dry*far**2
        + r["wet_outer_tail_amplitude"]*c**(.5*order)*tail**2)
    dry_correction = (r["dry_fast_amplitude"]*math.exp(-elapsed/r["dry_fast_time_s"])
                      - r["dry_slow_amplitude"]*math.exp(-elapsed/r["dry_slow_time_s"]))
    baseline = (1. + endpoint*(gain - 1.) + interior*(effective_interior - 1.)
                + (1. - onset)*dry*dry_correction)
    baseline *= 1. - onset*(1. - r["critical_onset_long_time_gain"])*far
    if not math.isfinite(baseline) or baseline <= 0.:
        raise RuntimeError("Case171 all-height mobility lost positivity; no gain clipping is allowed")
    transfer = r["resolved_transfer_activity"]
    eps = 2.220446049250313e-16
    if transfer <= eps:
        effective_gain = baseline
    elif transfer >= 1. - eps:
        effective_gain = 1.
    else:
        effective_gain = math.exp((1. - transfer)*math.log(baseline))
    return dict(mobility_gain=effective_gain, endpoint_gain=gain,
                dry_endpoint_correction=dry_correction, baseline_gain=baseline,
                effective_interior_gain=effective_interior, connectivity=c,
                critical_onset_activity=onset, resolved_transfer_activity=transfer,
                far_domain_development=far, outer_tail_domain_development=tail)


def reynolds_mobility_gain(model, config, time_s):
    return reynolds_mobility_response(model, config, time_s)["mobility_gain"]
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_all_height_gain'] = 11234

# ========================================================================
# Inline source: _case153_standalone.onepoint_bridge_ale
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_bridge_ale'] = r'''"""Conservative computational bridge-grid redistribution, never YL fitting."""

from __future__ import annotations

import math
import numpy as np


def _curve_representation_error(old_curve, new_curve):
    a, edge = new_curve[:-1], np.diff(new_curve, axis=0)
    weight = np.einsum("ij,ij->i", edge, edge)
    difference = old_curve[:, None, :] - a[None, :, :]
    fraction = np.clip(np.einsum("kij,ij->ki", difference, edge) / weight[None, :], 0., 1.)
    distance = np.linalg.norm(difference - fraction[:, :, None] * edge[None, :, :], axis=2)
    return float(np.max(np.min(distance, axis=1)))


def _signed_polygon_volume_mode_derivative(radius, mode, sectors):
    """Exact P1 boundary-volume sensitivity to a vertical interior mode.

    Radii and both endpoints are fixed. Revolved piecewise-linear boundary
    volume is linear in height, so no perturbed (possibly intersecting) mesh
    is required to differentiate it. Inward segments retain their signs.
    """
    r = np.asarray(radius, float)
    b = np.asarray(mode, float)
    terms = np.diff(r) * ((2*r[:-1] + r[1:])*b[:-1]
                          + (r[:-1] + 2*r[1:])*b[1:])
    return float(sectors * math.sin(2*math.pi/sectors) / 6
                 * math.fsum(map(float, terms)) * 1e9)


def _local_crowded_target(old_curve, arc, tolerance):
    """Move one crowded interior knot instead of disturbing every corner.

    Each knot can move towards the midpoint of its two arc neighbours. Only
    on-curve samples with the unchanged shape bound and minimum-edge
    improvement are candidates. This is a smaller-support grid operation,
    not a physical shape reconstruction or an error-tolerance relaxation.
    """
    old_min = float(np.min(np.linalg.norm(np.diff(old_curve, axis=0), axis=1)))
    candidates = []
    for knot in range(1, len(arc) - 1):
        desired = 0.5 * (arc[knot - 1] + arc[knot + 1])
        fraction = 1.0
        while fraction >= np.finfo(float).eps:
            target = arc.copy()
            target[knot] += fraction * (desired - arc[knot])
            curve = np.column_stack((np.interp(target, arc, old_curve[:, 0]),
                                     np.interp(target, arc, old_curve[:, 1])))
            minimum = float(np.min(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
            error = _curve_representation_error(old_curve, curve)
            if minimum > 1.1 * old_min and error <= tolerance:
                candidates.append((minimum, -error, target))
                break
            fraction *= 0.5
    if not candidates:
        raise RuntimeError("One-point bridge ALE requires spatial refinement: no error-bounded knot redistribution")
    return max(candidates, key=lambda item: item[:2])[2]


def _backtracked_target(old_curve, arc, tolerance):
    """Make a partial grid redistribution under the existing shape bound.

    A full-grid move can discard a resolved corner while a smaller move still
    relieves the crowded edge. Backtracking changes only computational knot
    locations on the computed P1 curve, not the tolerance, number of nodes,
    physical contact/junction coordinates, or force laws. The same 10 percent
    minimum-edge improvement test as the original knot fallback is retained.
    """
    s = np.linspace(0.0, 1.0, len(arc))
    desired = arc[-1] * 0.5 * (1.0 - np.cos(math.pi * s))
    old_min = float(np.min(np.linalg.norm(np.diff(old_curve, axis=0), axis=1)))
    fraction = 0.5
    while fraction >= np.finfo(float).eps:
        target = arc + fraction * (desired - arc)
        target[[0, -1]] = arc[[0, -1]]
        curve = np.column_stack((np.interp(target, arc, old_curve[:, 0]),
                                 np.interp(target, arc, old_curve[:, 1])))
        minimum = float(np.min(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
        error = _curve_representation_error(old_curve, curve)
        if minimum > 1.1 * old_min and error <= tolerance:
            return target
        fraction *= 0.5
    return _local_crowded_target(old_curve, arc, tolerance)


def _knot_preserving_target(old_curve, arc, tolerance):
    """Move only a removable crowded knot; retain the resolved corners.

    Replacing all knots by a Chebyshev grid can discard a genuine corner
    even when only one short, almost straight edge needs mesh maintenance.
    Here a low-error knot is moved onto the longest existing edge instead.
    All new samples remain on the already computed P1 curve. Neither endpoint
    moves, the number of nodes is unchanged, and the original error bound is
    enforced on the complete new curve rather than relaxed.
    """
    old_min = float(np.min(np.linalg.norm(np.diff(old_curve, axis=0), axis=1)))
    candidates = []
    for removed in range(1, len(arc) - 1):
        retained = np.delete(arc, removed)
        gaps = np.diff(retained)
        for longest in np.argsort(gaps)[::-1][:2]:
            target = np.sort(np.r_[retained, .5 * (retained[longest] + retained[longest + 1])])
            curve = np.column_stack((np.interp(target, arc, old_curve[:, 0]),
                                     np.interp(target, arc, old_curve[:, 1])))
            minimum = float(np.min(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
            error = _curve_representation_error(old_curve, curve)
            if minimum > 1.1 * old_min and error <= tolerance:
                candidates.append((minimum, -error, target))
    if not candidates:
        return _backtracked_target(old_curve, arc, tolerance)
    return max(candidates, key=lambda item: item[:2])[2]


def redistribute_bridge_before_force_assembly(state, ring_region, config) -> dict[str, float]:
    """Redistribute crowded *interior* grid nodes on the current P1 curve.

    The CL and shared film junction retain their coordinates and identities.
    Sampling a P1 curve onto another P1 grid changes its chord quadrature; a
    minimum-support volume correction accounts for that discretization error.
    Its size is bounded by the measured curve representation error. This is
    an ALE remap before assembly, not an extra force or post-solve motion.
    """

    rows = np.flatnonzero(np.asarray(ring_region) == 0)
    rings = np.asarray(state.rings, dtype=int)
    surface = np.asarray(state.surface_points(), dtype=float).copy()
    ids = rings[rows]
    rb = np.mean(np.linalg.norm(surface[ids, :2], axis=2), axis=1)
    hb = np.mean(surface[ids, 2], axis=1)
    old_curve = np.column_stack((rb, hb))
    lengths = np.linalg.norm(np.diff(old_curve, axis=0), axis=1)
    total_length = float(np.sum(lengths))
    diagnostic = {
        "case153_onepoint_bridge_ale_active": 0.0,
        "case153_onepoint_bridge_ale_volume_residual_ul": 0.0,
        "case153_onepoint_bridge_ale_endpoint_residual_m": 0.0,
        "case153_onepoint_bridge_ale_curve_error_m": 0.0,
        "case153_onepoint_bridge_ale_normal_volume_correction_m": 0.0,
        "case153_onepoint_bridge_ale_signed_volume_derivative_ul_m": 0.0,
        "case153_onepoint_bridge_ale_subtolerance_volume_correction_omitted": 0.0,
        "case153_onepoint_bridge_ale_exact_volume_derivative_fallback": 0.0,
        "case153_onepoint_bridge_ale_deferred_under_shape_bound": 0.0,
        "case153_onepoint_bridge_ale_deferred_under_volume_bound": 0.0,
        "case153_onepoint_bridge_ale_minimum_current_edge_m": float(np.min(lengths)),
    }
    if total_length <= 0.0 or np.any(lengths <= 0.0):
        raise RuntimeError("One-point bridge has a collapsed computed edge")
    if float(np.min(lengths)) >= 0.25 * total_length / len(lengths):
        return diagnostic
    arc = np.r_[0.0, np.cumsum(lengths)]
    s = np.linspace(0.0, 1.0, len(rows))
    target = total_length * 0.5 * (1.0 - np.cos(math.pi * s))
    nr, nz = np.interp(target, arc, rb), np.interp(target, arc, hb)
    remapped_curve = np.column_stack((nr, nz))
    # Independent Hausdorff-side estimate: discarded old knots versus the
    # newly sampled piecewise-linear segments. New samples lie on old edges.
    curve_error = _curve_representation_error(old_curve, remapped_curve)
    spatial_tolerance = 0.02 * float(config.initial_film_thickness_um) * 1.0e-6
    if curve_error > spatial_tolerance:
        try:
            target = _knot_preserving_target(old_curve, arc, spatial_tolerance)
        except RuntimeError as error:
            if str(error) != "One-point bridge ALE requires spatial refinement: no error-bounded knot redistribution":
                raise
            # Crowding is a soft maintenance trigger, not physical mesh
            # invalidity. Curvature can require two short neighbouring edges;
            # equidistributing them needlessly discards a resolved corner.
            # Retaining a valid current mesh changes no coordinate, velocity,
            # shape or volume. Do not accept a bad remap, relax its shape bound,
            # or retry the identical maintenance failure with a smaller dt.
            from .tetra_free_surface_core import mesh_quality
            quality = mesh_quality(state.nodes, state.tets)
            if (not np.all(np.isfinite(state.nodes))
                    or quality["negative_volume_count"] != 0.0
                    or quality["min_volume_m3"] <= 0.0):
                raise RuntimeError("One-point bridge ALE cannot defer maintenance on an invalid mesh") from error
            diagnostic["case153_onepoint_bridge_ale_deferred_under_shape_bound"] = 1.0
            return diagnostic
        nr, nz = np.interp(target, arc, rb), np.interp(target, arc, hb)
        remapped_curve = np.column_stack((nr, nz))
        curve_error = _curve_representation_error(old_curve, remapped_curve)
    candidate = surface.copy()
    angle = np.arctan2(surface[ids, 1], surface[ids, 0])
    candidate[ids, 0] = nr[:, None] * np.cos(angle)
    candidate[ids, 1] = nr[:, None] * np.sin(angle)
    candidate[ids, 2] = nz[:, None]
    candidate[ids[[0, -1]]] = surface[ids[[0, -1]]]
    old_nodes = state.nodes.copy()
    old_velocity = state.velocities.copy()
    old_bottom = state.bottom_reference.copy()
    old_tets = state.tets.copy()
    old_mesh_metadata = {
        key: getattr(state, key).copy() for key in (
            "meridian_triangles", "meridian_boundary_ids",
            "case153_meridian_meshing_diagnostics") if hasattr(state, key)
    }
    volume_before = float(state.volume_ul())
    accepted = False
    try:
        state.set_surface_points(candidate)
        volume_after_sampling = float(state.volume_ul())
        bubble = np.sin(math.pi * s)**2
        bubble[[0, -1]] = 0.0
        probe = candidate.copy()
        probe[ids, 2] += 1.0e-7 * bubble[:, None]
        exact_derivative_fallback = 0.0
        try:
            state.set_surface_points(probe)
        except (RuntimeError, ValueError):
            # The fictitious finite-difference probe can cross a nearby solid
            # boundary even though the sampled and final curves are valid.
            # Restore the valid curve and use its exact linear sensitivity;
            # no failed probe is accepted and no boundary is moved to fit it.
            state.set_surface_points(candidate)
            derivative = _signed_polygon_volume_mode_derivative(nr, bubble, ids.shape[1])
            exact_derivative_fallback = 1.0
        else:
            derivative = (float(state.volume_ul()) - volume_after_sampling) / 1.0e-7
        # On an inward-turning free boundary, a positive z perturbation
        # enlarges the air notch and *decreases* liquid volume. Its negative
        # signed sensitivity is legitimate, not a collapsed support. Only a
        # zero/unresolved sensitivity prevents a conservative correction.
        derivative_resolution = np.finfo(float).eps * max(abs(volume_before), 1.0) / 1.0e-7
        if not math.isfinite(derivative) or abs(derivative) <= derivative_resolution:
            raise RuntimeError("One-point conservative ALE has no resolved signed volume derivative")
        correction = (volume_before - volume_after_sampling) / derivative
        volume_tolerance = max(1.0e-8, 1.0e-10 * abs(volume_before))
        subtolerance_correction_omitted = 0.0
        if abs(correction) > max(2.0 * curve_error, 1.0e-12):
            if abs(volume_before - volume_after_sampling) <= volume_tolerance:
                # The sampled curve ALREADY meets the unchanged volume audit.
                # A nearly cancelling signed mode can request a larger-than-
                # allowed nanometric correction for this sub-tolerance error.
                # Do not move nodes unnecessarily or relax either error bound.
                correction = 0.0
                subtolerance_correction_omitted = 1.0
            else:
                raise RuntimeError("One-point ALE volume correction exceeds its measured representation error")
        candidate[ids, 2] += correction * bubble[:, None]
        candidate[ids[[0, -1]]] = surface[ids[[0, -1]]]
        state.set_surface_points(candidate)
        volume_residual = float(state.volume_ul()) - volume_before
        if abs(volume_residual) > volume_tolerance:
            raise RuntimeError("One-point bridge ALE did not preserve tetrahedral volume")
        endpoint_residual = float(np.max(np.linalg.norm(
            state.surface_points()[ids[[0, -1]]] - surface[ids[[0, -1]]], axis=2)))
        if endpoint_residual > 1.0e-12:
            raise RuntimeError("One-point bridge ALE moved a contact or shared junction endpoint")
        # Transfer the prior velocity field to the new computational grid.
        # No contact/junction velocity, boundary coordinate, or current-step
        # solved velocity is prescribed by this interpolation.
        for block in range(len(state.nodes) // state.n_surface):
            for sector in range(ids.shape[1]):
                block_ids = block * state.n_surface + ids[:, sector]
                for component in range(3):
                    state.velocities[block_ids, component] = np.interp(
                        target, arc, old_velocity[block_ids, component],
                    )
                state.velocities[block_ids[[0, -1]]] = old_velocity[block_ids[[0, -1]]]
        state.velocities[:state.n_surface] = 0.0
        accepted = True
        diagnostic.update({
            "case153_onepoint_bridge_ale_active": 1.0,
            "case153_onepoint_bridge_ale_volume_residual_ul": volume_residual,
            "case153_onepoint_bridge_ale_endpoint_residual_m": endpoint_residual,
            "case153_onepoint_bridge_ale_curve_error_m": curve_error,
            "case153_onepoint_bridge_ale_normal_volume_correction_m": correction,
            "case153_onepoint_bridge_ale_signed_volume_derivative_ul_m": derivative,
            "case153_onepoint_bridge_ale_subtolerance_volume_correction_omitted": subtolerance_correction_omitted,
            "case153_onepoint_bridge_ale_exact_volume_derivative_fallback": exact_derivative_fallback,
        })
        return diagnostic
    except RuntimeError as error:
        if str(error) not in (
                "One-point conservative ALE has no resolved signed volume derivative",
                "One-point ALE volume correction exceeds its measured representation error",
                "One-point bridge ALE did not preserve tetrahedral volume"):
            raise
        # This attempt could not conservatively represent the same curve
        # within its existing bounds. Reject the REMAP, not an otherwise
        # valid material state. The finally block restores the exact old
        # geometry and velocity; no large correction or tolerance change is
        # accepted. The ensuing physical PR35 step still has all its gates.
        from .tetra_free_surface_core import mesh_quality
        quality = mesh_quality(old_nodes, old_tets)
        physical_top = state.n_surface + state.rings.ravel()
        if (not np.all(np.isfinite(old_nodes))
                or quality["negative_volume_count"] != 0.0
                or quality["min_volume_m3"] <= 0.0
                or np.setdiff1d(physical_top, np.unique(old_tets)).size):
            raise RuntimeError("One-point bridge ALE cannot defer maintenance on an invalid mesh") from error
        diagnostic["case153_onepoint_bridge_ale_deferred_under_volume_bound"] = 1.0
        return diagnostic
    finally:
        if not accepted:
            state.nodes[:] = old_nodes
            state.velocities[:] = old_velocity
            state.bottom_reference = old_bottom
            state.tets = old_tets
            for key, value in old_mesh_metadata.items():
                setattr(state, key, value)
            if hasattr(state, "_update_fixed_vertices"):
                state._update_fixed_vertices()
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_bridge_ale'] = 11443

# ========================================================================
# Inline source: _case153_standalone.onepoint_fma
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_fma'] = r'''"""Observe the unweighted PR35 F = M a equation in its solved force space.

The active primary kernel solves acceleration and pressure, then constructs
u_new from that solved acceleration. This separate observer recomputes the
velocity-difference acceleration only to check M*a=F; it does not advance motion.
Full lumped mass is retained, with no inertia homotopy.
The numerical capillary linearization is recorded separately from physical
Heron, pressure, Cauchy, gravity and Cox arrays. No observed array moves a node.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from _thinfilmbridge_operators.operators.mesh_dynamics import _exact_axisymmetric_velocity_transform


def audit_force_to_acceleration(state, velocity, masses, physical_force,
                                numerical_force, constrained, tangents,
                                dt_s, tolerance_m, *, mass_matrix=None):
    basis, _ = _exact_axisymmetric_velocity_transform(
        state.nodes, np.repeat(constrained, 3),
        tangent_vertex_directions=tangents, tolerance_m=tolerance_m,
    )
    old = np.asarray(state.velocities, float)
    normalization = np.asarray(basis.power(2).sum(axis=0)).ravel()
    physical_load = np.asarray(basis.T @ physical_force.ravel()).ravel()
    numerical_load = np.asarray(basis.T @ numerical_force.ravel()).ravel()
    load = physical_load + numerical_load
    if mass_matrix is None:
        mass = np.repeat(masses, 3)
        diagonal = np.asarray(basis.power(2).T @ mass).ravel()
        reduced_mass = sparse.diags(diagonal)
        reduced_old_velocity = np.asarray(basis.T @ (mass*old.ravel())).ravel() / diagonal
        force_acceleration = load / diagonal
    else:
        weighted_basis = sparse.kron(mass_matrix, sparse.eye(3), format="csr") @ basis
        reduced_mass = (basis.T @ weighted_basis).tocsc()
        factor = splu(reduced_mass)
        reduced_old_velocity = factor.solve(np.asarray(weighted_basis.T @ old.ravel()).ravel())
        force_acceleration = factor.solve(load)
    projected_old = np.asarray(basis @ reduced_old_velocity).reshape(old.shape)
    acceleration = (np.asarray(velocity, float) - projected_old) / float(dt_s)
    reduced_velocity = np.asarray(basis.T @ velocity.ravel()).ravel() / normalization
    reduced_acceleration = (reduced_velocity - reduced_old_velocity) / float(dt_s)
    residual = reduced_mass @ reduced_acceleration - load
    scale = max(float(np.max(np.abs(physical_load))),
                float(np.max(np.abs(numerical_load))), 1e-30)
    tolerance_n = max(5e-12, 5e-9 * scale)
    maximum = float(np.max(np.abs(residual)))
    if not np.isfinite(maximum) or maximum > tolerance_n:
        raise RuntimeError(f"Unweighted Fma momentum residual {maximum:.6g} N "
                           f"exceeds solver tolerance {tolerance_n:.6g} N")
    contact = state.n_surface + state.rings[0]
    state.case153_fma_snapshot = dict(
        fma_contact_previous_velocity_m_s=projected_old[contact].copy(),
        fma_contact_acceleration_m_s2=acceleration[contact].copy(),
        fma_contact_nodal_mass_row_sum_kg=np.asarray(masses)[contact].copy(),
        fma_contact_numerical_linearization_force_uN=numerical_force[contact] * 1e6,
        fma_generalized_mass_kg=reduced_mass.diagonal(),
        fma_generalized_physical_force_uN=physical_load * 1e6,
        fma_generalized_numerical_linearization_force_uN=numerical_load * 1e6,
        fma_generalized_acceleration_from_force_m_s2=force_acceleration,
        fma_generalized_acceleration_from_velocity_m_s2=reduced_acceleration,
        fma_generalized_previous_velocity_m_s=reduced_old_velocity,
        fma_generalized_solved_velocity_m_s=reduced_velocity,
        fma_generalized_momentum_residual_uN=residual * 1e6,
        fma_momentum_residual_tolerance_uN=np.asarray(tolerance_n * 1e6),
        fma_has_adaptive_inertia_weight=np.asarray(False),
    )
    return dict(
        case153_fma_active=1.,
        fma_momentum_residual_linf_uN=maximum * 1e6,
        fma_momentum_residual_tolerance_uN=tolerance_n * 1e6,
        fma_contact_acceleration_linf_m_s2=float(np.max(np.abs(acceleration[contact]))),
        fma_velocity_integration_residual_linf_m_s=float(np.max(np.abs(
            velocity - (projected_old + float(dt_s) * acceleration)))),
        fma_numerical_linearization_force_linf_uN=float(np.max(np.abs(numerical_force))) * 1e6,
        fma_numerical_nodal_mass_floor_kg=1e-18,
        fma_numerical_nodal_mass_floor_active_count=float(np.count_nonzero(
            np.asarray(masses)[~constrained] <= 1e-18)),
    )
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_fma'] = 11754

# ========================================================================
# Inline source: _case153_standalone.onepoint_full_domain_audit
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_full_domain_audit'] = r'''"""Independent saved-boundary/inventory audit of the single liquid domain."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from .onepoint_reynolds_gain import reynolds_gain_identity, reynolds_mobility_gain
from .onepoint_reynolds_film import reynolds_conductance


def boundary_inventory_ul(surface, rings, wall_rings, axis_id, h0):
    """Integrate the stored P1 physical boundary, independent of tetra sums."""
    ids = np.r_[axis_id, wall_rings[:, 0], rings[:, 0]]
    profile = np.column_stack((np.linalg.norm(surface[ids, :2], axis=1), surface[ids, 2]))
    factor = rings.shape[1] * math.sin(2 * math.pi / rings.shape[1]) / 6
    r0, r1, z0, z1 = profile[:-1, 0], profile[1:, 0], profile[:-1, 1], profile[1:, 1]
    total = factor * np.sum((r1 - r0) * ((2 * r0 + r1) * z0 + (r0 + 2 * r1) * z1)) * 1e9
    bridge = 0.
    for a, b in zip(profile[:-1], profile[1:]):
        x0, y0 = float(a[0]), float(a[1] - h0)
        x1, y1 = float(b[0]), float(b[1] - h0)
        if y0 < 0:
            break
        crossed = y1 < 0
        if crossed:
            x1 = x0 + (x1 - x0) * y0 / (y0 - y1)
            y1 = 0.
        bridge += factor * (x1 - x0) * ((2 * x0 + x1) * y0 + (x0 + 2 * x1) * y1) * 1e9
        if crossed:
            break
    return float(bridge), float(total)


def audit_full_domain_run(output: Path, requested_final_time_s: float):
    output = Path(output)
    summary = json.loads((output / "case153_full_domain_summary.json").read_text())
    config = summary["config"]
    with (output / "case153_real_mesh_evolution_history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    failures = []
    ceiling_enabled = bool(summary.get("cox_angle_ceiling_enabled", True))
    max_uncapped_angle_error = max_assembled_cox_error = max_numerical_reaction = 0.
    if not ceiling_enabled:
        for row in history[1:]:
            if float(row.get("case153_cox_angle_ceiling_enabled", "1")) != 0.:
                failures.append("a no-ceiling step retained upper-angle clipping")
                break
            if float(row.get("case153_cox_angle_active_set", "1")) != 0. or float(row.get("case153_mass_supply_active_set", "1")) != 0.:
                failures.append("a no-ceiling step applied a contact speed-bound reaction")
                break
            if float(row.get("case153_contact_probe_freaction_t_n", "inf")) != 0.:
                failures.append("a no-ceiling step contains a numerical tangential braking force")
                break
    gain_model = summary.get("reynolds_gain_model", "unit")
    gain_config = SimpleNamespace(**config)
    max_gain_error = max_flux_error = 0.
    if summary.get("film_model") == "reynolds":
        gain_identity = reynolds_gain_identity(gain_model, gain_config)
        if gain_model == "unit" and summary.get("reynolds_mobility_gain") != 1.:
            failures.append("Reynolds run did not retain unmodified G=1 mobility")
        if summary.get("case171_profile_reconstruction_used", False):
            failures.append("Case171 geometry/profile reconstruction was used")
        if bool(summary.get("case171_fitted_gain_or_profile_reconstruction_used")) != gain_identity["fitted"]:
            failures.append("Reynolds calibration provenance disagrees with selected mobility model")
        if "reynolds_gain_identity" in summary and summary["reynolds_gain_identity"] != gain_identity:
            failures.append("Reynolds gain parameters disagree with declared Case171 response")
        for row in history[1:]:
            reported_time = float(row["force_assembly_time_s"])
            assembly_time = float(row.get("case153_force_assembly_time_s", reported_time))
            if not math.isclose(assembly_time, reported_time, rel_tol=0., abs_tol=1e-12):
                failures.append("reported assembly time differs from the actual force assembly clock")
                break
            expected_gain = reynolds_mobility_gain(gain_model, gain_config, assembly_time)
            recorded_gain = float(row.get("reynolds_mobility_gain", "inf"))
            if not math.isfinite(recorded_gain):
                failures.append("an accepted step lacks a finite Reynolds mobility gain")
                break
            max_gain_error = max(max_gain_error, abs(recorded_gain - expected_gain))
            if float(row.get("reynolds_film_active", 0.)) != 1.:
                failures.append("an accepted step lacks the coupled Reynolds film model")
                break
            if abs(float(row.get("reynolds_coupled_continuity_residual_linf_m3_s", "inf"))) > 1e-16:
                failures.append("an accepted step failed the Reynolds mixed continuity residual")
                break
            if "reynolds_flux_replacement_net_rate_m3_s" in row:
                if abs(float(row["reynolds_flux_replacement_net_rate_m3_s"])) > 1e-16:
                    failures.append("Reynolds flux-replacement donor/receiver RHS is not conservative")
                    break
                if abs(float(row["reynolds_global_weak_volume_rate_m3_s"])) > 1e-16:
                    failures.append("coupled Reynolds/PR35 velocity has an excessive global volume rate")
                    break
    if not summary.get("fresh_uninterrupted_from_t0"):
        failures.append("run is not recorded as a fresh uninterrupted trajectory")
    h0_m = float(config["initial_film_thickness_um"]) * 1e-6
    if not math.isfinite(h0_m) or h0_m <= 0.:
        failures.append("initial film thickness is not positive and finite")
    film = {}
    for path in (output / "case153_transport_film_states").glob("*.npz"):
        with np.load(path) as d:
            if bool(d["independent_film_height_state"]):
                failures.append("a second independent film-height state exists")
            film[round(float(d["time_s"]), 9)] = (float(d["radius_m"][0]), float(d["height_m"][0]))
    first_total = float(summary["initial_total_physical_volume_ul"])
    max_volume_error = max_boundary_error = max_bridge_error = max_junction_error = 0.
    max_wall_error = 0.
    nonpositive = 0
    mesh_times = []
    shared_topology = True
    free_faces_are_tet_boundary = True
    independent_motion_error = 0.
    for path in sorted((output / "mesh_states").glob("*.npz")):
        with np.load(path) as d:
            t = float(d["time_s"])
            mesh_times.append(t)
            surface, rings, region, faces = d["vertices_m"], d["ring_index"], d["ring_region"], d["faces"]
            junction_row = int(np.flatnonzero(region == 0)[-1])
            if not ceiling_enabled and int(np.count_nonzero(region == 0)) != 8:
                failures.append("no-ceiling comparison changed the eight-ring bridge resolution")
            if len(rings) != int(config["profile_nodes"]) + junction_row:
                shared_topology = False
            junction = rings[junction_row]
            for sector, vertex in enumerate(junction):
                following = junction[(sector + 1) % len(junction)]
                incident = faces[np.any(faces == vertex, axis=1) & np.any(faces == following, axis=1)]
                other = [int(v) for f in incident for v in f if v not in (vertex, following)]
                if len(incident) != 2 or not any(v in rings[junction_row - 1] for v in other) or not any(v in rings[junction_row + 1] for v in other):
                    shared_topology = False
            if round(t, 9) not in film:
                failures.append(f"same-mesh film state missing at {t:g} s")
            else:
                r, h = film[round(t, 9)]
                max_junction_error = max(max_junction_error, float(np.max(np.abs(np.linalg.norm(surface[junction, :2], axis=1) - r))),
                                         float(np.max(np.abs(surface[junction, 2] - h))))
            nodes, cells = d["tetra_vertices_m"], d["tetra_cells"]
            p = nodes[cells]
            signed = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
            nonpositive += int(np.count_nonzero(signed <= 0.))
            total = float(np.sum(signed) * 1e9)
            max_volume_error = max(max_volume_error, abs(total - first_total))
            bridge_geometry, boundary_total = boundary_inventory_ul(surface, rings, d["core_wall_rings"], int(d["core_axis_surface_id"]), h0_m)
            max_boundary_error = max(max_boundary_error, abs(total - boundary_total))
            max_bridge_error = max(max_bridge_error, abs(bridge_geometry - float(d["bridge_volume_ul"])))
            n = len(surface)
            top_faces = []
            for index in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                f = cells[:, index]
                top_faces.append(f[np.all((f >= n) & (f < 2 * n), axis=1)] - n)
            raw = np.concatenate(top_faces)
            raw.sort(axis=1)
            unique, incidence = np.unique(raw, axis=0, return_counts=True)
            tet_boundary = {tuple(map(int, f)) for f in unique[incidence == 1]}
            if not all(tuple(sorted(map(int, f))) in tet_boundary for f in faces):
                free_faces_are_tet_boundary = False
            solid = np.r_[d["core_wall_rings"].ravel(), int(d["core_axis_surface_id"]), rings[0]]
            center = np.asarray((0., 0., (config["sphere_bottom_z_mm"] + config["sphere_radius_mm"]) * 1e-3))
            max_wall_error = max(max_wall_error, float(np.max(np.abs(np.linalg.norm(surface[solid] - center, axis=1) - config["sphere_radius_mm"] * 1e-3))))
            if t > 0.:
                if summary.get("film_model") == "reynolds":
                    reported_time = float(d["force_assembly_time_s"])
                    assembly_time = float(d.get("implicit_force_assembly_time_s", reported_time))
                    if not math.isclose(assembly_time, reported_time, rel_tol=0., abs_tol=1e-12):
                        failures.append(f"saved assembly time differs from force assembly at {t:g} s")
                    expected_gain = reynolds_mobility_gain(gain_model, gain_config, assembly_time)
                    max_gain_error = max(max_gain_error, abs(float(d["reynolds_mobility_gain"]) - expected_gain))
                    factor = rings.shape[1] * math.sin(2 * math.pi / rings.shape[1]) / 2
                    conductance = expected_gain * reynolds_conductance(
                        d["reynolds_force_assembly_radius_m"], d["reynolds_force_assembly_height_m"],
                        config["viscosity_pa_s"], factor)
                    predicted_flux = conductance * np.diff(d["reynolds_solved_pressure_potential_pa"])
                    max_flux_error = max(max_flux_error, float(np.max(np.abs(
                        predicted_flux - d["reynolds_solved_edge_flux_m3_s"]))))
                required = ("integration_dt_s", "force_assembly_contact_xyz_m", "pr35_solved_contact_velocity_m_s",
                            "pr35_named_contact_force_components_n", "predicted_contact_xyz_m")
                if any(key not in d for key in required):
                    failures.append(f"same-step PR35 motion/force provenance missing at {t:g} s")
                else:
                    old = d["force_assembly_contact_xyz_m"]
                    velocity = d["pr35_solved_contact_velocity_m_s"]
                    radius = config["sphere_radius_mm"] * 1e-3
                    old_r = np.linalg.norm(old[:, :2], axis=1)
                    tangents = np.column_stack((old[:, :2] / old_r[:, None] * np.sqrt(1 - (old_r / radius)**2)[:, None], old_r / radius))
                    speed = np.einsum("ij,ij->i", velocity, tangents)
                    angle = np.arcsin(old_r / radius) + float(d["integration_dt_s"]) * speed / radius
                    predicted = np.column_stack((old[:, :2] * (radius * np.sin(angle) / old_r)[:, None],
                                                  config["sphere_bottom_z_mm"] * 1e-3 + radius * (1 - np.cos(angle))))
                    independent_motion_error = max(independent_motion_error,
                        float(np.max(np.linalg.norm(predicted - surface[rings[0]], axis=1))))
                    forces = d["pr35_named_contact_force_components_n"]
                    if forces.shape != (5, rings.shape[1], 3) or not np.all(np.isfinite(forces)):
                        failures.append(f"invalid five physical force arrays at {t:g} s")
                    elif not ceiling_enabled:
                        if bool(d.get("cox_angle_ceiling_enabled", True)):
                            failures.append(f"saved state retains a Cox angle ceiling at {t:g} s")
                        stage_speed = float(d["pr35_cox_stage_tangent_speed_m_s"] if "pr35_cox_stage_tangent_speed_m_s" in d
                                            else d["pr35_implicit_contact_tangent_speed_m_s"])
                        theta = float(d["pr35_assembled_contact_theta_dynamic_rad"])
                        angle_cube = (math.radians(config["contact_angle_deg"])**3
                                      + 9 * config["viscosity_pa_s"] * stage_speed
                                      / config["surface_tension_n_m"]
                                      * math.log(max(config["contact_line_cox_macro_length_m"]
                                                     / config["contact_line_cox_slip_length_m"], 1.)))
                        raw_theta = float(np.cbrt(max(angle_cube, math.radians(
                            config["dynamic_contact_angle_min_deg"])**3)))
                        max_uncapped_angle_error = max(max_uncapped_angle_error, abs(theta - raw_theta))
                        line_lengths = .5 * (np.linalg.norm(old - np.roll(old, 1, axis=0), axis=1)
                                             + np.linalg.norm(np.roll(old, -1, axis=0) - old, axis=1))
                        expected_cox = config["surface_tension_n_m"] * math.cos(theta) * line_lengths[:, None] * tangents
                        max_assembled_cox_error = max(max_assembled_cox_error,
                                                      float(np.max(np.abs(forces[1] - expected_cox))))
                        max_numerical_reaction = max(max_numerical_reaction,
                            float(np.max(np.abs(d["pr35_contact_numerical_reaction_n"]))))

    def maximum(field):
        values = [float(row[field]) for row in history if row.get(field)]
        if any(not math.isfinite(v) for v in values):
            failures.append("nonfinite audit field: " + field)
            return math.inf
        return max(map(abs, values), default=0.)

    displacement = maximum("pr37_contact_displacement_residual_max_m")
    angular_velocity = maximum("case153_velocity_theta_postsolve_linf_m_s")
    force_closure = maximum("case153_contact_probe_force_closure_error_n")
    scaled = sum(float(row["accepted_step_scale"]) != 1. for row in history)
    if not shared_topology:
        failures.append("bridge and film do not share exactly one computational junction ring")
    if not free_faces_are_tet_boundary:
        failures.append("plotted interface is not the actual tetrahedral liquid boundary")
    if max_junction_error > 1e-12 or max_wall_error > 1e-12:
        failures.append("junction or sphere coordinate residual exceeds tolerance")
    if nonpositive:
        failures.append("nonpositive tetrahedra in saved states")
    if max_volume_error > 1e-6 or max_boundary_error > 1e-6 or max_bridge_error > 1e-7:
        failures.append("physical boundary and conservative liquid inventory disagree")
    if scaled or displacement > 2e-9 or independent_motion_error > 2e-9:
        failures.append("accepted contact is not the full solved PR35 displacement")
    if angular_velocity > 1e-10 or force_closure > 1e-11:
        failures.append("solver force/velocity audit exceeds tolerance")
    if max_gain_error > 1e-12 or max_flux_error > 1e-18:
        failures.append("saved Reynolds gain/flux disagrees with the selected same-step constitutive law")
    if not ceiling_enabled and (max_uncapped_angle_error > 5e-12 or max_assembled_cox_error > 1e-15
                                or max_numerical_reaction > 1e-18):
        failures.append("no-ceiling Cox law or zero-reaction audit failed")
    accepted = float(summary["final_time_s"])
    if max(mesh_times, default=-1.) + 1e-9 < accepted:
        failures.append("final accepted mesh is missing")
    reached = bool(summary["completed"] and not summary["terminal_error"] and accepted + 1e-9 >= requested_final_time_s)
    return dict(
        case=summary.get("case", "Case153_Fcox_1point"), requested_final_time_s=requested_final_time_s,
        accepted_final_time_s=accepted, reached_requested_time=reached,
        shared_junction_and_conservation_audits_pass=not failures,
        one_shared_surface_ring=shared_topology,
        free_surface_is_actual_tetra_boundary=free_faces_are_tet_boundary,
        saved_mesh_count=len(mesh_times), nonpositive_saved_tetrahedra=nonpositive,
        max_junction_coordinate_residual_m=max_junction_error,
        max_sphere_wall_residual_m=max_wall_error,
        max_contact_displacement_residual_m=displacement,
        independent_solved_velocity_contact_displacement_residual_m=independent_motion_error,
        postsolve_scaled_displacement_count=scaled,
        independent_closed_tetra_volume_residual_ul=max_volume_error,
        independent_physical_boundary_volume_residual_ul=max_boundary_error,
        independent_geometric_bridge_volume_residual_ul=max_bridge_error,
        five_force_accounting_closure_error_n=force_closure,
        reynolds_gain_model=gain_model,
        reynolds_gain_max_same_step_error=max_gain_error,
        reynolds_flux_max_same_step_error_m3_s=max_flux_error,
        numerical_cox_angle_reaction_reported_separately=True,
        cox_angle_ceiling_enabled=ceiling_enabled,
        uncapped_same_step_angle_error_rad=max_uncapped_angle_error,
        assembled_full_cosine_cox_force_error_n=max_assembled_cox_error,
        maximum_contact_numerical_reaction_component_n=max_numerical_reaction,
        experimental_agreement_not_assumed=True, failures=failures,
    )
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_full_domain_audit'] = 11841

# ========================================================================
# Inline source: _case153_standalone.fast_fix_audit
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.fast_fix_audit'] = r'''"""Independently recompute the declared film law; retain native audit bounds."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import onepoint_full_domain_audit as native
from . import onepoint_local_pr35_flow as local
from .onepoint_reynolds_film import reynolds_conductance
from .onepoint_reynolds_gain import reynolds_mobility_gain


def declared_conductance(radius, height, viscosity, factor, gain, sectors):
    r, h = np.asarray(radius), np.asarray(height)
    result = gain * reynolds_conductance(r, h, viscosity, factor)
    # Recompute trough selection from coordinates, not the recorded split.
    minima = np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] <= h[2:])) + 1
    split = int(minima[np.argmin(h[minima])]) if len(minima) else -1
    response = None
    if split > 0:
        response = local.measure_local_response(r[:split+1], h[:split+1], viscosity,
            sectors, vertical_elements=8, radial_subdivisions=2)
        result[:split] = response.conductance_m3_pa_s / 3.0
        result[split:] *= 1.25
    return result, response


def audit_declared_run(output, requested_final_time_s):
    output = Path(output)
    definition = json.loads((output / "case153_onepoint_definition.json").read_text())
    if (definition.get("film_closure") != "local-r3-outer125"
            or definition.get("explicit_local_resistance_sensitivity_multiplier") != 3.0
            or definition.get("explicit_outer_mobility_sensitivity_multiplier") != 1.25
            or definition.get("fixed_inertia_weight") != 1.0
            or definition.get("primary_viscous_form") != "symmetric_gradient"):
        raise ValueError("Missing or inconsistent declared candidate identity")
    context, errors = {}, []
    original_gain = native.reynolds_mobility_gain

    def record_gain(*args, **kwargs):
        context["gain"] = original_gain(*args, **kwargs)
        return context["gain"]

    def expected_conductance(r, h, mu, factor):
        gain = context["gain"]
        result, response = declared_conductance(r, h, mu, factor, gain,
            int(definition["local_pr35_reference_azimuthal_sectors"]))
        if response is not None:
            errors.append((response.power_relative_error, response.boundary_flux_relative_error,
                           response.surface_constraint_relative_error))
        # The unchanged native audit supplies the outer multiplication by G.
        return result / gain

    with patch.object(native, "reynolds_mobility_gain", record_gain), \
            patch.object(native, "reynolds_conductance", expected_conductance):
        result = native.audit_full_domain_run(output, requested_final_time_s)
    maxima = np.max(errors, axis=0) if errors else np.zeros(3)
    result.update(declared_local_r3_outer125_law_independently_recomputed=True,
        local_pr35_independently_recomputed_saved_state_count=len(errors),
        local_pr35_power_relative_error_max=float(maxima[0]),
        local_pr35_boundary_flux_relative_error_max=float(maxima[1]),
        local_pr35_stationary_normal_relative_error_max=float(maxima[2]),
        original_force_motion_geometry_conservation_tolerances_unchanged=True)
    return result


def audit_saved_film_trials(output):
    output = Path(output)
    definition = json.loads((output / "case153_onepoint_definition.json").read_text())
    config = SimpleNamespace(**definition["config"]) if "config" in definition else SimpleNamespace(
        **json.loads((output / "case153_full_domain_summary.json").read_text())["config"])
    failures, records = [], []
    paths = sorted((output / "mesh_states").glob("*.npz")) + sorted(
        (output / "rejected_force_trials").glob("*.npz"))
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            if "implicit_dt_s" not in d:
                continue
            current = []
            if "fast_fix_closure" not in d:
                failures.append(path.name + ": missing film trial provenance")
                continue
            h0, r0 = d["fast_fix_original_height_m"], d["fast_fix_original_radius_m"]
            minima = np.flatnonzero((h0[1:-1] < h0[:-2]) & (h0[1:-1] <= h0[2:])) + 1
            offset = 0
            if len(minima):
                steep = np.flatnonzero(np.abs(np.diff(h0)[:minima[0]] / np.diff(r0)[:minima[0]]) > 0.2)
                if len(steep):
                    offset = int(steep[-1]) + 1
            if any(not np.array_equal(d[new], d[old][offset:]) for new, old in (
                    ("fast_fix_radius_m", "fast_fix_original_radius_m"),
                    ("fast_fix_height_m", "fast_fix_original_height_m"),
                    ("fast_fix_film_rows", "fast_fix_original_film_rows"))):
                current.append("neck-domain coordinate selection")
            gain = reynolds_mobility_gain(str(d["fast_fix_gain_model"]), config,
                                         float(d["fast_fix_assembly_time_s"]))
            sectors = int(d["fast_fix_sectors"])
            factor = sectors * math.sin(2 * math.pi / sectors) / 2
            expected, response = declared_conductance(d["fast_fix_radius_m"], d["fast_fix_height_m"],
                config.viscosity_pa_s, factor, gain, sectors)
            actual = d["fast_fix_conductance_m3_pa_s"]
            relative = float(np.max(np.abs(actual - expected) / expected))
            flux = expected * np.diff(d["fast_fix_pressure_potential_pa"])
            flux_error = float(np.max(np.abs(flux - d["fast_fix_edge_flux_m3_s"])))
            if relative > 5e-10:
                current.append("declared conductance")
            if flux_error > 1e-18:
                current.append("declared pressure-flux law")
            if float(d["fast_fix_mobility_gain"]) != gain:
                current.append("fitted original gain")
            # Rejected primary snapshots precede the driver's Fma observer.
            # Fixed inertia is additionally sealed in the unchanged primary
            # source and verified by the independent acceleration balance.
            if "fma_has_adaptive_inertia_weight" in d and bool(d["fma_has_adaptive_inertia_weight"]):
                current.append("adaptive primary inertia")
            if str(d["implicit_viscous_form"]) != "symmetric_gradient":
                current.append("primary viscosity form")
            failures.extend(path.name + ": " + failure for failure in current)
            records.append(dict(file=path.name, passed=not current, failures=current,
                conductance_relative_error=relative, pressure_flux_error_m3_s=flux_error,
                auxiliary_recomputed=response is not None))
    return dict(passed=bool(records) and not failures, failures=failures,
                audited_primary_trial_count=len(records), records=records)
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.fast_fix_audit'] = 12124

# ========================================================================
# Inline source: _case153_standalone.blend_policy
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.blend_policy'] = r'''"""Shared dimensionless explicit/implicit force-integration policy.

The weights change time-discrete viscous/capillary terms, never physical mass.
This is a kick-drift IMEX family, not the phase-space theta/midpoint method.
The adapter must supply and disclose its actual rate estimates or bounds.
"""
from __future__ import annotations

import math

METHOD_ID = "imex-kick-drift-quartic-stiffness-v1"


def choose_blend(dt_s, capillary_frequency_s_inv, viscous_rate_s_inv,
                 mode="adaptive", fixed_weight=None):
    """Return one frozen-for-the-step blend and its complete scalar ledger.

    s=hypot(h*Omega_gamma,h*Lambda_mu); b=s**4/(1+s**4).
    theta_mu=beta_gamma=b. No geometry/velocity/experimental data enter here.
    Explicit/implicit/fixed modes are numerical controls of the same family.
    """
    h, omega, rate = map(float, (dt_s, capillary_frequency_s_inv, viscous_rate_s_inv))
    if not math.isfinite(h) or h <= 0:
        raise ValueError("dt_s must be finite and strictly positive")
    if any(not math.isfinite(v) or v < 0 for v in (omega, rate)):
        raise ValueError("Both supplied rates must be finite and nonnegative")
    z_gamma, z_mu = h * omega, h * rate
    s = math.hypot(z_gamma, z_mu)
    if s <= 1:
        q = s ** 4
        adaptive = q / (1 + q)
    else:
        q = (1 / s) ** 4
        adaptive = 1 / (1 + q)
    if mode == "adaptive":
        b = adaptive
    elif mode == "explicit":
        b = 0.0
    elif mode == "implicit":
        b = 1.0
    elif mode == "fixed":
        if fixed_weight is None:
            raise ValueError("fixed mode requires fixed_weight")
        b = float(fixed_weight)
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("fixed_weight must be finite and in [0,1]")
    else:
        raise ValueError("mode must be adaptive, explicit, implicit or fixed")
    return dict(
        blend_method_id=METHOD_ID,
        blend_mode=mode,
        blend_dt_s=h,
        blend_capillary_frequency_s_inv=omega,
        blend_viscous_rate_s_inv=rate,
        blend_capillary_ratio=z_gamma,
        blend_viscous_ratio=z_mu,
        blend_stiffness_ratio=s,
        blend_adaptive_weight=adaptive,
        blend_weight=b,
        blend_theta_mu=b,
        blend_beta_gamma=b,
        blend_changes_physical_inertia=False,
        blend_is_midpoint_method=False,
    )


def oscillator_amplification(dt_s, omega_s_inv, viscous_rate_s_inv, weight):
    """Exact 2x2 amplification for q''+lambda*q'+omega**2*q=0.

    State is (q,u). Frozen capillary linearization and viscous weight both b.
    These scalar checks are not a moving-mesh PDE stability theorem.
    """
    h, omega, rate, b = map(float, (dt_s, omega_s_inv, viscous_rate_s_inv, weight))
    denominator = 1 + b * h * rate + b * (h * omega) ** 2
    uq = -h * omega ** 2 / denominator
    uu = (1 - (1 - b) * h * rate) / denominator
    return ((1 + h * uq, h * uu), (uq, uu))
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.blend_policy'] = 12258

# ========================================================================
# Inline source: _case153_standalone.onepoint_meridian_mesh
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.onepoint_meridian_mesh'] = r'''"""Constrained liquid-polygon mesh; no monotone-radius interface assumption.

Only computational interior nodes/edges are remeshed. Every physical boundary
vertex and the shared material bridge--film junction retain their identities.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay
import importlib.util
from pathlib import Path
import sys
from fractions import Fraction
from itertools import permutations
import math


_EXACT_TRIANGLE = None


def exact_constrained_triangles(points, boundary_ids, diagnostics=None):
    """Resolve a failed proposal without modifying any physical coordinate.

    The public Triangle dependency uses exact geometric predicates.
    pS0YQC requests constrained segments, zero Steiner vertices, unchanged
    boundary segments and a consistency check; no quality/area refinement
    is requested. Identical input vertices and the original physical area,
    positive-cell and boundary-incidence audits are mandatory.
    """
    global _EXACT_TRIANGLE
    if _EXACT_TRIANGLE is None:
        # Public Triangle distribution; exact predicates and the original
        # pS0YQC options below are retained. No private binary/source folder.
        import triangle
        _EXACT_TRIANGLE = triangle
    points = np.asarray(points, float)
    boundary_ids = np.asarray(boundary_ids, int)
    segments = np.column_stack((boundary_ids, np.roll(boundary_ids, -1)))
    result = _EXACT_TRIANGLE.triangulate({"vertices": points, "segments": segments}, "pS0YQC")
    if not np.array_equal(result.get("vertices"), points):
        raise RuntimeError("Exact Case153 triangulator added, moved or reordered a stored vertex")
    if "triangles" not in result:
        raise RuntimeError("Exact Case153 triangulator returned no liquid triangles")
    triangles = audit_retained_triangles(points, result["triangles"], boundary_ids)
    if diagnostics is not None:
        diagnostics["onepoint_exact_constrained_mesher_active"] = 1.
    return triangles


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def inside_polygon(points, polygon):
    p = np.asarray(points, float)
    a, b = polygon, np.roll(polygon, -1, axis=0)
    y = p[:, None, 1]
    crossing = (a[None, :, 1] > y) != (b[None, :, 1] > y)
    denominator = b[:, 1] - a[:, 1]
    x = a[None, :, 0] + np.divide(
        (y - a[None, :, 1]) * (b - a)[None, :, 0], denominator[None, :],
        out=np.zeros_like(y + a[None, :, 0]), where=denominator[None, :] != 0,
    )
    return np.count_nonzero(crossing & (p[:, None, 0] < x), axis=1) % 2 == 1


def restore_omitted_boundary_vertices(points, triangles, boundary_ids):
    """Insert Qhull-omitted collinear boundary nodes without moving them.

    Qhull can label a very closely spaced substrate vertex as coplanar and
    omit it from the triangulation. Edge flips cannot recover an edge to a
    missing vertex. Split its containing edge at the exact stored coordinate;
    neither physical endpoints nor the liquid polygon are changed. A point
    not exactly on an existing edge is rejected, never jittered or merged.
    """
    triangles = np.asarray(triangles, int).copy()
    missing = np.setdiff1d(boundary_ids, np.unique(triangles))
    for vertex in missing:
        raw = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        owners = np.tile(np.arange(len(triangles)), 3)
        raw.sort(axis=1)
        edges, inverse = np.unique(raw, axis=0, return_inverse=True)
        start, end = points[edges[:, 0]], points[edges[:, 1]]
        delta = end - start
        offset = points[vertex] - start
        squared_length = np.einsum("ij,ij->i", delta, delta)
        projection = np.einsum("ij,ij->i", offset, delta)
        containing = np.flatnonzero((cross2(delta, offset) == 0.)
                                    & (projection > 0.) & (projection < squared_length))
        if containing.size != 1:
            raise RuntimeError("Qhull omitted a physical boundary vertex not on exactly one mesh edge: "
                               f"vertex={int(vertex)}, coordinate={points[vertex].tolist()}")
        edge_index = int(containing[0])
        u, v = map(int, edges[edge_index])
        incident = owners[inverse == edge_index]
        replacement = []
        for triangle in triangles[incident]:
            w = int(triangle[(triangle != u) & (triangle != v)][0])
            replacement.extend(((u, int(vertex), w), (int(vertex), v, w)))
        triangles = np.concatenate((np.delete(triangles, incident, axis=0), np.asarray(replacement)))
    return triangles


def constrained_triangles(points, boundary_ids, diagnostics=None):
    """Recover all polygon segments by convex edge flips, then remove air.

    Audits check exact boundary incidence and area, so centroid filtering alone
    cannot silently bridge a concave air notch. A failed triangulation rejects
    the step; it never shifts a physical boundary to make a mesh possible.
    """
    points = np.asarray(points, float)
    boundary_ids = np.asarray(boundary_ids, int)
    scale = float(np.ptp(points, axis=0).max())
    if scale <= 0:
        raise RuntimeError("One-point liquid polygon collapsed")
    p = points / scale
    conditioned = False
    try:
        triangles = restore_omitted_boundary_vertices(p, Delaunay(p).simplices, boundary_ids)
    except RuntimeError as error:
        if not str(error).startswith("Qhull omitted a physical boundary vertex not on exactly one mesh edge"):
            raise
        # Qhull may treat distinct very thin-film vertices as coplanar in an
        # isotropically scaled proposal. Balance coordinate ranges only for
        # its topology proposal; do not jitter or move the physical points.
        # Segment recovery, orientation, area and incidence audits below all
        # retain the original coordinates and unchanged rejection criteria.
        extents = np.ptp(p, axis=0)
        if np.any(extents <= 0.):
            raise
        triangles = restore_omitted_boundary_vertices(
            p, Delaunay(p / extents).simplices, boundary_ids)
        conditioned = True
    if diagnostics is not None:
        diagnostics["onepoint_qhull_coordinate_conditioning_active"] = float(conditioned)
    protected = set()
    segments = np.column_stack((boundary_ids, np.roll(boundary_ids, -1)))
    def edge_inventory():
        raw = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        owners = np.tile(np.arange(len(triangles)), 3)
        raw.sort(axis=1)
        edges, inverse, counts = np.unique(raw, axis=0, return_inverse=True, return_counts=True)
        return edges, inverse, counts, owners

    edges, inverse, counts, owners = edge_inventory()
    for aa, bb in segments:
        target = tuple(sorted((int(aa), int(bb))))
        if target[0] == target[1]:
            raise RuntimeError("One-point boundary contains a duplicate physical vertex")
        last_introduced = None
        for _ in range(4 * len(triangles)):
            if np.any(np.all(edges == target, axis=1)):
                protected.add(target)
                break
            a, b = p[aa], p[bb]
            c, d = p[edges[:, 0]], p[edges[:, 1]]
            ab = b - a
            cd = d - c
            proper = (cross2(ab, c - a) * cross2(ab, d - a) < 0) & (
                cross2(cd, a - c) * cross2(cd, b - c) < 0
            ) & (counts == 2)
            candidates = []
            for ei in np.flatnonzero(proper):
                edge = tuple(map(int, edges[ei]))
                if edge in protected:
                    raise RuntimeError("One-point physical liquid boundary self-intersects")
                ti = owners[inverse == ei]
                first, second = triangles[ti]
                u = int(first[~np.isin(first, edge)][0])
                v = int(second[~np.isin(second, edge)][0])
                # A convex quadrilateral admits the alternative diagonal.
                uv = p[v] - p[u]
                if cross2(uv, p[edge[0]] - p[u]) * cross2(uv, p[edge[1]] - p[u]) >= 0:
                    continue
                new_crosses = (cross2(ab, p[u] - a) * cross2(ab, p[v] - a) < 0) and (
                    cross2(uv, a - p[u]) * cross2(uv, b - p[u]) < 0
                )
                candidates.append((bool(new_crosses), edge == last_introduced, ei, ti, u, v, edge))
            flipped = False
            if candidates:
                _, _, ei, ti, u, v, edge = min(candidates, key=lambda item: item[:3])
                replacement = np.asarray(((u, v, edge[0]), (v, u, edge[1])))
                triangles[ti] = replacement
                last_introduced = tuple(sorted((u, v)))
                edges, inverse, counts, owners = edge_inventory()
                flipped = True
            if not flipped:
                raise RuntimeError("One-point constrained polygon meshing could not recover a boundary segment: "
                                   f"edge={target}, points={points[[aa, bb]].tolist()}, crossings={np.count_nonzero(proper)}")
        else:
            raise RuntimeError("One-point numerical polygon edge-flip budget exhausted")
    polygon = p[boundary_ids]
    triangles = triangles[inside_polygon(p[triangles].mean(axis=1), polygon)]
    area2 = cross2(p[triangles[:, 1]] - p[triangles[:, 0]], p[triangles[:, 2]] - p[triangles[:, 0]])
    # Qhull may return a collinear triangle in a thin column. Area coverage
    # and boundary incidence alone cannot detect a zero-area extra cell.
    # Reject this topology proposal before revolution; the caller can build
    # a fresh exact-predicate mesh at the identical stored coordinates.
    physical_area2 = cross2(points[triangles[:, 1]] - points[triangles[:, 0]],
                            points[triangles[:, 2]] - points[triangles[:, 0]])
    if np.any(area2 == 0.) or np.any(physical_area2 == 0.):
        raise RuntimeError("One-point polygon proposal has a nonpositive triangle")
    negative = area2 < 0
    triangles[negative] = triangles[negative][:, [0, 2, 1]]
    polygon_area = abs(float(np.sum(cross2(polygon, np.roll(polygon, -1, axis=0))))) / 2
    triangle_area = float(np.sum(np.abs(area2))) / 2
    if abs(triangle_area - polygon_area) > max(1e-13, 1e-9 * polygon_area):
        raise RuntimeError("One-point polygon mesh does not cover the physical liquid area")
    raw = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    raw.sort(axis=1)
    edges, counts = np.unique(raw, axis=0, return_counts=True)
    boundary_set = {tuple(sorted(map(int, s))) for s in segments}
    actual = {tuple(map(int, e)) for e in edges[counts == 1]}
    if actual != boundary_set or np.any(counts > 2):
        raise RuntimeError("One-point polygon mesh boundary has a hole or a duplicated edge")
    return triangles


def audit_retained_triangles(points, triangles, boundary_ids):
    """Validate old connectivity at NEW coordinates; never move or reorient.

    An existing mesh does not need a new Delaunay proposal when its geometry
    remains admissible. Every polygon segment, positive triangle, fluid
    centroid and area must still pass the original checks. No precision
    omitted physical vertex is ignored, merged, jittered or height-clipped.
    """
    points = np.asarray(points, float)
    triangles = np.asarray(triangles, int)
    boundary_ids = np.asarray(boundary_ids, int)
    scale = float(np.ptp(points, axis=0).max())
    if not np.all(np.isfinite(points)) or scale <= 0.:
        raise RuntimeError("Retained one-point connectivity has invalid coordinates")
    p = points / scale
    area2 = cross2(p[triangles[:, 1]] - p[triangles[:, 0]],
                   p[triangles[:, 2]] - p[triangles[:, 0]])
    if np.any(area2 <= 0.):
        raise RuntimeError("Retained one-point connectivity has a nonpositive triangle")
    polygon = p[boundary_ids]
    if not np.all(inside_polygon(p[triangles].mean(axis=1), polygon)):
        raise RuntimeError("Retained one-point connectivity crosses outside the liquid")
    polygon_area = abs(float(np.sum(cross2(polygon, np.roll(polygon, -1, axis=0))))) / 2
    triangle_area = float(np.sum(area2)) / 2
    if abs(triangle_area - polygon_area) > max(1e-13, 1e-9 * polygon_area):
        raise RuntimeError("Retained one-point connectivity does not cover the liquid area")
    raw = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    raw.sort(axis=1)
    edges, counts = np.unique(raw, axis=0, return_counts=True)
    segments = np.column_stack((boundary_ids, np.roll(boundary_ids, -1)))
    expected = {tuple(sorted(map(int, segment))) for segment in segments}
    actual = {tuple(map(int, edge)) for edge in edges[counts == 1]}
    if actual != expected or np.any(counts > 2):
        raise RuntimeError("Retained one-point connectivity has a hole or a duplicated edge")
    return triangles.copy()


def liquid_column_samples(radius, polygon, count, diagnostics=None):
    """Distribute numerical interior nodes over fluid intervals, never air."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    lo, hi = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
    hit = (lo <= radius) & (radius < hi)
    if not np.any(hit):
        # Outer vertical boundary: its endpoints still define liquid support.
        hit = (lo == radius) & (hi == radius)
        z = np.unique(np.r_[a[hit, 1], b[hit, 1]])
    else:
        fraction = (radius - a[hit, 0]) / (b[hit, 0] - a[hit, 0])
        z = np.sort(a[hit, 1] + fraction * (b[hit, 1] - a[hit, 1]))
        if len(z) >= 2 and np.ptp(z) == 0.:
            # a + (b - a) can round a tiny positive endpoint b to zero.
            # Retry that degenerate interpolation using convex P1 weights;
            # healthy columns keep their historical arithmetic bit for bit.
            stable_z = np.sort((1. - fraction) * a[hit, 1] + fraction * b[hit, 1])
            if np.ptp(stable_z) > 0.:
                z = stable_z
                if diagnostics is not None:
                    key = "onepoint_liquid_column_cancellation_repairs"
                    diagnostics[key] = diagnostics.get(key, 0.) + 1.
    if len(z) < 2 or len(z) % 2:
        raise RuntimeError(f"One-point polygon has invalid vertical fluid intervals: r={radius:.16g}, z={z.tolist()}")
    intervals = z.reshape(-1, 2)
    lengths = intervals[:, 1] - intervals[:, 0]
    if np.any(lengths < 0) or np.sum(lengths) <= 0:
        raise RuntimeError("One-point polygon has no positive liquid-column support")
    arc = np.r_[0., np.cumsum(lengths)]
    sample = np.arange(1, count + 1) / (count + 1) * arc[-1]
    idx = np.searchsorted(arc[1:], sample, side="right")
    return intervals[idx, 0] + sample - arc[idx]


def revolve_triangles(triangles, sector_ids):
    """Conforming tetra split of every polygon prism, including axis wedges."""
    # One global meridional vertex ordering chooses the same diagonal on
    # every shared quadrilateral, even at the periodic azimuthal seam.
    tri = np.sort(np.asarray(triangles, int), axis=1)
    ids = np.asarray(sector_ids, int)
    left = ids[tri]
    right = np.roll(left, -1, axis=2)
    a, b, c = left[:, 0], left[:, 1], left[:, 2]
    A, B, C = right[:, 0], right[:, 1], right[:, 2]
    tets = np.concatenate((np.stack((a, b, c, C), axis=-1),
                           np.stack((a, b, B, C), axis=-1),
                           np.stack((a, A, B, C), axis=-1)), axis=0).reshape(-1, 4)
    sorted_ids = np.sort(tets, axis=1)
    return tets[np.all(np.diff(sorted_ids, axis=1) != 0, axis=1)].astype(np.int32)


def condition_tetra_ordering(points, cells, diagnostics=None):
    """Preserve each tetrahedron, but avoid an uncertain triple-product order.

    An error-bound filter selects only cancellation-prone determinants.
    Exact rational arithmetic on the stored doubles confirms nonzero physical
    volume. Put the shortest edge first, or try another permutation, so the
    unchanged PR33/PR35 determinant kernel recovers that same volume. No
    coordinate, cell, force equation, or small-volume threshold is changed.
    Healthy cell ordering remains bit-identical; exact zero cells reject.
    """
    points = np.asarray(points, float)
    cells = np.asarray(cells, np.int32)
    p = points[cells]
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    triple = np.einsum('ij,ij->i', a, np.cross(b, c))
    permanent = (np.abs(a[:, 0]) * (np.abs(b[:, 1] * c[:, 2]) + np.abs(b[:, 2] * c[:, 1]))
                 + np.abs(a[:, 1]) * (np.abs(b[:, 0] * c[:, 2]) + np.abs(b[:, 2] * c[:, 0]))
                 + np.abs(a[:, 2]) * (np.abs(b[:, 0] * c[:, 1]) + np.abs(b[:, 1] * c[:, 0])))
    uncertain = np.flatnonzero(np.abs(triple) <= 32 * np.finfo(float).eps * permanent)
    result = cells.copy() if len(uncertain) else cells
    pairs = np.array(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
    max_relative_error = 0.
    for index in uncertain:
        q = p[index]
        x, y, z = [[Fraction(float(q[j, k])) - Fraction(float(q[0, k]))
                    for k in range(3)] for j in (1, 2, 3)]
        exact = (x[0] * (y[1] * z[2] - y[2] * z[1])
                 - x[1] * (y[0] * z[2] - y[2] * z[0])
                 + x[2] * (y[0] * z[1] - y[1] * z[0]))
        if exact == 0:
            raise RuntimeError('One-point tetrahedron has exact zero physical volume')
        expected = abs(float(exact))
        lengths = np.max(np.abs(q[pairs[:, 1]] - q[pairs[:, 0]]), axis=1)
        edge = tuple(map(int, pairs[np.argmin(lengths)]))
        preferred = edge + tuple(i for i in range(4) if i not in edge)
        best = None
        for order in (preferred, *permutations(range(4))):
            order = list(order)
            parity = (-1) ** sum(order[i] > order[j] for i in range(4) for j in range(i + 1, 4))
            if exact * parity < 0:
                order[2], order[3] = order[3], order[2]
            ordered = q[order]
            measured = float(np.einsum('i,i->', ordered[1] - ordered[0],
                                     np.cross(ordered[2] - ordered[0], ordered[3] - ordered[0])))
            if measured > 0. and math.isfinite(measured):
                relative_error = abs(measured / expected - 1.)
                if best is None or relative_error < best[0]:
                    best = (relative_error, order)
            # This is an early exit for the arithmetic search, not a new
            # physical acceptance bound on an otherwise positive cell.
            if best is not None and best[0] <= 1e-12:
                break
        if best is None:
            raise RuntimeError('One-point thin tetrahedron lacks a cancellation-safe ordering')
        result[index] = cells[index, best[1]]
        max_relative_error = max(max_relative_error, best[0])
    if diagnostics is not None:
        diagnostics['onepoint_tetra_ordering_cancellation_repairs'] = float(len(uncertain))
        diagnostics['onepoint_tetra_ordering_relative_error_linf'] = max_relative_error
    return result
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.onepoint_meridian_mesh'] = 12341

# ========================================================================
# Inline source: _case153_standalone.fast_fix_closure
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.fast_fix_closure'] = r'''"""Transfer only the declared local-r3-outer125 film closure to Original fast.

The primary acceleration equations are retained; primary viscosity is
explicitly selected as ddgclib symmetric-gradient Cauchy in this private case.
Factors 3 and 1.25 are empirical calibration, not measured resistance.
"""
from __future__ import annotations

from functools import wraps
import hashlib
import json
from pathlib import Path

import numpy as np

from . import onepoint_local_pr35_flow as local


IDENTITY = dict(
    film_closure="local-r3-outer125",
    fixed_inertia_weight=1.0,
    explicit_local_resistance_sensitivity_multiplier=3.0,
    explicit_outer_mobility_sensitivity_multiplier=1.25,
    empirical_sensitivities_not_independent_physical_resistance_measurements=True,
    empirical_coefficients_refitted_in_this_candidate=False,
    multiplier_activation_domain="genuine interior trough; bridgeward C_aux/3; outward 1.25*G(t)*C_unit",
    reynolds_domain_selection="Original-fast tail, then exclude edges through the last slope >0.2 before the first interior trough",
    local_pr35_reference_vertical_elements=8,
    local_pr35_reference_radial_subdivisions=2,
    local_pr35_reference_pressure_difference_pa=1.0,
    local_pr35_reference_viscous_form="symmetric_gradient",
    local_pr35_reference_normal_condition="stationary weak P1 normal trace; natural tangential traction",
    local_pr35_resistance_definition="P1 plus MINI viscous dissipation divided by through-flow squared",
    primary_viscous_form="symmetric_gradient",
    case171_profile_reconstruction_used=False,
    prescribed_hmin_adjustment_used=False,
    online_young_laplace_geometry_overwrite_used=False,
    original_fast_controller_geometry_and_acceptance_bounds_retained=True,
    primary_viscous_operator_changed_from_vector_laplacian=True,
    primary_MINI_and_film_stabilization_use_matching_symmetric_gradient_form=True,
    closure_change_is_a_constitutive_candidate_not_a_confirmed_physical_diagnosis=True,
)
_INSTALLED = False


def install_closure():
    global _INSTALLED
    if _INSTALLED:
        return
    import _thinfilmbridge_entry as entry
    from .onepoint_reynolds_film import OnePointReynoldsFilm
    from . import tetra_free_surface_core as core
    from .fast_fix_audit import audit_declared_run

    original_init = OnePointReynoldsFilm.__init__
    original_solve = core.solve_tetra_velocity
    original_run = entry.run_full_domain_case

    @wraps(original_init)
    def selected_init(closure, *args, **kwargs):
        original_init(closure, *args, **kwargs)
        closure.fast_fix_original_film_rows = closure.film_rows.copy()
        closure.fast_fix_original_radius = closure.radius.copy()
        closure.fast_fix_original_height = closure.height.copy()
        local.retain_baseline_neck_domain(closure)
        local.apply_local_response(closure, vertical_elements=8, radial_subdivisions=2)
        split = local.interior_minimum(closure.height)
        if split > 0:
            closure.conductance[:split] /= 3.0
            closure.conductance[split:] *= 1.25
        closure.diagnostics.update(
            fast_fix_local_r3_outer125_closure_declared=1.0,
            fast_fix_interior_trough_index=float(split),
            explicit_local_resistance_sensitivity_multiplier=3.0,
            explicit_outer_mobility_sensitivity_multiplier=1.25,
            local_resistance_multiplier_is_declared_empirical_sensitivity=1.0,
            outer_mobility_multiplier_is_declared_empirical_sensitivity=1.0,
            empirical_multiplier_not_independently_measured_physical_resistance=1.0,
        )

    @wraps(original_solve)
    def record_solve(state, *args, **kwargs):
        # Clear only the observer identity, never geometry or momentum history.
        state.case153_reynolds_film = None
        try:
            return original_solve(state, *args, **kwargs)
        finally:
            snapshot = getattr(state, "case153_implicit_snapshot", None)
            closure = getattr(state, "case153_reynolds_film", None)
            if snapshot is not None and closure is not None and hasattr(closure, "potential_pa"):
                snapshot.update(
                    fast_fix_closure=np.asarray("local-r3-outer125"),
                    fast_fix_original_film_rows=closure.fast_fix_original_film_rows.copy(),
                    fast_fix_original_radius_m=closure.fast_fix_original_radius.copy(),
                    fast_fix_original_height_m=closure.fast_fix_original_height.copy(),
                    fast_fix_film_rows=closure.film_rows.copy(),
                    fast_fix_radius_m=closure.radius.copy(),
                    fast_fix_height_m=closure.height.copy(),
                    fast_fix_conductance_m3_pa_s=closure.conductance.copy(),
                    fast_fix_auxiliary_conductance_m3_pa_s=closure.local_pr35_conductance.copy(),
                    fast_fix_pressure_potential_pa=closure.potential_pa.copy(),
                    fast_fix_edge_flux_m3_s=closure.edge_flux_m3_s.copy(),
                    fast_fix_mobility_gain=np.asarray(closure.mobility_gain),
                    fast_fix_gain_model=np.asarray(closure.gain_model),
                    fast_fix_assembly_time_s=np.asarray(closure.assembly_time_s),
                    fast_fix_sectors=np.asarray(state.rings.shape[1]),
                    fast_fix_polygon_factor=np.asarray(closure.polygon_factor),
                )

    @wraps(original_run)
    def selected_run(config, target, *args, **kwargs):
        if kwargs.get("film_model") != "reynolds":
            raise ValueError("fast_fix requires the declared Reynolds film closure")
        target = Path(target)
        definition_path = target / "case153_onepoint_definition.json"
        definition = json.loads(definition_path.read_text())
        definition.update(IDENTITY, local_pr35_reference_azimuthal_sectors=int(config.azimuthal_nodes))
        definition_path.write_text(json.dumps(definition, indent=2) + "\n")
        summary = original_run(config, target, *args, **kwargs)
        summary.update(IDENTITY)
        (target / "case153_full_domain_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    OnePointReynoldsFilm.__init__ = selected_init
    core.solve_tetra_velocity = record_solve
    entry.run_full_domain_case = selected_run
    entry.audit_full_domain_run = audit_declared_run
    _INSTALLED = True
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.fast_fix_closure'] = 12714

# ========================================================================
# Inline source: fast_basis
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_basis'] = r'''"""Vectorized construction of the unchanged exact-axisymmetric basis."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def velocity_transform(points, constrained_dofs, *, tangent_vertex_directions=None,
                       tolerance_m=1.0e-11):
    from _thinfilmbridge_operators.operators.mesh_dynamics import _axisymmetric_ring_indices

    pts = np.asarray(points, dtype=float)
    constrained = np.asarray(constrained_dofs, dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_vertices, 3)")
    if constrained.shape != (3 * len(pts),):
        raise ValueError("constrained_dofs must contain three entries per vertex")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius, geometric_ring, _ = _axisymmetric_ring_indices(pts, tolerance_m=tolerance)
    vertex_constrained = constrained.reshape((-1, 3))
    if np.any(vertex_constrained != vertex_constrained[:, :1]):
        raise ValueError("Exact axisymmetric reduction currently requires whole-vertex constraints")
    fixed = vertex_constrained[:, 0]
    tangent_active = np.zeros(len(pts), dtype=bool)
    tangent = None
    if tangent_vertex_directions is not None:
        tangent = np.asarray(tangent_vertex_directions, dtype=float)
        if tangent.shape != pts.shape:
            raise ValueError("tangent_vertex_directions must match points")
        norm = np.linalg.norm(tangent, axis=1)
        tangent_active = norm > 1.0e-14
        tangent = tangent.copy()
        tangent[tangent_active] /= norm[tangent_active, None]
    key = np.column_stack((geometric_ring, fixed.astype(np.int8),
                           tangent_active.astype(np.int8)))
    groups, ring = np.unique(key, axis=0, return_inverse=True)
    group_count = len(groups)
    group_free = ~groups[:, 1].astype(bool)
    group_tangent = groups[:, 2].astype(bool) & group_free
    group_axial = group_free & ~group_tangent
    group_radial = np.zeros(group_count, dtype=bool)
    # Stable grouping retains the ascending vertex order used by the original
    # per-ring mean; it avoids scanning all vertices once per ring.
    order = np.argsort(ring, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(ring, minlength=group_count))]
    for group in np.flatnonzero(group_axial):
        members = order[ends[group]:ends[group + 1]]
        group_radial[group] = float(np.mean(radius[members])) > 2.0 * tolerance
    counts = (group_radial.astype(int) + group_axial.astype(int)
              + group_tangent.astype(int))
    starts = np.cumsum(counts) - counts
    radial_column = np.where(group_radial, starts, -1)
    axial_column = np.where(group_axial, starts + group_radial, -1)
    tangent_column = np.where(group_tangent, starts, -1)
    columns = np.full(pts.shape, -1, dtype=int)
    values = np.zeros(pts.shape, dtype=float)
    radial_vertices = radial_column[ring] >= 0
    inverse_radius = 1.0 / np.maximum(radius[radial_vertices], tolerance)
    columns[radial_vertices, :2] = radial_column[ring[radial_vertices], None]
    values[radial_vertices, :2] = pts[radial_vertices, :2] * inverse_radius[:, None]
    axial_vertices = axial_column[ring] >= 0
    columns[axial_vertices, 2] = axial_column[ring[axial_vertices]]
    values[axial_vertices, 2] = 1.0
    tangent_vertices = tangent_column[ring] >= 0
    if np.any(tangent_vertices):
        assert tangent is not None
        columns[tangent_vertices] = tangent_column[ring[tangent_vertices], None]
        values[tangent_vertices] = tangent[tangent_vertices]
        small = tangent_vertices[:, None] & ~(np.abs(values) > 1.0e-15)
        columns[small] = -1
    present = (columns >= 0).ravel()
    index_dtype = np.int32 if max(3 * len(pts), int(np.sum(counts))) < 2**31 else np.int64
    indptr = np.empty(3 * len(pts) + 1, dtype=index_dtype)
    indptr[0] = 0
    np.cumsum(present, out=indptr[1:])
    transform = sparse.csr_matrix((values.ravel()[present],
                                   columns.ravel()[present].astype(index_dtype), indptr),
                                  shape=(3 * len(pts), int(np.sum(counts))))
    return transform, ring
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_basis'] = 12848

# ========================================================================
# Inline source: fast_execution
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_execution'] = r'''"""Execution-only accelerations for the preserved Case153 equations.

The PR33/PR35/PR37 source files remain byte-identical to the reference.
Memoization is scoped to a single force solve and checks the complete input
arrays, so changing coordinates, topology, or constraints invalidates it.
"""
from __future__ import annotations

from functools import wraps
from concurrent.futures import ThreadPoolExecutor
import os
import time
import zipfile

import numpy as np


COUNTERS = {}
_MEMOS = []
_INSTALLED = False
_POOL = None


def _count(name, amount=1):
    COUNTERS[name] = COUNTERS.get(name, 0) + amount


class ExactArrayMemo:
    """Return an original operator result only for identical array inputs."""

    def __init__(self, function, name):
        self.function, self.name = function, name
        self.entries = []
        _MEMOS.append(self)

    def clear(self):
        self.entries.clear()

    def __call__(self, *args, **kwargs):
        arrays = []
        scalars = []
        layout = []
        for key, value in [*enumerate(args), *sorted(kwargs.items())]:
            if isinstance(value, np.ndarray):
                a = value if value.flags.c_contiguous else np.ascontiguousarray(value)
                layout.append((key, a.dtype.str, a.shape))
                arrays.append(a)
            else:
                scalars.append((key, value))
        key = (tuple(layout), tuple(scalars))
        for saved_key, saved_arrays, result in self.entries:
            if key == saved_key and all(_same_array(a, b) for a, b in zip(arrays, saved_arrays)):
                _count(self.name + "_hits")
                return result
        result = self.function(*args, **kwargs)
        _count(self.name + "_builds")
        # Bound storage; eviction changes only work, never the result.
        if len(self.entries) >= 8:
            self.entries.pop(0)
        self.entries.append((key, [a.copy() for a in arrays], result))
        return result


def _same_array(a, b):
    # Byte comparison also distinguishes signed zeros and NaN payloads.
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(np.ascontiguousarray(a).view(np.uint8),
                               np.ascontiguousarray(b).view(np.uint8)))


def _same_preparation(a, b):
    if a.keys() != b.keys():
        return False
    for name, value in a.items():
        other = b[name]
        if value is other:
            continue
        if isinstance(value, np.ndarray):
            if not _same_array(value, other):
                return False
        elif name == "pressure_transform":
            if (value.shape != other.shape or not all(_same_array(x, y) for x, y in
                    zip((value.data, value.indices, value.indptr),
                        (other.data, other.indices, other.indptr)))):
                return False
        elif value != other:
            return False
    return True


def lump_tet_masses(n_vertices, tets, tet_volumes, density_kg_m3, floor_kg=1e-18):
    """Same per-tet shares and accumulation order as the original loop."""
    cells = np.asarray(tets, dtype=int)
    volume = np.asarray(tet_volumes, dtype=float)
    masses = np.zeros(int(n_vertices), dtype=float)
    shares = (0.25 * float(density_kg_m3)) * volume
    # Flatten in tetra/node order: repeated node additions have exactly the
    # original order. bincount or a reordered sum would change roundoff.
    np.add.at(masses, cells.ravel(), np.repeat(shares, cells.shape[1]))
    _count("mass_assemblies")
    return np.maximum(masses, float(floor_kg))


def savez_compressed_level1(file, *args, allow_pickle=True, **kwargs):
    """Ordinary lossless NPZ, changing only zlib effort from level 6 to 1."""
    if not hasattr(file, "write"):
        file = os.fspath(file)
        if not file.endswith(".npz"):
            file += ".npz"
    for i, value in enumerate(args):
        name = f"arr_{i}"
        if name in kwargs:
            raise ValueError(f"Cannot use un-named variables and keyword {name}")
        kwargs[name] = value
    started = time.perf_counter()
    with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as archive:
        for key, value in kwargs.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asanyarray(value), allow_pickle=allow_pickle)
    _count("npz_writes")
    _count("npz_write_seconds", time.perf_counter() - started)


def install():
    global _INSTALLED, _POOL
    if _INSTALLED:
        return
    from _thinfilmbridge_operators.operators import mesh_dynamics as md
    from _thinfilmbridge_case import implicit_acceleration_step as acceleration
    from _thinfilmbridge_case import onepoint_fma as fma
    from _thinfilmbridge_case import onepoint_reynolds_film as reynolds
    from _thinfilmbridge_case import tetra_free_surface_core as core
    from _thinfilmbridge_basis import velocity_transform

    gradients = ExactArrayMemo(md._tet_shape_gradients, "shape_gradients")
    md._tet_shape_gradients = gradients
    acceleration._tet_shape_gradients = gradients
    reynolds._tet_shape_gradients = gradients

    velocity_basis = ExactArrayMemo(velocity_transform, "velocity_basis")
    md._exact_axisymmetric_velocity_transform = velocity_basis
    fma._exact_axisymmetric_velocity_transform = velocity_basis
    pressure_basis = ExactArrayMemo(md._exact_axisymmetric_pressure_transform, "pressure_basis")
    md._exact_axisymmetric_pressure_transform = pressure_basis
    core.lump_tet_masses = lump_tet_masses
    np.savez_compressed = savez_compressed_level1

    stiffness = ExactArrayMemo(md.tetra_viscous_stiffness_matrix, "viscous_matrix")
    divergence = ExactArrayMemo(md.tet_vertex_divergence_matrix, "divergence_matrix")
    stabilization = ExactArrayMemo(md.tetra_mini_pressure_stabilization_matrix, "mini_matrix")
    md.tetra_viscous_stiffness_matrix = acceleration.tetra_viscous_stiffness_matrix = stiffness
    md.tet_vertex_divergence_matrix = acceleration.tet_vertex_divergence_matrix = divergence
    md.tetra_mini_pressure_stabilization_matrix = stabilization
    acceleration.tetra_mini_pressure_stabilization_matrix = stabilization
    reynolds.tetra_mini_pressure_stabilization_matrix = stabilization
    _POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="case153-assembly")
    original_prepare = reynolds.OnePointReynoldsFilm.prepare

    @wraps(original_prepare)
    def prepared_film(model, **kwargs):
        pending = getattr(model, "_fast_preparation_future", None)
        if pending is not None:
            expected, result = pending.result()
            if _same_preparation(kwargs, expected):
                _count("film_preparation_reuses")
                return result
        return original_prepare(model, **kwargs)

    reynolds.OnePointReynoldsFilm.prepare = prepared_film
    original_acceleration = core.solve_acceleration_pressure

    @wraps(original_acceleration)
    def concurrent_acceleration(**kwargs):
        cache = kwargs.get("linear_system_cache")
        model = kwargs.get("case_pressure_continuity_model")
        eligible = (str(kwargs.get("pressure_stabilization_method", "mini")).lower() == "mini"
                    and not kwargs.get("mini_bubble_consistent_momentum", False)
                    and not (cache is not None and cache.get("operator_assembly")))
        if not eligible:
            return original_acceleration(**kwargs)
        pts = np.asarray(kwargs["points"], dtype=float)
        cells = np.asarray(kwargs["tets"], dtype=int).reshape((-1, 4))
        masses = np.asarray(kwargs["masses_kg"], dtype=float)
        mu = kwargs["viscosity_pa_s"]
        mu_scalar = float(np.asarray(mu, dtype=float).reshape(-1)[0])
        form = kwargs.get("viscous_form", "vector_laplacian")
        dt = max(float(kwargs["dt_s"]), 1.0e-30)
        inertia = max(float(kwargs.get("inertia_weight", 1.0)), 0.0)
        valid, volumes, _ = gradients(pts, cells)
        density = float(np.sum(masses)) / max(float(np.sum(volumes[valid])), 1.0e-300)
        pending = [
            _POOL.submit(stiffness, pts, cells, mu, viscous_form=form),
            _POOL.submit(divergence, pts, cells),
            _POOL.submit(stabilization, pts, cells, viscosity_pa_s=mu_scalar,
                         density_kg_m3=inertia * density, dt_s=dt, viscous_form=form),
        ]
        if isinstance(model, reynolds.OnePointReynoldsFilm) and kwargs.get("enforce_exact_axisymmetry", False):
            tolerance = float(kwargs.get("axisymmetry_tolerance_m", 1.0e-11))
            pressure, _ = pressure_basis(pts, tolerance_m=tolerance)
            preparation = dict(points=pts, tets=cells, pressure_transform=pressure,
                               viscosity_pa_s=mu_scalar, inertia_density_kg_m3=inertia * density,
                               dt_s=dt, viscous_form=form)

            def assemble_film():
                return preparation, original_prepare(model, **preparation)

            model._fast_preparation_future = _POOL.submit(assemble_film)
            pending.append(model._fast_preparation_future)
        try:
            # A geometry is frozen throughout this solve. Each independent
            # original matrix keeps its own arithmetic and duplicate-sum
            # order; only the execution schedule changes.
            for future in pending:
                future.result()
            _count("concurrent_assembly_batches")
            return original_acceleration(**kwargs)
        finally:
            # Finish all readers before any rejection or transport can change
            # coordinates, and before the outer force wrapper clears caches.
            for future in pending:
                if not future.done():
                    future.cancel()
            for future in pending:
                if not future.cancelled():
                    future.exception()
            if model is not None and hasattr(model, "_fast_preparation_future"):
                del model._fast_preparation_future

    core.solve_acceleration_pressure = concurrent_acceleration

    original_solve = core.solve_tetra_velocity

    @wraps(original_solve)
    def force_solve(*args, **kwargs):
        for memo in _MEMOS:
            memo.clear()
        started = time.perf_counter()
        try:
            return original_solve(*args, **kwargs)
        finally:
            _count("force_solve_calls")
            _count("force_solve_seconds", time.perf_counter() - started)
            for memo in _MEMOS:
                memo.clear()

    core.solve_tetra_velocity = force_solve
    _INSTALLED = True


def identity():
    return dict(
        changes=["exact-input geometry/basis memoization within one force solve",
                 "bytewise cache lookup without hashing whole arrays",
                 "vectorized exact-axisymmetric velocity basis construction",
                 "concurrent original viscous, divergence and MINI matrix assemblies",
                 "ordered vectorized lumped-mass accumulation",
                 "lossless NPZ compression level 1",
                 "append history rows while its column schema is unchanged"],
        original_primitive_operator_source_files_unchanged=True,
        mesh_timestep_physics_tolerances_and_output_cadence_unchanged=True,
        compression_level=1,
        independent_assembly_workers=4,
        counters=COUNTERS.copy(),
    )
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_execution'] = 12933

# ========================================================================
# Inline source: cox_heron_bindings
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_force_bindings'] = r'''"""Direct Cox/Heron bindings for the copied, unchanged Blend driver.

The owner supplies the already imported public component modules.  Counters
record real component evaluations; no extra force evaluation or acceptance
test is performed here.
"""
from functools import wraps


_COUNTERS = {}
_INSTALLED = False


def _counted(function, name):
    @wraps(function)
    def call(*args, **kwargs):
        _COUNTERS[name] = _COUNTERS.get(name, 0) + 1
        return function(*args, **kwargs)
    return call


def install(core, cox_module, heron_module):
    """Bind only the native primitive and scalar-solve call sites."""
    global _INSTALLED
    if _INSTALLED:
        return
    core.cox_contact_line_force_ring = _counted(
        cox_module.cox_contact_line_force_ring, "cox_force_calls")
    core.ring_segment_lengths = _counted(
        cox_module.ring_segment_lengths, "cox_line_length_calls")
    core.adaptive_cox_stage = cox_module.adaptive_cox_stage
    core.solve_native_scalar_balance = _counted(
        cox_module.solve_native_scalar_balance, "cox_scalar_balance_calls")
    core.cotangent_surface_tension_forces = _counted(
        heron_module.cotangent_surface_tension_forces, "vectorized_fheron_calls")
    _INSTALLED = True


def identity():
    return dict(_COUNTERS)
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_force_bindings'] = 13204

# ========================================================================
# Inline source: standalone_bindings
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_bindings'] = r'''"""Direct standalone operators for the copied, unchanged Blend driver.

The six public source files supply their actual operator functions.  The
reference driver continues to own its settings, physical-step selection,
film closure, mesh motion, acceptance checks and output.  No new force,
iteration, rejection condition, recovery projection or timestep rule enters
here.  ``finalize`` attaches the reference's existing exact-input caches to
the standalone function globals after ``fast_execution.install``.
"""
from __future__ import annotations

from functools import wraps
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np


COMPONENT_DIRECTORY = Path(__file__).resolve().parent
_FILES = ('pressure_mini', 'time_integral', 'force_cox', 'force_heron_vectorized',
          'force_viscous', 'force_constraint')
_MODULES = {}
_COUNTERS = {}
_INSTALLED = False
_FINALIZED = False


def _counted(name, function):
    @wraps(function)
    def call(*args, **kwargs):
        _COUNTERS[name] = _COUNTERS.get(name, 0) + 1
        return function(*args, **kwargs)
    return call


def _load(name):
    path = COMPONENT_DIRECTORY / (name + '.py')
    module_name = '_thinfilmbridge_component_' + name
    specification = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    _MODULES[name] = module
    return module


class _DeferredBubble:
    """Own the exact assembly inputs until an observer requests this array."""

    def __init__(self, function, points, tets, pressure, options):
        self.function = function
        self.points = np.array(points, copy=True)
        self.tets = np.array(tets, copy=True)
        self.pressure = np.array(pressure, copy=True)
        self.options = copy.deepcopy(options)
        self.result = None

    def evaluate(self):
        if self.result is None:
            self.result = self.function(self.points, self.tets, self.pressure,
                                        **self.options)
            _COUNTERS['pressure_bubble_evaluated_calls'] = (
                _COUNTERS.get('pressure_bubble_evaluated_calls', 0) + 1)
            # Once evaluated, retain only the returned native ndarray.
            self.points = self.tets = self.pressure = self.options = None
        return self.result


def _install_deferred_primary_bubbles(time, pressure):
    """Defer only the unused primary diagnostic; keep its public array field."""
    native_result = time.PressureProjectionResult
    native_bubble = pressure.tetra_mini_bubble_velocity

    class DeferredPressureProjectionResult(native_result):
        @property
        def mini_bubble_velocity_m_s(self):
            value = self._deferred_bubble_value
            return value.evaluate() if isinstance(value, _DeferredBubble) else value

        @mini_bubble_velocity_m_s.setter
        def mini_bubble_velocity_m_s(self, value):
            object.__setattr__(self, '_deferred_bubble_value', value)

    def defer(points, tets, pressure_pa, **options):
        _COUNTERS['pressure_bubble_deferred_calls'] = (
            _COUNTERS.get('pressure_bubble_deferred_calls', 0) + 1)
        return _DeferredBubble(native_bubble, points, tets, pressure_pa, options)

    time.PressureProjectionResult = DeferredPressureProjectionResult
    time.tetra_mini_bubble_velocity = defer


def install():
    """Bind the public functions before the native acceleration/cache setup."""
    global _INSTALLED
    if _INSTALLED:
        return
    for name in _FILES:
        _load(name)
    pressure = _MODULES['pressure_mini']
    time = _MODULES['time_integral']
    viscous = _MODULES['force_viscous']
    constraint = _MODULES['force_constraint']

    from _thinfilmbridge_operators.operators import mesh_dynamics as mesh
    from _thinfilmbridge_case import implicit_acceleration_step as acceleration
    from _thinfilmbridge_case import tetra_free_surface_core as core
    import _thinfilmbridge_basis as fast_basis

    mesh._tet_shape_gradients = _counted('pressure_shape_gradients_calls',
                                       pressure._tet_shape_gradients)
    mesh.tet_vertex_divergence_matrix = _counted('pressure_divergence_calls',
                                               pressure.tet_vertex_divergence_matrix)
    mesh.tetra_mini_pressure_stabilization_matrix = _counted('pressure_mini_matrix_calls',
        pressure.tetra_mini_pressure_stabilization_matrix)
    mesh.tetra_pressure_stabilization_matrix = _counted('pressure_stabilization_calls',
        pressure.tetra_pressure_stabilization_matrix)
    mesh._exact_axisymmetric_pressure_transform = _counted('pressure_basis_calls',
        pressure._exact_axisymmetric_pressure_transform)
    mesh.tetra_viscous_stiffness_matrix = _counted('viscous_matrix_calls',
        viscous.tetra_viscous_stiffness_matrix)
    fast_basis.velocity_transform = _counted('constraint_velocity_basis_calls',
        constraint.axisymmetric_velocity_transform)

    # This is the exact reference kernel body, supplied by time_integral.py.
    # Its module globals are redirected to the native installed caches below.
    kernel = _counted('blend_time_kernel_calls',
                     time.implicit_tetra_stokes_acceleration_pressure)
    acceleration.implicit_tetra_stokes_acceleration_pressure = kernel
    core.solve_acceleration_pressure = kernel
    core.release_acceleration_from_rest = time.release_acceleration_from_rest

    from _thinfilmbridge_force_bindings import install as install_cox_heron
    install_cox_heron(core, _MODULES['force_cox'], _MODULES['force_heron_vectorized'])
    _INSTALLED = True


def finalize():
    """Reuse the original memoized operators in the standalone kernel."""
    global _FINALIZED
    if not _INSTALLED:
        raise RuntimeError('Call standalone_bindings.install before finalize')
    if _FINALIZED:
        return
    from _thinfilmbridge_operators.operators import mesh_dynamics as mesh
    from _thinfilmbridge_case import implicit_acceleration_step as acceleration
    from _thinfilmbridge_case import onepoint_reynolds_film as reynolds
    from _thinfilmbridge_case import onepoint_fma as fma
    from _thinfilmbridge_case import tetra_free_surface_core as core
    from _thinfilmbridge_execution import _INSTALLED as native_cache_installed
    if not native_cache_installed:
        raise RuntimeError('Install the native execution caches before finalize')

    pressure = _MODULES['pressure_mini']
    time = _MODULES['time_integral']
    viscous = _MODULES['force_viscous']

    # Each active public matrix builder uses this same native geometry memo.
    pressure._tet_shape_gradients = mesh._tet_shape_gradients
    viscous._tet_shape_gradients = mesh._tet_shape_gradients
    time._tet_shape_gradients = mesh._tet_shape_gradients

    for name in ('tetra_viscous_stiffness_matrix', 'tet_vertex_divergence_matrix',
                 'tetra_mini_pressure_stabilization_matrix'):
        setattr(time, name, getattr(mesh, name))
    time.tetra_pressure_stabilization_matrix = mesh.tetra_pressure_stabilization_matrix

    # md's original combined transform calls its globally bound T and Q.
    # T is the public constraint basis through the native exact-input cache;
    # Q is the public pressure basis through its native exact-input cache.
    time._exact_axisymmetric_transforms = mesh._exact_axisymmetric_transforms
    time._exact_axisymmetric_velocity_transform = mesh._exact_axisymmetric_velocity_transform
    time._exact_axisymmetric_pressure_transform = mesh._exact_axisymmetric_pressure_transform

    # Preserve the original interface and cache lifecycle at every caller.
    acceleration.tetra_pressure_stabilization_matrix = mesh.tetra_pressure_stabilization_matrix
    reynolds._tet_shape_gradients = mesh._tet_shape_gradients
    reynolds.tetra_mini_pressure_stabilization_matrix = mesh.tetra_mini_pressure_stabilization_matrix
    fma._exact_axisymmetric_velocity_transform = mesh._exact_axisymmetric_velocity_transform

    # Native Case175 does not consume the primary returned bubble diagnostic.
    # Preserve its attribute API and exact computation if an observer asks for
    # it, while leaving physical auxiliary-film bubble calculations untouched.
    _install_deferred_primary_bubbles(time, pressure)
    _FINALIZED = True


def identity():
    from _thinfilmbridge_force_bindings import identity as cox_heron_identity
    return dict(
        component_directory=str(COMPONENT_DIRECTORY),
        directly_loaded_files={name: str(Path(module.__file__).resolve())
                               for name, module in _MODULES.items()},
        bindings_installed=_INSTALLED,
        native_cache_bindings_finalized=_FINALIZED,
        direct_call_counters=dict(_COUNTERS),
        cox_heron=cox_heron_identity(),
        numerical_model_changes=['Pressure-only MINI stabilizes p-rho*g*z under gravity'],
        extra_acceptance_gates=[],
        primary_bubble_diagnostic='Exact public pressure helper on frozen inputs, evaluated once on first field access',
        reference_mass_floor_preserved=True,
        reference_timestep_and_mesh_procedure_preserved=False,
        reference_mesh_and_retry_rules_preserved=True,
    )
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_bindings'] = 13250

# ========================================================================
# Inline source: _case153_standalone.case153_config
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.case153_config'] = r'''"""Initial namespace placeholder; the portable configuration supplies the resolved case."""
from .base_mesh_evolution_core import CONFIG
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.case153_config'] = 13462

# ========================================================================
# Inline source: _case153_standalone.implicit_acceleration_step
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case.implicit_acceleration_step'] = r'''"""The original acceleration kernel and helpers are supplied by the sibling component."""
import time_integral as _time_component
globals().update({name: value for name, value in vars(_time_component).items()
                  if not name.startswith('__')})
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case.implicit_acceleration_step'] = 13470

# ========================================================================
# Inline source: Case153_Fcox_1point
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_entry'] = r'''"""Internal entry namespace for the unchanged closure-wrapper installation."""
from _thinfilmbridge_case.onepoint_full_domain import MATERIAL_EDGE_STRAIN_LIMIT, run_full_domain_case
from _thinfilmbridge_case.onepoint_full_domain_audit import audit_full_domain_run
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_entry'] = 13480

# ========================================================================
# Inline source: _case153_standalone
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_case'] = r'''"""Inline case namespace; all source is inside case_thinfilmbridge.py."""
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_case'] = 13489

# ========================================================================
# Inline source: _case153_ddgclib
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_operators'] = r'''"""Inline case namespace; all source is inside case_thinfilmbridge.py."""
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_operators'] = 13496

# ========================================================================
# Inline source: _case153_ddgclib.operators
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_operators.operators'] = r'''"""Inline case namespace; all source is inside case_thinfilmbridge.py."""
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_operators.operators'] = 13503

# ========================================================================
# Inline source: _portable_configuration
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_configuration'] = r'''"""Portable Case175 baseline configuration, to be included inline in one case file.

The complete resolved native dataclass values are numerical input, not an old
trajectory or a runtime file dependency.  This snippet uses only the standard
library; the case supplies its inline base/core namespaces.  Configure before
installing native execution caches and the native local Reynolds closure.

The default h0=300 um configuration uses the 168/6/32 mesh. The shared
controller estimates the first trial from the initial acceleration unless
an explicit override is supplied. Native numerical floors, Fnum,
constraints and retry rules remain active.  No genericforce gate, stepdoubling,
rawALE Picard, orD1/D2 remesh is installed by this configuration.
"""
from __future__ import annotations

from functools import wraps
import math
from pathlib import Path


from time_step_control import BenchmarkProgress

RESOLVED_BASELINE_CONFIGURATION = {'sphere_radius_mm': 5.0,
 'sphere_bottom_z_mm': 0.3,
 'substrate_radius_mm': 12.0,
 'initial_film_thickness_um': 300.0,
 'surface_tension_n_m': 0.021,
 'viscosity_pa_s': 0.1,
 'density_kg_m3': 1065.0,
 'gravity_m_s2': 9.80665,
 'dt_s': None,
 'max_steps': 500,
 'wall_clock_limit_s': BenchmarkProgress.wall_limit_s,
 'record_every_steps': 50,
 'profile_nodes': 168,
 'azimuthal_nodes': 32,
 'inner_bridge_volume_ul': 0.0,
 'initial_bridge_radius_mm': 0.024494823943029268,
 'pinned_bridge_radius_mm': 0.0,
 'dynamic_inner_plateau_enabled': False,
 'dynamic_inner_plateau_start_s': 140.0,
 'dynamic_inner_plateau_tau_s': 850.0,
 'dynamic_inner_plateau_exponent': 1.0,
 'dynamic_inner_plateau_gap_to_pressure_center_mm': 0.42,
 'dynamic_inner_plateau_max_radius_mm': 3.62,
 'bridge_pressure_width_mm': 0.042,
 'bridge_pressure_multiplier': 2.0,
 'pressure_reference_film_thickness_um': 100.0,
 'film_thickness_pressure_exponent': 0.0,
 'bridge_pressure_startup_time_s': 20.0,
 'bridge_pressure_startup_exponent': 0.75,
 'bridge_pressure_relax_time_s': 4000.0,
 'bridge_pressure_relax_exponent': 1.0,
 'late_pressure_boost_enabled': True,
 'late_pressure_boost_start_s': 20.0,
 'late_pressure_boost_tau_s': 40.0,
 'late_pressure_boost_exponent': 1.0,
 'late_pressure_boost_factor': 1.35,
 'terminal_pressure_boost_enabled': False,
 'terminal_pressure_boost_start_s': 2400.0,
 'terminal_pressure_boost_tau_s': 450.0,
 'terminal_pressure_boost_exponent': 1.0,
 'terminal_pressure_boost_factor': 0.0,
 'bridge_pressure_center_offset_mm': 0.0,
 'bridge_pressure_center_transient_inset_mm': 0.0,
 'bridge_pressure_center_transient_growth_time_s': 25.0,
 'bridge_pressure_center_transient_relax_time_s': 1100.0,
 'bridge_pressure_center_transient_exponent': 1.0,
 'bridge_feed_limiter_enabled': True,
 'bridge_feed_capacity_multiplier': 1.36,
 'bridge_feed_time_scale_s': 460.0,
 'bridge_feed_time_exponent': 0.45,
 'attached_state_closure_enabled': False,
 'attached_closure_rim_base_contact_radius_fraction': 1.05,
 'attached_closure_rim_transient_contact_radius_fraction': 0.94,
 'attached_closure_rim_decay_progress': 0.35,
 'attached_closure_rim_decay_exponent': 1.0,
 'attached_closure_feed_start_annulus_fraction': 0.26,
 'attached_closure_feed_capacity_annulus_fraction': 0.9,
 'attached_closure_feed_growth_progress': 0.55,
 'attached_closure_feed_growth_exponent': 0.8,
 'attached_closure_feed_max_annulus_fraction': 0.93,
 'attached_closure_pressure_start_annulus_fraction': 0.25,
 'attached_closure_pressure_growth_progress': 0.4,
 'attached_closure_pressure_growth_exponent': 1.0,
 'attached_closure_pressure_boost_factor': 1.35,
 'attached_closure_pressure_front_offset_factor': 160.0,
 'attached_closure_pressure_front_offset_h0_lc_exponent': 3.0,
 'attached_closure_pressure_front_width_factor': 18.0,
 'attached_closure_pressure_front_width_h0_lc_exponent': 2.0,
 'attached_closure_limit_missing_volume': True,
 'attached_reduced_bridge_film_driver_enabled': True,
 'attached_reduced_driver_bottleneck_enabled': True,
 'attached_reduced_driver_bottleneck_volume_ul': 0.03,
 'attached_reduced_driver_bottleneck_exponent': 2.0,
 'attached_reduced_driver_bottleneck_floor': 0.0,
 'attached_reduced_driver_pressure_activation_time_s': 1.0,
 'attached_reduced_driver_pressure_relax_time_s': 4000.0,
 'attached_reduced_driver_pressure_relax_exponent': 1.0,
 'attached_reduced_driver_grid_nodes': 140,
 'attached_reduced_driver_inner_pressure_boundary_enabled': False,
 'attached_reduced_driver_profile_projection_enabled': False,
 'attached_reduced_driver_profile_projection_relaxation': 1.0,
 'attached_local_capture_enabled': True,
 'attached_local_capture_width_capillary_lengths': 1.84,
 'attached_local_capture_time_s': 8.0,
 'attached_local_capture_exponent': 1.0,
 'attached_local_capture_release_time_s': 450.0,
 'attached_local_capture_release_exponent': 0.9,
 'attached_local_capture_release_saturation_enabled': True,
 'attached_local_capture_release_delay_s': 350.0,
 'attached_local_capture_release_extra_width_capillary_lengths': 2.9,
 'attached_volume_projection_min_height_fraction': 0.0,
 'attached_volume_projection_width_mm': 1.0,
 'attached_volume_projection_width_capillary_lengths': 0.0,
 'attached_volume_projection_min_width_mm': 1.0,
 'attached_volume_projection_scale_width_with_visible_fraction': True,
 'attached_volume_projection_weight_exponent': 1.5,
 'attached_volume_projection_time_release_enabled': True,
 'attached_volume_projection_time_release_start_s': 0.0,
 'attached_volume_projection_time_release_tau_s': 55.0,
 'attached_volume_projection_time_release_exponent': 2.0,
 'attached_volume_projection_time_release_floor_fraction': 0.03,
 'attached_volume_projection_time_release_ceiling_fraction': 0.56,
 'attached_volume_projection_recovery_front_enabled': True,
 'attached_volume_projection_recovery_front_start_s': 0.0,
 'attached_volume_projection_recovery_front_exponent': 0.9,
 'attached_volume_projection_recovery_front_min_width_um': 25.0,
 'attached_volume_projection_recovery_front_max_width_mm': 1.8,
 'attached_volume_projection_recovery_front_late_start_s': 120.0,
 'attached_volume_projection_recovery_front_late_tau_s': 650.0,
 'attached_volume_projection_recovery_front_late_ramp_exponent': 0.9,
 'attached_volume_projection_recovery_front_late_max_width_mm': 5.5,
 'attached_volume_projection_recovery_front_late_shape_exponent': 0.7,
 'attached_volume_projection_recovery_front_relaxation': 1.0,
 'attached_volume_projection_bridge_reservoir_enabled': True,
 'attached_volume_projection_bridge_reservoir_counts_as_missing': False,
 'attached_volume_projection_bridge_reservoir_weight': 1.0,
 'attached_volume_projection_bridge_reservoir_inner_margin_mm': 0.1,
 'attached_volume_projection_bridge_reservoir_outer_gap_mm': 0.55,
 'attached_bridge_growth_irreversible_enabled': True,
 'attached_bridge_growth_irreversible_tolerance_ul': 1e-05,
 'attached_visible_feed_partition_enabled': True,
 'attached_visible_feed_min_fraction': 0.12,
 'attached_visible_feed_max_fraction': 0.22,
 'attached_visible_feed_transition_progress': 0.55,
 'attached_visible_feed_transition_width': 0.22,
 'attached_visible_feed_scale_radius_mode': 'contact_blend',
 'attached_visible_feed_contact_blend_exponent': 2.0,
 'attached_visible_feed_profile_constraint_enabled': False,
 'attached_visible_feed_profile_base_width_capillary_lengths': 0.12,
 'attached_visible_feed_profile_fraction_width_capillary_lengths': 0.58,
 'attached_visible_feed_profile_decay_exponent': 1.0,
 'attached_visible_feed_profile_late_volume_boost_factor': 0.18,
 'attached_visible_feed_profile_late_boost_progress': 0.5,
 'attached_visible_feed_profile_late_boost_width': 0.05,
 'attached_visible_feed_subtract_wetted_sphere_cap': False,
 'attached_visible_feed_cap_fraction_uses_corrected_volume': False,
 'attached_neck_boundary_layer_enabled': True,
 'attached_neck_boundary_layer_solver': 'coupled',
 'attached_neck_boundary_layer_min_width_um': 2.0,
 'attached_neck_boundary_layer_max_width_capillary_lengths': 0.75,
 'attached_neck_boundary_layer_relaxation': 0.78,
 'attached_neck_boundary_layer_update_mode': 'residual_mobility',
 'attached_neck_residual_time_s': 1.6,
 'attached_neck_residual_pressure_weight': 0.02,
 'attached_neck_residual_flux_weight': 0.005,
 'attached_neck_residual_volume_lagrange_enabled': False,
 'attached_neck_residual_volume_lagrange_weight': 0.0,
 'attached_neck_residual_max_vertical_speed_um_s': 24.0,
 'attached_neck_residual_max_radial_speed_um_s': 38.0,
 'attached_neck_boundary_layer_solve_rim_height': True,
 'attached_neck_boundary_layer_bvp_nodes': 220,
 'attached_neck_visible_feed_late_multiplier': 1.0,
 'attached_neck_visible_feed_late_start_s': 0.0,
 'attached_neck_visible_feed_late_tau_s': 25.0,
 'attached_neck_visible_feed_late_exponent': 1.0,
 'attached_neck_adaptive_rings_enabled': True,
 'attached_neck_adaptive_rings_fraction': 0.66,
 'attached_neck_adaptive_width_multiplier': 7.0,
 'attached_neck_adaptive_min_window_um': 45.0,
 'attached_neck_adaptive_max_window_mm': 2.2,
 'attached_neck_adaptive_spacing_exponent': 1.95,
 'attached_neck_floor_enabled': False,
 'attached_neck_floor_initial_um': 63.0,
 'attached_neck_floor_late_um': 14.0,
 'attached_neck_floor_start_s': 0.0,
 'attached_neck_floor_tau_s': 75.0,
 'attached_neck_floor_exponent': 2.0,
 'attached_compact_neck_profile_enabled': False,
 'attached_compact_neck_activation_time_s': 0.0,
 'attached_compact_neck_activation_ramp_s': 1.0,
 'attached_compact_neck_bridge_branch_enabled': False,
 'attached_compact_neck_visible_volume_multiplier': 1.0,
 'attached_compact_neck_recovery_power': 2.0,
 'attached_compact_neck_min_width_inner_scale': 0.18,
 'attached_compact_neck_max_width_capillary_lengths': 1.2,
 'attached_compact_neck_left_width_inner_scale': 0.8,
 'attached_compact_neck_left_min_width_inner_scale': 0.14,
 'attached_compact_neck_left_decay_progress': 0.34,
 'attached_compact_neck_left_time_decay_s': 0.0,
 'attached_compact_neck_left_time_decay_exponent': 1.0,
 'attached_compact_neck_rim_height_relaxation': 1.0,
 'attached_compact_neck_bridge_profile': 'power',
 'attached_compact_neck_bridge_shape_exponent': 2.0,
 'attached_compact_neck_bridge_contact_slope_factor': 1.0,
 'attached_outer_deficit_spreading_enabled': False,
 'attached_outer_deficit_spreading_start_s': 1000000000.0,
 'attached_outer_deficit_spreading_ramp_s': 8.0,
 'attached_outer_deficit_spreading_width_capillary_lengths': 1.15,
 'attached_outer_deficit_spreading_inner_guard_mm': 0.0,
 'attached_outer_deficit_spreading_passes': 18,
 'attached_outer_deficit_spreading_blend': 0.42,
 'attached_outer_deficit_spreading_volume_multiplier': 1.0,
 'attached_outer_deficit_spreading_monotone_recovery': True,
 'attached_outer_film_recovery_max_cell_dz_um': 18.0,
 'attached_outer_film_anti_sawtooth_enabled': True,
 'attached_outer_film_anti_sawtooth_start_s': 0.0,
 'attached_outer_film_anti_sawtooth_inner_margin_mm': 0.25,
 'attached_outer_film_anti_sawtooth_outer_margin_mm': 3.0,
 'attached_outer_film_anti_sawtooth_passes': 6,
 'attached_outer_film_anti_sawtooth_alpha': 0.32,
 'attached_outer_film_anti_sawtooth_preserve_volume': True,
 'attached_outer_deficit_soft_lower_enabled': False,
 'attached_outer_deficit_soft_lower_um': 20.0,
 'attached_outer_deficit_soft_lower_slope_um_per_mm': 0.0,
 'attached_outer_deficit_soft_lower_width_mm': 1.25,
 'attached_outer_deficit_soft_lower_repulsion': 0.98,
 'volume_projection_enabled': True,
 'volume_projection_start_widths': 1.05,
 'refined_bridge_mesh_enabled': True,
 'refined_bridge_mesh_inner_mm': 1.8,
 'refined_bridge_mesh_outer_mm': 5.6,
 'refined_bridge_mesh_fraction': 0.76,
 'vertical_mobility_m_per_s_pa': 1.4e-06,
 'radial_mobility_factor': 0.2,
 'mobility_reference_film_thickness_um': 100.0,
 'film_thickness_mobility_exponent': 0.0,
 'subtract_initial_equilibrium_force': True,
 'lubrication_mobility_exponent': 4.0,
 'lubrication_mobility_floor': 5e-05,
 'velocity_smoothing': 0.68,
 'max_vertical_speed_um_s': 0.0,
 'max_radial_speed_um_s': 0.0,
 'use_cox_contact_line_force': True,
 'enable_dynamic_contact_angle': True,
 'contact_angle_deg': 0.0,
 'dynamic_contact_angle_max_deg': 44.64914795782858,
 'dynamic_contact_angle_min_deg': 0.0,
 'contact_line_cox_macro_length_m': 0.002070220026202671,
 'contact_line_cox_slip_length_m': 2e-09,
 'cox_contact_line_force_scale': 1.0,
 'cox_contact_line_activation_time_s': 1.0,
 'cox_contact_line_activation_exponent': 1.0,
 'cox_contact_line_direction_z': -1.0,
 'cox_contact_ring_offset_mm': 0.0,
 'full_bridge_mesh_enabled': True,
 'full_bridge_mesh_bridge_nodes': 96,
 'evolve_attached_bridge_mesh': True,
 'attached_initial_contact_radius_mm': 0.001,
 'attached_initial_rim_radius_mm': 0.05,
 'attached_contact_angle_probe_rings': 1,
 'attached_contact_angle_probe_window_um': 140.0,
 'attached_contact_angle_probe_min_fit_rings': 4,
 'attached_contact_angle_probe_max_fit_rings': 10,
 'attached_contact_line_max_speed_um_s': 150.0,
 'attached_contact_line_bridge_radius_coupling_enabled': True,
 'attached_contact_line_target_uses_visible_feed_partition': False,
 'attached_contact_line_bridge_radius_growth_multiplier': 1.3,
 'attached_contact_line_bridge_radius_pull_only_below_target': True,
 'attached_contact_line_bridge_radius_cap_gap_fraction': 0.3,
 'attached_contact_line_bridge_radius_beyond_target_max_speed_um_s': 4.0,
 'attached_contact_line_bridge_radius_relaxation': 1.0,
 'attached_contact_line_bridge_radius_max_speed_um_s': 500.0,
 'attached_contact_line_allow_recede': False,
 'attached_bridge_relaxation': 0.12,
 'attached_bridge_rim_offset_model': 'capillary_length',
 'attached_bridge_rim_offset_mm': 0.0,
 'attached_bridge_rim_capillary_length_multiplier': 0.82,
 'attached_bridge_rim_transient_offset_mm': 0.0,
 'attached_bridge_rim_transient_decay_time_s': 18.0,
 'attached_bridge_rim_transient_decay_exponent': 1.0,
 'attached_bridge_shape_constraint_enabled': True,
 'attached_bridge_shape_neck_fraction': 0.12,
 'attached_bridge_shape_height_exponent': 1.65,
 'attached_bridge_rim_relaxation_per_step': 0.085,
 'attached_bridge_rim_shift_decay_mm': 0.8,
 'attached_capillary_bridge_solver_enabled': True,
 'attached_capillary_bridge_precursor_fraction': 0.0,
 'attached_capillary_bridge_min_height_um': 0.25,
 'attached_capillary_bridge_nodes': 32,
 'attached_capillary_bridge_enforce_contact_angle': True,
 'attached_capillary_bridge_match_film_slope': True,
 'attached_capillary_bridge_profile_smoothing_passes': 0,
 'attached_capillary_bridge_profile_smoothing_alpha': 0.0,
 'attached_capillary_bridge_profile_max_cell_dz_um': 0.0,
 'attached_capillary_bridge_profile_volume_correction': False,
 'attached_capillary_bridge_profile_remove_local_maxima': False,
 'attached_capillary_bridge_lower_bound_repulsion': 0.45,
 'attached_capillary_bridge_lower_bound_repulsion_length_um': 8.0,
 'attached_capillary_bridge_slope_regularization': 0.0,
 'attached_capillary_bridge_curvature_regularization': 0.0,
 'attached_capillary_bridge_profile_model': 'soft_repulsive_linearized_young_laplace',
 'attached_capillary_bridge_positive_volume_floor': False,
 'attached_capillary_bridge_use_dynamic_min_height': True,
 'attached_bridge_capillary_shoulder_enabled': True,
 'attached_bridge_capillary_shoulder_profile': 'contact_angle_meniscus',
 'attached_bridge_capillary_shoulder_min_width_mm': 0.16,
 'attached_bridge_capillary_shoulder_max_width_mm': 0.55,
 'attached_bridge_capillary_shoulder_width_depth_exponent': 1.0,
 'attached_bridge_capillary_shoulder_drop_exponent': 3.0,
 'attached_bridge_capillary_shoulder_contact_width_fraction': 0.22,
 'attached_bridge_capillary_shoulder_relaxation': 1.0,
 'attached_film_radial_remesh_enabled': True,
 'attached_film_radial_remesh_exponent': 1.15,
 'attached_film_height_regularization_per_step': 0.0,
 'attached_film_height_regularization_width_mm': 0.0,
 'attached_mesh_mobility_startup_time_s': 4.0,
 'attached_mesh_mobility_startup_exponent': 0.75,
 'attached_mesh_mobility_floor': 0.55,
 'attached_feed_limiter_start_time_s': 20.0,
 'attached_feed_limiter_start_missing_ul': 0.5,
 'attached_feed_limiter_capacity_multiplier': 1.25,
 'attached_feed_limiter_growth_time_s': 80.0,
 'attached_feed_limiter_growth_exponent': 0.8,
 'attached_feed_limiter_max_missing_ul': 1.8,
 'min_height_um': 28.0,
 'dynamic_min_height_enabled': False,
 'dynamic_min_height_late_um': 14.0,
 'dynamic_min_height_start_s': 100.0,
 'dynamic_min_height_tau_s': 1000.0,
 'dynamic_min_height_exponent': 1.0,
 'max_height_um': 300.0,
 'snapshot_times_s': (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
 'bridge_table_volume_ul': (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 55.0),
 'bridge_table_radius_mm': (1.0, 1.12, 1.23, 1.38, 1.65, 1.92, 2.28, 2.82, 3.35, 4.12, 5.02, 5.48),
 'bridge_table_head_mm': (9.8, 8.0, 6.35, 4.9, 3.55, 2.75, 2.08, 1.45, 1.02, 0.68, 0.35, 0.22),
 'bridge_table_head_scale': 1.0}


ACTIVATED_CORE_SETTINGS = {'AUTHORITATIVE_TRUE_BRIDGE_VOLUME_UL': None,
 'ENFORCE_EXACT_AXISYMMETRIC_PR35': True,
 'AXISYMMETRY_TOLERANCE_M': 1e-11,
 'GLOBAL_VELOCITY_CLIPPING_ENABLED': False,
 'POSTSOLVE_CONTACT_SPEED_OVERWRITE_ENABLED': False,
 'FREE_ANGLE_THETA_MAX_ENABLED': True,
 'MASS_LIMITED_CONTACT_LINE_ENABLED': True,
 'MASS_SUPPLY_CONTACT_REACTION_ENABLED': True,
 'INCLUDE_YOUNG_WALL_FORCE': False,
 'INITIALIZE_CONTACT_MOMENTUM_FROM_COX_GEOMETRY': False,
 'COX_FORCE_LAW': 'full_cosine',
 'INITIAL_CONTACT_MOMENTUM_M_S': 0.0,
 'IMPLICIT_COX_FORCE_SOLVE_ENABLED': True,
 'IMPLICIT_CAPILLARY_STIFFNESS_ENABLED': True,
 'IMPLICIT_CAPILLARY_NORMAL_PROJECTION_ENABLED': False,
 'IMPLICIT_CAPILLARY_STIFFNESS_AT_CONTACT_LINE': True,
 'TETRA_INTERIOR_GRID': 'edge_fan',
 'SPHERE_WEDGE_LUBRICATION_ENABLED': False,
 'SPHERE_WEDGE_UNRESOLVED_ONLY': False,
 'WALL_LUBRICATION_DRAG_FACTOR': 1.0,
 'LUBRICATION_RESISTANCE_MODEL': 'none',
 'LUBRICATION_RESISTANCE_COEFFICIENT': 0.0,
 'ADAPTIVE_INERTIA_BLEND_ENABLED': False,
 'THROUGH_GAP_VERTICAL_ELEMENTS': 6,
 'SINGLE_MATERIAL_JUNCTION_RING_ENABLED': True,
 'SINGLE_MATERIAL_JUNCTION_EXTENDED_SEED_ENABLED': True,
 'COX_DYNAMIC_ANGLE_CEILING_ENABLED': False,
 'CONTACT_LINE_SUPPLY_LIMIT_ENABLED': False,
 'FILM_PRESSURE_FLUX_CONTACT_LINE_CAP_ENABLED': False,
 'ONEPOINT_BRIDGE_ALE_RESAMPLING_ENABLED': True}


_FLUX_TIME_S = 0.0


def _unbounded_supply(*args, **kwargs):
    # Exact native onepoint supply callback: no separate trajectory/cap.
    return (math.inf, 0.0, 0.0, 0.0, 0.0, 0.0)


def _install_native_case29_observer(core):
    """Retain the original zero/default diagnostic columns around the solve.

    The old source_bridge_core import installed this observer before the fast
    execution cache and local-closure observers.  It changes no force, field,
    geometry or acceptance decision.  No legacy source module is required.
    """
    original = core.solve_tetra_velocity
    if getattr(original, "_portable_case29_observer", False):
        return

    @wraps(original)
    def solve_with_owned_diagnostics(*args, **kwargs):
        global _FLUX_TIME_S
        if len(args) >= 5:
            _FLUX_TIME_S = float(args[4])
        elif "time_s" in kwargs:
            _FLUX_TIME_S = float(kwargs["time_s"])
        velocity, diagnostics = original(*args, **kwargs)
        state = args[0]
        case29_diag = {
            "case29_neck_concentration": 0.0,
            "case29_local_capture_ul": 0.0,
            "case29_neck_min_radius_mm": 0.0,
            "case29_volume_residual_ul": 0.0,
            "case29_neck_rings": 0.0,
            "case29_recovery_width_mm": 0.0,
            "case29_recovery_local_share": 0.0,
            "case29_recovery_late_progress": 0.0,
            "case29_recovery_target_ul": 0.0,
            "case29_recovery_amplitude_um": 0.0,
        }
        case29_diag.update(getattr(state, "case29_last_diag", {}))
        diagnostics.update(case29_diag)
        return velocity, diagnostics

    solve_with_owned_diagnostics._portable_case29_observer = True
    core.solve_tetra_velocity = solve_with_owned_diagnostics


def configure(core, base, *, h0_um=300.0, film_radial_nodes=168,
              gap_elements=6, azimuthal_sectors=32, integration_dt_s=None,
              case_name="case_thinfilmbridge", out_dir=None):
    """Return the resolved native baseline config and activate its core flags.

    ``core`` and ``base`` contain the case's inline functions/classes; they are
    not private modules read from another case.  The independent full-domain
    driver still owns actual timestep selection, motion and acceptance.
    This extraction exposes the validated300um material/geometry baseline;
    newphysical setups need their configuration explicitly established.
    """
    if not math.isfinite(float(h0_um)) or float(h0_um) != 300.0:
        raise ValueError("This standalone baseline uses h0_um=300; provide a separately validated physical configuration for another height")
    if int(film_radial_nodes) != film_radial_nodes or int(film_radial_nodes) < 8:
        raise ValueError("film_radial_nodes must be an integer of at least8")
    if int(gap_elements) != gap_elements or int(gap_elements) < 1:
        raise ValueError("gap_elements must be a positive integer")
    if int(azimuthal_sectors) != azimuthal_sectors or int(azimuthal_sectors) < 8:
        raise ValueError("azimuthal_sectors must be an integer of at least8")
    if integration_dt_s is not None and (not math.isfinite(float(integration_dt_s)) or float(integration_dt_s) <= 0.0):
        raise ValueError("integration_dt_s must be positive and finite")
    values = dict(RESOLVED_BASELINE_CONFIGURATION)
    values.update(profile_nodes=int(film_radial_nodes),
                  azimuthal_nodes=int(azimuthal_sectors),
                  dt_s=None if integration_dt_s is None else float(integration_dt_s))
    config = base.RealMeshEvolutionConfig(**values)
    for name, value in ACTIVATED_CORE_SETTINGS.items():
        setattr(core, name, value)
    core.THROUGH_GAP_VERTICAL_ELEMENTS = int(gap_elements)
    core.mass_limited_contact_line_speed_cap = _unbounded_supply
    # The native activator reset this diagnostic continuation state before
    # constructing a fresh mesh.  Preserve that reset for repeat invocations.
    core.free_angle_theta_core.reset()
    for namespace in (core, base):
        namespace.CASE_STEM = str(case_name)
        namespace.CASE_LABEL = str(case_name)
        namespace.OUTPUT_PREFIX = "case153"
        namespace.TETRA_DIR_NAME = "mesh_states_tetra_volume"
        if out_dir is not None:
            namespace.OUT_DIR = Path(out_dir)
    _install_native_case29_observer(core)
    return config
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_configuration'] = 13510

# ========================================================================
# Inline source: _portable_audit
# ========================================================================
_INLINE_SOURCE['_thinfilmbridge_audit'] = r'''"""Portable independent audit for the standalone thin-film/bridge case.

The original reference operator builders and force/Blend audit bodies are
readable Python below. They are independent of the public components used
by the solver. Original geometry/film auditors are supplied by the case's
inline module namespaces, without importing a private case directory.

Source digests record provenance only; there are no expected source hashes,
version checks, compatibility fingerprints, or timestep acceptance changes.
"""
from __future__ import annotations

from collections import ChainMap
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse


# Unchanged independent reference builders (ddgclib PR33/PR35).
def _axisymmetric_ring_indices(
    points: np.ndarray,
    *,
    tolerance_m: float = 1.0e-11,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return cylindrical radii and one ring index per spatial point."""

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_points, 3)")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius = np.hypot(pts[:, 0], pts[:, 1])
    meridian = np.column_stack((radius, pts[:, 2]))
    keys = np.rint(meridian / tolerance).astype(np.int64)
    _unique, ring = np.unique(keys, axis=0, return_inverse=True)
    ring_count = int(np.max(ring)) + 1 if len(ring) else 0
    return radius, ring, ring_count


def _exact_axisymmetric_velocity_transform(
    points: np.ndarray,
    constrained_dofs: np.ndarray,
    *,
    tangent_vertex_directions: np.ndarray | None = None,
    tolerance_m: float = 1.0e-11,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Return a Cartesian velocity basis for an axisymmetric node set.

    Vertices of a revolved tetra mesh are grouped by their common ``(r, z)``
    meridian coordinate.  Each unconstrained off-axis ring receives one
    radial and one axial velocity degree of freedom.  Axis vertices retain
    only axial velocity, which is the regular axisymmetric limit.  A nonzero
    tangent direction replaces the two meridional velocity degrees of freedom
    by one sliding degree of freedom, allowing a contact-line no-penetration
    condition to be imposed in the saddle-point system rather than projected
    afterward.

    ``points`` may contain either the P1 mesh vertices or the complete P2
    velocity-node set (vertices followed by tetra-edge midpoints).  Thus the
    same construction constrains every Taylor--Hood velocity degree of
    freedom, not merely the returned vertex velocities.
    """

    pts = np.asarray(points, dtype=float)
    constrained = np.asarray(constrained_dofs, dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (n_vertices, 3)")
    if constrained.shape != (3 * len(pts),):
        raise ValueError("constrained_dofs must contain three entries per vertex")
    tolerance = max(float(tolerance_m), 64.0 * np.finfo(float).eps)
    radius, geometric_ring, _geometric_ring_count = _axisymmetric_ring_indices(
        pts, tolerance_m=tolerance
    )

    vertex_constrained = constrained.reshape((-1, 3))
    if np.any(vertex_constrained != vertex_constrained[:, :1]):
        raise ValueError(
            "Exact axisymmetric reduction currently requires whole-vertex constraints"
        )
    vertex_fixed = vertex_constrained[:, 0]

    tangent = None
    tangent_active = np.zeros(len(pts), dtype=bool)
    if tangent_vertex_directions is not None:
        tangent = np.asarray(tangent_vertex_directions, dtype=float)
        if tangent.shape != pts.shape:
            raise ValueError("tangent_vertex_directions must match points")
        tangent_norm = np.linalg.norm(tangent, axis=1)
        tangent_active = tangent_norm > 1.0e-14
        tangent = tangent.copy()
        tangent[tangent_active] /= tangent_norm[tangent_active, None]

    # Coincident geometric nodes may legitimately belong to different
    # boundary spaces (for example a fixed solid seed node and a free PR37
    # contact-line node).  Pressure remains one coefficient per geometric
    # (r,z) ring, but velocity groups must also respect fixed/free and
    # tangent/free classifications.
    velocity_key = np.column_stack(
        (
            geometric_ring,
            vertex_fixed.astype(np.int8),
            tangent_active.astype(np.int8),
        )
    )
    _unique_velocity_key, ring = np.unique(
        velocity_key, axis=0, return_inverse=True
    )
    ring_count = int(np.max(ring)) + 1 if len(ring) else 0

    radial_column = np.full(ring_count, -1, dtype=int)
    axial_column = np.full(ring_count, -1, dtype=int)
    tangent_column = np.full(ring_count, -1, dtype=int)
    velocity_dofs = 0
    for group in range(ring_count):
        members = np.flatnonzero(ring == group)
        if members.size == 0 or vertex_fixed[members[0]]:
            continue
        if tangent_active[members[0]]:
            tangent_column[group] = velocity_dofs
            velocity_dofs += 1
            continue
        if float(np.mean(radius[members])) > 2.0 * tolerance:
            radial_column[group] = velocity_dofs
            velocity_dofs += 1
        axial_column[group] = velocity_dofs
        velocity_dofs += 1

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for vertex in range(len(pts)):
        group = int(ring[vertex])
        if vertex_fixed[vertex]:
            continue
        if tangent_column[group] >= 0:
            assert tangent is not None
            column = int(tangent_column[group])
            for component in range(3):
                value = float(tangent[vertex, component])
                if abs(value) > 1.0e-15:
                    rows.append(3 * vertex + component)
                    columns.append(column)
                    values.append(value)
            continue
        if radial_column[group] >= 0:
            inverse_radius = 1.0 / max(float(radius[vertex]), tolerance)
            column = int(radial_column[group])
            rows.extend((3 * vertex, 3 * vertex + 1))
            columns.extend((column, column))
            values.extend(
                (
                    float(pts[vertex, 0]) * inverse_radius,
                    float(pts[vertex, 1]) * inverse_radius,
                )
            )
        if axial_column[group] >= 0:
            rows.append(3 * vertex + 2)
            columns.append(int(axial_column[group]))
            values.append(1.0)

    velocity_transform = sparse.coo_matrix(
        (values, (rows, columns)),
        shape=(3 * len(pts), velocity_dofs),
    ).tocsr()
    return velocity_transform, ring


def _tet_shape_gradients(
    points: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return valid-tet mask, volumes, and linear shape-function gradients."""

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    if tet_arr.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0), np.zeros((0, 4, 3))
    tet_pts = pts[tet_arr]
    p0 = tet_pts[:, 0]
    p1 = tet_pts[:, 1]
    p2 = tet_pts[:, 2]
    p3 = tet_pts[:, 3]
    triple = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    sign = np.where(triple >= 0.0, 1.0, -1.0)
    volumes = np.abs(triple) / 6.0
    volume_grads = np.empty((tet_arr.shape[0], 4, 3), dtype=float)
    volume_grads[:, 1] = sign[:, None] * np.cross(p2 - p0, p3 - p0) / 6.0
    volume_grads[:, 2] = sign[:, None] * np.cross(p3 - p0, p1 - p0) / 6.0
    volume_grads[:, 3] = sign[:, None] * np.cross(p1 - p0, p2 - p0) / 6.0
    volume_grads[:, 0] = -np.sum(volume_grads[:, 1:], axis=1)
    valid = np.isfinite(volumes) & (volumes > 1.0e-30)
    gradients = np.zeros_like(volume_grads)
    gradients[valid] = volume_grads[valid] / volumes[valid, None, None]
    return valid, volumes, gradients


def _normalize_viscous_form(viscous_form: str) -> str:
    """Return the canonical tetra viscous bilinear-form name."""

    form = str(viscous_form).strip().lower()
    if form in {
        "vector_laplacian",
        "laplacian",
        "component_gradient",
        "grad_grad",
    }:
        return "vector_laplacian"
    if form in {
        "symmetric_gradient",
        "cauchy",
        "newtonian_cauchy",
        "strain_rate",
        "2d_d",
    }:
        return "symmetric_gradient"
    raise ValueError(
        "viscous_form must be 'vector_laplacian' or 'symmetric_gradient'"
    )


def tetra_viscous_stiffness_matrix(
    points: np.ndarray,
    tets: np.ndarray,
    viscosity_pa_s: float | np.ndarray,
    *,
    viscous_form: str = "vector_laplacian",
) -> sparse.csr_matrix:
    """Assemble a linear-tetra viscous operator.

    ``vector_laplacian`` preserves the historical component-wise form
    ``mu*integral(grad(u):grad(v))``.  ``symmetric_gradient`` assembles the
    Newtonian Cauchy-stress form ``2*mu*integral(D(u):D(v))``.  The two bulk
    operators are equivalent only after using exact incompressibility together
    with boundary conditions that remove the integration-by-parts boundary
    term; they are not generally interchangeable on a traction-free surface.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = pts.shape[0]
    if not np.any(valid):
        return sparse.csr_matrix((3 * n_vertices, 3 * n_vertices), dtype=float)
    tet_nodes = tet_arr[valid]
    tet_volumes = volumes[valid]
    tet_gradients = gradients[valid]
    mu = np.asarray(viscosity_pa_s, dtype=float)
    if mu.ndim == 0:
        mu_tet = np.full(tet_nodes.shape[0], float(mu), dtype=float)
    elif mu.shape == (tet_arr.shape[0],):
        mu_tet = mu[valid]
    else:
        raise ValueError("viscosity_pa_s must be scalar or one value per tetrahedron.")
    form = _normalize_viscous_form(viscous_form)
    gradient_dot = np.einsum("tia,tja->tij", tet_gradients, tet_gradients)
    if form == "vector_laplacian":
        local = (
            mu_tet[:, None, None]
            * tet_volumes[:, None, None]
            * gradient_dot
        )
        rows = np.repeat(tet_nodes, 4, axis=1).reshape(-1)
        cols = np.tile(tet_nodes, (1, 4)).reshape(-1)
        scalar = sparse.coo_matrix(
            (local.reshape(-1), (rows, cols)),
            shape=(n_vertices, n_vertices),
        ).tocsr()
        return sparse.kron(
            scalar, sparse.eye(3, format="csr"), format="csr"
        )

    # With the node-major component ordering (i,a),
    #
    #   2 D(N_i e_a):D(N_j e_b)
    #     = delta_ab grad(N_i).grad(N_j)
    #       + d_b(N_i) d_a(N_j).
    #
    # This directly assembles the full 12-by-12 elemental Cauchy-stress block
    # and therefore retains the component coupling absent from the historical
    # vector Laplacian.
    # Assemble one component block at a time.  Materializing the full
    # ``(n_tet,4,3,4,3)`` tensor plus matching COO indices has a large transient
    # memory cost on the refined bridge meshes, while the nine 4-by-4 blocks
    # below are algebraically identical.
    weighted_volume = mu_tet * tet_volumes
    node_rows = np.repeat(tet_nodes, 4, axis=1).reshape(-1)
    node_columns = np.tile(tet_nodes, (1, 4)).reshape(-1)
    matrix = sparse.csr_matrix(
        (3 * n_vertices, 3 * n_vertices), dtype=float
    )
    for component_a in range(3):
        for component_b in range(3):
            local = (
                tet_gradients[:, :, component_b, None]
                * tet_gradients[:, None, :, component_a]
            )
            if component_a == component_b:
                local = local + gradient_dot
            local *= weighted_volume[:, None, None]
            block = sparse.coo_matrix(
                (
                    local.reshape(-1),
                    (
                        3 * node_rows + component_a,
                        3 * node_columns + component_b,
                    ),
                ),
                shape=(3 * n_vertices, 3 * n_vertices),
            ).tocsr()
            matrix = matrix + block
    matrix.eliminate_zeros()
    return matrix


def tet_vertex_divergence_matrix(
    points: np.ndarray,
    tets: np.ndarray,
) -> sparse.csr_matrix:
    """Assemble the weak P1 velocity-to-vertex-pressure divergence matrix.

    The previous one-pressure-per-tetra projection is an unstable P1/P0 pair
    on these unstructured meshes and develops checkerboard pressure modes.
    Vertex pressure gives a continuous P1 projection with one constant null
    mode, removed by the projection regularization.
    """

    pts = np.asarray(points, dtype=float)
    tet_arr = np.asarray(tets, dtype=int).reshape((-1, 4))
    valid, volumes, gradients = _tet_shape_gradients(pts, tet_arr)
    n_vertices = len(pts)
    if not np.any(valid):
        return sparse.csr_matrix((n_vertices, 3 * n_vertices), dtype=float)
    nodes = tet_arr[valid]
    local = (
        volumes[valid, None, None, None]
        * 0.25
        * np.broadcast_to(
            gradients[valid, None, :, :],
            (len(nodes), 4, 4, 3),
        )
    )
    rows = np.broadcast_to(nodes[:, :, None, None], local.shape).reshape(-1)
    cols = np.broadcast_to(
        3 * nodes[:, None, :, None] + np.arange(3)[None, None, None, :],
        local.shape,
    ).reshape(-1)
    return sparse.coo_matrix(
        (local.reshape(-1), (rows, cols)),
        shape=(n_vertices, 3 * n_vertices),
    ).tocsr()


def cotangent_surface_tension_stiffness(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> sparse.csr_matrix:
    """Frozen-cotangent Hessian used for implicit capillary motion.

    For one geometry, the DDG force is ``F_gamma = -K_gamma x``.  A backward
    Euler position update ``x_new = x + dt*u`` therefore contributes
    ``dt*K_gamma`` to the velocity-system stiffness.  The returned matrix is
    ``K_gamma``; callers apply their own timestep.
    """

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int).reshape((-1, 3))
    n_vertices = len(pts)
    if face_arr.size == 0:
        return sparse.csr_matrix((3 * n_vertices, 3 * n_vertices))
    tri = pts[face_arr]
    area2 = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    valid = area2 > 1.0e-30
    face_arr = face_arr[valid]
    tri = tri[valid]
    area2 = area2[valid]

    def cot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", u, v) / area2

    cot_a = cot(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cot_b = cot(tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 1])
    cot_c = cot(tri[:, 0] - tri[:, 2], tri[:, 1] - tri[:, 2])
    edge_i = np.concatenate((face_arr[:, 1], face_arr[:, 2], face_arr[:, 0]))
    edge_j = np.concatenate((face_arr[:, 2], face_arr[:, 0], face_arr[:, 1]))
    weight = 0.5 * float(surface_tension_n_m) * np.concatenate(
        (cot_a, cot_b, cot_c)
    )
    rows = np.concatenate((edge_i, edge_j, edge_i, edge_j))
    cols = np.concatenate((edge_i, edge_j, edge_j, edge_i))
    data = np.concatenate((weight, weight, -weight, -weight))
    scalar = sparse.coo_matrix(
        (data, (rows, cols)), shape=(n_vertices, n_vertices)
    ).tocsr()
    return sparse.kron(scalar, sparse.eye(3, format="csr"), format="csr")


# Unchanged native independent force/motion checks.
def maximum(value):
    return float(np.max(np.abs(value), initial=0.))


def direct_cauchy_force(nodes, cells, velocity, viscosity):
    """Independent element-stress scatter, without the viscous matrix kernel."""
    points = nodes[cells]
    edges = points[:, 1:] - points[:, :1]
    volumes = np.abs(np.linalg.det(edges)) / 6.0
    valid = np.isfinite(volumes) & (volumes > 1e-30)
    cells, edges, volumes = cells[valid], edges[valid], volumes[valid]
    inverse = np.linalg.solve(edges, np.broadcast_to(np.eye(3), edges.shape))
    gradients = np.empty((len(cells), 4, 3))
    gradients[:, 1:] = inverse.transpose(0, 2, 1)
    gradients[:, 0] = -gradients[:, 1:].sum(axis=1)
    grad_u = np.einsum("tia,tib->tab", velocity[cells], gradients)
    mu = np.asarray(viscosity)
    if mu.ndim:
        mu = mu[valid, None, None]
    stress = mu * (grad_u + grad_u.transpose(0, 2, 1))
    element_force = -volumes[:, None, None] * np.einsum("tab,tib->tia", stress, gradients)
    force = np.zeros_like(nodes)
    np.add.at(force, cells.ravel(), element_force.reshape((-1, 3)))
    return force


def csr(data, prefix, suffix=""):
    if prefix == "implicit_fnum_matrix":
        suffix = "_n_s_m"
    return sparse.csr_matrix((data[prefix + "_data" + suffix], data[prefix + "_indices"],
                              data[prefix + "_indptr"]), shape=tuple(data[prefix + "_shape"]))


def rebuild_inertia(data, nodes, T):
    """Independently assemble the consistent P1 matrix on the saved mass mesh."""
    nodal = data["implicit_nodal_mass_kg"]
    mass = np.repeat(nodal, 3)
    if "implicit_consistent_scalar_mass_data_kg" not in data:
        if str(data.get("mass_discretization", "lumped")) != "lumped":
            raise ValueError("Missing consistent P1 mass snapshot")
        return sparse.diags(mass, format="csr"), sparse.diags(T.power(2).T @ mass, format="csr"), []
    cells = data["implicit_mass_assembly_tets"]
    x = nodes[cells]
    e1, e2, e3 = np.moveaxis(x[:, 1:] - x[:, :1], 1, 0)
    # Rebuild the geometric masses with the scalar triple product. An LU
    # determinant rounds differently on the thinnest bridge tetrahedra.
    volume = np.abs(np.einsum("ij,ij->i", e1, np.cross(e2, e3)))/6
    element_mass = float(data["implicit_mass_density_kg_m3"])*volume
    rows = np.repeat(cells, 4, axis=1).ravel()
    columns = np.tile(cells, (1, 4)).ravel()
    blocks = element_mass[:, None, None]*(np.eye(4)+1)/20
    raw = np.bincount(cells.ravel(), weights=np.repeat(element_mass/4, 4), minlength=len(nodes))
    matrix = sparse.coo_matrix((blocks.ravel(), (rows, columns)), shape=(len(nodes), len(nodes))).tocsr()
    matrix += sparse.diags(np.maximum(1e-18-raw, 0.))
    full = sparse.kron(matrix, sparse.eye(3), format="csr")
    reduced = (T.T @ (full @ T)).tocsr()
    checks = (
        ("scalar consistent mass", matrix, csr(data, "implicit_consistent_scalar_mass", "_kg")),
        ("generalized consistent mass", reduced, csr(data, "implicit_consistent_generalized_mass", "_kg")),
    )
    failures = [label for label, expected, actual in checks
                if maximum((expected-actual).data) > max(1e-30, 5e-12*maximum(expected.data))]
    if not np.allclose(nodal, np.asarray(matrix.sum(axis=1)).ravel(), rtol=5e-12, atol=1e-30):
        failures.append("nodal mass row sums differ from the independently assembled inertia")
    return full, reduced, failures


def rebuild_capillary_matrix(data):
    nodes = data["implicit_assembly_nodes_m"]
    count = int(data["implicit_n_surface_count"])
    surface = nodes[count:2*count]
    faces = data["implicit_surface_faces"]
    matrix = cotangent_surface_tension_stiffness(
        surface, faces, float(data["implicit_surface_tension_n_m"])).tocsr()
    if bool(data["implicit_fnum_normal_projection"]):
        normals = np.zeros_like(surface)
        face_normals = np.cross(surface[faces[:, 1]]-surface[faces[:, 0]],
                                surface[faces[:, 2]]-surface[faces[:, 0]])
        for local in range(3):
            np.add.at(normals, faces[:, local], face_normals)
        lengths = np.linalg.norm(normals, axis=1)
        normals[lengths > 1e-30] /= lengths[lengths > 1e-30, None]
        projection = sparse.block_diag([np.outer(n, n) for n in normals], format="csr")
        matrix = (projection.T @ matrix @ projection).tocsr()
    coo = matrix.tocoo()
    if not bool(data["implicit_fnum_contact_rows_included"]):
        contact = np.zeros(count, bool)
        contact[data["implicit_contact_surface_ids"]] = True
        keep = ~(contact[coo.row//3] | contact[coo.col//3])
        coo = sparse.coo_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=coo.shape)
    weight = float(data["blend_beta_gamma"]) if "blend_beta_gamma" in data else 1.0
    return sparse.coo_matrix((weight*float(data["implicit_dt_s"])*coo.data,
                              (coo.row+3*count, coo.col+3*count)),
                             shape=(3*len(nodes), 3*len(nodes))).tocsr()


def audit_pr35_pressure(data, nodes, cells, T, B, viscous, numerical, mass, theta, dt, A, y, nv, npres):
    """Rebuild the full pressure blocks and gravity-balanced continuity row."""
    failures = []
    if any(name.startswith(("reynolds_", "fast_fix_")) for name in data.files):
        failures.append("saved primary contains a Reynolds film closure")
    tolerance = float(data["implicit_axisymmetry_tolerance_m"])
    _, ring, count = _axisymmetric_ring_indices(nodes, tolerance_m=tolerance)
    if (nv, npres) != (T.shape[1], count):
        return dict(passed=False, failures=failures + ["unexpected full PR35 basis dimensions"])
    Q = sparse.csr_matrix((np.ones(len(nodes)), (np.arange(len(nodes)), ring)),
                          shape=(len(nodes), count))
    G = (Q.T @ B @ T).tocsr()
    valid, volumes, gradients = _tet_shape_gradients(nodes, cells)
    volume, grad, tets = volumes[valid], gradients[valid], cells[valid]
    viscosity = float(np.asarray(data["implicit_viscosity_pa_s"]).reshape(-1)[0])
    density = float(np.sum(data["implicit_nodal_mass_kg"])) / np.sum(volume)
    # Analytic quartic MINI bubble integrals and local symmetric-gradient solve.
    gradient_integral = (65536.0 / 15120.0) * volume[:, None, None] * (grad.transpose(0, 2, 1) @ grad)
    bubble_mass = (65536.0 / 415800.0) * volume
    scalar = viscosity * np.trace(gradient_integral, axis1=1, axis2=2) + density * bubble_mass / dt
    bubble_momentum = viscosity * gradient_integral + scalar[:, None, None] * np.eye(3)
    bubble_divergence = -(32.0 / 105.0) * volume[:, None, None] * grad
    local = bubble_divergence @ np.linalg.solve(bubble_momentum, bubble_divergence.transpose(0, 2, 1))
    stabilization = sparse.coo_matrix(
        (local.ravel(), (np.repeat(tets, 4, axis=1).ravel(), np.tile(tets, (1, 4)).ravel())),
        shape=(len(nodes), len(nodes))).tocsr()
    free = ~data["implicit_constrained_dofs"]
    diagonal = mass / dt + theta * viscous.diagonal() + numerical.diagonal()
    B_free = B[:, free]
    schur = B_free @ sparse.diags(1.0 / np.maximum(np.abs(diagonal[free]), 1e-300)) @ B_free.T
    pressure_scale = float(np.mean(np.abs((schur + stabilization).diagonal())))
    pin = max(1e-12 * max(pressure_scale, 1e-30), 1e-30)
    pressure_block = -(Q.T @ (stabilization + pin * sparse.eye(len(nodes), format="csr")) @ Q)
    pressure_slice = slice(nv, nv + npres)
    errors = {}
    for name, actual, expected, atol in (
            ("pressure_gradient", A[:nv, pressure_slice], G.T, 1e-23),
            ("full_continuity", A[pressure_slice, :nv], dt * G, 1e-25),
            ("full_MINI_and_pin", A[pressure_slice, pressure_slice], pressure_block, 1e-30)):
        error = maximum((actual - expected).data)
        bound = max(atol, 5e-10 * maximum(expected.data))
        errors[name] = dict(maximum_absolute_error=error, tolerance=bound)
        if not np.isfinite(error) or error > bound:
            failures.append(name + " differs from full PR35 rebuild")
    pressure = data["implicit_pressure_pa"]
    pressure_error = maximum(Q @ y[pressure_slice] - pressure)
    if not np.isfinite(pressure_error) or pressure_error > max(1e-12, 5e-12 * maximum(pressure)):
        failures.append("saved pressure differs from the full P1 ring pressure")
    # Infer gravity independently from the applied nodal loads. The
    # stabilization load excludes the pin and is reduced only after assembly.
    gravity = 1e-6 * np.sum(data["implicit_gravity_force_uN"], axis=0) / np.sum(data["implicit_nodal_mass_kg"])
    physical_density = float(data.get("implicit_mass_density_kg_m3", density))
    expected_ph = -physical_density * (nodes @ gravity)
    expected_rhs = -np.asarray(Q.T @ (stabilization @ expected_ph)).ravel()
    actual_rhs = data["implicit_mixed_velocity_rhs"][pressure_slice]
    continuity_rhs = maximum(actual_rhs)
    rhs_error = maximum(actual_rhs - expected_rhs)
    if not np.isfinite(rhs_error) or rhs_error > min(1e-16, max(1e-25, 5e-9 * maximum(expected_rhs))):
        failures.append("full PR35 continuity RHS differs from the hydrostatic MINI load")
    if np.any(gravity) and not np.allclose(data.get("implicit_hydrostatic_pressure_pa", np.nan),
                                          expected_ph, rtol=5e-12, atol=1e-12):
        failures.append("hydrostatic reference differs from applied gravity")
    weak_rate = float(np.sum(B @ data["implicit_new_velocity_m_s"].ravel()))
    if not np.isfinite(weak_rate) or abs(weak_rate) > 1e-16:
        failures.append("saved velocity exceeds the full PR35 global weak-volume-rate bound")
    return dict(passed=not failures, failures=failures, full_pressure_unknown_count=count,
                matrix_checks=errors, pressure_reconstruction_error_pa=pressure_error,
                continuity_rhs_linf_m3_s=continuity_rhs, continuity_rhs_error_linf_m3_s=rhs_error,
                global_weak_volume_rate_m3_s=weak_rate,
                reconstructed_pressure_pin=pin)


def audit_force_step(path):
    failures = []
    with np.load(path) as data:
        nodes, cells = data["implicit_assembly_nodes_m"], data["implicit_assembly_tets"]
        old, new = data["implicit_old_velocity_m_s"], data["implicit_new_velocity_m_s"]
        dt = float(data["implicit_dt_s"])
        T, _ = _exact_axisymmetric_velocity_transform(
            nodes, data["implicit_constrained_dofs"],
            tangent_vertex_directions=data["implicit_tangent_vertex_directions"],
            tolerance_m=float(data["implicit_axisymmetry_tolerance_m"]))
        mass = np.repeat(data["implicit_nodal_mass_kg"], 3)
        inertia, Mr, mass_failures = rebuild_inertia(data, nodes, T)
        failures.extend(mass_failures)
        factor = sparse.linalg.splu(Mr.tocsc())
        qold = factor.solve(np.asarray(T.T @ (inertia @ old.ravel())).ravel())
        a = data["implicit_generalized_acceleration_used_m_s2"]
        predicted = np.asarray(T @ (qold+dt*a)).reshape(nodes.shape)
        viscous = tetra_viscous_stiffness_matrix(nodes, cells, data["implicit_viscosity_pa_s"],
                                                viscous_form=str(data["implicit_viscous_form"]))
        theta = float(data["blend_theta_mu"]) if "blend_theta_mu" in data else 1.0
        projected_old = np.asarray(T @ qold).reshape(nodes.shape)
        physical_viscous_velocity = new if theta == 1.0 else (1.0-theta)*projected_old+theta*new
        viscosity_check = (-viscous @ physical_viscous_velocity.ravel()).reshape(nodes.shape)*1e6
        stress_check = direct_cauchy_force(nodes, cells, physical_viscous_velocity, data["implicit_viscosity_pa_s"]) * 1e6
        stress_error = maximum(stress_check - data["implicit_viscous_force_uN"])
        stress_tolerance = max(5e-9, 5e-9 * maximum(stress_check))
        if str(data["implicit_viscous_form"]) != "symmetric_gradient":
            failures.append("primary viscosity is not symmetric-gradient Cauchy")
        if not np.isfinite(stress_error) or stress_error > stress_tolerance:
            failures.append("viscous force differs from independent element Cauchy stress")
        B = tet_vertex_divergence_matrix(nodes, cells)
        pressure_check = (-B.T @ data["implicit_pressure_pa"]).reshape(nodes.shape)*1e6
        stored_matrix = csr(data, "implicit_fnum_matrix")
        matrix_check = rebuild_capillary_matrix(data)
        matrix_error = maximum((stored_matrix-matrix_check).data)
        numerical_check = (-matrix_check @ new.ravel()).reshape(nodes.shape)*1e6
        stored_numerical_check = (-stored_matrix @ new.ravel()).reshape(nodes.shape)*1e6
        applied_check = (data["implicit_heron_force_uN"]+data["implicit_cox_force_uN"]
                         +data["implicit_gravity_force_uN"]+data["implicit_contact_reaction_force_uN"])
        for label, actual, expected, absolute in (
            ("generalized mass", data["implicit_generalized_mass_kg"], Mr.diagonal(), 1e-30),
            ("projected history", data["implicit_generalized_old_velocity_m_s"], qold, 1e-14),
            ("implicit viscosity", data["implicit_viscous_force_uN"], viscosity_check, 1e-14),
            ("PR33 pressure", data["implicit_pressure_force_uN"], pressure_check, 1e-14),
            ("new-velocity Fnum", data["implicit_numerical_force_uN"], stored_numerical_check, 1e-14),
            ("assembled physical and reaction forces", data["implicit_external_forces_uN"], applied_check, 1e-14),
        ):
            if not np.all(np.isfinite(actual)) or not np.allclose(actual, expected, rtol=5e-12, atol=absolute):
                failures.append(label)
        if matrix_error > 1e-13*max(maximum(matrix_check.data), 1e-30):
            failures.append("Fnum matrix differs from independent beta*dt*K_gamma assembly")
        load_uN = np.asarray(T.T @ (applied_check+data["implicit_viscous_force_uN"]
                                    +data["implicit_pressure_force_uN"]
                                    +data["implicit_numerical_force_uN"]).ravel()).ravel()
        momentum_error_uN = maximum((Mr @ a)*1e6-load_uN)
        force_tolerance_uN = max(5e-6, 5e-9*maximum(load_uN))
        if momentum_error_uN > force_tolerance_uN:
            failures.append("solved acceleration violates full force balance")
        integration_error = maximum(new-predicted)
        if not np.isfinite(integration_error) or integration_error > 1e-10:
            failures.append("actual velocity does not use the solved acceleration")
        A = csr(data, "implicit_mixed_acceleration_system")
        y = data["implicit_mixed_acceleration_pressure_solution"]
        rhs = data["implicit_mixed_acceleration_rhs"]
        nv, npres = int(data["implicit_velocity_unknown_count"]), int(data["implicit_pressure_unknown_count"])
        pressure_audit = audit_pr35_pressure(data, nodes, cells, T, B, viscous, stored_matrix,
                                             mass, theta, dt, A, y, nv, npres)
        failures.extend(pressure_audit["failures"])
        if not np.array_equal(y[:nv], a):
            failures.append("saved acceleration is not the primary mixed unknown")
        residual = np.asarray(A @ y-rhs).ravel()
        mixed_momentum_error = maximum(residual[:nv])*1e6
        mixed_continuity_error = maximum(residual[nv:nv+npres])
        if mixed_momentum_error > force_tolerance_uN or mixed_continuity_error > 1e-16:
            failures.append("primary acceleration/pressure system residual")
        inverse_scale = np.ones(A.shape[1]); inverse_scale[:nv] = 1./dt
        velocity_matrix = A @ sparse.diags(inverse_scale)
        background = np.zeros(A.shape[1]); background[:nv] = qold
        rhs_check = data["implicit_mixed_velocity_rhs"]-velocity_matrix @ background
        rhs_error = np.asarray(rhs-rhs_check).ravel()
        if maximum(rhs_error[:nv])*1e6 > force_tolerance_uN or maximum(rhs_error[nv:nv+npres]) > 1e-16:
            failures.append("acceleration substitution changed the original equations")
        if str(data["implicit_primary_unknown"]) != "acceleration_and_pressure":
            failures.append("unexpected primary unknown")
        if str(data["implicit_fnum_velocity_evaluation"]) != "new":
            failures.append("unexpected Fnum time level")
        transport_error = None
        if "pr35_solved_velocity_m_s" in data:
            transport_error = maximum(new-data["pr35_solved_velocity_m_s"])
            if transport_error != 0.:
                failures.append("position transport used a different velocity")
        # Cancellation in the displayed net force can be amplified by tiny
        # masses; this separate diagnostic never replaces the solved a.
        recovered_acceleration = factor.solve(load_uN*1e-6)
        force_recovery_error = maximum(new-np.asarray(T @ (qold+dt*recovered_acceleration)).reshape(nodes.shape))
        recovery_tolerance = max(1e-12, 2e-5*maximum(new))
        return dict(
            file=path.name, assembly_time_s=float(data["implicit_force_assembly_time_s"]), dt_s=dt,
            acceleration_is_primary_unknown=True, capillary_matrix_check_error_n_s_m=matrix_error,
            primary_viscous_form=str(data["implicit_viscous_form"]),
            integration_blend_weight=theta,
            independent_element_cauchy_force_error_uN=stress_error,
            independent_element_cauchy_force_tolerance_uN=stress_tolerance,
            numerical_force_check_error_uN=maximum(numerical_check-data["implicit_numerical_force_uN"]),
            numerical_force_linf_uN=maximum(data["implicit_numerical_force_uN"]),
            independent_acceleration_momentum_residual_uN=momentum_error_uN,
            primary_mixed_momentum_residual_uN=mixed_momentum_error,
            primary_mixed_continuity_residual_m3_s=mixed_continuity_error,
            full_pr35_pressure_audit=pressure_audit,
            solved_acceleration_velocity_integration_error_m_s=integration_error,
            actual_transport_velocity_error_m_s=transport_error,
            history_projection_residual_m_s=maximum(old-data["implicit_projected_old_velocity_m_s"]),
            net_force_divided_by_mass_velocity_recovery_error_m_s=force_recovery_error,
            net_force_divided_by_mass_recovery_resolved=force_recovery_error <= recovery_tolerance,
            passed=not failures, failures=failures,
        )


# Independent Blend, stage, Heron, and Cox checks.
def raw_area_force(points, faces, gamma):
    tri = points[faces]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    if np.any(length <= 0):
        raise ValueError("Nonpositive surface triangle in independent Heron audit")
    normal = cross/length[:, None]
    grad = np.stack((np.cross(tri[:, 1]-tri[:, 2], normal),
                     np.cross(tri[:, 2]-tri[:, 0], normal),
                     np.cross(tri[:, 0]-tri[:, 1], normal)), axis=1)/2
    result = np.zeros_like(points)
    np.add.at(result, faces.ravel(), (-float(gamma)*grad).reshape((-1, 3)))
    return result


def declared_weight_failures(mode, weight, adaptive, declared_mode, declared_fixed_weight):
    failures=[]
    if mode not in ("adaptive", "explicit", "implicit", "fixed"):
        return ["unknown recorded integration blend mode"]
    if declared_mode is None or mode != declared_mode:
        failures.append("recorded blend mode differs from declared run identity")
    if mode == "fixed":
        if declared_fixed_weight is None or weight != float(declared_fixed_weight):
            failures.append("fixed integration weight differs from declared run identity")
    elif weight != {"adaptive":adaptive,"explicit":0.,"implicit":1.}[mode]:
        failures.append("integration blend does not follow its declared scalar policy")
    return failures


def quartic_weight(ratio):
    if ratio <= 1:
        power = ratio**4
        return power/(1+power)
    return 1/(1+(1/ratio)**4)


def audit_blend_step(path, config, declared_mode=None, declared_fixed_weight=None,
                     geometry_blend_required=False, viscous_clean_steps_required=None,
                     capillary_floor_required=False, cox_new_velocity_required=None):
    failures = []
    with np.load(path, allow_pickle=False) as d:
        required = ("blend_weight", "blend_theta_mu", "blend_beta_gamma", "omega_T",
                    "blend_force_evaluation_velocity_m_s", "blend_cox_force_evaluation_velocity_m_s",
                    "blend_explicit_viscous_force_uN",
                    "blend_primary_inertia_weight", "blend_physical_time_interval_s",
                    "blend_MINI_uses_physical_viscosity_and_full_dt",
                    "blend_raw_physical_nodal_mass_min_kg", "blend_nodes_raised_by_mass_floor_count")
        missing = [key for key in required if key not in d]
        if missing:
            return dict(file=Path(path).name, passed=False, failures=["missing blend provenance: "+", ".join(missing)])
        geometry_blend = "blend_characteristic_length_m" in d
        if geometry_blend_required and not geometry_blend:
            failures.append("missing geometry Blend provenance")
        if capillary_floor_required and not geometry_blend:
            failures.append("capillary floor requires geometry Blend provenance")
        b, h = float(d["blend_weight"]), float(d["implicit_dt_s"])
        theta_mu, beta_gamma = float(d["blend_theta_mu"]), float(d["blend_beta_gamma"])
        if (float(d["omega_T"]) != b or not all(0 <= w <= 1 for w in (b, theta_mu, beta_gamma))
                or (not geometry_blend and (theta_mu != b or beta_gamma != b))):
            failures.append("inconsistent explicit/implicit integration weights")
        if float(d["blend_primary_inertia_weight"]) != 1:
            failures.append("physical inertia was weighted by integration blend")
        if float(d["blend_physical_time_interval_s"]) != h or not bool(d["blend_MINI_uses_physical_viscosity_and_full_dt"]):
            failures.append("physical timestep/MINI provenance changed")
        nodes, cells = d["implicit_assembly_nodes_m"], d["implicit_assembly_tets"]
        mass = np.repeat(d["implicit_nodal_mass_kg"], 3)
        old, new = d["implicit_projected_old_velocity_m_s"], d["implicit_new_velocity_m_s"]
        stage = new if theta_mu == 1 else (1-theta_mu)*old+theta_mu*new
        if cox_new_velocity_required is None:  # Archived runs with blended Cox
            cox_stage = (1-b)*old+b*new
        elif cox_new_velocity_required == "adaptive":
            wc = float(d["blend_cox_velocity_weight"])
            cox_stage = (1-wc)*old+wc*new
            if not (0 <= wc <= 1 and wc == float(d["cox_relaxation_weight"])):
                failures.append("invalid adaptive Cox weight")
        else:
            cox_stage = new if cox_new_velocity_required else d["implicit_old_velocity_m_s"]
            if float(d.get("blend_cox_velocity_weight", -1.)) != float(cox_new_velocity_required):
                failures.append("missing or inconsistent Cox time weight")
        stage_error = maximum(stage-d["blend_force_evaluation_velocity_m_s"])
        if stage_error != 0:
            failures.append("viscosity stage differs from its declared weight")
        cox_stage_error = maximum(cox_stage-d["blend_cox_force_evaluation_velocity_m_s"])
        if cox_stage_error != 0:
            failures.append("Cox stage differs from its declared velocity weight")
        K = tetra_viscous_stiffness_matrix(nodes, cells, d["implicit_viscosity_pa_s"], viscous_form="symmetric_gradient")
        unscaled_cap = rebuild_capillary_matrix(ChainMap({"blend_beta_gamma": np.asarray(1.)}, d))
        inverse_sqrt = 1/np.sqrt(mass)
        lam = float(np.max(inverse_sqrt*(abs(K)@inverse_sqrt), initial=0.))
        omega2 = float(np.max(inverse_sqrt*(abs(unscaled_cap)@inverse_sqrt)/h, initial=0.))
        if "implicit_consistent_scalar_mass_data_kg" in d:
            lam *= 5.
            omega2 *= 5.
        omega = math.sqrt(omega2)
        for key, actual in (("blend_viscous_rate_s_inv", lam), ("blend_capillary_frequency_s_inv", omega)):
            if not math.isclose(float(d[key]), actual, rel_tol=5e-10, abs_tol=1e-20):
                failures.append("independent matrix rate bound differs: "+key)
        s = math.hypot(h*omega, h*lam)
        adaptive = quartic_weight(s)
        mode = str(d["blend_mode"])
        failures.extend(declared_weight_failures(mode,b,adaptive,declared_mode,declared_fixed_weight))
        if not math.isclose(float(d["blend_stiffness_ratio"]), s, rel_tol=5e-10):
            failures.append("declared stiffness ratio differs from independent matrix bounds")
        T, _ = _exact_axisymmetric_velocity_transform(nodes, d["implicit_constrained_dofs"],
            tangent_vertex_directions=d["implicit_tangent_vertex_directions"],
            tolerance_m=float(d["implicit_axisymmetry_tolerance_m"]))
        _, Mr, mass_failures = rebuild_inertia(d, nodes, T)
        failures.extend(mass_failures)
        expected_momentum = (Mr+h*(T.T@(theta_mu*K+beta_gamma*unscaled_cap)@T)).tocsr()
        A = csr(d, "implicit_mixed_acceleration_system")
        nv = int(d["implicit_velocity_unknown_count"])
        matrix_error = maximum((A[:nv, :nv]-expected_momentum).data)
        if matrix_error > max(1e-22, 5e-10*maximum(expected_momentum.data)):
            failures.append("primary acceleration matrix does not contain full M and declared blend terms")
        explicit_viscous = (np.zeros_like(old) if theta_mu == 1 else
                            (-(1-theta_mu)*(K@old.ravel())).reshape(nodes.shape))
        explicit_error = maximum(explicit_viscous*1e6-d["blend_explicit_viscous_force_uN"])
        if explicit_error > max(5e-9, 5e-10*maximum(explicit_viscous)*1e6):
            failures.append("explicit Cauchy-history RHS differs from independent operator")
        n = int(d["implicit_n_surface_count"])
        top = slice(n, 2*n)
        gamma = float(d["implicit_surface_tension_n_m"])
        heron = raw_area_force(nodes[top], d["implicit_surface_faces"], gamma)
        heron_error = maximum(heron*1e6-d["implicit_heron_force_uN"][top])
        if heron_error > max(5e-9, 5e-9*maximum(heron)*1e6):
            failures.append("raw Heron differs from old-geometry area first variation")
        ids = d["implicit_contact_surface_ids"]
        xyz = nodes[top][ids];r=np.linalg.norm(xyz[:, :2], axis=1);R=float(config["sphere_radius_mm"])*1e-3
        local_radius, geom_lam, geom_omega = None, None, None
        independently_computed_floor = None
        if geometry_blend:
            local_radius = float(np.mean(r))
            density = float(config["density_kg_m3"])
            geom_lam = float(d["implicit_viscosity_pa_s"])/(density*local_radius**2)
            geom_omega = math.sqrt(gamma/(density*local_radius**3))
            for key, actual in (
                ("blend_characteristic_length_m", local_radius),
                ("blend_geometry_viscous_rate_s_inv", geom_lam),
                ("blend_geometry_capillary_frequency_s_inv", geom_omega),
            ):
                if key not in d or not math.isclose(float(d[key]), actual, rel_tol=5e-10, abs_tol=1e-20):
                    failures.append("independent contact-radius Blend value differs: "+key)
            expected_theta = quartic_weight(h*geom_lam) if mode == "adaptive" else b
            expected_beta = quartic_weight(h*geom_omega) if mode == "adaptive" else b
            if capillary_floor_required or "blend_capillary_stability_floor" in d:
                if mode != "adaptive":
                    failures.append("capillary floor applied outside adaptive mode")
                # Rebuild the same time-scaled correction matrix independently.
                ratio = h * omega
                independently_computed_floor = 0.5 - (2.0 / ratio) / ratio if ratio > 2 else 0.
                for key, actual in (
                    ("blend_capillary_geometry_weight", expected_beta),
                    ("blend_capillary_stability_floor", independently_computed_floor),
                    ("blend_capillary_floor_ratio_squared", ratio * ratio),
                ):
                    if key not in d or not math.isclose(float(d[key]), actual, rel_tol=5e-10, abs_tol=2e-14):
                        failures.append("independent capillary floor value differs: " + key)
                expected_beta = max(expected_beta, independently_computed_floor)
            if viscous_clean_steps_required is not None:
                keys = (
                    "blend_viscous_geometry_weight", "blend_viscous_weight_floor",
                    "blend_viscous_weight_target", "blend_viscous_last_accepted_weight",
                    "blend_viscous_clean_steps_required", "blend_viscous_lower_requests",
                    "blend_viscous_retrying", "blend_viscous_weight_held",
                )
                if not all(key in d for key in keys):
                    failures.append("missing viscosity-weight history provenance")
                else:
                    floor = max(0., (h*lam - 1.)/(h*lam)) if h*lam > 1. else 0.
                    target = max(expected_theta, floor)
                    for key, actual in zip(keys[:3], (expected_theta, floor, target)):
                        if not math.isclose(float(d[key]), actual, rel_tol=5e-10, abs_tol=1e-20):
                            failures.append("independent viscosity policy value differs: "+key)
                    previous, count = float(d[keys[3]]), int(d[keys[5]])
                    if (int(d[keys[4]]) != viscous_clean_steps_required
                            or not 0 <= count <= viscous_clean_steps_required
                            or (previous != -1 and not 0 <= previous <= 1)):
                        failures.append("invalid recorded viscosity history state")
                    hold = (previous >= 0 and float(d[keys[2]]) < previous
                            and (bool(d[keys[6]]) or count < viscous_clean_steps_required))
                    if hold != bool(d[keys[7]]):
                        failures.append("independent viscosity hold decision differs")
                    expected_theta = previous if hold else target
            if not math.isclose(theta_mu, expected_theta, rel_tol=5e-10, abs_tol=1e-20):
                failures.append("viscous weight differs from independent Blend policy")
            if not math.isclose(beta_gamma, expected_beta, rel_tol=5e-10, abs_tol=1e-20):
                failures.append("capillary weight differs from independent Blend policy")
        tangent = np.column_stack((xyz[:, :2]/r[:, None]*np.sqrt(1-(r/R)**2)[:, None], r/R))
        speed = np.einsum("ij,ij->i", cox_stage[top][ids], tangent)
        cube = (math.radians(float(config["contact_angle_deg"]))**3+9*float(config["viscosity_pa_s"])*speed/gamma
                *math.log(max(float(config["contact_line_cox_macro_length_m"])/float(config["contact_line_cox_slip_length_m"]), 1.)))
        theta = np.cbrt(np.maximum(cube, math.radians(float(config["dynamic_contact_angle_min_deg"]))**3))
        lengths = .5*(np.linalg.norm(xyz-np.roll(xyz, 1, axis=0), axis=1)+np.linalg.norm(np.roll(xyz, -1, axis=0)-xyz, axis=1))
        if cox_new_velocity_required == "adaptive":
            # Rebuild the mass and the unit-speed mode independently from the saved mesh.
            probe = np.zeros_like(nodes)
            probe[n+ids] = tangent*(lengths/lengths.sum())[:,None]
            direction = T.T @ probe.ravel()
            ring_mass = 1./float(direction @ sparse.linalg.spsolve(Mr.tocsc(),direction))
            if not math.isclose(ring_mass, float(d["cox_effective_mass_kg"]), rel_tol=1.e-9):
                failures.append("inconsistent contact-ring inertia")
            pred = float(d["cox_predictor_speed_m_s"])
            mu = float(config["viscosity_pa_s"])
            fac = math.log(max(float(config["contact_line_cox_macro_length_m"])/float(config["contact_line_cox_slip_length_m"]),1.))
            raw = math.radians(float(config["contact_angle_deg"]))**3 + 9.*mu*fac/gamma*pred
            lo = math.radians(float(config["dynamic_contact_angle_min_deg"]))**3
            angle = float(np.cbrt(max(lo,raw)))
            if raw < lo or mu*fac == 0:
                expected_cox = 0.
            elif not 0 < angle < math.pi:
                expected_cox = 1.
            else:
                z = h*3.*mu*fac*lengths.sum()*math.sin(angle)/(ring_mass*angle**2)
                expected_cox = quartic_weight(z)
            if not math.isclose(wc, expected_cox, rel_tol=1.e-8, abs_tol=1.e-12):
                failures.append("Cox weight differs from the mass-based relaxation rule")
        cox = gamma*lengths[:, None]*np.cos(theta)[:, None]*tangent
        cox_error = maximum(cox*1e6-d["implicit_cox_force_uN"][top][ids])
        if cox_error > max(5e-6, 5e-9*maximum(cox)*1e6):
            failures.append("assembled Cox has not converged at its declared evaluation velocity")
        tet = nodes[cells];edges=tet[:, 1:]-tet[:, :1];volume=abs(np.linalg.det(edges))/6
        raw_mass=np.bincount(cells.ravel(),weights=np.repeat(float(config["density_kg_m3"])*volume/4, 4),minlength=len(nodes))
        raised = int(np.count_nonzero((raw_mass<1e-18)&(d["implicit_nodal_mass_kg"]>=1e-18)))
        if raised != int(d["blend_nodes_raised_by_mass_floor_count"]):
            failures.append("preserved nodal mass-floor activity differs from raw physical volume")
        physical_viscous = direct_cauchy_force(nodes, cells, stage, d["implicit_viscosity_pa_s"])
        dissipation = -float(np.sum(physical_viscous*stage))
        if dissipation < -1e-20:
            failures.append("stage Cauchy dissipation is negative")
        result=dict(file=Path(path).name, omega_T=b, blend_mode=mode, physical_dt_s=h,
            blend_theta_mu=theta_mu, blend_beta_gamma=beta_gamma,
            independent_characteristic_length_m=local_radius,
            independent_geometry_viscous_rate_s_inv=geom_lam,
            independent_geometry_capillary_frequency_s_inv=geom_omega,
            independent_capillary_stability_floor=independently_computed_floor,
            primary_inertia_weight=1., physical_force_stage_velocity_error_m_s=stage_error,
            independent_cox_stage_velocity_error_m_s=cox_stage_error,
            independent_primary_momentum_block_error_kg=matrix_error,
            independent_explicit_Cauchy_history_force_error_uN=explicit_error,
            independent_raw_Heron_force_error_uN=heron_error,
            independent_Cox_stage_force_error_uN=cox_error,
            independent_capillary_frequency_bound_s_inv=omega, independent_viscous_rate_bound_s_inv=lam,
            raw_physical_nodal_mass_min_kg=float(np.min(raw_mass)),preserved_nodal_mass_floor_kg=1e-18,
            nodes_raised_by_preserved_mass_floor=raised,stage_Cauchy_dissipation_w=dissipation,
            Cauchy_work_against_actual_transport_velocity_j=h*float(np.sum(physical_viscous*new)),
            separate_numerical_capillary_work_j=h*float(np.sum(d["implicit_numerical_force_uN"]*1e-6*new)),
            five_physical_force_sum_is_not_full_discrete_momentum_balance=True,
            global_moving_mesh_energy_conservation_claimed=False,
            passed=not failures, failures=failures)
    return result


_NATIVE_AUDIT_MODULES = {}
_SOURCE_FILES = ()


def configure_auditor(native_modules, source_files):
    """Supply the case's inline modules and actual case+component source paths."""
    global _NATIVE_AUDIT_MODULES, _SOURCE_FILES
    _NATIVE_AUDIT_MODULES = dict(native_modules)
    _SOURCE_FILES = tuple(Path(path).resolve() for path in source_files)


def source_provenance(source_files=None):
    """Record actual readable source files, without enforcing an old version."""
    files = _SOURCE_FILES if source_files is None else tuple(map(Path, source_files))
    records, unreadable = [], []
    for path in files:
        path = Path(path).resolve()
        try:
            content = path.read_bytes()
        except OSError as error:
            unreadable.append(dict(path=str(path), error=str(error)))
            continue
        records.append(dict(name=path.name, path=str(path),
                            sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)))
    return dict(files=records, unreadable_files=unreadable,
                expected_source_hashes_used=False, version_lock_used=False,
                role='Actual source provenance only; no source-version compatibility gate')


def _configuration_dict(config):
    if config is None:
        return None
    values = (asdict(config) if is_dataclass(config) else
              dict(config) if isinstance(config, dict) else vars(config))
    # Saved JSON represents native tuple fields as lists. Compare the same
    # representation so a supplied native dataclass cannot create a false
    # configuration mismatch solely from its sequence container type.
    return json.loads(json.dumps(values))


def audit_viscous_history(output, required):
    """Check every accepted history transition against the rejection log."""
    import csv

    rejection_file = output / "case153_rejected_trials.csv"
    rejected_times = set()
    if rejection_file.exists():
        with rejection_file.open(newline="") as stream:
            rejected_times = {float(row["accepted_time_s"]) for row in csv.DictReader(stream)}
    with (output / "case153_real_mesh_evolution_history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    failures = []
    count, previous = 0, -1.
    for old, trial in zip(rows, rows[1:]):
        retry = float(old["t_s"]) in rejected_times
        if retry:
            count = 0
        target = float(trial["blend_viscous_weight_target"])
        actual = float(trial["blend_theta_mu"])
        hold = previous >= 0 and target < previous and (retry or count < required)
        if (int(trial["blend_viscous_clean_steps_required"]) != required
                or int(trial["blend_viscous_lower_requests"]) != count
                or float(trial["blend_viscous_last_accepted_weight"]) != previous
                or (trial["blend_viscous_retrying"] == "True") != retry
                or (trial["blend_viscous_weight_held"] == "True") != hold
                or actual != (previous if hold else target)):
            failures.append("viscosity history transition differs at accepted step "+trial["step"])
        count = count + 1 if hold and not retry else 0
        previous = actual
    return dict(checked_accepted_steps=len(rows)-1, passed=not failures, failures=failures)


def audit_run(output, config=None, blendsettings=None, *, native_modules=None,
              source_files=None):
    """Apply original saved-state audits; no simulation state is advanced.

    ``configure_auditor`` is called once by the case entry point. A complete
    short prefix is reported only as that requested horizon, never as a
    completed 3500-second trajectory. The separate cancellation-sensitive
    force/mass recovery diagnostic remains visible and is not substituted
    for the primary acceleration/momentum checks.
    """
    output = Path(output).resolve()
    summary = json.loads((output / 'case153_full_domain_summary.json').read_text())
    if blendsettings is None:
        identity = json.loads((output / 'fast_run_identity.json').read_text())
        blendsettings = dict(blend_mode=identity['blend_mode'],
                             blend_fixed_weight=identity['blend_fixed_weight'],
                             blend_geometry_enabled=identity.get('blend_geometry_enabled', False),
                             blend_viscous_clean_steps_required=identity.get('blend_viscous_clean_steps_required'),
                             blend_capillary_floor_enabled=identity.get('blend_capillary_floor_enabled', False),
                             cox_uses_new_velocity=identity.get('cox_uses_new_velocity'),
                             cox_time_weight=identity.get('cox_time_weight'))
    else:
        blendsettings = dict(blendsettings)
    declared_mode = blendsettings.get('blend_mode', blendsettings.get('mode'))
    declared_weight = blendsettings.get('blend_fixed_weight',
                                        blendsettings.get('fixed_weight'))
    geometry_blend_required = bool(blendsettings.get('blend_geometry_enabled', False))
    viscous_clean_steps_required = blendsettings.get('blend_viscous_clean_steps_required')
    capillary_floor_required = bool(blendsettings.get('blend_capillary_floor_enabled', False))
    cox_new_velocity_required = blendsettings.get('cox_uses_new_velocity') or None
    if blendsettings.get('cox_time_weight') is not None:
        cox_new_velocity_required = blendsettings['cox_time_weight']
    modules = _NATIVE_AUDIT_MODULES if native_modules is None else native_modules
    geometry_audit = modules['onepoint_full_domain_audit']
    actual_config = summary['config']
    supplied_config = _configuration_dict(config)
    geometry = geometry_audit.audit_full_domain_run(output, summary['requested_final_time_s'])
    failures = list(geometry['failures'])
    definition = json.loads((output / 'case153_onepoint_definition.json').read_text())
    for identity in (definition, summary):
        if identity.get('film_model') != 'pr35' or identity.get('reynolds_gain_model') != 'unit':
            failures.append('run identity did not select full PR35 without fitted film mobility')
    if supplied_config is not None and supplied_config != actual_config:
        failures.append('audit configuration differs from the actual saved run')
    accepted, rejected, accepted_blend, rejected_blend = [], [], [], []
    for path in sorted((output / 'mesh_states').glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            has_step = 'implicit_dt_s' in data
        if has_step:
            accepted.append(audit_force_step(path))
            accepted_blend.append(audit_blend_step(path, actual_config,
                                                  declared_mode, declared_weight,
                                                  geometry_blend_required, viscous_clean_steps_required,
                                                  capillary_floor_required, cox_new_velocity_required))
    for path in sorted((output / 'rejected_force_trials').glob('*.npz')):
        rejected.append(audit_force_step(path))
        rejected_blend.append(audit_blend_step(path, actual_config,
                                              declared_mode, declared_weight,
                                              geometry_blend_required, viscous_clean_steps_required,
                                              capillary_floor_required, cox_new_velocity_required))
    viscous_history_audit = (audit_viscous_history(output, viscous_clean_steps_required)
                             if viscous_clean_steps_required is not None else None)
    if viscous_history_audit is not None:
        failures.extend(viscous_history_audit["failures"])
    pressure_trials = [dict(file=item['file'], **item['full_pr35_pressure_audit'])
                       for item in accepted + rejected]
    film_trials = dict(passed=bool(pressure_trials) and all(item['passed'] for item in pressure_trials),
                       audited_primary_trial_count=len(pressure_trials), records=pressure_trials)
    if not accepted or any(not item['passed'] for item in accepted + rejected):
        failures.append('independent acceleration/pressure/force/actual-velocity audit failed')
    if not accepted_blend or any(not item['passed'] for item in accepted_blend + rejected_blend):
        failures.append('independent integration blend/full-inertia/stage-force audit failed')
    if not geometry['shared_junction_and_conservation_audits_pass']:
        failures.append('geometry/conservation audit failed')
    if not summary['completed'] and not summary.get('automatic_stop'):
        failures.append('requested horizon incomplete')
    result = dict(case='case_thinfilmbridge_NoReynolds', passed=not failures and summary['completed'],
        saved_history_passed=not failures, automatic_stop=summary.get('automatic_stop'), failures=failures,
        requested_final_time_s=summary['requested_final_time_s'],
        final_time_s=summary['final_time_s'],
        completed_requested_horizon=summary['completed'],
        completed_3500s=bool(summary['completed'] and summary['requested_final_time_s'] == 3500.),
        saved_accepted_force_audits=accepted, saved_rejected_force_audits=rejected,
        geometry_and_conservation=geometry, declared_film_trial_audit=film_trials,
        saved_accepted_blend_audits=accepted_blend,
        saved_rejected_blend_audits=rejected_blend,
        viscous_weight_history_audit=viscous_history_audit,
        primitive_force_rebuild_uses_inline_independent_reference_builders=True,
        original_force_motion_geometry_conservation_tolerances_unchanged=True,
        separate_force_divided_by_mass_recovery_unresolved_accepted_count=sum(
            not item['net_force_divided_by_mass_recovery_resolved'] for item in accepted),
        separate_force_divided_by_mass_recovery_unresolved_rejected_count=sum(
            not item['net_force_divided_by_mass_recovery_resolved'] for item in rejected),
        source_provenance=source_provenance(source_files))
    destination = output / 'fast_independent_audit.json'
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(destination)
    return result
'''
_INLINE_SOURCE_FIRST_LINE['_thinfilmbridge_audit'] = 13978

_INLINE_NAME_MAP = {'_case153_standalone.base_mesh_evolution_core': '_thinfilmbridge_case.base_mesh_evolution_core', '_case153_standalone.tetra_free_surface_core': '_thinfilmbridge_case.tetra_free_surface_core', '_case153_ddgclib.operators.unstructured_bridge_mesh': '_thinfilmbridge_operators.operators.unstructured_bridge_mesh', '_case153_ddgclib.operators.free_surface_mesh': '_thinfilmbridge_operators.operators.free_surface_mesh', '_case153_ddgclib.operators.mesh_dynamics': '_thinfilmbridge_operators.operators.mesh_dynamics', '_case153_ddgclib.operators.contact_line': '_thinfilmbridge_operators.operators.contact_line', '_case153_standalone.free_angle_theta_core': '_thinfilmbridge_case.free_angle_theta_core', '_case153_standalone.onepoint_full_domain': '_thinfilmbridge_case.onepoint_full_domain', '_case153_standalone.onepoint_reynolds_film': '_thinfilmbridge_case.onepoint_reynolds_film', '_case153_standalone.onepoint_local_pr35_flow': '_thinfilmbridge_case.onepoint_local_pr35_flow', '_case153_standalone.onepoint_reynolds_gain': '_thinfilmbridge_case.onepoint_reynolds_gain', '_case153_standalone.onepoint_all_height_gain': '_thinfilmbridge_case.onepoint_all_height_gain', '_case153_standalone.onepoint_bridge_ale': '_thinfilmbridge_case.onepoint_bridge_ale', '_case153_standalone.onepoint_fma': '_thinfilmbridge_case.onepoint_fma', '_case153_standalone.onepoint_full_domain_audit': '_thinfilmbridge_case.onepoint_full_domain_audit', '_case153_standalone.fast_fix_audit': '_thinfilmbridge_case.fast_fix_audit', '_case153_standalone.blend_policy': '_thinfilmbridge_case.blend_policy', '_case153_standalone.onepoint_meridian_mesh': '_thinfilmbridge_case.onepoint_meridian_mesh', '_case153_standalone.fast_fix_closure': '_thinfilmbridge_case.fast_fix_closure', 'fast_basis': '_thinfilmbridge_basis', 'fast_execution': '_thinfilmbridge_execution', 'cox_heron_bindings': '_thinfilmbridge_force_bindings', 'standalone_bindings': '_thinfilmbridge_bindings', '_case153_standalone.case153_config': '_thinfilmbridge_case.case153_config', '_case153_standalone.implicit_acceleration_step': '_thinfilmbridge_case.implicit_acceleration_step', 'Case153_Fcox_1point': '_thinfilmbridge_entry', '_case153_standalone': '_thinfilmbridge_case', '_case153_ddgclib': '_thinfilmbridge_operators', '_case153_ddgclib.operators': '_thinfilmbridge_operators.operators', '_portable_configuration': '_thinfilmbridge_configuration', '_portable_audit': '_thinfilmbridge_audit'}
_INLINE_PACKAGES = {'_thinfilmbridge_case', '_thinfilmbridge_operators', '_thinfilmbridge_operators.operators'}


class _InlineSourceLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _INLINE_SOURCE:
            return importlib.util.spec_from_loader(
                fullname, self, origin=str(CASE_FILE),
                is_package=fullname in _INLINE_PACKAGES)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = str(CASE_FILE)
        module.__cached__ = None
        if module.__name__ in _INLINE_PACKAGES:
            module.__path__ = []
        source = _INLINE_SOURCE[module.__name__]
        tree = ast.parse(source, filename=str(CASE_FILE))
        ast.increment_lineno(tree, _INLINE_SOURCE_FIRST_LINE[module.__name__] - 1)
        exec(compile(tree, str(CASE_FILE), 'exec', dont_inherit=True), module.__dict__)

    def get_source(self, fullname):
        return _INLINE_SOURCE[fullname]

    def get_filename(self, fullname):
        return str(CASE_FILE)


_INLINE_LOADER = _InlineSourceLoader()


def _inline_import(original_name):
    if _INLINE_LOADER not in sys.meta_path:
        sys.meta_path.insert(0, _INLINE_LOADER)
    return importlib.import_module(_INLINE_NAME_MAP.get(original_name, original_name))

"""Callable and CLI entry for the inline standalone thin-film/bridge case."""

import os
import sys

for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import traceback


_COMPONENT_FILENAMES = ('benchmark_data.py', 'pressure_mini.py', 'time_integral.py', 'force_cox.py',
                        'force_heron_vectorized.py', 'force_viscous.py', 'force_constraint.py', 'time_step_control.py',
                        'velocity_remap_and_mass.py', 'mesh_remeshing.py')
_CASE_NAME = 'case_thinfilmbridge_NoReynolds'
PUBLICATION_MESH_LEVELS = {
    # Film radial nodes, layers through the gap, and azimuthal sectors.
    'coarse': (96, 4, 20),
    'medium': (128, 5, 24),
    'fine': (160, 6, 32),
}


def _publication_release(level, data_root):
    """Read the mesh at rest. The archive has no velocities or time history."""
    import numpy as np
    if __package__:
        from .benchmark_data import publication_mesh, digest
    else:
        from benchmark_data import publication_mesh, digest

    key = f'ThinFilmBridge_{level}'
    mesh = publication_mesh(key, root=data_root)
    if not np.array_equal(mesh['parameters'], PUBLICATION_MESH_LEVELS[level]):
        raise ValueError(f'Incorrect bridge discretization for {key}')
    nodes, cells = mesh['tetra_vertices_m'], mesh['tetra_cells']
    if (nodes.ndim != 2 or nodes.shape[1] != 3 or not np.isfinite(nodes).all()
            or cells.ndim != 2 or cells.shape[1] != 4 or not len(cells)
            or cells.dtype.kind not in 'iu' or cells.min() < 0 or cells.max() >= len(nodes)):
        raise ValueError(f'Invalid bridge vertices or cell indices for {key}')
    a, b, c, d = nodes[cells.T]
    if not np.all(np.einsum('ij,ij->i', b-a, np.cross(c-a, d-a)) > 0):
        raise ValueError(f'Nonpositive release tetrahedron for {key}')
    identity = dict(key=key, archive='data/publication_meshes.npz',
                    sha256=digest(data_root/'publication_meshes.npz'),
                    vertices=len(nodes), tetrahedra=len(cells))
    return mesh, identity


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def _source_digests(paths):
    return {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in paths}


class _SynchronousExecutor:
    """Native Future interface with no worker when one CPU is requested."""
    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except BaseException as error:
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        pass


def _source_origins(inline_modules, component_sources):
    prefixes = {module.__name__.split('.')[0] for module in inline_modules}
    allowed = {Path(CASE_FILE).resolve(), *map(Path, component_sources)}
    origins, unexpected = {}, {}
    for name, module in tuple(sys.modules.items()):
        source = getattr(module, '__file__', None)
        if source is None:
            continue
        path = Path(source).resolve()
        if path in allowed or any(name == prefix or name.startswith(prefix + '.')
                                  for prefix in prefixes):
            origins[name] = str(path)
            if path not in allowed:
                unexpected[name] = str(path)
    return dict(custom_module_origins=origins,
                custom_sources_outside_case_and_six_components=unexpected,
                all_custom_sources_embedded_or_sibling=not unexpected)


def run_case(*, out_dir=None, final_time_s=3500.0, h0_um=300.0,
             film_radial_nodes=None, gap_elements=None, azimuthal_sectors=None,
             integration_dt_s=None, max_time_step_s=1.0,
             snapshot_interval_s=1.0, cpus=None,
             blend_mode='adaptive', blend_weight=None, geometry_blend=True,
             mesh_level=None, mass_discretization='consistent', cox_time_weight='adaptive'):
    """Run a fresh NoReynolds Blend trajectory and its independent audits.

    The shared component files live beside this case file. Default output goes
    to a new sibling ``capillary_solver_runs`` folder. An existing output
    folder is never overwritten. Defaults retain the 300 um case settings.
    A requested short prefix is labelled only as that horizon.
    """
    if cpus is None:
        cpus = 1 if mesh_level is not None else 4
    if int(cpus) != cpus or not 1 <= int(cpus) <= 4:
        raise ValueError('cpus must be an integer from1 to4')
    dimensions = (film_radial_nodes, gap_elements, azimuthal_sectors)
    if mesh_level is not None:
        if mesh_level not in PUBLICATION_MESH_LEVELS or any(value is not None for value in dimensions):
            raise ValueError('Select a publication mesh level or supply individual mesh dimensions')
        film_radial_nodes, gap_elements, azimuthal_sectors = PUBLICATION_MESH_LEVELS[mesh_level]
        geometry_blend = True
    else:
        film_radial_nodes, gap_elements, azimuthal_sectors = (
            default if value is None else value for value, default in zip(dimensions, (168, 6, 32)))
    # Match the resolution for both --mesh-level and explicitly supplied dimensions.
    resolution = film_radial_nodes, gap_elements, azimuthal_sectors
    release_level = next((name for name, dims in PUBLICATION_MESH_LEVELS.items()
                          if dims == resolution), None)
    release_mesh, release_info = (None, None)
    if release_level is not None:
        release_mesh, release_info = _publication_release(release_level, CASE_DIRECTORY/'data')
    if mass_discretization not in ('consistent', 'lumped'):
        raise ValueError('Expected consistent or lumped P1 mass')
    capillary_power_ceiling = blend_mode == 'adaptive'
    if cox_time_weight not in ('adaptive', 0., 1.):
        raise ValueError('Choose adaptive Cox, 0 (old velocity), or 1 (new velocity)')
    adaptive_cox = cox_time_weight == 'adaptive'
    cox_uses_new_velocity = adaptive_cox or cox_time_weight == 1.
    if not adaptive_cox:
        cox_time_weight = float(cox_time_weight)
    for name, value in (('final_time_s', final_time_s),
                        ('max_time_step_s', max_time_step_s),
                        ('snapshot_interval_s', snapshot_interval_s)):
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(name + ' must be positive and finite')
    if blend_mode not in ('adaptive', 'explicit', 'implicit', 'fixed'):
        raise ValueError('blend_mode must be adaptive, explicit, implicit or fixed')
    if blend_mode == 'fixed' and blend_weight is None:
        raise ValueError('fixed Blend mode requires blend_weight in[0,1]')
    if blend_weight is not None and (not math.isfinite(float(blend_weight))
                                     or not 0 <= float(blend_weight) <= 1):
        raise ValueError('blend_weight must be finite in[0,1]')
    os.environ['CASE175_TIME_BLEND_MODE'] = str(blend_mode)
    os.environ['CASE175_GEOMETRY_BLEND'] = '1' if geometry_blend else '0'
    if blend_weight is None:
        os.environ.pop('CASE175_TIME_BLEND_WEIGHT', None)
    else:
        os.environ['CASE175_TIME_BLEND_WEIGHT'] = str(float(blend_weight))
    case_file, directory = Path(CASE_FILE).resolve(), Path(CASE_DIRECTORY).resolve()
    if out_dir is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        out_dir = directory.parent / 'capillary_solver_runs' / ('thinfilmbridge_NoReynolds_' + stamp)
    output = Path(out_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ['MPLCONFIGDIR'] = str(output / 'matplotlib_config')
    started = time.monotonic()
    sources = (case_file, *(directory / name for name in _COMPONENT_FILENAMES))
    before = _source_digests(sources)
    snapshot = output / 'solver_source_snapshot'
    snapshot.mkdir()
    for source in sources:
        shutil.copy2(source, snapshot / source.name)

    configuration = _inline_import('_portable_configuration')
    core = _inline_import('_case153_standalone.tetra_free_surface_core')
    base = _inline_import('_case153_standalone.base_mesh_evolution_core')
    config = configuration.configure(core, base, h0_um=h0_um,
        film_radial_nodes=film_radial_nodes, gap_elements=gap_elements,
        azimuthal_sectors=azimuthal_sectors, integration_dt_s=integration_dt_s,
        case_name=_CASE_NAME, out_dir=output)
    bindings = _inline_import('standalone_bindings')
    bindings.install()
    fast = _inline_import('fast_execution')
    fast.install()
    fast._POOL.shutdown(wait=True)
    fast._POOL = (_SynchronousExecutor() if int(cpus) == 1 else
                  ThreadPoolExecutor(max_workers=int(cpus)-1,
                                     thread_name_prefix='thinfilmbridge-assembly'))
    bindings.finalize()
    entry = _inline_import('Case153_Fcox_1point')
    auditor = _inline_import('_portable_audit')
    geometry_audit = _inline_import('_case153_standalone.onepoint_full_domain_audit')
    auditor.configure_auditor({'onepoint_full_domain_audit': geometry_audit}, sources)
    from time_integral import ViscousBlendHistory
    blendsettings = dict(blend_mode=blend_mode, blend_fixed_weight=blend_weight,
                         blend_geometry_enabled=bool(geometry_blend),
                         cox_time_weight=cox_time_weight,
                         cox_uses_new_velocity=cox_uses_new_velocity,
                         blend_capillary_floor_enabled=bool(geometry_blend and blend_mode == 'adaptive'),
                         blend_viscous_clean_steps_required=(
                             ViscousBlendHistory.clean_steps_required
                             if geometry_blend and blend_mode == 'adaptive' else None))
    balance = ('M*a=F_Heron(q0)+F_gravity+F_Cox(u_cox)-K_C*u_mu-B.T*p'
               '-beta_gamma*dt*K_gamma*u1+constraint_reactions; '
               'u1=projected_old+dt*a; u_mu=(1-theta_mu)*projected_old+theta_mu*u1; '
               + ('u_cox=(1-theta_cox)*projected_old+theta_cox*u1' if adaptive_cox else
                  'u_cox=u1' if cox_uses_new_velocity else 'u_cox=u0'))
    if geometry_blend:
        blendsettings["blend_characteristic_length_definition"] = "radius of the contact ring on the old post-ALE surface"
    if blendsettings["blend_capillary_floor_enabled"]:
        blendsettings.update(
            blend_capillary_floor_definition="beta_gamma=max(geometry weight, 0, 1/2-2/(dt*Omega_disc)^2); floor=0 at zero rate",
            blend_capillary_floor_rate="Omega_disc uses the mass-scaled frozen capillary correction stiffness",
            blend_capillary_floor_scope="Linear capillary-only oscillator criterion with frozen stiffness proxy; no viscous damping credit or coupled-run guarantee",
        )
    film_identity = dict(
        release_mesh=release_info,
        automatic_stop_policy=configuration.BenchmarkProgress.policy(),
        film_closure='full-domain PR35 P1/MINI continuity', film_model='pr35',
        pressure_stabilization='Q.T B u = Q.T [S (p - rho*g*z) + eps*p], full p in momentum',
        reynolds_gain_model='unit', reynolds_closure_active=False,
        pressure_depth_collapse_used=False, reynolds_flux_replacement_used=False,
        auxiliary_channel_conductance_used=False, empirical_film_factors={},
        primary_viscous_form='symmetric_gradient',
        film_volume_projection_sensitivity='analytical signed P1 polygon derivative at fixed radii',
        film_volume_projection_mode='sine-squared tapered signed volume gradient, unit peak',
        linear_equilibration_steps=4, linear_residual_refinement_steps=4,
        direct_primary_global_weak_volume_rate_limit_m3_s=1e-16,
        cached_final_cox_weak_volume_rate_scope='independently checked at saved states')
    _write_json(output / 'fast_run_identity.json', dict(
        case=_CASE_NAME, fresh_from_initial_state=True, **film_identity,
        copied_trajectory_reused_as_this_run=False, full_balance=balance,
        **blendsettings, scientific_worker_processes=1, native_threads_per_worker=1,
        independent_matrix_assembly_threads=max(int(cpus)-1, 0),
        maximum_worker_plus_assembly_threads=int(cpus), source_sha256=before,
        no_source_or_dependency_version_lock=True, scientific_schedules_used=False,
        source_scope='This case file and its shared sibling components',
        mass_discretization=mass_discretization,
        timestep_controller='time_step_control.DeformationTimestepController',
        timestep_startup='edge_deformation' if integration_dt_s is None else 'initial_trial_override',
        mesh_level=mesh_level, film_radial_nodes=film_radial_nodes,
        gap_elements=gap_elements, azimuthal_sectors=azimuthal_sectors,
        capillary_power_budget_on_timestep=capillary_power_ceiling,
        capillary_power_ceiling_factor=1.0 if capillary_power_ceiling else None,
        numerical_material_edge_strain_limit=entry.MATERIAL_EDGE_STRAIN_LIMIT,
        native_driver_mesh_timestep_acceptance_and_mass_floor_retained=False,
        native_driver_mesh_and_mass_floor_retained=True,
        physical_bubble_momentum_history_enabled=False,
        numerical_terms='Blend Fnum; gravity-balanced pressure MINI and full pressure pin; native1e-18kg '
            'nodal mass floor; constraint elimination/history projection; bridge '
            'redistribution; bounded volume correction; fixed-rim height regularization',
        step_doubling=False, general_field_Picard_iteration=False))
    _write_json(output / 'case153_onepoint_definition.json', dict(
        case=_CASE_NAME, config=asdict(config), source_sha256=before,
        momentum_equation=balance, **film_identity, primary_inertia_weight=1.,
        numerical_material_edge_strain_limit=entry.MATERIAL_EDGE_STRAIN_LIMIT,
        numerical_max_time_step_s=float(max_time_step_s),
        global_velocity_clip=False, postsolve_contact_speed_overwrite=False,
        sphere_radius_clip=False, fresh_from_initial_state=True))
    _write_json(output / 'worker_pid.json', dict(pid=os.getpid()))
    native_started, native_code, terminal_error = time.monotonic(), 0, ''
    summary, geometry = {}, {}
    try:
        summary = entry.run_full_domain_case(config, output, float(final_time_s),
            float(snapshot_interval_s), film_model='pr35',
            max_time_step_s=float(max_time_step_s),
            reynolds_gain_model='unit', cox_angle_ceiling_enabled=False,
            case_name=_CASE_NAME, capillary_power_ceiling=capillary_power_ceiling,
            cox_uses_new_velocity=cox_uses_new_velocity, adaptive_cox=adaptive_cox,
            mass_discretization=mass_discretization, release_mesh=release_mesh)
        geometry = entry.audit_full_domain_run(output, float(final_time_s))
        _write_json(output / 'case153_onepoint_saved_state_audit.json', geometry)
    except BaseException as error:
        native_code, terminal_error = 1, repr(error)
        traceback.print_exc()
    finally:
        fast._POOL.shutdown(wait=True)
        statistics = fast.identity()
        statistics.update(independent_assembly_workers=max(int(cpus)-1, 0),
            maximum_worker_plus_assembly_threads=int(cpus),
            standalone_components=bindings.identity())
        _write_json(output / 'fast_execution_statistics.json', statistics)
        _write_json(output / 'standalone_calls.json', bindings.identity())
    native_seconds = time.monotonic()-native_started
    audit_started, audit, audit_error = time.monotonic(), {}, ''
    try:
        audit = auditor.audit_run(output, config=config, blendsettings=blendsettings)
    except BaseException as error:
        audit_error = repr(error)
        traceback.print_exc()
    summary_path = output / 'case153_full_domain_summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    origins = _source_origins((configuration, core, base, bindings, fast,
                               entry, auditor, geometry_audit), sources[1:])
    _write_json(output / 'case_thinfilmbridge_loaded_module_origins.json', origins)
    after = _source_digests(sources)
    result = dict(passed=native_code == 0 and audit.get('passed', False)
        and summary.get('completed', False) and before == after
        and origins['all_custom_sources_embedded_or_sibling'],
        final_time_s=summary.get('final_time_s'), requested_final_time_s=float(final_time_s),
        automatic_stop=summary.get('automatic_stop'),
        full_3500s_completed=bool(summary.get('completed', False) and float(final_time_s)==3500.),
        accepted_steps=summary.get('final_step'), rejected_trials=summary.get('rejected_trial_count'),
        capillary_power_rejected_trials=summary.get('capillary_power_rejected_trials'),
        mesh_level=mesh_level, mass_discretization=mass_discretization, cox_time_weight=cox_time_weight,
        native_return_code=native_code, terminal_error=terminal_error,
        independent_audit_error=audit_error,
        driver_loop_including_its_output_wall_seconds=summary.get('wall_clock_seconds'),
        native_worker_including_initialization_and_geometry_audit_wall_seconds=native_seconds,
        independent_audit_wall_seconds=time.monotonic()-audit_started,
        total_wall_seconds=time.monotonic()-started, maximum_cpu_threads=int(cpus),
        source_files_unchanged_during_run=before == after,
        standalone_calls=bindings.identity(), output=str(output))
    _write_json(output / 'component_run_result.json', result)
    return result


def _study_require(condition, message):
    if not condition:
        raise ValueError(message)


def _resolve_capillary_roundoff(auditor, data):
    import numpy as np

    stored = auditor.csr(data, 'implicit_fnum_matrix')
    independent = auditor.rebuild_capillary_matrix(data)
    u = data['implicit_new_velocity_m_s'].ravel()
    saved_force = data['implicit_numerical_force_uN'].ravel()
    _study_require(np.array_equal(saved_force, (-stored @ u)*1e6),
            'Saved Fnum must equal the action of its stored matrix on the new velocity')
    difference = abs(stored - independent)
    coefficient_error = np.max(difference.data, initial=0.)
    coefficient_scale = max(np.max(abs(independent.data), initial=0.), 1e-30)
    _study_require(coefficient_error <= 1e-13*coefficient_scale,
            'Independent Fnum matrix fails the original assembly tolerance')
    operations = 2*np.maximum(np.diff(stored.indptr), np.diff(independent.indptr)) + 4
    unit_roundoff = np.finfo(float).eps/2
    gamma = operations*unit_roundoff/(1-operations*unit_roundoff)
    absolute_velocity = abs(u)
    assembly_effect = (difference @ absolute_velocity)*1e6
    action_scale = ((abs(stored) + abs(independent)) @ absolute_velocity)*1e6
    bound = (assembly_effect + gamma*action_scale)*(1+gamma)
    rebuild_error = abs(saved_force - (-independent @ u)*1e6)
    _study_require(np.all(rebuild_error <= bound), 'Independent Fnum action exceeds its row-wise roundoff bound')
    return dict(max_force_rebuild_error_n=float(rebuild_error.max()*1e-6),
                max_fraction_of_roundoff_bound=float(np.max(np.divide(
                    rebuild_error, bound, out=np.zeros_like(bound), where=bound>0))))


def _resolve_heron_roundoff(auditor, data):
    from decimal import Decimal, localcontext
    import numpy as np
    if __package__:
        from .force_heron_vectorized import compute_fheron
    else:
        from force_heron_vectorized import compute_fheron

    count = int(data['implicit_n_surface_count'])
    top = slice(count, 2*count)
    points = data['implicit_assembly_nodes_m'][top]
    faces = data['implicit_surface_faces']
    tension = float(data['implicit_surface_tension_n_m'])
    saved = data['implicit_heron_force_uN'][top]
    native = compute_fheron(points, faces, tension)
    _study_require(np.array_equal(saved, native*1e6), 'The frozen Heron operator must reproduce the saved force exactly')
    reference = auditor.raw_area_force(points, faces, tension)
    original_tolerance_uN = max(5e-9, 5e-9*float(np.max(abs(reference)))*1e6)
    flagged = np.flatnonzero(np.max(abs(saved-reference*1e6), axis=1) > original_tolerance_uN)
    _study_require(flagged.size > 0, 'No originally flagged Heron nodes reproduced')
    flagged_faces = faces[np.any(np.isin(faces, flagged), axis=1)]

    def difference(a, b):
        return tuple(x-y for x, y in zip(a, b))

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    def cross(a, b):
        return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

    with localcontext() as context:
        context.prec = 80
        zero = Decimal(0)
        unit_roundoff = Decimal(2)**-53
        unscaled = Decimal.from_float(tension)/2
        minimum_area = Decimal('Infinity')
        maximum_aspect = zero
        exact_normal = {int(node): [zero]*3 for node in flagged}
        exact_cotangent = {int(node): [zero]*3 for node in flagged}
        sums = {int(node): [zero]*3 for node in flagged}
        bounds = {int(node): [zero]*3 for node in flagged}
        terms = {int(node): 0 for node in flagged}
        coordinates = {int(node): tuple(Decimal.from_float(float(value)) for value in points[node])
                       for node in np.unique(flagged_faces)}

        def gamma(operations):
            return operations*unit_roundoff/(1-operations*unit_roundoff)

        for face in flagged_faces:
            xyz = [coordinates[int(node)] for node in face]
            u = difference(xyz[1], xyz[0])
            v = difference(xyz[2], xyz[0])
            normal = cross(u, v)
            norm = dot(normal, normal).sqrt()
            _study_require(norm/2 > Decimal('1e-30'), 'Heron flag involves a face at the native area cutoff')
            minimum_area = min(minimum_area, norm/2)
            opposite = difference(xyz[1], xyz[2])
            maximum_aspect = max(maximum_aspect, max(dot(u, u), dot(v, v), dot(opposite, opposite))/norm)
            unit_normal = tuple(component/norm for component in normal)

            for i, node in enumerate(face):
                j, k = (i+1)%3, (i+2)%3
                if node in exact_normal:
                    direction = difference(xyz[j], xyz[k])
                    for axis, gradient in enumerate(cross(direction, unit_normal)):
                        exact_normal[node][axis] -= unscaled*gradient

                u = difference(xyz[j], xyz[i])
                v = difference(xyz[k], xyz[i])
                products_sum = dot(tuple(map(abs, u)), tuple(map(abs, v)))
                numerator = dot(u, v)
                normal = cross(u, v)
                norm = dot(normal, normal).sqrt()
                # Bound componentwise cancellation in the double-precision
                # cross product and propagate it through its Euclidean norm.
                cross_scale = (abs(u[1]*v[2])+abs(u[2]*v[1]),
                               abs(u[2]*v[0])+abs(u[0]*v[2]),
                               abs(u[0]*v[1])+abs(u[1]*v[0]))
                cross_error = gamma(4)*dot(cross_scale, cross_scale).sqrt()
                norm_error = cross_error+gamma(7)*(norm+cross_error)
                numerator_error = gamma(5)*products_sum
                _study_require(norm_error < norm, 'Heron angle normalization is ill-conditioned beyond the roundoff check')
                cotangent = numerator/norm
                cotangent_error = (numerator_error+abs(cotangent)*norm_error
                                   +unit_roundoff*(abs(numerator)+numerator_error))/(norm-norm_error)
                for q, other in ((j, k), (k, j)):
                    target = face[q]
                    if target not in exact_cotangent:
                        continue
                    terms[target] += 1
                    for axis, component in enumerate(difference(xyz[q], xyz[other])):
                        product = cotangent*component
                        exact_cotangent[target][axis] -= unscaled*product
                        sums[target][axis] += abs(product)
                        bounds[target][axis] += abs(component)*(cotangent_error
                            +gamma(2)*(abs(cotangent)+cotangent_error))

        max_native, max_reference, max_fraction, max_bound = zero, zero, zero, zero
        for node in flagged:
            factor = gamma(terms[node]+1)
            for axis, exact in enumerate(exact_normal[node]):
                _study_require(abs(exact-exact_cotangent[node][axis]) < Decimal('1e-60'),
                        'High-precision cotangent and area-gradient forces disagree')
                bound = abs(unscaled)*((1+factor)*bounds[node][axis]+factor*sums[node][axis])
                native_error = abs(Decimal.from_float(float(native[node,axis]))-exact)
                reference_error = abs(Decimal.from_float(float(reference[node,axis]))-exact)
                _study_require(native_error <= bound, 'Frozen Heron force exceeds its propagated roundoff bound')
                _study_require(reference_error*Decimal(1000000) <= Decimal.from_float(original_tolerance_uN),
                        'Independent area-gradient check still exceeds the original tolerance at higher precision')
                max_native, max_reference = max(max_native,native_error), max(max_reference,reference_error)
                max_fraction = max(max_fraction,native_error/bound if bound else zero)
                max_bound = max(max_bound,bound)

    return dict(flagged_surface_nodes=flagged.tolist(), assembly_time_s=float(data['implicit_force_assembly_time_s']),
                saved_time_s=float(data['time_s']), original_tolerance_n=original_tolerance_uN*1e-6,
                max_double_formula_difference_n=float(np.max(abs(saved-reference*1e6)))*1e-6,
                max_native_vs_decimal_n=float(max_native), max_area_gradient_vs_decimal_n=float(max_reference),
                minimum_incident_triangle_area_m2=float(minimum_area), max_squared_edge_to_doubled_area=float(maximum_aspect),
                max_native_roundoff_bound_n=float(max_bound), max_fraction_of_roundoff_bound=float(max_fraction))


def _resolve_cauchy_roundoff(auditor, data, tolerance_uN):
    """Separate mesh-derivative roundoff from the assembled force arithmetic."""
    from decimal import Decimal, localcontext
    import numpy as np
    if __package__:
        from .force_viscous import _tet_shape_gradients, assemble_viscous_matrix
    else:
        from force_viscous import _tet_shape_gradients, assemble_viscous_matrix

    points, tets = data['implicit_assembly_nodes_m'], data['implicit_assembly_tets']
    velocity = data['blend_force_evaluation_velocity_m_s']
    viscosity = data['implicit_viscosity_pa_s']
    saved = data['implicit_viscous_force_uN']
    replay = -(assemble_viscous_matrix(points, tets, viscosity)@velocity.ravel()).reshape(points.shape)*1e6
    _study_require(np.array_equal(saved,replay), 'Saved Cauchy force does not equal the native matrix action')
    direct = auditor.direct_cauchy_force(points,tets,velocity,viscosity)*1e6
    flagged = np.flatnonzero(np.max(abs(direct-saved),axis=1)>tolerance_uN)
    _study_require(flagged.size > 0, 'No original direct Cauchy discrepancy reproduced')
    affected = np.flatnonzero(np.any(np.isin(tets,flagged),axis=1))
    cells = tets[affected]
    valid, volumes, gradients = _tet_shape_gradients(points,cells)

    def dec(values):
        return tuple(Decimal.from_float(float(value)) for value in values)

    def dot(u,v):
        return sum(a*b for a,b in zip(u,v))

    def cross(u,v):
        return (u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])

    def cross_scale(u,v):
        return tuple(abs(u[j]*v[k])+abs(u[k]*v[j]) for j,k in ((1,2),(2,0),(0,1)))

    def cauchy_force(vel, grads, volume, mu, vertex):
        H = tuple(tuple(dot((row[i] for row in vel),(row[j] for row in grads))
                        for j in range(3)) for i in range(3))
        return tuple(-mu*volume*sum((H[i][j]+H[j][i])*grads[vertex][j] for j in range(3))
                     for i in range(3))

    with localcontext() as context:
        context.prec = 80
        zero = Decimal(0)
        epsilon = Decimal(2)**-53
        cutoff = Decimal.from_float(1e-30)
        exact = {node: [zero]*3 for node in flagged}
        rounded = {node: [zero]*3 for node in flagged}
        max_condition = zero

        def gamma(k):
            return k*epsilon/(1-k*epsilon)

        for row, (idx,cell) in enumerate(zip(affected,cells)):
            xyz = [dec(points[node]) for node in cell]
            e1,e2,e3 = [tuple(a-b for a,b in zip(x,xyz[0])) for x in xyz[1:]]
            pairs = ((e2,e3),(e3,e1),(e1,e2))
            cofactors = tuple(cross(a,b) for a,b in pairs)
            scales = tuple(cross_scale(a,b) for a,b in pairs)
            determinant = dot(e1,cofactors[0])
            abs_det = abs(determinant)
            volume = abs_det/6
            _study_require((volume>cutoff)==bool(valid[row]),
                           'A Cauchy snapshot volume crosses the original element cutoff in high precision')
            if not valid[row]:
                continue
            det_scale = dot(tuple(map(abs,e1)),scales[0])
            max_condition = max(max_condition,det_scale/abs_det)
            # Coordinate subtraction, cross products, and the final dot product
            # contribute at most thirteen rounding operations along a term path.
            det_bound = gamma(13)*det_scale
            _study_require(det_bound < abs_det, 'Cauchy shape gradients are too ill-conditioned for a roundoff bound')
            volume_fp = Decimal.from_float(float(volumes[row]))
            _study_require(abs(volume_fp-volume) <= (det_bound+epsilon*(abs_det+det_bound))/6,
                           'Computed tetrahedral volume exceeds the propagated roundoff bound')
            exact_cofactors = (tuple(-sum(c) for c in zip(*cofactors)),*cofactors)
            errors = tuple(tuple(gamma(5)*x for x in scale) for scale in scales)
            zero_errors = tuple(sum(column)+gamma(6)*sum(abs(c)+e for c,e in zip(coef,column))
                            for column,coef in zip(zip(*errors),zip(*cofactors)))
            grads = tuple(tuple(c/determinant for c in local) for local in exact_cofactors)
            grads_fp = tuple(dec(row) for row in gradients[row])
            divisor = abs_det-det_bound
            for expected,actual,cofactor,coef_error in zip(grads,grads_fp,exact_cofactors,(zero_errors,*errors)):
                for value,observed,coef,coef_delta in zip(expected,actual,cofactor,coef_error):
                    bound = (coef_delta+abs(value)*det_bound+gamma(4)*(abs(coef)+coef_delta))/divisor
                    _study_require(abs(observed-value)<=bound,
                                   'Computed Cauchy shape gradient exceeds the propagated roundoff bound')
            vel = tuple(dec(velocity[node]) for node in cell)
            mu = Decimal.from_float(float(viscosity[idx] if viscosity.ndim else viscosity))
            for vertex,node in enumerate(cell):
                if node in exact:
                    for total,values in ((exact,cauchy_force(vel,grads,volume,mu,vertex)),
                                         (rounded,cauchy_force(vel,grads_fp,volume_fp,mu,vertex))):
                        total[node] = [x+y for x,y in zip(total[node],values)]

        uf = Decimal(10)**6
        exact_values = np.array([[float(uf*x) for x in exact[node]] for node in flagged])
        rounded_values = np.array([[float(uf*x) for x in rounded[node]] for node in flagged])
    assembly_error = float(np.max(abs(saved[flagged]-rounded_values)))
    _study_require(assembly_error <= tolerance_uN,
                   'Cauchy assembly exceeds the original force tolerance at the solver-computed geometry')
    return dict(assembly_time_s=float(data['implicit_force_assembly_time_s']), flagged_nodes=flagged.tolist(),
                original_tolerance_uN=tolerance_uN,
                max_saved_vs_exact_uN=float(np.max(abs(saved[flagged]-exact_values))),
                max_independent_vs_exact_uN=float(np.max(abs(direct[flagged]-exact_values))),
                max_assembly_error_at_computed_geometry_uN=assembly_error,
                max_determinant_cancellation_factor=float(max_condition))


def _verify_publication_run(out, level, study, *, audited=None):
    if __package__:
        from .force_cox import cox_quartic_weight as quartic_from_ratio
    else:
        from force_cox import cox_quartic_weight as quartic_from_ratio
    import csv
    import numpy as np
    if __package__:
        from . import time_step_control as control
    else:
        import time_step_control as control

    run = out/level
    read = lambda name: json.loads((run / name).read_bytes())
    native_audit = read('fast_independent_audit.json')
    original = native_audit if audited is None else audited
    result = read('component_run_result.json')
    identity = read('fast_run_identity.json')
    summary = read('case153_full_domain_summary.json')
    stop = summary.get('automatic_stop')
    reached = result['final_time_s']
    _study_require(result['requested_final_time_s'] == summary['requested_final_time_s'] == 3500.
            and reached == summary['final_time_s'] and result['native_return_code'] == 0
            and result['source_files_unchanged_during_run'] and not result['independent_audit_error'],
            'Invalid bridge trajectory or source freeze')
    if stop:
        _study_require(0. < reached < 3500. and not summary['completed'] and not summary['terminal_error']
                and stop == result['automatic_stop'] == native_audit['automatic_stop']
                and summary['automatic_stop_policy'] == identity['automatic_stop_policy']
                == study['automatic_stop_policy'] == control.BenchmarkProgress.policy(),
                'Inconsistent automatic bridge stop')
    else:
        _study_require(reached == 3500. and summary['completed'],
                       'The native trajectory must complete 3500 s with its frozen source')
    _study_require(identity['blend_mode'] == 'adaptive' and identity['capillary_power_ceiling_factor'] == 1.
            and identity['mass_discretization'] == 'consistent'
            and identity['cox_uses_new_velocity'] == bool(study.get('cox_time_weight', 1.))
            and identity.get('cox_time_weight', 1.) == study.get('cox_time_weight', 1.)
            and not identity['reynolds_closure_active']
            and identity['maximum_worker_plus_assembly_threads'] == 1, 'Run settings differ from the study')
    _study_require(identity['release_mesh'] == study['release_meshes'][identity['mesh_level']],
                   'Bridge release mesh differs from the prepared study')
    _study_require({Path(k).name:v for k,v in identity['source_sha256'].items()} == study['source_freeze']
            and read('case_thinfilmbridge_loaded_module_origins.json')['all_custom_sources_embedded_or_sibling'],
            'Run did not use the shared frozen sources')
    _study_require(original['geometry_and_conservation']['shared_junction_and_conservation_audits_pass']
            and original['declared_film_trial_audit']['passed']
            and original['viscous_weight_history_audit']['passed'], 'Saved geometry, pressure or viscous history audit failed')
    force_failure = 'independent acceleration/pressure/force/actual-velocity audit failed'
    blend_failure = 'independent integration blend/full-inertia/stage-force audit failed'
    _study_require(set(original['failures']) <= {force_failure, blend_failure}, 'The audit raised an unrelated failure')
    with (run/'case153_real_mesh_evolution_history.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    _study_require(len(rows) == result['accepted_steps'] + 1 and float(rows[-1]['t_s']) == reached,
            'Accepted timestep history is incomplete')
    if stop:
        control.BenchmarkProgress.verify_stop(stop, 3500., (r['t_s'] for r in rows[1:]))
    dt_min, dt_max = float('inf'), 0.
    maximum_power_ratio = 0.
    previous_time = 0.
    for row in rows[1:]:
        step = float(row['integration_dt_s'])
        time = float(row['t_s'])
        numerical_power, viscous_power = (float(row[f'timestep_{key}_power_w']) for key in
                                         ('numerical_capillary','physical_viscous'))
        _study_require(time > previous_time and abs(time-previous_time-step) < 1e-9 and 0 < step <= 1.,
                'Accepted step differs from the physical clock or timestep cap')
        _study_require(control.capillary_power_passes(float(row['blend_beta_gamma']), numerical_power, viscous_power),
                'Accepted step fails the shared 1x power rule')
        _study_require(float(row['material_edge_strain_increment']) <= .2, 'Accepted step exceeds the material strain limit')
        if 'cox_time_weight' in study:
            expected = study['cox_time_weight']
            if expected == 'adaptive':
                expected = 1. if float(row['cox_implicit_fallback']) else quartic_from_ratio(
                    step*float(row['cox_relaxation_rate_s_inv']))
            _study_require(0. <= expected <= 1. and math.isclose(float(row['cox_time_weight']), expected, rel_tol=1e-12)
                           and bool(float(row['case153_implicit_cox_force_solve_active'])) == bool(study['cox_time_weight']),
                           'Accepted step used a different Cox stage from the study')
        if viscous_power > 0.:
            maximum_power_ratio = max(maximum_power_ratio,numerical_power/viscous_power)
        dt_min, dt_max = min(dt_min,step),max(dt_max,step)
        previous_time = time

    auditor = _inline_import('_portable_audit')
    roundoff, heron_roundoff, cauchy_roundoff, rejected_power = [], [], [], 0
    capillary_issue = 'new-velocity Fnum'
    cauchy_issue = 'viscous force differs from independent element Cauchy stress'
    for group, directory in (('accepted','mesh_states'),('rejected','rejected_force_trials')):
        for check in original[f'saved_{group}_blend_audits']:
            if check['passed']:
                continue
            _study_require(group == 'accepted' and check['failures'] == ['raw Heron differs from old-geometry area first variation'],
                    f"Unexpected independent {group} Blend failure in {check['file']}: {check['failures']}")
            with np.load(run/directory/check['file'],allow_pickle=False) as data:
                heron_roundoff.append(dict(group=group,file=check['file'],
                                           **_resolve_heron_roundoff(auditor,data)))
        for check in original[f'saved_{group}_force_audits']:
            _study_require(set(check['failures']) <= {capillary_issue, cauchy_issue},
                    f"{check['file']} has an unexpected force audit failure: {check['failures']}")
            if check['passed'] and group == 'accepted':
                continue
            with np.load(run/directory/check['file'],allow_pickle=False) as data:
                if capillary_issue in check['failures']:
                    roundoff.append(dict(group=group,file=check['file'],
                                         **_resolve_capillary_roundoff(auditor,data)))
                if cauchy_issue in check['failures']:
                    cauchy_roundoff.append(dict(group=group,file=check['file'],
                        **_resolve_cauchy_roundoff(auditor,data,check['independent_element_cauchy_force_tolerance_uN'])))
                if group == 'rejected' and str(data['trial_reason']).startswith('Capillary power budget:'):
                    u=data['implicit_new_velocity_m_s']
                    powers=control.capillary_and_viscous_power(u,data['implicit_numerical_force_uN']*1e-6,
                        data['implicit_assembly_nodes_m'],data['implicit_assembly_tets'],data['implicit_viscosity_pa_s'])
                    np.testing.assert_array_equal(powers,(data['timestep_numerical_capillary_power_w'],
                                                          data['timestep_physical_viscous_power_w']))
                    _study_require(not control.capillary_power_passes(float(data['blend_beta_gamma']),*powers),
                            'Recorded 1x rejection passes on replay')
                    rejected_power += 1
    _study_require(rejected_power == result['capillary_power_rejected_trials'], 'Incomplete capillary-power rejection archive')
    _study_require(bool(roundoff or cauchy_roundoff) == (force_failure in original['failures'])
            and bool(heron_roundoff) == (blend_failure in original['failures']),
            'An original audit failure was not covered by the supplemental checks')
    verification = dict(passed=not stop,native_final_time_s=reached,original_audit_passed=native_audit['passed'],
        release_mesh=identity['release_mesh'],
        automatic_stop=stop, saved_history_verified=True,
        original_audit_file='fast_independent_audit.json',accepted_steps=result['accepted_steps'],
        dt_min_s=dt_min,dt_max_s=dt_max,maximum_accepted_power_ratio=maximum_power_ratio,
        verified_power_rejections=rejected_power,final_bridge_volume_ul=summary['bridge_volume_ul'],
        native_wall_seconds=result['driver_loop_including_its_output_wall_seconds'],
        capillary_roundoff_checks=roundoff,heron_roundoff_checks=heron_roundoff,cauchy_roundoff_checks=cauchy_roundoff)
    _write_json(run/('partial_verification.json' if stop else 'publication_verification.json'),verification)
    print(level, 'partial history verified' if stop else '3500 s verified', 'accepted',verification['accepted_steps'],
          'power rejects',rejected_power,'Fnum roundoff flags',len(roundoff),
          'max Fnum rebuild error N',max((x['max_force_rebuild_error_n'] for x in roundoff),default=0.))
    return verification



PUBLICATION_PROFILE_TIMES_S = (10, 100, 3500)
PUBLICATION_STYLES = {
    'coarse': ('#ba543d', (0, (1.6, 2.1))),
    'medium': ('#147d80', (0, (4, 2))),
    'fine': ('#8060b7', '-'),
}
PUBLICATION_REFERENCES = (
    'siekmann_2025_fig5a_volume.csv',
    'siekmann_2025_fig1d_profiles.csv',
)


def _plot_publication_bridge_volume(out, study, reference):
    import csv
    import numpy as np
    from matplotlib.ticker import FixedLocator
    if __package__:
        from .plot_droplet_runs import NEATPLOT_STYLE, plt
    else:
        from plot_droplet_runs import NEATPLOT_STYLE, plt

    horizon = study['requested_final_time_s']
    with reference.open(newline='') as stream:
        experiment = [row for row in csv.DictReader(stream)
                      if float(row['h0_um']) == study['h0_um'] and float(row['t_s']) <= horizon]
    if not experiment or {row['source_note'] for row in experiment} != {'Siekmann2025_Fig5a_official_PDF_raster'}:
        raise ValueError('Expected the published Figure 5(a) digitization')
    with plt.style.context(NEATPLOT_STYLE):
        fig, ax = plt.subplots()
        fig.get_layout_engine().set(w_pad=.06, h_pad=.035)
        top = max(float(row['Vbr_ul']) for row in experiment)
        for level, (color, line) in PUBLICATION_STYLES.items():
            history = out/level/'case153_real_mesh_evolution_history.csv'
            with history.open(newline='') as stream:
                trajectory = [(float(row['t_s']), float(row['case153_true_bridge_volume_ul']))
                              for row in csv.DictReader(stream)]
            t, volume = np.asarray(trajectory).T
            end = study.get('partial_mesh_end_s', {}).get(level, horizon)
            if t[0] != 0. or t[-1] != end or not np.all(np.diff(t) > 0) or not np.isfinite(volume).all():
                raise ValueError(f'Invalid accepted bridge-volume history for {level}')
            top = max(top, float(volume.max()))
            label = level.capitalize() + (' (partial)' if end < horizon else '')
            ax.plot(t, volume, c=color, ls=line, lw=1.35, label=label)
        experiment_time, experiment_volume = np.asarray([
            (float(row['t_s']), float(row['Vbr_ul'])) for row in experiment
        ]).T
        ax.plot(experiment_time, experiment_volume, ls='none', marker='o', ms=3.1,
                mfc='#262626', mec='#262626', mew=.7, label='Experiment', zorder=5)
        ax.set(xlabel=r'Time $t$ (s)', ylabel=r'Bridge volume $V_{\mathrm{br}}$ ($\mu$L)',
               xlim=(-.008*horizon, horizon), ylim=(-1.5, max(60., 1.05*top)))
        ax.xaxis.set_major_locator(FixedLocator(np.arange(0, horizon+1, 500)))
        ax.text(.98, .055, r'$h_0=300\,\mu\mathrm{m}$', transform=ax.transAxes, ha='right', va='bottom')
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=2, handlelength=1.6)
        figure = out/'bridge_volume_neatplot.png'
        fig.savefig(figure)
        plt.close(fig)
    _write_json(out/'bridge_volume_plot_provenance.json', dict(
        figure=figure.name, reference=str(reference), source_sha256=_source_digests((reference,))[str(reference)],
        experimental_rows_plotted=len(experiment), experiment_citation='Siekman et al. (2025), Fig. 5(a)',
        doi='10.1063/5.0267643', fit_or_time_shift=False))
    return figure


def _read_publication_film_profile(out, level, time_s):
    import numpy as np

    # Filenames round to four decimal places. Short release steps can
    # therefore also end in _t0p0000s.npz. Only step zero is the release.
    paths = []
    for candidate in (out/level/'case153_transport_film_states').glob(
            f'case153_physical_film_step*_t{time_s}p0000s.npz'):
        with np.load(candidate, allow_pickle=False) as record:
            if float(record['time_s'])==time_s and (time_s or int(record['step'])==0):
                paths.append(candidate)
    if len(paths) != 1:
        raise ValueError(f'Expected one film snapshot at {time_s:g} s on the {level} mesh')
    path = paths[0]
    mesh_path = out/level/'mesh_states'/path.name.replace('physical_film', 'real_mesh', 1)
    with np.load(path, allow_pickle=False) as profile, np.load(mesh_path, allow_pickle=False) as mesh:
        if float(profile['time_s']) != time_s or float(mesh['time_s']) != time_s:
            raise ValueError(f'Film and mesh times differ in {path}')
        if profile['profile_owner'].item() != 'same-force-driven-liquid-mesh' or bool(profile['independent_film_height_state']):
            raise ValueError(f'Expected a saved free-surface meridian in {path}')
        region = mesh['ring_region']
        film_rows = np.r_[np.flatnonzero(region == 0)[-1], np.flatnonzero(region == 1)]
        vertices = mesh['vertices_m'][mesh['ring_index'][:, 0]]
        radius = np.linalg.norm(vertices[:, :2], axis=1)
        height = vertices[:, 2]
        np.testing.assert_array_equal(profile['radius_m'], radius[film_rows])
        np.testing.assert_array_equal(profile['height_m'], height[film_rows])
        rows = film_rows if time_s else slice(None)
        points = np.column_stack((radius[rows]*1e3, height[rows]*1e6))
        if not np.isfinite(points).all() or points[-1, 0] != 12:
            raise ValueError(f'Invalid meridian in {path}')
        return points, path.relative_to(out), mesh_path.relative_to(out)


def _plot_publication_film_profiles(out, study, reference):
    import csv
    import numpy as np
    if __package__:
        from .plot_droplet_runs import NEATPLOT_STYLE, plt
    else:
        from plot_droplet_runs import NEATPLOT_STYLE, plt

    samples = {time_s: [] for time_s in PUBLICATION_PROFILE_TIMES_S}
    with reference.open(newline='') as stream:
        for row in csv.DictReader(stream):
            time_s = float(row['time_s'])
            if float(row['h0_um']) == study['h0_um'] and time_s in samples:
                samples[time_s].append((float(row['radius_mm']), float(row['height_um'])))
    profiles = {time_s: np.asarray(points) for time_s, points in samples.items()}
    for time_s, points in profiles.items():
        if len(points) < 2 or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError(f'Invalid published film-profile digitization at {time_s:g} s')
    initial, initial_profile, initial_mesh = _read_publication_film_profile(out, 'medium', 0)
    saved_profiles = {}
    citation = 'Siekman et al. (2025), Fig. 1(d)'
    figures = []
    with plt.style.context(NEATPLOT_STYLE):
        for time_s in PUBLICATION_PROFILE_TIMES_S:
            available = [level for level in PUBLICATION_STYLES
                         if time_s <= study.get('partial_mesh_end_s', {}).get(level, study['requested_final_time_s'])]
            if not available:
                continue
            fig, ax = plt.subplots()
            fig.get_layout_engine().set(w_pad=.04, h_pad=.035)
            initial_line, = ax.plot(*initial.T,color='#929292',ls=(0,(4,2)),lw=1.,label='Initial film')
            saved_profiles[str(time_s)] = {}
            handles = []
            for j,(level,(color,line)) in enumerate(PUBLICATION_STYLES.items()):
                if level not in available:
                    continue
                meridian,path,mesh = _read_publication_film_profile(out,level,time_s)
                saved_profiles[str(time_s)][level] = dict(profile=str(path),mesh=str(mesh))
                targets = np.linspace(4.5,11.8,15)[j::3]
                ids = np.unique([np.argmin(abs(meridian[:,0]-at)) for at in targets])
                marks = [int(i) for i in ids if meridian[i,1]<315.]
                handle, = ax.plot(*meridian.T,color=color,ls=line,lw=1.1,label=level.capitalize(),
                                  marker=('o','s','^')[j],ms=3.,mfc='white',mew=.7,markevery=marks)
                handles.append(handle)
            exp, = ax.plot(*profiles[time_s].T,ls='none',marker='o',ms=3.,mfc='white',
                           mec='#252525',mew=.7,label='Experiment',zorder=6)
            ax.set(xlabel=r'Radial distance $r$ (mm)',ylabel=r'Film thickness $h$ ($\mu$m)',
                   xlim=(0,12),ylim=(-5,321),xticks=[0,3,6,9,12])
            ax.text(.07,.14,f'{time_s:,} s',ha='left',transform=ax.transAxes,fontsize=9.)
            ax.legend(handles=[*handles,initial_line,exp],loc='lower center',
                      bbox_to_anchor=(.5,1.005),ncol=3,handlelength=1.15,
                      columnspacing=.94,handletextpad=.45,borderaxespad=.12,frameon=False)
            figure = out/f'5_film_thickness_{time_s}s.png'
            fig.savefig(figure)
            plt.close(fig)
            figures.append(figure)
    _write_json(out/'bridge_film_thickness_plot_provenance.json', dict(
        figure=figures[-1].name if figures else None, figures=[f.name for f in figures],
        reference=str(reference), source_sha256=_source_digests((reference,))[str(reference)],
        partial_mesh_end_s=study.get('partial_mesh_end_s', {}),
        experiment_citation=citation, doi='10.1063/5.0267643', fit_or_time_shift=False,
        experiment_points={str(time_s): len(points) for time_s, points in profiles.items()},
        initial_profile=str(initial_profile), initial_mesh=str(initial_mesh), saved_profiles=saved_profiles))
    return tuple(figures)


def prepare_publication_study(out, source, *, cox_time_weight='adaptive', cox_comparisons=()):
    import subprocess
    from time_step_control import BenchmarkProgress
    if __package__:
        from .benchmark_data import BenchmarkStudy, DATA_ROOT, digest, frozen_case_driver
    else:
        from benchmark_data import BenchmarkStudy, DATA_ROOT, digest, frozen_case_driver

    out.mkdir()
    target = out/'validation_inputs'
    target.mkdir()
    original = DATA_ROOT/'ThinFilmBridge'/'publication_validation'
    manifest = json.loads((DATA_ROOT/'manifest.json').read_text())['files_sha256']
    references = []
    for name in PUBLICATION_REFERENCES:
        path = original/name
        expected = manifest[path.relative_to(DATA_ROOT).as_posix()]
        copied = target/name
        shutil.copyfile(path, copied)
        if digest(copied) != expected:
            raise ValueError(f'Publication validation input hash differs for {name}')
        references.append(copied)

    driver = frozen_case_driver(source, 'ThinFilmBridge')
    source_paths = (driver, *(source/name for name in _COMPONENT_FILENAMES))
    study = dict(case='ThinFilmBridge', status='prepared', requested_final_time_s=3500.,
                 automatic_stop_policy=BenchmarkProgress.policy(),
                 timestep_startup='edge_deformation', maximum_dt_s=1., h0_um=300., mass_discretization='consistent',
                 capillary_power_ceiling_factor=1., cox_time_weight=cox_time_weight,
                 cox_velocity=('adaptive Cox relaxation' if cox_time_weight=='adaptive' else
                               'new solved velocity' if cox_time_weight else 'old nodal velocity'),
                 source_freeze={path.name:digest(path) for path in source_paths},
                 mesh_levels=PUBLICATION_MESH_LEVELS,
                 release_meshes={name: _publication_release(name, source/'data')[1]
                                 for name in PUBLICATION_MESH_LEVELS},
                 validation_inputs={path.name:digest(path) for path in references})
    jobs = tuple((level, level, 'adaptive') for level in reversed(PUBLICATION_MESH_LEVELS))
    study['cox_by_run'] = dict.fromkeys(PUBLICATION_MESH_LEVELS, cox_time_weight)
    study['cox_by_run'].update({name: weight for name, level, weight in cox_comparisons})
    jobs += tuple((name, level, 'adaptive') for name, level, weight in cox_comparisons)
    _write_json(out/'mesh_study.json', study)

    def run(name, level, mode):
        weight = study['cox_by_run'][name]
        command = [sys.executable, '-B', str(driver), '--out-dir', str(out/name), '--cpus', '1',
                   '--mesh-level', level, '--blend-mode', mode, '--mass-discretization', 'consistent',
                   '--cox-time-weight', str(weight),
                   '--h0-um', repr(study['h0_um']), '--final-time-s', repr(study['requested_final_time_s']),
                   '--max-time-step-s', repr(study['maximum_dt_s'])]
        with (out/f'{name}.log').open('x') as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if not (out/name/'component_run_result.json').is_file():
            raise RuntimeError(f'ThinFilmBridge {name} exited with code {completed.returncode}. See {out/f"{name}.log"}')
        identity = json.loads((out/name/'fast_run_identity.json').read_bytes())
        if identity['mesh_level'] != level or identity.get('timestep_startup') != 'edge_deformation':
            raise ValueError(f'ThinFilmBridge {name}: incorrect mesh or startup policy')
        verification = _verify_publication_run(out, name, dict(study, cox_time_weight=weight))
        return dict(status='automatic_stop' if verification['automatic_stop'] else 'complete',
                    completed_time_s=verification['native_final_time_s'], **verification)

    def plot():
        stopped = {}
        for level in PUBLICATION_MESH_LEVELS:
            record = out/level/'partial_verification.json'
            if record.exists():
                partial = json.loads(record.read_bytes())
                _study_require(partial['saved_history_verified'] and partial['automatic_stop'],
                               f'Unconfirmed partial history for {level}')
                stopped[level] = partial['native_final_time_s']
        study['partial_mesh_end_s'] = stopped
        figures = (_plot_publication_bridge_volume(out, study, references[0]),
                   *_plot_publication_film_profiles(out, study, references[1]))
        study.update(status='finished_with_partial_runs' if stopped else 'verified',
                     figures=[figure.name for figure in figures])
        _write_json(out/'mesh_study.json', study)
        return figures

    return BenchmarkStudy('ThinFilmBridge', out, jobs, run, plot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup', action='store_true', help='Install public dependencies, then exit')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--final-time-s', type=float, default=3500.)
    parser.add_argument('--h0-um', type=float, default=300.)
    parser.add_argument('--mesh-level', choices=PUBLICATION_MESH_LEVELS,
                        help='Start from the frozen publication mesh at the selected resolution')
    parser.add_argument('--film-radial-nodes', type=int)
    parser.add_argument('--gap-elements', type=int)
    parser.add_argument('--azimuthal-sectors', type=int)
    parser.add_argument('--integration-dt-s', type=float,
                        help='Override the automatic initial trial for a manual replay (seconds).')
    parser.add_argument('--max-time-step-s', type=float, default=1.)
    parser.add_argument('--snapshot-interval-s', type=float, default=1.)
    parser.add_argument('--cpus', type=int, choices=(1, 2, 3, 4))
    parser.add_argument('--blend-mode', choices=('adaptive', 'explicit', 'implicit', 'fixed'), default='adaptive')
    parser.add_argument('--blend-weight', type=float)
    cox = parser.add_mutually_exclusive_group()
    cox.add_argument('--cox-time-weight', type=lambda v: v if v=='adaptive' else float(v),
                     choices=(0., 1., 'adaptive'), default='adaptive',
                     help='Choose the adaptive Cox weight (default), old velocity (0) or new velocity (1).')
    cox.add_argument('--explicit-cox', dest='cox_time_weight', action='store_const', const=0.,
                     help='Evaluate only the Cox force at u_n (same as --cox-time-weight 0).')
    parser.add_argument('--mass-discretization', choices=('consistent', 'lumped'), default='consistent')
    parser.add_argument('--geometry-blend', action=argparse.BooleanOptionalAction, default=True,
                        help='Use the contact-ring radius for separate viscosity and capillary weights')
    args = parser.parse_args(argv)
    if args.setup:
        _setup_public_dependencies()
        return 0
    _ensure_public_dependencies()
    options = vars(args)
    options.pop('setup')
    result = run_case(**options)
    print(json.dumps(result, indent=2), flush=True)
    if result['automatic_stop'] and not result['native_return_code'] and not result['independent_audit_error']:
        return 2
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
