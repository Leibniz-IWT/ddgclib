"""Smoke tests for the runners laneX revived (2026-10-06): every one starts
headlessly in its shortest mode from a scratch copy of its case directory,
exits 0 and writes ``methods.json`` with the preset it is bound to, so an
import path or a hand-bound force cannot break silently again.

Runners covered: ``cube2droplet`` (2D, 3D, adaptive, mass redistribution,
BC comparison), ``bc_demo/bc_demo.py``, ``liquid_bridge_cfd_dem``,
``liquid_bridge_equilibrium`` Cases 1 and 5, ``settling_sphere``,
``falling_cloud`` and the three ``shear_verification`` flows (added
2026-12-07).  The in-process checks at the
end pin the film force builder and the integrated axial force of the exact
catenoid (a minimal surface, reference zero) against the neck force scale
``2 pi gamma a``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from ddgclib.methods import PRESETS, SolverMethods  # noqa: E402

_COPY_IGNORE = shutil.ignore_patterns(
    '__pycache__', 'out', 'fig', 'results*', 'snapshots', '*.png', '*.gif',
    '*.mp4', '*.npz', '*.pptx', '*.ipynb', '*.msh')


def _scratch_copy(tmp_path, case: str) -> str:
    """Copy ``cases_dynamic/<case>`` (code only) under *tmp_path* so a run
    writes its ``fig/`` / ``results/`` / ``out/`` there, never in the tree."""
    src = os.path.join(REPO, 'cases_dynamic', case)
    dst = os.path.join(str(tmp_path), 'cases_dynamic', case)
    shutil.copytree(src, dst, ignore=_COPY_IGNORE)
    return dst


def _run(case_dir: str, script: str, *args: str, timeout: float = 600.0):
    env = dict(os.environ, PYTHONPATH=REPO, MPLBACKEND='Agg',
               DDGCLIB_CASE5_WORKERS='1')
    proc = subprocess.run(
        [sys.executable, os.path.join(case_dir, script), *args],
        cwd=case_dir, env=env, capture_output=True, text=True,
        timeout=timeout)
    assert proc.returncode == 0, (
        f"{script} {' '.join(args)} exited {proc.returncode}\n"
        f"--- stdout (tail) ---\n{proc.stdout[-3000:]}\n"
        f"--- stderr (tail) ---\n{proc.stderr[-3000:]}")
    return proc


def _methods_json(path: str, preset: str | SolverMethods) -> dict:
    with open(path) as fh:
        doc = json.load(fh)
    want = PRESETS[preset] if isinstance(preset, str) else preset
    assert doc['schema'] == 'ddgclib.methods/1'
    assert SolverMethods.from_dict(doc['config']) == want
    assert doc['effective']['n_vertices'] > 0
    return doc


# ----------------------------------------------------------------------
# cube2droplet
# ----------------------------------------------------------------------
class TestCubeToDroplet:
    def test_2d(self, tmp_path):
        # refinement 4 = the shipped resolution (545 vertices, 41 bulk
        # droplet vertices): at refinement 3 the droplet is 5 bulk vertices
        # and the primal-subcomplex relabelling erodes it within two
        # Delaunay rebuilds (laneX log 4.1)
        d = _scratch_copy(tmp_path, 'cube2droplet')
        _run(d, 'cube_to_droplet_2D.py', '--n-steps', '20', '--n-refine', '4',
             '--no-anim')
        doc = _methods_json(os.path.join(d, 'results', 'methods.json'),
                            'cube_to_droplet_2D')
        extra = doc['extra']
        assert extra['n_steps'] == 20 and extra['arm'] == 'base'
        assert 0.0 < extra['circularity_final'] <= 1.0
        assert extra['dp_laplace'] == pytest.approx(0.01 / (0.01 * 2 / np.sqrt(np.pi)))
        assert np.isfinite(extra['dp_integrated_final'])

    def test_2d_arms(self, tmp_path):
        d = _scratch_copy(tmp_path, 'cube2droplet')
        # the historic setup configuration (no remap), kept reachable
        _run(d, 'cube_to_droplet_2D.py', '--n-steps', '5', '--n-refine', '4',
             '--no-anim', '--arm', 'bare')
        _methods_json(os.path.join(d, 'results', 'methods.json'),
                      PRESETS['cube_to_droplet_2D'].replace(remap=None))
        assert PRESETS['cube_to_droplet_2D'].remap == 'conservative'

    def test_3d(self, tmp_path):
        d = _scratch_copy(tmp_path, 'cube2droplet')
        _run(d, 'cube_to_droplet_3D.py', '--n-steps', '5', '--n-refine', '2',
             '--no-anim')
        doc = _methods_json(os.path.join(d, 'results', 'methods.json'),
                            'cube_to_droplet_3D')
        assert 0.0 < doc['extra']['sphericity_final'] <= 1.0

    def test_adaptive(self, tmp_path):
        d = _scratch_copy(tmp_path, 'cube2droplet')
        _run(d, 'cube_to_droplet_2D_adaptive.py', '--n-steps', '3',
             '--n-refine', '3')
        with open(os.path.join(d, 'results', 'methods_adaptive.json')) as fh:
            doc = json.load(fh)
        m = SolverMethods.from_dict(doc['config'])
        assert m.connectivity == 'adaptive' and m.remesh_kwargs
        assert m.replace(connectivity='delaunay', remesh_kwargs=None) == \
            PRESETS['cube_to_droplet_2D']

    @pytest.mark.slow
    def test_mass_redist_and_bc_comparison(self, tmp_path):
        d = _scratch_copy(tmp_path, 'cube2droplet')
        _run(d, 'cube_to_droplet_2D_mass_redist.py', '--n-steps', '5',
             '--n-refine', '3', '--no-anim')
        r = os.path.join(d, 'results')
        _methods_json(os.path.join(r, 'methods_redist.json'), 'cube_to_droplet_2D')
        _methods_json(os.path.join(r, 'methods_redist_bare.json'),
                      PRESETS['cube_to_droplet_2D'].replace(remap=None))
        _methods_json(os.path.join(r, 'methods_no_redist.json'),
                      PRESETS['cube_to_droplet_2D'].replace(
                          remap=None, redistribute_mass=False))
        _methods_json(os.path.join(r, 'methods_no_retopo.json'),
                      'cube_to_droplet_2D_dual_only')
        _run(d, 'cube_to_droplet_2D_bc_comparison.py', '--n-steps', '5',
             '--n-refine', '3', '--no-anim')
        for mode in ('atmos', 'reservoir', 'absorb', 'expanding'):
            doc = _methods_json(os.path.join(r, f'methods_bc_{mode}.json'),
                                'cube_to_droplet_2D_dual_only')
            assert doc['extra']['bc_mode'] == mode


# ----------------------------------------------------------------------
# bc_demo, liquid bridges
# ----------------------------------------------------------------------
def test_bc_demo(tmp_path):
    d = _scratch_copy(tmp_path, 'bc_demo')
    _run(d, 'bc_demo.py', '--n-steps', '10')
    doc = _methods_json(os.path.join(d, 'results', 'methods.json'), 'bc_demo_2D')
    assert doc['extra']['n_vertices_final'] > 0


def test_liquid_bridge_cfd_dem(tmp_path):
    d = _scratch_copy(tmp_path, 'liquid_bridge_cfd_dem')
    _run(d, 'liquid_bridge_cfd_dem_case.py', '--n-steps', '3')
    doc = _methods_json(os.path.join(d, 'results', 'methods.json'),
                        'liquid_bridge_cfd_dem_3D')
    assert doc['extra']['n_steps'] == 3
    with open(os.path.join(d, 'results', 'history.json')) as fh:
        hist = json.load(fh)
    assert hist[-1]['step'] == 3
    assert np.isfinite(hist[-1]['capillary_force_mag'])


def test_settling_sphere(tmp_path):
    """Two-way coupled unresolved sphere (2026-12-07): the momentum budget
    of fluid + particle closes to round-off in the first 0.05 viscous
    times, and the particle settles within 2 % of Stokes' law."""
    d = _scratch_copy(tmp_path, 'settling_sphere')
    _run(d, 'settling_sphere_3D.py', '--t-end', '0.05', '--no-anim')
    out = os.path.join(d, 'results', 'settling_sphere_3D')
    _methods_json(os.path.join(out, 'methods.json'), 'settling_sphere_3D')
    with open(os.path.join(out, 'summary.json')) as fh:
        s = json.load(fh)
    assert s['budget_closure_max_over_W'] < 1e-13
    assert s['exchange_residual_max_over_W'] < 1e-13
    assert abs(s['v_terminal_over_stokes'] - 1.0) < 0.02


def test_settling_sphere_kernel(tmp_path):
    """Kernel transfer and self correction (2026-12-07): the budget still
    closes to round-off, and at 0.05 viscous times (still in the acoustic
    transient, +1.3 %) the particle is within 2 % of the wall-corrected
    Stokes velocity; the full run ends at +0.66 % (README)."""
    d = _scratch_copy(tmp_path, 'settling_sphere')
    _run(d, 'settling_sphere_3D.py', '--preset', 'settling_sphere_3D_kernel',
         '--t-end', '0.05', '--no-anim')
    out = os.path.join(d, 'results', 'settling_sphere_3D_kernel_k2.5mm')
    _methods_json(os.path.join(out, 'methods.json'),
                  'settling_sphere_3D_kernel')
    with open(os.path.join(out, 'summary.json')) as fh:
        s = json.load(fh)
    assert s['budget_closure_max_over_W'] < 1e-13
    assert s['exchange_residual_max_over_W'] < 1e-13
    assert abs(s['v_terminal_over_wall_corrected'] - 1.0) < 0.02


def test_falling_cloud(tmp_path):
    """Falling cloud (2026-12-07), 40 particles on the coarse box: the drag
    exchange of all particles cancels to round-off, contact detection
    runs and finds none, and the cloud moves down at a fraction of the
    unbounded Hadamard-Rybczynski velocity."""
    d = _scratch_copy(tmp_path, 'falling_cloud')
    _run(d, 'falling_cloud_3D.py', '--refinement', '2', '--n-particles',
         '40', '--kernel-radius', '3e-3', '--t-end', '0.03',
         '--record-every', '5', '--no-anim')
    out = os.path.join(d, 'results', 'falling_cloud_3D_N40_r2_k3mm')
    _methods_json(os.path.join(out, 'methods.json'), 'falling_cloud_3D')
    with open(os.path.join(out, 'summary.json')) as fh:
        s = json.load(fh)
    assert s['exchange_residual_max_over_NF'] < 1e-13
    assert s['steps_with_contact'] == 0
    assert 0.0 < s['V_over_V0'] < 1.0


@pytest.mark.parametrize('script, preset, t_end, err', [
    ('shear_wave_2D.py', 'shear_wave_2D', 1.0, 0.05),
    # the Couette score starts at t nu / H^2 = 0.02 (t = 2)
    ('couette_startup_2D.py', 'couette_startup_2D', 2.5, 0.1),
    ('stokes_second_2D.py', 'stokes_second_2D', 1.0, 0.15),
])
def test_shear_verification(tmp_path, script, preset, t_end, err):
    """Shear flows on the x-periodic moving mesh (2026-12-07), coarsest
    mesh, both arms, short horizon: the cotangent flux across the seam
    and the step from the current stencil run, the flow stays exactly
    unidirectional, the dual cells keep tiling the box and the nodal
    error is at the level of the full run at that mesh (README)."""
    d = _scratch_copy(tmp_path, 'shear_verification')
    _run(d, script, '--refinements', '2', '--t-end', str(t_end),
         '--workers', '1', '--no-fig')
    out = os.path.join(d, 'results', preset)
    doc = _methods_json(os.path.join(out, 'methods.json'), preset)
    assert doc['config']['viscous_dt_factor'] == 0.5
    assert doc['extra']['dt_min'] <= doc['extra']['dt_cap']
    import csv
    with open(os.path.join(out, 'runs.csv')) as fh:
        runs = {r['arm']: r for r in csv.DictReader(fh)}
    assert set(runs) == {'moving', 'rest'}
    for r in runs.values():
        assert float(r['t_end']) == pytest.approx(t_end, rel=1e-12)
        assert float(r['cross_max']) == 0.0
        assert float(r['dual_volume_dev']) < 1e-12
        assert 0.0 < float(r['l2_max']) < err
        # the bound of the preset is active: dt nu / h^2 below the cap
        assert float(r['dt_min_nu_h2']) < 0.05


def test_shear_verification_voronoi_flux(tmp_path):
    """The flux option of the shear runners (2026-12-08): the Voronoi
    two-point flux on the periodic moving mesh, results in a tagged
    folder, recorded as the preset with that flux."""
    d = _scratch_copy(tmp_path, 'shear_verification')
    _run(d, 'shear_wave_2D.py', '--refinements', '2', '--t-end', '1.0',
         '--workers', '1', '--no-fig', '--viscous-flux', 'two_point_voronoi')
    out = os.path.join(d, 'results', 'shear_wave_2D_two_point_voronoi')
    _methods_json(os.path.join(out, 'methods.json'),
                  PRESETS['shear_wave_2D'].replace(
                      viscous_flux='two_point_voronoi'))
    import csv
    with open(os.path.join(out, 'runs.csv')) as fh:
        for r in csv.DictReader(fh):
            assert float(r['cross_max']) == 0.0
            assert float(r['dual_volume_dev']) < 1e-12
            assert 0.0 < float(r['l2_max']) < 0.05


def test_shear_wave_3D(tmp_path):
    """3D shear wave on the x-periodic moving mesh (2026-12-08), coarsest
    mesh, short horizon, the preset (Voronoi flux) and the barycentric
    two-point arm: the run stays unidirectional, the dual cells tile the
    box, the step bound of the preset is active and the nodal error is
    at the level of the full run at that mesh (README)."""
    d = _scratch_copy(tmp_path, 'shear_wave_3D')
    _run(d, 'shear_wave_3D.py', '--levels', '4', '--meshes', 'jittered',
         '--fluxes', 'voronoi', 'two_point', '--t-end', '0.5',
         '--workers', '1', '--no-fig')
    out = os.path.join(d, 'results', 'shear_wave_3D')
    _methods_json(os.path.join(out, 'moving_jittered_n4_voronoi',
                               'methods.json'), 'shear_wave_3D')
    _methods_json(os.path.join(out, 'moving_jittered_n4_two_point',
                               'methods.json'),
                  PRESETS['shear_wave_3D'].replace(viscous_flux='two_point',
                                                   viscous_dt_factor=None))
    import csv
    with open(os.path.join(out, 'runs.csv')) as fh:
        runs = {r['flux']: r for r in csv.DictReader(fh)}
    assert set(runs) == {'voronoi', 'two_point'}
    for r in runs.values():
        assert float(r['t_end']) == pytest.approx(0.5, rel=1e-12)
        assert float(r['cross_max']) == 0.0
        assert float(r['dual_volume_dev']) < 1e-12
        assert 0.0 < float(r['E_nodal_max']) < 0.02
        assert float(r['lam_min_min']) > 0.0
    assert float(runs['voronoi']['dt_crit_nu_h2_min']) > 0.1


@pytest.mark.slow
def test_liquid_bridge_equilibrium_case_1(tmp_path):
    d = _scratch_copy(tmp_path, 'liquid_bridge_equilibrium')
    _run(d, 'Case_1_equilibrium_particle_particle_bridge_benchmark.py',
         '--refinements', '2')
    doc = _methods_json(os.path.join(d, 'out', 'Case_1', 'methods.json'),
                        'liquid_bridge_film_3D')
    assert doc['extra'] == {'refinement': 2, 'dt': 2e-6, 'n_steps': 100,
                            'damping': 20.0}


@pytest.mark.slow
def test_liquid_bridge_equilibrium_case_5(tmp_path):
    d = _scratch_copy(tmp_path, 'liquid_bridge_equilibrium')
    _run(d, 'Case_5_volumetric_stress_equilibrium_particle_particle_bridge_benchmark.py',
         '--refinements', '0')
    _methods_json(os.path.join(d, 'out', 'Case_5', 'methods.json'),
                  'liquid_bridge_volume_3D')


# ----------------------------------------------------------------------
# the film force against analytical references (in process)
# ----------------------------------------------------------------------
class TestFilmForce:
    def test_builder_is_the_surface_tension_partial(self):
        from ddgclib.operators.surface_tension import (
            surface_tension_acceleration,
        )
        m = PRESETS['liquid_bridge_film_3D']
        fn = m.dudt_fn(HC='mesh', gamma=0.0728, damping=20.0)
        assert fn.func is surface_tension_acceleration
        assert fn.keywords == dict(gamma=0.0728, damping=20.0, dim=3, HC='mesh')
        assert m.retopologize_fn() is False
        with pytest.raises(ValueError, match='gamma'):
            m.dudt_fn(HC=None)
        with pytest.raises(ValueError, match='film'):
            m.dudt_fn(HC=None, gamma=1.0, mu=0.0)
        with pytest.raises(ValueError, match='film'):
            PRESETS['hydrostatic_2D'].dudt_fn(HC=None, mu=1.0, gamma=1.0)

    @pytest.mark.parametrize('refinement', [2, 3])
    def test_catenoid_axial_force_is_zero(self, refinement):
        """Minimal surface: the integrated axial film force over the
        interior vertices is zero analytically; on the z-symmetric
        catenoid mesh of Case 1 it cancels to round-off (the benchmark's
        own metric).  The LOCAL Heron curvature on that mesh does not
        vanish (laneX: mean |2H| a = 0.556 at refinements 3 to 5, see the
        lane log), so the local force is not asserted here."""
        from cases_dynamic.liquid_bridge_equilibrium import (
            Case_1_equilibrium_particle_particle_bridge_benchmark as c1,
        )
        HC, bV = c1._build_live_endres_catenoid(refinement)
        c1._prepare_surface_benchmark_state(HC, bV)
        fn = c1.METHODS.dudt_fn(HC, gamma=c1.GAMMA)
        F_z = sum(float((fn(v) * v.m)[2]) for v in HC.V if v not in bV)
        scale = 2.0 * np.pi * c1.GAMMA * c1.ABC[0]
        assert abs(F_z) / scale < 1e-12, abs(F_z) / scale
        assert F_z == pytest.approx(c1._stress_capillary_force_error(HC, bV),
                                    abs=1e-15)
        # local content: the film force on every interior vertex is the
        # discrete area gradient -gamma dA/dx_i (central differences of
        # the one-ring triangle areas, eps 1e-6), measured 3.5e-10 /
        # 1.0e-9 of the largest force at refinements 2 / 3 (laneX fix 1)
        verts, tris = c1._extract_triangles(HC)
        coords = np.array([v.x_a for v in verts], dtype=float)
        index = {id(v): i for i, v in enumerate(verts)}
        incident = {i: [] for i in range(len(verts))}
        for tri in tris:
            tri = tuple(int(i) for i in tri)
            for i in tri:
                incident[i].append(tri)
        eps = 1e-6
        d_max, g_max = 0.0, 0.0
        for v in verts:
            if v in bV:
                continue
            i = index[id(v)]
            grad = np.zeros(3)
            for k in range(3):
                a_plus = a_minus = 0.0
                for tri in incident[i]:
                    c_plus = coords[list(tri)].copy()
                    c_minus = c_plus.copy()
                    local = tri.index(i)
                    c_plus[local, k] += eps
                    c_minus[local, k] -= eps
                    a_plus += c1._triangle_area(*c_plus)
                    a_minus += c1._triangle_area(*c_minus)
                grad[k] = -c1.GAMMA * (a_plus - a_minus) / (2.0 * eps)
            d_max = max(d_max, float(np.linalg.norm(fn(v) * v.m - grad)))
            g_max = max(g_max, float(np.linalg.norm(grad)))
        assert g_max > 0.0
        assert d_max / g_max < 1e-7, (d_max, g_max)


# ----------------------------------------------------------------------
# reconnection_conservation (2026-12-08)
# ----------------------------------------------------------------------
def test_reconnection_static_flip(tmp_path):
    """Static flip test, coarse 2D mesh: a rebuild with masses kept leaves
    mass, momentum, angular momentum and kinetic energy exactly unchanged,
    while the barycentric dual volume of a flipped parcel jumps by O(1)
    and the Voronoi volume does not."""
    d = _scratch_copy(tmp_path, 'reconnection_conservation')
    _run(d, 'static_flip.py', '--dims', '2', '--levels', '12',
         '--n-inc', '20', '--workers', '1')
    out = os.path.join(d, 'results', 'static_flip')
    _methods_json(os.path.join(out, 'methods_2D.json'), 'reconnection_static_2D')
    with open(os.path.join(out, 'summary.json')) as fh:
        (s,) = json.load(fh)
    assert s['edges_removed'] > 0
    for key in ('dM', 'dP', 'dL', 'dKE'):
        assert s[f'max_abs_{key}'] == 0.0
    assert s['median_abs_dV_rel'] > 0.05
    assert s['median_abs_dVvor_rel'] < 1e-3


def test_reconnection_taylor_green(tmp_path):
    """Taylor-Green box, 8 x 8 parcels, short horizon: with the mass kept
    and with the volume carried, mass and momentum are conserved to
    round-off; the volume carry leaves no rebuild energy jump; the
    conservative remap moves parcel mass."""
    from ddgclib.methods import PRESETS
    d = _scratch_copy(tmp_path, 'reconnection_conservation')
    _run(d, 'taylor_green_2D.py', '--only', 'base', '--n', '8',
         '--arms', 'kept', 'volume', 'remap', '--t-end', '0.03',
         '--workers', '1')
    out = os.path.join(d, 'results', 'taylor_green')
    with open(os.path.join(out, 'runs.json')) as fh:
        runs = {r['arm']: r for r in json.load(fh)}
    arms = {'kept': {}, 'volume': dict(remap='volume'),
            'remap': dict(remap='conservative', redistribute_mass=True)}
    for arm, change in arms.items():
        _methods_json(os.path.join(out, f'base_{arm}', 'methods.json'),
                      PRESETS['reconnection_tg_2D'].replace(**change))
        r = runs[arm]
        assert r['status'] == 'completed', r['status']
        assert r['flips_total'] > 0
        assert r['dM_max'] < 1e-14
    for arm in ('kept', 'volume'):
        assert runs[arm]['dP_max'] < 1e-14
        assert runs[arm]['mass_change_max'] == 0.0
    assert abs(runs['volume']['rebuild_jumps_end']) < 1e-12
    assert runs['remap']['mass_change_max'] > 1e-3
