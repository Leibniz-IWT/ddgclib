"""The simplex-gradient (cotangent) viscous flux across a periodic seam
(2026-12-07; method axis ``viscous_flux='simplex_gradient'`` under
``connectivity='periodic'``).

``retopologize_periodic`` caches the simplices that cross the seam with
the raw coordinates of their real vertices.  The flux reads the edge
vectors of the simplices at a vertex (``stress._simplex_fan``), so on
those simplices it must unwrap them by the minimum-image rule, as
``cache_dual_volumes`` and the 2D ``dual_area_vector`` already do.

Integrated checks on a jittered x-periodic channel (walls at y = 0, H):

- the force on every cell equals that of the same cell in the periodic
  triangulation unrolled onto three copies of the box (a non-periodic
  mesh in which the seam cells are interior cells), to round-off, for a
  linear field that depends on y only plus a field periodic in x;
- a linear velocity field has a zero viscous force on every closed cell
  (the exact integral of the constant flux mu G n over the closed dual
  cell boundary is zero), seam cells included, to round-off.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ddgclib.geometry.domains import periodic_rectangle
from ddgclib.geometry.periodic import retopologize_periodic
from ddgclib.methods import SolverMethods
from ddgclib.operators.stress import viscous_force_simplex_gradient

L, H, MU = 1.0, 1.0, 0.7


def _channel(refinement: int = 3, jitter: float = 0.25, seed: int = 0):
    """Jittered x-periodic channel: every free vertex moved by up to
    ``jitter h`` in each direction, then rebuilt by the periodic
    Delaunay path with the two walls as the frozen set."""
    res = periodic_rectangle(L=L, h=H, refinement=refinement,
                             periodic_axes=[0])
    HC, bV = res.HC, res.bV
    bounds = res.metadata['domain_bounds']
    retopologize_periodic(HC, bV, 2, [0], bounds)
    walls = {v for v in HC.V
             if abs(v.x_a[1]) < 1e-12 or abs(v.x_a[1] - H) < 1e-12}
    rng = np.random.default_rng(seed)
    h = H / 2 ** refinement
    free = sorted((v for v in HC.V if v not in walls), key=lambda v: v.x)
    HC.V.move_all([(v, tuple(v.x_a[:2] + jitter * h * rng.uniform(-1, 1, 2)))
                   for v in free])
    bV.clear()
    bV.update(walls)
    retopologize_periodic(HC, bV, 2, [0], bounds, frozen_set='membership',
                          boundary_filter=lambda v: v in walls)
    free = [v for v in HC.V if v not in bV]
    return HC, bV, free


def _seam_vertices(HC) -> set:
    """Vertices of the simplices whose raw x extent exceeds L / 2."""
    return {w for s in HC._simplices
            if np.ptp([w.x_a[0] for w in s]) > 0.5 * L for w in s}


def _unrolled(HC):
    """The periodic triangulation on three copies of the box: every
    simplex unwrapped about its first vertex and placed at the shifts
    -L, 0, +L.  Stand-in vertices carry ``x_a`` and ``u`` (all the flux
    reads); the stand-in complex has no periodic attributes.  Returns
    the complex and ``{(x, y) rounded: stand-in}``."""
    verts: dict = {}

    def vert(x, u):
        key = (round(float(x[0]), 9), round(float(x[1]), 9))
        if key not in verts:
            verts[key] = SimpleNamespace(x_a=np.array(x, dtype=float),
                                         u=np.array(u, dtype=float))
        return verts[key]

    simplices = []
    for s in HC._simplices:
        x0 = s[0].x_a[:2]
        xs = []
        for w in s:
            d = w.x_a[:2] - x0
            d[0] -= L * np.round(d[0] / L)
            xs.append(x0 + d)
        for shift in (-L, 0.0, L):
            simplices.append(tuple(vert(x + np.array([shift, 0.0]), w.u)
                                   for x, w in zip(xs, s)))
    return SimpleNamespace(_simplices=simplices), verts


def _home(verts: dict, v):
    return verts[(round(float(v.x_a[0]), 9), round(float(v.x_a[1]), 9))]


def _linear(x: np.ndarray) -> np.ndarray:
    # depends on y only: compatible with x-periodicity
    return np.array([0.8 * x[1] - 0.3, -0.5 * x[1] + 0.2])


def _periodic(x: np.ndarray) -> np.ndarray:
    k = 2.0 * np.pi / L
    return np.array([np.sin(k * x[0]) * np.cos(np.pi * x[1]),
                     np.cos(2 * k * x[0]) * np.sin(np.pi * x[1])])


@pytest.fixture(scope='module')
def channel():
    return _channel()


class TestPeriodicSimplexGradient:
    def test_mesh_has_jittered_seam_cells(self, channel):
        HC, bV, free = channel
        seam = _seam_vertices(HC) - bV
        assert len(seam) >= 2 ** 3 - 2
        # the dual cells tile the box (laneG: seam simplices measured with
        # minimum-image coordinates)
        assert sum(v.dual_vol for v in HC.V) == pytest.approx(L * H, rel=1e-12)

    @pytest.mark.parametrize('field', ['linear', 'linear+periodic'])
    def test_seam_cells_equal_unrolled_interior(self, channel, field):
        HC, bV, free = channel
        for v in HC.V:
            v.u = _linear(v.x_a[:2])
            if field != 'linear':
                v.u = v.u + _periodic(v.x_a[:2])
        tiled, verts = _unrolled(HC)
        scale = MU * 2 * np.pi * H        # mu |grad u| x cell perimeter
        seam = _seam_vertices(HC) - bV
        for v in free:
            F = viscous_force_simplex_gradient(v, HC, 2, MU)
            F_ref = viscous_force_simplex_gradient(_home(verts, v), tiled, 2, MU)
            np.testing.assert_allclose(F, F_ref, rtol=0, atol=1e-13 * scale,
                                       err_msg=f'seam={v in seam} {v.x}')

    def test_linear_field_zero_on_closed_cells(self, channel):
        HC, bV, free = channel
        for v in HC.V:
            v.u = _linear(v.x_a[:2])
        h = H / 2 ** 3
        # exact integral of mu G . n over a closed cell boundary is zero
        F = np.array([viscous_force_simplex_gradient(v, HC, 2, MU)
                      for v in free])
        assert np.max(np.abs(F)) < 1e-14 * MU * h

    def test_registry_accepts_periodic_and_force_is_the_operator(self, channel):
        HC, bV, free = channel
        m = SolverMethods(dim=2, connectivity='periodic', periodic_axes=(0,),
                          frozen_set='membership',
                          viscous_flux='simplex_gradient')
        for v in HC.V:
            v.u = _linear(v.x_a[:2]) + _periodic(v.x_a[:2])
            v.p = 0.0
            v.m = 2.0
        dudt = m.dudt_fn(HC, mu=MU)
        for v in free:
            np.testing.assert_allclose(
                dudt(v), viscous_force_simplex_gradient(v, HC, 2, MU) / 2.0,
                rtol=0, atol=1e-15)
        with pytest.raises(ValueError):
            SolverMethods(dim=2, connectivity='periodic', periodic_axes=(0,),
                          pressure_flux='simplex_gradient')


class TestDualCellIntegrals:
    """``ddgclib.analytical.dual_cell_integrals``: exact cell integrals of
    the integrated error norm of the shear-flow cases, read from the
    simplices so that the seam cells are unwrapped."""

    def test_periodic_cells_tile_the_box(self, channel):
        from ddgclib.analytical import dual_cell_integrals
        HC, bV, free = channel
        ones = dual_cell_integrals(HC, lambda X: np.ones(len(X)))
        for v in HC.V:
            assert ones[v] == pytest.approx(v.dual_vol, rel=1e-12, abs=1e-15)
        # degree 2: the rule is exact, the cells tile the box
        y2 = dual_cell_integrals(HC, lambda X: X[:, 1] ** 2)
        assert sum(y2.values()) == pytest.approx(L * H ** 3 / 3, rel=1e-13)

    def test_equal_to_the_polygon_route_off_the_seam(self):
        from ddgclib.analytical import dual_cell_integrals
        from ddgclib.analytical._integrated_comparison import (
            _dual_cell_pressure_integral_2d_simple,
        )
        from ddgclib.dynamic_integrators._integrators_dynamic import (
            _retopologize,
        )
        from ddgclib.geometry.domains import rectangle
        rng = np.random.default_rng(5)
        res = rectangle(L=1.0, h=1.0, refinement=3)
        HC, bV = res.HC, res.bV
        HC.V.move_all([(v, tuple(v.x_a + 0.03 * rng.uniform(-1, 1, 2)))
                       for v in list(HC.V) if v not in bV])
        _retopologize(HC, bV, 2)
        cells = dual_cell_integrals(
            HC, lambda X: X[:, 0] ** 2 * X[:, 1] + X[:, 1] ** 3)
        for v in HC.V:
            if v in bV:
                continue
            ref = _dual_cell_pressure_integral_2d_simple(
                lambda x: x[0] ** 2 * x[1] + x[1] ** 3, v)
            assert cells[v] == pytest.approx(ref, rel=1e-12, abs=1e-15)

    def test_integrated_l2_norm_of_a_nodal_field(self, channel):
        from ddgclib.analytical import dual_cell_integrals, integrated_l2_norm
        HC, bV, free = channel

        def f(X):
            return np.sin(np.pi * X[:, 1])

        cells = dual_cell_integrals(HC, f)
        for v in HC.V:
            v.u = np.array([cells[v] / v.dual_vol, 0.0])
        assert integrated_l2_norm(HC, free, f, polygon_method='simplex',
                                  value=lambda v: v.u[0]) < 1e-15
        for v in HC.V:
            v.u[0] += 0.01
        assert integrated_l2_norm(HC, free, f, polygon_method='simplex',
                                  value=lambda v: v.u[0]) == pytest.approx(
            0.01, rel=1e-12)

    def test_interpolant_l2_error(self, channel):
        """The nodal norm of the shear-flow cases: zero for a nodal linear
        field, the offset for a shifted one, and the exact interpolation
        error of a quadratic (degree-4 integrand, the rule is exact)."""
        from ddgclib.analytical import interpolant_l2_error
        from ddgclib.analytical._divergence_theorem import (
            _triangle_quadrature_points,
        )
        HC, bV, free = channel

        def lin(X):
            return 0.3 + 0.8 * X[:, 1]

        for v in HC.V:
            v.u = np.array([lin(v.x_a[None, :2])[0], 0.0])
        val = lambda v: v.u[0]                       # noqa: E731
        assert interpolant_l2_error(HC, lin, val) < 1e-15
        assert interpolant_l2_error(
            HC, lambda X: lin(X) - 0.01, val) == pytest.approx(0.01, rel=1e-12)

        def quad(X):
            return X[:, 1] ** 2

        for v in HC.V:
            v.u = np.array([v.x_a[1] ** 2, 0.0])
        # reference: the 7-point rule on the whole (unwrapped) triangles
        rule = np.array(_triangle_quadrature_points(7))
        num = 0.0
        for s in HC._simplices:
            P = np.array([w.x_a[:2] for w in s])
            P[:, 0] -= L * np.round((P[:, 0] - P[0, 0]) / L)
            nod = np.array([w.u[0] for w in s])
            d = P[1:] - P[0]
            area = 0.5 * abs(d[0, 0] * d[1, 1] - d[0, 1] * d[1, 0])
            X = rule[:, :3] @ P
            num += area * rule[:, 3] @ (rule[:, :3] @ nod - quad(X)) ** 2
        assert interpolant_l2_error(HC, quad, val) == pytest.approx(
            np.sqrt(num / (L * H)), rel=1e-11)
