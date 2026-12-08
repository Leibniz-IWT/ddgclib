"""The two-point viscous flux on Voronoi faces across a periodic seam
(2026-12-08; ``viscous_flux='two_point_voronoi'`` under
``connectivity='periodic'``), and the two 3D periodic pieces the moving
shear wave of ``cases_dynamic/shear_wave_3D`` needs: the exact
barycentric face cache (``edge_area_source='p_ij_simplex'``) and the
nodal L2 norm ``interpolant_l2_error(dim=3)`` with the seam simplices
unwrapped.

``retopologize_periodic`` caches the simplices that cross the seam with
the raw coordinates of their real vertices.  Every check compares a
periodic cell with the same cell in the triangulation unrolled onto
three copies of the box (a non-periodic mesh in which the seam cells are
interior cells), as ``test_periodic_simplex_gradient.py`` does for the
cotangent form:

- the force on every free cell equals that of the unrolled cell to
  round-off (2D channel and 3D box, jittered);
- a linear velocity field gives zero force on every closed cell (the
  exact integral of the constant flux mu G n over the closed cell
  boundary), seam cells included;
- in 2D the Voronoi force equals the cotangent force at every vertex.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from hyperct import Complex
from hyperct.ddg import simplex_dual_face_areas

from ddgclib.analytical import interpolant_l2_error
from ddgclib.geometry.periodic import retopologize_periodic
from ddgclib.methods import SolverMethods
from ddgclib.operators.stress import (
    stress_force, viscous_force_simplex_gradient,
    viscous_force_two_point_voronoi, voronoi_edge_weights,
)
from ddgclib.operators.time_step import simplex_viscous_dt
from ddgclib.tests.test_periodic_simplex_gradient import _channel

MU = 0.7
L = 1.0
FLUXES = {'two_point_voronoi': viscous_force_two_point_voronoi,
          'simplex_gradient': viscous_force_simplex_gradient}


def _box(n: int = 4, jitter: float = 0.25, seed: int = 42):
    """x-periodic unit box: tensor grid of n^3 cells (h = 1 / n), the free
    vertices moved by up to ``jitter h`` per coordinate, walls y, z = 0, 1
    frozen (bV), periodic Delaunay rebuild with the exact barycentric
    face cache."""
    h = 1.0 / n
    g = np.linspace(0.0, 1.0, n + 1)
    X = np.array([(x, y, z) for x in g[:-1] for y in g for z in g])
    wall = np.any((X[:, 1:] < 1e-12) | (X[:, 1:] > 1.0 - 1e-12), axis=1)
    rng = np.random.default_rng(seed)
    X[~wall] += jitter * h * rng.uniform(-1.0, 1.0, ((~wall).sum(), 3))
    X[:, 0] %= L
    HC = Complex(3, domain=[(0.0, 1.0)] * 3)
    for x in X:
        v = HC.V[tuple(float(c) for c in x)]
        v.u = np.zeros(3)
        v.p = 0.0
    walls = {v for v in HC.V if np.any(np.abs(v.x_a[1:]) < 1e-12)
             or np.any(np.abs(v.x_a[1:] - 1.0) < 1e-12)}
    bV = set(walls)
    retopologize_periodic(HC, bV, 3, [0], [(0.0, L)] * 3,
                          frozen_set='membership',
                          boundary_filter=lambda v: v in walls,
                          edge_area_source='p_ij_simplex')
    return HC, bV, [v for v in HC.V if v not in bV]


def _key(x) -> tuple:
    return tuple(round(float(c), 9) for c in x)


def _unrolled(HC, dim: int):
    """The periodic triangulation on three copies of the box (shifts -L,
    0, +L along x), every simplex unwrapped about its first vertex.
    Stand-in vertices carry ``x_a`` and ``u``; the stand-in complex has
    ``V`` and ``_simplices`` and no periodic attributes."""
    verts: dict = {}

    def vert(x, u):
        k = _key(x)
        if k not in verts:
            verts[k] = SimpleNamespace(x_a=np.array(x, dtype=float),
                                       u=np.array(u, dtype=float))
        return verts[k]

    simplices = []
    for s in HC._simplices:
        x0 = s[0].x_a[:dim]
        xs = []
        for w in s:
            d = w.x_a[:dim] - x0
            d[0] -= L * np.round(d[0] / L)
            xs.append(x0 + d)
        for shift in (-L, 0.0, L):
            e = np.zeros(dim)
            e[0] = shift
            simplices.append(tuple(vert(x + e, w.u) for x, w in zip(xs, s)))
    return SimpleNamespace(V=list(verts.values()), _simplices=simplices), verts


def _image(v, w, dim: int) -> np.ndarray:
    """Position of *w* at the minimum image of *v* along x."""
    x = w.x_a[:dim].copy()
    x[0] += L * np.round((v.x_a[0] - x[0]) / L)
    return x


def _seam(HC) -> set:
    return {w for s in HC._simplices
            if np.ptp([w.x_a[0] for w in s]) > 0.5 * L for w in s}


def _linear(x: np.ndarray, dim: int) -> np.ndarray:
    # depends on the wall-normal coordinates only (x-periodic)
    if dim == 2:
        return np.array([0.8 * x[1] - 0.3, -0.5 * x[1] + 0.2])
    return np.array([0.8 * x[1] - 0.3 * x[2], -0.5 * x[2] + 0.1,
                     0.2 * x[1]])


def _periodic(x: np.ndarray, dim: int) -> np.ndarray:
    k = 2.0 * np.pi / L
    out = np.array([np.sin(k * x[0]) * np.cos(np.pi * x[1]),
                    np.cos(2 * k * x[0]) * np.sin(np.pi * x[1]),
                    np.sin(k * x[0] + 0.3) * x[-1]])
    return out[:dim]


@pytest.fixture(scope='module')
def channel():
    return _channel()


@pytest.fixture(scope='module')
def box3():
    return _box()


class TestTwoD:
    def test_seam_cells_equal_unrolled_interior(self, channel):
        HC, bV, free = channel
        for v in HC.V:
            v.u = _linear(v.x_a[:2], 2) + _periodic(v.x_a[:2], 2)
        tiled, verts = _unrolled(HC, 2)
        assert len(_seam(HC) - bV) >= 6
        scale = MU * 2 * np.pi        # mu |grad u| x cell perimeter
        for v in free:
            F = viscous_force_two_point_voronoi(v, HC, 2, MU)
            F_ref = viscous_force_two_point_voronoi(verts[_key(v.x_a[:2])],
                                                    tiled, 2, MU)
            np.testing.assert_allclose(F, F_ref, rtol=0, atol=1e-13 * scale)

    def test_linear_field_zero_on_closed_cells(self, channel):
        HC, bV, free = channel
        for v in HC.V:
            v.u = _linear(v.x_a[:2], 2)
        F = np.array([viscous_force_two_point_voronoi(v, HC, 2, MU)
                      for v in free])
        assert np.max(np.abs(F)) < 1e-14 * MU / 8

    def test_equals_the_cotangent_form_at_every_vertex(self, channel):
        HC, bV, free = channel
        for v in HC.V:
            v.u = _linear(v.x_a[:2], 2) + _periodic(v.x_a[:2], 2)
        for v in HC.V:                         # walls included
            np.testing.assert_allclose(
                viscous_force_two_point_voronoi(v, HC, 2, MU),
                viscous_force_simplex_gradient(v, HC, 2, MU),
                rtol=0, atol=1e-13 * MU * 2 * np.pi)

    def test_registry_force_and_step_bound(self, channel):
        HC, bV, free = channel
        m = SolverMethods(dim=2, connectivity='periodic', periodic_axes=(0,),
                          frozen_set='membership',
                          viscous_flux='two_point_voronoi',
                          viscous_dt_factor=0.5)
        for v in HC.V:
            v.u = _linear(v.x_a[:2], 2) + _periodic(v.x_a[:2], 2)
            v.p = 0.0
            v.m = 2.0
        dudt = m.dudt_fn(HC, mu=MU)
        for v in free:
            np.testing.assert_allclose(
                dudt(v), viscous_force_two_point_voronoi(v, HC, 2, MU) / 2.0,
                rtol=0, atol=1e-15)
        # every free vertex of a 2D Delaunay mesh has nonnegative weights:
        # the absolute weight sum is the cotangent stiffness diagonal
        assert simplex_viscous_dt(HC, free, 2, MU, 0.5,
                                  'two_point_voronoi') == pytest.approx(
            simplex_viscous_dt(HC, free, 2, MU, 0.5), rel=1e-12)


class TestThreeD:
    def test_periodic_tiling(self, box3):
        HC, bV, free = box3
        P = np.array([[w.x_a for w in s] for s in HC._simplices])
        d = P[:, 1:] - P[:, :1]
        assert np.abs(d[..., 0]).max() > 0.5 * L       # seam simplices
        d[..., 0] -= L * np.round(d[..., 0] / L)
        assert np.abs(np.linalg.det(d)).sum() / 6 == pytest.approx(1.0,
                                                                   rel=1e-13)
        owners: Counter = Counter()
        for s in HC._simplices:
            for j in range(4):
                owners[frozenset(id(w) for k, w in enumerate(s) if k != j)] += 1
        assert set(owners.values()) == {1, 2}
        on_wall = {id(w) for w in bV}
        assert all(f <= on_wall for f, c in owners.items() if c == 1)
        assert sum(v.dual_vol for v in HC.V) == pytest.approx(1.0, rel=1e-13)

    @pytest.mark.parametrize('flux', list(FLUXES))
    def test_seam_cells_equal_unrolled_interior(self, box3, flux):
        HC, bV, free = box3
        for v in HC.V:
            v.u = _linear(v.x_a, 3) + _periodic(v.x_a, 3)
        tiled, verts = _unrolled(HC, 3)
        assert len(_seam(HC) - bV) >= 16
        scale = MU * 6.0              # mu |grad u| x cell surface (h = 1/4)
        for v in free:
            F = FLUXES[flux](v, HC, 3, MU)
            F_ref = FLUXES[flux](verts[_key(v.x_a)], tiled, 3, MU)
            np.testing.assert_allclose(F, F_ref, rtol=0, atol=1e-13 * scale)

    @pytest.mark.parametrize('flux', list(FLUXES))
    def test_linear_field_zero_on_closed_cells(self, box3, flux):
        HC, bV, free = box3
        for v in HC.V:
            v.u = _linear(v.x_a, 3)
        F = np.array([FLUXES[flux](v, HC, 3, MU) for v in free])
        # scale: mu |grad u| x cell surface (about 6 h^2, h = 1/4)
        assert np.max(np.abs(F)) < 1e-14 * MU * 6 / 16

    def test_voronoi_weights_nonnegative_on_the_delaunay_mesh(self, box3):
        HC, bV, free = box3
        for v in free:
            _, w = voronoi_edge_weights(v, HC, 3)
            assert w.min() > -1e-10 * np.abs(w).sum()

    def test_registry_accepts_periodic_and_force_is_the_operator(self, box3):
        HC, bV, free = box3
        m = SolverMethods(dim=3, connectivity='periodic', periodic_axes=(0,),
                          frozen_set='membership',
                          viscous_flux='two_point_voronoi',
                          edge_area_source='p_ij_simplex',
                          viscous_dt_factor=0.5)
        for v in HC.V:
            v.u = _linear(v.x_a, 3) + _periodic(v.x_a, 3)
            v.m = 2.0
        dudt = m.dudt_fn(HC, mu=MU)
        for v in free:
            np.testing.assert_allclose(
                dudt(v), viscous_force_two_point_voronoi(v, HC, 3, MU) / 2.0,
                rtol=0, atol=1e-15)


class TestPeriodicExactFaces:
    """``edge_area_source='p_ij_simplex'`` on the 3D periodic path: the
    faces of the seam edges are those of the wrapped tetrahedra."""

    @pytest.mark.parametrize('jitter', [0.25, 0.0])
    def test_cells_close_and_are_linearly_precise(self, jitter):
        # jitter 0: the tensor grid, with flat (cospherical) tetrahedra
        HC, bV, free = _box(jitter=jitter)
        cache = HC._edge_area_cache
        for v in free:
            nb = list(v.nn)
            A = np.array([cache[id(v)][id(w)] for w in nb])
            D = np.array([_image(v, w, 3) - v.x_a for w in nb])
            np.testing.assert_allclose(A.sum(axis=0), 0.0, atol=1e-15)
            np.testing.assert_allclose(0.5 * D.T @ A,
                                       v.dual_vol * np.eye(3), atol=1e-15)

    def test_cache_equals_the_unrolled_faces(self, box3):
        HC, bV, free = box3
        tiled, verts = _unrolled(HC, 3)
        ref = simplex_dual_face_areas(tiled, 3)
        cache = HC._edge_area_cache
        for v in free:
            home = verts[_key(v.x_a)]
            for w in v.nn:
                img = verts[_key(_image(v, w, 3))]
                np.testing.assert_allclose(cache[id(v)][id(w)],
                                           ref[id(home)][id(img)],
                                           rtol=0, atol=1e-15)

    def test_two_point_force_reads_them(self, box3):
        HC, bV, free = box3
        for v in HC.V:
            v.u = _linear(v.x_a, 3) + _periodic(v.x_a, 3)
        cache = HC._edge_area_cache
        for v in _seam(HC) - bV:
            F_ref = np.zeros(3)
            for w in v.nn:
                d = _image(v, w, 3) - v.x_a
                F_ref += (MU / np.dot(d, d) * (w.u - v.u)
                          * np.dot(d, cache[id(v)][id(w)]))
            np.testing.assert_allclose(
                stress_force(v, dim=3, mu=MU, HC=HC), F_ref, rtol=0,
                atol=1e-15)


class TestInterpolantL2Error3D:
    """``interpolant_l2_error(dim=3)`` on the periodic box: the seam
    tetrahedra are unwrapped about their first vertex (f periodic)."""

    @staticmethod
    def _f(X: np.ndarray) -> np.ndarray:
        return X[:, 1] ** 2 + np.sin(2 * np.pi * X[:, 0] / L) * X[:, 2]

    def test_linear_nodal_field_and_offset(self, box3):
        HC, bV, free = box3
        lin = lambda X: 0.3 + 0.8 * X[:, 1] - 0.2 * X[:, 2]   # noqa: E731
        val = lambda v: float(lin(v.x_a[None, :])[0])         # noqa: E731
        assert interpolant_l2_error(HC, lin, val, dim=3) < 1e-15
        assert interpolant_l2_error(HC, lambda X: lin(X) - 0.01, val,
                                    dim=3) == pytest.approx(0.01, rel=1e-12)

    def test_equals_the_unwrapped_tetrahedra(self, box3):
        HC, bV, free = box3
        for v in HC.V:
            v.val = float(self._f(v.x_a[None, :])[0]) + 0.01 * v.x_a[1]
        home, verts = _unrolled(HC, 3)
        one_copy = SimpleNamespace(_simplices=home._simplices[1::3])
        for w in verts.values():
            w.val = float(self._f(w.x_a[None, :])[0]) + 0.01 * w.x_a[1]
        E = interpolant_l2_error(HC, self._f, lambda v: v.val, dim=3)
        E_ref = interpolant_l2_error(one_copy, self._f, lambda v: v.val,
                                     dim=3)
        assert E > 1e-3
        assert E == pytest.approx(E_ref, rel=1e-12)
