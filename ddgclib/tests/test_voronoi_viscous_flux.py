"""Tests for the two-point viscous flux on Voronoi (circumcentric) faces
(2026-12-07): method axis ``viscous_flux``, value ``'two_point_voronoi'``.

    F_v,i = mu sum_j w_ij (u_j - u_i),   w_ij = |S^V_ij| / |d_ij|

``S^V_ij`` is the signed circumcentric dual face of the edge, summed over
the simplices around the edge from the cache ``HC._simplices``.  The
pressure force and the parcel volumes keep the barycentric dual.  The
oracle of the 3D faces is ``scipy.spatial.Voronoi`` (independent of the
library, as in benchmarks/results/integrated/review_2026-12-07/voronoi_3d.py).
"""
from functools import partial

import numpy as np
import numpy.testing as npt
import pytest

from ddgclib.dynamic_integrators._integrators_dynamic import _retopologize
from ddgclib.geometry.domains import box, cylinder_volume, rectangle
from ddgclib.methods import AXES, SolverMethods
from ddgclib.operators.stress import (
    dudt_i, stress_force, viscous_flux_methods,
    viscous_force_simplex_gradient, viscous_force_two_point_voronoi,
    voronoi_edge_weights,
)
from ddgclib.operators.time_step import simplex_viscous_dt


def _jittered(dim: int, seed: int = 1, amplitude: float = 0.03):
    """Builder mesh, interior vertices moved at random, reconnected by
    the library Delaunay retopology (as test_simplex_gradient_flux.py)."""
    rng = np.random.default_rng(seed)
    res = (rectangle(L=2.0, h=1.0, refinement=3) if dim == 2
           else box(Lx=1.0, Ly=1.0, Lz=1.0, refinement=2))
    HC, bV = res.HC, res.bV
    HC.V.move_all([(v, tuple(v.x_a + amplitude * rng.uniform(-1, 1, dim)))
                   for v in list(HC.V) if v not in bV])
    _retopologize(HC, bV, dim)
    for v in HC.V:
        v.u = np.zeros(dim)
        v.p = 0.0
        v.m = 1.0
    return HC, bV, rng


def _interior(HC):
    return [v for v in HC.V if not v.boundary]


def _weights(v, HC, dim) -> dict:
    verts, w = voronoi_edge_weights(v, HC, dim)
    return {id(nb): float(x) for nb, x in zip(verts, w)}


class TestRegistry:
    def test_key_and_axis(self):
        assert (viscous_flux_methods["two_point_voronoi"]
                is viscous_force_two_point_voronoi)
        ax = AXES['viscous_flux']
        assert ax.default == 'two_point'
        assert {o.key for o in ax.options} == set(
            viscous_flux_methods.available())

    def test_default_unchanged(self):
        HC, _, rng = _jittered(2)
        for v in HC.V:
            v.u = rng.normal(size=2)
        v = _interior(HC)[0]
        npt.assert_array_equal(
            stress_force(v, dim=2, mu=0.3, HC=HC),
            stress_force(v, dim=2, mu=0.3, HC=HC, viscous_flux='two_point'))


def test_2d_equals_the_cotangent_form_at_every_vertex():
    """In 2D the signed Voronoi weight of an edge in a triangle is
    1/2 cot of the opposite angle: the force equals the cotangent (P1)
    force to round-off, hull vertices included."""
    HC, _, rng = _jittered(2)
    for v in HC.V:
        v.u = rng.normal(size=2)
    for v in HC.V:
        npt.assert_allclose(
            viscous_force_two_point_voronoi(v, HC, 2, 0.7),
            viscous_force_simplex_gradient(v, HC, 2, 0.7),
            rtol=1e-11, atol=1e-12)


def test_3d_weights_are_the_scipy_voronoi_faces():
    """Interior edges of a jittered Delaunay mesh: w_ij |d_ij| equals the
    area of the Voronoi ridge between i and j (scipy, qhull)."""
    from scipy.spatial import Voronoi
    HC, _, _ = _jittered(3, amplitude=0.04)
    verts = list(HC.V)
    X = np.array([v.x_a[:3] for v in verts])
    vor = Voronoi(X)
    n_checked = 0
    for (i, j), rv in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in rv or verts[i].boundary or verts[j].boundary:
            continue
        P = vor.vertices[rv]
        d = X[j] - X[i]
        e1 = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 * np.linalg.norm(d)
                      else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d / np.linalg.norm(d), e1)
        c = P.mean(axis=0)
        P = P[np.argsort(np.arctan2((P - c) @ e2, (P - c) @ e1))]
        area = np.linalg.norm(0.5 * np.cross(
            P - c, np.roll(P, -1, axis=0) - c).sum(axis=0))
        w = _weights(verts[i], HC, 3)[id(verts[j])]
        npt.assert_allclose(w * np.linalg.norm(d), area, rtol=1e-9,
                            atol=1e-13)
        n_checked += 1
    assert n_checked > 300


@pytest.mark.parametrize('dim', [2, 3])
class TestTwoPointVoronoi:
    def test_linear_precision(self, dim):
        """Zero for a linear velocity at every interior vertex of a
        jittered Delaunay mesh; the barycentric two-point flux is not."""
        HC, _, rng = _jittered(dim)
        A = rng.normal(size=(dim, dim))
        b = rng.normal(size=dim)
        for v in HC.V:
            v.u = A @ v.x_a[:dim] + b
        interior = _interior(HC)
        voronoi = max(np.abs(stress_force(
            v, dim=dim, mu=1.0, HC=HC, viscous_flux='two_point_voronoi')).max()
            for v in interior)
        two_point = max(np.abs(stress_force(
            v, dim=dim, mu=1.0, HC=HC)).max() for v in interior)
        assert voronoi < 1e-13
        assert two_point > 1e-2

    def test_symmetric_weights_momentum_and_dissipation(self, dim):
        """w_ij = w_ji (pairwise antisymmetric flux, the forces sum to
        zero) and u . F <= 0 for a random field."""
        HC, _, rng = _jittered(dim)
        W = {id(v): _weights(v, HC, dim) for v in HC.V}
        for v in HC.V:
            for nb in v.nn:
                assert W[id(v)][id(nb)] == pytest.approx(
                    W[id(nb)][id(v)], rel=1e-10, abs=1e-14)
        for v in HC.V:
            v.u = rng.normal(size=dim)
        F = {v: viscous_force_two_point_voronoi(v, HC, dim, 0.7)
             for v in HC.V}
        npt.assert_allclose(sum(F.values()), 0.0, atol=1e-12)
        assert sum(float(v.u @ f) for v, f in F.items()) < 0.0

    def test_stress_force_dispatch(self, dim):
        """The viscous part is swapped, the pressure part is the centred
        flux on the barycentric faces as before."""
        HC, _, rng = _jittered(dim)
        for v in HC.V:
            v.u = rng.normal(size=dim)
            v.p = float(rng.normal())
        v = _interior(HC)[3]
        pressure = stress_force(v, dim=dim, mu=0.0, HC=HC)
        mixed = stress_force(v, dim=dim, mu=0.3, HC=HC,
                             viscous_flux='two_point_voronoi')
        npt.assert_allclose(
            mixed, pressure + viscous_force_two_point_voronoi(v, HC, dim, 0.3),
            rtol=0, atol=1e-13)


def test_3d_flat_tetrahedra_of_the_builder_cylinder():
    """qhull returns coplanar (cocircular) tetrahedra on the structured
    cylinder.  Their signed Voronoi pieces vanish, so leaving them out
    keeps the forces finite and linear precision at every interior
    vertex."""
    res = cylinder_volume(R=0.5, L=3.0, refinement=1, flow_axis=2)
    HC, bV = res.HC, res.bV
    _retopologize(HC, bV, 3)
    pts = np.array([[w.x_a for w in s] for s in HC._simplices])
    vol = np.abs(np.linalg.det(pts[:, 1:] - pts[:, :1])) / 6.0
    assert (vol < 1e-14).sum() > 0
    g = np.array([[0.3, -1.0, 2.0], [0.5, 0.2, -0.7], [1.1, 0.4, 0.9]])
    for v in HC.V:
        v.u = g @ v.x_a
    for v in HC.V:
        F = viscous_force_two_point_voronoi(v, HC, 3, 1.0)
        assert np.all(np.isfinite(F))
        if not v.boundary:
            assert np.abs(F).max() < 1e-12


class TestNegativeWeights:
    @staticmethod
    def _kite():
        """Two triangles on the edge a-b whose opposite angles sum to more
        than 180 degrees: not locally Delaunay, negative weight on a-b."""
        from hyperct import Complex
        HC = Complex(2, domain=[(-2.0, 2.0), (-2.0, 2.0)])
        a, b = HC.V[(-1.0, 0.0)], HC.V[(1.0, 0.0)]
        c, d = HC.V[(0.0, 0.2)], HC.V[(0.0, -0.3)]
        for p, q in ((a, b), (a, c), (b, c), (a, d), (b, d)):
            p.connect(q)
        HC._simplices = [(a, b, c), (a, b, d)]
        for v in (a, b, c, d):
            v.u = np.array([2.0 * v.x_a[0] - v.x_a[1], 0.5 * v.x_a[1]])
        return HC, (a, b, c, d)

    def test_signed_weight_is_kept_and_flagged(self):
        HC, (a, b, c, d) = self._kite()
        w = _weights(a, HC, 2)[id(b)]
        def cot(p, q, r) -> float:        # angle at r
            e1, e2 = p.x_a - r.x_a, q.x_a - r.x_a
            return float(e1 @ e2 / abs(e1[0] * e2[1] - e1[1] * e2[0]))

        assert w == pytest.approx(0.5 * (cot(a, b, c) + cot(a, b, d)),
                                  rel=1e-12)
        assert w < 0.0
        with pytest.warns(RuntimeWarning, match='not Delaunay'):
            viscous_force_two_point_voronoi(c, HC, 2, 1.0)
            viscous_force_two_point_voronoi(a, HC, 2, 1.0)


class TestSolverMethods:
    def test_bound_and_recorded(self):
        HC, _, _ = _jittered(3)
        m = SolverMethods(dim=3, viscous_flux='two_point_voronoi')
        fn = m.dudt_fn(HC, mu=0.1)
        assert isinstance(fn, partial) and fn.func is dudt_i
        assert fn.keywords['viscous_flux'] == 'two_point_voronoi'
        assert SolverMethods.from_dict(m.to_dict()) == m

    @pytest.mark.parametrize('kw', [
        dict(dim=1, viscous_flux='two_point_voronoi'),
        dict(dim=2, phases='multi', viscous_flux='two_point_voronoi'),
        # periodic: allowed since 2026-12-08 (test_periodic_voronoi_
        # viscous_flux.py)
    ])
    def test_combinations_that_would_not_work_raise(self, kw):
        with pytest.raises(ValueError):
            SolverMethods(**kw)


class TestTimeStep:
    def test_bound_is_the_absolute_weight_sum(self):
        """dt = c min_i m_i / (mu sum_j |w_ij|)."""
        HC, bV, _ = _jittered(3)
        free = [v for v in HC.V if v not in bV]
        mu, c = 0.2, 0.5
        expect = c * min(
            v.m / (mu * np.abs(voronoi_edge_weights(v, HC, 3)[1]).sum())
            for v in free)
        assert simplex_viscous_dt(HC, free, 3, mu, c_visc=c,
                                  viscous_flux='two_point_voronoi') == \
            pytest.approx(expect, rel=1e-12)

    def test_2d_equals_the_cotangent_bound_with_positive_weights(self):
        HC, bV, _ = _jittered(2)
        free = [v for v in HC.V if v not in bV
                and (voronoi_edge_weights(v, HC, 2)[1] >= 0).all()]
        assert len(free) > 50
        assert simplex_viscous_dt(HC, free, 2, 0.3,
                                  viscous_flux='two_point_voronoi') == \
            pytest.approx(simplex_viscous_dt(HC, free, 2, 0.3), rel=1e-11)

    def test_integrate_accepts_the_factor(self):
        HC, bV, rng = _jittered(2)
        for v in HC.V:
            if v not in bV:
                v.u = 1e-3 * rng.normal(size=2)
        m = SolverMethods(dim=2, viscous_flux='two_point_voronoi',
                          viscous_dt_factor=0.5)
        t = m.integrate(HC, bV, m.dudt_fn(HC, mu=0.1), dt=1.0, t_end=1e-3,
                        mu=0.1)
        assert t == pytest.approx(1e-3)
