"""Explicit time step from the current viscous stencil (2026-12-07; method
axis ``viscous_dt_factor``).

The simplex-gradient (cotangent) viscous force is ``F = -K u`` with a
symmetric stiffness matrix ``K``.  Symplectic Euler is explicit in the
velocity, ``u <- u - dt M^{-1} K u``, and stable for
``dt lambda_max(M^{-1} K) <= 2``.  With ``g = max_i dt K_ii / m_i``:

- ``g <= 1`` is sufficient for stability when the edge weights are
  non-negative (Gershgorin: ``lambda_max <= max_i 2 K_ii / m_i``);
- ``g > 2`` is sufficient for instability (Rayleigh quotient of the unit
  vector of the deciding vertex: ``lambda_max >= K_ii / m_i``).

``ddgclib.operators.time_step.simplex_viscous_dt`` returns
``c min_i m_i / K_ii`` on the current simplices; ``viscous_dt_factor=c``
makes ``SolverMethods.integrate`` take ``min(dt, that bound)`` after the
retopology of every step and end the run at ``t_end``.
"""
from __future__ import annotations

import numpy as np
import pytest

from ddgclib.dynamic_integrators._integrators_dynamic import _retopologize
from ddgclib.geometry.domains import rectangle
from ddgclib.methods import SolverMethods
from ddgclib.operators.stress import viscous_force_simplex_gradient
from ddgclib.operators.time_step import simplex_viscous_dt

MU = 0.3


def _mesh(seed: int = 3, amplitude: float = 0.03):
    """Jittered 2D builder mesh, reconnected by Delaunay, masses from
    the dual volumes (rho = 2)."""
    rng = np.random.default_rng(seed)
    res = rectangle(L=1.0, h=1.0, refinement=3)
    HC, bV = res.HC, res.bV
    HC.V.move_all([(v, tuple(v.x_a + amplitude * rng.uniform(-1, 1, 2)))
                   for v in list(HC.V) if v not in bV])
    _retopologize(HC, bV, 2)
    for v in HC.V:
        v.u = np.zeros(2)
        v.p = 0.0
        v.m = 2.0 * v.dual_vol
    free = [v for v in HC.V if v not in bV]
    return HC, bV, free


def _diagonal(HC, v) -> float:
    """K_ii from the force itself: u = e_x at v, zero elsewhere."""
    for w in HC.V:
        w.u = np.zeros(2)
    v.u = np.array([1.0, 0.0])
    K = -viscous_force_simplex_gradient(v, HC, 2, MU)[0]
    v.u = np.zeros(2)
    return float(K)


def test_bound_is_the_stiffness_diagonal():
    HC, bV, free = _mesh()
    ref = min(v.m / _diagonal(HC, v) for v in free)
    assert simplex_viscous_dt(HC, free, 2, MU, c_visc=1.0) == pytest.approx(
        ref, rel=1e-13)
    assert simplex_viscous_dt(HC, free, 2, MU, c_visc=0.5) == pytest.approx(
        0.5 * ref, rel=1e-13)


def _energy_growth(factor: float, n_steps: int = 30) -> float:
    """Kinetic energy after / before *n_steps* steps of the factor's
    bound, from a random velocity of amplitude 1e-12 (the mesh does not
    move noticeably; connectivity frozen)."""
    HC, bV, free = _mesh()
    rng = np.random.default_rng(0)
    for v in free:
        v.u = 1e-12 * rng.uniform(-1, 1, 2)
    m = SolverMethods(dim=2, connectivity='frozen',
                      viscous_flux='simplex_gradient',
                      viscous_dt_factor=factor)
    ke0 = sum(v.m * v.u @ v.u for v in free)
    dt = simplex_viscous_dt(HC, free, 2, MU, c_visc=factor)
    m.integrate(HC, bV, m.dudt_fn(HC, mu=MU), dt=1.0, t_end=n_steps * dt,
                mu=MU)
    return sum(v.m * v.u @ v.u for v in free) / ke0


def test_factor_one_is_stable_and_above_two_is_not():
    assert _energy_growth(1.0) < 1.0
    assert _energy_growth(2.5) > 1e3


def test_integrate_follows_the_bound_and_ends_at_t_end():
    HC, bV, free = _mesh()
    m = SolverMethods(dim=2, connectivity='frozen',
                      viscous_flux='simplex_gradient', viscous_dt_factor=0.5)
    bound = simplex_viscous_dt(HC, free, 2, MU, c_visc=0.5)
    times: list[float] = []
    t_end = 7.3 * bound
    t = m.integrate(HC, bV, m.dudt_fn(HC, mu=MU), dt=1.0, t_end=t_end, mu=MU,
                    callback=lambda step, t, *a, **k: times.append(t))
    assert t == pytest.approx(t_end, rel=1e-14)
    steps = np.diff([0.0] + times)
    assert len(steps) == 8
    np.testing.assert_allclose(steps[:-1], bound, rtol=1e-12)
    assert steps[-1] == pytest.approx(0.3 * bound, rel=1e-9)
    # the dt given is the cap: a smaller one is taken as it is
    times.clear()
    m.integrate(HC, bV, m.dudt_fn(HC, mu=MU), dt=0.4 * bound,
                t_end=2.0 * bound, mu=MU,
                callback=lambda step, t, *a, **k: times.append(t))
    np.testing.assert_allclose(np.diff([0.0] + times), 0.4 * bound,
                               rtol=1e-12)


def test_default_is_the_fixed_step():
    assert SolverMethods(dim=2).viscous_dt_factor is None
    HC, bV, free = _mesh()
    m = SolverMethods(dim=2, connectivity='frozen',
                      viscous_flux='simplex_gradient')
    with pytest.raises(ValueError, match='mu'):
        m.integrate(HC, bV, m.dudt_fn(HC, mu=MU), dt=1e-3, n_steps=1, mu=MU)
    with pytest.raises(ValueError, match='t_end'):
        m.replace(viscous_dt_factor=0.5).integrate(
            HC, bV, m.dudt_fn(HC, mu=MU), dt=1e-3, n_steps=1, mu=MU)


@pytest.mark.parametrize('kw', [
    dict(dim=2, viscous_flux='simplex_gradient', viscous_dt_factor=0.0),
    dict(dim=2, viscous_dt_factor=0.5),                  # two-point flux
    dict(dim=2, viscous_flux='simplex_gradient', viscous_dt_factor=0.5,
         integrator='euler'),
    dict(dim=2, phases='multi', viscous_dt_factor=0.5),
])
def test_invalid_combinations_raise(kw):
    with pytest.raises(ValueError):
        SolverMethods(**kw)
