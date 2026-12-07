"""Method axis ``force_balance`` (laneQ, 2026-12): the residual force of
a reference state at rest, recorded once and subtracted.

The droplet tests are the acceptance of the lane on small meshes: the
UNPERTURBED droplet of the oscillating-droplet setup, which moves under
the default force, stays at rest when the axis is set, through the
library integrator and the preset's own retopology.
"""
from __future__ import annotations

import warnings
from functools import partial

import numpy as np
import pytest

from ddgclib.methods import AXES, PRESETS, SolverMethods
from ddgclib.operators.force_balance import (
    balanced_dudt, record_reference_force,
)

R0 = 0.01
GAMMA = 0.05
EPS = 0.05


class _V:
    def __init__(self, m, F_ref=None):
        self.m = m
        if F_ref is not None:
            self.F_ref = np.asarray(F_ref, dtype=float)


class TestWrapper:
    def test_subtracts_reference_force_over_mass(self):
        fn = balanced_dudt(lambda v: np.array([1.0, 2.0]), 2)
        a = fn(_V(2.0, [4.0, -2.0]))
        np.testing.assert_allclose(a, [1.0 - 2.0, 2.0 + 1.0], rtol=0, atol=0)

    def test_vertex_without_reference_is_untouched(self):
        raw = np.array([1.0, 2.0])
        fn = balanced_dudt(lambda v: raw, 2)
        assert fn(_V(2.0)) is raw

    def test_exposes_the_unbalanced_function(self):
        def raw(v):
            return np.zeros(2)
        raw.stress_fn = 'S'
        fn = balanced_dudt(raw, 2)
        assert fn.unbalanced is raw and fn.stress_fn == 'S'

    def test_record_stores_force_and_zero_on_frozen(self):
        class HC:
            V = [_V(2.0), _V(3.0)]
        frozen = {HC.V[1]}
        f_max = record_reference_force(
            HC, frozen, lambda v: np.array([1.0, 0.0, 9.0]), 2)
        np.testing.assert_array_equal(HC.V[0].F_ref, [2.0, 0.0])
        np.testing.assert_array_equal(HC.V[1].F_ref, [0.0, 0.0])
        assert f_max == 2.0


class TestAxis:
    def test_registered_and_default_none(self):
        ax = AXES['force_balance']
        assert ax.default is None and ax.explicit
        assert ax.keys() == [None, 'reference_residual']
        assert SolverMethods(dim=2).force_balance is None

    def test_unknown_value_raises(self):
        with pytest.raises(ValueError):
            SolverMethods(dim=2, force_balance='nope')

    def test_default_returns_the_partial_itself(self):
        m = SolverMethods(dim=2, phases='multi')
        fn = m.dudt_fn(object(), mps=object())
        assert isinstance(fn, partial) and not hasattr(fn, 'unbalanced')
        assert m.record_reference_force(None, set(), fn) == 0.0

    def test_option_wraps_the_same_partial(self):
        m = SolverMethods(dim=2, phases='multi')
        mps, HC = object(), object()
        raw = m.dudt_fn(HC, mps=mps)
        fn = m.replace(force_balance='reference_residual').dudt_fn(
            HC, mps=mps)
        assert fn.unbalanced.func is raw.func
        assert fn.unbalanced.keywords == raw.keywords

    def test_body_force_is_inside_the_balance(self):
        m = SolverMethods(dim=2, force_balance='reference_residual')
        fn = m.dudt_fn(object(), mu=1.0, body_force=[0.0, -9.81])
        np.testing.assert_array_equal(fn.body_force, [0.0, -9.81])
        assert fn.unbalanced.body_force is fn.body_force


    def test_integrate_without_a_recorded_reference_raises(self):
        from hyperct import Complex
        HC = Complex(2, domain=[(0.0, 1.0)] * 2)
        HC.triangulate()
        m = SolverMethods(dim=2, connectivity='frozen',
                          force_balance='reference_residual')
        with pytest.raises(ValueError, match='record_reference_force'):
            m.integrate(HC, set(), lambda v: np.zeros(2), dt=1e-3, n_steps=1)


def _droplet(dim, methods, epsilon, refinement):
    from cases_dynamic.oscillating_droplet.src._setup import (
        setup_oscillating_droplet,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return setup_oscillating_droplet(
            dim=dim, R0=R0, epsilon=epsilon, gamma=GAMMA, L_domain=5 * R0,
            refinement_outer=refinement, refinement_droplet=refinement,
            methods=methods)


def _run(dim, methods, epsilon, refinement, n_steps):
    from cases_dynamic.oscillating_droplet.diagnose_box_shift import _cfl_dt
    HC, bV, mps, bc_set, dudt_fn, _r, params = _droplet(
        dim, methods, epsilon, refinement)
    r0 = {v: float(np.linalg.norm(v.x_a[:dim])) for v in HC.V
          if getattr(v, 'is_interface', False)}
    dt = _cfl_dt(HC, dim, 800.0, 800.0, GAMMA)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=n_steps,
                          bc_set=bc_set, mps=mps)
    moved = max(abs(float(np.linalg.norm(v.x_a[:dim])) - r) for v, r in
                r0.items()) / (EPS * R0)
    ke = sum(0.5 * float(v.m) * float(v.u[:dim] @ v.u[:dim]) for v in HC.V)
    return moved, ke, params, mps


@pytest.mark.parametrize('dim,preset,refinement,n_steps', [
    (2, 'oscillating_droplet_2D', 2, 40),
    (3, 'oscillating_droplet_3D', 1, 20),
])
class TestUnperturbedDropletAtRest:
    """eps = 0: the residual force of the discrete circle / sphere moves
    the droplet under the default force and not under the balance.  In
    3D the test also holds the reference to the state AFTER the run's
    first retopology (the dual faces of the setup differ from the run's;
    a reference recorded in the setup state leaves 0.03 gamma R0)."""

    def test_default_force_moves_it(self, dim, preset, refinement, n_steps):
        methods = PRESETS[preset].replace(force_balance=None)
        moved, ke, params, _ = _run(dim, methods, 0.0, refinement, n_steps)
        assert params['reference_force_max'] is None
        assert moved > 1e-3
        assert ke > 0.0

    def test_balance_keeps_it_at_rest(self, dim, preset, refinement, n_steps):
        methods = PRESETS[preset].replace(
            force_balance='reference_residual')
        moved, ke, params, mps = _run(dim, methods, 0.0, refinement, n_steps)
        scale = GAMMA * R0 if dim == 3 else GAMMA
        assert params['reference_force_max'] / scale > 1e-2
        assert moved < 1e-9
        assert ke < 1e-24

    def test_perturbation_is_a_displacement_of_the_reference(
            self, dim, preset, refinement, n_steps):
        """The reference force is that of the unperturbed droplet whatever
        the amplitude, the perturbed droplet starts at R0 (1 + eps) and the
        reference step does not use up a call of the projection cadence."""
        methods = PRESETS[preset].replace(
            force_balance='reference_residual', projection_every=2,
            **({} if dim == 2 else {'connectivity': 'dual_only'}))
        out0 = _droplet(dim, methods, 0.0, refinement)
        out = _droplet(dim, methods, EPS, refinement)
        # (two setups in one process agree to round-off, not to the bit)
        assert out[6]['reference_force_max'] == pytest.approx(
            out0[6]['reference_force_max'], rel=1e-9)
        F0 = sorted(float(np.linalg.norm(v.F_ref)) for v in out0[0].V)
        F1 = sorted(float(np.linalg.norm(v.F_ref)) for v in out[0].V)
        np.testing.assert_allclose(F0, F1, rtol=1e-9,
                                   atol=1e-9 * out0[6]['reference_force_max'])
        r_max = max(float(np.linalg.norm(v.x_a[:dim])) for v in out[0].V
                    if getattr(v, 'is_interface', False))
        assert r_max == pytest.approx(R0 * (1 + EPS), rel=1e-8)
        assert not hasattr(out[2], '_projection_call_idx')
