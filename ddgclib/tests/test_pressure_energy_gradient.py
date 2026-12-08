"""Multiphase option ``pressure_force='energy_gradient'`` (laneF, 2026-12):
the pressure force as minus the gradient of the compression energy the
per-phase equation of state stores.

The stored state is, per dual cell ``j`` and phase ``k``, a mass
``m_jk``, a sub-volume ``V_jk`` (``split_method='neighbour_count'``) and
``p_jk = eos_k(m_jk / V_jk)``.  With ``E_c = sum_jk m_jk e_k(rho_jk)``,
``de_k / drho = p_k / rho^2``::

    F_i = - dE_c / dx_i = sum_jk p_jk dV_jk / dx_i

The tests check that identity by finite differences on the droplet
meshes of the oscillating-droplet setup (2D and 3D, non-uniform
pressures), the conservation of momentum, the reduction to the centred
flux away from the interface, and the wiring of the axis.
"""
from __future__ import annotations

import warnings
from functools import partial

import numpy as np
import pytest

from ddgclib.methods import AXES, PRESETS, SolverMethods
from ddgclib.operators.multiphase_stress import (
    multiphase_stress_force, pressure_force_energy_gradient,
)

R0 = 0.01
GAMMA = 0.05
EPS = 0.05

# connectivity kept and the projection at the first call only (the call
# that takes the setup state to uniform phase pressures): afterwards the
# masses are Lagrangian and the stored energy is a smooth function of
# the vertex positions
_STATIC = dict(connectivity='dual_only', remap=None, redistribute_mass=True,
               projection_every=1000000, force_balance=None)
CASES = [(2, 'oscillating_droplet_2D', 2), (3, 'oscillating_droplet_3D', 1)]


def _tait_energy(eos, rho: float) -> float:
    """e(rho) - e(rho0) of the Tait-Murnaghan law per unit mass,
    de / drho = p / rho^2."""
    n, K, P0, r0 = eos.n, eos.K, eos.P0, eos.rho0
    a = P0 - K / n

    def e(r):
        return -a / r + K * r ** (n - 1) / (n * (n - 1) * r0 ** n)
    return e(rho) - e(r0)


class _State:
    """The perturbed droplet after the run's own retopology, with the
    cell masses scattered by 1e-4 so that the pressures are not uniform
    (+-0.1 Pa at a bulk modulus of 1000 Pa, against a jump of 5 Pa)."""

    def __init__(self, dim, preset, refinement, **replace):
        from cases_dynamic.oscillating_droplet.src._setup import (
            setup_oscillating_droplet,
        )
        self.dim = dim
        self.methods = PRESETS[preset].replace(
            **dict(_STATIC, pressure_force='energy_gradient', **replace))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            (self.HC, self.bV, self.mps, bc_set, _d, _r,
             _p) = setup_oscillating_droplet(
                dim=dim, R0=R0, epsilon=EPS, gamma=GAMMA, L_domain=5 * R0,
                refinement_outer=refinement, refinement_droplet=refinement,
                methods=self.methods)
            self.methods.integrate(
                self.HC, self.bV, lambda v: np.zeros(dim), dt=0.0, n_steps=1,
                bc_set=bc_set, mps=self.mps)
        self.retopo = self.methods.retopologize_fn(mps=self.mps)
        self.verts = list(self.HC.V)
        rng = np.random.default_rng(7)
        for v in self.verts:
            v.m_phase = v.m_phase * (1.0 + 1e-4 * rng.uniform(-1, 1, 2))
            v.m = float(v.m_phase.sum())
        self.refresh()
        self.h = min(float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]))
                     for v in self.verts for nb in v.nn)

    def refresh(self):
        # the integrator forwards the 3D face source by name
        self.retopo(self.HC, self.bV, self.dim,
                    edge_area_source=self.methods.edge_area_source)

    def cell_energies(self) -> np.ndarray:
        out = np.zeros((len(self.verts), self.mps.n_phases))
        for i, v in enumerate(self.verts):
            for k, ph in enumerate(self.mps.phases):
                if v.dual_vol_phase[k] > 1e-30 and v.m_phase[k] > 1e-30:
                    rho = v.m_phase[k] / (self.mps.vol_corr[k]
                                          * v.dual_vol_phase[k])
                    out[i, k] = v.m_phase[k] * _tait_energy(ph.eos, rho)
        return out

    def sub_volumes(self) -> np.ndarray:
        return np.array([v.dual_vol_phase for v in self.verts], dtype=float)

    def pressures(self) -> np.ndarray:
        return np.array([v.p_phase for v in self.verts], dtype=float)

    def force(self, v) -> np.ndarray:
        return pressure_force_energy_gradient(v, self.dim, self.HC)

    def sample(self, n_each: int = 4) -> list:
        """Interface vertices, bulk vertices next to the interface and
        bulk vertices next to the wall, *n_each* of each (spread)."""
        def is_if(w):
            return bool(getattr(w, 'is_interface', False))
        free = [v for v in self.verts if v not in self.bV]
        free.sort(key=lambda v: tuple(v.x_a[:self.dim]))
        groups = (
            [v for v in free if is_if(v)],
            [v for v in free if not is_if(v) and any(is_if(w) for w in v.nn)],
            [v for v in free if not is_if(v)
             and any(w in self.bV for w in v.nn)],
        )
        out = []
        for g in groups:
            assert g
            out += g[::max(1, len(g) // n_each)][:n_each]
        return out

    def central(self, v, fn, rel_step) -> np.ndarray:
        """Central difference of the array *fn()* in the position of *v*:
        shape (dim, ...)."""
        from ddgclib.dynamic_integrators._integrators_dynamic import _move
        x0 = np.array(v.x_a[:self.dim], dtype=float)
        step = rel_step * self.h
        out = []
        for a in range(self.dim):
            e = np.zeros(self.dim)
            e[a] = step
            _move(v, x0 + e, self.HC, self.bV)
            self.refresh()
            plus = fn()
            _move(v, x0 - e, self.HC, self.bV)
            self.refresh()
            out.append((plus - fn()) / (2.0 * step))
        _move(v, x0, self.HC, self.bV)
        self.refresh()
        return np.array(out)


@pytest.fixture(scope='module', params=CASES, ids=['2D', '3D'])
def state(request):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _State(*request.param)


class TestGradientOfStoredEnergy:
    def test_pressures_are_not_uniform(self, state):
        p = state.pressures()
        vol = state.sub_volumes()
        for k in range(2):
            pk = p[vol[:, k] > 1e-30, k]
            assert pk.max() - pk.min() > 0.05

    def test_force_is_sum_p_dV(self, state):
        """F_i = sum_jk p_jk dV_jk / dx_i at fixed pressures.  The
        sub-volumes are polynomials of degree dim in the positions, so
        the central difference has no truncation error in 2D and a
        negligible one in 3D: round-off decides (measured 4e-13 of the
        largest force at this step, 3e-9 at a step of 1e-6)."""
        p = state.pressures()
        scale = max(float(np.linalg.norm(state.force(v)))
                    for v in state.verts if v not in state.bV)
        for v in state.sample():
            F = state.force(v)
            g = np.einsum('ajk,jk->a',
                          state.central(v, state.sub_volumes, 1e-2), p)
            np.testing.assert_allclose(F, g, rtol=0, atol=1e-10 * scale)

    def test_force_is_minus_gradient_of_energy(self, state):
        """F_i = -dE_c / dx_i with E_c = sum m e(rho) of the Tait law
        (the energy is not a polynomial: the central difference has a
        truncation error of K / p times the squared relative volume
        change, measured 4e-3, 4e-5, 4e-7 of the largest force at steps
        of 1e-2, 1e-3, 1e-4 of the shortest edge, and round-off takes
        over below)."""
        scale = max(float(np.linalg.norm(state.force(v)))
                    for v in state.verts if v not in state.bV)
        for v in state.sample():
            F = state.force(v)
            dE = state.central(v, state.cell_energies, 1e-4).sum(axis=(1, 2))
            np.testing.assert_allclose(F, -dE, rtol=0, atol=5e-6 * scale)

    def test_centred_flux_is_not_that_gradient(self, state):
        """The control: the shipped force fails the same test at the
        interface (laneP section 6: twice the gradient in 2D)."""
        p = state.pressures()
        worst = 0.0
        for v in state.sample()[:4]:           # the interface vertices
            assert v.is_interface
            total = multiphase_stress_force(
                v, dim=state.dim, mps=state.mps, HC=state.HC)
            eg = multiphase_stress_force(
                v, dim=state.dim, mps=state.mps, HC=state.HC,
                pressure_force='energy_gradient')
            F_centred = total - (eg - state.force(v))
            g = np.einsum('ajk,jk->a',
                          state.central(v, state.sub_volumes, 1e-3), p)
            worst = max(worst, float(np.linalg.norm(F_centred - g)
                                     / np.linalg.norm(g)))
        assert worst > 0.3


@pytest.mark.slow
def test_flat_simplices_are_kinks_of_the_stored_energy():
    """The 3D droplet at refinement 2/2 has coplanar tetrahedra with
    determinants of +-1e-15 at 72 of its 98 interface vertices.  The
    stored volume |T| has a kink there: the one-sided derivatives of sum
    p V differ, and the force takes the side the round-off determinant
    is on.  Without the terms of those simplices the force equals the
    central difference (step 1e-2 of the shortest edge: the kink sits
    1e-15 off the centre, so a smaller step loses the symmetry)."""
    from ddgclib.operators.multiphase_stress import _cell_pressure
    from ddgclib.operators.stress import _simplex_fan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        st = _State(3, 'oscillating_droplet_3D', 2)

    def flat_part(v):
        verts, idx, _, vol, b = _simplex_fan(v, st.HC, 3)
        flat = vol < 1e-6 * st.h ** 3
        p_sum = (np.array([_cell_pressure(w) for w in verts])[idx].sum(axis=1)
                 + _cell_pressure(v))
        return int(flat.sum()), -np.einsum(
            't,tc->c', p_sum * flat, b.sum(axis=1)) / 4

    kinked = [v for v in st.verts if v not in st.bV
              and getattr(v, 'is_interface', False) and flat_part(v)[0]]
    assert len(kinked) >= 4
    p = st.pressures()
    scale = max(float(np.linalg.norm(st.force(v)))
                for v in st.verts if v not in st.bV)
    jump = 0.0
    for v in kinked[::max(1, len(kinked) // 3)][:3]:
        _, F_flat = flat_part(v)
        g = np.einsum('ajk,jk->a', st.central(v, st.sub_volumes, 1e-2), p)
        np.testing.assert_allclose(st.force(v) - F_flat, g, rtol=0,
                                   atol=1e-4 * scale)
        jump = max(jump, float(np.linalg.norm(F_flat)) / scale)
    assert jump > 0.01


class TestMomentum:
    def test_forces_sum_to_zero(self, state):
        """Every simplex is translation invariant, so the forces of ALL
        vertices (the frozen wall with its reaction) cancel."""
        F = np.array([state.force(v) for v in state.verts])
        assert np.abs(F.sum(axis=0)).max() < 1e-12 * np.abs(F).sum()

    def test_interior_forces_sum_to_zero_inside_a_phase(self, state):
        """A set of cells closed under the simplices it touches: with
        the pressure cut off outside the droplet phase the forces of the
        droplet side (no wall near it) cancel among themselves."""
        saved = [(v, v.p_phase.copy()) for v in state.verts]
        try:
            for v in state.verts:
                v.p_phase[0] = 0.0
            F = np.array([state.force(v) for v in state.verts
                          if v not in state.bV])
            assert np.abs(F.sum(axis=0)).max() < 1e-12 * np.abs(F).sum()
            assert np.abs(F).sum() > 0.0
        finally:
            for v, p in saved:
                v.p_phase = p


@pytest.mark.parametrize('dim,preset,refinement', CASES, ids=['2D', '3D'])
def test_reduces_to_centred_flux_away_from_interface(dim, preset, refinement):
    """One pressure field for both phases, uniform and linear (the
    single-phase situation): at a bulk vertex with no wall neighbour
    both forms give -grad(p) V_i (3D: on the exact dual faces, the fan
    cache is not linearly precise, laneJ)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        st = _State(dim, preset, refinement,
                    **({'edge_area_source': 'p_ij_simplex'} if dim == 3
                       else {}))
    HC, mps, bV = st.HC, st.mps, st.bV
    grad = np.array([3.0, -2.0, 1.5])[:dim] / R0
    for v in st.verts:
        v.u = np.zeros_like(v.u)

    def clean(v):
        return not (getattr(v, 'is_interface', False) or v in bV)
    inner = [v for v in st.verts if clean(v)
             and not any(w in bV for w in v.nn)]
    assert len(inner) >= 3
    for g in (np.zeros(dim), grad):
        for v in st.verts:
            for k in range(2):
                if v.dual_vol_phase[k] > 1e-30:
                    v.p_phase[k] = 7.0 + float(g @ v.x_a[:dim])
        for v in inner:
            Fc = multiphase_stress_force(v, dim=dim, mps=mps, HC=HC)
            Fe = multiphase_stress_force(v, dim=dim, mps=mps, HC=HC,
                                         pressure_force='energy_gradient')
            ref = -g * float(v.dual_vol)
            tol = 1e-11 * 7.0 * float(v.dual_vol) / st.h
            np.testing.assert_allclose(Fe, ref, rtol=0, atol=tol)
            np.testing.assert_allclose(Fc, Fe, rtol=0, atol=tol)


class TestAxis:
    def test_registered(self):
        ax = AXES['pressure_force']
        assert ax.default == 'centred' and ax.applies_to == 'multi'
        assert ax.keys() == ['centred', 'energy_gradient']
        assert ax.option('energy_gradient').dims == (2, 3)
        assert SolverMethods(dim=2, phases='multi').pressure_force == 'centred'

    def test_default_binds_nothing(self):
        m = SolverMethods(dim=2, phases='multi')
        fn = m.dudt_fn(object(), mps=object())
        assert isinstance(fn, partial)
        assert 'pressure_force' not in fn.keywords

    def test_option_binds_the_keyword(self):
        m = SolverMethods(dim=2, phases='multi',
                          pressure_force='energy_gradient')
        fn = m.dudt_fn(object(), mps=object())
        assert fn.keywords['pressure_force'] == 'energy_gradient'

    @pytest.mark.parametrize('kw', [
        dict(phases='single'),
        dict(phases='multi', split_method='simplex'),
        dict(phases='multi', split_method='exact'),
        dict(phases='multi', connectivity='periodic', periodic_axes=(0,)),
        dict(phases='multi', dim=1),
    ])
    def test_refused_where_it_is_not_the_gradient(self, kw):
        kw = dict(dict(dim=2), **kw)
        with pytest.raises(ValueError):
            SolverMethods(pressure_force='energy_gradient', **kw)

    def test_operator_rejects_unknown_form(self):
        with pytest.raises(ValueError, match='pressure_force'):
            multiphase_stress_force(None, dim=2, mps=object(),
                                    pressure_force='nope')
