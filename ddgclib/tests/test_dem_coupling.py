"""Tests for DEM fluid-particle coupling and I/O."""

import json
import numpy as np
import numpy.testing as npt
import pytest
from pathlib import Path

from ddgclib.dem._particle import Particle, ParticleSystem
from ddgclib.dem._coupling import (
    interpolate_fluid_at_particle,
    apply_particle_feedback,
    _stokes_drag,
    _schiller_naumann_drag,
    FluidParticleCoupler,
)
from ddgclib.dem._io import (
    save_particles,
    load_particles,
    import_particle_cloud,
)


# ---------------------------------------------------------------------------
# Mock vertex for fluid coupling tests (no hyperct dependency needed)
# ---------------------------------------------------------------------------

class MockVertex:
    """Minimal vertex stand-in with x_a, u, p attributes."""

    def __init__(self, x, u=None, p=0.0, m=1.0):
        self.x_a = np.asarray(x, dtype=float)
        self.u = np.asarray(u, dtype=float) if u is not None else np.zeros_like(self.x_a)
        self.p = np.array([p])
        self.m = m


class MockComplex:
    """Minimal Complex stand-in with iterable V."""

    def __init__(self, vertices):
        self.V = vertices


# ---------------------------------------------------------------------------
# Interpolation tests
# ---------------------------------------------------------------------------

class TestInterpolation:
    """Tests for IDW fluid velocity interpolation."""

    def _make_uniform_field(self, dim=3, n=10, u_val=None):
        """Create mock vertices with a uniform velocity field."""
        if u_val is None:
            u_val = np.ones(dim)
        rng = np.random.default_rng(42)
        verts = []
        for _ in range(n):
            x = rng.uniform(-1, 1, dim)
            verts.append(MockVertex(x=x, u=u_val, p=5.0))
        positions = np.array([v.x_a[:dim] for v in verts])
        return verts, positions

    def test_uniform_field_exact(self):
        """IDW interpolation recovers a uniform field exactly."""
        dim = 3
        u_val = np.array([2.0, -1.0, 0.5])
        verts, positions = self._make_uniform_field(dim=dim, u_val=u_val)
        p = Particle.sphere(x=[0, 0, 0], radius=0.1, dim=dim)

        u_interp, p_interp = interpolate_fluid_at_particle(
            p, verts, positions, dim, n_nearest=6,
        )
        npt.assert_allclose(u_interp, u_val, atol=1e-12)
        npt.assert_allclose(p_interp, 5.0, atol=1e-12)

    def test_uniform_field_exact_with_kdtree(self):
        """IDW interpolation with KDTree also recovers uniform field."""
        pytest.importorskip("scipy")
        from scipy.spatial import KDTree

        dim = 3
        u_val = np.array([2.0, -1.0, 0.5])
        verts, positions = self._make_uniform_field(dim=dim, u_val=u_val)
        kdtree = KDTree(positions)
        p = Particle.sphere(x=[0, 0, 0], radius=0.1, dim=dim)

        u_interp, p_interp = interpolate_fluid_at_particle(
            p, verts, positions, dim, n_nearest=6, kdtree=kdtree,
        )
        npt.assert_allclose(u_interp, u_val, atol=1e-12)

    def test_nearest_dominates(self):
        """Vertex at particle position dominates interpolation."""
        dim = 3
        verts = [
            MockVertex(x=[0, 0, 0], u=[10, 0, 0]),
            MockVertex(x=[1, 0, 0], u=[0, 0, 0]),
            MockVertex(x=[0, 1, 0], u=[0, 0, 0]),
            MockVertex(x=[0, 0, 1], u=[0, 0, 0]),
        ]
        positions = np.array([v.x_a[:dim] for v in verts])
        # Particle very close to first vertex
        p = Particle.sphere(x=[1e-10, 0, 0], radius=0.1, dim=dim)

        u_interp, _ = interpolate_fluid_at_particle(
            p, verts, positions, dim, n_nearest=4,
        )
        # Should be dominated by the [10,0,0] vertex
        assert u_interp[0] > 5.0

    def test_2d_interpolation(self):
        """IDW works in 2D."""
        dim = 2
        u_val = np.array([3.0, -2.0])
        verts, positions = self._make_uniform_field(dim=dim, n=8, u_val=u_val)
        p = Particle.sphere(x=[0, 0], radius=0.1, dim=dim)

        u_interp, _ = interpolate_fluid_at_particle(
            p, verts, positions, dim, n_nearest=4,
        )
        npt.assert_allclose(u_interp, u_val, atol=1e-12)


# ---------------------------------------------------------------------------
# Drag model tests
# ---------------------------------------------------------------------------

class TestDragModels:
    """Tests for Stokes and Schiller-Naumann drag."""

    def test_stokes_direction(self):
        """Stokes drag opposes relative velocity."""
        u_rel = np.array([1.0, 0, 0])
        F = _stokes_drag(u_rel, R=1e-3, mu=1e-3)
        # Drag should be in the same direction as u_rel (fluid pushing particle)
        assert F[0] > 0

    def test_stokes_magnitude(self):
        """Stokes drag magnitude: 6*pi*mu*R*|u_rel|."""
        u_rel = np.array([1.0, 0, 0])
        R, mu = 1e-3, 1e-3
        F = _stokes_drag(u_rel, R=R, mu=mu)
        expected = 6.0 * np.pi * mu * R * 1.0
        npt.assert_allclose(np.linalg.norm(F), expected, rtol=1e-12)

    def test_stokes_zero_for_zero_urel(self):
        """Zero relative velocity gives zero drag."""
        F = _stokes_drag(np.zeros(3), R=1e-3, mu=1e-3)
        npt.assert_array_equal(F, np.zeros(3))

    def test_schiller_naumann_greater_than_stokes(self):
        """Schiller-Naumann drag >= Stokes for Re > 0."""
        u_rel = np.array([0.1, 0, 0])
        R, mu, rho_f = 1e-3, 1e-3, 1000.0
        F_stokes = _stokes_drag(u_rel, R, mu)
        F_sn = _schiller_naumann_drag(u_rel, R, mu, rho_f)
        assert np.linalg.norm(F_sn) >= np.linalg.norm(F_stokes)

    def test_schiller_naumann_reduces_to_stokes_at_low_re(self):
        """At very low Re, S-N correction ≈ 1."""
        u_rel = np.array([1e-10, 0, 0])
        R, mu, rho_f = 1e-3, 1e-3, 1000.0
        F_stokes = _stokes_drag(u_rel, R, mu)
        F_sn = _schiller_naumann_drag(u_rel, R, mu, rho_f)
        npt.assert_allclose(F_sn, F_stokes, rtol=1e-3)


# ---------------------------------------------------------------------------
# Feedback momentum conservation tests
# ---------------------------------------------------------------------------

class TestFeedback:
    """Tests for particle-to-fluid reaction force distribution."""

    def test_total_reaction_conserved(self):
        """Total feedback force sums to the input reaction."""
        dim = 3
        verts = [
            MockVertex(x=[0, 0, 0]),
            MockVertex(x=[1, 0, 0]),
            MockVertex(x=[0, 1, 0]),
            MockVertex(x=[0, 0, 1]),
        ]
        positions = np.array([v.x_a[:dim] for v in verts])
        p = Particle.sphere(x=[0.3, 0.3, 0.3], radius=0.1, dim=dim)
        reaction = np.array([1.0, -2.0, 0.5])

        apply_particle_feedback(
            reaction, p, verts, positions, dim, n_nearest=4,
        )

        total = np.zeros(dim)
        for v in verts:
            if hasattr(v, "dem_feedback_force"):
                total += v.dem_feedback_force[:dim]
        npt.assert_allclose(total, reaction, atol=1e-12)


# ---------------------------------------------------------------------------
# FluidParticleCoupler tests
# ---------------------------------------------------------------------------

class TestFluidParticleCoupler:
    """Tests for the FluidParticleCoupler class."""

    def test_unknown_drag_model_raises(self):
        """Unknown drag model name raises ValueError."""
        ps = ParticleSystem(dim=3)
        HC = MockComplex([])
        with pytest.raises(ValueError, match="Unknown drag model"):
            FluidParticleCoupler(HC, ps, drag_model="invalid")

    def test_get_external_forces_fn(self):
        """External forces function applies stored drag."""
        dim = 3
        verts = [MockVertex(x=[0, 0, 0], u=[1, 0, 0], p=0)]
        HC = MockComplex(verts)
        ps = ParticleSystem(dim=dim, gravity=np.zeros(dim))
        ps.add(Particle.sphere(x=[0, 0, 0], radius=1e-3, dim=dim))

        coupler = FluidParticleCoupler(HC, ps, dim=dim, mu=1e-3)
        coupler.fluid_to_particle(dt=1e-4)

        # External forces fn should add drag to particle
        fn = coupler.get_external_forces_fn()
        ps.reset_all_forces()
        fn(ps)
        p = ps.particles[0]
        # Should have nonzero force from drag
        assert np.linalg.norm(p.force[:dim]) > 0


# ---------------------------------------------------------------------------
# Coupler defects 2 to 4 of manuscripts/single_phase/06_gaps_and_plan/PLAN.md
# (two-way momentum exchange, pressure force, closed-form drag update)
# ---------------------------------------------------------------------------

def _joint_step(methods, HC, bV, dudt_fn, ps, coupler, dt, eos=None):
    """One explicit step of fluid parcels and particles from the state at
    time n (the order of the ddgclib.dem._coupling module docstring)."""
    from ddgclib.dem import ContactDetector, LinearSpringDashpot, dem_step
    coupler.fluid_to_particle(dt)
    coupler.particle_to_fluid(dt)
    methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=1, pressure_model=eos,
                      boundary_filter=lambda v: False)
    dem_step(ps, ContactDetector(ps), LinearSpringDashpot(), dt=dt,
             dim=ps.dim, method='symplectic_euler',
             external_forces_fn=coupler.get_external_forces_fn())


def _box_2d(rho: float = 1.0):
    from hyperct.ddg import compute_vd
    from ddgclib.geometry.domains import rectangle
    from ddgclib.operators.stress import cache_dual_volumes
    res = rectangle(L=1.0, h=1.0, refinement=2, flow_axis=0)
    HC = res.HC
    for v in HC.V:
        v.boundary = v in res.bV
    compute_vd(HC, method='barycentric')
    cache_dual_volumes(HC, 2)
    for v in HC.V:
        v.u = np.zeros(2)
        v.m = rho * v.dual_vol
        v.p = 0.0
    return HC


class TestTwoWayMomentum:
    """Defect 2: the drag reaction acts on the fluid parcels and the
    exchange conserves fluid + particle momentum to round-off."""

    def _run(self, coupling: str, drag_update: str, n_steps: int = 20,
             transfer: str = 'idw'):
        from ddgclib.eos import TaitMurnaghan
        from ddgclib.methods import SolverMethods
        rho, mu = 1.0, 0.1
        HC = _box_2d(rho)
        eos = TaitMurnaghan(rho0=rho, P0=0.0, K=rho * 1.0**2, n=1.0)
        ps = ParticleSystem(dim=2, gravity=np.zeros(2))
        ps.add(Particle.sphere(x=[0.43, 0.57], radius=0.02, rho_s=3.0, dim=2,
                               u=np.array([0.3, -0.2])))
        ps.add(Particle.sphere(x=[0.61, 0.38], radius=0.03, rho_s=2.0, dim=2,
                               u=np.array([-0.1, 0.25])))
        methods = SolverMethods(dim=2, connectivity='dual_only',
                                particle_coupling=coupling,
                                particle_drag_update=drag_update,
                                particle_transfer=transfer)
        coupler = methods.particle_coupler(
            HC, ps, mu=mu, rho_f=rho,
            kernel_radius=0.4 if transfer == 'kernel' else None)
        dudt_fn = methods.dudt_fn(HC, mu=mu, pressure_model=eos,
                                  coupler=coupler)
        bV: set = set()                 # nothing frozen: no wall impulse

        def momentum():
            P = sum(v.m * v.u[:2] for v in HC.V)
            return P + ps.total_momentum()

        P0 = momentum()
        residual = 0.0
        for _ in range(n_steps):
            _joint_step(methods, HC, bV, dudt_fn, ps, coupler, 0.01, eos)
            fb = sum(v.dem_feedback_force for v in HC.V)
            D = sum(coupler.drag_forces.values())
            residual = max(residual, float(np.abs(fb + D).max()))
        return P0, momentum(), residual, HC

    @pytest.mark.parametrize('transfer', ['idw', 'kernel'])
    @pytest.mark.parametrize('drag_update', ['explicit', 'exponential'])
    def test_two_way_conserves_momentum(self, drag_update, transfer):
        P0, P, residual, HC = self._run('two_way', drag_update,
                                        transfer=transfer)
        scale = float(np.abs(P0).max())
        assert residual <= 1e-15 * scale / 0.01
        npt.assert_allclose(P, P0, rtol=0, atol=1e-14 * scale)
        # the fluid really moved: the particles gave it momentum
        P_f = sum(v.m * v.u[:2] for v in HC.V)
        assert float(np.abs(P_f).max()) > 1e-2 * scale

    def test_one_way_loses_the_drag_impulse(self):
        P0, P, _, _ = self._run('one_way', 'explicit')
        assert float(np.abs(P - P0).max()) > 1e-2 * float(np.abs(P0).max())

    def test_feedback_is_reset_every_step(self):
        """The accumulator holds the reaction of the last step only."""
        verts = [MockVertex(x=x) for x in
                 ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1])]
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        ps.add(Particle.sphere(x=[0.2, 0.2, 0.2], radius=1e-3, dim=3,
                               u=np.array([1.0, 0, 0])))
        coupler = FluidParticleCoupler(MockComplex(verts), ps, dim=3, mu=1e-3)
        for _ in range(3):
            coupler.fluid_to_particle(1e-4)
            coupler.particle_to_fluid(1e-4)
        total = sum(v.dem_feedback_force for v in verts)
        npt.assert_allclose(total, -coupler.drag_forces[0], rtol=1e-14)


class TestExponentialDrag:
    """Defect 4: single particle in a uniform stream,
    v(t) = u + (v0 - u) exp(-t / tau_p), tau_p = m_p / (3 pi mu d)."""

    u = np.array([1.0, -0.5, 0.25])
    v0 = np.array([-0.2, 0.4, 0.0])

    def _run(self, drag_update: str, ratio: float, n_steps: int):
        from ddgclib.dem import ContactDetector, HertzContact, dem_step
        rng = np.random.default_rng(0)
        verts = [MockVertex(x=rng.uniform(-1, 1, 3), u=self.u)
                 for _ in range(10)]
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        p = ps.add(Particle.sphere(x=[0, 0, 0], radius=1e-3, rho_s=2500.0,
                                   dim=3, u=self.v0.copy()))
        mu = 1e-3
        coupler = FluidParticleCoupler(MockComplex(verts), ps, dim=3, mu=mu,
                                       drag_update=drag_update)
        tau = p.m / (6 * np.pi * mu * p.radius)
        dt = ratio * tau
        errs = []
        for n in range(1, n_steps + 1):
            coupler.fluid_to_particle(dt)
            dem_step(ps, ContactDetector(ps), HertzContact(), dt=dt, dim=3,
                     method='symplectic_euler',
                     external_forces_fn=coupler.get_external_forces_fn())
            exact = self.u + (self.v0 - self.u) * np.exp(-n * dt / tau)
            errs.append(float(np.abs(p.u - exact).max()))
        return np.array(errs) / float(np.abs(self.v0 - self.u).max())

    @pytest.mark.parametrize('ratio', [0.1, 1.0, 10.0])
    def test_exponential_is_exact_for_any_step(self, ratio):
        errs = self._run('exponential', ratio, 30)
        assert errs.max() < 1e-14

    def test_explicit_diverges_beyond_two_tau(self):
        """The defect the exponential update removes: |1 - dt/tau|^n."""
        errs = self._run('explicit', 10.0, 5)
        assert errs[-1] > 1e4
        assert self._run('explicit', 0.1, 30).max() < 0.1


class TestPressureForce:
    """Defect 3: buoyancy / undisturbed pressure-gradient force."""

    @pytest.mark.parametrize('dim', [2, 3])
    def test_force_is_the_surface_integral_of_a_linear_pressure(self, dim):
        """F_p = -oint_S p n dS = -V_p G exactly for p = p0 + G . x."""
        rng = np.random.default_rng(1)
        G = rng.normal(size=dim)
        verts = []
        for _ in range(12):
            x = rng.uniform(-1, 1, dim)
            verts.append(MockVertex(x=x, p=3.0 + float(G @ x)))
        ps = ParticleSystem(dim=dim, gravity=np.zeros(dim))
        p = ps.add(Particle.sphere(x=0.1 * np.ones(dim), radius=0.05,
                                   dim=dim))
        coupler = FluidParticleCoupler(MockComplex(verts), ps, dim=dim,
                                       pressure_force='pressure_gradient')
        coupler.fluid_to_particle(1e-3)
        V_p = (4 / 3 * np.pi * p.radius**3 if dim == 3
               else np.pi * p.radius**2)
        npt.assert_allclose(coupler.pressure_forces[p.id], -V_p * G,
                            rtol=1e-12)

    def _neutral(self, dim: int, drag_update: str, hydrostatic: bool,
                 pressure_force='pressure_gradient'):
        from ddgclib.dem import ContactDetector, HertzContact, dem_step
        rng = np.random.default_rng(2)
        rho, g = 1000.0, 9.81
        g_vec = np.zeros(dim)
        g_vec[-1] = -g
        verts = []
        for _ in range(16):
            x = rng.uniform(0, 1, dim)
            # nodal pressure of the fluid at rest: hydrostatic when the
            # fluid carries gravity, the reduced pressure 0 otherwise
            p = rho * g * (1.0 - x[-1]) if hydrostatic else 0.0
            verts.append(MockVertex(x=x, p=p))
        ps = ParticleSystem(dim=dim, gravity=g_vec)
        part = ps.add(Particle.sphere(x=0.5 * np.ones(dim), radius=1e-3,
                                      rho_s=rho, dim=dim))
        coupler = FluidParticleCoupler(
            MockComplex(verts), ps, dim=dim, mu=1e-3, rho_f=rho,
            drag_update=drag_update, pressure_force=pressure_force,
            body_force=g_vec if hydrostatic else None)
        dt, n = 1e-3, 50
        x0 = part.x_a.copy()
        for _ in range(n):
            coupler.fluid_to_particle(dt)
            dem_step(ps, ContactDetector(ps), HertzContact(), dt=dt, dim=dim,
                     method='symplectic_euler',
                     external_forces_fn=coupler.get_external_forces_fn())
        return float(np.abs(part.u).max()) / (g * n * dt), part.x_a - x0

    @pytest.mark.parametrize('dim', [2, 3])
    @pytest.mark.parametrize('drag_update', ['explicit', 'exponential'])
    @pytest.mark.parametrize('hydrostatic', [True, False])
    def test_particle_of_fluid_density_stays_at_rest(self, dim, drag_update,
                                                     hydrostatic):
        rel, dx = self._neutral(dim, drag_update, hydrostatic)
        assert rel < 1e-12
        assert float(np.abs(dx).max()) < 1e-12

    def test_without_pressure_force_it_sinks(self):
        """The default (None) is the old coupler: no buoyancy."""
        rel, _ = self._neutral(3, 'exponential', False, pressure_force=None)
        assert rel > 1e-3

    def test_degenerate_stencil_raises(self):
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        with pytest.raises(ValueError, match='n_nearest'):
            FluidParticleCoupler(MockComplex([]), ps, dim=3, n_nearest=3,
                                 pressure_force='pressure_gradient')


def _mesh_points(dim: int, refinement: int):
    """Positions and dual volumes of the unit box / square builder mesh."""
    from hyperct.ddg import compute_vd
    from ddgclib.geometry.domains import box, rectangle
    from ddgclib.operators.stress import cache_dual_volumes
    res = (box(Lx=1.0, Ly=1.0, Lz=1.0, refinement=refinement) if dim == 3
           else rectangle(L=1.0, h=1.0, refinement=refinement, flow_axis=0))
    for v in res.HC.V:
        v.boundary = v in res.bV
    compute_vd(res.HC, method='barycentric')
    cache_dual_volumes(res.HC, dim)
    verts = list(res.HC.V)
    return (np.array([v.x_a[:dim] for v in verts]),
            np.array([v.dual_vol for v in verts]))


class TestKernelTransfer:
    """particle_transfer='kernel' and particle_self_correction (2026-12-07)."""

    def test_self_mobility_constant(self):
        """<1/r> of the normalized Wendland C2 kernel by Newton's shell
        theorem and adaptive quadrature equals 1536 / 715 (support 1)."""
        from scipy.integrate import quad
        from ddgclib.dem._coupling import kernel_self_mobility, wendland_c2
        W = lambda s: float(wendland_c2(s))  # noqa: E731
        z = 4 * np.pi * quad(lambda s: W(s) * s * s, 0, 1)[0]

        def phi(r):          # potential int W^(y) / |x - y| dy at |x| = r
            inner = quad(lambda s: W(s) * s * s, 0, r)[0] / r
            outer = quad(lambda s: W(s) * s, r, 1)[0]
            return 4 * np.pi * (inner + outer) / z

        inv_r = 4 * np.pi * quad(lambda r: W(r) * phi(r) * r * r / z,
                                 1e-12, 1, epsabs=1e-13)[0]
        npt.assert_allclose(inv_r, 1536 / 715, rtol=1e-9)
        npt.assert_allclose(kernel_self_mobility(2.0),
                            inv_r / (6 * np.pi * 2.0), rtol=1e-9)

    @pytest.mark.parametrize('dim', [2, 3])
    def test_partition_of_unity(self, dim):
        """sum w = 1 and a constant field is interpolated exactly, also
        where the support is cut by the boundary."""
        from ddgclib.dem._coupling import kernel_stencil
        X, vol = _mesh_points(dim, 2)
        for xp in (np.full(dim, 0.47), np.full(dim, 0.08)):
            idx, w = kernel_stencil(xp, X, vol, 0.35)
            npt.assert_allclose(w.sum(), 1.0, rtol=0, atol=1e-15)
            assert (w > 0).all()
            u0 = np.array([2.0, -1.0, 0.5])[:dim]
            npt.assert_allclose(w @ np.tile(u0, (len(idx), 1)), u0,
                                rtol=1e-15)

    def test_linear_field_exact_on_symmetric_stencil(self):
        """At the box center the stencil is symmetric: a linear field is
        interpolated to round-off (3D, refinement 2)."""
        from ddgclib.dem._coupling import kernel_stencil
        X, vol = _mesh_points(3, 2)
        G = np.array([[1.0, -2.0, 0.5], [0.3, 0.7, -1.1], [2.0, 0.0, 1.0]])
        xp = np.full(3, 0.5)
        idx, w = kernel_stencil(xp, X, vol, 0.35)
        npt.assert_allclose(w @ ((X[idx] - xp) @ G.T), 0.0, atol=1e-15)

    def test_linear_field_error_order(self):
        """At a generic point the linear-field error is the first moment
        sum w_i (x_i - x_p) of the weights. Measured (2D, radius 0.35):
        2.6e-2 R (R / h = 1.4), 3.6e-4 R (2.8), 1.0e-6 R (5.6); 3D:
        8.3e-2, 8.4e-4, 3.5e-6 R at the same R / h. It falls by about two
        orders per halving of h at fixed R."""
        from ddgclib.dem._coupling import kernel_stencil
        xp, R = np.array([0.53, 0.47]), 0.35
        err = []
        for refinement in (3, 4):
            X, vol = _mesh_points(2, refinement)
            idx, w = kernel_stencil(xp, X, vol, R)
            err.append(float(np.linalg.norm(w @ (X[idx] - xp))) / R)
        assert err[0] < 1e-3
        assert err[1] < err[0] / 50

    def test_kernel_raises_without_vertices(self):
        from ddgclib.dem._coupling import kernel_stencil
        X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match='kernel_radius'):
            kernel_stencil(np.array([0.5, 0.5, 0.5]), X, np.ones(2), 0.1)

    def _settle(self, self_correction, drag_update='exponential'):
        """One particle in a quiescent mock fluid (u_f = 0): the
        terminal velocity is W / c without and W (1 - c M) / c with the
        self correction."""
        from ddgclib.dem import ContactDetector, HertzContact, dem_step
        rng = np.random.default_rng(3)
        verts = []
        for _ in range(60):
            v = MockVertex(x=rng.uniform(-1, 1, 3))
            v.dual_vol = rng.uniform(0.5, 1.5)
            verts.append(v)
        g = np.array([0.0, 0.0, -9.81])
        ps = ParticleSystem(dim=3, gravity=g)
        p = ps.add(Particle.sphere(x=[0.05, -0.02, 0.1], radius=0.01,
                                   rho_s=2500.0, dim=3))
        mu, R = 1.0, 0.8
        coupler = FluidParticleCoupler(
            MockComplex(verts), ps, dim=3, mu=mu, drag_update=drag_update,
            transfer='kernel', kernel_radius=R,
            self_correction=self_correction)
        c = 6 * np.pi * mu * p.radius
        dt = 0.1 * p.m / c
        for _ in range(400):
            coupler.fluid_to_particle(dt)
            coupler.particle_to_fluid(dt)
            dem_step(ps, ContactDetector(ps), HertzContact(), dt=dt, dim=3,
                     method='symplectic_euler',
                     external_forces_fn=coupler.get_external_forces_fn())
        exchange = (sum(v.dem_feedback_force for v in verts)
                    + coupler.drag_forces[p.id])
        return p.u[2] / (p.m * g[2] / c), c * 1536 / 715 / (6 * np.pi * mu
                                                            * R), exchange

    @pytest.mark.parametrize('drag_update', ['explicit', 'exponential'])
    def test_self_correction_is_the_drag_coefficient_c_over_1_minus_cM(
            self, drag_update):
        ratio, cM, exchange = self._settle(None, drag_update)
        npt.assert_allclose(ratio, 1.0, rtol=1e-12)
        ratio, cM, exchange = self._settle('regularized_stokeslet',
                                           drag_update)
        npt.assert_allclose(ratio, 1.0 - cM, rtol=1e-12)
        assert 0.0 < cM < 0.1
        # the same weights carry the reaction: momentum exact to round-off
        npt.assert_allclose(exchange, 0.0, atol=1e-15)

    def test_oseen_factor(self):
        """Steady Oseen self-mobility of the kernel over the Stokes one:
        1 at Re -> 0, falling monotonically, and at Re_R = 12.4 equal to an
        independent adaptive quadrature of the same Fourier integral."""
        from scipy.integrate import quad
        from ddgclib.dem._coupling import kernel_oseen_factor, wendland_c2
        re = np.logspace(-4, 2.5, 30)
        phi = np.array([kernel_oseen_factor(r) for r in re])
        assert phi[0] > 0.9999 and (np.diff(phi) < 0).all()
        z = quad(lambda r: float(wendland_c2(r)) * r * r, 0, 1)[0]

        def Wk2(k):
            return (quad(lambda r: float(wendland_c2(r)) * np.sinc(k * r / np.pi)
                         * r * r, 0, 1, limit=200)[0] / z)**2

        def g(s):
            return 2 * ((1 + s * s) * np.arctan(s) / s**3 - 1 / s**2)

        Re = 12.4
        num = quad(lambda k: Wk2(k) * g(Re / k), 1e-9, 60, limit=400)[0]
        den = 4 / 3 * quad(Wk2, 0, 60, limit=400)[0]
        npt.assert_allclose(kernel_oseen_factor(Re), num / den, rtol=2e-3)

    def test_oseen_correction_scales_the_self_mobility(self):
        from ddgclib.dem._coupling import kernel_oseen_factor
        ratio, cM, exchange = self._settle('regularized_oseenlet')
        # slip |F_o| / c of the mock particle, kernel Reynolds number
        a, mu, R, rho_f = 0.01, 1.0, 0.8, 1000.0
        F = 2500.0 * 4 / 3 * np.pi * a**3 * 9.81
        re = rho_f * F / (6 * np.pi * mu * a) * R / mu
        phi = kernel_oseen_factor(re)
        assert phi < 0.1
        npt.assert_allclose(ratio, 1.0 - cM * phi, rtol=1e-12)
        npt.assert_allclose(exchange, 0.0, atol=1e-15)

    def test_self_correction_needs_a_wide_kernel(self):
        ps = ParticleSystem(dim=3, gravity=np.array([0.0, 0.0, -9.81]))
        ps.add(Particle.sphere(x=[0.0, 0.0, 0.0], radius=0.1, dim=3))
        v = MockVertex(x=[0.01, 0.0, 0.0])
        v.dual_vol = 1.0
        coupler = FluidParticleCoupler(
            MockComplex([v]), ps, dim=3, mu=1.0, transfer='kernel',
            kernel_radius=0.2, self_correction='regularized_stokeslet')
        with pytest.raises(ValueError, match='too small'):
            coupler.fluid_to_particle(1e-3)

    @pytest.mark.parametrize('kw', [
        dict(transfer='spline'),
        dict(transfer='kernel'),
        dict(kernel_radius=0.5),
        dict(transfer='kernel', kernel_radius=-1.0),
        dict(self_correction='regularized_stokeslet'),
        dict(transfer='kernel', kernel_radius=0.5, self_correction='point'),
    ])
    def test_invalid_coupler_options_raise(self, kw):
        with pytest.raises(ValueError):
            FluidParticleCoupler(MockComplex([]), ParticleSystem(dim=3),
                                 dim=3, **kw)


class TestCouplerRegistry:
    """The coupler options are axes of the solver method registry."""

    def test_defaults_keep_the_old_coupler(self):
        from ddgclib.methods import SolverMethods
        m = SolverMethods(dim=3)
        assert (m.particle_coupling, m.particle_drag_update,
                m.particle_pressure_force) == ('one_way', 'explicit', None)
        c = m.particle_coupler(MockComplex([]), ParticleSystem(dim=3),
                               mu=1e-3, rho_f=1000.0)
        assert (c.drag_update, c.pressure_force) == ('explicit', None)
        assert (m.particle_transfer, m.particle_self_correction) == (
            'idw', None)
        assert (c.transfer, c.kernel_radius, c.self_correction) == (
            'idw', None, None)

    def test_kernel_coupler_from_config(self):
        from ddgclib.methods import SolverMethods
        m = SolverMethods(dim=3, particle_transfer='kernel',
                          particle_self_correction='regularized_stokeslet')
        c = m.particle_coupler(MockComplex([]), ParticleSystem(dim=3),
                               mu=1e-3, rho_f=1000.0, kernel_radius=0.2)
        assert (c.transfer, c.kernel_radius, c.self_correction) == (
            'kernel', 0.2, 'regularized_stokeslet')
        with pytest.raises(ValueError, match='kernel_radius'):
            m.particle_coupler(MockComplex([]), ParticleSystem(dim=3),
                               mu=1e-3, rho_f=1000.0)

    def test_one_way_dudt_is_unchanged(self):
        from ddgclib.methods import SolverMethods
        HC = _box_2d()
        m = SolverMethods(dim=2, connectivity='dual_only')
        c = m.particle_coupler(HC, ParticleSystem(dim=2), mu=0.1, rho_f=1.0)
        a = m.dudt_fn(HC, mu=0.1)
        b = m.dudt_fn(HC, mu=0.1, coupler=c)
        assert type(a) is type(b) and a.keywords == b.keywords

    @pytest.mark.parametrize('kw', [
        dict(dim=2, phases='multi', particle_coupling='two_way'),
        dict(dim=2, particle_drag_update='implicit'),
        dict(dim=1, particle_coupling='two_way'),
        dict(dim=3, particle_transfer='spline'),
        dict(dim=3, particle_self_correction='regularized_stokeslet'),
        dict(dim=2, particle_transfer='kernel',
             particle_self_correction='regularized_stokeslet'),
        dict(dim=2, phases='multi', particle_transfer='kernel'),
    ])
    def test_invalid_configs_raise(self, kw):
        from ddgclib.methods import SolverMethods
        with pytest.raises(ValueError):
            SolverMethods(**kw)

    def test_dudt_fn_refuses_inconsistent_couplers(self):
        from ddgclib.methods import SolverMethods
        HC = _box_2d()
        ps = ParticleSystem(dim=2)
        m = SolverMethods(dim=2, connectivity='dual_only',
                          particle_coupling='two_way',
                          particle_pressure_force='pressure_gradient')
        with pytest.raises(ValueError, match='needs coupler'):
            m.dudt_fn(HC, mu=0.1)
        other = SolverMethods(dim=2).particle_coupler(HC, ps, mu=0.1,
                                                      rho_f=1.0)
        with pytest.raises(ValueError, match='not built by this config'):
            m.dudt_fn(HC, mu=0.1, coupler=other)
        kernel = m.replace(particle_transfer='kernel').particle_coupler(
            HC, ps, mu=0.1, rho_f=1.0, kernel_radius=0.4)
        with pytest.raises(ValueError, match='not built by this config'):
            m.dudt_fn(HC, mu=0.1, coupler=kernel)
        c = m.particle_coupler(HC, ps, mu=0.1, rho_f=1.0)
        with pytest.raises(ValueError, match='body_force'):
            m.dudt_fn(HC, mu=0.1, coupler=c, body_force=[0.0, -9.81])
        fn = m.dudt_fn(HC, mu=0.1, coupler=c)
        assert fn.coupler is c


# ---------------------------------------------------------------------------
# I/O tests
# ---------------------------------------------------------------------------

class TestIO:
    """Tests for save/load/import of particle data."""

    def test_save_load_round_trip(self, tmp_path):
        """Save then load recovers identical particle data."""
        ps = ParticleSystem(dim=3, gravity=np.array([0, 0, -9.81]))
        ps.add(Particle.sphere(x=[1, 2, 3], radius=0.5, rho_s=2000.0, dim=3,
                               u=np.array([0.1, -0.2, 0.3])))
        ps.add(Particle.sphere(x=[-1, 0, 0], radius=0.3, rho_s=3000.0, dim=3,
                               wetted=True, wetting_angle=0.5))

        path = tmp_path / "test_state.json"
        save_particles(ps, t=1.5, path=path)

        ps_loaded, t_loaded = load_particles(path)

        assert t_loaded == 1.5
        assert len(ps_loaded) == 2
        assert ps_loaded.dim == 3
        npt.assert_allclose(ps_loaded.gravity, np.array([0, 0, -9.81]))

        for p_orig, p_load in zip(ps.particles, ps_loaded.particles):
            npt.assert_allclose(p_load.x_a, p_orig.x_a)
            npt.assert_allclose(p_load.u, p_orig.u)
            assert p_load.radius == p_orig.radius
            npt.assert_allclose(p_load.m, p_orig.m, rtol=1e-10)
            assert p_load.wetted == p_orig.wetted

    def test_save_creates_valid_json(self, tmp_path):
        """Output file is valid JSON with expected format."""
        ps = ParticleSystem(dim=3)
        ps.add(Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3))

        path = tmp_path / "state.json"
        save_particles(ps, path=path)

        data = json.loads(path.read_text())
        assert data["format"] == "ddgclib_dem_state_v1"
        assert data["n_particles"] == 1
        assert len(data["particles"]) == 1

    def test_load_bad_format_raises(self, tmp_path):
        """Loading wrong format raises ValueError."""
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"format": "wrong"}))

        with pytest.raises(ValueError, match="Unknown DEM state format"):
            load_particles(path)

    def test_import_particle_cloud_monodisperse(self):
        """Import with scalar radius creates monodisperse system."""
        positions = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
        ], dtype=float)
        ps = import_particle_cloud(positions, radii=0.5, rho_s=1000.0, dim=3)

        assert len(ps) == 3
        for p in ps.particles:
            assert p.radius == 0.5
            assert p.rho_s == 1000.0

    def test_import_particle_cloud_polydisperse(self):
        """Import with per-particle radii."""
        positions = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
        radii = np.array([0.3, 0.7])
        ps = import_particle_cloud(positions, radii=radii, dim=3)

        assert ps.particles[0].radius == 0.3
        assert ps.particles[1].radius == 0.7

    def test_import_with_velocities(self):
        """Import with initial velocities."""
        positions = np.array([[0, 0, 0]], dtype=float)
        velocities = np.array([[1.0, 2.0, 3.0]])
        ps = import_particle_cloud(
            positions, radii=1.0, dim=3, velocities=velocities,
        )
        npt.assert_allclose(ps.particles[0].u[:3], [1, 2, 3])

    def test_import_with_wetting(self):
        """Import with wetting parameters."""
        positions = np.array([[0, 0, 0]], dtype=float)
        ps = import_particle_cloud(
            positions, radii=1.0, dim=3,
            wetted=True, wetting_angle=0.5, liquid_volume=1e-9,
        )
        p = ps.particles[0]
        assert p.wetted is True
        assert p.wetting_angle == 0.5
        assert p.liquid_volume == 1e-9

    def test_import_bad_shape_raises(self):
        """Wrong shape raises ValueError."""
        with pytest.raises(ValueError, match="positions must have shape"):
            import_particle_cloud(np.zeros((3, 2)), dim=3)

    def test_import_bad_radii_shape_raises(self):
        """Wrong radii shape raises ValueError."""
        with pytest.raises(ValueError, match="radii must be scalar"):
            import_particle_cloud(
                np.zeros((3, 3)), radii=np.array([1, 2]), dim=3,
            )

    def test_import_2d(self):
        """Import 2D particle cloud."""
        positions = np.array([[0, 0], [1, 1]], dtype=float)
        ps = import_particle_cloud(positions, radii=0.5, dim=2)
        assert ps.dim == 2
        assert len(ps) == 2
