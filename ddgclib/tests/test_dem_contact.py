"""Tests for DEM contact detection."""

import numpy as np
import numpy.testing as npt
import pytest

from ddgclib.dem._particle import Particle, ParticleSystem
from ddgclib.dem._contact import Contact, ContactDetector, _sphere_sphere_test


class TestSphereSphereTest:
    """Unit tests for narrow-phase sphere-sphere overlap."""

    def test_overlapping_pair(self):
        """Two overlapping spheres return a Contact with correct overlap."""
        p_i = Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3)
        p_j = Particle.sphere(x=[1.5, 0, 0], radius=1.0, dim=3)
        c = _sphere_sphere_test(p_i, p_j, dim=3)
        assert c is not None
        npt.assert_allclose(c.delta_n, 0.5, atol=1e-14)

    def test_separated_pair(self):
        """Two non-overlapping spheres return None."""
        p_i = Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3)
        p_j = Particle.sphere(x=[3.0, 0, 0], radius=1.0, dim=3)
        c = _sphere_sphere_test(p_i, p_j, dim=3)
        assert c is None

    def test_touching_pair(self):
        """Exactly touching spheres (delta_n=0) return None (no overlap)."""
        p_i = Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3)
        p_j = Particle.sphere(x=[2.0, 0, 0], radius=1.0, dim=3)
        c = _sphere_sphere_test(p_i, p_j, dim=3)
        assert c is None

    def test_normal_direction(self):
        """Normal vector n_ij points from i to j."""
        p_i = Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3)
        p_j = Particle.sphere(x=[1.0, 0, 0], radius=1.0, dim=3)
        c = _sphere_sphere_test(p_i, p_j, dim=3)
        assert c is not None
        npt.assert_allclose(c.n_ij, [1, 0, 0], atol=1e-14)

    def test_contact_point(self):
        """Contact point lies between the two sphere surfaces."""
        p_i = Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3)
        p_j = Particle.sphere(x=[1.0, 0, 0], radius=1.0, dim=3)
        c = _sphere_sphere_test(p_i, p_j, dim=3)
        assert c is not None
        # Contact point should be at x=0.5 (midpoint of overlap region)
        npt.assert_allclose(c.x_contact[0], 0.5, atol=1e-14)

    def test_relative_velocity_approaching(self):
        """Approaching particles have positive v_n."""
        p_i = Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3,
                              u=np.array([0, 0, 0]))
        p_j = Particle.sphere(x=[1.0, 0, 0], radius=1.0, dim=3,
                              u=np.array([-1.0, 0, 0]))
        c = _sphere_sphere_test(p_i, p_j, dim=3)
        assert c is not None
        # v_rel = u_i - u_j = [1,0,0]; v_n = dot(v_rel, n_ij=[1,0,0]) = +1.
        # Re-pinned 2026-12-07: this test asserted v_n < 0 here, the sign
        # that made the contact dashpot feed energy in (restitution 1.90).
        assert c.v_n > 0

    def test_2d_contact(self):
        """Contact detection works in 2D."""
        p_i = Particle.sphere(x=[0, 0], radius=1.0, dim=2)
        p_j = Particle.sphere(x=[1.5, 0], radius=1.0, dim=2)
        c = _sphere_sphere_test(p_i, p_j, dim=2)
        assert c is not None
        npt.assert_allclose(c.delta_n, 0.5, atol=1e-14)


class TestContactDetector:
    """Tests for broad-phase + narrow-phase detection pipeline."""

    def test_single_pair_detected(self):
        """Two overlapping particles produce exactly one Contact."""
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        ps.add(Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3))
        ps.add(Particle.sphere(x=[1.5, 0, 0], radius=1.0, dim=3))
        detector = ContactDetector(ps)
        contacts = detector.detect()
        assert len(contacts) == 1

    def test_separated_pair_no_contact(self):
        """Two non-overlapping particles produce zero contacts."""
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        ps.add(Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3))
        ps.add(Particle.sphere(x=[5.0, 0, 0], radius=1.0, dim=3))
        detector = ContactDetector(ps)
        contacts = detector.detect()
        assert len(contacts) == 0

    def test_single_particle_no_crash(self):
        """A single particle produces zero contacts (no crash)."""
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        ps.add(Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3))
        detector = ContactDetector(ps)
        contacts = detector.detect()
        assert len(contacts) == 0

    def test_empty_system(self):
        """Empty system produces zero contacts."""
        ps = ParticleSystem(dim=3)
        detector = ContactDetector(ps)
        assert detector.detect() == []

    def test_three_particles_chain(self):
        """Three particles in a chain: 2 contacts (A-B and B-C)."""
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        ps.add(Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3))
        ps.add(Particle.sphere(x=[1.5, 0, 0], radius=1.0, dim=3))
        ps.add(Particle.sphere(x=[3.0, 0, 0], radius=1.0, dim=3))
        detector = ContactDetector(ps)
        contacts = detector.detect()
        assert len(contacts) == 2

    def test_polydisperse(self):
        """Contact detection works with different-sized particles."""
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        ps.add(Particle.sphere(x=[0, 0, 0], radius=2.0, dim=3))
        ps.add(Particle.sphere(x=[2.5, 0, 0], radius=1.0, dim=3))
        detector = ContactDetector(ps)
        contacts = detector.detect()
        assert len(contacts) == 1
        npt.assert_allclose(contacts[0].delta_n, 0.5, atol=1e-14)

    def test_no_duplicate_contacts(self):
        """Each pair appears at most once in the contact list."""
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        # Place 4 particles all overlapping
        for i in range(4):
            ps.add(Particle.sphere(x=[i * 0.5, 0, 0], radius=1.0, dim=3))
        detector = ContactDetector(ps)
        contacts = detector.detect()
        pairs = [(c.p_i.id, c.p_j.id) for c in contacts]
        assert len(pairs) == len(set(pairs))

    def test_custom_cell_size(self):
        """Custom cell_size parameter works."""
        ps = ParticleSystem(dim=3, gravity=np.zeros(3))
        ps.add(Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3))
        ps.add(Particle.sphere(x=[1.5, 0, 0], radius=1.0, dim=3))
        detector = ContactDetector(ps, cell_size=5.0)
        contacts = detector.detect()
        assert len(contacts) == 1


# ---------------------------------------------------------------------------
# Regression: sign of the contact damping (a damped collision gained energy,
# restitution 1.90 against the exact 0.527 of the linear spring-dashpot).
# ---------------------------------------------------------------------------

def _collision(model, method: str, n_per_contact: int, zeta_tc: float,
               dim: int = 3):
    """Head-on collision of two equal spheres approaching with +-v.

    Returns (restitution, mechanical energy per step / initial energy).
    The energy is KE + the elastic energy of the contact spring.
    """
    from ddgclib.dem._force_models import HertzContact
    from ddgclib.dem._integrators import dem_step

    R, rho_s, v = 1e-3, 2500.0, 0.1
    gap = 0.02 * R
    e_x = np.eye(dim)[0]
    ps = ParticleSystem(dim=dim, gravity=np.zeros(dim))
    a = ps.add(Particle.sphere(x=-(R + gap / 2) * e_x, radius=R,
                               rho_s=rho_s, dim=dim, u=v * e_x))
    b = ps.add(Particle.sphere(x=(R + gap / 2) * e_x, radius=R,
                               rho_s=rho_s, dim=dim, u=-v * e_x))
    det = ContactDetector(ps)

    def elastic(delta):
        if delta <= 0.0:
            return 0.0
        if isinstance(model, HertzContact):
            R_star = R / 2
            E_star = model.E / (2.0 * (1.0 - model.nu**2))
            k_h = 4.0 / 3.0 * E_star * np.sqrt(R_star)
            return 0.4 * k_h * delta**2.5
        return 0.5 * model.k_n * delta**2

    def energy():
        delta = 2 * R - (b.x_a[0] - a.x_a[0])
        return ps.total_kinetic_energy() + elastic(delta)

    dt = zeta_tc / n_per_contact
    ps.reset_all_forces()
    e0 = energy()
    E = [1.0]
    for _ in range(3 * n_per_contact):
        dem_step(ps, det, model, dt=dt, dim=dim, method=method)
        E.append(energy() / e0)
    restitution = (b.u[0] - a.u[0]) / (2 * v)
    return restitution, np.array(E)


class TestContactDampingSign:
    """The dashpot must dissipate: positive normal velocity on approach
    (``Contact.v_n`` = overlap rate), restitution of the linear
    spring-dashpot exp(-pi zeta / sqrt(1 - zeta^2)), energy never rising."""

    R, rho_s = 1e-3, 2500.0

    def _lsd(self, zeta: float):
        from ddgclib.dem._force_models import LinearSpringDashpot
        m = self.rho_s * 4 / 3 * np.pi * self.R**3
        m_eff, k = m / 2, 1e3
        c = 2 * zeta * np.sqrt(k * m_eff)
        wd = np.sqrt(k / m_eff) * np.sqrt(1 - zeta**2)
        model = LinearSpringDashpot(k_n=k, c_n=c, c_t=0.0)
        e_exact = np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))
        return model, np.pi / wd, e_exact

    def test_overlap_rate_positive_on_approach(self):
        """v_n is the overlap rate d(delta_n)/dt: positive on approach."""
        p_i = Particle.sphere(x=[0, 0, 0], radius=1.0, dim=3,
                              u=np.array([0.5, 0, 0]))
        p_j = Particle.sphere(x=[1.5, 0, 0], radius=1.0, dim=3,
                              u=np.array([-1.0, 0, 0]))
        c = _sphere_sphere_test(p_i, p_j, dim=3)
        npt.assert_allclose(c.v_n, 1.5, atol=1e-14)

    @pytest.mark.parametrize('method', ['velocity_verlet', 'symplectic_euler'])
    def test_linear_dashpot_restitution(self, method):
        """zeta = 0.2: e = 0.527 (the library returned 1.90 before the fix)."""
        model, tc, e_exact = self._lsd(0.2)
        e, _ = _collision(model, method, 400, tc)
        npt.assert_allclose(e, e_exact, rtol=5e-3)

    @pytest.mark.parametrize('model_name', ['linear', 'hertz'])
    def test_energy_never_increases(self, model_name):
        """KE + elastic energy is non-increasing step by step (to the
        integrator's own energy error, bounded by the undamped run) and
        ends below its initial value."""
        from ddgclib.dem._force_models import HertzContact
        if model_name == 'linear':
            model, tc, _ = self._lsd(0.2)
            undamped, _, _ = self._lsd(0.0)
        else:
            # contact time of the elastic Hertz collision (relative speed
            # 0.2), damping of a linear dashpot with zeta = 0.2 at the
            # secant stiffness of the largest overlap
            m_eff = self.rho_s * 4 / 3 * np.pi * self.R**3 / 2
            E, nu = 1e7, 0.22
            k_h = 4 / 3 * E / (2 * (1 - nu**2)) * np.sqrt(self.R / 2)
            d_max = (5 * m_eff * 0.2**2 / (4 * k_h))**0.4
            tc = 2.9432 * d_max / 0.2
            gamma_n = 2 * 0.2 * np.sqrt(k_h * np.sqrt(d_max) * m_eff)
            model = HertzContact(E=E, nu=nu, gamma_n=gamma_n, gamma_t=0.0)
            undamped = HertzContact(E=E, nu=nu, gamma_n=0.0, gamma_t=0.0)
        _, E = _collision(model, 'velocity_verlet', 400, tc)
        _, E_undamped = _collision(undamped, 'velocity_verlet', 400, tc)
        wobble = np.max(np.abs(np.diff(E_undamped)))
        assert np.max(np.diff(E)) <= wobble + 1e-12
        assert E[-1] < 0.99

    @pytest.mark.parametrize('model_name', ['linear', 'hertz'])
    @pytest.mark.parametrize('dim', [2, 3])
    def test_contact_force_power_is_dissipative(self, model_name, dim):
        """The velocity-dependent part of the contact force does negative
        work on the pair, approaching or separating, sliding or not:
        dF_i . u_i + dF_j . u_j <= 0 with dF = F(damped) - F(undamped)."""
        from ddgclib.dem._force_models import HertzContact, LinearSpringDashpot
        if model_name == 'linear':
            damped = LinearSpringDashpot(k_n=1e5, c_n=1e2, c_t=1e1,
                                         mu_friction=10.0)
            elastic = LinearSpringDashpot(k_n=1e5, c_n=0.0, c_t=0.0)
        else:
            damped = HertzContact(E=1e6, nu=0.3, gamma_n=1e2, gamma_t=1e1,
                                  mu_friction=10.0)
            elastic = HertzContact(E=1e6, nu=0.3, gamma_n=0.0, gamma_t=0.0)
        rng = np.random.default_rng(3)
        for _ in range(20):
            u_i, u_j = rng.normal(size=dim), rng.normal(size=dim)
            p_i = Particle.sphere(x=np.zeros(dim), radius=1.0, dim=dim, u=u_i)
            x_j = np.zeros(dim)
            x_j[0] = 1.9
            p_j = Particle.sphere(x=x_j, radius=1.0, dim=dim, u=u_j)
            c = _sphere_sphere_test(p_i, p_j, dim)
            r_d, r_e = damped.compute(c), elastic.compute(c)
            dF_i = r_d.total_force_on_i - r_e.total_force_on_i
            dF_j = r_d.total_force_on_j - r_e.total_force_on_j
            power = float(dF_i @ u_i + dF_j @ u_j)
            assert power < 0.0
