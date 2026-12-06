"""Fast tests for the 3D two-fluid oscillating-droplet reference (laneR,
2026-12-06): ``cases_dynamic/oscillating_droplet/src/_two_fluid_3d.py``
and the 3D channels of ``src/_metrics.py``.

The dispersion relation is derived in the module, not transcribed; the
tests hold it against every limit that is known in closed form:

- inviscid two-fluid frequency (Lamb),
- weak-viscosity decay of a drop without outer fluid (Lamb),
- the two-fluid boundary-layer rate at small viscosity (Miller and
  Scriven),
- the creeping-flow retraction rate of a drop (l = 2),

and pin the root for the case parameters next to the two numbers the 3D
score has used so far (16.514456476895408 and 31.25).  The 2D reference
is covered by ``test_case_oscillating_droplet_two_fluid.py``.
"""
import math
import unittest

import numpy as np

from cases_dynamic.oscillating_droplet.src._analytical import (
    _newton_complex,
    kinetic_energy_shape_two_fluid,
    lamb_damping_rate,
    max_radius_envelope,
    mode_temporal_ivp,
    radius_perturbation_two_fluid,
    rayleigh_frequency,
)
from cases_dynamic.oscillating_droplet.src._two_fluid_3d import (
    boundary_layer_damping_rate_3d,
    perturbation_surface_energy_3d,
    two_fluid_dispersion_det_3d,
    two_fluid_dispersion_roots_3d,
    two_fluid_omega_beta_3d,
)

# Case parameters (overdamped set in src/_params.py)
L = 2
GAMMA = 0.05
R0 = 0.01
RHO_D, MU_D = 800.0, 0.5
RHO_O, MU_O = 1000.0, 0.1
EPS = 0.05
T_END = 0.16                         # 5 / beta_3d
OMEGA_LAMB = 16.514456476895408      # the 3D score's omega
BETA_LAMB = 31.25                    # the 3D score's beta
# least-damped root for the case parameters
S_CASE = complex(-8.600434546570959, 4.719471111905265)


def _oscillatory(roots, omega):
    return [r for r in roots if r.imag > 0.5 * omega]


class TestDispersionLimits3D(unittest.TestCase):
    """Roots of the determinant against the closed-form limits."""

    def test_inviscid_limit_is_lamb_two_fluid_frequency(self):
        """mu, mu_o -> 0: s -> i omega with omega^2 = gamma l (l+1)(l-1)
        (l+2) / (R^3 ((l+1) rho + l rho_o)); the remaining distance is
        the boundary-layer term, O(sqrt(mu))."""
        for l in (2, 3, 4):
            omega = math.sqrt(
                GAMMA * l * (l + 1) * (l - 1) * (l + 2)
                / (R0 ** 3 * ((l + 1) * RHO_D + l * RHO_O)))
            self.assertAlmostEqual(
                rayleigh_frequency(l, GAMMA, RHO_D, R0, dim=3,
                                   rho_outer=RHO_O) / omega, 1.0, places=14)
            dist = []
            for sc in (1e-4, 1e-6, 1e-8):
                r = _oscillatory(two_fluid_dispersion_roots_3d(
                    l, GAMMA, MU_D * sc, RHO_D, R0, MU_O * sc, RHO_O),
                    omega)[0]
                dist.append(abs(r - 1j * omega) / omega)
            self.assertLess(dist[-1], 2e-4)
            # sqrt(mu) convergence: a factor 100 in mu is a factor 10
            self.assertAlmostEqual(dist[0] / dist[1], 10.0, delta=0.5)
            self.assertAlmostEqual(dist[1] / dist[2], 10.0, delta=0.1)

    def test_single_fluid_limit_is_lamb_decay_rate(self):
        """Vanishing outer phase, weak viscosity: Re s -> -(l-1)(2l+1)
        mu / (rho R^2) and Im s -> the free-drop Rayleigh frequency."""
        for l in (2, 3):
            omega = rayleigh_frequency(l, GAMMA, RHO_D, R0, dim=3)
            rel = []
            for sc in (1e-2, 1e-3, 1e-4):
                mu = MU_D * sc
                r = _oscillatory(two_fluid_dispersion_roots_3d(
                    l, GAMMA, mu, RHO_D, R0, 1e-12, 1e-9), omega)[0]
                lamb = lamb_damping_rate(l, mu, RHO_D, R0, dim=3)
                self.assertEqual(lamb, (l - 1) * (2 * l + 1) * mu
                                 / (RHO_D * R0 ** 2))
                rel.append(abs(-r.real / lamb - 1.0))
                self.assertAlmostEqual(r.imag / omega, 1.0, delta=5 * sc)
            self.assertLess(rel[-1], 1e-2)      # O(sqrt(mu)) remainder
            self.assertLess(rel[2], rel[1])
            self.assertLess(rel[1], rel[0])

    def test_boundary_layer_rate_at_small_viscosity(self):
        """Two fluids, weak viscosity: Re s -> -beta_bl (Miller-Scriven,
        O(sqrt(mu))), Im s -> omega - beta_bl; the bulk (Lamb-type) O(mu)
        terms are the next order."""
        for l, rho_o in ((2, RHO_O), (3, RHO_O), (2, 200.0)):
            omega = rayleigh_frequency(l, GAMMA, RHO_D, R0, dim=3,
                                       rho_outer=rho_o)
            rel = []
            for sc in (1e-3, 1e-5, 1e-7):
                mu, mu_o = MU_D * sc, MU_O * sc
                bl = boundary_layer_damping_rate_3d(
                    l, GAMMA, mu, RHO_D, R0, mu_o, rho_o)
                r = _oscillatory(two_fluid_dispersion_roots_3d(
                    l, GAMMA, mu, RHO_D, R0, mu_o, rho_o), omega)[0]
                rel.append(-r.real / bl - 1.0)
                # frequency shift: within the next order of omega - bl
                self.assertLess(abs(r.imag - (omega - bl)), 0.2 * bl)
            self.assertLess(abs(rel[-1]), 2e-3)
            # the remainder is O(sqrt(mu)) relative: factor 10 per 100
            self.assertAlmostEqual(rel[0] / rel[1], 10.0, delta=1.0)
            self.assertAlmostEqual(rel[1] / rel[2], 10.0, delta=1.0)
        # the case numbers quoted in the docstring
        self.assertAlmostEqual(boundary_layer_damping_rate_3d(
            L, GAMMA, MU_D * 1e-5, RHO_D, R0, MU_O * 1e-5, RHO_O),
            0.017210093192100224, places=14)

    def test_creeping_flow_limit_is_the_drop_retraction_rate(self):
        """Vanishing inertia, l = 2: s -> -40 gamma (lam + 1) / (mu_o R
        (2 lam + 3)(19 lam + 16)), linearly in the density scale."""
        lam, mu_o = 0.2, 0.5
        rate = 40 * GAMMA * (lam + 1) / (
            mu_o * R0 * (2 * lam + 3) * (19 * lam + 16))
        rel = []
        for sc in (1e-2, 1e-3, 1e-4):
            r = _newton_complex(
                lambda s: two_fluid_dispersion_det_3d(
                    s, 2, GAMMA, lam * mu_o, RHO_D * sc, R0, mu_o,
                    RHO_O * sc),
                -rate * (1 - 0.01j))
            self.assertIsNotNone(r)
            rel.append(-r.real / rate - 1.0)
            self.assertLess(abs(r.imag), 1e-3 * rate)
        self.assertLess(abs(rel[-1]), 1e-4)
        self.assertAlmostEqual(rel[0] / rel[1], 10.0, delta=0.5)
        self.assertAlmostEqual(rel[1] / rel[2], 10.0, delta=0.5)
        # the case's viscosity ratio at 1e-2 of its densities
        lam = MU_D / MU_O
        rate = 40 * GAMMA * (lam + 1) / (
            MU_O * R0 * (2 * lam + 3) * (19 * lam + 16))
        r = two_fluid_dispersion_roots_3d(
            2, GAMMA, MU_D, RHO_D * 1e-2, R0, MU_O, RHO_O * 1e-2)[0]
        self.assertAlmostEqual(-r.real / rate, 1.0, delta=0.011)

    def test_rejects_nonpositive_parameters(self):
        with self.assertRaises(ValueError):
            two_fluid_dispersion_roots_3d(
                L, GAMMA, MU_D, RHO_D, R0, 0.0, RHO_O)


class TestCaseRoot3D(unittest.TestCase):
    """The root for the case parameters and the two numbers the 3D score
    has used so far."""

    def test_case_root(self):
        roots = two_fluid_dispersion_roots_3d(
            L, GAMMA, MU_D, RHO_D, R0, MU_O, RHO_O)
        self.assertEqual(len(roots), 1)
        self.assertAlmostEqual(roots[0].real, S_CASE.real, places=9)
        self.assertAlmostEqual(roots[0].imag, S_CASE.imag, places=9)
        # it is a root: the determinant drops by 1e-9 against a
        # neighbour at 1e-3 relative distance
        f = lambda s: abs(two_fluid_dispersion_det_3d(     # noqa: E731
            s, L, GAMMA, MU_D, RHO_D, R0, MU_O, RHO_O))
        self.assertLess(f(roots[0]), 1e-9 * f(roots[0] * 1.001))
        omega, beta = two_fluid_omega_beta_3d(
            L, GAMMA, MU_D, RHO_D, R0, MU_O, RHO_O)
        self.assertAlmostEqual(omega, 9.810243726124217, places=9)
        self.assertAlmostEqual(beta, 8.600434546570959, places=9)
        self.assertAlmostEqual(math.sqrt(omega ** 2 - beta ** 2),
                               S_CASE.imag, places=9)

    def test_what_the_score_numbers_are(self):
        """16.514456476895408 is the inviscid two-fluid frequency and
        31.25 the single-fluid Lamb rate; the exact root is far from
        both, and the R_max(t) of the pair is close to the root's all
        the same."""
        omega, beta = two_fluid_omega_beta_3d(
            L, GAMMA, MU_D, RHO_D, R0, MU_O, RHO_O)
        w_d = math.sqrt(omega ** 2 - beta ** 2)
        self.assertEqual(rayleigh_frequency(
            L, GAMMA, RHO_D, R0, dim=3, rho_outer=RHO_O), OMEGA_LAMB)
        self.assertEqual(lamb_damping_rate(L, MU_D, RHO_D, R0, dim=3),
                         BETA_LAMB)
        self.assertAlmostEqual(OMEGA_LAMB / w_d, 3.4992, places=4)
        self.assertAlmostEqual(OMEGA_LAMB / omega, 1.6834, places=4)
        self.assertAlmostEqual(BETA_LAMB / beta, 3.6335, places=4)
        # slow rate of the overdamped pair
        self.assertAlmostEqual(
            BETA_LAMB - math.sqrt(BETA_LAMB ** 2 - OMEGA_LAMB ** 2),
            4.720106911773517, places=12)
        t = np.linspace(0.0, T_END, 16001)
        lamb = max_radius_envelope(t, R0, EPS, OMEGA_LAMB, BETA_LAMB, l=L)
        tf = radius_perturbation_two_fluid(
            t, 0.0, R0, EPS, L, omega, beta, shape='legendre')
        d = (lamb - tf) / (EPS * R0)
        i = int(np.argmax(np.abs(d)))
        self.assertAlmostEqual(d[i], -0.06085, places=5)
        self.assertAlmostEqual(t[i], 0.0694, places=4)
        self.assertAlmostEqual(d[-1], 0.01233, places=5)
        self.assertAlmostEqual(float(np.sqrt(np.mean(d ** 2))), 0.04029,
                               places=5)
        # KE maximum of the reference: inside the scored horizon, in its
        # second half
        t_star = math.atan(w_d / beta) / w_d
        self.assertAlmostEqual(t_star, 0.10634, places=5)
        ke = kinetic_energy_shape_two_fluid(t, omega, beta)
        self.assertAlmostEqual(float(t[int(np.argmax(ke))]), t_star,
                               places=4)
        self.assertGreater(t_star, T_END / 2)
        self.assertLess(t_star, T_END)

    def test_radius_shape_keyword(self):
        omega, beta = 9.81, 8.6
        t = np.linspace(0.0, T_END, 9)
        x = mode_temporal_ivp(t, omega, beta)
        for theta in (0.0, 0.7, math.pi / 2):
            np.testing.assert_allclose(
                radius_perturbation_two_fluid(
                    t, theta, R0, EPS, L, omega, beta, shape='legendre'),
                R0 + EPS * R0 * x * 0.5 * (3 * math.cos(theta) ** 2 - 1),
                rtol=1e-14)
            # the default is the 2D mode, as before the keyword
            np.testing.assert_array_equal(
                radius_perturbation_two_fluid(
                    t, theta, R0, EPS, L, omega, beta),
                R0 + EPS * R0 * x * np.cos(L * theta))
        with self.assertRaises(ValueError):
            radius_perturbation_two_fluid(
                t, 0.0, R0, EPS, L, omega, beta, shape='sin')


class TestSurfaceEnergy3D(unittest.TestCase):
    """Free energy of the Legendre perturbation at constant volume."""

    @staticmethod
    def _area_volume(l, eps, a0=0.0, n=200001):
        th = np.linspace(0.0, math.pi, n)
        P = np.polynomial.legendre.legval(np.cos(th), [0.0] * l + [1.0])
        dP = np.gradient(P, th, edge_order=2)
        r = R0 * (1 + a0 + eps * P)
        dr = R0 * eps * dP
        fa = 2 * math.pi * r * np.sin(th) * np.sqrt(r ** 2 + dr ** 2)
        fv = 2 * math.pi / 3 * r ** 3 * np.sin(th)
        dth = th[1] - th[0]
        return (float(np.sum(0.5 * (fa[1:] + fa[:-1])) * dth),
                float(np.sum(0.5 * (fv[1:] + fv[:-1])) * dth))

    def test_closed_form_against_quadrature(self):
        V0 = 4 * math.pi * R0 ** 3 / 3
        for l in (2, 3, 4):
            for eps in (0.05, 0.01):
                # a0 that restores the volume of the sphere, by bisection
                lo, hi = -eps, 0.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if self._area_volume(l, eps, mid)[1] > V0:
                        hi = mid
                    else:
                        lo = mid
                a0 = 0.5 * (lo + hi)
                self.assertAlmostEqual(a0 / (-eps ** 2 / (2 * l + 1)), 1.0,
                                       delta=3 * eps)
                area = self._area_volume(l, eps, a0)[0]
                exact = GAMMA * (area - 4 * math.pi * R0 ** 2)
                self.assertAlmostEqual(
                    perturbation_surface_energy_3d(R0, eps, l, GAMMA)
                    / exact, 1.0, delta=3 * eps)

    def test_case_value_and_uncorrected_shape(self):
        E0 = perturbation_surface_energy_3d(R0, EPS, L, GAMMA)
        self.assertAlmostEqual(E0, 6.283185307179589e-08, places=20)
        # the setup's shape has no a0: its area excess is (l^2 + l + 2) /
        # ((l - 1)(l + 2)) = 2 times the constant-volume value for l = 2
        # and its volume excess 3 eps^2 / (2l + 1)
        area, vol = self._area_volume(L, EPS)
        self.assertAlmostEqual(
            GAMMA * (area - 4 * math.pi * R0 ** 2) / E0, 2.0, delta=0.05)
        self.assertAlmostEqual(
            (vol / (4 * math.pi * R0 ** 3 / 3) - 1.0)
            / (3 * EPS ** 2 / (2 * L + 1)), 1.0, delta=0.05)


class TestScoreChannels3D(unittest.TestCase):
    """The two-fluid channels on a 3D score (the old channels stay)."""

    OMEGA, BETA = 9.810243726124217, 8.600434546570959

    def _score(self, t, R_max, ke):
        from cases_dynamic.oscillating_droplet.src._metrics import (
            add_two_fluid_ke_gate, add_two_fluid_reference,
            oscillation_score_3d,
        )
        diags = [{'t': float(ti), 'R_max': float(r), 'KE': float(k),
                  'total_mass': 1.0} for ti, r, k in zip(t, R_max, ke)]
        score = oscillation_score_3d(
            diags, R0=R0, epsilon=EPS, l=L, omega=OMEGA_LAMB,
            beta=BETA_LAMB)
        pinned = dict(score)
        add_two_fluid_reference(
            score, diags, R0=R0, epsilon=EPS, l=L,
            omega_two_fluid=self.OMEGA, beta_two_fluid=self.BETA,
            radius='R_max')
        add_two_fluid_ke_gate(
            score, diags, R0=R0, epsilon=EPS, l=L, gamma=GAMMA,
            omega_two_fluid=self.OMEGA, beta_two_fluid=self.BETA, dim=3)
        for k, v in pinned.items():
            self.assertEqual(score[k], v, k)
        return score

    def test_reference_trajectory_scores_zero_and_passes(self):
        from cases_dynamic.oscillating_droplet.src._metrics import (
            tail_gate_two_fluid,
        )
        E0 = perturbation_surface_energy_3d(R0, EPS, L, GAMMA)
        t = np.linspace(0.0, T_END, 105)
        R_tf = radius_perturbation_two_fluid(
            t, 0.0, R0, EPS, L, self.OMEGA, self.BETA, shape='legendre')
        shape = kinetic_energy_shape_two_fluid(t, self.OMEGA, self.BETA)
        ref = self._score(t, R_tf, 0.16 * E0 * shape / shape.max())
        self.assertLess(ref['l2_error_normalized_two_fluid'], 1e-12)
        # against the Rayleigh-Lamb pair the reference itself reads 0.04
        self.assertAlmostEqual(ref['l2_error_normalized'], 0.0403,
                               places=3)
        self.assertEqual(ref['tail_deviation_two_fluid'], 0.0)
        self.assertEqual(ref['surface_energy'], E0)
        self.assertAlmostEqual(ref['ke_max_over_surface_energy'], 0.16,
                               places=12)
        # the reference KE peaks at 0.1063 s: second half, before the
        # last quarter, so the old gate (tail <= 1) fails on it and the
        # late-growth check is active on the scored horizon already
        self.assertGreater(ref['tail_growth'], 1.0)
        self.assertLess(ref['ke_late_growth_two_fluid_ref'], 1.0)
        self.assertLess(ref['ke_late_growth'], 1.0)
        # an early KE burst above the free energy that fades: the old
        # gate passes it, the energy bound does not
        burst = self._score(
            t, R_tf, 1.2 * E0 * (t / 0.011) * np.exp(1 - t / 0.011))
        self.assertLess(burst['tail_growth'], 1.0)
        v = tail_gate_two_fluid(burst, ref)
        self.assertEqual((v['energy_bound'], v['late_growth'],
                          v['passed']), (False, True, False))
        self.assertTrue(tail_gate_two_fluid(ref, burst)['passed'])

    def test_regrowth_after_the_reference_peak(self):
        """A KE that rises again after the reference's maximum under an
        early burst: the late-growth check cannot see it, the regrowth
        channel reads the factor of the rise."""
        from cases_dynamic.oscillating_droplet.src._metrics import (
            tail_gate_two_fluid,
        )
        E0 = perturbation_surface_energy_3d(R0, EPS, L, GAMMA)
        t = np.linspace(0.0, 2 * T_END, 205)
        R_tf = radius_perturbation_two_fluid(
            t, 0.0, R0, EPS, L, self.OMEGA, self.BETA, shape='legendre')
        shape = kinetic_energy_shape_two_fluid(t, self.OMEGA, self.BETA)
        burst = 0.8 * E0 * (t / 0.008) * np.exp(1 - t / 0.008)
        decay = self._score(t, R_tf, burst + 0.1 * E0 * np.exp(-t / 0.2))
        self.assertEqual(decay['ke_regrowth_after_ref_peak'], 1.0)
        # reference: monotone after its maximum
        ref = self._score(t, R_tf, 0.16 * E0 * shape / shape.max())
        self.assertEqual(ref['ke_regrowth_after_ref_peak'], 1.0)
        # trough of 0.1 E0 at 0.2 s, then a rise to 0.35 E0 at 0.3 s
        late = 0.1 * E0 * (1 + 2.5 * np.clip((t - 0.2) / 0.1, 0.0, 1.0))
        regrow = self._score(t, R_tf, burst * (t < 0.1) + late)
        self.assertAlmostEqual(regrow['ke_regrowth_after_ref_peak'], 3.5,
                               places=12)
        self.assertLess(regrow['ke_late_growth'], 1.0)
        self.assertLess(regrow['ke_max_over_surface_energy'], 1.0)
        v = tail_gate_two_fluid(regrow, decay)          # laneT's checks
        self.assertNotIn('regrowth', v)
        self.assertTrue(v['energy_bound'] and v['late_growth'])
        v = tail_gate_two_fluid(regrow, decay, regrowth=True)
        self.assertEqual((v['regrowth'], v['passed']), (False, False))
        self.assertTrue(tail_gate_two_fluid(decay, regrow,
                                            regrowth=True)['regrowth'])
        # a horizon that ends before the reference's maximum: 1 by
        # definition
        t1 = np.linspace(0.0, 0.1, 50)
        early = self._score(
            t1, R_tf[:50], 1e-9 * (1 + np.sin(40 * t1) ** 2))
        self.assertEqual(early['ke_regrowth_after_ref_peak'], 1.0)

    def test_radius_and_dim_are_validated(self):
        from cases_dynamic.oscillating_droplet.src._metrics import (
            add_two_fluid_ke_gate, add_two_fluid_reference,
        )
        with self.assertRaises(ValueError):
            add_two_fluid_reference(
                {}, [], R0=R0, epsilon=EPS, l=L, omega_two_fluid=1.0,
                beta_two_fluid=1.0, radius='r_min')
        with self.assertRaises(ValueError):
            add_two_fluid_ke_gate(
                {}, [{'t': 0.0, 'KE': 0.0}], R0=R0, epsilon=EPS, l=L,
                gamma=GAMMA, omega_two_fluid=1.0, beta_two_fluid=1.0,
                dim=1)


if __name__ == '__main__':
    unittest.main()
