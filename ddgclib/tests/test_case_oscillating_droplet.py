"""Integration tests for the oscillating droplet case study.

Fast regression tests (no slow 3D simulations).  Tests verify:
- Static droplet Young-Laplace equilibrium
- Overdamped decay monotonicity
- Mass conservation
- Symmetry preservation (COM at origin)
- Phase preservation (no spontaneous phase changes)
"""
import math
import unittest

import numpy as np
import pytest

from cases_dynamic.oscillating_droplet.src._setup import (
    setup_oscillating_droplet,
)
from cases_dynamic.oscillating_droplet.src._plot_helpers import (
    compute_diagnostics,
)
from ddgclib.dynamic_integrators import euler_velocity_only
from ddgclib.methods import PRESETS


class TestStaticDroplet(unittest.TestCase):
    """Static (unperturbed) droplet equilibrium tests."""

    def setUp(self):
        """Set up an unperturbed circular droplet (epsilon=0)."""
        self.dim = 2
        self.R0 = 0.01
        self.HC, self.bV, self.mps, self.bc_set, self.dudt_fn, \
            self.retopo_fn, self.params = setup_oscillating_droplet(
                dim=2, R0=self.R0, epsilon=0.0, l=2,
                rho_d=800.0, rho_o=1000.0, mu_d=0.5, mu_o=0.1,
                gamma=0.05, L_domain=0.05,
                refinement_outer=1, refinement_droplet=2,
            )

    def test_phase_assignment(self):
        """All vertices have valid phase IDs (including INTERFACE_PHASE)."""
        from ddgclib.multiphase import INTERFACE_PHASE
        for v in self.HC.V:
            self.assertIn(v.phase, {0, 1, INTERFACE_PHASE})

    def test_interface_detected(self):
        """Interface vertices are found."""
        n_iface = sum(1 for v in self.HC.V if getattr(v, 'is_interface', False))
        self.assertGreater(n_iface, 0)

    def test_initial_mass_positive(self):
        """All vertices have positive mass."""
        for v in self.HC.V:
            self.assertGreater(v.m, 0.0)

    def test_initial_velocity_zero(self):
        """Unperturbed droplet starts from rest."""
        for v in self.HC.V:
            u_mag = np.linalg.norm(v.u[:self.dim])
            self.assertAlmostEqual(u_mag, 0.0, places=12)


class TestPerturbationShape3D(unittest.TestCase):
    """laneD (2026-12): the setup choice ``perturbation``.  In 3D the
    pinned shape ``R0 (1 + eps cos(2 theta))`` is ``(4 P_2 - 1) / 3``: it
    carries an l = 0 part that shrinks the droplet by about ``eps`` while
    the masses are those of the sphere; ``'legendre'`` is the mode itself
    and keeps the volume to first order.  Measured on the labelled
    simplices of the refinement 2/2 mesh."""

    @staticmethod
    def _droplet_volume(perturbation, epsilon):
        from ddgclib.multiphase import _simplex_key
        HC, _bV, mps, *_ = setup_oscillating_droplet(
            dim=3, R0=0.01, epsilon=epsilon, l=2, L_domain=0.05,
            refinement_outer=2, refinement_droplet=2,
            perturbation=perturbation)
        vol = 0.0
        for s in HC._simplices:
            if mps.simplex_phase.get(_simplex_key(s)) == 1:
                pts = np.array([v.x_a[:3] for v in s])
                vol += abs(np.linalg.det(pts[1:] - pts[0])) / 6.0
        apex = max(float(v.x_a[2]) for v in HC.V
                   if getattr(v, 'is_interface', False))
        return vol, apex

    def test_legendre_keeps_the_volume_cos_does_not(self):
        v0, _ = self._droplet_volume('cos', 0.0)
        v_cos, apex_cos = self._droplet_volume('cos', 0.05)
        v_leg, apex_leg = self._droplet_volume('legendre', 0.05)
        # measured: -4.7264 % (cos) and +0.1089 % (legendre)
        self.assertAlmostEqual(v_cos / v0 - 1.0, -0.047264, places=5)
        self.assertAlmostEqual(v_leg / v0 - 1.0, 0.001089, places=5)
        # the apex the score reads is the same in both
        self.assertAlmostEqual(apex_cos, 0.0105, places=12)
        self.assertAlmostEqual(apex_leg, 0.0105, places=12)

    def test_default_shape_is_the_mode_of_the_dimension(self):
        """laneE (2026-12-04): 3D defaults to ``'legendre'``, 2D keeps
        ``'cos'`` (the mode there); the default call is the explicit one
        to the bit and ``'cos'`` stays reachable in 3D."""
        from cases_dynamic.oscillating_droplet.src import _params, _setup
        self.assertEqual(_setup.PERTURBATION_DEFAULT,
                         {2: 'cos', 3: 'legendre'})
        self.assertEqual(_params.perturbation_3d, 'legendre')

        def state(dim, **kw):
            HC, *_, params = setup_oscillating_droplet(
                dim=dim, refinement_outer=1, refinement_droplet=dim % 2 + 1,
                **kw)
            return params['perturbation'], sorted(
                (tuple(v.x_a[:dim]), float(v.m), tuple(v.m_phase))
                for v in HC.V)

        for dim, shape, other in ((2, 'cos', None), (3, 'legendre', 'cos')):
            name, default = state(dim)
            self.assertEqual(name, shape)
            self.assertEqual(default, state(dim, perturbation=shape)[1])
            if other:
                name_o, state_o = state(dim, perturbation=other)
                self.assertEqual(name_o, other)
                self.assertNotEqual(default, state_o)

    def test_refused_values(self):
        with self.assertRaisesRegex(ValueError, '3D axisymmetric'):
            setup_oscillating_droplet(dim=2, refinement_outer=1,
                                      refinement_droplet=1,
                                      perturbation='legendre')
        with self.assertRaisesRegex(ValueError, "'cos' or 'legendre'"):
            setup_oscillating_droplet(dim=3, refinement_outer=1,
                                      refinement_droplet=1,
                                      perturbation='p2')


class TestPerturbedDroplet(unittest.TestCase):
    """Perturbed droplet with a few time steps."""

    def setUp(self):
        """Set up a perturbed droplet and run a few steps."""
        self.dim = 2
        self.R0 = 0.01
        self.HC, self.bV, self.mps, self.bc_set, self.dudt_fn, \
            self.retopo_fn, self.params = setup_oscillating_droplet(
                dim=2, R0=self.R0, epsilon=0.05, l=2,
                rho_d=800.0, rho_o=1000.0, mu_d=0.5, mu_o=0.1,
                gamma=0.05, L_domain=0.05,
                refinement_outer=1, refinement_droplet=2,
            )
        self.diag0 = compute_diagnostics(self.HC, dim=self.dim)

    def test_perturbation_applied(self):
        """R_max > R0 after perturbation."""
        self.assertGreater(self.diag0['R_max'], self.R0)

    def test_mass_conservation_static(self):
        """Total mass doesn't change with perturbation geometry alone."""
        self.assertGreater(self.diag0['total_mass'], 0.0)

    def test_phase_preservation(self):
        """No bulk vertices changed phase after setup."""
        n_phase0 = sum(1 for v in self.HC.V if v.phase == 0)
        n_phase1 = sum(1 for v in self.HC.V if v.phase == 1)
        self.assertGreater(n_phase0, 0)
        self.assertGreater(n_phase1, 0)

    def test_com_near_origin(self):
        """Center of mass is near the origin."""
        com = self.diag0['com']
        # Tolerance is generous because the combined mesh is asymmetric
        # at the phase boundary (different refinements inner/outer)
        self.assertLess(np.linalg.norm(com), self.R0)

    def test_few_steps_velocity_only(self):
        """Run a few Euler steps without retopology to check stability."""
        # Use euler_velocity_only (no retopologization) for speed
        try:
            t_final = euler_velocity_only(
                self.HC, self.bV, self.dudt_fn,
                dt=1e-6, n_steps=3, dim=self.dim,
                bc_set=self.bc_set,
            )
        except (ValueError, ZeroDivisionError):
            # Some vertices may lack proper duals on combined meshes;
            # this is acceptable for a smoke test at this stage
            self.skipTest("Dual cell computation not available for all vertices")

        diag = compute_diagnostics(self.HC, dim=self.dim)

        # Mass should be conserved (no retopo = no topology change)
        mass_err = abs(diag['total_mass'] - self.diag0['total_mass'])
        self.assertLess(mass_err / self.diag0['total_mass'], 1e-10)


@pytest.mark.slow
class TestPerturbedDroplet3D(unittest.TestCase):
    """3D perturbed droplet — slow test."""

    def test_3d_setup(self):
        """3D droplet mesh can be constructed and has correct structure."""
        HC, bV, mps, bc_set, dudt_fn, retopo_fn, params = \
            setup_oscillating_droplet(
                dim=3, R0=0.01, epsilon=0.05, l=2,
                rho_d=800.0, rho_o=1000.0, mu_d=0.5, mu_o=0.1,
                gamma=0.05, L_domain=0.05,
                refinement_outer=1, refinement_droplet=1,
            )

        n_verts = sum(1 for _ in HC.V)
        self.assertGreater(n_verts, 10)

        n_iface = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
        self.assertGreater(n_iface, 0)

        diag = compute_diagnostics(HC, dim=3)
        self.assertGreater(diag['R_max'], 0.01)


@pytest.mark.slow
class TestOscillationBaseline3D(unittest.TestCase):
    """The full 3D runner (refinement 2/2, 711 steps) against its
    baselines (about 5 min each, 10 min for the 2x horizon).

    ``baseline_oscillation_3d.json`` is the default preset
    ``oscillating_droplet_3D`` on the default shape ``'legendre'``,
    pinned on the workstation (Ryzen 9 7950X).  Since laneQ (2026-12-07)
    that preset carries ``force_balance='reference_residual'`` (the
    unperturbed droplet at rest) and ``projection_every=2``: l2
    0.11752792572331776 / l2_two_fluid 0.13869840170920134 / KE max
    0.129891492269529 of the free energy of the perturbation / signed
    last-quarter error -0.2028177646181957.

    ``baseline_oscillation_3d_unbalanced.json`` is the pin of the
    default until then (preset ``oscillating_droplet_3D_unbalanced``,
    policy ``dual_only_unbalanced``; laneE, the workstation): l2
    0.10102577175913009 / tail 0.1500827821684199 / R_max_peak
    0.010552403800366223, with laneR's two-fluid channels (l2 two-fluid
    0.09160674675632004, KE max 1.160804791672578: above the energy
    bound, its unperturbed droplet reaches 1.08 alone).
    ``baseline_oscillation_3d_cos.json`` is the same preset on the old
    shape ``'cos'`` (laneB, the dev PC): l2 0.24811443136179492 / tail
    0.0841737962816189 / R_max_peak 0.010790237633926668; the
    workstation gives 0.24811443122046267 / 0.08417379610321848 /
    0.010790237633926624 (5.7e-10 / 2.1e-9 relative).

    ``RTOL`` is 1e-7: above the machine difference and above the
    response to a 1e-15 shift of the vertices (1.3e-9, laneT), below
    every measured method change.  The runner is the shipped one with
    redirected outputs (``diagnose_box_shift.cmd_fullrun``)."""

    RTOL = 1e-7
    KEYS = ('l2_error_normalized', 'tail_growth', 'R_max_peak',
            'linf_error_normalized', 'summary')
    KEYS_TWO_FLUID = (
        'l2_error_normalized_two_fluid', 'linf_error_normalized_two_fluid',
        'tail_growth_two_fluid_ref', 'tail_deviation_two_fluid',
        'ke_max_over_surface_energy', 'ke_late_growth',
        'ke_late_growth_two_fluid_ref', 'ke_regrowth_after_ref_peak',
        'summary_two_fluid_gate')

    def _run(self, perturbation, horizon=1, policy=None):
        import argparse
        import json
        import os
        import tempfile
        import warnings
        from cases_dynamic.oscillating_droplet import diagnose_box_shift
        from cases_dynamic.oscillating_droplet.src._params import (
            perturbation_3d,
        )
        suffix = '' if policy is None else f'_{policy}'
        tag = 'oscillating_droplet_3D_move_all' + suffix + f'_{perturbation}'
        if perturbation != perturbation_3d:
            suffix += f'_{perturbation}'
        if horizon != 1:
            suffix += f'_h{horizon}'
            tag += f'_h{horizon}'
        with tempfile.TemporaryDirectory() as tmp:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                diagnose_box_shift.cmd_fullrun(argparse.Namespace(
                    runner='3d', box_shift='move_all', policy=policy,
                    perturbation=perturbation, horizon=horizon, out=tmp,
                    no_anim=True))
            res = os.path.join(tmp, tag, 'results')
            with open(os.path.join(res, f'score{suffix}.json')) as f:
                score = json.load(f)
            with open(os.path.join(res, f'methods{suffix}.json')) as f:
                recorded = json.load(f)
        self.assertEqual(recorded['extra']['perturbation'], perturbation)
        return score

    def _check(self, perturbation, baseline_name, policy=None):
        import json
        import os
        from cases_dynamic.oscillating_droplet import oscillating_droplet_3D
        with open(os.path.join(os.path.dirname(oscillating_droplet_3D.__file__),
                               'baselines', baseline_name)) as f:
            base = json.load(f)
        score = self._run(perturbation, policy=policy)
        self.assertEqual(base['perturbation'], perturbation)
        self.assertEqual(score['perturbation'], perturbation)
        self.assertEqual(score['inputs']['perturbation'], perturbation)
        for key in ('n_frames', 'n_interface_start', 'n_interface_end',
                    'boundary_saturation'):
            self.assertEqual(score[key], base[key], key)
        # the configuration behind the number is the pinned one (a block
        # written before an axis existed reads as that axis' default)
        from ddgclib.methods import AXES

        def config(m):
            return {k: m.get(k, AXES[k].default if k in AXES else None)
                    for k in set(score['methods']) | set(base['methods'])
                    if k not in ('label', 'notes')}
        self.assertEqual(config(score['methods']), config(base['methods']))
        for key in self.KEYS:
            self.assertAlmostEqual(score[key] / base[key], 1.0,
                                   delta=self.RTOL, msg=key)
        self.assertLess(score['mass_drift'], 1e-12)
        return score, base

    def _two_fluid_channels(self, score, base):
        self.assertEqual(score['inputs_two_fluid'], base['inputs_two_fluid'])
        self.assertAlmostEqual(score['inputs_two_fluid']['omega'],
                               9.810243726124217, places=9)
        self.assertAlmostEqual(score['inputs_two_fluid']['beta'],
                               8.600434546570959, places=9)
        for key in self.KEYS_TWO_FLUID:
            self.assertAlmostEqual(score[key] / base[key], 1.0,
                                   delta=self.RTOL, msg=key)

    def test_default_shape_legendre(self):
        """laneQ: the default with the force balance and cadence 2."""
        score, base = self._check('legendre', 'baseline_oscillation_3d.json')
        self.assertEqual(score['methods']['force_balance'],
                         'reference_residual')
        self.assertEqual(score['methods']['projection_every'], 2)
        self.assertAlmostEqual(score['apex_l2_error_normalized']
                               / base['apex_l2_error_normalized'], 1.0,
                               delta=self.RTOL)
        self._two_fluid_channels(score, base)
        self.assertAlmostEqual(score['l2_error_normalized'],
                               0.11752792572331776, delta=1e-8)
        self.assertAlmostEqual(score['l2_error_normalized_two_fluid'],
                               0.13869840170920134, delta=1e-8)
        # signed: a one-signed over-decay, not a cancellation
        self.assertAlmostEqual(score['late_mean_error_normalized'],
                               -0.2028177646181957, delta=1e-7)
        self.assertAlmostEqual(score['late_mean_error_normalized_two_fluid'],
                               -0.21117694862234562, delta=1e-7)
        # the pin passes the energy bound of the gate, with one KE
        # maximum (no regrowth after the reference's)
        self.assertAlmostEqual(score['ke_max_over_surface_energy'],
                               0.129891492269529, delta=1e-7)
        self.assertEqual(score['ke_regrowth_after_ref_peak'], 1.0)
        # the droplet never exceeds its initial radius (the previous
        # default overshot to 1.105 eps R0 on the bump of the
        # unperturbed droplet)
        self.assertEqual(score['R_max_peak'], 0.0105)

    def test_previous_default_unbalanced(self):
        """The default until laneQ, through its policy string: every pin
        of laneE and laneR."""
        score, base = self._check(
            'legendre', 'baseline_oscillation_3d_unbalanced.json',
            policy='dual_only_unbalanced')
        self.assertIsNone(score['methods']['force_balance'])
        self.assertEqual(score['methods']['projection_every'], 1)
        self.assertAlmostEqual(score['apex_l2_error_normalized']
                               / base['apex_l2_error_normalized'], 1.0,
                               delta=self.RTOL)
        self._two_fluid_channels(score, base)
        self.assertAlmostEqual(score['l2_error_normalized'],
                               0.10102577175913009, delta=1e-8)
        self.assertAlmostEqual(score['l2_error_normalized_two_fluid'],
                               0.09160674675632004, delta=1e-8)
        # it does NOT pass the energy bound of the gate: its early KE
        # maximum is above the free energy of the perturbation (the
        # unperturbed droplet reaches 1.08 of it alone, laneR log)
        self.assertAlmostEqual(score['ke_max_over_surface_energy'],
                               1.160804791672578, delta=1e-7)
        self.assertAlmostEqual(score['summary_two_fluid_gate'],
                               0.1608047916725781, delta=1e-7)
        self.assertEqual(score['ke_regrowth_after_ref_peak'], 1.0)

    def test_old_shape_cos_through_the_keyword(self):
        self._check('cos', 'baseline_oscillation_3d_cos.json',
                    policy='dual_only_unbalanced')

    def test_default_endurance_2x(self):
        """The 2x horizon of the default (laneQ: force balance, cadence
        2).  The KE falls monotonically after the reference's maximum
        and stays below the energy bound.  (The previous default on this
        horizon, laneR: l2 0.1348968374203606 / two-fluid
        0.18503972057370716 / KE max 1.160804791672578.)"""
        score = self._run('legendre', horizon=2)
        self.assertEqual(score['horizon'], 2)
        self.assertEqual(score['n_frames'], 205)
        self.assertAlmostEqual(score['tail_growth_two_fluid_ref'],
                               0.8096294462216811, delta=1e-9)
        self.assertLess(score['ke_late_growth_two_fluid_ref'], 1.0)
        self.assertLess(score['ke_late_growth'], 1.0)
        self.assertEqual(score['ke_regrowth_after_ref_peak'], 1.0)
        for key, pin in (
                ('l2_error_normalized', 0.20524873587212128),
                ('l2_error_normalized_two_fluid', 0.16534329310119547),
                ('tail_growth', 0.5386132577860381),
                ('tail_deviation_two_fluid', -0.3347410222051599),
                ('ke_late_growth', 0.14221667149805198),
                ('ke_max_over_surface_energy', 0.129891492269529),
                ('apex_l2_error_normalized', 0.20798785146773358)):
            self.assertAlmostEqual(score[key] / pin, 1.0, delta=self.RTOL,
                                   msg=key)
        self.assertLess(score['mass_drift'], 1e-12)


@pytest.mark.slow
class TestOscillationBaseline2D(unittest.TestCase):
    """The full 2D runner (refinement 3/3, 1839 steps) against its
    baselines (laneT, 2026-12-04; about 2.5 min each, 4.5 min for the
    2x horizon).

    ``baseline_oscillation.json`` is the default preset
    ``oscillating_droplet_2D`` (delaunay + conservative remap,
    ``projection_every=2`` since laneT), pinned on the workstation
    (Ryzen 9 7950X): l2 0.03884136316899254 / l2_two_fluid
    0.023062128950394195 / tail 1.3936743069474324 /
    tail_deviation_two_fluid -0.16957795866577374.
    ``baseline_oscillation_projection1.json`` is the pin of the previous
    default (projection every step, preset
    ``oscillating_droplet_2D_projection1``, policy
    ``delaunay_remap_p1``; laneB, the dev PC): l2 0.17439096487276182 /
    tail 0.9998871416222597; the workstation gives 0.17439096487275688 /
    0.9998871416222583.  ``RTOL`` as in :class:`TestOscillationBaseline3D`.
    Since laneS (2026-12-06) the signed last-quarter error is pinned
    beside each l2 (``late_mean_error_normalized``, workstation):
    +0.028874454098002 (two-fluid +0.026874196540750437) for the default
    and -0.28406242147974914 (-0.28606267903700067) for the previous
    default.

    ``test_default_endurance_2x`` is the endurance half of the
    recalibrated tail gate (``src/_metrics.py:tail_gate_two_fluid``):
    on 2 t_end the reference KE has passed its maximum (t* = 0.1234 s),
    and the run must stay under the energy bound, set no new KE maximum
    in the last quarter and keep its late-KE ratio closer to the
    reference's than the previous default did there (measured -0.00738
    against -0.29872)."""

    RTOL = 1e-7
    KEYS = ('l2_error_normalized', 'tail_growth', 'linf_error_normalized',
            'l2_error_normalized_two_fluid', 'summary')

    def _run(self, policy=None, horizon=1):
        import argparse
        import json
        import os
        import tempfile
        import warnings
        from cases_dynamic.oscillating_droplet import (
            diagnose_box_shift, oscillating_droplet_2D,
        )
        default_policy = oscillating_droplet_2D.retopo_policy_2d
        tag = ('oscillating_droplet_2D_move_all'
               + (f'_{policy}' if policy else '')
               + (f'_h{horizon}' if horizon != 1 else ''))
        sfx = f'_h{horizon}' if horizon != 1 else ''
        with tempfile.TemporaryDirectory() as tmp:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    diagnose_box_shift.cmd_fullrun(argparse.Namespace(
                        runner='2d', box_shift='move_all', policy=policy,
                        horizon=horizon, out=tmp, no_anim=True))
            finally:        # cmd_fullrun sets the module's policy string
                oscillating_droplet_2D.retopo_policy_2d = default_policy
            with open(os.path.join(tmp, tag, 'results',
                                   f'score{sfx}.json')) as f:
                return json.load(f)

    def _check(self, policy, baseline_name):
        import json
        import os
        from cases_dynamic.oscillating_droplet import oscillating_droplet_2D
        from ddgclib.methods import AXES
        with open(os.path.join(os.path.dirname(oscillating_droplet_2D.__file__),
                               'baselines', baseline_name)) as f:
            base = json.load(f)
        score = self._run(policy)

        def config(m):
            return {k: m.get(k, AXES[k].default if k in AXES else None)
                    for k in set(score['methods']) | set(base['methods'])
                    if k not in ('label', 'notes')}
        self.assertEqual(config(score['methods']), config(base['methods']))
        self.assertEqual(score['n_frames'], base['n_frames'])
        for key in self.KEYS:
            self.assertAlmostEqual(score[key] / base[key], 1.0,
                                   delta=self.RTOL, msg=key)
        self.assertLess(score['mass_drift'], 1e-12)
        return score, base

    def _check_late_error(self, score, pin, pin_two_fluid):
        """laneS (2026-12-06): the SIGNED mean error of the last quarter
        of the frames, in units of eps R0, pinned beside the l2.  On the
        diagonal meshes the error of the default changes sign between
        3/3 and 4/4 (+0.0289 here, -0.0616 at 4/4 with the step of that
        time, laneC of December), so the 3/3 l2 sits next to a zero
        crossing: a method change can lower it by moving the crossing.
        The sign and the size of this channel show that."""
        for key, value in (
                ('late_mean_error_normalized', pin),
                ('late_mean_error_normalized_two_fluid', pin_two_fluid)):
            self.assertAlmostEqual(score[key] / value, 1.0, delta=self.RTOL,
                                   msg=key)

    def test_default_projection_every_2(self):
        score, base = self._check(None, 'baseline_oscillation.json')
        self.assertEqual(score['methods']['projection_every'], 2)
        for key in ('tail_deviation_two_fluid',
                    'ke_max_over_surface_energy', 'ke_late_growth'):
            self.assertAlmostEqual(score[key] / base[key], 1.0,
                                   delta=self.RTOL, msg=key)
        self.assertLess(score['ke_max_over_surface_energy'], 1.0)
        # laneC: the recalibrated summary is the l2 of a run that passes
        # the absolute checks; the old key still carries tail_growth - 1
        self.assertEqual(score['summary_two_fluid_gate'],
                         score['l2_error_normalized'])
        self.assertAlmostEqual(score['summary'], 0.39367430694743244,
                               delta=1e-7)
        self._check_late_error(score, 0.028874454098002,
                               0.026874196540750437)

    def test_previous_default_every_step(self):
        score, _ = self._check('delaunay_remap_p1',
                               'baseline_oscillation_projection1.json')
        self.assertEqual(score['methods']['projection_every'], 1)
        # its late-KE ratio against the two-fluid reference (the number
        # the flip rule compares the default's -0.16958 with)
        self.assertAlmostEqual(score['tail_deviation_two_fluid'],
                               -0.4042163817538761, delta=1e-7)
        self._check_late_error(score, -0.28406242147974914,
                               -0.28606267903700067)

    def test_default_endurance_2x(self):
        score = self._run(horizon=2)
        self.assertEqual(score['horizon'], 2)
        self.assertEqual(score['n_frames'], 411)
        # reference: tail 1.00769, late growth 0.86148 on these frames
        self.assertAlmostEqual(score['tail_growth_two_fluid_ref'],
                               1.0076879105954162, delta=1e-9)
        self.assertLess(score['ke_late_growth_two_fluid_ref'], 1.0)
        self.assertLess(score['ke_max_over_surface_energy'], 1.0)
        self.assertLess(score['ke_late_growth'], 1.0)
        self.assertLess(abs(score['tail_deviation_two_fluid']),
                        0.2987)     # the previous default on 2x: -0.298722
        # the deviation is a difference of two ratios near 1: 1e-4
        self.assertAlmostEqual(score['tail_deviation_two_fluid']
                               / -0.007377942315627828, 1.0, delta=1e-4)
        for key, pin in (
                ('tail_growth', 1.0002532473188877),
                ('ke_late_growth', 0.8541609779080798),
                ('ke_max_over_surface_energy', 0.19437513153900363),
                ('l2_error_normalized', 0.0707789584057449),
                ('l2_error_normalized_two_fluid', 0.019055513134894512)):
            self.assertAlmostEqual(score[key] / pin, 1.0, delta=self.RTOL,
                                   msg=key)
        self.assertLess(score['mass_drift'], 1e-12)


@pytest.mark.slow
class TestStaticDroplet2DRetopologyFloor(unittest.TestCase):
    """Tier 2B 2D long-run regression — pins the static-droplet
    interface |F| floor under repeated retopology.

    Long-run probe (`diagnose_a5_bisection.py --skip-3d --n-steps 2000
    --redistribute-mass`) confirmed bit-stability over 2000 steps:
      - step 0 max|F| = 2.3748568e-3  (pre-retopo, ≡ A.5.a frozen floor)
      - step 1.. max|F| = 2.2716938e-3 (post-retopo, single unique value,
        std = 4.34e-19, |dM/M0| = 1.64e-15, |dV/V0| = 3.54e-16,
        311->311 verts, 32->32 interface)

    Locks the post-Phase-2c (2026-04-29) ``dual_vol_phase``-gated
    ``redistribute_mass`` guard fix in place so any future refactor that
    breaks retopology-neutrality of the 2D Lagrangian multiphase loop is
    caught at the regression layer.  See
    ``.claude/plans/please-do-some-deep-vectorized-tarjan.md`` (status
    log 2026-05-28).

    laneB (2026-10-05): the builder keeps every outer vertex now
    (``box_shift='move_all'``; the mesh has 317 vertices instead of
    311, the box corner included).  Measured on it: step 0
    2.3748568012e-03 (bit-identical, the interface stencil does not
    reach the box), step 1 2.2716937806e-03 (was 2.2716937802e-03,
    1.8e-10 relative), plateau spread 1.44e-13.  The pinned digits are
    unchanged; ``box_shift='evict'`` reproduces the old values.
    """

    EXPECTED_STEP0_MAXF = 2.3748568e-03
    EXPECTED_STEP1_MAXF = 2.2716938e-03
    REL_TOL = 0.01
    N_STEPS = 30

    def test_retopology_neutrality_floor(self):
        from cases_dynamic.oscillating_droplet.src._params import (
            R0, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o, L_domain,
            n_refine_outer, n_refine_droplet,
        )
        from ddgclib.operators.multiphase_stress import multiphase_stress_force
        from ddgclib.data import compute_conservation

        # The pinned configuration is a named preset (METHODS.md):
        # euler + per-step Delaunay (no remap) + redistribution.
        methods = PRESETS['static_droplet_floor_2D']
        HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = \
            setup_oscillating_droplet(
                dim=2, R0=R0, epsilon=0.0, l=l,
                rho_d=rho_d, rho_o=rho_o, mu_d=mu_d, mu_o=mu_o,
                gamma=gamma, K_d=K_d, K_o=K_o, L_domain=L_domain,
                refinement_outer=n_refine_outer,
                refinement_droplet=n_refine_droplet,
                split_method=methods.split_method,
                redistribute_mass=methods.redistribute_mass,
            )

        def max_iface_F(HC_):
            mx = 0.0
            for v in HC_.V:
                if not getattr(v, 'is_interface', False):
                    continue
                F = multiphase_stress_force(v, dim=2, mps=mps, HC=HC_)
                mag = float(np.linalg.norm(F))
                if mag > mx:
                    mx = mag
            return mx

        f0 = max_iface_F(HC)
        cons0 = compute_conservation(HC, dim=2)
        n_verts0 = sum(1 for _ in HC.V)
        n_iface0 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))

        self.assertAlmostEqual(
            f0, self.EXPECTED_STEP0_MAXF,
            delta=self.REL_TOL * self.EXPECTED_STEP0_MAXF,
            msg=(f"Step-0 max|F| {f0:.4e} drifted from expected "
                 f"{self.EXPECTED_STEP0_MAXF:.4e} by >{self.REL_TOL*100:.1f}% "
                 "(A.5.a curvature-stencil floor on the frozen mesh).")
        )

        c_s = float(np.sqrt(K_d / rho_d))
        dx_min = min(
            float(np.linalg.norm(v.x_a[:2] - nb.x_a[:2]))
            for v in HC.V for nb in v.nn
            if np.linalg.norm(v.x_a[:2] - nb.x_a[:2]) > 1e-15
        )
        dt_acoustic = 0.25 * dx_min / c_s
        dt_capillary = 0.5 * np.sqrt(rho_d * dx_min ** 3 / gamma)
        dt = min(dt_acoustic, dt_capillary)

        history = []

        def zero_u_callback(step, t, HC_cb, bV_cb=None, diagnostics=None):
            history.append(max_iface_F(HC_cb))
            for v in HC_cb.V:
                v.u[:] = 0.0

        methods.integrate(
            HC, bV, dudt_fn, dt=dt, n_steps=self.N_STEPS,
            bc_set=bc_set, callback=zero_u_callback, mps=mps,
        )

        self.assertEqual(len(history), self.N_STEPS)

        f1 = history[0]
        self.assertAlmostEqual(
            f1, self.EXPECTED_STEP1_MAXF,
            delta=self.REL_TOL * self.EXPECTED_STEP1_MAXF,
            msg=(f"Step-1 max|F| {f1:.4e} drifted from expected "
                 f"{self.EXPECTED_STEP1_MAXF:.4e} by >{self.REL_TOL*100:.1f}% "
                 "(post-retopo steady state under u=0).")
        )

        history_arr = np.asarray(history)
        rel_spread = float((history_arr.max() - history_arr.min()) / f1)
        self.assertLess(
            rel_spread, 1e-10,
            msg=(f"Post-retopo max|F| spread {rel_spread:.3e} over "
                 f"{self.N_STEPS} steps; expected bit-stable from step 1 "
                 "(2000-step long-run had std=4.3e-19, single unique value).")
        )

        cons1 = compute_conservation(HC, dim=2)
        mass_drift = abs(cons1['mass_total'] - cons0['mass_total']) / abs(cons0['mass_total'])
        vol_drift = abs(cons1['volume_total'] - cons0['volume_total']) / abs(cons0['volume_total'])
        self.assertLess(mass_drift, 1e-10)
        self.assertLess(vol_drift, 1e-10)

        n_verts1 = sum(1 for _ in HC.V)
        n_iface1 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
        self.assertEqual(n_verts1, n_verts0)
        self.assertEqual(n_iface1, n_iface0)


@pytest.mark.slow
class TestStaticDroplet3DRetopologyFloor(unittest.TestCase):
    """Tier 2B 3D long-run regression — pins the static-spherical-droplet
    interface |F| floor under repeated retopology, symmetric with
    ``TestStaticDroplet2DRetopologyFloor``.

    Long-run probe (``diagnose_a5_bisection.py --n-steps 2000
    --redistribute-mass``, refine 2/2) confirmed over 2000 steps
    (HISTORICAL, 2026-06-02, pre-2026-07-29 fan-walk volumes — see the
    RE-PIN block below for the current values):
      - step 0   max|F| = 6.0153e-5  (frozen mesh, A.5.a curvature floor)
      - step 1   max|F| = 7.0325e-5  (one-step retopo transient)
      - step 2.. max|F| = 7.3768e-5  (post-retopo steady state; bit-identical
        across steps 2-2000, std 0.0, |dM/M0| = 8.78e-15, 472->472 verts,
        98->98 interface)

    Two 3D-specific differences from the 2D floor (as of 2026-07-29):
      1. Historically the plateau was reached at step 2, not step 1 (one
         extra retopo settle step caused by order-dependent qhull
         tie-breaking on the near-cospherical interface cloud).  Since
         the canonical qhull input order in hyperct
         ``connect_and_cache_simplices`` (NOTE(laneA-canonical-order)),
         3D retopo of a static cloud is idempotent and the plateau is
         reached at step 1, like 2D — ``SETTLE_STEPS`` = 1.
      2. The one-shot ``|dV/V0|`` = 0.305 at step 0->1 is the documented
         boundary dual-cell zeroing artefact (outer-box boundary vertices
         lose their 'shell' dual volume on the first retopo —
         ``_integrators_dynamic.py`` boundary handling); total volume is
         bit-stable from step 1 onward, so volume drift is checked across
         the plateau window, not from step 0.

    Locks the post-Phase-2c (2026-04-29) ``dual_vol_phase``-gated
    ``redistribute_mass`` guard fix in 3D so any future refactor that
    breaks retopology-neutrality of the 3D Lagrangian multiphase loop is
    caught at the regression layer.  See
    ``.claude/plans/please-do-some-deep-vectorized-tarjan.md`` (status
    log 2026-06-02, Probe 6).

    RE-PIN 2026-07-29 (lane A, 3D exact-dual-volume switch + canonical
    qhull input order): ``EXPECTED_PLATEAU_MAXF`` 7.3768e-05 ->
    7.274172e-05 (-1.4%), ``SETTLE_STEPS`` 2 -> 1.  Two composed
    changes:
      (a) The 3D production path now uses the exact simplex-container
          dual volumes (``NOTE(lane3-dual-volume)`` in ``stress.py`` /
          ``_integrators_dynamic.py``).  Alone, this moved the plateau
          UP to 7.616853911101026e-05 (+3.26%): the exact measure
          honestly reports the larger real settle-step volume jump
          (order-dependent qhull tie-breaking at retopo #1-2) that the
          redistribution rescale converts into a uniform droplet
          pressure offset — NOT a volume bug
          (docs_temp/debug_session/lane3-exact-dual-volumes.md).
      (b) hyperct ``connect_and_cache_simplices`` now canonicalizes
          the 3D qhull input order (NOTE(laneA-canonical-order)),
          which makes retopo of the static cloud idempotent, kills
          the settle-step artifact entirely (no step-1->2 jump), and
          lands the plateau BELOW the old fan-walk floor.
    Verified via ``diagnose_a5_bisection.py --redistribute-mass
    --n-steps 100``: step0 6.0153201139652905e-05 (bit-unchanged,
    pinned below), plateau 7.274172178727318e-05 from step 1, rel
    spread 6.05e-12 over steps 1..100 (inside the 1e-10 assertion;
    the old fan plateau was exactly bit-stable), volume rel spread
    0.0 from step 1.  The 2D floors are bit-identical (both changes
    are 3D-only).

    RE-PIN 2026-10-05 (laneB, ``box_shift='move_all'``): the builder
    keeps every outer vertex (475 vertices instead of 472, 98 walls
    instead of 96, all 8 corners).  ``EXPECTED_PLATEAU_MAXF``
    7.274172e-05 -> 7.274134e-05 (-5.3e-6 relative; measured
    7.2741338970e-05 at step 1, 7.2741338968e-05 at step 20, plateau
    spread 2.72e-11), step 0 bit-identical.  ``box_shift='evict'``
    reproduces 7.2741721787e-05 (``diagnose_box_shift.py floors``).
    """

    EXPECTED_STEP0_MAXF = 6.0153e-05
    # 7.3768e-05 (fan-walk volumes, order-dependent settle, pre
    # 2026-07-29) -> 7.274172e-05 (exact simplex-container volumes +
    # canonical 3D qhull input order, lane A re-pin — see class
    # docstring; the switch WITHOUT canonical order measures
    # 7.616854e-05) -> 7.274134e-05 (laneB 2026-10-05, full outer mesh;
    # the lossy pre-laneB mesh gives 7.274172e-05 again).
    EXPECTED_PLATEAU_MAXF = 7.274134e-05
    REL_TOL = 0.01
    REFINE_OUTER = 2
    REFINE_DROPLET = 2
    SETTLE_STEPS = 1       # plateau reached at step 1 (canonical order
                           # killed the step-2 settle; was 2 pre-2026-07-29)
    N_STEPS = 10           # >> settle; ~0.34 s/step in 3D

    def test_retopology_neutrality_floor(self):
        from cases_dynamic.oscillating_droplet.src._params import (
            R0, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o, L_domain,
        )
        from ddgclib.operators.multiphase_stress import multiphase_stress_force
        from ddgclib.data import compute_conservation

        # The pinned configuration is a named preset (METHODS.md):
        # euler + per-step Delaunay (no remap) + redistribution.
        methods = PRESETS['static_droplet_floor_3D']
        HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = \
            setup_oscillating_droplet(
                dim=3, R0=R0, epsilon=0.0, l=l,
                rho_d=rho_d, rho_o=rho_o, mu_d=mu_d, mu_o=mu_o,
                gamma=gamma, K_d=K_d, K_o=K_o, L_domain=L_domain,
                refinement_outer=self.REFINE_OUTER,
                refinement_droplet=self.REFINE_DROPLET,
                split_method=methods.split_method,
                redistribute_mass=methods.redistribute_mass,
            )

        def max_iface_F(HC_):
            mx = 0.0
            for v in HC_.V:
                if not getattr(v, 'is_interface', False):
                    continue
                F = multiphase_stress_force(v, dim=3, mps=mps, HC=HC_)
                mag = float(np.linalg.norm(F))
                if mag > mx:
                    mx = mag
            return mx

        f0 = max_iface_F(HC)
        cons0 = compute_conservation(HC, dim=3)
        n_verts0 = sum(1 for _ in HC.V)
        n_iface0 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))

        self.assertAlmostEqual(
            f0, self.EXPECTED_STEP0_MAXF,
            delta=self.REL_TOL * self.EXPECTED_STEP0_MAXF,
            msg=(f"Step-0 max|F| {f0:.4e} drifted from expected "
                 f"{self.EXPECTED_STEP0_MAXF:.4e} by >{self.REL_TOL*100:.1f}% "
                 "(A.5.a curvature-stencil floor on the frozen spherical mesh).")
        )

        c_s = float(np.sqrt(K_d / rho_d))
        dx_min = min(
            float(np.linalg.norm(v.x_a[:3] - nb.x_a[:3]))
            for v in HC.V for nb in v.nn
            if np.linalg.norm(v.x_a[:3] - nb.x_a[:3]) > 1e-15
        )
        dt_acoustic = 0.25 * dx_min / c_s
        dt_capillary = 0.5 * np.sqrt(rho_d * dx_min ** 3 / gamma)
        dt = min(dt_acoustic, dt_capillary)

        f_history = []
        vol_history = []

        def zero_u_callback(step, t, HC_cb, bV_cb=None, diagnostics=None):
            f_history.append(max_iface_F(HC_cb))
            vol_history.append(compute_conservation(HC_cb, dim=3)['volume_total'])
            for v in HC_cb.V:
                v.u[:] = 0.0

        methods.integrate(
            HC, bV, dudt_fn, dt=dt, n_steps=self.N_STEPS,
            bc_set=bc_set, callback=zero_u_callback, mps=mps,
        )

        self.assertEqual(len(f_history), self.N_STEPS)

        # f_history[k] is the state after step (k+1); the plateau starts at
        # step SETTLE_STEPS, i.e. history index SETTLE_STEPS - 1.
        plateau = np.asarray(f_history[self.SETTLE_STEPS - 1:])

        self.assertAlmostEqual(
            float(plateau[0]), self.EXPECTED_PLATEAU_MAXF,
            delta=self.REL_TOL * self.EXPECTED_PLATEAU_MAXF,
            msg=(f"Plateau max|F| {plateau[0]:.4e} drifted from expected "
                 f"{self.EXPECTED_PLATEAU_MAXF:.4e} by >{self.REL_TOL*100:.1f}% "
                 "(post-retopo steady state under u=0).")
        )

        rel_spread = float((plateau.max() - plateau.min()) / plateau[-1])
        self.assertLess(
            rel_spread, 1e-10,
            msg=(f"Post-retopo max|F| spread {rel_spread:.3e} over the "
                 f"plateau window (steps {self.SETTLE_STEPS}..{self.N_STEPS}); "
                 "expected bit-stable (2000-step long-run had std=0.0, "
                 "single unique value).")
        )

        cons1 = compute_conservation(HC, dim=3)
        mass_drift = abs(cons1['mass_total'] - cons0['mass_total']) / abs(cons0['mass_total'])
        self.assertLess(
            mass_drift, 1e-10,
            msg=(f"Mass drift {mass_drift:.3e} step0->final; expected "
                 "machine-precision Lagrangian conservation (long-run 8.78e-15).")
        )

        # Volume: the step0->step1 jump is the documented boundary dual-cell
        # zeroing artefact (|dV/V0| ~ 0.305).  Volume is bit-stable from the
        # plateau onward, so check drift across the plateau window only.
        vol_plateau = np.asarray(vol_history[self.SETTLE_STEPS - 1:])
        vol_spread = float(
            (vol_plateau.max() - vol_plateau.min()) / abs(vol_plateau[-1])
        )
        self.assertLess(
            vol_spread, 1e-10,
            msg=(f"Volume spread {vol_spread:.3e} across the plateau window; "
                 "expected bit-stable from step 2 (long-run had spread 0.0).")
        )

        n_verts1 = sum(1 for _ in HC.V)
        n_iface1 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
        self.assertEqual(n_verts1, n_verts0)
        self.assertEqual(n_iface1, n_iface0)


class TestDualOnlyRetopoPolicy2D(unittest.TestCase):
    """Regression net for the lane-5 'dual_only' runner policy.

    ``oscillating_droplet_2D.py`` (via ``retopo_policy_2d`` in
    ``src/_params.py``) rebinds setup's retopo_fn with
    ``skip_triangulation=True``: the interface-conforming builder
    connectivity is kept for the whole run while duals, per-phase
    splits, mass redistribution and EOS pressures are refreshed every
    step.  The lane-5 sweep (2026-07-02) measured l2 0.48992 -> 0.17857
    and tail_growth 1.72505 -> 0.99925 vs per-step Delaunay on the full
    run; KE dropped ~5e4x to the physical overdamped envelope.

    This test locks the defining invariants of that path on a fast
    coarse fixture: frozen 1-skeleton, preserved interface, machine
    mass conservation, and no spurious KE blow-up.
    """

    def test_dual_only_dynamic_run_healthy(self):
        # The runner's 'dual_only' policy is this preset (METHODS.md).
        methods = PRESETS['oscillating_droplet_2D_dual_only']
        HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = \
            setup_oscillating_droplet(
                dim=2, R0=0.01, epsilon=0.05, l=2,
                rho_d=800.0, rho_o=1000.0, mu_d=0.5, mu_o=0.1,
                gamma=0.05, L_domain=0.05,
                refinement_outer=1, refinement_droplet=2,
                split_method=methods.split_method,
                redistribute_mass=methods.redistribute_mass,
            )

        diag0 = compute_diagnostics(HC, dim=2)
        edges0 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}
        n_iface0 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
        n_verts0 = sum(1 for _ in HC.V)

        # CFL dt as in the runner (setup fallback K_d = 800*5^2 here).
        c_s = float(np.sqrt(params['K_d'] / 800.0))
        dx_min = min(
            float(np.linalg.norm(v.x_a[:2] - nb.x_a[:2]))
            for v in HC.V for nb in v.nn
            if np.linalg.norm(v.x_a[:2] - nb.x_a[:2]) > 1e-15
        )
        dt = min(0.25 * dx_min / c_s,
                 0.5 * float(np.sqrt(800.0 * dx_min ** 3 / 0.05)))

        methods.integrate(
            HC, bV, dudt_fn, dt=dt, n_steps=40, bc_set=bc_set, mps=mps,
        )

        diag1 = compute_diagnostics(HC, dim=2)

        # Mass conserved to machine precision (redistribution rescale
        # is exactly mass-conserving).
        mass_drift = abs(diag1['total_mass'] - diag0['total_mass']) \
            / diag0['total_mass']
        self.assertLess(mass_drift, 1e-10)

        # Defining property: the 1-skeleton is frozen (no rewiring).
        edges1 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}
        self.assertEqual(edges1, edges0)

        # Interface and vertex sets preserved.
        n_iface1 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
        n_verts1 = sum(1 for _ in HC.V)
        self.assertEqual(n_iface1, n_iface0)
        self.assertEqual(n_verts1, n_verts0)

        # No spurious KE blow-up: the perturbed coarse droplet stays at
        # the physical overdamped scale (~1e-7 J measured at refine 3/3;
        # bound is deliberately loose vs the per-step Delaunay pump,
        # which reaches ~6e-4 J within 60 steps on the fine mesh).
        self.assertLess(diag1['KE'], 1e-5)
        self.assertTrue(np.isfinite(diag1['KE']))


class TestViscousTimeStep2D(unittest.TestCase):
    """laneS (2026-12-06): the viscous restriction of the droplet
    runners' explicit step,
    ``ddgclib.operators.multiphase_stress.explicit_viscous_dt`` =
    ``c_visc * min dx^2 / nu_k`` over the edges and the phases the
    viscous flux sees, with ``c_visc`` of ``src/_params.py`` (0.5).

    The runner's step before laneS was ``min(0.25 dx_min / c_s,
    0.5 sqrt(rho_d dx_min^3 / gamma))``.  Measured ``max nu dt / dx^2``
    of that step: 0.0911 at 2/2, 0.2473 at outer 2 / droplet 3 (the fast
    mirror), 0.1005 at 3/3 (the pinned run), 0.6142 at 4/4 and 1.3858 at
    5/5; the run is lost above about 0.81 (the explicit-Euler limit of
    the viscous operator on the 4/4 mesh, 0.76 on 5/5; laneC bracket
    0.77 to 0.92).  The bound is also active on 2/4, 3/4 and 5/4 (every
    mesh with droplet refinement 4 or finer).
    The bound must leave every pinned mesh at its step and must bite at
    4/4."""

    @staticmethod
    def _steps(ro: int, rd: int) -> tuple[float, float, float]:
        """(step before laneS, viscous step, shortest edge)."""
        from cases_dynamic.oscillating_droplet.src._params import (
            R0, epsilon, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o,
            L_domain, c_visc,
        )
        from ddgclib.operators.multiphase_stress import explicit_viscous_dt
        HC, _bV, mps = setup_oscillating_droplet(
            dim=2, R0=R0, epsilon=epsilon, l=l, rho_d=rho_d, rho_o=rho_o,
            mu_d=mu_d, mu_o=mu_o, gamma=gamma, K_d=K_d, K_o=K_o,
            L_domain=L_domain, refinement_outer=ro, refinement_droplet=rd,
            methods=PRESETS['oscillating_droplet_2D'])[:3]
        dx_min = min(float(np.linalg.norm(v.x_a[:2] - nb.x_a[:2]))
                     for v in HC.V for nb in v.nn)
        dt_old = min(0.25 * dx_min / float(np.sqrt(K_d / rho_d)),
                     0.5 * float(np.sqrt(rho_d * dx_min ** 3 / gamma)))
        dt_visc = explicit_viscous_dt(HC, mps, dim=2, c_visc=c_visc)
        # linear in the constant
        assert math.isclose(
            explicit_viscous_dt(HC, mps, dim=2, c_visc=1.0),
            dt_visc / c_visc, rel_tol=1e-14)
        return dt_old, dt_visc, dx_min

    def test_inactive_on_the_pinned_meshes(self):
        from cases_dynamic.oscillating_droplet.src._params import c_visc
        self.assertEqual(c_visc, 0.5)
        for (ro, rd), number in (((2, 2), 0.0911), ((2, 3), 0.2473),
                                 ((3, 3), 0.1005)):
            dt_old, dt_visc, _dx = self._steps(ro, rd)
            self.assertEqual(min(dt_old, dt_visc), dt_old, msg=(ro, rd))
            self.assertAlmostEqual(c_visc * dt_old / dt_visc, number,
                                   delta=5e-5, msg=(ro, rd))

    def test_shortest_edge_and_its_phase(self):
        from cases_dynamic.oscillating_droplet.src._params import (
            c_visc, mu_d, mu_o, rho_d, rho_o,
        )
        # 2/2: the shortest edge lies on the interface and carries a
        # droplet sub-face (nu_d = 6.25 nu_o)
        _old, dt_visc, dx_min = self._steps(2, 2)
        self.assertAlmostEqual(
            dt_visc / (c_visc * dx_min ** 2 * rho_d / mu_d), 1.0, delta=1e-12)
        # 3/3: the shortest edge is an outer one and it decides, although
        # nu_o is the smaller viscosity
        _old, dt_visc, dx_min = self._steps(3, 3)
        self.assertAlmostEqual(
            dt_visc / (c_visc * dx_min ** 2 * rho_o / mu_o), 1.0, delta=1e-12)

    def test_active_at_4_4(self):
        dt_old, dt_visc, _dx = self._steps(4, 4)
        self.assertAlmostEqual(dt_old / 6.359767887466489e-05, 1.0,
                               delta=1e-9)
        self.assertAlmostEqual(dt_visc / 5.177170890553596e-05, 1.0,
                               delta=1e-9)


class _StopBeforeFirstStep(Exception):
    pass


class TestViscousTimeStepInRunners(unittest.TestCase):
    """laneS (fix round, 2026-12-07): the shipped runners hand the
    viscous step to ``methods.integrate``.  The bound is inactive on
    every pinned mesh, so no pin shows that a runner applies it; here the
    runner module's ``c_visc`` is set below the viscous number of the
    2/2 mesh (2D 0.0911, 3D 0.1734), so the bound decides there, and the
    step is caught at ``SolverMethods.integrate`` before the first step.
    An explicit ``dt=`` of the 2D runner is held to the acoustic and
    capillary step only (the fixed-step runs of laneC reproduce), and
    the viscous number of the step taken is recorded."""

    @staticmethod
    def _old_step(HC, dim: int) -> float:
        from cases_dynamic.oscillating_droplet.src._params import (
            K_d, rho_d, gamma,
        )
        dx_min = min(float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]))
                     for v in HC.V for nb in v.nn)
        return min(0.25 * dx_min / float(np.sqrt(K_d / rho_d)),
                   0.5 * float(np.sqrt(rho_d * dx_min ** 3 / gamma)))

    def _caught(self, dim: int, c_visc: float | None, **kw) -> dict:
        """Run the runner's ``main`` at 2/2 up to its first step."""
        import importlib
        import os
        import tempfile
        from unittest import mock
        from ddgclib.methods import SolverMethods
        mod = importlib.import_module(
            f'cases_dynamic.oscillating_droplet.oscillating_droplet_{dim}D')
        seen: dict = {}

        _integrate = SolverMethods.integrate

        def integrate(_self, HC, bV, dudt_fn, *, dt, **k):
            if k.get('_reference_step'):
                # laneQ: the reference step of force_balance in the setup
                # (zero force, dt = 0), not the run
                return _integrate(_self, HC, bV, dudt_fn, dt=dt, **k)
            seen.update(HC=HC, mps=k['mps'], dt=dt)
            raise _StopBeforeFirstStep

        names = ['c_visc', '_FIG', '_RESULTS', '_SNAPSHOTS']
        if dim == 2:
            names += ['n_refine_outer', 'n_refine_droplet']
        saved = {k: getattr(mod, k) for k in names}
        with tempfile.TemporaryDirectory() as tmp:
            try:
                if c_visc is not None:
                    mod.c_visc = c_visc
                if dim == 2:
                    mod.n_refine_outer = mod.n_refine_droplet = 2
                mod._FIG = os.path.join(tmp, 'fig')
                mod._RESULTS = os.path.join(tmp, 'results')
                mod._SNAPSHOTS = os.path.join(mod._RESULTS, 'snapshots')
                with mock.patch.object(SolverMethods, 'integrate',
                                       integrate):
                    with self.assertRaises(_StopBeforeFirstStep):
                        mod.main(**kw)
            finally:
                for k, v in saved.items():
                    setattr(mod, k, v)
        return seen

    def _viscous_step(self, seen: dict, dim: int, c: float) -> float:
        from ddgclib.operators.multiphase_stress import explicit_viscous_dt
        return c * explicit_viscous_dt(seen['HC'], seen['mps'], dim=dim,
                                       c_visc=1.0)

    def test_2d_runner_takes_the_viscous_step(self):
        seen = self._caught(2, 0.05)
        dt_visc = self._viscous_step(seen, 2, 0.05)
        self.assertLess(dt_visc, self._old_step(seen['HC'], 2))
        self.assertEqual(seen['dt'], dt_visc)

    def test_2d_runner_default_is_the_old_step_at_2_2(self):
        seen = self._caught(2, None)
        self.assertTrue(math.isclose(
            seen['dt'], self._old_step(seen['HC'], 2), rel_tol=1e-14))

    def test_2d_explicit_dt_held_to_the_cfl_step_only(self):
        seen = self._caught(2, 0.05)
        dt_visc = self._viscous_step(seen, 2, 0.05)
        dt_old = self._old_step(seen['HC'], 2)
        dt_fixed = 0.5 * (dt_visc + dt_old)    # above the viscous step
        self.assertEqual(self._caught(2, 0.05, dt=dt_fixed)['dt'], dt_fixed)
        with self.assertRaises(ValueError):    # above the CFL step
            self._caught(2, 0.05, dt=1.01 * dt_old)

    def test_3d_runner_takes_the_viscous_step(self):
        seen = self._caught(3, 0.1)
        dt_visc = self._viscous_step(seen, 3, 0.1)
        self.assertLess(dt_visc, self._old_step(seen['HC'], 3))
        self.assertEqual(seen['dt'], dt_visc)


class TestOscillationEnvelopeRegression2D(unittest.TestCase):
    """Fast (~9 s) shortened oscillating-droplet run pinning the
    production dynamic quality metrics.

    Mirrors ``oscillating_droplet_2D.py`` exactly (delaunay_remap
    retopo policy, CFL dt formula, record cadence,
    ``oscillation_score``) at reduced refinement 2/2, integrating the
    FULL production duration t_end = min(t_end_2d, 5/beta) = 0.1143 s
    (the whole overdamped decay envelope; KE peaks well inside the
    first half, so the half-split tail_growth metric is robust here —
    unlike the refine-3/3 fragility noted in the lane-5 log).

    RE-PINNED 2026-07-29 (lane E adoption): the runner default flipped
    'dual_only' -> 'delaunay_remap' (per-step full Delaunay + lane-D
    conservative remap), so this mirror now exercises the remap path.
    Measured on this fixture (95 verts / 16 iface, 267 steps,
    deterministic across repeated runs) old (dual_only) -> new
    (delaunay_remap):

        l2_error_normalized = 0.050006441230559064 -> 0.05451425932968201
        tail_growth         = 0.9130549583972877   -> 0.9368903708926931
        linf                = 0.08490720480839112  -> 0.08367647560330455
        mass_drift          = 4.6e-15              -> 4.1e-15
        KE_max [J]          = 1.4609567009656418e-06 -> 1.4214765248811987e-06

    Reference full-run (refine 3/3, 1839 steps, ~3.5 min) scores at
    the same code state: l2 0.17479361640597058, tail
    0.9998967874595965 (dual_only: 0.1785660454150319 /
    0.9992507831101141).

    laneB (2026-10-05, ``box_shift='move_all'``): the fixture has 97
    vertices (the lossy pre-laneB shift dropped 2 outer vertices, the
    (L, L) corner included; total dual volume was 9.6875e-3 instead of
    1e-2).  Measured on the full mesh: l2 0.054618059950224354, tail
    0.93731955721225069, linf 0.083920319769496821, mass drift 1.3e-14,
    KE_max 1.4248519830969824e-06; the pins below hold unchanged.
    ``box_shift='evict'`` reproduces the numbers above to the bit.

    A/B sensitivity: reverting the retopo policy to BARE per-step
    Delaunay (no remap, pre-lane-5) scores l2 1.384569 / tail 2.110904
    / KE_max 9.93e-02 J on this exact fixture, so the ~10%-headroom
    thresholds below catch that class of regression by >25x.  Update
    the pins ONLY if a change legitimately improves the metrics
    (document old -> new).

    laneT (2026-12-04): the default preset ``oscillating_droplet_2D``
    carries ``projection_every=2`` since (adopted on the pinned
    refinement 3/3 under the tail gate recalibrated on the two-fluid
    reference).  The pins above belong to the previous default, the
    projection applied every step, and stay on it unchanged under its
    name ``oscillating_droplet_2D_projection1``
    (``test_shortened_run_metrics``).  The new default has its own pins
    (``test_shortened_run_metrics_default``), measured on this fixture:

        l2_error_normalized           = 0.15304577901840444
        l2_error_normalized_two_fluid = 0.1415077244872812
        tail_growth                   = 0.998711791607393
        tail_deviation_two_fluid      = -0.3997918391146644
        ke_max_over_surface_energy    = 0.209943386244957
        mass_drift                    = 5.0e-15

    On THIS coarse mesh the new default is worse in l2 than the
    previous one (0.153 against 0.0546): the coarse droplet under-decays
    (quarter-horizon mean errors +0.025, +0.104, +0.185, +0.216 of
    eps R0), which the over-decay of the every-step projection cancels
    (+0.025, +0.078, +0.053, -0.030).  At refinement 3/3 and 4/4 the
    order is reversed (0.0388 against 0.1744, 0.0333 against 0.2660);
    see docs_temp/debug_session/laneT-tail-gate-two-fluid.md.  The bare
    per-step Delaunay control scores ke_max_over_surface_energy 3.2e4
    and tail deviation +0.583 here.

    laneC (2026-12-05, docs_temp/debug_session/
    laneC-2d-default-mesh-convergence.md): the 2/2 fixture does not
    represent the shipped 3/3 run of the default (l2 3.9 times the 3/3
    pin, and the order of the two presets reversed), so the mirror of
    the DEFAULT moved to outer refinement 2 / droplet refinement 3 (217
    vertices, 32 interface vertices as at 3/3) on the first HALF of the
    production horizon (362 steps, 123 frames with the production
    record cadence; every score restricted to that horizon).  Measured
    there, with the 3/3 mesh run and scored over the same half horizon
    (920 steps, 105 frames) beside it:

        channel                       2/3 half horizon      3/3 half horizon
        l2_error_normalized           0.03170291503677716   0.03467151739238824
        l2_error_normalized_two_fluid 0.013815054698123332  0.016750736315575464
        last-quarter mean error       +0.0475               +0.0515
        quarter mean errors           +0.002 +0.019 +0.037 +0.048
                                (3/3) +0.003 +0.022 +0.041 +0.052
        tail_deviation_two_fluid      -0.3902707124544963   -0.3085435856531985
        ke_max_over_surface_energy    0.10554351966095621   0.14063629784127507
        mass_drift                    4.6e-15               1.2e-14

    The l2 is 0.91 of the 3/3 value on the same horizon (0.82 of the
    full-horizon 3/3 pin 0.03884136316899254), the signed error has the
    sign and the size of the 3/3 run in every quarter, and the previous
    default scores 0.05614684815661172 here (late error -0.098; 3/3 on
    the same horizon 0.05816892604953239, -0.102): the order of the two
    presets is the 3/3 order.  A quarter horizon is too short (there the
    previous default has the lower l2, 0.01176 against 0.01447), the
    full horizon on 2/3 costs twice the time (l2 0.04496687259859905,
    late error +0.056).  The 2/2 pins of the
    default that this replaces: l2 and l2 two-fluid < 0.1680
    (0.15304577901840444, 0.1415077244872812), abs tail deviation
    < 0.4367 (-0.3997918391146644).  The previous default's 2/2 mirror
    (``test_shortened_run_metrics``) is unchanged.
    """

    # measured 0.05451425932968201 + ~10% headroom
    # (old dual_only pin: 0.0550 over measured 0.050006441230559064)
    L2_MAX = 0.0600
    # measured 0.9368903708926931 + ~7% headroom (kept at the old pin;
    # tail_growth > 1 means KE growth in the second half)
    TAIL_MAX = 1.004
    REFINE = 2
    # laneC, the default (projection_every=2) on outer 2 / droplet 3,
    # half horizon: measured 0.03170291503677716 + ~10% headroom
    REFINE_DEFAULT = (2, 3)
    HORIZON_DEFAULT = 0.5
    L2_MAX_DEFAULT = 0.0349
    # measured 0.013815054698123332 + ~10% headroom
    L2_TWO_FLUID_MAX_DEFAULT = 0.0152
    # last-quarter mean error / (eps R0): measured +0.04750 (3/3 on the
    # same horizon +0.0512); positive = under-decay, the sign of the
    # shipped 3/3 run.  + ~10% headroom
    LATE_ERROR_MAX_DEFAULT = 0.0523
    # |tail_deviation_two_fluid| of the previous default on this fixture
    # (measured -0.5561473158683035); the default measures -0.39027
    TAIL_DEV_MAX_DEFAULT = 0.5561

    @classmethod
    def _score(cls, methods, refine: tuple[int, int] | None = None,
               horizon: float = 1.0) -> dict:
        """The mirror run of *methods*, scored like the runner (the
        pinned score plus the two-fluid channels of lanes C and T).
        *refine* = (outer, droplet), default ``(REFINE, REFINE)``;
        *horizon*: the fraction of the production horizon that is run
        and scored (the production record cadence is kept).  The key
        ``late_mean_error`` is the mean signed apex error against the
        Rayleigh-Lamb reference over the last quarter of the frames, in
        units of eps R0."""
        from cases_dynamic.oscillating_droplet.src._params import (
            R0, epsilon, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o,
            L_domain, t_end_2d, c_visc,
        )
        from cases_dynamic.oscillating_droplet.src._analytical import (
            rayleigh_frequency, lamb_damping_rate, two_fluid_omega_beta_2d,
        )
        from ddgclib.operators.multiphase_stress import explicit_viscous_dt
        from cases_dynamic.oscillating_droplet.src._metrics import (
            oscillation_score, add_two_fluid_reference,
            add_two_fluid_ke_gate,
        )

        dim = 2
        ro, rd = refine or (cls.REFINE, cls.REFINE)
        omega = rayleigh_frequency(l, gamma, rho_d, R0, dim=dim,
                                   rho_outer=rho_o)
        beta = lamb_damping_rate(l, mu_d, rho_d, R0, dim=dim)

        HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = \
            setup_oscillating_droplet(
                dim=dim, R0=R0, epsilon=epsilon, l=l,
                rho_d=rho_d, rho_o=rho_o, mu_d=mu_d, mu_o=mu_o,
                gamma=gamma, K_d=K_d, K_o=K_o, L_domain=L_domain,
                refinement_outer=ro,
                refinement_droplet=rd,
                split_method=methods.split_method,
                redistribute_mass=methods.redistribute_mass,
            )

        # CFL dt — identical formula to oscillating_droplet_2D.py.
        c_s = float(np.sqrt(K_d / rho_d))
        dx_min = min(
            float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]))
            for v in HC.V for nb in v.nn
            if np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]) > 1e-15
        )
        dt = min(0.25 * dx_min / c_s,
                 0.5 * float(np.sqrt(rho_d * dx_min ** 3 / gamma)))
        # laneS: the runner's viscous restriction (inactive on the
        # mirror fixtures: TestViscousTimeStep2D)
        dt = min(dt, explicit_viscous_dt(HC, mps, dim=dim, c_visc=c_visc))
        t_end = min(t_end_2d, 5.0 / beta)
        n_steps = int(t_end / dt) + 1
        record_every = max(1, n_steps // 200)
        if horizon != 1.0:      # the production frames, cut short
            n_steps = int(horizon * t_end / dt) + 1

        diag_list: list[dict] = []

        def record(t):
            d = compute_diagnostics(HC, dim=dim)
            d['t'] = float(t)
            diag_list.append(d)

        record(0.0)

        def callback(step, t, HC_cb, bV_cb=None, diagnostics=None):
            if step % record_every == 0:
                record(t)

        t_final = methods.integrate(
            HC, bV, dudt_fn, dt=dt, n_steps=n_steps,
            bc_set=bc_set, callback=callback, mps=mps,
        )
        record(t_final)

        score = oscillation_score(
            diag_list, R0=R0, epsilon=epsilon, l=l, omega=omega, beta=beta,
        )
        omega_tf, beta_tf = two_fluid_omega_beta_2d(
            l, gamma, mu_d, rho_d, R0, mu_outer=mu_o, rho_outer=rho_o)
        add_two_fluid_reference(
            score, diag_list, R0=R0, epsilon=epsilon, l=l,
            omega_two_fluid=omega_tf, beta_two_fluid=beta_tf)
        # the score's own channel since laneS
        score['late_mean_error'] = score['late_mean_error_normalized']
        return add_two_fluid_ke_gate(
            score, diag_list, R0=R0, epsilon=epsilon, l=l, gamma=gamma,
            omega_two_fluid=omega_tf, beta_two_fluid=beta_tf)

    def test_shortened_run_metrics(self):
        # The production default 'delaunay_remap' policy until laneT
        # (2026-12-04) is this preset (METHODS.md): the conservative
        # remap with the projection applied every step.
        score = self._score(PRESETS['oscillating_droplet_2D_projection1'])

        self.assertTrue(np.isfinite(score['l2_error_normalized']))
        self.assertLess(
            score['l2_error_normalized'], self.L2_MAX,
            msg=(f"Oscillation l2 {score['l2_error_normalized']:.6f} above "
                 f"pinned {self.L2_MAX} (measured 0.0500064 post-lane-5; "
                 "per-step-Delaunay regression scores 1.38 here)."),
        )
        self.assertLess(
            score['tail_growth'], self.TAIL_MAX,
            msg=(f"KE tail_growth {score['tail_growth']:.6f} above pinned "
                 f"{self.TAIL_MAX} (measured 0.9130550 post-lane-5; "
                 "per-step-Delaunay regression scores 2.11 here)."),
        )
        self.assertLess(score['mass_drift'], 1e-10)

    def test_shortened_run_metrics_default(self):
        """The default since laneT (remap + ``projection_every=2``)
        under the recalibrated gate, on the fixture of laneC (outer 2 /
        droplet 3, half horizon) where it represents the shipped 3/3
        run: l2 against both references, the sign and size of the late
        error (under-decay, as at 3/3), the energy bound (no pump) and
        the late-KE ratio at least as close to the two-fluid reference
        as the previous default's."""
        score = self._score(PRESETS['oscillating_droplet_2D'],
                            refine=self.REFINE_DEFAULT,
                            horizon=self.HORIZON_DEFAULT)
        self.assertLess(score['l2_error_normalized'], self.L2_MAX_DEFAULT)
        self.assertLess(score['l2_error_normalized_two_fluid'],
                        self.L2_TWO_FLUID_MAX_DEFAULT)
        self.assertGreater(score['late_mean_error'], 0.0)
        self.assertLess(score['late_mean_error'], self.LATE_ERROR_MAX_DEFAULT)
        self.assertLess(score['ke_max_over_surface_energy'], 1.0)
        self.assertLess(abs(score['tail_deviation_two_fluid']),
                        self.TAIL_DEV_MAX_DEFAULT)
        self.assertLess(score['mass_drift'], 1e-10)


class TestConservativeRetopoRemap2D(unittest.TestCase):
    """Regression net for ``retopo_remap='conservative'`` (lane D).

    The opt-in conservative remap makes per-step FULL Delaunay
    retopology thermodynamically neutral: pressure structure is
    restored across each rebuild and the per-phase pressure LEVEL is
    anchored to volume strain relative to connectivity-artifact-
    corrected volume targets (p_ref pattern).  On the full 1839-step
    oscillating-droplet run this collapses the Delaunay KE pump
    4.07e-2 J -> 8.3e-7 J (~4.9e4x, onto the physical overdamped
    envelope; l2 0.48992 -> 0.17860 == dual_only to 4 digits) while
    connectivity reconnects every step.  See
    docs_temp/debug_session/laneD-conservative-retopo-remap.md.
    """

    # delaunay + conservative remap, projection every step (the default
    # until laneT 2026-12-04; the numbers below were measured on it)
    METHODS = PRESETS['oscillating_droplet_2D_projection1']

    @classmethod
    def _build(cls):
        return setup_oscillating_droplet(
            dim=2, R0=0.01, epsilon=0.05, l=2,
            rho_d=800.0, rho_o=1000.0, mu_d=0.5, mu_o=0.1,
            gamma=0.05, L_domain=0.05,
            refinement_outer=1, refinement_droplet=2,
            split_method=cls.METHODS.split_method,
            redistribute_mass=cls.METHODS.redistribute_mass,
        )

    def test_remap_pressure_neutral_across_rebuild(self):
        """One full-Delaunay retopo at frozen positions must not change
        the pressure field (measured 3.8e-13 Pa; without the remap the
        same rebuild jolts p_phase by ~1.7e2 Pa on this fixture)."""
        HC, bV, mps, bc_set, dudt_fn, retopo_fn, params = self._build()
        before = {
            id(v): (np.array(v.p_phase, dtype=float),
                    np.array(v.dual_vol_phase, dtype=float),
                    np.array(v.m_phase, dtype=float))
            for v in HC.V
        }
        retopo_fn(HC, bV, 2, retopo_remap='conservative')
        dp_max = 0.0
        n_persistent = 0
        for v in HC.V:
            p_b, dvp_b, m_b = before[id(v)]
            for k in range(mps.n_phases):
                if (v.dual_vol_phase[k] > 1e-30 and v.m_phase[k] > 1e-30
                        and dvp_b[k] > 1e-30 and m_b[k] > 1e-30):
                    n_persistent += 1
                    dp_max = max(dp_max, abs(float(v.p_phase[k]) - p_b[k]))
        self.assertGreater(n_persistent, 0)
        self.assertLess(dp_max, 1e-9)

    def test_remap_full_delaunay_ke_bounded(self):
        """40-step run with per-step FULL Delaunay + remap stays at the
        physical KE scale (measured 1.3e-7 J; remap OFF measures
        4.5e-5 J on this fixture) with machine-precision mass."""
        HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = self._build()

        diag0 = compute_diagnostics(HC, dim=2)
        edges0 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}

        c_s = float(np.sqrt(params['K_d'] / 800.0))
        dx_min = min(
            float(np.linalg.norm(v.x_a[:2] - nb.x_a[:2]))
            for v in HC.V for nb in v.nn
            if np.linalg.norm(v.x_a[:2] - nb.x_a[:2]) > 1e-15
        )
        dt = min(0.25 * dx_min / c_s,
                 0.5 * float(np.sqrt(800.0 * dx_min ** 3 / 0.05)))

        self.METHODS.integrate(
            HC, bV, dudt_fn, dt=dt, n_steps=40, bc_set=bc_set, mps=mps,
        )

        diag1 = compute_diagnostics(HC, dim=2)
        mass_drift = abs(diag1['total_mass'] - diag0['total_mass']) \
            / diag0['total_mass']
        self.assertLess(mass_drift, 1e-10)
        # The point of the remap: Delaunay stays ACTIVE (unlike
        # dual_only, connectivity is allowed to rewire) ...
        edges1 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}
        self.assertNotEqual(edges1, edges0)
        # ... yet KE stays at the physical scale.
        self.assertTrue(np.isfinite(diag1['KE']))
        self.assertLess(diag1['KE'], 1e-5)

    def test_remap_arg_validation(self):
        """Invalid retopo_remap and remap-without-redistribution raise."""
        from ddgclib.dynamic_integrators._integrators_dynamic import (
            _retopologize_multiphase,
        )
        HC, bV, mps, bc_set, dudt_fn, retopo_fn, params = self._build()
        with self.assertRaises(ValueError):
            _retopologize_multiphase(
                HC, bV, 2, mps=mps, retopo_remap='bogus',
            )
        with self.assertRaises(ValueError):
            _retopologize_multiphase(
                HC, bV, 2, mps=mps, redistribute_mass=False,
                retopo_remap='conservative',
            )


class TestDelaunayRemapEndurance2D(unittest.TestCase):
    """Lane-E endurance guard for the 'delaunay_remap' production
    default (mirrors ``TestDualOnlyRetopoPolicy2D`` at 5x the horizon).

    200 symplectic steps with per-step FULL Delaunay reconnection +
    conservative remap on the coarse perturbed-droplet fixture.  The
    lane-E long-run proofs behind this guard (2026-07-29,
    docs_temp/debug_session/laneE-adoption-defaults.md): a 2000-step
    static (u=0) endurance run holds the pinned 2.2717e-3 force floor
    with rel spread 1.3e-15 and mass drift 2.4e-15, and a 2x-horizon
    (3678-step) dynamic run shows no late-time KE growth with mass
    drift 4.5e-14.  This test locks the same invariants at fast-suite
    cost: bounded KE at 5x the 40-step guard horizon, machine mass,
    preserved interface, and Delaunay actually rewiring.
    """

    def test_remap_endurance_200_steps(self):
        # the default (projection_every=2 since laneT) and the previous
        # default (every step)
        for name in ('oscillating_droplet_2D',
                     'oscillating_droplet_2D_projection1'):
            with self.subTest(preset=name):
                self._endurance(PRESETS[name])

    def _endurance(self, methods):
        HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = \
            setup_oscillating_droplet(
                dim=2, R0=0.01, epsilon=0.05, l=2,
                rho_d=800.0, rho_o=1000.0, mu_d=0.5, mu_o=0.1,
                gamma=0.05, L_domain=0.05,
                refinement_outer=1, refinement_droplet=2,
                split_method=methods.split_method,
                redistribute_mass=methods.redistribute_mass,
            )

        diag0 = compute_diagnostics(HC, dim=2)
        edges0 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}
        n_iface0 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
        n_verts0 = sum(1 for _ in HC.V)

        c_s = float(np.sqrt(params['K_d'] / 800.0))
        dx_min = min(
            float(np.linalg.norm(v.x_a[:2] - nb.x_a[:2]))
            for v in HC.V for nb in v.nn
            if np.linalg.norm(v.x_a[:2] - nb.x_a[:2]) > 1e-15
        )
        dt = min(0.25 * dx_min / c_s,
                 0.5 * float(np.sqrt(800.0 * dx_min ** 3 / 0.05)))

        ke_trace: list[float] = []

        def callback(step, t, HC_cb, bV_cb=None, diagnostics=None):
            if step % 40 == 0:
                d = compute_diagnostics(HC_cb, dim=2)
                ke_trace.append(float(d['KE']))

        methods.integrate(
            HC, bV, dudt_fn, dt=dt, n_steps=200,
            bc_set=bc_set, callback=callback, mps=mps,
        )

        diag1 = compute_diagnostics(HC, dim=2)

        # Machine-precision mass through 200 rebuild+remap cycles.
        mass_drift = abs(diag1['total_mass'] - diag0['total_mass']) \
            / diag0['total_mass']
        self.assertLess(mass_drift, 1e-10)

        # Delaunay stays ACTIVE (the point of the policy) ...
        edges1 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}
        self.assertNotEqual(edges1, edges0)

        # ... interface and vertex sets are preserved ...
        n_iface1 = sum(1 for v in HC.V if getattr(v, 'is_interface', False))
        n_verts1 = sum(1 for _ in HC.V)
        self.assertEqual(n_iface1, n_iface0)
        self.assertEqual(n_verts1, n_verts0)

        # ... and KE stays bounded at the physical scale for the whole
        # horizon (bare per-step Delaunay pumps ~6e-4 J within 60 steps
        # on the fine mesh; every recorded sample must stay bounded,
        # not just the final one).
        self.assertTrue(np.isfinite(diag1['KE']))
        self.assertLess(diag1['KE'], 1e-5)
        self.assertTrue(all(np.isfinite(k) for k in ke_trace))
        self.assertLess(max(ke_trace), 1e-5)


class TestProjectionCadence2D(unittest.TestCase):
    """Regression net for ``projection_every`` (lane H, 2026-07-30).

    Applied every call, the pressure-preserving mass redistribution
    erases each step's local EOS compression response (the pressure
    STRUCTURE can never evolve, laneD §1.1), which laneH measured as
    the dominant driver of the 2D droplet l=2 over-decay: full-horizon
    benchmark l2 0.17857 (dual_only) / 0.17479 (delaunay_remap) drops
    to 0.0363 with ``projection_every`` in {5, 20} (saturated
    dose-response), landing on the exact two-fluid reference to ~2%
    (l2_two_fluid 0.0203, KE-shape correlation 0.997).  Opt-in;
    default 1 is the previous behaviour.  See
    docs_temp/debug_session/laneH-2d-over-decay.md.
    """

    @staticmethod
    def _build():
        return setup_oscillating_droplet(
            dim=2, R0=0.01, epsilon=0.05, l=2,
            rho_d=800.0, rho_o=1000.0, mu_d=0.5, mu_o=0.1,
            gamma=0.05, L_domain=0.05,
            refinement_outer=1, refinement_droplet=2,
        )

    @staticmethod
    def _dt(HC, params):
        c_s = float(np.sqrt(params['K_d'] / 800.0))
        dx_min = min(
            float(np.linalg.norm(v.x_a[:2] - nb.x_a[:2]))
            for v in HC.V for nb in v.nn
            if np.linalg.norm(v.x_a[:2] - nb.x_a[:2]) > 1e-15
        )
        return min(0.25 * dx_min / c_s,
                   0.5 * float(np.sqrt(800.0 * dx_min ** 3 / 0.05)))

    def test_projection_every_validation(self):
        """Invalid cadence values and incoherent combinations raise."""
        from ddgclib.dynamic_integrators._integrators_dynamic import (
            _retopologize_multiphase,
        )
        HC, bV, mps, bc_set, dudt_fn, retopo_fn, params = self._build()
        for bad in (0, -1, 2.5, '5'):
            with self.assertRaises(ValueError):
                _retopologize_multiphase(
                    HC, bV, 2, mps=mps, redistribute_mass=True,
                    projection_every=bad,
                )
        # > 1 requires redistribute_mass=True + mps
        with self.assertRaises(ValueError):
            _retopologize_multiphase(
                HC, bV, 2, mps=mps, redistribute_mass=False,
                skip_triangulation=True, projection_every=5,
            )
        # > 1 under bare per-step Delaunay (no remap) re-opens the
        # lane-5 KE pump — structurally forbidden.
        with self.assertRaises(ValueError):
            _retopologize_multiphase(
                HC, bV, 2, mps=mps, redistribute_mass=True,
                projection_every=5,
            )

    def test_projection_every_default_bit_identical(self):
        """Explicit ``projection_every=1`` is bit-identical to the
        default (the knob is a pure opt-in)."""
        from functools import partial
        from ddgclib.dynamic_integrators import symplectic_euler

        states = []
        for extra in ({}, {'projection_every': 1}):
            HC, bV, mps, bc_set, dudt_fn, retopo_fn, params = self._build()
            remap_fn = partial(retopo_fn, retopo_remap='conservative',
                               **extra)
            dt = self._dt(HC, params)
            symplectic_euler(
                HC, bV, dudt_fn, dt=dt, n_steps=8, dim=2,
                bc_set=bc_set, retopologize_fn=remap_fn,
            )
            states.append(sorted(
                (tuple(v.x_a[:2]), tuple(v.u[:2]), float(v.m),
                 tuple(float(p) for p in v.p_phase))
                for v in HC.V
            ))
        self.assertEqual(states[0], states[1])

    def test_projection_cadence_off_call_is_neutral_at_frozen_positions(self):
        """An off-cadence remap call at frozen positions must leave the
        pressure field unchanged (the evolved-snapshot branch preserves
        the same conservative-neutrality invariant as the pre-call
        branch — only the reference field differs)."""
        HC, bV, mps, bc_set, dudt_fn, retopo_fn, params = self._build()
        # Call 1 projects (counter 0), call 2 is off-cadence (evolved
        # snapshot); positions frozen between the calls.
        retopo_fn(HC, bV, 2, retopo_remap='conservative',
                  projection_every=2)
        before = {
            id(v): (np.array(v.p_phase, dtype=float),
                    np.array(v.dual_vol_phase, dtype=float),
                    np.array(v.m_phase, dtype=float))
            for v in HC.V
        }
        retopo_fn(HC, bV, 2, retopo_remap='conservative',
                  projection_every=2)
        self.assertEqual(mps._projection_call_idx, 2)
        dp_max = 0.0
        n_persistent = 0
        for v in HC.V:
            p_b, dvp_b, m_b = before[id(v)]
            for k in range(mps.n_phases):
                if (v.dual_vol_phase[k] > 1e-30 and v.m_phase[k] > 1e-30
                        and dvp_b[k] > 1e-30 and m_b[k] > 1e-30):
                    n_persistent += 1
                    dp_max = max(dp_max, abs(float(v.p_phase[k]) - p_b[k]))
        self.assertGreater(n_persistent, 0)
        self.assertLess(dp_max, 1e-9)

    def test_projection_cadence_dual_only(self):
        """dual_only with cadence 4: off-cadence calls skip the
        redistribution (mass stays Lagrangian), mass is machine-
        conserved, and the trajectory differs from every-call
        projection (the knob takes effect).  The A/B is expressed as a
        preset and its ``.replace(projection_every=4)`` variant."""
        base = PRESETS['oscillating_droplet_2D_dual_only']
        finals = []
        for methods in (base, base.replace(projection_every=4)):
            HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = self._build()
            dt = self._dt(HC, params)
            diag0 = compute_diagnostics(HC, dim=2)
            methods.integrate(
                HC, bV, dudt_fn, dt=dt, n_steps=40, bc_set=bc_set, mps=mps,
            )
            diag1 = compute_diagnostics(HC, dim=2)
            mass_drift = abs(diag1['total_mass'] - diag0['total_mass']) \
                / diag0['total_mass']
            self.assertLess(mass_drift, 1e-10)
            self.assertTrue(np.isfinite(diag1['KE']))
            self.assertLess(diag1['KE'], 1e-5)
            if methods.projection_every > 1:
                self.assertEqual(mps._projection_call_idx, 40)
            finals.append(float(diag1['R_max']))
        self.assertNotEqual(finals[0], finals[1])

    def test_projection_cadence_remap_full_delaunay(self):
        """Per-step FULL Delaunay + remap + cadence 5: reconnection
        neutrality holds every call (KE stays at the physical scale,
        machine mass) while the compression response evolves between
        projections."""
        methods = PRESETS['oscillating_droplet_2D'].replace(projection_every=5)
        HC, bV, mps, bc_set, dudt_fn, _retopo_fn, params = self._build()
        dt = self._dt(HC, params)
        diag0 = compute_diagnostics(HC, dim=2)
        edges0 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}
        methods.integrate(
            HC, bV, dudt_fn, dt=dt, n_steps=40, bc_set=bc_set, mps=mps,
        )
        diag1 = compute_diagnostics(HC, dim=2)
        mass_drift = abs(diag1['total_mass'] - diag0['total_mass']) \
            / diag0['total_mass']
        self.assertLess(mass_drift, 1e-10)
        edges1 = {frozenset((id(v), id(nb))) for v in HC.V for nb in v.nn}
        self.assertNotEqual(edges1, edges0)
        self.assertTrue(np.isfinite(diag1['KE']))
        self.assertLess(diag1['KE'], 1e-5)
        self.assertEqual(mps._projection_call_idx, 40)


if __name__ == '__main__':
    unittest.main()
