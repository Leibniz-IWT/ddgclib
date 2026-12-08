"""Regression tests for the reduced models and the Level C meniscus solver.

Short, coarse runs (a few seconds) on the water R = 0.5 mm dataset.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
sys.path.insert(0, os.path.abspath(_ROOT))

from cases_dynamic.capillary_rise.src._dynamic_ca import ExperimentalDrive  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (  # noqa: E402
    CoxVoinov, LinearFriction, StaticAngle,
)
from cases_dynamic.capillary_rise_energy_grad.src._meniscus_solver import MeniscusRise  # noqa: E402
from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import (  # noqa: E402
    l2_norm, lumped_meniscus_solve, params_from_drive, rise_ode_model,
)


@pytest.fixture(scope="module")
def water():
    drive = ExperimentalDrive("water", 0.5)
    prm = params_from_drive(drive)
    t0 = 0.0032
    return drive, prm, t0, float(drive.h_exp(t0)), float(drive.hdot_exp(t0))


def test_level_A_equals_level_B_for_velocity_dependent_models(water):
    drive, prm, t0, h0, hd0 = water
    kw = dict(theta_e_deg=drive.theta_s_deg, gamma=prm.gamma, mu=prm.mu)
    for model in (LinearFriction(zeta=0.03, **kw), CoxVoinov(ln_L_over_lambda=4.0, **kw)):
        for dim in (2, 3):
            A = rise_ode_model(prm, model, t0, 0.1, h0, hd0, dim=dim)
            B = lumped_meniscus_solve(prm, model, t0, 0.1, h0, hd0, dim=dim)
            assert l2_norm(B["h"], A["h"]) < 2e-3
            assert l2_norm(np.degrees(B["theta"]), np.degrees(A["theta_d"])) < 5e-3


def test_matched_slit_equals_tube(water):
    """The matched 2D slit (a = R/2, mu_2 = 2 mu/3) has identical reduced
    dynamics to the 3D tube (same P_cap, drag and Jurin height)."""
    drive, prm, t0, h0, hd0 = water
    model = StaticAngle(drive.theta_s_deg, prm.gamma, prm.mu)
    A2 = rise_ode_model(prm, model, t0, 0.1, h0, hd0, dim=2)
    A3 = rise_ode_model(prm, model, t0, 0.1, h0, hd0, dim=3)
    assert np.abs(A2["h"] - A3["h"]).max() < 1e-12


@pytest.mark.parametrize("dim,n,tol", [(2, 8, 0.05), (3, 3, 0.07)])
def test_meniscus_solver_consistency(water, dim, n, tol):
    drive, prm, t0, h0, hd0 = water
    t_end = t0 + 0.012
    model = LinearFriction(drive.theta_s_deg, prm.gamma, prm.mu, zeta=0.03)
    B = lumped_meniscus_solve(prm, model, t0, t_end, h0, hd0, dim=dim)
    sim = MeniscusRise(prm, model, dim=dim, n=n, t0=t0, h0=h0, hdot0=hd0,
                       t_end=t_end, n_relax=15.0)
    H = sim.run(t_end, n_record=20, verbose=False)
    assert np.isfinite(sim.P).all() and math.isfinite(sim.U)
    # the mobility law IS the discrete force balance for linear friction
    assert sim.check_linear_friction_identity() < 1e-12
    # vectorised ddgclib Heron kernel == per-vertex hndA_i (3D) / local (2D)
    assert sim.check_operator_consistency() < 1e-13
    # chain-rule closure of the discrete energy gradients
    assert np.median(H.energy_closure) < 1e-6
    # quasi-static meniscus
    assert np.median(H.yl_residual) < 2e-2
    # volume constraint: h = V / A_cs tracks the integrated column speed
    hB = np.interp(H.t, B["t"], B["h"])
    assert l2_norm(np.array(H.h), hB) < tol
    # the force that drives the line corresponds to the lumped model's angle
    # (the chord angle of the end segment is mesh dependent and is not used)
    thB = np.interp(H.t[-1], B["t"], B["theta"])
    assert abs(H.theta_force[-1] - thB) < math.radians(4.0)


def test_force_mobility_equals_angle_mobility(water):
    """Angle-free contact line (speed from the unbalanced Young force per
    unit length of the three-energy discrete gradient) reproduces the
    angle-based mobility to round-off, and the zero-fit three-energy MKT
    model runs in the solver."""
    from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (
        MolecularKineticEnergy,
    )
    from cases_dynamic.capillary_rise_energy_grad.src._reduced_models import MOLAR_MASS
    drive, prm, t0, h0, hd0 = water
    t_end = t0 + 0.004
    model = LinearFriction(drive.theta_s_deg, prm.gamma, prm.mu, zeta=0.03)
    runs = {}
    for mob in ("force", "angle"):
        sim = MeniscusRise(prm, model, dim=2, n=8, t0=t0, h0=h0, hdot0=hd0,
                           t_end=t_end, n_relax=10.0, mobility=mob, contact_force="energy")
        H = sim.run(t_end, n_record=10, verbose=False)
        runs[mob] = (np.array(H.h), np.array(H.theta_geom))
    assert np.abs(runs["force"][0] - runs["angle"][0]).max() < 1e-12 * h0
    assert np.abs(runs["force"][1] - runs["angle"][1]).max() < 1e-10
    mkt = MolecularKineticEnergy(prm.gamma, prm.gamma * math.cos(math.radians(drive.theta_s_deg)),
                                 prm.mu, prm.rho, MOLAR_MASS["water"])
    sim = MeniscusRise(prm, mkt, dim=2, n=8, t0=t0, h0=h0, hdot0=hd0, t_end=t_end, n_relax=10.0)
    H = sim.run(t_end, n_record=10, verbose=False)
    assert np.isfinite(H.h).all() and H.h[-1] > h0
    assert np.median(H.yl_residual) < 2e-2


def test_constrained_contact_force_is_mesh_independent(water):
    """Self-comparison: with the force on the contact vertex taken from the
    volume-constrained discrete energy the column height does not depend on
    the mesh (4, 8, 16 segments agree to 5e-4), for linear friction and for
    the three-interface dissipation model; the surface-energy-only force
    differs by percent between the same meshes."""
    from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (
        InterfaceRateDissipation,
    )
    drive, prm, t0, h0, hd0 = water
    t_end = t0 + 0.004
    cos_e = math.cos(math.radians(drive.theta_s_deg))
    models = (LinearFriction(drive.theta_s_deg, prm.gamma, prm.mu, zeta=0.03),
              InterfaceRateDissipation(prm.gamma, prm.gamma * cos_e, prm.mu,
                                       zeta_s=0.015, zeta_lv=0.015 / cos_e ** 2))

    balance = {}

    def h_end(model, n, cf):
        sim = MeniscusRise(prm, model, dim=2, n=n, t0=t0, h0=h0, hdot0=hd0, t_end=t_end,
                           tau_relax=5e-5, contact_force=cf)
        H = sim.run(t_end, n_record=4, verbose=False)
        balance[(cf, n)] = sim.global_balance_residual()
        return H.h[-1]

    for model in models:
        B = lumped_meniscus_solve(prm, model, t0, t_end, h0, hd0, dim=2)
        hs = [h_end(model, n, "constrained") for n in (4, 8, 16)]
        assert (max(hs) - min(hs)) / hs[-1] < 5e-4
        assert abs(hs[0] / B["h"][-1] - 1.0) < 2e-3
    # same two coarse meshes with the surface-energy-only force
    model = models[0]
    he = [h_end(model, n, "energy") for n in (4, 8)]
    assert (he[0] - he[1]) / he[1] > 1e-2
    # exact global balance sum_c f_c l_c = dp A_cs + (gamma_SV - gamma_SL) P_h
    # holds on every mesh for the constrained force, is violated at O(1/n) otherwise
    assert max(balance[("constrained", n)] for n in (4, 8, 16)) < 5e-3
    assert balance[("energy", 4)] > 10.0 * balance[("constrained", 4)]
    # the zero-LV-dissipation limit of the three-interface model is linear friction
    lin = InterfaceRateDissipation(prm.gamma, prm.gamma * cos_e, prm.mu, zeta_s=0.03)
    for f in (1e-4, 5e-3, 3e-2):
        assert abs(lin.contact_line_speed_from_force(f) - f / 0.03) < 1e-15
    # forward and force forms are inverse to each other
    m3 = models[1]
    for U in (0.01, 0.2, 0.6):
        th = m3.theta_d(U)
        assert abs(m3.contact_line_speed(th) - U) < 1e-9 * U


def test_equilibrium_height_is_mesh_independent_to_round_off():
    """Data-free self-comparison: the equilibrium column height of the
    discrete model is the same on every mesh to round-off, from the sparsest
    possible mesh on (2D: 3 vertices; 3D: 7 vertices), and equals the exact
    Jurin height (global balance of the volume-constrained discrete energy,
    perimeter-consistent boundary, axial contact degree of freedom)."""
    from cases_dynamic.capillary_rise_energy_grad.run_self_comparison import static_one
    for dim, ns, pattern, dofs in ((2, (2, 5, 17), "polar", "full"),
                                   (3, (1, 2, 3), "hex", "vertical"),
                                   (3, (1, 3), "polar", "full")):
        hs = []
        for n in ns:
            r = static_one(dict(dim=dim, n=n, pattern=pattern, perimeter_consistent=True,
                                dofs=dofs, contact_dof="axial"))
            assert r["residual_max"] < 1e-12
            assert abs(r["h_eq"] / r["h_J_exact"] - 1.0) < 1e-13
            hs.append(r["h_eq"])
        assert (max(hs) - min(hs)) / hs[0] < 1e-13
    # with the contact vertices moving along the tilted normal of a discrete
    # contact line that is not level (hex mesh) the result is only second order
    r = static_one(dict(dim=3, n=3, pattern="hex", perimeter_consistent=True,
                        dofs="vertical", contact_dof="normal"))
    assert 1e-6 < abs(r["h_eq"] / r["h_J_exact"] - 1.0) < 1e-2


def test_meniscus_solver_2d_converges_to_lumped_model(water):
    """First-order convergence of the surface-energy-only contact force."""
    drive, prm, t0, h0, hd0 = water
    t_end = t0 + 0.006
    model = LinearFriction(drive.theta_s_deg, prm.gamma, prm.mu, zeta=0.03)
    B = lumped_meniscus_solve(prm, model, t0, t_end, h0, hd0, dim=2)
    errs = []
    for n in (4, 8, 16):
        sim = MeniscusRise(prm, model, dim=2, n=n, t0=t0, h0=h0, hdot0=hd0,
                           t_end=t_end, n_relax=10.0, contact_force="energy")
        H = sim.run(t_end, n_record=20, verbose=False)
        errs.append(l2_norm(np.array(H.h), np.interp(H.t, B["t"], B["h"])))
    assert errs[0] > errs[1] > errs[2]
    assert errs[0] / errs[2] > 2.5          # ~ first order over 4x refinement
