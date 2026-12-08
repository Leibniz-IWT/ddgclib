"""Tests for the discrete energy-gradient contact-line force and the models.

Run:  pytest cases_dynamic/capillary_rise_energy_grad/tests -v
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
sys.path.insert(0, os.path.abspath(_ROOT))

from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (  # noqa: E402
    BlakeMKT, CoxVoinov, ExperimentalAngle, Kistler, LinearFriction, StaticAngle,
    contact_angle_models, hoffman_function, hoffman_inverse, make_contact_angle_model,
)
from cases_dynamic.capillary_rise_energy_grad.src._contact_line_force import (  # noqa: E402
    CylinderWall, PlaneWall, SlitWalls2D, contact_line_force,
    curve_length_gradient, curve_length_gradient_ddgclib, discrete_wetting_energy,
    surface_area_gradient, surface_area_gradient_reference, wetted_area_gradient,
)
from cases_dynamic.capillary_rise_energy_grad.src._meshes import (  # noqa: E402
    chain_mesh_2d, disk_mesh_3d, hyperct_surface_complex,
)

GAMMA, MU = 0.0728, 1.1e-3


# ---------------------------------------------------------------------------
# Library operator cross-checks
# ---------------------------------------------------------------------------
def test_area_gradient_matches_reference_and_hndA_i():
    """Vectorised Heron kernel (sign fixed) == analytic per-triangle
    gradient == ddgclib per-vertex hndA_i on a hyperct complex, including
    the one-sided boundary vertices."""
    from ddgclib._curvatures_heron import hndA_i

    P, F, contact = disk_mesh_3d(1.0, 3, math.radians(35.0))
    rng = np.random.default_rng(0)
    P = P + 0.03 * rng.standard_normal(P.shape)      # break all symmetry
    G = surface_area_gradient(P, F)
    G_ref = surface_area_gradient_reference(P, F)
    assert np.abs(G - G_ref).max() < 1e-14

    HC, verts = hyperct_surface_complex(P, F)
    G_lib = np.array([hndA_i(v, HC=HC)[0] for v in verts])
    assert np.abs(G_lib - G_ref).max() < 1e-13
    # boundary vertices are non-trivial (one-sided sums, conormal inside)
    assert np.linalg.norm(G_ref[contact], axis=1).min() > 0.1


def test_curve_length_gradient_matches_ddgclib_interior():
    P, chain, contact = chain_mesh_2d(1.0, 9, math.radians(30.0))
    rng = np.random.default_rng(1)
    P[:, :2] += 0.05 * rng.standard_normal((len(P), 2))
    G = curve_length_gradient(P, chain)
    G_lib = curve_length_gradient_ddgclib(P, chain)
    assert np.abs(G - G_lib).max() < 1e-14
    # gradient of a translation-invariant functional sums to zero
    assert np.abs(G.sum(axis=0)).max() < 1e-14


# ---------------------------------------------------------------------------
# Energy-gradient consistency:  F_i = -dU_h/dx_i  (central FD + Richardson)
# ---------------------------------------------------------------------------
def _fd_gradient(fun, x0, h):
    g = np.zeros_like(x0)
    for k in range(len(x0)):
        e = np.zeros_like(x0)
        e[k] = h
        g[k] = (fun(x0 + e) - fun(x0 - e)) / (2.0 * h)
    return g


def _richardson(fun, x0, h):
    g1 = _fd_gradient(fun, x0, h)
    g2 = _fd_gradient(fun, x0, h / 2.0)
    return (4.0 * g2 - g1) / 3.0


@pytest.mark.parametrize("tau", [0.0, 1e-3])
def test_force_is_minus_energy_gradient_3d_cylinder(tau):
    R, theta = 1.0, math.radians(40.0)
    P, F, contact = disk_mesh_3d(R, 3, theta)
    rng = np.random.default_rng(2)
    P[:, 2] += 0.05 * rng.standard_normal(len(P))     # vertical roughness
    wall = CylinderWall(R)
    cos_t = math.cos(math.radians(20.0))
    res = contact_line_force(P, F, contact, wall, GAMMA, cos_t, tau=tau, dim=3)
    for j in (0, 5, 11):
        i = contact[j]
        e_s, e_z = wall.tangent_basis(P[i])

        def energy(q):
            Q = P.copy()
            # constrained move on the wall: developed (s, z) -> cylinder
            phi0 = math.atan2(P[i, 1], P[i, 0])
            phi = phi0 + q[0] / R
            Q[i] = [R * math.cos(phi), R * math.sin(phi), P[i, 2] + q[1]]
            return discrete_wetting_energy(Q, F, contact, wall, GAMMA, cos_t,
                                           tau=tau, dim=3)

        g_fd = _richardson(energy, np.zeros(2), 1e-4)
        F_sz = np.array([res.F[j] @ e_s, res.F[j] @ e_z])
        assert np.abs(F_sz + g_fd).max() < 1e-8 * GAMMA


def test_force_is_minus_energy_gradient_3d_plane_wall():
    """Same check on a flat wall (square patch of a rough surface)."""
    n = 6
    xs = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rng = np.random.default_rng(3)
    P = np.column_stack([X.ravel(), Y.ravel(), 0.3 * X.ravel() + 0.05 * rng.standard_normal(n * n)])
    faces = []
    for a in range(n - 1):
        for b in range(n - 1):
            i0, i1, i2, i3 = a * n + b, (a + 1) * n + b, (a + 1) * n + b + 1, a * n + b + 1
            faces += [[i0, i1, i2], [i0, i2, i3]]
    faces = np.array(faces)
    # wall x = 0 plane, normal +x into the fluid, "up" = +z; contact = column b along y
    contact = [b for b in range(n)]                     # a == 0 -> indices 0..n-1
    P[contact, 0] = 0.0
    wall = PlaneWall((0, 0, 0), (1, 0, 0), (0, 0, 1))
    cos_t = math.cos(math.radians(70.0))
    res = contact_line_force(P, faces, contact, wall, GAMMA, cos_t, dim=3, closed=False)
    for j in (1, 3):
        i = contact[j]

        def energy(q):
            Q = P.copy()
            Q[i, 1] += q[0]
            Q[i, 2] += q[1]
            return discrete_wetting_energy(Q, faces, contact, wall, GAMMA, cos_t,
                                           dim=3, closed=False)

        g_fd = _richardson(energy, np.zeros(2), 1e-4)
        assert abs(res.F[j][1] + g_fd[0]) < 1e-8 * GAMMA
        assert abs(res.F[j][2] + g_fd[1]) < 1e-8 * GAMMA
        assert abs(res.F_par[j][0]) < 1e-15                # reaction removed


def test_force_is_minus_energy_gradient_2d():
    a = 0.5
    P, chain, contact = chain_mesh_2d(a, 8, math.radians(50.0))
    rng = np.random.default_rng(4)
    P[1:-1, 1] += 0.05 * rng.standard_normal(len(P) - 2)
    wall = SlitWalls2D(a)
    cos_t = math.cos(math.radians(10.0))
    res = contact_line_force(P, chain, contact, wall, GAMMA, cos_t, dim=2)
    for j, i in enumerate(contact):
        def energy(q):
            Q = P.copy()
            Q[i, 1] += q[0]
            return discrete_wetting_energy(Q, chain, contact, wall, GAMMA, cos_t, dim=2)

        g_fd = _richardson(energy, np.zeros(1), 1e-4)
        assert abs(res.F[j][1] + g_fd[0]) < 1e-9 * GAMMA
        assert abs(res.F_par[j][0]) < 1e-15


# ---------------------------------------------------------------------------
# Exactness of the geometric angle on planar interfaces, Young identity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("theta_deg", [10.0, 45.0, 90.0, 120.0])
def test_planar_interface_angle_exact_2d(theta_deg):
    """A straight 2D interface meeting the wall at theta gives the exact
    angle and the exact Young force to machine precision."""
    a, th = 0.5, math.radians(theta_deg)
    P = np.array([[-a, 0.0, 0.0], [-a + 0.3 * math.sin(th), -0.3 * math.cos(th), 0.0],
                  [-a + 0.6 * math.sin(th), -0.6 * math.cos(th), 0.0]])
    wall = SlitWalls2D(a)
    cos_e = math.cos(math.radians(30.0))
    res = contact_line_force(P, [0, 1, 2], [0], wall, GAMMA, cos_e, dim=2)
    assert abs(res.cos_theta_geom[0] - math.cos(th)) < 1e-15
    assert abs(res.theta_geom_atan2[0] - th) < 1e-14
    assert abs(res.F_drive[0] - GAMMA * (cos_e - math.cos(th))) < 1e-15


@pytest.mark.parametrize("theta_deg", [20.0, 60.0, 90.0, 135.0])
def test_planar_interface_angle_exact_3d_plane_wall(theta_deg):
    """Planar triangulated surface meeting a flat wall: cos(theta_geom) equals
    the true angle and F_par = gamma l (cos theta_e - cos theta) exactly."""
    th = math.radians(theta_deg)
    n = 5
    s = np.linspace(0.0, 2.0, n)                         # along the contact line
    d = np.linspace(0.0, 1.0, 4)                         # into the surface
    # surface plane: x = d sin(th), z = -d cos(th) (wall x=0, liquid below)
    P = np.array([[dd * math.sin(th), ss, -dd * math.cos(th)] for dd in d for ss in s])
    faces = []
    for a in range(3):
        for b in range(n - 1):
            i0, i1, i2, i3 = a * n + b, a * n + b + 1, (a + 1) * n + b + 1, (a + 1) * n + b
            faces += [[i0, i1, i2], [i0, i2, i3]]
    contact = list(range(n))
    wall = PlaneWall((0, 0, 0), (1, 0, 0), (0, 0, 1))
    cos_e = math.cos(math.radians(30.0))
    res = contact_line_force(P, np.array(faces), contact, wall, GAMMA, cos_e,
                             dim=3, closed=False)
    assert np.abs(res.cos_theta_geom - math.cos(th)).max() < 1e-14
    assert np.abs(res.theta_geom_atan2 - th).max() < 1e-13
    assert np.abs(res.F_drive - GAMMA * res.ell * (cos_e - math.cos(th))).max() < 1e-15
    assert np.abs(np.einsum("ij,ij->i", res.F_par, res.n_w)).max() < 1e-15
    # interior contact vertices: ell = half the distance between neighbours
    assert np.abs(res.ell[1:-1] - (s[1] - s[0])).max() < 1e-14


@pytest.mark.parametrize("pattern", ["hex", "polar"])
def test_young_identity_holds_by_construction_3d_cylinder(pattern):
    P, F, contact = disk_mesh_3d(1.0, 4, math.radians(30.0), pattern=pattern)
    wall = CylinderWall(1.0)
    cos_e = math.cos(math.radians(10.0))
    res = contact_line_force(P, F, contact, wall, GAMMA, cos_e, dim=3)
    assert np.abs(res.F_drive - GAMMA * res.ell * (cos_e - res.cos_theta_geom)).max() < 1e-15
    assert np.abs(np.einsum("ij,ij->i", res.F_par, res.n_w)).max() < 1e-15
    # sum of dual lengths = developed perimeter 2 pi R
    assert abs(res.ell.sum() - 2.0 * math.pi) < 1e-12
    if pattern == "polar":
        # every outer vertex is equivalent: identical discrete angle
        assert np.ptp(res.theta_geom) < 1e-12
    else:
        # hex: sector corners and mid-sector vertices have different
        # stencils; the spread is a discretisation error, not a bug
        assert np.ptp(res.theta_geom) < 0.02


@pytest.mark.parametrize("pattern", ["hex", "polar"])
def test_geometric_angle_converges_spherical_cap_3d(pattern):
    th = math.radians(30.0)
    errs = []
    for n_rings in (2, 4, 8):
        P, F, contact = disk_mesh_3d(1.0, n_rings, th, pattern=pattern)
        res = contact_line_force(P, F, contact, CylinderWall(1.0), GAMMA,
                                 math.cos(th), dim=3)
        errs.append(abs(res.theta_geom.mean() - th))
    assert errs[0] > errs[1] > errs[2]
    rate = math.log(errs[0] / errs[-1]) / math.log(4.0)
    assert rate > 0.7


def test_geometric_angle_converges_circular_arc_2d():
    th = math.radians(30.0)
    errs = []
    for n in (4, 8, 16, 32):
        P, chain, contact = chain_mesh_2d(1.0, n, th)
        res = contact_line_force(P, chain, contact, SlitWalls2D(1.0), GAMMA,
                                 math.cos(th), dim=2)
        errs.append(abs(res.theta_geom.mean() - th))
    rate = math.log(errs[0] / errs[-1]) / math.log(8.0)
    assert rate > 0.9


def test_wetted_area_gradient_geometry():
    P, F, contact = disk_mesh_3d(2.0, 3, math.radians(60.0))
    grad, ell, m = wetted_area_gradient(P, contact, CylinderWall(2.0), closed=True)
    assert np.allclose(m, [0.0, 0.0, 1.0])
    assert abs(ell.sum() - 2.0 * math.pi * 2.0) < 1e-12
    # 2D: unit "up" per unit depth
    g2, l2, m2 = wetted_area_gradient(np.zeros((2, 3)), [0, 1], SlitWalls2D(1.0), dim=2)
    assert np.allclose(m2, [0.0, 1.0, 0.0]) and np.allclose(l2, 1.0)


# ---------------------------------------------------------------------------
# Dynamic contact-angle models
# ---------------------------------------------------------------------------
def _models():
    kw = dict(theta_e_deg=10.0, gamma=GAMMA, mu=MU)
    return [
        LinearFriction(zeta=0.05, **kw),
        CoxVoinov(ln_L_over_lambda=9.0, **kw),
        Kistler(**kw),
        BlakeMKT(K0=5e8, lam=1e-9, **kw),
    ]


@pytest.mark.parametrize("model", _models(), ids=lambda m: m.name)
def test_forward_inverse_consistency(model):
    # receding speeds must stay inside the model domain (Cox-Voinov and
    # Kistler lose the receding angle at |Ca| ~ theta_e^3 / 9 ln, i.e.
    # U ~ -4 mm/s for theta_e = 10 deg water)
    for U in (-0.002, 0.0, 0.01, 0.1, 0.4):
        th = model.theta_d(U)
        assert abs(model.contact_line_speed(th) - U) < 1e-9 * max(1.0, abs(U))
    assert abs(model.theta_d(0.0) - model.theta_e) < 1e-12   # Kistler: f_H(f_H^-1) round trip
    # advancing => larger angle
    assert model.theta_d(0.1) > model.theta_d(0.0) > model.theta_d(-0.001)


def test_base_class_numerical_inversion_matches_closed_forms():
    from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (
        DynamicContactAngleModel,
    )
    for m in _models():
        for th in (0.3, 0.8, 1.4):
            U_num = DynamicContactAngleModel.contact_line_speed(m, th)
            assert abs(U_num - m.contact_line_speed(th)) < 1e-9 * max(1.0, abs(U_num))


def test_hoffman_function():
    assert hoffman_function(0.0) == 0.0
    x = 0.37
    assert abs(hoffman_inverse(hoffman_function(x)) - x) < 1e-12
    assert hoffman_function(10.0) > hoffman_function(1.0) > hoffman_function(0.1)


def test_prescribed_models_and_registry():
    s = StaticAngle(10.0, GAMMA, MU)
    assert s.theta_d(3.0) == s.theta_e
    with pytest.raises(NotImplementedError):
        s.contact_line_speed(0.5)
    s2 = StaticAngle(10.0, GAMMA, MU, zeta_numerical=0.1)
    assert s2.contact_line_speed(s2.theta_e) == 0.0
    assert s2.contact_line_speed(0.5) > 0.0
    e = ExperimentalAngle(10.0, GAMMA, MU, theta_deg_of_t=lambda t: 40.0 - 100.0 * t)
    assert abs(e.theta_d(0.0, t=0.1) - math.radians(30.0)) < 1e-15
    for key in ("static", "experimental", "linear-friction", "gnbc", "mkt-linear",
                "cox-voinov", "kistler", "blake-mkt"):
        assert key in contact_angle_models
    m = make_contact_angle_model("gnbc", theta_e_deg=10.0, gamma=GAMMA, mu=MU, zeta=0.1)
    assert isinstance(m, LinearFriction)
    lf = LinearFriction.from_cr_gnbc(10.0, GAMMA, MU, beta=2.0, eps=0.05)
    assert abs(lf.zeta - 0.1) < 1e-15
    b = BlakeMKT(10.0, GAMMA, MU, K0=5e8, lam=1e-9)
    # small-speed limit equals linear friction with zeta_linear
    lin = LinearFriction(10.0, GAMMA, MU, zeta=b.zeta_linear)
    assert abs(b.theta_d(1e-6) - lin.theta_d(1e-6)) < 1e-9


def test_force_form_equals_angle_form_and_mkt_energy_limits():
    """The angle-free force form reproduces the angle form for every model
    (Young identity), and the three-energy MKT model reduces to the linear
    friction law from_molecular_kinetic at small forces."""
    from cases_dynamic.capillary_rise_energy_grad.src._contact_angle_models import (
        MolecularKineticEnergy, work_of_adhesion_fowkes,
    )
    kw = dict(theta_e_deg=10.0, gamma=GAMMA, mu=MU)
    for m in (LinearFriction(zeta=0.05, **kw), CoxVoinov(ln_L_over_lambda=9.0, **kw),
              Kistler(**kw), BlakeMKT(K0=5e8, lam=1e-9, **kw)):
        for th in (0.2, 0.5, 1.0):
            f = GAMMA * (math.cos(m.theta_e) - math.cos(th))
            assert abs(m.contact_line_speed_from_force(f) - m.contact_line_speed(th)) < 1e-12
    gamma_lv, theta_e = 0.0728, math.radians(9.99)
    e = MolecularKineticEnergy(gamma_lv, gamma_lv * math.cos(theta_e), 1.1e-3, 997.0, 0.018015)
    assert abs(e.theta_e - theta_e) < 1e-12
    lin = LinearFriction.from_molecular_kinetic(9.99, gamma_lv, 1.1e-3, 997.0, 0.018015)
    assert abs(e.zeta_linear - lin.zeta) < 1e-12 * lin.zeta
    for f in (1e-5, 1e-4):                     # small force: linear limit
        assert abs(e.contact_line_speed_from_force(f) - f / lin.zeta) < 1e-3 * f / lin.zeta
    # forward / inverse consistency of the derived angle
    for U in (0.001, 0.05, 0.3):
        assert abs(e.contact_line_speed(e.theta_d(U)) - U) < 1e-9 * U
    assert e.contact_line_speed_from_force(e.force_of_speed(0.2)) == pytest.approx(0.2, rel=1e-12)
    assert "mkt-energy" in contact_angle_models
    # combining rule: water on a dispersive solid gives a plausible W_a
    W = work_of_adhesion_fowkes(0.0218, 0.0510, 0.040, 0.0)
    assert 0.05 < W < 0.07
    # temperature handling: as published the solid-liquid factor is Arrhenius
    # (zeta/mu falls with T); frozen at the calibration state zeta/mu only
    # follows v_m(T) (Blake & Batts 2019: zeta proportional to mu(T))
    cold = MolecularKineticEnergy(0.0735, 0.0735 * math.cos(theta_e), 1.3e-3, 999.0, 0.018015, T=283.15)
    warm = MolecularKineticEnergy(0.0700, 0.0700 * math.cos(theta_e), 0.65e-3, 990.0, 0.018015, T=313.15)
    assert (warm.zeta_linear / warm.mu) < 0.6 * (cold.zeta_linear / cold.mu)
    ref = dict(T_ref=293.15, W_a_ref=e.W_a)
    cold_f = MolecularKineticEnergy(0.0735, 0.0735 * math.cos(theta_e), 1.3e-3, 999.0, 0.018015, T=283.15, **ref)
    warm_f = MolecularKineticEnergy(0.0700, 0.0700 * math.cos(theta_e), 0.65e-3, 990.0, 0.018015, T=313.15, **ref)
    assert abs((warm_f.zeta_linear / warm_f.mu) / (cold_f.zeta_linear / cold_f.mu) - 999.0 / 990.0) < 1e-12
    lin_f = LinearFriction.from_molecular_kinetic(9.99, 0.0700, 0.65e-3, 990.0, 0.018015, T=313.15, **ref)
    assert abs(lin_f.zeta - warm_f.zeta_linear) < 1e-12 * lin_f.zeta


def test_molecular_kinetic_prediction_matches_fits():
    """The free-energy relation with the global lambda = 0.317 nm predicts
    the fitted friction of the three Heshmati-Piri fluids within a factor
    1.6 (ZETA_SCALING.md)."""
    fitted = {  # (theta_e_deg, gamma, mu, rho, M [kg/mol]) -> fitted zeta [Pa s]
        (9.99, 0.0728, 0.0011, 997.0, 0.018015): 0.0351,    # water (pooled)
        (9.79, 0.02483, 0.0026, 774.0, 0.170): 0.156,       # soltrol
        (5.63, 0.06346, 1.011, 1260.0, 0.09209): 90.5,      # glycerol
    }
    for (th, g, mu, rho, M), z_fit in fitted.items():
        m = LinearFriction.from_molecular_kinetic(th, g, mu, rho, M)
        ratio = m.zeta / z_fit
        assert 1.0 / 1.6 < ratio < 1.6, (th, ratio)
    # the relation is linear in mu at fixed everything else
    a = LinearFriction.from_molecular_kinetic(10.0, 0.07, 1e-3, 1000.0, 0.018)
    b2 = LinearFriction.from_molecular_kinetic(10.0, 0.07, 2e-3, 1000.0, 0.018)
    assert abs(b2.zeta / a.zeta - 2.0) < 1e-12
