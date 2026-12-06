"""Two-fluid reference of the 3D oscillating droplet (laneR, 2026-12-06).

The normal-mode dispersion relation of small-amplitude shape
oscillations of a viscous drop in an unbounded viscous outer fluid,
solved for the complex growth rate ``s`` of mode ``l``.  The 3D
counterpart of the 2D relation in :mod:`._analytical` (lane C), with the
same interface:

====================================  ====================================
2D (:mod:`._analytical`)              3D (this module)
====================================  ====================================
``two_fluid_dispersion_det_2d``       :func:`two_fluid_dispersion_det_3d`
``two_fluid_dispersion_roots_2d``     :func:`two_fluid_dispersion_roots_3d`
``two_fluid_omega_beta_2d``           :func:`two_fluid_omega_beta_3d`
``perturbation_surface_energy_2d``    :func:`perturbation_surface_energy_3d`
====================================  ====================================

``R_max(t)`` and the KE shape are the dimension-independent functions of
:mod:`._analytical` fed with the 3D ``(omega, beta)``:
``radius_perturbation_two_fluid(..., shape='legendre')`` (``R_max`` is
its value at theta = 0) and ``kinetic_energy_shape_two_fluid``.

Sources.  The problem is that of Miller & Scriven, J. Fluid Mech.
32:417-435 (1968), and Prosperetti, J. Fluid Mech. 100:333-347 (1980)
(normal modes and initial-value problem); the closed-form limits are in
Lamb, *Hydrodynamics*, 6th ed. (1932) (inviscid two-fluid frequency;
weak-viscosity decay of a free drop).  The determinant below was
DERIVED here from the linearised Navier-Stokes equations (the
derivation is in the docstring of :func:`two_fluid_dispersion_det_3d`)
and not transcribed; its equation numbers in the papers, and the
equation numbers of the closed forms, are NOT VERIFIED AGAINST THE
SOURCES (they were not at hand).  What stands in for them is the set of
limits in ``ddgclib/tests/test_case_oscillating_droplet_two_fluid_3d.py``:
each closed form is reproduced by the root of the determinant.

What the reference does NOT contain:

- the finite box: the outer fluid is unbounded, the case has a no-slip
  wall at 5 R0 (a cube, not a sphere);
- nonlinearity: linear in the amplitude, the case runs eps = 0.05;
- compressibility: both fluids incompressible, the case is weakly
  compressible (c_s = 1 m/s) and its ``R0 (1 + eps P_l)`` shape has
  ``3 eps^2 / (2 l + 1)`` more volume than the sphere whose mass it
  carries;
- the initial-value transient: the deformation is put on the
  least-damped normal mode alone with started-from-rest weights
  (``mode_temporal_ivp``); the vorticity-diffusion transient of
  Prosperetti's initial-value solution and the continuous spectrum of
  the unbounded outer fluid are neglected (the same approximation as the
  2D reference);
- the modal mass: only the SHAPE of the kinetic energy history is used,
  not its magnitude.
"""
from __future__ import annotations

import numpy as np

from ._analytical import (
    _bessel_ratio_iv, _bessel_ratio_kv, _dispersion_roots,
    _omega_beta_from_roots, rayleigh_frequency,
)


def boundary_layer_damping_rate_3d(
    l: int, gamma: float, mu: float, rho: float, R0: float,
    mu_outer: float, rho_outer: float,
) -> float:
    """Leading-order two-fluid damping rate at small viscosity (3D).

    The tangential velocities of the two inviscid potential flows do not
    match at the interface; the oscillatory boundary layers that
    reconcile them dissipate at ``O(sqrt(mu))``, which dominates Lamb's
    ``O(mu)`` bulk rate as ``mu -> 0``:

        beta_bl = (2l+1)^2 sqrt(omega mu mu_o rho rho_o)
                  / ( 2 sqrt(2) R0 [ l rho_o + (l+1) rho ]
                      [ sqrt(mu rho) + sqrt(mu_o rho_o) ] )

    with ``omega`` the inviscid two-fluid frequency
    (``rayleigh_frequency(..., rho_outer=)``).  The frequency is lowered
    by the same amount, ``omega - beta_bl``.

    Source: the boundary-layer result of Miller & Scriven (1968), in the
    form quoted by Marston, J. Acoust. Soc. Am. 67:15 (1980) and
    Prosperetti (1980); written from memory, equation numbers not
    verified against the sources.  Verified here against the root of
    :func:`two_fluid_dispersion_det_3d`: with both viscosities of the
    case scaled by 1e-5 the root is ``-0.017267 + 16.497246i`` and this
    formula gives 0.017210 (0.33 % apart, the difference is the next
    order, linear in the scale) and ``omega - beta_bl`` = 16.497246.
    """
    omega = rayleigh_frequency(l, gamma, rho, R0, dim=3, rho_outer=rho_outer)
    return float(
        (2 * l + 1) ** 2 * np.sqrt(omega * mu * mu_outer * rho * rho_outer)
        / (2 * np.sqrt(2.0) * R0 * (l * rho_outer + (l + 1) * rho)
           * (np.sqrt(mu * rho) + np.sqrt(mu_outer * rho_outer))))


def perturbation_surface_energy_3d(
    R0: float, epsilon: float, l: int, gamma: float,
) -> float:
    """Free energy of the 3D perturbation ``R0 (1 + epsilon P_l(cos
    theta))`` at constant volume, to leading order in epsilon:
    ``gamma 2 pi R0^2 epsilon^2 (l - 1)(l + 2) / (2 l + 1)``.

    Derivation: with ``int P_l^2 dOmega = 4 pi / (2l+1)`` the area of
    ``r = R0 (1 + a0 + epsilon P_l)`` is ``4 pi R0^2 [1 + 2 a0 +
    epsilon^2 (1 + l(l+1)/2) / (2l+1)]`` and its volume ``(4 pi R0^3 /
    3) [1 + 3 a0 + 3 epsilon^2 / (2l+1)]``; the volume of the sphere
    fixes ``a0 = -epsilon^2 / (2l+1)``, which leaves an area excess of
    ``2 pi R0^2 epsilon^2 (l-1)(l+2) / (2l+1)``.  (laneT's hand
    estimate, here derived and tested by quadrature.)

    This is the energy bound of the KE gate (``add_two_fluid_ke_gate(...,
    dim=3)``): a run started from rest cannot hold more kinetic energy.
    Not included: the setup applies the shape WITHOUT ``a0``, so the
    droplet has ``3 epsilon^2 / (2l+1)`` more volume than the sphere
    whose mass it carries.  Its area excess is then ``gamma 2 pi R0^2
    epsilon^2 (l^2 + l + 2) / (2l+1)`` (twice the constant-volume value
    for l = 2), of which the part beyond this function is paid back as
    pressure work only if the droplet is compressed to the sphere's
    volume, and the elastic energy of that compression is ``K V (3
    epsilon^2 / (2l+1))^2 / 2`` (3.8e-9 J for the case, 6 % of this
    function's 6.283e-8 J).  The shape ``'cos'`` is not the mode (4/3 of
    it plus an l = 0 part): the bound does not apply to it.
    """
    return float(gamma * 2 * np.pi * R0 ** 2 * epsilon ** 2
                 * (l - 1) * (l + 2) / (2 * l + 1))


def two_fluid_dispersion_det_3d(
    s: complex, l: int, gamma: float, mu: float, rho: float, R0: float,
    mu_outer: float, rho_outer: float,
) -> complex:
    """Determinant of the 3D two-fluid viscous normal-mode system.

    Formulation (linearised incompressible Navier-Stokes about rest,
    perturbations ``~ exp(s t) Y_l``; the relation does not depend on
    the azimuthal number).  A solenoidal poloidal field is written with
    one radial function ``f(r)`` per phase,

        u_r = l(l+1) f / r  Y_l,     u_t = (f' + f / r)  r grad Y_l,

    (``u = curl curl (r f Y_l e_r)``), and ``rho s u = -grad p + mu
    lap u`` splits into a potential part (``u = grad phi``, ``p = -rho s
    phi``) and a vortical part without pressure, ``(lap - q^2) u = 0``
    with ``q^2 = rho s / mu``.  Radial parts, normalised at ``r = R0``:

    - inner (regular at 0):  ``A (r/R)^l + B i_l(q_i r) / i_l(q_i R)``
    - outer (decaying):      ``C (R/r)^(l+1) + D k_l(q_o r) / k_l(q_o R)``

    with the modified spherical Bessel functions ``i_l(z) ~ I_(l+1/2)(z)
    / sqrt(z)``, ``k_l(z) ~ K_(l+1/2)(z) / sqrt(z)`` (the spherical
    Bessel / Hankel functions of imaginary argument).  The potential
    parts carry ``p_i = -rho s (l+1) A (r/R)^l`` and ``p_o = +rho_o s l
    C (R/r)^(l+1)``.  Four conditions at ``r = R0`` (sharp interface, no
    gravity, unbounded outer phase):

    1. ``u_r`` continuous:   ``f_i = f_o``
    2. ``u_t`` continuous:   ``f_i' = f_o'``
    3. tangential stress ``mu [r d/dr(u_t / r) + u_r / r]`` continuous:
       ``mu [f'' + (l-1)(l+2) f / R^2]`` matches
    4. normal stress jump balances the perturbation curvature:
       ``(-p_o + 2 mu_o du_r/dr) - (-p_i + 2 mu du_r/dr)
       = gamma (l-1)(l+2) eta / R^2`` with kinematic ``s eta = u_r(R)``

    Roots of ``det = 0`` are the growth rates ``s`` (``Re s < 0``:
    decay).  Limits reproduced by the roots (tested):

    - inviscid: ``s = +- i omega``, ``omega^2 = gamma l (l+1)(l-1)(l+2)
      / (R^3 ((l+1) rho + l rho_o))`` (Lamb 1932; follows from row 4
      with ``A = C``, ``B = D = 0``);
    - vanishing outer phase, weak viscosity: ``Re s -> -(l-1)(2l+1) mu /
      (rho R^2)`` (Lamb 1932, the single-fluid decay);
    - two fluids, weak viscosity: :func:`boundary_layer_damping_rate_3d`
      (Miller & Scriven 1968);
    - vanishing inertia (creeping flow), l = 2: ``s -> -40 gamma (lam +
      1) / (mu_o R (2 lam + 3)(19 lam + 16))``, ``lam = mu / mu_o``, the
      small-deformation retraction rate of a drop in Stokes flow (the
      closed form used in drop-retraction tensiometry; written from
      memory, source equation not verified).  This root approaches the
      negative real axis, the branch cut of ``q = sqrt(rho s / mu)``.

    Equation numbers in the sources: not verified against the sources
    (module docstring).
    """
    s = complex(s)
    if s == 0:
        return complex(np.nan)
    q_i = np.sqrt(s * rho / mu)
    q_o = np.sqrt(s * rho_outer / mu_outer)
    x = q_i * R0
    y = q_o * R0
    # f'/f at R0 of the normalised vortical parts: i_l'/i_l =
    # I_nu'/I_nu - 1/(2z), nu = l + 1/2 (the 1/sqrt(z) prefactor)
    p2 = q_i * (_bessel_ratio_iv(l + 0.5, x) - 0.5 / x)
    p4 = q_o * (_bessel_ratio_kv(l + 0.5, y) - 0.5 / y)
    # T[f] = f'' + (l-1)(l+2) f/R^2 (tangential stress operator) on the
    # four normalised basis functions at r = R0; for the vortical parts
    # f'' = -2 f'/r + (q^2 + l(l+1)/r^2) f
    T1 = 2 * (l * l - 1) / R0 ** 2
    T2 = (x ** 2 + 2 * (l * l + l - 1)) / R0 ** 2 - 2 * p2 / R0
    T3 = 2 * l * (l + 2) / R0 ** 2
    T4 = (y ** 2 + 2 * (l * l + l - 1)) / R0 ** 2 - 2 * p4 / R0
    g = gamma * (l - 1) * (l + 2) / (s * R0 ** 3)
    M = np.zeros((4, 4), dtype=complex)
    M[0] = [1, 1, -1, -1]                           # u_r continuity
    M[1] = [l / R0, p2, (l + 1) / R0, -p4]          # u_t continuity
    M[2] = [mu * T1, mu * T2, -mu_outer * T3, -mu_outer * T4]
    # normal stress, divided by l(l+1); du_r/dr = l(l+1) (f'/R - f/R^2)
    M[3, 0] = -rho * s / l - 2 * mu * (l - 1) / R0 ** 2 - g
    M[3, 1] = -2 * mu * (p2 / R0 - 1 / R0 ** 2) - g
    M[3, 2] = -rho_outer * s / (l + 1) - 2 * mu_outer * (l + 2) / R0 ** 2
    M[3, 3] = 2 * mu_outer * (p4 / R0 - 1 / R0 ** 2)
    # Row scalings (roots unaffected; conditioning only)
    M[1] *= R0
    M[2] *= R0 ** 2 / max(mu, mu_outer)
    M[3] *= R0 ** 2 * l / (rho * max(abs(s), 1.0))
    return complex(np.linalg.det(M))


def two_fluid_dispersion_roots_3d(
    l: int, gamma: float, mu: float, rho: float, R0: float,
    mu_outer: float, rho_outer: float,
) -> list[complex]:
    """Decaying roots of the 3D two-fluid dispersion relation, least
    damped first, folded to ``Im s >= 0`` (the search of
    ``two_fluid_dispersion_roots_2d`` on
    :func:`two_fluid_dispersion_det_3d`).

    All four fluid parameters must be positive; use tiny-but-finite
    outer values to probe the single-fluid limit (done in the tests).
    """
    if min(mu, rho, mu_outer, rho_outer) <= 0:
        raise ValueError(
            "two_fluid_dispersion_roots_3d requires mu, rho, mu_outer, "
            "rho_outer > 0 (use lamb_damping_rate/rayleigh_frequency "
            "for the single-fluid problem)."
        )
    omega = rayleigh_frequency(l, gamma, rho, R0, dim=3, rho_outer=rho_outer)
    S = max(omega, mu / (rho * R0 ** 2), mu_outer / (rho_outer * R0 ** 2))

    def f(s):
        return two_fluid_dispersion_det_3d(
            s, l, gamma, mu, rho, R0, mu_outer, rho_outer)

    return _dispersion_roots(f, S)


def two_fluid_omega_beta_3d(
    l: int, gamma: float, mu: float, rho: float, R0: float,
    mu_outer: float, rho_outer: float,
) -> tuple[float, float]:
    """Effective ``(omega, beta)`` of the least-damped 3D two-fluid mode
    (the mapping of ``two_fluid_omega_beta_2d``: a complex pair ``s =
    -beta +- i w_d`` gives ``beta = -Re s``, ``omega = |s|``).

    For the case parameters (rho 800/1000, mu 0.5/0.1, gamma 0.05, R0
    0.01, l = 2) the root is ``s = -8.600434546571 + 4.719471111905i``:
    ``omega = 9.810243726124``, ``beta = 8.600434546571``, weakly
    oscillatory.  The numbers the 3D score has used so far are two
    different approximations of it:

    - ``omega = 16.514456476895408`` is the INVISCID two-fluid frequency
      (Lamb; the runner calls it Miller-Scriven after its inertia term):
      exact for ``mu = mu_o = 0``, 3.5 times the root's ``w_d`` 4.7195
      and 1.68 times its ``|s|``;
    - ``beta = 31.25`` is Lamb's weak-viscosity decay rate of a drop
      WITHOUT outer fluid, ``(l-1)(2l+1) mu / (rho R^2)``: 3.63 times the
      root's 8.6004, and applied outside its range (it needs ``beta <<
      omega``).

    Together they make an overdamped oscillator with rates 4.7201 and
    57.78 1/s whose started-from-rest ``R_max(t)`` stays within 0.061
    eps R0 of this reference on the scored horizon 0.16 s (it lies
    below it, most at 0.069 s; +0.012 at the end; l2 of the difference
    0.040), although neither number is close.  The kinetic energy
    histories differ: ``x'(t)^2`` peaks at 0.0472 s for the pair (16.51,
    31.25) and at 0.1063 s for the root.
    """
    return _omega_beta_from_roots(two_fluid_dispersion_roots_3d(
        l, gamma, mu, rho, R0, mu_outer, rho_outer))
