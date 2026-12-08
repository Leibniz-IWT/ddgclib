"""Pluggable dynamic contact-angle models.

Every model is written in **two equivalent forms** so that it can be used
both by reduced (Washburn-type) models and by the discrete energy-gradient
contact-line force of ``_contact_line_force.py``:

1. *Forward form* ``theta_d(U)``: the dynamic contact angle at contact-line
   speed ``U`` (``U > 0`` advancing, i.e. the wetted solid area grows).
   This is how the semi-empirical literature (Cox-Voinov, Kistler, MKT)
   states the models and how a Washburn ODE consumes them:
   ``P_cap = 2 gamma cos(theta_d(hdot)) / R``.

2. *Inverse / mobility form* ``contact_line_speed(theta_geom)``: the speed
   at which the contact line moves when the **geometric** (apparent,
   discrete) angle is ``theta_geom``.  This is the form a sharp-interface
   solver needs: the geometric angle is *measured* on the mesh from the
   discrete energy gradient (no angle is prescribed), and the model
   returns the contact-line velocity.  For the linear friction law this
   is exactly the Generalized Navier Boundary Condition (GNBC) in its
   quasi-steady form (Fullana, Fricke, Bothe, Zaleski et al. 2024):

       zeta * U_cl = gamma * (cos theta_e - cos theta_d),   zeta = beta * eps.

   Prescribed-angle models (static angle, measured CA(t)) have no
   intrinsic mobility; their inverse form is a numerical penalty
   relaxation ``U = gamma (cos theta_target - cos theta_geom) / zeta_num``
   which enforces ``theta_geom -> theta_target`` for stiff ``zeta_num``.

Sign conventions
----------------
``theta`` is measured through the liquid.  ``U > 0`` means the contact
line advances over dry solid (capillary rise).  For every velocity
dependent model ``theta_d`` increases with ``U`` and therefore
``contact_line_speed`` increases with ``theta_geom`` (an interface that
is flatter than its dynamic-equilibrium angle drives the line forward).

Registry
--------
Models are registered in ``contact_angle_models`` (a ddgclib
``MethodRegistry``) and can be instantiated by name with
``make_contact_angle_model``::

    m = make_contact_angle_model('cox-voinov', theta_e_deg=10, gamma=0.0728,
                                 mu=1.1e-3, ln_L_over_lambda=9.2)
    m.theta_d(0.1)               # rad
    m.contact_line_speed(0.5)    # m/s

References
----------
- Cox (1986) JFM 168; Voinov (1976) Fluid Dyn. 11.
- Kistler (1993) in *Wettability* (Berg ed.), Hoffman (1975) JCIS 50.
- Blake & Haynes (1969) JCIS 30 (molecular-kinetic theory).
- Qian, Wang & Sheng (2003) PRE 68 (GNBC).
- Fullana, Kulkarni, Fricke, Popinet, Afkhami, Bothe & Zaleski (2024),
  arXiv:2411.10762 (contact-region GNBC, ``zeta = beta * eps``).
- Fricke, Koehne & Bothe (2019) Physica D 394 (kinematic evolution
  equation for the contact angle).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np
from scipy.optimize import brentq

from ddgclib.operators._registry import MethodRegistry

__all__ = [
    "DynamicContactAngleModel",
    "StaticAngle",
    "ExperimentalAngle",
    "LinearFriction",
    "CoxVoinov",
    "Kistler",
    "BlakeMKT",
    "MolecularKineticEnergy",
    "InterfaceRateDissipation",
    "work_of_adhesion_fowkes",
    "hoffman_function",
    "hoffman_inverse",
    "contact_angle_models",
    "make_contact_angle_model",
]

_K_B: float = 1.380649e-23  # Boltzmann constant [J/K]
_THETA_MIN: float = 1e-6     # rad, keeps arccos/atan branches away from 0
_THETA_MAX: float = math.pi - 1e-6


def _clip_angle(theta: float) -> float:
    return float(min(max(theta, _THETA_MIN), _THETA_MAX))


class DynamicContactAngleModel(ABC):
    """Abstract dynamic contact-angle model.

    Parameters
    ----------
    theta_e_deg : float
        Equilibrium (static) contact angle through the liquid [deg].
    gamma : float
        Liquid-gas surface tension [N/m].
    mu : float
        Liquid dynamic viscosity [Pa s] (used by models that scale with
        the capillary number ``Ca = mu U / gamma``).
    """

    #: registry key
    name: str = "abstract"
    #: whether ``theta_d`` depends on ``U`` (False for prescribed angles)
    velocity_dependent: bool = True

    def __init__(self, theta_e_deg: float, gamma: float, mu: float) -> None:
        self.theta_e = math.radians(theta_e_deg)
        self.gamma = float(gamma)
        self.mu = float(mu)

    # -- forward form -------------------------------------------------------
    @abstractmethod
    def theta_d(self, U: float, t: float = 0.0) -> float:
        """Dynamic contact angle [rad] at contact-line speed ``U`` [m/s]."""

    def cos_theta_d(self, U: float, t: float = 0.0) -> float:
        return math.cos(self.theta_d(U, t))

    # -- inverse / mobility form --------------------------------------------
    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        """Contact-line speed [m/s] for geometric angle ``theta_geom`` [rad].

        Default: numerical inversion of ``theta_d`` (monotone bracket).
        Subclasses override with closed forms where available.
        """
        if not self.velocity_dependent:
            raise NotImplementedError(
                f"{self.name}: prescribed-angle model has no intrinsic "
                "contact-line mobility; construct it with zeta_numerical to "
                "use the penalty relaxation form."
            )
        theta_geom = _clip_angle(theta_geom)
        f = lambda U: self.theta_d(U, t) - theta_geom  # noqa: E731
        U_scale = self.gamma / self.mu
        lo, hi = -U_scale, U_scale
        # expand bracket if needed (theta_d monotone increasing in U)
        for _ in range(60):
            if f(lo) <= 0.0 <= f(hi):
                break
            lo *= 2.0
            hi *= 2.0
        else:
            raise RuntimeError(f"{self.name}: could not bracket theta_geom")
        return float(brentq(f, lo, hi, xtol=1e-14 * U_scale, rtol=1e-12))

    # -- energy-gradient interface -----------------------------------------
    def cos_theta_target(self, U: float, t: float = 0.0) -> float:
        """``cos`` of the angle that enters the wetted-area term of the
        discrete energy gradient: ``F_par = gamma * l * (cos theta_target
        - cos theta_geom)``.  Equals ``cos theta_d(U)``."""
        return self.cos_theta_d(U, t)

    # -- angle-free (force) form --------------------------------------------
    def contact_line_speed_from_force(self, f: float, t: float = 0.0) -> float:
        """Contact-line speed from the unbalanced Young force per unit
        length ``f`` [N/m] (the wall-parallel discrete energy gradient of
        the contact vertex divided by its dual segment length, evaluated
        with the equilibrium surface energies: ``f = F_par . m / l``).

        No angle enters: ``f = gamma_LV g.m/l + (gamma_SV - gamma_SL)``
        is a balance of the three surface energies on the complex.  The
        default implementation maps ``f`` back to the geometric angle
        through the Young identity ``f = gamma (cos theta_e - cos
        theta_geom)`` (exact on the discrete model) and calls
        :meth:`contact_line_speed`; models with a native force law
        (linear friction, molecular-kinetic) override it.
        """
        c = math.cos(self.theta_e) - f / self.gamma
        return self.contact_line_speed(_clip_angle(math.acos(min(max(c, -1.0), 1.0))), t)

    def params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "theta_e_deg": math.degrees(self.theta_e),
            "gamma": self.gamma,
            "mu": self.mu,
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        p = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v!r}"
                      for k, v in self.params().items() if k != "name")
        return f"{type(self).__name__}({p})"


class _PenaltyMixin:
    """Inverse form for prescribed-angle models: numerical relaxation."""

    zeta_numerical: float | None

    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        if self.zeta_numerical is None:
            raise NotImplementedError(
                f"{self.name}: pass zeta_numerical=<Pa s> to use the penalty "
                "mobility form U = gamma (cos theta_target - cos theta_geom) / zeta."
            )
        return (self.gamma * (self.cos_theta_d(0.0, t) - math.cos(theta_geom))
                / self.zeta_numerical)


class StaticAngle(_PenaltyMixin, DynamicContactAngleModel):
    """Constant (equilibrium) contact angle ``theta_d = theta_e``."""

    name = "static"
    velocity_dependent = False

    def __init__(self, theta_e_deg: float, gamma: float, mu: float,
                 zeta_numerical: float | None = None) -> None:
        super().__init__(theta_e_deg, gamma, mu)
        self.zeta_numerical = zeta_numerical

    def theta_d(self, U: float, t: float = 0.0) -> float:
        return self.theta_e

    def params(self) -> dict[str, Any]:
        return {**super().params(), "zeta_numerical": self.zeta_numerical}


class ExperimentalAngle(_PenaltyMixin, DynamicContactAngleModel):
    """Measured dynamic contact angle ``theta_d = theta_exp(t)`` (data driven).

    ``theta_deg_of_t`` is any callable ``t -> theta [deg]`` (e.g.
    ``ExperimentalDrive.theta_exp_deg`` from ``cases_dynamic/capillary_rise``).
    """

    name = "experimental"
    velocity_dependent = False

    def __init__(self, theta_e_deg: float, gamma: float, mu: float,
                 theta_deg_of_t: Callable[[float], float],
                 zeta_numerical: float | None = None) -> None:
        super().__init__(theta_e_deg, gamma, mu)
        self._theta_of_t = theta_deg_of_t
        self.zeta_numerical = zeta_numerical

    def theta_d(self, U: float, t: float = 0.0) -> float:
        return _clip_angle(math.radians(float(self._theta_of_t(t))))

    def params(self) -> dict[str, Any]:
        return {**super().params(), "zeta_numerical": self.zeta_numerical}


class LinearFriction(DynamicContactAngleModel):
    """Linear contact-line friction (GNBC quasi-steady / linear MKT).

    ::

        zeta * U = gamma * (cos theta_e - cos theta_d)

    ``zeta`` [Pa s] is the contact-line friction coefficient.  In the
    contact-region GNBC of Fullana et al. (2024) ``zeta = beta * eps``
    with ``beta`` the Navier friction coefficient and ``eps`` the width of
    the contact region.  Lunowa et al. (2022) use the same law in
    non-dimensional form (``cos theta_d = cos theta_s - eta Ca v``).

    This is the model that the *energy-gradient* contact-line force
    reproduces when combined with an explicit friction term
    ``-zeta * l_i * u_cl`` on each contact vertex.
    """

    name = "linear-friction"

    def __init__(self, theta_e_deg: float, gamma: float, mu: float,
                 zeta: float) -> None:
        super().__init__(theta_e_deg, gamma, mu)
        if zeta <= 0.0:
            raise ValueError("zeta must be > 0")
        self.zeta = float(zeta)

    @classmethod
    def from_cr_gnbc(cls, theta_e_deg: float, gamma: float, mu: float,
                     beta: float, eps: float) -> "LinearFriction":
        """Construct from Navier friction ``beta`` and contact-region width
        ``eps`` (``zeta = beta * eps``)."""
        return cls(theta_e_deg, gamma, mu, zeta=beta * eps)

    @classmethod
    def from_molecular_kinetic(cls, theta_e_deg: float, gamma: float, mu: float,
                               rho: float, molar_mass: float, lam: float = 0.317e-9,
                               T: float = 293.15, T_ref: float | None = None,
                               W_a_ref: float | None = None) -> "LinearFriction":
        """Predict ``zeta`` from the fluid properties (Blake & De Coninck 2002).

        Molecular-kinetic theory with Eyring's viscosity eliminating the
        viscous part of the activation free energy::

            zeta = mu (v_m / lam^3) exp( lam^2 gamma (1 + cos theta_e) / (k_B T) )

        with ``v_m = molar_mass / (rho N_A)`` the molecular volume and
        ``lam`` the adsorption-site spacing.  ``lam = 0.317 nm`` is the
        single value that reproduces the water / soltrol / glycerol
        capillary-rise fits within a factor 1.3 (leave-one-fluid-out 1.55),
        see ``ZETA_SCALING.md``.  ``molar_mass`` in kg/mol.  ``T_ref`` /
        ``W_a_ref`` freeze the exponential at a calibration state (see
        ``MolecularKineticEnergy``: the measured temperature dependence is
        ``zeta`` proportional to ``mu(T)`` with a constant factor).
        """
        N_A = 6.02214076e23
        v_m = molar_mass / (rho * N_A)
        W_a = gamma * (1.0 + math.cos(math.radians(theta_e_deg)))
        T_exp = T if T_ref is None else T_ref
        W_exp = W_a if W_a_ref is None else W_a_ref
        zeta = mu * (v_m / lam ** 3) * math.exp(lam * lam * W_exp / (_K_B * T_exp))
        return cls(theta_e_deg, gamma, mu, zeta=zeta)

    def theta_d(self, U: float, t: float = 0.0) -> float:
        c = math.cos(self.theta_e) - self.zeta * U / self.gamma
        return _clip_angle(math.acos(min(max(c, -1.0), 1.0)))

    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        return self.gamma * (math.cos(self.theta_e) - math.cos(theta_geom)) / self.zeta

    def contact_line_speed_from_force(self, f: float, t: float = 0.0) -> float:
        return f / self.zeta

    def params(self) -> dict[str, Any]:
        return {**super().params(), "zeta": self.zeta}


class CoxVoinov(DynamicContactAngleModel):
    """Cox-Voinov hydrodynamic model.

    ::

        theta_d^3 = theta_e^3 + 9 Ca ln(L / lambda),   Ca = mu U / gamma

    ``ln_L_over_lambda`` is the logarithm of the macroscopic-to-slip
    length ratio (typically 8-12 for millimetre menisci).  Valid for
    ``theta_d`` well below ``3 pi / 4``.  On the receding branch the
    angle vanishes at ``Ca = -theta_e^3 / (9 ln)`` (film entrainment);
    beyond that ``theta_d`` is clipped to ``_THETA_MIN``.
    """

    name = "cox-voinov"

    def __init__(self, theta_e_deg: float, gamma: float, mu: float,
                 ln_L_over_lambda: float = 9.2) -> None:
        super().__init__(theta_e_deg, gamma, mu)
        if ln_L_over_lambda <= 0.0:
            raise ValueError("ln_L_over_lambda must be > 0")
        self.ln_L_over_lambda = float(ln_L_over_lambda)

    def theta_d(self, U: float, t: float = 0.0) -> float:
        Ca = self.mu * U / self.gamma
        cube = self.theta_e ** 3 + 9.0 * Ca * self.ln_L_over_lambda
        return _clip_angle(math.copysign(abs(cube) ** (1.0 / 3.0), cube))

    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        Ca = (theta_geom ** 3 - self.theta_e ** 3) / (9.0 * self.ln_L_over_lambda)
        return self.gamma * Ca / self.mu

    def params(self) -> dict[str, Any]:
        return {**super().params(), "ln_L_over_lambda": self.ln_L_over_lambda}


def hoffman_function(x: float) -> float:
    """Hoffman function ``f_H(x)`` as fitted by Kistler (1993) [rad].

    ::

        f_H(x) = arccos{ 1 - 2 tanh[ 5.16 ( x / (1 + 1.31 x^0.99) )^0.706 ] }
    """
    x = max(float(x), 0.0)
    if x == 0.0:
        return 0.0
    y = 5.16 * (x / (1.0 + 1.31 * x ** 0.99)) ** 0.706
    return math.acos(min(max(1.0 - 2.0 * math.tanh(y), -1.0), 1.0))


def hoffman_inverse(theta: float) -> float:
    """Inverse Hoffman function: ``x`` with ``f_H(x) = theta`` [rad]."""
    theta = float(theta)
    if theta <= 0.0:
        return 0.0
    if theta >= math.pi - 1e-12:
        return float("inf")
    hi = 1.0
    while hoffman_function(hi) < theta:
        hi *= 10.0
        if hi > 1e30:
            return float("inf")
    return float(brentq(lambda x: hoffman_function(x) - theta, 0.0, hi,
                        xtol=1e-16, rtol=1e-14))


class Kistler(DynamicContactAngleModel):
    """Kistler (1993) empirical model based on the Hoffman function.

    ::

        theta_d = f_H( Ca + f_H^{-1}(theta_e) ),      Ca = mu U / gamma

    No free parameter beyond ``theta_e`` (advancing).  For ``U < 0`` the
    receding branch ``f_H(f_H^{-1}(theta_e) - |Ca|)`` is used.
    """

    name = "kistler"

    def __init__(self, theta_e_deg: float, gamma: float, mu: float) -> None:
        super().__init__(theta_e_deg, gamma, mu)
        self._x_e = hoffman_inverse(self.theta_e)

    def theta_d(self, U: float, t: float = 0.0) -> float:
        Ca = self.mu * U / self.gamma
        return _clip_angle(hoffman_function(self._x_e + Ca))

    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        Ca = hoffman_inverse(_clip_angle(theta_geom)) - self._x_e
        return self.gamma * Ca / self.mu

    def params(self) -> dict[str, Any]:
        return {**super().params(), "x_e": self._x_e}


class BlakeMKT(DynamicContactAngleModel):
    """Molecular-kinetic theory (Blake & Haynes 1969), non-linear friction.

    ::

        U = 2 K0 lam sinh[ gamma lam^2 (cos theta_e - cos theta_d) / (2 k_B T) ]

    ``K0`` [1/s] is the equilibrium jump frequency, ``lam`` [m] the jump
    length and ``T`` [K] the temperature.  For small arguments this is the
    linear friction law with ``zeta = k_B T / (K0 lam^3)``.
    """

    name = "blake-mkt"

    def __init__(self, theta_e_deg: float, gamma: float, mu: float,
                 K0: float, lam: float, T: float = 293.15) -> None:
        super().__init__(theta_e_deg, gamma, mu)
        self.K0, self.lam, self.T = float(K0), float(lam), float(T)

    @property
    def zeta_linear(self) -> float:
        """Small-speed equivalent linear friction coefficient [Pa s]."""
        return _K_B * self.T / (self.K0 * self.lam ** 3)

    def theta_d(self, U: float, t: float = 0.0) -> float:
        arg = U / (2.0 * self.K0 * self.lam)
        c = math.cos(self.theta_e) - 2.0 * _K_B * self.T * math.asinh(arg) / (
            self.gamma * self.lam ** 2)
        return _clip_angle(math.acos(min(max(c, -1.0), 1.0)))

    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        a = self.gamma * self.lam ** 2 * (math.cos(self.theta_e)
                                         - math.cos(theta_geom)) / (2.0 * _K_B * self.T)
        return 2.0 * self.K0 * self.lam * math.sinh(a)

    def contact_line_speed_from_force(self, f: float, t: float = 0.0) -> float:
        return 2.0 * self.K0 * self.lam * math.sinh(f * self.lam ** 2 / (2.0 * _K_B * self.T))

    def params(self) -> dict[str, Any]:
        return {**super().params(), "K0": self.K0, "lam": self.lam, "T": self.T,
                "zeta_linear": self.zeta_linear}


_N_A: float = 6.02214076e23


def work_of_adhesion_fowkes(gamma_l_d: float, gamma_l_p: float,
                            gamma_s_d: float, gamma_s_p: float) -> float:
    """Owens-Wendt / Fowkes combining rule for the work of adhesion
    ``W_a = gamma_LV + gamma_SV - gamma_SL = 2 (sqrt(g_s^d g_l^d) + sqrt(g_s^p g_l^p))``
    from the dispersive / polar components of the liquid and solid surface
    energies [N/m].  This is the route to a contact-line model with no
    measured angle at all: ``gamma_SV - gamma_SL = W_a - gamma_LV``."""
    return 2.0 * (math.sqrt(gamma_s_d * gamma_l_d) + math.sqrt(gamma_s_p * gamma_l_p))


class MolecularKineticEnergy(DynamicContactAngleModel):
    """Angle-free molecular-kinetic contact line built from the three
    surface energies (Blake & Haynes 1969; Blake & De Coninck 2002).

    Inputs are the liquid-gas tension ``gamma_lv`` and the solid energy
    difference ``delta_gamma = gamma_SV - gamma_SL`` (or, equivalently, the
    work of adhesion ``W_a = gamma_lv + delta_gamma``), the viscosity,
    density, molar mass, site spacing ``lam`` and temperature.  Nothing is
    fitted: the equilibrium jump frequency follows from the Eyring
    viscosity and the solid-liquid activation barrier ``lam^2 W_a``,

        K0 = k_B T / (mu v_m) exp(-lam^2 W_a / k_B T),   v_m = M / (rho N_A),

    and the contact line moves under the unbalanced Young force per unit
    length ``f`` (the discrete energy gradient of the complex) as

        U_cl = 2 K0 lam sinh( f lam^2 / (2 k_B T) ).

    Small forces give the linear friction law with
    ``zeta = k_B T / (K0 lam^3) = mu (v_m / lam^3) exp(lam^2 W_a / k_B T)``
    (``LinearFriction.from_molecular_kinetic``).  The angles are *derived*:
    ``cos theta_e = delta_gamma / gamma_lv`` (Young) and
    ``cos theta_d(U) = cos theta_e - f(U) / gamma_lv``.
    """

    name = "mkt-energy"

    def __init__(self, gamma_lv: float, delta_gamma: float, mu: float, rho: float,
                 molar_mass: float, lam: float = 0.317e-9, T: float = 293.15,
                 T_ref: float | None = None, W_a_ref: float | None = None) -> None:
        """``T_ref`` / ``W_a_ref``: state at which the solid-liquid factor
        ``exp(lam^2 W_a / k_B T)`` is evaluated.  ``None`` (Blake & De
        Coninck as published) evaluates it at the current ``T`` and ``W_a``,
        so ``zeta/mu`` falls with temperature like an Arrhenius factor.  The
        only dynamic temperature series found (Blake & Batts 2019, DBP on
        PET, 15-55 C, ``lit/Blake2019.pdf`` Table 2) has ``zeta/mu``
        constant within 3 % while ``W_a`` falls by 12 %: the solid-liquid
        factor is a constant of the pair.  Passing the calibration state
        (``T_ref``, ``W_a_ref``) freezes the factor there, and temperature
        then enters only through ``mu(T)``, ``rho(T)`` and the ``k_B T`` of
        the sinh law (``lit_comparison.py`` Section 1)."""
        cos_e = delta_gamma / gamma_lv
        if not -1.0 <= cos_e <= 1.0:
            raise ValueError("gamma_SV - gamma_SL must lie in [-gamma_lv, gamma_lv] "
                             "(partial wetting)")
        super().__init__(math.degrees(math.acos(cos_e)), gamma_lv, mu)
        self.delta_gamma = float(delta_gamma)
        self.rho, self.molar_mass = float(rho), float(molar_mass)
        self.lam, self.T = float(lam), float(T)
        self.T_ref = None if T_ref is None else float(T_ref)
        self.W_a_ref = None if W_a_ref is None else float(W_a_ref)
        self.v_m = self.molar_mass / (self.rho * _N_A)
        self.W_a = gamma_lv + delta_gamma
        T_exp = self.T if self.T_ref is None else self.T_ref
        W_exp = self.W_a if self.W_a_ref is None else self.W_a_ref
        self.K0 = (_K_B * self.T / (self.mu * self.v_m)) * math.exp(
            -self.lam ** 2 * W_exp / (_K_B * T_exp))

    @property
    def zeta_linear(self) -> float:
        return _K_B * self.T / (self.K0 * self.lam ** 3)

    def force_of_speed(self, U: float) -> float:
        """Unbalanced Young force per unit length that drives speed ``U``."""
        return (2.0 * _K_B * self.T / self.lam ** 2) * math.asinh(U / (2.0 * self.K0 * self.lam))

    def contact_line_speed_from_force(self, f: float, t: float = 0.0) -> float:
        return 2.0 * self.K0 * self.lam * math.sinh(f * self.lam ** 2 / (2.0 * _K_B * self.T))

    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        return self.contact_line_speed_from_force(
            self.gamma * (math.cos(self.theta_e) - math.cos(theta_geom)), t)

    def theta_d(self, U: float, t: float = 0.0) -> float:
        c = math.cos(self.theta_e) - self.force_of_speed(U) / self.gamma
        return _clip_angle(math.acos(min(max(c, -1.0), 1.0)))

    def params(self) -> dict[str, Any]:
        return {**super().params(), "delta_gamma": self.delta_gamma, "W_a": self.W_a,
                "rho": self.rho, "molar_mass": self.molar_mass, "lam": self.lam, "T": self.T,
                "T_ref": self.T_ref, "W_a_ref": self.W_a_ref, "v_m": self.v_m, "K0": self.K0,
                "zeta_linear": self.zeta_linear}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class InterfaceRateDissipation(DynamicContactAngleModel):
    """Three interfaces, each with its own energy and its own dissipation.

    The contact vertex carries the three tensions of the discrete energy
    gradient.  Here each interfacial energy is rate dependent at the line
    (a surface dilatational viscosity of the freshly made or destroyed
    interface)::

        gamma_k^dyn = gamma_k + zeta_k * (dA_k/dt) / l ,   k in {SL, SV, LV}

    with the area rates per unit line length that follow from the complex
    when the contact vertex moves at speed ``U`` along the wall tangent
    ``m``: ``+U`` (solid-liquid), ``-U`` (solid-vapour) and ``c U``
    (liquid-vapour), ``c = -(g . m)/l`` being the wall-parallel component of
    the unit liquid-vapour tension (``g = -dA_LV/dx``).  Inserting the
    dynamic energies in ``F = gamma_LV g + (gamma_SV - gamma_SL) l m`` and
    requiring the wall-parallel balance gives the force law::

        f = ( zeta_s + zeta_lv * w(c) ) U ,       c = (delta_gamma - f) / gamma_lv ,

    ``zeta_s = zeta_SL + zeta_SV`` (only the sum acts for a rigid wall and
    one direction of motion; the two differ between advancing and
    receding) and ``w(c) = c^2`` (``lv_law='area-rate'``).  Equivalently
    it is the Onsager balance ``dPhi/dU = f l`` with the Rayleigh function
    ``Phi = l/2 sum_k zeta_k (dA_k/dt / l)^2``.  ``c`` is obtained from the
    energies and the force, not from an angle.

    ``lv_law='wedge'`` uses ``w(c) = c / sqrt(1 - c^2)`` instead: the
    viscous dissipation of the liquid wedge next to the line
    (de Gennes 1985, ``zeta_lv = 3 mu ln(L/lambda)``; small-slope form
    extended with the wall-parallel / wall-normal tension ratio).

    ``zeta_lv = 0`` is the linear friction law; the molecular-kinetic
    free-energy closure can supply ``zeta_s``.
    """

    name = "three-interface"

    def __init__(self, gamma_lv: float, delta_gamma: float, mu: float,
                 zeta_s: float, zeta_lv: float = 0.0, lv_law: str = "area-rate") -> None:
        cos_e = delta_gamma / gamma_lv
        if not -1.0 <= cos_e <= 1.0:
            raise ValueError("gamma_SV - gamma_SL must lie in [-gamma_lv, gamma_lv]")
        if zeta_s < 0.0 or zeta_lv < 0.0 or zeta_s + zeta_lv <= 0.0:
            raise ValueError("zeta_s, zeta_lv must be >= 0 and not both zero")
        if lv_law not in ("area-rate", "wedge"):
            raise ValueError("lv_law must be 'area-rate' or 'wedge'")
        super().__init__(math.degrees(math.acos(cos_e)), gamma_lv, mu)
        self.delta_gamma = float(delta_gamma)
        self.zeta_s, self.zeta_lv, self.lv_law = float(zeta_s), float(zeta_lv), lv_law

    def lv_weight(self, c: float) -> float:
        c = min(max(c, -1.0), 1.0)
        if self.lv_law == "area-rate":
            return c * c
        return max(c, 0.0) / max(math.sqrt(1.0 - c * c), 1e-6)

    def zeta_eff(self, c: float) -> float:
        """Total friction at wall-parallel tension component ``c``."""
        z = self.zeta_s + self.zeta_lv * self.lv_weight(c)
        return max(z, 1e-12 * (self.zeta_s + self.zeta_lv))

    def contact_line_speed_from_force(self, f: float, t: float = 0.0) -> float:
        return f / self.zeta_eff((self.delta_gamma - f) / self.gamma)

    def contact_line_speed(self, theta_geom: float, t: float = 0.0) -> float:
        return self.contact_line_speed_from_force(
            self.gamma * (math.cos(self.theta_e) - math.cos(theta_geom)), t)

    def theta_d(self, U: float, t: float = 0.0) -> float:
        """Forward form: the tension component ``c`` at which the force law
        is satisfied for speed ``U``, on the branch connected to equilibrium
        (the law can have a second root at obtuse configurations); if ``U``
        exceeds what the law can deliver, the configuration of maximum
        speed."""
        cos_e = math.cos(self.theta_e)
        if U == 0.0:
            return self.theta_e
        sgn = 1.0 if U > 0.0 else -1.0
        g = lambda c: sgn * (self.gamma * (cos_e - c) - self.zeta_eff(c) * U)  # noqa: E731
        end = -1.0 + 1e-12 if U > 0.0 else 1.0 - 1e-12
        cs = cos_e + (end - cos_e) * np.linspace(0.0, 1.0, 97)
        gs = [g(float(c)) for c in cs]              # g(cos_e) < 0 by construction
        k = next((i for i, v in enumerate(gs) if v >= 0.0), None)
        if k is None:
            c = float(cs[int(np.argmax(gs))])
        else:
            c = brentq(g, float(cs[k - 1]), float(cs[k]), xtol=1e-14)
        return _clip_angle(math.acos(min(max(c, -1.0), 1.0)))

    def dynamic_energies(self, U: float, c: float, gamma_sl: float = 0.0,
                         zeta_sl_fraction: float = 1.0) -> dict[str, float]:
        """Rate-dependent interfacial energies at the line for speed ``U``
        and tension component ``c`` (``area-rate`` law).  ``gamma_sl`` sets
        the arbitrary reference of the two solid energies and
        ``zeta_sl_fraction`` the unidentifiable split of ``zeta_s``."""
        z_sl = zeta_sl_fraction * self.zeta_s
        return {"gamma_LV": self.gamma + self.zeta_lv * c * U,
                "gamma_SL": gamma_sl + z_sl * U,
                "gamma_SV": gamma_sl + self.delta_gamma - (self.zeta_s - z_sl) * U}

    def params(self) -> dict[str, Any]:
        return {**super().params(), "delta_gamma": self.delta_gamma, "zeta_s": self.zeta_s,
                "zeta_lv": self.zeta_lv, "lv_law": self.lv_law}


contact_angle_models = MethodRegistry("dynamic_contact_angle")
for _cls in (StaticAngle, ExperimentalAngle, LinearFriction, CoxVoinov,
             Kistler, BlakeMKT, MolecularKineticEnergy, InterfaceRateDissipation):
    contact_angle_models.register(_cls.name, _cls)
contact_angle_models.register("gnbc", LinearFriction)        # alias
contact_angle_models.register("mkt-linear", LinearFriction)  # alias


def make_contact_angle_model(name: str, **kwargs: Any) -> DynamicContactAngleModel:
    """Instantiate a registered model by name."""
    return contact_angle_models[name](**kwargs)
