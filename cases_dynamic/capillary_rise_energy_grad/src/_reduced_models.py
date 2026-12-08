"""Reduced capillary-rise models driven by a dynamic contact-angle model.

Two levels, both integrating the same column momentum balance

    rho ( h hddot + hdot^2 ) = P_cap - rho g h - drag(h, hdot)

with Poiseuille drag ``8 mu h hdot / R^2`` (tube) or ``3 mu_2 h hdot / a^2``
(matched 2D slit, ``a = R/2``, ``mu_2 = 2 mu / 3``, identical dynamics).

Level A  ``rise_ode_model``  (Washburn + angle model, the literature route)
    ``P_cap = 2 gamma cos(theta_d(hdot, t)) / R``: the contact angle is a
    *function of the column speed* through the forward form of the model.

Level B  ``lumped_meniscus_solve``  (angle as a state, the GNBC route)
    The meniscus is a quasi-static spherical cap of angle ``theta`` (a
    state variable).  The cap curvature sets ``P_cap = 2 gamma cos theta / R``
    and the contact line moves with the *mobility* form of the model,
    ``U_cl = model.contact_line_speed(theta)``.  The kinematics of the cap
    (contact line height ``h_cl = h + R f(theta)``) close the system:

        dtheta/dt = ( U_cl(theta) - hdot ) / ( R f'(theta) ).

    This is the lumped (0-D) version of the Fricke-Koehne-Bothe kinematic
    evolution equation: the angle changes only because the contact line
    and the bulk interface move at different speeds.  For a linear
    friction law it is the quasi-steady contact-region GNBC of the
    Darmstadt group.  When the mobility is infinite (prescribed angle)
    Level B reduces to Level A.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from ._contact_angle_models import DynamicContactAngleModel
from ._meshes import arc_mean_offset, cap_mean_offset

__all__ = ["RiseParams", "params_from_drive", "rise_ode_model",
           "lumped_meniscus_solve", "l2_norm", "fit_scalar_parameter",
           "MOLAR_MASS"]

# molar masses [kg/mol] of the case fluids (molecular volume v_m = M/(rho N_A)
# of the molecular-kinetic models); Soltrol 170 is a C10-C13 isoparaffin mixture
MOLAR_MASS: dict[str, float] = {"water": 0.018015, "soltrol": 0.170, "glycerol": 0.09209}


@dataclass
class RiseParams:
    """Fluid / tube parameters (SI)."""

    rho: float
    mu: float
    gamma: float
    R: float
    theta_e_deg: float
    g: float = 9.81

    @property
    def a_slit(self) -> float:
        return 0.5 * self.R

    @property
    def mu_slit(self) -> float:
        return 2.0 * self.mu / 3.0

    def p_cap(self, cos_theta: float, dim: int = 3) -> float:
        if dim == 3:
            return 2.0 * self.gamma * cos_theta / self.R
        return self.gamma * cos_theta / self.a_slit

    def drag(self, h: float, hdot: float, dim: int = 3) -> float:
        if dim == 3:
            return 8.0 * self.mu * h * hdot / self.R ** 2
        return 3.0 * self.mu_slit * h * hdot / self.a_slit ** 2

    def mean_offset(self, theta: float, dim: int = 3) -> float:
        """``h_cl - h_mean`` of the quasi-static cap / arc."""
        if dim == 3:
            return cap_mean_offset(self.R, theta)
        return arc_mean_offset(self.a_slit, theta)

    def d_mean_offset(self, theta: float, dim: int = 3, eps: float = 1e-6) -> float:
        return (self.mean_offset(theta + eps, dim) - self.mean_offset(theta - eps, dim)) / (2.0 * eps)


def params_from_drive(drive, g: float = 9.81) -> RiseParams:
    """Build :class:`RiseParams` from ``cases_dynamic.capillary_rise``'s
    ``ExperimentalDrive``."""
    return RiseParams(rho=drive.rho, mu=drive.mu, gamma=drive.gamma, R=drive.R,
                      theta_e_deg=drive.theta_s_deg, g=g)


def l2_norm(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised L2 distance used throughout the capillary-rise cases."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.nanmean((a - b) ** 2)) / max(np.nanmax(b) - np.nanmin(b), 1e-12))


# ---------------------------------------------------------------------------
# Level A: Washburn + theta_d(hdot)
# ---------------------------------------------------------------------------
def rise_ode_model(params: RiseParams, model: DynamicContactAngleModel,
                   t0: float, t_end: float, h0: float, hdot0: float,
                   dim: int = 3, inertia: bool = True, n_eval: int = 400,
                   method: str = "LSODA") -> dict[str, np.ndarray]:
    """Integrate the reduced momentum balance with ``theta_d = model.theta_d(hdot, t)``.

    Returns dict ``t, h, hdot, theta_d, p_cap``.
    """
    rho, g = params.rho, params.g
    h0 = max(h0, 1e-6)

    def p_cap(h, hd, t):
        return params.p_cap(model.cos_theta_d(hd, t), dim)

    if inertia:
        def rhs(t, y):
            h, hd = max(y[0], 1e-9), y[1]
            hdd = (p_cap(h, hd, t) - rho * g * h - params.drag(h, hd, dim)
                   - rho * hd * hd) / (rho * h)
            return [hd, hdd]
        y0 = [h0, hdot0]
    else:
        # quasi-steady (Lucas-Washburn): implicit in hdot when theta depends on it
        from scipy.optimize import brentq

        def hdot_of(h, t):
            f = lambda hd: p_cap(h, hd, t) - rho * g * h - params.drag(h, hd, dim)  # noqa: E731
            hi = params.gamma / params.mu
            return brentq(f, -hi, hi, xtol=1e-14)

        def rhs(t, y):
            return [hdot_of(max(y[0], 1e-9), t)]
        y0 = [h0]

    t_eval = np.linspace(t0, t_end, n_eval)
    sol = solve_ivp(rhs, (t0, t_end), y0, t_eval=t_eval, method=method,
                    rtol=1e-8, atol=1e-11, max_step=(t_end - t0) / 200)
    h = sol.y[0]
    hd = sol.y[1] if inertia else np.array([rhs(t, [hh])[0] for t, hh in zip(sol.t, h)])
    theta = np.array([model.theta_d(u, t) for u, t in zip(hd, sol.t)])
    return {"t": sol.t, "h": h, "hdot": hd, "theta_d": theta,
            "p_cap": np.array([params.p_cap(math.cos(th), dim) for th in theta])}


# ---------------------------------------------------------------------------
# Level B: quasi-static cap with the angle as a state + contact-line mobility
# ---------------------------------------------------------------------------
def lumped_meniscus_solve(params: RiseParams, model: DynamicContactAngleModel,
                          t0: float, t_end: float, h0: float, hdot0: float,
                          theta0: float | None = None, dim: int = 3,
                          n_eval: int = 400, method: str = "LSODA",
                          ) -> dict[str, np.ndarray]:
    """Integrate ``(h, hdot, theta)`` with the contact-line mobility law.

    ``theta0`` defaults to the model's quasi-steady angle at ``hdot0``.
    Returns dict ``t, h, hdot, theta, U_cl, h_cl, p_cap``.
    """
    rho, g, R = params.rho, params.g, params.R
    h0 = max(h0, 1e-6)
    if theta0 is None:
        theta0 = model.theta_d(hdot0, t0) if model.velocity_dependent else model.theta_d(0.0, t0)

    def rhs(t, y):
        h, hd, th = max(y[0], 1e-9), y[1], min(max(y[2], 1e-4), math.pi - 1e-4)
        hdd = (params.p_cap(math.cos(th), dim) - rho * g * h - params.drag(h, hd, dim)
               - rho * hd * hd) / (rho * h)
        U_cl = model.contact_line_speed(th, t)
        fp = params.d_mean_offset(th, dim)
        thd = (U_cl - hd) / (R * fp)
        return [hd, hdd, thd]

    t_eval = np.linspace(t0, t_end, n_eval)
    sol = solve_ivp(rhs, (t0, t_end), [h0, hdot0, theta0], t_eval=t_eval,
                    method=method, rtol=1e-8, atol=1e-11,
                    max_step=(t_end - t0) / 200)
    h, hd, th = sol.y
    U_cl = np.array([model.contact_line_speed(x, t) for x, t in zip(th, sol.t)])
    h_cl = h + R * np.array([params.mean_offset(x, dim) for x in th])
    return {"t": sol.t, "h": h, "hdot": hd, "theta": th, "U_cl": U_cl,
            "h_cl": h_cl,
            "p_cap": np.array([params.p_cap(math.cos(x), dim) for x in th])}


# ---------------------------------------------------------------------------
# One-parameter fits against measured h(t)
# ---------------------------------------------------------------------------
def fit_scalar_parameter(make_model: Callable[[float], DynamicContactAngleModel],
                         solve: Callable[[DynamicContactAngleModel], dict],
                         h_exp_of_t: Callable[[np.ndarray], np.ndarray],
                         bounds: tuple[float, float], log_scale: bool = True,
                         ) -> tuple[float, float]:
    """Minimise the normalised L2 error of ``h(t)`` over one parameter.

    Returns ``(p_opt, l2_opt)``.
    """
    def objective(q):
        p = math.exp(q) if log_scale else q
        try:
            out = solve(make_model(p))
        except Exception:
            return 10.0
        return l2_norm(out["h"], h_exp_of_t(out["t"]))

    b = (math.log(bounds[0]), math.log(bounds[1])) if log_scale else bounds
    res = minimize_scalar(objective, bounds=b, method="bounded",
                          options={"xatol": 1e-4})
    p = math.exp(res.x) if log_scale else res.x
    return float(p), float(res.fun)
