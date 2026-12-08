"""Small stand-alone Lagrangian meniscus solver (Level C).

**What this is.**  A minimal, over-damped (quasi-static) sharp-interface
solver for the meniscus of a capillary-rise column that exercises the
discrete energy-gradient contact-line model *dynamically* without the
full ddgclib multiphase pipeline (which is not yet stable for free
surfaces under tension, see ``cases_dynamic/capillary_rise/README.md``).

**What it uses from ddgclib** (in the time loop):

* 3D: ``ddgclib._curvatures_heron.heron_mean_curvature_vectors`` - the
  vectorised Heron / cotangent integrated mean-curvature vector, i.e. the
  discrete area gradient ``dA_LG/dx_i`` including its one-sided boundary
  (contact-line) edges.  Optionally cross-checked every step against the
  per-vertex ``hndA_i`` evaluated on a hyperct ``Complex``
  (``operator='ddgclib-vertex'``).
* 2D: ``ddgclib.operators.curvature_2d.integrated_curvature_normal_2d``
  for the interior chain vertices (``operator='ddgclib'``).
* The contact-line force / geometric angle of ``_contact_line_force.py``
  and the model registry of ``_contact_angle_models.py``.

**What it does NOT use**: the ddgclib dynamic integrators, stress
operators, EOS, multiphase system and remeshing.  The liquid column is
the reduced (plug + Poiseuille) momentum balance of ``_reduced_models``.

Formulation
-----------
State: interface vertex positions ``X`` (2D chain across the slit or 3D
triangulated disk in the tube), column speed ``U`` (mean level rate).
The column height is *not* a state: ``h = V(X) / A_cs`` with ``V`` the
liquid volume below the meniscus (graph volume).

Interior vertices relax over-damped to the discrete Young-Laplace balance

    dx_i/dt = M ( -gamma dA_LG/dx_i + dp dV/dx_i ),

with ``dp = p_liq - p_gas`` the Lagrange multiplier that enforces the
volume-rate constraint ``dV/dt = A_cs U`` exactly (closed form, linear).

Contact vertices move along the wall with the model's mobility law,

    dx_c/dt = U_cl m_c ,   U_cl = model.contact_line_speed(theta_geom_c),

where ``theta_geom_c`` is the discrete geometric angle read off the
energy gradient (``cos theta_geom = -(g . m)/l`` with ``g = -dA_LG/dx``).
For the linear friction (GNBC) model this is *identically* the
force-based statement ``zeta l_c U_cl = F_young_c . m_c`` with
``F_young = -dU_h/dx`` at ``theta_target = theta_e``: the contact line is
driven by the discrete unbalanced Young force and slowed by friction.

Column momentum: ``rho ( h dU/dt + U^2 ) = -dp - rho g h - drag(h, U)``.

Time step: explicit; ``dt`` limited by the relaxation stability
(``M gamma`` times the cotangent-weight sum) and the contact-line CFL.
The mobility ``M`` is set from a requested relaxation time
``tau_relax = (t_end - t0) / n_relax`` of the lowest meniscus mode, so
that the meniscus is quasi-static on the scale of the rise.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._contact_angle_models import DynamicContactAngleModel, LinearFriction
from ._contact_line_force import (
    CylinderWall, SlitWalls2D, contact_line_force, curve_length,
    curve_length_gradient, curve_length_gradient_ddgclib, surface_area,
    surface_area_gradient,
)
from ._meshes import chain_mesh_2d, disk_mesh_3d, hyperct_surface_complex
from ._reduced_models import RiseParams

__all__ = ["MeniscusRise", "MeniscusHistory"]


@dataclass
class MeniscusHistory:
    t: list = field(default_factory=list)
    h: list = field(default_factory=list)
    U: list = field(default_factory=list)
    h_cl: list = field(default_factory=list)
    theta_geom: list = field(default_factory=list)      # mean over contact line
    theta_geom_min: list = field(default_factory=list)
    theta_geom_max: list = field(default_factory=list)
    # angle equivalent of the force that drives the line, arccos(cos theta_e - f/gamma):
    # equals theta_geom for contact_force='energy', the curvature-consistent
    # (second-order) angle for 'constrained'.  Diagnostic only.
    theta_force: list = field(default_factory=list)
    U_cl: list = field(default_factory=list)            # mean contact-line speed
    p_cap: list = field(default_factory=list)           # -dp
    F_young: list = field(default_factory=list)         # sum_c F_young_c . m_c
    A_LG: list = field(default_factory=list)
    A_SL: list = field(default_factory=list)
    E_int: list = field(default_factory=list)           # gamma (A_LG - cos theta_e A_SL)
    yl_residual: list = field(default_factory=list)     # Young-Laplace residual (rel.)
    energy_closure: list = field(default_factory=list)  # |dE/dt - rhs| / |rhs|
    dt: list = field(default_factory=list)
    step: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)       # (t, P.copy())

    def as_dict(self) -> dict[str, Any]:
        return {k: (np.asarray(v).tolist() if k != "snapshots" else None)
                for k, v in self.__dict__.items()}


class MeniscusRise:
    """Over-damped Lagrangian meniscus + reduced column (see module doc).

    Parameters
    ----------
    params : RiseParams
    model : DynamicContactAngleModel
        Used through its mobility form ``contact_line_speed``.
    dim : 2 | 3
    n : int
        Chain segments across the slit (2D) or hex rings (3D).
    t0, h0, hdot0 : float
        Initial time, mean column height and speed.
    theta0 : float, optional
        Initial cap angle [rad]; default ``model.theta_d(hdot0, t0)``.
    n_relax : float
        Relaxation-time ratio ``(t_end - t0) / tau_relax`` (needs ``t_end``).
    tau_relax : float, optional
        Explicit relaxation time [s] (overrides ``n_relax``).
    operator : 'ddgclib' | 'local' | 'ddgclib-vertex'
        Area-gradient operator (see module doc).
    cfl_cl : float
        Contact-line CFL number (max displacement per step / mesh size).
    stab : float
        Safety factor on the explicit relaxation stability limit.
    """

    def __init__(self, params: RiseParams, model: DynamicContactAngleModel,
                 dim: int = 3, n: int = 6, t0: float = 0.0, h0: float = 1e-3,
                 hdot0: float = 0.0, theta0: float | None = None,
                 t_end: float | None = None, n_relax: float = 400.0,
                 tau_relax: float | None = None, operator: str = "ddgclib",
                 cfl_cl: float = 0.2, stab: float = 0.4, pattern: str = "hex",
                 mobility: str = "force", contact_force: str | None = None,
                 perimeter_consistent: bool = True, contact_dof: str = "axial") -> None:
        """``mobility='force'`` (default): the contact-line speed comes from
        the wall-parallel discrete energy gradient per unit length,
        ``model.contact_line_speed_from_force(F_par.m / l)`` - no angle is
        used anywhere; ``'angle'``: the geometric angle read off the same
        vectors is passed to ``model.contact_line_speed`` (identical for
        every model by the Young identity, kept for comparison).

        ``contact_force='energy'``: the force on a contact vertex is the
        gradient of the surface energy ``U_h`` alone (first-order accurate:
        the end segment is a chord).  ``'constrained'``: the gradient of
        the volume-constrained energy ``U_h - dp V_h``, i.e. the pressure
        jump acting on the contact vertex's share of the meniscus
        (``dp dV/dx_c . m``) is added.  This is the natural boundary
        condition of the same discrete variational problem that the
        interior vertices solve, it vanishes with the mesh size, and it
        makes the contact-line law second-order accurate (mesh-independent
        to O(h^2)); no angle or curvature reconstruction is involved.
        Default: ``'constrained'`` with ``mobility='force'``, ``'energy'``
        with ``mobility='angle'``.

        ``perimeter_consistent`` (3D): by the global balance the column
        sees the mesh only through ``P_h / A_cs`` (developed wetted
        perimeter over the area of the boundary polygon), which for ``N``
        boundary vertices on the tube radius is ``(2/R) x / sin x``,
        ``x = 2 pi / N``.  With this flag the boundary vertices are placed
        on the radius ``R x / sin x`` instead, so that ``P_h / A_cs = 2/R``
        exactly and the capillary pressure of the discrete tube equals that
        of the physical tube on every mesh (for unequal angular spacing
        ``dphi_k`` of the boundary vertices the radius is
        ``R 2 pi / sum_k sin dphi_k``).

        ``contact_dof``: degree of freedom of a contact vertex.
        ``'normal'``: it moves along ``m``, the wall tangent normal to the
        discrete contact line, with the force ``F . m / l`` (general walls).
        ``'axial'``: it slides along the tube axis (the wall generator
        through it) with the force ``F . e_up / l_z``, ``l_z = dA_SL/dz`` the
        wetted-area rate per unit axial speed.  Both are the Onsager balance
        for that degree of freedom and coincide for a level contact line
        (2D slit, axisymmetric meshes).  On a mesh whose discrete contact
        line is not level only the axial form satisfies the global balance
        exactly, because the balance is the sum of the axial components."""
        self.params, self.model, self.dim, self.n = params, model, dim, n
        self.operator = operator
        if mobility not in ("force", "angle"):
            raise ValueError("mobility must be 'force' or 'angle'")
        if contact_force is None:
            contact_force = "constrained" if mobility == "force" else "energy"
        if contact_force not in ("energy", "constrained"):
            raise ValueError("contact_force must be 'energy' or 'constrained'")
        if contact_force == "constrained" and mobility != "force":
            raise ValueError("contact_force='constrained' needs mobility='force'")
        if contact_dof not in ("normal", "axial"):
            raise ValueError("contact_dof must be 'normal' or 'axial'")
        self.mobility, self.contact_force, self.contact_dof = mobility, contact_force, contact_dof
        self.cfl_cl, self.stab = cfl_cl, stab
        self.t = float(t0)
        self.U = float(hdot0)
        self.cos_e = math.cos(model.theta_e)
        if theta0 is None:
            theta0 = model.theta_d(hdot0, t0) if model.velocity_dependent else model.theta_d(0.0, t0)
        self.theta0 = float(theta0)

        if dim == 3:
            R = params.R
            if perimeter_consistent:
                # boundary angles do not depend on the radius: read them off a
                # first mesh, then place the boundary so that P_h / A_cs = 2 / R
                P_, _, c_ = disk_mesh_3d(R, n, theta0, z_cl=0.0, pattern=pattern)
                phi = np.arctan2(P_[c_, 1], P_[c_, 0])
                dphi = np.diff(np.concatenate([phi, [phi[0] + 2.0 * math.pi]]))
                R = R * 2.0 * math.pi / float(np.sin(dphi).sum())
            self.wall = CylinderWall(R)
            P, faces, contact = disk_mesh_3d(R, n, theta0, z_cl=0.0, pattern=pattern)
            self.faces = faces
            self.chain = None
            self.h_mesh = R / n
            # Discrete cross-section = projected area of the polygonal disk
            # (inscribed polygon, pi R^2 (1 - O(h^2))).  With this choice
            # sum_i dV/dz_i = A_cs holds exactly, a rigid translation of the
            # meniscus changes V at exactly A_cs U, and h = V / A_cs is the
            # mean height of the discrete meniscus.  Using pi R^2 instead
            # biases h by 1-2 % at 3-4 rings.
            d1, d2 = P[faces[:, 1]] - P[faces[:, 0]], P[faces[:, 2]] - P[faces[:, 0]]
            self.A_cs = float(np.sum(0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])))
        else:
            a = params.a_slit
            self.wall = SlitWalls2D(a)
            self.A_cs = 2.0 * a
            P, chain, contact = chain_mesh_2d(a, n, theta0, z_cl=0.0)
            self.faces = None
            self.chain = chain
            self.h_mesh = curve_length(P, chain) / n
        self.P = P
        self.contact = np.asarray(contact, int)
        self.interior = np.array([i for i in range(len(P)) if i not in set(contact)], int)
        self.up = self.wall.up
        # place the cap so that the liquid volume matches h0
        V = self._volume(self.P)
        self.P[:] += (h0 - V / self.A_cs) * self.up
        self.h0 = h0

        # relaxation time -> mobility
        if tau_relax is None:
            if t_end is None:
                raise ValueError("give t_end (for n_relax) or tau_relax")
            tau_relax = (t_end - t0) / n_relax
        self.tau_relax = float(tau_relax)
        R_eff = params.R if dim == 3 else params.a_slit
        # lowest mode: rate ~ M gamma kappa^2 dA  (kappa ~ 1/R, dA ~ h^2 (3D) / h (2D))
        dA = self.h_mesh ** 2 if dim == 3 else self.h_mesh
        self.M = 1.0 / (params.gamma * dA / R_eff ** 2 * self.tau_relax)
        self.history = MeniscusHistory()
        self.n_steps = 0
        self.wall_time = 0.0
        self._dt_relax: float | None = None
        self._last: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # discrete geometry
    # ------------------------------------------------------------------
    def _area_gradient(self, P: np.ndarray) -> np.ndarray:
        if self.dim == 3:
            if self.operator == "ddgclib-vertex":
                from ddgclib._curvatures_heron import hndA_i
                HC, verts = hyperct_surface_complex(P, self.faces)
                return np.array([hndA_i(v, HC=HC)[0] for v in verts])
            return surface_area_gradient(P, self.faces)
        if self.operator == "local":
            return curve_length_gradient(P, self.chain)
        return curve_length_gradient_ddgclib(P, self.chain)

    def _area(self, P: np.ndarray) -> float:
        return surface_area(P, self.faces) if self.dim == 3 else curve_length(P, self.chain)

    def _volume(self, P: np.ndarray) -> float:
        """Liquid volume below the meniscus (graph volume over the
        cross-section; the meniscus is a graph over the tube section)."""
        if self.dim == 3:
            f = self.faces
            d1, d2 = P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]
            A_xy = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
            zbar = (P[f[:, 0], 2] + P[f[:, 1], 2] + P[f[:, 2], 2]) / 3.0
            return float(np.sum(A_xy * zbar))
        c = self.chain
        x, z = P[c, 0], P[c, 1]
        return float(np.sum(0.5 * (z[:-1] + z[1:]) * (x[1:] - x[:-1])))

    def _volume_gradient(self, P: np.ndarray) -> np.ndarray:
        G = np.zeros_like(P)
        if self.dim == 3:
            f = self.faces
            d1, d2 = P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]
            A_xy = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
            zbar = (P[f[:, 0], 2] + P[f[:, 1], 2] + P[f[:, 2], 2]) / 3.0
            for k, (j, l) in enumerate(((1, 2), (2, 0), (0, 1))):
                # d A_xy / d x_i = 0.5 (y_j - y_l),  d A_xy / d y_i = 0.5 (x_l - x_j)
                gx = 0.5 * (P[f[:, j], 1] - P[f[:, l], 1]) * zbar
                gy = 0.5 * (P[f[:, l], 0] - P[f[:, j], 0]) * zbar
                np.add.at(G[:, 0], f[:, k], gx)
                np.add.at(G[:, 1], f[:, k], gy)
                np.add.at(G[:, 2], f[:, k], A_xy / 3.0)
            return G
        c = np.asarray(self.chain)
        x, z = P[c, 0], P[c, 1]
        gz = np.zeros(len(c))
        gz[:-1] += 0.5 * (x[1:] - x[:-1])
        gz[1:] += 0.5 * (x[1:] - x[:-1])
        gx = np.zeros(len(c))
        gx[:-1] -= 0.5 * (z[:-1] + z[1:])
        gx[1:] += 0.5 * (z[:-1] + z[1:])
        G[c, 0], G[c, 1] = gx, gz
        return G

    def _stability_dt(self, gA_weights: float) -> float:
        """Explicit relaxation limit.  3D: the integrated cotangent
        operator has O(1) weights (rate ~ M gamma * sum |w|); 2D: the
        chain operator has weights 1/h."""
        if self.dim == 3:
            return self.stab / (self.M * self.params.gamma * gA_weights)
        return self.stab * self.h_mesh / (2.0 * self.M * self.params.gamma)

    def _cot_weight_sum(self) -> float:
        """Max over vertices of ``sum_j |w_ij|`` of the cotangent operator
        (estimated once from the initial mesh via a unit vertical probe)."""
        if self.dim != 3:
            return 0.0
        P = self.P
        G0 = self._area_gradient(P)
        w = np.zeros(len(P))
        for i in self.interior[: min(len(self.interior), 40)]:
            Q = P.copy()
            eps = 1e-6 * self.h_mesh
            Q[i, 2] += eps
            G1 = self._area_gradient(Q)
            w[i] = abs(G1[i, 2] - G0[i, 2]) / eps      # ~ sum_j w_ij
        return float(max(w.max(), 1.0))

    # ------------------------------------------------------------------
    # one explicit step
    # ------------------------------------------------------------------
    def step(self, dt_max: float) -> float:
        P, prm, M = self.P, self.params, self.M
        gamma = prm.gamma
        gA = self._area_gradient(P)
        gV = self._volume_gradient(P)
        it, ct = self.interior, self.contact

        # contact line: geometric angle from the energy gradient, mobility law
        res = contact_line_force(P, self.faces if self.dim == 3 else self.chain,
                                 ct, self.wall, gamma, self.cos_e, dim=self.dim,
                                 grad_A_LG=gA)
        # Young-Laplace least-squares pressure of the interior vertices
        # (pure geometry; also the first guess of the multiplier)
        gVi, gAi = gV[it], gA[it]
        den = M * float(np.einsum("ij,ij->", gVi, gVi))
        dp_YL = gamma * M * float(np.einsum("ij,ij->", gVi, gAi)) / den
        # degree of freedom of the contact vertices: direction d_c and the
        # wetted-area rate per unit speed along it (see __init__)
        if self.contact_dof == "axial":
            d_c = np.tile(self.up, (len(ct), 1))
            ell = res.grad_A_SL @ self.up
        else:
            d_c, ell = res.m, res.ell
        ell = np.where(ell > 0.0, ell, 1.0)
        # angle-free: unbalanced Young force per unit length from the
        # three-energy discrete gradient (cos_theta_target = cos theta_e
        # means the wetted-area term carries gamma_SV - gamma_SL)
        f_young = np.einsum("ij,ij->i", res.F_par, d_c) / ell
        constrained = self.contact_force == "constrained"
        # gradient of the volume-constrained energy U_h - dp V_h: the
        # pressure jump on the contact vertex's share of the meniscus,
        # dp * a_c / l_c with a_c = dV/dx_c . m_c
        a_c = np.einsum("ij,ij->i", gV[ct], d_c)

        def speeds_of(f_: np.ndarray) -> np.ndarray:
            return np.array([self.model.contact_line_speed_from_force(float(fi), self.t) for fi in f_])

        def line_speeds(dp_: float) -> tuple[np.ndarray, np.ndarray]:
            f_ = f_young + dp_ * a_c / ell if constrained else f_young
            if self.mobility == "force":
                u_ = speeds_of(f_)
            else:
                u_ = np.array([self.model.contact_line_speed(th, self.t) for th in res.theta_geom])
            return f_, u_

        dp_it = self._last.get("dp", dp_YL)
        f, U_cl = line_speeds(dp_it)

        # time step: relaxation stability + contact-line CFL
        if self._dt_relax is None:
            self._dt_relax = self._stability_dt(self._cot_weight_sum())
        dt = min(dt_max, self._dt_relax)
        u_cl_max = float(np.abs(U_cl).max()) if len(U_cl) else 0.0
        if u_cl_max > 0.0:
            dt = min(dt, self.cfl_cl * self.h_mesh / u_cl_max)
        if self.mobility == "force":
            # explicit stability of the contact-vertex update: moving the
            # vertex by dz changes the force by about gamma (1 - c^2) dz / h,
            # so the line relaxes at the rate Phi'(f) gamma (1 - c^2) / h.
            # Binds only on coarse meshes with a slow meniscus relaxation.
            d_f = 1e-6 * gamma
            dPhi = (speeds_of(f + d_f) - U_cl) / d_f
            rate = float(np.max(dPhi * gamma * (1.0 - res.cos_theta_geom ** 2))) / self.h_mesh
            if rate > 0.0:
                dt = min(dt, 0.5 / rate)

        # Interior vertices: advected with the column (rigid translation
        # at the mean speed U along `up`) plus over-damped shape
        # relaxation.  Splitting off the translation removes the
        # artificial drag U/M that a pure relaxation would need to move
        # the whole meniscus at the rise speed (which biases dp).
        up = self.up
        # Volume-rate constraint  sum_i gV_i . xdot_i = A_cs U.  Because
        # sum_all gV . up = A_cs exactly, the multiplier splits into the
        # Young-Laplace least-squares pressure and a mismatch term that is
        # linear in the column speed:
        #     dp(U) = dp_YL + K U - K_cl,
        #     K = sum_c gV_c.up / (M sum_i |gV_i|^2),  K_cl = sum_c gV_c.xdot_c / (...)
        K = float((gV[ct] @ up).sum()) / den

        # Column momentum (reduced), implicit in U_new for the Poiseuille
        # drag (rate 8 mu/(rho R^2) ~ 1e4-1e5 1/s for glycerol, far above
        # 1/dt), the rho U^2 term and the constraint coupling K (which
        # otherwise destabilises the explicit update when K > c_d).
        V = self._volume(P)
        h = max(V / self.A_cs, 1e-9)
        c_d = prm.drag(h, 1.0, self.dim)              # drag per unit speed
        A_col = prm.rho * h * self.U + dt * (-dp_YL - prm.rho * prm.g * h)
        B_col = prm.rho * h + dt * (K + c_d + prm.rho * max(self.U, 0.0))
        if constrained:
            # The multiplier appears in the contact-vertex force and the
            # contact-line speeds appear in the multiplier (K_cl): solve the
            # scalar coupling dp = dp_YL + K U_new(dp) - K_cl(dp) by Newton
            # on the linearised line law (exact for linear friction).  A
            # lagged dp is unstable when the meniscus relaxation is slow.
            q = 1.0 - K * dt / B_col
            for _ in range(3):
                eps = 1e-6 * max(abs(dp_it), 1.0)
                S0 = float(a_c @ U_cl) / den
                S1 = (float(a_c @ line_speeds(dp_it + eps)[1]) / den - S0) / eps
                dp_new = (dp_YL + K * A_col / B_col - q * (S0 - S1 * dp_it)) / (1.0 + q * S1)
                f, U_cl = line_speeds(dp_new)
                if abs(dp_new - dp_it) <= 1e-13 * max(abs(dp_new), 1.0):
                    dp_it = dp_new
                    break
                dp_it = dp_new
        x_dot_c = U_cl[:, None] * d_c
        K_cl = float(a_c @ U_cl) / den
        U_new = (A_col + dt * K_cl) / B_col
        dU = (U_new - self.U) / dt
        dp = dp_YL + K * U_new - K_cl              # Lagrange multiplier p_liq - p_gas
        relax = M * (-gamma * gAi + dp * gVi)
        x_dot_i = U_new * up + relax

        # diagnostics before moving (chain rule of the discrete energy)
        E_int = gamma * (self._area(P) - self.cos_e * self._wetted_area(P))
        D_relax = float(np.einsum("ij,ij->", relax, relax)) / M
        F_young_dot_x = float(np.einsum("ij,ij->", res.F_par, x_dot_c))
        rhs = gamma * float(np.einsum("ij,ij->", gAi, x_dot_i)) - F_young_dot_x
        # Young-Laplace residual (relative): interior force imbalance
        yl = float(np.linalg.norm(-gamma * gAi + dp * gVi) /
                   max(np.linalg.norm(gamma * gAi), 1e-300))

        # move
        P[it] += dt * x_dot_i
        P[ct] += dt * x_dot_c
        for j, i in enumerate(ct):
            P[i] = self.wall.project(P[i])
        self.U = U_new
        self.t += dt
        self.n_steps += 1

        E_new = gamma * (self._area(P) - self.cos_e * self._wetted_area(P))
        closure = abs((E_new - E_int) / dt - rhs) / max(abs(rhs), 1e-300)
        disp = float(np.abs(relax).max() * dt / self.h_mesh)
        self._last = dict(dp=dp, res=res, U_cl=U_cl, f=f, ell=ell, h=h, yl=yl, closure=closure,
                          E_int=E_new, dt=dt, A_LG=self._area(P),
                          A_SL=self._wetted_area(P), D_relax=D_relax,
                          D_cl=F_young_dot_x, disp=disp)
        return dt

    def _wetted_area(self, P: np.ndarray) -> float:
        from ._contact_line_force import wetted_area
        return wetted_area(P, self.contact, self.wall, closed=self.dim == 3, dim=self.dim)

    # ------------------------------------------------------------------
    def record(self) -> None:
        d = self._last
        H = self.history
        res = d["res"]
        H.t.append(self.t)
        H.h.append(d["h"])
        H.U.append(self.U)
        H.h_cl.append(float(np.mean(self.P[self.contact] @ self.up)))
        H.theta_geom.append(float(res.theta_geom.mean()))
        H.theta_geom_min.append(float(res.theta_geom.min()))
        H.theta_geom_max.append(float(res.theta_geom.max()))
        c_f = np.clip(self.cos_e - d["f"] / self.params.gamma, -1.0, 1.0)
        H.theta_force.append(float(np.arccos(c_f).mean()))
        H.U_cl.append(float(d["U_cl"].mean()))
        H.p_cap.append(-d["dp"])
        H.F_young.append(res.total_drive)
        H.A_LG.append(d["A_LG"])
        H.A_SL.append(d["A_SL"])
        H.E_int.append(d["E_int"])
        H.yl_residual.append(d["yl"])
        H.energy_closure.append(d["closure"])
        H.dt.append(d["dt"])
        H.step.append(self.n_steps)

    def run(self, t_end: float, n_record: int = 200, n_snapshots: int = 6,
            verbose: bool = True, max_steps: int = 5_000_000,
            debug_every: int = 0) -> MeniscusHistory:
        wall0 = time.time()
        if self._dt_relax is None:
            self._dt_relax = self._stability_dt(self._cot_weight_sum())
        rec_dt = (t_end - self.t) / n_record
        snap_dt = (t_end - self.t) / max(n_snapshots - 1, 1)
        next_rec, next_snap = self.t, self.t
        last_print = time.time()
        while self.t < t_end and self.n_steps < max_steps:
            if self.t >= next_snap - 1e-15:
                self.history.snapshots.append((self.t, self.P.copy()))
                next_snap += snap_dt
            dt = self.step(min(t_end - self.t, rec_dt))
            if self.t >= next_rec - 1e-15:
                self.record()
                next_rec += rec_dt
            d = self._last
            if (verbose and time.time() - last_print > 10.0) or (
                    debug_every and self.n_steps % debug_every == 0):
                last_print = time.time()
                th = d["res"].theta_geom
                print(f"    step {self.n_steps}: t={self.t:.5g}s h={d['h']*100:.4f}cm "
                      f"U={self.U:.3e} theta={math.degrees(th.mean()):.2f}"
                      f"[{math.degrees(th.min()):.2f},{math.degrees(th.max()):.2f}]deg "
                      f"U_cl={d['U_cl'].mean():.3e} dp={d['dp']:.1f} dt={dt:.2e} "
                      f"yl={d['yl']:.1e} disp/h={d['disp']:.2e}")
            if not np.isfinite(self.P).all() or not math.isfinite(self.U):
                raise FloatingPointError(f"non-finite state at step {self.n_steps}")
        self.history.snapshots.append((self.t, self.P.copy()))
        if self.history.t and self.history.t[-1] < self.t:
            self.record()
        self.wall_time = time.time() - wall0
        return self.history

    # ------------------------------------------------------------------
    def check_linear_friction_identity(self) -> float:
        """For ``LinearFriction``: ``zeta l_c U_cl = F_young_c . m_c`` must
        hold to round-off (the mobility law *is* the force balance).
        Returns the max relative mismatch."""
        if not isinstance(self.model, LinearFriction):
            raise TypeError("identity only defined for LinearFriction")
        d = self._last
        res, U_cl = d["res"], d["U_cl"]
        lhs = self.model.zeta * d["ell"] * U_cl
        rhs = d["f"] * d["ell"]      # = F_drive (+ dp dV/dx_c . m when 'constrained')
        return float(np.abs(lhs - rhs).max() / max(np.abs(rhs).max(), 1e-300))

    def global_balance_residual(self) -> float:
        """Global balance of the volume-constrained discrete problem.

        The discrete surface energy is translation invariant
        (``sum_i dA/dx_i = 0``) and ``sum_i dV/dx_i . up = A_cs`` exactly, so
        summing the stationarity conditions of all vertices along ``up``
        gives, for *any* mesh,

            sum_c f_c l_c = dp A_cs + (gamma_SV - gamma_SL) P_h ,

        ``P_h = sum_c l_c`` the discrete wetted perimeter.  The pressure
        jump seen by the column therefore depends on the mesh only through
        ``P_h / A_cs`` once the contact-vertex force is the gradient of the
        same constrained energy (``contact_force='constrained'``).  Returns
        the residual relative to ``gamma P_h`` (non-zero only through the
        interior relaxation residual and the one-step lag of ``dp``; of
        order ``1/n`` for ``contact_force='energy'``)."""
        d = self._last
        P_h = float(d["ell"].sum())
        lhs = float((d["f"] * d["ell"]).sum())
        rhs = d["dp"] * self.A_cs + self.params.gamma * self.cos_e * P_h
        return abs(lhs - rhs) / (self.params.gamma * P_h)

    def check_operator_consistency(self) -> float:
        """Max |dA/dx| difference between the vectorised ddgclib Heron
        kernel and the per-vertex ``hndA_i`` on a hyperct complex (3D), or
        between the ddgclib 2D operator and the local chain gradient."""
        P = self.P
        if self.dim == 3:
            from ddgclib._curvatures_heron import hndA_i
            HC, verts = hyperct_surface_complex(P, self.faces)
            G_lib = np.array([hndA_i(v, HC=HC)[0] for v in verts])
            G_vec = surface_area_gradient(P, self.faces)
            return float(np.abs(G_lib - G_vec).max() / np.abs(G_vec).max())
        G_lib = curve_length_gradient_ddgclib(P, self.chain)
        G_loc = curve_length_gradient(P, self.chain)
        return float(np.abs(G_lib - G_loc).max() / np.abs(G_loc).max())
