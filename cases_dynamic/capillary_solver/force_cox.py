# MIT License
#
# Copyright (c) 2023 Leibniz Institute for Materials Engineering — IWT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Standalone native Case175 Cox force and coupled implicit scalar balance.

Copy this file individually. Only Python's standard library and NumPy are
required. Source attributions below are metadata, never runtime file reads.
The caller supplies the actual momentum solve, history and contact geometry;
this module never prescribes contact velocity or displacement.

QUICK START
-----------
    python -m pip install numpy
    from force_cox import compute_fcox
    force_n, theta_dynamic_rad, slide_speed_m_s = compute_fcox(
        points_m=contact_points_m, velocities_m_s=contact_velocity_m_s,
        line_direction=line_direction, slide_direction=advancing_tangents,
        surface_tension_n_m=gamma, theta_eq_rad=theta_eq_rad,
        viscosity_pa_s=mu, macro_length_m=macro_length_m,
        slip_length_m=slip_length_m)
Input ring coordinates/velocities/directions have shape (N,3). The returned
force is in newtons, angles radians and slide speed m/s. Defaults select the
native full-cosine/no-upper-ceiling Case175 branch. Optional angle and force
law inputs are explicit; the unmodified primitive remains available under
native_cox_contact_line_force_ring with its original defaults.

Use help(solve_implicit_fcox) to couple the force to the caller's actual
momentum solve. Supply accepted projected history, frozen Blend weight,
contact indices/tangents and callbacks that return/extract the actual full
nodal velocity. Optional cap/reaction inputs are explicit, with the uncapped
Case175 defaults. The component does not prescribe contact speed, displacement
or radius. Source hashes are attribution metadata, never acceptance locks.
Use python -B for caller scripts to avoid local bytecode caches.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
import numpy as np

NATIVE_COX_SOURCE = "case175_Fviscous_ddgclib_blend/runtime/_case153_ddgclib/operators/contact_line.py"
NATIVE_COX_SOURCE_SHA256 = "8a6d3760d5f85ff3a1c3f58f31e5f2d43610021dfda51b1312d793542ad66525"
NATIVE_COX_TIME_SOURCE = "case175_Fviscous_ddgclib_blend/runtime/_case153_standalone/tetra_free_surface_core.py:1789-2054"
NATIVE_COX_TIME_SOURCE_SHA256 = "5ce49f027581b6bf0368d51e131476a977124e2498a8074fc95063a6c31542a5"
NATIVE_SCALAR_BALANCE_LINES = (1900, 1976)




def cox_log_factor(macro_length_m: float, slip_length_m: float) -> float:
    """Return ln(L/lambda) with a conservative lower bound."""

    macro = max(float(macro_length_m), 1.0e-30)
    slip = max(float(slip_length_m), 1.0e-30)
    return float(math.log(max(macro / slip, 1.0)))


def cox_voinov_dynamic_angle(
    *,
    theta_eq_rad: float,
    slide_speed_m_s: float,
    viscosity_pa_s: float,
    surface_tension_n_m: float,
    macro_length_m: float,
    slip_length_m: float,
    min_angle_rad: float = 0.0,
    max_angle_rad: float = math.radians(25.0),
) -> float:
    """Cox-Voinov dynamic contact angle for a moving contact line.

    This matches the PR37 form
    ``theta_dyn**3 = theta_eq**3 + 9 Ca ln(L/lambda)``.
    """

    theta_eq = float(theta_eq_rad)
    # Equation (Cox--Voinov advancing contact angle):
    #   Ca = mu*U_cl/gamma,
    #   theta_d^3 = theta_e^3+9*Ca*ln(L/lambda).
    # Sources: Voinov (1976), doi:10.1007/BF01012963; Cox (1986),
    # doi:10.1017/S0022112086000332; Huh & Scriven (1971),
    # doi:10.1016/0021-9797(71)90188-3.
    capillary_number = (
        float(viscosity_pa_s)
        * float(slide_speed_m_s)
        / max(float(surface_tension_n_m), 1.0e-30)
    )
    theta_dyn = float(
        np.cbrt(
            max(
                theta_eq**3
                + 9.0 * capillary_number * cox_log_factor(macro_length_m, slip_length_m),
                float(min_angle_rad) ** 3,
            )
        )
    )
    return float(np.clip(theta_dyn, float(min_angle_rad), float(max_angle_rad)))


def ring_segment_lengths(points_m: np.ndarray) -> np.ndarray:
    """Return the per-vertex arc length represented by a closed contact ring."""

    points = np.asarray(points_m, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2:
        return np.zeros(points.shape[0] if points.ndim == 2 else 0, dtype=float)
    previous_len = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    next_len = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    return 0.5 * (previous_len + next_len)


def cox_contact_line_force_ring(
    *,
    points_m: np.ndarray,
    velocities_m_s: np.ndarray,
    line_direction: np.ndarray,
    surface_tension_n_m: float,
    theta_eq_rad: float,
    viscosity_pa_s: float,
    macro_length_m: float,
    slip_length_m: float,
    solid_velocity_m_s: np.ndarray | None = None,
    slide_direction: np.ndarray | None = None,
    dynamic: bool = True,
    min_angle_rad: float = 0.0,
    max_angle_rad: float = math.radians(25.0),
    force_law: str = "unbalanced_young",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discrete Cox contact-line force for one closed ring.

    Returns ``(forces, theta_dyn, slide_speed)`` with one row per ring vertex.
    The caller maps these ring-local forces back to the global mesh vertices.
    ``unbalanced_young`` preserves the original PR37 force, which vanishes at
    equilibrium. ``full_cosine`` returns the alternative contact-line traction
    sigma*cos(theta_dyn)*Delta-l along the supplied solid-tangent direction.
    """

    points = np.asarray(points_m, dtype=float)
    velocities = np.asarray(velocities_m_s, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_m must have shape (n, 3).")
    if velocities.shape != points.shape:
        raise ValueError("velocities_m_s must have the same shape as points_m.")

    direction = np.asarray(line_direction, dtype=float)
    if direction.ndim == 1:
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= 1.0e-30:
            raise ValueError("line_direction must be nonzero.")
        direction = np.broadcast_to(direction / direction_norm, points.shape).copy()
    elif direction.shape == points.shape:
        direction_norm = np.linalg.norm(direction, axis=1)
        valid_direction = direction_norm > 1.0e-30
        if not np.all(valid_direction):
            raise ValueError("every row of line_direction must be nonzero.")
        direction = direction / direction_norm[:, None]
    else:
        raise ValueError("line_direction must have shape (3,) or (n, 3).")

    if solid_velocity_m_s is None:
        solid_velocity = np.zeros(3, dtype=float)
    else:
        solid_velocity = np.asarray(solid_velocity_m_s, dtype=float)

    if slide_direction is None:
        radius = np.hypot(points[:, 0], points[:, 1])
        slide = np.zeros_like(points)
        valid = radius > 1.0e-30
        slide[valid, 0] = points[valid, 0] / radius[valid]
        slide[valid, 1] = points[valid, 1] / radius[valid]
    else:
        slide = np.asarray(slide_direction, dtype=float)
        if slide.ndim == 1:
            slide = np.broadcast_to(slide, points.shape).copy()
        if slide.shape != points.shape:
            raise ValueError("slide_direction must have shape (3,) or (n, 3).")
        norm = np.linalg.norm(slide, axis=1)
        valid = norm > 1.0e-30
        slide = np.divide(slide, norm[:, None], out=np.zeros_like(slide), where=valid[:, None])

    relative_velocity = velocities - solid_velocity[None, :]
    slide_speed = np.sum(relative_velocity * slide, axis=1)
    theta = np.full(points.shape[0], float(theta_eq_rad), dtype=float)
    if bool(dynamic):
        theta = np.asarray(
            [
                cox_voinov_dynamic_angle(
                    theta_eq_rad=float(theta_eq_rad),
                    slide_speed_m_s=float(speed),
                    viscosity_pa_s=float(viscosity_pa_s),
                    surface_tension_n_m=float(surface_tension_n_m),
                    macro_length_m=float(macro_length_m),
                    slip_length_m=float(slip_length_m),
                    min_angle_rad=float(min_angle_rad),
                    max_angle_rad=float(max_angle_rad),
                )
                for speed in slide_speed
            ],
            dtype=float,
        )

    line_lengths = ring_segment_lengths(points)
    # PR37 ``_cox_uy_contact_line_liquid_force_map`` uses a slide direction
    # opposite to the positive advancing tangent used by this public operator:
    #
    #   s_PR37 = -d_adv,
    #   F_i = gamma*(cos(theta_dyn) - cos(theta_eq))*ell_i*s_PR37
    #       = gamma*(cos(theta_eq) - cos(theta_dyn))*ell_i*d_adv.
    #
    # ``slide`` and the signed speed below use ``d_adv``.  Keeping the
    # coefficient in the same convention prevents reversing the liquid force.
    if force_law == "unbalanced_young":
        coefficient = math.cos(float(theta_eq_rad)) - np.cos(theta)
    elif force_law == "full_cosine":
        coefficient = np.cos(theta)
    else:
        raise ValueError(f"Unsupported Cox force law: {force_law}")
    force_mag = float(surface_tension_n_m) * line_lengths * coefficient
    return force_mag[:, None] * slide, theta, slide_speed


native_cox_contact_line_force_ring = cox_contact_line_force_ring


def solve_native_scalar_balance(*, base_speed, implicit_cox_mobility_m2_n_s,
                                cox_traction, surface_tension_n_m,
                                contact_angle_deg, force_law="full_cosine",
                                cox_upper_speed_m_s=float("inf"),
                                mass_supply_contact_reaction_enabled=True,
                                solver_mass_supply_speed_cap=float("inf")):
    config = SimpleNamespace(surface_tension_n_m=surface_tension_n_m,
                             contact_angle_deg=contact_angle_deg)
    COX_FORCE_LAW = force_law
    MASS_SUPPLY_CONTACT_REACTION_ENABLED = mass_supply_contact_reaction_enabled
    implicit_cox_angle_active_set = 0.0
    implicit_mass_supply_active_set = 0.0
    cox_reaction_traction_n_m = 0.0

    def cox_voinov_speed_cap(config):
        return float(cox_upper_speed_m_s)

    if implicit_cox_mobility_m2_n_s > 0.0:
        lower_speed = min(base_speed, 0.0)
        # Cox--Voinov is admissible only while the dynamic angle
        # remains below its declared maximum.  If the unconstrained
        # PR35 balance asks for a larger speed, activate a scalar
        # contact reaction in the momentum solve.  This is a
        # force-space complementarity condition, not a post-solve
        # velocity overwrite or a global CFL clip.
        cox_upper_speed = cox_voinov_speed_cap(config)
        supply_upper_speed = (
            max(float(solver_mass_supply_speed_cap), 0.0)
            if (
                bool(MASS_SUPPLY_CONTACT_REACTION_ENABLED)
                and math.isfinite(
                    float(solver_mass_supply_speed_cap)
                )
            )
            else float("inf")
        )
        upper_speed = min(
            cox_upper_speed,
            supply_upper_speed,
        )
        has_upper_speed_constraint = math.isfinite(upper_speed)
        if not has_upper_speed_constraint:
            # A root-search bracket, NOT an imposed speed ceiling:
            # |gamma*cos(theta)| <= gamma gives a finite bracket
            # for U = U_base + mobility*traction(U). No reaction
            # is applied at this mathematically bounded endpoint.
            traction_bound = float(config.surface_tension_n_m)
            if COX_FORCE_LAW != "full_cosine":
                traction_bound *= 1.0 + abs(math.cos(
                    math.radians(float(config.contact_angle_deg))))
            upper_speed = max(
                lower_speed,
                base_speed + implicit_cox_mobility_m2_n_s * traction_bound,
            )
            if not math.isfinite(upper_speed):
                raise RuntimeError("Unbounded Cox balance has no finite numerical root bracket")

        def residual(speed_m_s: float) -> float:
            return (
                float(speed_m_s)
                - base_speed
                - implicit_cox_mobility_m2_n_s
                * cox_traction(float(speed_m_s))
            )

        cox_reaction_traction_n_m = 0.0
        if residual(lower_speed) >= 0.0:
            implicit_cox_speed_m_s = lower_speed
        elif residual(upper_speed) <= 0.0:
            implicit_cox_speed_m_s = upper_speed
            if math.isfinite(cox_upper_speed) and cox_upper_speed <= supply_upper_speed + 1.0e-15:
                implicit_cox_angle_active_set = 1.0
            if math.isfinite(supply_upper_speed) and supply_upper_speed <= cox_upper_speed + 1.0e-15:
                implicit_mass_supply_active_set = 1.0
            if has_upper_speed_constraint:
                cox_reaction_traction_n_m = (
                    (implicit_cox_speed_m_s - base_speed)
                    / implicit_cox_mobility_m2_n_s
                    - cox_traction(implicit_cox_speed_m_s)
                )
        else:
            for _ in range(80):
                middle_speed = 0.5 * (
                    lower_speed + upper_speed
                )
                if residual(middle_speed) <= 0.0:
                    lower_speed = middle_speed
                else:
                    upper_speed = middle_speed
            implicit_cox_speed_m_s = 0.5 * (
                lower_speed + upper_speed
            )
    else:
        implicit_cox_speed_m_s = base_speed

    return dict(speed_m_s=implicit_cox_speed_m_s,
                reaction_traction_n_m=cox_reaction_traction_n_m,
                angle_active_set=implicit_cox_angle_active_set,
                mass_supply_active_set=implicit_mass_supply_active_set)


def compute_fcox(*, points_m, velocities_m_s, line_direction,
                 surface_tension_n_m, theta_eq_rad, viscosity_pa_s,
                 macro_length_m, slip_length_m, solid_velocity_m_s=None,
                 slide_direction=None, dynamic=True, min_angle_rad=0.0,
                 max_angle_rad=float("inf"), force_law="full_cosine"):
    """Return ``(force_N, theta_dynamic_rad, slide_speed_m_s)`` for a ring.

    The defaults select the actual Case175 Blend full-cosine/no-upper-ceiling
    branch. The byte-copied primitive remains available under
    ``native_cox_contact_line_force_ring`` with all its original defaults.
    Min/max angles and every material parameter are passed unchanged.
    """
    return native_cox_contact_line_force_ring(
        points_m=points_m, velocities_m_s=velocities_m_s,
        line_direction=line_direction, surface_tension_n_m=surface_tension_n_m,
        theta_eq_rad=theta_eq_rad, viscosity_pa_s=viscosity_pa_s,
        macro_length_m=macro_length_m, slip_length_m=slip_length_m,
        solid_velocity_m_s=solid_velocity_m_s, slide_direction=slide_direction,
        dynamic=dynamic, min_angle_rad=min_angle_rad,
        max_angle_rad=max_angle_rad, force_law=force_law)


def contact_ring_mass(inertia, contact_indices, tangents, lengths_m):
    """Minimum kinetic energy for unit length-averaged tangential ring speed.

    For u=Tq and U=c.T q, minimize q.T Mr q subject to U=1. The minimum
    1/(c.T inv(Mr) c) is the ring mass in kg. Only kinematic constraints
    enter this inertia estimate. Pressure remains part of the momentum solve.
    """
    from scipy.sparse import issparse
    from scipy.sparse.linalg import spsolve
    T, mass = inertia
    ids = np.asarray(contact_indices, dtype=int)
    tangent = np.asarray(tangents, dtype=float)
    lengths = np.asarray(lengths_m, dtype=float)
    if (ids.ndim != 1 or not ids.size or tangent.shape != (len(ids), 3)
            or lengths.shape != ids.shape or not np.all(np.isfinite(lengths))
            or np.any(lengths <= 0) or np.any(ids < 0) or np.any(ids >= T.shape[0]//3)):
        raise ValueError("Invalid moving contact ring")
    rows = (3*ids[:, None] + np.arange(3)).ravel()
    c = np.asarray(T[rows, :].T @ (tangent*lengths[:, None]).ravel()).ravel() / lengths.sum()
    mode = spsolve(mass.tocsc(), c) if issparse(mass) else c/np.asarray(mass)
    inverse_mass = float(c @ mode)
    if not math.isfinite(inverse_mass) or inverse_mass <= 0.:
        raise ValueError("Contact speed has no finite positive inertia in this space")
    return 1. / inverse_mass


def cox_quartic_weight(ratio):
    """Evaluate z**4/(1+z**4) without overflowing for large z."""
    if math.isnan(ratio) or ratio < 0.:
        raise ValueError("Invalid Cox relaxation ratio")
    if ratio > 1.:
        return 1. / (1. + (1. / ratio)**4)
    q = ratio**4
    return q/(1. + q)


def adaptive_cox_stage(*, inertia, contact_indices, tangents, lengths_m,
                       dt_s, base_speed, mobility, old_speed, theta_eq_rad,
                       viscosity_pa_s, surface_tension_n_m, macro_length_m,
                       slip_length_m, min_angle_rad, max_angle_rad):
    """Cox-only relaxation for a single axisymmetric contact ring.

    Linearize at a scalar implicit predictor on the current frozen mixed
    system. The test mobility predicts the angle only. The relaxation rate
    uses the constrained P1 mass, not mobility/dt. Return the base and slope
    of the scalar *stage* equation. The caller re-solves the nonlinear
    traction and momentum equations with this weight.
    """
    mu, gamma, h = map(float, (viscosity_pa_s, surface_tension_n_m, dt_s))
    if (not all(math.isfinite(v) for v in (mu, gamma, h, base_speed, mobility, old_speed))
            or mu < 0 or gamma <= 0 or h <= 0 or mobility < 0):
        raise ValueError("Invalid adaptive Cox parameters")
    mass = contact_ring_mass(inertia, contact_indices, tangents, lengths_m)
    length = float(np.sum(lengths_m))
    log_factor = cox_log_factor(macro_length_m, slip_length_m)
    prefactor = 9.*mu*log_factor/gamma
    def angle(speed):
        return min(float(max_angle_rad), np.cbrt(max(theta_eq_rad**3 + prefactor*speed,
                                                      min_angle_rad**3)))
    predictor = solve_native_scalar_balance(
        base_speed=base_speed, implicit_cox_mobility_m2_n_s=mobility,
        cox_traction=lambda u: gamma*math.cos(angle(u)),
        surface_tension_n_m=gamma, contact_angle_deg=math.degrees(theta_eq_rad),
        mass_supply_contact_reaction_enabled=False)["speed_m_s"]
    theta = angle(predictor)
    raw = theta_eq_rad**3 + prefactor*predictor
    clamped = raw < min_angle_rad**3 or (math.isfinite(max_angle_rad)
                                         and raw > max_angle_rad**3)
    # A saturated angle has locally constant traction. At the zero-angle
    # cusp use the one-sided infinite-damping limit. Outside [0,pi) the
    # linearized dissipative model is inapplicable: use the nonlinear solve.
    fallback = not clamped and mu*log_factor > 0. and (theta <= 0. or theta >= math.pi)
    if fallback:
        rate, tau, z, weight = None, None, None, 1.
    else:
        damping = (0. if clamped or mu*log_factor == 0. else
                   3.*mu*length*log_factor*math.sin(theta)/theta**2)
        rate = damping/mass
        tau = 1./rate if rate else None
        z = h*rate
        weight = cox_quartic_weight(z)
    # Omit undefined scales rather than serialize NaN or infinity.
    stats = dict(cox_relaxation_weight=weight, cox_effective_mass_kg=mass,
                 cox_ring_length_m=length, cox_predictor_speed_m_s=predictor,
                 cox_predictor_angle_rad=theta, cox_clamped=int(clamped),
                 cox_implicit_fallback=int(fallback))
    if rate is not None:
        stats.update(cox_relaxation_rate_s_inv=rate, cox_relaxation_ratio=z)
    if tau is not None:
        stats['cox_relaxation_time_s'] = tau
    return ((1.-weight)*old_speed + weight*base_speed, weight*mobility, stats)


def solve_implicit_fcox(*, points_m, contact_indices, tangents,
                        base_forces_n, projected_old_velocity_m_s,
                        blend_weight, solve_forces, velocity_from_result,
                        contact_inertia=None, dt_s=None,
                        surface_tension_n_m, theta_eq_rad, viscosity_pa_s,
                        macro_length_m, slip_length_m,
                        solve_velocity_increment=None,
                        min_angle_rad=0.0, max_angle_rad=float("inf"),
                        force_law="full_cosine",
                        cox_upper_speed_m_s=float("inf"),
                        mass_supply_contact_reaction_enabled=True,
                        solver_mass_supply_speed_cap=float("inf")):
    """Couple native Cox force to a caller-supplied actual momentum solve.

    ``solve_forces(full_force_array_N)`` returns the caller's complete solve
    result; ``velocity_from_result(result)`` extracts its full nodal velocity.
    An optional ``solve_velocity_increment(external_forces_increment_n=...)``
    returns the exact velocity increment under the same fixed mixed operator.

    ``points_m`` contains the ordered contact ring; ``contact_indices`` maps
    it into the full force/velocity arrays. ``tangents`` are the caller's
    native advancing tangent vectors. History must already be projected into
    the caller's current constraint space. ``blend_weight`` is the one frozen
    weight for this trial, or "adaptive" to use the ring relaxation at the
    current mixed solve. Adaptive trials also require dt_s and contact_inertia.

    The native finite probe, scalar root branches, 80 bisections, and final
    force solve are retained. Optional cap/reaction inputs are explicit;
    their defaults match the actual uncapped Case175 Blend case. The result
    contains no prescribed displacement or replacement velocity.
    """
    points = np.asarray(points_m, dtype=float)
    contact = np.asarray(contact_indices, dtype=int)
    tangent = np.asarray(tangents, dtype=float)
    full_forces = np.asarray(base_forces_n, dtype=float).copy()
    old_velocity = np.asarray(projected_old_velocity_m_s, dtype=float)
    adaptive = blend_weight == 'adaptive'
    weight = 1. if adaptive else float(blend_weight)
    relaxation = {}
    line_lengths = ring_segment_lengths(points)

    def native_force(velocity):
        return compute_fcox(
            points_m=points, velocities_m_s=velocity,
            line_direction=tangent, slide_direction=tangent,
            surface_tension_n_m=float(surface_tension_n_m),
            theta_eq_rad=float(theta_eq_rad),
            viscosity_pa_s=float(viscosity_pa_s),
            macro_length_m=float(macro_length_m),
            slip_length_m=float(slip_length_m),
            min_angle_rad=float(min_angle_rad),
            max_angle_rad=float(max_angle_rad), force_law=force_law)

    def contact_speed(velocity):
        return float(np.mean(np.einsum(
            "ij,ij->i", np.asarray(velocity)[contact], tangent)))

    # Same native base-force solve and finite gamma-sized test traction.
    base_result = solve_forces(full_forces)
    base_velocity = np.asarray(velocity_from_result(base_result), dtype=float)
    test_traction_n_m = max(float(surface_tension_n_m), 1.0e-12)
    test_forces = np.asarray(full_forces, dtype=float).copy()
    test_forces[contact] += test_traction_n_m * line_lengths[:, None] * tangent
    if solve_velocity_increment is None:
        test_result = solve_forces(test_forces)
        test_velocity = np.asarray(velocity_from_result(test_result), dtype=float)
    else:
        test_velocity = base_velocity + solve_velocity_increment(
            external_forces_increment_n=(test_forces - full_forces))
    base_speed = contact_speed(base_velocity)
    test_speed = contact_speed(test_velocity)
    mobility = (test_speed - base_speed) / test_traction_n_m
    old_contact_speed = contact_speed(old_velocity)
    if adaptive:
        if force_law != "full_cosine" or contact_inertia is None:
            raise ValueError("Adaptive Cox needs the ring inertia and full-cosine law")
        base_speed, mobility, relaxation = adaptive_cox_stage(
            inertia=contact_inertia, contact_indices=contact, tangents=tangent,
            lengths_m=line_lengths, dt_s=dt_s, base_speed=base_speed, mobility=mobility,
            old_speed=old_contact_speed, theta_eq_rad=theta_eq_rad,
            viscosity_pa_s=viscosity_pa_s, surface_tension_n_m=surface_tension_n_m,
            macro_length_m=macro_length_m, slip_length_m=slip_length_m,
            min_angle_rad=min_angle_rad, max_angle_rad=max_angle_rad)
        weight = relaxation["cox_relaxation_weight"]
    elif weight != 1.0:
        base_speed = (1.0 - weight) * old_contact_speed + weight * base_speed
        mobility *= weight

    def cox_traction(speed_m_s: float) -> float:
        force = native_force(float(speed_m_s) * tangent)[0]
        return float(np.mean(np.einsum(
            "ij,ij->i", force, tangent) / np.maximum(line_lengths, 1.0e-30)))

    balance = solve_native_scalar_balance(
        base_speed=base_speed, implicit_cox_mobility_m2_n_s=mobility,
        cox_traction=cox_traction,
        surface_tension_n_m=float(surface_tension_n_m),
        contact_angle_deg=float(theta_eq_rad) * 180.0 / math.pi,
        force_law=force_law, cox_upper_speed_m_s=cox_upper_speed_m_s,
        mass_supply_contact_reaction_enabled=mass_supply_contact_reaction_enabled,
        solver_mass_supply_speed_cap=solver_mass_supply_speed_cap)
    root_speed = balance["speed_m_s"]
    cox_force, theta_dyn, slide_speed = native_force(root_speed * tangent)
    final_forces = np.asarray(full_forces, dtype=float).copy()
    final_forces[contact] += cox_force
    reaction_force = np.zeros_like(cox_force)
    if balance["angle_active_set"] > 0.5 or balance["mass_supply_active_set"] > 0.5:
        reaction_force = balance["reaction_traction_n_m"] * line_lengths[:, None] * tangent
        final_forces[contact] += reaction_force

    # Solve the actual final assembled force; do not combine affine answers.
    final_result = solve_forces(final_forces)
    final_velocity = np.asarray(velocity_from_result(final_result), dtype=float)
    final_contact_speed = contact_speed(final_velocity)
    stage_velocity = final_velocity
    if weight != 1.0:
        final_contact_speed = ((1.0 - weight) * old_contact_speed
                               + weight * final_contact_speed)
        stage_velocity = (1.0 - weight) * old_velocity + weight * final_velocity

    # These are separately named checks, with no acceptance decision here.
    recomputed_cox_force, recomputed_theta, recomputed_slide_speed = native_force(
        stage_velocity[contact])
    return dict(
        cox_time_weight=weight, cox_relaxation=relaxation,
        solve_result=final_result,
        velocity_m_s=final_velocity,
        solver_used_total_forces_n=final_forces,
        solver_used_cox_force_n=cox_force,
        solver_used_contact_reaction_force_n=reaction_force,
        solver_used_theta_dynamic_rad=theta_dyn,
        solver_used_slide_speed_m_s=slide_speed,
        root_speed_m_s=root_speed,
        recovered_stage_contact_speed_m_s=final_contact_speed,
        postsolve_speed_residual_m_s=abs(final_contact_speed - root_speed),
        postsolve_recomputed_cox_force_n=recomputed_cox_force,
        postsolve_recomputed_theta_dynamic_rad=recomputed_theta,
        postsolve_recomputed_slide_speed_m_s=recomputed_slide_speed,
        postsolve_cox_force_difference_n=recomputed_cox_force - cox_force,
        stage_base_speed_m_s=base_speed,
        stage_mobility_m2_n_s=mobility,
        test_traction_n_m=test_traction_n_m,
        angle_active_set=balance["angle_active_set"],
        mass_supply_active_set=balance["mass_supply_active_set"],
        reaction_traction_n_m=balance["reaction_traction_n_m"],
        postsolve_checks_are_acceptance_gates=False)


__all__ = ["contact_ring_mass", "adaptive_cox_stage", "cox_quartic_weight", "compute_fcox", "solve_implicit_fcox", "native_cox_contact_line_force_ring", "cox_contact_line_force_ring", "cox_log_factor", "cox_voinov_dynamic_angle", "ring_segment_lengths", "solve_native_scalar_balance"]
