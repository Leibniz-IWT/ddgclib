"""Timestep selection for capillary-flow benchmarks.

This file can be copied and imported on its own. It requires only NumPy.
It returns a timestep in seconds when coordinates, velocities and
accelerations are supplied in metres, metres per second and metres per
second squared.

Example:
    from time_step_control import DeformationTimestepController, estimate_dt, trial_edge_strain

    controller = DeformationTimestepController.from_release(
        xyz, edges, u0, a0, maximum_dt_s=maximum_dt_s)

Use the velocity and acceleration of the monitored points. If the solver
constrains their motion, supply the corresponding constrained fields.
The caller supplies the acceleration from its initial force solve.
The single-step controller supports the edge-deformation ladder and the
1x capillary-power ceiling. The transactional step-doubling controller uses
the consistent-field error norm and the caller's declared tolerances.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping

import numpy as np


__all__ = [
    "BenchmarkProgress",
    "estimate_dt", "trial_edge_strain", "DeformationTimestepController", "Case175TimestepController",
    "NEAR_EXPLICIT_CAPILLARY_WEIGHT", "near_explicit_ceiling", "initial_fixed_timestep",
    "validate_fixed_timestep", "largest_generalized_eigenvalue",
    "lumped_capillary_frequency_bound", "explicit_kick_drift_ceiling", "explicit_mesh_rates",
    "capillary_and_viscous_power", "capillary_power_passes", "require_capillary_power",
    "AdaptiveController", "AdaptivePolicy",
    "AdaptiveState", "AdaptationLimitError", "TrialStateAdmissionError",
    "StepDoublingErrorNorm",
]


NEAR_EXPLICIT_CAPILLARY_WEIGHT = 1e-6


class BenchmarkProgress:
    """Bound the work of a contact-flow benchmark without changing its timesteps.

    Compare non-overlapping blocks of accepted steps with the original
    requested duration. Rejects never count. The wall limit is a separate
    machine-dependent safety measure, checked at accepted-step boundaries.
    """

    block_steps = 500
    min_fraction = 0.001
    wall_limit_s = 4 * 3600

    @classmethod
    def policy(cls):
        return dict(block_accepted_steps=cls.block_steps,
                    minimum_fraction_of_requested_time=cls.min_fraction,
                    wall_clock_limit_s=cls.wall_limit_s,
                    check='non-overlapping blocks from step zero, after acceptance')

    def __init__(self, target_s):
        if not math.isfinite(target_s) or target_s <= 0:
            raise ValueError('Expected a positive benchmark duration')
        self.target_s = float(target_s)
        self.block_start_s = 0.

    def after_accept(self, step, time_s, elapsed_wall_s):
        if time_s >= self.target_s:
            return None
        advance = time_s - self.block_start_s
        minimum = self.target_s * self.min_fraction
        boundary = step > 0 and step % self.block_steps == 0
        if boundary and advance < minimum and not math.isclose(advance, minimum, rel_tol=1e-12):
            code = 'progress_limit'
            reason = (f'{self.block_steps} accepted steps advanced {advance:.12g} s, '
                      f'below {minimum:.12g} s ({self.min_fraction:.3%} of the requested duration)')
        elif elapsed_wall_s >= self.wall_limit_s:
            code = 'wall_clock_limit'
            reason = f'Simulation wall time reached {self.wall_limit_s:g} s'
        else:
            if boundary:
                self.block_start_s = float(time_s)
            return None
        return dict(code=code, reason=reason, accepted_steps=int(step),
                    simulated_time_s=float(time_s), requested_time_s=self.target_s,
                    block_start_s=self.block_start_s, block_advance_s=float(advance),
                    minimum_block_advance_s=minimum, elapsed_wall_s=float(elapsed_wall_s))

    @classmethod
    def verify_stop(cls, record, target_s, accepted_times):
        """Replay the progress rule and check the recorded last accepted time."""
        check = cls(target_s)
        decision = None
        for n, t in enumerate(accepted_times, 1):
            if decision is not None:
                raise ValueError('History continued past the recorded benchmark limit')
            elapsed = record['elapsed_wall_s'] if n == record['accepted_steps'] else 0.
            decision = check.after_accept(n, float(t), elapsed)
        if decision is None or decision != record:
            raise ValueError('Benchmark stop cannot be reproduced from the saved history')


def largest_generalized_eigenvalue(stiffness, mass):
    """Estimate the largest mode of a symmetric stiffness and positive mass pair."""
    from scipy.sparse.linalg import eigsh

    values = eigsh(stiffness, M=mass, k=1, which='LA', tol=1e-8, return_eigenvectors=False,
                   v0=np.linspace(1., 2., mass.shape[0]))
    return float(values[0])


def lumped_capillary_frequency_bound(stiffness, nodal_mass):
    """Bound the Cartesian capillary frequency for row-sum lumped nodal mass."""
    inverse_sqrt = 1/np.sqrt(np.repeat(nodal_mass, 3))
    return math.sqrt(float(np.max(inverse_sqrt*(abs(stiffness)@inverse_sqrt))))


def explicit_kick_drift_ceiling(viscous_rate_s_inv, capillary_frequency_s_inv):
    """Return the sufficient release step for simultaneous viscous and capillary modes."""
    denominator = viscous_rate_s_inv + math.hypot(viscous_rate_s_inv, 2*capillary_frequency_s_inv)
    return 4/denominator if denominator else math.inf


def explicit_mesh_rates(mass, viscous, capillary, basis):
    """Estimate the two largest rates on the current admissible velocity space.

    All three input matrices use vector degrees of freedom in the same order.
    Use the actual mass matrix, including any diagonal mass floor. The
    kick-drift estimate concerns the linear viscous and capillary terms only.
    """
    def project(matrix):
        reduced = basis.T @ matrix @ basis
        return (reduced + reduced.T) * 0.5

    reduced_mass = project(mass)
    def rate(matrix):
        operator = project(matrix)
        if not operator.nnz or not np.any(operator.data):
            return 0.
        value = largest_generalized_eigenvalue(operator, reduced_mass)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid explicit stiffness rate")
        return value

    return rate(viscous), math.sqrt(rate(capillary))


def near_explicit_ceiling(mesh_frequency_s_inv, geometry_frequency_s_inv, *, zero_stability_floor=False):
    """Return the timestep bound for near-explicit capillary blending.

    Invert both the geometry-based weight and the mesh stability floor at
    NEAR_EXPLICIT_CAPILLARY_WEIGHT. Use zero_stability_floor to keep the
    mesh-dependent floor inactive. A zero frequency imposes no bound.
    """
    mesh_frequency = float(mesh_frequency_s_inv)
    geometry_frequency = float(geometry_frequency_s_inv)
    if not all(math.isfinite(frequency) and frequency >= 0.0
               for frequency in (mesh_frequency, geometry_frequency)):
        raise ValueError("Capillary frequencies must be finite and nonnegative")

    weight = NEAR_EXPLICIT_CAPILLARY_WEIGHT
    geometry_ratio = (weight / (1.0 - weight)) ** 0.25
    mesh_ratio = 2.0 if zero_stability_floor else 2.0 / math.sqrt(1.0 - 2.0 * weight)
    geometry_limit = geometry_ratio / geometry_frequency if geometry_frequency else math.inf
    mesh_limit = mesh_ratio / mesh_frequency if mesh_frequency else math.inf
    return min(geometry_limit, mesh_limit)


def initial_fixed_timestep(ceilings_s, output_interval_s, *, minimum_dt_s, maximum_dt_s, safety_factor=0.9):
    """Select a common first timestep from release limits for a fixed time grid.

    Apply the margin to the tightest ceiling, then select the largest step
    that divides the output interval on the controller's picosecond clock.
    """
    ceilings = np.asarray(ceilings_s, dtype=float)
    if ceilings.size == 0 or np.isnan(ceilings).any() or np.any(ceilings <= 0.0):
        raise ValueError('Supply positive timestep ceilings at release')
    if (not all(math.isfinite(value) for value in (output_interval_s, minimum_dt_s, maximum_dt_s, safety_factor))
            or output_interval_s <= 0 or not 0 < minimum_dt_s <= maximum_dt_s or not 0 < safety_factor <= 1):
        raise ValueError('Invalid fixed time grid bounds or safety factor')
    interval_ticks = round(output_interval_s*1e12)
    if not math.isclose(output_interval_s, interval_ticks*1e-12, rel_tol=0.0, abs_tol=math.ulp(output_interval_s)):
        raise ValueError('Output interval must be representable on the picosecond clock')
    limit = min(safety_factor*float(np.min(ceilings)), maximum_dt_s)
    subdivisions = math.ceil(output_interval_s/limit)
    max_subdivisions = min(interval_ticks, math.floor(output_interval_s/minimum_dt_s))
    while subdivisions <= max_subdivisions:
        if interval_ticks % subdivisions == 0:
            return (interval_ticks//subdivisions)*1e-12
        subdivisions += 1
    raise NoTimeProgressError('Release timestep limits admit no common fixed step on the output grid')


def validate_fixed_timestep(timestep_s, intervals_s, *, minimum_dt_s, maximum_dt_s):
    """Check that a fixed physical step matches the requested run and output intervals."""
    if not math.isfinite(timestep_s) or not minimum_dt_s <= timestep_s <= maximum_dt_s or timestep_s <= 0.0:
        raise ValueError('Use a fixed timestep within the supplied bounds')
    for interval in intervals_s:
        steps = interval/timestep_s
        if not math.isfinite(steps) or not math.isclose(steps, round(steps), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError('The fixed timestep must divide the run length and all output and remesh intervals')


def capillary_and_viscous_power(velocity, capillary_force, points, tets, viscosity):
    """Return (-sum(u * Fnum), integral(2 mu D(u):D(u))) in watts.

    Use the solved trial velocity, the numerical capillary force in newtons,
    and the pre-update tetrahedral mesh in metres. Viscosity is in Pa s and
    can be scalar or per tetrahedron. As in the original power check, only
    tetrahedra with volume greater than 1e-30 m^3 contribute viscous power.
    """
    velocity = np.asarray(velocity, dtype=float)
    capillary_force = np.asarray(capillary_force, dtype=float)
    if velocity.ndim != 2 or velocity.shape[1] != 3 or capillary_force.shape != velocity.shape:
        raise ValueError("Trial velocity and capillary force must have the same (n_points, 3) shape")
    viscosity = np.asarray(viscosity, dtype=float).ravel()
    if not np.isfinite(viscosity).all() or np.any(viscosity < 0.0):
        raise ValueError("Viscosity must be finite and nonnegative")
    numerical_power = -float(np.einsum("ij,ij->", velocity, capillary_force))
    if not np.any(viscosity):
        return numerical_power, 0.0

    points = np.asarray(points, dtype=float)
    tets = np.asarray(tets)
    if points.shape != velocity.shape or not np.isfinite(points).all():
        raise ValueError("Assembly points must be finite and match the trial velocity shape")
    if (tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in "iu"
            or np.any(tets < 0) or np.any(tets >= len(points))):
        raise ValueError("Tetrahedra must contain four valid point indices per row")
    if viscosity.size not in (1, len(tets)):
        raise ValueError("Supply one viscosity or one value per tetrahedron")

    tet_points = points[tets]
    edges = tet_points[:, 1:] - tet_points[:, :1]
    cofactor_a = np.cross(edges[:, 1], edges[:, 2])
    cofactor_b = np.cross(edges[:, 2], edges[:, 0])
    cofactor_c = np.cross(edges[:, 0], edges[:, 1])
    determinant = np.einsum("ij,ij->i", edges[:, 0], cofactor_a)
    volumes = np.abs(determinant) / 6.0
    active = volumes > 1e-30
    cofactors = np.stack((cofactor_a[active], cofactor_b[active], cofactor_c[active]), axis=1)
    gradients = cofactors / determinant[active, None, None]
    local_velocity = velocity[tets[active]]
    relative_velocity = local_velocity[:, 1:] - local_velocity[:, :1]
    velocity_gradient = np.einsum("tia,tib->tab", relative_velocity, gradients)
    strain = 0.5 * (velocity_gradient + velocity_gradient.transpose(0, 2, 1))
    mu = viscosity[0] if viscosity.size == 1 else viscosity[active]
    viscous_power = float(np.sum(2.0 * mu * volumes[active] * np.einsum("tij,tij->t", strain, strain)))
    return numerical_power, viscous_power


def capillary_power_passes(theta_gamma, numerical_power_w, viscous_power_w):
    """Apply the original 1x admission rule to the two trial powers."""
    if not all(math.isfinite(value) for value in (theta_gamma, numerical_power_w, viscous_power_w)):
        return False
    return (theta_gamma <= NEAR_EXPLICIT_CAPILLARY_WEIGHT
            or (viscous_power_w > 0.0 and numerical_power_w <= viscous_power_w))


def require_capillary_power(theta_gamma, numerical_power_w, viscous_power_w):
    """Reject a trial that exceeds the shared 1x capillary power budget."""
    if not capillary_power_passes(theta_gamma, numerical_power_w, viscous_power_w):
        raise TrialStateAdmissionError(
            f"Capillary power budget: numerical {numerical_power_w:.10g} W, viscous {viscous_power_w:.10g} W")


def estimate_dt(points, edges, velocity, acceleration=None, *, strain_target):
    """Return the most restrictive deformation timestep over the given edges.

    points, velocity and acceleration are arrays of shape (n_points, dim).
    edges is a nonempty array of shape (n_edges, 2) of zero-based integer
    point indices. strain_target is the allowed relative edge displacement
    (for example 0.05 for 5 percent).

    For each edge ij, the kick-drift predictor x_new = x + dt*(u + dt*a)
    gives the conservative bound

        dt * ||u_j - u_i|| + dt**2 * ||a_j - a_i|| <= strain_target * ||x_j - x_i||.

    Supply a finite initial acceleration to estimate a step from rest.
    Omit acceleration to use only the current relative velocity. If all
    monitored edges have zero relative motion, return infinity because
    deformation gives no bound. Apply other stability, accuracy, and
    remaining-time limits in the caller, then check the actual trial step.
    """
    xyz, u, a, i, j = _edge_inputs(points, edges, velocity, acceleration)
    target = float(strain_target)
    if not np.isfinite(target) or target <= 0:
        raise ValueError("strain_target must be finite and positive")

    with np.errstate(over="ignore"):
        length = np.hypot.reduce(xyz[j] - xyz[i], axis=1)
        speed = np.hypot.reduce(u[j] - u[i], axis=1)
        accel = np.zeros_like(speed) if a is None else np.hypot.reduce(a[j] - a[i], axis=1)
        budget = target * length
    if np.any(budget <= 0) or not np.isfinite(budget).all():
        raise ValueError("each monitored edge must have a positive, finite displacement budget")
    if not np.isfinite(speed).all() or not np.isfinite(accel).all():
        raise ValueError("edge velocity and acceleration differences must be finite")

    # Solve accel*dt**2 + speed*dt = budget without subtracting roots.
    # Dividing first by the budget gives rates in inverse seconds.
    with np.errstate(over="ignore", divide="ignore"):
        half_velocity_rate = (0.5 * speed) / budget
        acceleration_rate = np.sqrt(accel) / np.sqrt(budget)
        inverse_dt = half_velocity_rate + np.hypot(half_velocity_rate, acceleration_rate)
        dt = float(1.0 / np.max(inverse_dt))

    if dt == 0.0:
        raise ValueError("the deformation timestep is below floating-point range")
    return dt


def _edge_inputs(points, edges, velocity, acceleration=None):
    xyz = np.asarray(points, dtype=float)
    edge_nodes = np.asarray(edges)
    u = np.asarray(velocity, dtype=float)
    a = None if acceleration is None else np.asarray(acceleration, dtype=float)

    if xyz.ndim != 2 or xyz.shape[0] < 2 or xyz.shape[1] == 0:
        raise ValueError("points must have shape (n_points, dim) with at least two points")
    if u.shape != xyz.shape or (a is not None and a.shape != xyz.shape):
        raise ValueError("velocity and acceleration must have the same shape as points")
    if not np.isfinite(xyz).all() or not np.isfinite(u).all() or (a is not None and not np.isfinite(a).all()):
        raise ValueError("points, velocity and supplied acceleration must be finite")
    if edge_nodes.ndim != 2 or edge_nodes.shape[1] != 2 or len(edge_nodes) == 0:
        raise ValueError("edges must have shape (n_edges, 2) and contain at least one edge")
    if edge_nodes.dtype.kind not in "iu":
        raise ValueError("edges must contain integer point indices")
    if np.any(edge_nodes < 0) or np.any(edge_nodes >= len(xyz)):
        raise ValueError("edge point indices are out of range")

    i, j = edge_nodes.T
    return xyz, u, a, i, j



def trial_edge_strain(points, edges, solved_velocity, dt_s):
    """Return max(dt * relative solved speed / original edge length).

    Supply the coordinates before the trial and the velocities actually
    returned by the trial solve. Case175 supplies the consecutive bridge
    meridian edges and their corresponding constrained point velocities.
    """
    xyz, u, _, i, j = _edge_inputs(points, edges, solved_velocity)
    dt_s = float(dt_s)
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    lengths = np.linalg.norm(xyz[j] - xyz[i], axis=1)
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("monitored edge lengths must be finite and positive")
    relative_speed = np.linalg.norm(u[j] - u[i], axis=1)
    strain = float(np.max(dt_s * relative_speed / lengths))
    if not np.isfinite(strain):
        raise ValueError("trial edge strain must be finite")
    return strain


class DeformationTimestepController:
    """Control single physical steps using material edge deformation.

    Use from_release to select the first trial from the initial fields.
    For each trial call propose, solve, and compute trial_edge_strain.
    Call accept(strain) only once all solver and geometry checks pass.
    Call reject() after a failed trial and retry from the last accepted state.
    A False return from reject() means there is no smaller rung to try.
    Record the accepted time using the trial dt before accept can grow it.

    Pass the result of near_explicit_ceiling to propose for a zero-viscosity
    trial. To enforce the 1x rule, pass the capillary weight and both trial
    powers to accept before committing the physical state.

    The caller may scale the timestep ladder, bound it from below, or set a
    fixed step. Pass maximum_dt_s=None to omit the upper bound.
    A case can override the 15% material edge-strain limit per controller.
    """

    strain_limit = 0.15
    growth_strain_target = 0.05
    levels_s = (
        1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4,
        0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5,
        1.0, 2.0, 5.0, 10.0,
    )
    # Tolerance when identifying the next distinct rung.
    _rung_tolerance_s = 1e-12

    @classmethod
    def from_release(cls, points, edges, velocity, acceleration, *,
                     maximum_dt_s, strain_limit=None, minimum_dt_s=None, ladder_scale=1.0):
        """Select the first trial on the same ladder used for retries and growth.

        Bound the kick-drift displacement on the monitored edges using the
        growth target, or a stricter admission limit. A stationary equilibrium
        has no deformation bound. The ordinary solver and admission checks
        still run at the proposed step, even for the first interval.
        """
        target = min(cls.growth_strain_target,
                     cls.strain_limit if strain_limit is None else float(strain_limit))
        bound = estimate_dt(points, edges, velocity, acceleration, strain_target=target)
        ceiling = float(maximum_dt_s) if maximum_dt_s is not None else math.inf
        limit = min(bound, ceiling)
        # A uniformly translating or stationary mesh may have no finite bound.
        controller = cls(limit if math.isfinite(limit) else cls.levels_s[-1]*ladder_scale,
                         maximum_dt_s, strain_limit=strain_limit,
                         minimum_dt_s=minimum_dt_s, ladder_scale=ladder_scale)
        rung = max((x for x in controller.levels_s if x <= limit), default=None)
        if rung is None:
            raise NoTimeProgressError(
                f'Release limit {limit:g} s is below the smallest allowed step '
                f'{controller.levels_s[0]:g} s')
        controller.dt_s = rung
        controller.release = dict(method='edge_deformation', strain_target=target,
                                  deformation_limit_s=bound if math.isfinite(bound) else None,
                                  ladder_dt_s=rung)
        return controller

    def __init__(self, initial_dt_s, maximum_dt_s=1.0, *, strain_limit=None,
                 minimum_dt_s=None, ladder_scale=1.0, fixed_timestep_s=None):
        self.dt_s = float(initial_dt_s)
        if not np.isfinite(self.dt_s) or self.dt_s <= 0:
            raise ValueError("initial_dt_s must be finite and positive")
        self.maximum_dt_s = None if maximum_dt_s is None else float(maximum_dt_s)
        if self.maximum_dt_s is not None and (
            not np.isfinite(self.maximum_dt_s) or self.maximum_dt_s <= 0
        ):
            raise ValueError("maximum_dt_s must be finite and positive, or None")
        if strain_limit is not None:
            self.strain_limit = float(strain_limit)
            if not np.isfinite(self.strain_limit) or self.strain_limit <= 0.0:
                raise ValueError("strain_limit must be finite and positive")
        scale = float(ladder_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError('ladder_scale must be finite and positive')
        if minimum_dt_s is not None:
            minimum_dt_s = float(minimum_dt_s)
            if (not math.isfinite(minimum_dt_s) or self.maximum_dt_s is None
                    or not 0.0 < minimum_dt_s <= self.maximum_dt_s):
                raise ValueError('Supply ordered positive bounds for a bounded timestep ladder')
            scale *= 10.**(math.floor(math.log10(minimum_dt_s)) - math.floor(math.log10(scale*self.levels_s[0])))
        self.levels_s = tuple(scale*level for level in self.levels_s)
        self._rung_tolerance_s *= scale
        if minimum_dt_s is not None:
            self.levels_s = tuple(sorted({minimum_dt_s, self.maximum_dt_s}
                | {level for level in self.levels_s if minimum_dt_s <= level <= self.maximum_dt_s}))
        self.fixed_timestep_s = None
        if fixed_timestep_s is not None:
            fixed = float(fixed_timestep_s)
            if (not math.isfinite(fixed) or fixed <= 0.0
                    or (minimum_dt_s is not None and fixed < minimum_dt_s)
                    or (self.maximum_dt_s is not None and fixed > self.maximum_dt_s)):
                raise ValueError('A fixed timestep must be positive and within the supplied bounds')
            self.fixed_timestep_s = self.dt_s = self.maximum_dt_s = fixed
            self.levels_s = (fixed,)
            self._rung_tolerance_s = min(self._rung_tolerance_s, fixed*1e-3)
        self.clean_steps = 0
        self.accepted_intervals = 0
        self.accepted_physical_steps = 0
        self.rejected_intervals = 0
        self.attempted_intervals = 0
        self.attempted_solver_calls = 0

    def propose(self, time_s, next_snapshot_s, final_time_s, *, capillary_ceiling_s=math.inf):
        """Clip and retain the trial dt at the next output or final time.

        Both supplied boundaries must be later than time_s. Pass None as
        next_snapshot_s when there is no scheduled output boundary.
        Round a finite capillary ceiling down to an available ladder level.
        """
        time_s = float(time_s)
        final_time_s = float(final_time_s)
        if not np.isfinite([time_s, final_time_s]).all() or final_time_s <= time_s:
            raise ValueError("final_time_s must be finite and greater than time_s")
        dt_s = min(self.dt_s, final_time_s - time_s)
        if next_snapshot_s is not None:
            next_snapshot_s = float(next_snapshot_s)
            if not np.isfinite(next_snapshot_s) or next_snapshot_s <= time_s:
                raise ValueError("next_snapshot_s must be finite and greater than time_s")
            dt_s = min(dt_s, next_snapshot_s - time_s)
        if self.maximum_dt_s is not None:
            dt_s = min(dt_s, self.maximum_dt_s)
        capillary_ceiling_s = float(capillary_ceiling_s)
        if math.isnan(capillary_ceiling_s) or capillary_ceiling_s <= 0.0:
            raise ValueError("The capillary timestep ceiling must be positive")
        if math.isfinite(capillary_ceiling_s):
            capillary_level = max((level for level in self.levels_s if level <= capillary_ceiling_s), default=0.0)
            if capillary_level == 0.0:
                raise NoTimeProgressError("Capillary timestep ceiling is below the available ladder levels")
            dt_s = min(dt_s, capillary_level)
        self.dt_s = dt_s
        return self.dt_s

    def reject(self):
        """Move down one rung and reset the accepted-step count if possible."""
        smaller = [level for level in self.levels_s if level < self.dt_s - self._rung_tolerance_s]
        if not smaller:
            return False
        self.dt_s = max(smaller)
        self.clean_steps = 0
        return True

    def accept(self, strain_increment, *, capillary_power=None):
        """Record an accepted trial and grow one rung after sufficiently small strains.

        When supplied, capillary_power is (theta_gamma, numerical watts,
        viscous watts). A failed budget raises TrialStateAdmissionError
        before changing the controller state. Call reject to retry.
        """
        strain_increment = float(strain_increment)
        if not np.isfinite(strain_increment) or not 0.0 <= strain_increment <= self.strain_limit:
            raise ValueError(f"accepted trial strain must be finite and between 0 and {self.strain_limit:g}")
        if capillary_power is not None:
            require_capillary_power(*capillary_power)
        self.clean_steps += 1
        if self.clean_steps >= 2 and strain_increment < self.growth_strain_target:
            larger = [level for level in self.levels_s if level > self.dt_s + self._rung_tolerance_s]
            if larger:
                self.dt_s = min(larger)
            self.clean_steps = 0

    @staticmethod
    def accepted_time(time_s, dt_s):
        """Advance the accepted clock with the native 12-digit rounding."""
        return round(time_s + dt_s, 12)

    @staticmethod
    def next_snapshot(next_snapshot_s, snapshot_interval_s):
        """Advance the output clock with the native 9-digit rounding."""
        return round(next_snapshot_s + float(snapshot_interval_s), 9)

    def attempt_step(self, state, target, step, *, check_capillary_power=False):
        """Evaluate one solver callback and commit the clock only after acceptance."""
        h = self.propose(state.time, None, target)
        if self.fixed_timestep_s is not None:
            if not math.isclose(h, self.fixed_timestep_s, rel_tol=0.0, abs_tol=8*np.spacing(target)):
                raise NoTimeProgressError('Output time is off the fixed physical timestep grid')
            h = self.fixed_timestep_s
        endpoint = target if h == target-state.time else min(target, self.accepted_time(state.time, h))
        if endpoint <= state.time:
            raise NoTimeProgressError('Deformation timestep cannot advance physical time')
        self.attempted_intervals += 1
        self.attempted_solver_calls += 1
        record = dict(attempt=self.attempted_intervals, time_start=state.time,
                      requested_endpoint=endpoint, interval=h, attempted_solver_calls=1)
        try:
            trial = step(state.clone(), h)
            diagnostics = trial.diagnostics
            powers = None
            if self.fixed_timestep_s is not None:
                record['diagnostics'] = diagnostics
            if check_capillary_power:
                powers = (diagnostics['blend_beta_gamma'], diagnostics['capillary_correction_power_w'],
                          diagnostics['physical_viscous_power_w'])
                if (diagnostics['blend_geometry_viscous_rate_s_inv'] == 0.0
                        and diagnostics['blend_capillary_stability_floor'] != 0.0):
                    raise TrialStateAdmissionError('The trial timestep activates the inviscid capillary stability floor')
            end_state = _default_extract(trial, state, endpoint)
            self.accept(diagnostics['material_edge_strain_increment'], capillary_power=powers)
        except FloatingPointError as error:
            self.rejected_intervals += 1
            can_retry = self.reject()
            record.update(accepted=False, accepted_physical_steps=0, next_macro_dt=self.dt_s,
                          failure_type=type(error).__name__, failure_message=str(error))
            if not can_retry:
                raise AdaptationLimitError('Deformation trial failed at the minimum step; no state advanced',
                                           record) from error
            return None, None, record

        self.accepted_intervals += 1
        self.accepted_physical_steps += 1
        record.update(accepted=True, accepted_physical_steps=1, next_macro_dt=self.dt_s, diagnostics=diagnostics)
        return end_state, trial, record


# Retain the import name used by earlier driver snapshots.
Case175TimestepController = DeformationTimestepController

# Transactional controller retained from solver_unification/adaptive_time_v1.
class StateContractError(ValueError):
    """Invalid/incomplete physical history; not a timestep-retry failure."""


class TrialStateAdmissionError(FloatingPointError):
    """A returned physical trial is nonfinite or explicitly inadmissible."""


class NoTimeProgressError(RuntimeError):
    """The requested step cannot advance representable physical time."""


class AdaptationLimitError(RuntimeError):
    """An unchanged accepted state cannot pass at the allowed minimum dt."""
    def __init__(self, message, outcome=None):
        super().__init__(message)
        self.outcome = outcome


def _array(value, name):
    result = np.array(value, dtype=float, copy=True)
    if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
        raise StateContractError('Finite (count,3) '+name+' required')
    return result


@dataclass(frozen=True)
class AdaptiveState:
    """Complete accepted primary state plus explicit application history.

    Arrays and history are owned copies. A solver receives an independent
    branch copy; mutations within a rejected branch cannot alter the accepted
    state or another branch. Any physical state outside this object must be
    covered by the transaction hooks described in ``attempt``.
    """
    time: float
    q: np.ndarray
    u: np.ndarray
    bubble: np.ndarray
    history: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not np.isfinite(self.time):
            raise StateContractError('Finite physical time required')
        q, u, bubble = _array(self.q, 'q'), _array(self.u, 'u'), _array(self.bubble, 'bubble')
        if q.shape != u.shape:
            raise StateContractError('Geometry and vertex velocity shapes differ')
        if not isinstance(self.history, Mapping):
            raise StateContractError('Application history must be an explicit mapping')
        object.__setattr__(self, 'time', float(self.time))
        object.__setattr__(self, 'q', q)
        object.__setattr__(self, 'u', u)
        object.__setattr__(self, 'bubble', bubble)
        object.__setattr__(self, 'history', copy.deepcopy(dict(self.history)))

    def clone(self):
        return AdaptiveState(self.time, self.q, self.u, self.bubble, self.history)


@dataclass(frozen=True)
class AdaptivePolicy:
    """Numerical time control, never a coefficient in the physical equations.

    dt_min/max refer to a MACRO interval. Accepted physical substeps are h1
    and h2, approximately half this interval. The returned next_dt is another
    macro interval, not a physical substep. Error norm tolerances are supplied
    externally and must be declared by the application.
    """
    dt_min: float = 1e-9
    dt_max: float = 1e-4
    order: int = 1
    safety: float = .9
    minimum_factor: float = .2
    maximum_factor: float = 2.
    rejection_maximum_factor: float = .8
    maximum_rejections: int = 30
    # The selected general-suite D1/D2/Yang runner halves a physical
    # failure and stops when the reduced proposal is below the minimum.
    physical_failure_factor: float | None = None
    reject_below_minimum_proposal: bool = False

    def validate(self):
        vals = [self.dt_min, self.dt_max, self.safety, self.minimum_factor,
            self.maximum_factor, self.rejection_maximum_factor]
        if not np.isfinite(vals).all() or not 0 < self.dt_min <= self.dt_max:
            raise ValueError('Finite positive ordered dt bounds required')
        if (isinstance(self.order, bool) or int(self.order) != self.order or self.order < 1 or
                isinstance(self.maximum_rejections, bool) or
                int(self.maximum_rejections) != self.maximum_rejections or self.maximum_rejections < 1):
            raise ValueError('Positive integer order and rejection limit required')
        if not (0 < self.safety < 1 and 0 < self.minimum_factor < 1 and
                self.maximum_factor > 1 and 0 < self.rejection_maximum_factor < 1):
            raise ValueError('Invalid timestep-control factors')
        if self.physical_failure_factor is not None and not 0 < self.physical_failure_factor < 1:
            raise ValueError('Invalid physical-failure retry factor')


@dataclass(frozen=True)
class AttemptOutcome:
    accepted: bool
    start: AdaptiveState
    full_state: AdaptiveState | None
    mid_state: AdaptiveState | None
    end_state: AdaptiveState | None
    full_result: Any
    mid_result: Any
    fine_result: Any
    interval: float
    first_dt: float
    second_dt: float
    next_dt: float
    error_ratio: float | None
    error_components: Mapping[str, float]
    summary: Mapping[str, Any]
    exception: Exception | None = None

    @property
    def accepted_states(self):
        return (self.mid_state, self.end_state) if self.accepted else ()

    @property
    def accepted_results(self):
        return (self.mid_result, self.fine_result) if self.accepted else ()


def _default_extract(result, old_state, time):
    if hasattr(result, 'history_new'):
        history = result.history_new
    elif old_state.history:
        raise StateContractError('Nonempty application history requires history_new or an explicit state_from_result callback')
    else:
        history = {}
    return AdaptiveState(time, result.q_new, result.u_new, result.bubble_new, history)


class AdaptiveController:
    """Pure time controller; physical steps and admission remain caller-owned."""
    def __init__(self, policy=None, *, recoverable_exceptions=()):
        self.policy = AdaptivePolicy() if policy is None else policy
        if not isinstance(self.policy, AdaptivePolicy):
            raise TypeError('AdaptivePolicy required')
        self.policy.validate()
        supplied_exceptions = tuple(recoverable_exceptions)
        for kind in supplied_exceptions:
            if not isinstance(kind, type) or not issubclass(kind, Exception):
                raise TypeError('Explicit recoverable Exception types required')
            if kind in (Exception, BaseException, RuntimeError, ValueError, TypeError, AssertionError):
                raise ValueError('Broad/programming exception classes cannot be declared recoverable')
        self.recoverable_exceptions = (TrialStateAdmissionError,)+supplied_exceptions
        self.attempted_intervals = 0
        self.accepted_intervals = 0
        self.accepted_physical_steps = 0
        self.rejected_intervals = 0
        self.completed_solver_calls = 0
        self.attempted_solver_calls = 0
        self.consecutive_rejections = 0

    def _interval(self, time, proposed, end_time):
        p = self.policy
        if not np.isfinite([time, proposed, end_time]).all() or proposed <= 0 or end_time <= time:
            raise ValueError('Positive dt and strictly later finite end_time required')
        remaining = end_time-time
        h = min(max(float(proposed), p.dt_min), p.dt_max, remaining)
        target = end_time if h == remaining else time+h
        h = target-time
        h1 = .5*h
        mid_time = time+h1
        h1 = mid_time-time
        h2 = target-mid_time
        if not (target > mid_time > time and h1 > 0 and h2 > 0):
            raise NoTimeProgressError('Two positive representable substeps cannot reach the proposed endpoint')
        return h, h1, h2, mid_time, target

    def attempt(self, state, proposed_dt, *, end_time, step_callback,
                error_norm, validate_result, state_from_result=None,
                reset_cache=None, snapshot_external=None, restore_external=None,
                snapshot_result=None):
        """Attempt one macro interval; caller archives the complete outcome.

        step_callback(branch_state, dt) -> numerical result. It must recompute
        dt-dependent model operators, loads and boundary laws for this dt and
        branch_state.time. error_norm(start, full_state, fine_state, interval)
        returns nonnegative DIMENSIONLESS ratios (float or named mapping),
        already scaled by declared physical tolerances. Their max, divided by
        2**order-1, is the fine-state LTE ratio. validate_result(result, old,
        new, dt) MUST check finite geometry/orientation/path and the existing
        numerical equation gates. Returning a boolean False rejects with the
        controller's typed TrialStateAdmissionError. None means that an
        assert/raise-based validator passed. Unexpected return types are
        programming errors. Physical admission failures may also raise a
        narrowly typed exception included in recoverable_exceptions.

        reset_cache() clears numerical-only caches before each independent
        full/fine branch and after rejection. Auxiliary physical histories
        belong in AdaptiveState.history with state_from_result/history_new.
        If a legacy backend also mutates external PHYSICAL state, paired
        snapshot_external()/restore_external(snapshot) hooks are mandatory.
        A deep copy of the snapshot is restored before each independent
        branch and after rejection/programming failure. Successful acceptance
        leaves external state on the second real half-step branch. Numerical
        cache clearing must never reset physical histories.

        Backend results must own their arrays/ledger objects independently
        of later solver calls. If external physical snapshot hooks are used,
        snapshot_result(result) is REQUIRED to retain force/history evidence
        before restoring external buffers. Use copy.deepcopy or an adapter
        snapshot preserving every active result field; identity is valid
        only when the adapter explicitly guarantees owned immutable results.
        It may also be supplied without external physical hooks.

        Unexpected/programming/unsupported errors propagate after restoring
        the original external state. Only explicitly declared recoverable
        errors yield an ordinary rejected outcome. No accepted state or
        external physical state is advanced on rejection.
        """
        if not isinstance(state, AdaptiveState):
            raise TypeError('AdaptiveState required')
        if not callable(step_callback) or not callable(error_norm) or not callable(validate_result):
            raise TypeError('Step, error norm and result/geometry validator callbacks are required')
        if (snapshot_external is None) != (restore_external is None):
            raise StateContractError('External physical snapshot and restore hooks must be supplied together')
        if snapshot_external is not None and snapshot_result is None:
            raise StateContractError('External-state backends require an explicit result snapshot/ownership callback')
        h, h1, h2, midtime, target = self._interval(state.time, proposed_dt, float(end_time))
        start = state.clone()
        external = copy.deepcopy(snapshot_external()) if snapshot_external is not None else None
        extract = _default_extract if state_from_result is None else state_from_result
        self.attempted_intervals += 1
        full = mid = fine = fullstate = midstate = finestate = None
        stage = 'full'
        per_attempt_calls = 0

        def restore():
            if restore_external is not None:
                restore_external(copy.deepcopy(external))
            if reset_cache is not None:
                reset_cache()

        def solve(old, dt, time):
            nonlocal per_attempt_calls, full, mid, fine, fullstate, midstate, finestate
            # The backend is allowed to operate on its owned trial copy.
            # It receives neither the accepted state's arrays/history nor
            # the comparison branch's arrays/history.
            branch = old.clone()
            self.attempted_solver_calls += 1
            per_attempt_calls += 1
            result = step_callback(branch, dt)
            self.completed_solver_calls += 1
            if snapshot_result is not None:
                result = snapshot_result(result)
            if stage == 'full': full = result
            elif stage == 'half1': mid = result
            else: fine = result
            for name in ('q_new', 'u_new', 'bubble_new'):
                if hasattr(result, name) and not np.isfinite(getattr(result, name)).all():
                    raise TrialStateAdmissionError('Nonfinite returned trial '+name)
            new = extract(result, old.clone(), time)
            if not isinstance(new, AdaptiveState):
                raise StateContractError('State extractor must return AdaptiveState with all physical history')
            if (new.q.shape != start.q.shape or new.u.shape != start.u.shape or
                    new.bubble.shape != start.bubble.shape or new.time != time):
                raise StateContractError('State extraction changed topology, primary shapes or requested physical time')
            if stage == 'full': fullstate = new.clone()
            elif stage == 'half1': midstate = new.clone()
            else: finestate = new.clone()
            valid = validate_result(result, old.clone(), new.clone(), dt)
            if valid is not None:
                if not isinstance(valid, (bool, np.bool_)):
                    raise StateContractError('Result validator must return None or one boolean scalar')
                if not bool(valid):
                    raise TrialStateAdmissionError('Result/geometry validator rejected the trial')
            return result, new.clone()

        try:
            restore()
            full, fullstate = solve(start, h, target)
            stage = 'half1'
            restore()
            mid, midstate = solve(start, h1, midtime)
            stage = 'half2'
            fine, finestate = solve(midstate, h2, target)
            stage = 'error_estimate'
            raw = error_norm(start.clone(), fullstate.clone(), finestate.clone(), h)
            if isinstance(raw, Mapping):
                components = {str(k):float(v) for k,v in raw.items()}
            else:
                components = {'combined':float(raw)}
            if not components or any(not math.isfinite(v) or v < 0 for v in components.values()):
                raise StateContractError('Error norm must return finite nonnegative scaled physical error ratios')
            divisor = 2.**self.policy.order-1.
            components = {k:v/divisor for k,v in components.items()}
            ratio = max(components.values())
            accepted = ratio <= 1.
            exception = None
        except self.recoverable_exceptions as exc:
            accepted, ratio, components, exception = False, None, {}, exc
        except BaseException:
            # Includes interruption: no externally mutated branch is left as
            # an accidentally accepted physical state.
            restore()
            raise

        p = self.policy
        if ratio is None:
            factor = p.minimum_factor if p.physical_failure_factor is None else p.physical_failure_factor
        elif ratio == 0.:
            factor = p.maximum_factor
        else:
            factor = p.safety*ratio**(-1./(p.order+1))
            factor = min(p.maximum_factor, max(p.minimum_factor, factor))
        if not accepted:
            factor = min(factor, p.rejection_maximum_factor)
        next_dt = min(p.dt_max, max(p.dt_min, h*factor))
        if accepted:
            self.accepted_intervals += 1
            self.accepted_physical_steps += 2
            self.consecutive_rejections = 0
        else:
            restore()
            self.rejected_intervals += 1
            self.consecutive_rejections += 1
        summary = dict(
            attempt=self.attempted_intervals, accepted=accepted,
            time_start=start.time, requested_endpoint=target, interval=h,
            first_physical_dt=h1, second_physical_dt=h2,
            next_macro_dt=next_dt, error_ratio=ratio,
            error_components=components, estimator_order=p.order,
            error_estimator='max scaled full-vs-two-halves difference/(2**order-1)',
            error_estimator_is_accuracy_guarantee=False,
            fine_states_accepted_without_extrapolation=accepted,
            accepted_physical_steps=2 if accepted else 0,
            attempted_solver_calls=per_attempt_calls,
            coarse_solution_discarded=True,
            failure_stage=None if exception is None else stage,
            failure_type=None if exception is None else type(exception).__name__,
            failure_message=None if exception is None else str(exception),
            external_physical_transaction=snapshot_external is not None,
            result_snapshot_callback=snapshot_result is not None,
            numerical_cache_reset_hook=reset_cache is not None,
            damping_term_added=False, physical_velocity_filter=False,
            volume_constraint_added=False, Richardson_extrapolation=False)
        outcome = AttemptOutcome(accepted, start, fullstate, midstate, finestate,
            full, mid, fine, h, h1, h2, next_dt, ratio, components, summary, exception)
        if not accepted:
            minimum = min(p.dt_min, end_time-start.time)
            if p.reject_below_minimum_proposal and h*factor < p.dt_min:
                raise AdaptationLimitError('Reduced proposal is below the retained minimum macro timestep', outcome)
            if h <= minimum*(1+16*np.finfo(float).eps):
                raise AdaptationLimitError('Step failed at the minimum permitted macro interval; no state advanced', outcome)
            if self.consecutive_rejections >= p.maximum_rejections:
                raise AdaptationLimitError('Consecutive rejection limit reached; no state advanced', outcome)
        return outcome


# Consistent field norm; free-drop callers provide zero bubble placeholders.
def signed_volumes(q, tets):
    x = np.asarray(q)[np.asarray(tets)]
    return np.einsum('ei,ei->e', x[:,1]-x[:,0],
        np.cross(x[:,2]-x[:,0], x[:,3]-x[:,0]))/6


def enriched_rms(q, u, bubble, tets):
    """Exact full consistent-mass RMS, including vertex/bubble cross inertia."""
    V = abs(signed_volumes(q, tets))
    if not np.isfinite(V).all() or np.any(V <= 0):
        raise ValueError('Error norm requires a valid starting mesh')
    local = np.asarray(u)[tets]
    total = local.sum(axis=1)
    b = np.asarray(bubble)
    # Integral |sum lambda_i*u_i + 256*prod(lambda_i)*b|^2.
    integral = np.sum(V*(
        (np.sum(local*local,axis=(1,2))+np.sum(total*total,axis=1))/20
        +(16/105)*np.sum(total*b,axis=1)
        +(65536/415800)*np.sum(b*b,axis=1)))
    # A valid full mass matrix is positive definite. Roundoff may make zero
    # negative only at the final arithmetic ulp; do not hide a finite defect.
    if integral < 0:
        raise FloatingPointError('Negative enriched squared norm')
    return float(np.sqrt(integral/V.sum()))


@dataclass(frozen=True)
class StepDoublingErrorNorm:
    tets: object
    length_scale_m: float
    position_relative_tolerance: float = 1e-4
    position_absolute_tolerance_m: float = 0.
    velocity_relative_tolerance: float = 1e-3
    velocity_absolute_tolerance_m_s: float = 1e-5
    history_error_norm: object = None

    def __post_init__(self):
        values = [self.length_scale_m, self.position_relative_tolerance,
            self.position_absolute_tolerance_m, self.velocity_relative_tolerance,
            self.velocity_absolute_tolerance_m_s]
        if (not np.isfinite(values).all() or self.length_scale_m <= 0 or
                min(values[1:]) < 0 or
                self.position_relative_tolerance*self.length_scale_m+self.position_absolute_tolerance_m <= 0 or
                self.velocity_absolute_tolerance_m_s <= 0):
            raise ValueError('Finite dimensioned error scales and positive zero-velocity allowance required')

    def evaluate(self, start, coarse, fine):
        cells = np.asarray(self.tets, dtype=int)
        delta_q = float(np.linalg.norm(fine.q-coarse.q, axis=1).max(initial=0.))
        delta_u = enriched_rms(start.q, fine.u-coarse.u,
            fine.bubble-coarse.bubble, cells)
        delta_bubble = fine.bubble-coarse.bubble
        delta_centroid = (fine.u-coarse.u)[cells].mean(axis=1)+delta_bubble
        velocity_scale = max(enriched_rms(start.q,s.u,s.bubble,cells)
            for s in (start,coarse,fine))
        q_allowance = self.position_absolute_tolerance_m+self.position_relative_tolerance*self.length_scale_m
        u_allowance = self.velocity_absolute_tolerance_m_s+self.velocity_relative_tolerance*velocity_scale
        history_error = 0.
        if any(bool(getattr(s, 'history', {})) for s in (start, coarse, fine)):
            if self.history_error_norm is None:
                raise ValueError('Nonempty physical history needs its own declared error norm')
            history_error = float(self.history_error_norm(start,coarse,fine))
            if not np.isfinite(history_error) or history_error < 0:
                raise ValueError('Finite nonnegative physical-history error ratio required')
        return dict(error_ratio=max(delta_q/q_allowance, delta_u/u_allowance, history_error),
            position_difference_linf_m=delta_q, enriched_velocity_difference_rms_m_s=delta_u,
            bubble_coefficient_difference_max_m_s=float(np.linalg.norm(delta_bubble,axis=1).max(initial=0.)),
            physical_cell_centroid_velocity_difference_max_m_s=float(np.linalg.norm(delta_centroid,axis=1).max(initial=0.)),
            position_allowance_m=q_allowance, velocity_allowance_m_s=u_allowance,
            enriched_velocity_scale_rms_m_s=velocity_scale,
            physical_history_error_ratio=history_error,
            uses_full_vertex_bubble_consistent_mass=True,
            primary_field_modified=False, cell_volume_target=False)

    def __call__(self, start, coarse, fine, dt):
        return self.evaluate(start, coarse, fine)['error_ratio']
