#!/usr/bin/env python3
"""Tetrahedral mesh quality improvement and same-time field transfer.

Copy this file alone. Python >=3.10, NumPy and SciPy are the only requirements.
All custom geometry, overlap quadrature, full-MINI projection, boundary trace,
momentum/kinetic correction and RMS admission code is included below.
No sibling modules, project checkout, private binary or source lookup is used.

    from mesh_remeshing import remesh_arrays
    new, events = remesh_arrays(q, tets, u, rho, speed,
                               bubble=bubble, faces=faces, time=time_s)

q/u=(N,3), tets=(E,4), bubble=(E,3), faces=(F,3); use SI units. ``speed``
is the case's reference velocity for admission, not a prescribed fluid speed.
Omitted incoming bubble history is zero. Omitted faces are the complete
boundary derived from the cells. Return value: (RemeshState, event list).

This is a same-time numerical remap, not a fluid timestep. It retains full
consistent vertex/bubble mass, L2 overlap projection and a minimum-mass-distance
trace/P/L/kinetic restoration. The correction affects the transferred field;
it is not a physical force, pressure solve or weak-divergence projection.
Do not drop returned bubble coefficients while claiming full-field energy
preservation. Geometry/quality gates, admission cancellation allowance and
near-gate reference recomputation remain active. No physical speed/height cap
or experimental fit is introduced.

Portability change: both scalar factors use the source's SciPy SuperLU path,
with its original full-equation residual checks, instead of a private Apple
Accelerate binary. Equations/tolerances are retained; bitwise agreement with
the different native factor backend is not promised.

The helper groups below are ordinary Python definitions using local closures
to keep the original helper names separate. No code strings are executed and
no modules are generated or loaded. Every implementation is in this file.

Run ``python mesh_remeshing.py --self-test`` for inline synthetic numerical checks.

QUICK START
-----------
    python -m pip install numpy scipy
    python -B mesh_remeshing.py --self-test

    from mesh_remeshing import remesh_arrays
    new, events = remesh_arrays(
        q, tets, u, rho=density_kg_m3, speed=reference_speed_m_s,
        bubble=bubble, faces=faces, time=time_s)
    q, tets, u, bubble = new.q, new.tets, new.u, new.bubble

Tetrahedra must be positively oriented. D1/D2 use reference speed
sqrt(gamma/(rho*radius)); this scales admission and does not prescribe motion.
Both cases share the same algorithm. new.time equals the input physical time.
Omitted bubble history starts at zero; omitted faces are the full boundary.
Preserve the returned bubble coefficients for full-field energy bookkeeping.
A call may admit no changes. Each event records admission or its rejection
reason; rejected candidates leave the last admitted state intact.

Existing six-field state objects can use remesh(state, rho, speed, ...).
state_factory=type(state) retains a compatible caller class. Optional hooks:
    remesh_constraints(candidate_state) -> physical nodal basis T or None
    remesh_geometry_basis -> precomputed sparse geometry basis
    validate_remesh_geometry(old_state, new_q, new_tets)
    validate_remesh(old_state, candidate_state)
Hooks must leave inputs untouched and reject with FloatingPointError. The
complete physical boundary remains protected even when faces is only a patch.

RemeshPolicy defaults: quality trigger0.55, target0.60, eight admitted changes
per check, sixteen proposals per change, RMS allowance
1e-4*speed + 1e-3*max(old_velocity_rms,new_velocity_rms). maximum_flips overrides
the work budget. force=True bypasses the entry trigger only; it retains the
quality-target stop. These are numerical quality/work settings, not physical
force, speed, height or volume caps. Function docstrings document all inputs.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from itertools import combinations, islice
from threading import RLock
from time import perf_counter
from types import SimpleNamespace
import argparse
import hashlib
import json

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, QhullError

BUBBLE_INTEGRAL = 32. / 105.
P1_BUBBLE_INTEGRAL = 8. / 105.
BUBBLE_MASS_INTEGRAL = 65536. / 415800.


"""Solver-independent state and the retained D1/D2 remap admission settings."""




@dataclass
class RemeshState:
    """SI-unit nodal coordinates/velocities and full MINI transfer history.

    ``faces`` may describe a surface patch. All physical boundary vertices
    are protected using the complete boundary derived from ``tets``.
    """

    time: float
    q: np.ndarray
    u: np.ndarray
    bubble: np.ndarray
    tets: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class RemeshPolicy:
    """Numerical quality, work-budget and RMS admission thresholds.

    These defaults are copied from the source release's solver.policy.Policy.
    They are not physical force, speed, height or transferred-volume caps.
    """

    velocity_rtol: float = 1e-3
    velocity_atol_fraction: float = 1e-4
    remesh_trigger: float = .55
    remesh_target: float = .60
    remesh_maximum_flips: int = 8
    remesh_maximum_candidates: int = 16

    def identity(self):
        return asdict(self)


DEFAULT_POLICY = RemeshPolicy()


@dataclass(frozen=True)
class TransferResult:
    u_new: np.ndarray
    bubble_new: np.ndarray
    tets_new: np.ndarray
    report: dict
    q_new: np.ndarray | None = None



class TransferGeometryError(FloatingPointError):
    """No transfer is returned when the overlap geometry is not verified."""



@dataclass(frozen=True)
class EnergyRestoredTransferResult:
    u_new: np.ndarray
    bubble_new: np.ndarray
    tets_new: np.ndarray
    report: dict
    q_new: np.ndarray
    u_projected: np.ndarray
    bubble_projected: np.ndarray



class EnergyRestorationError(FloatingPointError):
    """No corrected state accepted; a completed raw projection is retained."""
    def __init__(self, message, *, raw_result=None):
        super().__init__(message)
        self.raw_result = raw_result



def _rigid_basis(q, total_coefficients):
    center = np.mean(q, axis=0)
    length = float(np.max(np.linalg.norm(q-center, axis=1)))
    if not np.isfinite(length) or length <= 0:
        raise EnergyRestorationError('Nondegenerate coordinates required')
    R = np.zeros((total_coefficients, 3, 6))
    for axis in range(3):
        R[:len(q), axis, axis] = 1.
        R[:len(q), :, axis+3] = np.cross(np.eye(3)[axis], (q-center)/length)
    return R, center, length





# geometry
def _build_geometry():

    """Quality-improving local tetrahedral flips with an unchanged physical boundary.

    Only connectivity changes. All point coordinates and supplied boundary faces
    remain bitwise unchanged. A candidate is returned, never silently committed.
    The caller must transfer the COMPLETE physical state before accepting it.
    No velocity, mass, volume target, force or pressure operation lives here.
    """




    FACE_LOCAL = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
    EDGE_LOCAL = tuple(combinations(range(4), 2))


    @dataclass(frozen=True)
    class RemeshPolicy:
        trigger_mean_ratio: float = .35
        minimum_relative_improvement: float = .01
        minimum_absolute_improvement: float = 1e-5
        absolute_volume_floor: float = 1e-30
        cavity_volume_relative_tolerance: float = 5e-12
        maximum_target_cells: int = 32
        maximum_link_vertices: int = 6
        maximum_candidates: int = 128

        def validate(self):
            if (not np.isfinite([self.trigger_mean_ratio, self.minimum_relative_improvement,
                    self.minimum_absolute_improvement, self.absolute_volume_floor,
                    self.cavity_volume_relative_tolerance]).all() or
                    not 0 < self.trigger_mean_ratio <= 1 or
                    self.minimum_relative_improvement < 0 or
                    self.minimum_absolute_improvement <= 0 or
                    self.absolute_volume_floor < 1e-30 or
                    self.cavity_volume_relative_tolerance <= 0 or
                    self.maximum_target_cells < 1 or self.maximum_link_vertices < 3 or
                    self.maximum_candidates < 1):
                raise ValueError('Invalid explicit remeshing geometry policy')


    @dataclass(frozen=True)
    class FlipProposal:
        remove_cells: np.ndarray
        old_tets: np.ndarray
        new_tets: np.ndarray
        kind: str
        quality_before: np.ndarray
        quality_after: np.ndarray
        diagnostics: dict = field(default_factory=dict)

        @property
        def improvement(self):
            return float(self.quality_after.min() - self.quality_before.min())


    def signed_volumes(points, tets):
        x = np.asarray(points, dtype=float)[np.asarray(tets, dtype=int)]
        return np.einsum('ei,ei->e', x[:, 1]-x[:, 0],
                         np.cross(x[:, 2]-x[:, 0], x[:, 3]-x[:, 0])) / 6


    def mean_ratio(points, tets):
        """Signed scale/translation-invariant mean ratio; regular tetrahedron=1."""
        x = np.asarray(points, dtype=float)[np.asarray(tets, dtype=int)]
        volume = signed_volumes(points, tets)
        edge2 = sum(np.sum((x[:, i]-x[:, j])**2, axis=1) for i, j in EDGE_LOCAL)
        return np.divide(np.sign(volume)*12*(3*abs(volume))**(2/3), edge2,
                         out=np.zeros_like(volume), where=edge2 > 0)


    def quality_summary(points, tets):
        quality = mean_ratio(points, tets)
        volume = signed_volumes(points, tets)
        return dict(minimum_mean_ratio=float(quality.min()),
            mean_mean_ratio=float(quality.mean()),
            mean_ratio_quantiles=np.quantile(quality, [.01, .05, .5]).tolist(),
            minimum_volume_m3=float(volume.min()), total_signed_volume_m3=float(volume.sum()),
            tetrahedra=len(quality), positive=bool(np.all(volume > 1e-30)))


    def _triangle_sign(face):
        values = tuple(map(int, face))
        inversions = sum(values[i] > values[j] for i in range(3) for j in range(i+1, 3))
        return -1 if inversions % 2 else 1


    def _face_counts(cells):
        counts = defaultdict(int)
        signs = defaultdict(int)
        owners = defaultdict(list)
        for cell_id, tet in enumerate(cells):
            for local in FACE_LOCAL:
                face = tuple(int(tet[i]) for i in local)
                key = tuple(sorted(face))
                counts[key] += 1
                signs[key] += _triangle_sign(face)
                owners[key].append(cell_id)
        return counts, signs, owners


    def _cavity_boundary(cells):
        counts, signs, _ = _face_counts(cells)
        if any(c > 2 for c in counts.values()):
            return None
        if any(signs[k] != 0 for k, c in counts.items() if c == 2):
            return None
        return {key: signs[key] for key, count in counts.items() if count == 1}


    def validate_mesh(points, tets, faces, *, volume_floor=1e-30):
        q = np.asarray(points, dtype=float)
        cells = np.asarray(tets, dtype=int)
        boundary = np.asarray(faces, dtype=int)
        if (q.ndim != 2 or q.shape[1] != 3 or cells.ndim != 2 or cells.shape[1] != 4 or
                boundary.ndim != 2 or boundary.shape[1] != 3 or len(cells) == 0 or
                not np.isfinite(q).all() or cells.min() < 0 or cells.max() >= len(q)):
            raise ValueError('Finite valid tetrahedral mesh arrays required')
        if len({tuple(sorted(c)) for c in cells}) != len(cells):
            raise ValueError('Duplicate tetrahedra')
        if any(len(set(map(int, c))) != 4 for c in cells):
            raise ValueError('Repeated node in tetrahedron')
        if np.any(signed_volumes(q, cells) <= volume_floor):
            raise ValueError('Accepted starting mesh must be positive before remeshing')
        cavity = _cavity_boundary(cells)
        if cavity is None:
            raise ValueError('Nonmanifold or inconsistent tetrahedral face orientations')
        supplied = [tuple(sorted(map(int, f))) for f in boundary]
        if len(set(supplied)) != len(supplied) or set(cavity) != set(supplied):
            raise ValueError('Supplied boundary triangles differ from tetrahedral boundary')
        return q, cells, boundary


    def _orient_positive(points, cells):
        out = np.asarray(cells, dtype=int).copy().reshape(-1, 4)
        negative = signed_volumes(points, out) < 0
        if np.any(negative):
            out[negative, :2] = out[negative, :2][:, ::-1]
        return out


    def _link_cycle(cells, edge):
        graph = defaultdict(set)
        for cell in cells:
            others = [int(v) for v in cell if v not in edge]
            if len(others) != 2:
                return None
            graph[others[0]].add(others[1])
            graph[others[1]].add(others[0])
        if len(graph) != len(cells) or any(len(v) != 2 for v in graph.values()):
            return None
        start = min(graph)
        previous = start
        current = min(graph[start])
        cycle = [start]
        while current != start:
            if current in cycle:
                return None
            cycle.append(current)
            following = graph[current] - {previous}
            if len(following) != 1:
                return None
            previous, current = current, next(iter(following))
        return cycle if len(cycle) == len(graph) else None


    def _polygon_triangulations(cycle):
        """All combinatorial polygon triangulations up to declared small size."""
        vertices = tuple(cycle)
        if len(vertices) == 2:
            return [()]
        if len(vertices) == 3:
            return [((vertices[0], vertices[1], vertices[2]),)]
        answers = []
        for split in range(1, len(vertices)-1):
            left = _polygon_triangulations(vertices[:split+1]) if split > 1 else [()]
            right = _polygon_triangulations(vertices[split:]) if split < len(vertices)-2 else [()]
            for a in left:
                for b in right:
                    answers.append(a + b + ((vertices[0], vertices[split], vertices[-1]),))
        return answers


    def flip_candidates(points, tets, faces, policy=None, *, force=False):
        """Return strictly quality-improving candidates; do not alter any input.

        Default search targets cells below the explicit trigger. ``force`` searches
        the worst declared number of positive cells, e.g. after a rejected trial.
        Positive oriented cavity chains, exact cavity face sets/orientations,
        duplicate avoidance and volume closure exclude hull/domain replacement.
        """
        policy = RemeshPolicy() if policy is None else policy
        policy.validate()
        q, cells, boundary = validate_mesh(points, tets, faces,
                                          volume_floor=policy.absolute_volume_floor)
        quality = mean_ratio(q, cells)
        order = np.argsort(quality, kind='stable')
        target = order[:policy.maximum_target_cells]
        if not force:
            target = target[quality[target] < policy.trigger_mean_ratio]
        if not len(target):
            return []
        _, _, face_owners = _face_counts(cells)
        edge_owners = defaultdict(list)
        tet_keys = {}
        for i, cell in enumerate(cells):
            tet_keys[tuple(sorted(map(int, cell)))] = i
            for local in EDGE_LOCAL:
                edge_owners[tuple(sorted((int(cell[local[0]]), int(cell[local[1]]))))].append(i)
        searched = set()
        proposals = []

        def consider(remove, new_cells, kind):
            remove = np.asarray(sorted(set(map(int, remove))), dtype=int)
            old = cells[remove]
            new = _orient_positive(q, new_cells)
            signature = (tuple(remove), tuple(sorted(tuple(sorted(map(int, c))) for c in new)))
            if signature in searched:
                return
            searched.add(signature)
            new_keys = [tuple(sorted(map(int, c))) for c in new]
            if (len(set(new_keys)) != len(new_keys) or
                    any(key in tet_keys and tet_keys[key] not in remove for key in new_keys)):
                return
            if set(np.unique(old)) != set(np.unique(new)):
                return
            old_boundary = _cavity_boundary(old)
            new_boundary = _cavity_boundary(new)
            if old_boundary is None or old_boundary != new_boundary:
                return
            old_v = signed_volumes(q, old)
            new_v = signed_volumes(q, new)
            if np.any(new_v <= policy.absolute_volume_floor):
                return
            closure = float(new_v.sum()-old_v.sum())
            relative = abs(closure)/max(float(old_v.sum()), policy.absolute_volume_floor)
            if relative > policy.cavity_volume_relative_tolerance:
                return
            before, after = quality[remove], mean_ratio(q, new)
            improvement = float(after.min()-before.min())
            if (improvement <= policy.minimum_absolute_improvement or
                    after.min() <= before.min()*(1+policy.minimum_relative_improvement)):
                return
            proposals.append(FlipProposal(remove.copy(), old.copy(), new.copy(), kind,
                before.copy(), after.copy(), dict(cavity_boundary_preserved=True,
                    cavity_oriented_boundary_preserved=True, points_unchanged=True,
                    physical_boundary_faces_unchanged=True,
                    cavity_volume_relative_defect=relative,
                    cavity_volume_absolute_defect_m3=closure,
                    old_volume_m3=float(old_v.sum()), new_volume_m3=float(new_v.sum()),
                    minimum_child_volume_m3=float(new_v.min()),
                    global_worst_cell_in_patch=bool(order[0] in remove),
                    cell_volume_targets=False, fluid_field_changed=False,
                    geometry_scope='Connectivity only; requires independently admitted state transfer.')))

        faces_to_try = set()
        edges_to_try = set()
        for i in target:
            cell = cells[i]
            faces_to_try.update(tuple(sorted(int(cell[j]) for j in f)) for f in FACE_LOCAL)
            edges_to_try.update(tuple(sorted((int(cell[a]), int(cell[b])))) for a, b in EDGE_LOCAL)
        for face in sorted(faces_to_try):
            owners = face_owners[face]
            if len(owners) != 2:
                continue
            apices = [next(int(v) for v in cells[i] if v not in face) for i in owners]
            a, b, c = face
            d, e = apices
            consider(owners, [(d, e, a, b), (d, e, b, c), (d, e, c, a)], '2_to_3')
        for edge in sorted(edges_to_try):
            owners = edge_owners[edge]
            if not 3 <= len(owners) <= policy.maximum_link_vertices:
                continue
            cycle = _link_cycle(cells[owners], edge)
            if cycle is None:
                continue  # Exterior edges have a link path, not an interior cycle.
            d, e = edge
            for triangles in _polygon_triangulations(cycle):
                new_cells = [(*tri, apex) for tri in triangles for apex in (d, e)]
                consider(owners, new_cells, f'{len(owners)}_to_{len(new_cells)}')
        proposals.sort(key=lambda p: (not p.diagnostics['global_worst_cell_in_patch'],
            -p.improvement, -float(p.quality_after.min()), len(p.new_tets), tuple(p.remove_cells)))
        return proposals[:policy.maximum_candidates]


    def propose_local_flip(points, tets, faces, policy=None, *, force=False):
        candidates = flip_candidates(points, tets, faces, policy, force=force)
        return candidates[0] if candidates else None


    def apply_flip(tets, proposal):
        """Return new connectivity + unchanged-cell old indices; no state transfer."""
        cells = np.asarray(tets, dtype=int)
        remove = np.asarray(proposal.remove_cells, dtype=int)
        if (len(remove) == 0 or np.any(remove < 0) or np.any(remove >= len(cells)) or
                not np.array_equal(cells[remove], proposal.old_tets)):
            raise ValueError('Flip proposal does not belong to this current mesh')
        keep = np.setdiff1d(np.arange(len(cells)), remove, assume_unique=True)
        return np.concatenate((cells[keep], proposal.new_tets), axis=0), keep


    def inventory(policy=None):
        policy = RemeshPolicy() if policy is None else policy
        return dict(method='quality-admitted topology-only local face/edge cavity flips',
            policy=vars(policy), trigger='minimum normalized tetrahedral mean ratio',
            quality='12*(3*V)^(2/3)/sum(six squared edge lengths); regular tetrahedron=1',
            physical_boundary_node_motion=False, physical_boundary_triangle_change=False,
            smoothing=False, vertex_insertion_or_deletion=False, fixed_cell_volume=False,
            force_or_pressure_correction=False, fluid_remap_implemented_here=False,
            positivity_guarantee='Every proposed child and oriented cavity chain checked; not a guarantee that an admissible improvement exists.',
            limitations='Local topology can become blocked. No general termination, achievable quality, state conservation, nondamping or long-time stability claim.')

    return SimpleNamespace(**locals())



_geometry = _build_geometry()




# rezoning
def _build_rezoning(geometry):
    EDGE_LOCAL = geometry.EDGE_LOCAL
    mean_ratio = geometry.mean_ratio
    signed_volumes = geometry.signed_volumes
    validate_mesh = geometry.validate_mesh
    _cavity_boundary = geometry._cavity_boundary
    """Instantaneous interior-vertex rezoning proposals with fixed cavity boundary.

    This is mesh-coordinate optimization followed by a separately admitted state
    transfer, not a physical time step or a continuous ALE velocity prescription.
    It changes no physical velocity, force, density or per-cell volume target.
    """




    @dataclass(frozen=True)
    class RezoningPolicy:
        trigger_mean_ratio: float = .35
        minimum_global_quality_improvement: float = 0.
        minimum_star_quality_improvement: float = 1e-6
        fractions: tuple = (1., .5, .25, .125, .0625, .03125, .015625, .0078125)
        maximum_candidate_vertices: int = 4
        maximum_target_cells: int = 16
        maximum_optimizer_iterations: int = 100
        optimizer_ftol: float = 1e-11
        absolute_volume_floor: float = 1e-30
        cavity_volume_relative_tolerance: float = 5e-12

        def validate(self):
            scalars = [self.trigger_mean_ratio, self.minimum_global_quality_improvement,
                       self.minimum_star_quality_improvement,
                       self.optimizer_ftol, self.absolute_volume_floor,
                       self.cavity_volume_relative_tolerance, *self.fractions]
            if (not np.isfinite(scalars).all() or not 0 < self.trigger_mean_ratio <= 1 or
                    self.minimum_global_quality_improvement < 0 or
                    self.minimum_star_quality_improvement <= 0 or not self.fractions or
                    any(not 0 < f <= 1 for f in self.fractions) or
                    self.maximum_candidate_vertices < 1 or self.maximum_target_cells < 1 or
                    self.maximum_optimizer_iterations < 1 or self.optimizer_ftol <= 0 or
                    self.absolute_volume_floor < 1e-30 or
                    self.cavity_volume_relative_tolerance <= 0):
                raise ValueError('Invalid declared interior rezoning policy')


    @dataclass(frozen=True)
    class RezoningProposal:
        q_new: np.ndarray
        affected_cells: np.ndarray
        moved_vertex: int
        quality_before: np.ndarray
        quality_after: np.ndarray
        diagnostics: dict = field(default_factory=dict)
        kind: str = 'interior_rezone'


    def _star_geometry(q, cells, vertex):
        incident = np.flatnonzero(np.any(cells == vertex, axis=1))
        star = cells[incident]
        position = np.argmax(star == vertex, axis=1)
        origin = q[vertex].copy()
        neighbors = np.setdiff1d(np.unique(star), [vertex])
        length = float(np.max(np.linalg.norm(q[neighbors]-origin, axis=1)))
        if not np.isfinite(length) or length <= 0:
            raise ValueError('Nonzero interior-star length scale required')
        local = (q[star]-origin)/length
        V = np.einsum('ei,ei->e', local[:, 1]-local[:, 0],
                       np.cross(local[:, 2]-local[:, 0], local[:, 3]-local[:, 0]))/6
        a, b, c = local[:, 1]-local[:, 0], local[:, 2]-local[:, 0], local[:, 3]-local[:, 0]
        derivatives = np.stack((-(np.cross(b,c)+np.cross(c,a)+np.cross(a,b)),
                                np.cross(b,c), np.cross(c,a), np.cross(a,b)), axis=1)/6
        dV = derivatives[np.arange(len(star)), position]
        return incident, star, position, origin, length, local, V, dV


    def _maximize_star_quality(local, position, V0, dV, policy):
        count = len(local)
        indices = np.arange(count)
        others = local.sum(axis=1) - local[indices, position]
        floor = policy.absolute_volume_floor

        def evaluate(delta):
            x = local.copy()
            x[indices, position] = delta
            volume = V0 + dV @ delta
            edge2 = sum(np.sum((x[:, i]-x[:, j])**2, axis=1) for i,j in EDGE_LOCAL)
            # This safeguard only evaluates an INADMISSIBLE optimizer trial. Final
            # proposals require every actual physical volume >1e-30 and are never
            # clipped, floored or repaired. Positive-volume constraints guide SLSQP.
            safe = np.maximum(volume, np.finfo(float).tiny**.25)
            quality = 12*(3*safe)**(2/3)/edge2
            dS = 6*delta[None, :] - 2*others
            derivative = quality[:, None]*((2/3)*dV/safe[:, None]-dS/edge2[:, None])
            return quality, derivative, volume

        q0, _, _ = evaluate(np.zeros(3))
        initial = np.r_[np.zeros(3), float(q0.min())]

        def constraints(z):
            quality, _, volume = evaluate(z[:3])
            return np.r_[quality-z[3], volume/V0-floor]

        def jacobian(z):
            _, derivative, _ = evaluate(z[:3])
            return np.vstack((np.c_[derivative, -np.ones(count)],
                              np.c_[dV/V0[:, None], np.zeros(count)]))

        answer = minimize(lambda z: -z[3], initial, jac=lambda z: np.array([0.,0.,0.,-1.]),
            method='SLSQP', bounds=[(None,None)]*3+[(0.,1.)],
            constraints=[dict(type='ineq', fun=constraints, jac=jacobian)],
            options=dict(maxiter=policy.maximum_optimizer_iterations, ftol=policy.optimizer_ftol,
                         disp=False))
        return answer


    def rezoning_candidates(points, tets, faces, policy=None, *, force=False):
        """Return genuine worst-cell quality improvements, without committing any.

        Only an interior vertex belonging to a global-worst tetrahedron is tried.
        Its ENTIRE incident star must remain positive. The old/new cavity outer
        boundary is fixed pointwise. Every fractional proposal must strictly
        improve that affected star's minimum quality by the explicit tolerance.
        The complete mesh minimum may tie when unaffected symmetric worst cells
        remain, but it must never decrease. No unrelated healthy star is tried.
        """
        policy = RezoningPolicy() if policy is None else policy
        policy.validate()
        q, cells, boundary = validate_mesh(points, tets, faces,
                                          volume_floor=policy.absolute_volume_floor)
        quality = mean_ratio(q, cells)
        old_min = float(quality.min())
        if not force and old_min >= policy.trigger_mean_ratio:
            return []
        boundary_nodes = np.unique(boundary)
        worst_cells = np.flatnonzero(quality <= old_min + max(1e-13, abs(old_min)*1e-12))
        candidates = []
        vertices = []
        for index in worst_cells[:policy.maximum_target_cells]:
            for vertex in cells[index]:
                vertex = int(vertex)
                if vertex not in boundary_nodes and vertex not in vertices:
                    vertices.append(vertex)
        vertices = vertices[:policy.maximum_candidate_vertices]
        old_total = float(signed_volumes(q, cells).sum())
        for vertex in vertices:
            incident, star, position, origin, length, local, V0, dV = _star_geometry(q, cells, vertex)
            cavity = _cavity_boundary(star)
            if cavity is None or any(vertex in face for face in cavity):
                continue
            answer = _maximize_star_quality(local, position, V0, dV, policy)
            if not np.isfinite(answer.x).all():
                continue
            full_delta = length*answer.x[:3]
            if np.linalg.norm(full_delta) == 0:
                continue
            old_star_volume = float(signed_volumes(q, star).sum())
            for fraction in policy.fractions:
                q_new = q.copy()
                q_new[vertex] = origin + fraction*full_delta
                if np.array_equal(q_new, q):
                    continue
                new_vol = signed_volumes(q_new, star)
                if np.any(new_vol <= policy.absolute_volume_floor):
                    continue
                relative_defect = abs(float(new_vol.sum())-old_star_volume)/old_star_volume
                if relative_defect > policy.cavity_volume_relative_tolerance:
                    continue
                new_quality = quality.copy()
                new_quality[incident] = mean_ratio(q_new, star)
                new_min = float(new_quality.min())
                star_before = float(quality[incident].min())
                star_after = float(new_quality[incident].min())
                roundoff = max(1e-14, abs(old_min)*32*np.finfo(float).eps)
                if (star_after <= star_before+policy.minimum_star_quality_improvement or
                        new_min+roundoff < old_min+policy.minimum_global_quality_improvement):
                    continue
                if not np.array_equal(q_new[boundary_nodes], q[boundary_nodes]):
                    raise AssertionError('Interior rezoning changed a physical boundary coordinate')
                if not np.array_equal(q_new[np.arange(len(q)) != vertex], q[np.arange(len(q)) != vertex]):
                    raise AssertionError('Interior rezoning changed more than its declared vertex')
                # A single moved vertex makes each incident determinant affine in
                # the move fraction. Positive old/new volumes imply every straight
                # intermediate mesh is positive, not merely the final endpoint.
                minimum_path = float(min(signed_volumes(q, star).min(), new_vol.min()))
                if minimum_path <= policy.absolute_volume_floor:
                    continue
                candidates.append(RezoningProposal(q_new, incident.copy(), vertex,
                    quality[incident].copy(), new_quality[incident].copy(),
                    dict(method='single-interior-vertex maximum minimum mean-ratio SLSQP',
                        fraction=float(fraction), displacement_m=float(np.linalg.norm(fraction*full_delta)),
                        full_proposed_displacement_m=float(np.linalg.norm(full_delta)),
                        global_minimum_before=old_min, global_minimum_after=new_min,
                        global_minimum_improvement=new_min-old_min,
                        incident_star_minimum_before=star_before,
                        incident_star_minimum_after=star_after,
                        repaired_global_worst_cell_ids=np.intersect1d(incident,worst_cells).tolist(),
                        tied_global_worst_cell_ids_unaffected=np.setdiff1d(worst_cells,incident).tolist(),
                        cavity_oriented_boundary_preserved=True,
                        physical_boundary_nodes_bitwise_unchanged=True,
                        physical_boundary_triangles_unchanged=True, connectivity_unchanged=True,
                        cavity_volume_relative_defect=relative_defect,
                        full_domain_volume_relative_defect=abs(old_total-old_star_volume+new_vol.sum()-old_total)/abs(old_total),
                        minimum_volume_along_straight_rezoning_path_m3=minimum_path,
                        path_positivity_reason='Only one vertex moves; each incident signed volume is affine in move fraction.',
                        optimizer_success=bool(answer.success), optimizer_message=str(answer.message),
                        optimizer_iterations=int(answer.nit), optimizer_objective=float(answer.fun),
                        optimizer_volume_normalization_only=True, fixed_cell_volume=False,
                        fluid_field_changed_here=False, continuous_harmonic_ALE_added=False,
                        scope='Instantaneous mesh proposal; requires separately admitted complete-state conservative transfer.')))
        candidates.sort(key=lambda p: (-p.diagnostics['global_minimum_improvement'],
                                       -(p.diagnostics['incident_star_minimum_after']-p.diagnostics['incident_star_minimum_before']),
                                       -p.diagnostics['fraction'], p.moved_vertex))
        return candidates


    def inventory(policy=None):
        policy = RezoningPolicy() if policy is None else policy
        return dict(method='quality-triggered instantaneous interior mesh rezoning',
            policy=vars(policy), physical_boundary_fixed=True, boundary_faces_fixed=True,
            connectivity_changed=False, fluid_or_bubble_velocity_changed_here=False,
            continuous_mesh_velocity_prescribed=False, cell_volume_target=False,
            force_pressure_or_damping_term_added=False,
            limits='Affected star must contain a global-worst cell and strictly improve; global minimum cannot decrease (unaffected ties may remain). Interior-star kernel may block a proposal. State-transfer error must be independently admitted; no lifetime guarantee.')

    return SimpleNamespace(**locals())



_rezoning = _build_rezoning(_geometry)




# reference projection
def _build_reference_projection():

    """Conservative global Galerkin remap of the complete P1/quartic-MINI field.

    The physical domain is unchanged; connectivity and optionally interior node
    coordinates may change. Unchanged-cell integrals are analytic. Cross moments are
    integrated on exact convex old/new tetrahedron overlaps using a degree-eight
    exact positive Duffy-Gauss rule. The full consistent new MINI mass is solved,
    including vertex/bubble cross blocks. No coefficient is reset, clipped,
    filtered, energy-scaled or volume-restored.

    An L2 projection onto nonnested spaces necessarily has numerical kinetic
    energy loss. It is explicitly measured here. There is no damping-free claim.
    Constants and rigid rotations are P1 tests, hence global linear/angular
    momentum conservation follows from the global Galerkin equation, not a
    post-projection correction. Global projection may change boundary velocities.
    """










    def volumes(q, tets):
        x = np.asarray(q, dtype=float)[np.asarray(tets, dtype=int)]
        return np.einsum('ei,ei->e', x[:, 1]-x[:, 0],
                         np.cross(x[:, 2]-x[:, 0], x[:, 3]-x[:, 0]))/6


    def scalar_mass(q, tets, rho):
        n = len(q)
        cells = np.asarray(tets, dtype=int)
        V = volumes(q, cells)
        if not np.isfinite(V).all() or np.any(V <= 0):
            raise TransferGeometryError('Transfer requires strictly positive tetrahedra')
        ref = np.empty((5, 5))
        ref[:4, :4] = (np.ones((4, 4))+np.eye(4))/20
        ref[:4, 4] = ref[4, :4] = P1_BUBBLE_INTEGRAL
        ref[4, 4] = BUBBLE_MASS_INTEGRAL
        dofs = np.c_[cells, n+np.arange(len(cells))]
        shape = (len(cells), 5, 5)
        rows = np.broadcast_to(dofs[:, :, None], shape).ravel()
        cols = np.broadcast_to(dofs[:, None, :], shape).ravel()
        data = (rho*V[:, None, None]*ref).ravel()
        matrix = sparse.coo_matrix((data, (rows, cols)),
                                   shape=(n+len(cells), n+len(cells))).tocsc()
        return matrix, V, ref


    @lru_cache(maxsize=8)
    def tetra_rule(order=6):
        """Positive tensor Duffy rule, exact through physical total degree8 at6."""
        if not isinstance(order, int) or order < 6:
            raise ValueError('At least6point Gauss per direction required for degree8')
        z, w = np.polynomial.legendre.leggauss(order)
        z, w = (z+1)/2, w/2
        r, s, t = np.meshgrid(z, z, z, indexing='ij')
        wr, ws, wt = np.meshgrid(w, w, w, indexing='ij')
        lam = np.stack(((1-r)*(1-s)*(1-t), r,
                        (1-r)*s, (1-r)*(1-s)*t), axis=-1).reshape(-1, 4)
        weights = (wr*ws*wt*(1-r)**2*(1-s)).ravel()
        lam.setflags(write=False)
        weights.setflags(write=False)
        return lam, weights


    def barycentric(tet, points):
        tet = np.asarray(tet, dtype=float)
        inverse = np.linalg.inv((tet[1:]-tet[0]).T)
        tail = (np.asarray(points)-tet[0])@inverse.T
        return np.c_[1-tail.sum(axis=1), tail]


    def basis(tet, points):
        lam = barycentric(tet, points)
        return np.c_[lam, 256*np.prod(lam, axis=1)]


    def _planes(tet):
        inv = np.linalg.inv((tet[1:]-tet[0]).T)
        gradients = np.vstack((-inv.sum(axis=0), inv))
        values = np.r_[1., 0., 0., 0.]
        offsets = values-gradients@tet[0]
        norm = np.linalg.norm(gradients, axis=1)
        return gradients/norm[:, None], offsets/norm


    def overlap_subtets(tet_a, tet_b, *, distance_tolerance=2e-12):
        """Disjoint-interior tet decomposition of a convex tet intersection.

        Coordinates are locally normalized before halfspace intersection. Every
        candidate vertex is an intersection of three face planes and is checked
        against all eight inequalities. No Qhull jitter or geometric repair.
        Returned coordinates are physical; zero-volume touching sets return [].
        """
        both = np.vstack((tet_a, tet_b))
        origin = both.mean(axis=0)
        scale = float(np.max(np.ptp(both, axis=0)))
        if not np.isfinite(scale) or scale <= 0:
            raise TransferGeometryError('Invalid overlap coordinate scale')
        a, b = (np.asarray(tet_a)-origin)/scale, (np.asarray(tet_b)-origin)/scale
        na, da = _planes(a)
        nb, db = _planes(b)
        normals, offsets = np.vstack((na, nb)), np.r_[da, db]
        triples = np.array(list(combinations(range(8), 3)))
        A = normals[triples]
        det = np.linalg.det(A)
        usable = abs(det) > 1e-13
        points = np.linalg.solve(A[usable], -offsets[triples[usable]][..., None])[..., 0]
        candidates = np.vstack((points, a, b))
        candidates = candidates[np.all(candidates@normals.T+offsets >= -distance_tolerance, axis=1)]
        unique = []
        for point in candidates:
            if not unique or min(np.linalg.norm(point-v) for v in unique) > 8*distance_tolerance:
                unique.append(point)
        if len(unique) < 4:
            return []
        vertices = np.array(unique)
        try:
            hull = ConvexHull(vertices)
        except QhullError:
            # Face/edge/point contacts have no integration measure. A genuine
            # missing overlap is subsequently rejected by independent coverage.
            return []
        if hull.volume < 1e-17:
            return []
        center = vertices[hull.vertices].mean(axis=0)
        result = []
        for triangle in hull.simplices:
            tet = np.vstack((center, vertices[triangle]))
            determinant = float(np.linalg.det((tet[1:]-tet[0]).T))
            if abs(determinant) <= 1e-18:
                continue
            if determinant < 0:
                tet[[2, 3]] = tet[[3, 2]]
            result.append(origin+scale*tet)
        return result


    def cross_moment(tet_new, tet_old, *, quadrature_order=6):
        """Return ∫N_new N_old^T dV and verified overlap volume."""
        L, w = tetra_rule(quadrature_order)
        cross = np.zeros((5, 5))
        volume = 0.
        pieces = overlap_subtets(tet_new, tet_old)
        for tet in pieces:
            determinant = float(np.linalg.det((tet[1:]-tet[0]).T))
            points = L@tet
            weighted = determinant*w
            cross += basis(tet_new, points).T@(weighted[:, None]*basis(tet_old, points))
            volume += determinant/6
        return cross, volume, len(pieces)


    def _inventory(q, tets, u, bubble, rho, matrix=None, V=None):
        if matrix is None:
            matrix, V, _ = scalar_mass(q, tets, rho)
        coeff = np.vstack((u, bubble))
        weighted = matrix@coeff
        return dict(mass_kg=float(rho*V.sum()), volume_m3=float(V.sum()),
                    linear_momentum_kg_m_s=weighted[:len(q)].sum(axis=0),
                    angular_momentum_kg_m2_s=np.cross(q, weighted[:len(q)]).sum(axis=0),
                    kinetic_J=.5*float(np.sum(coeff*weighted)))


    def weak_divergence(q, tets, u, bubble):
        """Actual continuous-P1 weak divergence, without pressure/field correction."""
        cells = np.asarray(tets, dtype=int)
        x = q[cells]
        inverse = np.linalg.inv(np.transpose(x[:, 1:]-x[:, :1], (0, 2, 1)))
        grad = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
        V = volumes(q, cells)
        div_affine = np.einsum('eia,eia->e', u[cells], grad)
        local = V[:, None]*(.25*div_affine[:, None] -
                             BUBBLE_INTEGRAL*np.einsum('eia,ea->ei', grad, bubble))
        out = np.zeros(len(q))
        np.add.at(out, cells.ravel(), local.ravel())
        return out


    def transfer_state(q, old_tets, new_tets, u, bubble, rho, *, q_new=None,
                       removed_indices=None, proposal=None, boundary_faces=None, quadrature_order=6,
                       overlap_relative_tolerance=2e-10):
        """Globally project full velocity/history onto a changed MINI mesh.

        All input arrays are retained unchanged. ``proposal``/``removed_indices``
        are optional cross-checks, never a mechanism to drop old cells. Callers
        decide whether measured transfer loss is acceptable before committing.
        There is no per-cell volume target or energy-normalization operation.
        """
        started = perf_counter()
        q = np.asarray(q, dtype=float)
        qn = q if q_new is None else np.asarray(q_new, dtype=float)
        old = np.asarray(old_tets, dtype=int)
        new = np.asarray(new_tets, dtype=int)
        u = np.asarray(u, dtype=float)
        bubble = np.asarray(bubble, dtype=float)
        if (q.ndim != 2 or q.shape[1] != 3 or qn.shape != q.shape or u.shape != q.shape or
                old.ndim != 2 or old.shape[1] != 4 or new.ndim != 2 or new.shape[1] != 4 or
                bubble.shape != (len(old), 3) or not np.isfinite(rho) or rho <= 0 or
                not all(np.isfinite(a).all() for a in (q, qn, u, bubble))):
            raise ValueError('Finite compatible q/u/bubble and positive rho required')
        if np.any(old < 0) or np.any(new < 0) or max(old.max(), new.max()) >= len(q):
            raise ValueError('Invalid tetrahedral vertex index')
        old_map = {tuple(sorted(cell)): i for i, cell in enumerate(old)}
        new_keys = [tuple(sorted(cell)) for cell in new]
        if len(old_map) != len(old) or len(set(new_keys)) != len(new):
            raise TransferGeometryError('Duplicate tetrahedra in transfer')
        nodes_changed = not np.array_equal(q, qn)
        if boundary_faces is not None:
            boundary = np.asarray(boundary_faces, dtype=int)
            if boundary.ndim != 2 or boundary.shape[1] != 3 or np.any(boundary < 0) or boundary.max() >= len(q):
                raise ValueError('Valid unchanged boundary triangles required')
            boundary_nodes = np.unique(boundary)
            if not np.array_equal(q[boundary_nodes], qn[boundary_nodes]):
                raise TransferGeometryError('Transfer cannot move the physical boundary')
            boundary_unchanged_verified = True
        else:
            boundary_nodes = None
            boundary_unchanged_verified = not nodes_changed
        unchanged_new = {j for j, k in enumerate(new_keys) if k in old_map and
                         np.array_equal(q[new[j]], qn[new[j]])}
        common_old = {old_map[new_keys[j]] for j in unchanged_new}
        changed_old = np.array([i for i in range(len(old)) if i not in common_old], dtype=int)
        changed_new = np.array([i for i in range(len(new)) if i not in unchanged_new], dtype=int)
        if proposal is not None:
            supplied = np.sort(np.asarray(proposal.remove_cells if hasattr(proposal, 'remove_cells')
                                          else proposal.affected_cells, dtype=int))
            if not np.array_equal(supplied, changed_old):
                raise ValueError('Proposal cavity differs from actual topology difference')
        if removed_indices is not None and not np.array_equal(np.sort(removed_indices), changed_old):
            raise ValueError('Removed indices differ from actual topology difference')
        Mold, Vold, ref = scalar_mass(q, old, rho)
        Mnew, Vnew, _ = scalar_mass(qn, new, rho)
        before = _inventory(q, old, u, bubble, rho, Mold, Vold)
        n = len(q)
        rhs = np.zeros((n+len(new), 3))
        for j, key in enumerate(new_keys):
            if j not in unchanged_new:
                continue
            i = old_map[key]
            # Test and coefficient nodal order follow the NEW cell. Bubble is
            # invariant under vertex permutation; identical cell integration is analytic.
            coefficients = np.vstack((u[new[j]], bubble[i]))
            contribution = rho*Vnew[j]*(ref@coefficients)
            np.add.at(rhs, new[j], contribution[:4])
            rhs[n+j] += contribution[4]

        coverage_old = np.zeros(len(changed_old))
        coverage_new = np.zeros(len(changed_new))
        intersections = pieces = 0
        old_patch = q[old[changed_old]] if len(changed_old) else np.empty((0, 4, 3))
        old_min = old_patch.min(axis=1) if len(changed_old) else np.empty((0, 3))
        old_max = old_patch.max(axis=1) if len(changed_old) else np.empty((0, 3))
        geometric_scale = max(float(np.ptp(np.vstack((q, qn)), axis=0).max()), np.finfo(float).tiny)
        bbox_tolerance = 4e-13*geometric_scale
        for jloc, j in enumerate(changed_new):
            xn = qn[new[j]]
            candidate = np.flatnonzero(np.all(old_max >= xn.min(axis=0)-bbox_tolerance, axis=1) &
                                       np.all(old_min <= xn.max(axis=0)+bbox_tolerance, axis=1))
            for iloc in candidate:
                i = changed_old[iloc]
                cross, overlap, count = cross_moment(xn, old_patch[iloc], quadrature_order=quadrature_order)
                if overlap == 0:
                    continue
                coefficients = np.vstack((u[old[i]], bubble[i]))
                contribution = rho*(cross@coefficients)
                np.add.at(rhs, new[j], contribution[:4])
                rhs[n+j] += contribution[4]
                coverage_old[iloc] += overlap
                coverage_new[jloc] += overlap
                intersections += 1
                pieces += count
        old_coverage = (float(np.max(abs(coverage_old-Vold[changed_old])/Vold[changed_old]))
                        if len(changed_old) else 0.)
        new_coverage = (float(np.max(abs(coverage_new-Vnew[changed_new])/Vnew[changed_new]))
                        if len(changed_new) else 0.)
        if max(old_coverage, new_coverage) > overlap_relative_tolerance:
            raise TransferGeometryError(f'Old/new cavity overlap coverage failed: {old_coverage}, {new_coverage}')

        # Exact scalar bubble condensation; solve all Cartesian RHS together.
        A = Mnew[:n, :n].tocsc()
        B = Mnew[:n, n:].tocsc()
        diagonal = Mnew.diagonal()[n:]
        inverse = sparse.diags(1/diagonal, format='csc')
        condensed = (A-B@inverse@B.T).tocsc()
        unew = splu(condensed).solve(rhs[:n]-B@(rhs[n:]/diagonal[:, None]))
        bnew = (rhs[n:]-B.T@unew)/diagonal[:, None]
        coefficients = np.vstack((unew, bnew))
        residual = Mnew@coefficients-rhs
        absolute = float(np.max(abs(residual), initial=0.))
        scale = max(float(np.max(abs(Mnew)@abs(coefficients), initial=0.)),
                    float(np.max(abs(rhs), initial=0.)), np.finfo(float).tiny)
        relative = absolute/scale
        if not np.isfinite(coefficients).all() or not np.isfinite(relative) or relative > 2e-11:
            raise FloatingPointError('Global MINI remap Galerkin equation failed')
        after = _inventory(qn, new, unew, bnew, rho, Mnew, Vnew)
        cross_energy = float(np.sum(coefficients*rhs))
        error_squared = 2*before['kinetic_J']+2*after['kinetic_J']-2*cross_energy
        loss = before['kinetic_J']-after['kinetic_J']
        kinetic_scale = max(before['kinetic_J'], after['kinetic_J'], np.finfo(float).tiny)
        orthogonality_defect = loss-.5*error_squared
        velocity_scale = np.sqrt(2*max(before['kinetic_J'], 0.)/before['mass_kg'])
        length_scale = float(np.max(np.linalg.norm(q-q.mean(axis=0), axis=1), initial=0.))
        linear_error = after['linear_momentum_kg_m_s']-before['linear_momentum_kg_m_s']
        angular_error = after['angular_momentum_kg_m2_s']-before['angular_momentum_kg_m2_s']
        mass_relative = (after['mass_kg']-before['mass_kg'])/before['mass_kg']
        momentum_scale = max(before['mass_kg']*velocity_scale, np.finfo(float).tiny)
        angular_scale = max(momentum_scale*length_scale, np.finfo(float).tiny)
        linear_relative = float(np.linalg.norm(linear_error)/momentum_scale)
        angular_relative = float(np.linalg.norm(angular_error)/angular_scale)
        old_divergence = weak_divergence(q, old, u, bubble)
        new_divergence = weak_divergence(qn, new, unew, bnew)
        if (abs(mass_relative)>overlap_relative_tolerance or linear_relative>2e-9 or
                angular_relative>2e-9 or abs(orthogonality_defect)>2e-10*kinetic_scale or
                error_squared < -2e-10*kinetic_scale or loss < -2e-10*kinetic_scale):
            raise FloatingPointError('Conservative Galerkin remap invariant/energy identity failed')
        report = dict(
            method='global full-consistent-mass P1/quartic-MINI L2 Galerkin projection',
            old_elements=len(old), new_elements=len(new), changed_old_elements=len(changed_old),
            changed_new_elements=len(changed_new), overlap_pairs=intersections,
            integration_subtets=pieces, quadrature_order=quadrature_order,
            quadrature_exact_polynomial_degree=8,
            old_overlap_coverage_relative_linf=old_coverage,
            new_overlap_coverage_relative_linf=new_coverage,
            old=before, new=after, mass_relative_change=float(mass_relative),
            linear_momentum_change_kg_m_s=linear_error,
            angular_momentum_change_kg_m2_s=angular_error,
            linear_momentum_scaled_error=linear_relative,
            angular_momentum_scaled_error=angular_relative,
            kinetic_energy_change_J=-loss, kinetic_energy_loss_J=loss,
            relative_kinetic_energy_loss=loss/kinetic_scale,
            projection_error_mass_squared_kg_m2_s2=float(error_squared),
            projection_error_rms_m_s=float(np.sqrt(max(error_squared, 0.)/before['mass_kg'])),
            energy_projection_identity_defect_J=float(orthogonality_defect),
            global_Galerkin_residual_linf_kg_m_s=absolute,
            global_Galerkin_residual_relative=relative,
            weak_divergence_before_linf_m3_s=float(np.max(abs(old_divergence), initial=0.)),
            weak_divergence_after_linf_m3_s=float(np.max(abs(new_divergence), initial=0.)),
            weak_divergence_change_linf_m3_s=float(np.max(abs(new_divergence-old_divergence), initial=0.)),
            divergence_constraint_projected=False,
            nodal_velocity_change_linf_m_s=float(np.max(np.linalg.norm(unew-u, axis=1), initial=0.)),
            nodes_changed=nodes_changed,
            maximum_node_displacement_m=float(np.max(np.linalg.norm(qn-q, axis=1), initial=0.)),
            boundary_geometry_changed=False if boundary_unchanged_verified else None,
            boundary_geometry_preservation_verified=boundary_unchanged_verified,
            boundary_geometry_check='literal boundary-node coordinates' if boundary_nodes is not None else
                ('literal all-node coordinates' if not nodes_changed else 'caller-owned; cavity overlap checked'),
            boundary_velocity_prescribed=False, boundary_velocity_may_change=True,
            full_bubble_field_transferred=True, bubble_history_reset=False,
            momentum_correction_added=False, energy_normalization=False,
            volume_constraint=False, primary_field_clipped=False,
            numerical_projection_energy_loss_disclosed=True,
            limitation='Nonnested L2 projection can damp unresolved velocity components; no energy-neutral transfer claim.',
            elapsed_wall_s=perf_counter()-started)
        return TransferResult(unew, bnew, new.copy(), report, qn.copy())


    project_velocity = transfer_state

    return SimpleNamespace(**locals())



_reference_l2 = _build_reference_projection()




# overlap
def _build_overlap(reference):
    _planes = reference._planes
    overlap_subtets_reference = reference.overlap_subtets
    tetra_rule = reference.tetra_rule
    """Batched degree-eight MINI cross moments, with unchanged overlap geometry.

    Intersection solves, tolerances, clipping, convex-hull triangulation and
    orientation follow the original implementation. Its plane triples are reused
    and duplicate-point distances are vectorized, with the original scalar test
    near the decision threshold. Integration over returned tetrahedra is batched.
    Floating-point summation associations can differ; no admission gate changes.
    """



    _PLANE_TRIPLES=np.frombuffer(
        np.array(list(combinations(range(8),3)),dtype=np.int64).tobytes(),
        dtype=np.int64).reshape(-1,3)


    def overlap_subtets(tet_a,tet_b,*,distance_tolerance=2e-12):
        """Original intersection algorithm with only duplicate-search acceleration.

        Candidate order and all plane/Hull operations match the original. Within
        64 machine eps of the normalized duplicate-distance threshold, the exact
        original per-point scalar norm comparison is used. The original function
        remains directly available as ``overlap_subtets_reference``.
        """
        if not np.isfinite(distance_tolerance) or distance_tolerance<0:
            return overlap_subtets_reference(tet_a,tet_b,distance_tolerance=distance_tolerance)
        both=np.vstack((tet_a,tet_b))
        origin=both.mean(axis=0)
        scale=float(np.max(np.ptp(both,axis=0)))
        if not np.isfinite(scale) or scale<=0:
            raise TransferGeometryError('Invalid overlap coordinate scale')
        a,b=(np.asarray(tet_a)-origin)/scale,(np.asarray(tet_b)-origin)/scale
        na,da=_planes(a)
        nb,db=_planes(b)
        normals,offsets=np.vstack((na,nb)),np.r_[da,db]
        triples=_PLANE_TRIPLES
        A=normals[triples]
        det=np.linalg.det(A)
        usable=abs(det)>1e-13
        points=np.linalg.solve(A[usable],-offsets[triples[usable]][...,None])[...,0]
        candidates=np.vstack((points,a,b))
        candidates=candidates[np.all(candidates@normals.T+offsets>=-distance_tolerance,axis=1)]
        threshold=8*distance_tolerance
        threshold_squared=threshold**2
        guard=64*np.finfo(float).eps*max(1.,abs(threshold))
        guard_low_squared=max(0.,threshold-guard)**2
        guard_high_squared=(threshold+guard)**2
        differences=candidates[:,None,:]-candidates[None,:,:]
        squared=np.einsum('ijk,ijk->ij',differences,differences)
        duplicates=squared<=threshold_squared
        ambiguous=(squared>=guard_low_squared)&(squared<=guard_high_squared)
        for i,j in np.argwhere(ambiguous):
            duplicates[i,j]=np.linalg.norm(candidates[i]-candidates[j])<=threshold
        # A bit mask is just the Boolean duplicate table compressed. Test each
        # candidate against the already selected rows in precisely original order.
        # No clustering, point averaging or transitive duplicate closure is used.
        packed=np.packbits(duplicates,axis=1,bitorder='little')
        selected=[]
        selected_mask=0
        for i,row in enumerate(packed):
            if int.from_bytes(row.tobytes(),'little')&selected_mask:
                continue
            selected.append(i)
            selected_mask|=1<<i
        if len(selected)<4:
            return []
        vertices=candidates[selected]
        try:
            hull=ConvexHull(vertices)
        except QhullError:
            return []
        if hull.volume<1e-17:
            return []
        center=vertices[hull.vertices].mean(axis=0)
        result=[]
        for triangle in hull.simplices:
            tet=np.vstack((center,vertices[triangle]))
            determinant=float(np.linalg.det((tet[1:]-tet[0]).T))
            if abs(determinant)<=1e-18:
                continue
            if determinant<0:
                tet[[2,3]]=tet[[3,2]]
            result.append(origin+scale*tet)
        return result


    def _immutable(array):
        """A bytes-backed snapshot whose write flag cannot be re-enabled."""
        value=np.asarray(array,dtype=np.float64)
        return np.frombuffer(value.tobytes(),dtype=np.float64).reshape(value.shape)


    @dataclass(frozen=True)
    class PreparedTet:
        """Caller-owned immutable coordinate/barycentric snapshot; no hidden cache."""
        coordinates: np.ndarray
        inverse: np.ndarray


    def prepare_tet(tet):
        coordinates=_immutable(tet)
        if coordinates.shape != (4,3):
            raise ValueError('A tetrahedron must contain four Cartesian vertices')
        inverse=_immutable(np.linalg.inv((coordinates[1:]-coordinates[0]).T))
        return PreparedTet(coordinates,inverse)


    def _basis(prepared,points):
        tail=(points-prepared.coordinates[0])@prepared.inverse.T
        lam=np.concatenate((1-tail.sum(axis=1,keepdims=True),tail),axis=1)
        return np.concatenate((lam,256*np.prod(lam,axis=1,keepdims=True)),axis=1)


    def _cross_from_pieces(pieces,new,old,quadrature_order):
        L,w=tetra_rule(quadrature_order)
        if not pieces:
            return np.zeros((5,5)),0.,0
        cells=np.asarray(pieces,dtype=float)
        determinants=np.linalg.det(np.transpose(cells[:,1:]-cells[:,:1],(0,2,1)))
        points=np.matmul(L[None,:,:],cells).reshape(-1,3)
        weighted=(determinants[:,None]*w[None,:]).reshape(-1)
        Nnew=_basis(new,points)
        Nold=_basis(old,points)
        cross=Nnew.T@(weighted[:,None]*Nold)
        # Preserve the original piece order and scalar addition association for
        # volume coverage; determinant vectorization is the same LAPACK operation.
        volume=sum(float(d)/6 for d in determinants)
        return cross,volume,len(pieces)


    def cross_moment_prepared(tet_new,tet_old,*,quadrature_order=6):
        """Prepared snapshots can be reused across pairs by the owning caller."""
        if not isinstance(tet_new,PreparedTet) or not isinstance(tet_old,PreparedTet):
            raise TypeError('PreparedTet snapshots required')
        tetra_rule(quadrature_order)
        pieces=overlap_subtets(tet_new.coordinates,tet_old.coordinates)
        return _cross_from_pieces(pieces,tet_new,tet_old,quadrature_order)


    def cross_moment(tet_new,tet_old,*,quadrature_order=6):
        """API-compatible replacement for the original cross_moment function."""
        tetra_rule(quadrature_order)
        pieces=overlap_subtets(tet_new,tet_old)
        if not pieces:
            return np.zeros((5,5)),0.,0
        return _cross_from_pieces(pieces,prepare_tet(tet_new),prepare_tet(tet_old),quadrature_order)


    def cross_moment_reference_geometry(tet_new,tet_old,*,quadrature_order=6):
        """Batched integration with the untouched original geometry as fallback."""
        tetra_rule(quadrature_order)
        pieces=overlap_subtets_reference(tet_new,tet_old)
        if not pieces:
            return np.zeros((5,5)),0.,0
        return _cross_from_pieces(pieces,prepare_tet(tet_new),prepare_tet(tet_old),quadrature_order)

    return SimpleNamespace(**locals())



_overlap = _build_overlap(_reference_l2)




# cached projection
def _build_cached_projection(overlap):
    batched_cross_moment = overlap.cross_moment
    prepare_tet = overlap.prepare_tet
    cross_moment_prepared = overlap.cross_moment_prepared
    """Conservative global Galerkin remap of the complete P1/quartic-MINI field.

    The physical domain is unchanged; connectivity and optionally interior node
    coordinates may change. Unchanged-cell integrals are analytic. Cross moments are
    integrated on exact convex old/new tetrahedron overlaps using a degree-eight
    exact positive Duffy-Gauss rule. The full consistent new MINI mass is solved,
    including vertex/bubble cross blocks. No coefficient is reset, clipped,
    filtered, energy-scaled or volume-restored.

    An L2 projection onto nonnested spaces necessarily has numerical kinetic
    energy loss. It is explicitly measured here. There is no damping-free claim.
    Constants and rigid rotations are P1 tests, hence global linear/angular
    momentum conservation follows from the global Galerkin equation, not a
    post-projection correction. Global projection may change boundary velocities.
    """




    def volumes(q, tets):
        x = np.asarray(q, dtype=float)[np.asarray(tets, dtype=int)]
        return np.einsum('ei,ei->e', x[:, 1]-x[:, 0],
                         np.cross(x[:, 2]-x[:, 0], x[:, 3]-x[:, 0]))/6


    def _assemble_scalar_mass(q, tets, rho):
        n = len(q)
        cells = np.asarray(tets, dtype=int)
        V = volumes(q, cells)
        if not np.isfinite(V).all() or np.any(V <= 0):
            raise TransferGeometryError('Transfer requires strictly positive tetrahedra')
        ref = np.empty((5, 5))
        ref[:4, :4] = (np.ones((4, 4))+np.eye(4))/20
        ref[:4, 4] = ref[4, :4] = P1_BUBBLE_INTEGRAL
        ref[4, 4] = BUBBLE_MASS_INTEGRAL
        dofs = np.c_[cells, n+np.arange(len(cells))]
        shape = (len(cells), 5, 5)
        rows = np.broadcast_to(dofs[:, :, None], shape).ravel()
        cols = np.broadcast_to(dofs[:, None, :], shape).ravel()
        data = (rho*V[:, None, None]*ref).ravel()
        matrix = sparse.coo_matrix((data, (rows, cols)),
                                   shape=(n+len(cells), n+len(cells))).tocsc()
        return matrix, V, ref


    # A bounded cache of owned geometry snapshots. Keys use values rather than
    # object identity; in-place coordinate/connectivity/material changes invalidate
    # it. Public results are copies, so callers cannot mutate the stored operators.
    _GEOMETRY_CACHE = OrderedDict()
    _GRADIENT_CACHE = OrderedDict()
    _CACHE_LOCK = RLock()
    _CACHE_MAX = 8
    _CACHE_STATS = dict(hits=0, misses=0, gradient_hits=0, gradient_misses=0)


    def clear_cache():
        with _CACHE_LOCK:
            _GEOMETRY_CACHE.clear()
            _GRADIENT_CACHE.clear()
            _CACHE_STATS.update(hits=0, misses=0, gradient_hits=0, gradient_misses=0)


    def cache_info():
        with _CACHE_LOCK:
            return dict(**_CACHE_STATS, entries=len(_GEOMETRY_CACHE),
                        gradient_entries=len(_GRADIENT_CACHE), maximum=_CACHE_MAX)


    def _geometry(q, tets, rho):
        q = np.asarray(q, dtype=float)
        tets = np.asarray(tets, dtype=int)
        digest = hashlib.sha256()
        digest.update(np.asarray([*q.shape, *tets.shape], dtype=np.int64).tobytes())
        digest.update(q.tobytes(order='C'))
        digest.update(tets.tobytes(order='C'))
        digest.update(np.float64(rho).tobytes())
        key = digest.digest()
        with _CACHE_LOCK:
            entry = _GEOMETRY_CACHE.get(key)
            if (entry is not None and np.array_equal(q, entry['q'])
                    and np.array_equal(tets, entry['tets'])
                    and np.float64(rho).tobytes() == entry['rho_bytes']):
                _GEOMETRY_CACHE.move_to_end(key)
                _CACHE_STATS['hits'] += 1
                return entry
        M, V, ref = _assemble_scalar_mass(q, tets, rho)
        entry = dict(q=q.copy(), tets=tets.copy(), rho_bytes=np.float64(rho).tobytes(),
                     M=M, V=V, ref=ref, gradients=None)
        for array in [entry['q'], entry['tets'], M.data, M.indices, M.indptr, V, ref]:
            array.setflags(write=False)
        with _CACHE_LOCK:
            _CACHE_STATS['misses'] += 1
            _GEOMETRY_CACHE[key] = entry
            _GEOMETRY_CACHE.move_to_end(key)
            while len(_GEOMETRY_CACHE) > _CACHE_MAX:
                _GEOMETRY_CACHE.popitem(last=False)
        return entry


    def scalar_mass(q, tets, rho):
        entry = _geometry(q, tets, rho)
        return entry['M'].copy(), entry['V'].copy(), entry['ref'].copy()


    def _gradient_geometry(q, tets):
        q = np.asarray(q,dtype=float)
        tets = np.asarray(tets,dtype=int)
        digest = hashlib.sha256()
        digest.update(np.asarray([*q.shape,*tets.shape],dtype=np.int64).tobytes())
        digest.update(q.tobytes(order='C'));digest.update(tets.tobytes(order='C'))
        key = digest.digest()
        with _CACHE_LOCK:
            entry = _GRADIENT_CACHE.get(key)
            if entry is not None and np.array_equal(q,entry['q']) and np.array_equal(tets,entry['tets']):
                _GRADIENT_CACHE.move_to_end(key);_CACHE_STATS['gradient_hits'] += 1
                return entry['grad'],entry['V']
        owned_q,owned_tets = q.copy(),tets.copy()
        x = owned_q[owned_tets]
        inverse = np.linalg.inv(np.transpose(x[:,1:]-x[:,:1],(0,2,1)))
        grad = np.concatenate((-inverse.sum(axis=1,keepdims=True),inverse),axis=1)
        V = volumes(owned_q,owned_tets)
        for array in [owned_q,owned_tets,grad,V]:array.setflags(write=False)
        with _CACHE_LOCK:
            _CACHE_STATS['gradient_misses'] += 1
            _GRADIENT_CACHE[key] = dict(q=owned_q,tets=owned_tets,grad=grad,V=V)
            _GRADIENT_CACHE.move_to_end(key)
            while len(_GRADIENT_CACHE)>_CACHE_MAX:_GRADIENT_CACHE.popitem(last=False)
        return grad,V


    @lru_cache(maxsize=8)
    def tetra_rule(order=6):
        """Positive tensor Duffy rule, exact through physical total degree8 at6."""
        if not isinstance(order, int) or order < 6:
            raise ValueError('At least6point Gauss per direction required for degree8')
        z, w = np.polynomial.legendre.leggauss(order)
        z, w = (z+1)/2, w/2
        r, s, t = np.meshgrid(z, z, z, indexing='ij')
        wr, ws, wt = np.meshgrid(w, w, w, indexing='ij')
        lam = np.stack(((1-r)*(1-s)*(1-t), r,
                        (1-r)*s, (1-r)*(1-s)*t), axis=-1).reshape(-1, 4)
        weights = (wr*ws*wt*(1-r)**2*(1-s)).ravel()
        lam.setflags(write=False)
        weights.setflags(write=False)
        return lam, weights


    def barycentric(tet, points):
        tet = np.asarray(tet, dtype=float)
        inverse = np.linalg.inv((tet[1:]-tet[0]).T)
        tail = (np.asarray(points)-tet[0])@inverse.T
        return np.c_[1-tail.sum(axis=1), tail]


    def basis(tet, points):
        lam = barycentric(tet, points)
        return np.c_[lam, 256*np.prod(lam, axis=1)]


    def _planes(tet):
        inv = np.linalg.inv((tet[1:]-tet[0]).T)
        gradients = np.vstack((-inv.sum(axis=0), inv))
        values = np.r_[1., 0., 0., 0.]
        offsets = values-gradients@tet[0]
        norm = np.linalg.norm(gradients, axis=1)
        return gradients/norm[:, None], offsets/norm


    def overlap_subtets(tet_a, tet_b, *, distance_tolerance=2e-12):
        """Disjoint-interior tet decomposition of a convex tet intersection.

        Coordinates are locally normalized before halfspace intersection. Every
        candidate vertex is an intersection of three face planes and is checked
        against all eight inequalities. No Qhull jitter or geometric repair.
        Returned coordinates are physical; zero-volume touching sets return [].
        """
        both = np.vstack((tet_a, tet_b))
        origin = both.mean(axis=0)
        scale = float(np.max(np.ptp(both, axis=0)))
        if not np.isfinite(scale) or scale <= 0:
            raise TransferGeometryError('Invalid overlap coordinate scale')
        a, b = (np.asarray(tet_a)-origin)/scale, (np.asarray(tet_b)-origin)/scale
        na, da = _planes(a)
        nb, db = _planes(b)
        normals, offsets = np.vstack((na, nb)), np.r_[da, db]
        triples = np.array(list(combinations(range(8), 3)))
        A = normals[triples]
        det = np.linalg.det(A)
        usable = abs(det) > 1e-13
        points = np.linalg.solve(A[usable], -offsets[triples[usable]][..., None])[..., 0]
        candidates = np.vstack((points, a, b))
        candidates = candidates[np.all(candidates@normals.T+offsets >= -distance_tolerance, axis=1)]
        unique = []
        for point in candidates:
            if not unique or min(np.linalg.norm(point-v) for v in unique) > 8*distance_tolerance:
                unique.append(point)
        if len(unique) < 4:
            return []
        vertices = np.array(unique)
        try:
            hull = ConvexHull(vertices)
        except QhullError:
            # Face/edge/point contacts have no integration measure. A genuine
            # missing overlap is subsequently rejected by independent coverage.
            return []
        if hull.volume < 1e-17:
            return []
        center = vertices[hull.vertices].mean(axis=0)
        result = []
        for triangle in hull.simplices:
            tet = np.vstack((center, vertices[triangle]))
            determinant = float(np.linalg.det((tet[1:]-tet[0]).T))
            if abs(determinant) <= 1e-18:
                continue
            if determinant < 0:
                tet[[2, 3]] = tet[[3, 2]]
            result.append(origin+scale*tet)
        return result


    def cross_moment(tet_new, tet_old, *, quadrature_order=6):
        """Return ∫N_new N_old^T dV and verified overlap volume."""
        return batched_cross_moment(tet_new, tet_old, quadrature_order=quadrature_order)


    def _inventory(q, tets, u, bubble, rho, matrix=None, V=None):
        if matrix is None:
            matrix, V, _ = scalar_mass(q, tets, rho)
        coeff = np.vstack((u, bubble))
        weighted = matrix@coeff
        return dict(mass_kg=float(rho*V.sum()), volume_m3=float(V.sum()),
                    linear_momentum_kg_m_s=weighted[:len(q)].sum(axis=0),
                    angular_momentum_kg_m2_s=np.cross(q, weighted[:len(q)]).sum(axis=0),
                    kinetic_J=.5*float(np.sum(coeff*weighted)))


    def weak_divergence(q, tets, u, bubble):
        """Actual continuous-P1 weak divergence, without pressure/field correction."""
        cells = np.asarray(tets, dtype=int)
        grad,V = _gradient_geometry(q,cells)
        div_affine = np.einsum('eia,eia->e', u[cells], grad)
        local = V[:, None]*(.25*div_affine[:, None] -
                             BUBBLE_INTEGRAL*np.einsum('eia,ea->ei', grad, bubble))
        out = np.zeros(len(q))
        np.add.at(out, cells.ravel(), local.ravel())
        return out


    def transfer_state(q, old_tets, new_tets, u, bubble, rho, *, q_new=None,
                       removed_indices=None, proposal=None, boundary_faces=None, quadrature_order=6,
                       overlap_relative_tolerance=2e-10):
        """Globally project full velocity/history onto a changed MINI mesh.

        All input arrays are retained unchanged. ``proposal``/``removed_indices``
        are optional cross-checks, never a mechanism to drop old cells. Callers
        decide whether measured transfer loss is acceptable before committing.
        There is no per-cell volume target or energy-normalization operation.
        """
        started = perf_counter()
        q = np.asarray(q, dtype=float)
        qn = q if q_new is None else np.asarray(q_new, dtype=float)
        old = np.asarray(old_tets, dtype=int)
        new = np.asarray(new_tets, dtype=int)
        u = np.asarray(u, dtype=float)
        bubble = np.asarray(bubble, dtype=float)
        if (q.ndim != 2 or q.shape[1] != 3 or qn.shape != q.shape or u.shape != q.shape or
                old.ndim != 2 or old.shape[1] != 4 or new.ndim != 2 or new.shape[1] != 4 or
                bubble.shape != (len(old), 3) or not np.isfinite(rho) or rho <= 0 or
                not all(np.isfinite(a).all() for a in (q, qn, u, bubble))):
            raise ValueError('Finite compatible q/u/bubble and positive rho required')
        if np.any(old < 0) or np.any(new < 0) or max(old.max(), new.max()) >= len(q):
            raise ValueError('Invalid tetrahedral vertex index')
        old_map = {tuple(sorted(cell)): i for i, cell in enumerate(old)}
        new_keys = [tuple(sorted(cell)) for cell in new]
        if len(old_map) != len(old) or len(set(new_keys)) != len(new):
            raise TransferGeometryError('Duplicate tetrahedra in transfer')
        nodes_changed = not np.array_equal(q, qn)
        if boundary_faces is not None:
            boundary = np.asarray(boundary_faces, dtype=int)
            if boundary.ndim != 2 or boundary.shape[1] != 3 or np.any(boundary < 0) or boundary.max() >= len(q):
                raise ValueError('Valid unchanged boundary triangles required')
            boundary_nodes = np.unique(boundary)
            if not np.array_equal(q[boundary_nodes], qn[boundary_nodes]):
                raise TransferGeometryError('Transfer cannot move the physical boundary')
            boundary_unchanged_verified = True
        else:
            boundary_nodes = None
            boundary_unchanged_verified = not nodes_changed
        unchanged_new = {j for j, k in enumerate(new_keys) if k in old_map and
                         np.array_equal(q[new[j]], qn[new[j]])}
        common_old = {old_map[new_keys[j]] for j in unchanged_new}
        changed_old = np.array([i for i in range(len(old)) if i not in common_old], dtype=int)
        changed_new = np.array([i for i in range(len(new)) if i not in unchanged_new], dtype=int)
        if proposal is not None:
            supplied = np.sort(np.asarray(proposal.remove_cells if hasattr(proposal, 'remove_cells')
                                          else proposal.affected_cells, dtype=int))
            if not np.array_equal(supplied, changed_old):
                raise ValueError('Proposal cavity differs from actual topology difference')
        if removed_indices is not None and not np.array_equal(np.sort(removed_indices), changed_old):
            raise ValueError('Removed indices differ from actual topology difference')
        Mold, Vold, ref = scalar_mass(q, old, rho)
        Mnew, Vnew, _ = scalar_mass(qn, new, rho)
        before = _inventory(q, old, u, bubble, rho, Mold, Vold)
        n = len(q)
        rhs = np.zeros((n+len(new), 3))
        common_new = np.array([j for j in range(len(new)) if j in unchanged_new], dtype=int)
        if len(common_new):
            common_old_indices = np.array([old_map[new_keys[j]] for j in common_new], dtype=int)
            # Preserve NEW cell and local vertex order, including the scatter order.
            coefficients = np.concatenate((u[new[common_new]],
                                           bubble[common_old_indices, None, :]), axis=1)
            contribution = (rho*Vnew[common_new, None, None])*(ref@coefficients)
            np.add.at(rhs, new[common_new].ravel(), contribution[:, :4].reshape(-1,3))
            rhs[n+common_new] += contribution[:,4]

        coverage_old = np.zeros(len(changed_old))
        coverage_new = np.zeros(len(changed_new))
        intersections = pieces = 0
        old_patch = q[old[changed_old]] if len(changed_old) else np.empty((0, 4, 3))
        prepared_old = [prepare_tet(tet) for tet in old_patch]
        old_min = old_patch.min(axis=1) if len(changed_old) else np.empty((0, 3))
        old_max = old_patch.max(axis=1) if len(changed_old) else np.empty((0, 3))
        geometric_scale = max(float(np.ptp(np.vstack((q, qn)), axis=0).max()), np.finfo(float).tiny)
        bbox_tolerance = 4e-13*geometric_scale
        for jloc, j in enumerate(changed_new):
            xn = qn[new[j]]
            prepared_new = prepare_tet(xn)
            candidate = np.flatnonzero(np.all(old_max >= xn.min(axis=0)-bbox_tolerance, axis=1) &
                                       np.all(old_min <= xn.max(axis=0)+bbox_tolerance, axis=1))
            for iloc in candidate:
                i = changed_old[iloc]
                cross, overlap, count = cross_moment_prepared(prepared_new, prepared_old[iloc], quadrature_order=quadrature_order)
                if overlap == 0:
                    continue
                coefficients = np.vstack((u[old[i]], bubble[i]))
                contribution = rho*(cross@coefficients)
                np.add.at(rhs, new[j], contribution[:4])
                rhs[n+j] += contribution[4]
                coverage_old[iloc] += overlap
                coverage_new[jloc] += overlap
                intersections += 1
                pieces += count
        old_coverage = (float(np.max(abs(coverage_old-Vold[changed_old])/Vold[changed_old]))
                        if len(changed_old) else 0.)
        new_coverage = (float(np.max(abs(coverage_new-Vnew[changed_new])/Vnew[changed_new]))
                        if len(changed_new) else 0.)
        if max(old_coverage, new_coverage) > overlap_relative_tolerance:
            raise TransferGeometryError(f'Old/new cavity overlap coverage failed: {old_coverage}, {new_coverage}')

        # Exact scalar bubble condensation; solve all Cartesian RHS together.
        A = Mnew[:n, :n].tocsc()
        B = Mnew[:n, n:].tocsc()
        diagonal = Mnew.diagonal()[n:]
        inverse = sparse.diags(1/diagonal, format='csc')
        condensed = (A-B@inverse@B.T).tocsc()
        unew = splu(condensed).solve(rhs[:n]-B@(rhs[n:]/diagonal[:, None]))
        bnew = (rhs[n:]-B.T@unew)/diagonal[:, None]
        coefficients = np.vstack((unew, bnew))
        residual = Mnew@coefficients-rhs
        absolute = float(np.max(abs(residual), initial=0.))
        scale = max(float(np.max(abs(Mnew)@abs(coefficients), initial=0.)),
                    float(np.max(abs(rhs), initial=0.)), np.finfo(float).tiny)
        relative = absolute/scale
        if not np.isfinite(coefficients).all() or not np.isfinite(relative) or relative > 2e-11:
            raise FloatingPointError('Global MINI remap Galerkin equation failed')
        after = _inventory(qn, new, unew, bnew, rho, Mnew, Vnew)
        cross_energy = float(np.sum(coefficients*rhs))
        error_squared = 2*before['kinetic_J']+2*after['kinetic_J']-2*cross_energy
        loss = before['kinetic_J']-after['kinetic_J']
        kinetic_scale = max(before['kinetic_J'], after['kinetic_J'], np.finfo(float).tiny)
        orthogonality_defect = loss-.5*error_squared
        velocity_scale = np.sqrt(2*max(before['kinetic_J'], 0.)/before['mass_kg'])
        length_scale = float(np.max(np.linalg.norm(q-q.mean(axis=0), axis=1), initial=0.))
        linear_error = after['linear_momentum_kg_m_s']-before['linear_momentum_kg_m_s']
        angular_error = after['angular_momentum_kg_m2_s']-before['angular_momentum_kg_m2_s']
        mass_relative = (after['mass_kg']-before['mass_kg'])/before['mass_kg']
        momentum_scale = max(before['mass_kg']*velocity_scale, np.finfo(float).tiny)
        angular_scale = max(momentum_scale*length_scale, np.finfo(float).tiny)
        linear_relative = float(np.linalg.norm(linear_error)/momentum_scale)
        angular_relative = float(np.linalg.norm(angular_error)/angular_scale)
        old_divergence = weak_divergence(q, old, u, bubble)
        new_divergence = weak_divergence(qn, new, unew, bnew)
        if (abs(mass_relative)>overlap_relative_tolerance or linear_relative>2e-9 or
                angular_relative>2e-9 or abs(orthogonality_defect)>2e-10*kinetic_scale or
                error_squared < -2e-10*kinetic_scale or loss < -2e-10*kinetic_scale):
            raise FloatingPointError('Conservative Galerkin remap invariant/energy identity failed')
        report = dict(
            method='global full-consistent-mass P1/quartic-MINI L2 Galerkin projection',
            old_elements=len(old), new_elements=len(new), changed_old_elements=len(changed_old),
            changed_new_elements=len(changed_new), overlap_pairs=intersections,
            integration_subtets=pieces, quadrature_order=quadrature_order,
            quadrature_exact_polynomial_degree=8,
            old_overlap_coverage_relative_linf=old_coverage,
            new_overlap_coverage_relative_linf=new_coverage,
            old=before, new=after, mass_relative_change=float(mass_relative),
            linear_momentum_change_kg_m_s=linear_error,
            angular_momentum_change_kg_m2_s=angular_error,
            linear_momentum_scaled_error=linear_relative,
            angular_momentum_scaled_error=angular_relative,
            kinetic_energy_change_J=-loss, kinetic_energy_loss_J=loss,
            relative_kinetic_energy_loss=loss/kinetic_scale,
            projection_error_mass_squared_kg_m2_s2=float(error_squared),
            projection_error_rms_m_s=float(np.sqrt(max(error_squared, 0.)/before['mass_kg'])),
            energy_projection_identity_defect_J=float(orthogonality_defect),
            global_Galerkin_residual_linf_kg_m_s=absolute,
            global_Galerkin_residual_relative=relative,
            weak_divergence_before_linf_m3_s=float(np.max(abs(old_divergence), initial=0.)),
            weak_divergence_after_linf_m3_s=float(np.max(abs(new_divergence), initial=0.)),
            weak_divergence_change_linf_m3_s=float(np.max(abs(new_divergence-old_divergence), initial=0.)),
            divergence_constraint_projected=False,
            nodal_velocity_change_linf_m_s=float(np.max(np.linalg.norm(unew-u, axis=1), initial=0.)),
            nodes_changed=nodes_changed,
            maximum_node_displacement_m=float(np.max(np.linalg.norm(qn-q, axis=1), initial=0.)),
            boundary_geometry_changed=False if boundary_unchanged_verified else None,
            boundary_geometry_preservation_verified=boundary_unchanged_verified,
            boundary_geometry_check='literal boundary-node coordinates' if boundary_nodes is not None else
                ('literal all-node coordinates' if not nodes_changed else 'caller-owned; cavity overlap checked'),
            boundary_velocity_prescribed=False, boundary_velocity_may_change=True,
            full_bubble_field_transferred=True, bubble_history_reset=False,
            momentum_correction_added=False, energy_normalization=False,
            volume_constraint=False, primary_field_clipped=False,
            numerical_projection_energy_loss_disclosed=True,
            limitation='Nonnested L2 projection can damp unresolved velocity components; no energy-neutral transfer claim.',
            elapsed_wall_s=perf_counter()-started)
        return TransferResult(unew, bnew, new.copy(), report, qn.copy())


    project_velocity = transfer_state

    return SimpleNamespace(**locals())



_cached_l2 = _build_cached_projection(_overlap)




# fast projection
def _build_fast_projection(original, overlap):
    scalar_mass = original.scalar_mass
    _inventory = original._inventory
    weak_divergence = original.weak_divergence
    prepare_tet = overlap.prepare_tet
    cross_moment_prepared = overlap.cross_moment_prepared
    """Same full MINI Galerkin remap with cheaper exact cavity classification.

    The identical-ordered-connectivity branch preserves the original cell/scatter
    order. Other topologies retain the original dictionary classification. Native
    current-matrix Cholesky solves the identical condensed scalar mass with the
    existing checked SuperLU fallback; full original Galerkin and invariants still
    reject failures. No field, overlap quadrature, physics or admission change.
    """

    _UNIQUE = OrderedDict()
    _UNIQUE_LOCK = RLock()

    def _validate_unique_cells(cells):
        # Keys own all bytes, including shape/dtype and ordered topology; there is
        # no identity-only cache, borrowed writable storage or partial checksum.
        key = (cells.dtype.str, cells.shape, cells.tobytes())
        with _UNIQUE_LOCK:
            if key in _UNIQUE:
                _UNIQUE.move_to_end(key)
                return
        canonical = np.sort(cells, axis=1)
        if len(np.unique(canonical, axis=0)) != len(cells):
            raise TransferGeometryError('Duplicate tetrahedra in transfer')
        with _UNIQUE_LOCK:
            _UNIQUE[key] = True
            _UNIQUE.move_to_end(key)
            while len(_UNIQUE) > 8:
                _UNIQUE.popitem(last=False)

    # The returned local namespace also includes the complete mass, divergence
    # and inventory helpers used by the correction below.


    def transfer_state(q, old_tets, new_tets, u, bubble, rho, *, q_new=None,
                       removed_indices=None, proposal=None, boundary_faces=None, quadrature_order=6,
                       overlap_relative_tolerance=2e-10, execution_factor_backend="superlu"):
        """Globally project full velocity/history onto a changed MINI mesh.

        All input arrays are retained unchanged. ``proposal``/``removed_indices``
        are optional cross-checks, never a mechanism to drop old cells. Callers
        decide whether measured transfer loss is acceptable before committing.
        There is no per-cell volume target or energy-normalization operation.
        """
        started = perf_counter()
        q = np.asarray(q, dtype=float)
        qn = q if q_new is None else np.asarray(q_new, dtype=float)
        old = np.asarray(old_tets, dtype=int)
        new = np.asarray(new_tets, dtype=int)
        u = np.asarray(u, dtype=float)
        bubble = np.asarray(bubble, dtype=float)
        if (q.ndim != 2 or q.shape[1] != 3 or qn.shape != q.shape or u.shape != q.shape or
                old.ndim != 2 or old.shape[1] != 4 or new.ndim != 2 or new.shape[1] != 4 or
                bubble.shape != (len(old), 3) or not np.isfinite(rho) or rho <= 0 or
                not all(np.isfinite(a).all() for a in (q, qn, u, bubble))):
            raise ValueError('Finite compatible q/u/bubble and positive rho required')
        if np.any(old < 0) or np.any(new < 0) or max(old.max(), new.max()) >= len(q):
            raise ValueError('Invalid tetrahedral vertex index')
        # Same ordered connectivity is the common interior-rezoning case.
        # Validate duplicates exactly once per owned topology, then identify the
        # unchanged cells with the same exact finite-coordinate equality test.
        same_connectivity = np.array_equal(old, new)
        if same_connectivity:
            _validate_unique_cells(old)
            old_map = new_keys = None
        else:
            old_map = {tuple(sorted(cell)): i for i, cell in enumerate(old)}
            new_keys = [tuple(sorted(cell)) for cell in new]
            if len(old_map) != len(old) or len(set(new_keys)) != len(new):
                raise TransferGeometryError('Duplicate tetrahedra in transfer')
        nodes_changed = not np.array_equal(q, qn)
        if boundary_faces is not None:
            boundary = np.asarray(boundary_faces, dtype=int)
            if boundary.ndim != 2 or boundary.shape[1] != 3 or np.any(boundary < 0) or boundary.max() >= len(q):
                raise ValueError('Valid unchanged boundary triangles required')
            boundary_nodes = np.unique(boundary)
            if not np.array_equal(q[boundary_nodes], qn[boundary_nodes]):
                raise TransferGeometryError('Transfer cannot move the physical boundary')
            boundary_unchanged_verified = True
        else:
            boundary_nodes = None
            boundary_unchanged_verified = not nodes_changed
        if same_connectivity:
            unchanged_mask = np.all(q[new] == qn[new], axis=(1, 2))
            common_new = np.flatnonzero(unchanged_mask)
            changed_old = np.flatnonzero(~unchanged_mask)
            changed_new = changed_old.copy()
        else:
            unchanged_new = {j for j, k in enumerate(new_keys) if k in old_map and
                             np.array_equal(q[new[j]], qn[new[j]])}
            common_old = {old_map[new_keys[j]] for j in unchanged_new}
            changed_old = np.array([i for i in range(len(old)) if i not in common_old], dtype=int)
            changed_new = np.array([i for i in range(len(new)) if i not in unchanged_new], dtype=int)
            common_new = np.array([j for j in range(len(new)) if j in unchanged_new], dtype=int)
        if proposal is not None:
            supplied = np.sort(np.asarray(proposal.remove_cells if hasattr(proposal, 'remove_cells')
                                          else proposal.affected_cells, dtype=int))
            if not np.array_equal(supplied, changed_old):
                raise ValueError('Proposal cavity differs from actual topology difference')
        if removed_indices is not None and not np.array_equal(np.sort(removed_indices), changed_old):
            raise ValueError('Removed indices differ from actual topology difference')
        Mold, Vold, ref = scalar_mass(q, old, rho)
        Mnew, Vnew, _ = scalar_mass(qn, new, rho)
        before = _inventory(q, old, u, bubble, rho, Mold, Vold)
        n = len(q)
        rhs = np.zeros((n+len(new), 3))
        if len(common_new):
            common_old_indices = (common_new if same_connectivity else
                np.array([old_map[new_keys[j]] for j in common_new], dtype=int))
            # Preserve NEW cell and local vertex order, including the scatter order.
            coefficients = np.concatenate((u[new[common_new]],
                                           bubble[common_old_indices, None, :]), axis=1)
            contribution = (rho*Vnew[common_new, None, None])*(ref@coefficients)
            np.add.at(rhs, new[common_new].ravel(), contribution[:, :4].reshape(-1,3))
            rhs[n+common_new] += contribution[:,4]

        coverage_old = np.zeros(len(changed_old))
        coverage_new = np.zeros(len(changed_new))
        intersections = pieces = 0
        old_patch = q[old[changed_old]] if len(changed_old) else np.empty((0, 4, 3))
        prepared_old = [prepare_tet(tet) for tet in old_patch]
        old_min = old_patch.min(axis=1) if len(changed_old) else np.empty((0, 3))
        old_max = old_patch.max(axis=1) if len(changed_old) else np.empty((0, 3))
        geometric_scale = max(float(np.ptp(np.vstack((q, qn)), axis=0).max()), np.finfo(float).tiny)
        bbox_tolerance = 4e-13*geometric_scale
        for jloc, j in enumerate(changed_new):
            xn = qn[new[j]]
            prepared_new = prepare_tet(xn)
            candidate = np.flatnonzero(np.all(old_max >= xn.min(axis=0)-bbox_tolerance, axis=1) &
                                       np.all(old_min <= xn.max(axis=0)+bbox_tolerance, axis=1))
            for iloc in candidate:
                i = changed_old[iloc]
                cross, overlap, count = cross_moment_prepared(prepared_new, prepared_old[iloc], quadrature_order=quadrature_order)
                if overlap == 0:
                    continue
                coefficients = np.vstack((u[old[i]], bubble[i]))
                contribution = rho*(cross@coefficients)
                np.add.at(rhs, new[j], contribution[:4])
                rhs[n+j] += contribution[4]
                coverage_old[iloc] += overlap
                coverage_new[jloc] += overlap
                intersections += 1
                pieces += count
        old_coverage = (float(np.max(abs(coverage_old-Vold[changed_old])/Vold[changed_old]))
                        if len(changed_old) else 0.)
        new_coverage = (float(np.max(abs(coverage_new-Vnew[changed_new])/Vnew[changed_new]))
                        if len(changed_new) else 0.)
        if max(old_coverage, new_coverage) > overlap_relative_tolerance:
            raise TransferGeometryError(f'Old/new cavity overlap coverage failed: {old_coverage}, {new_coverage}')

        # Exact scalar bubble condensation; solve all Cartesian RHS together.
        A = Mnew[:n, :n].tocsc()
        B = Mnew[:n, n:].tocsc()
        diagonal = Mnew.diagonal()[n:]
        inverse = sparse.diags(1/diagonal, format='csc')
        condensed = (A-B@inverse@B.T).tocsc()
        condensed_rhs = rhs[:n]-B@(rhs[n:]/diagonal[:, None])
        if execution_factor_backend != 'superlu':
            raise ValueError('The portable remapper uses the SciPy SuperLU backend')
        unew = splu(condensed).solve(condensed_rhs)
        factor_backend = 'original_SciPy_SuperLU'
        bnew = (rhs[n:]-B.T@unew)/diagonal[:, None]
        coefficients = np.vstack((unew, bnew))
        residual = Mnew@coefficients-rhs
        absolute = float(np.max(abs(residual), initial=0.))
        scale = max(float(np.max(abs(Mnew)@abs(coefficients), initial=0.)),
                    float(np.max(abs(rhs), initial=0.)), np.finfo(float).tiny)
        relative = absolute/scale
        if not np.isfinite(coefficients).all() or not np.isfinite(relative) or relative > 2e-11:
            raise FloatingPointError('Global MINI remap Galerkin equation failed')
        after = _inventory(qn, new, unew, bnew, rho, Mnew, Vnew)
        cross_energy = float(np.sum(coefficients*rhs))
        error_squared = 2*before['kinetic_J']+2*after['kinetic_J']-2*cross_energy
        loss = before['kinetic_J']-after['kinetic_J']
        kinetic_scale = max(before['kinetic_J'], after['kinetic_J'], np.finfo(float).tiny)
        orthogonality_defect = loss-.5*error_squared
        velocity_scale = np.sqrt(2*max(before['kinetic_J'], 0.)/before['mass_kg'])
        length_scale = float(np.max(np.linalg.norm(q-q.mean(axis=0), axis=1), initial=0.))
        linear_error = after['linear_momentum_kg_m_s']-before['linear_momentum_kg_m_s']
        angular_error = after['angular_momentum_kg_m2_s']-before['angular_momentum_kg_m2_s']
        mass_relative = (after['mass_kg']-before['mass_kg'])/before['mass_kg']
        momentum_scale = max(before['mass_kg']*velocity_scale, np.finfo(float).tiny)
        angular_scale = max(momentum_scale*length_scale, np.finfo(float).tiny)
        linear_relative = float(np.linalg.norm(linear_error)/momentum_scale)
        angular_relative = float(np.linalg.norm(angular_error)/angular_scale)
        old_divergence = weak_divergence(q, old, u, bubble)
        new_divergence = weak_divergence(qn, new, unew, bnew)
        if (abs(mass_relative)>overlap_relative_tolerance or linear_relative>2e-9 or
                angular_relative>2e-9 or abs(orthogonality_defect)>2e-10*kinetic_scale or
                error_squared < -2e-10*kinetic_scale or loss < -2e-10*kinetic_scale):
            raise FloatingPointError('Conservative Galerkin remap invariant/energy identity failed')
        report = dict(
            method='global full-consistent-mass P1/quartic-MINI L2 Galerkin projection',
            execution_only_same_connectivity_classifier=same_connectivity,
            execution_only_condensed_factor_backend=factor_backend,
            old_elements=len(old), new_elements=len(new), changed_old_elements=len(changed_old),
            changed_new_elements=len(changed_new), overlap_pairs=intersections,
            integration_subtets=pieces, quadrature_order=quadrature_order,
            quadrature_exact_polynomial_degree=8,
            old_overlap_coverage_relative_linf=old_coverage,
            new_overlap_coverage_relative_linf=new_coverage,
            old=before, new=after, mass_relative_change=float(mass_relative),
            linear_momentum_change_kg_m_s=linear_error,
            angular_momentum_change_kg_m2_s=angular_error,
            linear_momentum_scaled_error=linear_relative,
            angular_momentum_scaled_error=angular_relative,
            kinetic_energy_change_J=-loss, kinetic_energy_loss_J=loss,
            relative_kinetic_energy_loss=loss/kinetic_scale,
            projection_error_mass_squared_kg_m2_s2=float(error_squared),
            projection_error_rms_m_s=float(np.sqrt(max(error_squared, 0.)/before['mass_kg'])),
            energy_projection_identity_defect_J=float(orthogonality_defect),
            global_Galerkin_residual_linf_kg_m_s=absolute,
            global_Galerkin_residual_relative=relative,
            weak_divergence_before_linf_m3_s=float(np.max(abs(old_divergence), initial=0.)),
            weak_divergence_after_linf_m3_s=float(np.max(abs(new_divergence), initial=0.)),
            weak_divergence_change_linf_m3_s=float(np.max(abs(new_divergence-old_divergence), initial=0.)),
            divergence_constraint_projected=False,
            nodal_velocity_change_linf_m_s=float(np.max(np.linalg.norm(unew-u, axis=1), initial=0.)),
            nodes_changed=nodes_changed,
            maximum_node_displacement_m=float(np.max(np.linalg.norm(qn-q, axis=1), initial=0.)),
            boundary_geometry_changed=False if boundary_unchanged_verified else None,
            boundary_geometry_preservation_verified=boundary_unchanged_verified,
            boundary_geometry_check='literal boundary-node coordinates' if boundary_nodes is not None else
                ('literal all-node coordinates' if not nodes_changed else 'caller-owned; cavity overlap checked'),
            boundary_velocity_prescribed=False, boundary_velocity_may_change=True,
            full_bubble_field_transferred=True, bubble_history_reset=False,
            momentum_correction_added=False, energy_normalization=False,
            volume_constraint=False, primary_field_clipped=False,
            numerical_projection_energy_loss_disclosed=True,
            limitation='Nonnested L2 projection can damp unresolved velocity components; no energy-neutral transfer claim.',
            elapsed_wall_s=perf_counter()-started)
        return TransferResult(unew, bnew, new.copy(), report, qn.copy())


    project_velocity = transfer_state

    return SimpleNamespace(**{**original.__dict__, **locals()})



_l2 = _build_fast_projection(_cached_l2, _overlap)


def _energy_transfer(q, old_tets, new_tets, u, bubble, rho, *,
                   raw_kernel, restoration_kernel, additional_constraints=None, **kwargs):
    """Original full L2 transfer plus separately logged energy restoration."""
    started = perf_counter()
    raw = raw_kernel.transfer_state(q, old_tets, new_tets, u, bubble, rho, **kwargs)
    qnew = np.asarray(raw.q_new)
    try:
        unew, bnew, correction, after = restoration_kernel(
            qnew, raw.tets_new, raw.u_new, raw.bubble_new, rho, raw.report['old'],
            additional_constraints=additional_constraints)
        raw_error_squared = float(raw.report['projection_error_mass_squared_kg_m2_s2'])
        correction_squared = correction['correction_mass_squared_kg_m2_s2']
        central = max(0., raw_error_squared)+correction_squared
        # r=M*Uprojected-rhs; exact corrected error includes 2*delta.r.
        uncertainty = (2*correction['correction_coefficient_l1_sum']*
                       raw.report['global_Galerkin_residual_linf_kg_m_s'])
        old = raw.report['old']
        # The raw norm is obtained by subtracting kinetic-energy integrals.
        # Reuse the original transfer's 2e-10 kinetic-scale identity tolerance
        # as an explicit numerical admission allowance for that cancellation.
        # This is not a certified bound on all overlap/quadrature roundoff.
        raw_subtraction_allowance = 2e-10*max(old['kinetic_J'],
            raw.report['new']['kinetic_J'], np.finfo(float).tiny)
        admission_squared = central+uncertainty+raw_subtraction_allowance
        before_div = raw_kernel.weak_divergence(q, old_tets, u, bubble)
        after_div = raw_kernel.weak_divergence(qnew, raw.tets_new, unew, bnew)
        delta_p = np.asarray(after['linear_momentum_kg_m_s'])-old['linear_momentum_kg_m_s']
        delta_l = np.asarray(after['angular_momentum_kg_m2_s'])-old['angular_momentum_kg_m2_s']
        net = after['kinetic_J']-old['kinetic_J']
        report = dict(method='full-consistent-MINI L2 projection plus fixed-momentum kinetic-energy restoration',
            l2_projection=raw.report, energy_restoration=correction, old=old, new=after,
            mass_relative_change=(after['mass_kg']-old['mass_kg'])/old['mass_kg'],
            linear_momentum_change_kg_m_s=delta_p, angular_momentum_change_kg_m2_s=delta_l,
            linear_momentum_scaled_error=correction['linear_momentum_scaled_error'],
            angular_momentum_scaled_error=correction['angular_momentum_scaled_error'],
            kinetic_energy_change_J=net, kinetic_energy_loss_J=-net,
            relative_kinetic_energy_loss=-net/max(old['kinetic_J'], after['kinetic_J'], np.finfo(float).tiny),
            raw_L2_kinetic_energy_loss_J=raw.report['kinetic_energy_loss_J'],
            energy_restored_J=correction['energy_added_J'],
            projection_error_mass_squared_kg_m2_s2=central,
            corrected_error_mass_squared_algebraic_cross_bound=uncertainty,
            raw_L2_error_energy_subtraction_allowance=raw_subtraction_allowance,
            corrected_error_mass_squared_numerical_allowance=uncertainty+raw_subtraction_allowance,
            corrected_error_mass_squared_admission_estimate=admission_squared,
            projection_error_rms_m_s=float(np.sqrt(admission_squared/old['mass_kg'])),
            corrected_error_rms_central_m_s=float(np.sqrt(central/old['mass_kg'])),
            corrected_error_rms_with_numerical_allowance_m_s=float(np.sqrt(admission_squared/old['mass_kg'])),
            projection_RMS_admission_uses='Full old-to-corrected error estimate plus algebraic cross-term bound and original kinetic-identity-scale numerical cancellation allowance; not a certified quadrature bound.',
            numerical_cancellation_allowance_source='Original raw L2 transfer energy-identity tolerance 2e-10 times its kinetic scale; no new tunable parameter.',
            old_field_error_identity='e_corrected^2=e_L2^2+delta^T*Mnew*delta+2*delta^T*r_L2',
            corrected_state_is_pure_Galerkin_projection=False,
            original_Galerkin_residual_scope='Only nested l2_projection report and returned u_projected/bubble_projected.',
            weak_divergence_before_linf_m3_s=float(np.max(abs(before_div), initial=0.)),
            weak_divergence_after_linf_m3_s=float(np.max(abs(after_div), initial=0.)),
            weak_divergence_change_linf_m3_s=float(np.max(abs(after_div-before_div), initial=0.)),
            boundary_geometry_changed=raw.report['boundary_geometry_changed'],
            boundary_geometry_preservation_verified=raw.report['boundary_geometry_preservation_verified'],
            boundary_velocity_prescribed=additional_constraints is not None,
            boundary_velocity_may_change=additional_constraints is None,
            full_bubble_field_transferred=True, bubble_history_reset=False,
            momentum_correction_added=True, energy_normalization=True,
            volume_constraint=False, primary_field_clipped=False,
            divergence_constraint_projected=False,
            numerical_projection_energy_loss_disclosed=True,
            elapsed_wall_s=perf_counter()-started,
            limitation='Restoring remap K/P/L does not imply accurate velocity, phase or pressure, nor zero physical-step numerical energy error.')
    except Exception as exc:
        if isinstance(exc, EnergyRestorationError):
            exc.raw_result = raw
            raise
        raise EnergyRestorationError('Energy-restoration computation failed: '+str(exc), raw_result=raw) from exc
    return EnergyRestoredTransferResult(unew, bnew, raw.tets_new.copy(), report,
        qnew.copy(), raw.u_new.copy(), raw.bubble_new.copy())




_energy_helpers = SimpleNamespace(
    EnergyRestorationError=EnergyRestorationError,
    EnergyRestoredTransferResult=EnergyRestoredTransferResult,
    _rigid_basis=_rigid_basis,
)




# trace projection
def _build_trace_projection(l2, reference_l2, prior):

    """General unchanged-boundary remap: full L2 then trace/K/P/L correction.

    The original unconstrained full-MINI Galerkin projection, overlap quadrature
    and error-admission identity are retained. The final correction is closest in
    the full mass norm subject to the OLD boundary trace, global momenta and this
    remap's old kinetic energy. Its variable part has zero boundary trace and zero
    momenta. No oscillation mode, volume target or physical-step force is used.
    """

    EnergyRestorationError = prior.EnergyRestorationError
    EnergyRestoredTransferResult = prior.EnergyRestoredTransferResult


    @lru_cache(maxsize=8)
    def _boundary(raw, count):
        t = np.frombuffer(raw, dtype=np.int64).reshape(count, 4)
        faces = np.concatenate([t[:, [1, 2, 3]], t[:, [0, 2, 3]],
            t[:, [0, 1, 3]], t[:, [0, 1, 2]]])
        faces, multiplicity = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
        if np.any(multiplicity > 2):
            raise EnergyRestorationError('Nonmanifold tetrahedral boundary')
        return faces[multiplicity == 1]


    def protected_vertices(old_tets, new_tets, trace_nodes=None):
        old = np.asarray(old_tets, dtype=np.int64)
        new = np.asarray(new_tets, dtype=np.int64)
        a, b = _boundary(old.tobytes(), len(old)), _boundary(new.tobytes(), len(new))
        if not np.array_equal(a, b):
            raise EnergyRestorationError('Boundary topology changed; an explicit trace-transfer hook is required')
        ids = np.unique(a)
        if trace_nodes is not None:
            extra = np.asarray(trace_nodes)
            if extra.ndim != 1 or not np.issubdtype(extra.dtype, np.integer) or np.any(extra < 0):
                raise ValueError('Nonnegative integer protected vertex indices required')
            ids = np.union1d(ids, extra)
        return ids


    @dataclass(frozen=True)
    class _Trace:
        ids: np.ndarray
        values: np.ndarray
        factor_backend: str


    class _FreeMass:
        """Exact scalar free mass inverse; eliminate all quartic bubble DOFs."""
        def __init__(self, M, nodes, fixed, backend):
            if backend != 'superlu':
                raise ValueError('Unknown execution-only factor backend')
            self.interior = np.setdiff1d(np.arange(nodes), fixed)
            self.free = np.r_[self.interior, np.arange(nodes, M.shape[0])]
            self.M = M[self.free][:, self.free].tocsc()
            ni = len(self.interior)
            self.ni = ni
            self.B = self.M[:ni, ni:].tocsc()
            self.d = self.M.diagonal()[ni:]
            if np.any(self.d <= 0):
                raise EnergyRestorationError('Nonpositive bubble mass')
            self.factor = None
            self.backend = 'diagonal_bubbles_only'
            if ni:
                S = (self.M[:ni, :ni]-self.B@sparse.diags(1/self.d)@self.B.T).tocsc()
                self.factor = splu(S)
                self.backend = 'original_SciPy_SuperLU'

        def solve(self, rhs):
            shape = rhs.shape
            b = np.asarray(rhs).reshape(len(self.free), -1)
            out = np.empty_like(b)
            ni = self.ni
            if ni:
                out[:ni] = self.factor.solve(b[:ni]-self.B@(b[ni:]/self.d[:, None]))
            out[ni:] = (b[ni:]-self.B.T@out[:ni])/self.d[:, None]
            residual = self.M@out-b
            scale = max(float(np.max(abs(self.M)@abs(out), initial=0)),
                        float(np.max(abs(b), initial=0)), np.finfo(float).tiny)
            if not np.isfinite(out).all() or np.max(abs(residual), initial=0)/scale > 2e-11:
                raise EnergyRestorationError('Free full-MINI mass solve failed')
            return out.reshape(shape)


    def restore_projected_field(q, tets, u_projected, bubble_projected, rho,
                                old_inventory, *, additional_constraints=None):
        trace = additional_constraints
        if not isinstance(trace, _Trace):
            raise ValueError('An explicit unchanged-boundary trace is required')
        q = np.asarray(q, dtype=float)
        tets = np.asarray(tets, dtype=int)
        uv = np.asarray(u_projected, dtype=float)
        bv = np.asarray(bubble_projected, dtype=float)
        if (q.ndim != 2 or q.shape[1] != 3 or uv.shape != q.shape
                or tets.ndim != 2 or tets.shape[1] != 4 or bv.shape != (len(tets), 3)
                or not np.isfinite(rho) or rho <= 0
                or not all(np.isfinite(x).all() for x in (q, uv, bv))):
            raise ValueError('Finite compatible q/nodal/bubble fields and positive density required')
        U = np.vstack((uv, bv))
        ids, values = trace.ids, trace.values
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0) or np.any(ids >= len(q)) or len(np.unique(ids)) != len(ids)
                or values.shape != (len(ids), 3) or not np.isfinite(values).all()):
            raise ValueError('Finite compatible unique vertex trace required')
        target_K = float(old_inventory['kinetic_J'])
        old_mass = float(old_inventory['mass_kg'])
        if (not np.isfinite(target_K) or target_K < 0 or not np.isfinite(old_mass) or old_mass <= 0
                or any(np.asarray(old_inventory[k]).shape != (3,) or not np.isfinite(old_inventory[k]).all()
                       for k in ('linear_momentum_kg_m_s', 'angular_momentum_kg_m2_s'))):
            raise EnergyRestorationError('Finite nonnegative kinetic target, positive mass and finite momenta required')
        M, V, _ = l2.scalar_mass(q, tets, rho)
        before = l2._inventory(q, tets, U[:len(q)], U[len(q):], rho, M, V)
        inverse = _FreeMass(M, len(q), ids, trace.factor_backend)
        free = inverse.free
        rigid, center, length = prior._rigid_basis(q, len(U))
        C = np.asarray(M@rigid.reshape(len(U), 18)).reshape(len(U), 3, 6)
        Cf = C[free]
        Z = inverse.solve(Cf)
        S = np.einsum('nci,ncj->ij', Cf, Z)
        diagonal = np.sqrt(np.diag(S))
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            raise EnergyRestorationError('Degenerate free momentum constraints')
        Sn = S/diagonal[:, None]/diagonal[None, :]
        condition = float(np.linalg.cond(Sn))
        if not np.isfinite(condition) or condition > 1e12:
            raise EnergyRestorationError('Dependent or ill-conditioned free momentum constraints')
        def solve6(b):
            return np.linalg.solve(Sn, b/diagonal)/diagonal
        target = np.r_[old_inventory['linear_momentum_kg_m_s'],
            (np.asarray(old_inventory['angular_momentum_kg_m2_s'])-
             np.cross(center, old_inventory['linear_momentum_kg_m_s']))/length]
        minimum = np.zeros_like(U); minimum[ids] = values
        minimum[free] = inverse.solve(-(M@minimum)[free])
        minimum[free] += np.einsum('nci,i->nc', Z,
            solve6(target-np.einsum('nci,nc->i', C, minimum)))
        # M-orthogonal projection of U onto ker(trace, P, L). Zeroing only its
        # boundary coefficients would omit the vertex/bubble cross-mass terms.
        null = np.zeros_like(U)
        null[free] = inverse.solve((M@U)[free])
        null[free] -= np.einsum('nci,i->nc', Z,
            solve6(np.einsum('nci,nc->i', Cf, null[free])))
        Kmin = .5*float(np.sum(minimum*(M@minimum)))
        Kres = .5*float(np.sum(null*(M@null)))
        scale = max(target_K, before['kinetic_J'], Kmin, np.finfo(float).tiny)
        tolerance = 128*np.finfo(float).eps*scale
        target_residual = target_K-Kmin
        if target_residual < -tolerance or Kres < -tolerance:
            raise EnergyRestorationError('Old kinetic energy incompatible with unchanged trace and momenta')
        if Kres <= tolerance:
            if abs(target_residual) > tolerance:
                raise EnergyRestorationError('No resolved free nullspace direction for kinetic restoration')
            alpha = 1.
        else:
            alpha = float(np.sqrt(max(0., target_residual)/Kres))
        corrected = minimum+alpha*null
        corrected[ids] = values  # literal trace, followed by all full-M checks
        after = l2._inventory(q, tets, corrected[:len(q)], corrected[len(q):], rho, M, V)
        delta = corrected-U
        correction_squared = float(np.sum(delta*(M@delta)))
        momentum_scale = max(old_inventory['mass_kg']*np.sqrt(2*target_K/old_inventory['mass_kg']), np.finfo(float).tiny)
        p_error = np.asarray(after['linear_momentum_kg_m_s'])-old_inventory['linear_momentum_kg_m_s']
        l_error = np.asarray(after['angular_momentum_kg_m2_s'])-old_inventory['angular_momentum_kg_m2_s']
        p_relative = float(np.linalg.norm(p_error)/momentum_scale)
        l_relative = float(np.linalg.norm(l_error)/(momentum_scale*length))
        kinetic_relative = abs(after['kinetic_J']-target_K)/scale
        if (not np.isfinite(corrected).all() or not np.isfinite(alpha)
                or max(kinetic_relative, p_relative, l_relative) > 2e-11
                or correction_squared < -tolerance or not np.array_equal(corrected[ids], values)):
            raise EnergyRestorationError('Trace-constrained restored energy/momentum check failed')
        d0 = l2.weak_divergence(q, tets, U[:len(q)], U[len(q):])
        d1 = l2.weak_divergence(q, tets, corrected[:len(q)], corrected[len(q):])
        report = dict(method='minimum-full-mass-distance trace/P/L constrained kinetic-energy restoration',
            target_kinetic_J=target_K, projected_kinetic_J=before['kinetic_J'], corrected_kinetic_J=after['kinetic_J'],
            energy_added_J=after['kinetic_J']-before['kinetic_J'], kinetic_target_defect_J=after['kinetic_J']-target_K,
            kinetic_target_relative_error=kinetic_relative, alpha=alpha, minimum_constraint_kinetic_J=Kmin,
            projected_residual_kinetic_J=Kres, target_residual_kinetic_J=target_residual,
            normalization_center_m=center, normalization_length_m=length,
            linear_momentum_change_kg_m_s=p_error, angular_momentum_change_kg_m2_s=l_error,
            linear_momentum_scaled_error=p_relative, angular_momentum_scaled_error=l_relative,
            correction_mass_squared_kg_m2_s2=max(0., correction_squared),
            correction_coefficient_l1_sum=float(np.sum(abs(delta))),
            correction_rms_m_s=float(np.sqrt(max(0., correction_squared)/after['mass_kg'])),
            weak_divergence_projected_linf_m3_s=float(np.max(abs(d0), initial=0)),
            weak_divergence_corrected_linf_m3_s=float(np.max(abs(d1), initial=0)),
            weak_divergence_correction_linf_m3_s=float(np.max(abs(d1-d0), initial=0)),
            trace_vertex_ids=ids, trace_preserved_bitwise=True, boundary_velocity_linf_m_s=0.,
            boundary_velocity_may_change=False, free_scalar_coefficients=len(free),
            constraint_count=3*len(ids)+6, additional_linear_constraints=3*len(ids),
            constraint_solver='exact boundary elimination, bubble condensation and six-row free-momentum Gram',
            constraint_gram_condition_number=condition, free_mass_factor_backend=inverse.backend,
            minimum_null_mass_inner_product_J=float(np.sum(minimum*(M@null))),
            null_momentum_linf=float(np.max(abs(np.einsum('nci,nc->i', C, null)), initial=0)),
            applies_at_same_physical_time=True, complete_vertex_bubble_mass=True,
            pressure_solved_here=False, divergence_constraint_projected=False, cell_volume_target=False,
            amplitude_or_phase_target=False, initial_total_energy_target=False, physical_step_energy_reset=False,
            limitation='Same-time full boundary trace/K/P/L preservation; interior flow and weak continuity can change. No late-time amplitude or native-workflow validation follows from these constraints alone.')
        return corrected[:len(q)].copy(), corrected[len(q):].copy(), report, after


    def _outer(raw_kernel):
        def apply(*args, **kwargs):
            return _energy_transfer(*args, raw_kernel=raw_kernel,
                restoration_kernel=restore_projected_field, **kwargs)
        return apply


    def transfer_state(q, old_tets, new_tets, u, bubble, rho, *, trace_nodes=None,
                       execution_factor_backend='superlu', _reference=False, **kwargs):
        if 'additional_constraints' in kwargs:
            raise ValueError('Additional coupled BC rows need an explicit general trace adapter')
        ids = protected_vertices(old_tets, new_tets, trace_nodes)
        requested_q = kwargs.get('q_new')
        qnew = np.asarray(q if requested_q is None else requested_q)
        if qnew.shape != np.asarray(q).shape:
            raise ValueError('Compatible remapped node coordinates required')
        if np.any(ids >= len(q)) or not np.array_equal(np.asarray(q)[ids], qnew[ids]):
            raise EnergyRestorationError('Protected physical boundary coordinates changed')
        trace = _Trace(ids.copy(), np.asarray(u)[ids].copy(), 'superlu' if _reference else execution_factor_backend)
        if not _reference:
            kwargs['execution_factor_backend'] = execution_factor_backend
        result = _outer(reference_l2 if _reference else l2)(q, old_tets, new_tets, u, bubble, rho,
            additional_constraints=trace, **kwargs)
        report = dict(result.report,
            method='original full-consistent-MINI L2 plus general unchanged-boundary trace/K/P/L correction',
            raw_boundary_velocity_may_change=True, corrected_trace_preserved=True,
            boundary_velocity_may_change=False, boundary_velocity_prescribed=True,
            boundary_geometry_changed=False, boundary_geometry_preservation_verified=True,
            all_tetrahedral_boundary_vertices_protected=True,
            energy_correction='minimum-full-mass-distance correction on trace/momentum-nullspace kinetic sphere',
            boundary_geometry_scope='unchanged full tetrahedral boundary; supplied free-surface faces may be only a patch',
            limitation='No instantaneous boundary-observer kick. Interior/weak-continuity changes and later coupled physical-step errors remain possible.')
        return replace(result, report=report)


    def transfer_state_with_admission(*args, velocity_atol, velocity_rtol, **kwargs):
        started = perf_counter()
        result = transfer_state(*args, **kwargs)
        r = result.report
        allowance = velocity_atol+velocity_rtol*max(np.sqrt(2*max(r['old']['kinetic_J'],0)/r['old']['mass_kg']),
            np.sqrt(2*max(r['new']['kinetic_J'],0)/r['new']['mass_kg']))
        if not np.isfinite(allowance) or allowance <= 0:
            raise ValueError('Positive finite remap admission allowance required')
        near = abs(r['projection_error_rms_m_s']/allowance-1.) <= 1e-6
        if near:
            reference_kwargs = dict(kwargs); reference_kwargs.pop('execution_factor_backend', None)
            result = transfer_state(*args, _reference=True, **reference_kwargs)
        return replace(result, report=dict(result.report, elapsed_wall_s=perf_counter()-started,
            fast_implementation=dict(original_admission_gate=1., admission_tolerance_relaxed=False,
                original_kernel_near_gate_fallback=False, same_trace_constraints_reference_recompute=near,
                dispatch_guard_halfwidth=1e-6)))


    project_velocity = transfer_state

    return SimpleNamespace(**locals())



_trace = _build_trace_projection(_l2, _reference_l2, _energy_helpers)




# constrained projection
def _build_constrained_projection(trace, reference_l2, prior):

    """D1/D2 trace/K/P/L remap extended to declared physical nodal T spaces.

    The original complete L2 projection, energy/momentum targets and corrected
    RMS admission are retained. Only the admissible free nodal basis is supplied
    by the caller. The full constrained correction is included here. All element bubble vectors remain free.
    """


    @dataclass
    class Constraint:
        ids: np.ndarray
        values: np.ndarray
        T: object


    def restore_projected_field(q,tets,u_projected,bubble_projected,rho,old_inventory,*,additional_constraints=None):
        context=additional_constraints
        if not isinstance(context,Constraint):
            raise TypeError('Explicit physical nodal basis and unchanged-boundary trace required')
        n,e=len(q),len(tets)
        T=sparse.csc_matrix(context.T)
        if T.shape[0]!=3*n:
            raise ValueError('Nodal constraint basis has the wrong physical row count')
        ids,values=context.ids,context.values
        U=np.vstack((u_projected,bubble_projected))
        M,V,_=trace.l2.scalar_mass(q,tets,rho)
        before=trace.l2._inventory(q,tets,U[:n],U[n:],rho,M,V)
        boundary_rows=(3*ids[:,None]+np.arange(3)).ravel()
        boundary_T=T[boundary_rows].tocsc()
        fixed=np.flatnonzero(np.asarray(abs(boundary_T).sum(axis=0)).ravel()>0)
        free=np.setdiff1d(np.arange(T.shape[1]),fixed)
        Tfixed,Tfree=T[:,fixed],T[:,free]
        Ufixed=np.zeros_like(U)
        if len(fixed):
            Tb=boundary_T[:,fixed]
            coefficient=splu((Tb.T@Tb).tocsc()).solve(np.asarray(Tb.T@values.ravel()).ravel())
            Ufixed[:n]=np.asarray(Tfixed@coefficient).reshape(n,3)
        boundary_error=np.max(abs(Ufixed[ids]-values),initial=0.)
        if boundary_error>1e-10*max(np.max(abs(values),initial=0.),1e-12):
            raise prior.EnergyRestorationError('Old boundary velocity is incompatible with declared physical T')
        Mvv=sparse.kron(M[:n,:n],sparse.eye(3),format='csc')
        Mvb=sparse.kron(M[:n,n:],sparse.eye(3),format='csc')
        mb=np.repeat(M.diagonal()[n:],3)
        coupling=(Tfree.T@Mvb).tocsc()
        nodal=(Tfree.T@Mvv@Tfree-coupling@sparse.diags(1/mb)@coupling.T).tocsc()
        factor=splu(nodal) if len(free) else None
        nf=len(free)
        def expand(y):
            out=np.zeros_like(U)
            out[:n]=np.asarray(Tfree@y[:nf]).reshape(n,3)
            out[n:]=y[nf:].reshape(e,3)
            return out
        def reduce(U):
            return np.r_[np.asarray(Tfree.T@U[:n].ravel()).ravel(),U[n:].ravel()]
        def inverse(rhs):
            rhs=np.asarray(rhs)
            one=rhs.ndim==1
            if one:rhs=rhs[:,None]
            out=np.empty_like(rhs)
            if nf:out[:nf]=factor.solve(rhs[:nf]-coupling@(rhs[nf:]/mb[:,None]))
            out[nf:]=(rhs[nf:]-coupling.T@out[:nf])/mb[:,None]
            return out[:,0] if one else out
        rigid,center,length=prior._rigid_basis(q,n+e)
        C=np.asarray(M@rigid.reshape(n+e,18)).reshape(n+e,3,6)
        H=np.vstack((np.asarray(Tfree.T@C[:n].reshape(3*n,6)),C[n:].reshape(3*e,6))).T
        Z=inverse(H.T)
        G=H@Z
        scale=np.sqrt(np.diag(G))
        if not np.isfinite(scale).all() or np.any(scale<=0):
            raise prior.EnergyRestorationError('Degenerate free momentum constraint Gram')
        normalized=G/scale[:,None]/scale[None,:]
        condition=float(np.linalg.cond(normalized))
        if not np.isfinite(condition) or condition>1e12:
            raise prior.EnergyRestorationError('Ill-conditioned free momentum constraints')
        def solve6(rhs):return np.linalg.solve(normalized,rhs/scale)/scale
        target=np.r_[old_inventory['linear_momentum_kg_m_s'],
            (np.asarray(old_inventory['angular_momentum_kg_m2_s'])-np.cross(center,old_inventory['linear_momentum_kg_m_s']))/length]
        y0=inverse(-reduce(M@Ufixed))
        minimum=Ufixed+expand(y0)
        minimum+=expand(Z@solve6(target-np.einsum('nci,nc->i',C,minimum)))
        ynull=inverse(reduce(M@U))
        ynull-=Z@solve6(H@ynull)
        null=expand(ynull)
        Kmin=.5*float(np.sum(minimum*(M@minimum)))
        Kres=.5*float(np.sum(null*(M@null)))
        Ktarget=float(old_inventory['kinetic_J'])
        kscale=max(Ktarget,before['kinetic_J'],Kmin,np.finfo(float).tiny)
        tolerance=128*np.finfo(float).eps*kscale
        if Ktarget-Kmin < -tolerance or Kres < -tolerance:
            raise prior.EnergyRestorationError('Energy target infeasible under trace and physical constraints')
        if Kres<=tolerance:
            if abs(Ktarget-Kmin)>tolerance:
                raise prior.EnergyRestorationError('No admissible nullspace direction for kinetic restoration')
            alpha=1.
        else:alpha=float(np.sqrt(max(0.,Ktarget-Kmin)/Kres))
        corrected=minimum+alpha*null
        corrected[ids]=values
        after=trace.l2._inventory(q,tets,corrected[:n],corrected[n:],rho,M,V)
        delta=corrected-U
        correction_squared=float(np.sum(delta*(M@delta)))
        p_error=np.asarray(after['linear_momentum_kg_m_s'])-old_inventory['linear_momentum_kg_m_s']
        l_error=np.asarray(after['angular_momentum_kg_m2_s'])-old_inventory['angular_momentum_kg_m2_s']
        pscale=max(old_inventory['mass_kg']*np.sqrt(2*Ktarget/old_inventory['mass_kg']),np.finfo(float).tiny)
        p_relative=float(np.linalg.norm(p_error)/pscale)
        l_relative=float(np.linalg.norm(l_error)/(pscale*length))
        k_relative=abs(after['kinetic_J']-Ktarget)/kscale
        if max(p_relative,l_relative,k_relative)>2e-11 or not np.isfinite(corrected).all():
            raise prior.EnergyRestorationError('Constrained trace/K/P/L restoration verification failed')
        report=dict(method='D1/D2 minimum-full-mass-distance trace/P/L constrained kinetic restoration with physical nodal T',
            target_kinetic_J=Ktarget,projected_kinetic_J=before['kinetic_J'],corrected_kinetic_J=after['kinetic_J'],
            energy_added_J=after['kinetic_J']-before['kinetic_J'],kinetic_target_defect_J=after['kinetic_J']-Ktarget,
            kinetic_target_relative_error=k_relative,alpha=alpha,minimum_constraint_kinetic_J=Kmin,
            linear_momentum_change_kg_m_s=p_error,angular_momentum_change_kg_m2_s=l_error,
            linear_momentum_scaled_error=p_relative,angular_momentum_scaled_error=l_relative,
            correction_mass_squared_kg_m2_s2=max(0.,correction_squared),
            correction_coefficient_l1_sum=float(np.sum(abs(delta))),
            correction_rms_m_s=float(np.sqrt(max(0.,correction_squared)/after['mass_kg'])),
            trace_vertex_ids=ids,trace_preserved_bitwise=np.array_equal(corrected[ids],values),
            boundary_velocity_linf_m_s=0.,boundary_velocity_may_change=False,
            constraint_count=3*len(ids)+6,additional_linear_constraints=3*len(ids),
            physical_nodal_basis_columns=T.shape[1],free_nodal_basis_columns=nf,
            constraint_gram_condition_number=condition,normalization_center_m=center,normalization_length_m=length,
            null_momentum_linf=float(np.max(abs(H@ynull),initial=0.)))
        return corrected[:n],corrected[n:],report,after


    def _transfer(l2):
        def apply(*args, **kwargs):
            return _energy_transfer(*args, raw_kernel=l2,
                restoration_kernel=restore_projected_field, **kwargs)
        return apply


    def transfer_with_constraints(state,new_q,new_tets,rho,T,*,velocity_atol,velocity_rtol,boundary_faces,execution_factor_backend='superlu'):
        ids=trace.protected_vertices(state.tets,new_tets)
        if not np.array_equal(state.q[ids],new_q[ids]):
            raise prior.EnergyRestorationError('Physical boundary moved during pure mesh transfer')
        context=Constraint(ids,state.u[ids].copy(),T)
        kwargs=dict(q_new=new_q,boundary_faces=boundary_faces,additional_constraints=context,
                    execution_factor_backend=execution_factor_backend)
        result=_transfer(trace.l2)(state.q,state.tets,new_tets,state.u,state.bubble,rho,**kwargs)
        r=result.report
        allowance=velocity_atol+velocity_rtol*max(np.sqrt(2*max(r['old']['kinetic_J'],0)/r['old']['mass_kg']),
            np.sqrt(2*max(r['new']['kinetic_J'],0)/r['new']['mass_kg']))
        near=abs(r['projection_error_rms_m_s']/allowance-1)<=1e-6
        if near:
            kwargs.pop('execution_factor_backend')
            result=_transfer(reference_l2)(state.q,state.tets,new_tets,state.u,state.bubble,rho,**kwargs)
        return replace(result,report=dict(result.report,boundary_velocity_may_change=False,
            physical_T_constraints_preserved=True,same_constraints_reference_recompute=near))

    return SimpleNamespace(**locals())



_constraints = _build_constrained_projection(_trace, _reference_l2, _energy_helpers)




# candidates
def _build_candidates(geometry, rezoning):

    """Original quality-candidate order with deferred unused flip construction."""




    def iter_candidates(q, tets, faces, current_quality, quality_trigger,
                        remesh_policy, rezoning_policy, maximum_candidates,
                        *, _geometry=geometry, _rezoning=rezoning):
        """Yield exactly the original globally budgeted rezoning/flip prefix.

        A consumer that admits a rezoning proposal stops before flip enumeration.
        The common islice counts both kinds against the original single budget.
        No candidate, quality test, line-search fraction or ordering is changed.
        The injectable modules support isolated ordering tests; production uses
        the unchanged shared geometry and rezoning implementations.
        """
        def ordered():
            directions={}
            for proposal in _rezoning.rezoning_candidates(q,tets,faces,rezoning_policy,force=True):
                directions.setdefault(proposal.moved_vertex,[]).append(proposal)
            # Keep first-encounter direction order and the complete original
            # decreasing-displacement line search within each direction.
            for proposals in directions.values():
                proposals.sort(key=lambda p:-float(np.linalg.norm(p.q_new-q)))
                for proposal in proposals:
                    yield (proposal,proposal.q_new,tets,proposal.affected_cells,
                           tets[proposal.affected_cells],tets[proposal.affected_cells])
            # This section is evaluated only if the consumer actually needs a
            # flip after the rezoning prefix and before exhausting its budget.
            flips=_geometry.flip_candidates(q,tets,faces,remesh_policy,force=True)
            flips=[p for p in flips if np.any(current_quality[p.remove_cells]<quality_trigger)]
            flips.sort(key=lambda c:(not c.diagnostics['global_worst_cell_in_patch'],len(c.remove_cells),-c.improvement))
            for proposal in flips:
                new_cells,_=_geometry.apply_flip(tets,proposal)
                yield (proposal,q,new_cells,proposal.remove_cells,proposal.old_tets,proposal.new_tets)
        yield from islice(ordered(),maximum_candidates)

    return SimpleNamespace(**locals())



_candidates = _build_candidates(_geometry, _rezoning)



geometry = _geometry
rezoning = _rezoning
transfer = _trace
iter_candidates = _candidates.iter_candidates
transfer_with_constraints = _constraints.transfer_with_constraints


"""Extracted D1/D2 candidate search, complete field transfer and admission.

Materials, policy, state construction and optional physical hooks are
explicit arguments. Complete geometry and transfer implementations appear above.
"""




def remesh(state, rho, speed, *, policy=DEFAULT_POLICY, force=False,
           maximum_flips=None, remesh_constraints=None,
           remesh_geometry_basis=None, validate_remesh_geometry=None,
           validate_remesh=None, state_factory=RemeshState, unconstrained_transfer=None):
    """Return ``(state, events)`` after same-time, transactional remeshing.

    ``state`` supplies time/q/u/bubble/tets/faces; it need not be RemeshState.
    ``rho`` is density [kg/m3], and ``speed`` is the case's dimensional
    reference velocity [m/s], used only in the retained RMS admission gate.
    D1/D2 use sqrt(gamma/(rho*radius)). No physical time is advanced.

    Optional hooks reproduce the original adapter interface:
      remesh_constraints(candidate_state) -> physical nodal basis T or None;
      remesh_geometry_basis -> precomputed free geometry basis or None;
      validate_remesh_geometry(old_state, new_q, new_tets);
      validate_remesh(old_state, candidate_state).
      unconstrained_transfer overrides the no-constraint transfer space
      (e.g. with P1-only projection) using the same transfer API and RMS gate.
    Validators reject a proposal by raising FloatingPointError. Hooks must
    not mutate the input state. ``state_factory`` takes the six positional
    state fields and can retain a caller's own state class.

    A rejected proposal leaves the last admitted state intact. ``force``
    bypasses the initial trigger only; the original quality target still
    ends the search. A call may accept fewer than maximum_flips proposals.
    """
    events = []
    # Portable execution: source SuperLU path, identical complete equations.
    factor_backend = 'superlu'
    if geometry.mean_ratio(state.q, state.tets).min() >= policy.remesh_trigger and not force:
        return state, events
    gp = geometry.RemeshPolicy(trigger_mean_ratio=policy.remesh_trigger)
    rp = rezoning.RezoningPolicy(trigger_mean_ratio=policy.remesh_trigger)
    geometric_basis = remesh_geometry_basis
    for _ in range(policy.remesh_maximum_flips if maximum_flips is None else maximum_flips):
        quality = geometry.mean_ratio(state.q, state.tets)
        if quality.min() >= policy.remesh_target:
            break
        admitted = False
        # Full boundary, including walls/inlet, is derived from actual cells.
        all_faces = transfer._boundary(np.asarray(state.tets, np.int64).tobytes(), len(state.tets))
        candidates = iter_candidates(state.q, state.tets, all_faces, quality,
            policy.remesh_trigger, gp, rp, policy.remesh_maximum_candidates)
        for proposal, new_q, new_tets, affected, old_patch, new_patch in candidates:
            event = dict(time_s=state.time, kind=proposal.kind, accepted=False,
                quality_before=float(proposal.quality_before.min()), quality_after=float(proposal.quality_after.min()))
            try:
                if geometric_basis is not None and not np.array_equal(new_q, state.q):
                    displacement = (new_q-state.q).ravel()
                    rows = np.flatnonzero(displacement != 0)
                    local_basis = geometric_basis[rows].tocsc()
                    columns = np.flatnonzero(np.asarray(abs(local_basis).sum(axis=0)).ravel() > 0)
                    if not len(columns):
                        raise FloatingPointError('No free geometry direction compatible with this proposal')
                    coefficient = np.linalg.lstsq(local_basis[:, columns].toarray(), displacement[rows], rcond=None)[0]
                    new_q = state.q+np.asarray(geometric_basis[:, columns]@coefficient).reshape(state.q.shape)
                    if not np.array_equal(state.tets, new_tets):
                        raise FloatingPointError('Combined topology/geometry candidate requires separate admission')
                    moved = np.flatnonzero(np.any(new_q != state.q, axis=1))
                    affected = np.flatnonzero(np.any(np.isin(state.tets, moved), axis=1))
                    before_quality = geometry.mean_ratio(state.q, state.tets[affected])
                    after_quality = geometry.mean_ratio(new_q, new_tets[affected])
                    before_min, after_min = float(before_quality.min()), float(after_quality.min())
                    improvement = max(gp.minimum_absolute_improvement, gp.minimum_relative_improvement*before_min)
                    if after_min-before_min < improvement:
                        raise FloatingPointError('Constraint-compatible orbit proposal fails original quality improvement')
                    old_volume = float(geometry.signed_volumes(state.q, state.tets).sum())
                    new_volumes = geometry.signed_volumes(new_q, new_tets)
                    if np.any(new_volumes <= gp.absolute_volume_floor) or abs(float(new_volumes.sum())-old_volume) > gp.cavity_volume_relative_tolerance*old_volume:
                        raise FloatingPointError('Constraint-compatible orbit proposal fails volume/positive-cell gate')
                    event.update(geometry_orbit_projection=True, moved_vertices=len(moved),
                        quality_before=before_min, quality_after=after_min)
                if validate_remesh_geometry is not None:
                    validate_remesh_geometry(state, new_q, new_tets)
                constraints = (remesh_constraints(state_factory(state.time, new_q, state.u,
                    state.bubble, new_tets, state.faces)) if remesh_constraints is not None else None)
                if constraints is not None:
                    mapped = transfer_with_constraints(state, new_q, new_tets, rho,
                        constraints, velocity_atol=policy.velocity_atol_fraction*speed,
                        velocity_rtol=policy.velocity_rtol, boundary_faces=all_faces,
                        execution_factor_backend=factor_backend)
                else:
                    apply_transfer = (transfer.transfer_state_with_admission
                                      if unconstrained_transfer is None else unconstrained_transfer)
                    mapped = apply_transfer(state.q, state.tets, new_tets,
                        state.u, state.bubble, rho, q_new=new_q, boundary_faces=all_faces,
                        velocity_atol=policy.velocity_atol_fraction*speed,
                        velocity_rtol=policy.velocity_rtol, execution_factor_backend=factor_backend)
                report = mapped.report
                old_rms = np.sqrt(2*max(report['old']['kinetic_J'], 0)/report['old']['mass_kg'])
                new_rms = np.sqrt(2*max(report['new']['kinetic_J'], 0)/report['new']['mass_kg'])
                allowance = policy.velocity_atol_fraction*speed+policy.velocity_rtol*max(old_rms, new_rms)
                ratio = report['projection_error_rms_m_s']/allowance
                event['projection_error_ratio'] = float(ratio)
                if not np.isfinite(ratio) or ratio > 1:
                    raise FloatingPointError(f'Original D1/D2 remap RMS admission failed: {ratio:g}')
                candidate = state_factory(state.time, mapped.q_new.copy(), mapped.u_new.copy(),
                    mapped.bubble_new.copy(), mapped.tets_new.copy(), state.faces.copy())
                if validate_remesh is not None:
                    validate_remesh(state, candidate)
                event.update(accepted=True, report=mapped.report)
                state = candidate
                admitted = True
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                event['reason'] = str(exc)
            events.append(event)
            if admitted:
                break
        if not admitted:
            break
    return state, events


def remesh_arrays(q, tets, u, rho, speed, *, bubble=None, faces=None,
                  time=0., **kwargs):
    """Array convenience API returning ``(RemeshState, events)``.

    Shapes: q/u=(N,3), tets=(E,4), bubble=(E,3), faces=(F,3). Coordinates
    are metres, velocities m/s, density kg/m3 and time seconds. If omitted,
    bubble history starts at zero and faces is the complete mesh boundary.
    The returned bubble coefficients are part of the full-MINI remap; they
    must not silently be discarded under an energy-preservation claim.
    """
    q = np.asarray(q, dtype=float)
    u = np.asarray(u, dtype=float)
    tets = np.asarray(tets)
    if (q.ndim != 2 or q.shape[1] != 3 or u.shape != q.shape
            or tets.ndim != 2 or tets.shape[1] != 4 or not len(tets)
            or not np.issubdtype(tets.dtype, np.integer)
            or np.any(tets < 0) or np.any(tets >= len(q))
            or not np.isfinite(q).all() or not np.isfinite(u).all()):
        raise ValueError('Finite q/u=(N,3) and nonempty integer tets=(E,4) required')
    if not np.isfinite([rho, speed, time]).all() or rho <= 0 or speed <= 0:
        raise ValueError('Positive finite density/reference speed and finite time required')
    tets = np.asarray(tets, dtype=np.int64)
    bubble = np.zeros((len(tets), 3)) if bubble is None else np.asarray(bubble, dtype=float)
    if bubble.shape != (len(tets), 3) or not np.isfinite(bubble).all():
        raise ValueError('Finite bubble history with shape (E,3) required')
    if faces is None:
        faces = transfer._boundary(tets.tobytes(), len(tets)).copy()
    else:
        faces = np.asarray(faces)
        if (faces.ndim != 2 or faces.shape[1] != 3
                or not np.issubdtype(faces.dtype, np.integer)
                or np.any(faces < 0) or np.any(faces >= len(q))):
            raise ValueError('Integer faces=(F,3) indexing q required')
        faces = np.asarray(faces, dtype=np.int64)
    state = RemeshState(float(time), q, u, bubble, tets, faces)
    return remesh(state, rho, speed, **kwargs)



# Public helpers operate on caller arrays and need no source repository.
mean_ratio = _geometry.mean_ratio
signed_volumes = _geometry.signed_volumes
def boundary_faces(tets):
    """Return the full tetrahedral boundary, independently of surface patches."""
    cells = np.asarray(tets)
    if (cells.ndim != 2 or cells.shape[1] != 4 or not len(cells)
            or not np.issubdtype(cells.dtype, np.integer) or np.any(cells < 0)):
        raise ValueError('Nonempty nonnegative integer tetrahedra (E,4) required')
    return _trace._boundary(np.asarray(cells, dtype=np.int64).tobytes(), len(cells)).copy()

__all__ = ['RemeshState', 'RemeshPolicy', 'DEFAULT_POLICY', 'remesh',
           'remesh_arrays', 'mean_ratio', 'signed_volumes', 'boundary_faces',
           'TransferGeometryError', 'EnergyRestorationError', 'self_test']


def _self_test_fixtures():
    """Small inline meshes; tests need no files or benchmark checkout."""
    q = np.array([[0., 0., 0.], [1., 0., 0.], [.5, np.sqrt(3)/2, 0.],
        [.5, np.sqrt(3)/6, np.sqrt(2/3)], [.5, np.sqrt(3)/6, .03]])
    tets = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
    u = np.array([[.02, .01, .03], [.04, -.01, .02], [.01, .03, .01],
        [.03, .04, -.02], [.025, .02, .005]])
    b = np.random.default_rng(173).normal(scale=.002, size=(4, 3))
    rezone = RemeshState(.125, q, u, b, tets, boundary_faces(tets))

    p = np.array([[1., 0., 0.], [-.5, np.sqrt(3)/2, 0.],
        [-.5, -np.sqrt(3)/2, 0.], [0., 0., 2.], [0., 0., -2.]])
    regular = q[:4].copy()
    component = np.vstack((regular, regular.mean(axis=0)))+np.array([5., 0., 0.])
    p = np.vstack((p, component))
    cells = np.vstack((np.array([[3, 4, 0, 1], [3, 4, 1, 2], [3, 4, 2, 0]]), tets+5))
    for i, volume in enumerate(signed_volumes(p, cells)):
        if volume < 0:
            cells[i, [0, 1]] = cells[i, [1, 0]]
    velocity = .002*np.cross(np.array([.1, .2, .3]), p)+np.array([.01, .02, .03])
    flip = RemeshState(.125, p, velocity, np.zeros((len(cells), 3)), cells, boundary_faces(cells))
    return rezone, flip


def self_test():
    """Run numerical admission, invariants, rollback and reference-path checks."""
    rezone, flip = _self_test_fixtures()
    tests = []

    def fingerprint(state):
        return {k: hashlib.sha256(np.asarray(getattr(state, k)).tobytes()).hexdigest()
            for k in ('q', 'u', 'bubble', 'tets', 'faces')}

    def check(label, state, *, budget=1, accepted=True, rejected=False,
              kind=None, arrays=False, omit=False, **kwargs):
        before = fingerprint(state)
        if arrays:
            fields = {} if omit else dict(bubble=state.bubble, faces=state.faces)
            new, events = remesh_arrays(state.q, state.tets, state.u, 1000., 1.,
                time=state.time, maximum_flips=budget, **fields, **kwargs)
        else:
            new, events = remesh(state, 1000., 1., maximum_flips=budget, **kwargs)
        assert fingerprint(state) == before, label+': input was modified'
        assert new.time == state.time, label+': time changed'
        admits = [e for e in events if e['accepted']]
        rejects = [e for e in events if not e['accepted']]
        assert bool(admits) == accepted, label+': admission result'
        if rejected:
            assert rejects, label+': rejected candidates were not exercised'
        if kind:
            assert any(e['kind'] == kind for e in admits), label+': proposal kind'
        ids = np.unique(boundary_faces(state.tets))
        assert np.array_equal(new.q[ids], state.q[ids]), label+': boundary coordinates'
        assert np.array_equal(new.u[ids], state.u[ids]), label+': boundary velocities'
        volume = signed_volumes(new.q, new.tets)
        old_volume = signed_volumes(state.q, state.tets).sum()
        assert np.all(volume > 1e-30), label+': positive-cell check'
        assert abs(volume.sum()-old_volume) <= 5e-12*old_volume, label+': volume check'
        for event in admits:
            assert np.isfinite(event['projection_error_ratio']) and event['projection_error_ratio'] <= 1.
            r = event['report']['energy_restoration']
            assert r['trace_preserved_bitwise']
            for key in ('kinetic_target_relative_error', 'linear_momentum_scaled_error', 'angular_momentum_scaled_error'):
                assert abs(r[key]) <= 2e-11, (label, key)
        tests.append(dict(test=label, passed=True, accepted=len(admits), rejected=len(rejects)))
        return new, events

    check('nonzero_full_history_rezoning', rezone, arrays=True, rejected=True, kind='interior_rezone')
    _, events = check('default_eight_change_budget', rezone, budget=None, rejected=True)
    assert sum(e['accepted'] for e in events) == DEFAULT_POLICY.remesh_maximum_flips
    check('topology_flip_3_to_2', flip, kind='3_to_2')
    T = sparse.eye(3*len(rezone.q), format='csc')
    check('physical_nodal_T', rezone, remesh_constraints=lambda state: T, rejected=True)
    basis = sparse.csc_matrix((np.ones(3), (np.arange(12, 15), np.arange(3))), shape=(15, 3))
    check('geometry_orbit', rezone, remesh_geometry_basis=basis, rejected=True)

    def veto(*args):
        raise FloatingPointError('self-test numerical veto')
    new, _ = check('geometry_veto_rollback', rezone, accepted=False, rejected=True, validate_remesh_geometry=veto)
    assert new is rezone
    new, _ = check('post_transfer_veto_rollback', rezone, accepted=False, rejected=True, validate_remesh=veto)
    assert new is rezone
    check('zero_change_budget', rezone, budget=0, accepted=False)
    zero = RemeshState(rezone.time, rezone.q, np.zeros_like(rezone.u),
        np.zeros_like(rezone.bubble), rezone.tets, rezone.faces)
    check('optional_arrays_and_zero_history', zero, arrays=True, omit=True)
    patch = RemeshState(rezone.time, rezone.q, rezone.u, rezone.bubble, rezone.tets, rezone.faces[:1])
    check('full_boundary_protected_with_surface_patch', patch, rejected=True)
    cells = np.array([[0, 1, 2, 3]])
    regular = RemeshState(rezone.time, rezone.q[:4], np.zeros((4, 3)),
        np.zeros((1, 3)), cells, boundary_faces(cells))
    check('quality_trigger_noop', regular, accepted=False)
    check('force_retains_quality_target', regular, force=True, accepted=False)

    # Set the allowance to the measured same-backend RMS error. This forces
    # the retained near-gate slow reference path without relaxing admission.
    qtarget = zero.q.copy()
    qtarget[4] = zero.q[:4].mean(axis=0)
    raw = _trace.transfer_state(rezone.q, rezone.tets, rezone.tets,
        rezone.u, rezone.bubble, 1000., q_new=qtarget, boundary_faces=rezone.faces)
    atol = raw.report['projection_error_rms_m_s']
    near = _trace.transfer_state_with_admission(rezone.q, rezone.tets, rezone.tets,
        rezone.u, rezone.bubble, 1000., q_new=qtarget, boundary_faces=rezone.faces,
        velocity_atol=atol, velocity_rtol=0.)
    assert near.report['fast_implementation']['same_trace_constraints_reference_recompute']
    tests.append(dict(test='near_gate_reference_recomputation', passed=True))
    physical = _constraints.transfer_with_constraints(rezone, qtarget, rezone.tets,
        1000., T, velocity_atol=atol, velocity_rtol=0., boundary_faces=rezone.faces)
    own_atol = physical.report['projection_error_rms_m_s']
    physical_near = _constraints.transfer_with_constraints(rezone, qtarget, rezone.tets,
        1000., T, velocity_atol=own_atol, velocity_rtol=0., boundary_faces=rezone.faces)
    assert physical_near.report['same_constraints_reference_recompute']
    tests.append(dict(test='physical_T_reference_recomputation', passed=True))
    return dict(passed=True, tests=tests, test_count=len(tests),
        external_dependencies=['numpy', 'scipy'], execution_backend='SciPy SuperLU',
        same_time_numerical_remap_only=True, physical_trajectory_tested=False)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='run inline numerical and dependency-free fixture checks')
    parser.parse_args()
    print(json.dumps(self_test(), indent=2, allow_nan=False))


if __name__ == '__main__':
    _main()
