"""Build a curvature-graded starting mesh from one Python file.

Copy this file by itself. All mesh helpers and a built-in ellipsoid are
included. Setup installs the public NumPy, SciPy, Gmsh, Matplotlib, HyperCT,
and ddgclib packages into a separate Python environment.

    python3 -B mesh_curvature_initialisation.py --setup
    python3 -B mesh_curvature_initialisation.py --setup --venv /path/to/mesh-venv

Setup runs the self-test and prints the interpreter to use. With dependencies
already installed, run the file directly:

    python3 -B mesh_curvature_initialisation.py --self-test
    python3 -B mesh_curvature_initialisation.py --demo --output demo_mesh

To call it from a case, construct the physical geometry first and pass the
complete oriented boundary and the free-surface faces in SI units:

    from mesh_curvature_initialisation import GradingPolicy, refine_initial_mesh

    policy = GradingPolicy(5e-5, 1.8e-4, 1.25e-6, 0.4, 0.2)
    mesh = refine_initial_mesh(q, cells, faces, free_faces=faces,
                               policy=policy, time_s=0.0)

Use the returned points, tetrahedra and boundary indices to allocate solver
fields. The default operation grades the interior and retains the boundary
coordinates and triangles. Node count may change. The initial tetrahedral
mean-ratio quality gate is 0.55. initialize_solver is also available for
callers that provide their own state and backend factories.

For explicit surface refinement on a closed drop, supply the intended shape:

    shape = TwoHalfEllipsoidSurface(center_m, (b_x, b_y), a_upper, a_lower)
    mesh = refine_initial_mesh(q, cells, faces, free_faces=faces,
        policy=policy, time_s=0.0, refine_surface=True, surface_geometry=shape,
        initial_volume_m3=declared_initial_volume)

    python3 -B mesh_curvature_initialisation.py --demo --refine-surface --output surface_demo

New surface nodes follow curvature-based target sizes on the supplied
geometry. The optional initial volume is applied before any fluid field is
initialized. Closed-surface refinement supports uniform boundary tags.
Boundary maps relate the mesh to its original geometry. For caller data,
--input takes a geometry NPZ, --policy takes a GradingPolicy JSON, and
--surface-geometry takes a TwoHalfEllipsoidSurface JSON. See --help.

Mesh sizing calls ddgclib's native hndA_i and uses its dual area to estimate
curvature. Force checks call ddgclib's surface_tension_force on actual
HyperCT surface vertices with the supplied signed coefficient. The file
records the loaded package sources and versions for reproducibility.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from hashlib import sha256
import importlib.metadata
from itertools import combinations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from threading import RLock, current_thread, main_thread
import time
from typing import Any, Callable

DDGCLIB_REPOSITORY = 'https://github.com/Leibniz-IWT/ddgclib'
DDGCLIB_ARCHIVE = 'https://codeload.github.com/Leibniz-IWT/ddgclib/zip/8321c714e4d36ade458d2fdbef651476bf9eb362'
PUBLIC_REQUIREMENTS = ('numpy', 'scipy', 'gmsh', 'matplotlib', 'hyperct',
                       f'ddgclib @ {DDGCLIB_ARCHIVE}')


def _argument_parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--setup',action='store_true',help='Create a private venv, install public dependencies, then run the self-test')
    p.add_argument('--venv',type=Path,help='New/owned environment directory for --setup')
    p.add_argument('--self-test',action='store_true',help='Run the built-in test without external data (default)')
    p.add_argument('--demo',action='store_true',help='Generate and mesh the built-in ellipsoid')
    p.add_argument('--input',type=Path,help='Geometry NPZ with points/q/q0, tets, boundary_faces/faces, and free_faces')
    p.add_argument('--policy',type=Path,help='GradingPolicy JSON with explicit SI sizing controls, required with --input')
    p.add_argument('--closed-free-surface',action='store_true',help='Explicitly treat every input boundary face as free')
    p.add_argument('--refine-surface',action='store_true',help='Refine a closed free surface as well as its interior, using explicit analytic geometry')
    p.add_argument('--surface-geometry',type=Path,help='TwoHalfEllipsoidSurface JSON geometry; required with --input --refine-surface')
    p.add_argument('--initial-volume',type=float,help='Explicit once-only initial volume in m^3, before field allocation; only with --refine-surface')
    p.add_argument('--output',type=Path,help='New directory for mesh, sizes and reports; never overwrites')
    p.add_argument('--check',action='store_true',help='Check public dependencies/native APIs without meshing')
    p.add_argument('--verbose',action='store_true',help='Display the Gmsh console log')
    p.add_argument('--debug',action='store_true',help='Show a traceback for failures')
    return p


def _setup_environment(args):
    import venv
    target=(args.venv or Path.home()/'.cache'/'capillary_solver'/'initial_curvature_mesh_venv').resolve()
    marker=target/'capillary_mesh_environment.json'
    if target.exists() and not marker.is_file():
        raise FileExistsError('Refusing to replace a non-owned environment: '+str(target))
    if not target.exists():
        venv.EnvBuilder(with_pip=True).create(target)
        marker.write_text(json.dumps({'component': 'mesh_curvature_initialisation'})+'\n')
    python=target/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    subprocess.run([str(python), '-m', 'pip', 'install', *PUBLIC_REQUIREMENTS], check=True)
    subprocess.run([str(python),'-B',str(Path(__file__).resolve()),'--self-test'],check=True)
    print('Setup and self-test passed. Use this Python: '+str(python))


_CLI_ARGS=None
if __name__=='__main__':
    _CLI_ARGS=_argument_parser().parse_args()
    if _CLI_ARGS.setup:
        try:_setup_environment(_CLI_ARGS)
        except Exception as exc:
            print('Setup did not complete: '+str(exc),file=sys.stderr)
            if _CLI_ARGS.debug:raise
            raise SystemExit(2)
        raise SystemExit(0)


try:
    import numpy as np
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import cdist
except ImportError as exc:
    if __name__ == '__main__':
        print('Install NumPy and SciPy, or run this file with --setup.', file=sys.stderr)
        raise SystemExit(2) from exc
    raise


_DDG = None
_VertexCube = None
_surface_tension_force = None


def _load_native():
    global _DDG, _VertexCube, _surface_tension_force
    if _DDG is not None:
        return
    try:
        from ddgclib import _curvatures_heron as kernel
        from ddgclib.operators.surface_tension import surface_tension_force
        from hyperct._vertex import VertexCube
    except ImportError as exc:
        raise ImportError('The mesher needs the public ddgclib and HyperCT packages. '
                          'Run mesh_curvature_initialisation.py --setup to install them.') from exc
    if not callable(getattr(kernel, 'hndA_i', None)):
        raise ImportError('The installed ddgclib lacks hndA_i. '
                          'Run mesh_curvature_initialisation.py --setup to install the public source.')
    _DDG, _VertexCube, _surface_tension_force = kernel, VertexCube, surface_tension_force


def _load_gmsh():
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise ImportError('Gmsh could not be loaded. Install the public gmsh package '
                          'or run mesh_curvature_initialisation.py --setup. ' + str(exc)) from exc
    return gmsh


def _distribution_version(name):
    try:return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'source checkout; no installed distribution metadata'


def _module_source_record(module):
    filename=getattr(module,'__file__',None)
    if filename is None:return dict(path=None,sha256=None,reason='No source file provided by module')
    path=Path(filename).resolve()
    try:return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    except OSError as exc:
        return dict(path=str(path),sha256=None,reason=str(exc))


def native_provenance():
    _load_native()
    modules = [_DDG, sys.modules[_surface_tension_force.__module__],
               sys.modules[_VertexCube.__module__]]
    return dict(
        force_API='ddgclib.operators.surface_tension.surface_tension_force',
        force_formula='FHeron[i] = -gamma * HNdA_i',
        curvature_API='ddgclib._curvatures_heron.hndA_i',
        primitive='ddgclib._curvatures_heron.HNdC_ijk',
        public_repository=DDGCLIB_REPOSITORY,
        hyperct_repository='https://github.com/stefan-endres/hyperct',
        installed_versions={name: _distribution_version(name) for name in ('ddgclib', 'hyperct')},
        source_records={m.__name__: _module_source_record(m) for m in modules},
        hardcoded_function_checksum_gate=False,
        native_nodal_hndA_i_API=True,
        higher_level_surface_tension_force_API=True,
        custom_force_formula=False, native_acceleration_API=False,
        optional_HC_cache_used=False,
    )


FACE_LOCAL=((1,2,3),(0,3,2),(0,1,3),(0,2,1))
EDGE_LOCAL=tuple(combinations(range(4),2))
LOCAL_FACES=np.array(FACE_LOCAL)
EDGES=np.array(EDGE_LOCAL)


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


class UnsupportedSurfaceTopology(ValueError):
    """The native hndA_i graph would not represent the supplied triangle star."""


def _inputs(points,faces,gamma):
    q=np.asarray(points,dtype=float)
    triangles=np.asarray(faces)
    if q.ndim!=2 or q.shape[1]!=3 or not np.isfinite(q).all():
        raise ValueError('Finite Cartesian points with shape (N,3) required')
    if triangles.ndim!=2 or triangles.shape[1]!=3 or not np.issubdtype(triangles.dtype,np.integer):
        raise ValueError('Integer triangle faces with shape (F,3) required')
    if triangles.size and (triangles.min()<0 or triangles.max()>=len(q)):
        raise ValueError('Triangle index outside supplied points')
    if np.any(np.diff(np.sort(triangles,axis=1),axis=1)==0):
        raise ValueError('A triangle must have three distinct vertices')
    if np.ndim(gamma)!=0 or not np.isfinite(gamma):
        raise ValueError('Finite signed scalar surface-force coefficient required')
    return q,triangles,float(gamma)


def _surface_incidence(triangles):
    incidence={}
    face_keys=set()
    for face in triangles:
        key=tuple(sorted(map(int,face)))
        if key in face_keys:
            raise UnsupportedSurfaceTopology('Native hndA_i cannot represent duplicate triangle multiplicities')
        face_keys.add(key)
        for j in range(3):
            edge=tuple(sorted((int(face[j]),int(face[(j+1)%3]))))
            incidence.setdefault(edge,[]).append(int(face[(j+2)%3]))
    if any(len(opposite) not in (1,2) for opposite in incidence.values()):
        raise UnsupportedSurfaceTopology('Native hndA_i requires one or two supplied triangles per edge')
    return incidence


@dataclass(frozen=True)
class _NativeStar:
    center: int
    vertices: tuple
    edges: tuple
    center_edge_opposites: tuple


@dataclass(frozen=True)
class _SurfaceTopology:
    vertices: tuple
    edge_count: int
    boundary_edges: int
    stars: tuple


@lru_cache(maxsize=16)
def _validated_topology(node_count,shape,face_bytes):
    """Cache immutable incidence by full ordered integer face content only."""
    triangles=np.frombuffer(face_bytes,dtype=np.int64).reshape(shape)
    incidence=_surface_incidence(triangles)
    boundary=tuple(map(int,np.unique(triangles)))
    incident={i:[] for i in boundary}
    for face in triangles:
        values=tuple(map(int,face))
        for i in values:incident[i].append(values)
    stars=[]
    for i in boundary:
        star_faces=incident[i]
        vertices=tuple(dict.fromkeys(k for face in star_faces for k in face))
        edges=tuple(dict.fromkeys(tuple(sorted((face[j],face[(j+1)%3]))) for face in star_faces for j in range(3)))
        center_edges=tuple((j if i==k else k,tuple(opposite)) for (k,j),opposite in incidence.items() if i in (k,j))
        stars.append(_NativeStar(i,vertices,edges,center_edges))
    return _SurfaceTopology(boundary,len(incidence),sum(len(v)==1 for v in incidence.values()),tuple(stars))


def _build_native_star(q,star):
    """Actual native VertexCube objects for only one center's incident faces.

    The native force API reads x_a and nn, not a Complex cache. Constructing
    VertexCube directly preserves node IDs and its own coordinate/neighbor
    implementation. Only the center is queried; other patch vertices are the
    data needed by that center's native one-ring calculation.
    """
    vertices={i:_VertexCube(tuple(float(x) for x in q[i]),index=i,dtype=np.float64) for i in star.vertices}
    for i,j in star.edges:
        vertices[i].connect(vertices[j])
    center=vertices[star.center]
    for j,opposite in star.center_edge_opposites:
        actual=center.nn.intersection(vertices[j].nn)
        expected={vertices[k] for k in opposite}
        if actual!=expected:
            raise UnsupportedSurfaceTopology(
                f'Center edge {(star.center,j)} has native one-ring star differing from supplied incident faces '
                f'({len(actual)} graph nodes versus {len(expected)} opposite face vertices)')
    return center


def native_vertex_force(points, faces, gamma):
    """Evaluate the ddgclib force API on the actual free-surface one-rings."""
    _load_native()
    q, triangles, gamma = _inputs(points, faces, gamma)
    topology = _validated_topology(len(q), triangles.shape,
        np.asarray(triangles, dtype=np.int64).tobytes())
    FHeron = np.zeros_like(q)
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        for star in topology.stars:
            i = star.center
            surface_vertex_i = _build_native_star(q, star)
            force = np.asarray(_surface_tension_force(surface_vertex_i, gamma=gamma, dim=3))
            if force.shape != (3,) or not np.isfinite(force).all():
                raise FloatingPointError('Native ddgclib returned invalid nodal force')
            FHeron[i] = force
    return FHeron, None, dict(surface_vertices=len(topology.vertices),
        surface_edges=topology.edge_count, supplied_triangles=len(triangles),
        boundary_edges=topology.boundary_edges,
        input_strategy='Actual native HyperCT one-ring for each center-incident triangle patch',
        common_neighbor_star_equals_supplied_triangle_incidence=True,
        native_graph_rebuilt_from_current_coordinates=True,
        force_api='ddgclib.operators.surface_tension.surface_tension_force',
        force_formula='FHeron[i] = -gamma * HNdA_i',
        native_dual_area_returned=False,
        native_dual_area_used_to_rescale_force=False,
        signed_surface_force_coefficient=gamma, custom_force_assembly_used=False,
        native_acceleration_or_damping_API_used=False)


@dataclass(frozen=True)
class GradingPolicy:
    minimum_size_m: float
    maximum_size_m: float
    chord_error_m: float
    maximum_normal_turn_rad: float
    growth_rate: float
    minimum_gap_layers: int = 3

    def __post_init__(self):
        values = [self.minimum_size_m, self.maximum_size_m, self.chord_error_m,
                  self.maximum_normal_turn_rad, self.growth_rate]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError('Finite positive geometric sizing parameters required')
        if self.minimum_size_m > self.maximum_size_m:
            raise ValueError('minimum_size_m exceeds maximum_size_m')
        if self.maximum_normal_turn_rad >= np.pi:
            raise ValueError('maximum_normal_turn_rad must be less than pi')
        if (isinstance(self.minimum_gap_layers, (bool, np.bool_))
                or not isinstance(self.minimum_gap_layers, (int, np.integer))
                or self.minimum_gap_layers < 1):
            raise ValueError('Positive integer minimum_gap_layers required')


def _owned(array, dtype=None):
    value = np.array(array, dtype=dtype, copy=True, order='C')
    value.setflags(write=False)
    return value


def _indices(value, width, name):
    if value is None:
        return np.empty((0, width), dtype=np.int64)
    array = np.asarray(value)
    if array.size == 0:
        return np.empty((0, width), dtype=np.int64)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(name+' must contain integer indices')
    if width == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(name+' has an invalid shape')
    return np.array(array, dtype=np.int64, copy=True)


def _quantiles(array):
    return {str(p): float(np.quantile(array, p)) for p in (0., .5, 1.)}


class CurvatureSizeField:
    """Owned immutable sample data with an exact finite-cone size extension.

    h(x)=min(hmax, min_i[h_target_i+growth*||x-x_surface_i||]).
    Distances are to actual surface SAMPLE VERTICES, not a sphere centre or an
    assumed analytic surface. The finite minimum is growth-Lipschitz and may
    reduce a local target to satisfy a nearby finer target. It does not modify
    the supplied boundary mesh; the volume mesher must retain feature tags.
    """
    def __init__(self, q, faces, policy, surface_ids, native_vectors, dual_areas,
                 native_curvature, turning, indicator, targets, feature_mask,
                 feature_edges, tags, report):
        self.points = _owned(q, float)
        self.faces = _owned(faces, np.int64)
        self.policy = policy
        self.surface_vertex_ids = _owned(surface_ids, np.int64)
        self.surface_points = _owned(q[surface_ids], float)
        self.native_integrated_curvature = _owned(native_vectors, float)
        self.native_dual_area_m2 = _owned(dual_areas, float)
        self.native_curvature_m_inv = _owned(native_curvature, float)
        self.normal_turning_m_inv = _owned(turning, float)
        self.curvature_indicator_m_inv = _owned(indicator, float)
        self.target_surface_sizes_m = _owned(targets, float)
        self.feature_vertex_mask = _owned(feature_mask, bool)
        self.protected_edges = _owned(feature_edges, np.int64)
        self.face_tags = None if tags is None else _owned(tags)
        self.report = report
        self.surface_sizes_m = _owned(self.evaluate(self.surface_points), float)
        self.report['effective_surface_size_m_quantiles'] = _quantiles(self.surface_sizes_m)

    def evaluate(self, points, *, batch_size=2048):
        query = np.asarray(points, dtype=float)
        if query.ndim == 1 and query.shape == (3,):
            query = query.reshape(1, 3)
        if query.ndim != 2 or query.shape[1] != 3 or not np.isfinite(query).all():
            raise ValueError('Finite Cartesian query points of shape(N,3) required')
        if (isinstance(batch_size, (bool, np.bool_))
                or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError('Positive integer batch_size required')
        result = np.empty(len(query), dtype=float)
        for start in range(0, len(query), batch_size):
            stop = min(start+batch_size, len(query))
            distances = cdist(query[start:stop], self.surface_points)
            result[start:stop] = np.minimum(self.policy.maximum_size_m,
                np.min(self.target_surface_sizes_m[None, :]
                       + self.policy.growth_rate*distances, axis=1))
        return result

    @property
    def arrays(self):
        return dict(surface_vertex_ids=self.surface_vertex_ids,
            native_integrated_curvature=self.native_integrated_curvature,
            native_dual_area_m2=self.native_dual_area_m2,
            native_curvature_m_inv=self.native_curvature_m_inv,
            normal_turning_m_inv=self.normal_turning_m_inv,
            curvature_indicator_m_inv=self.curvature_indicator_m_inv,
            target_surface_sizes_m=self.target_surface_sizes_m,
            effective_surface_sizes_m=self.surface_sizes_m,
            feature_vertex_mask=self.feature_vertex_mask,
            protected_edges=self.protected_edges)


def build_curvature_field(q, free_faces, policy, *, face_tags=None,
                          protected_edges=None, protected_vertices=None,
                          feature_size_m=None, local_gap_m=None):
    """Construct an initial-only field on declared material free-surface faces.

    ``q`` can include volume/solid nodes; only vertices of ``free_faces`` anchor
    the field. This function does NOT infer a complete volume boundary from an
    open free patch. ``face_tags`` mark separate smooth patches; shared edges
    across tags and all open edges are protected features. Extra contact/solid
    feature indices can be supplied explicitly. Curvature is evaluated only
    on the declared free patch; wall/contact jumps need explicit feature caps.

    ``local_gap_m`` is an optional positive finite or +inf array per input node
    or per surface vertex. It is caller-supplied physical gap/thickness data,
    not guessed from nearby nodes. A too-small gap for hmin is refused.
    """
    _load_native()
    if not isinstance(policy, GradingPolicy):
        raise TypeError('A validated GradingPolicy is required')
    points, faces, _ = _inputs(q, free_faces, 1.)
    if len(faces) == 0:
        raise ValueError('At least one declared free-surface triangle required')
    points = np.array(points, copy=True)
    faces = np.array(faces, dtype=np.int64, copy=True)
    topology = _validated_topology(len(points), faces.shape, faces.tobytes())
    surface_ids = np.array(topology.vertices, dtype=np.int64)
    inverse = np.full(len(points), -1, dtype=np.int64)
    inverse[surface_ids] = np.arange(len(surface_ids))
    triangles = points[faces]
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    if np.any(twice_area <= 0) or not np.isfinite(twice_area).all():
        raise ValueError('Positive finite triangle areas required')
    normals = cross/twice_area[:, None]
    centroids = triangles.mean(axis=1)
    tags = None
    if face_tags is not None:
        tags = np.asarray(face_tags)
        if tags.ndim != 1 or len(tags) != len(faces) or tags.dtype.hasobject:
            raise ValueError('face_tags must be an owned-value scalar tag per triangle')
        if np.issubdtype(tags.dtype, np.number) and not np.isfinite(tags).all():
            raise ValueError('Numeric face_tags must be finite')
        tags = np.array(tags, copy=True)
    edge_faces = {}
    for fi, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            edge = tuple(sorted((int(a), int(b))))
            edge_faces.setdefault(edge, []).append((fi, 1 if a < b else -1))
    required_edges = set()
    open_edges = set()
    seam_edges = set()
    for edge, incidents in edge_faces.items():
        if len(incidents) == 1:
            open_edges.add(edge)
        elif len(incidents) == 2:
            if incidents[0][1] == incidents[1][1]:
                raise ValueError('Inconsistent triangle orientation across shared edge')
            if tags is not None and tags[incidents[0][0]] != tags[incidents[1][0]]:
                seam_edges.add(edge)
        else:
            raise ValueError('Nonmanifold free-surface edge')
    required_edges |= open_edges | seam_edges
    for a, b in _indices(protected_edges, 2, 'protected_edges'):
        edge = tuple(sorted((int(a), int(b))))
        if edge not in edge_faces:
            raise ValueError('Protected edge is not an edge of the declared free patch')
        required_edges.add(edge)
    features = set(v for edge in required_edges for v in edge)
    for (vertex,) in _indices(protected_vertices, 1, 'protected_vertices'):
        if vertex < 0 or vertex >= len(points) or inverse[vertex] < 0:
            raise ValueError('Protected vertex is not on the declared free patch')
        features.add(int(vertex))
    feature_mask = np.isin(surface_ids, sorted(features))
    if features:
        if (feature_size_m is None or not np.ndim(feature_size_m) == 0
                or not np.isfinite(feature_size_m)
                or not policy.minimum_size_m <= feature_size_m <= policy.maximum_size_m):
            raise ValueError('Open/contact/patch-seam features require explicit feature_size_m within hmin/hmax')
    elif feature_size_m is not None and (not np.ndim(feature_size_m) == 0
            or not np.isfinite(feature_size_m)
            or not policy.minimum_size_m <= feature_size_m <= policy.maximum_size_m):
        raise ValueError('feature_size_m must lie within hmin/hmax')
    native_vectors = np.empty((len(surface_ids), 3))
    dual = np.empty(len(surface_ids))
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        for star in topology.stars:
            vertex = _build_native_star(points, star)
            HNdA, Adual = _DDG.hndA_i(vertex)
            local = inverse[star.center]
            native_vectors[local] = HNdA
            dual[local] = Adual
    if (not np.isfinite(native_vectors).all() or not np.isfinite(dual).all()
            or np.any(dual <= 0)):
        raise FloatingPointError('Canonical hndA_i returned invalid curvature/dual-area data')
    native_curvature = np.linalg.norm(native_vectors, axis=1)/dual
    if not np.isfinite(native_curvature).all():
        raise FloatingPointError('Nonfinite normalized native curvature indicator')
    turning = np.zeros(len(surface_ids))
    for edge, incidents in edge_faces.items():
        if len(incidents) != 2 or edge in required_edges:
            continue
        a, b = incidents[0][0], incidents[1][0]
        dot = float(np.clip(normals[a]@normals[b], -1., 1.))
        angle = float(np.arccos(dot))
        distance = float(np.linalg.norm(centroids[a]-centroids[b]))
        if distance <= 0 or not np.isfinite(distance):
            raise ValueError('Distinct incident face centroids required for turning indicator')
        proxy = angle/distance
        if not np.isfinite(proxy):
            raise FloatingPointError('Nonfinite face-normal-turning indicator')
        support = inverse[np.unique(np.r_[faces[a], faces[b]])]
        np.maximum.at(turning, support, proxy)
    # At protected vertices, the native integral includes boundary/crease
    # conormal terms. They are retained in the report, but never called smooth
    # curvature or used as a hidden contact-angle meshing law.
    indicator = np.maximum(np.where(feature_mask, 0., native_curvature), turning)
    positive = indicator > 0
    curvature_limit = np.full(len(surface_ids), np.inf)
    curvature_limit[positive] = np.minimum(
        np.sqrt(8*policy.chord_error_m/indicator[positive]),
        policy.maximum_normal_turn_rad/indicator[positive])
    targets = np.clip(curvature_limit, policy.minimum_size_m, policy.maximum_size_m)
    if features:
        targets[feature_mask] = np.minimum(targets[feature_mask], float(feature_size_m))
    gap_limit = np.full(len(surface_ids), np.inf)
    if local_gap_m is not None:
        gaps = np.asarray(local_gap_m, dtype=float)
        if gaps.shape == (len(points),):
            gaps = gaps[surface_ids]
        elif gaps.shape != (len(surface_ids),):
            raise ValueError('local_gap_m must have one value per input or free-surface vertex')
        if np.any(np.isnan(gaps)) or np.any(gaps <= 0):
            raise ValueError('Positive gap values or +inf required')
        gap_limit = gaps/policy.minimum_gap_layers
        if np.any(gap_limit < policy.minimum_size_m):
            raise ValueError('minimum_size_m cannot resolve the explicit gap/layer constraint')
        targets = np.minimum(targets, gap_limit)
    report = dict(stage='Initial mesh preprocessing only; no fluid state transfer or physical update',
        rule='h_target=clip(min(sqrt(8*chord_error/kappa_proxy),max_normal_turn/kappa_proxy),hmin,hmax); explicit feature/gap caps',
        extension='min(hmax,min_i[h_target_i+growth*distance(x,surface_sample_vertex_i)])',
        parameters=dict(minimum_size_m=policy.minimum_size_m,maximum_size_m=policy.maximum_size_m,
            chord_error_m=policy.chord_error_m,maximum_normal_turn_rad=policy.maximum_normal_turn_rad,
            growth_rate=policy.growth_rate,minimum_gap_layers=int(policy.minimum_gap_layers),
            feature_size_m=None if feature_size_m is None else float(feature_size_m)),
        native_curvature_convention='Raw norm(HNdA_i)/Adual_i, approximately2/R on a resolved sphere; no factor modifies FHeron',
        turning_indicator='acos(n_face1 dot n_face2)/distance(face_centroid1,face_centroid2); maximum on incident face vertices',
        curvature_indicator='max(native magnitude away from protected vertices, geometric edge-normal-turning proxy)',
        indicators_are_exact_principal_curvatures=False,geometric_error_bound_guaranteed=False,
        minimum_size_floor_violation_vertices=int(np.count_nonzero(curvature_limit < policy.minimum_size_m)),
        maximum_size_clamped_vertices=int(np.count_nonzero(curvature_limit > policy.maximum_size_m)),
        surface_vertices=len(surface_ids),declared_free_surface_faces=len(faces),
        open_edges=len(open_edges),patch_seam_edges=len(seam_edges),protected_edges=len(required_edges),
        protected_vertices=int(feature_mask.sum()),native_boundary_conormal_used_as_smooth_curvature=False,
        native_curvature_m_inv_quantiles=_quantiles(native_curvature),
        normal_turning_m_inv_quantiles=_quantiles(turning),
        curvature_indicator_m_inv_quantiles=_quantiles(indicator),
        target_surface_size_m_quantiles=_quantiles(targets),
        explicit_gap_caps=int(np.count_nonzero(np.isfinite(gap_limit))),
        face_tags_preserved=tags is not None,input_boundary_coordinates_and_connectivity_unchanged=True,
        surface_adaptation_performed=False,case_name_selector=False,radius_cutoff_used=False,
        force_law_changed=False,physical_solver_changed=False,fluid_fields_modified=False,
        canonical_force_provenance=native_provenance(),
        limitations=['Sizing indicators are discrete geometry proxies, not certified principal curvature or PDE errors.',
            'Small or cancelling mean curvature alone is not sufficient; normal-turning and explicit feature/gap caps remain active.',
            'Keeping a boundary fixed can leave surface edges larger than target; the volume mesher must report that separately.',
            'A meshing field does not migrate the native Caprise/Case175 constraint/contact/film workflows.'])
    edges = np.array(sorted(required_edges), dtype=np.int64).reshape(-1, 2)
    return CurvatureSizeField(points,faces,policy,surface_ids,native_vectors,dual,
        native_curvature,turning,indicator,targets,feature_mask,edges,tags,report)


def quality(q,tets):
    x=q[tets];lengths=np.sum((x[:,EDGES[:,0]]-x[:,EDGES[:,1]])**2,axis=(1,2))
    return 12*(3*np.abs(signed_volumes(q,tets)))**(2/3)/lengths


def face_set(faces):return set(map(tuple,np.sort(faces,axis=1)))


def assess(q,tets,faces):
    v=signed_volumes(q,tets);qual=quality(q,tets)
    all_faces=tets[:,LOCAL_FACES].reshape(-1,3);canonical=np.sort(all_faces,axis=1);unique,counts=np.unique(canonical,axis=0,return_counts=True);boundary=unique[counts==1]
    actual=face_set(boundary);expected=face_set(faces);be=np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);ue,ec=np.unique(be,axis=0,return_counts=True)
    surface_volume=float(np.einsum('ij,ij->i',q[faces[:,0]],np.cross(q[faces[:,1]],q[faces[:,2]])).sum()/6)
    positive=bool(np.all(v>1e-30));boundary_exact=actual==expected
    return dict(nodes=len(q),tetrahedra=len(tets),boundary_vertices=len(np.unique(faces)),boundary_faces=len(faces),
        unused_points=len(set(range(len(q)))-set(tets.ravel())),all_cells_positive_above_1e30=positive,
        exactly_zero_volume_cells=int(np.count_nonzero(v==0)),nonpositive_or_below_floor_cells=int(np.count_nonzero(v<=1e-30)),
        minimum_signed_volume_m3=float(v.min()),volume_m3=float(v.sum()),surface_volume_m3=surface_volume,
        volume_closure_relative=float(abs(v.sum()-surface_volume)/abs(surface_volume)),
        quality_quantiles={str(a):float(np.quantile(qual,a)) for a in (0.,.01,.05,.5,.95,1.)},cells_below_existing_quality_trigger055=int(np.count_nonzero(qual<.55)),
        extracted_boundary_face_set_exact=boundary_exact,missing_boundary_faces=len(expected-actual),extra_boundary_faces=len(actual-expected),
        every_interior_face_has_multiplicity2=bool(np.all(counts<=2)),surface_edge_incidence2=bool(np.all(ec==2)),surface_Euler=len(np.unique(faces))-len(ue)+len(faces),
        status='GEOMETRY_VALID_STATIC_ELIGIBLE' if positive and boundary_exact and np.all(counts<=2) and np.all(ec==2) else 'REJECTED_INVALID_GEOMETRY')


def extracted_boundary(tets):
    """Oriented boundary of positive P1 tetrahedra, refusing nonmanifolds."""
    all_faces = np.asarray(tets, dtype=int)[:, LOCAL_FACES].reshape(-1, 3)
    _, first, counts = np.unique(np.sort(all_faces, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('Nonmanifold tetrahedral mesh')
    return all_faces[first[counts == 1]]


def geodesic_volume_mesh(radius, frequency):
    """Mesh a sphere with each icosahedral face subdivided at the given frequency."""
    golden_ratio = (1 + math.sqrt(5)) / 2
    vertices = np.asarray([point for a in (-1., 1.) for b in (-golden_ratio, golden_ratio)
                           for point in ((0., a, b), (a, b, 0.), (b, 0., a))])
    nodes = {}
    for face in ConvexHull(vertices).simplices:
        for i in range(frequency+1):
            for j in range(frequency+1-i):
                weights = (frequency-i-j, i, j)
                key = tuple(sorted((int(v), w) for v, w in zip(face, weights) if w))
                if key not in nodes:
                    point = np.asarray(weights) @ vertices[face]
                    nodes[key] = point/np.linalg.norm(point)
    points = np.asarray(list(nodes.values()))
    faces = ConvexHull(points).simplices.copy()
    inward = np.linalg.det(points[faces]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    shell = radius*points
    seed_points = np.vstack((shell, np.zeros(3)))
    seed_tets = np.column_stack((np.full(len(faces), len(shell)), faces))
    edges = shell[faces[:, [1, 2, 0]]] - shell[faces]
    size = float(np.median(np.linalg.norm(edges, axis=2)))
    policy = GradingPolicy(size, size, size/8, 0.4, 0.2)
    field = build_curvature_field(seed_points, faces, policy)
    return generate_initial_mesh(seed_points, seed_tets, faces, field), size


def generate_initial_mesh(q, tets, boundary_faces, field, *, face_tags=None,
                          methods=(('Netgen', 20), ('Relocate3D', 100)), verbose=False):
    """Generate a new initial interior; preserve boundary bytes and face labels.

    field.evaluate((N,3)) returns positive SI sizes. No application names,
    origin/radius, force coefficients, velocity, pressure or target runtime
    enter this mesher. Gmsh can remove/move interior points during optimization.
    """
    gmsh = _load_gmsh()
    q = np.array(q, dtype=float, copy=True)
    tets = np.array(tets, dtype=int, copy=True)
    faces = np.array(boundary_faces, dtype=int, copy=True)
    tags = np.zeros(len(faces), dtype=int) if face_tags is None else np.array(face_tags, copy=True)
    if tags.shape != (len(faces),):
        raise ValueError('One boundary label per face required')
    expected = {tuple(x) for x in np.sort(faces, axis=1)}
    if len(expected) != len(faces) or expected != {tuple(x) for x in np.sort(extracted_boundary(tets), axis=1)}:
        raise ValueError('Supply the complete closed physical boundary, with no duplicate faces')
    if not np.isfinite(q).all() or np.any(signed_volumes(q, tets) <= 1e-30):
        raise ValueError('Positive finite input cells required')
    boundary = np.unique(faces)
    input_boundary_bytes = q[boundary].tobytes()
    calls = 0
    size_min = np.inf
    size_max = 0.

    def callback(dim, tag, x, y, z, lc):
        nonlocal calls, size_min, size_max
        value = float(np.asarray(field.evaluate(np.array([[x, y, z]]))).reshape(-1)[0])
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Curvature size field returned a nonpositive/nonfinite size')
        calls += 1
        size_min = min(size_min, value)
        size_max = max(size_max, value)
        return value

    start = time.perf_counter()
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', int(bool(verbose)))
    gmsh.logger.start()
    try:
        gmsh.option.setNumber('General.NumThreads', 1)
        gmsh.model.add('geometry_only_curvature_volume_grading')
        surface = gmsh.model.addDiscreteEntity(2, 1)
        gmsh.model.mesh.addNodes(2, surface, boundary+1, q[boundary].ravel())
        gmsh.model.mesh.addElementsByType(surface, 2, np.arange(1, len(faces)+1), (faces+1).ravel())
        loop = gmsh.model.geo.addSurfaceLoop([surface])
        volume = gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()
        gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
        gmsh.option.setNumber('Mesh.MeshSizeMin', field.policy.minimum_size_m)
        gmsh.option.setNumber('Mesh.MeshSizeMax', field.policy.maximum_size_m)
        gmsh.option.setNumber('Mesh.Algorithm3D', 1)
        gmsh.option.setNumber('Mesh.Optimize', 1)
        gmsh.option.setNumber('Mesh.OptimizeThreshold', .7)
        gmsh.model.mesh.setSizeCallback(callback)
        gmsh.model.mesh.generate(3)
        before_tags, _, _ = gmsh.model.mesh.getNodes()
        for method, iterations in methods:
            gmsh.model.mesh.optimize(method, force=True, niter=iterations, dimTags=[(3, volume)])
        out_tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(out_tags)
        out_tags = np.asarray(out_tags)[order]
        points = np.asarray(xyz).reshape(-1, 3)[order]
        tag_to_id = {int(tag): i for i, tag in enumerate(out_tags)}
        kinds, _, conn = gmsh.model.mesh.getElements(3, volume)
        if list(kinds) != [4]:
            raise ValueError('Expected genuine P1 tetrahedra')
        cells = np.array([tag_to_id[int(tag)] for tag in conn[0]], dtype=int).reshape(-1, 4)
        negative = signed_volumes(points, cells) < 0
        cells[negative, :2] = cells[negative, :2][:, ::-1]
        coordinate_lookup = {point.tobytes(): i for i, point in enumerate(points)}
        boundary_new = np.array([coordinate_lookup[point.tobytes()] for point in q[boundary]], dtype=int)
        old_to_new = np.full(len(q), -1, dtype=int)
        old_to_new[boundary] = boundary_new
        new_faces = old_to_new[faces]
        if points[boundary_new].tobytes() != input_boundary_bytes:
            raise ValueError('Mesher changed a physical boundary coordinate')
        geometry = assess(points, cells, new_faces)
        if geometry['status'] != 'GEOMETRY_VALID_STATIC_ELIGIBLE':
            raise ValueError('Invalid output geometry: '+str(geometry))
        log = gmsh.logger.get()
        report = dict(status='INITIAL_CURVATURE_GRADED_VOLUME_MESH_GENERATED',
            gmsh_version=gmsh.__version__, mesh=geometry,
            preoptimization_nodes=len(before_tags), optimization_methods=methods,
            gmsh_optimize_threshold=.7, independent_quality_gate=.55,
            passes_independent_initial_quality_gate=geometry['quality_quantiles']['0.0'] >= .55,
            exact_boundary_coordinates=True, exact_ordered_oriented_boundary_faces=True,
            boundary_face_labels_preserved=True,
            boundary_coordinate_sha256=hashlib.sha256(input_boundary_bytes).hexdigest(),
            source_nodes=len(q), source_cells=len(tets), callback_calls=calls,
            callback_minimum_size_m=float(size_min), callback_maximum_size_m=float(size_max),
            elapsed_s=time.perf_counter()-start,
            input_physical_state=False, radius_rule_used=False, velocity_or_pressure_used=False,
            surface_remeshing=False, runtime_solver_changed=False,
            qualification='Initial interior generation only. Fixed input surface is not refined by this callback. Case boundary/contact/column tags and flow initialization require explicit downstream adapters; no automatic transient topology replacement.')
        return dict(q_reference=points, tets=cells, faces=new_faces,
            source_boundary_ids=boundary, candidate_boundary_ids=boundary_new,
            old_boundary_to_new=old_to_new, boundary_face_tags=tags, report=report, gmsh_log=log)
    finally:
        gmsh.logger.stop()
        gmsh.finalize()


INITIAL_MINIMUM_MEAN_RATIO = .55
_MESHER_LOCK = RLock()


def _array(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True, order='C')
    result.setflags(write=False)
    return result


def _mesh_indices(value, width, name):
    result = np.asarray(value)
    if (result.ndim != 2 or result.shape[1] != width or not len(result)
            or not np.issubdtype(result.dtype, np.integer)):
        raise ValueError(f'{name} must be a nonempty integer array with {width} columns')
    return np.array(result, dtype=np.int64, copy=True)


def _tags(value, count, name):
    if value is None:
        return None
    result = np.asarray(value)
    if result.shape != (count,) or result.dtype.hasobject:
        raise ValueError(f'{name} requires one non-object scalar tag per face')
    if np.issubdtype(result.dtype, np.number) and not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite')
    return np.array(result, copy=True)


def _digest(value):
    value = np.ascontiguousarray(value)
    digest = sha256()
    digest.update(str(value.dtype).encode())
    digest.update(repr(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class TwoHalfEllipsoidSurface:
    """Explicit closed shape: shared equator, two axial ellipsoid half lengths.

    Coordinates are metres. The rotation columns are the two transverse axes
    and the upper axial direction. This is geometry input, not a case selector
    or a fit to a simulated/experimental contour. Equal axial lengths give a
    conventional ellipsoid. The shared equator is smooth and is not a crease.
    """
    center_m: tuple
    transverse_axes_m: tuple
    upper_axis_m: float
    lower_axis_m: float
    rotation: tuple = ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))

    def __post_init__(self):
        center=np.asarray(self.center_m,dtype=float)
        transverse=np.asarray(self.transverse_axes_m,dtype=float)
        rotation=np.asarray(self.rotation,dtype=float)
        if (center.shape!=(3,) or transverse.shape!=(2,) or rotation.shape!=(3,3)
                or not np.isfinite(center).all() or not np.isfinite(transverse).all()
                or not np.isfinite([self.upper_axis_m,self.lower_axis_m]).all()
                or min(*transverse,self.upper_axis_m,self.lower_axis_m)<=0
                or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T@rotation,np.eye(3),rtol=0,atol=2e-13)
                or abs(np.linalg.det(rotation)-1)>2e-13):
            raise ValueError('Finite explicit ellipsoid axes, centre and proper rotation required')

    def project(self, points):
        points=np.asarray(points,dtype=float)
        rotation=np.asarray(self.rotation,dtype=float)
        local=(points-np.asarray(self.center_m))@rotation
        axial=np.where(local[:,2]>=0,self.upper_axis_m,self.lower_axis_m)
        radii=np.column_stack((np.full(len(local),self.transverse_axes_m[0]),
                               np.full(len(local),self.transverse_axes_m[1]),axial))
        distance=np.linalg.norm(local/radii,axis=1)
        if np.any(distance<=0) or not np.isfinite(distance).all():
            raise ValueError('Cannot project the centre/nonfinite point onto an ellipsoid')
        return np.asarray(self.center_m)+(local/distance[:,None])@rotation.T

    def residual(self,points):
        points=np.asarray(points,dtype=float)
        projected=self.project(points)
        return np.linalg.norm(projected-points,axis=1)/max(*self.transverse_axes_m,self.upper_axis_m,self.lower_axis_m)


def refine_curvature_surface(points, faces, field, surface_geometry, *,
                             maximum_passes=16):
    """Conforming edge bisection on an explicitly supplied closed geometry.

    Long edges are selected by the native-curvature size field on the actual
    initial shape. Both incident triangles share each midpoint. Midpoints are
    projected onto the supplied physical surface; simply subdividing flat
    triangles would not improve the smooth surface representation. Original
    vertices are retained, and source interpolation weights are returned for
    downstream reference labels. No velocity, pressure or force is modified.
    """
    from scipy import sparse
    if not isinstance(surface_geometry,TwoHalfEllipsoidSurface):
        raise TypeError('Surface refinement currently requires explicit TwoHalfEllipsoidSurface geometry')
    q=np.array(points,dtype=float,copy=True)
    triangles=np.array(faces,dtype=np.int64,copy=True)
    ids=np.unique(triangles)
    if len(ids)!=len(q) or not np.array_equal(ids,np.arange(len(q))):
        raise ValueError('Supply a compact closed surface vertex array')
    _validated_topology(len(q),triangles.shape,triangles.tobytes())
    edges,counts=np.unique(np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    if not np.all(counts==2):
        raise ValueError('Surface adaptation requires a complete closed free surface; open/contact patches need an explicit constrained geometry adapter')
    if np.max(surface_geometry.residual(q))>2e-11:
        raise ValueError('Input surface vertices do not lie on the explicitly supplied physical geometry')
    weights=sparse.eye(len(q),format='csr')
    parents=np.arange(len(triangles),dtype=np.int64)
    history=[]
    for pass_id in range(maximum_passes):
        edges=np.unique(np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
        mid=(q[edges[:,0]]+q[edges[:,1]])/2
        targets=field.evaluate(mid)
        lengths=np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1)
        marked=edges[lengths>targets*(1+2e-12)]
        history.append(dict(pass_number=pass_id,vertices=len(q),triangles=len(triangles),
            split_edges=len(marked),maximum_edge_over_target=float(np.max(lengths/targets))))
        if not len(marked):break
        new_points=surface_geometry.project((q[marked[:,0]]+q[marked[:,1]])/2)
        midpoint={tuple(map(int,e)):len(q)+j for j,e in enumerate(marked)}
        q=np.vstack((q,new_points))
        weights=sparse.vstack((weights,(weights[marked[:,0]]+weights[marked[:,1]])*.5),format='csr')
        out=[];source=[]
        for face,parent in zip(triangles,parents):
            a,b,c=map(int,face)
            ab=midpoint.get(tuple(sorted((a,b))))
            bc=midpoint.get(tuple(sorted((b,c))))
            ca=midpoint.get(tuple(sorted((c,a))))
            count=sum(v is not None for v in (ab,bc,ca))
            if count==0:new=[(a,b,c)]
            elif count==3:new=[(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]
            elif count==1:
                if ab is not None:new=[(a,ab,c),(ab,b,c)]
                elif bc is not None:new=[(b,bc,a),(bc,c,a)]
                else:new=[(c,ca,b),(ca,a,b)]
            else:
                # Rotate to make the unsplit edge (c,a); split corner b first.
                if ab is None:a,b,c,ab,bc,ca=b,c,a,bc,ca,ab
                elif bc is None:a,b,c,ab,bc,ca=c,a,b,ca,ab,bc
                candidates=[[(ab,b,bc),(a,ab,bc),(a,bc,c)],
                            [(ab,b,bc),(a,ab,c),(ab,bc,c)]]
                def score(fs):
                    x=q[np.asarray(fs)];e=x[:,1]-x[:,0];f=x[:,2]-x[:,0]
                    return float(np.min(2*np.sqrt(3)*np.linalg.norm(np.cross(e,f),axis=1)/
                        (np.sum(e*e,axis=1)+np.sum(f*f,axis=1)+np.sum((e-f)**2,axis=1))))
                new=max(candidates,key=score)
            out.extend(new);source.extend([parent]*len(new))
        triangles=np.asarray(out,dtype=np.int64);parents=np.asarray(source,dtype=np.int64)
    else:
        raise ValueError('Surface curvature grading did not reach its edge-size target within maximum_passes')
    triangles,parents,flip_report=_improve_surface_triangles(q,triangles,parents,field)
    edges,counts=np.unique(np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    if not np.all(counts==2):raise AssertionError('Surface refinement introduced a nonconforming edge')
    if len(q)-len(edges)+len(triangles)!=2:raise AssertionError('Surface refinement changed closed-sphere topology')
    if np.max(surface_geometry.residual(q))>2e-11:raise AssertionError('Refined vertices left the supplied physical geometry')
    return q,triangles,weights,parents,dict(surface_refinement=True,
        method='Conforming curvature-sized edge bisection; new nodes projected onto caller-supplied analytic geometry',
        input_vertices=int(weights.shape[1]),output_vertices=len(q),output_triangles=len(triangles),
        native_curvature_field_on_actual_shape=True,original_vertices_preserved=True,
        fitted_shape=False,geometric_smoothing=False,passes=history,
        surface_quality_improvement=flip_report,
        maximum_analytic_geometry_relative_residual=float(np.max(surface_geometry.residual(q))),
        closed_manifold_verified=True)


def _improve_surface_triangles(q,faces,parents,field,*,maximum_sweeps=12):
    """Improve split-triangle shapes by local edge flips; no point smoothing."""
    triangles=np.array(faces,dtype=np.int64,copy=True)
    parents=np.array(parents,dtype=np.int64,copy=True)
    def qualities(f):
        x=q[np.asarray(f)];a=x[:,1]-x[:,0];b=x[:,2]-x[:,0]
        return 2*np.sqrt(3)*np.linalg.norm(np.cross(a,b),axis=1)/(np.sum(a*a,axis=1)+np.sum(b*b,axis=1)+np.sum((a-b)**2,axis=1))
    before=float(qualities(triangles).min());total=0
    for _ in range(maximum_sweeps):
        owners=defaultdict(list)
        for i,(a,b,c) in enumerate(triangles):
            for v,w,opposite in [(a,b,c),(b,c,a),(c,a,b)]:
                owners[tuple(sorted((int(v),int(w))))].append((i,int(v),int(w),int(opposite)))
        touched=set();flips=0
        for edge,adjacent in sorted(owners.items()):
            if len(adjacent)!=2:raise ValueError('Nonclosed surface during quality improvement')
            (i,a,b,c),(j,aa,bb,d)=adjacent
            if i in touched or j in touched or len({a,b,c,d})!=4:continue
            if (a,b)!=(bb,aa):raise ValueError('Inconsistent surface orientation')
            if tuple(sorted((c,d))) in owners:continue
            old=triangles[[i,j]];new=np.array([(c,a,d),(c,d,b)],dtype=np.int64)
            qo=float(qualities(old).min());qn=float(qualities(new).min())
            if qn<=qo+1e-8:continue
            if np.linalg.norm(q[c]-q[d])>float(field.evaluate((q[c]+q[d])/2)[0])*(1+2e-12):continue
            xo=q[old];xn=q[new]
            normal=np.cross(xo[:,1]-xo[:,0],xo[:,2]-xo[:,0]).sum(axis=0)
            if np.any(np.cross(xn[:,1]-xn[:,0],xn[:,2]-xn[:,0])@normal<=0):continue
            triangles[i],triangles[j]=new
            parent=parents[i] if parents[i]==parents[j] else -1
            parents[i]=parents[j]=parent
            touched.update((i,j));flips+=1
        total+=flips
        if not flips:break
    return triangles,parents,dict(edge_flips=total,vertex_coordinates_changed=False,
        minimum_triangle_mean_ratio_before=before,
        minimum_triangle_mean_ratio_after=float(qualities(triangles).min()),
        unique_original_face_parent_not_available_for_flipped_patches=True)


def _improve_initial_interior(points,cells,faces,*,target=.60,maximum_repairs=1000):
    """Optimize interior stars before fields exist, keeping the surface fixed.

    This targets the actual tetrahedral mean ratio rather than a different
    package-specific quality measure. All incident cells must stay positive.
    It does not repair or transfer an evolved fluid state.
    """
    from scipy.optimize import minimize
    q=np.array(points,dtype=float,copy=True)
    cells=np.asarray(cells,dtype=np.int64)
    boundary=np.unique(faces);fixed=set(map(int,boundary))
    original_boundary=q[boundary].copy();before=float(mean_ratio(q,cells).min())
    changes=[]
    for iteration in range(maximum_repairs):
        all_quality=mean_ratio(q,cells);worst=int(np.argmin(all_quality))
        if all_quality[worst]>=target:break
        best=None
        for vertex in cells[worst]:
            vertex=int(vertex)
            if vertex in fixed:continue
            ids=np.flatnonzero(np.any(cells==vertex,axis=1));star=cells[ids]
            position=np.argmax(star==vertex,axis=1);rows=np.arange(len(star))
            origin=q[vertex].copy();neighbors=np.unique(star)
            length=float(np.max(np.linalg.norm(q[neighbors]-origin,axis=1)))
            local=(q[star]-origin)/length
            a,b,c=local[:,1]-local[:,0],local[:,2]-local[:,0],local[:,3]-local[:,0]
            V=np.einsum('ei,ei->e',a,np.cross(b,c))/6
            derivatives=np.stack((-(np.cross(b,c)+np.cross(c,a)+np.cross(a,b)),
                np.cross(b,c),np.cross(c,a),np.cross(a,b)),axis=1)/6
            dV=derivatives[rows,position];others=local.sum(axis=1)-local[rows,position]
            def evaluate(delta):
                x=local.copy();x[rows,position]=delta
                volume=V+dV@delta
                safe=np.maximum(volume,np.finfo(float).tiny**.25)
                edge2=sum(np.sum((x[:,i]-x[:,j])**2,axis=1) for i,j in EDGE_LOCAL)
                qual=12*(3*safe)**(2/3)/edge2
                derivative=qual[:,None]*((2/3)*dV/safe[:,None]-(6*delta[None,:]-2*others)/edge2[:,None])
                return qual,derivative,volume
            def constraint(z):
                qual,_,volume=evaluate(z[:3])
                return np.r_[qual-z[3],volume/V-1e-12]
            def jac(z):
                _,derivative,_=evaluate(z[:3])
                return np.vstack((np.c_[derivative,-np.ones(len(star))],np.c_[dV/V[:,None],np.zeros(len(star))]))
            answer=minimize(lambda z:-z[3],np.r_[np.zeros(3),all_quality[ids].min()],
                jac=lambda z:np.array([0.,0.,0.,-1.]),method='SLSQP',bounds=[(None,None)]*3+[(0.,1.)],
                constraints=[dict(type='ineq',fun=constraint,jac=jac)],
                options=dict(maxiter=100,ftol=1e-11,disp=False))
            point=origin+length*answer.x[:3]
            trial=q[star].copy();trial[rows,position]=point
            vv=np.einsum('ei,ei->e',trial[:,1]-trial[:,0],np.cross(trial[:,2]-trial[:,0],trial[:,3]-trial[:,0]))/6
            edge2=sum(np.sum((trial[:,i]-trial[:,j])**2,axis=1) for i,j in EDGE_LOCAL)
            qq=12*(3*abs(vv))**(2/3)/edge2
            improvement=float(qq.min()-all_quality[ids].min())
            if (np.isfinite(point).all() and np.all(vv>1e-30) and improvement>1e-7
                    and (best is None or float(qq.min())>best[0])):
                best=(float(qq.min()),vertex,point,improvement)
        flip=_initial_quality_flip(q,cells,worst,all_quality)
        if flip is not None and (best is None or flip[0]>best[0]+1e-7):
            _,remove,add,kind=flip
            keep=np.ones(len(cells),dtype=bool);keep[remove]=False
            cells=np.vstack((cells[keep],add))
            changes.append(dict(kind=kind,removed_cells=len(remove),new_cells=len(add)))
        elif best is not None:
            _,vertex,point,improvement=best;q[vertex]=point
            changes.append(dict(kind='interior_vertex',vertex=vertex,star_minimum_quality_improvement=improvement))
        else:break
    if not np.array_equal(q[boundary],original_boundary):raise AssertionError('Initial interior optimization moved the surface')
    return q,cells,dict(method='Interior vertex star max-min optimization and boundary-preserving local tetrahedron flips, before fluid fields',
        repairs=len(changes),quality_before=before,quality_after=float(mean_ratio(q,cells).min()),
        target=target,maximum_repairs=maximum_repairs,boundary_coordinates_byte_equal=True,
        force_law_changed=False,fluid_state_transferred=False,events=changes)


def _initial_quality_flip(q,cells,worst,qualities):
    """Enumerate local face/edge flips; require identical oriented cavity."""
    best=None
    def consider(remove,new,kind):
        nonlocal best
        old=cells[remove];new=np.asarray(new,dtype=np.int64)
        if any(len(set(map(int,t)))!=4 for t in new):return
        if len({tuple(sorted(t)) for t in new})!=len(new):return
        V=signed_volumes(q,new);negative=V<0
        new[negative,:2]=new[negative,:2][:,::-1];V=abs(V)
        if np.any(V<=1e-30):return
        if _cavity_boundary(old)!=_cavity_boundary(new):return
        oldV=float(signed_volumes(q,old).sum())
        if abs(float(V.sum())-oldV)>5e-12*oldV:return
        score=float(mean_ratio(q,new).min())
        if score<=float(qualities[remove].min())+1e-6:return
        if best is None or score>best[0]:best=(score,np.array(remove,dtype=int),new,kind)
    tet=cells[worst]
    for local in FACE_LOCAL:
        face=tet[list(local)]
        remove=np.flatnonzero(np.sum(np.isin(cells,face),axis=1)==3)
        if len(remove)!=2:continue
        extra=[int(next(v for v in cell if v not in face)) for cell in cells[remove]]
        a,b,c=map(int,face);v,w=extra
        consider(remove,[(v,w,a,b),(v,w,b,c),(v,w,c,a)],'2_to_3')
    for ia,ib in EDGE_LOCAL:
        a,b=map(int,tet[[ia,ib]])
        remove=np.flatnonzero(np.any(cells==a,axis=1)&np.any(cells==b,axis=1))
        if not 3<=len(remove)<=8:continue
        graph=defaultdict(list)
        for cell in cells[remove]:
            u,v=map(int,[x for x in cell if x!=a and x!=b]);graph[u].append(v);graph[v].append(u)
        if len(graph)!=len(remove) or any(len(set(v))!=2 for v in graph.values()):continue
        start=min(graph);ring=[start];previous=None;current=start
        for _ in range(len(graph)-1):
            choices=[v for v in sorted(graph[current]) if v!=previous]
            nxt=choices[0]
            if nxt in ring:break
            ring.append(nxt);previous,current=current,nxt
        if len(ring)!=len(graph) or start not in graph[ring[-1]]:continue
        for shift in range(len(ring)):
            cycle=ring[shift:]+ring[:shift];new=[]
            for j in range(1,len(cycle)-1):
                triangle=(cycle[0],cycle[j],cycle[j+1])
                new.extend([(*triangle,a),(*triangle,b)])
            consider(remove,new,f'{len(remove)}_to_{len(new)}')
    return best


@dataclass(frozen=True)
class InitialCurvatureMesh:
    """Owned mesh and boundary mappings; removed interior nodes map to -1."""
    points: np.ndarray
    tets: np.ndarray
    boundary_faces: np.ndarray
    free_faces: np.ndarray
    boundary_face_tags: np.ndarray | None
    free_face_tags: np.ndarray | None
    old_boundary_to_new: np.ndarray
    source_boundary_ids: np.ndarray
    boundary_vertex_ids: np.ndarray
    sizing_field: Any
    report: dict
    mesher_log: tuple[str, ...]
    boundary_source_weights: Any = None
    boundary_parent_faces: Any = None


class InitialMeshQualityError(ValueError):
    """Meshing completed, but the candidate is inadmissible for solver startup."""
    def __init__(self, candidate):
        self.candidate = candidate
        self.report = candidate.report
        super().__init__(f'Initial mesh minimum mean ratio '
            f'{candidate.report["minimum_mean_ratio"]:.16g} is below the unchanged '
            f'{INITIAL_MINIMUM_MEAN_RATIO} gate; no solver state was initialized')


def _boundary_reference_weights(old_q,old_faces,new_q,new_boundary,geometry):
    """Interpolate reference labels in the supplied shape's angular coordinates.

    This map is for a fresh solver's reference mesh labels, not a remap of an
    evolved velocity, pressure or physical state. No surface shape is fitted.
    """
    from scipy import sparse
    from scipy.spatial import cKDTree
    def direction(points):
        x=(points-np.asarray(geometry.center_m))@np.asarray(geometry.rotation)
        axial=np.where(x[:,2]>=0,geometry.upper_axis_m,geometry.lower_axis_m)
        x=x/np.column_stack((np.full(len(x),geometry.transverse_axes_m[0]),
                             np.full(len(x),geometry.transverse_axes_m[1]),axial))
        return x/np.linalg.norm(x,axis=1)[:,None]
    old_dirs=np.zeros_like(old_q);source_boundary=np.unique(old_faces)
    old_dirs[source_boundary]=direction(old_q[source_boundary])
    query=direction(new_q[new_boundary])
    inverse=np.linalg.inv(np.transpose(old_dirs[old_faces],(0,2,1)))
    centers=old_dirs[old_faces].mean(axis=1);centers/=np.linalg.norm(centers,axis=1)[:,None]
    near=cKDTree(centers).query(query,k=min(16,len(old_faces)))[1]
    co=np.einsum('pkij,pj->pki',inverse[near],query)
    co/=co.sum(axis=2,keepdims=True)
    scores=co.min(axis=2);choice=scores.argmax(axis=1);ids=np.arange(len(query))
    chosen=near[ids,choice];bary=co[ids,choice]
    for i in np.flatnonzero(scores[ids,choice]<-2e-12):
        candidates=np.einsum('fij,j->fi',inverse,query[i]);candidates/=candidates.sum(axis=1,keepdims=True)
        j=int(candidates.min(axis=1).argmax());chosen[i]=j;bary[i]=candidates[j]
    if bary.min()<-2e-12 or not np.isfinite(bary).all():
        raise ValueError('New boundary reference labels could not be located in the supplied initial geometry')
    return sparse.csr_matrix((bary.ravel(),
        (np.repeat(new_boundary,3),old_faces[chosen].ravel())),shape=(len(new_q),len(old_q)))


def _refine_analytic_initial_mesh(q,cells,boundary,free,policy,field,geometry,
        btags,ftags,protected_edges,protected_vertices,local_gap_m,initial_volume_m3,verbose):
    """Curvature-sized analytic free surface AND volume; all code is local."""
    gmsh = _load_gmsh()
    if not isinstance(geometry,TwoHalfEllipsoidSurface):
        raise TypeError('Closed surface refinement requires explicit TwoHalfEllipsoidSurface geometry')
    if face_set(free)!=face_set(boundary):
        raise ValueError('This analytic adapter supports a complete closed free surface, not a wall/contact patch')
    if ((protected_edges is not None and np.asarray(protected_edges).size)
            or (protected_vertices is not None and np.asarray(protected_vertices).size)
            or local_gap_m is not None
            or (btags is not None and len(np.unique(btags))!=1)
            or (ftags is not None and len(np.unique(ftags))!=1)):
        raise ValueError('Contact/gap/multiple-tag geometry requires an explicit constrained surface adapter')
    old_boundary=np.unique(boundary)
    if float(geometry.residual(q[old_boundary]).max())>2e-11:
        raise ValueError('Input vertices do not match the explicitly supplied analytic initial shape')
    if initial_volume_m3 is not None and (not np.isscalar(initial_volume_m3)
            or not np.isfinite(initial_volume_m3) or initial_volume_m3<=0):
        raise ValueError('Positive finite explicitly supplied initial volume required')
    calls=0
    def callback(dim,tag,x,y,z,lc):
        nonlocal calls
        calls+=1
        value=float(field.evaluate([x,y,z])[0])
        if not np.isfinite(value) or value<=0:raise ValueError('Nonpositive curvature mesh size')
        return value
    started=time.perf_counter()
    with _MESHER_LOCK:
        if gmsh.isInitialized():raise RuntimeError('Refusing to replace a caller-owned active Gmsh session')
        gmsh.initialize();gmsh.logger.start()
        try:
            gmsh.option.setNumber('General.Terminal',int(bool(verbose)))
            gmsh.option.setNumber('General.NumThreads',1)
            gmsh.model.add('explicit_initial_curvature_surface_and_volume')
            up=gmsh.model.occ.addSphere(0,0,0,1,angle1=0,angle2=np.pi/2)
            lo=gmsh.model.occ.addSphere(0,0,0,1,angle1=-np.pi/2,angle2=0)
            gmsh.model.occ.dilate([(3,up)],0,0,0,*geometry.transverse_axes_m,geometry.upper_axis_m)
            gmsh.model.occ.dilate([(3,lo)],0,0,0,*geometry.transverse_axes_m,geometry.lower_axis_m)
            domains,_=gmsh.model.occ.fuse([(3,up)],[(3,lo)])
            transform=np.eye(4);transform[:3,:3]=np.asarray(geometry.rotation);transform[:3,3]=np.asarray(geometry.center_m)
            gmsh.model.occ.affineTransform(domains,transform.ravel().tolist())
            gmsh.model.occ.synchronize()
            for name,value in [('Mesh.MeshSizeFromPoints',0),('Mesh.MeshSizeFromCurvature',0),
                    ('Mesh.MeshSizeExtendFromBoundary',0),('Mesh.MeshSizeMin',policy.minimum_size_m),
                    ('Mesh.MeshSizeMax',policy.maximum_size_m),('Mesh.Algorithm',6),
                    ('Mesh.Algorithm3D',1),('Mesh.Optimize',1),('Mesh.OptimizeThreshold',.7)]:
                gmsh.option.setNumber(name,value)
            gmsh.model.mesh.setSizeCallback(callback)
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.optimize('Netgen',force=True,niter=20,dimTags=domains)
            gmsh.model.mesh.optimize('Relocate3D',force=True,niter=100,dimTags=domains)
            tags,xyz,_=gmsh.model.mesh.getNodes();order=np.argsort(tags)
            tags=np.asarray(tags)[order];points=np.asarray(xyz).reshape(-1,3)[order]
            tag_to_id={int(tag):i for i,tag in enumerate(tags)}
            kinds,_,connectivity=gmsh.model.mesh.getElements(3)
            if list(kinds)!=[4]:raise ValueError('Expected affine P1 tetrahedra')
            tnew=np.array([tag_to_id[int(tag)] for tag in connectivity[0]],dtype=np.int64).reshape(-1,4)
            negative=signed_volumes(points,tnew)<0;tnew[negative,:2]=tnew[negative,:2][:,::-1]
            fnew=extracted_boundary(tnew)
            log=tuple(gmsh.logger.get())
        finally:gmsh.logger.stop();gmsh.finalize()
    bdnew=np.unique(fnew)
    analytic_residual=float(geometry.residual(points[bdnew]).max())
    if analytic_residual>2e-10:raise ValueError('Generated surface left the supplied analytic initial geometry')
    weights=_boundary_reference_weights(q,boundary,points,bdnew,geometry)
    volume_before=float(signed_volumes(points,tnew).sum())
    factor=1. if initial_volume_m3 is None else float((initial_volume_m3/volume_before)**(1/3))
    points=points*factor
    points,tnew,optimization=_improve_initial_interior(points,tnew,fnew)
    validate_mesh(points,tnew,fnew)
    assessment=assess(points,tnew,fnew)
    new_field=build_curvature_field(points,fnew,policy)
    minimum=float(mean_ratio(points,tnew).min())
    mapping=np.full(len(q),-1,dtype=np.int64)
    lookup={p.tobytes():int(i) for i,p in zip(bdnew,points[bdnew])}
    for i in old_boundary:mapping[i]=lookup.get(q[i].tobytes(),-1)
    report=dict(status='INITIAL_CURVATURE_MESH_READY' if minimum>=INITIAL_MINIMUM_MEAN_RATIO else 'REJECTED_INITIAL_MESH_QUALITY',
        stage='Actual physical t=0 analytic shape, before fluid fields/matrices',time_s=0.,restart=False,
        input_geometry_sha256=dict(points=_digest(q),tets=_digest(cells),boundary_faces=_digest(boundary),free_faces=_digest(free)),
        output_geometry_sha256=dict(points=_digest(points),tets=_digest(tnew),boundary_faces=_digest(fnew)),
        input_nodes=len(q),output_nodes=len(points),output_tetrahedra=len(tnew),node_count_fixed=False,
        input_surface_triangles=len(boundary),output_surface_triangles=len(fnew),
        minimum_mean_ratio=minimum,initial_quality_gate=INITIAL_MINIMUM_MEAN_RATIO,
        curvature_recomputed_on_supplied_initial_shape=True,surface_refinement=True,interior_remeshing=True,
        surface_coordinates_and_ordered_faces_preserved=False,
        surface_adaptation=dict(method='Curvature-sized Gmsh mesh on explicitly supplied analytic two-half-ellipsoid surface',
            shape_fitted=False,original_surface_triangles_frozen=False,
            native_curvature_sizing_field=field.report,
            maximum_analytic_geometry_relative_residual_before_volume_convention=analytic_residual,
            once_only_initial_volume_scale=factor,caller_supplied_initial_volume_m3=initial_volume_m3,
            polygon_volume_before_scale_m3=volume_before,output_volume_m3=assessment['volume_m3'],
            normalization_stage='Initial geometry only, before fields; no dynamic volume projection',
            old_reference_labels_interpolated=True,evolved_state_transferred=False),
        field=new_field.report,mesher=dict(gmsh_version=gmsh.__version__,callback_calls=calls,
            mesh=assessment,initial_interior_quality_optimization=optimization),
        fluid_state_initialized=False,fluid_state_transferred=False,force_law_changed=False,
        adaptive_tolerances_changed=False,elapsed_s=time.perf_counter()-started,
        source_sha256={str(Path(__file__).resolve()):sha256(Path(__file__).read_bytes()).hexdigest()},
        qualification='Surface and interior initial mesh only. Nodal native Heron forces change with the discretization; their formula is unchanged. No transient validation or20ms completion claimed.')
    candidate=InitialCurvatureMesh(_array(points),_array(tnew,np.int64),_array(fnew,np.int64),_array(fnew,np.int64),
        None if btags is None else _array(np.full(len(fnew),btags[0],dtype=btags.dtype)),
        None if ftags is None else _array(np.full(len(fnew),ftags[0],dtype=ftags.dtype)),
        _array(mapping,np.int64),_array(old_boundary,np.int64),_array(bdnew,np.int64),new_field,report,log,
        weights,_array(np.full(len(fnew),-1,dtype=np.int64)))
    if minimum<INITIAL_MINIMUM_MEAN_RATIO:raise InitialMeshQualityError(candidate)
    return candidate


def refine_initial_mesh(points, tets, boundary_faces, *, free_faces,
                        policy: GradingPolicy, time_s: float, restart=False,
                        boundary_face_tags=None, free_face_tags=None,
                        protected_edges=None, protected_vertices=None,
                        feature_size_m=None, local_gap_m=None, verbose=False,
                        refine_surface=False, surface_geometry=None,
                        initial_volume_m3=None) -> InitialCurvatureMesh:
    """Recompute curvature sizing and mesh the supplied physical shape at t=0.

    ``boundary_faces`` is the complete closed tetrahedral boundary, including
    walls/contact regions when present. ``free_faces`` is an explicit oriented
    subset used for native curvature sizing. Optional face tags, protected
    features and gap data have the same meaning as ``build_curvature_field``.
    Open/feature patches require the existing explicit feature-size controls.

    For a closed smooth droplet, refine_surface=True requires explicit
    TwoHalfEllipsoidSurface geometry. It creates a curvature-sized surface and
    volume mesh in this same module; no original surface is frozen in that
    branch. initial_volume_m3 specifies an optional once-only pre-field volume
    convention. No evolved fluid field is transferred.

    All lengths are metres. ``policy`` is required; nothing infers radius,
    case identity, or a target node count. Only fresh startup at exactly zero
    time is allowed. Restarting from an existing fluid state requires a
    separately defined transfer method and is deliberately rejected here.
    """
    if (not np.isscalar(time_s) or isinstance(time_s, (bool, np.bool_))
            or not np.isfinite(time_s) or float(time_s) != 0.):
        raise ValueError('Initial curvature meshing requires actual time_s=0')
    if not isinstance(restart, (bool, np.bool_)) or restart:
        raise ValueError('Initial curvature meshing is for fresh startup, not restart')
    if not isinstance(policy, GradingPolicy):
        raise TypeError('An explicit validated GradingPolicy is required')
    if not isinstance(refine_surface,(bool,np.bool_)):
        raise TypeError('refine_surface must be an explicit boolean')
    if not refine_surface and (surface_geometry is not None or initial_volume_m3 is not None):
        raise ValueError('Surface geometry/volume options require refine_surface=True')
    if current_thread() is not main_thread():
        raise RuntimeError('The retained Gmsh initializer must run on the process main thread')
    q = np.array(points, dtype=float, copy=True, order='C')
    cells = _mesh_indices(tets, 4, 'tets')
    boundary = _mesh_indices(boundary_faces, 3, 'boundary_faces')
    free = _mesh_indices(free_faces, 3, 'free_faces')
    if (boundary.min() < 0 or boundary.max() >= len(q)
            or np.any(np.diff(np.sort(boundary, axis=1), axis=1) == 0)):
        raise ValueError('Boundary faces must contain distinct in-range vertices')
    q, cells, boundary = validate_mesh(q, cells, boundary)
    # Match orientation as well as membership: cyclic rotations are equivalent.
    oriented = {tuple(np.roll(face, -int(np.argmin(face)))) for face in boundary}
    outward = {tuple(np.roll(face, -int(np.argmin(face))))
               for face in extracted_boundary(cells)}
    if oriented != outward:
        raise ValueError('Complete boundary faces must follow the outward tetrahedral orientation')
    if len({tuple(sorted(face)) for face in free}) != len(free):
        raise ValueError('Duplicate free-surface faces')
    if any(tuple(np.roll(face, -int(np.argmin(face)))) not in oriented for face in free):
        raise ValueError('free_faces must be an oriented subset of the complete volume boundary')
    btags = _tags(boundary_face_tags, len(boundary), 'boundary_face_tags')
    ftags = _tags(free_face_tags, len(free), 'free_face_tags')
    # No saved reference field is loaded. Sizing uses these actual q coordinates.
    field = build_curvature_field(q, free, policy, face_tags=ftags,
        protected_edges=protected_edges, protected_vertices=protected_vertices,
        feature_size_m=feature_size_m, local_gap_m=local_gap_m)
    if refine_surface:
        return _refine_analytic_initial_mesh(q,cells,boundary,free,policy,field,
            surface_geometry,btags,ftags,protected_edges,protected_vertices,local_gap_m,
            initial_volume_m3,verbose)
    with _MESHER_LOCK:
        gmsh = _load_gmsh()
        if gmsh.isInitialized():
            raise RuntimeError('Refusing to finalize a caller-owned active Gmsh session')
        try:
            result = generate_initial_mesh(q, cells, boundary, field, face_tags=btags, verbose=verbose)
        finally:
            # The check above establishes ownership. Also clean up if the
            # retained mesher raises before reaching its own cleanup block.
            if gmsh.isInitialized():
                gmsh.finalize()
    qnew, tnew, fnew = (result[key] for key in ('q_reference', 'tets', 'faces'))
    validate_mesh(qnew, tnew, fnew)
    mapping = np.asarray(result['old_boundary_to_new'])
    bd = np.unique(boundary)
    if (not np.array_equal(qnew[mapping[bd]], q[bd])
            or not np.array_equal(fnew, mapping[boundary])):
        raise AssertionError('Initial meshing changed the physical boundary')
    if btags is not None and not np.array_equal(result['boundary_face_tags'], btags):
        raise AssertionError('Initial meshing changed caller boundary labels')
    minimum = float(mean_ratio(qnew, tnew).min())
    report = dict(status='INITIAL_CURVATURE_MESH_READY' if minimum >= INITIAL_MINIMUM_MEAN_RATIO
                       else 'REJECTED_INITIAL_MESH_QUALITY',
        stage='Actual physical t=0 shape, before fluid-field or matrix initialization',
        time_s=0., restart=False, geometry_units='metres',
        input_geometry_sha256=dict(points=_digest(q), tets=_digest(cells), boundary_faces=_digest(boundary), free_faces=_digest(free)),
        output_geometry_sha256=dict(points=_digest(qnew), tets=_digest(tnew), boundary_faces=_digest(fnew)),
        input_nodes=len(q), output_nodes=len(qnew), output_tetrahedra=len(tnew),
        node_count_fixed=False, minimum_mean_ratio=minimum,
        initial_quality_gate=INITIAL_MINIMUM_MEAN_RATIO,
        curvature_recomputed_on_supplied_initial_shape=True,
        surface_coordinates_and_ordered_faces_preserved=True,
        surface_refinement=False, interior_remeshing=True,
        fluid_state_transferred=False, fluid_state_initialized=False,
        force_law_changed=False, adaptive_tolerances_changed=False,
        field=field.report, mesher=result['report'],
        source_sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__).resolve(), Path(build_curvature_field.__code__.co_filename).resolve(),
            Path(generate_initial_mesh.__code__.co_filename).resolve())},
        qualification='Initial mesh geometry/quality only; no transient accuracy, stability, '
            'conservation, five-case migration or20ms completion is established.')
    candidate = InitialCurvatureMesh(_array(qnew), _array(tnew, np.int64),
        _array(fnew, np.int64), _array(mapping[free], np.int64),
        None if btags is None else _array(btags), None if ftags is None else _array(ftags),
        _array(mapping, np.int64), _array(bd, np.int64), _array(mapping[bd], np.int64),
        field, report, tuple(result['gmsh_log']))
    if minimum < INITIAL_MINIMUM_MEAN_RATIO:
        raise InitialMeshQualityError(candidate)
    return candidate


@dataclass(frozen=True)
class InitializedSolver:
    mesh: InitialCurvatureMesh
    state: Any
    backend: Any


def initialize_solver(points, tets, boundary_faces, *,
                      initialize_state: Callable[[InitialCurvatureMesh], Any],
                      make_backend: Callable[[InitialCurvatureMesh], Any],
                      **meshing_options) -> InitializedSolver:
    """Solver startup call: mesh first, initialize new fields, build backend.

    Factories must use the returned mesh and the caller's existing physical
    initialization/backend. No zero-flow, bubble formulation, material law,
    timestep or tolerance is selected here. Existing interior-node histories
    must never be reused. Failed meshing prevents both factories from running.
    """
    if not callable(initialize_state) or not callable(make_backend):
        raise TypeError('Explicit state and backend factories are required')
    mesh = refine_initial_mesh(points, tets, boundary_faces, **meshing_options)
    state = initialize_state(mesh)
    if (not np.isscalar(state.time) or not np.isfinite(state.time) or state.time != 0.
            or not np.array_equal(np.asarray(state.q), mesh.points)):
        raise ValueError('Initialize the fluid state at time0 on the returned physical mesh')
    backend = make_backend(mesh)
    return InitializedSolver(mesh, state, backend)


def demo_geometry():
    """Generate a closed ellipsoid and positive star tetrahedra; no data file."""
    golden=(1+np.sqrt(5))/2
    q=np.array([(0,a,b*golden) for a in (-1,1) for b in (-1,1)]
        +[(a,b*golden,0) for a in (-1,1) for b in (-1,1)]
        +[(b*golden,0,a) for a in (-1,1) for b in (-1,1)],float)
    q/=np.linalg.norm(q,axis=1)[:,None]
    faces=ConvexHull(q).simplices.copy()
    for face in faces:
        if np.dot(np.cross(q[face[1]]-q[face[0]],q[face[2]]-q[face[0]]),q[face].mean(axis=0))<0:
            face[1],face[2]=face[2],face[1]
    for _ in range(3):
        vertices=q.tolist();cache={};refined=[]
        def midpoint(a,b):
            key=tuple(sorted((int(a),int(b))))
            if key not in cache:
                point=q[a]+q[b];point/=np.linalg.norm(point)
                cache[key]=len(vertices);vertices.append(point.tolist())
            return cache[key]
        for a,b,c in faces:
            ab,bc,ca=midpoint(a,b),midpoint(b,c),midpoint(c,a)
            refined.extend([(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)])
        q=np.asarray(vertices);faces=np.asarray(refined,dtype=int)
    # An explicit geometry demonstration, not an inferred physical initializer.
    q*=.001*np.array([1.5**(-1/3),1.5**(-1/3),1.5**(2/3)])
    center=len(q);q=np.vstack((q,np.zeros((1,3))))
    tets=np.column_stack((faces,np.full(len(faces),center)))
    negative=signed_volumes(q,tets)<0
    tets[negative,:2]=tets[negative,:2][:,::-1]
    validate_mesh(q,tets,faces)
    return q,tets,faces


def _json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)


def _run_cli(args):
    if args.check:
        _load_native()
        _load_gmsh()
        print(json.dumps(dict(status='DEPENDENCIES_AND_NATIVE_APIS_OK',
            versions={n:_distribution_version(n) for n in ['numpy','scipy','gmsh','matplotlib','hyperct','ddgclib']},
            native=native_provenance()),indent=2))
        return
    output = args.output.resolve() if args.output else None
    if output is not None and output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if args.input:
        if args.policy is None:raise ValueError('--input requires explicit --policy JSON sizing controls')
        with np.load(args.input,allow_pickle=False) as data:
            point_key = next((k for k in ('points', 'points_m', 'q', 'q0') if k in data), None)
            tet_key = next((k for k in ('tets', 'tetrahedra') if k in data), None)
            boundary_keys = ('boundary_faces', 'faces')
            if args.closed_free_surface:
                boundary_keys += ('free_surface_triangles',)
            face_key = next((k for k in boundary_keys if k in data), None)
            if None in (point_key, tet_key, face_key):
                raise ValueError('Supply points, tetrahedra and the complete boundary. '
                                 'For a closed droplet pack, use --closed-free-surface.')
            q, t, f = [data[k].copy() for k in (point_key, tet_key, face_key)]
            if 'free_faces' in data:
                free = data['free_faces'].copy()
            elif 'free_surface_triangles' in data:
                free = data['free_surface_triangles'].copy()
            elif args.closed_free_surface:
                free = f.copy()
            else:
                raise ValueError('Supply free_faces in NPZ or select --closed-free-surface')
            actual_time=float(data['time_s']) if 'time_s' in data else 0.
            btags=data['boundary_face_tags'].copy() if 'boundary_face_tags' in data else None
            ftags=data['free_face_tags'].copy() if 'free_face_tags' in data else None
        controls=json.loads(args.policy.read_text())
        policy=GradingPolicy(**controls)
        if args.refine_surface and args.surface_geometry is None:
            raise ValueError('--input --refine-surface requires --surface-geometry JSON; no shape is inferred')
        surface_geometry=None if args.surface_geometry is None else TwoHalfEllipsoidSurface(**json.loads(args.surface_geometry.read_text()))
        if output is None:raise ValueError('--input requires a new --output directory')
    else:
        q,t,f=demo_geometry();free=f.copy();actual_time=0.;btags=ftags=None
        policy=GradingPolicy(5e-5,1.8e-4,1.25e-6,.4,.2)
        surface_geometry=None
        if args.refine_surface:
            transverse=.001*1.5**(-1/3);axial=.001*1.5**(2/3)
            surface_geometry=TwoHalfEllipsoidSurface((0.,0.,0.),(transverse,transverse),axial,axial)
    initial=[v.copy() for v in [q,t,f]]
    started=time.perf_counter()
    mesh=refine_initial_mesh(q,t,f,free_faces=free,policy=policy,time_s=actual_time,
        boundary_face_tags=btags,free_face_tags=ftags,verbose=args.verbose,
        refine_surface=args.refine_surface,surface_geometry=surface_geometry,
        initial_volume_m3=args.initial_volume)
    for before,after in zip(initial,[q,t,f]):
        if not np.array_equal(before,after):raise AssertionError('Mesher mutated caller inputs')
    before=native_vertex_force(q,free,1.29)[0]
    after=native_vertex_force(mesh.points,mesh.free_faces,1.29)[0]
    force_equal=None
    if not args.refine_surface:
        force_equal=np.array_equal(before[mesh.source_boundary_ids],after[mesh.boundary_vertex_ids])
        if not force_equal:raise AssertionError('Native FHeron changed on the preserved physical surface')
    elif not np.isfinite(after).all():
        raise AssertionError('Nonfinite native FHeron on the refined surface')
    volume_change=abs(signed_volumes(mesh.points,mesh.tets).sum()-signed_volumes(q,t).sum())/signed_volumes(q,t).sum()
    if not args.refine_surface and volume_change>5e-12:raise AssertionError('Initial geometry volume mismatch')
    if args.initial_volume is not None and abs(signed_volumes(mesh.points,mesh.tets).sum()/args.initial_volume-1)>5e-12:
        raise AssertionError('Explicit initial volume target mismatch')
    try:refine_initial_mesh(q,t,f,free_faces=free,policy=policy,time_s=.001)
    except ValueError:pass
    else:raise AssertionError('Nonzero time was incorrectly admitted')
    try:refine_initial_mesh(q,t,f,free_faces=free,policy=policy,time_s=0.,restart=True)
    except ValueError:pass
    else:raise AssertionError('Restart was incorrectly admitted')
    report=dict(status='PASS_STANDALONE_INITIAL_MESH',input_nodes=len(q),output_nodes=len(mesh.points),
        tetrahedra=len(mesh.tets),minimum_mean_ratio=mesh.report['minimum_mean_ratio'],
        physical_boundary_preserved=not args.refine_surface,native_FHeron_boundary_byte_equal=force_equal,
        surface_refined=args.refine_surface,native_FHeron_formula_unchanged=True,
        relative_volume_change=float(volume_change),nonzero_time_and_restart_rejected=True,
        private_project_imports=False,hidden_code_archive=False,fluid_time_steps=0,
        elapsed_s=time.perf_counter()-started,native=native_provenance(),mesh=mesh.report,
        qualification='Initial mesh check only. Surface adaptation is explicit and changes the discrete surface and its nodal forces; the native Heron formula is unchanged. This is not a fluid trajectory or validation of all applications.')
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(output/'initial_mesh.npz',points=mesh.points,tets=mesh.tets,
            boundary_faces=mesh.boundary_faces,free_faces=mesh.free_faces,
            old_boundary_to_new=mesh.old_boundary_to_new)
        np.savez_compressed(output/'curvature_sizes.npz',**mesh.sizing_field.arrays)
        (output/'report.json').write_text(json.dumps(report,indent=2,default=_json_default,allow_nan=False)+'\n')
        (output/'mesher.log').write_text('\n'.join(mesh.mesher_log)+'\n')
    print('PASS: standalone initial-curvature meshing')
    print(f'Nodes: {len(q)} -> {len(mesh.points)}; minimum tetrahedron quality: {mesh.report["minimum_mean_ratio"]:.6f}')
    print('Native FHeron formula unchanged; surface refinement '+('enabled' if args.refine_surface else 'disabled')+'; restart/time guards passed.')
    print('No private project functions or additional data files required. No fluid timestep executed.')
    if output:print('Saved results: '+str(output))


if __name__=='__main__':
    try:_run_cli(_CLI_ARGS)
    except Exception as exc:
        print('Initial meshing did not complete: '+str(exc),file=sys.stderr)
        if _CLI_ARGS.debug:raise
        raise SystemExit(1)
