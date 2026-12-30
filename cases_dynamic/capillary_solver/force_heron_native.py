"""Evaluate ddgclib's surface force API on the supplied surface mesh.

Install ddgclib and HyperCT in the Python environment used to run the case.
Run metadata records the actual library source paths and file hashes.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import inspect
from pathlib import Path

from ddgclib.operators.surface_tension import surface_tension_force
from hyperct._vertex import VertexCube
import numpy as np


@dataclass(frozen=True)
class SurfaceStar:
    center: int
    vertices: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    edge_opposites: tuple[tuple[int, tuple[int, ...]], ...]


@lru_cache(maxsize=16)
def _surface_stars(shape, face_bytes):
    """Cache face incidence while rebuilding the vertex coordinates each call."""
    faces = np.frombuffer(face_bytes, dtype=np.int64).reshape(shape)
    incidence = {}
    triangles = set()
    incident_faces = {int(i): [] for i in np.unique(faces)}
    for face in faces:
        vertices = tuple(map(int, face))
        key = tuple(sorted(vertices))
        if key in triangles:
            raise ValueError('Duplicate free-surface triangle')
        triangles.add(key)
        for i in vertices:
            incident_faces[i].append(vertices)
        for j in range(3):
            edge = tuple(sorted((vertices[j], vertices[(j+1) % 3])))
            incidence.setdefault(edge, []).append(vertices[(j+2) % 3])
    if any(len(opposite) > 2 for opposite in incidence.values()):
        raise ValueError('A surface edge has more than two incident triangles')

    stars = []
    for i, star_faces in incident_faces.items():
        vertices = tuple(dict.fromkeys(k for face in star_faces for k in face))
        edges = tuple(dict.fromkeys(tuple(sorted((face[j], face[(j+1) % 3])))
                                    for face in star_faces for j in range(3)))
        opposites = tuple((b if i == a else a, tuple(neighbors))
                          for (a, b), neighbors in incidence.items() if i in (a, b))
        stars.append(SurfaceStar(i, vertices, edges, opposites))
    return tuple(stars)


def native_vertex_force(points, faces, gamma):
    """Return each native force on its current HyperCT surface vertex."""
    points = np.asarray(points, dtype=float)
    faces = np.asarray(faces)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Finite (N, 3) Cartesian coordinates are required')
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError('Integer (F, 3) surface triangles are required')
    if np.any(faces < 0) or np.any(faces >= len(points)):
        raise ValueError('A surface triangle index is outside the point array')
    if np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
        raise ValueError('Each surface triangle must contain three distinct vertices')
    if np.ndim(gamma) != 0 or not np.isfinite(gamma):
        raise ValueError('A finite signed surface tension coefficient is required')
    gamma = float(gamma)
    stars = _surface_stars(faces.shape, np.asarray(faces, dtype=np.int64).tobytes())
    force = np.zeros_like(points)
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        for star in stars:
            vertices = {i: VertexCube(tuple(float(x) for x in points[i]), index=i, dtype=np.float64)
                        for i in star.vertices}
            for i, j in star.edges:
                vertices[i].connect(vertices[j])
            center = vertices[star.center]
            for j, opposite in star.edge_opposites:
                if center.nn.intersection(vertices[j].nn) != {vertices[k] for k in opposite}:
                    raise ValueError(f'Native neighbors differ from the supplied faces at edge {(star.center, j)}')
            value = np.asarray(surface_tension_force(center, gamma=gamma, dim=3), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise FloatingPointError('Native ddgclib returned an invalid nodal force')
            force[star.center] = value
    return force


def provenance():
    sources = {}
    operators = [surface_tension_force, VertexCube]
    curvature = surface_tension_force.__globals__.get('hndA_i')
    if curvature is not None:
        operators.append(curvature)
    for operator in operators:
        source = Path(inspect.getfile(operator)).resolve()
        sources[operator.__module__] = dict(
            path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return dict(
        surface_force_API='ddgclib.operators.surface_tension.surface_tension_force',
        vertex_type='hyperct._vertex.VertexCube',
        sources=sources,
        input_strategy='HyperCT vertices built from the current coordinates and incident faces of each surface node',
        signed_surface_tension_passed_directly=True,
    )
