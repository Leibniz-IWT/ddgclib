"""Standalone vectorized FHeron from case175_Fviscous_ddgclib_blend.

Requires only NumPy. Copy this file alongside a caller, or import it as a
normal module; every project-specific helper is included directly below.
No source-tree access, sibling project file, version lock, or runtime loader.

    from force_heron_vectorized import compute_fheron
    force_n = compute_fheron(points_m, triangle_faces, surface_tension_n_m)

points_m: Cartesian coordinates, shape (N, 3), in metres.
triangle_faces: triangle vertex indices, shape (F, 3).
surface_tension_n_m: surface tension in N/m.
compute_fheron returns nodal force in N, shape (N, 3).

The original full-tuple API additionally returns barycentric vertex areas
in m^2 and an equivalent-pressure diagnostic in Pa. Its upward-oriented
area-vector convention affects that diagnostic only. Forces are the
integrated discrete surface-area gradient, without dual-area normalization.
The source's area/cross-product cutoffs of 1e-30 are retained unchanged.
Empty faces return zero force/area and zero equivalent-pressure diagnostic.

The four native functions below are copied unchanged from the reference
mesh_dynamics.py; compute_fheron is only a force-array convenience wrapper.
"""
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

import numpy as np


def triangle_area_vectors(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return one oriented area vector per triangular face."""

    pts = np.asarray(points, dtype=float)
    tri = pts[np.asarray(faces, dtype=int)]
    return 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def vertex_area_vectors(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Accumulate one third of each triangle area vector onto its vertices."""

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    area_vec = np.zeros_like(pts, dtype=float)
    if face_arr.size == 0:
        return area_vec
    vectors = triangle_area_vectors(pts, face_arr)
    flip = vectors[:, 2] < 0.0
    vectors[flip] *= -1.0
    share = vectors / 3.0
    np.add.at(area_vec, face_arr[:, 0], share)
    np.add.at(area_vec, face_arr[:, 1], share)
    np.add.at(area_vec, face_arr[:, 2], share)
    return area_vec


def heron_surface_tension_forces_from_faces(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized ddgclib Heron force on a triangulated free surface.

    This is the indexed-face equivalent of
    ``ddgclib._curvatures_heron.hndA_i``:

    ``F_i^Heron = -gamma * (HN dA)_i``.

    The stable Heron triangle-area expression reduces algebraically to the
    cotangent edge weight used below.  Keeping the array implementation avoids
    rebuilding a HyperCT neighbor graph at every PR35/PR33 nonlinear solve.
    Regression tests compare this function directly with ``hndA_i``.
    """

    pts = np.asarray(points, dtype=float)
    face_arr = np.asarray(faces, dtype=int)
    forces = np.zeros_like(pts, dtype=float)
    areas = np.zeros(pts.shape[0], dtype=float)
    if face_arr.size == 0:
        return forces, areas, 0.0

    ia = face_arr[:, 0]
    ib = face_arr[:, 1]
    ic = face_arr[:, 2]
    a = pts[ia]
    b = pts[ib]
    c = pts[ic]

    def cot_batch(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        cross_norm = np.linalg.norm(np.cross(u, v), axis=1)
        dot = np.einsum("ij,ij->i", u, v)
        return np.divide(dot, cross_norm, out=np.zeros_like(dot), where=cross_norm > 1.0e-30)

    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    valid = tri_area > 1.0e-30
    if not np.any(valid):
        return forces, areas, 0.0
    ia = ia[valid]
    ib = ib[valid]
    ic = ic[valid]
    a = a[valid]
    b = b[valid]
    c = c[valid]
    tri_area = tri_area[valid]

    np.add.at(areas, ia, tri_area / 3.0)
    np.add.at(areas, ib, tri_area / 3.0)
    np.add.at(areas, ic, tri_area / 3.0)

    cot_a = cot_batch(b - a, c - a)
    cot_b = cot_batch(c - b, a - b)
    cot_c = cot_batch(a - c, b - c)
    lap = np.zeros_like(pts, dtype=float)
    np.add.at(lap, ib, cot_a[:, None] * (b - c))
    np.add.at(lap, ic, cot_a[:, None] * (c - b))
    np.add.at(lap, ic, cot_b[:, None] * (c - a))
    np.add.at(lap, ia, cot_b[:, None] * (a - c))
    np.add.at(lap, ia, cot_c[:, None] * (a - b))
    np.add.at(lap, ib, cot_c[:, None] * (b - a))

    forces = -float(surface_tension_n_m) * 0.5 * lap
    area_vec = vertex_area_vectors(pts, face_arr)
    denom = float(np.sum(area_vec * area_vec))
    p_equiv = 0.0 if denom <= 0.0 else -float(np.sum(area_vec * forces) / denom)
    return forces, areas, p_equiv


def cotangent_surface_tension_forces(
    points: np.ndarray,
    faces: np.ndarray,
    surface_tension_n_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Backward-compatible alias for the vectorized Heron force."""

    return heron_surface_tension_forces_from_faces(
        points,
        faces,
        surface_tension_n_m,
    )


def compute_fheron(points_m, triangle_faces, surface_tension_n_m):
    """Return only the original vectorized nodal FHeron array, in newtons."""
    return heron_surface_tension_forces_from_faces(
        points_m, triangle_faces, surface_tension_n_m
    )[0]


__all__ = [
    "compute_fheron",
    "heron_surface_tension_forces_from_faces",
    "cotangent_surface_tension_forces",
    "triangle_area_vectors",
    "vertex_area_vectors",
]
