"""Meniscus meshes for the slit (2D chain) and the tube (3D triangulated disk).

Both builders return the liquid-gas interface only; the liquid column
below it is represented by its volume (reduced column model).  Contact
vertices are the chain ends (2D) or the outer hex ring (3D), which lie
exactly on the wall.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import Delaunay

__all__ = [
    "cap_sag", "arc_sag", "cap_mean_offset", "arc_mean_offset",
    "chain_mesh_2d", "disk_mesh_3d", "hyperct_surface_complex",
]


# ---------------------------------------------------------------------------
# Spherical cap / circular arc geometry (contact angle theta through liquid)
# ---------------------------------------------------------------------------
def cap_sag(r: np.ndarray, R: float, theta: float) -> np.ndarray:
    """Height of a spherical-cap meniscus *below* the contact line at
    radius ``r`` in a tube of radius ``R`` (concave for ``theta < pi/2``)."""
    c = math.cos(theta)
    if abs(c) < 1e-14:
        return np.zeros_like(np.asarray(r, float))
    Rc = R / c
    s = np.sign(c)
    return s * (np.sqrt(Rc * Rc - np.asarray(r, float) ** 2) - abs(Rc) * math.sin(theta))


def arc_sag(x: np.ndarray, a: float, theta: float) -> np.ndarray:
    """2D analogue of :func:`cap_sag` for a slit of half-width ``a``."""
    return cap_sag(x, a, theta)


def cap_mean_offset(R: float, theta: float) -> float:
    """``h_cl - h_mean`` for a spherical cap in a tube: the cap void volume
    divided by the cross-section, ``V_cap / (pi R^2)`` (positive for a
    concave meniscus)."""
    c = math.cos(theta)
    if abs(c) < 1e-14:
        return 0.0
    Rc = abs(R / c)
    d = Rc * (1.0 - math.sin(theta))           # cap depth
    V = math.pi * d * d * (3.0 * Rc - d) / 3.0
    return math.copysign(V / (math.pi * R * R), c)


def arc_mean_offset(a: float, theta: float) -> float:
    """2D analogue: circular-segment area over the slit width ``2a``."""
    c = math.cos(theta)
    if abs(c) < 1e-14:
        return 0.0
    Rc = abs(a / c)
    phi = math.pi / 2.0 - theta                # half opening angle
    A = Rc * Rc * (phi - math.sin(phi) * math.cos(phi))
    return math.copysign(A / (2.0 * a), c)


# ---------------------------------------------------------------------------
# 2D chain in a slit
# ---------------------------------------------------------------------------
def chain_mesh_2d(a: float, n_seg: int, theta: float, z_cl: float = 0.0,
                  ) -> tuple[np.ndarray, list[int], list[int]]:
    """Polyline meniscus across the slit ``x in [-a, a]``.

    Returns ``(points (n,3), chain, contact)`` with ``chain`` the vertex
    order from the left wall to the right wall and ``contact`` the two end
    indices.  Vertices are spread uniformly in arc length.
    """
    if abs(math.cos(theta)) < 1e-14:
        x = np.linspace(-a, a, n_seg + 1)
    else:
        Rc = abs(a / math.cos(theta))
        phi = math.pi / 2.0 - theta
        ang = np.linspace(-phi, phi, n_seg + 1)
        x = Rc * np.sin(ang)
        x[0], x[-1] = -a, a
    z = z_cl - arc_sag(x, a, theta)
    P = np.zeros((n_seg + 1, 3))
    P[:, 0], P[:, 1] = x, z
    chain = list(range(n_seg + 1))
    return P, chain, [0, n_seg]


# ---------------------------------------------------------------------------
# 3D triangulated disk in a tube (hex rings + Delaunay)
# ---------------------------------------------------------------------------
def _ring_radii(R: float, n_rings: int, theta: float, distribution: str) -> np.ndarray:
    """Radii of rings ``1..n_rings``.  ``'uniform'``: equal steps in ``r``;
    ``'arc'``: equal steps in meridional arc length on the spherical cap of
    contact angle ``theta`` (uniform 3D triangle size, like the 2D chain)."""
    k = np.arange(1, n_rings + 1, dtype=float)
    if distribution == "uniform" or abs(math.cos(theta)) < 1e-12:
        return R * k / n_rings
    Rc = abs(R / math.cos(theta))
    phi_max = abs(math.pi / 2.0 - theta)
    return Rc * np.sin(k / n_rings * phi_max)


def _hex_disk_points(R: float, n_rings: int, radii: np.ndarray | None = None,
                     ) -> tuple[np.ndarray, np.ndarray]:
    pts = [(0.0, 0.0)]
    ring = [0]
    for k in range(1, n_rings + 1):
        rk = R * k / n_rings if radii is None else float(radii[k - 1])
        n_az = 6 * k
        for j in range(n_az):
            phi = 2.0 * math.pi * j / n_az
            pts.append((rk * math.cos(phi), rk * math.sin(phi)))
            ring.append(k)
    return np.asarray(pts), np.asarray(ring)


def _hex_disk_faces(n_rings: int) -> np.ndarray:
    """Structured (deterministic, 6-fold symmetric) triangulation of the
    hex-ring point set of :func:`_hex_disk_points`."""
    def ring_start(k: int) -> int:
        return 1 + 3 * k * (k - 1)          # index of first vertex of ring k

    faces: list[list[int]] = []
    # centre fan
    for j in range(6):
        faces.append([0, 1 + j, 1 + (j + 1) % 6])
    for k in range(1, n_rings):
        n_in, n_out = 6 * k, 6 * (k + 1)
        s_in, s_out = ring_start(k), ring_start(k + 1)
        for sec in range(6):
            # inner sector vertices: k+1 points (both corners), outer: k+2
            inner = [s_in + (sec * k + j) % n_in for j in range(k + 1)]
            outer = [s_out + (sec * (k + 1) + j) % n_out for j in range(k + 2)]
            for j in range(k + 1):
                faces.append([outer[j], outer[j + 1], inner[j]])
            for j in range(k):
                faces.append([inner[j], outer[j + 1], inner[j + 1]])
    return np.asarray(faces, int)


def _polar_disk(R: float, n_r: int, n_az: int, radii: np.ndarray | None = None,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotationally symmetric polar mesh (``n_az`` vertices on every ring,
    all quads split the same way).  Every outer-ring vertex is equivalent."""
    pts = [(0.0, 0.0)]
    ring = [0]
    for k in range(1, n_r + 1):
        rk = R * k / n_r if radii is None else float(radii[k - 1])
        for j in range(n_az):
            phi = 2.0 * math.pi * j / n_az
            pts.append((rk * math.cos(phi), rk * math.sin(phi)))
            ring.append(k)
    faces: list[list[int]] = []
    for j in range(n_az):
        faces.append([0, 1 + j, 1 + (j + 1) % n_az])
    for k in range(1, n_r):
        s_in, s_out = 1 + (k - 1) * n_az, 1 + k * n_az
        for j in range(n_az):
            a, b = s_in + j, s_in + (j + 1) % n_az
            c, d = s_out + j, s_out + (j + 1) % n_az
            faces.append([a, c, d])
            faces.append([a, d, b])
    return np.asarray(pts), np.asarray(ring), np.asarray(faces, int)


def disk_mesh_3d(R: float, n_rings: int, theta: float, z_cl: float = 0.0,
                 pattern: str = "hex", n_az: int | None = None,
                 distribution: str = "arc",
                 ) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Triangulated spherical-cap meniscus in a tube of radius ``R``.

    ``pattern='hex'`` (default): hex rings with ``6k`` vertices on ring
    ``k``, structured triangulation (near-equilateral, 6-fold symmetric).
    ``pattern='hex-delaunay'``: same points, scipy Delaunay (tie-breaking
    is not symmetric).  ``pattern='polar'``: ``n_az`` vertices on every
    ring (exactly rotationally symmetric outer ring, slivers near the
    centre).  ``distribution='arc'`` (default) spaces the rings uniformly
    along the meridian of the cap (uniform 3D triangle size, needed for a
    steep meniscus near the wall); ``'uniform'`` spaces them in ``r``.

    Returns ``(points (n,3), faces (m,3), contact)``; ``contact`` lists the
    outer-ring vertices in counter-clockwise azimuthal order.  Faces are
    oriented counter-clockwise seen from above (+z, the gas side).
    """
    radii = _ring_radii(R, n_rings, theta, distribution)
    if pattern == "polar":
        xy, ring, faces = _polar_disk(R, n_rings, n_az or 6 * n_rings, radii)
    else:
        xy, ring = _hex_disk_points(R, n_rings, radii)
        if pattern == "hex":
            faces = _hex_disk_faces(n_rings)
        elif pattern == "hex-delaunay":
            faces = Delaunay(xy).simplices.copy()
        else:
            raise ValueError(f"unknown pattern {pattern!r}")
    # orient CCW in the plane (normal +z)
    d1 = xy[faces[:, 1]] - xy[faces[:, 0]]
    d2 = xy[faces[:, 2]] - xy[faces[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    r = np.linalg.norm(xy, axis=1)
    z = z_cl - cap_sag(r, R, theta)
    P = np.column_stack([xy, z])
    outer = np.where(ring == n_rings)[0]
    phi = np.arctan2(xy[outer, 1], xy[outer, 0])
    contact = [int(i) for i in outer[np.argsort(phi)]]
    return P, faces, contact


def hyperct_surface_complex(points: np.ndarray, faces: np.ndarray):
    """Build a hyperct ``Complex`` (3D embedding) whose 1-skeleton and
    simplex cache reproduce the triangulated surface, so that ddgclib's
    per-vertex operators (``hndA_i``) can be evaluated on it.

    Returns ``(HC, verts)`` with ``verts[i]`` the vertex object of row ``i``.
    """
    from hyperct import Complex
    from hyperct.ddg import connect_and_cache_simplices

    P = np.asarray(points, float)
    lo, hi = P.min(axis=0) - 1.0, P.max(axis=0) + 1.0
    HC = Complex(3, domain=[(float(lo[k]), float(hi[k])) for k in range(3)])
    verts = [HC.V[tuple(float(c) for c in p)] for p in P]
    connect_and_cache_simplices(HC, verts, 2, simplices=np.asarray(faces, int))
    return HC, verts
