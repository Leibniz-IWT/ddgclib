"""Initial meshes for the spreading drop: graded spherical caps and
meshes spun from an axisymmetric profile.

The mesh is a surface (2-manifold in 3D) whose boundary is the contact
line on the substrate ``z = 0``, the same topology the pinned-bubble
case (``cases_mean_flow/bubble``) uses.  Rings of vertices are placed
at polar angles / arc-length positions and the azimuthal vertex count
doubles (or halves) where the ring circumference needs it, which is
the graded structure ``ddgclib.geometry._volume.spherical_cap_init``
gets from ``refine_all_star`` without needing the refinement itself.

The complex is assembled by ``ddgclib._curvatures.construct_HC``.
"""
from __future__ import annotations

import numpy as np

from ddgclib._curvatures import construct_HC

__all__ = ['rings_to_complex', 'cap_mesh', 'profile_mesh',
           'edge_statistics',
           'surface_triangles', 'mesh_statistics', 'vertex_profile']


def _ring(r, z, n, phase=0.0):
    """``n`` vertices on a circle of radius ``r`` at height ``z``."""
    phi = phase + 2.0 * np.pi * np.arange(n) / n
    return np.stack((r * np.cos(phi), r * np.sin(phi),
                     np.full(n, z)), axis=1)


def rings_to_complex(rings):
    """Triangulate a stack of rings into a ``Complex``.

    ``rings`` is a list of ``(n_k, 3)`` position arrays, ordered by
    azimuth and from the apex (``rings[0]`` has a single vertex, at
    ``r = 0``) to the contact line.  Consecutive rings must have
    azimuthal counts in the ratio 1, 2 or 1/2.

    Returns ``(HC, bV, tris)``: the complex, the contact-line vertices
    (the ring at ``z ~ 0``) and the list of triangles as vertex-object
    triples.
    """
    counts = [len(r) for r in rings]
    if counts[0] != 1:
        raise ValueError('rings[0] must be the apex (a single vertex)')
    for a, b in zip(counts[1:], counts[2:]):
        if b not in (a, 2 * a, a // 2 if a % 2 == 0 else -1):
            raise ValueError(f'ring counts {a} -> {b} are not in the '
                             'ratio 1, 2 or 1/2')
    pos = [np.asarray(r, dtype=float) for r in rings]
    n_vert = sum(counts)
    coords = np.vstack(pos)
    nn = [set() for _ in range(n_vert)]
    ids = []
    start = 0
    for c in counts:
        ids.append(list(range(start, start + c)))
        start += c

    def connect(i, j):
        nn[i].add(j)
        nn[j].add(i)

    def tri(i, j, k):
        connect(i, j)
        connect(j, k)
        connect(i, k)

    # apex fan
    apex = ids[0][0]
    n1 = counts[1]
    for j in range(n1):
        tri(apex, ids[1][j], ids[1][(j + 1) % n1])
    # ring-to-ring strips
    for k in range(1, len(rings) - 1):
        a, b = counts[k], counts[k + 1]
        A, B = ids[k], ids[k + 1]
        for i in range(a):
            if b == a:
                tri(A[i], B[i], B[(i + 1) % b])
                tri(A[i], B[(i + 1) % b], A[(i + 1) % a])
            elif b == 2 * a:
                tri(A[i], B[(2 * i) % b], B[(2 * i + 1) % b])
                tri(A[i], B[(2 * i + 1) % b], A[(i + 1) % a])
            else:                                   # b == a // 2
                j = i // 2
                tri(A[i], B[j], B[(j + 1) % b])
                tri(A[i], B[(j + 1) % b], A[(i + 1) % a])
    HC = construct_HC(coords, [sorted(s) for s in nn])
    tris = _triangles_from_nn(HC)
    zmin = min(v.x_a[2] for v in HC.V)
    zmax = max(v.x_a[2] for v in HC.V)
    bV = {v for v in HC.V if abs(v.x_a[2] - zmin) < 1e-6 * max(zmax - zmin, 1.0)}
    return HC, bV, tris


def _triangles_from_nn(HC):
    """Triangles of the 1-skeleton (its K_3 cliques), as vertex triples."""
    tris = set()
    for v in HC.V:
        for vj in v.nn:
            for vk in v.nn:
                if vk is vj:
                    continue
                if vk not in vj.nn:
                    continue
                key = frozenset((v, vj, vk))
                if len(key) == 3 and key not in tris:
                    tris.add(key)
    return [tuple(sorted(key, key=lambda w: w.x)) for key in tris]


def surface_triangles(HC):
    """Current triangles of the complex (rebuilt from the 1-skeleton)."""
    return _triangles_from_nn(HC)


def edge_statistics(HC):
    """``(min, mean, max)`` length of the edges of the 1-skeleton."""
    lengths = []
    for v in HC.V:
        for vn in v.nn:
            lengths.append(np.linalg.norm(vn.x_a - v.x_a))
    if not lengths:
        return (0.0, 0.0, 0.0)
    return (float(np.min(lengths)), float(np.mean(lengths)),
            float(np.max(lengths)))


def _ring_counts(r_at, ds, N0=6):
    """Azimuthal count of each ring: about ``2 pi r / ds`` vertex spacing,
    rounded to a doubling / halving sequence (counts of neighbouring rings
    are in the ratio 1, 2 or 1/2, which ``rings_to_complex`` triangulates).

    A ring pair in the ratio 2 : 1 *at the contact line* is avoided by
    construction: the boundary of a 2:1 transition has fans of two
    triangles only, whose cotangent (line-tension) weights are wrong by
    tens of per cent, and the contact angle the equilibrium sets would
    be wrong with them.
    """
    counts = []
    n_prev = None
    for k, r in enumerate(r_at):
        target = 2.0 * np.pi * r / ds
        if k == 0:
            n = 1                                   # the apex
        elif k == 1 or n_prev is None:
            n = max(3, N0)
            n = max(n, 2 ** int(round(np.log2(max(target, 3.0)))))
        elif target > 1.6 * n_prev:
            n = 2 * n_prev
        elif target < 0.6 * n_prev and n_prev % 2 == 0:
            n = n_prev // 2
        else:
            n = n_prev
        counts.append(n)
        n_prev = n
    return counts


def cap_mesh(RadSphere, theta_p, target_edge=None, levels=None, N0=6,
             n_rings=None):
    """Graded mesh of a spherical cap of contact angle *theta_p*.

    The rings sit at uniform polar angle and their azimuthal vertex
    counts follow the local circumference (``_ring_counts``), so the
    edges stay near ``target_edge`` everywhere.  The resolution is set
    by ``n_rings`` (polar rings, any count), by ``levels``
    (``2**levels`` rings) or by ``target_edge`` (which is rounded *up*
    to a power-of-two ring count, so ``target_edge`` with a
    non-power-of-two ring count in mind silently gives a finer mesh -
    prefer ``n_rings``).
    """
    if n_rings is not None:
        K = int(n_rings)
    else:
        if levels is None:
            if target_edge is None:
                target_edge = 0.1 * RadSphere
            levels = max(2, int(np.ceil(np.log2(
                max(RadSphere * theta_p / target_edge, 1.0)))))
        K = 2 ** levels
    theta = theta_p * np.arange(K + 1) / K
    r_at = RadSphere * np.sin(theta)
    z_at = RadSphere * (np.cos(theta) - np.cos(theta_p))
    ds = RadSphere * theta_p / K
    rings = [np.array([[0.0, 0.0, z_at[0]]])]
    for k in range(1, K + 1):
        rings.append(_ring(r_at[k], z_at[k], _ring_counts(r_at, ds, N0)[k]))
    return rings_to_complex(rings)


def profile_mesh(r, z, n_rings=None, N0=6):
    """Mesh spun from an axisymmetric profile ``(r, z)``.

    ``r`` and ``z`` describe the profile from the apex (``r[0] = 0``,
    the highest point) to the contact line, sampled at any resolution;
    the profile is resampled at uniform arc length into ``n_rings``
    rings and the azimuthal count doubles / halves with the local
    circumference.
    """
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    if r[0] != 0.0:
        raise ValueError('the profile must start at the apex, r = 0')
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))))
    if n_rings is None:
        edge = np.mean(np.hypot(np.diff(r), np.diff(z)))
        n_rings = max(4, int(round(s[-1] / max(edge, 1e-12))))
    s_at = np.linspace(0.0, s[-1], n_rings + 1)
    r_at = np.interp(s_at, s, r)
    z_at = np.interp(s_at, s, z)
    ds = s[-1] / n_rings
    rings = [np.array([[0.0, 0.0, z_at[0]]])]
    n_prev = max(3, N0)
    for k in range(1, n_rings + 1):
        target = 2.0 * np.pi * r_at[k] / ds
        if k == 1:
            n = max(3, 2 ** int(round(np.log2(max(target, 3.0)))))
        elif target > 1.6 * n_prev:
            n = 2 * n_prev
        elif target < 0.6 * n_prev and n_prev % 2 == 0:
            n = n_prev // 2
        else:
            n = n_prev
        n_prev = n
        rings.append(_ring(r_at[k], z_at[k], n))
    return rings_to_complex(rings)


def vertex_profile(HC):
    """``(r, z)`` of every vertex, for scatter plots of the shape."""
    r = np.array([np.hypot(v.x_a[0], v.x_a[1]) for v in HC.V])
    z = np.array([v.x_a[2] for v in HC.V])
    o = np.argsort(r)
    return r[o], z[o]


def mesh_statistics(HC, bV):
    """Volume, free-surface area, contact radius and height of the drop."""
    from ddgclib.geometry._volume import triangle_prism_volume
    volume, area, _ = triangle_prism_volume(HC)
    foot = [np.hypot(v.x_a[0], v.x_a[1]) for v in bV]
    height = max(v.x_a[2] for v in HC.V)
    return dict(volume=volume, area=area,
                RadFoot=float(np.mean(foot)) if foot else float('nan'),
                RadFoot_max=float(np.max(foot)) if foot else float('nan'),
                height=float(height), n_vertices=len(list(HC.V)),
                n_contact=len(bV))
