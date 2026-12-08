"""Library versions of the retopology variants that used to live only in
case scripts.

Each function reproduces a case-local closure operation for operation, so
the pinned numbers of the case that introduced it are unchanged (proofs in
``ddgclib/tests/test_methods.py``).  They are selected through
``SolverMethods.connectivity`` and are kept here, outside
``dynamic_integrators/_integrators_dynamic.py``, so the core retopology
code is not touched.

``bare_dual_refresh``
    ``connectivity='dual_only_bare'``.  What ``static_droplet_2D.py``
    called ``_dual_only_retopo``: keep connectivity, retag the boundary
    from ``HC.boundary()``, recompute duals and dual volumes
    (``cache_dual_volumes``, boundary half-cells kept) and re-split the
    per-phase volumes.  It does NOT call ``mps.refresh``, does not
    redistribute mass and does not update EOS pressures, so ``p_phase``
    stays at its setup value (audit 2026-09-25 F11).

``retopologize_multiphase_periodic``
    ``connectivity='periodic'`` with ``phases='multi'``.  What
    ``shearing_plate_droplet/src/_setup.py`` built as
    ``_make_periodic_multiphase_retopo``: geometry snapshot, periodic ghost
    Delaunay, ``mps.refresh``, per-phase mass redistribution against the
    snapshot, EOS pressures.  No conservative remap and no projection
    cadence exist on this path.  ``remesh_mode`` / ``remesh_kwargs`` are
    accepted for the integrator's forwarding and ignored, exactly like the
    case closure.

``retopologize_material_delaunay``
    ``connectivity='delaunay_material'`` (single phase, laneP).  Per-step
    Delaunay rebuild in which the boundary of the previous connectivity
    is MATERIAL: the simplices scipy adds between a free surface and the
    convex hull of the point cloud are removed again (geometric test:
    winding number of the simplex centroid about the old boundary).  2D:
    the fluid domain is kept to round-off.  3D: kept up to the slivers
    between the old free-surface diagonals and the Delaunay ones (the
    rebuild is not constrained to the old surface facets); the relative
    change is returned and warned above ``domain_tol``.  With
    ``retopo_remap='conservative'`` it runs the single-phase conservative
    remap of ``_retopologize`` around the rebuild.
"""
from __future__ import annotations

import warnings
from itertools import combinations
from math import factorial

import numpy as np

__all__ = ['bare_dual_refresh', 'retopologize_multiphase_periodic',
           'retopologize_material_delaunay']


def _set_edge_area_source(HC, dim, edge_area_source, where, periods=None):
    """The 3D dual face source of a retopology that builds no fan cache
    (method axis ``edge_area_source``, laneQ): ``'p_ij_simplex'`` fills
    ``HC._edge_area_cache`` from ``hyperct.ddg.simplex_dual_face_areas``,
    ``'p_ij'`` and ``'p_ij_ring'`` (the legacy ring walk, = ``None``)
    leave it empty and tag the per-edge construction on
    ``HC._edge_area_source``.  ``'e_star_cache'`` is not built here.
    *periods* (the periodic path, 2026-12-08): ``'p_ij_simplex'`` reads
    the seam simplices with minimum-image edge vectors
    (:func:`ddgclib.geometry.periodic.periodic_simplex_dual_face_areas`)."""
    if edge_area_source is None:
        edge_area_source = 'p_ij_ring'
    if edge_area_source not in ('p_ij', 'p_ij_simplex', 'p_ij_ring'):
        raise ValueError(
            f"{where} builds no batch_e_star cache: edge_area_source="
            f"{edge_area_source!r} is not applied (use 'p_ij', "
            "'p_ij_simplex' or 'p_ij_ring')")
    if dim != 3:
        if edge_area_source != 'p_ij_ring':
            raise ValueError("edge_area_source is a 3D axis")
        return
    if edge_area_source == 'p_ij_simplex' and periods is not None:
        from ddgclib.geometry.periodic import periodic_simplex_dual_face_areas
        HC._edge_area_cache = periodic_simplex_dual_face_areas(HC, dim,
                                                               periods)
    elif edge_area_source == 'p_ij_simplex':
        from hyperct.ddg import simplex_dual_face_areas
        HC._edge_area_cache = simplex_dual_face_areas(HC, dim)
    else:
        HC._edge_area_cache = None
    HC._edge_area_source = edge_area_source


def bare_dual_refresh(HC, bV, dim, mps=None, boundary_filter=None,
                      edge_area_source=None, **_kw):
    """Boundary retag + dual rebuild on frozen connectivity; nothing else.

    *boundary_filter* (``fn(v) -> bool``, forwarded by the integrator)
    selects which hull vertices are frozen, as in ``_retopologize``; the
    default ``None`` freezes the whole hull.  *edge_area_source* (3D,
    forwarded by the integrator): ``'p_ij_simplex'`` caches the exact
    dual faces of every edge, ``'p_ij'`` builds them per edge, ``None`` /
    ``'p_ij_ring'`` is the legacy ring walk (see
    :func:`_set_edge_area_source`).  ``_kw`` swallows the
    ``remesh_mode``/``remesh_kwargs`` the integrator forwards to every
    callable retopology function.
    """
    from hyperct.ddg import compute_vd
    from ddgclib.operators.stress import cache_dual_volumes

    dV = HC.boundary()
    for v in HC.V:
        v.boundary = v in dV
    compute_vd(HC, method="barycentric")
    cache_dual_volumes(HC, dim)
    _set_edge_area_source(HC, dim, edge_area_source, 'bare_dual_refresh')
    if mps is not None:
        mps.split_dual_volumes(HC, dim)
    if boundary_filter is not None:
        dV = {v for v in dV if boundary_filter(v)}
    bV.clear()
    bV.update(dV)


# A simplex whose measure is below _FLAT_TOL * (longest edge)**dim has no
# volume: three collinear or four coplanar vertices on a planar wall.
_FLAT_TOL = 1e-12


def _facet_keys(simplex) -> list[frozenset]:
    """The facets of one simplex as ``frozenset`` of vertex ids; facet
    ``j`` is the one opposite vertex ``j``."""
    return [frozenset(id(v) for i, v in enumerate(simplex) if i != j)
            for j in range(len(simplex))]


def _points(simplices, dim: int) -> np.ndarray:
    """Vertex coordinates of *simplices*, shape ``(n, dim + 1, dim)``."""
    return np.array([[v.x_a[:dim] for v in s] for s in simplices],
                    dtype=float).reshape(len(simplices), dim + 1, dim)


def _measure(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Volume of every simplex and whether it is flat (``_FLAT_TOL``)."""
    dim = pts.shape[2]
    vol = np.abs(np.linalg.det(pts[:, 1:] - pts[:, :1])) / factorial(dim)
    longest = np.linalg.norm(pts[:, :, None] - pts[:, None, :],
                             axis=3).max(axis=(1, 2))
    return vol, vol <= _FLAT_TOL * longest**dim


def _owners(facets: list[list[frozenset]]) -> dict[frozenset, list[int]]:
    owners: dict[frozenset, list[int]] = {}
    for si, keys in enumerate(facets):
        for key in keys:
            owners.setdefault(key, []).append(si)
    return owners


def _drop_exposed_flat(alive: list[bool], flat: np.ndarray,
                       facets: list[list[frozenset]],
                       owners: dict[frozenset, list[int]]) -> None:
    """Mark dead every flat simplex that has a facet no other live simplex
    shares, repeatedly.  Such a simplex lies in the boundary and has no
    volume; dropping it only changes how the boundary is triangulated."""
    stack = [si for si in range(len(alive)) if alive[si] and flat[si]]
    while stack:
        si = stack.pop()
        if not alive[si]:
            continue
        if any(sum(alive[sj] for sj in owners[key]) == 1
               for key in facets[si]):
            alive[si] = False
            stack.extend(sj for key in facets[si] for sj in owners[key]
                         if alive[sj] and flat[sj])


def oriented_boundary(simplices, dim: int) -> list[tuple]:
    """Boundary facets of the region that *simplices* cover, as tuples of
    vertex objects, oriented.

    A facet is on the boundary when exactly one simplex owns it (flat
    simplices lying in the boundary are ignored).  It is oriented by the
    vertex of its owner that is not on it: in 2D the region is on the
    left of the edge, in 3D the normal ``(b - a) x (c - a)`` points away
    from the owner.  With that orientation :func:`winding_number` is 1
    inside the region and 0 outside.

    The orientation is read from the CURRENT positions, so call this
    while the simplices are valid (right after they were built).  The
    tuples stay usable after the vertices have moved, also when a thin
    simplex at the boundary has inverted in the meantime; re-deriving the
    orientation then would give a surface that is not closed.
    """
    pts = _points(simplices, dim)
    _, flat = _measure(pts)
    facets = [_facet_keys(s) for s in simplices]
    owners = _owners(facets)
    alive = [True] * len(simplices)
    _drop_exposed_flat(alive, flat, facets, owners)

    out = []
    for si, s in enumerate(simplices):
        if not alive[si]:
            continue
        for j, key in enumerate(facets[si]):
            if sum(alive[sj] for sj in owners[key]) != 1:
                continue
            f = [v for i, v in enumerate(s) if i != j]
            x = np.delete(pts[si], j, axis=0)
            side = np.linalg.det(np.vstack([x[1:], pts[si, j:j + 1]]) - x[0])
            if (side < 0.0) if dim == 2 else (side > 0.0):
                f[0], f[1] = f[1], f[0]
            out.append(tuple(f))
    return out


def _facet_points(boundary: list[tuple], dim: int) -> np.ndarray:
    """Current coordinates of *boundary*, shape ``(n, dim, dim)``."""
    return np.array([[v.x_a[:dim] for v in f] for f in boundary],
                    dtype=float).reshape(len(boundary), dim, dim)


def enclosed_volume(fac: np.ndarray) -> float:
    """Measure of the region inside the oriented facets *fac*
    (``(n, dim, dim)`` coordinates): divergence theorem."""
    return float(np.linalg.det(fac).sum()) / factorial(fac.shape[2])


def winding_number(x: np.ndarray, fac: np.ndarray) -> np.ndarray:
    """Winding number of the closed oriented facets *fac* (``(n, dim,
    dim)`` coordinates of an :func:`oriented_boundary`) around each point
    of *x* (``(m, dim)``): 1 inside, 0 outside.  2D: sum of the signed
    angles; 3D: sum of the signed solid angles (Van Oosterom and
    Strackee)."""
    dim = fac.shape[2]
    out = np.empty(len(x))
    step = max(1, 200_000 // max(1, len(fac)))
    for i in range(0, len(x), step):
        r = fac[None] - x[i:i + step, None, None]         # (m, n, dim, dim)
        a, b = r[:, :, 0], r[:, :, 1]
        if dim == 2:
            ang = np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
                             (a * b).sum(axis=2))
            out[i:i + step] = ang.sum(axis=1) / (2.0 * np.pi)
        else:
            c = r[:, :, 2]
            la, lb, lc = (np.linalg.norm(q, axis=2) for q in (a, b, c))
            num = (a * np.cross(b, c)).sum(axis=2)
            den = (la * lb * lc + (a * b).sum(axis=2) * lc
                   + (a * c).sum(axis=2) * lb + (b * c).sum(axis=2) * la)
            out[i:i + step] = np.arctan2(num, den).sum(axis=1) / (2.0 * np.pi)
    return out


def peel_outside_boundary(HC, boundary: list[tuple], dim: int) -> int:
    """Remove the simplices of ``HC._simplices`` that lie outside
    *boundary* (the :func:`oriented_boundary` of the previous simplices,
    evaluated at the current positions).

    A Delaunay triangulation covers the convex hull of the point cloud.
    Where the fluid boundary is not convex (a free surface that has
    moved) it therefore adds simplices between that boundary and the
    hull.  Only a simplex whose vertices are ALL boundary vertices can be
    such a fill, so only those are tested, and the test is geometric: the
    simplex goes when its centroid is outside *boundary*
    (:func:`winding_number` below 1/2).  Flat simplices have no inside;
    they go when they are exposed (:func:`_drop_exposed_flat`: the
    coplanar wall tetrahedra qhull returns on a structured mesh).

    The test does not ask whether the facets of *boundary* are facets of
    the new triangulation.  The first version did (a simplex was peeled
    when it exposed a facet that was not an old boundary facet), and that
    removed fluid in 3D: the two diagonals of a planar wall square are
    equally Delaunay, so the wall facets change between rebuilds and
    every tetrahedron with four wall vertices was taken for hull fill
    (a lattice cube lost up to 42 % of its volume in one call).

    A simplex with a vertex that is not on *boundary* is never removed,
    so no interior vertex is orphaned.  If such a simplex reaches across
    *boundary* (a boundary facet that is not in the new triangulation)
    the region changes by the part outside; see
    :func:`retopologize_material_delaunay`.

    Edges that belonged only to removed simplices are disconnected and
    ``HC._simplices`` is replaced.  Returns the number of simplices
    removed.
    """
    simplices = HC._simplices
    pts = _points(simplices, dim)
    _, flat = _measure(pts)
    ids = {id(v) for f in boundary for v in f}
    alive = [True] * len(simplices)
    cand = [si for si, s in enumerate(simplices)
            if not flat[si] and all(id(v) in ids for v in s)]
    if cand:
        inside = winding_number(pts[cand].mean(axis=1),
                                _facet_points(boundary, dim))
        for si, w in zip(cand, inside):
            alive[si] = bool(w > 0.5)
    if flat.any():
        facets = [_facet_keys(s) for s in simplices]
        _drop_exposed_flat(alive, flat, facets, _owners(facets))

    n_removed = alive.count(False)
    if n_removed == 0:
        return 0
    kept = [s for s, a in zip(simplices, alive) if a]
    kept_edges = {frozenset((id(a), id(b)))
                  for s in kept for a, b in combinations(s, 2)}
    for s, a in zip(simplices, alive):
        if a:
            continue
        for p, q in combinations(s, 2):
            if frozenset((id(p), id(q))) not in kept_edges and q in p.nn:
                p.disconnect(q)
    HC._simplices = kept
    if hasattr(HC, '_edge_to_apex'):
        HC._edge_to_apex = None
    return n_removed


# Two simplices that share a facet are tied when the far vertex of one is
# on the circumsphere of the other to this fraction of the squared
# radius (:func:`keep_tied_simplices`): far above the round-off of the
# test (1e-15 for exactly cospherical points) and far below the motion of
# one time step (1e-3 of an edge on the hydrostatic column).
_TIE_TOL = 1e-10


def _circumspheres(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Circumcentre and squared circumradius of every simplex of *pts*
    (``(n, dim + 1, dim)``, none flat)."""
    e = pts[:, 1:] - pts[:, :1]
    c = np.linalg.solve(e, 0.5 * (e * e).sum(axis=2)[..., None])[..., 0]
    return pts[:, 0] + c, (c * c).sum(axis=1)


def _once(simplices) -> set:
    """Facets owned by exactly one of *simplices*."""
    count: dict[frozenset, int] = {}
    for s in simplices:
        for key in _facet_keys(s):
            count[key] = count.get(key, 0) + 1
    return {key for key, c in count.items() if c == 1}


def keep_tied_simplices(HC, old: list[tuple], dim: int,
                        tol: float = _TIE_TOL) -> int:
    """Decide the ties of the Delaunay rebuild in ``HC._simplices`` by the
    previous simplices *old*.

    A Delaunay triangulation is not unique where ``dim + 2`` or more
    points are cospherical (a non-simplicial Delaunay cell): every
    triangulation of the cell is Delaunay, and qhull picks one by
    round-off.  On the structured 3D column the four corners of every
    frozen wall square and the cube centre behind it are exactly
    cospherical at every step, so qhull chose the diagonal of each wall
    square anew in every rebuild (all 37 rebuilds of the pinned run
    reconnected); the conservative remap re-targeted the wall masses
    each time (2.2 % of the total mass moved per step), and a one-ulp
    change anywhere (another BLAS kernel) chose other diagonals and
    moved the peak velocity of the run by up to 5e-4.

    Here the cells are the groups of new simplices linked by tied facets
    (the far vertex on the circumsphere to *tol* of its squared radius).
    A cell is triangulated by the simplices of *old* whose vertices are
    all in the cell when they have the cell's volume and close on the
    same facets towards the rest of the triangulation (facets that differ
    must be on the domain boundary, e.g. the two diagonals of a wall
    square).  The choice is then the previous one, unchanged by
    round-off; a cell the old simplices do not triangulate keeps qhull's.

    Edges are (dis)connected to match and ``HC._simplices`` is replaced.
    Returns the number of simplices taken from *old*.
    """
    new = HC._simplices
    pts = _points(new, dim)
    vol, flat = _measure(pts)
    centre, r2 = _circumspheres(np.where(flat[:, None, None],
                                         np.eye(dim + 1, dim), pts))
    facets = [_facet_keys(s) for s in new]
    owners = _owners(facets)
    parent = list(range(len(new)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key, own in owners.items():
        if len(own) != 2 or flat[own[0]] or flat[own[1]]:
            continue
        i, j = own
        q = next(v for v in new[j] if id(v) not in key).x_a[:dim]
        if abs(((q - centre[i])**2).sum() - r2[i]) <= tol * r2[i]:
            parent[find(j)] = find(i)
    cells: dict[int, list[int]] = {}
    for i in range(len(new)):
        cells.setdefault(find(i), []).append(i)

    by_vertex: dict[int, list[int]] = {}
    for k, s in enumerate(old):
        by_vertex.setdefault(id(s[0]), []).append(k)
    take: list[tuple] = []
    drop: set[int] = set()
    for members in cells.values():
        if len(members) < 2:
            continue
        cell = [new[i] for i in members]
        ids = {id(v) for s in cell for v in s}
        # in the order of *old*, never in id() order (lane T)
        alt = [old[k] for k in sorted(k for i in ids
                                      for k in by_vertex.get(i, ()))
               if all(id(v) in ids for v in old[k])]
        keys = {frozenset(id(v) for v in s) for s in alt}
        if not alt or keys == {frozenset(id(v) for v in s) for s in cell}:
            continue
        a_pts = _points(alt, dim)
        a_vol, a_flat = _measure(a_pts)
        c_vol = vol[members].sum()
        if a_flat.any() or abs(a_vol.sum() - c_vol) > tol * c_vol:
            continue
        differ = _once(alt) ^ _once(cell)
        if any(sj not in members for key in differ
               for sj in owners.get(key, ())):
            continue
        take.extend(alt)
        drop.update(members)
    if not take:
        return 0
    final = [s for i, s in enumerate(new) if i not in drop] + take
    edges = {frozenset((id(p), id(q)))
             for s in final for p, q in combinations(s, 2)}
    for i in sorted(drop):
        for p, q in combinations(new[i], 2):
            if frozenset((id(p), id(q))) not in edges and q in p.nn:
                p.disconnect(q)
    for s in take:
        for p, q in combinations(s, 2):
            if q not in p.nn:
                p.connect(q)
    HC._simplices = final
    if hasattr(HC, '_edge_to_apex'):
        HC._edge_to_apex = None
    return len(take)


def retopologize_material_delaunay(HC, bV, dim, boundary_filter=None,
                                   pressure_model=None,
                                   redistribute_mass=False,
                                   retopo_remap=None, domain_tol=1e-3,
                                   edge_area_source=None,
                                   remap_unchanged='keep',
                                   delaunay_ties=None,
                                   **_kw) -> float:
    """Delaunay rebuild that keeps the fluid domain (single phase).

    The plain rebuild of ``_retopologize`` triangulates the convex hull.
    On a column with a free surface that fills the gap between the
    surface and the hull with near-degenerate simplices, which flip in
    and out every step and make the run unstable even with the
    conservative remap (laneP: max |u| 42 m/s at 3 acoustic times on the
    2D hydrostatic column, against 0.25 m/s with this function).  Here
    the boundary of the connectivity BEFORE the rebuild is material:
    :func:`peel_outside_boundary` removes the simplices Delaunay adds
    outside it.  Interior edges still reconnect.

    How well the domain is kept.  The new triangulation is not
    constrained to contain the old boundary facets.  On a planar wall
    that is harmless (another triangulation of the same plane).  On a
    free surface that is not planar it is not: where the Delaunay
    diagonal of a surface quadrilateral differs from the old one, or an
    interior vertex reaches through the surface, the domain gains or
    loses the sliver between the two surfaces.  Measured (laneP): 2D
    hydrostatic column 0 to round-off in every call; 3D column at most
    1.2e-6 of the volume in one call (the four corner squares at the
    first rebuild), 1.6e-6 summed over 185 calls; a 0.004 bowl pushed
    into the builder surface in one go 9.8e-5.  The relative change of
    the domain volume across the call is RETURNED, and a ``UserWarning``
    is raised when it exceeds *domain_tol*.  With the remap a change
    ``c`` shifts the pressure everywhere by about ``-K c`` (one mass
    rescale), so it is not harmless on a free surface.

    The boundary is oriented when its simplices are built and cached on
    ``HC._material_boundary`` for the next call (first call: taken from
    ``HC._simplices`` at the current positions).  Re-deriving the
    orientation at the next call fails once a thin simplex at the
    surface has inverted during the step: the facets no longer form a
    closed surface, the winding numbers are not integers, and the 3D
    column domain flickers by up to 8e-5 per call (measured DO-NOT).

    Ties (*delaunay_ties*, method axis ``delaunay_ties``): where the
    Delaunay triangulation is not unique (cospherical points, e.g. a
    frozen wall square and the cell centre behind it) ``'previous'``
    keeps the previous simplices, :func:`keep_tied_simplices`, so
    round-off does not re-decide the connectivity in every call;
    ``'qhull'`` leaves qhull's choice (the behaviour before lane H,
    2026-12-04).  ``None`` (default) is ``'previous'`` (3D since lane
    H, 2D since lane K, 2026-12-05); the value that ran is left on
    ``HC._delaunay_ties``.

    Conventions (those of :func:`bare_dual_refresh`): boundary vertices
    keep their truncated dual cell in 2D and 3D, no edge-area cache is
    kept (2D shared dual vertices, 3D ``p_ij`` ring), ``v.boundary`` is
    the true boundary of the kept simplices, *bV* is that boundary
    narrowed by *boundary_filter* (pass the wall criterion so that
    free-surface vertices stay free).

    ``retopo_remap='conservative'`` wraps the rebuild in the single-phase
    conservative remap (fresh pressure snapshot on the old connectivity,
    re-target every vertex including frozen ones, one exact mass
    rescale); it needs ``redistribute_mass=True`` and an EOS
    *pressure_model*.  Without it the masses are held, which is the
    measured-unstable combination of laneK when an EOS is in the loop.
    *remap_unchanged* as in ``_retopologize``: ``'keep'`` (default)
    leaves the masses untouched when the rebuild returns the edge set
    it started from, ``'reconstruct'`` re-targets them anyway.

    *edge_area_source* (3D, forwarded by the integrator): the dual face
    source of the rebuilt connectivity, see :func:`_set_edge_area_source`
    (``None`` = the legacy ring walk, ``'p_ij_simplex'`` = exact cached
    faces, ``'p_ij'`` = exact per edge).

    Needs the simplex cache of the current connectivity
    (``HC._simplices``; every domain builder provides it).  ``_kw``
    swallows ``remesh_mode``/``remesh_kwargs``.
    """
    from hyperct.ddg import (boundary_from_simplices, compute_vd,
                             connect_and_cache_simplices)
    from ddgclib.operators.stress import cache_dual_volumes

    if dim not in (2, 3):
        raise ValueError("retopologize_material_delaunay supports dim 2 "
                         f"and 3, got {dim}")
    if retopo_remap not in (None, 'conservative'):
        raise ValueError("retopo_remap must be None or 'conservative', "
                         f"got {retopo_remap!r}")
    remap = retopo_remap == 'conservative'
    if remap != bool(redistribute_mass):
        raise ValueError(
            "retopologize_material_delaunay: retopo_remap='conservative' "
            "and redistribute_mass=True go together (redistribution "
            "without the remap is the stale-snapshot variant, a measured "
            "DO-NOT of laneK)")
    if remap and not hasattr(pressure_model, 'density'):
        raise ValueError("retopo_remap='conservative' requires an "
                         "EquationOfState pressure_model")
    if remap_unchanged not in ('keep', 'reconstruct'):
        raise ValueError(f"unknown remap_unchanged {remap_unchanged!r}")
    if delaunay_ties not in (None, 'previous', 'qhull'):
        raise ValueError(f"unknown delaunay_ties {delaunay_ties!r}")
    if delaunay_ties is None:
        # both dimensions since lane K (2026-12-05); lane H had left 2D
        # on qhull's decision
        delaunay_ties = 'previous'
    if getattr(HC, '_simplices', None) is None:
        raise ValueError(
            "retopologize_material_delaunay needs HC._simplices (the "
            "simplices of the current connectivity define the boundary "
            "to keep); domain builders populate it")

    snap = None
    edges_old = None
    if remap:
        from ddgclib.operators.mass_redistribution import (
            connectivity_edges, snapshot_pressure_fresh,
        )
        snap = snapshot_pressure_fresh(HC, dim, pressure_model)
        if remap_unchanged == 'keep':
            edges_old = connectivity_edges(HC)
    # The boundary to keep, oriented when its simplices were built: by the
    # previous call (cached), else from the cache as it stands now.
    cached = getattr(HC, '_material_boundary', None)
    if cached is not None and cached[0] is HC._simplices:
        boundary = cached[1]
    else:
        boundary = oriented_boundary(HC._simplices, dim)
    volume = enclosed_volume(_facet_points(boundary, dim))

    old_simplices = HC._simplices
    verts = list(HC.V)
    for v in verts:
        for nb in list(v.nn):
            v.disconnect(nb)
    coords = np.array([v.x_a[:dim] for v in verts])
    connect_and_cache_simplices(HC, verts, dim, coords=coords)
    peel_outside_boundary(HC, boundary, dim)
    if delaunay_ties == 'previous':
        keep_tied_simplices(HC, old_simplices, dim)
    HC._delaunay_ties = delaunay_ties
    boundary = oriented_boundary(HC._simplices, dim)
    HC._material_boundary = (HC._simplices, boundary)
    change = enclosed_volume(_facet_points(boundary, dim)) / volume - 1.0
    if abs(change) > domain_tol:
        warnings.warn(
            f"retopologize_material_delaunay: the domain volume changed by "
            f"{change:+.3e} across the rebuild (domain_tol={domain_tol:g}): "
            "boundary facets of the previous connectivity are missing from "
            "the new triangulation", UserWarning, stacklevel=2)

    dV = boundary_from_simplices(HC, dim)
    for v in HC.V:
        v.boundary = v in dV
    compute_vd(HC, method="barycentric")
    cache_dual_volumes(HC, dim)
    HC._edge_area_cache = None
    _set_edge_area_source(HC, dim, edge_area_source,
                          'retopologize_material_delaunay')

    if boundary_filter is not None:
        dV = {v for v in dV if boundary_filter(v)}
    bV.clear()
    bV.update(dV)

    if remap and (edges_old is None or connectivity_edges(HC) != edges_old):
        from ddgclib.operators.mass_redistribution import (
            redistribute_mass_single_phase,
        )
        redistribute_mass_single_phase(
            HC, dim, pressure_model, bV=bV, pressure_snapshot=snap,
            include_frozen=True,
        )
    return change


def retopologize_multiphase_periodic(HC, bV, dim, mps=None, periodic_axes=None,
                                     domain_bounds=None,
                                     split_method='neighbour_count',
                                     redistribute_mass=False,
                                     remesh_mode='delaunay',
                                     remesh_kwargs=None,
                                     phase_ledger='volume',
                                     frozen_set='hull',
                                     boundary_filter=None,
                                     merge_cdist=None,
                                     edge_area_source=None,
                                     retopo_remap=None,
                                     projection_every=1,
                                     simplex_vote='bulk_majority'):
    """Periodic ghost-cell Delaunay + multiphase refresh (+ redistribution).

    Mirrors ``_retopologize_multiphase`` with :func:`retopologize_periodic`
    in place of the plain Delaunay step.  When *redistribute_mass* is True
    the pre-call per-phase ``dual_vol_phase`` is snapshotted and used as the
    gating mask in ``redistribute_mass_multiphase`` so per-phase pressure is
    preserved across reconnection.  *remesh_mode*/*remesh_kwargs* are
    ignored (periodic adaptive remesh is not implemented).  *phase_ledger*
    is the ``ledger=`` rule of that redistribution (method axis
    ``phase_ledger``).

    Forwarded to :func:`retopologize_periodic` like the non-periodic path
    (laneG, 2026-10-06): *frozen_set* (axis ``frozen_set``; bound by
    ``SolverMethods.retopologize_fn`` when ``'membership'``),
    *boundary_filter* and *merge_cdist* (build-time arguments the
    integrator forwards by name) and *edge_area_source* (3D axis, forwarded
    by the integrator; see the limit on seam simplices there).
    *retopo_remap* (axis ``remap``) and *projection_every* (axis
    ``projection_every``) run the same ledger closure as
    ``_retopologize_multiphase`` (:func:`multiphase_rebuild_with_ledger`):
    stage 1 of the conservative remap is ``retopologize_periodic(...,
    skip_triangulation=True)`` (duals on the old connectivity at the
    current positions), then the ghost Delaunay, the redistribution, the
    restore and the level anchor.
    """
    if periodic_axes is None or domain_bounds is None:
        raise ValueError("retopologize_multiphase_periodic needs periodic_axes "
                         "and domain_bounds")
    if retopo_remap not in (None, 'conservative'):
        raise ValueError("retopo_remap must be None or 'conservative', "
                         f"got {retopo_remap!r}")
    if not (isinstance(projection_every, int) and projection_every >= 1):
        raise ValueError(
            f"projection_every must be an int >= 1, got {projection_every!r}")
    from ddgclib.geometry.periodic import retopologize_periodic

    remap_active = retopo_remap == 'conservative' and mps is not None
    if remap_active and not redistribute_mass:
        raise ValueError(
            "retopo_remap='conservative' requires redistribute_mass=True")
    project_now = True
    if projection_every > 1:
        if mps is None or not redistribute_mass or not remap_active:
            raise ValueError(
                "projection_every > 1 on the periodic path requires mps, "
                "redistribute_mass=True and retopo_remap='conservative' "
                "(the lane-5 KE pump of skipped redistributions under "
                "reconnection)")
        _idx = getattr(mps, '_projection_call_idx', 0)
        project_now = (_idx % projection_every == 0)
        mps._projection_call_idx = _idx + 1

    kw = dict(periodic_axes=list(periodic_axes),
              domain_bounds=[tuple(b) for b in domain_bounds],
              boundary_filter=boundary_filter, frozen_set=frozen_set,
              edge_area_source=edge_area_source)

    def _refresh_old():
        retopologize_periodic(HC, bV, dim, skip_triangulation=True, **kw)

    def _rebuild():
        retopologize_periodic(HC, bV, dim, merge_cdist=merge_cdist, **kw)

    multiphase_rebuild_with_ledger(
        HC, bV, dim, mps, _rebuild, _refresh_old,
        split_method=split_method, redistribute_mass=redistribute_mass,
        remap_active=remap_active, project_now=project_now,
        phase_ledger=phase_ledger, simplex_vote=simplex_vote)


def multiphase_rebuild_with_ledger(HC, bV, dim, mps, rebuild, refresh_old, *,
                                   split_method='neighbour_count',
                                   redistribute_mass=False,
                                   remap_active=False, project_now=True,
                                   phase_ledger='volume',
                                   simplex_vote='bulk_majority'):
    """The multiphase ledger closure around one connectivity rebuild.

    The body of ``_retopologize_multiphase`` after its argument checks,
    moved here verbatim (laneG, 2026-10-06) so that the periodic path
    runs the same sequence: snapshot of the per-phase pressures and
    sub-volumes, stage 1 of the conservative remap (*refresh_old*: duals
    on the OLD connectivity at the current positions, per-phase split,
    the per-phase volume totals), *rebuild* (the path's connectivity
    rebuild with its duals), ``mps.refresh``, the per-phase
    redistribution against the snapshot (``ledger=phase_ledger``), the
    EOS pressures, and under the remap the volume gauge, the pressure
    restore and the level anchor.  *rebuild* and *refresh_old* are
    closures over the path's own retopology call.  ``mps is None``
    rebuilds only.  *simplex_vote* is the vote of both ``mps.refresh``
    calls (method axis ``simplex_vote``, laneV).
    """
    if mps is None:
        rebuild()
        return
    # Snapshot per-phase pressure AND sub-volume before topology change.
    # The pre-retopo dual_vol_phase is needed by
    # redistribute_mass_multiphase to gate phase-presence at *v* —
    # otherwise a phase at reference pressure P0=0 looks identical to
    # an absent phase and is silently skipped.
    _p_snap = None
    if redistribute_mass and (project_now or remap_active):
        from ddgclib.operators.mass_redistribution import (
            snapshot_geometry_multiphase,
        )
        _p_snap = snapshot_geometry_multiphase(HC, mps.n_phases)

    _vol_mid = None
    if remap_active:
        from ddgclib.operators.mass_redistribution import (
            evolve_snapshot_local_strain,
            phase_volume_totals,
        )
        # Stage 1 — measurement pass on the OLD connectivity at the
        # CURRENT (frozen) positions: refresh duals + per-phase split
        # without touching masses or pressures, and record the total
        # per-phase volumes.  Together with the same totals measured
        # after the rebuild, this isolates the pure connectivity
        # measurement artifact ratio (no physics can hide in it —
        # positions do not move inside this call), which the level
        # anchor below folds into the per-phase volume targets.
        refresh_old()
        mps.refresh(HC, dim, reset_mass=False, split_method=split_method,
                    simplex_vote=simplex_vote)
        _vol_mid = phase_volume_totals(HC, mps.n_phases)
        if not project_now:
            # NOTE(laneH): off-cadence remap call — advance the
            # pre-call snapshot by this step's LOCAL Lagrangian strain
            # (mass-conserving compression of each parcel from its
            # pre-call sub-volume to the refreshed one).
            # Redistribution/restore below then reproduce THIS field
            # across the rebuild: the connectivity artifact is still
            # cancelled exactly, but the step's local EOS compression
            # response survives instead of being erased.  Do NOT use
            # the raw eos(m/dual_vol) recompute here — it loses the
            # restore/anchor level corrections that live in p_phase
            # but not in the mass ledger (see
            # evolve_snapshot_local_strain).
            _p_snap = evolve_snapshot_local_strain(HC, mps, _p_snap)

    # The path's connectivity rebuild (Delaunay, adaptive or periodic)
    rebuild()

    # Refresh multiphase state: reset_mass=False preserves the
    # Lagrangian mass (v.m, v.m_phase); only the geometry
    # (dual_vol_phase) and the pressures are recomputed.
    mps.refresh(HC, dim, reset_mass=False, split_method=split_method,
                simplex_vote=simplex_vote)

    # Per-phase mass redistribution (after dual_vol_phase is available)
    if redistribute_mass and _p_snap is not None:
        from ddgclib.operators.mass_redistribution import (
            redistribute_mass_multiphase,
        )
        _redist_diag = redistribute_mass_multiphase(
            HC, dim, mps, bV=bV, pressure_snapshot=_p_snap,
            ledger=phase_ledger,
        )
        if remap_active:
            # Stage 2 closure, part 1 — volume-gauge update: the
            # redistribution scale factor is exactly the ratio of
            # conserved phase mass to the phase volume measured on
            # the NEW connectivity at the (frozen) stage-1
            # positions and pressures, i.e. the pure connectivity
            # measurement artifact of this rebuild (times the
            # previous gauge).  Storing it as the per-phase EOS
            # volume gauge makes the mass ledger and the pressure
            # field self-consistent, so the NEXT redistribution
            # does not bounce the artifact back in as a uniform
            # pressure offset (K*(scale-1) jolt).
            for _rec in _redist_diag['per_phase_diagnostics']:
                mps.vol_corr[_rec['phase']] = _rec['scale_factor']
        # Recompute pressures from the redistributed masses so that
        # v.p_phase (read by multiphase_stress_force) reflects the
        # adjusted densities, not the stale pre-redistribution values.
        mps.compute_phase_pressures(HC)
        if remap_active:
            # Stage 2 closure, part 2 — structure restore: the
            # pre-call pressure STRUCTURE must survive the rebuild
            # bit-exactly wherever phase presence persists (the
            # global rescale reproduces it only up to a uniform
            # per-phase offset).
            from ddgclib.operators.mass_redistribution import (
                anchor_phase_pressure_levels,
                phase_volume_totals,
                restore_pressure_multiphase,
            )
            restore_pressure_multiphase(
                HC, mps, _p_snap, adopted=_redist_diag['adopted'])
            # Stage 2 closure, part 3 — level anchor: pin each
            # phase's pressure LEVEL to the volume strain relative
            # to the artifact-corrected per-phase volume targets
            # (p_ref pattern: rebuild targets after every retopo so
            # connectivity changes are not read as compression).
            # Without this the level is an integral of noisy
            # per-step scale factors and reconnection noise
            # rectifies into a runaway phase tension.
            _vol_new = phase_volume_totals(HC, mps.n_phases)
            anchor_phase_pressure_levels(
                HC, mps, _vol_mid, _vol_new,
            )
