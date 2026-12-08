"""Discrete energy-gradient three-phase contact-line force.

The contact-line force on a contact vertex ``i`` is the negative gradient
of the discrete sharp-interface wetting energy

    U_h(X) = gamma_LG A_LG(X) + (gamma_SL - gamma_SV) A_SL(X) + tau L_C(X)
           = gamma_LG [ A_LG(X) - cos(theta_target) A_SL(X) ] + tau L_C(X)

with respect to the vertex position, the wall-normal component removed
(wall reaction):

    F_i      = -dU_h/dx_i
             = -gamma dA_LG/dx_i + gamma cos(theta_target) dA_SL/dx_i - tau dL_C/dx_i
    F_par_i  = F_i - (F_i . n_w) n_w

* ``dA_LG/dx_i`` is the discrete area gradient of the (open) liquid-gas
  surface.  In 3D this is **exactly** the integrated mean-curvature
  vector of ddgclib (Heron / cotangent formula) including its one-sided
  boundary edges:  ``dA/dx_i = 1/2 sum_j (cot a_ij + cot b_ij)(x_i - x_j)``
  with a single cotangent on boundary edges.  The conormal (line-tension)
  pull of the surface on the contact line is therefore *already inside*
  the library operator; nothing is added.  In 2D the analogue is the
  polyline length gradient ``t_prev - t_next``, whose interior part is
  ddgclib's ``integrated_curvature_normal_2d`` (with a minus sign).
* ``dA_SL/dx_i`` is the gradient of the wetted solid area, a purely
  planar (developed-wall) polygon-area gradient: ``l_i m_i`` with ``l_i``
  half the developed distance between the two contact-line neighbours and
  ``m_i`` the in-wall unit vector pointing away from the liquid.
* No contact angle is computed anywhere in the force.  The *geometric*
  angle is only a **diagnostic** read off the same vectors,

    cos(theta_geom_i) = -(g_i . m_i) / l_i ,  g_i = -gamma^{-1} F_LG_i = -dA_LG/dx_i

  and with this definition the wall-parallel driving force is identically

    F_par_i . m_i = gamma l_i ( cos theta_target - cos theta_geom_i ),

  i.e. the discrete version of Eq. (1) of the note (unbalanced Young
  force integrated over the dual contact-line segment).

Library operators used
----------------------
``ddgclib._curvatures_heron.heron_mean_curvature_vectors`` (3D, returns
``-dA/dx``) cross-checked against the per-vertex
``ddgclib._curvatures_heron.hndA_i`` (returns ``+dA/dx``) and
``ddgclib.operators.curvature_2d.integrated_curvature_normal_2d`` (2D
interior, returns ``-dL/dx``).  See ``tests/test_contact_line_force.py``.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ddgclib._curvatures_heron import heron_mean_curvature_vectors
from ddgclib.operators.curvature_2d import integrated_curvature_normal_2d

__all__ = [
    "WallGeometry", "PlaneWall", "CylinderWall", "SlitWalls2D",
    "surface_area", "surface_area_gradient", "surface_area_gradient_reference",
    "surface_vertex_normals",
    "curve_length", "curve_length_gradient", "curve_length_gradient_ddgclib",
    "wetted_area", "wetted_area_gradient",
    "ContactLineForceResult", "contact_line_force", "discrete_wetting_energy",
]


def _pad3(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.shape[-1] == 3:
        return x
    out = np.zeros(x.shape[:-1] + (3,))
    out[..., : x.shape[-1]] = x
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0.0, n, 1.0)


# ---------------------------------------------------------------------------
# Wall geometry
# ---------------------------------------------------------------------------
class WallGeometry(ABC):
    """Smooth solid wall on which the contact line lives.

    ``up`` is the in-wall reference direction pointing *away from the
    liquid* (the advancing direction in capillary rise).  ``normal(x)``
    points from the wall into the fluid.  ``developed_delta(a, b)`` is
    the displacement ``b - a`` in developed (unrolled) wall coordinates
    ``(s, z)`` with ``z`` along ``up`` and ``s`` along the second wall
    tangent; the tangent basis ``(e_s, e_z)`` at ``x`` maps it back.
    """

    up: np.ndarray

    @abstractmethod
    def normal(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def project(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def tangent_basis(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def developed_delta(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float]: ...


class PlaneWall(WallGeometry):
    """Flat wall through ``point`` with unit ``normal`` into the fluid."""

    def __init__(self, point: Sequence[float], normal: Sequence[float],
                 up: Sequence[float]) -> None:
        self.point = _pad3(np.asarray(point, float))
        self.n = _unit(_pad3(np.asarray(normal, float)))
        up = _pad3(np.asarray(up, float))
        up = up - (up @ self.n) * self.n
        self.up = _unit(up)
        self.e_s = np.cross(self.n, self.up)

    def normal(self, x: np.ndarray) -> np.ndarray:
        return self.n.copy()

    def project(self, x: np.ndarray) -> np.ndarray:
        x = _pad3(x)
        return x - ((x - self.point) @ self.n) * self.n

    def tangent_basis(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.e_s.copy(), self.up.copy()

    def developed_delta(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        d = _pad3(b) - _pad3(a)
        return float(d @ self.e_s), float(d @ self.up)


class CylinderWall(WallGeometry):
    """Inner wall of a circular tube of radius ``R`` with axis ``z``."""

    def __init__(self, R: float, center: Sequence[float] = (0.0, 0.0)) -> None:
        self.R = float(R)
        self.c = np.array([center[0], center[1], 0.0])
        self.up = np.array([0.0, 0.0, 1.0])

    def _radial(self, x: np.ndarray) -> np.ndarray:
        r = _pad3(x) - self.c
        r[2] = 0.0
        return _unit(r)

    def normal(self, x: np.ndarray) -> np.ndarray:
        return -self._radial(x)             # into the fluid

    def project(self, x: np.ndarray) -> np.ndarray:
        x = _pad3(x)
        r = self._radial(x)
        return self.c + self.R * r + np.array([0.0, 0.0, x[2]])

    def tangent_basis(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = self._radial(x)
        e_s = np.array([-r[1], r[0], 0.0])  # azimuthal, counter-clockwise
        return e_s, self.up.copy()

    def developed_delta(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        a, b = _pad3(a) - self.c, _pad3(b) - self.c
        dphi = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
        dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi   # unwrap
        return self.R * dphi, float(b[2] - a[2])


class SlitWalls2D(WallGeometry):
    """Two parallel vertical walls ``x = +-a`` of a 2D slit (unit depth).

    The developed ``s`` coordinate is the out-of-plane direction, so the
    wetted area per unit depth is just the contact-line height.
    """

    def __init__(self, a: float) -> None:
        self.a = float(a)
        self.up = np.array([0.0, 1.0, 0.0])

    def normal(self, x: np.ndarray) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0]) if _pad3(x)[0] < 0.0 else np.array([-1.0, 0.0, 0.0])

    def project(self, x: np.ndarray) -> np.ndarray:
        x = _pad3(x).copy()
        x[0] = -self.a if x[0] < 0.0 else self.a
        return x

    def tangent_basis(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0.0, 0.0, 1.0]), self.up.copy()

    def developed_delta(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        d = _pad3(b) - _pad3(a)
        return float(d[2]), float(d[1])


# ---------------------------------------------------------------------------
# Liquid-gas surface: area and its gradient (3D triangulated surface)
# ---------------------------------------------------------------------------
def surface_area(points: np.ndarray, faces: np.ndarray) -> float:
    P = _pad3(points)
    f = np.asarray(faces, int)
    n = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
    return float(0.5 * np.linalg.norm(n, axis=1).sum())


def surface_area_gradient(points: np.ndarray, faces: np.ndarray,
                          backend: str = "numpy") -> np.ndarray:
    """``dA/dx_i`` of the open triangulated surface, shape ``(n, 3)``.

    Uses the ddgclib vectorised Heron kernel.  NOTE the library kernel
    ``heron_mean_curvature_vectors`` returns ``-dA/dx_i`` (the mean
    curvature normal pointing toward the centre of curvature), whereas the
    per-vertex ``hndA_i`` returns ``+dA/dx_i``; both have identical
    one-sided treatment of boundary edges.  This wrapper fixes the sign so
    that the result is the area gradient.
    """
    return -heron_mean_curvature_vectors(_pad3(points), np.asarray(faces, int),
                                         backend=backend)


def surface_area_gradient_reference(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Independent per-triangle area gradient ``1/2 n x (x_k - x_j)``
    (used only to cross-check the library operator)."""
    P = _pad3(points)
    f = np.asarray(faces, int)
    G = np.zeros_like(P)
    for a, b, c in f:
        n = np.cross(P[b] - P[a], P[c] - P[a])
        nn = np.linalg.norm(n)
        if nn == 0.0:
            continue
        n /= nn
        G[a] += 0.5 * np.cross(n, P[c] - P[b])
        G[b] += 0.5 * np.cross(n, P[a] - P[c])
        G[c] += 0.5 * np.cross(n, P[b] - P[a])
    return G


def surface_vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (orientation of ``faces``)."""
    P = _pad3(points)
    f = np.asarray(faces, int)
    n = 0.5 * np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, f[:, k], n)
    return _unit(N)


# ---------------------------------------------------------------------------
# Liquid-gas curve (2D): length and its gradient
# ---------------------------------------------------------------------------
def curve_length(points: np.ndarray, chain: Sequence[int]) -> float:
    P = _pad3(points)[np.asarray(chain, int)]
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def curve_length_gradient(points: np.ndarray, chain: Sequence[int],
                          closed: bool = False) -> np.ndarray:
    """``dL/dx_i = t_prev - t_next`` for a polyline (one-sided at open ends).

    Returns an ``(n, 3)`` array over *all* points (zeros off the chain).
    """
    P = _pad3(points)
    ch = np.asarray(chain, int)
    G = np.zeros_like(P)
    seg = P[np.roll(ch, -1)] - P[ch] if closed else P[ch[1:]] - P[ch[:-1]]
    t = _unit(seg)
    if closed:
        G[ch] += np.roll(t, 1, axis=0) - t          # t_prev - t_next
    else:
        G[ch[1:]] += t                               # t_prev on 1..n-1
        G[ch[:-1]] -= t                              # -t_next on 0..n-2
    return G


class _ChainVertex:
    """Minimal duck-typed vertex for ddgclib's 2D curvature operator."""

    __slots__ = ("x_a", "nn", "is_interface")

    def __init__(self, x: np.ndarray) -> None:
        self.x_a = np.asarray(x, float)
        self.nn: set = set()
        self.is_interface = True


def curve_length_gradient_ddgclib(points: np.ndarray, chain: Sequence[int]) -> np.ndarray:
    """Same as :func:`curve_length_gradient` (open chain) but the interior
    vertices use ``ddgclib.operators.curvature_2d.integrated_curvature_normal_2d``
    (``= t_next - t_prev = -dL/dx_i``); the two end vertices, for which the
    library operator returns zero, use the one-sided tangent."""
    P = _pad3(points)
    ch = list(np.asarray(chain, int))
    verts = [_ChainVertex(P[i][:2]) for i in ch]
    for a, b in zip(verts[:-1], verts[1:]):
        a.nn.add(b)
        b.nn.add(a)
    G = np.zeros_like(P)
    for k, i in enumerate(ch):
        if 0 < k < len(ch) - 1:
            G[i, :2] = -integrated_curvature_normal_2d(verts[k])
    t0 = _unit(P[ch[1]] - P[ch[0]])
    tn = _unit(P[ch[-1]] - P[ch[-2]])
    G[ch[0]] = -t0
    G[ch[-1]] = tn
    return G


# ---------------------------------------------------------------------------
# Wetted solid area (developed-wall polygon) and its gradient
# ---------------------------------------------------------------------------
def _contact_loop_deltas(P: np.ndarray, idx: np.ndarray, wall: WallGeometry,
                         closed: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Developed ``(ds, dz)`` of every contact-line segment ``k -> k+1`` and
    the traversal orientation ``orient`` (+-1).

    The wetted region is the part of the wall on the ``-up`` side of the
    contact curve.  With ``A = sum_k 1/2 (z_k + z_{k+1}) ds_k`` this region
    has positive area when the curve is traversed in the ``+s`` direction
    (``sum ds > 0``); a closed footprint on a flat wall (``sum ds = 0``)
    uses the sign of the signed shoelace area instead.  ``orient`` makes
    both the energy and its gradient independent of the vertex ordering.
    """
    n = len(idx)
    m = n if closed else n - 1
    ds = np.zeros(m)
    dz = np.zeros(m)
    for k in range(m):
        a, b = P[idx[k]], P[idx[(k + 1) % n]]
        ds[k], dz[k] = wall.developed_delta(a, b)
    tot = float(ds.sum())
    if abs(tot) > 1e-12 * float(np.abs(ds).sum() + 1e-300):
        orient = math.copysign(1.0, tot)
    else:                                    # closed planar footprint
        z = np.array([P[i] @ wall.up for i in idx])
        zn = np.roll(z, -1) if closed else z[1:]
        zk = z if closed else z[:-1]
        orient = math.copysign(1.0, float(np.sum(0.5 * (zk + zn) * ds)))
    return ds, dz, orient


def wetted_area(points: np.ndarray, contact: Sequence[int], wall: WallGeometry,
                closed: bool = True, dim: int = 3, z_ref: float = 0.0) -> float:
    """Discrete wetted area: trapezoid rule in developed wall coordinates,
    ``A_SL = orient * sum_k 1/2 (z_k + z_{k+1} - 2 z_ref) ds_k`` (the region
    between the contact curve and the reference level ``z_ref`` on the
    ``-up`` side).  In 2D (per unit depth) it is the sum of the
    contact-point heights."""
    P = _pad3(points)
    idx = np.asarray(contact, int)
    if dim == 2:
        return float(sum((P[i] @ wall.up) - z_ref for i in idx))
    ds, _, orient = _contact_loop_deltas(P, idx, wall, closed)
    z = np.array([P[i] @ wall.up for i in idx]) - z_ref
    zn = np.roll(z, -1) if closed else z[1:]
    zk = z if closed else z[:-1]
    return float(orient * np.sum(0.5 * (zk + zn) * ds))


def wetted_area_gradient(points: np.ndarray, contact: Sequence[int],
                         wall: WallGeometry, closed: bool = True, dim: int = 3,
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gradient of the discrete wetted area w.r.t. the contact vertices.

    Returns ``(grad, ell, m)`` with ``grad = ell[:, None] * m`` of shape
    ``(k, 3)``, ``ell`` the developed dual segment length and ``m`` the
    in-wall unit direction pointing away from the liquid.  The global sign
    is fixed so that ``m . wall.up > 0`` on average.
    """
    P = _pad3(points)
    idx = np.asarray(contact, int)
    k = len(idx)
    if dim == 2:
        m = np.tile(wall.up, (k, 1))
        return m.copy(), np.ones(k), m
    ds, dz, orient = _contact_loop_deltas(P, idx, wall, closed)
    grad = np.zeros((k, 3))
    for j, i in enumerate(idx):
        e_s, e_z = wall.tangent_basis(P[i])
        if closed:
            ds_prev, ds_next = ds[(j - 1) % k], ds[j]
            dz_prev, dz_next = dz[(j - 1) % k], dz[j]
        else:
            ds_prev = ds[j - 1] if j > 0 else 0.0
            ds_next = ds[j] if j < k - 1 else 0.0
            dz_prev = dz[j - 1] if j > 0 else 0.0
            dz_next = dz[j] if j < k - 1 else 0.0
        # A = orient * sum 1/2 (z_k + z_{k+1}) ds_k :
        #     dA/dz_i = orient (ds_prev + ds_next)/2,
        #     dA/ds_i = -orient (dz_prev + dz_next)/2
        grad[j] = orient * (0.5 * (ds_prev + ds_next) * e_z
                            - 0.5 * (dz_prev + dz_next) * e_s)
    ell = np.linalg.norm(grad, axis=1)
    m = grad / np.where(ell > 0.0, ell, 1.0)[:, None]
    return grad, ell, m


# ---------------------------------------------------------------------------
# Contact-line force
# ---------------------------------------------------------------------------
@dataclass
class ContactLineForceResult:
    """Per-contact-vertex output of :func:`contact_line_force`."""

    indices: np.ndarray                 # (k,) vertex indices on the contact line
    F: np.ndarray                       # (k,3) full -dU_h/dx_i
    F_par: np.ndarray                   # (k,3) wall-parallel part (reaction removed)
    reaction: np.ndarray                # (k,3) wall reaction -(F.n_w) n_w
    grad_A_LG: np.ndarray               # (k,3) dA_LG/dx_i (library operator)
    grad_A_SL: np.ndarray               # (k,3) dA_SL/dx_i = ell * m
    grad_L_C: np.ndarray                # (k,3) dL_C/dx_i (zero in 2D)
    ell: np.ndarray                     # (k,) developed dual segment length
    m: np.ndarray                       # (k,3) advance direction (unit, in wall)
    n_w: np.ndarray                     # (k,3) wall normal into fluid
    cos_theta_target: np.ndarray        # (k,)
    cos_theta_geom: np.ndarray          # (k,) := -(g_i . m_i)/ell_i
    theta_geom: np.ndarray              # (k,) arccos(clip(cos_theta_geom))
    theta_geom_atan2: np.ndarray        # (k,) atan2(g.n_w, -g.m) diagnostic
    gamma: float = 0.0
    tau: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def F_drive(self) -> np.ndarray:
        """Wall-parallel force component along ``m`` (k,)."""
        return np.einsum("ij,ij->i", self.F_par, self.m)

    @property
    def total_drive(self) -> float:
        """``sum_i F_par_i . m_i = gamma sum_i ell_i (cos theta_target - cos theta_geom_i)``."""
        return float(self.F_drive.sum())


def contact_line_force(points: np.ndarray, faces_or_chain, contact: Sequence[int],
                       wall: WallGeometry, gamma: float, cos_theta_target,
                       tau: float = 0.0, dim: int = 3, closed: bool | None = None,
                       grad_A_LG: np.ndarray | None = None,
                       backend: str = "numpy") -> ContactLineForceResult:
    """Energy-gradient contact-line force on the contact vertices.

    Parameters
    ----------
    points : (n, dim) or (n, 3) array
        Vertex positions of the liquid-gas surface (3D) or curve (2D).
    faces_or_chain : (m, 3) int array (3D) | sequence of int (2D chain order)
    contact : sequence of int
        Indices of the contact-line vertices in curve order (closed ring
        in 3D by default; the two chain ends in 2D).
    wall : WallGeometry
    gamma : float
        Liquid-gas surface tension [N/m].
    cos_theta_target : float or (k,) array
        ``cos`` of the model angle entering the wetted-area term
        (``cos theta_e`` for the pure energy model, ``cos theta_d(U)`` for
        a velocity-dependent model, ``cos theta_exp(t)`` for data).
    tau : float
        Line tension [N] (3D only).
    grad_A_LG : optional precomputed ``dA_LG/dx`` for all points.
    """
    P = _pad3(points)
    idx = np.asarray(contact, int)
    k = len(idx)
    if closed is None:
        closed = dim == 3
    if grad_A_LG is None:
        if dim == 3:
            grad_A_LG = surface_area_gradient(P, faces_or_chain, backend=backend)
        else:
            grad_A_LG = curve_length_gradient(P, faces_or_chain, closed=False)
    gA = np.asarray(grad_A_LG)[idx]
    gS, ell, m = wetted_area_gradient(P, idx, wall, closed=closed, dim=dim)
    if dim == 3 and tau != 0.0:
        gL = curve_length_gradient(P, idx, closed=closed)[idx]
    else:
        gL = np.zeros((k, 3))
    ct = np.broadcast_to(np.asarray(cos_theta_target, float), (k,)).copy()
    n_w = np.array([wall.normal(P[i]) for i in idx])

    F = -gamma * gA + gamma * ct[:, None] * gS - tau * gL
    Fn = np.einsum("ij,ij->i", F, n_w)
    reaction = -Fn[:, None] * n_w
    F_par = F + reaction

    g = -gA                                             # pull of the LG surface
    safe_ell = np.where(ell > 0.0, ell, 1.0)
    cos_geom = -np.einsum("ij,ij->i", g, m) / safe_ell
    theta_geom = np.arccos(np.clip(cos_geom, -1.0, 1.0))
    theta_atan = np.arctan2(np.einsum("ij,ij->i", g, n_w),
                            -np.einsum("ij,ij->i", g, m))
    return ContactLineForceResult(
        indices=idx, F=F, F_par=F_par, reaction=reaction, grad_A_LG=gA,
        grad_A_SL=gS, grad_L_C=gL, ell=ell, m=m, n_w=n_w, cos_theta_target=ct,
        cos_theta_geom=cos_geom, theta_geom=theta_geom, theta_geom_atan2=theta_atan,
        gamma=gamma, tau=tau)


def discrete_wetting_energy(points: np.ndarray, faces_or_chain, contact: Sequence[int],
                            wall: WallGeometry, gamma: float, cos_theta_target: float,
                            tau: float = 0.0, dim: int = 3, closed: bool | None = None,
                            z_ref: float = 0.0) -> float:
    """``U_h = gamma [A_LG - cos(theta_target) A_SL] + tau L_C`` with the
    same discrete definitions whose gradients :func:`contact_line_force`
    uses (for finite-difference consistency checks)."""
    P = _pad3(points)
    if closed is None:
        closed = dim == 3
    A_LG = surface_area(P, faces_or_chain) if dim == 3 else curve_length(P, faces_or_chain)
    A_SL = wetted_area(P, contact, wall, closed=closed, dim=dim, z_ref=z_ref)
    L_C = 0.0
    if dim == 3 and tau != 0.0:
        idx = np.asarray(contact, int)
        loop = list(idx) + ([idx[0]] if closed else [])
        L_C = curve_length(P, loop)
    return float(gamma * (A_LG - cos_theta_target * A_SL) + tau * L_C)
